"""Training-time extensions for NCM's MultiscaleResidualVectorQuantizer (third_party/ncm/models/quant.py).

Two independent features, both installed on an already-built model with `install_quant_ext`, without
editing the submodule. Checkpoints keep the stock state-dict layout, so `build_vqvae` + `load_state_dict`
and `vq.z_to_idx` work unchanged at evaluation time.

1. e-means codebooks (Bessa et al., arXiv 2611.09501, Sec. 3.1; reference implementation in
   third_party/faiss/contrib/e_means), replacing NCM's EMA codebook update:
   - codes initialised from real latents at each level on the first training step (instead of N(0, I));
   - running counts N and sums S with readout c = S / N (no Laplace epsilon; NCM's epsilon=1e-5 plus
     counts initialised to 1.0 make unused codes collapse to the origin only after ~ln(eps)/ln(decay)
     ≈ 1146 steps, which is the "recovery at step ~1100" seen in our logs);
   - dead-code revival every `revive_every` steps: codes whose count < tau * mean count are rebuilt by
     splitting a donor code sampled proportionally to its count (Faiss / e-means procedure);
   - cosine-annealed EMA step alpha(t) = alpha0 * (0.1 + 0.9 * (1 + cos(pi t / M)) / 2), gamma = 1 - alpha.

2. Per-level supervision paths ("level_sup"): during training, also builds straight-through cumulative
   reconstructions z~_k for a random subset of levels, where the gradient flows through each level's
   own downsampling into the encoder:
       p_j  = down_j(z - stopgrad(sum_{i<j} quantized_i))
       q~_j = p_j + (q_j - p_j).detach()                    (numerically equal to the chosen code q_j)
       z~_k = sum_{j<=k} quant_resi_j(up_j(q~_j))
   The trainer decodes z~_k and adds CE(decoder(z~_k), x). Unlike NCM's single straight-through
   estimator at the very end (z + (z_hat - z).detach()), this tells the encoder which of its features
   survive the coarse-level pooling. The residual chain is detached to limit the instability the NCM
   authors report for straight-through at levels > 0 (quant.py comment near the level-0 STE).
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F


@torch.no_grad()
def _split_pattern(C: int, device) -> torch.Tensor:
    pat = torch.ones(C, device=device)
    pat[1::2] = -1.0
    return pat


def _emeans_alpha(vq) -> float:
    t = float(vq._qx_step)
    M = max(1, int(vq._qx_total_steps))
    frac = min(t / M, 1.0)
    return vq._qx_alpha0 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))


@torch.no_grad()
def _emeans_update(vq, i: int, flat_input: torch.Tensor, indices_flat: torch.Tensor) -> None:
    """EMA counts/sums update + readout for level i (e-means Eqs. 2-4)."""
    vs = vq.vqvae_vocab_sizes[i]
    N = getattr(vq, f"ema_cluster_size_{i}")
    S = getattr(vq, f"ema_w_{i}")
    emb = vq.embeddings[i]
    alpha = _emeans_alpha(vq)
    counts = torch.bincount(indices_flat, minlength=vs).float()
    sums = torch.zeros_like(S).index_add_(0, indices_flat, flat_input.float())
    N.mul_(1.0 - alpha).add_(counts, alpha=alpha)
    S.mul_(1.0 - alpha).add_(sums, alpha=alpha)
    emb.weight.data.copy_(S / N.clamp_min(1e-30).unsqueeze(1))


@torch.no_grad()
def _emeans_revive(vq, i: int) -> int:
    """Split-based dead-code revival for level i. Returns number of revived codes."""
    N = getattr(vq, f"ema_cluster_size_{i}")
    S = getattr(vq, f"ema_w_{i}")
    emb = vq.embeddings[i]
    mean = N.mean()
    dead = (N < vq._qx_tau * mean).nonzero(as_tuple=True)[0]
    if dead.numel() == 0:
        return 0
    alive = (N >= vq._qx_tau * mean)
    probs = N * alive.float()
    if probs.sum() <= 0:
        return 0
    n_alive = int(alive.sum())
    donors = torch.multinomial(probs, dead.numel(), replacement=dead.numel() > n_alive)
    pat = _split_pattern(S.shape[1], S.device)
    delta = vq._qx_split_delta
    c = emb.weight.data
    for j, d in zip(dead.tolist(), donors.tolist()):
        cd = c[d].clone()
        half = N[d] * 0.5
        c[d] = cd * (1.0 + delta * pat)
        c[j] = cd * (1.0 - delta * pat)
        N[d] = half
        N[j] = half
        S[d] = c[d] * half
        S[j] = c[j] * half
    return int(dead.numel())


@torch.no_grad()
def _emeans_init_level(vq, i: int, flat_input: torch.Tensor) -> None:
    vs = vq.vqvae_vocab_sizes[i]
    n = flat_input.shape[0]
    idx = torch.randperm(n, device=flat_input.device)[:vs] if n >= vs else torch.randint(0, n, (vs,), device=flat_input.device)
    centers = flat_input[idx].float()
    vq.embeddings[i].weight.data.copy_(centers)
    N0 = 1e-10
    getattr(vq, f"ema_cluster_size_{i}").fill_(N0)
    getattr(vq, f"ema_w_{i}").copy_(centers * N0)


def _ext_forward(self, z):
    """Re-implementation of MultiscaleResidualVectorQuantizer.forward with the two extensions.

    Mirrors the stock forward (fine_drop, quant_resi, level-0 STE for learned_l1_sampling, vq_loss) and
    only differs in the codebook update (if e-means is on) and the extra per-level STE paths (if level_sup).
    """
    z = z.float()
    B, L, C = z.shape
    z_no_grad = z.detach()
    z_rest = z_no_grad.clone()
    z_hat = torch.zeros_like(z_rest)

    num_levels = len(self.levels)
    train = self.training
    emeans = self._qx_emeans and train
    first = emeans and not bool(self._qx_initialized)

    _fd_p = self._current_fine_drop_prob()
    if train:
        self._fd_step += 1
    both = train and bool(getattr(self, "_qx_both", False))
    do_fine_drop = (not both) and train and _fd_p > 0.0 and float(torch.rand(())) < _fd_p
    z_hat_keep = []

    # Per-level supervision: which levels get a straight-through path this step.
    sup_levels: set[int] = set()
    if train and self._qx_level_sup_n > 0:
        cand = list(range(0, num_levels - 1))
        k = min(self._qx_level_sup_n, len(cand))
        perm = torch.randperm(len(cand))[:k].tolist()
        sup_levels = {cand[p] for p in perm}
    max_sup = max(sup_levels) if sup_levels else -1
    z_tilde = torch.zeros_like(z) if sup_levels else None
    prev_sum = torch.zeros_like(z_no_grad)
    aux = []

    vq_loss = 0
    decay = self._get_ema_decay()
    batch_ppl = []  # per-level perplexity of this step's code assignments

    for i, level in enumerate(self.levels):
        emb_i = self.embeddings[i]
        vs_i = self.vqvae_vocab_sizes[i]
        last = i == num_levels - 1

        flat_input_BLC = z_rest if last else self._down_for_quant(z_rest, i, level)
        flat_input = flat_input_BLC.reshape(-1, C)

        if first:
            _emeans_init_level(self, i, flat_input.detach())

        distances = self._distances(flat_input, emb_i.weight)
        indices = torch.argmin(distances, dim=1).view(B, level)
        sel_idx = None
        if last and train and getattr(self, "_qx_last_select", None) is not None:
            # Decoder-aware last-level assignment (set by the trainer). sel_idx swaps in the runner-up where that
            # decodes correctly; it drives the codebook update and commitment, while the decoder keeps the
            # nearest codes. The margin term covers the reassigned and at-risk cells S.
            sel_idx, sel = self._qx_last_select(z_hat.detach(), distances.view(B, level, -1), indices)
            S, tgt, oth, margin = sel
            if bool(S.any()):
                E = emb_i.weight.detach()
                r = z - prev_sum  # last-level residual with gradient into the encoder
                d_t = (r - E[tgt]).norm(dim=-1)
                d_o = (r - E[oth]).norm(dim=-1)
                # Sum over S per board: the same push per problem cell however many there are.
                self._qx_hinge = F.relu(d_t - d_o + margin)[S].sum() / B
            else:
                self._qx_hinge = z.new_zeros(())
        idx_flat = indices.view(-1)
        upd_flat = sel_idx.reshape(-1) if sel_idx is not None else idx_flat
        with torch.no_grad():
            pc = torch.bincount(idx_flat, minlength=vs_i).float()
            pc = pc / pc.sum()
            batch_ppl.append(torch.exp(-(pc * pc.clamp_min(1e-30).log()).sum()))

        if train:
            if emeans:
                _emeans_update(self, i, flat_input.detach(), upd_flat)
            else:  # stock NCM EMA update
                decay = self._get_ema_decay_level(i)
                ema_cs = getattr(self, f"ema_cluster_size_{i}")
                ema_w = getattr(self, f"ema_w_{i}")
                encodings = torch.zeros(B * level, vs_i, device=z.device)
                encodings.scatter_(1, upd_flat.view(-1, 1), 1)
                ema_cs.data.mul_(decay).add_(encodings.sum(0), alpha=1 - decay)
                n = ema_cs.data.sum()
                smoothed = (ema_cs.data + self.epsilon) / (n + vs_i * self.epsilon) * n
                ema_w.data.mul_(decay).add_(encodings.t() @ flat_input.detach(), alpha=1 - decay)
                emb_i.weight.data.copy_(ema_w.data / smoothed.unsqueeze(1))
                if self.restart_threshold > 0:
                    self._restart_dead_codes(flat_input.detach(), ema_cs.data, ema_w.data, emb_i)

        q_BLC = emb_i(indices)
        q_main = q_BLC
        if i == 0 and self.learned_l1_sampling:
            q_main = flat_input_BLC + (q_BLC - flat_input_BLC).detach()
        quantized = q_main if last else self._up_to_full(q_main, i, L)
        quantized = self._apply_quant_resi(quantized, i)

        z_hat = z_hat + quantized
        if do_fine_drop or both:
            z_hat_keep.append(z_hat)
        z_rest = z_rest - quantized

        # Straight-through supervision path (gradient into the encoder through this level's pooling).
        if z_tilde is not None and i <= max_sup:
            zr_g = z - prev_sum
            p = zr_g if last else self._down_for_quant(zr_g, i, level)
            q_ste = p + (q_BLC - p).detach()
            up = q_ste if last else self._up_to_full(q_ste, i, L)
            z_tilde = z_tilde + self._apply_quant_resi(up, i)
            if i in sup_levels:
                aux.append((i, z_tilde))
        prev_sum = prev_sum + quantized.detach()

        z_c = z_hat
        if sel_idx is not None:  # commitment toward the reassigned last-level codes
            z_c = z_hat - quantized + self._apply_quant_resi(emb_i(sel_idx), i)
        vq_loss = vq_loss + self.commitment_cost * F.mse_loss(z_c.detach(), z)
        vq_loss = vq_loss + F.mse_loss(z_c, z_no_grad)
        getattr(self, f"codebook_hit_{i}")[idx_flat] = 1

    vq_loss = vq_loss / num_levels
    kept_levels = num_levels  # how many levels the decoder sees this step (< num_levels: fine-drop step)
    if do_fine_drop and len(z_hat_keep) >= 2:
        kmin = max(self.fine_drop_min_keep - 1, 0)
        kmax = len(z_hat_keep) - 2
        if kmax >= kmin:
            j = int(torch.randint(kmin, kmax + 1, ()))
            z_hat = z_hat_keep[j]
            kept_levels = j + 1
    if both:
        # Two-path step: the trainer decodes both latents itself and routes their gradients to z.
        # The truncation point is drawn exactly as a fine-drop step would draw it.
        kmin = max(self.fine_drop_min_keep - 1, 0)
        j = int(torch.randint(kmin, len(z_hat_keep) - 1, ()))
        self._qx_zfull = z_hat.detach()
        self._qx_ztrunc = z_hat_keep[j].detach()
        self._qx_trunc_kept = j + 1
    z_hat = z + (z_hat - z).detach()

    if emeans:
        if first:
            self._qx_initialized.fill_(True)
        self._qx_step += 1
        if self._qx_revive_every > 0 and int(self._qx_step) % self._qx_revive_every == 0:
            self._qx_last_revived = sum(_emeans_revive(self, i) for i in range(num_levels))

    self._qx_aux = aux
    self._qx_kept_levels = kept_levels
    self._qx_batch_ppl = torch.stack(batch_ppl)
    total_slots = sum(self.vqvae_vocab_sizes)
    used = sum(torch.sum(getattr(self, f"codebook_hit_{i}")).item() for i in range(num_levels))
    per_level = [
        torch.sum(getattr(self, f"codebook_hit_{i}")).item() / self.vqvae_vocab_sizes[i]
        for i in range(num_levels)
    ]
    return z_hat, vq_loss, per_level, used / total_slots, 0.1


def install_quant_ext(
    model,
    *,
    emeans: bool = False,
    alpha0: float = 0.1,
    tau: float = 0.1,
    revive_every: int = 5,
    split_delta: float = 2.0 ** -7,
    total_steps: int = 1,
    level_sup_n: int = 0,
) -> None:
    """Patch `model.vq` (an NCM MultiscaleResidualVectorQuantizer) in place with the extensions."""
    vq = model.vq
    vq._qx_emeans = bool(emeans)
    vq._qx_alpha0 = float(alpha0)
    vq._qx_tau = float(tau)
    vq._qx_revive_every = int(revive_every)
    vq._qx_split_delta = float(split_delta)
    vq._qx_total_steps = int(total_steps)
    vq._qx_level_sup_n = int(level_sup_n)
    vq._qx_step = 0
    vq._qx_last_revived = 0
    vq._qx_aux = []
    vq._qx_kept_levels = len(vq.levels)
    vq._qx_both = False  # set by the trainer for the two-path encoder-gradient modes
    vq._qx_last_select = None  # set by the trainer for decoder-aware last-level assignment
    vq._qx_hinge = None
    vq._qx_batch_ppl = None
    dev = vq.embeddings[0].weight.device
    # Non-persistent so checkpoints keep the stock state-dict layout.
    vq.register_buffer("_qx_initialized", torch.zeros((), dtype=torch.bool, device=dev), persistent=False)
    vq.forward = types.MethodType(_ext_forward, vq)
