"""Shared VQ-VAE tokenizer training utilities wrapping third_party/ncm/models/vqvae.py."""

from __future__ import annotations

import contextlib
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset


def _ensure_ncm_on_path() -> Path:
    """Add third_party/ncm to sys.path so its internal `models.*` / `utils.*` imports resolve."""
    repo_root = Path(__file__).resolve().parents[3]
    ncm_dir = repo_root / "third_party" / "ncm"
    if not ncm_dir.is_dir():
        raise FileNotFoundError(f"Expected NCM submodule at {ncm_dir}")
    ncm_str = str(ncm_dir)
    if ncm_str not in sys.path:
        sys.path.insert(0, ncm_str)
    return ncm_dir


def build_vqvae(vqvae_config: dict[str, Any]):
    """Instantiate third_party/ncm's VQVAE from a plain dict config."""
    _ensure_ncm_on_path()
    from models.vqvae import VQVAE  # type: ignore[import-not-found]

    cfg = OmegaConf.create(vqvae_config)
    return VQVAE(**cfg)


def make_manual_levels(context_length: int, num_levels: int = 10) -> list[int]:
    """Build a strictly increasing coarse-to-fine level schedule ending at `context_length`."""
    if context_length < 1:
        raise ValueError("context_length must be >= 1")
    if num_levels < 2:
        return [context_length]
    levels: list[int] = []
    for i in range(num_levels):
        # Exponentially spaced from 1 up to context_length, matching NCM's Sudoku schedule shape.
        val = round(context_length ** (i / (num_levels - 1)))
        val = max(1, min(context_length, val))
        if not levels or val > levels[-1]:
            levels.append(val)
    if levels[-1] != context_length:
        levels.append(context_length)
    return levels


@dataclass
class VQVAETokenizerTrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    recon_weight: float = 1.0
    vq_weight: float = 1.0
    ignore_index: int = -100
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    bf16: bool = True
    init_from: Path | None = None
    # Continue an interrupted run from a per-epoch checkpoint (<stem>_epoch<N>.pt): restores weights,
    # optimizer, LR scheduler, step counters, quantizer/e-means state and RNG, so training proceeds as
    # if it had never stopped. The run's other settings (epochs, batch size, ...) must be unchanged.
    resume_from: Path | None = None
    save_path: Path | None = None
    log_every: int = 100
    seed: int = 0
    prefix_eval: bool = False
    prefix_eval_max_boards: int = 2000
    fp32_quantizer: bool = False
    # quant_ext: e-means codebooks (arXiv 2611.09501) and per-level straight-through supervision
    emeans: bool = False
    emeans_alpha0: float = 0.1
    emeans_tau: float = 0.1
    emeans_revive_every: int = 5
    level_sup_n: int = 0
    level_sup_weight: float = 0.3
    # Multiplier on the reconstruction loss for steps that decode the full code sequence (not fine-drop
    # truncated steps). Needs quant_ext (--emeans or --level-sup-n), which reports the kept level count.
    full_recon_weight: float = 1.0
    # Per-step CSV (step, epoch, kept levels, losses, per-level batch perplexity). Default: <save_path stem>_steps.csv
    step_log_path: Path | None = None
    # Every N training steps, evaluate the first `mid_eval_boards` val boards (full decode exact match / wrong
    # tokens per board, and per-level prefix accuracy) and append a row to <save_path stem>_evals.csv. 0 = off.
    mid_eval_every: int = 0
    mid_eval_boards: int = 2000
    # Every N steps, run the drift probe (`_Probe`) on the first `probe_boards` val boards and append a row
    # to <save_path stem>_probe.csv. 0 = off.
    probe_every: int = 0
    probe_boards: int = 1000
    # Stop once this global step is reached (no end-of-epoch eval or checkpoint for the partial epoch). 0 = off.
    stop_at_step: int = 0
    # After resuming, re-seed torch's CPU and CUDA RNGs, which changes the data order and the fine-drop /
    # level-sup draws from then on. None = keep the checkpoint's RNG state.
    reseed: int | None = None
    # How the full-decode and truncated-prefix (fine-drop) reconstruction losses reach the encoder.
    #   stock:         NCM: each step is a full-decode step or (with fine_drop prob) a truncated one.
    #   both:          every step decodes both the full latent and a truncated prefix, each loss weighted 0.5
    #                  (the stock mix in expectation); gradients to the encoder output z are summed unchanged.
    #   pcgrad_batch:  as `both`, but where the truncated loss's gradient on z points against the full-decode
    #                  gradient (negative dot product over the whole batch), remove its component along it.
    #   pcgrad_token:  the same projection done separately at each token position of z.
    # The decoder and quantizer always get both gradients unchanged; only the encoder's input gradient changes.
    encoder_grad_mode: str = "stock"
    # Decoder-aware last-level assignment (training only). Each step: decode the full latent with nearest
    # codes (no grad, decoder in eval mode); wrong tokens whose last-level runner-up decodes correctly are
    # reassigned to it for the codebook update and commitment (the decoder still sees the nearest codes, so
    # the reconstruction loss keeps seeing those errors). Right tokens within the near-tie band (runner-up
    # minus nearest distance below the batch's `last_select_near_frac` quantile) whose runner-up would decode
    # wrong are "at risk". A hinge on the last-level residual, max(0, d(r, right) - d(r, competitor) + band),
    # summed over reassigned + at-risk cells, divided by the batch size and weighted by `last_select_weight`,
    # pushes the residual to be nearer the right code than its competitor by at least the band width.
    last_select: bool = False
    last_select_near_frac: float = 0.02
    last_select_weight: float = 10.0
    # False: find the cells and apply the margin term, but keep the nearest codes for the codebook update and
    # commitment (margin term only). Set last_select_weight=0 for the opposite (reassignment only).
    last_select_reassign: bool = True


def _project_conflict(g_trunc: torch.Tensor, g_full: torch.Tensor, mode: str):
    """Remove the part of g_trunc that points against g_full (PCGrad), per batch or per token.

    Returns the adjusted gradient and the fraction of g_trunc's squared norm removed.
    """
    if mode == "both":
        return g_trunc, torch.zeros((), device=g_trunc.device)
    if mode == "pcgrad_batch":
        dot = (g_trunc * g_full).sum()
        coef = torch.where(dot < 0, dot / g_full.pow(2).sum().clamp_min(1e-30), torch.zeros_like(dot))
    elif mode == "pcgrad_token":
        dot = (g_trunc * g_full).sum(-1, keepdim=True)
        coef = torch.where(dot < 0, dot / g_full.pow(2).sum(-1, keepdim=True).clamp_min(1e-30), torch.zeros_like(dot))
    else:
        raise ValueError(f"unknown encoder_grad_mode {mode!r}")
    out = g_trunc - coef * g_full
    removed = 1 - out.pow(2).sum() / g_trunc.pow(2).sum().clamp_min(1e-30)
    return out, removed


def force_fp32_quantizer(model) -> None:
    """Run `model.vq` (nearest-code distances, EMA updates) in fp32 even under bf16 autocast.

    bf16 distance matmuls flip near-tie code choices; the encoder/decoder still use autocast.
    Patches the instance in place, so it also applies to evaluation on the same model object.
    """
    vq = model.vq
    if getattr(vq, "_fp32_patched", False):
        return

    def _wrap(fn):
        def inner(z, *args, **kwargs):
            with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
                return fn(z.float(), *args, **kwargs)

        return inner

    vq.forward = _wrap(vq.forward)
    vq.z_to_idx = _wrap(vq.z_to_idx)
    vq._fp32_patched = True


def _amp_context(device: str, bf16: bool):
    if bf16 and str(device).startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def _online_vq_perplexity(model) -> tuple[float, float, float]:
    """Compute (mean_ppl, norm_ppl, l0_ppl) from VQ EMA cluster sizes."""
    vq = getattr(model, "vq", None)
    if vq is None or not hasattr(vq, "vqvae_vocab_sizes"):
        return 0.0, 0.0, 0.0
    ppls: list[float] = []
    norm_ppls: list[float] = []
    for i, vs in enumerate(vq.vqvae_vocab_sizes):
        ema_cs = getattr(vq, f"ema_cluster_size_{i}", None)
        if ema_cs is None:
            continue
        p = ema_cs.float().clamp_min(0)
        tot = p.sum()
        if tot <= 0:
            ppls.append(1.0)
            norm_ppls.append(1.0 / max(1, vs))
            continue
        p = p / tot
        nz = p > 0
        ent = -float((p[nz] * torch.log(p[nz])).sum().item())
        ppl_i = math.exp(ent)
        ppls.append(ppl_i)
        norm_ppls.append(ppl_i / max(1, vs))
    if not ppls:
        return 0.0, 0.0, 0.0
    return sum(ppls) / len(ppls), sum(norm_ppls) / len(norm_ppls), ppls[0]


@torch.no_grad()
def evaluate_vqvae(
    model,
    val_ids: torch.Tensor,
    batch_size: int = 256,
    ignore_index: int = -100,
    device: str = "cpu",
    bf16: bool = True,
) -> dict[str, float]:
    """Compute reconstruction loss, token accuracy, and exact-sequence match on `val_ids`."""
    was_training = model.training
    model.eval()
    loader = DataLoader(TensorDataset(val_ids), batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    exact_seqs = 0
    total_seqs = 0

    for (batch,) in loader:
        batch = batch.to(device=device, dtype=torch.long)
        with _amp_context(device, bf16):
            logits, vq_loss, _, _, _ = model(batch)
            recon_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                batch.reshape(-1),
                ignore_index=ignore_index,
            )
        total_loss += float(recon_loss + vq_loss) * batch.size(0)

        preds = logits.argmax(dim=-1)
        valid_mask = batch != ignore_index
        correct_tokens += int(((preds == batch) & valid_mask).sum().item())
        total_tokens += int(valid_mask.sum().item())
        seq_match = ((preds == batch) | ~valid_mask).all(dim=-1)
        exact_seqs += int(seq_match.sum().item())
        total_seqs += batch.size(0)

    if was_training:
        model.train()

    return {
        "val_loss": total_loss / max(1, total_seqs),
        "val_token_acc": correct_tokens / max(1, total_tokens),
        "val_exact_acc": exact_seqs / max(1, total_seqs),
    }


@torch.no_grad()
def evaluate_vqvae_prefix(
    model,
    val_ids: torch.Tensor,
    batch_size: int = 256,
    ignore_index: int = -100,
    device: str = "cpu",
    bf16: bool = True,
    cell_mask: torch.Tensor | None = None,
) -> dict[str, list[float]]:
    """Decode each cumulative prefix latent z_hat(k) and compute per-level accuracy."""
    was_training = model.training
    model.eval()
    loader = DataLoader(TensorDataset(val_ids), batch_size=batch_size, shuffle=False)
    num_levels = len(model.vq.levels)
    correct_tokens = [0] * num_levels
    correct_cells = [0] * num_levels
    exact_seqs = [0] * num_levels
    total_tokens = 0
    total_cells = 0
    total_seqs = 0

    mask_dev = cell_mask.to(device=device, dtype=torch.bool) if cell_mask is not None else None

    for (batch,) in loader:
        batch = batch.to(device=device, dtype=torch.long)
        valid_mask = batch != ignore_index
        if mask_dev is not None:
            cell_valid = valid_mask & mask_dev.unsqueeze(0)
        else:
            cell_valid = valid_mask

        with _amp_context(device, bf16):
            z = model._encode_pre_quant(batch)
        _, z_hats = model.vq.z_to_idx(z, return_zhats=True)

        total_tokens += int(valid_mask.sum().item())
        total_cells += int(cell_valid.sum().item())
        total_seqs += batch.size(0)

        for k, z_hat_k in enumerate(z_hats):
            with _amp_context(device, bf16):
                logits = model.decoder(z_hat_k)
            preds = logits.argmax(dim=-1)
            correct_tokens[k] += int(((preds == batch) & valid_mask).sum().item())
            correct_cells[k] += int(((preds == batch) & cell_valid).sum().item())
            exact_seqs[k] += int(((preds == batch) | ~valid_mask).all(dim=-1).sum().item())

    if was_training:
        model.train()

    return {
        "prefix_cell_acc": [c / max(1, total_cells) for c in correct_cells],
        "prefix_token_acc": [c / max(1, total_tokens) for c in correct_tokens],
        "prefix_exact_acc": [c / max(1, total_seqs) for c in exact_seqs],
    }


class _EvalLog:
    """Periodic mid-training evaluation rows (one per eval) appended to <save_path stem>_evals.csv."""

    def __init__(self, cfg, num_levels: int, seq_len: int, resume_step: int | None = None):
        sp = Path(cfg.save_path)
        self.path = sp.with_name(f"{sp.stem}_evals.csv")
        self.seq_len = seq_len
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = ("step,epoch,exact,token_acc,wrong_tokens_per_board,"
                  + ",".join(f"cell_L{k:02d}" for k in range(num_levels)))
        if resume_step is not None and self.path.exists():
            lines = self.path.read_text().splitlines()
            keep = [lines[0]] + [ln for ln in lines[1:] if int(ln.split(",", 1)[0]) < resume_step]
            self.path.write_text("\n".join(keep) + "\n")
        else:
            self.path.write_text(header + "\n")

    def run(self, model, val_ids, cfg, step, epoch, cell_mask) -> None:
        m = evaluate_vqvae_prefix(model, val_ids, batch_size=cfg.batch_size, ignore_index=cfg.ignore_index,
                                  device=cfg.device, bf16=cfg.bf16, cell_mask=cell_mask)
        tok = m["prefix_token_acc"][-1]
        with self.path.open("a") as f:
            f.write(f"{step},{epoch},{m['prefix_exact_acc'][-1]:.6f},{tok:.8f},{(1 - tok) * self.seq_len:.5f},"
                    + ",".join(f"{c:.5f}" for c in m["prefix_cell_acc"]) + "\n")


class _Probe:
    """Drift probe for exact-match troughs, on a fixed set of val boards in eval mode.

    Each call decodes the boards and compares against the previous call: how far the encoder output z,
    the code assignments (per level), the codebooks (per level), and the encoder / decoder weights moved.
    Two cross-decodes split a change in errors between its two possible sources:
      lam_newdec_oldlat: wrong tokens per board, current decoder on the previous call's z_hat
                         (only the decoder changed)
      lam_olddec_newlat: previous call's decoder on the current z_hat (only the latents changed)
    Margin = correct-token logit minus the best other logit, over all tokens.
    """

    def __init__(self, cfg, model, val_ids: torch.Tensor, num_levels: int):
        sp = Path(cfg.save_path)
        self.path = sp.with_name(f"{sp.stem}_probe.csv")
        self.cfg = cfg
        self.val = val_ids.to(cfg.device, dtype=torch.long)
        self.num_levels = num_levels
        self.levels = list(model.vq.levels)
        self.prev = None
        cols = ["step", "epoch", "exact", "lam", "lam_newdec_oldlat", "lam_olddec_newlat",
                "frac_margin_lt0", "frac_margin_lt2", "frac_margin_lt5", "median_margin",
                "resid_all", "resid_wrong", "z_drift", "zhat_drift", "enc_drift", "dec_drift",
                "changed_L11", "wrong_at_changed_L11"]
        cols += [f"chg_L{k:02d}" for k in range(num_levels)] + [f"cb_L{k:02d}" for k in range(num_levels)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(",".join(cols) + "\n")

    @staticmethod
    def _flat(params) -> torch.Tensor:
        return torch.cat([p.detach().float().reshape(-1) for p in params])

    def _decode(self, decoder, zh: torch.Tensor) -> torch.Tensor:
        with _amp_context(self.cfg.device, self.cfg.bf16):
            return decoder(zh).float()

    @torch.no_grad()
    def run(self, model, step: int, epoch: int) -> None:
        import copy

        was_training = model.training
        model.eval()
        bs = 250
        zs, zhs, idxs, wrong, margins = [], [], [], [], []
        for i in range(0, len(self.val), bs):
            x = self.val[i:i + bs]
            with _amp_context(self.cfg.device, self.cfg.bf16):
                z = model._encode_pre_quant(x)
            z = z.float()
            idx, z_hats = model.vq.z_to_idx(z, return_zhats=True)
            zh = z_hats[-1]
            logits = self._decode(model.decoder, zh)
            correct = logits.gather(-1, x.unsqueeze(-1)).squeeze(-1)
            other = logits.scatter(-1, x.unsqueeze(-1), float("-inf")).amax(-1)
            zs.append(z); zhs.append(zh); idxs.append(idx)
            margins.append(correct - other)
            wrong.append(logits.argmax(-1) != x)
        z, zh, idx = torch.cat(zs), torch.cat(zhs), torch.cat(idxs)
        wrong, margin = torch.cat(wrong), torch.cat(margins)
        n = len(self.val)
        resid = (z - zh).norm(dim=-1)
        dec_params = list(model.decoder.parameters())
        dec_ids = {id(p) for p in dec_params} | {id(p) for p in model.vq.parameters()}
        enc_vec = self._flat([p for p in model.parameters() if id(p) not in dec_ids])
        dec_vec = self._flat(dec_params)
        cbs = [e.weight.detach().float().clone() for e in model.vq.embeddings]
        row = {
            "exact": float((~wrong).all(-1).float().mean()),
            "lam": float(wrong.sum()) / n,
            "frac_margin_lt0": float((margin < 0).float().mean()),
            "frac_margin_lt2": float((margin < 2).float().mean()),
            "frac_margin_lt5": float((margin < 5).float().mean()),
            "median_margin": float(margin.median()),
            "resid_all": float(resid.mean()),
            "resid_wrong": float(resid[wrong].mean()) if wrong.any() else float("nan"),
        }
        nan = float("nan")
        p = self.prev
        if p is not None:
            # Cross-decodes: decoder from one probe, latents from the other.
            lam_nd = lam_od = 0
            for i in range(0, n, bs):
                x = self.val[i:i + bs]
                lam_nd += int((self._decode(model.decoder, p["zh"][i:i + bs]).argmax(-1) != x).sum())
                lam_od += int((self._decode(p["decoder"], zh[i:i + bs]).argmax(-1) != x).sum())
            L = self.levels[-1]
            changed_last = idx[:, -L:] != p["idx"][:, -L:]
            row.update(
                lam_newdec_oldlat=lam_nd / n,
                lam_olddec_newlat=lam_od / n,
                z_drift=float((z - p["z"]).norm() / p["z"].norm()),
                zhat_drift=float((zh - p["zh"]).norm() / p["zh"].norm()),
                enc_drift=float((enc_vec - p["enc"]).norm() / p["enc"].norm()),
                dec_drift=float((dec_vec - p["dec"]).norm() / p["dec"].norm()),
                changed_L11=float(changed_last.float().mean()),
                wrong_at_changed_L11=float(changed_last[wrong].float().mean()) if wrong.any() else nan,
            )
            off = 0
            for k, lv in enumerate(self.levels):
                row[f"chg_L{k:02d}"] = float((idx[:, off:off + lv] != p["idx"][:, off:off + lv]).float().mean())
                row[f"cb_L{k:02d}"] = float((cbs[k] - p["cbs"][k]).norm() / p["cbs"][k].norm())
                off += lv
        decoder_copy = copy.deepcopy(model.decoder).eval()
        self.prev = {"z": z, "zh": zh, "idx": idx, "enc": enc_vec, "dec": dec_vec, "cbs": cbs,
                     "decoder": decoder_copy}
        cols = self.path.read_text().splitlines()[0].split(",")
        vals = [str(step), str(epoch)] + [f"{row.get(c, nan):.6g}" for c in cols[2:]]
        with self.path.open("a") as f:
            f.write(",".join(vals) + "\n")
        if was_training:
            model.train()


class _StepLog:
    """Buffers per-step metrics on the GPU and appends them to a CSV at each flush (one row per step)."""

    def __init__(self, cfg, num_levels: int, resume_step: int | None = None):
        path = cfg.step_log_path
        if path is None and cfg.save_path is not None:
            sp = Path(cfg.save_path)
            path = sp.with_name(f"{sp.stem}_steps.csv")
        self.path = Path(path) if path is not None else None
        self.num_levels = num_levels
        self.rows: list[tuple] = []
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = ("step,epoch,kept_levels,recon,vq,aux," + ",".join(f"ppl_L{k:02d}" for k in range(num_levels))
                  + ",gn_enc,gn_dec,gn_vq,gn_total"  # gradient norms before clipping
                  + ",ce_trunc,proj_removed"  # two-path modes: truncated-prefix CE, share of its z-gradient removed
                  + ",sel_fixed,sel_risk,hinge")  # last_select: reassigned and at-risk cells per board, margin loss
        if resume_step is not None and self.path.exists():
            # Drop rows written after the checkpoint we resume from (they will be re-run).
            lines = self.path.read_text().splitlines()
            keep = [lines[0]] + [ln for ln in lines[1:] if int(ln.split(",", 1)[0]) <= resume_step]
            self.path.write_text("\n".join(keep) + "\n")
        else:
            self.path.write_text(header + "\n")

    def add(self, step, epoch, kept, recon, vq, aux, ppl, gnorms=None, extra=None) -> None:
        nan = torch.tensor(float("nan"), device=recon.device)
        vals = torch.stack([recon.detach().float(), vq.detach().float(),
                            aux.detach().float() if aux is not None else nan])
        gn = gnorms.detach().float() if gnorms is not None else torch.full((4,), float("nan"), device=recon.device)
        ex = torch.full((5,), float("nan"), device=recon.device)
        if extra is not None:
            for k, t in extra.items():
                ex[k] = t.detach().float() if torch.is_tensor(t) else float(t)
        gn = torch.cat([gn, ex])
        self.rows.append((step, epoch, kept, vals, ppl.detach().float() if ppl is not None else None, gn))

    def flush(self) -> list[float]:
        """Write buffered rows; return the mean per-level perplexity over them."""
        if not self.rows:
            return []
        vals = torch.stack([r[3] for r in self.rows]).cpu()
        gns = torch.stack([r[5] for r in self.rows]).cpu().tolist()
        ppls = [r[4] for r in self.rows]
        P = torch.stack(ppls).cpu() if all(p is not None for p in ppls) else torch.full((len(self.rows), self.num_levels), float("nan"))
        if self.path is not None:
            with self.path.open("a") as f:
                for (step, epoch, kept, *_), v, p, g in zip(self.rows, vals.tolist(), P.tolist(), gns):
                    f.write(f"{step},{epoch},{kept}," + ",".join(f"{x:.6g}" for x in v) + ","
                            + ",".join(f"{x:.4f}" for x in p) + "," + ",".join(f"{x:.6g}" for x in g) + "\n")
        self.rows = []
        return P.mean(0).tolist()


def _get_quant_state(model) -> dict[str, Any]:
    """Quantizer counters that are not in the state dict (non-persistent buffers / attributes)."""
    vq = model.vq
    state: dict[str, Any] = {"fd_step": int(vq._fd_step.item())}
    if hasattr(vq, "_qx_step"):
        state.update(
            qx_step=int(vq._qx_step),
            qx_initialized=bool(vq._qx_initialized.item()),
            qx_last_revived=int(vq._qx_last_revived),
        )
    return state


def _set_quant_state(model, state: dict[str, Any]) -> None:
    vq = model.vq
    vq._fd_step.fill_(int(state["fd_step"]))
    if "qx_step" in state:
        if not hasattr(vq, "_qx_step"):
            raise RuntimeError("checkpoint has quant_ext state but quant_ext is not enabled (--emeans / --level-sup-n)")
        vq._qx_step = int(state["qx_step"])
        vq._qx_initialized.fill_(bool(state["qx_initialized"]))
        vq._qx_last_revived = int(state["qx_last_revived"])


def train_vqvae(
    train_ids: torch.Tensor,
    val_ids: torch.Tensor | None,
    vqvae_config: dict[str, Any],
    train_config: VQVAETokenizerTrainConfig | None = None,
    cell_mask: torch.Tensor | None = None,
):
    """Train a multiscale VQ-VAE tokenizer on integer token sequences `(N, context_length)`."""
    cfg = train_config or VQVAETokenizerTrainConfig()
    torch.manual_seed(cfg.seed)

    model = build_vqvae(vqvae_config).to(cfg.device)
    if cfg.init_from is not None:
        ckpt = torch.load(cfg.init_from, map_location=cfg.device, weights_only=True)
        src_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(src_state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys when loading {cfg.init_from}: {unexpected}")
        if "decoder.wpe.weight" in missing and getattr(model.decoder, "wpe", None) is not None:
            torch.nn.init.zeros_(model.decoder.wpe.weight)
        elif missing:
            raise RuntimeError(f"Unexpected missing keys when loading {cfg.init_from}: {missing}")
    model.train()

    loader = DataLoader(
        TensorDataset(train_ids),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps = max(1, cfg.epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    use_ext = cfg.emeans or cfg.level_sup_n > 0
    if use_ext:
        from approaches.ncm.quant_ext import install_quant_ext

        install_quant_ext(
            model,
            emeans=cfg.emeans,
            alpha0=cfg.emeans_alpha0,
            tau=cfg.emeans_tau,
            revive_every=cfg.emeans_revive_every,
            total_steps=total_steps,
            level_sup_n=cfg.level_sup_n,
        )
    if cfg.fp32_quantizer:  # after install_quant_ext so it wraps the extended forward
        force_fp32_quantizer(model)
    if cfg.full_recon_weight != 1.0 and not use_ext:
        raise ValueError("full_recon_weight needs quant_ext (emeans or level_sup_n > 0) to tell full from fine-drop steps")
    num_levels = len(model.vq.levels)
    two_path = cfg.encoder_grad_mode != "stock"
    if two_path:
        if cfg.encoder_grad_mode not in ("both", "pcgrad_batch", "pcgrad_token"):
            raise ValueError(f"unknown encoder_grad_mode {cfg.encoder_grad_mode!r}")
        if not use_ext:
            raise ValueError("encoder_grad_mode needs quant_ext (--emeans or --level-sup-n)")
        model.vq._qx_both = True
    sel_stats: dict[str, torch.Tensor] = {}
    if cfg.last_select:
        if not use_ext:
            raise ValueError("last_select needs quant_ext (--emeans or --level-sup-n)")
        vqm = model.vq
        n_lv = len(vqm.levels)

        @torch.no_grad()
        def _last_select(zh_prev, dist, idx):
            x = sel_stats["x"]
            d = dist.clamp_min(0).sqrt()
            top2 = d.topk(2, dim=-1, largest=False)
            a, b = top2.indices[..., 0], top2.indices[..., 1]
            gap = top2.values[..., 1] - top2.values[..., 0]
            band = torch.quantile(gap.flatten()[: 1 << 24].float(), cfg.last_select_near_frac)

            def pred(codes):
                with _amp_context(cfg.device, cfg.bf16):
                    zq = vqm._apply_quant_resi(vqm.embeddings[-1](codes), n_lv - 1)
                    return model.decoder(zh_prev + zq).argmax(-1)

            dec_was = model.decoder.training
            model.decoder.eval()
            wrong = pred(a) != x
            near = gap < band
            pb = pred(torch.where(wrong | near, b, a))
            model.decoder.train(dec_was)
            fix = wrong & (pb == x)
            risk = near & ~wrong & (pb != x)
            new_idx = torch.where(fix, b, a)
            sel_stats["fixed"] = fix.sum() / x.shape[0]
            sel_stats["risk"] = risk.sum() / x.shape[0]
            return (new_idx if cfg.last_select_reassign else a), (fix | risk, new_idx, torch.where(fix, a, b), band)

        vqm._qx_last_select = _last_select

    def _add_select(loss, extra):
        """Add the last-level margin term (if active this step) and its stats."""
        if not cfg.last_select or model.vq._qx_hinge is None:
            return loss, extra
        extra = {**(extra or {}), 2: sel_stats["fixed"], 3: sel_stats["risk"], 4: model.vq._qx_hinge}
        return loss + cfg.last_select_weight * model.vq._qx_hinge, extra

    best_exact = -1.0
    history: list[dict[str, float]] = []
    step = 0
    start_epoch = 1
    if cfg.resume_from is not None:
        ckpt = torch.load(cfg.resume_from, map_location=cfg.device, weights_only=True)
        if "resume" not in ckpt:
            raise RuntimeError(f"{cfg.resume_from} has no resume state (only per-epoch checkpoints do)")
        model.load_state_dict(ckpt["model"], strict=True)
        r = ckpt["resume"]
        if int(r["total_steps"]) != total_steps:
            raise RuntimeError(
                f"total_steps mismatch on resume: checkpoint {r['total_steps']} vs now {total_steps} "
                "(epochs / batch size / dataset must match the original run)"
            )
        optimizer.load_state_dict(r["optimizer"])
        scheduler.load_state_dict(r["scheduler"])
        step = int(r["step"])
        start_epoch = int(r["epoch"]) + 1
        best_exact = float(r["best_exact"])
        history = list(r["history"])
        _set_quant_state(model, r["quant_state"])
        torch.set_rng_state(r["rng_cpu"].cpu())
        if torch.cuda.is_available() and r.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in r["rng_cuda"]])
        print(f"Resumed from {cfg.resume_from}: epoch {start_epoch - 1} done, step {step}/{total_steps}", flush=True)
        if cfg.reseed is not None:
            torch.manual_seed(cfg.reseed)  # seeds the CPU and all CUDA generators
            print(f"Re-seeded RNG with {cfg.reseed} after resume", flush=True)

    step_log = _StepLog(cfg, num_levels, resume_step=step if cfg.resume_from is not None else None) if use_ext else None
    eval_log = None
    if cfg.mid_eval_every > 0 and cfg.save_path is not None and val_ids is not None and len(val_ids) > 0:
        mid_val = val_ids[: cfg.mid_eval_boards]
        eval_log = _EvalLog(cfg, num_levels, mid_val.shape[1],
                            resume_step=step if cfg.resume_from is not None else None)
        eval_log.run(model, mid_val, cfg, step, start_epoch - 1, cell_mask)  # starting point
    probe = None
    if cfg.probe_every > 0 and cfg.save_path is not None and val_ids is not None and len(val_ids) > 0:
        probe = _Probe(cfg, model, val_ids[: cfg.probe_boards], num_levels)
        probe.run(model, step, start_epoch - 1)
    dec_param_ids = {id(p) for p in model.decoder.parameters()}
    vq_param_ids = {id(p) for p in model.vq.parameters()}
    param_groups = {
        "enc": [p for p in model.parameters() if id(p) not in dec_param_ids and id(p) not in vq_param_ids],
        "dec": [p for p in model.decoder.parameters()],
        "vq": [p for p in model.vq.parameters()],
    }
    stop = False

    for epoch in range(start_epoch, cfg.epochs + 1):
        epoch_loss = 0.0
        n_items = 0
        for (batch,) in loader:
            batch = batch.to(device=cfg.device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            extra = None
            if cfg.last_select:
                sel_stats["x"] = batch
                model.vq._qx_hinge = None
            if two_path:
                # Encoder once; the quantizer and both decodes run on a detached copy of z so the two
                # reconstruction gradients on z can be read separately, adjusted, and sent through the encoder.
                with _amp_context(cfg.device, cfg.bf16):
                    z = model._encode_pre_quant(batch)
                z_leaf = z.detach().float().requires_grad_(True)
                _, vq_loss, _, global_util, _ = model.vq(z_leaf)
                a_full = model.vq._qx_zfull.requires_grad_(True)
                a_trunc = model.vq._qx_ztrunc.requires_grad_(True)
                with _amp_context(cfg.device, cfg.bf16):
                    logits = model.decoder(a_full)
                    V = logits.size(-1)
                    recon_loss = F.cross_entropy(logits.reshape(-1, V), batch.reshape(-1), ignore_index=cfg.ignore_index)
                    ce_trunc = F.cross_entropy(model.decoder(a_trunc).reshape(-1, V), batch.reshape(-1),
                                               ignore_index=cfg.ignore_index)
                    loss = (0.5 * cfg.recon_weight * cfg.full_recon_weight * recon_loss
                            + 0.5 * cfg.recon_weight * ce_trunc + cfg.vq_weight * vq_loss)
                    aux_loss = None
                    aux = model.vq._qx_aux
                    if aux:
                        aux_loss = torch.stack([
                            F.cross_entropy(model.decoder(z_k).reshape(-1, V), batch.reshape(-1),
                                            ignore_index=cfg.ignore_index)
                            for _, z_k in aux
                        ]).mean()
                        loss = loss + cfg.level_sup_weight * aux_loss
                        model.vq._qx_aux = []
                loss, extra = _add_select(loss, extra)
                loss.backward()
                g_full, g_trunc = a_full.grad.float(), a_trunc.grad.float()
                g_trunc, removed = _project_conflict(g_trunc, g_full, cfg.encoder_grad_mode)
                dz = g_full + g_trunc + (z_leaf.grad if z_leaf.grad is not None else 0)
                z.backward(dz.to(z.dtype))
                kept = num_levels
                extra = {**(extra or {}), 0: ce_trunc, 1: removed}
            else:
                with _amp_context(cfg.device, cfg.bf16):
                    logits, vq_loss, _, global_util, ppl = model(batch)
                    recon_loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        batch.reshape(-1),
                        ignore_index=cfg.ignore_index,
                    )
                    kept = int(getattr(model.vq, "_qx_kept_levels", num_levels)) if use_ext else num_levels
                    rw = cfg.recon_weight * (cfg.full_recon_weight if kept == num_levels else 1.0)
                    loss = rw * recon_loss + cfg.vq_weight * vq_loss
                    aux_loss = None
                    aux = getattr(model.vq, "_qx_aux", None) if use_ext else None
                    if aux:
                        aux_terms = [
                            F.cross_entropy(
                                model.decoder(z_k).reshape(-1, logits.size(-1)),
                                batch.reshape(-1),
                                ignore_index=cfg.ignore_index,
                            )
                            for _, z_k in aux
                        ]
                        aux_loss = torch.stack(aux_terms).mean()
                        loss = loss + cfg.level_sup_weight * aux_loss
                        model.vq._qx_aux = []
                loss, extra = _add_select(loss, extra)
                loss.backward()
            gnorms = None
            if step_log is not None:
                parts = []
                for ps in param_groups.values():
                    gs = [p.grad for p in ps if p.grad is not None]
                    parts.append(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in gs]))
                                 if gs else torch.zeros((), device=loss.device))
                parts = torch.stack(parts)
                gnorms = torch.cat([parts, parts.norm().unsqueeze(0)])
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            step += 1
            if step_log is not None:
                step_log.add(step, epoch, kept, recon_loss, vq_loss, aux_loss, model.vq._qx_batch_ppl, gnorms, extra)
            if eval_log is not None and step % cfg.mid_eval_every == 0:
                eval_log.run(model, mid_val, cfg, step, epoch, cell_mask)
            if probe is not None and step % cfg.probe_every == 0:
                probe.run(model, step, epoch)
            if cfg.stop_at_step > 0 and step >= cfg.stop_at_step:
                stop = True
            epoch_loss += float(loss.item()) * batch.size(0)
            n_items += batch.size(0)

            if cfg.log_every > 0 and step % cfg.log_every == 0:
                util_val = float(global_util.item()) if torch.is_tensor(global_util) else float(global_util)
                mean_ppl, norm_ppl, l0_ppl = _online_vq_perplexity(model)
                print(
                    f"epoch {epoch} step {step}/{total_steps} | "
                    f"loss={loss.item():.4f} recon={recon_loss.item():.4f} "
                    f"vq={vq_loss.item():.4f} util={util_val:.3f} "
                    f"ppl={mean_ppl:.2f} ({norm_ppl:.1%}, L0={l0_ppl:.2f})"
                    + (f" aux={aux_loss.item():.4f}" if aux_loss is not None else "")
                    + (f" revived={model.vq._qx_last_revived}" if cfg.emeans else ""),
                    flush=True,
                )
                if step_log is not None:
                    lv = step_log.flush()
                    print("  batch ppl/level (mean of last %d steps): %s" % (
                        cfg.log_every, " ".join(f"L{k:02d}={v:.1f}" for k, v in enumerate(lv))), flush=True)
            if stop:
                break
        if stop:
            print(f"Stopped at step {step} (stop_at_step); no end-of-epoch eval or checkpoint", flush=True)
            break

        mean_ppl, norm_ppl, l0_ppl = _online_vq_perplexity(model)
        metrics: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": epoch_loss / max(1, n_items),
            "ema_ppl": mean_ppl,
            "ema_norm_ppl": norm_ppl,
            "ema_l0_ppl": l0_ppl,
        }
        if val_ids is not None and len(val_ids) > 0:
            val_metrics = evaluate_vqvae(
                model,
                val_ids,
                batch_size=cfg.batch_size,
                ignore_index=cfg.ignore_index,
                device=cfg.device,
                bf16=cfg.bf16,
            )
            metrics.update(val_metrics)
            score = val_metrics["val_exact_acc"]
            if cfg.log_every > 0:
                print(
                    f"epoch {epoch}/{cfg.epochs} done | "
                    f"train_loss={metrics['train_loss']:.4f} "
                    f"val_loss={val_metrics['val_loss']:.4f} "
                    f"val_token_acc={val_metrics['val_token_acc']:.4f} "
                    f"val_exact_acc={val_metrics['val_exact_acc']:.4f}",
                    flush=True,
                )
            if cfg.prefix_eval:
                val_sub = (
                    val_ids[: cfg.prefix_eval_max_boards]
                    if cfg.prefix_eval_max_boards > 0
                    else val_ids
                )
                prefix_metrics = evaluate_vqvae_prefix(
                    model,
                    val_sub,
                    batch_size=cfg.batch_size,
                    ignore_index=cfg.ignore_index,
                    device=cfg.device,
                    bf16=cfg.bf16,
                    cell_mask=cell_mask,
                )
                metrics.update(prefix_metrics)
                if cfg.log_every > 0:
                    for k, lv in enumerate(model.vq.levels):
                        print(
                            f"  prefix L{k:02d} (len={lv}): "
                            f"cell_acc={prefix_metrics['prefix_cell_acc'][k]:.4f} "
                            f"token_acc={prefix_metrics['prefix_token_acc'][k]:.4f} "
                            f"exact_acc={prefix_metrics['prefix_exact_acc'][k]:.4f}",
                            flush=True,
                        )
        else:
            score = -metrics["train_loss"]

        history.append(metrics)

        if cfg.save_path is not None:
            save_path = Path(cfg.save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            is_best = score >= best_exact
            if is_best:
                best_exact = score
            payload = {
                "model": model.state_dict(),
                "vqvae_config": vqvae_config,
                "train_config": asdict(cfg)
                | {
                    "save_path": str(save_path),
                    "init_from": str(cfg.init_from) if cfg.init_from is not None else None,
                    "resume_from": str(cfg.resume_from) if cfg.resume_from is not None else None,
                },
                "metrics": metrics,
                "epoch": epoch,
            }
            # Every epoch: <stem>_epoch<N>.pt with full resume state (state is captured after
            # evaluation, so the next epoch's shuffle/dropout RNG draws match an uninterrupted run).
            # The best-by-score epoch also goes to save_path itself, weights only.
            resume_state = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "epoch": epoch,
                "total_steps": total_steps,
                "best_exact": best_exact,
                "history": history,
                "quant_state": _get_quant_state(model),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            torch.save(
                payload | {"resume": resume_state},
                save_path.with_name(f"{save_path.stem}_epoch{epoch}{save_path.suffix}"),
            )
            if is_best:
                torch.save(payload, save_path)

    if step_log is not None:
        step_log.flush()
    return model, history
