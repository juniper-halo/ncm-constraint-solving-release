"""NCM Stage 2: next-concept generator on a frozen multiscale VQ-VAE tokenizer.

Upstream ships the model (`third_party/ncm/models/next_concept.py`) and inference only; this module
adds what training needs:

- `NCMGenerator`: upstream `NextConceptTransformer` with the flex-attention mask length fixed for
  `query_level0` (upstream uses P + L - levels[0]; the sequence is P + L), and an optional
  variable-length FlashAttention path for training (`use_varlen_attention`, see `VarlenLayout`).
- `build_inputs`: the teacher-forced input, validated against upstream's released 9x9 checkpoints:
  [encoder.wte(prefix) ; l0_queries ; vq.idx_to_ncm_input(codes)].
- `corrupt_codes`: input corruption (paper Sec. 3.4): input codes replaced by uniform codes of the
  same level, at a rate that falls linearly from coarse to fine levels; targets stay clean.
- `position_weights` / `ncm_loss`: Eq. 10 level weights, w_k = l_k^-alpha / sum_j l_j^(1-alpha).
- `generate_tokens`: upstream `generate()` (hard or soft decisions) then the tokenizer's decoder.
- `BoardTask`: maps token sequences to cells and counts constraint violations, for 9x9 Sudoku and
  Samurai Sudoku.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from approaches.ncm.vqvae_train import _ensure_ncm_on_path

_ensure_ncm_on_path()
from models.common import apply_rotary_emb  # type: ignore[import-not-found]
from models.next_concept import NextConceptTransformer  # type: ignore[import-not-found]


class VarlenLayout:
    """The block-diagonal mask as variable-length sequences, so attention needs no mask at all.

    Per board: sequence 0 is the prefix (queries and keys = prefix). Sequence k+1 holds level k's
    queries, and its keys/values are [prefix ; level k] gathered with `kv_idx`. The queries stay in
    their original order, so only K/V are copied (P * K extra rows per board)."""

    def __init__(self, prefix_len: int, levels: list[int], device):
        P = prefix_len
        q_lens, k_lens, idx = [P], [P], [torch.arange(P)]
        off = P
        for lv in levels:
            q_lens.append(lv)
            k_lens.append(P + lv)
            idx += [torch.arange(P), torch.arange(off, off + lv)]
            off += lv
        self.T, self.P = off, P
        self.a_lens, self.max_a, self.L = [P, *levels], max(P, *levels), off - P
        self.kv_idx = torch.cat(idx).to(device)
        self.Tk = int(self.kv_idx.numel())
        self.q_lens, self.k_lens = q_lens, k_lens
        self.max_q, self.max_k = max(q_lens), max(k_lens)
        self.device = device
        self._cu: dict[int, Any] = {}

    def cu(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch not in self._cu:

            def cum(lens):
                c = torch.tensor([0] + lens * batch, dtype=torch.int64).cumsum(0)
                return c.to(torch.int32).to(self.device)

            self._cu[batch] = (cum(self.q_lens), cum(self.k_lens))
        return self._cu[batch]

    def split_cu(self, batch: int) -> torch.Tensor:
        """cu_seqlens for split attention's part A: [prefix, level 0, ..., level K-1] per board."""
        if -batch not in self._cu:
            self._cu[-batch] = _split_cu(self.a_lens, batch, self.device)
        return self._cu[-batch]

    def allowed(self) -> torch.Tensor:
        """(T, T) bool matrix of the (query, key) pairs this layout attends to (for tests)."""
        out = torch.zeros(self.T, self.T, dtype=torch.bool)
        kv = self.kv_idx.cpu()
        q0 = k0 = 0
        for ql, kl in zip(self.q_lens, self.k_lens):
            out[torch.arange(q0, q0 + ql)[:, None], kv[k0 : k0 + kl][None, :]] = True
            q0, k0 = q0 + ql, k0 + kl
        return out


def _split_cu(lens: list[int], batch: int, device) -> torch.Tensor:
    c = torch.tensor([0] + lens * batch, dtype=torch.int64).cumsum(0)
    return c.to(torch.int32).to(device)


def _merge_levels_torch(oA, lseA, oB, lseB, P):
    """Reference merge (any head count): level rows of oA / lseA <- exact softmax over A and B."""
    B, T, H, _ = oA.shape
    la = lseA.view(H, B, T)[:, :, P:].permute(1, 0, 2)  # (B, H, L)
    lse_l = torch.logaddexp(la, lseB)
    wA = torch.exp(la - lse_l).permute(0, 2, 1).unsqueeze(-1)  # (B, L, H, 1)
    wB = torch.exp(lseB - lse_l).permute(0, 2, 1).unsqueeze(-1)
    oA[:, P:] = (wA * oA[:, P:].float() + wB * oB.float()).to(oA.dtype)
    lseA.view(H, B, T)[:, :, P:] = lse_l.permute(1, 0, 2)


_merge_kernel = None


def _get_merge_kernel():
    global _merge_kernel
    if _merge_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def merge(oA, lseA, oB, lseB, T, L, P, BT, H: tl.constexpr, HD: tl.constexpr):
            # one program per (board b, level row l): all heads, in place on oA / lseA
            r = tl.program_id(0)
            b, l = r // L, r % L
            t = P + l
            h = tl.arange(0, H)
            d = tl.arange(0, HD)
            la = tl.load(lseA + h * BT + b * T + t)
            lb = tl.load(lseB + (b * H + h) * L + l)
            m = tl.maximum(la, lb)
            ea, eb = tl.exp(la - m), tl.exp(lb - m)
            wa, wb = ea / (ea + eb), eb / (ea + eb)
            pa = oA + ((b * T + t) * H + h[:, None]) * HD + d[None, :]
            pb = oB + ((b * L + l) * H + h[:, None]) * HD + d[None, :]
            o = wa[:, None] * tl.load(pa).to(tl.float32) + wb[:, None] * tl.load(pb).to(tl.float32)
            tl.store(pa, o.to(oA.dtype.element_ty))
            tl.store(lseA + h * BT + b * T + t, m + tl.log(ea + eb))

        _merge_kernel = merge
    return _merge_kernel


def _merge_levels(oA, lseA, oB, lseB, P):
    """oA (B, T, H, hd) and lseA (H, B*T) from part A, oB (B, L, H, hd) and lseB (B, H, L) from
    part B, all contiguous. Overwrites the level rows of oA / lseA with the merged attention."""
    B, T, H, hd = oA.shape
    if H & (H - 1) or hd & (hd - 1):
        return _merge_levels_torch(oA, lseA, oB, lseB, P)
    L = T - P
    _get_merge_kernel()[(B * L,)](oA, lseA, oB, lseB, T, L, P, B * T, H=H, HD=hd)


@torch.library.custom_op("ncm::split_attn", mutates_args={})
def split_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_a: torch.Tensor,
    max_a: int,
    P: int,
    backend: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-diagonal NCM attention without copying the prefix K/V per level.

    q, k, v: (B, T, H, hd) contiguous, T = P + L. Part A: varlen over [prefix, level 0, ...,
    level K-1] sequences (prefix rows are final here). Part B: level queries against the prefix
    keys, as batched (strided, no copies) flash attention. Level rows merge A and B exactly with
    their log-sum-exps, in place. Returns out (B, T, H, hd) and the merged lse (H, B*T) fp32."""
    B, T, H, hd = q.shape
    L = T - P
    oA, lseA, _ = torch.ops.torch_attn._varlen_attn(
        q.view(B * T, H, hd),
        k.view(B * T, H, hd),
        v.view(B * T, H, hd),
        cu_a,
        cu_a,
        max_a,
        max_a,
        backend=backend,
    )
    oB, lseB, _, _, _ = torch.ops.aten._flash_attention_forward(
        q[:, P:], k[:, :P], v[:, :P], None, None, L, P, 0.0, False, False
    )
    oA, lseA = oA.view(B, T, H, hd), lseA.float().contiguous()
    _merge_levels(oA, lseA, oB.contiguous(), lseB.float().contiguous(), P)
    return oA, lseA


@split_attn.register_fake
def _split_attn_fake(q, k, v, cu_a, max_a, P, backend):
    B, T, H, _ = q.shape
    return torch.empty_like(q), q.new_empty((H, B * T), dtype=torch.float32)


def _split_attn_setup(ctx, inputs, output):
    q, k, v, cu_a, max_a, P, backend = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, cu_a, out, lse)
    ctx.max_a, ctx.P, ctx.backend = max_a, P, backend
    ctx.mark_non_differentiable(lse)


def _split_attn_backward(ctx, dout, dlse):
    """Each part's standard backward with the merged out and lse gives that part's share of
    the gradient of the full softmax (as in ring attention); the shares add up."""
    q, k, v, cu_a, out, lse = ctx.saved_tensors
    P, backend = ctx.P, ctx.backend
    B, T, H, hd = q.shape
    L = T - P
    rng = torch.zeros(2, dtype=torch.uint64, device=q.device)
    unused = torch.empty((), dtype=torch.uint64, device=q.device)
    dout = dout.contiguous()
    dq, dk, dv = torch.ops.torch_attn._varlen_attn_backward(
        dout.view(B * T, H, hd),
        q.view(B * T, H, hd),
        k.view(B * T, H, hd),
        v.view(B * T, H, hd),
        out.view(B * T, H, hd),
        lse,
        cu_a,
        cu_a,
        ctx.max_a,
        ctx.max_a,
        False,
        rng,
        None,
        None,
        backend,
    )
    lseB = lse.view(H, B, T)[:, :, P:].permute(1, 0, 2).contiguous()  # (B, H, L)
    dqB, dkB, dvB = torch.ops.aten._flash_attention_backward(
        dout[:, P:],
        q[:, P:],
        k[:, :P],
        v[:, :P],
        out[:, P:],
        lseB,
        None,
        None,
        L,
        P,
        0.0,
        False,
        rng,
        unused,
    )
    dq, dk, dv = dq.view(B, T, H, hd), dk.view(B, T, H, hd), dv.view(B, T, H, hd)
    dq[:, P:] += dqB
    dk[:, :P] += dkB
    dv[:, :P] += dvB
    return dq, dk, dv, None, None, None, None


split_attn.register_autograd(_split_attn_backward, setup_context=_split_attn_setup)


def _split_attention(attn, x: torch.Tensor, rope, layout: VarlenLayout, backend: int):
    """Upstream SelfAttention.forward (no cache) with the core replaced by `split_attn`."""
    B, T, C = x.size()
    H, hd = attn.n_head, C // attn.n_head
    q, k, v = attn.c_attn(x).split([attn.n_embd, attn._kv_dim, attn._kv_dim], dim=2)
    q = q.view(B, T, H, hd).transpose(1, 2)
    k = k.view(B, T, attn.n_kv_head, hd).transpose(1, 2)
    v = v.view(B, T, attn.n_kv_head, hd)
    if attn.n_kv_head != H:
        k = k.repeat_interleave(H // attn.n_kv_head, dim=1)
        v = v.repeat_interleave(H // attn.n_kv_head, dim=2)
    if attn.use_qk_norm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    cos, sin = rope
    q, k = apply_rotary_emb(q, cos[:T], sin[:T]), apply_rotary_emb(k, cos[:T], sin[:T])
    dt = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    q = q.transpose(1, 2).to(dt).contiguous()
    k = k.transpose(1, 2).to(dt).contiguous()
    v = v.to(dt).contiguous()
    y, _ = split_attn(q, k, v, layout.split_cu(B), layout.max_a, layout.P, backend)
    y = y.reshape(B, T, C).to(x.dtype if x.dtype in (torch.float16, torch.bfloat16) else y.dtype)
    return attn.resid_dropout(attn.c_proj(y))


def _varlen_attention(attn, x: torch.Tensor, rope, layout: VarlenLayout) -> torch.Tensor:
    """Upstream SelfAttention.forward (no cache) with the attention core replaced by varlen_attn."""
    from torch.nn.attention.varlen import varlen_attn

    B, T, C = x.size()
    H, hd = attn.n_head, C // attn.n_head
    q, k, v = attn.c_attn(x).split([attn.n_embd, attn._kv_dim, attn._kv_dim], dim=2)
    q = q.view(B, T, H, hd).transpose(1, 2)
    k = k.view(B, T, attn.n_kv_head, hd).transpose(1, 2)
    v = v.view(B, T, attn.n_kv_head, hd).transpose(1, 2)
    if attn.n_kv_head != H:
        k = k.repeat_interleave(H // attn.n_kv_head, dim=1)
        v = v.repeat_interleave(H // attn.n_kv_head, dim=1)
    if attn.use_qk_norm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    cos, sin = rope
    q, k = apply_rotary_emb(q, cos[:T], sin[:T]), apply_rotary_emb(k, cos[:T], sin[:T])
    dt = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    q = q.transpose(1, 2).to(dt).reshape(B * T, H, hd)
    k = k.transpose(1, 2).to(dt).index_select(1, layout.kv_idx).reshape(B * layout.Tk, H, hd)
    v = v.transpose(1, 2).to(dt).index_select(1, layout.kv_idx).reshape(B * layout.Tk, H, hd)
    cu_q, cu_k = layout.cu(B)
    y = varlen_attn(q, k, v, cu_q, cu_k, layout.max_q, layout.max_k)
    y = y.reshape(B, T, C).to(x.dtype if x.dtype in (torch.float16, torch.bfloat16) else y.dtype)
    return attn.resid_dropout(attn.c_proj(y))


class NCMGenerator(NextConceptTransformer):
    """NextConceptTransformer with the flex block mask sized to the real sequence length, and an
    optional varlen-FlashAttention training forward (CUDA only; generate() keeps upstream's path)."""

    # Persistent buffers upstream derives from the levels (the dense mask is 157 MB at the Samurai
    # shape); __init__ rebuilds them, so checkpoints leave them out.
    DERIVED_KEYS = ("attn_mask_for_masking", "lvl_1L")

    def __init__(self, vqvae_local, config, init_weights: bool = True):
        if not bool(getattr(config, "query_level0", False)):
            raise ValueError(
                "NCMGenerator expects query_level0=True (level 0 from learned queries)"
            )
        if bool(getattr(config, "contextual_prefix", False)) or getattr(
            config, "ctx_encoder", None
        ):
            raise ValueError("NCMGenerator supports the raw-token prefix only")
        super().__init__(vqvae_local, config)
        self.use_varlen = bool(getattr(config, "use_varlen_attention", False))
        self.varlen_split = bool(getattr(config, "varlen_split", False))
        self.varlen_backend = str(getattr(config, "varlen_backend", "flash"))
        if self.use_varlen:
            if getattr(config, "attn_pattern", "block_diagonal") != "block_diagonal":
                raise ValueError("varlen attention implements the block_diagonal pattern only")
            if not self.use_rope or self.predict_level0:
                raise ValueError("varlen attention expects use_rope and no predict_level0")
            for b in self.transformer.blocks:
                if b.parallel_block or b.normformer or b.use_layerscale or b.use_rezero:
                    raise ValueError("varlen attention supports the plain pre-norm block only")
        self._varlen_layouts: dict[str, VarlenLayout] = {}
        if init_weights:
            # Upstream never applies Transformer._init_weights, so wle starts at N(0, 1); use the
            # GPT-2 init (std 0.02) for Linear/Embedding, then upstream's l0_queries init again.
            self.apply(self._init_weights)
            torch.nn.init.trunc_normal_(self.l0_queries, mean=0.0, std=(1 / config.n_embd) ** 0.5)

    def forward(self, x, prefix_ids=None, prefix_pad_mask=None):
        """Upstream forward for the raw-token prefix path, with the level embedding added out of
        place: upstream's `x += wle` keeps the residual stream in bf16 under autocast."""
        z_prefix = x[:, : self.prefix_len, :]
        x_target = x[:, self.prefix_len :, :]
        prefix_emb = self.transformer.wte(z_prefix)
        h = self.transformer.wte(x_target)
        if not self.use_rope:
            prefix_emb = prefix_emb + self.wpe(self.wp_prefix)
            h = h + self.wpe(self.wp_1L)
        if self.config.use_level_encoding:
            h = h + self.transformer.wle(self.lvl_1L)
        return self._run_stack(prefix_emb, h, prefix_pad_mask)

    def _run_stack(self, prefix_emb, x, prefix_pad_mask=None):
        if not (self.use_varlen and x.is_cuda and prefix_pad_mask is None):
            return super()._run_stack(prefix_emb, x, prefix_pad_mask)
        h = torch.cat([prefix_emb, x], dim=1)
        key = str(h.device)
        if key not in self._varlen_layouts:
            self._varlen_layouts[key] = VarlenLayout(self.prefix_len, list(self.levels), h.device)
        layout = self._varlen_layouts[key]
        rope = (self.rope_cos, self.rope_sin)
        from torch.nn.attention import varlen as _vl

        backend = (
            _vl._CUDNN_ATTENTION_BACKEND
            if self.varlen_backend == "cudnn"
            else _vl._FLASH_ATTENTION_BACKEND
        )
        for block in self.transformer.blocks:
            if self.varlen_split:
                a = _split_attention(block.attn, block.ln_1(h), rope, layout, backend)
            else:
                a = _varlen_attention(block.attn, block.ln_1(h), rope, layout)
            h = h + a
            h = h + block.mlp(block.ln_2(h))
        h = self.transformer.ln_f(h)
        x_target = h[:, self.prefix_len :, :]
        logits, off = [], 0
        for i, lv in enumerate(self.levels):
            logits.append(self._pad_vocab(self.lm_heads[i](x_target[:, off : off + lv, :])))
            off += lv
        return torch.cat(logits, dim=1)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if k not in self.DERIVED_KEYS}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if k not in self.DERIVED_KEYS]
        if missing or unexpected:
            raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")

    def _get_flex_block_mask(self, device):
        key = str(device)
        if key not in self._flex_block_masks:
            from torch.nn.attention.flex_attention import create_block_mask

            P = self.prefix_len
            S = int(
                self.flex_lvl_full.numel()
            )  # P + (levels the generator sees); upstream drops levels[0]
            lvl = self.flex_lvl_full.to(device)
            block_causal = getattr(self.config, "attn_pattern", "block_diagonal") == "block_causal"

            def mask_mod(b, h, q_idx, kv_idx):
                qc = torch.clamp(q_idx, max=S - 1)
                kc = torch.clamp(kv_idx, max=S - 1)
                q_pref = q_idx < P
                kv_pref = kv_idx < P
                if block_causal:
                    same = (lvl[kc] <= lvl[qc]) & (lvl[kc] >= 0)
                else:
                    same = (lvl[qc] == lvl[kc]) & (lvl[kc] >= 0)
                return torch.where(q_pref, kv_pref, kv_pref | same)

            block_size = int(getattr(self.config, "flex_block_size", 128))
            self._flex_block_masks[key] = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=S, KV_LEN=S, device=device, BLOCK_SIZE=block_size
            )
        return self._flex_block_masks[key]


def freeze_tokenizer(vqvae: torch.nn.Module, device) -> torch.nn.Module:
    """The generator keeps the tokenizer in a tuple, so .to()/.eval()/.parameters() skip it.
    Run 13's decoder has dropout 0.1: without .eval() every decoded board gets noise."""
    vqvae.to(device).eval().requires_grad_(False)
    return vqvae


MUON_SUFFIXES = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def param_groups(model: torch.nn.Module, weight_decay: float, muon: bool):
    """Split trainable params into (muon, adamw-decay, adamw-no-decay).

    Muon takes only the 2-D matrices inside transformer blocks, chosen by name (a p.ndim == 2
    filter would also catch wte and the heads). No weight decay on norms, biases, l0_queries or
    level embeddings."""
    mu, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        in_block = name.startswith("transformer.blocks.")
        if muon and in_block and name.endswith(MUON_SUFFIXES):
            mu.append(p)
        elif p.ndim >= 2 and "wle" not in name and "l0_queries" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    adamw = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return mu, adamw


def generator_config(
    levels: list[int],
    vocab_sizes: list[int],
    prefix_len: int,
    n_layer: int = 8,
    n_embd: int = 512,
    n_head: int = 8,
    dropout: float = 0.1,
    rope_base: int = 10000,
    use_flex_attention: bool = False,
    use_varlen_attention: bool = False,
    varlen_split: bool = False,
    varlen_backend: str = "flash",
    attn_pattern: str = "block_diagonal",
) -> Any:
    """Model config in the shape of upstream's `config/eval/sudoku-hard.yaml` `model:` section."""
    if len(vocab_sizes) != len(levels):
        raise ValueError("one vocab size per level")
    return OmegaConf.create(
        {
            "n_layer": n_layer,
            "n_head": n_head,
            "bias": True,
            "dropout": dropout,
            "n_embd": n_embd,
            "context_length": prefix_len + sum(levels),
            "vocab_size": list(vocab_sizes),
            "attn_pattern": attn_pattern,
            "use_positional_encoding": True,
            "use_level_encoding": True,
            "prefix_len": prefix_len,
            "use_rope": True,
            "rope_base": rope_base,
            "use_qk_norm": True,
            "raw_token_prefix": True,
            "query_level0": True,
            "tie_heads_to_codebook": False,
            "use_flex_attention": use_flex_attention,
            "use_varlen_attention": use_varlen_attention,
            "varlen_split": varlen_split,
            "varlen_backend": varlen_backend,
        }
    )


def corruption_rates(n_levels: int, coarse: float, fine: float) -> list[float]:
    """Replacement rate for each level used as input (levels 0..K-2), linear from coarse to fine."""
    n_in = n_levels - 1
    if n_in <= 1:
        return [coarse] * n_in
    return [coarse + (fine - coarse) * k / (n_in - 1) for k in range(n_in)]


def corrupt_codes(
    codes: torch.Tensor,
    levels: list[int],
    vocab_sizes: list[int],
    rates: list[float],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace input codes of level k (k < K-1) by uniform codes of that level with prob rates[k].

    The last level is never an input, so it is left as is. A replacement may draw the same code.
    Vectorised over positions (no data-dependent shapes), so it compiles into the training step."""
    if not any(rates):
        return codes
    dev = codes.device
    lens = torch.tensor(levels, device=dev)
    rate = torch.tensor(list(rates) + [0.0] * (len(levels) - len(rates)), device=dev)
    rate_pos = torch.repeat_interleave(rate, lens)
    vocab_pos = torch.repeat_interleave(torch.tensor(vocab_sizes, device=dev), lens)
    u = torch.rand(codes.shape, generator=generator, device=dev)
    draw = torch.rand(codes.shape, generator=generator, device=dev)
    rand = torch.minimum((draw * vocab_pos).long(), vocab_pos - 1)
    return torch.where(u < rate_pos, rand.to(codes.dtype), codes)


def build_inputs(
    model: NCMGenerator, prefix_ids: torch.Tensor, codes: torch.Tensor
) -> torch.Tensor:
    """Teacher-forced generator input [wte(prefix) ; l0_queries ; idx_to_ncm_input(codes)].

    `codes` here are the (possibly corrupted) input codes; gradients reach only `l0_queries`
    and the generator, never the frozen tokenizer."""
    vqvae = model.vqvae_local[0]
    with torch.no_grad():
        z_prefix = vqvae.encoder.wte(prefix_ids)[:, : model.prefix_len, :]
        next_concepts = vqvae.vq.idx_to_ncm_input(codes)
    q = model.build_l0_query_input(prefix_ids.shape[0])
    return torch.cat([z_prefix.to(q.dtype), q, next_concepts.to(q.dtype)], dim=1)


def soft_code_inputs(
    model: NCMGenerator, prefix_ids: torch.Tensor, logits: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """Generator input built from the model's own soft predictions instead of given codes.

    Level k's code embedding is softmax(logits of level k / temperature) @ codebook_k (k < K-1);
    the levels are then summed and resized exactly as `idx_to_ncm_input` does with hard codes, so
    one-hot logits reproduce `build_inputs`. Differentiable in `logits`: a loss on a second pass
    over these inputs sends gradient back into the first pass's coarse predictions."""
    vqvae = model.vqvae_local[0]
    vq, levels = vqvae.vq, list(model.levels)
    sl = level_slices(levels)
    embs = []
    with torch.autocast(device_type=logits.device.type, enabled=False):
        for k in range(len(levels) - 1):
            cb = vq.embeddings[k].weight.float()
            p = (logits[:, sl[k], : cb.shape[0]].float() / temperature).softmax(dim=-1)
            embs.append(p @ cb)
        nxt, _ = _ncm_input_from_embeddings(vq, embs)
    with torch.no_grad():
        z_prefix = vqvae.encoder.wte(prefix_ids)[:, : model.prefix_len, :]
    q = model.build_l0_query_input(prefix_ids.shape[0])
    return torch.cat([z_prefix.to(q.dtype), q, nxt.to(q.dtype)], dim=1)


def position_weights(levels: list[int], alpha: float, device=None) -> torch.Tensor:
    """Per-position loss weights from Eq. 10; they sum to 1 over all positions of one board."""
    lv = torch.tensor(levels, dtype=torch.float64)
    w = lv.pow(-alpha) / lv.pow(1.0 - alpha).sum()
    return torch.repeat_interleave(w, lv.long()).to(torch.float32).to(device)


def ncm_loss(
    logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted cross-entropy summed over positions, averaged over the batch; also per-position CE."""
    ce = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")  # (B, N)
    return (ce * weights).sum(dim=1).mean(), ce.detach()


def level_slices(levels: list[int]) -> list[slice]:
    offs = np.cumsum([0, *levels])
    return [slice(int(a), int(b)) for a, b in itertools.pairwise(offs)]


@torch.no_grad()
def generate_tokens(
    model: NCMGenerator,
    prefix_ids: torch.Tensor,
    soft: bool,
    soft_temperature: float = 3.75,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy generation (hard codes, or soft decisions at `soft_temperature`), then decode.

    Returns (codes (B, sum levels), board tokens (B, L))."""
    if getattr(model.config, "attn_pattern", "block_diagonal") == "block_causal":
        # Upstream generate() decodes every level against the prefix alone (block-diagonal).
        codes, latent = generate_recompute(model, prefix_ids, soft, soft_temperature)
        logits = model.vqvae_local[0].decoder(latent)
        return codes, logits.argmax(dim=-1)
    codes, latent = model.generate(
        None,
        prefix_ids,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        use_kv_cache=True,
        soft_decisions=soft,
        soft_temperature=soft_temperature,
        return_latent=True,
    )
    logits = model.vqvae_local[0].decoder(latent)
    return codes, logits.argmax(dim=-1)


def _ncm_input_from_embeddings(vq, embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`vq.idx_to_ncm_input` for given per-level code embeddings (hard or soft).

    `embs` holds levels 0..j-1; returns (inputs for levels 1..j concatenated, z_hat after level
    j-1). With all K levels given, the inputs cover levels 1..K-1 and z_hat is the final latent."""
    from models.quant import area_resize  # type: ignore[import-not-found]

    K, L = len(vq.levels), vq.levels[-1]
    z_hat = torch.zeros(embs[0].shape[0], L, embs[0].shape[-1], device=embs[0].device)
    nxt = []
    for k, e in enumerate(embs):
        z_hat = z_hat + vq._apply_quant_resi(vq._up_to_full(e, k, L), k)
        if k + 1 < K:
            nxt.append(area_resize(z_hat.transpose(-1, -2), vq.levels[k + 1]).transpose(-1, -2))
    return (torch.cat(nxt, dim=1) if nxt else z_hat[:, :0]), z_hat


@torch.no_grad()
def generate_recompute(
    model: NCMGenerator, prefix_ids: torch.Tensor, soft: bool, soft_temperature: float = 3.75
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy level-by-level generation by re-running the training forward pass once per level.

    Positions of levels not yet generated hold zeros; under either attention pattern no earlier
    level attends to them, so level k's logits equal the teacher-forced ones given codes < k.
    This is the reference path for `attn_pattern="block_causal"`. Returns (codes, final latent)."""
    vqvae = model.vqvae_local[0]
    vq, levels, P = vqvae.vq, list(model.levels), model.prefix_len
    sl = level_slices(levels)
    B = prefix_ids.shape[0]
    q0 = model.build_l0_query_input(B)
    z_prefix = vqvae.encoder.wte(prefix_ids)[:, :P, :].to(q0.dtype)
    width = sum(levels[1:])
    embs: list[torch.Tensor] = []
    codes = []
    # Dense mask (built for either pattern): flex outside torch.compile runs unfused and slow.
    flex, model.use_flex_attention = model.use_flex_attention, False
    try:
        _recompute_levels(model, z_prefix, q0, width, sl, embs, codes, soft, soft_temperature)
    finally:
        model.use_flex_attention = flex
    _, latent = _ncm_input_from_embeddings(vq, embs)
    return torch.cat(codes, dim=1), latent


def _recompute_levels(model, z_prefix, q0, width, sl, embs, codes, soft, soft_temperature):
    vq, B = model.vqvae_local[0].vq, q0.shape[0]
    for k in range(len(sl)):
        rest = torch.zeros(B, width, q0.shape[-1], device=q0.device, dtype=q0.dtype)
        if embs:
            nxt, _ = _ncm_input_from_embeddings(vq, embs)
            rest[:, : nxt.shape[1]] = nxt.to(q0.dtype)
        logits = model(torch.cat([z_prefix, q0, rest], dim=1))[
            :, sl[k], : vq.embeddings[k].num_embeddings
        ]
        codes.append(logits.argmax(dim=-1))
        if soft:
            with torch.autocast(device_type=logits.device.type, enabled=False):
                p = (logits.float() / soft_temperature).softmax(dim=-1)
                embs.append(p @ vq.embeddings[k].weight.float())
        else:
            embs.append(vq.embeddings[k](codes[-1]))


# --- tasks: tokens -> cells -> constraint violations ----------------------------------------------


@dataclass
class BoardTask:
    """Maps board-token sequences (target layout, length L) to cells and scores them.

    cell_pos: token positions of the cells in the target layout; the prefix holds the same
    layout after `prefix_offset` special tokens. Cell tokens are 1..n (value + 1); anything else
    decodes to -1 (counted as a violation)."""

    name: str
    n_symbols: int
    cell_pos: np.ndarray
    prefix_offset: int
    task: Any
    make_instance: Any

    def cells(self, tokens: torch.Tensor) -> np.ndarray:
        t = tokens.cpu().numpy()[:, self.cell_pos].astype(np.int64)
        return np.where((t >= 1) & (t <= self.n_symbols), t - 1, -1)

    def clues(self, prefix_ids: torch.Tensor) -> np.ndarray:
        t = prefix_ids.cpu().numpy()[:, self.cell_pos + self.prefix_offset].astype(np.int64)
        return np.where((t >= 1) & (t <= self.n_symbols), t - 1, -1)

    def score(
        self, prefix_ids: torch.Tensor, tokens: torch.Tensor, target_ids: torch.Tensor | None
    ):
        """Per-board violations (raw and with clues written back) and cell accuracy."""
        clues, cells = self.clues(prefix_ids), self.cells(tokens)
        written = np.where(clues >= 0, clues, cells)
        raw_v, wb_v = [], []
        for c, a, w in zip(clues, cells, written):
            inst = self.make_instance(tuple(int(x) for x in c))
            raw_v.append(self.task.count_violations(inst, a.tolist()))
            wb_v.append(self.task.count_violations(inst, w.tolist()))
        out = {"violations": np.asarray(raw_v), "violations_writeback": np.asarray(wb_v)}
        if target_ids is not None:
            ref = self.cells(target_ids)
            out["cell_acc"] = (cells == ref).mean(axis=1)
            out["clue_kept"] = np.array(
                [((a == c) | (c < 0)).all() for a, c in zip(cells, clues)], dtype=bool
            )
        return out


def sudoku9_task() -> BoardTask:
    from shared.tasks.sudoku import Sudoku, SudokuInstance

    pos = np.array([r * 10 + c for r in range(9) for c in range(9)])
    return BoardTask("sudoku9", 9, pos, 1, Sudoku(), lambda clues: SudokuInstance(clues=clues))


def samurai_task(n: int = 16) -> BoardTask:
    from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer
    from shared.tasks.samurai_sudoku import SamuraiSudoku, SamuraiSudokuInstance

    tok, task = SamuraiSudokuTokenizer(n=n), SamuraiSudoku(n=n)
    return BoardTask(
        f"samurai{n}",
        n,
        np.asarray(tok._cell_positions),
        1,
        task,
        lambda clues: SamuraiSudokuInstance(
            n=n, box_rows=task.box_rows, box_cols=task.box_cols, clues=clues
        ),
    )


# --- 9x9 augmentation on token tensors -------------------------------------------------------------


def sudoku9_symmetry(
    prefix_ids: torch.Tensor, target_ids: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random validity-preserving transform per board (row/column moves within bands/stacks,
    band/stack moves, transpose, digit relabel), applied identically to puzzle and solution.
    Same transform as `shared.tasks.sudoku.random_symmetry`, on (B, 91) / (B, 89) token tensors."""
    B, dev = target_ids.shape[0], target_ids.device

    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=dev)

    def perm3x3() -> torch.Tensor:  # (B, 9): band order then rows within each band
        outer = torch.argsort(rand(B, 3), dim=1)
        inner = torch.argsort(rand(B, 3, 3), dim=2)
        return (outer[:, :, None] * 3 + inner).reshape(B, 9)

    rows, cols = perm3x3(), perm3x3()
    transpose = rand(B) < 0.5
    r = torch.arange(9, device=dev)[:, None].expand(9, 9)
    c = torch.arange(9, device=dev)[None, :].expand(9, 9)
    src_r = torch.where(transpose[:, None, None], cols[:, c], rows[:, r])
    src_c = torch.where(transpose[:, None, None], rows[:, r], cols[:, c])
    src = (src_r * 9 + src_c).reshape(B, 81)
    digits = torch.argsort(rand(B, 9), dim=1) + 1
    lut = torch.cat(
        [torch.zeros(B, 1, dtype=torch.long, device=dev), digits], dim=1
    )  # blank stays 0
    pos = torch.tensor([r_ * 10 + c_ for r_ in range(9) for c_ in range(9)], device=dev)

    def apply(tokens: torch.Tensor, offset: int) -> torch.Tensor:
        t = tokens.long().clone()
        cells = t[:, pos + offset].gather(1, src)
        t[:, pos + offset] = lut.gather(1, cells)
        return t.to(tokens.dtype)

    return apply(prefix_ids, 1), apply(target_ids, 0)


def samurai_relabel(
    prefix_ids: torch.Tensor, target_ids: torch.Tensor, generator: torch.Generator, n: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random digit relabel per board, applied identically to puzzle and solution (Samurai tokens:
    0 blank, 1..n digits, n+1.. separators and specials, all left unchanged). A relabel keeps every
    row, column, box and overlap constraint, so the result is a valid puzzle with a unique
    solution whenever the original was."""
    B, dev = target_ids.shape[0], target_ids.device
    digits = torch.argsort(torch.rand(B, n, generator=generator, device=dev), dim=1) + 1
    vocab = n + 6  # SamuraiSudokuTokenizer.vocab_size
    fixed = torch.arange(vocab, device=dev).expand(B, vocab)
    lut = torch.cat([fixed[:, :1], digits, fixed[:, n + 1 :]], dim=1)
    return (
        lut.gather(1, prefix_ids.long()).to(prefix_ids.dtype),
        lut.gather(1, target_ids.long()).to(target_ids.dtype),
    )
