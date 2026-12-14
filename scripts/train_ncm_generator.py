"""Train the NCM Stage 2 generator on a frozen multiscale VQ-VAE tokenizer.

Tasks:
  sudoku9    upstream's released 9x9 tokenizer (dir with config.yaml + tokenizer.pt), boards from
             scripts/generate_sudoku.py; codes are encoded on the fly (optionally after a random
             symmetry), boards the tokenizer does not decode back exactly get zero loss.
  samurai16  our Stage 1 checkpoint (payload with "vqvae_config"), boards from
             generate_samurai_sudoku.py and precomputed codes; inexact boards are dropped. With
             --augment, each training draw gets a random digit relabel and its codes are encoded at
             batch time (nearest code, no repair), as for sudoku9; inexact draws get zero loss.

One teacher-forced pass trains all levels: input [wte(prefix) ; l0_queries ; idx_to_ncm_input(
corrupted codes)], targets the clean codes, loss Eq. 10 with exponent alpha. With --self-cond W a
second pass takes the first pass's soft predictions as its input codes (softmax @ codebook, summed
and resized like idx_to_ncm_input) and the loss mixes both passes, (1 - W) * pass 1 + W * pass 2;
pass 2's gradient reaches pass 1's predictions, so a coarse level is also trained to be a useful
plan for the levels below it.
Optimizer AdamW, or Muon for the block matrices plus AdamW for the rest; warmup then cosine or
warmup-stable-decay.
Evaluation: teacher-forced per-level CE/accuracy, and generation (hard and soft decisions) scored
by constraint violations.

Multi-GPU: launch with torchrun (e.g. `torchrun --standalone --nproc-per-node 2 scripts/...`). Each
rank takes its share of every update's --batch-size boards; gradients are summed with one all-reduce
per update (no DDP wrapper, so the compiled micro-step is unchanged). Rank 0 logs, evaluates and
writes checkpoints. Resume restores the data order and weights; RNG streams are re-seeded per rank.

Example (9x9 recipe check):
  python scripts/train_ncm_generator.py --task sudoku9 \\
      --tokenizer artifacts/sudoku/hard --data-dir data/sudoku --num-clues 30 --augment \\
      --test-dir data/sudoku/hard --optimizer muon --steps 25000 --out-dir results/gen9/muon
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf

from approaches.ncm.generator import (
    BoardTask,
    NCMGenerator,
    build_inputs,
    corrupt_codes,
    corruption_rates,
    freeze_tokenizer,
    generate_tokens,
    generator_config,
    level_slices,
    ncm_loss,
    param_groups,
    position_weights,
    samurai_relabel,
    samurai_task,
    soft_code_inputs,
    sudoku9_symmetry,
    sudoku9_task,
)
from approaches.ncm.vqvae_train import _ensure_ncm_on_path, build_vqvae

# --- data ---------------------------------------------------------------------------------------


class Sudoku9Source:
    """9x9 boards; codes from the frozen tokenizer at batch time (fp32)."""

    def __init__(
        self,
        path: Path,
        vqvae,
        device,
        num_clues: list[int] | None,
        augment: bool,
        seed: int,
        keep_inexact: bool = False,
    ):
        d = torch.load(path, weights_only=True)
        keep = torch.ones(d["prefix_ids"].shape[0], dtype=torch.bool)
        if num_clues:
            keep = torch.isin(d["num_clues"].long(), torch.tensor(num_clues))
        self.prefix = d["prefix_ids"][keep].to(device)
        self.target = d["target_ids"][keep].to(device)
        self.n = int(self.prefix.shape[0])
        self.vqvae, self.augment, self.keep_inexact = vqvae, augment, keep_inexact
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    @torch.no_grad()
    def get(self, idx: torch.Tensor):
        idx = idx.to(self.prefix.device)
        prefix, target = self.prefix[idx].long(), self.target[idx].long()
        if self.augment:
            prefix, target = sudoku9_symmetry(prefix, target, self.gen)
        with torch.autocast(prefix.device.type, enabled=False):
            codes = self.vqvae.encode(target)
            exact = (self.vqvae.decode(codes).argmax(-1) == target).all(dim=1)
        if self.keep_inexact:
            exact = torch.ones_like(exact)
        return prefix, codes.long(), exact, target


class CodesSource:
    """Boards with precomputed codes (Samurai); inexact boards are dropped at load."""

    def __init__(self, data_path: Path, codes_path: Path, levels: list[int]):
        d = torch.load(data_path, weights_only=True)
        c = torch.load(codes_path, weights_only=False)
        if list(c["meta"]["levels"]) != list(levels):
            raise ValueError(f"codes levels {c['meta']['levels']} != tokenizer levels {levels}")
        if c["codes"].shape[0] != d["prefix_ids"].shape[0]:
            raise ValueError("codes and boards differ in count")
        keep = c["exact"].bool()
        self.prefix = d["prefix_ids"][keep].contiguous()
        self.target = d["target_ids"][keep].contiguous()
        self.codes = c["codes"][keep].contiguous()
        self.n = int(self.prefix.shape[0])
        self.dropped = int((~keep).sum())

    def get(self, idx: torch.Tensor, device):
        idx = idx.cpu()
        prefix = self.prefix[idx].to(device, non_blocking=True).long()
        codes = self.codes[idx].to(device, non_blocking=True).long()
        target = self.target[idx].to(device, non_blocking=True).long()
        return prefix, codes, torch.ones(len(idx), dtype=torch.bool, device=device), target


class SamuraiAugSource:
    """Samurai boards with a random digit relabel per draw; codes from the frozen tokenizer at batch
    time (fp32), like Sudoku9Source. Boards the tokenizer does not decode back exactly get zero
    loss (`keep` False), so every relabelled board is checked, not just the originals."""

    def __init__(self, data_path: Path, vqvae, augment: bool, seed: int, device):
        d = torch.load(data_path, weights_only=True)
        self.prefix = d["prefix_ids"].contiguous()
        self.target = d["target_ids"].contiguous()
        self.n = int(self.prefix.shape[0])
        self.dropped = 0
        self.vqvae, self.augment = vqvae, augment
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    @torch.no_grad()
    def get(self, idx: torch.Tensor, device):
        idx = idx.cpu()
        prefix = self.prefix[idx].to(device, non_blocking=True).long()
        target = self.target[idx].to(device, non_blocking=True).long()
        if self.augment:
            prefix, target = samurai_relabel(prefix, target, self.gen)
        with torch.autocast(device.type, enabled=False):
            codes = self.vqvae.encode(target)
            exact = (self.vqvae.decode(codes).argmax(-1) == target).all(dim=1)
        return prefix, codes.long(), exact, target


class Order:
    """Epoch permutations from (seed, epoch); position (epoch, cursor) is saved for resume."""

    def __init__(self, n: int, seed: int, epoch: int = 0, cursor: int = 0):
        self.n, self.seed, self.epoch, self.cursor = n, seed, epoch, cursor
        self._perm = self._make()

    def _make(self) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        return torch.randperm(self.n, generator=g)

    def take(self, k: int) -> torch.Tensor:
        out = []
        while k > 0:
            if self.cursor >= self.n:
                self.epoch, self.cursor = self.epoch + 1, 0
                self._perm = self._make()
            m = min(k, self.n - self.cursor)
            out.append(self._perm[self.cursor : self.cursor + m])
            self.cursor += m
            k -= m
        return torch.cat(out)

    def state(self) -> dict:
        return {"epoch": self.epoch, "cursor": self.cursor}


# --- tokenizer / model ----------------------------------------------------------------------------


def load_tokenizer(task: str, path: Path):
    _ensure_ncm_on_path()
    if task == "sudoku9":
        from tokenization.vqvae_tokenizer import VQVAETokenizer  # type: ignore[import-not-found]

        cfg = OmegaConf.load(path / "config.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(path / "tokenizer.pt")
        return VQVAETokenizer.from_config(cfg.tokenizer).vqvae, cfg.model.prefix_len
    from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer

    payload = torch.load(path, map_location="cpu", weights_only=False)
    vqvae = build_vqvae(payload["vqvae_config"])
    vqvae.load_state_dict(payload["model"])
    return vqvae, SamuraiSudokuTokenizer(n=16).prefix_len


def lr_mult(step: int, args) -> float:
    if step < args.warmup:
        return (step + 1) / args.warmup
    floor = args.min_lr / args.lr
    if args.schedule == "cosine":
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    decay_start = int(args.steps * (1 - args.decay_frac))
    if step < decay_start:
        return 1.0
    t = (step - decay_start) / max(1, args.steps - decay_start)
    return 1.0 - (1.0 - floor) * min(1.0, t)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.shadow, [p.detach().float() for p in self.params], 1 - self.decay)

    @torch.no_grad()
    def swap(self):
        for p, s in zip(self.params, self.shadow):
            tmp = p.detach().clone()
            p.copy_(s)
            s.copy_(tmp)


# --- evaluation -----------------------------------------------------------------------------------


@torch.no_grad()
def teacher_forced(model, batches, levels, weights, amp):
    sl = level_slices(levels)
    ce_sum = torch.zeros(len(levels), dtype=torch.float64)
    acc_sum = torch.zeros(len(levels), dtype=torch.float64)
    loss_sum, n = 0.0, 0
    for prefix, codes, keep, _ in batches:
        prefix, codes = prefix[keep], codes[keep]
        if len(prefix) == 0:
            continue
        with amp():
            logits = model(build_inputs(model, prefix, codes))
        loss, ce = ncm_loss(logits, codes, weights)
        hit = (logits.argmax(-1) == codes).double()
        for k, s in enumerate(sl):
            ce_sum[k] += ce[:, s].double().mean(1).sum().cpu()
            acc_sum[k] += hit[:, s].mean(1).sum().cpu()
        loss_sum += float(loss) * len(prefix)
        n += len(prefix)
    return {
        "tf_loss": loss_sum / max(n, 1),
        "tf_ce": (ce_sum / max(n, 1)).tolist(),
        "tf_acc": (acc_sum / max(n, 1)).tolist(),
    }


@torch.no_grad()
def free_running(model, task: BoardTask, batches, soft: bool, soft_t: float, levels, amp):
    sl = level_slices(levels)
    res = {"solved": [], "solved_wb": [], "cell_acc": [], "exact": [], "clue_kept": []}
    code_hit = torch.zeros(len(levels), dtype=torch.float64)
    n = 0
    for prefix, codes, _, target in batches:
        with amp():
            gen_codes, tokens = generate_tokens(model, prefix, soft=soft, soft_temperature=soft_t)
        s = task.score(prefix, tokens, target)
        res["solved"].append(s["violations"] == 0)
        res["solved_wb"].append(s["violations_writeback"] == 0)
        res["cell_acc"].append(s["cell_acc"])
        res["clue_kept"].append(s["clue_kept"])
        res["exact"].append(task.cells(tokens) == task.cells(target))
        if codes is not None:
            hit = (gen_codes == codes).double()
            for k, sli in enumerate(sl):
                code_hit[k] += hit[:, sli].mean(1).sum().cpu()
        n += len(prefix)
    out = {
        "solve": float(np.concatenate(res["solved"]).mean()),
        "solve_writeback": float(np.concatenate(res["solved_wb"]).mean()),
        "cell_acc": float(np.concatenate(res["cell_acc"]).mean()),
        "exact": float(np.concatenate([e.all(axis=1) for e in res["exact"]]).mean()),
        "clue_kept": float(np.concatenate(res["clue_kept"]).mean()),
    }
    if code_hit.any():
        out["code_match"] = (code_hit / n).tolist()
    return out


def load_upstream_test(test_dir: Path, n: int, device):
    with open(test_dir / "puzzles.pickle", "rb") as f:
        puzzles = pickle.load(f)
    with open(test_dir / "solutions.pickle", "rb") as f:
        solutions = pickle.load(f)
    n = min(n, len(puzzles)) if n > 0 else len(puzzles)
    return torch.tensor(puzzles[:n], device=device), torch.tensor(solutions[:n], device=device)


def batched(n: int, bs: int):
    for i in range(0, n, bs):
        yield torch.arange(i, min(n, i + bs))


def evaluate(model, ema, task, val_src, get, test, levels, weights, args, amp, final=False):
    model.eval()
    n_val = val_src.n if final else min(val_src.n, args.eval_boards)
    val = [get(val_src, idx) for idx in batched(n_val, args.eval_batch)]
    out = {}
    variants = [("raw", False)] + ([("ema", True)] if ema is not None else [])
    for tag, use_ema in variants:
        if use_ema:
            ema.swap()
        try:
            r = {"val": teacher_forced(model, val, levels, weights, amp)}
            r["val_hard"] = free_running(
                model, task, val, False, args.soft_temperature, levels, amp
            )
            r["val_soft"] = free_running(model, task, val, True, args.soft_temperature, levels, amp)
            if test is not None:
                tp, ts = test
                n_test = tp.shape[0] if final else min(tp.shape[0], args.eval_boards)
                tb = [(tp[i], None, None, ts[i]) for i in batched(n_test, args.eval_batch)]
                r["test_hard"] = free_running(
                    model, task, tb, False, args.soft_temperature, levels, amp
                )
                r["test_soft"] = free_running(
                    model, task, tb, True, args.soft_temperature, levels, amp
                )
            out[tag] = r
        finally:
            if use_ema:
                ema.swap()
    model.train()
    return out


# --- checkpointing --------------------------------------------------------------------------------


def save_ckpt(path: Path, model, ema, opts, step, order, args, levels, aug_gen=None):
    payload = {
        "model": model.trainable_state_dict(),
        "ema": [s.cpu() for s in ema.shadow] if ema is not None else None,
        "opts": [o.state_dict() for o in opts],
        "step": step,
        "order": order.state(),
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "aug": aug_gen.get_state() if aug_gen is not None else None,
        },
        "args": vars(args),
        "levels": list(levels),
        "model_config": OmegaConf.to_container(model.config),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# --- main -----------------------------------------------------------------------------------------


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", choices=["sudoku9", "samurai16"], required=True)
    ap.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="sudoku9: dir with config.yaml + tokenizer.pt; samurai16: checkpoint .pt",
    )
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument(
        "--codes-dir", type=Path, help="samurai16: dir with samurai_16_{split}_codes.pt"
    )
    ap.add_argument("--val-split", default="val")
    ap.add_argument(
        "--test-dir", type=Path, help="sudoku9: upstream puzzles.pickle / solutions.pickle"
    )
    ap.add_argument(
        "--num-clues", type=int, nargs="*", help="sudoku9: keep boards with these clue counts"
    )
    ap.add_argument(
        "--augment",
        action="store_true",
        help="sudoku9: random symmetry per board; samurai16: random digit relabel per board, codes "
        "encoded at batch time instead of read from --codes-dir (validation still uses --codes-dir)",
    )
    ap.add_argument(
        "--keep-inexact",
        action="store_true",
        help="sudoku9: train on boards the tokenizer does not decode back exactly (tests only)",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--init-from", type=Path, help="generator weights to start from (e.g. upstream's)"
    )
    ap.add_argument("--eval-only", action="store_true", help="final evaluation only, no training")
    ap.add_argument("--resume", action="store_true", help="resume from <out-dir>/ckpt_latest.pt")
    ap.add_argument("--seed", type=int, default=0)
    # model
    ap.add_argument("--n-layer", type=int, default=8)
    ap.add_argument("--n-embd", type=int, default=512)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--rope-base", type=int, default=10000)
    ap.add_argument(
        "--flex", action="store_true", help="flex attention (needed at the Samurai shape)"
    )
    ap.add_argument(
        "--varlen",
        action="store_true",
        help="variable-length FlashAttention for training (CUDA; generation keeps the dense path)",
    )
    ap.add_argument(
        "--split-attn",
        action="store_true",
        help="with --varlen: prefix and per-level attention merged exactly (no K/V copies)",
    )
    ap.add_argument(
        "--attn-kernel",
        choices=["cudnn", "fa2", "fa3"],
        default="cudnn",
        help="varlen kernel; fa3 needs the flash-attn-3 package",
    )
    ap.add_argument("--compile", action="store_true", help="torch.compile the training forward")
    ap.add_argument(
        "--compile-mode",
        default="max-autotune-no-cudagraphs",
        help="torch.compile mode; autotuning the flex kernels is ~9%% faster at the Samurai shape "
        "(adds ~10-15 min of compile time)",
    )
    # objective
    ap.add_argument(
        "--alpha", type=float, default=0.0, help="Eq. 10 exponent (0: per-code average)"
    )
    ap.add_argument(
        "--level-decay",
        type=float,
        help="instead of --alpha: level k gets share gamma^k of the loss (normalized; split "
        "evenly over its codes), so coarse levels weigh most",
    )
    ap.add_argument(
        "--level-shares",
        type=float,
        nargs="+",
        help="instead of --alpha / --level-decay: one loss share per level (normalized; split "
        "evenly over the level's codes)",
    )
    ap.add_argument(
        "--corrupt",
        type=float,
        nargs=2,
        default=[0.8, 0.2],
        metavar=("COARSE", "FINE"),
        help="replacement rate at code level 0 and level K-2, linear between",
    )
    # optimization
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=1024, help="boards per update")
    ap.add_argument("--micro-batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, help="default: --lr (match_rms_adamw scaling)")
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument(
        "--reset-lr",
        action="store_true",
        help="with --resume: use this launch's --lr/--muon-lr as the base LR instead of the "
        "checkpoint's (optimizer moments are still restored)",
    )
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--decay-frac", type=float, default=0.2, help="wsd: final fraction that decays")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument(
        "--self-cond",
        type=float,
        default=0.0,
        metavar="WEIGHT",
        help="two-pass self-conditioned training: a second forward pass takes the first pass's "
        "soft predictions as its input codes; loss = (1 - WEIGHT) * pass 1 + WEIGHT * pass 2. "
        "0 (default) trains one teacher-forced pass",
    )
    ap.add_argument(
        "--self-cond-temp",
        type=float,
        default=1.0,
        help="softmax temperature for the first pass's predictions fed to the second pass",
    )
    ap.add_argument(
        "--self-cond-detach",
        action="store_true",
        help="stop gradient into the first pass's predictions (pass 2 then cannot shape them)",
    )
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay; 0 disables")
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    # logging / eval
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-boards", type=int, default=1000)
    ap.add_argument("--eval-batch", type=int, default=250)
    ap.add_argument("--soft-temperature", type=float, default=3.75)
    ap.add_argument(
        "--attn-pattern",
        choices=["block_diagonal", "block_causal"],
        default="block_diagonal",
        help="block_causal: level k also attends to levels < k (flex or dense attention only)",
    )
    ap.add_argument("--ckpt-minutes", type=float, default=30.0)
    ap.add_argument(
        "--stop-at",
        type=int,
        help="checkpoint and exit at this step (schedule still uses --steps); creating the file "
        "<out-dir>/STOP does the same at the next logging step",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def reseed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)


@torch.no_grad()
def all_reduce_grads(params: list[torch.Tensor]):
    """Sum every parameter's gradient over ranks with one flat all-reduce (missing grads = 0)."""
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    off = 0
    for p, g in zip(params, grads):
        n = g.numel()
        p.grad = flat[off : off + n].view_as(g)
        off += n


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    ddp = world > 1
    if ddp:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        args.device = f"cuda:{local}"
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
        if rank != 0:
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115 (rank 0 alone reports)
    if args.batch_size % (args.micro_batch * world):
        raise SystemExit("--batch-size must be a multiple of --micro-batch x number of GPUs")
    per_rank = args.batch_size // world
    accum = per_rank // args.micro_batch
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.attn_kernel in ("fa2", "fa3"):
        torch.backends.cuda.enable_cudnn_sdp(False)  # varlen_attn picks Flash, not cuDNN
    if args.attn_kernel == "fa3":
        from torch.nn.attention import activate_flash_attention_impl

        activate_flash_attention_impl("FA3")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    vqvae, prefix_len = load_tokenizer(args.task, args.tokenizer)
    vqvae = freeze_tokenizer(vqvae, dev)
    levels = list(vqvae.vq.levels)
    vocab = list(vqvae.vq.vqvae_vocab_sizes)

    if args.task == "sudoku9":
        task = sudoku9_task()
        train_src = Sudoku9Source(
            args.data_dir / "sudoku_9_train.pt",
            vqvae,
            dev,
            args.num_clues,
            args.augment,
            args.seed + 1 + 7919 * rank,
            args.keep_inexact,
        )
        val_src = Sudoku9Source(
            args.data_dir / f"sudoku_9_{args.val_split}.pt",
            vqvae,
            dev,
            args.num_clues,
            False,
            0,
            args.keep_inexact,
        )
        get = lambda src, idx: src.get(idx)
        test = load_upstream_test(args.test_dir, 0, dev) if args.test_dir else None
    else:
        task = samurai_task(16)
        codes = lambda s: args.codes_dir / f"samurai_16_{s}_codes.pt"
        if args.augment:  # relabel per draw, so codes come from the tokenizer at batch time
            train_src = SamuraiAugSource(
                args.data_dir / "samurai_16_train.pt", vqvae, True, args.seed + 1 + 7919 * rank, dev
            )
        else:
            train_src = CodesSource(args.data_dir / "samurai_16_train.pt", codes("train"), levels)
        val_src = CodesSource(
            args.data_dir / f"samurai_16_{args.val_split}.pt", codes(args.val_split), levels
        )
        print(f"dropped inexact boards: train {train_src.dropped}, val {val_src.dropped}")
        get = lambda src, idx: src.get(idx, dev)
        test = None
    print(
        f"task {args.task}: train {train_src.n} boards, val {val_src.n}, levels {levels} "
        f"(sum {sum(levels)}), vocab {vocab}, prefix {prefix_len}, accum {accum}"
    )

    cfg = generator_config(
        levels,
        vocab,
        prefix_len,
        n_layer=args.n_layer,
        n_embd=args.n_embd,
        n_head=args.n_head,
        dropout=args.dropout,
        rope_base=args.rope_base,
        use_flex_attention=args.flex,
        use_varlen_attention=args.varlen or args.split_attn,
        varlen_split=args.split_attn,
        varlen_backend="cudnn" if args.attn_kernel == "cudnn" else "flash",
        attn_pattern=args.attn_pattern,
    )
    model = NCMGenerator(vqvae, cfg).to(dev)
    if ddp:  # identical start on every rank
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.data, 0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"generator params {n_params / 1e6:.2f}M")

    mu, adamw_groups = param_groups(model, args.weight_decay, args.optimizer == "muon")
    opts: list[torch.optim.Optimizer] = [
        torch.optim.AdamW(
            adamw_groups, lr=args.lr, betas=(0.9, args.beta2), fused=dev.type == "cuda"
        )
    ]
    if mu:
        opts.append(
            torch.optim.Muon(
                mu,
                lr=args.muon_lr or args.lr,
                weight_decay=args.weight_decay,
                adjust_lr_fn="match_rms_adamw",
            )
        )
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    print(
        f"optimizer {args.optimizer}: muon {sum(p.numel() for p in mu) / 1e6:.2f}M params, "
        f"adamw {sum(p.numel() for g in adamw_groups for p in g['params']) / 1e6:.2f}M"
    )

    ema = EMA(model, args.ema) if args.ema > 0 else None
    aug_gen = getattr(train_src, "gen", None)
    step, order = 0, Order(train_src.n, args.seed)
    ckpt_path = args.out_dir / "ckpt_latest.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            base = [g["base_lr"] for g in o.param_groups]
            o.load_state_dict(s)
            if args.reset_lr:  # keep this launch's --lr/--muon-lr, not the checkpoint's
                for g, b in zip(o.param_groups, base):
                    g["base_lr"] = b
        if ema is not None and ck["ema"] is not None:
            for s, v in zip(ema.shadow, ck["ema"]):
                s.copy_(v)
        step = ck["step"]
        order = Order(train_src.n, args.seed, **ck["order"])
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
            # the checkpoint may come from a machine with more (or fewer) visible GPUs
            for i, state in enumerate(ck["rng"]["cuda"][: torch.cuda.device_count()]):
                torch.cuda.set_rng_state(state, i)
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        if aug_gen is not None and ck["rng"].get("aug") is not None:
            aug_gen.set_state(ck["rng"]["aug"])
        if ddp:
            reseed(args.seed + 1_000_003 * rank + step)
        print(f"resumed at step {step}")
    elif args.init_from:
        sd = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(sd.get("model", sd))
        ema = EMA(model, args.ema) if args.ema > 0 and not args.eval_only else None
        print(f"initialized from {args.init_from}")
    if args.eval_only:
        ema = None
    if ddp and not args.resume:
        reseed(args.seed + 1_000_003 * rank)  # corruption and dropout differ per rank
    if rank == 0:
        (args.out_dir / "args.json").write_text(
            json.dumps(vars(args) | {"world_size": world}, default=str, indent=1)
        )

    if args.level_shares and args.level_decay:
        raise SystemExit("give --level-shares or --level-decay, not both")
    if args.level_shares and len(args.level_shares) != len(levels):
        raise SystemExit(f"--level-shares needs {len(levels)} values, one per level")
    if args.level_shares or args.level_decay:
        share = torch.tensor(
            args.level_shares or [args.level_decay**k for k in range(len(levels))],
            dtype=torch.float64,
        )
        share /= share.sum()
        lv = torch.tensor(levels, dtype=torch.float64)
        weights = torch.repeat_interleave(share / lv, lv.long()).to(torch.float32).to(dev)
        print("level loss shares:", " ".join(f"{s * 100:.1f}%" for s in share.tolist()))
    else:
        weights = position_weights(levels, args.alpha, dev)
    rates = corruption_rates(len(levels), *args.corrupt)
    amp = (
        (lambda: torch.autocast(dev.type, dtype=torch.bfloat16))
        if args.bf16
        else (lambda: torch.autocast(dev.type, enabled=False))
    )

    log_path = args.out_dir / "train_log.csv" if rank == 0 else Path(os.devnull)
    log_f = open(log_path, "a", newline="")  # noqa: SIM115 (closed at the end)
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(
            ["step", "lr_mult", "loss", "grad_norm", "kept", "sec_per_step"]
            + [f"ce{k}" for k in range(len(levels))]
            + [f"acc{k}" for k in range(len(levels))]
            + ([f"sc_ce{k}" for k in range(len(levels))] if args.self_cond else [])
            + ([f"sc_acc{k}" for k in range(len(levels))] if args.self_cond else [])
        )
    eval_f = open(args.out_dir / "eval.jsonl" if rank == 0 else os.devnull, "a")  # noqa: SIM115
    params = list(model.parameters())

    def run_eval(final=False):
        if rank != 0:  # rank 0 evaluates alone; the others wait
            dist.barrier()
            return
        t0 = time.time()
        r = evaluate(model, ema, task, val_src, get, test, levels, weights, args, amp, final=final)
        r.update(step=step, final=final, seconds=time.time() - t0)
        eval_f.write(json.dumps(r) + "\n")
        eval_f.flush()
        for tag in r:
            if not isinstance(r[tag], dict):
                continue
            parts = [f"tf_loss {r[tag]['val']['tf_loss']:.4f}"]
            for k in ("val_hard", "val_soft", "test_hard", "test_soft"):
                if k in r[tag]:
                    parts.append(
                        f"{k} solve {r[tag][k]['solve'] * 100:.2f}% exact {r[tag][k]['exact'] * 100:.2f}%"
                        f" cell {r[tag][k]['cell_acc'] * 100:.2f}%"
                    )
            print(f"[eval step {step} {tag}] " + " | ".join(parts), flush=True)
        if ddp:
            dist.barrier()

    def checkpoint():
        if rank == 0:
            save_ckpt(ckpt_path, model, ema, opts, step, order, args, levels, aug_gen)
        if ddp:
            dist.barrier()

    if args.eval_only:
        run_eval(final=True)
        if ddp:
            dist.destroy_process_group()
        return

    lvl_id = torch.repeat_interleave(torch.arange(len(levels)), torch.tensor(levels)).to(dev)
    lvl_len = torch.tensor(levels, dtype=torch.float32, device=dev)

    sc = args.self_cond

    def per_level(logits, ce, codes, k):
        """Per-level mean CE and accuracy, summed over the kept boards."""
        hit = (logits.detach().argmax(-1) == codes).float()
        ce_pos = (ce.detach() * k[:, None]).sum(0)
        hit_pos = (hit * k[:, None]).sum(0)
        zeros = torch.zeros(len(levels), device=ce.device)
        return zeros.index_add(0, lvl_id, ce_pos) / lvl_len, zeros.index_add(
            0, lvl_id, hit_pos
        ) / lvl_len

    def micro_step(prefix, codes, keep, n_kept):
        """Loss for one micro-batch (normalised by the boards kept in the whole update) and
        per-level CE / accuracy sums (pass 1, and pass 2 with --self-cond, else zeros). No host
        syncs, so it can be compiled as one graph."""
        inp = corrupt_codes(codes, levels, vocab, rates)
        with amp():
            logits = model(build_inputs(model, prefix, inp))
        ce = F.cross_entropy(logits.float().transpose(1, 2), codes, reduction="none")
        k = keep.float()
        per_board = (ce * weights).sum(dim=1)
        ce_lvl, acc_lvl = per_level(logits, ce, codes, k)
        ce2_lvl = acc2_lvl = torch.zeros_like(ce_lvl)
        if sc:
            # Pass 2: the codes above each level are pass 1's soft guesses, not the (corrupted)
            # truth. Without --self-cond-detach, pass 2's loss also trains pass 1's predictions
            # to be useful inputs for the levels below them.
            src = logits.detach() if args.self_cond_detach else logits
            inp2 = soft_code_inputs(model, prefix, src, args.self_cond_temp)
            with amp():
                logits2 = model(inp2)
            ce2 = F.cross_entropy(logits2.float().transpose(1, 2), codes, reduction="none")
            per_board = (1 - sc) * per_board + sc * (ce2 * weights).sum(dim=1)
            ce2_lvl, acc2_lvl = per_level(logits2, ce2, codes, k)
        loss = (per_board * k).sum() / n_kept
        return loss, ce_lvl, acc_lvl, ce2_lvl, acc2_lvl

    step_fn = torch.compile(micro_step, mode=args.compile_mode) if args.compile else micro_step

    def zero_stats():
        z = torch.zeros((), device=dev)
        return {
            "loss": z,
            "gn": z,
            "kept": z,
            "ce": torch.zeros(len(levels), device=dev),
            "acc": torch.zeros(len(levels), device=dev),
            "ce2": torch.zeros(len(levels), device=dev),
            "acc2": torch.zeros(len(levels), device=dev),
            "n": 0,
            "t": time.time(),
        }

    model.train()
    last_ckpt = time.time()
    st = zero_stats()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    while step < args.steps:
        mult = lr_mult(step, args)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
        idx_all = order.take(args.batch_size)[rank * per_rank : (rank + 1) * per_rank]
        micro = [
            get(train_src, idx_all[i : i + args.micro_batch])
            for i in range(0, per_rank, args.micro_batch)
        ]
        n_kept = torch.stack([m[2].sum() for m in micro]).sum().float()
        if ddp:
            dist.all_reduce(n_kept)  # the loss is normalised by the boards kept in the whole update
        n_kept_c = n_kept.clamp(min=1.0)
        for prefix, codes, keep, _ in micro:
            loss, ce_lvl, acc_lvl, ce2_lvl, acc2_lvl = step_fn(prefix, codes, keep, n_kept_c)
            loss.backward()
            st["loss"] = st["loss"] + loss.detach()
            st["ce"] = st["ce"] + ce_lvl
            st["acc"] = st["acc"] + acc_lvl
            st["ce2"] = st["ce2"] + ce2_lvl
            st["acc2"] = st["acc2"] + acc2_lvl
        if ddp:
            all_reduce_grads(params)
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update()
        step += 1
        st["gn"] = st["gn"] + gn
        st["kept"] = st["kept"] + n_kept
        st["n"] += 1

        if step % args.log_every == 0 or step == args.steps:
            if ddp:  # loss, per-level CE and accuracy are per-rank sums
                for key in ("loss", "ce", "acc", "ce2", "acc2"):
                    dist.all_reduce(st[key])
            n_log = st["n"]
            kept = max(float(st["kept"]), 1.0)
            sps = (time.time() - st["t"]) / n_log
            loss_m, gn_m = float(st["loss"]) / n_log, float(st["gn"]) / n_log
            ce_l = (st["ce"] / kept).tolist()
            acc_l = (st["acc"] / kept).tolist()
            ce2_l = (st["ce2"] / kept).tolist() if sc else []
            acc2_l = (st["acc2"] / kept).tolist() if sc else []
            mem = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
            log.writerow(
                [
                    step,
                    f"{mult:.4f}",
                    f"{loss_m:.5f}",
                    f"{gn_m:.4f}",
                    kept / (n_log * args.batch_size),
                    f"{sps:.3f}",
                ]
                + [f"{x:.4f}" for x in ce_l]
                + [f"{x:.4f}" for x in acc_l]
                + [f"{x:.4f}" for x in ce2_l]
                + [f"{x:.4f}" for x in acc2_l]
            )
            log_f.flush()
            sc_txt = (
                (
                    " | sc_ce "
                    + " ".join(f"{x:.2f}" for x in ce2_l)
                    + " | sc_acc "
                    + " ".join(f"{x * 100:.0f}" for x in acc2_l)
                )
                if sc
                else ""
            )
            print(
                f"step {step} loss {loss_m:.4f} gn {gn_m:.3f} lr x{mult:.3f} "
                f"{sps:.3f}s/step mem {mem:.1f}G | ce "
                + " ".join(f"{x:.2f}" for x in ce_l)
                + " | acc "
                + " ".join(f"{x * 100:.0f}" for x in acc_l)
                + sc_txt,
                flush=True,
            )
            st = zero_stats()

        if step % args.eval_every == 0 and step < args.steps:
            if ddp:  # guard against drift between ranks
                for p in params:
                    dist.broadcast(p.data, 0)
            run_eval()
        # Checkpoint when due, and stop when <out-dir>/STOP exists (checked on logging steps; the file
        # is removed). Ranks must agree, since checkpointing has a barrier.
        due, stop = False, step == args.stop_at
        if step % args.log_every == 0:
            due = time.time() - last_ckpt > args.ckpt_minutes * 60
            stop_file = (args.out_dir / "STOP").exists()
            if ddp:  # rank 0 decides
                flags = torch.tensor([float(due), float(stop_file)], device=dev)
                dist.broadcast(flags, 0)
                due, stop_file = (bool(x) for x in flags.tolist())
            stop = stop or stop_file
        if due or stop:
            checkpoint()
            last_ckpt = time.time()
        if stop:
            if rank == 0 and (args.out_dir / "STOP").exists():
                (args.out_dir / "STOP").unlink()
            print(f"stopped at step {step}; resume with --resume", flush=True)
            if ddp:
                dist.destroy_process_group()
            return

    checkpoint()
    if rank != 0:
        run_eval(final=True)
        dist.destroy_process_group()
        return
    final = {
        "model": model.trainable_state_dict(),
        "levels": levels,
        "model_config": OmegaConf.to_container(cfg),
        "args": vars(args),
        "step": step,
    }
    if ema is not None:
        ema.swap()
        final["ema_model"] = model.trainable_state_dict()
        ema.swap()
    torch.save(final, args.out_dir / "generator_final.pt")
    run_eval(final=True)
    log_f.close()
    eval_f.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
