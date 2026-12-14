"""Is the right plan in the NCM generator's distribution? Sample many completions, keep the one that checks.

Round 0 is ordinary greedy generation. Every later round samples levels 0..S-1 at --temperature
(S = --sample-levels, default all) and fills the remaining levels greedily, one level per forward
pass as in generate(). Each completion is decoded and scored against the puzzle's constraints, which
are free to check in Sudoku. For n = 1, 2, 4, ..., N the script reports
  any@n     some completion among the first n solves the board (an oracle picks)
  pick@n    the completion with the fewest violations among the first n solves it (no oracle;
            ties go to the earliest, so pick@1 is the greedy solve rate)
  open@n    open-cell accuracy of that picked completion
`solved` means zero violations in the decoded board, as in ablate_coarse_levels.py.

Run from the repo root (model and data arguments as in ablate_coarse_levels.py):
  python scripts/sample_verify.py --task samurai16 --tokenizer <tok.pt> --ckpt <ckpt.pt> \\
      --data-dir <data> --codes-dir <codes> --n 500 --samples 256 --sample-levels 7
  python scripts/sample_verify.py --task sudoku9 --tokenizer <tok dir> --upstream <dir> \\
      --test-dir <dir> --n 1000 --samples 256
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from approaches.ncm.generator import (
    build_inputs,
    freeze_tokenizer,
    level_slices,
    samurai_task,
    sudoku9_task,
)

_spec = importlib.util.spec_from_file_location(
    "ablate_coarse_levels", ROOT / "scripts/ablate_coarse_levels.py"
)
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)
tr = ab.tr


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", choices=["sudoku9", "samurai16"], required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", type=Path, help="checkpoint written by train_ncm_generator.py")
    src.add_argument(
        "--upstream", type=Path, help="released upstream dir (config.yaml + generator.pt)"
    )
    ap.add_argument("--ema", action="store_true", help="with --ckpt: use the EMA weights")
    ap.add_argument("--test-dir", type=Path, help="sudoku9: upstream test set")
    ap.add_argument("--data-dir", type=Path, help="samurai16: data dir with samurai_16_val.pt")
    ap.add_argument("--codes-dir", type=Path, help="samurai16: codes dir")
    ap.add_argument("--n", type=int, default=1000, help="boards")
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--samples", type=int, default=64, help="completions per board (incl. greedy)")
    ap.add_argument(
        "--sample-levels",
        type=int,
        help="sample levels 0..S-1, fill the rest greedily (default: sample all levels)",
    )
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write all numbers as JSON")
    return ap.parse_args()


def main():
    args = parse_args()
    dev = torch.device("cuda")
    if args.task == "samurai16":
        from torch.nn.attention import activate_flash_attention_impl

        torch.backends.cuda.enable_cudnn_sdp(False)
        activate_flash_attention_impl("FA3")
    vqvae, prefix_len = tr.load_tokenizer(args.task, args.tokenizer)
    vqvae = freeze_tokenizer(vqvae, dev)
    levels, vocab = list(vqvae.vq.levels), list(vqvae.vq.vqvae_vocab_sizes)
    K, sl = len(levels), level_slices(levels)
    S = K if args.sample_levels is None else args.sample_levels
    model, label = ab.build_model(args, vqvae, levels, vocab, prefix_len, dev)
    task = sudoku9_task() if args.task == "sudoku9" else samurai_task(16)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16)
    print(
        f"{args.task}: {label}\nlevels {levels} (K={K}), vocab {vocab}\n"
        f"{args.samples} completions per board (round 0 greedy), sampling levels 0..{S - 1} "
        f"at T={args.temperature}, rest greedy"
    )

    @torch.no_grad()
    def complete(prefix, sample):
        codes = torch.zeros(prefix.shape[0], sum(levels), dtype=torch.long, device=dev)
        for j in range(K):
            with amp():
                logits = model(build_inputs(model, prefix, codes))[:, sl[j], : vocab[j]].float()
            if sample and j < S:
                p = (logits / args.temperature).softmax(-1)
                codes[:, sl[j]] = torch.multinomial(p.reshape(-1, vocab[j]), 1, generator=gen).view(
                    p.shape[:2]
                )
            else:
                codes[:, sl[j]] = logits.argmax(-1)
        return codes

    @torch.no_grad()
    def decode(codes):
        with amp():
            return vqvae.decoder(vqvae.vq.idx_to_z_q(codes)).argmax(-1)

    # per board and round: violations, open-cell accuracy
    viol, blank_acc = [], []
    t0 = time.time()
    for prefix, _, target in ab.batches(args, task, vqvae, levels, dev):
        blank = task.clues(prefix) < 0
        ref = task.cells(target)
        v = np.zeros((prefix.shape[0], args.samples), dtype=np.int64)
        a = np.zeros((prefix.shape[0], args.samples))
        for r in range(args.samples):
            tokens = decode(complete(prefix, sample=r > 0))
            v[:, r] = task.score(prefix, tokens, None)["violations"]
            cells = task.cells(tokens)
            a[:, r] = [(c[b] == t[b]).mean() for c, t, b in zip(cells, ref, blank)]
        viol.append(v)
        blank_acc.append(a)
        done = sum(x.shape[0] for x in viol)
        print(
            f"  {done} boards, {time.time() - t0:.0f} s; greedy solved "
            f"{(np.concatenate(viol)[:, 0] == 0).mean() * 100:.1f}%, "
            f"any of {args.samples} {(np.concatenate(viol) == 0).any(1).mean() * 100:.1f}%",
            flush=True,
        )
    viol, blank_acc = np.concatenate(viol), np.concatenate(blank_acc)
    rows = np.arange(viol.shape[0])

    ns = sorted(
        {1 << i for i in range(args.samples.bit_length()) if 1 << i <= args.samples}
        | {args.samples}
    )
    res = {}
    print(f"\n{viol.shape[0]} boards, {time.time() - t0:.0f} s\n")
    print("    n  |  any@n %  pick@n %  open@n %  | mean min violations")
    for n in ns:
        pick = viol[:, :n].argmin(1)  # first completion with the fewest violations
        r = {
            "any": float((viol[:, :n] == 0).any(1).mean()),
            "pick": float((viol[rows, pick] == 0).mean()),
            "open": float(blank_acc[rows, pick].mean()),
            "min_viol": float(viol[:, :n].min(1).mean()),
        }
        res[n] = r
        print(
            f"{n:5d}  | {r['any'] * 100:7.1f} {r['pick'] * 100:8.1f} {r['open'] * 100:8.1f}"
            f"   | {r['min_viol']:.1f}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "model": label,
                    "task": args.task,
                    "n": int(viol.shape[0]),
                    "samples": args.samples,
                    "sample_levels": S,
                    "temperature": args.temperature,
                    "results": {str(n): r for n, r in res.items()},
                },
                indent=1,
            )
        )
        np.savez_compressed(args.out.with_suffix(".npz"), violations=viol, open_acc=blank_acc)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
