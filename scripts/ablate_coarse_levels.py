"""Does NCM generation depend on the coarse levels? Replace levels 0..k-1, let the model generate the rest.

For each k, levels 0..k-1 are fixed and levels k..K-1 are generated greedily, one level per forward
pass (level j sees only levels < j, as in generate()). Fill modes for the fixed levels:
  true      the tokenizer's codes for this board's solution (oracle prefix)
  shuffled  the tokenizer's codes for another board in the batch (a confident, wrong plan)
  random    uniform random codes
k = 0 is ordinary free-running hard generation (all modes agree there). If the solve rate under
`shuffled` / `random` stays close to the k = 0 rate while k grows, the model does not use the coarse
levels it is given; if it collapses, the coarse levels steer the board. For `shuffled` the script
also reports how often the open cells follow the other board's solution (vs. the agreement the two
solutions have anyway).

Run from the repo root:
  python scripts/ablate_coarse_levels.py --task sudoku9 --tokenizer <tok dir> --ckpt <ckpt.pt> \\
      --test-dir <dir with puzzles.pickle> --n 1000
  python scripts/ablate_coarse_levels.py --task sudoku9 --tokenizer <tok dir> --upstream <dir with \\
      config.yaml + generator.pt> --test-dir <dir> --n 1000
  python scripts/ablate_coarse_levels.py --task samurai16 --tokenizer <tok.pt> --ckpt <ckpt.pt> \\
      --data-dir <data> --codes-dir <codes> --n 500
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
    NCMGenerator,
    build_inputs,
    freeze_tokenizer,
    generator_config,
    level_slices,
    samurai_task,
    sudoku9_task,
)

_spec = importlib.util.spec_from_file_location(
    "train_ncm_generator", ROOT / "scripts/train_ncm_generator.py"
)
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

MODES = ("true", "shuffled", "random")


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
    ap.add_argument(
        "--test-dir", type=Path, help="sudoku9: upstream test set (puzzles/solutions.pickle)"
    )
    ap.add_argument("--data-dir", type=Path, help="samurai16: data dir with samurai_16_val.pt")
    ap.add_argument(
        "--codes-dir", type=Path, help="samurai16: codes dir with samurai_16_val_codes.pt"
    )
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument(
        "--ks", type=int, nargs="*", help="numbers of replaced levels (default: all, 0..K)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write all numbers as JSON")
    return ap.parse_args()


def build_model(args, vqvae, levels, vocab, prefix_len, dev):
    if args.upstream:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(args.upstream / "config.yaml").model
        model = NCMGenerator(vqvae, cfg, init_weights=False)
        sd = torch.load(args.upstream / "generator.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
        model.load_trainable_state_dict(
            {k: v for k, v in sd.items() if k not in NCMGenerator.DERIVED_KEYS}
        )
        label = f"upstream release ({args.upstream})"
    else:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        a, samurai = ck["args"], args.task == "samurai16"
        cfg = generator_config(
            levels,
            vocab,
            prefix_len,
            n_layer=a["n_layer"],
            n_embd=a["n_embd"],
            n_head=a["n_head"],
            dropout=0.0,
            rope_base=a["rope_base"],
            use_varlen_attention=samurai,
            varlen_split=samurai,
            varlen_backend="flash",
        )
        model = NCMGenerator(vqvae, cfg)
        model.load_trainable_state_dict(ck["model"])
        if args.ema:
            for p, s in zip([p for p in model.parameters() if p.requires_grad], ck["ema"]):
                p.data.copy_(s.to(p.dtype))
        label = f"{args.ckpt} step {ck['step']} ({'ema' if args.ema else 'raw'})"
    model = model.to(dev).eval()
    model.use_flex_attention = False  # dense mask: flex outside torch.compile is unfused and slow
    return model, label


def batches(args, task, vqvae, levels, dev):
    """Yields (prefix ids, true codes, target ids)."""
    if args.task == "sudoku9":
        puzzles, solutions = tr.load_upstream_test(args.test_dir, args.n, dev)
        for i in range(0, puzzles.shape[0], args.bs):
            prefix, target = puzzles[i : i + args.bs].long(), solutions[i : i + args.bs].long()
            with torch.autocast(dev.type, enabled=False):
                codes = vqvae.encode(target).long()
            yield prefix, codes, target
    else:
        src = tr.CodesSource(
            args.data_dir / "samurai_16_val.pt", args.codes_dir / "samurai_16_val_codes.pt", levels
        )
        n = min(args.n, src.n)
        for i in range(0, n, args.bs):
            prefix, codes, _, target = src.get(torch.arange(i, min(n, i + args.bs)), dev)
            yield prefix, codes, target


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
    model, label = build_model(args, vqvae, levels, vocab, prefix_len, dev)
    task = sudoku9_task() if args.task == "sudoku9" else samurai_task(16)
    ks = args.ks if args.ks else list(range(K + 1))
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16)
    print(f"{args.task}: {label}\nlevels {levels} (K={K}), vocab {vocab}")

    @torch.no_grad()
    def complete(prefix, codes, k):
        codes = codes.clone()
        for j in range(k, K):
            with amp():
                logits = model(build_inputs(model, prefix, codes))
            codes[:, sl[j]] = logits[:, sl[j], : vocab[j]].argmax(-1)
        return codes

    @torch.no_grad()
    def decode(codes):
        with amp():
            return vqvae.decoder(vqvae.vq.idx_to_z_q(codes)).argmax(-1)

    def fill(mode, gt, k):
        codes = gt.clone()
        if mode == "shuffled" and k:
            end = sl[k - 1].stop
            codes[:, :end] = gt.roll(1, 0)[:, :end]
        elif mode == "random":
            for j in range(k):
                codes[:, sl[j]] = torch.randint(
                    vocab[j], (gt.shape[0], levels[j]), generator=gen, device=gt.device
                )
        return codes

    keys = ("solved", "blank", "clues", "follow", "chance")
    acc = {(m, k): {x: [] for x in keys} for m in MODES for k in ks}
    t0 = time.time()
    n_boards = 0
    for prefix, gt, target in batches(args, task, vqvae, levels, dev):
        n_boards += prefix.shape[0]
        clues = task.clues(prefix)
        blank = clues < 0
        ref = task.cells(target)
        other = np.roll(ref, 1, axis=0)  # the board whose codes `shuffled` uses
        free = None
        for k in ks:
            for m in MODES:
                if k == 0 and free is not None:  # all modes are the free run at k = 0
                    r = free
                else:
                    codes = complete(prefix, fill(m, gt, k), k)
                    tokens = decode(codes)
                    s = task.score(prefix, tokens, target)
                    cells = task.cells(tokens)
                    r = {
                        "solved": s["violations"] == 0,
                        "blank": np.array(
                            [(c[b] == t[b]).mean() for c, t, b in zip(cells, ref, blank)]
                        ),
                        "clues": s["clue_kept"],
                        "follow": np.array(
                            [(c[b] == o[b]).mean() for c, o, b in zip(cells, other, blank)]
                        ),
                        "chance": np.array(
                            [(t[b] == o[b]).mean() for t, o, b in zip(ref, other, blank)]
                        ),
                    }
                    if k == 0:
                        free = r
                for x in keys:
                    acc[(m, k)][x].append(r[x])
    print(f"{n_boards} boards, {time.time() - t0:.0f} s\n")

    res = {
        f"{m}/{k}": {x: float(np.concatenate(v).mean()) for x, v in acc[(m, k)].items()}
        for m, k in acc
    }
    cum = np.cumsum([0] + levels)
    print(
        "levels      codes  |  solved %                 |  open-cell acc %          |  shuffled: open cells"
    )
    print(
        "replaced    fixed  |   true shuffled  random   |   true shuffled  random   |  follow other board"
    )
    for k in ks:
        name = "none" if k == 0 else f"0..{k - 1}"
        r = [res[f"{m}/{k}"] for m in MODES]
        print(
            f"{name:9} {cum[k]:6d}   | {r[0]['solved'] * 100:6.1f} {r[1]['solved'] * 100:8.1f} {r[2]['solved'] * 100:7.1f}   "
            f"| {r[0]['blank'] * 100:6.1f} {r[1]['blank'] * 100:8.1f} {r[2]['blank'] * 100:7.1f}   "
            f"| {r[1]['follow'] * 100:5.1f} (chance {r[1]['chance'] * 100:.1f})"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "model": label,
                    "task": args.task,
                    "levels": levels,
                    "n": n_boards,
                    "results": res,
                },
                indent=1,
            )
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
