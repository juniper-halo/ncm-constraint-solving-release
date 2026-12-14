"""Cell-reveal baseline for plan steering: instead of solution A's codes, reveal r of A's cell values as
extra clues and let the generator run free. Two choices of revealed cells:
  diff   r cells where A and B differ (best case: every revealed cell discriminates)
  blank  r random blank cells of the multi-solution puzzle (untargeted, like codes are)
Reports output = A / = B / another valid / invalid and the share of A-vs-B differing cells that follow A,
next to the bits revealed (r * log2 9) and, for reference, the bits in code prefixes (levels * log2 vocab).
Puzzles are built exactly as in plan_steering.py (same seeds), so the numbers line up with steer_r9.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_steering import make_multi  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--reveals", type=int, nargs="*", default=[0, 1, 2, 4, 8])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    spec = importlib.util.spec_from_file_location("tr", args.repo / "scripts/train_ncm_generator.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    from approaches.ncm.generator import (NCMGenerator, build_inputs, freeze_tokenizer,
                                          generator_config, level_slices, sudoku9_task)

    dev = torch.device("cuda")
    task = sudoku9_task()
    pos = task.cell_pos

    P, S = tr.load_upstream_test(args.test_dir, args.n, "cpu")
    pc, sc = task.clues(P), task.cells(S)
    with Pool(args.workers) as pool:
        made = pool.map(make_multi, [(pc[i].tolist(), sc[i].tolist(), i) for i in range(len(pc))])
    keep = [i for i, m in enumerate(made) if m is not None]
    made = [made[i] for i in keep]
    multi = np.array([m[0] for m in made])
    A = np.array([m[1] for m in made])
    B = np.array([m[2] for m in made])
    print(f"{len(made)} multi-solution puzzles", flush=True)

    vqvae, prefix_len = tr.load_tokenizer("sudoku9", args.tokenizer)
    vqvae = freeze_tokenizer(vqvae, dev)
    levels, vocab = list(vqvae.vq.levels), list(vqvae.vq.vqvae_vocab_sizes)
    K, sl = len(levels), level_slices(levels)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "args" not in ck:  # upstream release: generator.pt next to its config.yaml
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(args.ckpt.parent / "config.yaml").model
        model = NCMGenerator(vqvae, cfg, init_weights=False)
        model.load_trainable_state_dict(
            {k: v for k, v in ck["model"].items() if k not in NCMGenerator.DERIVED_KEYS})
        ck["step"] = "upstream release"
    else:
        a = ck["args"]
        cfg = generator_config(levels, vocab, prefix_len, n_layer=a["n_layer"], n_embd=a["n_embd"],
                               n_head=a["n_head"], dropout=0.0, rope_base=a["rope_base"])
        model = NCMGenerator(vqvae, cfg)
        model.load_trainable_state_dict(ck["model"])
    model = model.to(dev).eval()
    model.use_flex_attention = False
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    code_bits = np.cumsum([0] + [l * math.log2(v) for l, v in zip(levels, vocab)])
    print(f"{args.ckpt} step {ck['step']}; code-prefix bits by levels fixed: "
          + " ".join(f"{b:.0f}" for b in code_bits), flush=True)

    @torch.no_grad()
    def generate(prefix):
        codes = torch.zeros(prefix.shape[0], sum(levels), dtype=torch.long, device=dev)
        for j in range(K):
            with amp():
                logits = model(build_inputs(model, prefix, codes))
            codes[:, sl[j]] = logits[:, sl[j], : vocab[j]].argmax(-1)
        with amp():
            return vqvae.decoder(vqvae.vq.idx_to_z_q(codes)).argmax(-1)

    def prefix_tokens(cells):
        t = P[keep].long().clone()
        arr = torch.from_numpy(cells).long()
        t[:, pos + 1] = torch.where(arr >= 0, arr + 1, torch.zeros_like(arr))
        return t

    rng = np.random.default_rng(0)
    res = {}
    t0 = time.time()
    for mode in ("diff", "blank"):
        for r in args.reveals:
            if mode == "blank" and r == 0:
                res["blank/0"] = res["diff/0"]
                continue
            acc = {x: [] for x in ("eq_fed", "eq_other", "other_valid", "invalid", "follow_fed", "follow_other")}
            for fed, oth in ((A, B), (B, A)):
                cells = multi.copy()
                for i in range(len(cells)):
                    D = np.flatnonzero(fed[i] != oth[i])
                    pool_ = D if mode == "diff" else np.flatnonzero(multi[i] < 0)
                    pick = rng.choice(pool_, size=min(r, len(pool_)), replace=False)
                    cells[i, pick] = fed[i, pick]
                prefix_all = prefix_tokens(cells)
                for s in range(0, len(cells), args.bs):
                    prefix = prefix_all[s : s + args.bs].to(dev)
                    toks = generate(prefix)
                    out = task.cells(toks)
                    viol = task.score(prefix, toks, None)["violations"]
                    f, o = fed[s : s + args.bs], oth[s : s + args.bs]
                    valid = viol == 0
                    eqf, eqo = (out == f).all(1), (out == o).all(1)
                    D = f != o
                    acc["eq_fed"].append(eqf); acc["eq_other"].append(eqo)
                    acc["other_valid"].append(valid & ~eqf & ~eqo); acc["invalid"].append(~valid)
                    acc["follow_fed"].append(np.array([(c[d] == x[d]).mean() for c, x, d in zip(out, f, D)]))
                    acc["follow_other"].append(np.array([(c[d] == x[d]).mean() for c, x, d in zip(out, o, D)]))
            res[f"{mode}/{r}"] = {k: float(np.concatenate(v).astype(float).mean()) for k, v in acc.items()}
            print(f"  {mode} r={r}: {time.time() - t0:.0f} s", flush=True)

    print("\nrevealed cells of the fed solution (bits = r*log2 9) | =fed  =other  oth.valid  invalid | follow fed/other")
    for mode in ("diff", "blank"):
        for r in args.reveals:
            x = res[f"{mode}/{r}"]
            print(f"{mode:5s} r={r:<2d} ({r * math.log2(9):5.1f} bits) | {x['eq_fed'] * 100:5.1f} {x['eq_other'] * 100:6.1f} "
                  f"{x['other_valid'] * 100:9.1f} {x['invalid'] * 100:8.1f} | {x['follow_fed'] * 100:5.1f} / {x['follow_other'] * 100:5.1f}")
    args.out.write_text(json.dumps(dict(ckpt=str(args.ckpt), n=len(made), code_bits=code_bits.tolist(),
                                        results=res), indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
