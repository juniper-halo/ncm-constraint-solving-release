"""Plan steering: do NCM coarse codes *choose* between valid solutions?

Take 9x9 test puzzles, remove clues (random order, cumulatively) until the puzzle has >= 2 solutions,
and keep two of them, A and B. Encode A and B with the tokenizer. For k = 0..K give the generator the
codes of A (or B) for levels 0..k-1 and let it generate the rest. Report how often the output is
A, B, another valid solution, or invalid, and on the cells where A and B differ, how often the output
follows the solution whose codes it was given. Also: how much the tokenizer's own prefix decode
z_hat(k) already says about those cells (does the code carry the choice, or does the generator?).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

# ----------------------------------------------------------------------------- 9x9 solver
UNITS = []
for i in range(9):
    UNITS.append([i * 9 + c for c in range(9)])
    UNITS.append([r * 9 + i for r in range(9)])
for br in range(3):
    for bc in range(3):
        UNITS.append([(br * 3 + i) * 9 + bc * 3 + j for i in range(3) for j in range(3)])
PEERS = [sorted({p for u in UNITS if c in u for p in u} - {c}) for c in range(81)]


def solutions(grid, limit):
    """grid: list of 81 ints (-1 blank, 0..8). Returns up to `limit` solutions (lists)."""
    g = list(grid)
    cand = [0] * 81
    for c in range(81):
        if g[c] < 0:
            m = 0x1FF
            for p in PEERS[c]:
                if g[p] >= 0:
                    m &= ~(1 << g[p])
            cand[c] = m
    out = []

    def rec():
        best, bm, bn = -1, 0, 10
        for c in range(81):
            if g[c] < 0:
                m = 0x1FF
                for p in PEERS[c]:
                    if g[p] >= 0:
                        m &= ~(1 << g[p])
                n = bin(m).count("1")
                if n < bn:
                    best, bm, bn = c, m, n
                    if n <= 1:
                        break
        if best < 0:
            out.append(list(g))
            return len(out) >= limit
        if bn == 0:
            return False
        for d in range(9):
            if bm >> d & 1:
                g[best] = d
                if rec():
                    return True
        g[best] = -1
        return False

    rec()
    return out


def make_multi(args_):
    """(puzzle cells, solution cells, seed) -> (multi puzzle, A, B, n_removed, n_solutions<=cap)."""
    puz, sol, seed = args_
    rng = random.Random(seed)
    given = [c for c in range(81) if puz[c] >= 0]
    rng.shuffle(given)
    g = list(puz)
    for i, c in enumerate(given[:20]):
        g[c] = -1
        s = solutions(g, 2)
        if len(s) >= 2:
            B = s[0] if s[0] != list(sol) else s[1]
            n = len(solutions(g, 50))
            return g, list(sol), B, i + 1, n
    return None


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    spec = importlib.util.spec_from_file_location("tr", args.repo / "scripts/train_ncm_generator.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    from approaches.ncm.generator import (NCMGenerator, build_inputs, freeze_tokenizer,
                                          generator_config, level_slices, sudoku9_task)

    def build_model(ckpt, vqvae, levels, vocab, prefix_len, dev):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "args" not in ck:  # upstream release: generator.pt next to its config.yaml
            from omegaconf import OmegaConf

            cfg = OmegaConf.load(Path(ckpt).parent / "config.yaml").model
            model = NCMGenerator(vqvae, cfg, init_weights=False)
            model.load_trainable_state_dict(
                {k: v for k, v in ck["model"].items() if k not in NCMGenerator.DERIVED_KEYS})
            label = f"{ckpt} (upstream release)"
        else:
            a = ck["args"]
            cfg = generator_config(levels, vocab, prefix_len, n_layer=a["n_layer"], n_embd=a["n_embd"],
                                   n_head=a["n_head"], dropout=0.0, rope_base=a["rope_base"])
            model = NCMGenerator(vqvae, cfg)
            model.load_trainable_state_dict(ck["model"])
            label = f"{ckpt} step {ck['step']} (raw)"
        model = model.to(dev).eval()
        model.use_flex_attention = False
        return model, label
    dev = torch.device("cuda")
    task = sudoku9_task()
    pos = task.cell_pos

    # --- multi-solution puzzles (CPU)
    t0 = time.time()
    P, S = tr.load_upstream_test(args.test_dir, args.n, "cpu")
    pc, sc = task.clues(P), task.cells(S)
    with Pool(args.workers) as pool:
        made = pool.map(make_multi, [(pc[i].tolist(), sc[i].tolist(), i) for i in range(len(pc))])
    keep = [i for i, m in enumerate(made) if m is not None]
    made = [made[i] for i in keep]
    n_rm = np.array([m[3] for m in made])
    n_sol = np.array([m[4] for m in made])
    diff = np.array([sum(a != b for a, b in zip(m[1], m[2])) for m in made])
    print(f"multi-solution puzzles: {len(made)}/{len(pc)} in {time.time() - t0:.0f} s; clues removed "
          f"mean {n_rm.mean():.2f}; solutions (cap 50) median {np.median(n_sol):.0f}, "
          f"==2 for {np.mean(n_sol == 2) * 100:.0f}%; A/B differ in {diff.mean():.1f} cells "
          f"(median {np.median(diff):.0f})", flush=True)

    def to_tokens(cells_list, template, offset):
        t = template.clone()
        arr = torch.tensor(cells_list, dtype=torch.long)
        t[:, pos + offset] = torch.where(arr >= 0, arr + 1, torch.zeros_like(arr))
        return t

    prefix_all = to_tokens([m[0] for m in made], P[keep].long(), 1)
    A_all = to_tokens([m[1] for m in made], S[keep].long(), 0)
    B_all = to_tokens([m[2] for m in made], S[keep].long(), 0)
    assert (task.cells(A_all) == sc[keep]).all()

    # --- model
    vqvae, prefix_len = tr.load_tokenizer("sudoku9", args.tokenizer)
    vqvae = freeze_tokenizer(vqvae, dev)
    levels, vocab = list(vqvae.vq.levels), list(vqvae.vq.vqvae_vocab_sizes)
    K, sl = len(levels), level_slices(levels)
    model, label = build_model(args.ckpt, vqvae, levels, vocab, prefix_len, dev)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    print(label, levels, flush=True)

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

    @torch.no_grad()
    def prefix_decodes(target):
        with amp():
            z = vqvae._encode_pre_quant(target)
        _, z_hats = vqvae.vq.z_to_idx(z, return_zhats=True)
        out = []
        for zk in z_hats:
            with amp():
                out.append(task.cells(vqvae.decoder(zk).argmax(-1)))
        return out  # K arrays (b, 81): decode after levels 0..k

    keys = ["eq_fed", "eq_other", "other_valid", "invalid", "follow_fed", "follow_other",
            "tok_follow_fed", "tok_follow_other"]
    acc = {k: {x: [] for x in keys} for k in range(K + 1)}
    t0 = time.time()
    for i in range(0, len(made), args.bs):
        prefix = prefix_all[i : i + args.bs].to(dev)
        for fed, oth in ((A_all, B_all), (B_all, A_all)):
            f_t, o_t = fed[i : i + args.bs].to(dev), oth[i : i + args.bs].to(dev)
            with torch.autocast("cuda", enabled=False):
                codes = vqvae.encode(f_t).long()
            fc, oc = task.cells(f_t), task.cells(o_t)
            D = fc != oc
            pdec = prefix_decodes(f_t)
            for k in range(K + 1):
                tokens = decode(complete(prefix, codes, k))
                cells = task.cells(tokens)
                s = task.score(prefix, tokens, f_t)
                valid = s["violations"] == 0
                eqf, eqo = (cells == fc).all(1), (cells == oc).all(1)
                r = dict(eq_fed=eqf, eq_other=eqo, other_valid=valid & ~eqf & ~eqo, invalid=~valid,
                         follow_fed=np.array([(c[d] == f[d]).mean() for c, f, d in zip(cells, fc, D)]),
                         follow_other=np.array([(c[d] == o[d]).mean() for c, o, d in zip(cells, oc, D)]))
                if k == 0:
                    r["tok_follow_fed"] = r["tok_follow_other"] = np.full(len(cells), np.nan)
                else:
                    pk = pdec[k - 1]
                    r["tok_follow_fed"] = np.array([(c[d] == f[d]).mean() for c, f, d in zip(pk, fc, D)])
                    r["tok_follow_other"] = np.array([(c[d] == o[d]).mean() for c, o, d in zip(pk, oc, D)])
                for x in keys:
                    acc[k][x].append(np.asarray(r[x], dtype=float))
        print(f"  batch {i}: {time.time() - t0:.0f} s", flush=True)

    res = {k: {x: float(np.nanmean(np.concatenate(v))) for x, v in acc[k].items()} for k in acc}
    cum = np.cumsum([0] + levels)
    print(f"\n{len(made)} puzzles x 2 fed solutions; '%' columns are output = fed / other / another "
          f"valid / invalid; follow = share of differing cells matching the fed / other solution")
    print("fixed levels  codes |  =fed  =other  oth.valid invalid | gen follow fed/other | tokenizer prefix fed/other")
    for k in range(K + 1):
        r = res[k]
        name = "none" if k == 0 else f"0..{k - 1}"
        print(f"{name:11s} {cum[k]:6d} | {r['eq_fed'] * 100:5.1f} {r['eq_other'] * 100:6.1f} "
              f"{r['other_valid'] * 100:8.1f} {r['invalid'] * 100:7.1f} | "
              f"{r['follow_fed'] * 100:6.1f} / {r['follow_other'] * 100:5.1f}       | "
              f"{r['tok_follow_fed'] * 100:6.1f} / {r['tok_follow_other'] * 100:5.1f}")
    args.out.write_text(json.dumps(dict(model=label, levels=levels, n=len(made),
                                        removed_mean=float(n_rm.mean()), n_sol=n_sol.tolist(),
                                        diff=diff.tolist(), results=res), indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
