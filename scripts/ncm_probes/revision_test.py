"""Revision test for NCM §4.4 ("later levels correct earlier partial solutions").

(A) Observational, free-running greedy generation on unique-solution test puzzles: decode the board
    after each generated level (cumulative prefix z_hat(k)) and count, on blank cells, how each level
    changes the board: wrong->right (correction), right->wrong (break), wrong->other wrong, and the
    share of blank cells right. The same counts for the tokenizer's own prefix decode of the true
    solution show what plain coarse-to-fine refinement does without any generator error.
    Also: of cells that the generated prefix gets wrong at level k although the oracle prefix gets
    them right ("generator errors"), how many are right in the final board.
(B) Interventional: encode a corrupted solution (m swaps of two blank cells in one row, which breaks
    column/box constraints), give its codes for levels 0..k-1, generate the rest. If later levels
    correct earlier partial solutions, the output returns to the true (unique) solution.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--swaps", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    spec = importlib.util.spec_from_file_location("tr", args.repo / "scripts/train_ncm_generator.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    from approaches.ncm.generator import NCMGenerator, build_inputs, freeze_tokenizer, level_slices, sudoku9_task
    from omegaconf import OmegaConf

    dev = torch.device("cuda")
    task = sudoku9_task()
    pos = task.cell_pos
    vqvae, prefix_len = tr.load_tokenizer("sudoku9", args.tokenizer)
    vqvae = freeze_tokenizer(vqvae, dev)
    vq = vqvae.vq
    levels, vocab = list(vq.levels), list(vq.vqvae_vocab_sizes)
    K, sl = len(levels), level_slices(levels)
    cfg = OmegaConf.load(args.ckpt.parent / "config.yaml").model
    model = NCMGenerator(vqvae, cfg, init_weights=False)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)["model"]
    model.load_trainable_state_dict({k: v for k, v in sd.items() if k not in NCMGenerator.DERIVED_KEYS})
    model = model.to(dev).eval()
    model.use_flex_attention = False
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

    @torch.no_grad()
    def complete(prefix, codes, k):
        codes = codes.clone()
        for j in range(k, K):
            with amp():
                logits = model(build_inputs(model, prefix, codes))
            codes[:, sl[j]] = logits[:, sl[j], : vocab[j]].argmax(-1)
        return codes

    @torch.no_grad()
    def prefix_boards(codes):
        """Board (b, 81) decoded from the cumulative z_hat after each level 0..K-1 (as idx_to_z_q)."""
        L = levels[-1]
        z_hat = torch.zeros(codes.shape[0], L, vq.embed_dim, device=dev)
        out, acc = [], 0
        for i, lv in enumerate(levels):
            e = vq.embeddings[i](codes[:, acc : acc + lv])
            zq = vq._up_to_full(e, i, L) if i != K - 1 else e
            z_hat = z_hat + vq._apply_quant_resi(zq, i)
            acc += lv
            with amp():
                out.append(task.cells(vqvae.decoder(z_hat).argmax(-1)))
        return out

    P, S = tr.load_upstream_test(args.test_dir, args.n, "cpu")
    P, S = P.long(), S.long()
    rng = np.random.default_rng(0)

    # ---------------- (A) observational
    trans = {"gen": np.zeros((K, 4)), "oracle": np.zeros((K, 4))}  # w->r, r->w, w->w', unchanged
    right = {"gen": np.zeros(K), "oracle": np.zeros(K)}
    gen_err_fixed, gen_err_total = np.zeros(K), np.zeros(K)
    n_blank_total, solved, n = 0, 0, 0
    t0 = time.time()
    for i in range(0, len(P), args.bs):
        prefix, sol = P[i : i + args.bs].to(dev), S[i : i + args.bs].to(dev)
        ref = task.cells(sol)
        blank = task.clues(prefix) < 0
        with torch.autocast("cuda", enabled=False):
            true_codes = vqvae.encode(sol).long()
        gen = complete(prefix, torch.zeros_like(true_codes), 0)
        boards = {"gen": prefix_boards(gen), "oracle": prefix_boards(true_codes)}
        s = task.score(prefix, vqvae.decoder(vq.idx_to_z_q(gen)).argmax(-1), sol)
        solved += int((s["violations"] == 0).sum())
        n += len(ref)
        n_blank_total += int(blank.sum())
        for name, bl in boards.items():
            prev = None
            for k in range(K):
                cur = bl[k]
                ok = (cur == ref) & blank
                right[name][k] += ok.sum()
                if prev is not None:
                    pok = (prev == ref) & blank
                    ch = (cur != prev) & blank
                    trans[name][k] += [(~pok & ok).sum(), (pok & ~ok).sum(),
                                       (ch & ~pok & ~ok).sum(), (~ch & blank).sum()]
                prev = cur
        g, o, fin = boards["gen"], boards["oracle"], boards["gen"][-1]
        for k in range(K - 1):
            err = blank & (g[k] != ref) & (o[k] == ref)
            gen_err_total[k] += err.sum()
            gen_err_fixed[k] += (err & (fin == ref)).sum()
        print(f"  A batch {i}: {time.time() - t0:.0f} s", flush=True)

    print(f"\n(A) {n} unique-solution boards, greedy: solved {solved / n * 100:.1f}%")
    print("level codes | blank right %: gen  oracle | gen transitions per 100 blank cells: w->r  r->w  w->w' | oracle: w->r  r->w | gen errors (oracle right) at this level: % of blank, % fixed by end")
    cum = np.cumsum(levels)
    resA = []
    for k in range(K):
        tg, to = trans["gen"][k] / n_blank_total * 100, trans["oracle"][k] / n_blank_total * 100
        ge = gen_err_total[k] / n_blank_total * 100
        fx = gen_err_fixed[k] / max(1, gen_err_total[k]) * 100
        rg, ro = right["gen"][k] / n_blank_total * 100, right["oracle"][k] / n_blank_total * 100
        resA.append(dict(level=k, codes=int(cum[k]), right_gen=rg, right_oracle=ro, gen_wr=tg[0], gen_rw=tg[1],
                         gen_ww=tg[2], or_wr=to[0], or_rw=to[1], gen_err=ge, gen_err_fixed=fx))
        print(f"L{k:<3d} {cum[k]:5d} | {rg:5.1f} {ro:6.1f} | {tg[0]:5.1f} {tg[1]:5.1f} {tg[2]:5.1f} | {to[0]:5.1f} {to[1]:5.1f} | "
              f"{ge:5.1f} {fx:5.1f}" if k < K - 1 else
              f"L{k:<3d} {cum[k]:5d} | {rg:5.1f} {ro:6.1f} | {tg[0]:5.1f} {tg[1]:5.1f} {tg[2]:5.1f} | {to[0]:5.1f} {to[1]:5.1f} |")

    # ---------------- (B) interventional: corrupted partial solution, does generation return to the truth?
    resB = {}
    for m in args.swaps:
        acc = {k: {"true": [], "corrupt": [], "other": [], "fixed_cells": []} for k in range(K + 1)}
        for i in range(0, len(P), args.bs):
            prefix, sol = P[i : i + args.bs].to(dev), S[i : i + args.bs].to(dev)
            ref, clues = task.cells(sol), task.clues(prefix)
            bad = ref.copy()
            swapped = np.zeros_like(bad, dtype=bool)
            for b in range(len(bad)):
                rows = rng.permutation(9)
                done = 0
                for r in rows:
                    cells = [r * 9 + c for c in range(9) if clues[b, r * 9 + c] < 0 and not swapped[b, r * 9 + c]]
                    if len(cells) < 2:
                        continue
                    a, c2 = rng.choice(cells, 2, replace=False)
                    bad[b, a], bad[b, c2] = bad[b, c2], bad[b, a]
                    swapped[b, [a, c2]] = True
                    done += 1
                    if done == m:
                        break
            bad_tok = sol.clone()
            bad_tok[:, pos] = torch.from_numpy(bad + 1).to(dev)
            with torch.autocast("cuda", enabled=False):
                bad_codes = vqvae.encode(bad_tok).long()
            for k in range(K + 1):
                out = complete(prefix, bad_codes, k)
                cells = task.cells(vqvae.decoder(vq.idx_to_z_q(out)).argmax(-1))
                v = task.score(prefix, vqvae.decoder(vq.idx_to_z_q(out)).argmax(-1), sol)["violations"]
                eq_t = (cells == ref).all(1)
                eq_c = (cells == bad).all(1)
                acc[k]["true"].append(eq_t & (v == 0))
                acc[k]["corrupt"].append(eq_c)
                acc[k]["other"].append(~eq_t & ~eq_c)
                acc[k]["fixed_cells"].append(np.array([(c[s_] == t[s_]).mean() for c, t, s_ in zip(cells, ref, swapped)]))
        resB[m] = {k: {x: float(np.concatenate(v).astype(float).mean()) for x, v in d.items()} for k, d in acc.items()}
        print(f"\n(B) {m} swap(s) of two blank cells in a row; codes of the corrupted board fixed for levels 0..k-1")
        print("levels fixed  codes | output = true solution  = corrupted board  other | swapped cells back to true value %")
        cum0 = np.concatenate([[0], cum])
        for k in range(K + 1):
            r = resB[m][k]
            name = "none" if k == 0 else f"0..{k - 1}"
            print(f"{name:11s} {cum0[k]:6d} | {r['true'] * 100:8.1f} {r['corrupt'] * 100:16.1f} {r['other'] * 100:9.1f} | {r['fixed_cells'] * 100:6.1f}")

    args.out.write_text(json.dumps(dict(ckpt=str(args.ckpt), n=n, solved=solved / n, A=resA, B=resB), indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
