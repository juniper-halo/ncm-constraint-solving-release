"""Determination order: at which tokenizer level does each cell's digit lock in, and does that order
track how hard the cell is for a solver given the puzzle?

For each board: encode the solution, decode every cumulative prefix z_hat(k), and record for each cell
the first level k after which the decoded digit is correct at every later level ("lock level"; K = never).
Separately, run constraint propagation (naked + hidden singles, rounds applied in parallel) from the
puzzle's givens: round 0 = given, round r = fixed in round r, -1 = not fixed by propagation (needs search).

Reports: lock-level distribution per difficulty class, per-board Spearman(lock, round) on blank cells,
and how much of the lock-level variance is explained by grid / box / row / column / digit (eta^2).
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------------------- geometry
def sudoku_geometry(n: int, n_grids: int, overlap_groups=None):
    """Return (n_flat, flat->unique map, units as unique-id arrays, per-flat (grid, row, col, box))."""
    br = bc = int(round(n ** 0.5))
    n_flat = n_grids * n * n
    if overlap_groups is None:
        uniq = np.arange(n_flat)
    else:
        uniq = np.empty(n_flat, dtype=np.int64)
        for u, grp in enumerate(overlap_groups):
            for i in grp:
                uniq[i] = u
    units = []
    for g in range(n_grids):
        base = g * n * n
        for r in range(n):
            units.append([uniq[base + r * n + c] for c in range(n)])
        for c in range(n):
            units.append([uniq[base + r * n + c] for r in range(n)])
        for b in range(n):
            r0, c0 = (b // (n // bc)) * br, (b % (n // bc)) * bc
            units.append([uniq[base + (r0 + i) * n + c0 + j] for i in range(br) for j in range(bc)])
    units = np.asarray(units, dtype=np.int64)
    idx = np.arange(n_flat)
    g, rc = idx // (n * n), idx % (n * n)
    r, c = rc // n, rc % n
    box = (r // br) * (n // bc) + c // bc
    return uniq, units, dict(grid=g, row=g * n + r, col=g * n + c, box=g * n + box)


def propagation_rounds(givens_u: np.ndarray, sol_u: np.ndarray, units: np.ndarray, n: int):
    """givens_u: (U,) digit 0..n-1 or -1. Returns (round per unique cell; -1 = unresolved, n_wrong)."""
    U = givens_u.shape[0]
    peers = np.zeros((U, U), dtype=np.float32)
    for unit in units:
        peers[np.ix_(unit, unit)] = 1.0
    np.fill_diagonal(peers, 0.0)
    rnd = np.full(U, -1, dtype=np.int64)
    val = givens_u.copy()
    rnd[val >= 0] = 0
    cand = np.ones((U, n), dtype=bool)
    r = 0
    while True:
        fixed = val >= 0
        onehot = np.zeros((U, n), dtype=np.float32)
        onehot[fixed, val[fixed]] = 1.0
        cand = cand & ~((peers @ onehot) > 0)
        cand[fixed] = onehot[fixed] > 0
        r += 1
        new = {}
        naked = (~fixed) & (cand.sum(1) == 1)
        for u in np.flatnonzero(naked):
            new[u] = int(cand[u].argmax())
        cu = cand[units]  # (nU, S, n)
        cnt = cu.sum(1)
        placed = np.zeros_like(cnt, dtype=bool)
        vu = val[units]
        for d in range(n):
            placed[:, d] = (vu == d).any(1)
        ui, dd = np.nonzero((cnt == 1) & ~placed)
        for a, d in zip(ui, dd):
            u = units[a][cu[a, :, d].argmax()]
            if val[u] < 0 and u not in new:
                new[u] = int(d)
        if not new:
            break
        for u, d in new.items():
            val[u] = d
            rnd[u] = r
    n_wrong = int(((val >= 0) & (val != sol_u)).sum())
    return rnd, n_wrong


# ----------------------------------------------------------------------------- stats
def rankdata(x):
    o = np.argsort(x, kind="stable")
    rk = np.empty(len(x), dtype=np.float64)
    rk[o] = np.arange(len(x))
    # average ties
    xs = x[o]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        rk[o[i : j + 1]] = (i + j) / 2
        i = j + 1
    return rk


def spearman(a, b):
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def eta2(y, groups):
    y = y.astype(np.float64)
    tot = ((y - y.mean()) ** 2).sum()
    if tot == 0:
        return float("nan")
    s = 0.0
    for gval in np.unique(groups):
        m = groups == gval
        s += m.sum() * (y[m].mean() - y.mean()) ** 2
    return float(s / tot)


# ----------------------------------------------------------------------------- tokenizer side
@torch.no_grad()
def lock_levels(vqvae, sol_tokens, cell_pos, device, bs=128):
    """sol_tokens: (B, L) long. Returns lock (B, C) int, p_true (K, ) mean prob of the true digit."""
    K = len(vqvae.vq.levels)
    locks, ptrue = [], np.zeros(K)
    for i in range(0, sol_tokens.shape[0], bs):
        x = sol_tokens[i : i + bs].to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"):
            z = vqvae._encode_pre_quant(x)
        _, z_hats = vqvae.vq.z_to_idx(z, return_zhats=True)
        tgt = x[:, cell_pos]
        corr = []
        for k, zk in enumerate(z_hats):
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"):
                lg = vqvae.decoder(zk)
            lg = lg[:, cell_pos].float()
            corr.append(lg.argmax(-1) == tgt)
            ptrue[k] += lg.softmax(-1).gather(-1, tgt[..., None]).squeeze(-1).sum().item()
        corr = torch.stack(corr, 0)  # (K, b, C)
        # trailing-correct run: lock = K - (# consecutive correct levels counted from the end)
        tail = torch.flip(torch.cumprod(torch.flip(corr.int(), [0]), 0), [0])
        locks.append((K - tail.sum(0)).cpu().numpy())
    lock = np.concatenate(locks, 0)
    return lock, ptrue / (lock.shape[0] * lock.shape[1])


def load_samurai(args):
    from approaches.ncm.samurai_sudoku.tokenizer import SamuraiSudokuTokenizer
    from approaches.ncm.vqvae_train import build_vqvae
    from shared.tasks.samurai_sudoku import SamuraiSudoku

    tok = SamuraiSudokuTokenizer(n=16)
    task = SamuraiSudoku(n=16)
    ck = torch.load(args.tokenizer, map_location="cpu", weights_only=True)
    vq = build_vqvae(ck["vqvae_config"])
    vq.load_state_dict(ck["model"], strict=True)
    p = torch.load(args.data, map_location="cpu", weights_only=True)
    cell_pos = torch.from_numpy(tok._cell_positions)
    sol = p["target_ids"][: args.max_boards].long()
    puz = p["prefix_ids"][: args.max_boards].long()[:, 1:-1]
    return dict(vqvae=vq, sol=sol, puz=puz, cell_pos=cell_pos, n=16, n_grids=5,
                groups=task._unique_groups)


def load_paper9(args):
    from omegaconf import OmegaConf

    sys.path.insert(0, args.ncm_root)
    from tokenization.vqvae_tokenizer import VQVAETokenizer

    A = Path(args.tokenizer).parent
    cfg = OmegaConf.load(A / "config.yaml")
    cfg.tokenizer.vqvae.checkpoint_path = str(args.tokenizer)
    vq = VQVAETokenizer.from_config(cfg.tokenizer).vqvae
    P = pickle.load(open(Path(args.data) / "puzzles.pickle", "rb"))
    S = pickle.load(open(Path(args.data) / "solutions.pickle", "rb"))
    idx = random.Random(0).sample(range(len(P)), min(args.max_boards, len(P)))
    puz = torch.tensor([P[i] for i in idx]).long()
    sol = torch.tensor([S[i] for i in idx]).long()
    if puz.shape[1] == 91:
        puz = puz[:, 1:-1]
    if sol.shape[1] == 91:
        sol = sol[:, 1:-1]
    cell_pos = torch.tensor([r * 10 + c for r in range(9) for c in range(9)])
    return dict(vqvae=vq, sol=sol, puz=puz, cell_pos=cell_pos, n=9, n_grids=1, groups=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["samurai", "paper9"], required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ncm-root", default="")
    ap.add_argument("--max-boards", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = load_samurai(args) if args.kind == "samurai" else load_paper9(args)
    vq = d["vqvae"].to(args.device).eval()
    levels = list(vq.vq.levels)
    K = len(levels)
    n, cell_pos = d["n"], d["cell_pos"]
    lock, ptrue = lock_levels(vq, d["sol"], cell_pos, args.device)  # (B, C) over flat cells
    B, C = lock.shape
    print(f"{args.kind}: {B} boards, {C} cells, levels {levels}", flush=True)

    uniq, units, fac = sudoku_geometry(n, d["n_grids"], d["groups"])
    U = int(uniq.max()) + 1
    sol_cells = (d["sol"][:, cell_pos] - 1).numpy()
    puz_cells = (d["puz"][:, cell_pos] - 1).numpy()  # blank (0) -> -1
    rounds = np.zeros((B, C), dtype=np.int64)
    n_wrong_total = 0
    for b in range(B):
        gu = np.full(U, -1, dtype=np.int64)
        su = np.zeros(U, dtype=np.int64)
        gu[uniq] = puz_cells[b]
        su[uniq] = sol_cells[b]
        rnd, nw = propagation_rounds(gu, su, units, n)
        n_wrong_total += nw
        rounds[b] = rnd[uniq]
        if b % 100 == 0:
            print(f"  propagation board {b}: max round {rnd.max()}, unresolved {(rnd < 0).sum()}", flush=True)
    print(f"propagation wrong assignments (sanity, should be 0): {n_wrong_total}")

    # Duplicate overlap copies: keep each unique cell once for the per-class stats.
    first = np.zeros(C, dtype=bool)
    _, fi = np.unique(uniq, return_index=True)
    first[fi] = True
    L_u, R_u = lock[:, first], rounds[:, first]

    maxr = int(R_u.max())
    classes = [("given", R_u == 0)]
    edges = [1, 2, 3, 5, 8, 13, 10**9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (R_u >= lo) & (R_u < hi)
        if m.any():
            classes.append((f"round {lo}-{min(hi - 1, maxr)}" if hi - 1 > lo else f"round {lo}", m))
    classes.append(("search (unresolved)", R_u < 0))

    res = dict(kind=args.kind, levels=levels, boards=B, unique_cells=int(first.sum()),
               mean_p_true_by_level=ptrue.tolist(), classes={})
    res["cum_locked_all"] = [float((L_u <= k).mean()) for k in range(K)]
    print("\nfraction of cells locked by level k (cumulative):")
    print(f"{'class':22s} {'share':>6s} " + " ".join(f"L{k:<4d}" for k in range(K)) + "  mean_lock")
    print(f"{'all':22s} {1:6.3f} " + " ".join(f"{v:5.3f}" for v in res["cum_locked_all"]) +
          f"  {L_u.mean():.2f}")
    for name, m in classes:
        if not m.any():
            continue
        cum = [float((L_u[m] <= k).mean()) for k in range(K)]
        res["classes"][name] = dict(share=float(m.mean()), cum_locked=cum, mean_lock=float(L_u[m].mean()))
        print(f"{name:22s} {m.mean():6.3f} " + " ".join(f"{v:5.3f}" for v in cum) + f"  {L_u[m].mean():.2f}")

    # Per-board Spearman between lock level and propagation round on blank cells (unresolved = max+1).
    rhos, rhos_shuf = [], []
    rng = np.random.default_rng(0)
    for b in range(B):
        m = R_u[b] != 0
        rr = np.where(R_u[b][m] < 0, maxr + 1, R_u[b][m]).astype(float)
        ll = L_u[b][m].astype(float)
        rhos.append(spearman(ll, rr))
        rhos_shuf.append(spearman(rng.permutation(ll), rr))
    rhos, rhos_shuf = np.array(rhos), np.array(rhos_shuf)
    res["spearman_lock_vs_round"] = dict(mean=float(np.nanmean(rhos)), sd=float(np.nanstd(rhos)),
                                         shuffled_mean=float(np.nanmean(rhos_shuf)))
    print(f"\nper-board Spearman(lock level, propagation round), blank cells: "
          f"{np.nanmean(rhos):+.3f} ± {np.nanstd(rhos):.3f} (shuffled {np.nanmean(rhos_shuf):+.3f})")

    # Same comparison against givens: are coarse levels spent on cells the puzzle already gives?
    giv = R_u == 0
    res["mean_lock_given_vs_blank"] = [float(L_u[giv].mean()), float(L_u[~giv].mean())]

    # Structure: share of lock-level variance explained by each factor (flat cells, pooled over boards).
    print("\nlock-level variance explained (eta^2), pooled:")
    res["eta2"] = {}
    y = lock.reshape(-1)
    for name, f in fac.items():
        if args.kind == "paper9" and name == "grid":
            continue
        e = eta2(y, np.tile(f, B))
        res["eta2"][name] = e
        print(f"  {name:6s} {e:.3f}")
    e = eta2(y, sol_cells.reshape(-1))
    res["eta2"]["digit"] = e
    print(f"  digit  {e:.3f}")
    # within-board: mean over boards (removes board-level offsets)
    for name, f in list(fac.items()) + [("digit", None)]:
        if args.kind == "paper9" and name == "grid":
            continue
        es = [eta2(lock[b], f if f is not None else sol_cells[b]) for b in range(min(B, 300))]
        res["eta2"][name + "_within_board"] = float(np.nanmean(es))
    print("  within-board: " + ", ".join(f"{k}={v:.3f}" for k, v in res["eta2"].items() if "within" in k))

    if d["groups"] is not None:
        pairs = [g for g in d["groups"] if len(g) == 2]
        a, bb = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        same = (lock[:, a] == lock[:, bb]).mean()
        shuf = (lock[:, a] == lock[:, rng.permutation(bb)]).mean()
        res["overlap_copy_same_lock"] = [float(same), float(shuf)]
        print(f"\noverlap copies locking at the same level: {same:.3f} (random pairing {shuf:.3f})")

    Path(args.out).write_text(json.dumps(res, indent=2))
    np.savez_compressed(Path(args.out).with_suffix(".npz"), lock=lock, rounds=rounds)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
