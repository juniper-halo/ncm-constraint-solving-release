"""Encode Samurai Sudoku splits into decode-verified VQ-VAE codes (training targets for NCM Stage 2).

Per board: nearest-code encoding, then the repair from scripts/vqvae_verified_encode.py:
  1. last level: wrong tokens walk down their candidate lists (runner-up, third, ...) for --rounds rounds;
  2. boards still wrong: level-10 search (try every level-10 code at the positions feeding each wrong token,
     re-pick and repair the last level), --deep-rounds rounds.
For each board the configuration with the fewest wrong tokens is kept. Levels 0-9 are always the nearest codes.

A token counts as right only if it decodes right under every decode path a consumer might use (PATHS): NCM's
`vqvae.decode(idx)` under bf16 autocast (its generation default), the same in fp32, and fp32 latents with a bf16
decoder (training evaluation). Near-tie repairs are sensitive to this: on 5,000 val boards a repair checked under
one path only left 4 boards wrong under NCM's default path.

The codes use the layout of `vq.z_to_idx`: (N, sum(levels)) in level order, so they feed `vq.idx_to_ncm_input`
and `vq.idx_to_z_q` directly. Rows are in the same order as the source split file.

Each output file `<out-dir>/samurai_16_<split>_codes.pt` holds:
  codes          uint8 (N, sum(levels))
  nearest_exact  bool (N): nearest-code encoding already decodes exactly
  exact          bool (N): the stored codes decode exactly under every decode path
  exact_paths    bool (N, 3): per decode path, in the order of meta["paths"]
  wrong_tokens   int16 (N): tokens wrong under at least one path, after repair
  method         uint8 (N): 0 nearest, 1 last-level repair, 2 level-10 search, 3 not fixed (best attempt kept)
  changed        int16 (N): codes that differ from nearest-code encoding
  meta           dict: checkpoint path + sha256, source file + sha256, levels, git commit, arguments
  ties           int: last-level tokens where the candidate ranking (cdist) disagreed with the quantizer's nearest
                 code; the quantizer's code is kept as the first candidate (train: 37 of ~9e8; absent in the
                 13_w30_ep3 val/test files, which were written before this field and had none)

Loads with torch.load(path, weights_only=True).

Usage (from the repo root):
  python scripts/vqvae_encode_verified.py <ckpt.pt> --out-dir data/samurai_sudoku/codes/<name>
      [--splits train val test] [--batch-size 500] [--rounds 8] [--deep-rounds 3] [--limit N]
"""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vqvae_verified_encode import DEV, Codec, best_code_per_token, repair_last

from approaches.ncm.vqvae_train import _amp_context, build_vqvae, force_fp32_quantizer

METHODS = ("nearest", "last-level", "level-10", "not fixed")


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def level10_search(c: Codec, x, z, zh9, c10, last, nw, deep_rounds, rounds):
    """Level-10 search on boards still wrong; returns the best (level-10 codes, last codes, wrong tokens)."""
    best_c10, best_last, best_nw = c10.clone(), last.clone(), nw.clone()
    for _ in range(deep_rounds):
        zh10 = c.level10(zh9, c10)
        wrong = c.logits(c.last(zh10, last)).argmax(-1) != x
        if not wrong.any():
            break
        feed = (wrong.float() @ (c.up10 > 1e-6).float()) > 0  # (B, L10): level-10 positions feeding wrong tokens

        def with_v(v, feed=feed, c10=c10):
            zh = c.level10(zh9, torch.where(feed, torch.full_like(c10, v), c10))
            return c.last(zh, c.order(z, zh, 1)[..., 0])

        bv_tok = best_code_per_token(c, x, wrong, with_v)
        src = (c.up10.unsqueeze(0) * wrong.unsqueeze(-1).float()).argmax(1)  # token feeding each position most
        c10 = torch.where(feed, bv_tok.gather(1, src), c10)
        zh10 = c.level10(zh9, c10)
        last, _, nw, _ = repair_last(c, x, zh10, c.order(z, zh10, rounds + 1), rounds)
        better = nw < best_nw
        best_nw = torch.where(better, nw, best_nw)
        best_c10 = torch.where(better.unsqueeze(-1), c10, best_c10)
        best_last = torch.where(better.unsqueeze(-1), last, best_last)
    return best_c10, best_last, best_nw


PATHS = ("bf16 (NCM decode default)", "fp32", "fp32 latents + bf16 decoder")


@torch.no_grad()
def path_wrong(m, codes, x):
    """(B, L, 3) bool: token decoded wrong under each path, decoding `codes` through vq.idx_to_z_q + decoder."""
    codes = codes.long()
    out = []
    with _amp_context(DEV, True):  # NCM: vqvae.decode(idx) under bf16 autocast
        out.append(m.decoder(m.vq.idx_to_z_q(codes)).float().argmax(-1) != x)
    with torch.autocast("cuda", enabled=False):
        zq = m.vq.idx_to_z_q(codes)
        out.append(m.decoder(zq).float().argmax(-1) != x)
    with _amp_context(DEV, True):
        out.append(m.decoder(zq).float().argmax(-1) != x)
    return torch.stack(out, -1)


@torch.no_grad()
def repair_last_all(m, x, codes, order, rounds, off11):
    """Last-level repair (as repair_last) with a token right only if right under every path. Only boards with
    wrong tokens are decoded each round. Returns the best codes per board and their wrong-token counts."""
    codes = codes.clone()
    codes[:, off11:] = order[..., 0]
    wrong = path_wrong(m, codes, x).any(-1)
    best_nw, best = wrong.sum(-1), codes.clone()
    rank = torch.zeros_like(wrong, dtype=torch.long)
    K = order.shape[-1]
    for _ in range(rounds):
        act = (best_nw > 0).nonzero().squeeze(-1)
        if not len(act):
            break
        rank[act] = torch.where(wrong[act], (rank[act] + 1).clamp(max=K - 1), rank[act])
        ca = best[act].clone()
        ca[:, off11:] = order[act].gather(-1, rank[act].unsqueeze(-1)).squeeze(-1)
        w = path_wrong(m, ca, x[act]).any(-1)
        wrong[act] = w
        nw = w.sum(-1)
        better = nw < best_nw[act]
        best_nw[act] = torch.where(better, nw, best_nw[act])
        best[act] = torch.where(better.unsqueeze(-1), ca, best[act])
    return best, best_nw


@torch.no_grad()
def encode_split(m, c: Codec, X, args):
    vq = c.vq
    off10, off11 = sum(vq.levels[:-2]), sum(vq.levels[:-1])
    n, total = len(X), sum(vq.levels)
    out = {
        "codes": torch.empty(n, total, dtype=torch.uint8),
        "nearest_exact": torch.empty(n, dtype=torch.bool),
        "exact": torch.empty(n, dtype=torch.bool),
        "exact_paths": torch.empty(n, len(PATHS), dtype=torch.bool),
        "wrong_tokens": torch.empty(n, dtype=torch.int16),
        "method": torch.empty(n, dtype=torch.uint8),
        "changed": torch.empty(n, dtype=torch.int16),
    }
    t0 = time.time()
    n_tie = 0
    for i in range(0, n, args.batch_size):
        x = X[i:i + args.batch_size].to(DEV).long()
        with _amp_context(DEV, True):
            z = m._encode_pre_quant(x)
        z = z.float()
        idx, z_hats = vq.z_to_idx(z, return_zhats=True)
        zh10 = z_hats[-2]
        order = c.order(z, zh10, args.rounds + 1)
        # cdist on z - zh10 can disagree with the quantizer's own argmin at float ties: pin its choice as rank 0
        mism = order[..., 0] != idx[:, off11:]
        if mism.any():
            n_tie += int(mism.sum())
            full = c.order(z, zh10, c.E.shape[0])
            full = torch.where(full == idx[:, off11:].unsqueeze(-1), -1, full)  # drop the quantizer's code ...
            keep = torch.gather(full, -1, torch.sort((full >= 0).long(), dim=-1, descending=True, stable=True).indices)
            order = torch.cat([idx[:, off11:].unsqueeze(-1), keep[..., : args.rounds]], -1)
        wn = path_wrong(m, idx, x).any(-1).sum(-1)
        codes, nw = repair_last_all(m, x, idx, order, args.rounds, off11)
        bad = nw > 0
        if args.deep_rounds and bad.any():
            b = bad.nonzero().squeeze(-1)
            zh9 = z_hats[-3][b]
            # level-10 search scored on the training-eval path, then the all-path last-level repair on top
            c10, _, _ = level10_search(c, x[b], z[b], zh9, idx[b][:, off10:off11], codes[b][:, off11:],
                                            nw[b], args.deep_rounds, args.rounds)
            cb = codes[b].clone()
            cb[:, off10:off11] = c10
            zh10_b = c.level10(zh9, c10)
            cb, nw_b = repair_last_all(m, x[b], cb, c.order(z[b], zh10_b, args.rounds + 1), args.rounds, off11)
            take = nw_b < nw[b]
            codes[b] = torch.where(take.unsqueeze(-1), cb, codes[b])
            nw[b] = torch.where(take, nw_b, nw[b])
        codes = torch.where((wn == 0).unsqueeze(-1), idx, codes)  # boards already exact keep nearest codes
        pw = path_wrong(m, codes, x)  # the final word: decode the stored codes as a consumer would
        wb = pw.any(-1).sum(-1)
        stage = torch.where(bad, 2, 1)
        method = torch.where(wn == 0, 0, torch.where(wb == 0, stage, 3))
        assert torch.equal(codes[:, :off10], idx[:, :off10]), "levels 0-9 must stay nearest codes"
        s = slice(i, i + len(x))
        out["codes"][s] = codes.to(torch.uint8).cpu()
        out["nearest_exact"][s] = (wn == 0).cpu()
        out["exact"][s] = (wb == 0).cpu()
        out["exact_paths"][s] = (~pw).all(1).cpu()
        out["wrong_tokens"][s] = wb.to(torch.int16).cpu()
        out["method"][s] = method.to(torch.uint8).cpu()
        out["changed"][s] = (codes != idx).sum(-1).to(torch.int16).cpu()
        done = i + len(x)
        if (i // args.batch_size) % 100 == 0 or done == n:
            el = time.time() - t0
            print(f"  {done}/{n}  exact {out['exact'][:done].float().mean():.5f}  "
                  f"{el / 60:.1f} min, eta {el / done * (n - done) / 60:.1f} min", flush=True)
    out["ties"] = n_tie
    if n_tie:
        print(f"  last-level tokens where cdist ordering disagreed with the quantizer (float ties): {n_tie}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--data-dir", default="data/samurai_sudoku")
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--deep-rounds", type=int, default=3, help="level-10 search rounds (0 = off)")
    ap.add_argument("--limit", type=int, default=0, help="first N boards per split (0 = all; for testing)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    m = build_vqvae(ck["vqvae_config"])
    m.load_state_dict(ck["model"])
    m = m.to(DEV).eval()
    force_fp32_quantizer(m)
    c = Codec(m)
    assert max(c.vq.vqvae_vocab_sizes) <= 256, "codes are stored as uint8"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        commit = ""
    ckpt_sha = sha256(args.ckpt)

    for split in args.splits:
        src = Path(args.data_dir) / f"samurai_16_{split}.pt"
        X = torch.load(src, map_location="cpu", weights_only=True)["target_ids"]
        if args.limit:
            X = X[: args.limit]
        print(f"== {split}: {len(X)} boards from {src}", flush=True)
        out = encode_split(m, c, X, args)
        out["meta"] = {
            "ckpt": str(args.ckpt), "ckpt_sha256": ckpt_sha, "source": str(src), "source_sha256": sha256(src),
            "levels": list(c.vq.levels), "git_commit": commit, "args": vars(args), "methods": METHODS,
            "paths": PATHS,
        }
        dst = out_dir / f"samurai_16_{split}_codes.pt"
        torch.save(out, dst)
        hist = torch.bincount(out["method"].long(), minlength=4).tolist()
        print(f"   nearest exact {out['nearest_exact'].float().mean():.5f} -> verified exact "
              f"{out['exact'].float().mean():.5f} (per path "
              + " / ".join(f"{v:.5f}" for v in out["exact_paths"].float().mean(0).tolist()) + "); "
              "boards by method: " + ", ".join(f"{k} {v}" for k, v in zip(METHODS, hist))
              + f"; codes changed per board {out['changed'].float().mean():.4f}; "
              f"wrong tokens per board {out['wrong_tokens'].float().mean():.5f}  -> {dst}", flush=True)
        del X, out


if __name__ == "__main__":
    main()
