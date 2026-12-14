"""Decode-verified encoding: can code repair make every val board reconstruct exactly? (eval only)

Encoding normally picks the nearest code at every level. Here, after the nearest-code encode, the board is
decoded; at every wrong token the last-level code is moved one step down that position's candidate list
(codes ordered by distance to the last-level residual: runner-up, then third, ...), and the board is decoded
again, for up to --rounds rounds. For each board the code configuration with the fewest wrong tokens is kept.
Only last-level codes change, so prefix (coarse) accuracy is untouched by construction.

With --deep, boards still wrong afterwards go through three more checks:
  1. continuous decode: decode the unquantized encoder output z (if this is wrong, z itself lacks the answer);
  2. exhaustive last level: at each still-wrong token try all last-level codes, keep the one giving the
     correct token the highest logit (all wrong tokens of a board at once), repeated --deep-rounds times;
  3. level 10 (second to last): at the level-10 positions that feed each wrong token (linear upsampling: at
     most two), try every level-10 code, keep the one giving the correct token the highest logit after
     re-picking the last level by nearest code; then rerun the last-level repair. Prefix accuracy up to
     level 10 can change for these boards.

Usage (from the repo root):
  python scripts/vqvae_verified_encode.py <ckpt.pt> [...] [--boards N] [--rounds 8] [--deep]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, "src")
from approaches.ncm.vqvae_train import build_vqvae, force_fp32_quantizer, _amp_context  # noqa: E402

DEV = "cuda"


def _label(p):
    p = Path(p)
    return f"{p.parent.name}/{p.stem}"


class Codec:
    """Last two levels of a loaded model, for decoding with substituted codes."""

    def __init__(self, m):
        self.m, self.vq = m, m.vq
        self.K = len(self.vq.levels)
        self.L = self.vq.levels[-1]
        self.L10 = self.vq.levels[-2]
        self.E = self.vq.embeddings[-1].weight.float()
        # Upsampling weights from level-10 positions to tokens (linear interpolation): (L, L10)
        eye = torch.eye(self.L10, device=DEV).unsqueeze(0)
        self.up10 = self.vq._up_to_full(eye, self.K - 2, self.L)[0]

    def last(self, zh10, codes):
        return zh10 + self.vq._apply_quant_resi(self.vq.embeddings[-1](codes), self.K - 1)

    def level10(self, zh9, codes10):
        q = self.vq._up_to_full(self.vq.embeddings[-2](codes10), self.K - 2, self.L)
        return zh9 + self.vq._apply_quant_resi(q, self.K - 2)

    def logits(self, zh):
        with _amp_context(DEV, True):
            return self.m.decoder(zh).float()

    def order(self, z, zh10, k):
        res = z - zh10
        d = torch.cdist(res.reshape(-1, res.shape[-1]), self.E).view(z.shape[0], self.L, -1)
        return d.argsort(-1)[..., :k]


def repair_last(c: Codec, x, zh10, order, rounds):
    """Walk wrong tokens' last-level codes down their candidate lists; keep each board's best configuration."""
    K = order.shape[-1]
    rank = torch.zeros(x.shape, dtype=torch.long, device=DEV)
    wrong = c.logits(c.last(zh10, order[..., 0])).argmax(-1) != x
    best_nw, best_rank = wrong.sum(-1), rank.clone()
    exact = [int((best_nw == 0).sum())]
    for _ in range(rounds):
        rank = torch.where(wrong, (rank + 1).clamp(max=K - 1), rank)
        wrong = c.logits(c.last(zh10, order.gather(-1, rank.unsqueeze(-1)).squeeze(-1))).argmax(-1) != x
        nw = wrong.sum(-1)
        better = nw < best_nw
        best_nw = torch.where(better, nw, best_nw)
        best_rank = torch.where(better.unsqueeze(-1), rank, best_rank)
        exact.append(int((best_nw == 0).sum()))
    codes = order.gather(-1, best_rank.unsqueeze(-1)).squeeze(-1)
    return codes, best_rank, best_nw, exact


def best_code_per_token(c: Codec, x, wrong, decode_with):
    """For each wrong token pick, among all codes v, the one that maximises the correct-token logit when
    decode_with(v, wrong) (which sets code v at the positions feeding the wrong tokens) is decoded."""
    V = c.E.shape[0]
    best_logit = torch.full(x.shape, float("-inf"), device=DEV)
    best_v = torch.zeros(x.shape, dtype=torch.long, device=DEV)
    for v in range(V):
        lg = c.logits(decode_with(v)).gather(-1, x.unsqueeze(-1)).squeeze(-1)
        take = wrong & (lg > best_logit)
        best_logit = torch.where(take, lg, best_logit)
        best_v = torch.where(take, torch.full_like(best_v, v), best_v)
    return best_v


@torch.no_grad()
def deep(c: Codec, x, z, zh9, zh10, codes10, codes, deep_rounds, rounds):
    """Run the three deep checks on boards still wrong after the last-level repair. Returns counts."""
    out = {}
    out["cont_exact"] = int((c.logits(z).argmax(-1) == x).all(-1).sum())

    # 2. exhaustive last level
    cur = codes.clone()
    for _ in range(deep_rounds):
        wrong = c.logits(c.last(zh10, cur)).argmax(-1) != x
        if not wrong.any():
            break
        bv = best_code_per_token(c, x, wrong,
                                 lambda v: c.last(zh10, torch.where(wrong, torch.full_like(cur, v), cur)))
        cur = torch.where(wrong, bv, cur)
    nw_last = (c.logits(c.last(zh10, cur)).argmax(-1) != x).sum(-1)
    out["exhaustive_last_exact"] = int((nw_last == 0).sum())

    # 3. level 10, then re-pick and repair the last level
    cur_last = cur
    nw_best = nw_last.clone()
    c10 = codes10.clone()
    for _ in range(deep_rounds):
        zh10_cur = c.level10(zh9, c10)
        wrong = c.logits(c.last(zh10_cur, cur_last)).argmax(-1) != x
        if not wrong.any():
            break
        # level-10 positions feeding each wrong token (nonzero upsampling weight)
        feed = (wrong.float() @ (c.up10 > 1e-6).float()) > 0  # (B, L10)

        def with_v(v):
            zh = c.level10(zh9, torch.where(feed, torch.full_like(c10, v), c10))
            return c.last(zh, c.order(z, zh, 1)[..., 0])

        bv_tok = best_code_per_token(c, x, wrong, with_v)  # chosen code per wrong token
        # give each fed level-10 position the choice of the wrong token it feeds most strongly
        w = c.up10.unsqueeze(0) * wrong.unsqueeze(-1).float()  # (B, L, L10)
        src = w.argmax(1)  # (B, L10): token feeding each position most
        c10 = torch.where(feed, bv_tok.gather(1, src), c10)
        zh10_new = c.level10(zh9, c10)
        cur_last, _, nw, _ = repair_last(c, x, zh10_new, c.order(z, zh10_new, rounds + 1), rounds)
        nw_best = torch.minimum(nw_best, nw)
    out["level10_exact"] = int((nw_best == 0).sum())
    out["n"] = len(x)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--boards", type=int, default=0, help="first N val boards (0 = all)")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--deep-rounds", type=int, default=3)
    args = ap.parse_args()
    X = torch.load("data/samurai_sudoku/samurai_16_val.pt", map_location="cpu", weights_only=True)["target_ids"].long()
    if args.boards:
        X = X[: args.boards]
    R = args.rounds

    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = build_vqvae(ck["vqvae_config"])
        m.load_state_dict(ck["model"])
        m = m.to(DEV).eval()
        force_fp32_quantizer(m)
        c = Codec(m)
        off10 = sum(c.vq.levels[:-2])
        n = len(X)
        exact_round = [0] * (R + 1)
        wrong0 = wrong_best = changed = 0
        rank_hist = torch.zeros(R + 1, dtype=torch.long)
        fails = {"cont_exact": 0, "exhaustive_last_exact": 0, "level10_exact": 0, "n": 0}
        for i in range(0, n, args.batch_size):
            x = X[i:i + args.batch_size].to(DEV)
            with _amp_context(DEV, True):
                z = m._encode_pre_quant(x)
            z = z.float()
            idx, z_hats = c.vq.z_to_idx(z, return_zhats=True)
            zh10 = z_hats[-2]
            order = c.order(z, zh10, R + 1)
            codes, best_rank, best_nw, exact = repair_last(c, x, zh10, order, R)
            wrong0 += int((c.logits(c.last(zh10, order[..., 0])).argmax(-1) != x).sum())
            for r, v in enumerate(exact):
                exact_round[r] += v
            wrong_best += int(best_nw.sum())
            changed += int((best_rank > 0).sum())
            rank_hist += torch.bincount(best_rank[best_rank > 0].flatten().cpu(), minlength=R + 1)
            bad = best_nw > 0
            if args.deep and bad.any():
                o = deep(c, x[bad], z[bad], z_hats[-3][bad], zh10[bad], idx[bad][:, off10:off10 + c.L10],
                         codes[bad], args.deep_rounds, R)
                for k in fails:
                    fails[k] += o[k]
        print(f"\n== {_label(path)}  ({n} val boards)")
        print("exact after round: " + "  ".join(f"r{r}={v / n:.4f}" for r, v in enumerate(exact_round)))
        print(f"wrong tokens/board: nearest {wrong0 / n:.4f} -> verified {wrong_best / n:.4f}; "
              f"boards still wrong {n - exact_round[-1]}")
        print(f"last-level codes changed: {changed / n:.3f} per board ({changed / (n * c.L):.2e} of codes); "
              "kept candidate rank (1 = runner-up): "
              + " ".join(f"{k}:{int(v)}" for k, v in enumerate(rank_hist.tolist()) if k > 0 and v))
        if args.deep and fails["n"]:
            f = fails["n"]
            print(f"deep, on the {f} boards still wrong: continuous decode exact {fails['cont_exact']}/{f}; "
                  f"exhaustive last level fixes {fails['exhaustive_last_exact']}/{f}; "
                  f"+ level-10 search fixes {fails['level10_exact']}/{f} "
                  f"-> overall exact {(exact_round[-1] + fails['level10_exact']) / n:.4f}")
        del m, c
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
