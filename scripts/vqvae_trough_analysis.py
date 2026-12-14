"""Why does full-decode exact match swing during training? (analysis only, no training)

Two parts:

  logs  <run dir> [...]   Joins a probe run's per-step log (gradient norms before clipping, losses) with its
                          probe rows (one every 25 steps) and reports, from --from-step on, how the error level
                          and its change between probes correlate with gradient size, clipping, code changes
                          and drift.

  ckpt  <ckpt.pt> [...]   For each checkpoint, on --boards val boards:
                          a) last-level quantizer near-ties: gap = distance to the runner-up code minus distance
                             to the chosen code, at wrong cells vs all cells;
                          b) swap test: switching wrong cells' last-level code to the runner-up -> fixed?
                             and switching the same number of right cells with the smallest gaps -> broken?
                          c) fragility: wrong tokens per board when the encoder output z gets Gaussian noise of
                             a given size relative to its RMS (same noise draw for every checkpoint);
                          d) encoder gradient per loss term on --grad-batches training batches: full-decode CE,
                             fine-drop CE, per-level supervision CE, commitment; norms and cosines to full-decode.

Usage (from the repo root):
  python scripts/vqvae_trough_analysis.py logs results/samurai_vqvae/n16/15_* results/samurai_vqvae/n16/16_*
  python scripts/vqvae_trough_analysis.py ckpt <ckpt.pt> [...] [--boards 4000] [--grad-batches 8]
"""
import argparse
import copy
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "src")


def _label(p):
    p = Path(p)
    return f"{p.parent.name}/{p.stem}"


def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(order):
        r[i] = float(k)
    return r


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    if len(pairs) < 3:
        return float("nan")
    ra, rb = _rank([p[0] for p in pairs]), _rank([p[1] for p in pairs])
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def cmd_logs(args):
    for d in args.runs:
        d = Path(d)
        steps = list(csv.DictReader((d / "model_steps.csv").open()))
        probes = [{k: float(v) for k, v in r.items()} for r in csv.DictReader((d / "model_probe.csv").open())]
        by_step = {int(r["step"]): r for r in steps}
        rows = []
        for prev, cur in zip(probes, probes[1:]):
            t0, t1 = int(prev["step"]), int(cur["step"])
            if t1 < args.from_step:
                continue
            win = [by_step[s] for s in range(t0 + 1, t1 + 1) if s in by_step]
            if not win:
                continue
            ge = [float(r["gn_enc"]) for r in win]
            gt = [float(r["gn_total"]) for r in win]
            fd = [r for r in win if r["kept_levels"] != "12"]
            rows.append(dict(
                step=t1,
                loglam=math.log10(cur["lam"] + 1e-3),
                dloglam=math.log10(cur["lam"] + 1e-3) - math.log10(prev["lam"] + 1e-3),
                gn_enc_mean=sum(ge) / len(ge), gn_enc_max=max(ge),
                clipped=sum(g > 1.0 for g in gt) / len(gt),
                gn_dec_mean=sum(float(r["gn_dec"]) for r in win) / len(win),
                finedrop_frac=len(fd) / len(win),
                aux_mean=sum(float(r["aux"]) for r in win) / len(win),
                chg_L11=cur["chg_L11"], z_drift=cur["z_drift"], zhat_drift=cur["zhat_drift"],
                enc_drift=cur["enc_drift"],
            ))
        print(f"\n== {d.name}: {len(rows)} probe intervals from step {args.from_step}")
        gt_all = [float(r["gn_total"]) for r in steps if int(r["step"]) >= args.from_step]
        ge_all = [float(r["gn_enc"]) for r in steps if int(r["step"]) >= args.from_step]
        q = sorted(ge_all)
        print(f"per-step encoder grad norm: median {q[len(q) // 2]:.3f}, p95 {q[int(.95 * len(q))]:.3f}, "
              f"max {q[-1]:.3f}; steps clipped (total > 1.0): {sum(g > 1 for g in gt_all) / len(gt_all):.1%}")
        feats = ["gn_enc_mean", "gn_enc_max", "clipped", "gn_dec_mean", "finedrop_frac", "aux_mean",
                 "chg_L11", "z_drift", "zhat_drift", "enc_drift"]
        print(f"{'feature (over the 25 steps before a probe)':44} {'vs log lam':>10} {'vs change':>10}")
        for f in feats:
            print(f"{f:44} {spearman([r[f] for r in rows], [r['loglam'] for r in rows]):10.2f} "
                  f"{spearman([r[f] for r in rows], [r['dloglam'] for r in rows]):10.2f}")


@torch.no_grad()
def _encode(m, x):
    from approaches.ncm.vqvae_train import _amp_context

    with _amp_context("cuda", True):
        z = m._encode_pre_quant(x)
    return z.float()


@torch.no_grad()
def _decode(m, zh):
    from approaches.ncm.vqvae_train import _amp_context

    with _amp_context("cuda", True):
        return m.decoder(zh).float()


def _last_level(m, zh_prev, idx_last):
    vq = m.vq
    K = len(vq.levels)
    return zh_prev + vq._apply_quant_resi(vq.embeddings[-1](idx_last), K - 1)


def cmd_ckpt(args):
    from approaches.ncm.vqvae_train import build_vqvae, force_fp32_quantizer, _amp_context
    from approaches.ncm.quant_ext import install_quant_ext

    dev = "cuda"
    X = torch.load("data/samurai_sudoku/samurai_16_val.pt", map_location="cpu", weights_only=True)["target_ids"].long()
    X = X[: args.boards]
    T = torch.load("data/samurai_sudoku/samurai_16_train.pt", map_location="cpu", weights_only=True)["target_ids"].long()
    g = torch.Generator().manual_seed(0)
    train_batches = [T[torch.randint(0, len(T), (256,), generator=g)] for _ in range(args.grad_batches)]
    sigmas = [0.0, 0.01, 0.02, 0.05, 0.1]
    bs = 250

    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = build_vqvae(ck["vqvae_config"])
        m.load_state_dict(ck["model"])
        m = m.to(dev).eval()
        force_fp32_quantizer(m)
        vq = m.vq
        Llast = vq.levels[-1]
        print(f"\n== {_label(path)}")

        # a) near-ties, b) swap test, c) fragility
        gaps_all, gaps_wrong = [], []
        n_wrong = fixed = board_err = board_fixed = 0
        n_ctrl = broken = 0
        lam_noise = [0.0] * len(sigmas)
        gen = torch.Generator(device=dev).manual_seed(1)
        grad_ctx = torch.no_grad()
        grad_ctx.__enter__()
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(dev)
            z = _encode(m, x)
            idx, z_hats = vq.z_to_idx(z, return_zhats=True)
            zh_prev, zh = z_hats[-2], z_hats[-1]
            r = z - zh_prev  # last-level input
            d = torch.cdist(r.reshape(-1, r.shape[-1]), vq.embeddings[-1].weight.float()).view(len(x), Llast, -1)
            top2 = d.topk(2, dim=-1, largest=False)
            gap = top2.values[..., 1] - top2.values[..., 0]
            runner = top2.indices[..., 1]
            idx_last = idx[:, -Llast:]
            pred = _decode(m, zh).argmax(-1)
            wrong = pred != x
            gaps_all.append(gap.flatten())
            gaps_wrong.append(gap[wrong])
            n_wrong += int(wrong.sum())
            bad = wrong.any(-1)
            board_err += int(bad.sum())
            if wrong.any():
                swapped = torch.where(wrong, runner, idx_last)
                p2 = _decode(m, _last_level(m, zh_prev, swapped)).argmax(-1)
                fixed += int((p2[wrong] == x[wrong]).sum())
                board_fixed += int(((p2 == x).all(-1) & bad).sum())
                # control: the same number of right cells with the smallest gaps (on boards that are right)
                k = int(wrong.sum())
                g_ok = gap.masked_fill(wrong | bad.unsqueeze(-1), float("inf")).flatten()
                sel = g_ok.topk(min(k, int(torch.isfinite(g_ok).sum())), largest=False).indices
                ctrl = torch.zeros_like(wrong).flatten()
                ctrl[sel] = True
                ctrl = ctrl.view_as(wrong)
                swapped = torch.where(ctrl, runner, idx_last)
                p3 = _decode(m, _last_level(m, zh_prev, swapped)).argmax(-1)
                n_ctrl += int(ctrl.sum())
                broken += int((p3[ctrl] != x[ctrl]).sum())
            rms = z.pow(2).mean().sqrt()
            for j, s in enumerate(sigmas):
                zn = z + s * rms * torch.randn(z.shape, device=dev, generator=gen) if s > 0 else z
                _, zhn = vq.z_to_idx(zn, return_zhats=True)
                lam_noise[j] += int((_decode(m, zhn[-1]).argmax(-1) != x).sum())
        grad_ctx.__exit__(None, None, None)
        ga, gw = torch.cat(gaps_all), torch.cat(gaps_wrong)
        qs = torch.tensor([0.01, 0.05, 0.5], device=ga.device)
        qa = ga.quantile(qs) if ga.numel() < 16_000_000 else ga[torch.randperm(ga.numel(), device=ga.device)[:4_000_000]].quantile(qs)
        n = len(X)
        print(f"boards {n}: exact {1 - board_err / n:.4f}, wrong tokens/board {n_wrong / n:.4f}")
        print(f"a) last-level gap (runner-up minus chosen distance): all cells p1/p5/p50 = "
              + "/".join(f"{v:.3f}" for v in qa.tolist()))
        if gw.numel():
            print(f"   wrong cells ({gw.numel()}): p50 {gw.median():.3f}; below all-cells p1: "
                  f"{(gw < qa[0]).float().mean():.1%}, below p5: {(gw < qa[1]).float().mean():.1%}")
            print(f"b) swap wrong cells to runner-up code: {fixed / n_wrong:.1%} of cells fixed, "
                  f"{board_fixed / max(1, board_err):.1%} of bad boards become exact")
            print(f"   control, {n_ctrl} lowest-gap right cells swapped: {broken / max(1, n_ctrl):.1%} become wrong")
        print("c) noise on z (x RMS) -> wrong tokens/board: "
              + ", ".join(f"{s:g}: {v / n:.3f}" for s, v in zip(sigmas, lam_noise)))

        # d) encoder gradient per loss term (train mode; quantizer state restored after every forward)
        tc = ck["train_config"]
        install_quant_ext(m, emeans=False, level_sup_n=int(tc.get("level_sup_n", 2)))
        force_fp32_quantizer(m)
        dec_ids = {id(p) for p in m.decoder.parameters()} | {id(p) for p in vq.parameters()}
        enc = [p for p in m.parameters() if id(p) not in dec_ids and p.requires_grad]
        vq_state = copy.deepcopy(vq.state_dict())
        terms = {"full_ce": [], "finedrop_ce": [], "levelsup_ce": [], "commit": []}
        m.train()
        lsw = float(tc.get("level_sup_weight", 0.3))
        for xb in train_batches:
            xb = xb.to(dev)
            for fd in (0.0, 1.0):
                vq.fine_drop_prob = fd
                with _amp_context(dev, True):
                    logits, vq_loss, *_ = m(xb)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), xb.reshape(-1))
                    parts = {("finedrop_ce" if fd else "full_ce"): ce}
                    if fd == 0.0:
                        parts["commit"] = vq_loss  # only the commitment part reaches the encoder
                        if vq._qx_aux:
                            parts["levelsup_ce"] = lsw * torch.stack([
                                F.cross_entropy(m.decoder(zk).reshape(-1, logits.size(-1)).float(), xb.reshape(-1))
                                for _, zk in vq._qx_aux]).mean()
                vq._qx_aux = []
                for k in parts:
                    gk = torch.autograd.grad(parts[k], enc, retain_graph=True, allow_unused=True)
                    terms[k].append(torch.cat([(t if t is not None else torch.zeros_like(p)).reshape(-1).float()
                                               for t, p in zip(gk, enc)]))
                vq.load_state_dict(vq_state)
        m.eval()
        mean = {k: torch.stack(v).mean(0) for k, v in terms.items() if v}
        norms = {k: torch.stack([t.norm() for t in v]).mean().item() for k, v in terms.items() if v}
        print("d) encoder gradient norm per term (mean over batches; level-sup includes its 0.3 weight; "
              "in training full/fine-drop each apply on ~half the steps):")
        for k in mean:
            cos = F.cosine_similarity(mean[k], mean["full_ce"], dim=0).item() if k != "full_ce" else 1.0
            print(f"   {k:12} {norms[k]:.4g}   cos to full_ce (batch-mean grads) {cos:+.2f}")
        del m, vq, terms, mean, gaps_all, gaps_wrong, ga, gw
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("logs")
    a.add_argument("runs", nargs="+")
    a.add_argument("--from-step", type=int, default=3500)
    b = sub.add_parser("ckpt")
    b.add_argument("ckpts", nargs="+")
    b.add_argument("--boards", type=int, default=4000)
    b.add_argument("--grad-batches", type=int, default=8)
    args = ap.parse_args()
    cmd_logs(args) if args.cmd == "logs" else cmd_ckpt(args)


if __name__ == "__main__":
    main()
