"""Where do full-decode errors come from in VQ-VAE checkpoints? (eval only)

For each checkpoint, on all val boards: exact match, exact with separators taken from the board template,
exact when decoding the unquantized encoder output, wrong tokens per board, share of errors on separators,
final-level residual size at wrong vs right cells, last-level code spacing, and which last-level codes
carry the errors.

Usage (from the repo root):
  python scripts/vqvae_error_diag.py <ckpt.pt> [<ckpt.pt> ...] [--out-json path]
"""
import argparse, sys, json, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from approaches.ncm.vqvae_train import build_vqvae, force_fp32_quantizer, _amp_context
from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer

dev = "cuda"
d = torch.load("data/samurai_sudoku/samurai_16_val.pt", map_location="cpu", weights_only=True)
X = d["target_ids"].long()
tok = SamuraiSudokuTokenizer(n=16)
cell = tok.cell_mask.bool()
const = (X[:, ~cell] == X[0, ~cell]).all().item()
print("val boards", len(X), "non-cell positions constant across boards:", const)
template = X[0].clone()
digit_ids = torch.arange(1, 17)

def _label(p):
    """Short checkpoint label: <run folder>/<file stem>."""
    from pathlib import Path
    p = Path(p)
    return f"{p.parent.name}/{p.stem}"

ap = argparse.ArgumentParser()
ap.add_argument("ckpts", nargs="+")
ap.add_argument("--out-json", default=None)
args = ap.parse_args()

out = {}
for path in args.ckpts:
    ep = _label(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_vqvae(ck["vqvae_config"]); m.load_state_dict(ck["model"]); m = m.to(dev).eval()
    force_fp32_quantizer(m)
    vq = m.vq; K = len(vq.levels)
    tot = dict(boards=0, tok_err=0, err_cell=0, err_sep=0, exact=0, exact_tmpl=0, exact_cont=0, tok_err_cont=0,
               boards_err_hist=[0]*6)
    res_err, res_ok, n_err_pos, n_ok_pos = 0.0, 0.0, 0, 0
    code_err = torch.zeros(vq.vqvae_vocab_sizes[-1]); code_all = torch.zeros_like(code_err)
    with torch.no_grad():
        for i in range(0, len(X), 256):
            x = X[i:i+256].to(dev)
            with _amp_context(dev, True):
                z = m.encode_z(x)
                idx, zh = vq.z_to_idx(z, return_zhats=True)
                logits = m.decoder(zh[-1]).float()
                logits_c = m.decoder(z).float()
            pred = logits.argmax(-1)
            wrong = pred != x
            tot["boards"] += len(x); tot["tok_err"] += int(wrong.sum())
            tot["err_cell"] += int(wrong[:, cell.to(dev)].sum()); tot["err_sep"] += int(wrong[:, ~cell.to(dev)].sum())
            nb = wrong.sum(1)
            tot["exact"] += int((nb == 0).sum())
            for k in range(6):
                tot["boards_err_hist"][k] += int(((nb == k) if k < 5 else (nb >= 5)).sum())
            # template decode: separators from template, cells restricted to digits 1..16
            pt = logits[:, :, 1:17].argmax(-1) + 1
            pt = torch.where(cell.to(dev)[None], pt, template.to(dev)[None])
            tot["exact_tmpl"] += int((pt == x).all(1).sum())
            # decode the continuous (unquantized) encoder output
            wc = logits_c.argmax(-1) != x
            tot["exact_cont"] += int((wc.sum(1) == 0).sum()); tot["tok_err_cont"] += int(wc.sum())
            # final-level residual size at wrong vs right positions
            r = (z.float() - zh[-1]).norm(dim=-1)
            res_err += float(r[wrong].sum()); n_err_pos += int(wrong.sum())
            res_ok += float(r[~wrong].sum()); n_ok_pos += int((~wrong).sum())
            last = idx[:, -vq.levels[-1]:]
            code_all += torch.bincount(last.flatten().cpu(), minlength=len(code_all)).float()
            code_err += torch.bincount(last[wrong].cpu(), minlength=len(code_all)).float()
    W = vq.embeddings[-1].weight.float()
    dist = torch.cdist(W, W) + torch.eye(len(W), device=W.device) * 1e9
    B = tot["boards"]
    o = dict(
        exact=tot["exact"]/B, exact_template=tot["exact_tmpl"]/B, exact_continuous_z=tot["exact_cont"]/B,
        wrong_tokens_per_board=tot["tok_err"]/B, wrong_tokens_per_board_continuous=tot["tok_err_cont"]/B,
        frac_errors_on_separators=tot["err_sep"]/max(1, tot["tok_err"]),
        boards_by_num_errors={("5+" if k == 5 else str(k)): c/B for k, c in enumerate(tot["boards_err_hist"])},
        mean_final_residual_wrong=res_err/max(1, n_err_pos), mean_final_residual_right=res_ok/max(1, n_ok_pos),
        last_level_min_code_dist=float(dist.min()), last_level_median_nn_dist=float(dist.min(1).values.median()),
        last_level_codes_with_most_errors=[(int(c), int(code_err[c]), round(float(code_err[c]/max(1, code_all[c])), 5))
                                           for c in code_err.argsort(descending=True)[:5]],
        last_level_error_share_top3_codes=float(code_err.sort(descending=True).values[:3].sum()/max(1, code_err.sum())),
    )
    out[ep] = o
    print(f"\n=== {ep} ==="); [print(f"  {k}: {v}") for k, v in o.items()]
if args.out_json:
    json.dump(out, open(args.out_json, "w"), indent=1)
