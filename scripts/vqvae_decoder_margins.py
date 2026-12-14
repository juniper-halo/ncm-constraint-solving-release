"""Decoder confidence on the full decode: logit margin (correct - best wrong) per cell. (eval only)

On the first 4k val boards, over cells: median margin, 0.1th percentile, and the share of cells below 0 / 2 / 5,
for the quantized decode and for decoding the unquantized encoder output.

Usage (from the repo root): python scripts/vqvae_decoder_margins.py <ckpt.pt> [<ckpt.pt> ...]
"""
import sys, torch
sys.path.insert(0, "src")
from approaches.ncm.vqvae_train import build_vqvae, force_fp32_quantizer, _amp_context
from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer
X = torch.load("data/samurai_sudoku/samurai_16_val.pt", map_location="cpu", weights_only=True)["target_ids"].long()[:4000]
def _label(p):
    """Short checkpoint label: <run folder>/<file stem>."""
    from pathlib import Path
    p = Path(p)
    return f"{p.parent.name}/{p.stem}"

cell = SamuraiSudokuTokenizer(n=16).cell_mask.bool().cuda()
for path in sys.argv[1:]:
    ep = _label(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_vqvae(ck["vqvae_config"]); m.load_state_dict(ck["model"]); m = m.cuda().eval(); force_fp32_quantizer(m)
    margins, zsep = [], []
    with torch.no_grad():
        for i in range(0, len(X), 200):
            x = X[i:i+200].cuda()
            with _amp_context("cuda", True):
                z = m.encode_z(x)
                _, zh = m.vq.z_to_idx(z, return_zhats=True)
                lg = m.decoder(zh[-1]).float()
                lgc = m.decoder(z).float()
            for L_, store in ((lg, margins), (lgc, zsep)):
                corr = L_.gather(-1, x[..., None]).squeeze(-1)
                other = L_.scatter(-1, x[..., None], float("-inf")).max(-1).values
                store.append((corr - other)[:, cell].flatten().cpu())
    mq, mc = torch.cat(margins), torch.cat(zsep)
    q = lambda t, p: float(t.quantile(p)) if t.numel() < 16_000_000 else float(t[torch.randperm(t.numel())[:5_000_000]].quantile(p))
    print(f"{ep}: quantized decode margin: median={mq.median():.2f}  p0.1%={q(mq,0.001):.2f}  "
          f"frac<0={float((mq<0).float().mean())*100:.3f}%  frac<2={float((mq<2).float().mean())*100:.2f}%  frac<5={float((mq<5).float().mean())*100:.2f}%"
          f" | unquantized z margin: median={mc.median():.2f} frac<2={float((mc<2).float().mean())*100:.3f}%")
