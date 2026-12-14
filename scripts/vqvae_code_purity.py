"""Last-level code -> digit purity: does each final-level code still mean one digit? (eval only)

On the first 10k val boards, over cells: how often the last-level code alone identifies the digit (purity),
the mutual information between code and digit (of 4 bits), and how many codes serve more than one digit.

Usage (from the repo root): python scripts/vqvae_code_purity.py <ckpt.pt> [<ckpt.pt> ...]
"""
import sys, torch
sys.path.insert(0, "src")
from approaches.ncm.vqvae_train import build_vqvae, force_fp32_quantizer, _amp_context
from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer
X = torch.load("data/samurai_sudoku/samurai_16_val.pt", map_location="cpu", weights_only=True)["target_ids"].long()[:10000]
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
    V = m.vq.vqvae_vocab_sizes[-1]; L = m.vq.levels[-1]
    joint = torch.zeros(V, 22, device="cuda")
    with torch.no_grad():
        for i in range(0, len(X), 256):
            x = X[i:i+256].cuda()
            with _amp_context("cuda", True):
                idx = m.vq.z_to_idx(m.encode_z(x))
            last = idx[:, -L:]
            c, t = last[:, cell], x[:, cell]
            joint.index_put_((c.flatten(), t.flatten()), torch.ones(c.numel(), device="cuda"), accumulate=True)
    p = joint / joint.sum()
    purity = float(joint.max(1).values.sum() / joint.sum())          # acc of predicting digit from final code alone
    pc = p.sum(1, keepdim=True); pt = p.sum(0, keepdim=True)
    mi = float((p * (p / (pc * pt)).clamp_min(1e-30).log2()).nansum())  # bits about the digit carried by final code
    used = int((joint.sum(1) > 0).sum())
    multi = int(((joint / joint.sum(1, keepdim=True).clamp_min(1)) > 0.05).sum(1).gt(1).sum())
    print(f"{ep}: final-code->digit purity={purity:.3f}  MI={mi:.2f} of 4.00 bits  codes used on cells={used}  codes serving >1 digit (>5%)={multi}")
