"""Splice two Samurai NCM generators by level: model A generates levels 0..b-1, model B the rest.

  python scripts/ncm_probes/splice_levels.py --coarse <A ckpt> --fine <B ckpt> --tokenizer <tok.pt> \
      --data-dir <v2> --codes-dir <codes> --n 500 --boundaries 3 5 6 7 8 9

Run from the repo root. Both generators must share the tokenizer. Generation is greedy and level by
level, exactly as in oracle_sweep.py (level j sees only the codes of levels < j, through the input
embedding; attention is block-diagonal), so a level can come from either model. Reported per
boundary b, on val boards: cell accuracy, blank-cell accuracy, boards solved, clues kept, and the
code match of the generated levels to the tokenizer's codes. b = 0 is B alone, b = K is A alone.
With --both-orders the roles are also swapped (B coarse, A fine).

Question it answers: does a wide model's coarse levels plus a deep model's fine levels beat either
model alone (the case for a split, coarse-wide / fine-narrow generator)?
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

sys.path.insert(0, "src")
from approaches.ncm.generator import (  # noqa: E402
    NCMGenerator,
    build_inputs,
    freeze_tokenizer,
    generator_config,
    level_slices,
    samurai_task,
)

spec = importlib.util.spec_from_file_location("tr", "scripts/train_ncm_generator.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

ap = argparse.ArgumentParser()
ap.add_argument("--coarse", type=Path, required=True, help="checkpoint A (generates levels < b)")
ap.add_argument("--fine", type=Path, required=True, help="checkpoint B (generates levels >= b)")
ap.add_argument("--tokenizer", type=Path, required=True)
ap.add_argument("--data-dir", type=Path, required=True)
ap.add_argument("--codes-dir", type=Path, required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--bs", type=int, default=50)
ap.add_argument("--boundaries", type=int, nargs="+", default=[3, 5, 6, 7, 8, 9])
ap.add_argument("--both-orders", action="store_true")
ap.add_argument("--out", type=Path)
args = ap.parse_args()

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_cudnn_sdp(False)
from torch.nn.attention import activate_flash_attention_impl  # noqa: E402

activate_flash_attention_impl("FA3")

vqvae, P = tr.load_tokenizer("samurai16", args.tokenizer)
vqvae = freeze_tokenizer(vqvae, dev)
levels, vocab = list(vqvae.vq.levels), list(vqvae.vq.vqvae_vocab_sizes)
K, sl = len(levels), level_slices(levels)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    cfg = generator_config(levels, vocab, P, n_layer=a["n_layer"], n_embd=a["n_embd"], n_head=a["n_head"],
                           dropout=0.0, rope_base=a["rope_base"], use_varlen_attention=True,
                           varlen_split=True, varlen_backend="flash")
    m = NCMGenerator(vqvae, cfg).to(dev)
    m.load_trainable_state_dict(ck["model"])
    name = f"{a['n_layer']}x{a['n_embd']}@{ck['step']}"
    print(f"{path}: {name}")
    return m.eval(), name


A, nameA = load(args.coarse)
B, nameB = load(args.fine)
task = samurai_task(16)
src = tr.CodesSource(args.data_dir / "samurai_16_val.pt", args.codes_dir / "samurai_16_val_codes.pt", levels)
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
vq, dec = vqvae.vq, vqvae.decoder


@torch.no_grad()
def splice(coarse, fine, prefix, shape_like, b):
    codes = torch.zeros_like(shape_like)
    for j in range(K):
        m = coarse if j < b else fine
        with amp():
            logits = m(build_inputs(m, prefix, codes))
        codes[:, sl[j]] = logits[:, sl[j]].argmax(-1)
    return codes


@torch.no_grad()
def decode(codes):
    with amp():
        return dec(vq.idx_to_z_q(codes)).argmax(-1)


bs = sorted(set([0, *args.boundaries, K]))
orders = [("A>B", A, B, nameA, nameB)] + ([("B>A", B, A, nameB, nameA)] if args.both_orders else [])
keys = [(o[0], b) for o in orders for b in bs if not (o[0] == "B>A" and b in (0, K))]
rows = {k: {"cell": [], "blank": [], "solved": [], "clue": [], "match": []} for k in keys}
t0 = time.time()
for i in range(0, args.n, args.bs):
    idx = torch.arange(i, min(args.n, i + args.bs))
    prefix, gt, _, target = src.get(idx, dev)
    blank = task.clues(prefix) < 0
    ref = task.cells(target)
    for tag, coarse, fine, _, _ in orders:
        for b in bs:
            if (tag, b) not in rows:
                continue
            codes = splice(coarse, fine, prefix, gt, b)
            tokens = decode(codes)
            s = task.score(prefix, tokens, target)
            cells = task.cells(tokens)
            r = rows[(tag, b)]
            r["cell"].append(s["cell_acc"])
            r["blank"].append(np.array([(c[m] == t[m]).mean() for c, t, m in zip(cells, ref, blank)]))
            r["solved"].append(s["violations"] == 0)
            r["clue"].append(s["clue_kept"])
            r["match"].append(torch.stack([(codes[:, s_] == gt[:, s_]).float().mean(1) for s_ in sl], 1)
                              .cpu().numpy())
    print(f"  {min(args.n, i + args.bs)}/{args.n} boards, {time.time() - t0:.0f} s", flush=True)

print(f"\nA = {nameA}, B = {nameB}; {args.n} val boards, greedy")
print("order  levels from coarse model  cell%  blank%  solved%  clues%   code match % L0-2 L3-6 L7-11")
out = {}
for (tag, b), r in rows.items():
    R = {m: np.concatenate(v) for m, v in r.items()}
    mm = R["match"].mean(0) * 100
    first, second = (nameA, nameB) if tag == "A>B" else (nameB, nameA)
    who = (f"{second} alone" if b == 0 else f"{first} alone" if b == K
           else f"0..{b - 1} {first}, {b}..{K - 1} {second}")
    res = {m: float(R[m].mean() * 100) for m in ("cell", "blank", "solved", "clue")}
    res["match"] = [float(x) for x in mm]
    out[f"{tag}/{b}"] = res
    print(f"{tag}    {who:42s} {res['cell']:5.1f}  {res['blank']:5.1f}   {res['solved']:5.1f}   "
          f"{res['clue']:5.1f}        {mm[0:3].mean():4.0f} {mm[3:7].mean():4.0f} {mm[7:].mean():5.0f}")
if args.out:
    args.out.write_text(json.dumps({"A": nameA, "B": nameB, "n": args.n, "results": out}, indent=1))
    print(f"wrote {args.out}")
