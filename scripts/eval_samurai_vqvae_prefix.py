"""Evaluate per-level (prefix) reconstruction accuracy for Samurai Sudoku VQ-VAE checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer
from approaches.ncm.vqvae_train import build_vqvae, evaluate_vqvae_prefix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, action="append", required=True)
    parser.add_argument("--n", type=int, choices=[9, 16, 32], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/samurai_sudoku"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--max-boards", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    data_path = args.data_dir / f"samurai_{args.n}_{args.split}.pt"
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing dataset split: {data_path}")

    payload = torch.load(data_path, map_location="cpu", weights_only=True)
    target_ids = payload["target_ids"]
    if args.max_boards > 0:
        target_ids = target_ids[: args.max_boards]
    target_ids = target_ids.long()

    tok = SamuraiSudokuTokenizer(n=args.n)
    cell_mask = tok.cell_mask
    bf16 = not args.no_bf16
    all_results: dict[str, dict] = {}

    print(
        f"Evaluating {len(args.ckpt)} checkpoint(s) on {data_path} "
        f"({len(target_ids)} boards, device={args.device}, bf16={bf16}, "
        f"chance cell_acc={1.0 / args.n:.4f})"
    )

    for ckpt_path in args.ckpt:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        vqvae_cfg = ckpt["vqvae_config"]
        model = build_vqvae(vqvae_cfg).to(args.device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()

        metrics = evaluate_vqvae_prefix(
            model,
            target_ids,
            batch_size=args.batch_size,
            device=args.device,
            bf16=bf16,
            cell_mask=cell_mask,
        )
        levels = list(model.vq.levels)
        vocab_sizes = list(model.vq.vqvae_vocab_sizes)

        print(f"\n=== {ckpt_path} ===")
        print(f"{'level':>5} | {'codes':>5} | {'|V_k|':>5} | {'cell_acc':>8} | {'token_acc':>9} | {'exact_acc':>9}")
        print("-" * 57)
        for k, (lv, vs) in enumerate(zip(levels, vocab_sizes)):
            print(
                f"{k:5d} | {lv:5d} | {vs:5d} | "
                f"{metrics['prefix_cell_acc'][k]:8.4f} | "
                f"{metrics['prefix_token_acc'][k]:9.4f} | "
                f"{metrics['prefix_exact_acc'][k]:9.4f}"
            )

        all_results[str(ckpt_path)] = {
            "levels": levels,
            "vqvae_vocab_sizes": vocab_sizes,
            "num_boards": len(target_ids),
            **metrics,
        }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(all_results, indent=2))
        print(f"\nSaved JSON results -> {args.out_json}")


if __name__ == "__main__":
    main()
