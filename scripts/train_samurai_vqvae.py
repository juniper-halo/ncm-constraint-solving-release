"""Train Stage 1 Multiscale Residual VQ-VAE tokenizer from saved Samurai Sudoku splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from approaches.ncm.samurai_sudoku import (
    SamuraiSudokuTokenizer,
    default_samurai_vqvae_config,
    train_samurai_tokenizer,
)
from approaches.ncm.vqvae_train import VQVAETokenizerTrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[9, 16], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/samurai_sudoku"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("results/samurai_vqvae"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--dec-layers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--dec-positional", action="store_true")
    parser.add_argument("--pre-quant-groupnorm", type=int, default=8)
    parser.add_argument("--learned-l1-sampling", action="store_true")
    parser.add_argument("--no-learned-l1-cascade", action="store_true")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument(
        "--full-recon-weight",
        type=float,
        default=1.0,
        help="Multiply the reconstruction loss by this on steps that decode all levels (not fine-drop steps).",
    )
    parser.add_argument("--mid-eval-every", type=int, default=0,
                        help="Every N steps, evaluate --mid-eval-boards val boards into <out>_evals.csv (0 = off).")
    parser.add_argument("--mid-eval-boards", type=int, default=2000)
    parser.add_argument("--probe-every", type=int, default=0,
                        help="Every N steps, run the drift probe on --probe-boards val boards into <out>_probe.csv (0 = off).")
    parser.add_argument("--probe-boards", type=int, default=1000)
    parser.add_argument("--last-select", action="store_true",
                        help="Decoder-aware last-level assignment plus margin term (see VQVAETokenizerTrainConfig).")
    parser.add_argument("--last-select-near-frac", type=float, default=0.02)
    parser.add_argument("--last-select-weight", type=float, default=10.0)
    parser.add_argument("--last-select-no-reassign", action="store_true",
                        help="With --last-select: margin term only; codebook update and commitment keep the nearest codes.")
    parser.add_argument("--encoder-grad-mode", default="stock", choices=["stock", "both", "pcgrad_batch", "pcgrad_token"],
                        help="How full-decode and truncated-prefix reconstruction gradients reach the encoder.")
    parser.add_argument("--stop-at-step", type=int, default=0, help="Stop at this global step (0 = run all epochs).")
    parser.add_argument("--reseed", type=int, default=None,
                        help="After --resume-from, re-seed the RNG (changes data order and fine-drop/level-sup draws).")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Per-epoch checkpoint (<out>_epoch<N>.pt) to continue from; pass the original run's other flags unchanged.",
    )
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--num-levels", type=int, default=None)
    parser.add_argument("--codebook-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--enc-layers", type=int, default=0,
        help="Transformer blocks in the encoder before quantization (0 = token+position lookup only)",
    )
    parser.add_argument("--n-heads", type=int, default=8, help="Decoder attention heads")
    parser.add_argument("--dropout", type=float, default=0.1, help="Encoder-embedding and decoder dropout")
    parser.add_argument(
        "--levels",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
        help="Comma-separated manual level lengths (overrides --num-levels), e.g. 9,31,...,1359",
    )
    parser.add_argument("--fp32-quantizer", action="store_true", help="Run the VQ in fp32 under bf16 autocast")
    parser.add_argument("--emeans", action="store_true", help="e-means codebooks (data init, split revival, annealed EMA)")
    parser.add_argument("--emeans-alpha0", type=float, default=0.1, help="Initial EMA step (1-decay), cosine-annealed to 0.1x")
    parser.add_argument("--level-sup-n", type=int, default=0, help="Levels per step given straight-through CE supervision")
    parser.add_argument("--level-sup-weight", type=float, default=0.3)
    parser.add_argument("--prefix-eval", action="store_true", help="Per-level prefix recon eval each epoch")
    args = parser.parse_args()

    train_path = args.data_dir / f"samurai_{args.n}_train.pt"
    val_path = args.data_dir / f"samurai_{args.n}_val.pt"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"Missing {train_path}. Generate data first with scripts/generate_samurai_sudoku.py"
        )

    train_data = torch.load(train_path, weights_only=True)
    val_data = torch.load(val_path, weights_only=True) if val_path.is_file() else None
    train_targets = train_data["target_ids"]
    val_targets = val_data["target_ids"] if val_data is not None else None

    tok = SamuraiSudokuTokenizer(n=args.n)
    vqvae_cfg = default_samurai_vqvae_config(
        n=args.n,
        num_levels=args.num_levels,
        codebook_size=args.codebook_size,
        embed_dim=args.embed_dim,
        dec_layers=args.dec_layers,
        dec_positional=args.dec_positional,
        pre_quant_groupnorm=args.pre_quant_groupnorm,
        learned_l1_sampling=args.learned_l1_sampling,
        learned_l1_cascade=not args.no_learned_l1_cascade,
        n_heads=args.n_heads,
        dropout=args.dropout,
        manual_levels=args.levels,
        enc_layers=args.enc_layers,
    )
    levels = vqvae_cfg["vector_quantizer_config"]["levels"]["manual_levels"]
    print(
        f"Training Samurai N={args.n} VQ-VAE | vocab={tok.vocab_size}, L={tok.target_len}, "
        f"train={len(train_targets)}, val={len(val_targets) if val_targets is not None else 0}"
    )
    print(f"Levels (K={len(levels)}): {levels}")
    print(f"Codebook size: {vqvae_cfg['vqvae_vocab_size'][0]} per level")

    ckpt_path = args.out_path or (args.ckpt_dir / f"samurai_{args.n}_vqvae.pt")
    train_cfg = VQVAETokenizerTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        bf16=not args.no_bf16,
        init_from=args.init_from,
        resume_from=args.resume_from,
        full_recon_weight=args.full_recon_weight,
        mid_eval_every=args.mid_eval_every,
        mid_eval_boards=args.mid_eval_boards,
        probe_every=args.probe_every,
        probe_boards=args.probe_boards,
        encoder_grad_mode=args.encoder_grad_mode,
        last_select=args.last_select,
        last_select_near_frac=args.last_select_near_frac,
        last_select_weight=args.last_select_weight,
        last_select_reassign=not args.last_select_no_reassign,
        stop_at_step=args.stop_at_step,
        reseed=args.reseed,
        save_path=ckpt_path,
        log_every=args.log_every,
        seed=args.seed,
        fp32_quantizer=args.fp32_quantizer,
        prefix_eval=args.prefix_eval,
        emeans=args.emeans,
        emeans_alpha0=args.emeans_alpha0,
        level_sup_n=args.level_sup_n,
        level_sup_weight=args.level_sup_weight,
    )
    print(
        f"enc_layers={args.enc_layers}, dropout={args.dropout}, n_heads={args.n_heads}, dec_positional={args.dec_positional}, "
        f"fp32_quantizer={args.fp32_quantizer}, emeans={args.emeans}(a0={args.emeans_alpha0}), "
        f"level_sup_n={args.level_sup_n}(w={args.level_sup_weight}), full_recon_weight={args.full_recon_weight}, "
        f"batch={args.batch_size}, lr={args.lr}, epochs={args.epochs}"
        + (f", resume_from={args.resume_from}" if args.resume_from else "")
    )
    _, history = train_samurai_tokenizer(
        train_targets,
        val_targets,
        n=args.n,
        vqvae_config=vqvae_cfg,
        train_config=train_cfg,
    )
    last = history[-1]
    print(
        f"Training complete -> {ckpt_path} | "
        f"val_token_acc={last.get('val_token_acc', 0.0):.4f}, "
        f"val_exact_acc={last.get('val_exact_acc', 0.0):.4f}"
    )


if __name__ == "__main__":
    main()
