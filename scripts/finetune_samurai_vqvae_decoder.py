"""Decoder-only fine-tune of a Samurai VQ-VAE checkpoint on frozen codes.

The encoder, quantizer and codebooks are frozen (so the code sequence of every board is fixed); only the
decoder is trained to reconstruct the board from the quantized latent z_hat. Tests whether the decoder can
recover exact reconstruction when the last-level codes no longer identify each digit on their own.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from approaches.ncm.vqvae_train import _amp_context, build_vqvae, force_fp32_quantizer


@torch.no_grad()
def quantized_latent(model, x):
    with _amp_context("cuda", True):
        z = model.encode_z(x)
        _, zh = model.vq.z_to_idx(z, return_zhats=True)
    return zh[-1].float()


@torch.no_grad()
def evaluate(model, X, batch_size, device):
    model.decoder.eval()
    exact = wrong = 0
    for i in range(0, len(X), batch_size):
        x = X[i : i + batch_size].to(device).long()
        zh = quantized_latent(model, x)
        with _amp_context(device, True):
            pred = model.decoder(zh).argmax(-1)
        w = (pred != x).sum(1)
        exact += int((w == 0).sum())
        wrong += int(w.sum())
    model.decoder.train()
    return exact / len(X), wrong / len(X)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-path", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/samurai_sudoku"))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-boards", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--add-dec-layers",
        type=int,
        default=0,
        help="Append this many decoder blocks, initialised as identity (zero output projections), "
        "so training starts from the checkpoint's exact behaviour.",
    )
    args = p.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    vqvae_config = dict(ck["vqvae_config"])
    if args.add_dec_layers > 0:
        vqvae_config["dec_layers"] = int(vqvae_config.get("dec_layers", 1)) + args.add_dec_layers
    model = build_vqvae(vqvae_config)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected or any(not k.startswith("decoder.extra_blocks.") for k in missing):
        raise RuntimeError(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    if missing:
        n_old = len(model.decoder.extra_blocks) - args.add_dec_layers
        with torch.no_grad():
            for blk in list(model.decoder.extra_blocks)[n_old:]:
                for proj in (blk.attn.c_proj, blk.mlp.c_proj):
                    proj.weight.zero_()
                    if proj.bias is not None:
                        proj.bias.zero_()
        print(f"Added {args.add_dec_layers} identity-initialised decoder block(s): dec_layers={vqvae_config['dec_layers']}")
    model = model.to(device)
    force_fp32_quantizer(model)
    model.eval()  # encoder dropout off, quantizer never updates its codebooks in eval mode
    for prm in model.parameters():
        prm.requires_grad_(False)
    for prm in model.decoder.parameters():
        prm.requires_grad_(True)
    model.decoder.train()

    train = torch.load(args.data_dir / "samurai_16_train.pt", map_location="cpu", weights_only=True)["target_ids"]
    train = train.to(torch.uint8)
    val = torch.load(args.data_dir / "samurai_16_val.pt", map_location="cpu", weights_only=True)["target_ids"]
    val_sub = val[: args.eval_boards].to(torch.uint8)
    n_dec = sum(prm.numel() for prm in model.decoder.parameters())
    print(f"Decoder-only fine-tune of {args.ckpt} | decoder params={n_dec/1e6:.2f}M | steps={args.steps} "
          f"batch={args.batch_size} lr={args.lr}", flush=True)

    ex0, w0 = evaluate(model, val_sub, args.batch_size, device)
    print(f"step 0 | val exact={ex0:.4f} wrong_tokens/board={w0:.3f}", flush=True)
    best = ex0

    opt = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=1e-2)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        t = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))

    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(train), generator=gen)
    pos = 0
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, args.steps + 1):
        if pos + args.batch_size > len(perm):
            perm = torch.randperm(len(train), generator=gen)
            pos = 0
        x = train[perm[pos : pos + args.batch_size]].to(device).long()
        pos += args.batch_size
        zh = quantized_latent(model, x)
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1)
        with _amp_context(device, True):
            logits = model.decoder(zh)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), x.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
        opt.step()
        run_loss += float(loss.detach())
        if step % 100 == 0:
            print(f"step {step}/{args.steps} | recon={run_loss/100:.5f} lr={lr_at(step-1):.2e} "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)
            run_loss = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            ex, w = evaluate(model, val_sub, args.batch_size, device)
            print(f"step {step} | val exact={ex:.4f} wrong_tokens/board={w:.3f}", flush=True)
            if ex > best:
                best = ex
                args.out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "vqvae_config": vqvae_config,
                            "train_config": ck.get("train_config"), "metrics": {"val_exact_sub": ex},
                            "decoder_finetune": vars(args) | {"ckpt": str(args.ckpt), "out_path": str(args.out_path),
                                                              "data_dir": str(args.data_dir), "step": step}},
                           args.out_path)
                print(f"  saved best -> {args.out_path}", flush=True)

    print(f"Done | best val exact on {len(val_sub)} boards: {best:.4f} (start {ex0:.4f})", flush=True)


if __name__ == "__main__":
    main()
