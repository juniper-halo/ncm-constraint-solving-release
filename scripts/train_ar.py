"""Train the autoregressive baseline on N=16 Samurai Sudoku."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from approaches.ar.ar import build_ar_model


def load_split(data_dir: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    path = data_dir / f"samurai_16_{split}.pt"
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data["prefix_ids"], data["target_ids"]


def make_batch(
    prefixes: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(len(prefixes), (batch_size,))
    prefix = prefixes[indices].to(device=device, dtype=torch.long)
    target = targets[indices].to(device=device, dtype=torch.long)

    input_ids = torch.cat((prefix, target), dim=1)
    labels = input_ids.clone()
    labels[:, : prefix.shape[1]] = -100
    return input_ids, labels


def batch_loss(
    model: torch.nn.Module,
    prefixes: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    input_ids, labels = make_batch(prefixes, targets, batch_size, device)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        return model(input_ids=input_ids, labels=labels, use_cache=False).loss


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    prefixes: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    num_batches: int,
    device: torch.device,
) -> float:
    model.eval()
    losses = [
        batch_loss(model, prefixes, targets, batch_size, device).item()
        for _ in range(num_batches)
    ]
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "rng_state": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
            },
        },
        temporary,
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = ROOT / "data" / "samurai_sudoku"
    train_prefix, train_target = load_split(data_dir, "train")
    val_prefix, val_target = load_split(data_dir, "val")

    prefix_len = train_prefix.shape[1]
    sequence_len = prefix_len + train_target.shape[1]

    with (ROOT / "configs" / "model" / "ar.yaml").open() as f:
        config = yaml.safe_load(f)
    architecture = dict(config["architecture"])
    configured_len = int(architecture.pop("max_seq_len"))
    if sequence_len != configured_len:
        raise ValueError(
            f"Data sequence length is {sequence_len}, but ar.yaml sets {configured_len}"
        )

    vocab_size = max(int(train_prefix.max()), int(train_target.max())) + 1
    bos_token_id = int(train_prefix[0, 0])
    eos_token_id = int(train_prefix[0, -1])
    pad_token_id = vocab_size - 3

    model = build_ar_model(
        vocab_size=vocab_size,
        max_seq_len=sequence_len,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        **architecture,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    output_dir = ROOT / "results" / "ar" / "samurai16"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "latest.pt"

    start_step = 0
    if args.resume:
        if not checkpoint.exists():
            raise FileNotFoundError(f"No checkpoint to resume: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        rng_state = state.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            torch.set_rng_state(rng_state["torch"])
            if rng_state["cuda"] is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])

    num_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"device={device}, parameters={num_params:,}, sequence_length={sequence_len}")
    print(f"train boards={len(train_prefix):,}, validation boards={len(val_prefix):,}")

    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be at least 1")

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        lr_scale = min(1.0, step / max(1, args.warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            micro_loss = batch_loss(
                model, train_prefix, train_target, args.batch_size, device
            )
            (micro_loss / args.grad_accum).backward()
            loss_sum += micro_loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0:
            mean_loss = loss_sum / args.grad_accum
            print(f"step={step} train_loss={mean_loss:.4f}")

        if step % args.eval_every == 0:
            val_loss = estimate_loss(
                model,
                val_prefix,
                val_target,
                args.batch_size,
                args.eval_batches,
                device,
            )
            print(f"step={step} validation_loss={val_loss:.4f}")
            model.train()

        if step % args.save_every == 0:
            save_checkpoint(checkpoint, model, optimizer, step)
            print(f"saved {checkpoint} at step {step}")

    save_checkpoint(checkpoint, model, optimizer, args.steps)
    print(f"training complete; final checkpoint saved to {checkpoint}")


if __name__ == "__main__":
    main()
