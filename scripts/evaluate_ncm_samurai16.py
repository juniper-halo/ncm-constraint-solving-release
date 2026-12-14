"""Evaluate a matched NCM generator/tokenizer on every Samurai puzzle, without code filtering.

Writes resumable per-board CSV and predicted tokens, plus a JSON summary. Both raw predictions
and predictions with the original clues restored are scored; these are separate results.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from approaches.ncm.generator import NCMGenerator, freeze_tokenizer, generate_tokens, samurai_task
from approaches.ncm.vqvae_train import build_vqvae


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def violations(cells, clues, overlap):
    b = len(cells)
    grid = cells.reshape(b, 5, 16, 16)
    units = np.concatenate([
        grid.reshape(b, 80, 16),
        grid.swapaxes(-1, -2).reshape(b, 80, 16),
        grid.reshape(b, 5, 4, 4, 4, 4).transpose(0, 1, 2, 4, 3, 5).reshape(b, 80, 16),
    ], axis=1)
    pairs = (units[..., :, None] == units[..., None, :])
    pairs &= (units[..., :, None] >= 0) & (units[..., :, None] < 16)
    duplicates = (pairs & np.triu(np.ones((16, 16), dtype=bool), 1)).sum((1, 2, 3))
    invalid = ((cells < 0) | (cells >= 16)).sum(1)
    clue_errors = ((clues >= 0) & (cells != clues)).sum(1)
    overlap_errors = (cells[:, overlap[:, 0]] != cells[:, overlap[:, 1]]).sum(1)
    ordered = np.sort(units, axis=-1)
    distinct = 1 + (ordered[..., 1:] != ordered[..., :-1]).sum(-1)
    deficits = (16 - distinct).sum(1)
    return duplicates + invalid + clue_errors + overlap_errors, deficits + overlap_errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--weights", choices=["raw", "ema"], default="ema")
    ap.add_argument("--decoding", choices=["hard", "soft"], default="soft")
    ap.add_argument("--temperature", type=float, default=3.75)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error("batch size and limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    print("Loading generator and tokenizer", flush=True)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tk = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    checkpoint_step = int(ck["step"])
    vq = build_vqvae(tk["vqvae_config"])
    vq.load_state_dict(tk["model"])
    freeze_tokenizer(vq, args.device)
    cfg = OmegaConf.create(ck["model_config"])
    cfg.use_varlen_attention = cfg.use_flex_attention = False
    model = NCMGenerator(vq, cfg, init_weights=False)
    model.load_trainable_state_dict(ck["model"])
    if args.weights == "ema":
        if ck.get("ema") is None:
            raise ValueError("Checkpoint contains no EMA weights")
        params = list(model.parameters())
        if len(params) != len(ck["ema"]):
            raise ValueError("EMA parameter count mismatch")
        with torch.no_grad():
            for p, saved in zip(params, ck["ema"]):
                if p.shape != saved.shape:
                    raise ValueError("EMA parameter shape mismatch")
                p.copy_(saved)
    model.to(args.device).eval()
    # Optimizer/RNG state and duplicate checkpoint weights are unnecessary during inference.
    del ck, tk
    gc.collect()
    data = torch.load(args.data, map_location="cpu", weights_only=True)
    n = min(len(data["prefix_ids"]), args.limit or len(data["prefix_ids"]))
    meta = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
        "tokenizer": str(args.tokenizer.resolve()), "tokenizer_sha256": sha256(args.tokenizer),
        "data": str(args.data.resolve()), "data_sha256": sha256(args.data),
        "checkpoint_step": checkpoint_step, "weights": args.weights,
        "decoding": args.decoding, "soft_temperature": args.temperature,
        "device": args.device, "precision": args.precision,
        "torch_version": torch.__version__, "num_boards": n, "batch_size": args.batch_size,
    }
    mp = args.output / "metadata.json"
    cp = args.output / "per_board.csv"
    rows = []
    if args.resume and mp.exists():
        if json.loads(mp.read_text()) != meta:
            raise ValueError("Resume metadata differs from saved evaluation")
        with cp.open() as f:
            rows = list(csv.DictReader(f))
        if [int(r["board"]) for r in rows] != list(range(len(rows))):
            raise ValueError("Saved rows are not a contiguous puzzle prefix")
    elif cp.exists():
        raise FileExistsError("Output exists; use --resume or another output directory")
    mp.write_text(json.dumps(meta, indent=2) + "\n")
    pred_path = args.output / "predicted_tokens.npy"
    preds = np.lib.format.open_memmap(
        pred_path, mode="r+" if rows else "w+", dtype=np.uint8,
        shape=(n, data["target_ids"].shape[1]),
    )
    task = samurai_task(16)
    overlap = np.array(task.task._overlap_pairs)
    fields = ["board", "difficulty", "valid", "valid_writeback", "violations",
              "violations_writeback", "mdlm_style_errors", "mdlm_style_errors_writeback",
              "cell_accuracy", "blank_cell_accuracy", "cell_accuracy_writeback",
              "clue_kept", "inference_seconds_per_board"]
    start = time.perf_counter()
    offset = len(rows)
    with cp.open("a", newline="") as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        if not rows:
            writer.writeheader()
        for lo in range(offset, n, args.batch_size):
            hi = min(n, lo + args.batch_size)
            prefix = data["prefix_ids"][lo:hi].long().to(args.device)
            sync(args.device)
            began = time.perf_counter()
            amp = (torch.autocast(args.device.split(":")[0],
                                 dtype=torch.bfloat16 if args.precision == "bf16" else torch.float16)
                   if args.precision != "fp32" else nullcontext())
            with amp:
                _, tokens = generate_tokens(model, prefix, args.decoding == "soft", args.temperature)
            tokens = tokens.cpu()
            sync(args.device)
            inference = time.perf_counter() - began
            clues, cells = task.clues(prefix), task.cells(tokens)
            target = task.cells(data["target_ids"][lo:hi])
            written = np.where(clues >= 0, clues, cells)
            raw_v, errors = violations(cells, clues, overlap)
            wb_v, wb_errors = violations(written, clues, overlap)
            if lo == offset:
                for j in range(hi - lo):
                    inst = task.make_instance(tuple(int(x) for x in clues[j]))
                    assert raw_v[j] == task.task.count_violations(inst, cells[j].tolist())
                    assert wb_v[j] == task.task.count_violations(inst, written[j].tolist())
            preds[lo:hi] = tokens.numpy().astype(np.uint8)
            preds.flush()
            for j, i in enumerate(range(lo, hi)):
                blank = clues[j] < 0
                row = dict(zip(fields, [
                    i, data["difficulties"][i], bool(raw_v[j] == 0), bool(wb_v[j] == 0),
                    int(raw_v[j]), int(wb_v[j]), int(errors[j]), int(wb_errors[j]),
                    float((cells[j] == target[j]).mean()),
                    float((cells[j, blank] == target[j, blank]).mean()),
                    float((written[j] == target[j]).mean()),
                    bool(((cells[j] == clues[j]) | blank).all()), inference / (hi - lo),
                ]))
                writer.writerow(row)
                rows.append(row)
            f.flush()
            if lo == offset or hi == n or hi % 100 < args.batch_size:
                elapsed = time.perf_counter() - start
                eta = elapsed / (hi - offset) * (n - hi)
                print(f"{hi}/{n} boards; {elapsed:.1f}s elapsed; ETA {eta / 60:.1f} min", flush=True)
    def summarize(group):
        out = {"num_boards": len(group)}
        for key in fields[2:]:
            vals = [float(str(r[key]).lower() == "true") if key.startswith("valid") or key == "clue_kept"
                    else float(r[key]) for r in group]
            out[key] = float(np.mean(vals))
        # Match the MDLM notebook: pool correct blank cells across boards rather than
        # giving an easy board with fewer blanks the same weight as a hard board.
        indices = [int(r["board"]) for r in group]
        blank_counts = (task.clues(data["prefix_ids"][indices]) < 0).sum(1)
        out["blank_cell_accuracy_board_mean"] = out["blank_cell_accuracy"]
        out["blank_cell_accuracy"] = float(np.average(
            [float(r["blank_cell_accuracy"]) for r in group], weights=blank_counts,
        ))
        for key in ["valid", "valid_writeback"]:
            rate = out[key]
            samples = np.random.default_rng(0).binomial(len(group), rate, 10000) / len(group)
            out[key + "_bootstrap_95_ci"] = np.quantile(samples, [.025, .975]).tolist()
            out[key + "_count"] = round(rate * len(group))
        return out
    report = {**meta, "overall": summarize(rows), "by_difficulty": {
        d: summarize([r for r in rows if r["difficulty"] == d])
        for d in sorted({r["difficulty"] for r in rows})
    }, "forward_passes_per_board": len(model.levels),
        "total_inference_seconds": sum(float(r["inference_seconds_per_board"]) for r in rows),
        "gpu_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
