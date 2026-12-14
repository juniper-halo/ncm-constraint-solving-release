"""Evaluate the uploaded AR or MDLM checkpoint on a specified Samurai N=16 split.

AR uses the existing greedy generation function. MDLM uses `approaches.mdlm.mdlm`, which holds the
notebook's model and its confident-first, 12-pass fp16 decoder; `tests/baselines/test_mdlm.py` pins that
module to the notebook cells. Pass --notebook to record the notebook's hash in the metadata.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from approaches.ar.ar import build_ar_model
from approaches.mdlm.mdlm import SamuraiModel, fill_in
from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer
from evaluate_ar_samurai16 import greedy_generate
from evaluate_ncm_samurai16 import samurai_task, sha256, sync, violations


def load_model(args, checkpoint):
    if args.model == "ar":
        weights = checkpoint["model"]
        vocab, width = weights["transformer.wte.weight"].shape
        length = weights["transformer.wpe.weight"].shape[0]
        model = build_ar_model(vocab_size=vocab, max_seq_len=length, bos_token_id=20,
                               eos_token_id=21, pad_token_id=19, d_model=width)
        model.load_state_dict(weights)
        return model.to("cuda").eval()
    model = SamuraiModel(256, 8)
    model.load_state_dict(checkpoint["model"])
    return model.to("cuda").eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["ar", "mdlm"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--notebook", type=Path, help="record this notebook's hash in the metadata")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error("batch size and limit must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("This evaluator requires the remote CUDA GPU")
    torch.manual_seed(0)
    torch.set_num_threads(8)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    step = int(checkpoint["step"])
    model = load_model(args, checkpoint)
    del checkpoint
    gc.collect()
    data = torch.load(args.data, map_location="cpu", weights_only=True)
    n = min(len(data["prefix_ids"]), args.limit or len(data["prefix_ids"]))
    tok = SamuraiSudokuTokenizer(16)
    task = samurai_task(16)
    overlap = np.asarray(task.task._overlap_pairs)
    pos = torch.as_tensor(task.cell_pos, device="cuda")
    template = torch.from_numpy(tok._board_template).to("cuda")
    meta = {
        "model": args.model, "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint), "checkpoint_step": step,
        "data": str(args.data.resolve()), "data_sha256": sha256(args.data),
        "num_boards": n, "batch_size": args.batch_size, "device": "cuda",
        "gpu_name": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "precision": "bf16" if args.model == "ar" else "fp16",
        "decoding": "greedy" if args.model == "ar" else "confident_first_12_passes",
    }
    if args.notebook:
        meta["notebook_sha256"] = sha256(args.notebook)
    cp, mp = args.output / "per_board.csv", args.output / "metadata.json"
    rows = []
    if args.resume and mp.exists():
        if json.loads(mp.read_text()) != meta:
            raise ValueError("Resume metadata mismatch")
        with cp.open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["board"]) for r in rows] == list(range(len(rows)))
    elif cp.exists():
        raise FileExistsError("Output exists; use --resume or another directory")
    mp.write_text(json.dumps(meta, indent=2) + "\n")
    saved = np.lib.format.open_memmap(args.output / "predicted_tokens.npy",
                                    mode="r+" if rows else "w+", dtype=np.uint8,
                                    shape=(n, tok.target_len))
    fields = ["board", "difficulty", "valid", "valid_writeback", "violations",
              "violations_writeback", "mdlm_style_errors", "mdlm_style_errors_writeback",
              "cell_accuracy", "blank_cell_accuracy", "cell_accuracy_writeback", "clue_kept",
              "inference_seconds_per_board"]
    began, offset = time.perf_counter(), len(rows)
    with cp.open("a", newline="") as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        if not rows:
            writer.writeheader()
        for lo in range(offset, n, args.batch_size):
            hi = min(n, lo + args.batch_size)
            prefix = data["prefix_ids"][lo:hi].long().to("cuda")
            sync("cuda")
            started = time.perf_counter()
            if args.model == "ar":
                tokens = greedy_generate(model, prefix, tok.target_len)
            else:
                boards = fill_in(model, prefix[:, pos + 1], "confident", 12, autocast=True)
                tokens = template.expand(hi - lo, -1).clone()
                tokens[:, pos] = boards
            tokens = tokens.cpu()
            sync("cuda")
            seconds = time.perf_counter() - started
            clues, cells = task.clues(prefix), task.cells(tokens)
            target = task.cells(data["target_ids"][lo:hi])
            written = np.where(clues >= 0, clues, cells)
            raw_v, errors = violations(cells, clues, overlap)
            wb_v, wb_errors = violations(written, clues, overlap)
            if lo == offset:
                for j in range(min(hi - lo, 16)):
                    inst = task.make_instance(tuple(clues[j].tolist()))
                    assert raw_v[j] == task.task.count_violations(inst, cells[j].tolist())
                    assert wb_v[j] == task.task.count_violations(inst, written[j].tolist())
            saved[lo:hi] = tokens.numpy().astype(np.uint8)
            saved.flush()
            for j, i in enumerate(range(lo, hi)):
                blank = clues[j] < 0
                row = dict(zip(fields, [
                    i, data["difficulties"][i], bool(raw_v[j] == 0), bool(wb_v[j] == 0),
                    int(raw_v[j]), int(wb_v[j]), int(errors[j]), int(wb_errors[j]),
                    float((cells[j] == target[j]).mean()),
                    float((cells[j, blank] == target[j, blank]).mean()),
                    float((written[j] == target[j]).mean()),
                    bool(((cells[j] == clues[j]) | blank).all()), seconds / (hi - lo),
                ]))
                writer.writerow(row)
                rows.append(row)
            f.flush()
            elapsed = time.perf_counter() - began
            eta = elapsed / (hi - offset) * (n - hi)
            print(f"{args.model}: {hi}/{n}; elapsed {elapsed:.1f}s; ETA {eta/60:.1f} min", flush=True)
    def summarize(group):
        out = {"num_boards": len(group)}
        for key in fields[2:]:
            values = [float(str(r[key]).lower() == "true") if key.startswith("valid") or key == "clue_kept"
                      else float(r[key]) for r in group]
            out[key] = float(np.mean(values))
        counts = (task.clues(data["prefix_ids"][[int(r["board"]) for r in group]]) < 0).sum(1)
        out["blank_cell_accuracy_board_mean"] = out["blank_cell_accuracy"]
        out["blank_cell_accuracy"] = float(np.average(
            [float(r["blank_cell_accuracy"]) for r in group], weights=counts))
        for key in ["valid", "valid_writeback"]:
            out[key + "_count"] = round(out[key] * len(group))
            draws = np.random.default_rng(0).binomial(len(group), out[key], 10000) / len(group)
            out[key + "_bootstrap_95_ci"] = np.quantile(draws, [.025, .975]).tolist()
        return out
    report = {**meta, "overall": summarize(rows), "by_difficulty": {
        d: summarize([r for r in rows if r["difficulty"] == d])
        for d in sorted({r["difficulty"] for r in rows})
    }, "forward_passes_per_board": 1359 if args.model == "ar" else 12,
        "total_inference_seconds": sum(float(r["inference_seconds_per_board"]) for r in rows)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
