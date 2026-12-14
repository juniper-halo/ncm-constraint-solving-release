from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from approaches.ar.ar import build_ar_model
from evaluate_ar_samurai16 import greedy_generate
from shared.tasks.sudoku import Sudoku, SudokuInstance


def cells(tokens: list[int], positions: list[int]) -> list[int]:
    return [
        token - 1 if 1 <= token <= 9 else -1
        for token in (tokens[pos] for pos in positions)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clues", type=int, choices=[30, 35, 40], default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(
        ROOT / "data" / "sudoku9" / "sudoku_9_val.pt",
        map_location="cpu",
        weights_only=False,
    )
    keep = data["num_clues"] == args.clues
    prefixes = data["prefix_ids"][keep]
    targets = data["target_ids"][keep]

    # Match the MDLM notebook: reserve the first 200 30-clue boards for validation.
    if args.clues == 30:
        prefixes, targets = prefixes[200:], targets[200:]

    if args.limit is not None:
        prefixes, targets = prefixes[:args.limit], targets[:args.limit]

    positions = [row * 10 + col for row in range(9) for col in range(9)]

    with (ROOT / "configs" / "model" / "ar.yaml").open() as f:
        config = yaml.safe_load(f)
    architecture = dict(config["architecture"])
    architecture.pop("max_seq_len", None)
    sequence_len = prefixes.shape[1] + targets.shape[1]
    vocab_size = max(int(prefixes.max()), int(targets.max())) + 1

    model = build_ar_model(
        vocab_size=vocab_size,
        max_seq_len=sequence_len,
        bos_token_id=int(prefixes[0, 0]),
        eos_token_id=None,
        pad_token_id=None,
        **architecture,
    ).to(device)

    checkpoint = torch.load(
        ROOT / "results" / "ar" / "sudoku9" / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(
        f"checkpoint_step={checkpoint['step']}, boards={len(prefixes)}, "
        f"clues={args.clues}, device={device}"
    )

    task = Sudoku()
    rows = []
    start_time = time.perf_counter()

    for start in range(0, len(prefixes), args.batch_size):
        end = min(start + args.batch_size, len(prefixes))
        predictions = greedy_generate(
            model,
            prefixes[start:end].to(device=device, dtype=torch.long),
            targets.shape[1],
        ).cpu()

        for offset, prediction in enumerate(predictions):
            idx = start + offset
            clue_values = cells(prefixes[idx].tolist()[1:-1], positions)
            assignment = cells(prediction.tolist(), positions)
            instance = SudokuInstance(clues=tuple(clue_values))
            violations = task.count_violations(instance, assignment)
            cell_accuracy = sum(
                prediction[pos].item() == targets[idx, pos].item()
                for pos in positions
            ) / 81
            blank_positions = [
                pos for pos in positions if int(prefixes[idx, pos + 1]) == 0
            ]
            blank_accuracy = sum(
                prediction[pos].item() == targets[idx, pos].item()
                for pos in blank_positions
            ) / len(blank_positions)

            rows.append({
                "board": idx,
                "valid": violations == 0,
                "violations": violations,
                "cell_accuracy": cell_accuracy,
                "blank_cell_accuracy": blank_accuracy,
                "exact_target_match": prediction.tolist() == targets[idx].tolist(),
            })

        print(f"evaluated {end}/{len(prefixes)}")

    elapsed = time.perf_counter() - start_time
    count = len(rows)
    report = {
        "task": "sudoku9",
        "clues": args.clues,
        "checkpoint_step": int(checkpoint["step"]),
        "num_boards": count,
        "valid_boards": sum(row["valid"] for row in rows),
        "solve_rate": sum(row["valid"] for row in rows) / count,
        "mean_constraint_violations": sum(row["violations"] for row in rows) / count,
        "mean_cell_accuracy": sum(row["cell_accuracy"] for row in rows) / count,
        "mean_blank_cell_accuracy": sum(row["blank_cell_accuracy"] for row in rows) / count,
        "forward_passes_per_board": int(targets.shape[1]),
        "exact_target_match_rate": sum(row["exact_target_match"] for row in rows) / count,
        "elapsed_seconds": elapsed,
        "seconds_per_board": elapsed / count,
    }

    output = ROOT / "results" / "ar" / "sudoku9" / f"test_eval_{args.clues}clue.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")

    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(report, indent=2))
    print(f"saved_report={output}")
    print(f"saved_per_board={csv_path}")


if __name__ == "__main__":
    main()
