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
from shared.tasks.samurai_sudoku import SamuraiSudoku, SamuraiSudokuInstance
from train_ar import load_split


def cell_positions(n: int = 16) -> list[int]:
    positions = []
    grid_stride = n * n + n - 1
    for grid in range(5):
        grid_start = grid * (grid_stride + 1)
        for row in range(n):
            row_start = grid_start + row * (n + 1)
            positions.extend(row_start + col for col in range(n))
    return positions


@torch.inference_mode()
def greedy_generate(model, prompts: torch.Tensor, target_len: int) -> torch.Tensor:
    device_type = prompts.device.type
    with torch.autocast(
        device_type=device_type,
        dtype=torch.bfloat16,
        enabled=device_type == "cuda",
    ):
        output = model(input_ids=prompts, use_cache=True)
        past = output.past_key_values
        logits = output.logits[:, -1, :]
        generated = []

        for step in range(target_len):
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            if step + 1 < target_len:
                output = model(
                    input_ids=next_token,
                    past_key_values=past,
                    use_cache=True,
                )
                past = output.past_key_values
                logits = output.logits[:, -1, :]

    return torch.cat(generated, dim=1)


def to_cells(tokens: list[int], positions: list[int]) -> list[int]:
    return [
        token - 1 if 1 <= token <= 16 else -1
        for token in (tokens[pos] for pos in positions)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prefixes, targets = load_split(ROOT / "data" / "samurai_sudoku", "test")
    count = min(args.limit, len(prefixes))
    prefixes, targets = prefixes[:count], targets[:count]

    with (ROOT / "configs" / "model" / "ar.yaml").open() as f:
        config = yaml.safe_load(f)
    architecture = dict(config["architecture"])
    max_seq_len = int(architecture.pop("max_seq_len"))
    target_len = targets.shape[1]

    if prefixes.shape[1] + target_len != max_seq_len:
        raise ValueError("Dataset sequence length does not match ar.yaml")

    vocab_size = max(int(prefixes.max()), int(targets.max())) + 1
    model = build_ar_model(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        bos_token_id=int(prefixes[0, 0]),
        eos_token_id=int(prefixes[0, -1]),
        pad_token_id=vocab_size - 3,
        **architecture,
    ).to(device)

    checkpoint_path = ROOT / "results" / "ar" / "samurai16" / "latest.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"checkpoint_step={checkpoint['step']}, boards={count}, device={device}")

    positions = cell_positions()
    task = SamuraiSudoku(n=16)
    rows = []
    start_time = time.perf_counter()

    for start in range(0, count, args.batch_size):
        end = min(start + args.batch_size, count)
        predicted = greedy_generate(
            model,
            prefixes[start:end].to(device=device, dtype=torch.long),
            target_len,
        ).cpu()

        for offset, prediction in enumerate(predicted):
            idx = start + offset
            prefix_tokens = prefixes[idx].tolist()
            target_tokens = targets[idx].tolist()
            pred_tokens = prediction.tolist()

            clues = to_cells(prefix_tokens[1:-1], positions)
            assignment = to_cells(pred_tokens, positions)
            instance = SamuraiSudokuInstance(
                n=16,
                box_rows=4,
                box_cols=4,
                clues=tuple(clues),
            )
            violations = task.count_violations(instance, assignment)
            cell_accuracy = sum(
                pred_tokens[pos] == target_tokens[pos] for pos in positions
            ) / len(positions)
            blank_positions = [
                pos for pos in positions if prefix_tokens[pos + 1] == 0
            ]
            blank_accuracy = sum(
                pred_tokens[pos] == target_tokens[pos] for pos in blank_positions
            ) / len(blank_positions)

            rows.append({
                "board": idx,
                "valid": violations == 0,
                "violations": violations,
                "cell_accuracy": cell_accuracy,
                "blank_cell_accuracy": blank_accuracy,
                "exact_target_match": pred_tokens == target_tokens,
            })

        if end == count or end % (args.batch_size * 20) == 0:
            print(f"evaluated {end}/{count}")

    elapsed = time.perf_counter() - start_time
    report = {
        "task": "samurai_sudoku_n16",
        "checkpoint_step": int(checkpoint["step"]),
        "num_boards": count,
        "valid_boards": sum(row["valid"] for row in rows),
        "solve_rate": sum(row["valid"] for row in rows) / count,
        "mean_constraint_violations": sum(row["violations"] for row in rows) / count,
        "mean_cell_accuracy": sum(row["cell_accuracy"] for row in rows) / count,
        "mean_blank_cell_accuracy": sum(row["blank_cell_accuracy"] for row in rows) / count,
        "forward_passes_per_board": target_len,
        "exact_target_match_rate": sum(row["exact_target_match"] for row in rows) / count,
        "elapsed_seconds": elapsed,
        "seconds_per_board": elapsed / count,
    }

    output = args.output or (
        ROOT / "results" / "ar" / "samurai16" / f"pilot_{count}.json"
    )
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
