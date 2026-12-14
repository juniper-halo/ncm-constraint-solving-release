"""Paired 9x9 Sudoku repair comparison for AR, random, and greedy starts."""

from __future__ import annotations

import argparse
import csv
import json
import random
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


POSITIONS = [row * 10 + col for row in range(9) for col in range(9)]
PEERS = []
for _cell in range(81):
    _row, _col = divmod(_cell, 9)
    _box_row, _box_col = _row // 3, _col // 3
    PEERS.append([
        _other for _other in range(81) if _other != _cell and (
            _other // 9 == _row or _other % 9 == _col
            or ((_other // 27) == _box_row and (_other % 9) // 3 == _box_col)
        )
    ])


def cells(tokens: list[int], positions: list[int]) -> list[int]:
    return [tokens[pos] - 1 if 1 <= tokens[pos] <= 9 else -1 for pos in positions]


def greedy_start(instance: SudokuInstance, rng: random.Random) -> list[int]:
    """Naked-single propagation, with random values for anything left unresolved."""
    assignment = list(instance.clues)
    while True:
        changed = False
        for cell, value in enumerate(assignment):
            if value >= 0:
                continue
            used = {assignment[p] for p in PEERS[cell] if assignment[p] >= 0}
            candidates = [v for v in range(9) if v not in used]
            if len(candidates) == 1:
                assignment[cell] = candidates[0]
                changed = True
        if not changed:
            break
    for cell, value in enumerate(assignment):
        if value < 0:
            assignment[cell] = rng.randrange(9)
    return assignment


def min_conflicts(
    instance: SudokuInstance,
    start: list[int],
    rng: random.Random,
    max_steps: int,
) -> tuple[list[int], bool, int, float]:
    """Repair one full assignment while preserving every clue."""
    began = time.perf_counter()
    assignment = list(start)
    mutable = [i for i, clue in enumerate(instance.clues) if clue < 0]
    for i, clue in enumerate(instance.clues):
        if clue >= 0:
            assignment[i] = clue

    def conflicts(cell: int, value: int) -> int:
        return sum(assignment[p] == value for p in PEERS[cell])

    for step in range(max_steps + 1):
        bad = [i for i in mutable if conflicts(i, assignment[i])]
        if not bad:
            return assignment, True, step, time.perf_counter() - began
        if step == max_steps:
            break
        cell = rng.choice(bad)
        scores = [conflicts(cell, value) for value in range(9)]
        best = min(scores)
        assignment[cell] = rng.choice([v for v, score in enumerate(scores) if score == best])
    return assignment, False, max_steps, time.perf_counter() - began


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clues", type=int, choices=[30, 35, 40], default=30)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 1 or args.max_steps < 0:
        raise ValueError("--limit must be positive and --max-steps nonnegative")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(ROOT / "data/sudoku9/sudoku_9_val.pt", map_location="cpu", weights_only=False)
    keep = data["num_clues"] == args.clues
    prefixes, targets = data["prefix_ids"][keep], data["target_ids"][keep]
    if args.clues == 30:
        prefixes, targets = prefixes[200:], targets[200:]
    prefixes, targets = prefixes[:args.limit], targets[:args.limit]

    with (ROOT / "configs/model/ar.yaml").open() as f:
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
        ROOT / "results/ar/sudoku9/latest.pt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Generate all AR drafts in batches, matching evaluate_ar_sudoku9.py.
    drafts = []
    inference_started = time.perf_counter()
    for start in range(0, len(prefixes), args.batch_size):
        end = min(start + args.batch_size, len(prefixes))
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch = greedy_generate(
            model, prefixes[start:end].to(device=device, dtype=torch.long), targets.shape[1]
        ).cpu()
        if device.type == "cuda":
            torch.cuda.synchronize()
        drafts.extend(batch.tolist())
    inference_seconds = time.perf_counter() - inference_started

    task = Sudoku()
    rows = []
    for i, (prefix, draft) in enumerate(zip(prefixes, drafts)):
        clues = cells(prefix.tolist()[1:-1], POSITIONS)
        instance = SudokuInstance(clues=tuple(clues))
        starts = {
            "ar": cells(draft, POSITIONS),
            "random": [rng.randrange(9) for _ in range(81)],
            "greedy": greedy_start(instance, rng),
        }
        row = {"board": i, "exact_seconds": None}
        exact_start = time.perf_counter()
        exact = task.solve(instance)
        row["exact_seconds"] = time.perf_counter() - exact_start
        row["exact_solved"] = exact is not None

        for name, assignment in starts.items():
            row[f"{name}_draft_violations"] = task.count_violations(instance, assignment)
            repaired, solved, steps, seconds = min_conflicts(
                instance, assignment, random.Random(args.seed + i), args.max_steps
            )
            row[f"{name}_repair_solved"] = solved
            row[f"{name}_repair_steps"] = steps
            row[f"{name}_repair_seconds"] = seconds
            row[f"{name}_repaired_violations"] = task.count_violations(instance, repaired)
        rows.append(row)
        if (i + 1) % 25 == 0 or i + 1 == len(prefixes):
            print(f"repaired {i + 1}/{len(prefixes)}")

    report = {
        "task": "sudoku9",
        "clues": args.clues,
        "checkpoint_step": int(checkpoint["step"]),
        "num_boards": len(rows),
        "max_repair_steps": args.max_steps,
        "ar_inference_seconds": inference_seconds,
        "exact_solver_mean_seconds": sum(r["exact_seconds"] for r in rows) / len(rows),
        "starts": {},
    }
    for name in ("ar", "random", "greedy"):
        report["starts"][name] = {
            "mean_draft_violations": sum(r[f"{name}_draft_violations"] for r in rows) / len(rows),
            "repaired_solve_rate": sum(r[f"{name}_repair_solved"] for r in rows) / len(rows),
            "mean_repair_steps": sum(r[f"{name}_repair_steps"] for r in rows) / len(rows),
            "mean_repair_seconds": sum(r[f"{name}_repair_seconds"] for r in rows) / len(rows),
            "mean_repaired_violations": sum(r[f"{name}_repaired_violations"] for r in rows) / len(rows),
        }

    output = ROOT / "results/ar/sudoku9" / f"repair_eval_{args.clues}clue.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))
    print(f"saved_report={output}")
    print(f"saved_per_board={output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
