"""Generate 9x9 Sudoku train/val splits in NCM's token format (for the 9x9 recipe check).

Each board: a random solved grid (randomized backtracking) with a uniformly random number of
clues in [--min-clues, --max-clues]. Puzzles have a unique solution (cells dug in random order
while the solution stays unique), like upstream's released test boards; --no-unique keeps random
cells instead. The test set is upstream's released boards (hazyresearch/ncm-datasets), not
generated here.

Output `<out-dir>/sudoku_9_<split>.pt` (torch.load(..., weights_only=True)):
  prefix_ids  uint8 (N, 91): [BOS] + 89 board tokens (blank = 0) + [BOS], as upstream's puzzles
  target_ids  uint8 (N, 89): the solution, 9 rows of 9 digits (1-9) separated by '|' (10)
  num_clues   uint8 (N,)
  meta        dict: arguments and seed
Solved grids are unique within and across splits. Output is identical for any --workers.

Usage (from the repo root):
  python scripts/generate_sudoku.py --out-dir data/sudoku [--train-size 1000000] [--val-size 10000]
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from approaches.ncm.sudoku.tokenizer import SudokuTokenizer
from shared.tasks.sudoku import Sudoku

CHUNK = 5000
SPLIT_SALT = {"train": 0, "val": 1}


def _chunk(args: tuple[int, int, int, int, bool]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed, count, min_clues, max_clues, unique = args
    rng = random.Random(seed)
    task, tok = Sudoku(), SudokuTokenizer()
    prefix = np.empty((count, 91), np.uint8)
    target = np.empty((count, 89), np.uint8)
    clues = np.empty(count, np.uint8)
    for i in range(count):
        k = rng.randint(min_clues, max_clues)
        inst, sol = task.generate_pair(rng, num_clues=k, unique=unique)
        prefix[i] = tok.encode_puzzle(inst.clues)
        target[i] = tok.encode_assignment(sol)
        clues[i] = k
    return prefix, target, clues


def generate_split(name: str, size: int, args, seen: set[bytes]) -> dict:
    prefixes, targets, clues, filled, round_idx = [], [], [], 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while filled < size:
            # Over-generate slightly so duplicates never leave the split short.
            need = size - filled
            n_chunks = -(-int(need * 1.01 + 1) // CHUNK)
            jobs = [
                (
                    (args.seed * 1_000_003 + SPLIT_SALT[name]) * 1_000_003
                    + round_idx * 100_003
                    + j,
                    CHUNK,
                    args.min_clues,
                    args.max_clues,
                    not args.no_unique,
                )
                for j in range(n_chunks)
            ]
            for p, t, c in pool.map(_chunk, jobs):
                for i in range(len(t)):
                    if filled == size:
                        break
                    key = t[i].tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    prefixes.append(p[i])
                    targets.append(t[i])
                    clues.append(c[i])
                    filled += 1
            round_idx += 1
    return {
        "prefix_ids": torch.from_numpy(np.stack(prefixes)),
        "target_ids": torch.from_numpy(np.stack(targets)),
        "num_clues": torch.from_numpy(np.asarray(clues, np.uint8)),
        "meta": {
            "split": name,
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data/sudoku"))
    ap.add_argument("--train-size", type=int, default=1_000_000)
    ap.add_argument("--val-size", type=int, default=10_000)
    ap.add_argument("--min-clues", type=int, default=30)
    ap.add_argument("--max-clues", type=int, default=40)
    ap.add_argument(
        "--no-unique",
        action="store_true",
        help="keep random cells; puzzles may have several solutions",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if not 0 <= args.min_clues <= args.max_clues <= 81:
        ap.error("need 0 <= --min-clues <= --max-clues <= 81")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[bytes] = set()
    for name, size in (("val", args.val_size), ("train", args.train_size)):
        if size <= 0:
            continue
        t0 = time.perf_counter()
        payload = generate_split(name, size, args, seen)
        out = args.out_dir / f"sudoku_9_{name}.pt"
        torch.save(payload, out)
        dt = time.perf_counter() - t0
        print(
            f"{name}: {size} boards in {dt:.1f}s ({size / dt:.0f}/s), "
            f"prefix {tuple(payload['prefix_ids'].shape)}, target {tuple(payload['target_ids'].shape)} -> {out}"
        )


if __name__ == "__main__":
    main()
