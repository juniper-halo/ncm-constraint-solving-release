"""Generate and verify Samurai Sudoku (N=16; N=9 for tests) train/val/test datasets."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from approaches.ncm.samurai_sudoku import SamuraiSudokuTokenizer
from shared.tasks.samurai_sudoku import SamuraiSudoku

DIFFICULTIES = ("easy", "medium", "hard")


def _worker_generate_encoded(
    args: tuple[int, int, int, bool, bool, bool],
) -> tuple[np.ndarray, np.ndarray, list[str], list[bytes]]:
    n, count, seed, verify, use_uint8, unique_solution = args
    task = SamuraiSudoku(n=n)
    tok = SamuraiSudokuTokenizer(n=n)
    rng = random.Random(seed)
    np_dtype = np.uint8 if use_uint8 else np.int64
    torch_dtype = torch.uint8 if use_uint8 else torch.long
    gen_fn = task.generate_unique_pair if unique_solution else task.generate_pair

    clues_list: list[tuple[int, ...]] = []
    sols_list: list[list[int]] = []
    diffs: list[str] = []
    digests: list[bytes] = []

    for idx in range(count):
        diff = DIFFICULTIES[idx % len(DIFFICULTIES)]
        inst, sol = gen_fn(rng, difficulty=diff)
        if verify and not task.is_valid(inst, sol):
            raise RuntimeError("Generated Samurai Sudoku solution failed verification!")
        clues_list.append(inst.clues)
        sols_list.append(sol)
        diffs.append(diff)
        digests.append(hashlib.blake2b(bytes(v + 1 for v in inst.clues), digest_size=16).digest())

    prefixes = tok.encode_puzzle_batch(clues_list, dtype=torch_dtype).numpy().astype(np_dtype)
    targets = tok.encode_batch(sols_list, dtype=torch_dtype).numpy().astype(np_dtype)
    return prefixes, targets, diffs, digests


def generate_encoded_splits_parallel(
    n: int,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 0,
    verify: bool = True,
    workers: int = 1,
    use_uint8: bool = True,
    chunk_size: int = 2000,
    unique_solution: bool = False,
) -> dict[str, dict[str, torch.Tensor | list[str]]]:
    """Generate deduplicated, tokenized splits in parallel with compact memory footprint."""
    tok = SamuraiSudokuTokenizer(n=n)
    np_dtype = np.uint8 if use_uint8 else np.int64
    torch_dtype = torch.uint8 if use_uint8 else torch.long
    seen_hashes: set[bytes] = set()
    rng = random.Random(seed)
    n_workers = max(1, workers)
    encoded_splits: dict[str, dict[str, torch.Tensor | list[str]]] = {}

    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for split_offset, (split_name, total_count) in enumerate(
            (("train", train_size), ("val", val_size), ("test", test_size))
        ):
            if total_count <= 0:
                encoded_splits[split_name] = {
                    "prefix_ids": torch.empty((0, tok.prefix_len), dtype=torch_dtype),
                    "target_ids": torch.empty((0, tok.target_len), dtype=torch_dtype),
                    "difficulties": [],
                }
                continue

            prefixes_out = np.empty((total_count, tok.prefix_len), dtype=np_dtype)
            targets_out = np.empty((total_count, tok.target_len), dtype=np_dtype)
            diffs_out: list[str] = []
            filled = 0
            round_idx = 0
            base_seed = rng.randrange(0, 2**31) + split_offset * 1_000_003

            while filled < total_count:
                remaining = total_count - filled
                num_tasks = max(n_workers, (remaining + chunk_size - 1) // chunk_size)
                per_task = max(1, min(chunk_size, (remaining + num_tasks - 1) // num_tasks))
                tasks = [
                    (
                        n,
                        min(per_task, remaining),
                        base_seed + round_idx * 100003 + t_idx,
                        verify,
                        use_uint8,
                        unique_solution,
                    )
                    for t_idx in range(num_tasks)
                ]
                for p_arr, t_arr, d_list, h_list in pool.map(_worker_generate_encoded, tasks):
                    keep_idx: list[int] = []
                    for i, digest in enumerate(h_list):
                        if digest not in seen_hashes:
                            seen_hashes.add(digest)
                            keep_idx.append(i)
                            if filled + len(keep_idx) == total_count:
                                break
                    if keep_idx:
                        k = len(keep_idx)
                        idx_arr = np.asarray(keep_idx, dtype=np.int64)
                        prefixes_out[filled : filled + k] = p_arr[idx_arr]
                        targets_out[filled : filled + k] = t_arr[idx_arr]
                        diffs_out.extend(d_list[i] for i in keep_idx)
                        filled += k
                    if filled == total_count:
                        break
                round_idx += 1

            encoded_splits[split_name] = {
                "prefix_ids": torch.from_numpy(prefixes_out),
                "target_ids": torch.from_numpy(targets_out),
                "difficulties": diffs_out,
            }

    return encoded_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[9, 16], required=True)
    parser.add_argument("--train-size", type=int, default=659000)
    parser.add_argument("--val-size", type=int, default=35000)
    parser.add_argument("--test-size", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--dtype", choices=["uint8", "int64"], default="uint8")
    parser.add_argument("--unique-solution", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/samurai_sudoku"))
    args = parser.parse_args()

    tok = SamuraiSudokuTokenizer(n=args.n)
    use_uint8 = args.dtype == "uint8"
    print(
        f"Samurai Sudoku N={args.n}: vocab_size={tok.vocab_size}, "
        f"prefix_len P={tok.prefix_len}, target_len L={tok.target_len}, "
        f"workers={args.workers}, dtype={args.dtype}, unique_solution={args.unique_solution}"
    )

    t0 = time.perf_counter()
    encoded_splits = generate_encoded_splits_parallel(
        n=args.n,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        verify=not args.no_verify,
        workers=args.workers,
        use_uint8=use_uint8,
        chunk_size=100 if args.unique_solution and args.n >= 16 else 2000,
        unique_solution=args.unique_solution,
    )
    gen_dt = time.perf_counter() - t0
    total_boards = args.train_size + args.val_size + args.test_size
    print(
        f"Generated {total_boards} unique boards in {gen_dt:.2f}s "
        f"({total_boards / max(gen_dt, 1e-6):.1f} boards/s)"
    )

    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in encoded_splits.items():
        prefixes = payload["prefix_ids"]
        targets = payload["target_ids"]
        out_path = args.data_dir / f"samurai_{args.n}_{name}.pt"
        torch.save(payload, out_path)
        print(
            f"Saved {name}: prefix={tuple(prefixes.shape)}, "  # type: ignore[union-attr]
            f"target={tuple(targets.shape)} ({args.dtype}) -> {out_path}"  # type: ignore[union-attr]
        )


if __name__ == "__main__":
    main()
