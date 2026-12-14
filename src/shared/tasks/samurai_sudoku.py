"""Samurai-style Sudoku as a CSP for N=16 (4x4 boxes), and N=9 (3x3 boxes) for tests.

Five overlapping N x N grids arranged in an X-layout:
  0: Top-Left (TL)
  1: Top-Right (TR)
  2: Center (C)
  3: Bottom-Left (BL)
  4: Bottom-Right (BR)

The Center grid shares its 4 corner (box_rows x box_cols) sub-boxes with the
corresponding inner corner sub-boxes of TL, TR, BL, and BR.

Grid generation (`grid_method`):
  "backtrack" (default): randomized MRV backtracking, so grids span the space of Sudoku
      grids. About 7.5 ms per 16x16 grid.
  "pattern": one shifted base grid
      with random row/column/band/stack/symbol permutations. Every grid is then a copy of
      one pattern (e.g. only `box_rows` distinct box-width row segments per grid), so the
      task is far easier than general Samurai Sudoku. Data made this way before 2026-12-07
      (all of `samurai_16_*` v1) has this property.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import random
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .base import Assignment, Task

# Clue densities matching NCM (arXiv:2610.14162) 9x9 Sudoku splits:
# Easy = 40/81 (~49.4%), Medium = 35/81 (~43.2%), Hard = 30/81 (~37.0%).
DIFFICULTY_CLUE_DENSITY: dict[str, float] = {
    "easy": 40 / 81,
    "medium": 35 / 81,
    "hard": 30 / 81,
}

# (outer_grid_idx, outer_box_row, outer_box_col, center_box_row, center_box_col)
# Resolved dynamically from box_rows_count = n // box_rows and box_cols_count = n // box_cols.
GRID_NAMES = ("TL", "TR", "C", "BL", "BR")
GRID_METHODS = ("backtrack", "pattern")


def _backtrack_once(
    n: int, br: int, bc: int, rng: random.Random, max_nodes: int
) -> list[int] | None:
    """One randomized MRV backtracking search; None if it exceeds `max_nodes`."""
    cells = n * n
    row_of = [i // n for i in range(cells)]
    col_of = [i % n for i in range(cells)]
    box_of = [(i // n // br) * (n // bc) + (i % n) // bc for i in range(cells)]
    full = (1 << n) - 1
    rows, cols, boxes = [0] * n, [0] * n, [0] * n
    grid = [-1] * cells
    blanks = list(range(cells))  # unfilled cells are blanks[:k]
    nodes = 0

    def rec(k: int) -> bool | None:
        nonlocal nodes
        if k == 0:
            return True
        nodes += 1
        if nodes > max_nodes:
            return None
        best_j, best_free, best_cnt = -1, 0, n + 1
        for j in range(k):
            i = blanks[j]
            free = full & ~(rows[row_of[i]] | cols[col_of[i]] | boxes[box_of[i]])
            cnt = free.bit_count()
            if cnt < best_cnt:
                best_j, best_free, best_cnt = j, free, cnt
                if cnt <= 1:
                    break
        if best_cnt == 0:
            return False
        i = blanks[best_j]
        blanks[best_j], blanks[k - 1] = blanks[k - 1], blanks[best_j]
        values = [v for v in range(n) if best_free >> v & 1]
        rng.shuffle(values)
        r, c, b = row_of[i], col_of[i], box_of[i]
        for v in values:
            bit = 1 << v
            grid[i] = v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            res = rec(k - 1)
            if res:
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            if res is None:
                return None
        grid[i] = -1
        blanks[best_j], blanks[k - 1] = blanks[k - 1], blanks[best_j]
        return False

    sys.setrecursionlimit(max(sys.getrecursionlimit(), cells + 100))
    return grid if rec(cells) else None


def backtrack_grid(
    n: int, br: int, bc: int, rng: random.Random, max_nodes: int = 20000
) -> np.ndarray:
    """Random valid n x n Sudoku grid (boxes br x bc) by randomized MRV backtracking.

    Restarts from scratch when a search exceeds `max_nodes` (heavy-tail guard; at n=16 about
    1 restart per 60 grids)."""
    while True:
        grid = _backtrack_once(n, br, bc, rng, max_nodes)
        if grid is not None:
            return np.asarray(grid, dtype=np.int64).reshape(n, n)


def default_box_dims(n: int) -> tuple[int, int]:
    """Return (box_rows, box_cols) for supported Samurai Sudoku grid sizes."""
    if n == 16:
        return (4, 4)
    if n == 9:
        return (3, 3)
    raise ValueError(f"Unsupported Samurai Sudoku size n={n}; expected 16 (or 9).")


@dataclass(frozen=True)
class SamuraiSudokuInstance:
    """Samurai Sudoku puzzle instance stored as 5 flattened N x N grids."""

    n: int
    box_rows: int
    box_cols: int
    clues: tuple[int, ...]  # length 5 * n * n; -1 = blank, else 0..n-1
    difficulty: str = "medium"

    @property
    def num_clues(self) -> int:
        return sum(1 for v in self.clues if v >= 0)

    def grid_slice(self, grid_idx: int) -> tuple[int, ...]:
        stride = self.n * self.n
        start = grid_idx * stride
        return self.clues[start : start + stride]


class SamuraiSudoku(Task[SamuraiSudokuInstance]):
    """Parameterized Samurai Sudoku task (N=16 with 4x4 boxes; N=9 with 3x3 boxes)."""

    def __init__(
        self,
        n: int = 16,
        box_rows: int | None = None,
        box_cols: int | None = None,
        grid_method: str | None = None,
    ):
        if box_rows is None or box_cols is None:
            br, bc = default_box_dims(n)
        else:
            br, bc = int(box_rows), int(box_cols)
        if br * bc != n:
            raise ValueError(f"box_rows ({br}) * box_cols ({bc}) must equal n ({n})")
        if n < 2 * br or n < 2 * bc:
            raise ValueError(
                f"X-layout requires n >= 2*box_rows and n >= 2*box_cols; got n={n}, box=({br},{bc})"
            )
        self.n = n
        self.box_rows = br
        self.box_cols = bc
        self.box_rows_count = n // br
        self.box_cols_count = n // bc
        self.name = f"samurai_sudoku_{n}"
        self.grid_method = grid_method or "backtrack"
        if self.grid_method not in GRID_METHODS:
            raise ValueError(f"grid_method must be one of {GRID_METHODS}, got {self.grid_method!r}")

        # Precompute overlap cell index pairs: (outer_flat_idx, center_flat_idx)
        self._overlap_pairs = self._build_overlap_pairs()
        self._unique_groups = self._build_unique_cell_groups()
        self._cell_to_unique: dict[int, int] = {
            idx: u for u, grp in enumerate(self._unique_groups) for idx in grp
        }
        self._sat_solver = None
        self._sat_next_act = 0

    def _build_overlap_pairs(self) -> list[tuple[int, int]]:
        n, br, bc = self.n, self.box_rows, self.box_cols
        brc, bcc = self.box_rows_count, self.box_cols_count
        stride = n * n
        specs = [
            (0, brc - 1, bcc - 1, 0, 0),  # TL bottom-right <-> C top-left
            (1, brc - 1, 0, 0, bcc - 1),  # TR bottom-left  <-> C top-right
            (3, 0, bcc - 1, brc - 1, 0),  # BL top-right    <-> C bottom-left
            (4, 0, 0, brc - 1, bcc - 1),  # BR top-left     <-> C bottom-right
        ]
        pairs: list[tuple[int, int]] = []
        for g_out, obr, obc, cbr, cbc in specs:
            for ir in range(br):
                for ic in range(bc):
                    orow = obr * br + ir
                    ocol = obc * bc + ic
                    crow = cbr * br + ir
                    ccol = cbc * bc + ic
                    idx_out = g_out * stride + orow * n + ocol
                    idx_cen = 2 * stride + crow * n + ccol
                    pairs.append((idx_out, idx_cen))
        return pairs

    def _build_unique_cell_groups(self) -> list[tuple[int, ...]]:
        """Group flat indices in 0..5*n*n-1 by unique physical board cell (1 or 2 indices)."""
        total = 5 * self.n * self.n
        partner: dict[int, int] = {}
        for a, b in self._overlap_pairs:
            partner[a] = b
            partner[b] = a
        groups: list[tuple[int, ...]] = []
        seen: set[int] = set()
        for idx in range(total):
            if idx in seen:
                continue
            if idx in partner:
                other = partner[idx]
                seen.add(idx)
                seen.add(other)
                groups.append((idx, other))
            else:
                seen.add(idx)
                groups.append((idx,))
        return groups

    @property
    def num_unique_cells(self) -> int:
        return len(self._unique_groups)

    def num_variables(self, instance: SamuraiSudokuInstance) -> int:
        return 5 * self.n * self.n

    def domain_size(self, instance: SamuraiSudokuInstance) -> int:
        return self.n

    def num_constraints(self, instance: SamuraiSudokuInstance) -> int:
        # Per unit: n*(n-1)//2 pairwise inequality constraints; 3*n units per grid x 5 grids
        pairs_per_unit = self.n * (self.n - 1) // 2
        unit_constraints = 5 * 3 * self.n * pairs_per_unit
        overlap_constraints = len(self._overlap_pairs)
        clue_constraints = instance.num_clues
        return unit_constraints + overlap_constraints + clue_constraints

    def count_violations(self, instance: SamuraiSudokuInstance, assignment: Assignment) -> int:
        self._check_length(instance, assignment)
        n, br, bc = self.n, self.box_rows, self.box_cols
        arr = np.asarray(assignment, dtype=np.int64)

        # Out-of-domain values
        bad = int(np.sum((arr < 0) | (arr >= n)))

        # Row, column, and sub-box duplicate-pair violations across all 5 grids
        grids = arr.reshape(5, n, n)
        for g in range(5):
            grid = grids[g]
            # Rows
            for r in range(n):
                row = grid[r]
                valid = row[(row >= 0) & (row < n)]
                if valid.size > 0:
                    counts = np.bincount(valid, minlength=n)
                    bad += int(np.sum(counts * (counts - 1) // 2))
            # Columns
            for c in range(n):
                col = grid[:, c]
                valid = col[(col >= 0) & (col < n)]
                if valid.size > 0:
                    counts = np.bincount(valid, minlength=n)
                    bad += int(np.sum(counts * (counts - 1) // 2))
            # Sub-boxes
            for box_r in range(self.box_rows_count):
                for box_c in range(self.box_cols_count):
                    box = grid[
                        box_r * br : (box_r + 1) * br,
                        box_c * bc : (box_c + 1) * bc,
                    ].ravel()
                    valid = box[(box >= 0) & (box < n)]
                    if valid.size > 0:
                        counts = np.bincount(valid, minlength=n)
                        bad += int(np.sum(counts * (counts - 1) // 2))

        # 4 overlapping corner sub-box agreement constraints
        for idx_out, idx_cen in self._overlap_pairs:
            if arr[idx_out] != arr[idx_cen]:
                bad += 1

        # Given clues
        clues_arr = np.asarray(instance.clues, dtype=np.int64)
        clue_mask = clues_arr >= 0
        bad += int(np.sum(arr[clue_mask] != clues_arr[clue_mask]))
        return bad

    # --- generation ---------------------------------------------------------------------

    def _random_single_grid(self, rng: random.Random) -> np.ndarray:
        """Generate a random valid N x N Sudoku grid with `self.grid_method` (see module doc)."""
        if self.grid_method == "backtrack":
            return backtrack_grid(self.n, self.box_rows, self.box_cols, rng)
        return self._pattern_single_grid(rng)

    def _pattern_single_grid(self, rng: random.Random) -> np.ndarray:
        """One shifted base grid under random row/column/band/stack/symbol permutations."""
        n, br, bc = self.n, self.box_rows, self.box_cols
        brc, bcc = self.box_rows_count, self.box_cols_count

        # Canonical valid N x N grid
        base = np.empty((n, n), dtype=np.int64)
        for r in range(n):
            for c in range(n):
                base[r, c] = ((r % br) * bc + (r // br) + c) % n

        # Random row order within each box-row, and random box-row order
        box_row_order = list(range(brc))
        rng.shuffle(box_row_order)
        row_perm: list[int] = []
        for bro in box_row_order:
            inner = [bro * br + i for i in range(br)]
            rng.shuffle(inner)
            row_perm.extend(inner)

        # Random col order within each box-col, and random box-col order
        box_col_order = list(range(bcc))
        rng.shuffle(box_col_order)
        col_perm: list[int] = []
        for bco in box_col_order:
            inner = [bco * bc + i for i in range(bc)]
            rng.shuffle(inner)
            col_perm.extend(inner)

        grid = base[np.ix_(row_perm, col_perm)]

        # Random symbol permutation
        sym_perm = np.array(rng.sample(range(n), n), dtype=np.int64)
        return sym_perm[grid]

    def generate_solution(self, rng: random.Random) -> list[int]:
        """Generate a valid 5 * N * N Samurai Sudoku solution."""
        n, br, bc = self.n, self.box_rows, self.box_cols
        brc, bcc = self.box_rows_count, self.box_cols_count

        center = self._random_single_grid(rng)
        grids: list[np.ndarray | None] = [None, None, center, None, None]

        # Align each outer grid's shared corner sub-box with center's corner sub-box via bijection
        specs = [
            (0, brc - 1, bcc - 1, 0, 0),
            (1, brc - 1, 0, 0, bcc - 1),
            (3, 0, bcc - 1, brc - 1, 0),
            (4, 0, 0, brc - 1, bcc - 1),
        ]
        for g_out, obr, obc, cbr, cbc in specs:
            outer = self._random_single_grid(rng)
            out_box = outer[obr * br : (obr + 1) * br, obc * bc : (obc + 1) * bc].ravel()
            cen_box = center[cbr * br : (cbr + 1) * br, cbc * bc : (cbc + 1) * bc].ravel()
            relabel = np.empty(n, dtype=np.int64)
            relabel[out_box] = cen_box
            grids[g_out] = relabel[outer]

        return np.concatenate([g.ravel() for g in grids if g is not None]).tolist()

    def generate_pair(
        self,
        rng: random.Random,
        difficulty: str = "medium",
        clue_density: float | None = None,
    ) -> tuple[SamuraiSudokuInstance, list[int]]:
        """Generate a (puzzle_instance, verified_solution) pair."""
        if clue_density is None:
            if difficulty not in DIFFICULTY_CLUE_DENSITY:
                raise ValueError(
                    f"Unknown difficulty {difficulty!r}; choose from {list(DIFFICULTY_CLUE_DENSITY)}"
                )
            density = DIFFICULTY_CLUE_DENSITY[difficulty]
        else:
            density = float(clue_density)

        solution = self.generate_solution(rng)
        clues = [-1] * (5 * self.n * self.n)
        num_keep = max(1, min(self.num_unique_cells, round(density * self.num_unique_cells)))
        chosen_groups = rng.sample(range(self.num_unique_cells), num_keep)
        for g_idx in chosen_groups:
            for flat_idx in self._unique_groups[g_idx]:
                clues[flat_idx] = solution[flat_idx]

        instance = SamuraiSudokuInstance(
            n=self.n,
            box_rows=self.box_rows,
            box_cols=self.box_cols,
            clues=tuple(clues),
            difficulty=difficulty,
        )
        return instance, solution

    def generate(
        self,
        rng: random.Random,
        difficulty: str = "medium",
        clue_density: float | None = None,
    ) -> SamuraiSudokuInstance:
        instance, _ = self.generate_pair(rng, difficulty=difficulty, clue_density=clue_density)
        return instance

    # --- SAT-backed unique-solution verification & generation ---------------------------

    def _get_sat_solver(self):
        """Lazily build and cache an incremental CaDiCaL SAT solver for this Samurai geometry."""
        if self._sat_solver is not None:
            return self._sat_solver
        from pysat.solvers import Solver

        n, br, bc = self.n, self.box_rows, self.box_cols
        brc, bcc = self.box_rows_count, self.box_cols_count
        U = len(self._unique_groups)

        def var(u: int, d: int) -> int:
            return u * n + d + 1

        clauses: list[list[int]] = []
        for u in range(U):
            clauses.append([var(u, d) for d in range(n)])
            for d1 in range(n):
                v1 = var(u, d1)
                for d2 in range(d1 + 1, n):
                    clauses.append([-v1, -var(u, d2)])

        stride = n * n
        for g in range(5):
            off = g * stride
            units: list[list[int]] = []
            for r in range(n):
                units.append([self._cell_to_unique[off + r * n + c] for c in range(n)])
            for c in range(n):
                units.append([self._cell_to_unique[off + r * n + c] for r in range(n)])
            for box_r in range(brc):
                for box_c in range(bcc):
                    units.append(
                        [
                            self._cell_to_unique[off + (box_r * br + ir) * n + (box_c * bc + ic)]
                            for ir in range(br)
                            for ic in range(bc)
                        ]
                    )
            for unit in units:
                for d in range(n):
                    for i in range(n):
                        ui = var(unit[i], d)
                        for j in range(i + 1, n):
                            clauses.append([-ui, -var(unit[j], d)])

        self._sat_solver = Solver(name="cadical195", bootstrap_with=clauses)
        self._sat_next_act = U * n + 1
        return self._sat_solver

    def has_unique_solution(
        self,
        instance: SamuraiSudokuInstance,
        solution: Sequence[int] | None = None,
    ) -> bool:
        """Return True iff `instance` has a unique valid completion across all 5 grids."""
        solver = self._get_sat_solver()
        n = self.n
        U = len(self._unique_groups)
        clue_lits = [
            u * n + instance.clues[grp[0]] + 1
            for u, grp in enumerate(self._unique_groups)
            if instance.clues[grp[0]] >= 0
        ]

        if solution is None:
            if not solver.solve(assumptions=clue_lits):
                return False
            model = solver.get_model()
            sol_u = [next(d for d in range(n) if model[u * n + d] > 0) for u in range(U)]
        else:
            sol_u = [int(solution[grp[0]]) for grp in self._unique_groups]

        act = self._sat_next_act
        self._sat_next_act += 1
        solver.add_clause([-act] + [-(u * n + sol_u[u] + 1) for u in range(U)])
        has_alt = solver.solve(assumptions=[act, *clue_lits])
        solver.add_clause([-act])
        return not has_alt

    def generate_unique_pair(
        self,
        rng: random.Random,
        difficulty: str = "medium",
        clue_density: float | None = None,
    ) -> tuple[SamuraiSudokuInstance, list[int]]:
        """Generate a (puzzle, solution) pair proven to have a unique solution via SAT."""
        if clue_density is None:
            if difficulty not in DIFFICULTY_CLUE_DENSITY:
                raise ValueError(
                    f"Unknown difficulty {difficulty!r}; choose from {list(DIFFICULTY_CLUE_DENSITY)}"
                )
            density = DIFFICULTY_CLUE_DENSITY[difficulty]
        else:
            density = float(clue_density)

        solver = self._get_sat_solver()
        n = self.n
        U = len(self._unique_groups)
        target_k = max(1, min(U, round(density * U)))

        sol = self.generate_solution(rng)
        u_sol = [sol[grp[0]] for grp in self._unique_groups]

        act = self._sat_next_act
        self._sat_next_act += 1
        solver.add_clause([-act] + [-(u * n + u_sol[u] + 1) for u in range(U)])

        kept = set(rng.sample(range(U), target_k))
        # Phase 1: break alternative solutions by adding counterexample cells.
        while True:
            assump = [act] + [u * n + u_sol[u] + 1 for u in kept]
            if not solver.solve(assumptions=assump):
                break
            model = solver.get_model()
            diffs = [u for u in range(U) if u not in kept and model[u * n + u_sol[u]] < 0]
            kept.add(rng.choice(diffs))

        # Phase 2: batch-digging removal back down to target_k while preserving uniqueness.
        candidates = list(kept)
        rng.shuffle(candidates)
        for batch_sz in (32, 16, 8, 4, 1):
            if len(kept) <= target_k:
                break
            next_cands: list[int] = []
            idx = 0
            while idx < len(candidates) and len(kept) > target_k:
                take = min(batch_sz, len(kept) - target_k, len(candidates) - idx)
                batch = candidates[idx : idx + take]
                idx += take
                kept.difference_update(batch)
                assump = [act] + [x * n + u_sol[x] + 1 for x in kept]
                if solver.solve(assumptions=assump):
                    kept.update(batch)
                    if take > 1:
                        next_cands.extend(batch)
            if idx < len(candidates):
                next_cands.extend(candidates[idx:])
            candidates = next_cands

        solver.add_clause([-act])

        clues = [-1] * (5 * n * n)
        for u in kept:
            val = u_sol[u]
            for flat_idx in self._unique_groups[u]:
                clues[flat_idx] = val

        instance = SamuraiSudokuInstance(
            n=n,
            box_rows=self.box_rows,
            box_cols=self.box_cols,
            clues=tuple(clues),
            difficulty=difficulty,
        )
        return instance, sol


def _generate_chunk(
    args: tuple[int, int, int, tuple[str, ...], bool, bool],
) -> list[tuple[SamuraiSudokuInstance, list[int], bytes]]:
    n, count, seed, difficulties, verify, unique_solution = args
    task = SamuraiSudoku(n=n)
    rng = random.Random(seed)
    out: list[tuple[SamuraiSudokuInstance, list[int], bytes]] = []
    gen_fn = task.generate_unique_pair if unique_solution else task.generate_pair
    for idx in range(count):
        diff = difficulties[idx % len(difficulties)]
        inst, sol = gen_fn(rng, difficulty=diff)
        if verify and not task.is_valid(inst, sol):
            raise RuntimeError("Generated Samurai Sudoku solution failed verification!")
        digest = hashlib.blake2b(bytes(v + 1 for v in inst.clues), digest_size=16).digest()
        out.append((inst, sol, digest))
    return out


def generate_splits(
    n: int,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 0,
    difficulties: Sequence[str] = ("easy", "medium", "hard"),
    verify: bool = True,
    workers: int | None = None,
    unique_solution: bool = False,
) -> dict[str, list[tuple[SamuraiSudokuInstance, list[int]]]]:
    """Generate deduplicated train/val/test splits across Easy, Medium, and Hard densities."""
    diff_tuple = tuple(difficulties)
    n_workers = max(1, workers if workers is not None else (os.cpu_count() or 1))
    seen_hashes: set[bytes] = set()
    splits: dict[str, list[tuple[SamuraiSudokuInstance, list[int]]]] = {}
    task = SamuraiSudoku(n=n)
    rng = random.Random(seed)
    gen_fn = task.generate_unique_pair if unique_solution else task.generate_pair

    def _fill_parallel(count: int, base_seed: int) -> list[tuple[SamuraiSudokuInstance, list[int]]]:
        if count <= 0:
            return []
        if n_workers == 1 or count < n_workers * 4:
            items: list[tuple[SamuraiSudokuInstance, list[int]]] = []
            idx = 0
            local_rng = random.Random(base_seed)
            while len(items) < count:
                diff = diff_tuple[idx % len(diff_tuple)]
                inst, sol = gen_fn(local_rng, difficulty=diff)
                digest = hashlib.blake2b(bytes(v + 1 for v in inst.clues), digest_size=16).digest()
                if digest not in seen_hashes:
                    if verify and not task.is_valid(inst, sol):
                        raise RuntimeError("Generated Samurai Sudoku solution failed verification!")
                    seen_hashes.add(digest)
                    items.append((inst, sol))
                idx += 1
            return items

        items = []
        round_idx = 0
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
            while len(items) < count:
                remaining = count - len(items)
                # Oversample slightly only if collisions occurred; chunk evenly across workers.
                per_worker = max(1, (remaining + n_workers - 1) // n_workers)
                tasks = [
                    (
                        n,
                        min(per_worker, remaining),
                        base_seed + round_idx * 10007 + w,
                        diff_tuple,
                        verify,
                        unique_solution,
                    )
                    for w in range(n_workers)
                ]
                for chunk in pool.map(_generate_chunk, tasks):
                    for inst, sol, digest in chunk:
                        if digest not in seen_hashes:
                            seen_hashes.add(digest)
                            items.append((inst, sol))
                            if len(items) == count:
                                break
                    if len(items) == count:
                        break
                round_idx += 1
        return items

    for split_offset, (split_name, count) in enumerate(
        (("train", train_size), ("val", val_size), ("test", test_size))
    ):
        # Advance rng deterministically per split
        split_seed = rng.randrange(0, 2**31) + split_offset * 1_000_003
        splits[split_name] = _fill_parallel(count, split_seed)

    return splits
