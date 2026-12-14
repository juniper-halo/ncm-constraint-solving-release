"""Sudoku as a CSP: 81 cells, values 0-8 (digit - 1).

Constraints: every pair of cells sharing a row/column/box must differ (27 units x 36
pairs = 972), plus each given clue must be kept (one constraint per clue).

Generation: solved grids come from randomized backtracking, so they span the space of
Sudoku grids rather than the symmetry class of one base grid. Puzzles have a unique solution
by default (cells dug in random order while the solution stays unique), matching upstream
NCM's released test boards (all 2,000 hard boards are unique). Clue counts follow the NCM
paper's tiers (arXiv:2610.14162, Sec. 4.4): 40 / 35 / 30.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from .base import Assignment, Task

UNITS: list[list[int]] = (
    [[r * 9 + c for c in range(9)] for r in range(9)]
    + [[r * 9 + c for r in range(9)] for c in range(9)]
    + [
        [(br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3)]
        for br in range(3)
        for bc in range(3)
    ]
)
UNIT_PAIRS: list[tuple[int, int]] = [p for unit in UNITS for p in combinations(unit, 2)]

DIFFICULTY_NUM_CLUES: dict[str, int] = {"easy": 40, "medium": 35, "hard": 30}

_ROW = [i // 9 for i in range(81)]
_COL = [i % 9 for i in range(81)]
_BOX = [(i // 27) * 3 + (i % 9) // 3 for i in range(81)]
_FULL = (1 << 9) - 1


def _search(cells: list[int], rng: random.Random | None, limit: int) -> list[list[int]]:
    """Backtracking with minimum-remaining-values; returns up to `limit` completions.

    `cells` holds 0-8 or -1 (blank). With `rng`, candidate values are tried in random
    order (so the first solution is a random completion); without it, in ascending order.
    """
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    grid = list(cells)
    for i, v in enumerate(grid):
        if v >= 0:
            bit = 1 << v
            if rows[_ROW[i]] & bit or cols[_COL[i]] & bit or boxes[_BOX[i]] & bit:
                return []
            rows[_ROW[i]] |= bit
            cols[_COL[i]] |= bit
            boxes[_BOX[i]] |= bit
    blanks = [i for i, v in enumerate(grid) if v < 0]
    out: list[list[int]] = []

    def rec(n_left: int) -> bool:
        if n_left == 0:
            out.append(list(grid))
            return len(out) >= limit
        best, best_free, best_count = -1, 0, 10
        for i in blanks:
            if grid[i] >= 0:
                continue
            free = _FULL & ~(rows[_ROW[i]] | cols[_COL[i]] | boxes[_BOX[i]])
            count = free.bit_count()
            if count < best_count:
                best, best_free, best_count = i, free, count
                if count <= 1:
                    break
        if best_count == 0:
            return False
        values = [v for v in range(9) if best_free >> v & 1]
        if rng is not None:
            rng.shuffle(values)
        r, c, b = _ROW[best], _COL[best], _BOX[best]
        for v in values:
            bit = 1 << v
            grid[best] = v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            if rec(n_left - 1):
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
        grid[best] = -1
        return False

    rec(len(blanks))
    return out


def random_solution(rng: random.Random) -> list[int]:
    """A random solved grid (81 values in 0-8) from randomized backtracking (diverse, not exactly uniform over grids)."""
    return _search([-1] * 81, rng, limit=1)[0]


def random_symmetry(grid: Sequence[int], rng: random.Random) -> list[int]:
    """Apply a random validity-preserving transform: digit relabel, row/column moves
    within bands/stacks, band/stack moves, and transpose. Clue (-1) cells stay blank,
    so applying it to a puzzle and its solution with the same RNG state keeps them paired."""
    bands = rng.sample(range(3), 3)
    stacks = rng.sample(range(3), 3)
    row_perm = [b * 3 + r for b in bands for r in rng.sample(range(3), 3)]
    col_perm = [s * 3 + c for s in stacks for c in rng.sample(range(3), 3)]
    digits = rng.sample(range(9), 9)
    transpose = rng.random() < 0.5
    out = []
    for r in range(9):
        for c in range(9):
            src_r, src_c = (col_perm[c], row_perm[r]) if transpose else (row_perm[r], col_perm[c])
            v = grid[src_r * 9 + src_c]
            out.append(digits[v] if v >= 0 else -1)
    return out


@dataclass(frozen=True)
class SudokuInstance:
    clues: tuple[int, ...]  # length 81, -1 = blank, else 0-8

    @property
    def num_clues(self) -> int:
        return sum(v >= 0 for v in self.clues)


class Sudoku(Task[SudokuInstance]):
    name = "sudoku"

    def num_variables(self, instance: SudokuInstance) -> int:
        return 81

    def domain_size(self, instance: SudokuInstance) -> int:
        return 9

    def num_constraints(self, instance: SudokuInstance) -> int:
        return len(UNIT_PAIRS) + instance.num_clues

    def count_violations(self, instance: SudokuInstance, assignment: Assignment) -> int:
        self._check_length(instance, assignment)
        bad = sum(not 0 <= v < 9 for v in assignment)
        bad += sum(assignment[i] == assignment[j] for i, j in UNIT_PAIRS)
        bad += sum(c >= 0 and a != c for c, a in zip(instance.clues, assignment))
        return bad

    # --- generation / labeling -----------------------------------------------------------

    def generate_pair(
        self,
        rng: random.Random,
        difficulty: str = "hard",
        num_clues: int | None = None,
        unique: bool = True,
        max_attempts: int = 100,
    ) -> tuple[SudokuInstance, list[int]]:
        """A random solved grid and a puzzle with `num_clues` clues (default: the tier's count).

        unique=True: dig cells in random order, keeping a removal only if the puzzle still has
        exactly one solution; if digging stalls above `num_clues`, retry with a new grid (up to
        `max_attempts`). unique=False: keep `num_clues` random cells (possibly several solutions).
        """
        if num_clues is None:
            if difficulty not in DIFFICULTY_NUM_CLUES:
                raise ValueError(
                    f"Unknown difficulty {difficulty!r}; choose from {list(DIFFICULTY_NUM_CLUES)}"
                )
            num_clues = DIFFICULTY_NUM_CLUES[difficulty]
        if not 0 <= num_clues <= 81:
            raise ValueError(f"num_clues must be in 0..81, got {num_clues}")
        if not unique:
            solution = random_solution(rng)
            keep = set(rng.sample(range(81), num_clues))
            clues = tuple(v if i in keep else -1 for i, v in enumerate(solution))
            return SudokuInstance(clues=clues), solution
        for _ in range(max_attempts):
            solution = random_solution(rng)
            cells = list(solution)
            order = list(range(81))
            rng.shuffle(order)
            remaining = 81
            for i in order:
                if remaining == num_clues:
                    break
                cells[i] = -1
                if len(_search(cells, None, limit=2)) == 1:
                    remaining -= 1
                else:
                    cells[i] = solution[i]
            if remaining == num_clues:
                return SudokuInstance(clues=tuple(cells)), solution
        raise RuntimeError(f"No unique {num_clues}-clue puzzle after {max_attempts} grids")

    def generate(
        self,
        rng: random.Random,
        difficulty: str = "hard",
        num_clues: int | None = None,
        unique: bool = True,
    ) -> SudokuInstance:
        return self.generate_pair(rng, difficulty=difficulty, num_clues=num_clues, unique=unique)[0]

    def solve(self, instance: SudokuInstance) -> list[int] | None:
        found = _search(list(instance.clues), None, limit=1)
        return found[0] if found else None

    def count_solutions(self, instance: SudokuInstance, limit: int = 2) -> int:
        """Number of completions, counted up to `limit` (limit=2 tests uniqueness)."""
        return len(_search(list(instance.clues), None, limit=limit))
