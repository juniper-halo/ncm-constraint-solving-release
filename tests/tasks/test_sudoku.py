import random

import pytest

from shared.tasks import Sudoku, SudokuInstance

SOLVED = [
    int(c) - 1
    for c in (
        "534678912672195348198342567859761423426853791"
        "713924856961537284287419635345286179"
    )
]


def test_sudoku_valid_solution():
    inst = SudokuInstance(clues=tuple(v if i % 3 == 0 else -1 for i, v in enumerate(SOLVED)))
    assert Sudoku().is_valid(inst, SOLVED)
    assert Sudoku().num_constraints(inst) == 972 + 27


def test_sudoku_swap_breaks_rules_and_clue():
    inst = SudokuInstance(clues=(SOLVED[0],) + (-1,) * 80)
    bad = SOLVED.copy()
    bad[0], bad[1] = bad[1], bad[0]
    task = Sudoku()
    assert not task.is_valid(inst, bad)
    assert task.count_violations(inst, bad) > 0


def test_wrong_length_raises():
    inst = SudokuInstance(clues=(-1,) * 81)
    with pytest.raises(ValueError):
        Sudoku().count_violations(inst, [0, 1])


def test_random_assignment_in_domain():
    inst = SudokuInstance(clues=(-1,) * 81)
    a = Sudoku().random_assignment(inst, random.Random(0))
    assert len(a) == 81 and all(0 <= v < 9 for v in a)
