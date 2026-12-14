import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from approaches.ncm.sudoku.tokenizer import SudokuTokenizer
from shared.tasks.sudoku import DIFFICULTY_NUM_CLUES, Sudoku, SudokuInstance, random_symmetry

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTY_NUM_CLUES))
def test_generate_pair_is_valid_with_tier_clue_count(difficulty):
    task, rng = Sudoku(), random.Random(0)
    for _ in range(50):
        inst, sol = task.generate_pair(rng, difficulty=difficulty)
        assert inst.num_clues == DIFFICULTY_NUM_CLUES[difficulty]
        assert task.is_valid(inst, sol)
        assert task.count_solutions(inst) == 1


def test_generate_pair_without_uniqueness_keeps_random_cells():
    task, rng = Sudoku(), random.Random(6)
    pairs = [task.generate_pair(rng, num_clues=25, unique=False) for _ in range(30)]
    assert all(inst.num_clues == 25 and task.is_valid(inst, sol) for inst, sol in pairs)
    assert any(task.count_solutions(inst) == 2 for inst, _ in pairs)


def test_generated_grids_are_diverse():
    rng = random.Random(1)
    grids = [Sudoku().generate_pair(rng)[1] for _ in range(200)]
    assert len({tuple(g) for g in grids}) == 200

    # Distinct 3-cell row segments (or column segments, whichever is fewer) is invariant under
    # the Sudoku symmetry group. A shifted-pattern base grid and all its symmetric copies have
    # exactly 3; backtracked grids have 12-27.
    def segment_sets(g):
        rows = {frozenset(g[r * 9 + 3 * b : r * 9 + 3 * b + 3]) for r in range(9) for b in range(3)}
        cols = {
            frozenset(g[(3 * b + i) * 9 + c] for i in range(3)) for c in range(9) for b in range(3)
        }
        return min(len(rows), len(cols))

    assert min(segment_sets(g) for g in grids) > 3


def test_solve_and_count_solutions():
    task = Sudoku()
    inst, sol = task.generate_pair(random.Random(2), num_clues=81)
    assert task.solve(inst) == sol
    assert task.count_solutions(inst) == 1
    assert task.count_solutions(SudokuInstance(clues=(-1,) * 81), limit=2) == 2
    clash = list(inst.clues)
    clash[1] = clash[0]  # two equal digits in row 0
    assert task.solve(SudokuInstance(clues=tuple(clash))) is None
    hard, _ = task.generate_pair(random.Random(3), difficulty="hard")
    assert task.is_valid(hard, task.solve(hard))


def test_random_symmetry_keeps_validity_and_pairing():
    task = Sudoku()
    inst, sol = task.generate_pair(random.Random(4), difficulty="medium")
    for seed in range(20):
        new_clues = random_symmetry(inst.clues, random.Random(seed))
        new_sol = random_symmetry(sol, random.Random(seed))
        new_inst = SudokuInstance(clues=tuple(new_clues))
        assert new_inst.num_clues == inst.num_clues
        assert task.is_valid(new_inst, new_sol)


def test_encode_puzzle_matches_upstream_format():
    tok = SudokuTokenizer()
    inst, sol = Sudoku().generate_pair(random.Random(5), difficulty="hard")
    ids = tok.encode_puzzle(inst.clues)
    assert len(ids) == 91 and ids[0] == ids[-1] == tok.bos_token_id
    board = ids[1:-1]
    assert board[9::10] == [tok.row_separator_id] * 8
    assert sum(1 <= t <= 9 for t in board) == 30
    assert tok.decode_assignment(board) == list(inst.clues)
    target = tok.encode_assignment(sol)
    assert all(a == b for a, b in zip(board, target) if a != tok.blank_token_id)


def test_generate_script_writes_disjoint_splits(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT / "scripts/generate_sudoku.py"),
        "--out-dir",
        str(tmp_path),
        "--train-size",
        "700",
        "--val-size",
        "300",
        "--workers",
        "2",
    ]
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    tr = torch.load(tmp_path / "sudoku_9_train.pt", weights_only=True)
    va = torch.load(tmp_path / "sudoku_9_val.pt", weights_only=True)
    assert tr["prefix_ids"].shape == (700, 91) and tr["target_ids"].shape == (700, 89)
    assert va["prefix_ids"].dtype == torch.uint8 and va["num_clues"].shape == (300,)
    assert int(tr["num_clues"].min()) >= 30 and int(tr["num_clues"].max()) <= 40
    sols = {bytes(r.tolist()) for r in torch.cat([tr["target_ids"], va["target_ids"]])}
    assert len(sols) == 1000
    tok, task = SudokuTokenizer(), Sudoku()
    for p, t in zip(tr["prefix_ids"][:50].tolist(), tr["target_ids"][:50].tolist()):
        inst = SudokuInstance(clues=tuple(tok.decode_assignment(p[1:-1])))
        assert task.is_valid(inst, tok.decode_assignment(t))
        assert task.count_solutions(inst) == 1
