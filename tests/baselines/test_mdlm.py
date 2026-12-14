"""The MDLM module must stay equivalent to the notebook cells it was extracted from.

The uploaded checkpoints were trained by the notebooks, and `scripts/evaluate_samurai_baselines.py`
still rebuilds the model by exec'ing their cells, so a silent divergence here would change the
reported baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from approaches.mdlm import mdlm

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks"


def run_cells(name: str, indices: list[int], extra: dict | None = None) -> dict:
    """Execute notebook cells in a bare namespace, as the baseline evaluator does."""
    path = NOTEBOOKS / name
    if not path.exists():
        pytest.skip(f"{name} not available")
    cells = json.loads(path.read_text())["cells"]
    namespace = {"torch": torch, "nn": nn, "device": "cpu", "HEADS": 8}
    namespace.update(extra or {})
    for i in indices:
        source = "".join(cells[i]["source"])
        exec(compile(source, f"{name}:cell{i}", "exec"), namespace)
    return namespace


def test_samurai_geometry_matches_notebook():
    ns = run_cells("MDLM_Samurai.ipynb", [5, 11])
    assert ns["POSITIONS"] == mdlm.POSITIONS
    assert ns["PARTNER"].tolist() == mdlm.PARTNER
    assert ns["UNITS"] == mdlm.UNITS
    for key in ["ROW", "COL", "BOX", "GRID"]:
        assert ns[key].tolist() == getattr(mdlm, key), key


def test_samurai_model_matches_notebook():
    ns = run_cells("MDLM_Samurai.ipynb", [5, 11])
    notebook_model = ns["SamuraiModel"](64, 2)
    model = mdlm.SamuraiModel(64, 2)
    # Index buffers are non-persistent, so notebook checkpoints load with strict=True.
    assert sorted(model.state_dict()) == sorted(notebook_model.state_dict())
    model.load_state_dict(notebook_model.state_dict())

    boards = torch.randint(0, 17, (2, 1280))
    notebook_model.eval()
    model.eval()
    with torch.no_grad():
        assert torch.equal(notebook_model(boards), model(boards))


def test_sudoku_model_matches_notebook():
    ns = run_cells("MDLM_Sudoku.ipynb", [7, 9])
    assert ns["GROUPS"] == mdlm.GROUPS
    notebook_model = ns["SudokuModel"](64, 2)
    model = mdlm.SudokuModel(64, 2)
    assert sorted(model.state_dict()) == sorted(notebook_model.state_dict())
    model.load_state_dict(notebook_model.state_dict())

    boards = torch.randint(0, 10, (4, 81))
    notebook_model.eval()
    model.eval()
    with torch.no_grad():
        assert torch.equal(notebook_model(boards), model(boards))

    puzzles = torch.randint(0, 10, (4, 81))
    puzzles[torch.rand(4, 81) < 0.7] = 0
    torch.manual_seed(3)
    expected = ns["fill_in"](notebook_model, puzzles.clone(), "confident", 12)
    torch.manual_seed(3)
    assert torch.equal(mdlm.fill_in(model, puzzles.clone(), "confident", 12), expected)


def test_fill_in_fills_every_blank_and_keeps_clues():
    model = mdlm.SudokuModel(32, 1)
    puzzles = torch.randint(1, 10, (3, 81))
    blank = torch.rand(3, 81) < 0.6
    puzzles[blank] = 0
    out = mdlm.fill_in(model, puzzles, "confident", 12)
    assert (out > 0).all()
    assert torch.equal(out[~blank], puzzles[~blank])


def test_samurai_fill_in_keeps_overlaps_consistent():
    model = mdlm.SamuraiModel(32, 1)
    puzzles = torch.zeros(2, 1280, dtype=torch.long)
    out = mdlm.fill_in(model, puzzles, "confident", 12)
    assert (out > 0).all()
    assert torch.equal(out, out[:, model.partner])


def test_counts_agree_with_a_solved_board():
    board = [0] * 81
    for row in range(9):
        for col in range(9):
            board[row * 9 + col] = (row * 3 + row // 3 + col) % 9 + 1
    assert mdlm.count_violations(board) == 0
    board[0] = board[1]
    assert mdlm.count_violations(board) > 0
