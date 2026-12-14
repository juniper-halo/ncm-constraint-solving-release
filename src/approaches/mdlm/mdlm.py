"""Strong baseline: masked discrete diffusion (MDLM-style).

Unmasking orders evaluated: random, and adaptive (most-confident-first; Kim et al., ICML 2025).

The code here is the implementation from `notebooks/MDLM_Sudoku.ipynb` (9x9) and
`notebooks/MDLM_Samurai.ipynb` (N=16 Samurai), moved out of the notebook cells unchanged. The
arithmetic is the same; what differs is only how it gets its context:

- board geometry is plain Python at module level and is turned into tensors per device, so nothing
  depends on a `device` global;
- the index tensors a model needs are non-persistent buffers, so they follow `.to(device)` and stay
  out of `state_dict()` -- checkpoints trained in the notebooks load with `strict=True`;
- `train_*` take their data, hyperparameters and checkpoint path as arguments instead of reading
  notebook globals, and return the model.

`SamuraiModel`'s parameter names match the uploaded checkpoints
(`digit_embed`, `row_embed`, `col_embed`, `box_embed`, `grid_embed`, `layers.N.*`, `norm`,
`output`), as do `SudokuModel`'s (`digit_embed`, `cell_embed`, `transformer.layers.N.*`, `norm`,
`output`).
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HEADS = 8
DIM = 256
LAYERS = 8
LEARNING_RATE = 3e-4

# --------------------------------------------------------------------------------------
# 9x9 Sudoku
# --------------------------------------------------------------------------------------

# Cell positions inside a serialized 9x9 board (row * 10 + col skips the row separator).
CELLS = [row * 10 + col for row in range(9) for col in range(9)]

# Every row, column and box, as cell indices into the 81-cell board.
GROUPS: list[list[int]] = []
for _i in range(9):
    _row, _col, _box = [], [], []
    for _j in range(9):
        _row.append(_i * 9 + _j)
        _col.append(_j * 9 + _i)
        _box.append((_i // 3 * 3 + _j // 3) * 9 + (_i % 3 * 3 + _j % 3))
    GROUPS += [_row, _col, _box]


class SudokuModel(nn.Module):
    """Transformer encoder over the 81 cells; predicts a digit for every cell at once."""

    def __init__(self, dim: int = DIM, layers: int = LAYERS, heads: int = HEADS):
        super().__init__()
        self.digit_embed = nn.Embedding(10, dim)
        self.cell_embed = nn.Embedding(81, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, 9)
        self.register_buffer("cells", torch.arange(81), persistent=False)

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        x = self.digit_embed(boards) + self.cell_embed(self.cells)
        x = self.transformer(x)
        return self.output(self.norm(x))


def shuffled_lines() -> list[int]:
    """A row (or column) permutation that keeps the box structure: bands, then lines inside them."""
    bands = [0, 1, 2]
    random.shuffle(bands)
    lines = []
    for band in bands:
        inside = [0, 1, 2]
        random.shuffle(inside)
        for i in inside:
            lines.append(band * 3 + i)
    return lines


def augment_sudoku(
    puzzles: torch.Tensor, solutions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relabel digits and permute rows, columns and the diagonal; validity is unchanged."""
    device = puzzles.device
    new_digit = torch.zeros(10, dtype=torch.long, device=device)
    new_digit[1:] = torch.randperm(9, device=device) + 1
    rows = shuffled_lines()
    cols = shuffled_lines()
    flip = random.random() < 0.5

    results = []
    for boards in [puzzles, solutions]:
        boards = new_digit[boards].view(-1, 9, 9)
        boards = boards[:, rows]
        boards = boards[:, :, cols]
        if flip:
            boards = boards.transpose(1, 2)
        results.append(boards.reshape(-1, 81))
    return results[0], results[1]


def count_violations(board: list[int]) -> int:
    """Pairs of equal digits inside a row, column or box."""
    violations = 0
    for group in GROUPS:
        for a in range(9):
            for b in range(a + 1, 9):
                if board[group[a]] == board[group[b]]:
                    violations += 1
    return violations


# --------------------------------------------------------------------------------------
# Samurai Sudoku (N=16)
# --------------------------------------------------------------------------------------

# Cell positions inside a serialized Samurai board: five 16x16 grids, 17-wide rows.
POSITIONS = [g * 272 + r * 17 + c for g in range(5) for r in range(16) for c in range(16)]

# The overlapping corner boxes: each cell of an outer grid's corner box is the same cell as one in
# the centre grid. Cells outside the overlaps are their own partner.
PARTNER: list[int] = list(range(1280))
for _g, _outer_row, _outer_col, _center_row, _center_col in [
    (0, 3, 3, 0, 0),
    (1, 3, 0, 0, 3),
    (3, 0, 3, 3, 0),
    (4, 0, 0, 3, 3),
]:
    for _i in range(4):
        for _j in range(4):
            _a = _g * 256 + (_outer_row * 4 + _i) * 16 + (_outer_col * 4 + _j)
            _b = 2 * 256 + (_center_row * 4 + _i) * 16 + (_center_col * 4 + _j)
            PARTNER[_a] = _b
            PARTNER[_b] = _a

# Every row, column and box of every grid, as cell indices into the 1280-cell board.
UNITS: list[list[int]] = []
for _g in range(5):
    for _i in range(16):
        _row, _col, _box = [], [], []
        for _j in range(16):
            _row.append(_g * 256 + _i * 16 + _j)
            _col.append(_g * 256 + _j * 16 + _i)
            _box.append(_g * 256 + (_i // 4 * 4 + _j // 4) * 16 + (_i % 4 * 4 + _j % 4))
        UNITS += [_row, _col, _box]

# One (a, b) per overlapping cell pair, each listed once.
PAIRS = [(a, b) for a, b in enumerate(PARTNER) if a < b]

# Per-cell row, column, box and grid index, for the model's position embeddings.
ROW = [r for _ in range(5) for r in range(16) for _ in range(16)]
COL = [c for _ in range(5) for _ in range(16) for c in range(16)]
BOX = [r // 4 * 4 + c // 4 for _ in range(5) for r in range(16) for c in range(16)]
GRID = [g for g in range(5) for _ in range(16) for _ in range(16)]


class SamuraiModel(nn.Module):
    """Per-grid transformer encoder; after every layer the overlapping cells are averaged, which is
    what carries information between the five grids."""

    def __init__(self, dim: int = DIM, layers: int = LAYERS, heads: int = HEADS):
        super().__init__()
        self.digit_embed = nn.Embedding(17, dim)
        self.row_embed = nn.Embedding(16, dim)
        self.col_embed = nn.Embedding(16, dim)
        self.box_embed = nn.Embedding(16, dim)
        self.grid_embed = nn.Embedding(5, dim)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(
                nn.TransformerEncoderLayer(
                    dim, heads, dim * 4, activation="gelu", batch_first=True, norm_first=True
                )
            )
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, 16)
        for name, values in [
            ("row", ROW),
            ("col", COL),
            ("box", BOX),
            ("grid", GRID),
            ("partner", PARTNER),
        ]:
            self.register_buffer(name, torch.tensor(values), persistent=False)

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        batch = len(boards)
        x = self.digit_embed(boards)
        x = (
            x
            + self.row_embed(self.row)
            + self.col_embed(self.col)
            + self.box_embed(self.box)
            + self.grid_embed(self.grid)
        )
        for layer in self.layers:
            x = x.reshape(batch * 5, 256, -1)
            x = layer(x)
            x = x.reshape(batch, 1280, -1)
            x = (x + x[:, self.partner]) / 2
        return self.output(self.norm(x))


def augment_samurai(
    puzzles: torch.Tensor, solutions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relabel digits and flip or transpose the whole five-grid figure, permuting the grids to
    match; validity and the overlaps are unchanged."""
    device = puzzles.device
    new_digit = torch.zeros(17, dtype=torch.long, device=device)
    new_digit[1:] = torch.randperm(16, device=device) + 1
    flip_left_right = random.random() < 0.5
    flip_up_down = random.random() < 0.5
    transpose = random.random() < 0.5

    results = []
    for boards in [puzzles, solutions]:
        boards = new_digit[boards].view(-1, 5, 16, 16)
        if flip_left_right:
            boards = boards[:, [1, 0, 2, 4, 3]].flip(3)
        if flip_up_down:
            boards = boards[:, [3, 4, 2, 0, 1]].flip(2)
        if transpose:
            boards = boards[:, [0, 3, 2, 1, 4]].transpose(2, 3)
        results.append(boards.reshape(-1, 1280))
    return results[0], results[1]


def count_errors(board: list[int]) -> int:
    """Missing digits per row, column and box, plus disagreeing overlap pairs."""
    errors = 0
    for unit in UNITS:
        digits = [board[cell] for cell in unit]
        errors += 16 - len(set(digits))
    for a, b in PAIRS:
        if board[a] != board[b]:
            errors += 1
    return errors


# --------------------------------------------------------------------------------------
# Decoding, shared by both tasks
# --------------------------------------------------------------------------------------


def fill_in(
    model: nn.Module,
    puzzles: torch.Tensor,
    order: str,
    num_steps: int,
    *,
    autocast: bool = False,
) -> torch.Tensor:
    """Fill every blank cell in `num_steps` parallel passes.

    `order` is "confident" (most-confident-first) or anything else for random order. Each pass
    commits a ceil(blanks / passes left) share of the blanks. With a `SamuraiModel`, a cell filled
    in one grid is copied to its partner in the other, so the overlaps stay consistent.

    `autocast` runs the forward in fp16, as the Samurai notebook does on CUDA.
    """
    model.eval()
    boards = puzzles.clone()
    partner = getattr(model, "partner", None)
    device = boards.device

    for step in range(num_steps):
        blank = boards == 0
        with torch.no_grad():
            if autocast:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    scores = model(boards)
                probs = torch.softmax(scores.float(), dim=2)
            else:
                probs = torch.softmax(model(boards), dim=2)
        confidence, guess = probs.max(dim=2)
        guess = guess + 1

        if order == "confident":
            score = confidence
        else:
            score = torch.rand(boards.shape, device=device)
        score[~blank] = -1

        num_blank = blank.sum(dim=1, keepdim=True)
        num_to_fill = torch.ceil(num_blank / (num_steps - step))
        rank = score.argsort(dim=1, descending=True).argsort(dim=1)
        fill = blank & (rank < num_to_fill)
        boards[fill] = guess[fill]

        if partner is not None:
            copy = (boards == 0) & (boards[:, partner] > 0)
            boards[copy] = boards[:, partner][copy]

    return boards


def evaluate(
    model: nn.Module,
    puzzles: torch.Tensor,
    solutions: torch.Tensor,
    order: str,
    num_steps: int,
    *,
    count: callable = count_violations,
    chunk: int = 250,
    autocast: bool = False,
) -> tuple[np.ndarray, float]:
    """Per-board error counts and the share of blank cells filled with the reference digit.

    This is the notebooks' `test`, renamed so it is not collected as a pytest test.
    """
    errors = []
    correct = 0
    for i in range(0, len(puzzles), chunk):
        boards = fill_in(model, puzzles[i : i + chunk], order, num_steps, autocast=autocast)
        for board in boards.tolist():
            errors.append(count(board))
        blank = puzzles[i : i + chunk] == 0
        correct += (boards[blank] == solutions[i : i + chunk][blank]).sum().item()
    return np.array(errors), correct / (puzzles == 0).sum().item()


def random_errors(
    puzzles: torch.Tensor, num_digits: int = 9, *, count: callable = count_violations
) -> float:
    """Mean error count when the blanks are filled with uniform random digits."""
    digits = torch.randint(1, num_digits + 1, puzzles.shape, device=puzzles.device)
    boards = torch.where(puzzles == 0, digits, puzzles)
    return sum(count(board) for board in boards.tolist()) / len(boards)


def confidence_interval(solved: np.ndarray, draws: int = 1000) -> tuple[float, float]:
    """Bootstrap 95% interval for a solve rate."""
    rates = [np.random.choice(solved, len(solved)).mean() for _ in range(draws)]
    return np.percentile(rates, 2.5), np.percentile(rates, 97.5)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _masked_batch(
    puzzles: torch.Tensor, solutions: torch.Tensor, cells: int, partner: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hide a random share of the cells that were blank in the puzzle, and return the inputs and
    the mask the loss is taken over. The hide rate is drawn per board, so training covers every
    noise level the sampler passes through."""
    batch = len(puzzles)
    device = puzzles.device
    hide_rate = torch.rand(batch, 1, device=device)
    hidden = (puzzles == 0) & (torch.rand(batch, cells, device=device) < hide_rate)
    if partner is not None:
        hidden = hidden | hidden[:, partner]
    boards = solutions.clone()
    boards[hidden] = 0
    return boards, hidden


def train_sudoku(
    train_puzzles: torch.Tensor,
    train_solutions: torch.Tensor,
    val_puzzles: torch.Tensor,
    val_solutions: torch.Tensor,
    steps: int = 20000,
    *,
    path: str | Path | None = None,
    dim: int = DIM,
    layers: int = LAYERS,
    batch_size: int = 256,
    learning_rate: float = LEARNING_RATE,
    use_augment: bool = True,
    eval_every: int = 1000,
    device: str | torch.device = "cuda",
) -> SudokuModel:
    """Train the 9x9 model. Resumes from `path` if it exists, and saves there at every evaluation."""
    model = SudokuModel(dim, layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    start_step = 0

    if path is not None and os.path.exists(path):
        saved = torch.load(path, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step = saved["step"]
        print("continues from step", start_step)

    print("model has", sum(p.numel() for p in model.parameters()), "parameters")
    start_time = time.time()
    for step in range(start_step + 1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1, step / 1000)

        idx = torch.randint(0, len(train_puzzles), (batch_size,), device=device)
        puzzles, solutions = train_puzzles[idx], train_solutions[idx]
        if use_augment:
            puzzles, solutions = augment_sudoku(puzzles, solutions)

        boards, hidden = _masked_batch(puzzles, solutions, 81, None)
        model.train()
        scores = model(boards)
        loss = nn.functional.cross_entropy(scores[hidden], solutions[hidden] - 1)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_every == 0:
            violations, cells = evaluate(model, val_puzzles, val_solutions, "confident", 12)
            seconds_per_step = (time.time() - start_time) / (step - start_step)
            print(
                f"step {step}  loss {loss.item():.3f}  solved {(violations == 0).mean():.1%}  "
                f"cells right {cells:.1%}  "
                f"about {seconds_per_step * (steps - step) / 60:.0f} min left"
            )
            if path is not None:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                    },
                    path,
                )
    return model


def train_samurai(
    train_puzzles: torch.Tensor,
    train_solutions: torch.Tensor,
    val_puzzles: torch.Tensor,
    val_solutions: torch.Tensor,
    steps: int = 10000,
    *,
    path: str | Path | None = None,
    dim: int = DIM,
    layers: int = LAYERS,
    batch_size: int = 64,
    learning_rate: float = LEARNING_RATE,
    use_augment: bool = True,
    eval_every: int = 500,
    device: str | torch.device = "cuda",
) -> SamuraiModel:
    """Train the N=16 model, in fp16 with a gradient scaler. Resumes from `path` if it exists."""
    model = SamuraiModel(dim, layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler()
    start_step = 0

    if path is not None and os.path.exists(path):
        saved = torch.load(path, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_step = saved["step"]
        print("continues from step", start_step)

    print("model has", sum(p.numel() for p in model.parameters()), "parameters")
    start_time = time.time()
    for step in range(start_step + 1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1, step / 1000)

        idx = torch.randint(0, len(train_puzzles), (batch_size,), device=device)
        puzzles = train_puzzles[idx].long()
        solutions = train_solutions[idx].long()
        if use_augment:
            puzzles, solutions = augment_samurai(puzzles, solutions)

        boards, hidden = _masked_batch(puzzles, solutions, 1280, model.partner)
        model.train()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16):
            scores = model(boards)
        loss = nn.functional.cross_entropy(scores[hidden].float(), solutions[hidden] - 1)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % eval_every == 0 or step == start_step + 50:
            errors, cells = evaluate(
                model,
                val_puzzles,
                val_solutions,
                "confident",
                12,
                count=count_errors,
                chunk=100,
                autocast=True,
            )
            seconds_per_step = (time.time() - start_time) / (step - start_step)
            print(
                f"step {step}  loss {loss.item():.3f}  solved {(errors == 0).mean():.1%}  "
                f"cells right {cells:.1%}  "
                f"about {seconds_per_step * (steps - step) / 60:.0f} min left"
            )
            if step % eval_every == 0 and path is not None:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "step": step,
                    },
                    path,
                )
    return model
