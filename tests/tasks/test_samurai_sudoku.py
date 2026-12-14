import random
from pathlib import Path

import numpy as np
import pytest
import torch

from approaches.ncm.samurai_sudoku import (
    SamuraiSudokuTokenizer,
    default_samurai_vqvae_config,
    make_quadratic_levels,
    train_samurai_tokenizer,
)
from approaches.ncm.vqvae_train import (
    VQVAETokenizerTrainConfig,
    build_vqvae,
    evaluate_vqvae,
    evaluate_vqvae_prefix,
)
from shared.tasks.samurai_sudoku import (
    DIFFICULTY_CLUE_DENSITY,
    SamuraiSudoku,
    generate_splits,
)


@pytest.mark.parametrize(
    ("n", "box_rows", "box_cols", "expected_vars", "expected_unique"),
    [
        (9, 3, 3, 5 * 81, 5 * 81 - 4 * 9),
        (16, 4, 4, 5 * 256, 5 * 256 - 4 * 16),
    ],
)
def test_samurai_generator_and_verifier(
    n: int, box_rows: int, box_cols: int, expected_vars: int, expected_unique: int
):
    task = SamuraiSudoku(n=n)
    assert task.box_rows == box_rows
    assert task.box_cols == box_cols
    assert task.num_unique_cells == expected_unique

    rng = random.Random(42 + n)
    for diff, density in DIFFICULTY_CLUE_DENSITY.items():
        inst, sol = task.generate_pair(rng, difficulty=diff)
        assert task.num_variables(inst) == expected_vars
        assert task.domain_size(inst) == n
        assert len(sol) == expected_vars
        assert task.is_valid(inst, sol)
        assert task.count_violations(inst, sol) == 0

        # Overlapping corner clues must agree
        for idx_out, idx_cen in task._overlap_pairs:
            assert inst.clues[idx_out] == inst.clues[idx_cen]
            assert sol[idx_out] == sol[idx_cen]

        # Clue density check (within rounding of 1 unique cell)
        expected_clues = round(density * expected_unique)
        actual_unique_clues = sum(
            1 for grp in task._unique_groups if inst.clues[grp[0]] >= 0
        )
        assert actual_unique_clues == expected_clues


@pytest.mark.parametrize("n", [9, 16])
def test_samurai_verifier_catches_all_violation_types(n: int):
    task = SamuraiSudoku(n=n)
    rng = random.Random(123 + n)
    inst, sol = task.generate_pair(rng, difficulty="easy")

    # 1. Row/col/box violation (swap two adjacent cells in grid 0 row 0 -> breaks cols and maybe box)
    bad_unit = list(sol)
    bad_unit[0], bad_unit[1] = bad_unit[1], bad_unit[0]
    assert task.count_violations(inst, bad_unit) > 0

    # 2. Overlap disagreement (change one side of an overlap pair)
    idx_out, _ = task._overlap_pairs[0]
    bad_overlap = list(sol)
    bad_overlap[idx_out] = (bad_overlap[idx_out] + 1) % n
    assert task.count_violations(inst, bad_overlap) > 0

    # 3. Out-of-domain value
    bad_dom = list(sol)
    bad_dom[0] = n
    assert task.count_violations(inst, bad_dom) > 0

    # 4. Clue mismatch
    clue_idx = next(i for i, c in enumerate(inst.clues) if c >= 0)
    bad_clue = list(sol)
    bad_clue[clue_idx] = (bad_clue[clue_idx] + 1) % n
    assert task.count_violations(inst, bad_clue) > 0


def test_samurai_generate_splits():
    splits = generate_splits(n=16, train_size=12, val_size=3, test_size=3, seed=7, workers=2)
    assert len(splits["train"]) == 12
    assert len(splits["val"]) == 3
    assert len(splits["test"]) == 3
    diffs = {inst.difficulty for inst, _ in splits["train"]}
    assert diffs == {"easy", "medium", "hard"}
    assert DIFFICULTY_CLUE_DENSITY["easy"] == pytest.approx(40 / 81)
    assert DIFFICULTY_CLUE_DENSITY["medium"] == pytest.approx(35 / 81)
    assert DIFFICULTY_CLUE_DENSITY["hard"] == pytest.approx(30 / 81)


@pytest.mark.parametrize(
    ("n", "expected_vocab", "expected_L", "expected_P"),
    [
        (9, 15, 5 * (81 + 8) + 4, 5 * (81 + 8) + 6),
        (16, 22, 5 * (256 + 15) + 4, 5 * (256 + 15) + 6),
    ],
)
def test_samurai_tokenizer_roundtrip(n: int, expected_vocab: int, expected_L: int, expected_P: int):
    task = SamuraiSudoku(n=n)
    tok = SamuraiSudokuTokenizer(n=n)
    assert tok.vocab_size == expected_vocab
    assert tok.target_len == expected_L
    assert tok.prefix_len == expected_P

    inst, sol = task.generate_pair(random.Random(99 + n), difficulty="medium")
    sol_ids = tok.encode_solution(sol)
    assert len(sol_ids) == expected_L
    assert tok.decode_assignment(sol_ids) == sol

    puz_ids = tok.encode_puzzle(inst)
    assert len(puz_ids) == expected_P
    assert puz_ids[0] == tok.bos_token_id
    assert puz_ids[-1] == tok.eos_token_id
    assert tok.decode_assignment(puz_ids) == list(inst.clues)

    # Text roundtrip
    text = tok.decode(puz_ids)
    assert tok.encode(text) == puz_ids


def test_samurai_unique_solution_generator():
    for n, diff in ((9, "hard"), (16, "easy")):
        task = SamuraiSudoku(n=n)
        rng = random.Random(2026 + n)
        inst, sol = task.generate_unique_pair(rng, difficulty=diff)
        assert task.is_valid(inst, sol)
        assert task.has_unique_solution(inst, sol)
        assert task.has_unique_solution(inst)

        # An empty board must not have a unique solution
        empty_inst = type(inst)(
            n=inst.n,
            box_rows=inst.box_rows,
            box_cols=inst.box_cols,
            clues=tuple([-1] * len(inst.clues)),
            difficulty=inst.difficulty,
        )
        assert not task.has_unique_solution(empty_inst)


def test_quadratic_levels_and_vqvae_smoke(tmp_path: Path):
    for n, k, v_size in ((9, 12, 32), (16, 14, 64)):
        tok = SamuraiSudokuTokenizer(n=n)
        levels = make_quadratic_levels(tok.target_len, num_levels=k)
        assert len(levels) == k
        assert levels[0] == 1
        assert levels[-1] == tok.target_len
        assert all(levels[i] < levels[i + 1] for i in range(k - 1))
        # Accelerating: coarse steps smaller than fine steps
        assert (levels[2] - levels[1]) < (levels[-1] - levels[-2])

        cfg = default_samurai_vqvae_config(
            n=n, num_levels=k, codebook_size=v_size, embed_dim=256, dec_layers=1
        )
        assert cfg["enc_layers"] == 0
        assert cfg["embed_dim"] >= 256
        assert cfg["vector_quantizer_config"]["aux"]["fine_drop"]["prob"] == 0.5

        model = build_vqvae(cfg)
        task = SamuraiSudoku(n=n)
        rng = random.Random(11 + n)
        batch_sols = [task.generate_solution(rng) for _ in range(2)]
        batch = tok.encode_batch(batch_sols)
        assert batch.shape == (2, tok.target_len)

        ckpt = tmp_path / f"samurai_{n}_vqvae.pt"
        tcfg = VQVAETokenizerTrainConfig(
            epochs=1, batch_size=2, device="cpu", save_path=ckpt, log_every=0
        )
        _, history = train_samurai_tokenizer(
            batch, batch, n=n, vqvae_config=cfg, train_config=tcfg
        )
        assert len(history) == 1
        assert ckpt.is_file()


def test_evaluate_vqvae_prefix_matches_full_eval():
    tok = SamuraiSudokuTokenizer(n=9)
    assert tok.cell_mask.dtype == torch.bool
    assert tok.cell_mask.shape == (tok.target_len,)
    assert int(tok.cell_mask.sum().item()) == 5 * 81

    num_levels = 4
    levels = make_quadratic_levels(tok.target_len, num_levels=num_levels)
    cfg = {
        "enc_layers": 0,
        "dec_layers": 1,
        "dec_positional": False,
        "n_layers": 4,
        "context_length": tok.target_len,
        "embed_dim": 64,
        "in_vocab_size": tok.vocab_size,
        "vqvae_vocab_size": [8] * num_levels,
        "compression_factor": 1,
        "dropout": 0.0,
        "pre_quant_dropout": 0.0,
        "pre_quant_groupnorm": 8,
        "pre_quant_norm_type": "group",
        "use_qk_norm": True,
        "vector_quantizer_config": {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1.0e-5,
            "commitment_cost": 0.25,
            "learned_l1_sampling": False,
            "learned_all_sampling": False,
            "quant_resi": {
                "enabled": True,
                "ratio": 0.5,
                "share_mode": 0,
                "learnable_ratio": False,
            },
            "levels": {"use_manual_levels": True, "manual_levels": levels},
            "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        },
    }
    model = build_vqvae(cfg).eval()
    task = SamuraiSudoku(n=9)
    rng = random.Random(314)
    batch = tok.encode_batch([task.generate_solution(rng) for _ in range(4)])

    full_metrics = evaluate_vqvae(model, batch, batch_size=2, device="cpu", bf16=False)
    prefix_metrics = evaluate_vqvae_prefix(
        model,
        batch,
        batch_size=2,
        device="cpu",
        bf16=False,
        cell_mask=tok.cell_mask,
    )

    for key in ("prefix_cell_acc", "prefix_token_acc", "prefix_exact_acc"):
        vals = prefix_metrics[key]
        assert len(vals) == num_levels
        assert all(0.0 <= v <= 1.0 for v in vals)

    assert prefix_metrics["prefix_token_acc"][-1] == pytest.approx(
        full_metrics["val_token_acc"], abs=1e-7
    )
    assert prefix_metrics["prefix_exact_acc"][-1] == pytest.approx(
        full_metrics["val_exact_acc"], abs=1e-7
    )


def _segment_sets(g, br: int, bc: int) -> int:
    """Distinct box-width row segments (or box-height column segments, whichever is fewer);
    unchanged by every Sudoku symmetry. A pattern grid has exactly br of them."""
    n = g.shape[0]
    rows = {frozenset(g[r, bc * k : bc * (k + 1)].tolist()) for r in range(n) for k in range(n // bc)}
    cols = {frozenset(g[br * k : br * (k + 1), c].tolist()) for c in range(n) for k in range(n // br)}
    return min(len(rows), len(cols))


@pytest.mark.parametrize("n", [9, 16])
def test_samurai_backtrack_grids_are_varied(n: int):
    task = SamuraiSudoku(n=n)
    assert task.grid_method == "backtrack"
    rng = random.Random(7 + n)
    for diff in ("easy", "hard"):
        inst, sol = task.generate_pair(rng, difficulty=diff)
        assert task.is_valid(inst, sol)
        grids = np.asarray(sol).reshape(5, n, n)
        assert min(_segment_sets(g, task.box_rows, task.box_cols) for g in grids) > task.box_rows


def test_samurai_pattern_grids_are_one_class():
    with pytest.raises(ValueError):
        SamuraiSudoku(n=32)
    task = SamuraiSudoku(n=16, grid_method="pattern")
    inst, sol = task.generate_pair(random.Random(3), difficulty="medium")
    assert task.is_valid(inst, sol)
    grids = np.asarray(sol).reshape(5, 16, 16)
    assert {_segment_sets(g, 4, 4) for g in grids} == {4}
    with pytest.raises(ValueError):
        SamuraiSudoku(n=16, grid_method="nope")
