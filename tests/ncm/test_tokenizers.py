import torch

from approaches.ncm.sudoku.tokenizer import (
    SudokuTokenizer,
    default_sudoku_vqvae_config,
)
from approaches.ncm.vqvae_train import build_vqvae


def test_sudoku_tokenizer_roundtrip():
    tok = SudokuTokenizer()
    assignment = [(r * 3 + c) % 9 for r in range(9) for c in range(9)]
    ids = tok.encode_assignment(assignment)
    assert len(ids) == 89
    assert tok.decode_assignment(ids) == assignment

    text = tok.decode(ids)
    assert tok.encode(text) == ids


def test_sudoku_vqvae_builds():
    model = build_vqvae(default_sudoku_vqvae_config())
    x = torch.randint(1, 10, (2, 89))
    logits, vq_loss, _, _, _ = model(x)
    assert logits.shape == (2, 89, 12)
    assert vq_loss.ndim == 0
