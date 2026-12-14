"""Sudoku pre-tokenizer and VQ-VAE tokenizer training for NCM.

NOTE: `SudokuTokenizer` below is copied from
`third_party/ncm/tokenization/sudoku_tokenizer.py` (pinned at commit `af2cf6f`),
with helper methods added for converting 81-cell integer assignments and training
the multiscale VQ-VAE tokenizer via `approaches.ncm.vqvae_train`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from approaches.ncm.vqvae_train import VQVAETokenizerTrainConfig, train_vqvae


class SudokuTokenizer:
    """Copied from `third_party/ncm/tokenization/sudoku_tokenizer.py`."""

    vocab_size = 12
    blank_token_id = 0
    row_separator_id = 10
    bos_token_id = 11
    pad_token_id = None
    eos_token_id = None
    seq_len = 89
    prompt_len = 91

    @classmethod
    def from_config(cls, config):
        _ = config
        return cls()

    def encode(self, text: str) -> list[int]:
        text = text.replace("<BOS>", "B")
        chars = {"_": 0, "|": 10, "B": 11, **{str(i): i for i in range(10)}}
        return [chars[c] for c in text if not c.isspace()]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        chars = ["_"] + list("123456789") + ["|", "<BOS>"]
        return "".join(
            chars[int(i)]
            for i in ids
            if not (skip_special_tokens and int(i) == self.bos_token_id)
        )

    def encode_assignment(self, assignment: Sequence[int]) -> list[int]:
        """Convert an 81-cell 0-indexed assignment (0..8) into an 89-token NCM Sudoku sequence."""
        if len(assignment) != 81:
            raise ValueError(f"Expected 81 cells, got {len(assignment)}")
        tokens: list[int] = []
        for row in range(9):
            for col in range(9):
                val = int(assignment[row * 9 + col])
                if not 0 <= val <= 8:
                    raise ValueError(f"Cell value must be in 0..8, got {val}")
                tokens.append(val + 1)
            if row < 8:
                tokens.append(self.row_separator_id)
        return tokens

    def encode_puzzle(self, clues: Sequence[int]) -> list[int]:
        """Convert 81 clue cells (-1 = blank, else 0..8) into the 91-token NCM prompt.

        Matches upstream's released Sudoku test boards: [BOS] + 89 board tokens (blank = 0) + [BOS].
        """
        if len(clues) != 81:
            raise ValueError(f"Expected 81 cells, got {len(clues)}")
        tokens: list[int] = [self.bos_token_id]
        for row in range(9):
            for col in range(9):
                val = int(clues[row * 9 + col])
                if val == -1:
                    tokens.append(self.blank_token_id)
                elif 0 <= val <= 8:
                    tokens.append(val + 1)
                else:
                    raise ValueError(f"Clue must be -1 or in 0..8, got {val}")
            if row < 8:
                tokens.append(self.row_separator_id)
        tokens.append(self.bos_token_id)
        return tokens

    def decode_assignment(self, ids: Sequence[int]) -> list[int]:
        """Convert an 89-token (or 81-token) NCM Sudoku sequence back to 0-indexed cells."""
        seq = [int(x) for x in ids if int(x) != self.bos_token_id]
        if len(seq) == 89:
            cells = [seq[r * 10 + c] for r in range(9) for c in range(9)]
        elif len(seq) == 81:
            cells = seq
        else:
            raise ValueError(f"Expected 89 or 81 tokens, got {len(seq)}")
        return [c - 1 if 1 <= c <= 9 else -1 for c in cells]


def default_sudoku_vqvae_config() -> dict[str, Any]:
    """VQVAE hyperparameters matching `third_party/ncm/config/eval/sudoku-hard.yaml`."""
    levels = [1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89]
    return {
        "n_layers": 4,
        "context_length": 89,
        "embed_dim": 256,
        "in_vocab_size": 12,
        "vqvae_vocab_size": [16] * len(levels),
        "compression_factor": 1,
        "dropout": 0.3,
        "dec_layers": 1,
        "pre_quant_dropout": 0.0,
        "pre_quant_groupnorm": 8,
        "pre_quant_norm_type": "group",
        "use_qk_norm": True,
        "vector_quantizer_config": {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1.0e-5,
            "commitment_cost": 0.25,
            "learned_l1_sampling": True,
            "learned_all_sampling": False,
            "quant_resi": {
                "enabled": True,
                "ratio": 0.5,
                "share_mode": 0,
                "learnable_ratio": False,
            },
            "levels": {
                "use_manual_levels": True,
                "manual_levels": levels,
            },
            "learned_l1_cascade": True,
            "learned_l1_cascade_base": 4,
            "learned_l1_cascade_norm": False,
            "learned_l1_cascade_norm_final": False,
            "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        },
    }


def train_sudoku_tokenizer(
    train_ids: torch.Tensor,
    val_ids: torch.Tensor | None = None,
    vqvae_config: dict[str, Any] | None = None,
    train_config: VQVAETokenizerTrainConfig | None = None,
):
    """Train the Sudoku multiscale VQ-VAE tokenizer on `(N, 89)` token sequences."""
    cfg = vqvae_config or default_sudoku_vqvae_config()
    return train_vqvae(train_ids, val_ids, cfg, train_config)
