"""Samurai Sudoku serialization and Stage 1 Multiscale Residual VQ-VAE tokenizer.

Vocabulary verification note:
`third_party/ncm/tokenization/sudoku_tokenizer.py` hardcodes `vocab_size = 12`
(blank `_`, digits `1`..`9`, `|`, `<BOS>`), so it cannot represent N=16
cell symbols. However, `third_party/ncm/models/vqvae.py` (`VQVAE`) and
`MultiscaleResidualVectorQuantizer` are parameterized by `in_vocab_size` and
`context_length`, so we reuse NCM's `VQVAE` directly with `SamuraiSudokuTokenizer`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from approaches.ncm.vqvae_train import VQVAETokenizerTrainConfig, train_vqvae
from shared.tasks.samurai_sudoku import SamuraiSudokuInstance


class SamuraiSudokuTokenizer:
    """Deterministic flat serializer for 5-grid Samurai Sudoku (N=16; N=9 for tests)."""

    def __init__(self, n: int = 16):
        if n < 2:
            raise ValueError(f"n must be >= 2, got {n}")
        self.n = n
        self.blank_token_id = 0
        # Cell symbols 0..n-1 map to token IDs 1..n
        self.row_separator_id = n + 1
        self.grid_separator_id = n + 2
        self.pad_token_id = n + 3
        self.bos_token_id = n + 4
        self.eos_token_id = n + 5
        self.vocab_size = n + 6

        # Target length L: 5 grids * (N*N cells + (N-1) row_seps) + 4 grid_seps
        self.target_len = 5 * (n * n + n - 1) + 4
        self.seq_len = self.target_len
        # Prefix length P: [BOS] + puzzle board (same layout with blanks) + [EOS]
        self.prefix_len = self.target_len + 2

        # Human-readable symbol table for 1..n (1-9, A-Z for <=35)
        self._cell_chars = [
            str(i) if i < 10 else chr(ord("A") + i - 10) for i in range(1, n + 1)
        ]
        self._char_to_cell = {ch: idx + 1 for idx, ch in enumerate(self._cell_chars)}

        # Precompute flat template & cell index mapping for vectorized batch encoding
        template = np.full(self.target_len, self.row_separator_id, dtype=np.int64)
        cell_positions: list[int] = []
        grid_stride = n * n + n - 1
        for g in range(5):
            if g > 0:
                template[g * (grid_stride + 1) - 1] = self.grid_separator_id
            g_start = g * (grid_stride + 1)
            for r in range(n):
                r_start = g_start + r * (n + 1)
                for c in range(n):
                    cell_positions.append(r_start + c)
        self._board_template = template
        self._cell_positions = np.asarray(cell_positions, dtype=np.int64)

    @property
    def cell_mask(self) -> torch.Tensor:
        """Boolean mask of length `target_len` that is True at cell positions."""
        mask = torch.zeros(self.target_len, dtype=torch.bool)
        mask[torch.from_numpy(self._cell_positions)] = True
        return mask

    @classmethod
    def from_config(cls, config) -> SamuraiSudokuTokenizer:
        return cls(n=int(getattr(config, "n", 16)))

    def encode_board_tokens(self, cells: Sequence[int]) -> list[int]:
        """Serialize 5 * N * N cell values (`-1` for blank, `0..n-1` for symbol) to length L."""
        expected = 5 * self.n * self.n
        if len(cells) != expected:
            raise ValueError(f"Expected {expected} cells, got {len(cells)}")

        tokens: list[int] = []
        stride = self.n * self.n
        for g in range(5):
            if g > 0:
                tokens.append(self.grid_separator_id)
            offset = g * stride
            for r in range(self.n):
                if r > 0:
                    tokens.append(self.row_separator_id)
                row_start = offset + r * self.n
                for c in range(self.n):
                    val = int(cells[row_start + c])
                    if val == -1:
                        tokens.append(self.blank_token_id)
                    elif 0 <= val < self.n:
                        tokens.append(val + 1)
                    else:
                        raise ValueError(f"Cell value must be -1 or in 0..{self.n - 1}, got {val}")
        return tokens

    def encode_puzzle(self, instance: SamuraiSudokuInstance | Sequence[int]) -> list[int]:
        """Serialize a puzzle with blanks into fixed prefix length P = L + 2."""
        cells = instance.clues if isinstance(instance, SamuraiSudokuInstance) else instance
        return [self.bos_token_id, *self.encode_board_tokens(cells), self.eos_token_id]

    def encode_solution(self, solution: Sequence[int]) -> list[int]:
        """Serialize a complete solved board into fixed target length L."""
        for v in solution:
            if not 0 <= int(v) < self.n:
                raise ValueError(f"Solution cell must be in 0..{self.n - 1}, got {v}")
        return self.encode_board_tokens(solution)

    def encode_assignment(self, assignment: Sequence[int]) -> list[int]:
        """Alias for `encode_solution` matching the repo's tokenizer convention."""
        return self.encode_solution(assignment)

    def decode_assignment(self, ids: Sequence[int]) -> list[int]:
        """Extract 5 * N * N cell values (`0..n-1` or `-1` for blank) from L or P tokens."""
        special = {self.bos_token_id, self.eos_token_id, self.pad_token_id}
        board_tokens = [int(x) for x in ids if int(x) not in special]
        if len(board_tokens) != self.target_len:
            raise ValueError(
                f"Expected {self.target_len} board tokens (after stripping BOS/EOS/PAD), "
                f"got {len(board_tokens)}"
            )
        cells: list[int] = []
        grid_stride = self.n * self.n + self.n - 1
        for g in range(5):
            g_start = g * (grid_stride + 1)
            for r in range(self.n):
                r_start = g_start + r * (self.n + 1)
                for c in range(self.n):
                    tok = board_tokens[r_start + c]
                    if 1 <= tok <= self.n:
                        cells.append(tok - 1)
                    else:
                        cells.append(-1)
        return cells

    def encode_batch(
        self,
        assignments: Sequence[Sequence[int]],
        dtype: torch.dtype = torch.long,
    ) -> torch.Tensor:
        """Encode a batch of solved boards into `(B, L)` tensor using vectorized NumPy."""
        if not assignments:
            return torch.empty((0, self.target_len), dtype=dtype)
        arr = np.asarray(assignments, dtype=np.int64)
        expected = 5 * self.n * self.n
        if arr.ndim != 2 or arr.shape[1] != expected:
            raise ValueError(f"Expected shape (B, {expected}), got {arr.shape}")
        if np.any((arr < 0) | (arr >= self.n)):
            raise ValueError(f"Solution cell values must be in 0..{self.n - 1}")
        np_dtype = np.uint8 if dtype == torch.uint8 else np.int64
        out = np.broadcast_to(self._board_template.astype(np_dtype), (arr.shape[0], self.target_len)).copy()
        out[:, self._cell_positions] = (arr + 1).astype(np_dtype)
        return torch.from_numpy(out).to(dtype=dtype)

    def encode_puzzle_batch(
        self,
        instances: Sequence[SamuraiSudokuInstance | Sequence[int]],
        dtype: torch.dtype = torch.long,
    ) -> torch.Tensor:
        """Encode a batch of puzzle prefixes into `(B, P)` tensor using vectorized NumPy."""
        if not instances:
            return torch.empty((0, self.prefix_len), dtype=dtype)
        rows = [
            inst.clues if isinstance(inst, SamuraiSudokuInstance) else inst
            for inst in instances
        ]
        arr = np.asarray(rows, dtype=np.int64)
        expected = 5 * self.n * self.n
        if arr.ndim != 2 or arr.shape[1] != expected:
            raise ValueError(f"Expected shape (B, {expected}), got {arr.shape}")
        if np.any((arr < -1) | (arr >= self.n)):
            raise ValueError(f"Puzzle cell values must be -1 or in 0..{self.n - 1}")
        np_dtype = np.uint8 if dtype == torch.uint8 else np.int64
        out = np.empty((arr.shape[0], self.prefix_len), dtype=np_dtype)
        out[:, 0] = self.bos_token_id
        out[:, -1] = self.eos_token_id
        board = out[:, 1:-1]
        board[:] = self._board_template.astype(np_dtype)
        vals = np.where(arr < 0, self.blank_token_id, arr + 1).astype(np_dtype)
        board[:, self._cell_positions] = vals
        return torch.from_numpy(out).to(dtype=dtype)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs into a deterministic text representation."""
        out: list[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if tid == self.blank_token_id:
                out.append("_")
            elif 1 <= tid <= self.n:
                out.append(self._cell_chars[tid - 1])
            elif tid == self.row_separator_id:
                out.append("|")
            elif tid == self.grid_separator_id:
                out.append("#")
            elif not skip_special_tokens:
                if tid == self.pad_token_id:
                    out.append("<PAD>")
                elif tid == self.bos_token_id:
                    out.append("<BOS>")
                elif tid == self.eos_token_id:
                    out.append("<EOS>")
        return "".join(out)

    def encode(self, text: str) -> list[int]:
        """Encode text produced by `decode` back into token IDs."""
        s = text.replace("<PAD>", "\x00").replace("<BOS>", "\x01").replace("<EOS>", "\x02")
        mapping = {
            "_": self.blank_token_id,
            "|": self.row_separator_id,
            "#": self.grid_separator_id,
            "\x00": self.pad_token_id,
            "\x01": self.bos_token_id,
            "\x02": self.eos_token_id,
            **self._char_to_cell,
        }
        return [mapping[ch] for ch in s if not ch.isspace()]


def make_quadratic_levels(context_length: int, num_levels: int = 14) -> list[int]:
    """Build an accelerating quadratic level schedule 1 = l_1 < l_2 < ... < l_K = L."""
    if context_length < 1:
        raise ValueError("context_length must be >= 1")
    if num_levels < 2:
        return [context_length]
    levels: list[int] = []
    for i in range(num_levels):
        t = i / (num_levels - 1)
        val = round(1 + (context_length - 1) * (t * t))
        val = max(1, min(context_length, val))
        if not levels:
            levels.append(val)
        else:
            # Ensure strictly increasing while leaving room for remaining levels
            min_next = levels[-1] + 1
            max_next = context_length - (num_levels - 1 - i)
            levels.append(max(min_next, min(max_next, val)))
    levels[-1] = context_length
    return levels


def default_samurai_vqvae_config(
    n: int = 16,
    num_levels: int | None = None,
    codebook_size: int | None = None,
    embed_dim: int = 256,
    dec_layers: int = 1,
    n_heads: int = 8,
    dec_positional: bool = False,
    pre_quant_groupnorm: int = 8,
    learned_l1_sampling: bool = False,
    learned_l1_cascade: bool = True,
    learned_l1_cascade_base: int = 4,
    dropout: float = 0.1,
    manual_levels: Sequence[int] | None = None,
    enc_layers: int = 0,
) -> dict[str, Any]:
    """Build a Stage 1 Multiscale Residual VQ-VAE config for Samurai Sudoku (N=16; N=9 for tests)."""
    if embed_dim < 256:
        raise ValueError(f"embed_dim must be >= 256, got {embed_dim}")
    if dec_layers not in (1, 2):
        raise ValueError(f"dec_layers must be 1 or 2, got {dec_layers}")

    tok = SamuraiSudokuTokenizer(n=n)
    k = num_levels if num_levels is not None else (12 if n <= 9 else 14)
    v_size = codebook_size if codebook_size is not None else (32 if n <= 9 else 64)
    if manual_levels is not None:
        levels = [int(x) for x in manual_levels]
        if levels[-1] != tok.target_len or any(b <= a for a, b in zip(levels, levels[1:])) or levels[0] < 1:
            raise ValueError(
                f"manual_levels must be strictly increasing, >= 1, and end at L={tok.target_len}; got {levels}"
            )
    else:
        levels = make_quadratic_levels(tok.target_len, num_levels=k)

    return {
        "enc_layers": int(enc_layers),
        "dec_layers": dec_layers,
        "dec_positional": dec_positional,
        "n_layers": n_heads,  # Decoder uses n_layers as attention head count
        "context_length": tok.target_len,
        "embed_dim": embed_dim,
        "in_vocab_size": tok.vocab_size,
        "vqvae_vocab_size": [v_size] * len(levels),
        "compression_factor": 1,
        "dropout": dropout,
        "pre_quant_dropout": 0.0,
        "pre_quant_groupnorm": pre_quant_groupnorm,
        "pre_quant_norm_type": "group",
        "use_qk_norm": True,
        "vector_quantizer_config": {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1.0e-5,
            "commitment_cost": 0.25,
            "learned_l1_sampling": learned_l1_sampling,
            "learned_all_sampling": False,
            "learned_l1_cascade": learned_l1_cascade,
            "learned_l1_cascade_base": learned_l1_cascade_base,
            "learned_l1_cascade_norm": False,
            "learned_l1_cascade_norm_final": False,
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
            "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        },
    }


def train_samurai_tokenizer(
    train_ids: torch.Tensor,
    val_ids: torch.Tensor | None = None,
    n: int = 16,
    vqvae_config: dict[str, Any] | None = None,
    train_config: VQVAETokenizerTrainConfig | None = None,
):
    """Train the Samurai Sudoku multiscale VQ-VAE tokenizer on `(B, L)` token sequences."""
    cfg = vqvae_config or default_samurai_vqvae_config(n=n)
    return train_vqvae(
        train_ids,
        val_ids,
        cfg,
        train_config,
        cell_mask=SamuraiSudokuTokenizer(n=n).cell_mask,
    )
