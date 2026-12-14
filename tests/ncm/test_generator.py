"""Tests for the NCM Stage 2 generator module (src/approaches/ncm/generator.py).

Uses an untrained tokenizer with upstream's 9x9 config and a tiny generator, so it runs on CPU."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from approaches.ncm.generator import (
    NCMGenerator,
    VarlenLayout,
    build_inputs,
    corrupt_codes,
    corruption_rates,
    freeze_tokenizer,
    generator_config,
    param_groups,
    position_weights,
    soft_code_inputs,
    sudoku9_symmetry,
    sudoku9_task,
)
from approaches.ncm.sudoku.tokenizer import SudokuTokenizer
from approaches.ncm.vqvae_train import _ensure_ncm_on_path
from shared.tasks.sudoku import Sudoku, SudokuInstance

UPSTREAM_CFG = Path(__file__).resolve().parents[2] / "third_party/ncm/config/eval/sudoku-hard.yaml"


@pytest.fixture(scope="module")
def vqvae():
    _ensure_ncm_on_path()
    from models.vqvae import VQVAE  # type: ignore[import-not-found]

    cfg = OmegaConf.load(UPSTREAM_CFG).tokenizer.vqvae.copy()
    del cfg["checkpoint_path"]
    torch.manual_seed(0)
    return freeze_tokenizer(VQVAE(**cfg), "cpu")


def _model(vqvae, flex=False, seed=0):
    torch.manual_seed(seed)
    levels, vocab = list(vqvae.vq.levels), list(vqvae.vq.vqvae_vocab_sizes)
    cfg = generator_config(
        levels, vocab, 91, n_layer=2, n_embd=64, n_head=4, dropout=0.0, use_flex_attention=flex
    )
    return NCMGenerator(vqvae, cfg).eval()


def _boards(n, seed=0):
    rng = random.Random(seed)
    task, tok = Sudoku(), SudokuTokenizer()
    prefix, target = [], []
    for _ in range(n):
        inst, sol = task.generate_pair(rng, num_clues=40)
        prefix.append(tok.encode_puzzle(inst.clues))
        target.append(tok.encode_assignment(sol))
    return torch.tensor(prefix), torch.tensor(target)


def test_flex_matches_dense_and_forward_matches_upstream(vqvae):
    dense, flex = _model(vqvae), _model(vqvae, flex=True)
    flex.load_trainable_state_dict(dense.trainable_state_dict())
    prefix, target = _boards(3)
    codes = vqvae.encode(target)
    with torch.no_grad():
        x = build_inputs(dense, prefix, codes)
        ld, lf = dense(x), flex(x)
        lu = super(NCMGenerator, dense).forward(x)  # upstream forward (in-place level embedding)
    assert ld.shape == (3, sum(vqvae.vq.levels), 16)
    assert (ld - lf).abs().max() < 1e-4
    assert (ld - lu).abs().max() < 1e-5


def test_generate_roundtrip(vqvae):
    model = _model(vqvae)
    prefix, _ = _boards(4, seed=1)
    with torch.no_grad():
        codes = model.generate(None, prefix, temperature=0.0, top_k=0, top_p=1.0)
        logits = model(build_inputs(model, prefix, codes))
    assert (logits.argmax(-1) == codes).float().mean() == 1.0


def test_soft_code_inputs_match_hard_inputs_and_carry_gradient(vqvae):
    model = _model(vqvae)
    prefix, target = _boards(3, seed=2)
    codes = vqvae.encode(target)
    one_hot = torch.nn.functional.one_hot(codes, 16).float() * 1e4  # softmax -> exactly one-hot
    with torch.no_grad():
        hard, soft = build_inputs(model, prefix, codes), soft_code_inputs(model, prefix, one_hot)
    assert hard.shape == soft.shape
    assert (hard - soft).abs().max() < 1e-4
    # a loss on a second pass over the soft inputs reaches every input level's logits
    logits = torch.randn(3, sum(vqvae.vq.levels), 16, requires_grad=True)
    model(soft_code_inputs(model, prefix, logits)).logsumexp(-1).sum().backward()
    last = sum(vqvae.vq.levels[:-1])  # the last level is never an input
    assert logits.grad[:, :last].abs().sum(-1).gt(0).all()
    assert logits.grad[:, last:].abs().max() == 0


def test_checkpoint_leaves_out_derived_buffers(vqvae):
    model = _model(vqvae)
    sd = model.trainable_state_dict()
    assert not any(k in sd for k in NCMGenerator.DERIVED_KEYS)
    _model(vqvae, seed=1).load_trainable_state_dict(sd)


def test_corruption_rates_and_clean_last_level():
    levels, vocab = [2, 5, 9, 20], [8] * 4
    rates = corruption_rates(4, 0.6, 0.2)
    assert rates == pytest.approx([0.6, 0.4, 0.2])
    codes = torch.randint(0, 8, (4000, sum(levels)))
    out = corrupt_codes(codes, levels, vocab, rates, torch.Generator().manual_seed(0))
    changed = (out != codes).float().mean(0)
    off = 0
    for lvl, r in zip(levels[:3], rates):
        assert changed[off : off + lvl].mean().item() == pytest.approx(r * 7 / 8, abs=0.02)
        off += lvl
    assert changed[off:].sum() == 0
    assert out.max() < 8


def test_position_weights():
    levels = [1, 2, 4, 89]
    for alpha in (0.0, 0.5, 1.0):
        w = position_weights(levels, alpha)
        assert w.shape == (sum(levels),)
        assert w.sum().item() == pytest.approx(1.0, rel=1e-5)
    w1 = position_weights(levels, 1.0)
    assert w1[0].item() == pytest.approx(0.25)  # alpha=1: each level carries 1/K
    assert w1[-89:].sum().item() == pytest.approx(0.25, rel=1e-5)


def test_sudoku9_symmetry_keeps_validity_and_pairing():
    task, bt = Sudoku(), sudoku9_task()
    prefix, target = _boards(16, seed=2)
    p2, t2 = sudoku9_symmetry(prefix, target, torch.Generator().manual_seed(0))
    assert (p2[:, 0] == 11).all() and (p2[:, 90] == 11).all() and (t2[:, 9::10] == 10).all()
    clues, cells = bt.clues(p2), bt.cells(t2)
    assert (cells != bt.cells(target)).any()
    for c, s in zip(clues, cells):
        assert (
            task.count_violations(SudokuInstance(clues=tuple(int(x) for x in c)), s.tolist()) == 0
        )
    assert ((p2 == 0).sum(1) == (prefix == 0).sum(1)).all()


def test_param_groups_select_block_matrices(vqvae):
    model = _model(vqvae)
    mu, adamw = param_groups(model, 0.01, muon=True)
    assert all(p.ndim == 2 for p in mu) and len(mu) == 2 * 4
    names = {id(p): n for n, p in model.named_parameters()}
    no_decay = [names[id(p)] for p in adamw[1]["params"]]
    assert any("l0_queries" in n for n in no_decay) and any("wle" in n for n in no_decay)
    total = len(mu) + sum(len(g["params"]) for g in adamw)
    assert total == len(list(model.parameters()))


def test_varlen_layout_matches_dense_mask(vqvae):
    model = _model(vqvae)
    mask = model.attn_mask_for_masking.reshape(model.attn_mask_for_masking.shape[-2:])
    layout = VarlenLayout(model.prefix_len, list(model.levels), "cpu")
    assert layout.T == mask.shape[0]
    assert torch.equal(layout.allowed(), mask == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="varlen attention needs CUDA")
@pytest.mark.parametrize(
    "variant", [{}, {"varlen_split": True}, {"varlen_split": True, "varlen_backend": "cudnn"}]
)
def test_varlen_matches_dense_on_gpu(vqvae, variant):
    dev = "cuda"
    freeze_tokenizer(vqvae, dev)
    try:
        dense = _model(vqvae).to(dev)
        levels, vocab = list(vqvae.vq.levels), list(vqvae.vq.vqvae_vocab_sizes)
        cfg = generator_config(
            levels,
            vocab,
            91,
            n_layer=2,
            n_embd=64,
            n_head=4,
            dropout=0.0,
            use_varlen_attention=True,
            **variant,
        )
        var = NCMGenerator(vqvae, cfg).to(dev).eval()
        var.load_trainable_state_dict(dense.trainable_state_dict())
        prefix, target = _boards(4)
        prefix, target = prefix.to(dev), target.to(dev)
        codes = vqvae.encode(target)
        out = []
        for m in (dense, var):
            m.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(build_inputs(m, prefix, codes)).float()
            logits.logsumexp(-1).mean().backward()
            out.append((logits.detach(), m.transformer.blocks[0].attn.c_attn.weight.grad.clone()))
        (ld, gd), (lv, gv) = out
        assert (ld - lv).abs().max() < 5e-2
        assert ((gd - gv).norm() / gd.norm()) < 5e-2
    finally:
        freeze_tokenizer(vqvae, "cpu")
