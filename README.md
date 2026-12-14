# Coarse Before Fine Refinement for Constraint-Styled Problems

## What this is

Does **coarse-to-fine generation** produce better first drafts for constraint-satisfaction problems
than left-to-right autoregression or masked diffusion? A model proposes a near-valid assignment in a
fixed, small number of steps, and a cheap repair pass turns it into a valid solution.

Three generation paradigms are implemented, trained on the same boards and evaluated on the same
test set:

- **NCM** (Next-Concept Model) — a VQ-VAE tokenizer compresses each solution into a coarse-to-fine
  hierarchy of discrete codes, and a generator predicts one level at a time, ~12 passes total. The
  released NCM code is inference-only, so the training loop, input corruption and loss are ours.
- **AR** — a GPT-2-style causal transformer, one cell at a time.
- **MDLM** — masked discrete diffusion, filling cells in parallel over several passes with
  most-confident-first unmasking.

Tasks are 9×9 Sudoku (to reproduce the NCM paper's result) and **N=16 Samurai Sudoku**: five
overlapping 16×16 grids, 1,280 cells, serialized to 1,359 tokens.

On 6,000 held-out Samurai puzzles, scoring a board as solved only if every constraint holds:

| Model | Solved | Solve rate | Forward passes per board |
| --- | ---: | ---: | ---: |
| NCM | 924 | **15.40%** | 12 |
| MDLM | 400 | 6.67% | 12 |
| AR | 0 | 0.00% | 1,359 |

## Building the environment

Python 3.13 via [uv](https://docs.astral.sh/uv/). The NCM reference implementation and the e-means
codebook reference are submodules, so clone recursively:

```bash
git clone --recursive https://github.com/juniper-halo/ncm-constraint-solving-release.git
cd ncm-constraint-solving-release
scripts/setup_env.sh
```

`setup_env.sh` pins Python 3.13, installs everything with `uv sync --group dev`, prints the torch
device it found, and runs the test suite. Pass `--no-test` to skip the tests or `--recreate` to
rebuild `.venv` from scratch. If you cloned without `--recursive`, run
`git submodule update --init` first.

Then either `source .venv/bin/activate` or prefix commands with `uv run`.

## Where the results live

**In this repository** — [`results/FINAL_SAMURAI_RESULTS.md`](results/FINAL_SAMURAI_RESULTS.md) is
the headline comparison, and each run directory under `results/{ncm,mdlm,ar}/` holds its
`summary.json` (aggregate metrics with bootstrap intervals), `metadata.json` (checkpoint and data
sha256, decoding settings), `per_board.csv` (per-puzzle scores), `predicted_tokens.npy` (the raw
6000×1359 predictions) and `verification.json`. The predictions are included so the paired
comparisons can be recomputed without a GPU.

**On Hugging Face**, in the
[`ncm-constraint-solving`](https://huggingface.co/ncm-constraint-solving) organization:

| | |
| --- | --- |
| [Puzzles and codes](https://huggingface.co/datasets/ncm-constraint-solving/ncm-constraint-solving) | Tokenized Samurai and 9×9 splits — `prefix_ids`, `target_ids`, `difficulties` — and the Stage 2 code files |
| [Checkpoints](https://huggingface.co/ncm-constraint-solving/ncm-constraint-solving) | Trained weights by approach: `ncm/samurai_vqvae/`, `ncm/generator/`, `ncm/probes/`, `ar/`, `mdlm/` |

The data can also be regenerated exactly, no download needed:
`scripts/generate_samurai_sudoku.py --n 16` (659k/35k/6k splits, seed 0).

## License

MIT — see [LICENSE](LICENSE).
