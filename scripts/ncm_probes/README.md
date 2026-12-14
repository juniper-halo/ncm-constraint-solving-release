# NCM probes: is coarse-to-fine planning on Sudoku?

Four probes of the NCM tokenizer and generator, run on the authors' released 9x9 hard checkpoints
(`hazyresearch/ncm-checkpoints`, `sudoku/hard`) and cross-checked on our own models. Results are in the
HF model repo under `ncm/probes/` (see below).

| Script | Question | Needs a generator |
| --- | --- | --- |
| `det_order.py` | At which tokenizer level does each cell's digit lock in, and does that order follow constraint-propagation difficulty? | no |
| `plan_steering.py` | On puzzles with several solutions, does giving solution A's codes for levels 0..k-1 make the generator output A? | yes |
| `reveal_baseline.py` | Same question, revealing r of A's cells as extra clues instead (bits per commitment vs codes). Imports `make_multi` from `plan_steering.py`. | yes |
| `revision_test.py` | (A) per-level right/wrong transitions in free generation vs the tokenizer's prefix decode of the true solution; (B) codes of a corrupted board (row swaps of blank cells) given for levels 0..k-1: does the generator return the true solution? | yes |

Multi-solution puzzles are rebuilt deterministically from the test set (`random.Random(board index)`), so
`plan_steering.py` and `reveal_baseline.py` see identical puzzles. All generation is greedy.

## Commands as run

9x9 generator probes (A100 VM). `$D` holds the upstream code and data (`src/`, `artifacts/sudoku/hard/`,
`data/sudoku/hard/`); our checkpoints are read too (`ck["args"]`), upstream ones via the `config.yaml` next to them.

```bash
export PYTHONPATH=$D/src
A="--repo $D --tokenizer $D/artifacts/sudoku/hard --ckpt $D/artifacts/sudoku/hard/generator.pt --test-dir $D/data/sudoku/hard --n 1000"
python -u plan_steering.py   $A --out steer_upstream.json    > steer_upstream.log
python -u reveal_baseline.py $A --out reveal_upstream.json   > reveal_upstream.log
python -u revision_test.py   $A --swaps 1 4 --out revision_upstream.json > revision_upstream.log
```

The r9 cross-check uses the same arguments with `--ckpt results/gen9ref/r9_adamw_c0802_50k/ckpt_latest.pt`
(step 50000), writing `steer_r9.json` and `reveal_r9.json`.

Determination order (tokenizer only, Campus Cluster):

```bash
export PYTHONPATH=<repo>/src
python -u det_order.py --kind paper9 --tokenizer <upstream>/artifacts/sudoku/hard/tokenizer.pt \
  --data <upstream>/data/sudoku/hard --ncm-root <repo>/third_party/ncm --max-boards 2000 --out paper9.json
python -u det_order.py --kind samurai \
  --tokenizer results/samurai_vqvae/n16/24_v2-enc1-cb32-k12-emeans-lsup2-from23ep1-w30/model_epoch3.pt \
  --data data/samurai_sudoku_v2/samurai_16_test.pt --max-boards 1000 --out samurai24.json
```

## Results (HF model repo `ncm-constraint-solving/ncm-constraint-solving`)

- `ncm/probes/paper9_hard/`: `steer_upstream`, `reveal_upstream`, `revision_upstream`, `steer_r9`
  (`.json` + `.log`), `reveal_r9.json`, `det_order_paper9` (`.json`, `.log`, `.npz`).
- `ncm/probes/samurai24/`: `det_order_samurai24` (`.json`, `.log`, `.npz`).
