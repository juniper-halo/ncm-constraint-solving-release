# Final Samurai evaluation

All three runs evaluate the same 6,000 team-generated Samurai test puzzles in file order.

| Model | Solved | Solve rate | Result directory |
| --- | ---: | ---: | --- |
| NCM | 858 | 14.30% | [g07_run24_gpu_test](ncm/samurai16/g07_run24_gpu_test/) |
| MDLM | 400 | 6.67% | [gpu_v2_test](mdlm/samurai16/gpu_v2_test/) |
| AR | 0 | 0.00% | [gpu_v2_test](ar/samurai16/gpu_v2_test/) |

Each directory includes the summary, run metadata, per-board scores, predicted tokens, and verification results. Raw outputs are the primary comparison. Restoring the original clues raises NCM's solved count to 862; this is a separate postprocessing result.

Use MDLM's `gpu_v2_test/verification.json` for the current paired NCM versus MDLM comparison. NCM's saved `verification.json` retains a historical comparison against the older 399-solve MDLM run, not the final 400-solve rerun. The current difference is 7.63 percentage points, with 612 puzzles solved only by NCM and 154 only by MDLM.

The stopped local run at `ncm/samurai16/g07_run24_test/` is incomplete and is not part of these final results. Earlier tracked evaluation files elsewhere in this repository are development results.

Evaluation scripts are `scripts/evaluate_ncm_samurai16.py` and `scripts/evaluate_samurai_baselines.py`. Model checkpoints and puzzle data are stored separately on Hugging Face. See each run's metadata for the checkpoint, data fingerprints, and decoding settings. Predictions have shape `(6000, 1359)`.
