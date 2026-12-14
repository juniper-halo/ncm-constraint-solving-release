# Final Samurai evaluation

All three runs evaluate the same 6,000 team-generated Samurai test puzzles in file order.

| Model | Solved | Solve rate | Result directory |
| --- | ---: | ---: | --- |
| NCM | 924 | 15.40% | [g07_run24_gpu_test_final](ncm/samurai16/g07_run24_gpu_test_final/) |
| MDLM | 400 | 6.67% | [gpu_v2_test](mdlm/samurai16/gpu_v2_test/) |
| AR | 0 | 0.00% | [gpu_v2_test](ar/samurai16/gpu_v2_test/) |

Each directory includes the summary, run metadata, per-board scores, and predicted tokens. Raw outputs are the primary comparison. Restoring the original clues raises NCM's solved count to 927; this is a separate postprocessing result.

NCM's reported numbers come from the final g07 checkpoint, `ckpt_latest.pt` at step 50,000 with EMA weights. The earlier result at [g07_run24_gpu_test](ncm/samurai16/g07_run24_gpu_test/) used the step-33,300 checkpoint of the same run and is kept for comparison; it solved 858 puzzles (14.30%). Both evaluations use the same tokenizer (`24_v2-…-w30/model_epoch3.pt`, sha256 `c9e4399b…`), the same test file (sha256 `29de6b70…`) and the same decoding settings: soft decoding at temperature 3.75, bf16, batch 16.

Paired on the same 6,000 boards, the two checkpoints differ: 130 puzzles are solved only at step 50,000 and 64 only at step 33,300 (McNemar chi-square 21.8, p < 0.0001). The later checkpoint solves more boards but is slightly worse on the boards it fails, with 143.4 constraint violations per board against 124.1, and marginally lower cell accuracy and clue retention.

For the paired NCM versus MDLM comparison against the final checkpoint: the difference is 8.73 percentage points, with 661 puzzles solved only by NCM and 137 only by MDLM (263 solved by both). MDLM's `gpu_v2_test/verification.json` and NCM's `g07_run24_gpu_test/verification.json` both predate this rerun — the latter compares the step-33,300 checkpoint against the older 399-solve MDLM run, and the step-50,000 directory has no `verification.json` of its own.

Generation times are not comparable across these runs. The step-50,000 NCM evaluation ran on an H200 at 12.6 ms per puzzle; the step-33,300 evaluation measured 62.8 ms per puzzle, and the MDLM and AR runs were measured on an RTX 3090. Model size and architecture are identical across NCM checkpoints, so the difference is hardware, not the model.

The stopped local run at `ncm/samurai16/g07_run24_test/` is incomplete and is not part of these final results. Earlier tracked evaluation files elsewhere in this repository are development results.

Evaluation scripts are `scripts/evaluate_ncm_samurai16.py` and `scripts/evaluate_samurai_baselines.py`. Model checkpoints and puzzle data are stored separately on Hugging Face. See each run's metadata for the checkpoint, data fingerprints, and decoding settings. Predictions have shape `(6000, 1359)`.
