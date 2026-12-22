# Iteration 3.4 Report: Position-Token Repair on the 0.6B Model

**Date:** 2026-12-22
**Status:** Trained and evaluated on Colab Pro (`NVIDIA L4`). Two of three gates passed. Paused for approval before any 4B or GRPO work.
**Predecessor:** [iteration3_3c_report.md](iteration3_3c_report.md)

## 1. Verdict

**The position tokens are repaired, and the model now uses them for coordinates and distances. It still cannot answer direction questions, so the full gate set fails.**

| Gate | v3.3C 0.6B | v3.4 0.6B | Result |
| :--- | ---: | ---: | :--- |
| 1. Loss increase when positions are swapped, ScanNet val / held-out | +0.0435 / +0.1186 | **+0.1967 / +0.2668** | **Pass** |
| 2. Direction answers that say "directly in front" | 50 of 50 | 49 of 50 | **Fail** |
| 3. Distance error, real vs. shuffled answers, ScanNet val | 0.280 vs. 0.346 | **0.159 vs. 0.376** | **Pass** |
| 3. Distance error, real vs. shuffled answers, held-out | 0.325 vs. 0.347 | **0.136 vs. 0.357** | **Pass** |

- **Distance is now read from geometry.** Predicted and true distances correlate at 0.87 on both splits (v3.3C: 0.33 and 0.08).
- **Direction was never learned.** The model gets only 24% right on direction questions from its own training set. The tokens do hold the answer: a formula applied to their decoded coordinates is right 94% of the time on ScanNet val.
- **Do not scale to 4B yet.** Fix direction on the 0.6B model first (section 8).

![v3.3C vs. v3.4](results/v3_4_comparison.jpg)

## 2. What changed

**In plain English.** Each object's center and size go into the projector and one position token comes out. A small helper must read the center and size back from that token, and training is penalized when it cannot. Identical tokens cannot be read back as different places, so the projector has to keep them apart.

| Item | v3.3C 0.6B | v3.4 0.6B |
| :--- | :--- | :--- |
| Projector weights and optimizer state | `bf16` | `fp32`; tokens become `bf16` only when injected |
| Coordinate-recovery loss | None | `10 × MSE` on normalized `[cx, cy, cz, ex, ey, ez]`, in both stages |
| Helper | None | One linear layer (6,150 parameters), used in training only |

Everything else is the same: question files, crop features, learning rates, step counts, seed and data order. With the new options off, the trainer reproduces v3.3C's first-step loss exactly (2.8165).

**Why the helper's gain is capped.** A plain linear helper can satisfy the loss by amplifying tiny token differences. The capped version sees only the token's direction and has a fixed gain of 1.0, so the loss falls only if the tokens really differ.

## 3. Choosing the loss weight

Four Stage 1 pilots were compared on training scenes only. The rule was set in advance: spread of at least 0.45 (v3.1's level) and a language loss within 5% of the run without the coordinate loss.

| Pilot | Token spread | Language loss, last 100 steps | Coordinates recovered (R²) |
| :--- | ---: | ---: | ---: |
| `fp32` only, no coordinate loss | 0.166 | 0.684 | n/a |
| Linear helper, weight 1 | 0.332 | 0.652 | 0.975 |
| Capped helper, gain 2, weight 10 | 0.414 | 0.669 | 0.995 |
| **Capped helper, gain 1, weight 10 (chosen)** | **0.713** | 0.681 | 0.967 |

- **`fp32` alone does not stop the collapse.** The coordinate loss does the work.
- **A weight of 10 is outside the suggested 0.5 to 1.0.** The raw error is small (0.107 at the start, 0.003 at the end of Stage 1), so the weighted loss starts at 1.07 beside a language loss of 2.84 and ends far below it. The language loss did not suffer in any pilot.
- A gain-2, weight-1 pilot ran out of GPU memory while sharing the card and was not repeated.

## 4. Training

| Stage | Steps | v3.3C loss | v3.4 loss | v3.4 time | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (projector) | 375 | 2.8165 → 0.6917 | 2.8392 → 0.6614 | 662 s | 3.93 GB |
| Stage 2 (projector + QLoRA) | 1,000 | 2.9091 → 0.3309 | 2.5660 → **0.2826** | 2,695 s | 4.03 GB |

These are language losses only, so they are comparable.

| Position-token spread, ScanNet val | After Stage 1 | After Stage 2 |
| :--- | ---: | ---: |
| v3.3C 0.6B | 0.136 | 0.241 |
| v3.4 0.6B | **0.670** | **0.682** |

On held-out rooms the v3.4 spread is 0.724 and 0.761. Coordinates decode from the final tokens with R² 0.988 on ScanNet val and 0.976 on held-out rooms.

**GPU checks before training.** Weights and optimizer state stayed `fp32`, the coordinate loss reached only the position branch, and the checkpoint reload difference was 0.0.

## 5. Gate results

The pass rules are in [gates_v3_4.py](gates_v3_4.py) and were written before v3.4 was trained.

### Gate 1: position swap (pass)

| Loss increase when positions are swapped | ScanNet val (n=400) | Held-out 3DGS (n=80) |
| :--- | ---: | ---: |
| **All questions** | **+0.1967** (95% CI 0.160 to 0.234) | **+0.2668** (95% CI 0.163 to 0.379) |
| Grounding | +0.7665 | +1.1093 |
| Distance | +0.0558 | +0.0550 |
| Nearest | +0.0562 | +0.0443 |
| Direction | +0.0006 | -0.0216 |
| Color | +0.0091 | -0.0084 |

Most of the increase comes from grounding, because those answers state the object's coordinates. Direction does not react at all, which matches gate 2.

The stated coordinates are now good. When asked what an object is, v3.4 places it within 0.11 (ScanNet val) and 0.13 (held-out) of its true center on average. v3.3C was off by 0.66 and 0.58, no better than always answering the room's center (0.55 and 0.62).

### Gate 2: direction collapse (fail)

| Direction | True answers | v3.3C | v3.4 |
| :--- | ---: | ---: | ---: |
| Directly in front | 9 | 50 | 49 |
| Front-right | 12 | 0 | 1 |
| Directly to the left | 10 | 0 | 0 |
| Front-left | 8 | 0 | 0 |
| Directly to the right | 4 | 0 | 0 |
| Back-right | 3 | 0 | 0 |
| Back-left | 2 | 0 | 0 |
| Directly behind | 2 | 0 | 0 |

| Direction accuracy | ScanNet val (n=32) | Held-out 3DGS (n=18) |
| :--- | ---: | ---: |
| Exact, v3.3C → v3.4 | 25.00% → 25.00% | 5.56% → 5.56% |
| Within 45°, v3.3C → v3.4 | 53.12% → 53.12% | 66.67% → 61.11% |

One answer changed, and it was wrong. The gate required that no single direction exceed half of the answers.

### Gate 3: shuffled distances (pass)

| v3.4 distance error, normalized | ScanNet val (n=32) | Held-out 3DGS (n=22) |
| :--- | ---: | ---: |
| Answers as given | **0.1592** | **0.1358** |
| Same answers, shuffled between questions | 0.3760 | 0.3567 |
| Best possible constant answer | 0.2935 | 0.2863 |
| Correlation with the truth | 0.873 | 0.871 |

Shuffling never did as well in 10,000 tries on either split (p = 0.0001). v3.3C passed this test on ScanNet val (p = 0.011) but not on held-out rooms (p = 0.094).

## 6. Why direction still fails

[probe_direction_v3_4.py](probe_direction_v3_4.py) separates two explanations: the tokens lack the information, or the language model does not use it.

| Exact direction | Training sample | ScanNet val | Held-out 3DGS |
| :--- | ---: | ---: | ---: |
| Formula on coordinates decoded from the tokens | 94% (n=100) | 94% (n=32) | 89% (n=18) |
| v3.4's own answers | 24% (n=100) | 25% (n=32) | 6% (n=18) |

The information is there. The model fails even on questions it was trained on, so this is a learning problem and not a generalization problem.

**Likely reason, not yet tested.** Direction needs a calculation over three objects, and the answer format asks for the result first ("[2] is back-right ..."), with no room to work it out. "Directly in front" is the most common answer in training (2,159 of 8,144), so it is the safe guess.

## 7. Full comparison

Both models ran through the same evaluator (4-bit NF4 with LoRA). The v3.3C report scored merged `bf16` weights in vLLM, so its v3.3C numbers differ slightly. "Fixed / broken" counts questions newly right / newly wrong. The p-values are exact McNemar tests, not corrected for the number of metrics.

**Held-out real 3DGS**

| Metric | n | v3.3C 0.6B | v3.4 0.6B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 16.67% | 11.11% | -5.56 pp | 2 / 3 | 1.000 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 42.86% | 28.57% | -14.29 pp | 2 / 3 | 1.000 |
| Grounding, synonyms accepted | 18 | 27.78% | 11.11% | -16.67 pp | 2 / 5 | 0.453 |
| Distance within 0.25 norm | 22 | 59.09% | 81.82% | +22.73 pp | 7 / 2 | 0.180 |
| Distance within 0.5 raw | 22 | 68.18% | 100.00% | +31.82 pp | 7 / 0 | 0.016 |
| Distance within 1.0 raw | 22 | 95.45% | 100.00% | +4.55 pp | 1 / 0 | 1.000 |
| Nearest object | 14 | 64.29% | 57.14% | -7.15 pp | 2 / 3 | 1.000 |
| 8-octant exact | 18 | 5.56% | 5.56% | +0.00 pp | 0 / 0 | 1.000 |
| 8-octant within 45° | 18 | 66.67% | 61.11% | -5.56 pp | 0 / 1 | 1.000 |
| Color | 8 | 25.00% | 0.00% | -25.00 pp | 0 / 2 | 0.500 |
| Distance MAE, norm | 22 | 0.3251 | 0.1358 | -0.1893 | 95% CI -0.326 to -0.053 | |
| Distance MAE, raw | 22 | 0.3417 | 0.1203 | -0.2213 | 95% CI -0.357 to -0.093 | |
| Bearing MAE, deg | 18 | 63.9056 | 67.2167 | +3.3111 | 95% CI -1.367 to +8.694 | |

**Unseen ScanNet val**

| Metric | n | v3.3C 0.6B | v3.4 0.6B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 37.50% | 37.50% | +0.00 pp | 2 / 2 | 1.000 |
| Grounding: name the object | 20 | 50.00% | 45.00% | -5.00 pp | 0 / 1 | 1.000 |
| Grounding: find the ID | 12 | 16.67% | 25.00% | +8.33 pp | 2 / 1 | 1.000 |
| Grounding, synonyms accepted | 32 | 34.38% | 37.50% | +3.12 pp | 2 / 1 | 1.000 |
| Distance within 0.25 norm | 32 | 62.50% | 87.50% | +25.00 pp | 10 / 2 | 0.039 |
| Distance within 0.5 raw | 32 | 46.88% | 53.12% | +6.24 pp | 7 / 5 | 0.774 |
| Distance within 1.0 raw | 32 | 71.88% | 93.75% | +21.87 pp | 8 / 1 | 0.039 |
| Nearest object | 32 | 37.50% | 50.00% | +12.50 pp | 5 / 1 | 0.219 |
| 8-octant exact | 32 | 25.00% | 25.00% | +0.00 pp | 0 / 0 | 1.000 |
| 8-octant within 45° | 32 | 53.12% | 53.12% | +0.00 pp | 0 / 0 | 1.000 |
| Color | 32 | 28.12% | 43.75% | +15.63 pp | 6 / 1 | 0.125 |
| Distance MAE, norm | 32 | 0.2795 | 0.1592 | -0.1204 | 95% CI -0.211 to -0.037 | |
| Distance MAE, raw | 32 | 0.8639 | 0.5136 | -0.3504 | 95% CI -0.644 to -0.088 | |
| Bearing MAE, deg | 32 | 64.7688 | 62.6188 | -2.1500 | 95% CI -5.172 to +0.947 | |

- **Clear gains are all in distance:** both error measures on both splits, plus three of the six "within" thresholds.
- **Everything else is within noise.** That includes the drops in held-out grounding (3 to 2 of 18) and color (2 to 0 of 8).
- **Naming objects in real splats is unsolved.** "Name the object" is still 0 of 11, and swapping semantic tokens does not raise the held-out loss (0.8595 to 0.8507). The repair does not address this.
- **Orchard check (`appleB`, 6 ripe apples).** Both models still answer "Total 12: 4 ripe, 4 turning, 4 unripe". v3.4 also calls apple 0 "turning", which v3.3C got right.

Run safety: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `zero_leakage_verified = true`, `renders_2d_count = 4491` (the offline renders behind the opt-in crop features), peak evaluation VRAM 1.24 GB.

### Limits

- One run with one seed, and small counts per task (8 to 32 questions).
- The coordinate loss was tested with and without `fp32` held fixed, but not in `bf16`. Whether `fp32` is needed at all is unknown.
- Speed was not measured again. The helper is not used at inference, so v3.3C's 166 ms should carry over.

## 8. Recommended next step (needs approval)

Keep the repair and teach direction on the 0.6B model before scaling:

1. Change the direction answers so the model writes the three objects' coordinates and the bearing first, and the direction last. Plain Python can generate these from the known geometry.
2. Keep every other setting and the same three gates.
3. Move to Qwen3-4B, and then GRPO, only when gate 2 passes.

This is promising because v3.4 already states coordinates accurately, but it is untested.

## 9. Files

| File | Role |
| :--- | :--- |
| [native_3dgs_llm.py](native_3dgs_llm.py) | `CoordinateRecoveryHead`, `position_token_spread`, precision-aware projector loading |
| [run_train_v3_3a.py](run_train_v3_3a.py) | Trainer, now with `--projector_fp32`, `--lambda_coord`, `--coord_head`, `--coord_gain` |
| [gates_v3_4.py](gates_v3_4.py) | The three gates |
| [compare_v3_4.py](compare_v3_4.py) | Paired comparison and chart |
| [probe_direction_v3_4.py](probe_direction_v3_4.py) | Direction probe |
| [test_v3_4_gpu.py](test_v3_4_gpu.py) | Live GPU checks |
| [v3_4_eval_results.json](results/v3_4_eval_results.json) | All metrics, gates, pilots, training logs and per-question answers |

Checkpoint: `/content/checkpoints_v3_4/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_4_checkpoints/stage2_final/`.
