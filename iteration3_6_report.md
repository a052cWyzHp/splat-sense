# Iteration 3.6 Report: The Repaired Recipe on Qwen3-4B

**Date:** 2026-12-22
**Status:** Trained and evaluated on Colab Pro (`NVIDIA L4`). All three gates and both stricter checks pass. GRPO was not run and still needs approval.
**Predecessor:** [iteration3_5_report.md](iteration3_5_report.md)

## 1. Verdict

**The recipe that worked on the 0.6B model also works on `Qwen/Qwen3-4B`.** This is the first 4B model in the project that uses object positions. It gets 49 of the 50 locked direction questions right; the last 4B model (v3.3A) got 7.

| Gate | v3.3A 4B | v3.6 4B | Result |
| :--- | ---: | ---: | :--- |
| 1. Loss increase when positions are swapped, ScanNet val / held-out | 0.000 / -0.004 | +0.930 / +0.909 | **Pass** |
| 1b. Same, direction questions left out | 0.000 / -0.004 | +0.899 / +0.856 | **Pass** |
| 2. Most common direction answer | 26 of 50 | 11 of 50 | **Pass** |
| 2b. Directions beat shuffled answers (p-value) | 0.953 / 0.569 | 0.0001 / 0.0001 | **Pass** |
| 3. Distance error vs. shuffled, ScanNet val | 0.339 vs. 0.351 | 0.054 vs. 0.407 | **Pass** |
| 3. Distance error vs. shuffled, held-out | 0.592 vs. 0.618 | 0.142 vs. 0.342 | **Pass** |

v3.3A fails all of these gates.

**Still unsolved:**

- **Naming objects in the held-out 3DGS rooms:** 0 of 11 exact, the same as every earlier model in this comparison. Two of the 11 are "couch" for "sofa", which counts as right only when synonyms are accepted.
- **Color is still worse than in v3.2:** 12 of 32 on ScanNet val, against 20 of 32 (p = 0.021). The drop appeared in v3.3A and this recipe did not undo it.

![v3.3A, v3.5 and v3.6](results/v3_6_comparison.jpg)

## 2. What was run

Nothing new was invented here. The v3.5 recipe was applied to the larger model:

- `fp32` projector, so small position updates are not rounded away.
- A coordinate loss (weight 10), which makes each position token carry its object's coordinates.
- Direction answers that write coordinates, two headings and the bearing before the direction. Plain Python builds them from known geometry; no model wrote any training text.

Learning rates, seed and the 2D crop features match v3.3A.

| | Steps | First → final loss | Time | Peak VRAM | Coordinates read back from the tokens, ScanNet val |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 375 | 4.7024 → 0.6488 | 1,502 s | 6.39 GB | R² 0.972 |
| Stage 2 | 1,000 | 2.1446 → 0.1462 | 10,854 s | 8.75 GB | R² 0.988 |

**Interruption.** Colab replaced the machine at its 24-hour limit, minutes into Stage 2. Stage 1 was safe on Drive, but Stage 2 had no save yet and was restarted from step 0. The reported run is one uninterrupted 1,000-step run. The trainer can now save and resume (`--save_every`, `--resume_mirror`, `--resume`); on the 0.6B model, a resumed run ended with exactly the same weights as an uninterrupted one.

## 3. Gate details

The gates are unchanged from v3.5 ([gates_v3_5.py](gates_v3_5.py)). One check was added before the results existed: the 4B model must also rely on positions more than v3.3A does. It passes on both splits.

| Loss increase when positions are swapped | ScanNet val | Held-out 3DGS |
| :--- | ---: | ---: |
| Grounding | +1.811 | +1.923 |
| Direction | +1.028 | +1.092 |
| Nearest | +0.758 | +0.683 |
| Distance | +0.521 | +0.382 |
| Color | +0.005 | +0.063 |

Color questions do not depend on position, so a value near zero is correct there.

| 200 new direction questions on training rooms | Exact | Within 45° | Mean bearing error |
| :--- | ---: | ---: | ---: |
| v3.3A 4B | 29.5% | 63.5% | n/a |
| v3.5 0.6B | 90.0% | 100.0% | 3.9° |
| **v3.6 4B** | **94.0%** | **100.0%** | **3.0°** |

Always answering "directly in front" scores 31.5%.

**The one miss in 50** has the observer and the faced object at the same floor position as the model reads them, so the facing direction is undefined.

## 4. Held-out distance: one object causes all the misses

Held-out distance error was the main worry after v3.5. It fell from 0.592 (v3.3A) to 0.142. Almost all of what remains comes from one object that sits very low in `my_room`:

| Held-out distance questions, v3.6 | n | Mean error | Within 0.25 |
| :--- | ---: | ---: | ---: |
| Pairs that include the low object | 7 | 0.356 | 0 |
| All other pairs | 15 | 0.042 | 15 |

[probe_height_v3_6.py](probe_height_v3_6.py) compares the object's true height with what the token holds and what the model writes:

| Height of that object, normalized | Value |
| :--- | ---: |
| True | -0.84 |
| Decoded from its position token | -0.58 |
| Written by the model | -0.21 |

- **The token loses some of the height and the LLM loses more.** Other held-out tokens decode to within 0.02 of the true height, but the model still writes some of those heights too close to zero (0.22 for 0.46, for example).
- **Heights like this are rare in training:** 0.1% of training objects sit below -0.8. That is the likely cause, but it was not tested.
- Directions are unaffected because they use only the floor plan.

## 5. Full comparison

All models answered the same 240 locked questions through the same evaluator. "Fixed / broken" counts questions newly right / newly wrong. The p-values are exact McNemar tests, not corrected for the number of metrics.

### v3.3A 4B vs. v3.6 4B

**Held-out real 3DGS**

| Metric | n | v3.3A 4B | v3.6 4B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 22.22% | 16.67% | -5.55 pp | 0 / 1 | 1.000 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 57.14% | 42.86% | -14.28 pp | 0 / 1 | 1.000 |
| Grounding, synonyms accepted | 18 | 22.22% | 27.78% | +5.56 pp | 2 / 1 | 1.000 |
| Distance within 0.25 norm | 22 | 36.36% | 68.18% | +31.82 pp | 7 / 0 | 0.016 |
| Distance within 0.5 raw | 22 | 40.91% | 100.00% | +59.09 pp | 13 / 0 | 0.000 |
| Distance within 1.0 raw | 22 | 68.18% | 100.00% | +31.82 pp | 7 / 0 | 0.016 |
| Nearest object | 14 | 50.00% | 85.71% | +35.71 pp | 5 / 0 | 0.062 |
| 8-octant exact | 18 | 22.22% | 100.00% | +77.78 pp | 14 / 0 | 0.000 |
| 8-octant within 45° | 18 | 38.89% | 100.00% | +61.11 pp | 11 / 0 | 0.001 |
| Color | 8 | 12.50% | 12.50% | +0.00 pp | 0 / 0 | 1.000 |
| Distance MAE, norm | 22 | 0.5918 | 0.1422 | -0.4495 | 95% CI -0.595 to -0.311 | |
| Distance MAE, raw | 22 | 0.6254 | 0.1515 | -0.4739 | 95% CI -0.640 to -0.317 | |
| Bearing MAE, deg | 18 | 68.0056 | 1.2722 | -66.7333 | 95% CI -83.356 to -49.916 | |

**Unseen ScanNet val**

| Metric | n | v3.3A 4B | v3.6 4B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 50.00% | 50.00% | +0.00 pp | 4 / 4 | 1.000 |
| Grounding: name the object | 20 | 60.00% | 60.00% | +0.00 pp | 3 / 3 | 1.000 |
| Grounding: find the ID | 12 | 33.33% | 33.33% | +0.00 pp | 1 / 1 | 1.000 |
| Grounding, synonyms accepted | 32 | 46.88% | 46.88% | +0.00 pp | 4 / 4 | 1.000 |
| Distance within 0.25 norm | 32 | 43.75% | 100.00% | +56.25 pp | 18 / 0 | 0.000 |
| Distance within 0.5 raw | 32 | 34.38% | 96.88% | +62.50 pp | 21 / 1 | 0.000 |
| Distance within 1.0 raw | 32 | 53.12% | 100.00% | +46.88 pp | 15 / 0 | 0.000 |
| Nearest object | 32 | 40.62% | 75.00% | +34.38 pp | 13 / 2 | 0.007 |
| 8-octant exact | 32 | 9.38% | 96.88% | +87.50 pp | 28 / 0 | 0.000 |
| 8-octant within 45° | 32 | 65.62% | 96.88% | +31.26 pp | 11 / 1 | 0.006 |
| Color | 32 | 37.50% | 37.50% | +0.00 pp | 3 / 3 | 1.000 |
| Distance MAE, norm | 32 | 0.3391 | 0.0536 | -0.2856 | 95% CI -0.372 to -0.201 | |
| Distance MAE, raw | 32 | 1.0416 | 0.1670 | -0.8745 | 95% CI -1.174 to -0.599 | |
| Bearing MAE, deg | 32 | 64.3594 | 7.2031 | -57.1562 | 95% CI -73.159 to -39.125 | |

- **Significant on both splits:** direction and distance. Nearest object is significant on ScanNet val (p = 0.007) but not in the held-out rooms (p = 0.062).
- **No significant change:** grounding and color.

### v3.2 4B (reference model) vs. v3.6 4B

v3.2 uses no 2D crop features, so this comparison changes more than the recipe.

**Held-out real 3DGS**

| Metric | n | v3.2 4B | v3.6 4B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 5.56% | 16.67% | +11.11 pp | 3 / 1 | 0.625 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 14.29% | 42.86% | +28.57 pp | 3 / 1 | 0.625 |
| Grounding, synonyms accepted | 18 | 5.56% | 27.78% | +22.22 pp | 5 / 1 | 0.219 |
| Distance within 0.25 norm | 22 | 31.82% | 68.18% | +36.36 pp | 8 / 0 | 0.008 |
| Distance within 0.5 raw | 22 | 68.18% | 100.00% | +31.82 pp | 7 / 0 | 0.016 |
| Distance within 1.0 raw | 22 | 86.36% | 100.00% | +13.64 pp | 3 / 0 | 0.250 |
| Nearest object | 14 | 35.71% | 85.71% | +50.00 pp | 8 / 1 | 0.039 |
| 8-octant exact | 18 | 5.56% | 100.00% | +94.44 pp | 17 / 0 | 0.000 |
| 8-octant within 45° | 18 | 66.67% | 100.00% | +33.33 pp | 6 / 0 | 0.031 |
| Color | 8 | 37.50% | 12.50% | -25.00 pp | 0 / 2 | 0.500 |
| Distance MAE, norm | 22 | 0.4833 | 0.1422 | -0.3411 | 95% CI -0.440 to -0.247 | |
| Distance MAE, raw | 22 | 0.4991 | 0.1515 | -0.3476 | 95% CI -0.463 to -0.243 | |
| Bearing MAE, deg | 18 | 66.3111 | 1.2722 | -65.0389 | 95% CI -83.361 to -48.822 | |

**Unseen ScanNet val**

| Metric | n | v3.2 4B | v3.6 4B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 40.62% | 50.00% | +9.38 pp | 9 / 6 | 0.607 |
| Grounding: name the object | 20 | 50.00% | 60.00% | +10.00 pp | 7 / 5 | 0.774 |
| Grounding: find the ID | 12 | 25.00% | 33.33% | +8.33 pp | 2 / 1 | 1.000 |
| Grounding, synonyms accepted | 32 | 37.50% | 46.88% | +9.38 pp | 8 / 5 | 0.581 |
| Distance within 0.25 norm | 32 | 59.38% | 100.00% | +40.62 pp | 13 / 0 | 0.000 |
| Distance within 0.5 raw | 32 | 46.88% | 96.88% | +50.00 pp | 16 / 0 | 0.000 |
| Distance within 1.0 raw | 32 | 59.38% | 100.00% | +40.62 pp | 13 / 0 | 0.000 |
| Nearest object | 32 | 25.00% | 75.00% | +50.00 pp | 17 / 1 | 0.000 |
| 8-octant exact | 32 | 25.00% | 96.88% | +71.88 pp | 23 / 0 | 0.000 |
| 8-octant within 45° | 32 | 53.12% | 96.88% | +43.76 pp | 15 / 1 | 0.001 |
| Color | 32 | 62.50% | 37.50% | -25.00 pp | 1 / 9 | 0.021 |
| Distance MAE, norm | 32 | 0.2711 | 0.0536 | -0.2175 | 95% CI -0.304 to -0.140 | |
| Distance MAE, raw | 32 | 0.8833 | 0.1670 | -0.7163 | 95% CI -0.998 to -0.469 | |
| Bearing MAE, deg | 32 | 62.8594 | 7.2031 | -55.6562 | 95% CI -72.669 to -37.197 | |

### v3.5 0.6B vs. v3.6 4B

**Held-out real 3DGS**

| Metric | n | v3.5 0.6B | v3.6 4B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 5.56% | 16.67% | +11.11 pp | 2 / 0 | 0.500 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 14.29% | 42.86% | +28.57 pp | 2 / 0 | 0.500 |
| Grounding, synonyms accepted | 18 | 16.67% | 27.78% | +11.11 pp | 2 / 0 | 0.500 |
| Distance within 0.25 norm | 22 | 63.64% | 68.18% | +4.54 pp | 4 / 3 | 1.000 |
| Distance within 0.5 raw | 22 | 100.00% | 100.00% | +0.00 pp | 0 / 0 | 1.000 |
| Distance within 1.0 raw | 22 | 100.00% | 100.00% | +0.00 pp | 0 / 0 | 1.000 |
| Nearest object | 14 | 50.00% | 85.71% | +35.71 pp | 6 / 1 | 0.125 |
| 8-octant exact | 18 | 88.89% | 100.00% | +11.11 pp | 2 / 0 | 0.500 |
| 8-octant within 45° | 18 | 100.00% | 100.00% | +0.00 pp | 0 / 0 | 1.000 |
| Color | 8 | 12.50% | 12.50% | +0.00 pp | 0 / 0 | 1.000 |
| Distance MAE, norm | 22 | 0.1746 | 0.1422 | -0.0324 | 95% CI -0.115 to +0.041 | |
| Distance MAE, raw | 22 | 0.1544 | 0.1515 | -0.0029 | 95% CI -0.066 to +0.058 | |
| Bearing MAE, deg | 18 | 5.7611 | 1.2722 | -4.4889 | 95% CI -9.067 to -1.467 | |

**Unseen ScanNet val**

| Metric | n | v3.5 0.6B | v3.6 4B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 34.38% | 50.00% | +15.62 pp | 7 / 2 | 0.180 |
| Grounding: name the object | 20 | 45.00% | 60.00% | +15.00 pp | 5 / 2 | 0.453 |
| Grounding: find the ID | 12 | 16.67% | 33.33% | +16.66 pp | 2 / 0 | 0.500 |
| Grounding, synonyms accepted | 32 | 34.38% | 46.88% | +12.50 pp | 6 / 2 | 0.289 |
| Distance within 0.25 norm | 32 | 90.62% | 100.00% | +9.38 pp | 3 / 0 | 0.250 |
| Distance within 0.5 raw | 32 | 71.88% | 96.88% | +25.00 pp | 9 / 1 | 0.021 |
| Distance within 1.0 raw | 32 | 100.00% | 100.00% | +0.00 pp | 0 / 0 | 1.000 |
| Nearest object | 32 | 56.25% | 75.00% | +18.75 pp | 10 / 4 | 0.180 |
| 8-octant exact | 32 | 87.50% | 96.88% | +9.38 pp | 3 / 0 | 0.250 |
| 8-octant within 45° | 32 | 93.75% | 96.88% | +3.13 pp | 1 / 0 | 1.000 |
| Color | 32 | 34.38% | 37.50% | +3.12 pp | 5 / 4 | 1.000 |
| Distance MAE, norm | 32 | 0.1094 | 0.0536 | -0.0558 | 95% CI -0.091 to -0.023 | |
| Distance MAE, raw | 32 | 0.3259 | 0.1670 | -0.1588 | 95% CI -0.267 to -0.055 | |
| Bearing MAE, deg | 32 | 8.1531 | 7.2031 | -0.9500 | 95% CI -8.144 to +6.681 | |

The larger model is clearly better at ScanNet distance and at held-out bearing error. Its other gains are not significant on this many questions.

| Median answer time, slow evaluator, ScanNet val | v3.3A 4B | v3.6 4B |
| :--- | ---: | ---: |
| Direction | 3.8 s | 15.8 s |
| Distance | 3.9 s | 3.7 s |

This evaluator runs one question at a time without vLLM, and v3.6 shared the GPU with two other checks while it ran. Speed under vLLM was not measured for v3.6.

Run safety: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `zero_leakage_verified = true` (none of the 258 training rooms is in either evaluation split), `renders_2d_count = 4197` (offline renders behind the opt-in crop features), peak evaluation VRAM 4.43 GB.

### Limits

- One run with one seed, and 50 locked direction questions. The held-out 3DGS result covers two rooms with 4 objects each.
- **The orchard check was skipped.** `appleB.ply` was only on the old Colab machine. No gate uses it.

## 6. Recommended next step (needs approval)

**Work on color and object naming before GRPO.** GRPO's rewards score geometry, and geometry is now the strongest part of the model, so another GRPO run has little left to gain.

1. Find out why color dropped after v3.2, using the 0.6B model because it trains faster. The 2D crop feature is the first suspect, since the drop appeared when it was added.
2. Add training rooms with shifted or stretched heights, to test the explanation in section 4.

If GRPO is rerun anyway, raise its answer limit first: the default of 56 tokens cuts off the longer direction answers.

## 7. Files

| File | Role |
| :--- | :--- |
| [run_train_v3_3a.py](run_train_v3_3a.py) | Trainer, now with save and resume |
| [compare_v3_6.py](compare_v3_6.py) | Gates, paired comparisons and chart |
| [probe_height_v3_6.py](probe_height_v3_6.py) | Decodes object coordinates from the position tokens |
| [v3_6_eval_results.json](results/v3_6_eval_results.json) | All metrics, gates and per-question answers |

Checkpoint: `/content/drive/MyDrive/spatial_3dgs_v3_6_checkpoints/stage2_final/`. Evaluate it with `--max_new_tokens 180`.
