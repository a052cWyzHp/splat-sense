# Iteration 3.5 Report: Direction Answers That Show Their Working (0.6B)

**Date:** 2026-12-22
**Status:** Trained and evaluated on Colab Pro (`NVIDIA L4`). All three gates pass, and so do two stricter checks. Paused for approval before any 4B or GRPO work.
**Predecessor:** [iteration3_4_report.md](iteration3_4_report.md)

## 1. Verdict

**The direction collapse is fixed on the 0.6B model.** Writing out the working before the answer took exact direction accuracy from 25% to 88% on unseen ScanNet rooms and from 6% to 89% on the held-out 3DGS rooms.

| Gate | v3.4 0.6B | v3.5 0.6B | Result |
| :--- | ---: | ---: | :--- |
| 1. Loss increase when positions are swapped, ScanNet val / held-out | +0.197 / +0.267 | +0.639 / +0.705 | **Pass** |
| 1b. Same, direction questions left out | +0.258 / +0.350 | +0.507 / +0.542 | **Pass** |
| 2. Most common direction answer | 49 of 50 | 10 of 50 | **Pass** |
| 2b. Directions beat shuffled answers (p-value) | 1.000 / 0.948 | 0.0001 / 0.0001 | **Pass** |
| 3. Distance error vs. shuffled, ScanNet val | 0.159 vs. 0.376 | 0.109 vs. 0.396 | **Pass** |
| 3. Distance error vs. shuffled, held-out | 0.136 vs. 0.357 | 0.175 vs. 0.390 | **Pass** |

**Costs:**

- **Distance error on the held-out rooms rose** from 0.136 to 0.175 (95% CI of the change: +0.013 to +0.066). It fell on ScanNet val, from 0.159 to 0.109.
- **Direction answers take about 4.4 times as long** to generate, because they are longer.

![v3.4 vs. v3.5](results/v3_5_comparison.jpg)

## 2. What changed

**In plain English.** The question goes in as before. The model now writes the three objects' coordinates, then which way each line points, then the turn angle, and only then the direction word. v3.4 had to name the direction first, with no room to work it out, so it always guessed the most common one.

| Format | Correct answer to "If I stand at [3] facing [1], where is [2] relative to me?" |
| :--- | :--- |
| v3.4 | [2] (air conditioner) is directly to the right (3 o'clock, bearing +86.2 deg). |
| v3.5 | [3] at (-0.31, 0.35), [1] at (0.73, 0.22), [2] at (-0.36, -0.60). Facing (1.04, -0.13) heading -7 deg. Target (-0.05, -0.95) heading -93 deg. Bearing 86 deg, 3 o'clock: [2] (air conditioner) is directly to the right. |

- [worked_directions_v3_5.py](worked_directions_v3_5.py) builds the text from known geometry in plain Python. No model wrote any training text.
- Only the 8,144 direction answers in Stage 2 changed. Their questions, all other tasks, and every v3.4 setting stayed the same.
- Stage 1 has no direction questions, so v3.4's Stage 1 projector was reused.

## 3. The headings are the step that matters

Two formats were trained side by side. The choice used 200 new direction questions about training rooms, on object triples never asked in training. The locked splits were not used.

| New questions on training rooms (n=200) | Exact | Within 45° | Mean bearing error |
| :--- | ---: | ---: | ---: |
| v3.4 (direction first) | 31.5% | 70.0% | n/a |
| Short: coordinates, bearing, direction | 31.5% | 70.5% | 54.3° |
| **Steps: coordinates, headings, bearing, direction** | **90.0%** | **100.0%** | **3.9°** |

Always answering "directly in front" scores 31.5%.

The short format is the one first proposed in the v3.4 report, and **it failed completely**. It wrote coordinates to within 0.02, then gave "directly in front" for all 200 questions. Seeing the coordinates is not enough: this model cannot jump from three points to an angle in one step. It can when each step is small.

The rule was set in advance: higher exact accuracy wins, and the short format wins if the two are within 3 points.

## 4. Training

| Stage 2, 1,000 steps | Final loss | Time | Peak VRAM | Token spread, ScanNet val |
| :--- | ---: | ---: | ---: | ---: |
| v3.4 | 0.2826 | 2,695 s | 4.03 GB | 0.682 |
| v3.5 short | 0.2360 | 4,261 s | 4.85 GB | 0.689 |
| **v3.5 steps** | 0.1897 | 4,584 s | 5.48 GB | 0.680 |

The losses are not comparable across rows, because the answers differ. The v3.5 times are long because both runs shared one GPU.

## 5. Gate results

Gates 1 to 3 are unchanged from v3.4 ([gates_v3_4.py](gates_v3_4.py)). Two checks were added in [gates_v3_5.py](gates_v3_5.py) before training:

- **1b:** v3.5's direction answers contain coordinates, so swapping positions raises their loss almost by construction. This check leaves them out.
- **2b:** random but varied directions would pass gate 2. This check requires the directions to be right more often than shuffled ones.

| Loss increase when positions are swapped | ScanNet val | Held-out 3DGS |
| :--- | ---: | ---: |
| Grounding | +1.520 | +1.778 |
| Direction | +1.061 | +1.265 |
| Nearest | +0.117 | +0.087 |
| Distance | +0.102 | +0.029 |
| Color | -0.003 | -0.029 |

| Direction | True answers | v3.4 | v3.5 |
| :--- | ---: | ---: | ---: |
| Front-right | 12 | 1 | 9 |
| Directly to the left | 10 | 0 | 10 |
| Directly in front | 9 | 49 | 10 |
| Front-left | 8 | 0 | 8 |
| Directly to the right | 4 | 0 | 6 |
| Back-right | 3 | 0 | 4 |
| Back-left | 2 | 0 | 2 |
| Directly behind | 2 | 0 | 1 |

v3.5 is now about as accurate as the formula applied to v3.4's position tokens (94% on ScanNet val, 89% held-out).

**The 6 misses out of 50:**

- **Four are close calls.** The true bearing is within 8° of the line between two directions, and the answer is the direction next door.
- **Two involve objects almost on top of each other** in the floor plan (about 0.02 apart as the model reads them), where a tiny coordinate error swings the heading.

## 6. Full comparison

Both models ran through the same evaluator on the same 240 locked questions. "Fixed / broken" counts questions newly right / newly wrong. The p-values are exact McNemar tests, not corrected for the number of metrics.

**Held-out real 3DGS**

| Metric | n | v3.4 0.6B | v3.5 0.6B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 11.11% | 5.56% | -5.55 pp | 0 / 1 | 1.000 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 28.57% | 14.29% | -14.28 pp | 0 / 1 | 1.000 |
| Grounding, synonyms accepted | 18 | 11.11% | 16.67% | +5.56 pp | 2 / 1 | 1.000 |
| Distance within 0.25 norm | 22 | 81.82% | 63.64% | -18.18 pp | 0 / 4 | 0.125 |
| Distance within 0.5 raw | 22 | 100.00% | 100.00% | +0.00 pp | 0 / 0 | 1.000 |
| Distance within 1.0 raw | 22 | 100.00% | 100.00% | +0.00 pp | 0 / 0 | 1.000 |
| Nearest object | 14 | 57.14% | 50.00% | -7.14 pp | 1 / 2 | 1.000 |
| 8-octant exact | 18 | 5.56% | 88.89% | +83.33 pp | 15 / 0 | 0.000 |
| 8-octant within 45° | 18 | 61.11% | 100.00% | +38.89 pp | 7 / 0 | 0.016 |
| Color | 8 | 0.00% | 12.50% | +12.50 pp | 1 / 0 | 1.000 |
| Distance MAE, norm | 22 | 0.1358 | 0.1746 | +0.0388 | 95% CI +0.013 to +0.066 | |
| Distance MAE, raw | 22 | 0.1203 | 0.1544 | +0.0341 | 95% CI +0.011 to +0.057 | |
| Bearing MAE, deg | 18 | 67.2167 | 5.7611 | -61.4556 | 95% CI -76.423 to -46.855 | |

**Unseen ScanNet val**

| Metric | n | v3.4 0.6B | v3.5 0.6B | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 37.50% | 34.38% | -3.12 pp | 1 / 2 | 1.000 |
| Grounding: name the object | 20 | 45.00% | 45.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 12 | 25.00% | 16.67% | -8.33 pp | 1 / 2 | 1.000 |
| Grounding, synonyms accepted | 32 | 37.50% | 34.38% | -3.12 pp | 1 / 2 | 1.000 |
| Distance within 0.25 norm | 32 | 87.50% | 90.62% | +3.12 pp | 4 / 3 | 1.000 |
| Distance within 0.5 raw | 32 | 53.12% | 71.88% | +18.76 pp | 9 / 3 | 0.146 |
| Distance within 1.0 raw | 32 | 93.75% | 100.00% | +6.25 pp | 2 / 0 | 0.500 |
| Nearest object | 32 | 50.00% | 56.25% | +6.25 pp | 8 / 6 | 0.790 |
| 8-octant exact | 32 | 25.00% | 87.50% | +62.50 pp | 20 / 0 | 0.000 |
| 8-octant within 45° | 32 | 53.12% | 93.75% | +40.63 pp | 14 / 1 | 0.001 |
| Color | 32 | 43.75% | 34.38% | -9.37 pp | 1 / 4 | 0.375 |
| Distance MAE, norm | 32 | 0.1592 | 0.1094 | -0.0498 | 95% CI -0.092 to -0.007 | |
| Distance MAE, raw | 32 | 0.5136 | 0.3259 | -0.1877 | 95% CI -0.325 to -0.055 | |
| Bearing MAE, deg | 32 | 62.6188 | 8.1531 | -54.4656 | 95% CI -68.000 to -40.447 | |

- **Direction:** 35 questions fixed and none broken on exact accuracy.
- **Distance is mixed.** It improved on ScanNet val and got worse on the held-out rooms, where v3.5 now guesses too short by 0.15 on average (v3.4: 0.08). Direction answers now make up 61% of the answer tokens in training. That may be the cause, but it was not tested.
- **Everything else is within noise**, including the drop in ScanNet color (14 to 11 of 32).
- **Naming objects in real splats is still unsolved:** 0 of 11.
- **Orchard check (`appleB`, 6 ripe apples).** v3.5 gets the total right (6) but still answers "2 ripe, 2 turning, 2 unripe". It now gets apple 0 right and apple 5 wrong.

| Median answer time, slow evaluator, ScanNet val | v3.4 | v3.5 |
| :--- | ---: | ---: |
| Direction | 3.0 s | 13.4 s |
| Distance | 3.2 s | 3.1 s |

This evaluator runs one question at a time without vLLM. Speed under vLLM was not measured for v3.5.

Run safety: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `zero_leakage_verified = true`, `renders_2d_count = 4491` (the offline renders behind the opt-in crop features), peak evaluation VRAM 1.24 GB.

### Limits

- One run with one seed, and 50 locked direction questions. The held-out 3DGS result covers two rooms with 4 objects each.
- The 200 selection questions use training rooms, so they test new questions and not new rooms.

## 7. Recommended next step (needs approval)

Apply the same recipe to `Qwen/Qwen3-4B`: `fp32` projector, coordinate loss, and the "steps" direction answers. Then rerun all the gates, and watch held-out distance closely. Rerun GRPO only if the 4B model passes.

## 8. Files

| File | Role |
| :--- | :--- |
| [worked_directions_v3_5.py](worked_directions_v3_5.py) | Builds the new direction answers and the 200 selection questions |
| [dev_check_v3_5.py](dev_check_v3_5.py) | Scores a checkpoint on the selection questions, step by step |
| [gates_v3_5.py](gates_v3_5.py) | The three gates plus the two stricter checks |
| [compare_v3_5.py](compare_v3_5.py) | Paired comparison and chart |
| [v3_5_eval_results.json](results/v3_5_eval_results.json) | All metrics, gates, both pilots and per-question answers |

Checkpoint: `/content/v35_pilots/steps/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_5_checkpoints/stage2_final/`. Evaluate it with `--max_new_tokens 180`.
