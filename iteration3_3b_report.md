# Iteration 3.3B Report: GRPO with Deterministic Spatial Rewards

**Date:** 2026-12-22
**Status:** Trained and evaluated on Colab Pro (`NVIDIA L4`)
**Predecessor:** [iteration3_3a_report.md](iteration3_3a_report.md)

## 1. Verdict

GRPO lowered distance error, but it did not teach the model to use 3D positions.

- **Held-out distance error fell by a third** (normalized 0.5918 to 0.3974, 95% CI of the change -0.282 to -0.108). On ScanNet val it went from 0.3391 to 0.2897, which is within noise.
- **The gain comes from a better typical guess.** The average answer moved from about 0.58 to 0.82, closer to the held-out average of 1.17. Handing GRPO's held-out answers to random questions gives the same error (0.3987 vs. 0.3974).
- **Nearest-object and grounding scores did not change** on either split.
- **Direction collapsed to one answer.** The model now says "directly in front" to all 50 direction questions.
- **The position token is still ignored.** Swapping positions between objects leaves the answer loss unchanged.

The target of this phase was to stop average-guessing. That was not achieved, and the cause is upstream of the reward: the model cannot be rewarded into using an input it does not read.

## 2. Starting checkpoint

GRPO started from **v3.3A**. The rule for this run was to use v3.3A if it beat v3.2 on held-out grounding, and it did (22.22% vs. 5.56%, or 4 vs. 1 of 18). That lead is not statistically significant, and v3.2 was better on distance and color at the start.

## 3. Setup

**What GRPO does.** For each training question the model writes four answers, and plain Python code scores them against the known geometry. Training then makes the above-average answers more likely and the below-average ones less likely.

| Reward | Value |
| :--- | :--- |
| Format | 0.2 for the exact answer structure with the right object IDs. A broken format scores 0 in total. |
| Distance | `0.15 / (0.15 + error)`, plus 0.5 when the error is at most 0.15 normalized units |
| Direction | 1.0 exact octant, 0.5 neighboring octant, 0 otherwise |
| Nearest, grounding | 1.0 for the correct answer, 0 otherwise |

| Setting | Value |
| :--- | :--- |
| Steps / questions per step / answers per question | 300 / 8 (2 per task) / 4 |
| Sampling | Temperature 1.0, at most 56 new tokens |
| Learning rates | LoRA 2e-5, projector 5e-5 (projector held in `fp32`) |
| Time / peak VRAM | 3,101.8 s / 4.95 GB |
| Training data | Stage 2 training questions only; `zero_leakage_verified = true` |

There is no penalty for drifting away from the starting model. 1,791 "Which object ID is the chair?" questions were dropped because the scene held several objects with that label. No human labels and no LLM-written text were used.

**GPU checks before training.** All 28,464 reference answers earned the full reward. Gradients were non-zero for LoRA (0.320), the semantic projector (0.060) and the position projector (0.008). One update raised the rewarded answers, and the projector reload difference was 0.0.

## 4. Training behavior

Average task reward on 192 held-back training questions, answered greedily (48 per task):

| Step | Distance | Direction | Nearest | Grounding |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.455 | 0.438 | 0.458 | 0.896 |
| 100 | 0.442 | 0.323 | 0.521 | 0.896 |
| 200 | 0.441 | 0.479 | 0.375 | 0.833 |
| 300 | 0.454 | 0.490 | 0.458 | 0.854 |

There is no upward trend. The reward on *sampled* distance answers rose from 0.44 to 0.56, but greedy answers did not improve, so the model mostly became less varied. The final step was fixed as the reported model in advance.

## 5. SFT vs. SFT+GRPO on the same questions

"Fixed / broken" counts the questions GRPO newly got right / newly got wrong. The p-values are exact McNemar tests, not corrected for the number of metrics.

![SFT vs. SFT+GRPO](results/v3_3b_comparison.jpg)

**Held-out real 3DGS**

| Metric | n | SFT (v3.3A) | SFT + GRPO (v3.3B) | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 22.22% | 22.22% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 57.14% | 57.14% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding, synonyms accepted | 18 | 22.22% | 22.22% | +0.00 pp | 0 / 0 | 1.000 |
| Distance within 0.25 norm | 22 | 36.36% | 36.36% | +0.00 pp | 1 / 1 | 1.000 |
| Distance within 0.5 raw | 22 | 40.91% | 68.18% | +27.27 pp | 6 / 0 | 0.031 |
| Distance within 1.0 raw | 22 | 68.18% | 95.45% | +27.27 pp | 6 / 0 | 0.031 |
| Nearest object | 14 | 50.00% | 50.00% | +0.00 pp | 2 / 2 | 1.000 |
| 8-octant exact | 18 | 22.22% | 5.56% | -16.66 pp | 1 / 4 | 0.375 |
| 8-octant within 45° | 18 | 38.89% | 66.67% | +27.78 pp | 5 / 0 | 0.062 |
| Color | 8 | 12.50% | 12.50% | +0.00 pp | 0 / 0 | 1.000 |
| Distance MAE, norm | 22 | 0.5918 | 0.3974 | -0.1943 | 95% CI -0.282 to -0.108 | |
| Distance MAE, raw | 22 | 0.6254 | 0.4193 | -0.2061 | 95% CI -0.301 to -0.111 | |
| Bearing MAE, deg | 18 | 68.0056 | 66.5778 | -1.4278 | 95% CI -16.395 to +14.045 | |

**Unseen ScanNet val**

| Metric | n | SFT (v3.3A) | SFT + GRPO (v3.3B) | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 50.00% | 50.00% | +0.00 pp | 2 / 2 | 1.000 |
| Grounding: name the object | 20 | 60.00% | 65.00% | +5.00 pp | 2 / 1 | 1.000 |
| Grounding: find the ID | 12 | 33.33% | 25.00% | -8.33 pp | 0 / 1 | 1.000 |
| Grounding, synonyms accepted | 32 | 46.88% | 50.00% | +3.12 pp | 2 / 1 | 1.000 |
| Distance within 0.25 norm | 32 | 43.75% | 59.38% | +15.63 pp | 7 / 2 | 0.180 |
| Distance within 0.5 raw | 32 | 34.38% | 34.38% | +0.00 pp | 6 / 6 | 1.000 |
| Distance within 1.0 raw | 32 | 53.12% | 65.62% | +12.50 pp | 6 / 2 | 0.289 |
| Nearest object | 32 | 40.62% | 40.62% | +0.00 pp | 3 / 3 | 1.000 |
| 8-octant exact | 32 | 9.38% | 25.00% | +15.62 pp | 5 / 0 | 0.062 |
| 8-octant within 45° | 32 | 65.62% | 53.12% | -12.50 pp | 3 / 7 | 0.344 |
| Color | 32 | 37.50% | 31.25% | -6.25 pp | 0 / 2 | 0.500 |
| Distance MAE, norm | 32 | 0.3391 | 0.2897 | -0.0494 | 95% CI -0.119 to +0.024 | |
| Distance MAE, raw | 32 | 1.0416 | 0.9547 | -0.0869 | 95% CI -0.323 to +0.153 | |
| Bearing MAE, deg | 32 | 64.3594 | 60.9125 | -3.4469 | 95% CI -12.610 to +5.707 | |

Run safety: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `renders_2d_count = 4491` (the offline renders behind the v3.3A crops), peak evaluation VRAM 4.44 GB. Answers on the unseen orchard (`appleB`) did not change from v3.3A.

### v3.2, v3.3A and v3.3B together

| Metric | Held-out v3.2 | Held-out v3.3A | Held-out v3.3B | ScanNet v3.2 | ScanNet v3.3A | ScanNet v3.3B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 5.56% | 22.22% | 22.22% | 40.62% | 50.00% | 50.00% |
| Distance MAE, norm | 0.4833 | 0.5918 | 0.3974 | 0.2711 | 0.3391 | 0.2897 |
| Distance MAE, raw | 0.4991 | 0.6254 | 0.4193 | 0.8833 | 1.0416 | 0.9547 |
| Nearest | 35.71% | 50.00% | 50.00% | 25.00% | 40.62% | 40.62% |
| 8-octant exact | 5.56% | 22.22% | 5.56% | 25.00% | 9.38% | 25.00% |
| 8-octant within 45° | 66.67% | 38.89% | 66.67% | 53.12% | 65.62% | 53.12% |
| Color | 37.50% | 12.50% | 12.50% | 62.50% | 37.50% | 31.25% |

Among these three, v3.3B has the best held-out distance and shares the best grounding and nearest scores. v3.2 is still clearly best at color. The v3.2 and v3.3B direction scores are identical because both always answer "directly in front".

## 6. Is the distance gain real spatial reasoning?

| Distance error, normalized | Held-out v3.3A | Held-out v3.3B | ScanNet v3.3A | ScanNet v3.3B |
| :--- | ---: | ---: | ---: | ---: |
| Answers as given | 0.5918 | 0.3974 | 0.3391 | 0.2897 |
| Same answers, shuffled between questions | 0.6179 | 0.3987 | 0.3516 | 0.3162 |
| Always answering the model's own average | 0.5912 | 0.3739 | 0.3308 | 0.3027 |

On held-out rooms, always answering v3.3B's own average would beat its individual answers. On ScanNet the answers carry a little question-specific information, which must come from the semantic tokens.

| Answer loss | Tokens intact | Position swapped | Semantic swapped |
| :--- | ---: | ---: | ---: |
| ScanNet val, v3.3A | 0.4805 | 0.4805 | 0.9261 |
| ScanNet val, v3.3B | 0.6013 | 0.6017 | 1.1211 |
| Held-out 3DGS, v3.3A | 1.1678 | 1.1635 | 1.2094 |
| Held-out 3DGS, v3.3B | 1.4392 | 1.4360 | 1.4465 |

The higher overall loss after GRPO is expected, because GRPO optimizes reward and not the wording of the reference answers.

## 7. Limits

- One run with one seed. Held-out counts are small (22 distance and 18 direction questions).
- The run was short: 2,400 questions in total. A longer run could sharpen the guessing further, but nothing here suggests it would make the model read positions.
- Learning rates and reward scales were set once and not tuned.

## 8. Recommended next step

Repair the position token in supervised training, then repeat this GRPO run. The plan is in [section 8 of the 3.3A report](iteration3_3a_report.md): `fp32` projector weights and a small loss that recovers each object's coordinates from its token. The reward code, trainer and tests from this phase can be reused as they are.

## 9. Files

| File | Role |
| :--- | :--- |
| [grpo_rewards.py](grpo_rewards.py) | Reward functions in pure Python |
| [run_grpo_v3_3b.py](run_grpo_v3_3b.py) | GRPO trainer |
| [test_v3_3b_gpu.py](test_v3_3b_gpu.py) | Live GPU checks |
| [compare_sft_vs_grpo.py](compare_sft_vs_grpo.py) | Paired comparison, guess check and chart |
| [v3_3b_eval_results.json](results/v3_3b_eval_results.json) | All metrics, training log and per-question answers |

Checkpoint: `/content/checkpoints_v3_3b/stage3_grpo/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_3b_checkpoints/stage3_grpo/`.
