# Iteration 3.7 Report: Why Color Got Worse

**Date:** 2026-12-23
**Status:** Two 0.6B models trained and scored on Colab Pro (`NVIDIA L4`). This was a test to find a cause, not a new recommended model.
**Predecessor:** [iteration3_6_report.md](iteration3_6_report.md)

## 1. Verdict

**The image crops are not why the 0.6B model is bad at color, and neither is the point augmentation.** Removing either one did not help. Removing the crops made color worse.

| 0.6B model, v3.5 recipe | 2D crops | Augmented copies | New training-room questions (n=1,223) | Unseen rooms (n=77) |
| :--- | :---: | :---: | ---: | ---: |
| v3.5 | Yes | Yes | **43.6%** | **44.2%** |
| No crops | No | Yes | 32.8% | 33.8% |
| No crops, no augmentation | No | No | 31.3% | 32.5% |

**The larger problem is that no model here has properly learned color**, including v3.2. The answer is a fixed formula of three numbers that every model receives, so close to 100% should be possible. The best score is 58%.

![Color test](results/v3_7_color_test.jpg)

## 2. The test

v3.3A made two changes to the object token's inputs at once: it added 2D crop features and began training on augmented point clouds, which also shift colors slightly. Testing only the crops could have blamed the wrong one, so the second run removes both.

The usual evaluation has only 32 ScanNet color questions. [color_test_v3_7.py](color_test_v3_7.py) asks more:

- **New training-room questions (1,223):** every training-room object whose color was never asked in training.
- **Unseen rooms (77):** every object in the 5 locked ScanNet rooms.

**The rule was committed before training (`4911e1c`).** Removing a change marks it as a cause if accuracy on the 1,223 questions rises by at least 5 points with p < 0.05, and also beats all three earlier 0.6B models that had both inputs (best: 49.0%).

| Change removed | Compared with | Gain | Fixed / broken | p | A cause? |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 2D crops | v3.5 | -10.8 pp | 95 / 227 | < 0.0001 | **No** |
| Augmentation | No crops | -1.5 pp | 105 / 123 | 0.260 | **No** |

## 3. All eight models

| Model | Size | Both inputs | New training-room questions | Unseen rooms | Name read directly from the token, unseen rooms |
| :--- | :--- | :---: | ---: | ---: | ---: |
| v3.3C | 0.6B | Yes | 33.0% | 31.2% | 63.6% |
| v3.4 | 0.6B | Yes | 49.0% | 45.5% | 67.5% |
| v3.5 | 0.6B | Yes | 43.6% | 44.2% | 62.3% |
| No crops | 0.6B | No | 32.8% | 33.8% | 77.9% |
| No crops, no augmentation | 0.6B | No | 31.3% | 32.5% | 75.3% |
| v3.2 | 4B | No | **58.3%** | **58.4%** | **80.5%** |
| v3.3A | 4B | Yes | 52.0% | 39.0% | 74.0% |
| v3.6 | 4B | Yes | 51.9% | 40.3% | 75.3% |

- **The 4B drop is real on this larger test:** 6 points on the 1,223 questions and 18 to 19 on the unseen rooms (p ≤ 0.013 in every case).
- **Its cause at 4B is still open.** Both 4B models with crops score below v3.2, so the crops may play some role at that size. v3.2 is also a single unseeded run.
- **Models with the same inputs differ a lot.** The three earlier 0.6B models range from 33% to 49%. Their recipes differ in other ways, so this is not pure chance either.

## 4. Where color is lost

**In plain English:** the last column above skips the language model. A simple linear fit reads red, green and blue from the object token, and the fixed formula turns them into a color name. It shows how much color the token still holds.

1. **Some is lost in the token.** Direct reading gets 62% to 81%, not 100%. The crops make this worse: 0.6B tokens without crops give 75% to 78%, against 62% to 68% with them.
2. **More is lost in the language model.** Every model answers worse than its own token allows, by 18 to 44 points. The two models without crops have the best 0.6B tokens and among the worst answers.

Two follow-up checks ([color_probe_v3_7.py](color_probe_v3_7.py)) were added after seeing the main result:

| Model | Color questions it was trained on (n=600) | Swapped numbers: answer follows the numbers (n=600) | Swapped numbers: answer keeps the real color |
| :--- | ---: | ---: | ---: |
| v3.4 0.6B | 52.3% | 22.7% | 36.5% |
| v3.5 0.6B | 43.0% | 25.5% | 31.2% |
| No crops 0.6B | 34.5% | 26.5% | 28.5% |
| No crops, no augmentation 0.6B | 31.7% | 22.5% | 30.5% |
| v3.2 4B | 61.5% | 35.2% | 28.0% |
| v3.6 4B | 52.3% | 23.2% | 38.0% |

- **Color was never learned.** All six models checked do about as badly on questions they trained on as on new ones.
- **The color numbers are barely used.** When each object gets another object's color numbers, a model that reads them would almost always give the new color. None does so more than 35% of the time.
- **Unsure models say "brown",** the most common color in training. v3.5 says it 503 times when it is right 332 times.

This looks like the direction problem before v3.5: the information is there, but the model has to jump to the answer in one step. That is a hypothesis, not a result.

## 5. Everything else without the crops

The new models also answered the usual 240 questions. Compared with v3.5:

| Metric | v3.5 | No crops | No crops, no augmentation |
| :--- | ---: | ---: | ---: |
| 8-octant exact, ScanNet val / held-out | 87.5% / 88.9% | 87.5% / 94.4% | 93.8% / 88.9% |
| Distance MAE, ScanNet val / held-out | 0.109 / 0.175 | 0.112 / **0.109** | **0.049** / 0.143 |
| Nearest, ScanNet val / held-out | 56.3% / 50.0% | 50.0% / 64.3% | 65.6% / **100.0%** |
| Grounding, ScanNet val / held-out | 34.4% / 5.6% | 28.1% / 22.2% | 34.4% / 5.6% |
| Color, ScanNet val / held-out | 34.4% / 12.5% | **15.6%** / 0.0% | 28.1% / 0.0% |

Bold marks a significant difference from v3.5 (p < 0.05, or a 95% interval that excludes zero), not corrected for the number of comparisons.

**On the 0.6B model, the crops cost nothing to remove except color.** The model with neither input is level with or ahead of v3.5 on every other row above, and needs no 2D renders. This is one run each, so it needs repeating before it guides a decision.

## 6. Limits

- One run per setting, with one seed. Removing the crops also changes the random data order.
- The test covers the 0.6B model only.
- The 1,223 questions use training rooms. The model saw those objects in other questions, but was never asked their color.
- The 77 unseen-room objects belong to the locked evaluation rooms. They were used only to score, not to choose anything.

| Training | Stage 1 | Stage 2 | Final loss | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: |
| No crops | 1,264 s | 5,660 s | 0.2145 | 5.46 GB |
| No crops, no augmentation | 1,264 s | 5,660 s | 0.2096 | 5.46 GB |

Both runs shared one GPU. Run safety for both: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `renders_2d_count = 0`, `zero_leakage_verified = true`.

## 7. Recommended next step (needs approval)

**Have the model write the color numbers before the name,** as v3.5 did for directions. For example: "[3] averages red 0.43, green 0.30, blue 0.22: brown." Plain Python can build this text from the known numbers.

1. Train the 0.6B model with these color answers.
2. In a second run, also add a color loss on the object token, like the coordinate loss from v3.4, since section 4 shows that the token loses some color too.
3. Use the same 1,223 questions and set the pass mark before training.

## 8. Files

| File | Role |
| :--- | :--- |
| [color_test_v3_7.py](color_test_v3_7.py) | The larger color test, the token check and the rule |
| [color_probe_v3_7.py](color_probe_v3_7.py) | Trained-question and swapped-number checks |
| [color_compare_v3_7.py](color_compare_v3_7.py) | Applies the rule, compares the 240 questions, draws the chart |
| [v3_7_color_results.json](results/v3_7_color_results.json) | All results |

Checkpoints: `/content/drive/MyDrive/spatial_3dgs_v3_7_color_checkpoints/` (`no_crop_stage2_final/` and `no_crop_no_aug_stage2_final/`).
