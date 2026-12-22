# Iteration 3.3A Report: 2D-Crop Semantic Fusion

**Date:** 2026-12-22
**Status:** Trained and evaluated on Colab Pro (`NVIDIA L4`). Phases 3.3B and 3.3C have not been started.
**Predecessor:** [iteration3_2_report.md](iteration3_2_report.md)

## 1. Verdict

Adding one 2D crop feature per object gave mixed results, and v3.3A does not replace v3.2.

- **Naming objects looks better, but this is not proven.** Grounding went from 5.56% to 22.22% on held-out real 3DGS (1 of 18 to 4 of 18) and from 40.62% to 50.00% on ScanNet val. Neither change is statistically significant (p = 0.375 and p = 0.508).
- **Distance got worse on both splits**, and ScanNet color fell from 62.50% to 37.50% (p = 0.008).
- **The more important finding is that both v3.2 and v3.3A ignore the position token.** Handing each object another object's position leaves the answer loss unchanged. The distance, nearest and direction scores of both models therefore do not come from reading 3D positions.

The position token should be fixed before the GRPO phase (3.3B). Section 6 gives the reasons.

## 2. What changed from v3.2

| Item | v3.2 | v3.3A |
| :--- | :--- | :--- |
| `<\|obj_sem\|>` input | Uni3D 1024 + color 6 = 1,030 | Uni3D 1024 + color 6 + SigLIP2 768 = 1,798 |
| `sem_proj` / total projector parameters | 11,834,381 / 19,161,402 | 15,768,077 / 23,095,098 |
| Point augmentation in training | None | Light 3DGS-style, applied with probability 0.3 |
| Training seed | Not set | 42 |

These stayed the same: the 2-token layout, `[-1, 1]` unit cube, SAM 2.1 + FlashSplat masks, question files (identical SHA-256) and locked evaluation splits.

**How the crop feature is made.** Each object is rendered from several candidate views, and the view showing the most of the object is kept. One tight crop goes through the frozen `google/siglip2-base-patch16-224` image encoder. ScanNet meshes are rendered as surface-aligned Gaussians, so both domains use the same renderer.

- 4,533 crops from 222,821 offline renders, in 835.6 s.
- Average visible fraction of the chosen view: 0.915 train, 0.922 ScanNet val, 0.795 held-out 3DGS.

**Toggle.** `USE_2D_CROP_FUSION` defaults to `False` in `native_3dgs_llm.py`. In that mode the evaluator still requires `renders_2d_count = 0`. The training notebook sets it to `True`.

## 3. Training

| Stage | Steps | v3.2 loss | v3.3A loss | v3.3A time | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (projector) | 375 | 5.3349 → 0.6767 | 4.6864 → 0.6399 | 1,479.3 s | 6.2 GB |
| Stage 2 (projector + QLoRA) | 1,000 | 2.6566 → 0.3352 | 2.2158 → 0.3237 | 6,923.7 s | 7.0 GB |

The live GPU unit test passed before training. Gradients were non-zero for every input (Uni3D 199.6, color 104.8, crop 200.4, position projector 126.9, LoRA 375.2), and the checkpoint reload difference was 0.0.

## 4. v3.2 vs. v3.3A on the same questions

The v3.2 checkpoint was re-run with the new evaluator and reproduced every published v3.2 metric exactly, apart from latency. "Fixed / broken" counts the questions v3.3A newly got right / newly got wrong. The p-values are exact McNemar tests and are not corrected for the number of metrics.

![v3.2 vs. v3.3A comparison](results/v3_3a_comparison.jpg)

**Held-out real 3DGS**

| Metric | n | v3.2 | v3.3A | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 18 | 5.56% | 22.22% | +16.66 pp | 4 / 1 | 0.375 |
| Grounding: name the object | 11 | 0.00% | 0.00% | +0.00 pp | 0 / 0 | 1.000 |
| Grounding: find the ID | 7 | 14.29% | 57.14% | +42.85 pp | 4 / 1 | 0.375 |
| Grounding, synonyms accepted | 18 | 5.56% | 22.22% | +16.66 pp | 4 / 1 | 0.375 |
| Distance within 0.25 norm | 22 | 31.82% | 36.36% | +4.54 pp | 2 / 1 | 1.000 |
| Distance within 0.5 raw | 22 | 68.18% | 40.91% | -27.27 pp | 0 / 6 | 0.031 |
| Distance within 1.0 raw | 22 | 86.36% | 68.18% | -18.18 pp | 0 / 4 | 0.125 |
| Nearest object | 14 | 35.71% | 50.00% | +14.29 pp | 3 / 1 | 0.625 |
| 8-octant exact | 18 | 5.56% | 22.22% | +16.66 pp | 4 / 1 | 0.375 |
| 8-octant within 45° | 18 | 66.67% | 38.89% | -27.78 pp | 0 / 5 | 0.062 |
| Color | 8 | 37.50% | 12.50% | -25.00 pp | 0 / 2 | 0.500 |
| Distance MAE, norm | 22 | 0.4833 | 0.5918 | +0.1085 | 95% CI +0.021 to +0.191 | |
| Distance MAE, raw | 22 | 0.4991 | 0.6254 | +0.1263 | 95% CI +0.046 to +0.205 | |
| Bearing MAE, deg | 18 | 66.3111 | 68.0056 | +1.6944 | 95% CI -11.545 to +14.028 | |

**Unseen ScanNet val**

| Metric | n | v3.2 | v3.3A | Change | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grounding | 32 | 40.62% | 50.00% | +9.38 pp | 6 / 3 | 0.508 |
| Grounding: name the object | 20 | 50.00% | 60.00% | +10.00 pp | 5 / 3 | 0.727 |
| Grounding: find the ID | 12 | 25.00% | 33.33% | +8.33 pp | 1 / 0 | 1.000 |
| Grounding, synonyms accepted | 32 | 37.50% | 46.88% | +9.38 pp | 5 / 2 | 0.453 |
| Distance within 0.25 norm | 32 | 59.38% | 43.75% | -15.63 pp | 0 / 5 | 0.062 |
| Distance within 0.5 raw | 32 | 46.88% | 34.38% | -12.50 pp | 2 / 6 | 0.289 |
| Distance within 1.0 raw | 32 | 59.38% | 53.12% | -6.26 pp | 0 / 2 | 0.500 |
| Nearest object | 32 | 25.00% | 40.62% | +15.62 pp | 7 / 2 | 0.180 |
| 8-octant exact | 32 | 25.00% | 9.38% | -15.62 pp | 0 / 5 | 0.062 |
| 8-octant within 45° | 32 | 53.12% | 65.62% | +12.50 pp | 7 / 3 | 0.344 |
| Color | 32 | 62.50% | 37.50% | -25.00 pp | 0 / 8 | 0.008 |
| Distance MAE, norm | 32 | 0.2711 | 0.3391 | +0.0680 | 95% CI +0.024 to +0.116 | |
| Distance MAE, raw | 32 | 0.8833 | 1.0416 | +0.1583 | 95% CI +0.046 to +0.273 | |
| Bearing MAE, deg | 32 | 62.8594 | 64.3594 | +1.5000 | 95% CI -6.306 to +9.369 | |

Run safety for v3.3A: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `zero_leakage_verified = true`, peak evaluation VRAM 4.44 GB. `renders_2d_count = 4491` is the true number of offline renders behind the evaluation crops. Mean latency was 3,638 ms held-out and 3,567 ms on ScanNet val.

**Unseen orchard check (`appleB`, all 6 apples ripe).** v3.3A now gets the total right (6, where v3.2 said 12) but still answers "2 ripe, 2 turning, 2 unripe". It called apple 0 "turning", which is wrong, and apple 5 "ripe", which is right.

## 5. Did the crop cause the grounding change?

The v3.3A evaluation was repeated with every crop feature set to zero.

| Grounding | Crop present | Crop blanked | Fixed / broken by blanking | p |
| :--- | ---: | ---: | ---: | ---: |
| ScanNet val (n=32) | 50.00% | 25.00% | 0 / 8 | 0.008 |
| Held-out 3DGS (n=18) | 22.22% | 22.22% | 4 / 4 | 1.000 |

On ScanNet the model relies on the crop. On held-out 3DGS the score is the same without it, so the rise from 5.56% to 22.22% cannot be credited to the crop. It also only matches the 22.22% that v3.1 already reached. Zeroed crops never appear in training, so this test shows reliance rather than a clean estimate of benefit.

Vocabulary is a further limit: 4 of the 8 held-out objects have labels that never appear in training (`computer monitor`, two `air conditioner`, `chandelier`). "Name the object" stayed at 0 of 11.

## 6. Neither model uses the position token

[diagnose_token_usage.py](diagnose_token_usage.py) gives each object the token of the next object in the scene and measures the answer loss. If the model reads a token, swapping it should raise the loss.

| Split | Model | Tokens intact | Position swapped | Semantic swapped |
| :--- | :--- | ---: | ---: | ---: |
| Training sample (240) | v3.2 | 0.3082 | 0.3087 | 0.9614 |
| Training sample (240) | v3.3A | 0.3057 | 0.3059 | 1.0722 |
| ScanNet val (160) | v3.2 | 0.4968 | 0.4958 | 0.8655 |
| ScanNet val (160) | v3.3A | 0.4805 | 0.4805 | 0.9261 |
| Held-out 3DGS (80) | v3.2 | 1.1452 | 1.1515 | 1.1337 |
| Held-out 3DGS (80) | v3.3A | 1.1678 | 1.1635 | 1.2094 |

Other checks agree:

- v3.2 answered "directly in front" to all 50 direction questions. v3.3A only ever answered front-left, front or front-right.
- Predicted coordinates are no better than always answering (0, 0, 0). Mean error against that baseline is 0.354 vs. 0.351 (v3.2) and 0.389 vs. 0.351 (v3.3A) on held-out, and 0.302 vs. 0.245 and 0.288 vs. 0.245 on ScanNet val.
- Always answering 0.65 for distance gives a normalized error of 0.527 held-out and 0.308 on ScanNet val. v3.2 scores 0.483 and 0.271; v3.3A scores 0.592 and 0.339.
- On held-out rooms, predicted and true distances are not positively correlated (v3.2 -0.02, v3.3A -0.19).

**Where the signal is lost.** Positions can still be decoded from the position tokens (R² about 0.89 to 0.96), so the information is present but faint. The tokens of different objects are nearly identical: their spread is about 0.13 of the token size, against 0.98 for an untrained projector and 0.45 in v3.1. The collapse is already there after Stage 1, and Stage 2 does not repair it.

**Correction to the v3.2 report.** It credited unit-cube normalization with curing distance estimation. The better raw distances are real measurements, but they reflect answers near the average on a shared ruler, not geometry being read.

**Likely cause, not yet tested.** The projector weights are stored in `bf16`, which can round away small optimizer updates, and nothing in the Stage 1 loss forces position tokens to differ between objects.

**Why this matters for 3.3B.** GRPO rewards better answers among those the model already produces. Since the model does not look at positions, distance rewards would mostly teach better guessing.

## 7. Limits of this comparison

- One training run per version, and v3.2 was unseeded, so run-to-run variation is unknown.
- v3.3A changed the crop feature, the point augmentation and the seed together. The regressions cannot be pinned on one of them.
- Held-out counts are small: 18 grounding and 8 color questions across two rooms.
- [v3_3a_eval_results.json](results/v3_3a_eval_results.json) holds the aggregates parsed from the comparison run's printed output, because the Colab browser link dropped before the original file could be copied. The per-question answers are only on the Colab VM (`/content/v3_3a_eval_results.json`).

## 8. Recommended next step (needs approval)

Fix the position token before 3.3B:

1. Keep projector weights in `fp32`.
2. Add a small auxiliary loss that recovers each object's coordinates from its position token.
3. Accept the retrain only if swapping position tokens clearly raises the loss.

Keep crop fusion optional until a repeat run shows a gain. Phase 3.3B and Phase 3.3C otherwise stand as planned.

## 9. Files

| File | Role |
| :--- | :--- |
| [extract_2d_crop_features.py](extract_2d_crop_features.py) | Best-view rendering and frozen SigLIP2 features |
| [run_train_v3_3a.py](run_train_v3_3a.py) | Two-stage trainer |
| [run_eval_v3_3a.py](run_eval_v3_3a.py) | Zero-API evaluator with the crop-blank test |
| [compare_v3_2_v3_3a.py](compare_v3_2_v3_3a.py) | Paired comparison and chart |
| [diagnose_token_usage.py](diagnose_token_usage.py) | Token-swap test |
| [test_v3_3a_gpu.py](test_v3_3a_gpu.py) | Live GPU unit test |

Checkpoint: `/content/checkpoints_v3_3a/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_3a_checkpoints/stage2_final/`.
