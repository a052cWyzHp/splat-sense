# Iteration 3.2 Report — Unit-Cube `[-1, 1]` Scene Normalization & 250-Scene ScanNet Scaling

**Date:** 2026-12-22  
**Status:** Complete & Verified on Colab Pro `NVIDIA L4` (`0` OpenRouter/Gemini API calls, `0` 2D renders at inference)  
**Predecessor:** [iteration3_1_report.md](iteration3_1_report.md) (pushed to GitHub `main @ 524d117`, tag `v3.1.0`)

---

## 1. Objective & Controlled Upgrades

v3.2 builds directly on v3.1's verified 2-token disentangled projector (`<|obj_sem|><|obj_pos|>`, `19.16M` trainable params) and tight `SAM 2.1 + FlashSplat` foreground masks (15/16 objects purity `0.9674–0.9960`, floor-resting `slippers` `0.8822`), applying two targeted upgrades:

1. **Unit-Cube `[-1, 1]^3` Scene Normalization (`native_3dgs_llm.py` & `build_3dgs_dataset.py`):**
   - Every scene is centered at its object-centroid mean (`scene_center`) and scaled by its maximum half-extent (`scene_scale`) so all object bounding boxes fit strictly inside `[-1, 1]^3` (`UNIT_CUBE_MAX_ABS_CORNER: 1.000000`).
   - `FourierPositionalEncoder3D` (`150-d`) and ground-truth training distances operate exclusively in normalized unit-cube space, putting metric ScanNet rooms and arbitrary-scale VGGT-1B / 3DGS reconstructions on the same ruler.
   - `scene_scale` is stored per scene so raw-unit Euclidean distances recover deterministically via `raw_dist = norm_dist * scene_scale`.
   - All 8-octant allocentric bearings and nearest-neighbor rankings are mathematically invariant to uniform translation + isotropic scaling.

2. **Scaling Indoor Training Data (`55 → 250` ScanNet Rooms):**
   - Expanded ScanNet training scenes from `55` to `250` rooms from ungated `zahidpichen/scannet-dataset`.
   - Kept the **exact same 5 unseen ScanNet validation rooms** (`scene0005_00`, `scene0013_00`, `scene0014_00`, `scene0016_00`, `scene0024_00`; `n=160` balanced evaluation questions) and **exact same 2 held-out real 3DGS rooms** (`presello_room`, `my_room`; `n=80` evaluation questions) untouched for a strict apples-to-apples 3-way comparison.

---

## 2. Ruler-Mismatch Proof (`scene_scale` Distribution)

Measured across the v3.2 dataset (`265` scenes) and unseen orchard check (`appleB.ply`):

| Scene / Split | `scene_scale` (max half-extent) | Notes |
| --- | ---: | --- |
| `orchard_appleA` (train) | `0.3161` | Tiny arbitrary-scale orchard cluster |
| `appleB.ply` (unseen eval) | `0.3169` | Matches `orchard_appleA` scale |
| `presello_room` (held-out 3DGS) | `0.6867` | Smallest indoor scene (**10.8× smaller** than `room_3dgs`) |
| `my_room` (held-out 3DGS) | `1.0997` | Exact: `1.09968` |
| ScanNet (`min / p25 / median / p75 / max`) | `1.017 / 2.221 / 2.854 / 3.516 / 7.692` | Metric indoor rooms |
| `room_3dgs` (train 3DGS) | `7.4154` | Largest 3DGS room (`7.4154 / 0.6867 = 10.80×` span) |

**Spot-check exact distance recovery (`my_room`, `[2] ↔ [0]`):** `0.9116 × 1.09968 = 1.0025` raw units (`gt_raw = 1.0025`).

---

## 3. Dataset Statistics (`/content/v3_2_dataset/`)

| Metric | v3.0 | v3.1 | v3.2 |
| --- | ---: | ---: | ---: |
| Total scenes | `70` | `70` | **`265`** |
| ScanNet train scenes | `55` | `55` | **`250`** |
| Real & aug 3DGS train scenes | `8` | `8` | `8` (`room_3dgs`, `orchard_appleA`, 6 color-aug) |
| Locked ScanNet val scenes | `5` | `5` | `5` (`n=400` pool / `n=160` eval) |
| Locked held-out 3DGS scenes | `2` | `2` | `2` (`presello_room`, `my_room`, `n=80` eval) |
| Total encoded 3D objects (`Uni3D-Small`) | `1,075` | `1,075` | **`4,527`** |
| Stage 1 pairs | `7,500` | `7,500` | **`12,000`** (`grounding: 2,998`, `reverse: 2,932`, `color: 3,088`, `coord: 2,982`) |
| Stage 2 pairs | `26,500` | `26,500` | **`32,000`** (`perspective: 8,144`, `distance: 7,567`, `grounding: 6,393`, `nearest: 6,360`, `color: 3,163`, `ripeness: 373`) |
| `zero_leakage_verified` | `true` | `true` | **`true`** |

- Frozen `BAAI/Uni3D-Small` (`190/190` keys) encoded all `4,527` objects in `39.2 s` (`cos_sim = 0.357 ± 0.111`).
- Note on orchard ripeness ratio: keeping orchard scenes fixed while scaling ScanNet `55 → 250` reduced `ripeness` share from `1,276 / 26,500` (`4.8%`) in v3.1 to `373 / 32,000` (`1.2%`) in v3.2.

---

## 4. Two-Stage Training Progression (`Qwen/Qwen3-4B` QLoRA `r=32, alpha=64`)

All runs trained on Colab Pro `NVIDIA L4` (`bs=8, grad_accum=4, eff_bs=32`):

| Version | Stage 1 Steps | S1 Start → End Loss | S1 Time | S1 Peak VRAM | Stage 2 Steps | S2 Start → End Loss | S2 Time | S2 Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v3.0** (`1-Tok + Sphere`, 55 SN) | `235` | `5.3419 → 0.7695` | `787.5 s` | `5.73 GB` | `829` | `3.0581 → 0.4441` | `4,944.2 s` | `6.55 GB` |
| **v3.1** (`2-Tok + FlashSplat`, 55 SN) | `235` | `5.0365 → 0.7341` | `894.9 s` | `6.15 GB` | `829` | `2.5471 → 0.2848` | `5,665.3 s` | `6.96 GB` |
| **v3.2** (`2-Tok + FS + UnitCube`, 250 SN) | `375` | `5.3349 → 0.6767` | `1,454.8 s` | `6.17 GB` | `1,000` | `2.6566 → 0.3352` | `6,909.8 s` | `6.98 GB` |

- **v3.2 Stage 1 checkpoints (selected):** step `1`: `5.3349`, step `25`: `3.8712`, step `50`: `1.4379`, step `100`: `0.8048`, step `150`: `0.7146`, step `200`: `0.6862`, step `250`: `0.6953`, step `300`: `0.6820`, step `325`: `0.6691` (min), step `350`: `0.6725`, step `375`: `0.6767`.
- **v3.2 Stage 2 checkpoints (selected):** step `1`: `2.6566`, step `25`: `1.3306`, step `50`: `0.6324`, step `100`: `0.5718`, step `200`: `0.4966`, step `250`: `0.4689`, step `300`: `0.4504`, step `400`: `0.4119`, step `500`: `0.3917`, step `600`: `0.3785`, step `700`: `0.3512`, step `800`: `0.3550`, step `900`: `0.3436`, step `925`: `0.3298` (min), step `1000`: `0.3352`.
- **Trainable params (v3.2):** `sem_proj=11,834,381`, `pos_proj=7,327,021`, `total_proj=19,161,402`, `llm_lora=66,060,288` (Stage 1: `llm_lora=0`).
- **Artifacts saved:** `/content/checkpoints_v3_2/stage2_final/` (`projector.pt` `38.33 MB`, `lora_adapter/` `1,817.45 MB`, `config.json`), backed up to `/content/drive/MyDrive/spatial_3dgs_v3_2_checkpoints/stage2_final/`.

---

## 5. Zero-API, Zero-2D-Render 3-Way Evaluation (`v3.0` vs. `v3.1` vs. `v3.2`)

Safety assertions verified both pre- and post-inference (`results/v3_2_eval_results.json`):
- `api_keys_cleared = true`
- `forbidden_modules_loaded = []`
- `openrouter_api_calls = 0`
- `gemini_api_calls = 0`
- `renders_2d_count = 0`
- Peak eval VRAM: `4.44 GB` | Load time: `13.0 s`

### 5.1 Held-Out Real 3DGS (`n=80`, `presello_room` + `my_room`)

| Metric | Base `Qwen3-4B` | v3.0 (`1-Tok + Sph`, 55 SN) | v3.1 (`2-Tok + FS`, 55 SN) | v3.2 (`UnitCube + 250 SN`) |
| --- | ---: | ---: | ---: | ---: |
| **Grounding (Overall)** | `5.56%` | `5.56%` | **`22.22%`** | `5.56%` |
| Grounding (Strict / Fwd / Rev) | `5.56% / 0.0% / 14.3%` | `5.56% / 0.0% / 14.3%` | `16.67% / 9.1% / 42.9%` | `5.56% / 0.0% / 14.3%` |
| **Distance Parse Rate** | `0.00%` | `100.00%` | `100.00%` | `100.00%` |
| **Normalized Dist MAE** (`≤0.25`) | — | — | — | `0.4833` (`31.82%`) |
| **Rescaled Raw Dist MAE** | — | **`0.4815`** | `1.2577` | **`0.4991`** (**−60.3%** vs. v3.1) |
| Raw Dist `≤0.5u` | `0.00%` | `63.64%` | `31.82%` | **`68.18%`** |
| Raw Dist `≤1.0u` | `0.00%` | `68.18%` | `31.82%` | **`86.36%`** |
| **Nearest-Neighbor** | `64.29%`* | **`57.14%`** | `14.29%` | `35.71%` |
| **8-Octant Exact** | `0.00%` | **`33.33%`** | `16.67%` | `5.56%` |
| **8-Octant `±45°`** | `0.00%` | `61.11%` | `55.56%` | **`66.67%`** |
| **Bearing MAE (deg)** | — | **`57.73°`** | `62.98°` | `66.31°` |
| **Color Accuracy** | `0.00%` | **`37.50%`** | `0.00%` | **`37.50%`** |
| Mean / Median Latency (ms) | `4,395.5 / 4,396.8` | `3,631.4 / 3,873.0` | `3,751.2 / 3,978.0` | `3,731.9 / 3,924.3` |

*\*Base model emits placeholder `[0]` repeatedly, inflating `nearest` without grounded reasoning (`0%` parse rate on distance and perspective).*

### 5.2 Unseen ScanNet Validation (`n=160`, 5 Locked Rooms)

| Metric | Base `Qwen3-4B` | v3.0 (`1-Tok + Sph`, 55 SN) | v3.1 (`2-Tok + FS`, 55 SN) | v3.2 (`UnitCube + 250 SN`) |
| --- | ---: | ---: | ---: | ---: |
| **Grounding (Overall)** | `0.00%` | `15.62%` | `15.62%` | **`40.62%`** (**2.6×** vs. v3.0/v3.1) |
| Grounding (Strict / Fwd / Rev) | `0.0% / 0.0% / 0.0%` | `15.62% / 10.0% / 25.0%` | `15.62% / 15.0% / 16.7%` | **`37.50% / 50.0% / 25.0%`** |
| **Distance Parse Rate** | `0.00%` | `100.00%` | `100.00%` | `100.00%` |
| **Normalized Dist MAE** (`≤0.25`) | — | — | — | **`0.2711`** (**`59.38%`**) |
| **Rescaled Raw Dist MAE** | — | `1.0277` | `0.9382` | **`0.8833`** |
| Raw Dist `≤0.5u` | `0.00%` | `34.38%` | `34.38%` | **`46.88%`** |
| Raw Dist `≤1.0u` | `0.00%` | `59.38%` | **`62.50%`** | `59.38%` |
| **Nearest-Neighbor** | `9.38%` | `34.38%` | **`43.75%`** | `25.00%` |
| **8-Octant Exact** | `0.00%` | **`25.00%`** | `18.75%` | **`25.00%`** |
| **8-Octant `±45°`** | `0.00%` | **`53.12%`** | `50.00%` | **`53.12%`** |
| **Bearing MAE (deg)** | — | `66.84°` | `69.22°` | **`62.86°`** |
| **Color Accuracy** | `0.00%` | `9.38%` | `40.62%` | **`62.50%`** (**6.7×** vs. v3.0) |
| Mean / Median Latency (ms) | `4,416.7 / 4,418.8` | `3,469.2 / 3,832.6` | `3,570.6 / 3,981.8` | `3,617.6 / 3,991.0` |

![v3.0 vs. v3.1 vs. v3.2 Comparison](results/v3_2_comparison.jpg)

---

## 6. Verbatim Qualitative Transcripts (Zero API, Zero 2D Renders)

### 6.1 Held-Out Real 3DGS (`presello_room` & `my_room`)

- **`my_room | distance`:** `What is the 3D Euclidean distance between [2] and [0]?`
  - **GT:** `Distance from [2] (computer monitor) to [0] (bed) is 0.91 units.` (`raw = 1.0025`, `scale = 1.09968`)
  - **Pred:** `Distance from [2] (object) to [0] (desk) is 0.60 units.` (`raw = 0.6598`, `raw_abs_err = 0.3427`, `≤0.5u: true`)
- **`my_room | color`:** `What is the dominant color of [3]?`
  - **GT:** `[3] (air conditioner) is gray.`
  - **Pred:** `[3] (window) is gray.` (`correct: true`, color right, semantic label confused)
- **`presello_room | distance`:** `What is the 3D Euclidean distance between [1] and [3]?`
  - **GT:** `Distance from [1] (staircase) to [3] (chandelier) is 1.17 units.` (`raw = 0.8014`, `scale = 0.6867`)
  - **Pred:** `Distance from [1] (furniture) to [3] (window) is 0.70 units.` (`raw = 0.4807`, `raw_abs_err = 0.3207`, `≤0.5u: true`)
- **`presello_room | color`:** `What is the dominant color of [0]?`
  - **GT:** `[0] (sofa) is beige.`
  - **Pred:** `[0] (stair rail) is orange.` (`correct: false`)
- **`presello_room | perspective`:** `If I stand at [3] facing [1], where is [2] relative to me?`
  - **GT:** `[2] (air conditioner) is directly to the right (3 o'clock, bearing +86.2 deg).`
  - **Pred:** `[2] (mirror) is directly in front (12 o'clock, bearing +1.1 deg).` (`bearing_err = 85.1°`)
- **`my_room | perspective`:** `If I stand at [1] facing [2], where is [3] relative to me?`
  - **GT:** `[3] (air conditioner) is directly to the left (9 o'clock, bearing -102.8 deg).`
  - **Pred:** `[3] (window) is directly in front (12 o'clock, bearing -1.1 deg).` (`bearing_err = 101.7°`)
- **`my_room | grounding`:** `What object is [0] and where is it located?`
  - **GT:** `[0] is a bed at (0.16, 0.35, 0.21).`
  - **Pred:** `[0] is a piano at (-0.03, 0.05, -0.05).` (`correct: false`)
- **`presello_room | grounding`:** `Which object ID corresponds to the air conditioner?`
  - **GT:** `The air conditioner is [2] at (-0.36, -0.60, -0.11).`
  - **Pred:** `The air conditioner is [3] at (0.05, -0.35, -0.05).` (`correct: false`)
- **`my_room | nearest`:** `Which is closer to [2]: [0] or [3]?`
  - **GT:** `[0] (bed) is closer to [2] at 0.91 units (vs 1.80).`
  - **Pred:** `[3] (window) is closer to [2] at 0.60 units (vs 0.75).` (`correct: false`)
- **`presello_room | nearest`:** `Which is closer to [2]: [0] or [1]?`
  - **GT:** `[0] (sofa) is closer to [2] at 0.73 units (vs 1.37).`
  - **Pred:** `[1] (furniture) is closer to [2] at 0.60 units (vs 0.80).` (`correct: false`)

### 6.2 Unseen Orchard Check (`appleB.ply`, `6` Clusters, `scale = 0.3169`)

- **GT clusters:** `6` apples — all `ripe` (`redness = [0.628, 0.567, 0.572, 0.681, 0.652, 0.488]`, `num_pts = [2059, 949, 346, 139, 103, 91]`).
- **`Q1` (`Summarize the apple ripeness counts and identify the ripest apple ID.`):**
  - **Pred:** `Total 12: 4 ripe, 4 turning, 4 unripe. Ripest is [0] (redness +0.56).` (`5,333.6 ms` — memorized balanced 12-cluster template from augmented `orchard_appleA`!)
- **`Q2` (`Is apple [0] ripe, turning, or unripe?`):**
  - **Pred:** `Apple [0] is unripe (redness index -0.41).` (`2,748.4 ms` — misclassified; `ripeness` was only `1.2%` of Stage 2!)
- **`Q3` (`Is apple [5] ripe, turning, or unripe?`):**
  - **Pred:** `Apple [5] is unripe (redness index -0.41).` (`2,736.8 ms`)

---

## 7. Honest Scientific Verdict & Next Steps (v3.3)

### What Unit-Cube Normalization & Scaling Unambiguously Proved
1. **Unit-cube `[-1, 1]` normalization completely cured v3.1's 3DGS scale regression:** held-out raw distance MAE dropped from `1.2577` (v3.1) → **`0.4991`** (v3.2, **−60.3%**), with `≤0.5u` jumping **`31.82% → 68.18%`** (best ever) and `≤1.0u` jumping **`31.82% → 86.36%`** (best ever). On unseen ScanNet val, rescaled raw MAE also hit a new best **`0.8833`** (`norm_mae = 0.2711`, `≤0.25 = 59.38%`, `≤0.5u = 46.88%`).
2. **250-room ScanNet scaling massively improved *in-domain* semantics:** unseen ScanNet grounding surged **`15.62% → 40.62%`** (`fwd 10% → 15% → 50.0%`!), color surged **`9.38% → 40.62% → 62.50%`**, and bearing MAE hit a new best **`62.86°`**.

### What Did *Not* Generalize (and Why)
1. **Severe ScanNet-to-3DGS Domain Imbalance (`55:1 → 250:1`):** Scaling ScanNet to `250` rooms while keeping only **1** indoor real-3DGS training scene (`room_3dgs`) pulled held-out real-3DGS grounding back from **`22.22%` (v3.1) → `5.56%` (v3.2)** and 8-octant exact from `16.67% → 5.56%` (even as `±45°` rose to **`66.67%`**). The model learned strong ScanNet furniture priors (e.g., predicting `window`, `piano`, `stair rail` in held-out 3DGS rooms) because ScanNet point-cloud geometry/color statistics dominated `97%` of training.
2. **Distance Collapse Toward `0.60–0.70`:** Qualitative transcripts show predictions clustering near the mean normalized distance (`0.60–0.70` units), which helps MAE (`0.4991`) and `≤1.0u` (`86.36%`) while hurting relative `nearest` ranking (`25.00%` ScanNet, `35.71%` held-out).
3. **Orchard Template Overfitting:** With only `1` orchard geometry (`orchard_appleA`) and `1.2%` ripeness share in Stage 2 (`373 / 32,000`), `appleB` regressed to a memorized `Total 12: 4/4/4` count and `-0.41` redness output.

### Recommended v3.3 Priorities
1. **Expand indoor real-3DGS training diversity** (add 15–30 reconstructed indoor 3DGS scenes via `video_to_3dgs_colab.ipynb` with tight `SAM 2.1 + FlashSplat` masks, or domain-upsample real 3DGS scenes during training) to close the ScanNet→3DGS grounding gap.
2. **3DGS-style point-cloud augmentation on ScanNet:** random floaters, Gaussian jitter, partial view occlusion/dropout, and SH color drift during `Uni3D-Small` extraction so ScanNet objects mimic reconstructed 3DGS artifacts.
3. **Explicit pairwise distance/ranking loss & multi-orchard diversity:** boost `nearest` discrimination and add multiple orchard geometries with varied cluster counts (`4–20` apples) instead of reusing a single 12-cluster template.

---

## 8. Reproducibility & Verification

- **Results JSON:** [v3_2_eval_results.json](results/v3_2_eval_results.json) (`36,286` bytes, SHA-256 `b1641b3e1e6fcdd55dda595789edf9610ae7a25c2e3bcfec2b5752523b37ec26`)
- **Comparison Chart:** [v3_2_comparison.jpg](results/v3_2_comparison.jpg) (`206,091` bytes, SHA-256 `dd547be31f107a0c1e42961e27ed945e500e068b4c8860076a9351c9d2ff6207`)
- **Code & Notebooks:** [native_3dgs_llm.py](native_3dgs_llm.py), [build_3dgs_dataset.py](build_3dgs_dataset.py), [train_native_3dgs_llm.ipynb](train_native_3dgs_llm.ipynb), [eval_native_3dgs_llm.ipynb](eval_native_3dgs_llm.ipynb)
- **Privacy Guarantee:** Zero photos or videos of the user's personal room are referenced or embedded in this report or chart.
