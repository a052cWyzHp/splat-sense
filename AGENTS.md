# AGENTS.md — Shared Source of Truth (Splat-Sense)

This file is the canonical context, constraint sheet, and handoff log shared across **Antigravity** and **Claude Code** when working on **Splat-Sense**. Read this file first before making any edits.

---

## Project North Star

Build a **native 3D spatial reasoning modality** inside open-weight `Qwen/Qwen3-4B` over **3D Gaussian Splats (3DGS)**—allowing the LLM to directly read 3D object tokens and answer grounding, distance, nearest-neighbor, allocentric perspective, color, and ripeness questions—running **100% on Google Colab Pro (`NVIDIA L4`, 22.0 GB VRAM)**.

---

## Latest Experiment (`v3.7` color test on Qwen3-0.6B, complete, no cause found among the two suspects)

A diagnostic, not a new recommended model. Full write-up: `iteration3_7_report.md`. **v3.6 is still the best 4B model.**

| Color accuracy | New training-room questions (n=1,223) | Unseen rooms (n=77) |
| :--- | ---: | ---: |
| v3.5 0.6B (crops and augmentation) | `43.6%` | `44.2%` |
| No crops, 0.6B | `32.8%` | `33.8%` |
| No crops, no augmentation, 0.6B | `31.3%` | `32.5%` |
| v3.2 4B (neither) | **`58.3%`** | **`58.4%`** |
| v3.6 4B (both) | `51.9%` | `40.3%` |

- **Color was never learned.** ScanNet color labels are a fixed formula of the mean RGB in the input, yet models score about the same on trained and new questions and rarely follow swapped color numbers.
- Without crops or augmentation, the 0.6B model is level with or ahead of v3.5 on direction, distance, nearest, and grounding (one run).

> **Parked for later: the GRPO script `run_grpo_v3_7.py` is not part of this color test.** They share the number 3.7 only because each was planned as the step after v3.6. The script has never run on a GPU or on real v3.6 weights, so it has no results. "v3.7" in this file and `iteration3_7_report.md` means the color test. Do not run the script without the user's approval.

---

## Earlier Experiment (`v3.6` the v3.5 recipe on Qwen3-4B, complete, all gates passed)

`fp32` projector, coordinate loss, and worked direction answers on `Qwen/Qwen3-4B`. Full write-up: `iteration3_6_report.md`. **First 4B model that uses object positions.**

| Metric | v3.2 4B | v3.3A 4B | v3.6 4B |
| :--- | ---: | ---: | ---: |
| 8-octant exact, ScanNet val / held-out | `25.00%` / `5.56%` | `9.38%` / `22.22%` | **`96.88%` / `100.00%`** |
| Distance MAE, ScanNet val / held-out | `0.271` / `0.483` | `0.339` / `0.592` | **`0.054` / `0.142`** |
| Nearest, ScanNet val / held-out | `25.00%` / `35.71%` | `40.62%` / `50.00%` | **`75.00%` / `85.71%`** |
| Position-swap loss increase, ScanNet val / held-out | n/a | `0.000` / `-0.004` | **`+0.930` / `+0.909`** |
| Grounding, ScanNet val / held-out | `40.62%` / `5.56%` | `50.00%` / `22.22%` | `50.00%` / `16.67%` |
| Color, ScanNet val / held-out | **`62.50%` / `37.50%`** | `37.50%` / `12.50%` | `37.50%` / `12.50%` |

- All 7 held-out distance misses (error above `0.25`) involve one very low object in `my_room`. The other 15 questions average `0.042`.
- Evaluate with `--max_new_tokens 180`.

---

## Earlier Experiment (`v3.5` worked direction answers on Qwen3-0.6B, complete, all gates passed)

v3.4 plus direction answers that write coordinates, two headings, and the bearing before the direction. Full write-up: `iteration3_5_report.md`.

| Metric | v3.4 0.6B | v3.5 0.6B |
| :--- | ---: | ---: |
| 8-octant exact, ScanNet val / held-out | `25.00%` / `5.56%` | **`87.50%` / `88.89%`** |
| "Directly in front" answers (9 are correct) | `49/50` | `10/50` |
| Position-swap loss increase, ScanNet val / held-out | `+0.197` / `+0.267` | `+0.639` / `+0.705` |
| Distance MAE, ScanNet val / held-out | `0.159` / `0.136` | `0.109` / **`0.175` (worse)** |

- **The headings matter.** Coordinates followed directly by the bearing (`short` format) still said "directly in front" 200 of 200 times.
- Direction answers take about 4.4x as long. Evaluate with `--max_new_tokens 180`; the default of 56 cuts them off.

---

## Earlier Experiment (`v3.4` position-token repair on Qwen3-0.6B, complete, 2 of 3 gates passed)

`fp32` projector plus a coordinate-recovery loss (`lambda_coord = 10`, capped helper with gain `1.0`). Full write-up: `iteration3_4_report.md`. **The tokens are repaired and distance is now read from geometry, but direction answers are still collapsed.**

| Gate | v3.3C 0.6B | v3.4 0.6B | Result |
| :--- | ---: | ---: | :--- |
| Position-swap loss increase, ScanNet val / held-out | `+0.0435` / `+0.1186` | `+0.1967` / `+0.2668` | Pass |
| "Directly in front" answers | `50/50` | `49/50` | **Fail** |
| Distance MAE vs. shuffled, ScanNet val | `0.280` vs. `0.346` | `0.159` vs. `0.376` | Pass |
| Distance MAE vs. shuffled, held-out | `0.325` vs. `0.347` | `0.136` vs. `0.357` | Pass |

- Token spread on ScanNet val is `0.68` (v3.3C `0.24`). `fp32` alone still collapsed (`0.16`); the coordinate loss does the work.
- The tokens contain direction: a formula on their decoded coordinates is right `94%` (ScanNet val) and `89%` (held-out) of the time. The LLM scores `24%` even on its own training questions.

---

## Earlier Experiment (`v3.3C` speed and SceneSplat check, complete)

Full write-up: `iteration3_3c_report.md`. All rows answer the same 240 locked questions one at a time on the `L4`.

| Setup | Mean ms/question | Grounding, held-out | Grounding, ScanNet val |
| :--- | ---: | ---: | ---: |
| Current: 4B NF4 + LoRA (HF) | `3748` | `22.22%` | `50.00%` |
| 4B merged `bf16` (HF) | `1523` | `22.22%` | `40.62%` |
| 4B merged `bf16` (vLLM) | `832` | `22.22%` | `40.62%` |
| 4B 8-bit FP8 (vLLM) | `522` | `22.22%` | `43.75%` |
| 4B 4-bit W4 (vLLM) | `322` | `22.22%` | `46.88%` |
| **Qwen3-0.6B student `bf16` (vLLM)** | **`166`** | `22.22%` | `37.50%` |

- The student (v3.3A recipe, deterministic labels, no GRPO) meets the `<300 ms` target and is the first recent model that partly reads `<|obj_pos|>`: swapping positions raises its loss (ScanNet `0.4446` → `0.4881`, held-out `1.0092` → `1.1278`). It still answers "directly in front" to every direction question.
- SceneSplat installs in an isolated environment and runs on `presello_room`, but its weights are gated, so it is not integrated.

---

## Earlier Experiment (`v3.3B` GRPO, complete)

GRPO from the v3.3A checkpoint with deterministic Python rewards (`grpo_rewards.py`, `run_grpo_v3_3b.py`). Full write-up: `iteration3_3b_report.md`. **Distance error fell, but only because the typical guess moved; the model still ignores `<|obj_pos|>`.**

| Metric | Held-out 3DGS v3.3A → v3.3B | ScanNet val v3.3A → v3.3B |
| :--- | ---: | ---: |
| Grounding | `22.22%` → `22.22%` | `50.00%` → `50.00%` |
| Norm dist MAE | `0.5918` → `0.3974` | `0.3391` → `0.2897` |
| Nearest | `50.00%` → `50.00%` | `40.62%` → `40.62%` |
| 8-octant exact (`±45°`) | `22.22%` (`38.89%`) → `5.56%` (`66.67%`) | `9.38%` (`65.62%`) → `25.00%` (`53.12%`) |
| Color | `12.50%` → `12.50%` | `37.50%` → `31.25%` |

- Shuffling v3.3B's held-out distance answers between questions gives the same error (`0.3987` vs. `0.3974`), so they are guesses.
- v3.3B answers "directly in front" to all 50 direction questions.

---

## Earlier Experiment (`v3.3A`, complete)

Opt-in 2D-crop fusion: one best-view crop per object, encoded by frozen `google/siglip2-base-patch16-224` and joined to `<|obj_sem|>` (`1030-d → 1798-d`). Toggle `USE_2D_CROP_FUSION` (library default `False` = pure 3D, `renders_2d_count = 0`). Full write-up: `iteration3_3a_report.md`. **It is not a clear win, so `v3.2.0` remains the reference model.**

| Metric | Held-out 3DGS v3.2 → v3.3A | ScanNet val v3.2 → v3.3A |
| :--- | ---: | ---: |
| Grounding | `5.56%` → `22.22%` | `40.62%` → `50.00%` |
| Norm dist MAE | `0.4833` → `0.5918` | `0.2711` → `0.3391` |
| Raw dist MAE | `0.4991` → `0.6254` | `0.8833` → `1.0416` |
| Nearest | `35.71%` → `50.00%` | `25.00%` → `40.62%` |
| 8-octant exact (`±45°`) | `5.56%` (`66.67%`) → `22.22%` (`38.89%`) | `25.00%` (`53.12%`) → `9.38%` (`65.62%`) |
| Color | `37.50%` → `12.50%` | `62.50%` → `37.50%` |

- No accuracy gain is statistically significant. Distance MAE is worse on both splits (95% CI excludes 0), and ScanNet color is worse (p = 0.008).
- **Both v3.2 and v3.3A ignore `<|obj_pos|>`:** swapping position tokens between objects leaves the answer loss unchanged (`0.4968 → 0.4958` v3.2, `0.4805 → 0.4805` v3.3A on ScanNet val). Distance, nearest and direction scores are not geometry being read.

---

## Current Verified State (`v3.2.0`)

- **Latest Release:** Commit `5a69a88` on `main`, tag `v3.2.0` (`https://github.com/a052cWyzHp/splat-sense`).
- **Architecture (`native_3dgs_llm.py`):**
  - **3D Point Encoder (frozen):** `BAAI/Uni3D-Small` (`1024-d`, pure-PyTorch FPS/KNN, `190/190` keys) + `color_6d` (`6-d`) = `1030-d` semantic input.
  - **Geometry Input:** Canonical `[-1, 1]^3` unit-cube scene normalization (`scene_center` = object-centroid mean, `scene_scale` = max half-extent; `UNIT_CUBE_MAX_ABS_CORNER: 1.000000`), encoded by `FourierPositionalEncoder3D` (`150-d` from normalized `[cx, cy, cz, ex, ey, ez]`). Raw-unit Euclidean distance recovers deterministically via `raw_dist = norm_dist * scene_scale`.
  - **2-Token Disentangled Projector (`DisentangledProjector3D`, `19,161,402` trainable params):**
    - `<|obj_sem|>` (`sem_proj`: `11,834,381` params) ← `Uni3D-Small (1024-d) + color_6d (6-d)`
    - `<|obj_pos|>` (`pos_proj`: `7,327,021` params) ← `FourierPositionalEncoder3D (150-d)`
    - Prefix format: `<|scene_start|> [0]<|obj_sem|><|obj_pos|> [1]<|obj_sem|><|obj_pos|> ... <|scene_end|>`
  - **Foreground Extraction (3DGS scenes):** Tight `SAM 2.1 + FlashSplat` foreground Gaussian masks (`0.9674–0.9960` purity on 15/16 objects; floor-resting `slippers` `0.8822`) replacing v3.0 sphere crops.
  - **LLM Backbone:** `Qwen/Qwen3-4B` loaded in 4-bit NF4 (`bf16` compute) with QLoRA (`r=32, alpha=64`, `66,060,288` trainable params).
- **Dataset (`build_3dgs_dataset.py`, `/content/v3_2_dataset/`):**
  - `265` total scenes / `4,527` encoded objects: `250` ScanNet train rooms (`zahidpichen/scannet-dataset`) + `8` real/aug 3DGS train scenes (`room_3dgs`, `orchard_appleA`, 6 color-aug orchard).
  - Locked validation/test splits (`zero_leakage_verified = true`):
    - **5 locked ScanNet val rooms** (`scene0005_00`, `scene0013_00`, `scene0014_00`, `scene0016_00`, `scene0024_00`): `400` pool / `n=160` balanced eval.
    - **2 locked held-out real 3DGS rooms** (`presello_room`, `my_room`): `n=80` eval.
  - Training pairs: `12,000` Stage 1 (`grounding: 2,998`, `reverse: 2,932`, `color: 3,088`, `coord: 2,982`) and `32,000` Stage 2 (`perspective: 8,144`, `distance: 7,567`, `grounding: 6,393`, `nearest: 6,360`, `color: 3,163`, `ripeness: 373`).
  - Proven ruler span (`scene_scale`): `orchard_appleA=0.3161`, `appleB=0.3169`, `presello_room=0.6867`, `my_room=1.0997`, ScanNet median `2.854` (min `1.017`, max `7.692`), `room_3dgs=7.4154` (**10.8×** indoor 3DGS span).
- **Training Summary (Colab Pro `NVIDIA L4`, `bs=8, grad_accum=4, eff_bs=32`):**
  - **Stage 1 (projector-only):** `375` steps | loss `5.3349 → 0.6767` (min `0.6691` at step 325) | peak VRAM `6.17 GB` | `1,454.8 s`.
  - **Stage 2 (projector + QLoRA):** `1,000` steps | loss `2.6566 → 0.3352` (min `0.3298` at step 925) | peak VRAM `6.98 GB` | `6,909.8 s`.
- **Key Verified v3.2 Results (`results/v3_2_eval_results.json`, `iteration3_2_report.md`):**
  - Zero-API, zero-2D-render inference: `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `renders_2d_count = 0`, peak eval VRAM `4.44 GB`, load time `13.0 s`.

| Split & Model | Grounding | Norm Dist MAE (`≤0.25`) | Raw Dist MAE (`≤0.5u` / `≤1.0u`) | Nearest | 8-Octant Exact (`±45°`) | Color |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-Out 3DGS — v3.0 (`n=80`)** | `5.56%` | — | **`0.4815`** (`63.64%` / `68.18%`) | **`57.14%`** | **`33.33%`** (`61.11%`) | **`37.50%`** |
| **Held-Out 3DGS — v3.1 (`n=80`)** | **`22.22%`** | — | `1.2577` (`31.82%` / `31.82%`) | `14.29%` | `16.67%` (`55.56%`) | `0.00%` |
| **Held-Out 3DGS — v3.2 (`n=80`)** | `5.56%` | `0.4833` (`31.82%`) | **`0.4991`** (**`68.18%`** / **`86.36%`**) | `35.71%` | `5.56%` (**`66.67%`**) | **`37.50%`** |
| **ScanNet Val — v3.0 (`n=160`)** | `15.62%` | — | `1.0277` (`34.38%` / `59.38%`) | `34.38%` | **`25.00%`** (**`53.12%`**) | `9.38%` |
| **ScanNet Val — v3.1 (`n=160`)** | `15.62%` | — | `0.9382` (`34.38%` / **`62.50%`**) | **`43.75%`** | `18.75%` (`50.00%`) | `40.62%` |
| **ScanNet Val — v3.2 (`n=160`)** | **`40.62%`** | **`0.2711`** (**`59.38%`**) | **`0.8833`** (**`46.88%`** / `59.38%`) | `25.00%` | **`25.00%`** (**`53.12%`**) | **`62.50%`** |

---

## Repository Map

| Path | Role |
| :--- | :--- |
| `native_3dgs_llm.py` | Core v3.2 architecture: pure-PyTorch FPS/KNN `Uni3D-Small`, `normalize_scene_geom_6d_unit_cube`, `FourierPositionalEncoder3D`, 2-token `DisentangledProjector3D`, soft-token injection, `assert_zero_leakage`, checkpoint save/load |
| `build_3dgs_dataset.py` | 265-scene zero-leakage dataset builder with unit-cube normalization, tight FlashSplat mask loading, and locked val/test split parity |
| `extract_2d_crop_features.py` | v3.3A best-view 2D crop rendering + frozen SigLIP2 features |
| `run_train_v3_3a.py` / `run_eval_v3_3a.py` | Two-stage trainer (v3.4 options: `--projector_fp32 --lambda_coord 10 --coord_gain 1.0`; long runs: `--save_every 100 --resume_mirror <Drive path>`, then `--resume`) / zero-API evaluator (reads fusion mode, base model, and projector precision from the checkpoint config) |
| `compare_v3_2_v3_3a.py` | Paired v3.2 vs. v3.3A comparison, significance tests, and chart |
| `diagnose_token_usage.py` | Token-swap test: does the LLM actually read `<\|obj_sem\|>` and `<\|obj_pos\|>`? |
| `grpo_rewards.py` / `run_grpo_v3_3b.py` | v3.3B deterministic rewards (pure Python) / GRPO trainer |
| `run_grpo_v3_7.py` | **Parked for later, never run on a GPU; not the v3.7 color test.** GRPO for v3.5/v3.6 checkpoints: 180-token direction answers, step-by-step direction reward, coordinate loss kept on, save and resume |
| `test_grpo_v3_7_cpu.py` | CPU `pytest` suite for the parked GRPO trainer and its rewards (tiny random model, no GPU or network) |
| `compare_sft_vs_grpo.py` | Paired SFT vs. SFT+GRPO comparison, guess check, and chart |
| `test_v3_3b_gpu.py` | Live GPU checks for the GRPO trainer |
| `speed_v3_3c.py` / `quantize_w4_v3_3c.py` | v3.3C LoRA merge, HF/vLLM timing and scoring / 4-bit compression for vLLM |
| `speed_v3_6.py` | Speed benchmark per task for v3.5/v3.6, with a 180-token limit for direction answers (not yet run on a GPU) |
| `verify_worked_math.py` | Sorts each worked direction answer into one of 11 outcomes, to show which step went wrong |
| `test_v3_6_tools_cpu.py` | CPU `pytest` suite for the two tools above |
| `plot_speed_v3_3c.py` | v3.3C speed and accuracy tables and chart |
| `scenesplat_install_v3_3c.sh` / `scenesplat_check_v3_3c.py` | Isolated SceneSplat environment / forward-pass check with random weights |
| `gates_v3_4.py` / `compare_v3_4.py` | v3.4 pass/fail gates / v3.3C vs. v3.4 comparison and chart |
| `probe_direction_v3_4.py` | Tests whether direction is missing from the tokens or unused by the LLM |
| `test_v3_4_gpu.py` | Live GPU checks for the `fp32` projector and coordinate loss |
| `worked_directions_v3_5.py` / `dev_check_v3_5.py` | v3.5 direction answers that show their working / scoring on new training-room questions |
| `gates_v3_5.py` / `compare_v3_5.py` | v3.4 gates plus two stricter checks / v3.4 vs. v3.5 comparison and chart |
| `compare_v3_6.py` / `probe_height_v3_6.py` | v3.6 gates, comparisons with v3.2, v3.3A and v3.5, and chart / decodes object coordinates from the position tokens |
| `color_test_v3_7.py` / `color_probe_v3_7.py` / `color_compare_v3_7.py` | v3.7 larger color test and token check / trained-question and swapped-number checks / rule, comparison, and chart |
| `test_v3_3a_gpu.py` | Live GPU unit test (non-zero gradients, `0.0` reload difference) |
| `train_native_3dgs_llm.ipynb` | Two-stage Colab Pro `L4` trainer (Stage 1 projector-only, Stage 2 projector + `Qwen3-4B` QLoRA) |
| `eval_native_3dgs_llm.ipynb` | Zero-API, zero-2D-render evaluator producing merged JSON & 3-way comparison chart |
| `spatial_3dgs_v2_reasoning.ipynb` | v2.1 active 3D spatial reasoning agent (RANSAC floor alignment, BEV de-overlap, deterministic 3D math, `orchard_farm` mode, `viser`) |
| `video_to_3dgs_colab.ipynb` | Video-to-3DGS builder (`VGGT-1B + gsplat` pose-free / `COLMAP + gsplat`, blur rejection) |
| `spatial_3dgs_prototype.ipynb` | v1 multi-view 3DGS + SAM 2.1 + FlashSplat lookup prototype |
| `verify_notebook.py` | Pure-Python portable verification suite (30 tests: AST, JSON, 3D math, unit-cube bounds, leakage guard, doc placeholder checks) |
| `README.md` | Public overview, Colab badges, visual highlights, 3-way tables, credits |
| `COLAB_GUIDE.md` | Colab Pro setup, backends, and troubleshooting |
| `research_findings.md` | Foundational 3D grounding, language fields, and 3D MLLM literature survey |
| `video_to_3d_and_spatial_reasoning.md` | Video-to-3DGS vs. native video/3D spatial reasoning comparison |
| `overnight_report.md` | Iteration 1 report (v1 → v2) |
| `iteration2_report.md` | Iteration 2 report (v2.1 RANSAC, BEV, house tour, orchard ripeness) |
| `iteration3_report.md` | Iteration 3 report (v3.0 baseline native 3DGS-LLM) |
| `iteration3_1_report.md` | Iteration 3.1 report (2-token projector + FlashSplat controlled A/B) |
| `iteration3_2_report.md` | Iteration 3.2 report (unit-cube normalization + 250-room ScanNet scaling + 3-way benchmark) |
| `iteration3_3a_report.md` | Iteration 3.3A report (2D-crop fusion, v3.2 vs. v3.3A, position-token finding) |
| `iteration3_3b_report.md` | Iteration 3.3B report (GRPO, SFT vs. SFT+GRPO, guess check) |
| `iteration3_3c_report.md` | Iteration 3.3C report (serving speed, 0.6B student, SceneSplat check) |
| `iteration3_5_report.md` | Iteration 3.5 report (direction answers that show their working) |
| `iteration3_6_report.md` | Iteration 3.6 report (the v3.5 recipe on Qwen3-4B) |
| `iteration3_7_report.md` | Iteration 3.7 report (why color got worse) |
| `iteration3_4_report.md` | Iteration 3.4 report (position-token repair, three gates, direction probe) |
| `results/` | Committed charts & eval JSONs (`v3_eval_results.json`, `v3_1_eval_results.json`, `v3_2_eval_results.json`, `v3_3a_eval_results.json`, `v3_2_comparison.jpg`, `v3_3a_comparison.jpg`, etc.) |

---

## Hard Constraints (Never Break)

1. **Zero-API, Zero-2D-Render Pure-3D Eval:** Keep `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `renders_2d_count = 0` strictly asserted on pure-3D evaluation runs. Any future 2D-crop semantic fusion (`v3.3A`) MUST live behind an explicit opt-in toggle (e.g., `--enable_2d_fusion`) so pure-3D apples-to-apples comparisons remain intact.
2. **Strict Zero-Leakage Holdouts:** Never train on `presello_room`, `my_room`, or the 5 locked ScanNet val rooms (`scene0005_00`, `scene0013_00`, `scene0014_00`, `scene0016_00`, `scene0024_00`). Always assert `zero_leakage_verified = true` via `assert_zero_leakage`.
3. **Colab Pro `L4` Memory & Execution Discipline:**
   - Train with `bs=8, grad_accum=4`, 4-bit NF4 base weights, and `bf16` compute (`bs=16` OOMs on `L4` in Stage 2).
   - Set `SHOW_INLINE_PLOTS = False` during automated `colab-mcp` runs; save charts to disk / `results/`.
   - Launch long jobs as detached subprocesses logging to `/content/*.log` with periodic checkpoints.
4. **Always Verify Before Committing:** Run `python verify_notebook.py` from the repo root and confirm all tests pass before any commit.
5. **Strict Privacy:** Never commit, push, or embed personal room videos or `my_room` screenshots in code, reports, charts, or `README.md`. Keep `.gitignore` rules enforced (`my room/`, `results/my_room_*`, `my_room.*`) and confirm `git ls-files "*my*room*"` returns empty.
6. **Plain-English Rule:** Before writing code for any new ML technique, explain in **2–3 plain-English sentences** what goes in, what comes out, and why it is needed.

---

## Cross-Agent Handoff Protocol

- **Exclusive Access:** Never run Antigravity and Claude Code on this repository folder simultaneously.
- **Session-End Checklist:** At the end of every work session, the active agent MUST:
  1. Update `## Active Handoff State` below with: (a) what was completed, (b) latest commit/tag & checkpoint path on Drive/Colab, (c) known issues/blockers, and (d) the exact next task.
  2. Run `python verify_notebook.py` (all tests PASS).
  3. Verify zero personal media and zero API keys are staged (`git status -s`, `git ls-files "*my*room*"`).
  4. Commit and push to `origin main`.

---

## Active Handoff State

- **Handoff Direction:** Claude Code (`v3.7` color test complete) → **paused for the user's approval**
- **Timestamp:** `2026-12-23` (local, UTC+8)
- **(a) Completed in This Session:**
  - **v3.3A, v3.3B, v3.3C:** trained, evaluated, and reported (`iteration3_3a_report.md`, `iteration3_3b_report.md`, `iteration3_3c_report.md`).
  - **v3.4** (position-token repair on Qwen3-0.6B): trained, evaluated, and gated. Token-swap and shuffled-distance gates passed; the direction gate failed. Reported in `iteration3_4_report.md`.
  - **v3.5** (direction answers that show their working, Qwen3-0.6B): trained, evaluated, and gated. All three gates and both stricter checks passed. Reported in `iteration3_5_report.md`.
  - **v3.6** (the v3.5 recipe on Qwen3-4B): trained, evaluated, and gated. All three gates and both stricter checks passed. Reported in `iteration3_6_report.md`. The trainer can now save and resume.
  - **v3.7** (color test, Qwen3-0.6B): neither the 2D crops nor the point augmentation explains the poor color answers. Reported in `iteration3_7_report.md`.
  - **Merged into `main` from the cloud session:** `feat/v36-speed-verifier` (`speed_v3_6.py`, `verify_worked_math.py`) and `feat/v37-grpo-steps` (`run_grpo_v3_7.py`, **parked for later**, and the worked-steps reward in `grpo_rewards.py`). CPU tests only; neither the benchmark nor the GRPO trainer has run on a GPU.
- **(b) Latest Commit / Tag & Checkpoints:**
  - **Code:** tip of `main` (latest tag is still `v3.2.0`).
  - **v3.7 (Qwen3-0.6B, diagnostic):** `/content/ck/no_crop/stage2_final/` and `/content/ck/no_crop_no_aug/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_7_color_checkpoints/`. Scripts are in `/content/v37/`.
  - **v3.6 (Qwen3-4B):** `/content/checkpoints_v3_6/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_6_checkpoints/` (also holds `stage1/`, scripts, and raw results; `resume_stage2.pt` is a 1 GB mid-run save that is no longer needed). Colab scripts are in `/content/v36/`.
  - **Colab replaced the VM on 2026-12-22 at its 24-hour limit.** `/content` paths listed below for v3.5 and earlier are gone, except v3.3A `stage2_final`; use the Drive copies.
  - **v3.5 (Qwen3-0.6B):** `/content/v35_pilots/steps/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_5_checkpoints/stage2_final/` (its `dataset/` folder holds the rewritten questions). Colab scripts are in `/content/v35/`.
  - **v3.4 (Qwen3-0.6B):** `/content/checkpoints_v3_4/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_4_checkpoints/stage2_final/`. Colab scripts are in `/content/v34/`.
  - **v3.3C student (Qwen3-0.6B):** `/content/checkpoints_v3_3c_student/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_3c_checkpoints/student_06b/stage2_final/`. Load it with `model_id="Qwen/Qwen3-0.6B"`.
  - **v3.3B:** `/content/checkpoints_v3_3b/stage3_grpo/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_3b_checkpoints/stage3_grpo/`.
  - **v3.3A:** `/content/checkpoints_v3_3a/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_3a_checkpoints/` (also holds the dataset with crop features, scripts, and raw results).
  - **v3.2:** `/content/checkpoints_v3_2/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_2_checkpoints/stage2_final/`.
- **(c) Known Issues / Open Findings:**
  - **Extreme heights are misread (v3.6).** The low object in `my_room` is at `z = -0.84`; its token decodes to `-0.58` and the model writes `-0.21`. Only 0.1% of training objects sit below `-0.8`, which is the likely cause; not tested.
  - **v3.2, v3.3A, and v3.3B ignore the position token.** v3.4, v3.5 (0.6B), and v3.6 (4B) use it.
  - `appleB.ply` is not on Drive, so the orchard check was skipped for v3.6.
  - Object naming on held-out real 3DGS is still `0/11`, and swapping semantic tokens there barely raises the loss (v3.5 `0.790` → `0.806`; v3.6 `0.883` → `0.960`).
  - **SceneSplat is blocked on the user:** they must accept the terms at `https://huggingface.co/GaussianWorld/SceneSplat_checkpoint` and add a Hugging Face token to Colab Secrets. Never bypass the gate with mirrors.
  - vLLM `0.35.0` rejects `bitsandbytes`; use FP8 or `quantize_w4_v3_3c.py`. vLLM, llmcompressor, and SceneSplat each live in their own environment (`/content/vllm_env`, `/content/quant_env`, `/content/scenesplat/env`); do not install them into the main one.
  - **Color is poorly learned in every model (v3.7).** The best score is `58%` (v3.2). Removing the crops or the augmentation does not help at 0.6B. The drop from v3.2 to v3.3A and v3.6 is real, and its cause at 4B is still open.
  - 4 of the 8 held-out objects have labels that never appear in training.
  - `colab-mcp` closes its socket if one cell prints more than about 1 MB. Keep single outputs under 500 KB. If the link drops, call `open_colab_browser_connection` again; the VM keeps running.
- **(d) Exact Next Task (needs the user's approval; do not rerun GRPO before it):**
  1. On Qwen3-0.6B, train color answers that write the RGB numbers before the name; in a second run, add a color loss on `<|obj_sem|>`. Score with `color_test_v3_7.py` and set the pass mark before training.
  2. Test height augmentation (shifted or stretched `z`) for the misread heights.
  3. **Parked:** GRPO. Its rewards score geometry, which is now the strongest part. If the user approves it later, use `run_grpo_v3_7.py` (commands in its docstring), not `run_grpo_v3_3b.py`. First do a short GPU check with `--steps 2 --save_every 1 --dev_per_task 8` and a throwaway `--out_dir`.
