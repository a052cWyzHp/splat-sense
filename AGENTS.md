# AGENTS.md — Shared Source of Truth (Splat-Sense)

This file is the canonical context, constraint sheet, and handoff log shared across **Antigravity** and **Claude Code** when working on **Splat-Sense**. Read this file first before making any edits.

---

## Project North Star

Build a **native 3D spatial reasoning modality** inside open-weight `Qwen/Qwen3-4B` over **3D Gaussian Splats (3DGS)**—allowing the LLM to directly read 3D object tokens and answer grounding, distance, nearest-neighbor, allocentric perspective, color, and ripeness questions—running **100% on Google Colab Pro (`NVIDIA L4`, 22.0 GB VRAM)**.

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
| `train_native_3dgs_llm.ipynb` | Two-stage Colab Pro `L4` trainer (Stage 1 projector-only, Stage 2 projector + `Qwen3-4B` QLoRA) |
| `eval_native_3dgs_llm.ipynb` | Zero-API, zero-2D-render evaluator producing merged JSON & 3-way comparison chart |
| `spatial_3dgs_v2_reasoning.ipynb` | v2.1 active 3D spatial reasoning agent (RANSAC floor alignment, BEV de-overlap, deterministic 3D math, `orchard_farm` mode, `viser`) |
| `video_to_3dgs_colab.ipynb` | Video-to-3DGS builder (`VGGT-1B + gsplat` pose-free / `COLMAP + gsplat`, blur rejection) |
| `spatial_3dgs_prototype.ipynb` | v1 multi-view 3DGS + SAM 2.1 + FlashSplat lookup prototype |
| `verify_notebook.py` | Pure-Python portable verification suite (19 tests: AST, JSON, 3D math, unit-cube bounds, leakage guard, doc placeholder checks) |
| `README.md` | Public overview, Colab badges, visual highlights, 3-way tables, credits |
| `COLAB_GUIDE.md` | Colab Pro setup, backends, and troubleshooting |
| `research_findings.md` | Foundational 3D grounding, language fields, and 3D MLLM literature survey |
| `video_to_3d_and_spatial_reasoning.md` | Video-to-3DGS vs. native video/3D spatial reasoning comparison |
| `overnight_report.md` | Iteration 1 report (v1 → v2) |
| `iteration2_report.md` | Iteration 2 report (v2.1 RANSAC, BEV, house tour, orchard ripeness) |
| `iteration3_report.md` | Iteration 3 report (v3.0 baseline native 3DGS-LLM) |
| `iteration3_1_report.md` | Iteration 3.1 report (2-token projector + FlashSplat controlled A/B) |
| `iteration3_2_report.md` | Iteration 3.2 report (unit-cube normalization + 250-room ScanNet scaling + 3-way benchmark) |
| `results/` | Committed charts & eval JSONs (`v3_eval_results.json`, `v3_1_eval_results.json`, `v3_2_eval_results.json`, `v3_2_comparison.jpg`, etc.) |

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

- **Handoff Direction:** Antigravity (`v3.2.0`) → **Claude Code (`v3.3A` / `v3.3B`)**
- **Timestamp:** `2026-12-22T04:38+08:00`
- **(a) Completed in This Session:**
  - Finished v3.2 Stage 1 (`375/375`, loss `0.6767`) & Stage 2 (`1,000/1,000`, loss `0.3352`) on Colab Pro `L4`.
  - Completed zero-API, zero-2D-render v3.2 evaluation (`n=80` held-out 3DGS + `n=160` ScanNet val + unseen `appleB.ply`), generated & visually audited `results/v3_2_comparison.jpg`, saved `results/v3_2_eval_results.json` (SHA-256 verified), wrote `iteration3_2_report.md`, updated `README.md`, committed & pushed `v3.2.0` (`5a69a88`, tag `v3.2.0`).
  - Created `AGENTS.md`, `CLAUDE.md`, and promoted portable `verify_notebook.py` to repo root.
- **(b) Latest Commit / Tag & Checkpoints:**
  - **Code:** `main` at `5a69a88` (tag `v3.2.0`) plus this handoff docs commit.
  - **Colab Checkpoint:** `/content/checkpoints_v3_2/stage2_final/` (`projector.pt` `38.33 MB`, `lora_adapter/` `1,817.45 MB`, `config.json`).
  - **Google Drive Backup:** `/content/drive/MyDrive/spatial_3dgs_v3_2_checkpoints/stage2_final/`.
  - **Colab Dataset:** `/content/v3_2_dataset/` (`v3_dataset`, `v3_1_dataset`, `v3_1_flashsplat_masks.pt`, `v3_eval_results.json`, and `v3_1_eval_results.json` also preserved on `/content/`).
- **(c) Known Issues / Open Findings from v3.2:**
  - **ScanNet→3DGS domain imbalance (`55:1 → 250:1`):** With still only `1` indoor real-3DGS training scene (`room_3dgs`), held-out real-3DGS grounding dropped back from `22.22%` (v3.1) to `5.56%` (v3.2), even as unseen ScanNet grounding surged to `40.62%` and color to `62.50%`.
  - **Distance mean collapse (`0.60–0.70`):** Predictions cluster near the normalized mean distance, keeping MAE strong (`0.4991` raw / `0.2711` norm) while weakening `nearest` ranking (`25.00%` ScanNet, `35.71%` held-out).
  - **Orchard dilution:** `ripeness` fell to `1.2%` of Stage 2 (`373 / 32,000`), causing unseen `appleB.ply` to emit a memorized `Total 12: 4/4/4` template and `-0.41` redness score.
  - **Note on local repo:** Remember `git` stores only code, reports, and `results/*.jpg`/`*.json` — `.ply`, `.pt`, `.pth`, and `.safetensors` are gitignored.
- **(d) Exact Next Task for Claude Code (`v3.3`):**
  1. Read `AGENTS.md` and `iteration3_2_report.md` first.
  2. Ask/confirm with the user which track to execute first:
     - **`v3.3A` — 2D+3D Semantic Fusion (behind explicit toggle) & 3DGS Domain Closing:** Add an opt-in multi-view 2D-crop vision token / feature fusion path alongside `<|obj_sem|><|obj_pos|>`, OR expand real 3DGS indoor training scenes + 3DGS-style ScanNet point augmentations (floaters, Gaussian jitter, occlusion dropout) while keeping pure-3D eval mode intact as the baseline.
     - **`v3.3B` — Verifiable-Reward GRPO RL (deterministic Python rewards):** Fine-tune from `/content/checkpoints_v3_2/stage2_final/` using deterministic programmatic rewards on Euclidean distance error, `nearest` binary ranking accuracy, and 8-octant angular bearing error (plus exact unit-cube recovery check) to break the `0.60–0.70` distance collapse.
  3. Remember the **Plain-English Rule** before writing any new ML code, run all Colab jobs with `SHOW_INLINE_PLOTS = False`, preserve all hard constraints, update `## Active Handoff State`, run `python verify_notebook.py`, and commit/push on completion.
