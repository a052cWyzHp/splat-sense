# Splat-Sense

![Version](https://img.shields.io/badge/version-v3.2.0-0ea5e9)
![3DGS](https://img.shields.io/badge/3D-Gaussian%20Splatting-10b981)
![LLM](https://img.shields.io/badge/LLM-Qwen3--4B%20QLoRA-6366f1)
![3D Encoder](https://img.shields.io/badge/Encoder-Uni3D--Small-f59e0b)
![Reconstruction](https://img.shields.io/badge/Reconstruction-VGGT--1B%20%2B%20gsplat-ec4899)
![Runtime](https://img.shields.io/badge/Runtime-Google%20Colab%20Pro-f97316)

**Giving LLMs native 3D spatial understanding over 3D Gaussian Splats (3DGS).**

Splat-Sense progresses through three Colab-Pro-friendly iterations:

- **v1 (`spatial_3dgs_prototype.ipynb`)** — Multi-view 3DGS rendering + VLM grounding + SAM 2.1 + FlashSplat 3D lifting & highlighting.
- **v2.1 (`spatial_3dgs_v2_reasoning.ipynb` + `video_to_3dgs_colab.ipynb`)** — Active 3D spatial reasoning agent with **RANSAC floor-plane alignment**, **de-overlapped top-down BEV cognitive maps**, deterministic **3D distance & 8-octant allocentric perspective math**, **video-to-3DGS reconstruction** (`VGGT-1B + gsplat`), and an **orchard apple ripeness grading** tool (`detect_and_grade_instances`).
- **v3.2 (`train_native_3dgs_llm.ipynb` + `eval_native_3dgs_llm.ipynb`)** — Disentangled **2-token projector** (`<|obj_sem|>` for `Uni3D-Small + color_6d`, `<|obj_pos|>` for `FourierPos6D`) + tight **`SAM 2.1 + FlashSplat` foreground masks** + canonical **`[-1, 1]` unit-cube scene normalization** + **250-room ScanNet scaling** (`265` scenes, `4,527` objects, `44,000` training pairs). Cured v3.1's 3DGS distance regression (`1.2577 → 0.4991`, `≤0.5u 68.18%`, `≤1.0u 86.36%`) and boosted unseen ScanNet val grounding (`15.62% → 40.62%`) and color (`9.38% → 62.50%`) with zero 2D renders and zero external VLM APIs (`4.44 GB` peak VRAM).

- **v3.3A (experimental, opt-in)** — Adds one 2D crop feature per object (frozen `SigLIP2`) to `<|obj_sem|>`. Results are mixed, so v3.2 remains the reference model. See [iteration3_3a_report.md](iteration3_3a_report.md).
- **v3.3B (experimental)** — Adds a GRPO stage with automatic geometry rewards. Distance error drops, but the model still ignores object positions. See [iteration3_3b_report.md](iteration3_3b_report.md).
- **v3.3C (experimental)** — Cuts answer time from about 3.7 s to 322 ms (4B) or 166 ms (0.6B student) with vLLM. See [iteration3_3c_report.md](iteration3_3c_report.md).
- **v3.4 (experimental)** — Repairs the position token on the 0.6B model. Distance answers now come from geometry; direction answers do not yet. See [iteration3_4_report.md](iteration3_4_report.md).
- **v3.5 (experimental)** — Fixes direction answers on the 0.6B model by showing the working first. See [iteration3_5_report.md](iteration3_5_report.md).
- **v3.6 (experimental)** — Applies the v3.4 and v3.5 fixes to Qwen3-4B. Best direction, distance and nearest-object results so far; color is still worse than in v3.2. See [iteration3_6_report.md](iteration3_6_report.md).
- **v3.7 (diagnostic)** — Tests why color answers are weak. Neither the image crops nor the training augmentation is the cause on the 0.6B model; color was never properly learned. See [iteration3_7_report.md](iteration3_7_report.md).

---

## Visual Highlights

| v3.0 vs. v3.1 vs. v3.2 Benchmark | v2.1 RANSAC Floor Alignment (`room.ply`) |
| :---: | :---: |
| ![v3.0 vs v3.1 vs v3.2 Benchmark](results/v3_2_comparison.jpg) | ![RANSAC Horizon Alignment A/B](results/ransac_horizon_ab.jpg) |

| House Tour 3DGS Spatial Grounding (`presello_room`) | Orchard Apple Ripeness Grading (`appleA`) |
| :---: | :---: |
| ![Presello Spatial Reasoning](results/presello_spatial.jpg) | ![Orchard Apple Ripeness v2](results/appleA_ripeness_v2.jpg) |

---

## v3.0 → v3.1 → v3.2 Results & Limitations

Trained live on Colab Pro (`NVIDIA L4`, `22.0 GB` VRAM) with **zero-API, zero-2D-render inference** (`0` external VLM calls, `0` 2D renders, `4.44 GB` peak eval VRAM, `~3.5–3.8 s/q` mean latency). v3.2 scales training to **265 scenes / 4,527 objects / 44,000 Q&A pairs** (`12,000` Stage 1 + `32,000` Stage 2, zero-leakage holdout for 2 real 3DGS rooms and 5 locked ScanNet validation rooms):
- **v3.2 Stage 1 (Disentangled Projector, `19.16M` params):** `375` steps in `24.2 min`, peak VRAM **`6.17 GB`**, loss **`5.3349 → 0.6767`**
- **v3.2 Stage 2 (Projector + `Qwen3-4B` QLoRA `r=32, alpha=64`, `85.2M` params):** `1,000` steps in `115.2 min`, peak VRAM **`6.98 GB`**, loss **`2.6566 → 0.3352`**

### Held-Out Real 3DGS (`n=80`, `presello_room` + `my_room`)

| Model | Grounding | Norm Dist MAE (`≤0.25`) | Raw Dist MAE (`≤0.5u` / `≤1.0u`) | Nearest | 8-Octant Exact (`±45°`) | Color |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen3-4B`** | `5.56%` | — | — (`0%` / `0%`) | `64.29%`\* | `0.00%` (`0.00%`) | `0.00%` |
| **v3.0 (`1-Tok + Sph`, 55 SN)** | `5.56%` | — | **`0.4815`** (`63.64%` / `68.18%`) | **`57.14%`** | **`33.33%`** (`61.11%`) | **`37.50%`** |
| **v3.1 (`2-Tok + FS`, 55 SN)** | **`22.22%`** | — | `1.2577` (`31.82%` / `31.82%`) | `14.29%` | `16.67%` (`55.56%`) | `0.00%` |
| **v3.2 (`UnitCube + 250 SN`)** | `5.56%` | `0.4833` (`31.82%`) | **`0.4991`** (**`68.18%`** / **`86.36%`**) | `35.71%` | `5.56%` (**`66.67%`**) | **`37.50%`** |

### Unseen ScanNet Validation (`n=160`, 5 Locked Rooms)

| Model | Grounding | Norm Dist MAE (`≤0.25`) | Raw Dist MAE (`≤0.5u` / `≤1.0u`) | Nearest | 8-Octant Exact (`±45°`) | Color |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen3-4B`** | `0.00%` | — | — (`0%` / `0%`) | `9.38%` | `0.00%` (`0.00%`) | `0.00%` |
| **v3.0 (`1-Tok + Sph`, 55 SN)** | `15.62%` | — | `1.0277` (`34.38%` / `59.38%`) | `34.38%` | **`25.00%`** (**`53.12%`**) | `9.38%` |
| **v3.1 (`2-Tok + FS`, 55 SN)** | `15.62%` | — | `0.9382` (`34.38%` / **`62.50%`**) | **`43.75%`** | `18.75%` (`50.00%`) | `40.62%` |
| **v3.2 (`UnitCube + 250 SN`)** | **`40.62%`** | **`0.2711`** (**`59.38%`**) | **`0.8833`** (**`46.88%`** / `59.38%`) | `25.00%` | **`25.00%`** (**`53.12%`**) | **`62.50%`** |

*\*Note:* The untrained base model emitted `[0] [1] [2]...` placeholder enumerations on `nearest`, triggering a fallback ID match on 9/14 held-out items (`0%` parse rate on distance/perspective). See [iteration3_2_report.md](iteration3_2_report.md) for verbatim transcripts, `scene_scale` analysis, and full methodology.

### v3.3A Experiment: Optional 2D-Crop Fusion

| Metric | Held-out 3DGS v3.2 → v3.3A | ScanNet val v3.2 → v3.3A |
| :--- | :---: | :---: |
| Grounding | `5.56%` → `22.22%` | `40.62%` → `50.00%` |
| Raw distance MAE (lower is better) | `0.4991` → `0.6254` | `0.8833` → `1.0416` |
| Nearest | `35.71%` → `50.00%` | `25.00%` → `40.62%` |
| 8-octant exact | `5.56%` → `22.22%` | `25.00%` → `9.38%` |
| Color | `37.50%` → `12.50%` | `62.50%` → `37.50%` |

None of the gains is statistically significant on these small question sets, while distance error is measurably worse. The experiment also showed that **both v3.2 and v3.3A ignore the position token**: swapping positions between objects does not change the answer loss. Distance, nearest, and direction scores in the tables above should be read as learned averages rather than geometric reasoning. Fixing this is the recommended next step. [Full report](iteration3_3a_report.md) · [Chart](results/v3_3a_comparison.jpg)

### v3.3B Experiment: GRPO with Deterministic Rewards

| Metric | Held-out 3DGS v3.3A → v3.3B | ScanNet val v3.3A → v3.3B |
| :--- | :---: | :---: |
| Grounding | `22.22%` → `22.22%` | `50.00%` → `50.00%` |
| Raw distance MAE (lower is better) | `0.6254` → `0.4193` | `1.0416` → `0.9547` |
| Nearest | `50.00%` → `50.00%` | `40.62%` → `40.62%` |
| 8-octant exact | `22.22%` → `5.56%` | `9.38%` → `25.00%` |

The distance gain is a better typical guess, not geometry: shuffling the held-out answers between questions gives the same error. [Full report](iteration3_3b_report.md) · [Chart](results/v3_3b_comparison.jpg)

### v3.3C Experiment: Serving Speed

| Setup | Mean time per question | Grounding, held-out | Grounding, ScanNet val |
| :--- | :---: | :---: | :---: |
| Current: 4B NF4 + LoRA | `3748 ms` | `22.22%` | `50.00%` |
| 4B merged `bf16`, vLLM | `832 ms` | `22.22%` | `40.62%` |
| 4B 4-bit, vLLM | `322 ms` | `22.22%` | `46.88%` |
| Qwen3-0.6B student, vLLM | **`166 ms`** | `22.22%` | `37.50%` |

The accuracy differences in this table are not statistically significant. The student is also the first recent model that partly reads object positions. [Full report](iteration3_3c_report.md) · [Chart](results/v3_3c_speed.jpg)

### v3.6 Experiment: The Repaired Recipe on Qwen3-4B

| Metric | Held-out 3DGS v3.2 → v3.6 | ScanNet val v3.2 → v3.6 |
| :--- | :---: | :---: |
| 8-octant exact | `5.56%` → **`100.00%`** | `25.00%` → **`96.88%`** |
| Distance MAE, normalized (lower is better) | `0.4833` → **`0.1422`** | `0.2711` → **`0.0536`** |
| Nearest object | `35.71%` → **`85.71%`** | `25.00%` → **`75.00%`** |
| Grounding | `5.56%` → `16.67%` | `40.62%` → `50.00%` |
| Color | **`37.50%`** → `12.50%` | **`62.50%`** → `37.50%` |

This is the first 4B model here that uses object positions. The grounding changes are not statistically significant, and it still gives none of the 11 held-out objects its exact name. v3.6 also uses the opt-in 2D crop features, which v3.2 does not. [Full report](iteration3_6_report.md) · [Chart](results/v3_6_comparison.jpg)

### v3.5 Experiment: Direction Answers That Show Their Working (Qwen3-0.6B)

| Metric | Held-out 3DGS v3.4 → v3.5 | ScanNet val v3.4 → v3.5 |
| :--- | :---: | :---: |
| 8-octant exact | `5.56%` → **`88.89%`** | `25.00%` → **`87.50%`** |
| 8-octant within 45° | `61.11%` → **`100.00%`** | `53.12%` → **`93.75%`** |
| Distance MAE, normalized (lower is better) | **`0.1358`** → `0.1746` | `0.1592` → **`0.1094`** |

The model writes the coordinates, headings and bearing before naming a direction, so it no longer answers "directly in front" to everything. Distance error got worse in the held-out rooms, and direction answers take about 4.4 times as long. [Full report](iteration3_5_report.md) · [Chart](results/v3_5_comparison.jpg)

### v3.4 Experiment: Position-Token Repair (Qwen3-0.6B)

| Metric | Held-out 3DGS v3.3C → v3.4 | ScanNet val v3.3C → v3.4 |
| :--- | :---: | :---: |
| Distance MAE, normalized (lower is better) | `0.3251` → **`0.1358`** | `0.2795` → **`0.1592`** |
| Correlation of predicted and true distance | `0.08` → **`0.87`** | `0.33` → **`0.87`** |
| Loss increase when positions are swapped | `+0.119` → **`+0.267`** | `+0.044` → **`+0.197`** |
| 8-octant exact | `5.56%` → `5.56%` | `25.00%` → `25.00%` |

The model now reads object positions for coordinates and distances. Direction questions still fail: it answers "directly in front" 49 of 50 times. [Full report](iteration3_4_report.md) · [Chart](results/v3_4_comparison.jpg)

### Key Findings & v3.3 Roadmap
- **Unit-cube `[-1, 1]` normalization cured cross-domain scale overfitting:** Putting metric ScanNet and arbitrary-scale VGGT-1B (`10.8×` `scene_scale` span between `presello_room=0.6867` and `room_3dgs=7.4154`) on the same ruler cut held-out 3DGS raw distance MAE by **60.3%** (`1.2577 → 0.4991`, `≤0.5u 68.18%`, `≤1.0u 86.36%`) and set new ScanNet distance bests (`norm MAE 0.2711`, `raw MAE 0.8833`).
- **250-room ScanNet scaling strongly lifted *in-domain* semantics:** Unseen ScanNet grounding surged **`15.62% → 40.62%`** (`fwd 10% → 15% → 50.0%`) and color surged **`9.38% → 40.62% → 62.50%`**, with bearing MAE improving to **`62.86°`**.
- **Domain imbalance (ScanNet:3DGS `55:1 → 250:1`):** Scaling ScanNet while keeping only **1** indoor real-3DGS training scene (`room_3dgs`) pulled held-out real-3DGS grounding back from **`22.22%` → `5.56%`** and diluted orchard `ripeness` to `1.2%` of Stage 2 (causing `appleB` to emit a memorized `Total 12: 4/4/4` template).
- **Planned v3.3 upgrades:** Add 15–30 reconstructed indoor real-3DGS training scenes (with tight `SAM 2.1 + FlashSplat` masks), apply 3DGS-style point-cloud augmentations (floaters, Gaussian jitter, occlusion dropout) to ScanNet, add pairwise distance/ranking loss for `nearest`, and diversify orchard geometries/cluster counts.

---

## Quick-Start & Repository Guide

### Colab Notebooks

| Notebook | Launch | Description |
| :--- | :---: | :--- |
| [spatial_3dgs_v2_reasoning.ipynb](spatial_3dgs_v2_reasoning.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/spatial_3dgs_v2_reasoning.ipynb) | **v2.1 Active 3D Spatial Reasoning Agent** (recommended for interactive queries, BEV maps, `orchard_farm` mode, and live `viser` viewer) |
| [video_to_3dgs_colab.ipynb](video_to_3dgs_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/video_to_3dgs_colab.ipynb) | **Video-to-3DGS Builder** (`VGGT-1B + gsplat` pose-free or `COLMAP + gsplat`, YouTube snippet support, adaptive blur rejection) |
| [train_native_3dgs_llm.ipynb](train_native_3dgs_llm.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/train_native_3dgs_llm.ipynb) | **v3.2 Two-Stage Trainer** (`Uni3D-Small` + 2-token `DisentangledProjector3D` + `Qwen3-4B` QLoRA on 265 unit-cube-normalized scenes / 44,000 Q&A pairs) |
| [eval_native_3dgs_llm.ipynb](eval_native_3dgs_llm.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/eval_native_3dgs_llm.ipynb) | **v3.2 Zero-API Evaluator** reporting normalized & rescaled raw-unit metrics in a 3-way v3.0 vs. v3.1 vs. v3.2 benchmark |
| [spatial_3dgs_prototype.ipynb](spatial_3dgs_prototype.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/spatial_3dgs_prototype.ipynb) | **v1 Prototype** (lightweight single-turn lookup baseline) |

### Scripts, Guides & Reports

| File | Description |
| :--- | :--- |
| [native_3dgs_llm.py](native_3dgs_llm.py) | Core v3.2 architecture (pure-PyTorch FPS/KNN `Uni3D-Small`, unit-cube `[-1, 1]` normalization, Fourier pos encoding, 2-token `DisentangledProjector3D`, soft-token injection, checkpoint save/load) |
| [build_3dgs_dataset.py](build_3dgs_dataset.py) | 265-scene / 4,527-object / 44,000-pair zero-leakage unit-cube dataset builder with tight FlashSplat masks and fixed val/test splits |
| [COLAB_GUIDE.md](COLAB_GUIDE.md) | Step-by-step Google Colab Pro setup, API backends, and troubleshooting |
| [research_findings.md](research_findings.md) | Foundational literature survey on 3D visual grounding, 3DGS language fields, and 3D MLLMs |
| [video_to_3d_and_spatial_reasoning.md](video_to_3d_and_spatial_reasoning.md) | Comparison of video-to-3DGS pipelines vs. native video/3D spatial reasoning models |
| [overnight_report.md](overnight_report.md) | Iteration 1 report (v1 → v2 active spatial reasoning agent) |
| [iteration2_report.md](iteration2_report.md) | Iteration 2 report (v2.1 RANSAC alignment, BEV de-overlap, house tour, orchard ripeness) |
| [iteration3_5_report.md](iteration3_5_report.md) | Iteration 3.5 report (direction answers that show their working) |
| [iteration3_6_report.md](iteration3_6_report.md) | Iteration 3.6 report (the v3.5 recipe on Qwen3-4B) |
| [iteration3_7_report.md](iteration3_7_report.md) | Iteration 3.7 report (why color got worse) |
| [iteration3_4_report.md](iteration3_4_report.md) | Iteration 3.4 report (position-token repair, three pass/fail gates) |
| [iteration3_3c_report.md](iteration3_3c_report.md) | Iteration 3.3C report (serving speed, 0.6B student, SceneSplat check) |
| [iteration3_3b_report.md](iteration3_3b_report.md) | Iteration 3.3B report (GRPO with deterministic rewards, SFT vs. SFT+GRPO) |
| [iteration3_3a_report.md](iteration3_3a_report.md) | Iteration 3.3A report (optional 2D-crop fusion, v3.2 vs. v3.3A, position-token finding) |
| [iteration3_2_report.md](iteration3_2_report.md) | Iteration 3.2 report (unit-cube `[-1, 1]` normalization, 250-room ScanNet scaling, 3-way v3.0/v3.1/v3.2 benchmark) |
| [iteration3_1_report.md](iteration3_1_report.md) | Iteration 3.1 report (controlled A/B: 2-token disentangled projector + tight FlashSplat masks vs. v3.0) |
| [iteration3_report.md](iteration3_report.md) | Iteration 3 report (v3.0 native 3DGS-LLM live training, zero-API benchmark, and v3.1 roadmap) |

---

## Credits & Acknowledgments

Splat-Sense builds on open-source research, models, and community tools:

- **3D Reconstruction & Rendering**
  - [`gsplat`](https://github.com/nerfstudio-project/gsplat) (Nerfstudio / Ye et al.) — fast differentiable 3D Gaussian Splatting rasterizer
  - [`VGGT-1B`](https://github.com/facebookresearch/vggt) (Meta AI / Wang et al.) — pose-free visual geometry & camera reconstruction
  - [`COLMAP`](https://colmap.github.io/) / [`pycolmap`](https://github.com/colmap/pycolmap) — Structure-from-Motion camera calibration
  - [`viser`](https://github.com/nerfstudio-project/viser) (Nerfstudio) — interactive browser-based 3DGS viewer
  - [`SuperSplat`](https://superspl.at/editor) (PlayCanvas) — browser 3DGS editor & sharing
- **3D Segmentation & Lifting**
  - [`SAM 2.1`](https://github.com/facebookresearch/sam2) (Meta AI) — promptable 2D segmentation masks
  - `FlashSplat` (Shen et al.) — autograd multi-view lifting of 2D masks to 3D Gaussians
- **Native 3DGS-LLM Modality (v3.0)**
  - [`BAAI/Uni3D`](https://huggingface.co/BAAI/Uni3D) (`Uni3D-Small`, Zhou et al.) — 3D point-cloud feature encoder
  - [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (Alibaba Qwen Team) — open-weight LLM backbone
  - [`PyTorch`](https://pytorch.org/) & Hugging Face ecosystem (`transformers`, `peft`, `bitsandbytes`, `timm`)
- **Datasets & Sample Media**
  - `ScanNet` (Dai et al., accessed via [`zahidpichen/scannet-dataset`](https://huggingface.co/datasets/zahidpichen/scannet-dataset))
  - Sample `room.ply` ([`dylanebert/3dgs`](https://huggingface.co/datasets/dylanebert/3dgs))
  - Presello House Tour 552 (*"Smart Space Planning"*, [YouTube `oMkt2as_kFE`](https://www.youtube.com/watch?v=oMkt2as_kFE))
  - 4K Apple Orchard Walking Tour (*Honeycrisp & Cosmic Crisp*, [YouTube `XXoqDWOo2S8`](https://www.youtube.com/watch?v=XXoqDWOo2S8))
- **VLM Backend (v1–v2.1)**
  - `Google Gemini 3.7 Flash` via [`OpenRouter`](https://openrouter.ai/)
- **Research Foundations**
  - `3D-LLM`, `LLaVA-3D`, `Video-3D LLM`, `SceneSplat`, `LangSplat`, `VLM-3R`, `FruitNeRF`, and `FruitGaussian` — full notes in [research_findings.md](research_findings.md) and [video_to_3d_and_spatial_reasoning.md](video_to_3d_and_spatial_reasoning.md)

---

## Privacy Note

Personal room capture videos and rendered screenshots are intentionally excluded from this repository via `.gitignore`.
