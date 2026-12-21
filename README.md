# Splat-Sense

![Version](https://img.shields.io/badge/version-v3.1.0-0ea5e9)
![3DGS](https://img.shields.io/badge/3D-Gaussian%20Splatting-10b981)
![LLM](https://img.shields.io/badge/LLM-Qwen3--4B%20QLoRA-6366f1)
![3D Encoder](https://img.shields.io/badge/Encoder-Uni3D--Small-f59e0b)
![Reconstruction](https://img.shields.io/badge/Reconstruction-VGGT--1B%20%2B%20gsplat-ec4899)
![Runtime](https://img.shields.io/badge/Runtime-Google%20Colab%20Pro-f97316)

**Giving LLMs native 3D spatial understanding over 3D Gaussian Splats (3DGS).**

Splat-Sense progresses through three Colab-Pro-friendly iterations:

- **v1 (`spatial_3dgs_prototype.ipynb`)** — Multi-view 3DGS rendering + VLM grounding + SAM 2.1 + FlashSplat 3D lifting & highlighting.
- **v2.1 (`spatial_3dgs_v2_reasoning.ipynb` + `video_to_3dgs_colab.ipynb`)** — Active 3D spatial reasoning agent with **RANSAC floor-plane alignment**, **de-overlapped top-down BEV cognitive maps**, deterministic **3D distance & 8-octant allocentric perspective math**, **video-to-3DGS reconstruction** (`VGGT-1B + gsplat`), and an **orchard apple ripeness grading** tool (`detect_and_grade_instances`).
- **v3.1 (`train_native_3dgs_llm.ipynb` + `eval_native_3dgs_llm.ipynb`)** — Disentangled **2-token projector** (`<|obj_sem|>` for `Uni3D-Small + color_6d`, `<|obj_pos|>` for `FourierPos6D`) + tight **`SAM 2.1 + FlashSplat` foreground masks** (`0.967–0.996` purity on 15/16 3DGS objects). Held-out 3DGS grounding **4× (`5.56% → 22.22%`)** and unseen ScanNet val color **4.3× (`9.38% → 40.62%`)** with zero 2D renders and zero external VLM APIs (`4.44 GB` peak VRAM).

---

## Visual Highlights

| v3.0 vs. v3.1 Controlled A/B Benchmark | v2.1 RANSAC Floor Alignment (`room.ply`) |
| :---: | :---: |
| ![v3.0 vs v3.1 A/B Comparison](results/v3_1_ab_comparison.jpg) | ![RANSAC Horizon Alignment A/B](results/ransac_horizon_ab.jpg) |

| House Tour 3DGS Spatial Grounding (`presello_room`) | Orchard Apple Ripeness Grading (`appleA`) |
| :---: | :---: |
| ![Presello Spatial Reasoning](results/presello_spatial.jpg) | ![Orchard Apple Ripeness v2](results/appleA_ripeness_v2.jpg) |

---

## v3.0 Results & Limitations

Trained live on Colab Pro (`NVIDIA L4`, `22.0 GB` VRAM) over **70 scenes / 1,075 objects / 34,000 Q&A pairs** (`7,500` Stage 1 + `26,500` Stage 2, zero-leakage holdout for 2 real 3DGS rooms and 5 ScanNet validation rooms):
- **Stage 1 (Projector-only, `12.6M` params):** `235` steps in `13.1 min`, peak VRAM **`5.73 GB`**, loss **`5.3419 → 0.7695`**
- **Stage 2 (Projector + `Qwen3-4B` QLoRA `r=32, alpha=64`, `78.7M` params):** `829` steps in `82.4 min`, peak VRAM **`6.55 GB`**, loss **`3.0581 → 0.4441`**
- **Zero-API Inference:** **`0` external VLM API calls**, **`0` 2D renders**, **`4.44 GB`** peak VRAM, **`3.47–3.63 s/q`** mean latency

| Split & Model | Grounding | Dist Parse / MAE / `≤0.5u` | Nearest | 8-Octant Exact (`±45°`) | Color |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Held-Out Real 3DGS — Base (`n=80`)** | `5.56%` | `0%` / — / `0%` | `64.29%`\* | `0.00%` (`0.00%`) | `0.00%` |
| **Held-Out Real 3DGS — v3.0 (`n=80`)** | **`5.56%`** | **`100%` / `0.4815` / `63.64%`** | **`57.14%`** | **`33.33%` (`61.11%`)** | **`37.50%`** |
| **Unseen ScanNet Val — Base (`n=160`)** | `0.00%` | `0%` / — / `0%` | `9.38%` | `0.00%` (`0.00%`) | `0.00%` |
| **Unseen ScanNet Val — v3.0 (`n=160`)** | **`15.62%`** | **`100%` / `1.0277` / `34.38%`** | **`34.38%`** | **`25.00%` (`53.12%`)** | **`9.38%`** |

*\*Note:* The untrained base model emitted `[0] [1] [2]...` placeholder enumerations on `nearest`, triggering a fallback ID match on 9/14 held-out items. By contrast, v3.0 generated structured distance-justified comparisons (see [iteration3_report.md](iteration3_report.md) for verbatim transcripts and full methodology).

### Known Limitations & v3.1 Roadmap
- **Open-vocabulary object naming is currently weak (`5.56%` held-out 3DGS / `15.62%` ScanNet val):** While native 3D **geometry** transferred well (`63.6%` distance `≤0.5u`, `61.1%` `±45°` octant accuracy vs. `0%` base), held-out 3DGS objects were **sphere-cropped** around centroids (mixing in background wall/floor Gaussians), unlike the clean ScanNet instance masks seen in training — causing labels to collapse toward frequent indoor priors (`"box"`, `"couch"`).
- **Small training scale & balanced orchard prior:** Only `55` indoor ScanNet rooms and `1` real orchard tree (`appleA` + 6 balanced color-augmented variants) were used, causing zero-shot `appleB` ripeness queries to fall back to a balanced `2 ripe / 2 turning / 2 unripe` prior instead of reading the redness score directly.
- **Single soft-token bottleneck & 1-epoch schedule:** Compressing shape (`1024`), color (`6`), and Fourier coordinates (`150`) into **one** token (`[2560]`) forces semantics and geometry to compete during alignment.
- **Inference latency (`~3.5 s/q`):** Greedy 4-bit NF4 decoding via Hugging Face `generate()` is unmerged and single-stream.
- **Planned v3.1 upgrades:** Split semantic and geometry soft tokens (2–4 tokens/object), swap sphere crops for tight **SAM 2.1 + FlashSplat** foreground masks, scale training data 10× (`500+` scenes with multi-epoch Stage 1 and unstratified orchard ratios), and pair native 3D grounding with a **deterministic Python math tool head**.

---

## Quick-Start & Repository Guide

### Colab Notebooks

| Notebook | Launch | Description |
| :--- | :---: | :--- |
| [spatial_3dgs_v2_reasoning.ipynb](spatial_3dgs_v2_reasoning.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/spatial_3dgs_v2_reasoning.ipynb) | **v2.1 Active 3D Spatial Reasoning Agent** (recommended for interactive queries, BEV maps, `orchard_farm` mode, and live `viser` viewer) |
| [video_to_3dgs_colab.ipynb](video_to_3dgs_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/video_to_3dgs_colab.ipynb) | **Video-to-3DGS Builder** (`VGGT-1B + gsplat` pose-free or `COLMAP + gsplat`, YouTube snippet support, adaptive blur rejection) |
| [train_native_3dgs_llm.ipynb](train_native_3dgs_llm.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/train_native_3dgs_llm.ipynb) | **v3.0 Two-Stage Trainer** (`Uni3D-Small` + `SwiGLU` projector + `Qwen3-4B` QLoRA on 70 scenes / 34,000 Q&A pairs) |
| [eval_native_3dgs_llm.ipynb](eval_native_3dgs_llm.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/eval_native_3dgs_llm.ipynb) | **v3.0 Zero-API Evaluator** comparing trained native 3DGS-LLM against untrained random-projector `Qwen3-4B` |
| [spatial_3dgs_prototype.ipynb](spatial_3dgs_prototype.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a052cWyzHp/splat-sense/blob/main/spatial_3dgs_prototype.ipynb) | **v1 Prototype** (lightweight single-turn lookup baseline) |

### Scripts, Guides & Reports

| File | Description |
| :--- | :--- |
| [native_3dgs_llm.py](native_3dgs_llm.py) | Core v3.0 architecture (pure-PyTorch FPS/KNN `Uni3D-Small`, Fourier pos encoding, SwiGLU projector, soft-token injection, checkpoint save/load) |
| [build_3dgs_dataset.py](build_3dgs_dataset.py) | 70-scene / 1,075-object / 34,000-pair zero-leakage dataset builder |
| [COLAB_GUIDE.md](COLAB_GUIDE.md) | Step-by-step Google Colab Pro setup, API backends, and troubleshooting |
| [research_findings.md](research_findings.md) | Foundational literature survey on 3D visual grounding, 3DGS language fields, and 3D MLLMs |
| [video_to_3d_and_spatial_reasoning.md](video_to_3d_and_spatial_reasoning.md) | Comparison of video-to-3DGS pipelines vs. native video/3D spatial reasoning models |
| [overnight_report.md](overnight_report.md) | Iteration 1 report (v1 → v2 active spatial reasoning agent) |
| [iteration2_report.md](iteration2_report.md) | Iteration 2 report (v2.1 RANSAC alignment, BEV de-overlap, house tour, orchard ripeness) |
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
