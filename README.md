# Splat-Sense

**Giving LLMs native 3D spatial understanding over 3D Gaussian Splats (3DGS).**

Splat-Sense progresses through three Colab-Pro-friendly iterations:

- **v1 (`spatial_3dgs_prototype.ipynb`)** — Multi-view 3DGS rendering + VLM grounding + SAM 2.1 + FlashSplat 3D lifting & highlighting.
- **v2.1 (`spatial_3dgs_v2_reasoning.ipynb` + `video_to_3dgs_colab.ipynb`)** — Active 3D spatial reasoning agent with **RANSAC floor-plane alignment**, **de-overlapped top-down BEV cognitive maps**, deterministic **3D distance & 8-octant allocentric perspective math**, **video-to-3DGS reconstruction** (`VGGT-1B + gsplat`), and an **orchard apple ripeness grading** tool (`detect_and_grade_instances`).
- **v3.0 (`train_native_3dgs_llm.ipynb` + `eval_native_3dgs_llm.ipynb`)** — Native 3DGS-LLM modality combining frozen **`BAAI/Uni3D-Small`** object features, **Fourier 3D positional encodings**, a **2-layer SwiGLU projector**, and **`Qwen/Qwen3-4B` QLoRA (`r=32, alpha=64`)** running with **zero 2D renders** and **zero external VLM API calls** at inference (`4.44 GB` peak VRAM).

---

## Visual Highlights

| v3.0 Native 3DGS-LLM Training & Zero-API Benchmark | v2.1 RANSAC Floor Alignment (`room.ply`) |
| :---: | :---: |
| ![v3.0 Training Curves and Benchmark](results/v3_training_and_benchmark.jpg) | ![RANSAC Horizon Alignment A/B](results/ransac_horizon_ab.jpg) |

| House Tour 3DGS Spatial Grounding (`presello_room`) | Orchard Apple Ripeness Grading (`appleA`) |
| :---: | :---: |
| ![Presello Spatial Reasoning](results/presello_spatial.jpg) | ![Orchard Apple Ripeness v2](results/appleA_ripeness_v2.jpg) |

---

## Quick-Start & Repository Guide

| File | Description |
| :--- | :--- |
| [spatial_3dgs_v2_reasoning.ipynb](spatial_3dgs_v2_reasoning.ipynb) | **v2.1 Active 3D Spatial Reasoning Agent** (recommended for interactive queries, BEV maps, `orchard_farm` mode, and live `viser` viewer) |
| [video_to_3dgs_colab.ipynb](video_to_3dgs_colab.ipynb) | **Video-to-3DGS Builder** (`VGGT-1B + gsplat` pose-free or `COLMAP + gsplat`, YouTube snippet support, adaptive blur rejection) |
| [train_native_3dgs_llm.ipynb](train_native_3dgs_llm.ipynb) | **v3.0 Two-Stage Trainer** (`Uni3D-Small` + `SwiGLU` projector + `Qwen3-4B` QLoRA on 70 scenes / 34,000 Q&A pairs) |
| [eval_native_3dgs_llm.ipynb](eval_native_3dgs_llm.ipynb) | **v3.0 Zero-API Evaluator** comparing trained native 3DGS-LLM against untrained random-projector `Qwen3-4B` |
| [spatial_3dgs_prototype.ipynb](spatial_3dgs_prototype.ipynb) | **v1 Prototype** (lightweight single-turn lookup baseline) |
| [native_3dgs_llm.py](native_3dgs_llm.py) | Core v3.0 architecture (pure-PyTorch FPS/KNN `Uni3D-Small`, Fourier pos encoding, SwiGLU projector, soft-token injection, checkpoint save/load) |
| [build_3dgs_dataset.py](build_3dgs_dataset.py) | 70-scene / 1,075-object / 34,000-pair zero-leakage dataset builder |
| [COLAB_GUIDE.md](COLAB_GUIDE.md) | Step-by-step Google Colab Pro setup, API backends, and troubleshooting |
| [research_findings.md](research_findings.md) | Foundational literature survey on 3D visual grounding, 3DGS language fields, and 3D MLLMs |
| [video_to_3d_and_spatial_reasoning.md](video_to_3d_and_spatial_reasoning.md) | Comparison of video-to-3DGS pipelines vs. native video/3D spatial reasoning models |
| [overnight_report.md](overnight_report.md) | Iteration 1 report (v1 → v2 active spatial reasoning agent) |
| [iteration2_report.md](iteration2_report.md) | Iteration 2 report (v2.1 RANSAC alignment, BEV de-overlap, house tour, orchard ripeness) |
| [iteration3_report.md](iteration3_report.md) | Iteration 3 report (v3.0 native 3DGS-LLM live training, zero-API benchmark, and v3.1 roadmap) |

---

## Privacy Note

Personal room capture videos and rendered screenshots are intentionally excluded from this repository via `.gitignore`.
