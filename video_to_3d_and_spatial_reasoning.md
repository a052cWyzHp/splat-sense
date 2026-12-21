# Video-to-3DGS Reconstruction & Video Spatial Reasoning vs. Explicit 3DGS

*Companion synthesis to [research_findings.md](file:///e:/Programming%20Projects/Spatial%20semantics/research_findings.md) | Prepared overnight, December 2026*

> **Verification Note:** All papers, arXiv IDs, venues, GitHub/Hugging Face links, benchmark scores, and API details below were verified via live web search. Unverified VRAM figures, licenses, or implementation details are flagged explicitly rather than guessed. Note one naming trap uncovered during research: **`GS-Reasoner`** (`arXiv:2510.13800`) stands for *Grounded-Spatial Reasoner*, **not** Gaussian Splatting.

---

## Table of Contents

1. [Executive Answer: Video Spatial Reasoning vs. 3D Gaussian Splats](#1-executive-answer-video-spatial-reasoning-vs-3d-gaussian-splats)
2. [Video-Based 3D Spatial Reasoning Literature (2024–2026)](#2-video-based-3d-spatial-reasoning-literature-20242026)
3. [Video-to-3DGS Reconstruction Survey (Colab Pro L4 / A100)](#3-video-to-3dgs-reconstruction-survey-colab-pro-l4--a100)
4. [Applied Techniques Mapped Directly to Our v2 Prototype](#4-applied-techniques-mapped-directly-to-our-v2-prototype)
5. [v1 → v2 → v3 Roadmap to a Native 3D LLM Modality](#5-v1--v2--v3-roadmap-to-a-native-3d-llm-modality)

---

## 1. Executive Answer: Video Spatial Reasoning vs. 3D Gaussian Splats

> *"Can't LLMs just do spatial reasoning directly from video instead of Gaussian Splats?"*

**Short answer: Yes for answering questions, NO for precise persistent 3D pointing/highlighting — and by late 2026, the two paradigms are converging into one hybrid architecture.**

### Architectural Comparison Matrix

| Dimension | Video-Only MLLM *(Cambrian-S, SpaceR, MindCube)* | Video + 3D Geometry Encoder *(VG-LLM, VLM-3R, SpatialStack, GeoZip)* | Explicit 3DGS + Active Tool Agent *(Our v2, REALM, ReLaGS)* | Native 3DGS-Token LLM *(SplatTalk, GaussianVLM, Imagine3D-LLM)* |
| :--- | :--- | :--- | :--- | :--- |
| **Metric Accuracy** *(distances, size, pose)* | **Low–Medium.** Flattened 2D priors struggle with scale & drift. | **High.** VGGT/CUT3R inject depth & poses (`67.5%–71.6%` VSI-Bench). | **Very High.** Exact Euclidean `(x, y, z)` math runs in deterministic Python. | **Medium–High.** Aggressive compression (40K → 132 tokens) blurs fine coords. |
| **Small Object Recall** *(e.g. "red cup")* | **Low.** Uniform frame sampling skips tiny/occluded objects. | **Medium–High.** Better sampling & multi-level fusion; still capped by frame res. | **High (Best).** Dense 3DGS lets the agent actively **zoom in & re-render**. | **Low–Medium.** Compact fixed token budget drops low-salience details. |
| **Multi-Turn Persistence** | **Weak.** No lasting 3D state; fails long-horizon recall (*VSI-SUPER*). | **Medium.** Recurrent states (CUT3R) help, but KV cache still forgets corners. | **Best.** Persistent 3D Object Registry + BEV floorplan never hallucinates prior state. | **Good.** Fixed scene tokens stay in context (static until rebuilt). |
| **Interactive 3D Highlighting / Pointing** | **Poor.** 2D boxes per frame only. | **Medium.** 3D boxes if trained w/ proposals (`VG-LLM`), or BEV markers. | **Best (Native).** Recolor/mask exact Gaussian IDs, add 3D arrows/bboxes, export `.ply`. | **Limited.** Mostly text-out (except `Imagine3D-LLM` / `MLLMSplat`). |
| **Colab Pro Cost (L4 / A100)** | **Lowest.** 2B–7B easy on L4. | **Low–Medium.** `GeoZip-2B` has **zero** 3D encoder overhead at inference! | **Med. upfront, low/query.** Fast once `.ply` exists. | **Med. (infer) / Very High (train).** Needs 7K–49K scene corpora. |
| **Data Efficiency** | **Hungry.** Needs ~500K+ QA pairs (`VSI-590K`). | **High.** 3D priors let 2B–4B beat 72B models. | **Highest.** Zero 3D-LLM fine-tuning required. | **Low.** Requires massive aligned 3DGS-text pretraining. |

### Key Convergence Trends (Late 2025 → Late 2026)
1. **Feed-forward 3D geometry replaces slow SfM/LiDAR:** `VGGT-1B` and `CUT3R` extract dense metric geometry from monocular video in seconds, supercharging small VLMs (`SpatialStack-4B`, `VG-LLM-4B`, `VLM-3R`).
2. **Zero-overhead latent distillation:** **`GeoZip`** (Dec 2026) proves a **2B** model can distill a frozen 3D teacher into compact geometry tokens and hit **71.6% on VSI-Bench** with **no 3D encoder at inference**.
3. **3DGS becomes the mental model & persistent memory:** **`Imagine3D-LLM`** (NeurIPS 2026) forces an MLLM to decode thought tokens *into* an explicit 3DGS before answering (**63.8% SQA3D**), while **`Cambrian-S`** proved that brute-force video scaling **fails** on long-horizon spatial recall (*VSI-SUPER*) without persistent structured memory.

---

## 2. Video-Based 3D Spatial Reasoning Literature (2024–2026)

| Model | Venue / Year | Links | How Video Becomes 3D-Aware | Key Metrics | Colab Pro (L4 24GB / A100 40GB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Video-3D LLM** | CVPR 2025 | [arXiv:2412.00493](https://arxiv.org/abs/2412.00493) · [GitHub](https://github.com/LaVi-Lab/Video-3D-LLM) | Explicit 3D PE added to video patches; max-coverage sampling | ScanRefer **58.1 / 51.7**; SQA3D **58.6** EM; ScanQA **102.1** CIDEr | A100 (7B–8B); L4 tight |
| **GPT4Scene** | ICLR 2026 | [arXiv:2501.01428](https://arxiv.org/abs/2501.01428) · [GitHub](https://github.com/Qi-Zhangyang/GPT4Scene-and-VLN-R1) | BEV map + consistent Spatial-Temporal Object (STO) markers | ScanRefer HDM **62.6 / 57.0**; Multi3DRef **64.5 / 59.8** | L4 (4-bit) / A100 |
| **Ross3D** | ICCV 2025 | [arXiv:2504.01901](https://arxiv.org/abs/2504.01901) · [GitHub](https://github.com/RM-Zhang/Ross3D) | Cross-view + global BEV reconstructive instruction tuning | SQA3D **63.0** EM; ScanQA **107.0** CIDEr; ScanRefer **61.1 / 54.4** | A100 inference |
| **Cambrian-S** | arXiv Nov 2025 | [arXiv:2511.04670](https://arxiv.org/abs/2511.04670) · [GitHub](https://github.com/cambrian-mllm/cambrian-s) | VSI-590K + **predictive sensing** (surprise-driven memory) | VSI-Bench: 3B **57.3%**, 7B **67.5%** (+30 pts) | **3B easy on L4**; 7B A100 |
| **VG-LLM** | NeurIPS 2025 | [arXiv:2505.24625](https://arxiv.org/abs/2505.24625) · [GitHub](https://github.com/LaVi-Lab/VG-LLM) · HF: `zd11024/vgllm-qa-vggt-4b`, `vgllm-3d-vggt-4b`, `vgllm-qa-vggt-8b` | Dual encoder: 2D + **VGGT** patch-level fusion in Qwen2.5-VL | VSI-Bench 4B **47.3%–50.7%**; ScanRefer 8B w/ Mask3D **57.6** | **4B very easy on L4**; 8B A100 |
| **Spatial-MLLM** | NeurIPS 2025 Spotlight | [arXiv:2505.23747](https://arxiv.org/abs/2505.23747) · [GitHub](https://github.com/diankun-wu/Spatial-MLLM) | Qwen2.5-VL-3B + **VGGT** + space-aware sampling + SFT/GRPO | VSI-Bench **48.4%** (vs. base ~27–31.6%) | **Easy on L4**; LoRA on A100 |
| **VLM-3R** | CVPR 2026 | [arXiv:2505.20279](https://arxiv.org/abs/2505.20279) · [GitHub](https://github.com/VITA-Group/VLM-3R) · HF: `Journey9ni/vlm-3r-llava-qwen2-lora` | **CUT3R** stateful metric spatial tokens + camera view tokens | VSI-Bench (7B) **60.9%** (counting 70.2%) | A100 (L4 tight / 4-bit) |
| **SpatialStack** | CVPR 2026 | [arXiv:2603.27437](https://arxiv.org/abs/2603.27437) · [GitHub](https://github.com/jzh15/SpatialStack) · HF: `Journey9ni/SpatialStack-Qwen3.5-4B` | Multi-level **VGGT-1B** features injected into multiple Qwen3.5-4B layers | VSI-Bench **67.52%**; SPAR-Bench **71.39%**; CV-Bench **85.53%** | **#1 v3 L4 pick!** |
| **GeoZip** | arXiv Dec 2026 | [arXiv:2612.15037](https://arxiv.org/abs/2612.15037) · *GitHub unverified* | Distills frozen 3D teacher into compact query-appended geometry tokens (teacher discarded at inference) | **71.6% VSI-Bench** with **2B** model & **0 encoder overhead** | **Fastest on L4** |
| **SpaceR** | arXiv Apr 2025 | [arXiv:2504.01805](https://arxiv.org/abs/2504.01805) · [GitHub](https://github.com/OuyangKun10/SpaceR) | Video + **SG-RLVR** (GRPO map-imagination CoT, SpaceR-151k) | VSI-Bench (7B) **~45.6%** | L4 (4-bit) / A100 |
| **SpatialLadder** | arXiv Oct 2025 | [arXiv:2510.08531](https://arxiv.org/abs/2510.08531) · [GitHub](https://github.com/ZJU-REAL/SpatialLadder) · HF: `hongxingli/SpatialLadder-3B` | Qwen2.5-VL-3B w/ 3-stage curriculum (localize → spatial → RLVR) | VSI-Bench (3B) **45.7%** | **Easy on L4** |
| **MindCube** | arXiv Jun 2025 | [arXiv:2506.21458](https://arxiv.org/abs/2506.21458) · [GitHub](https://github.com/mll-lab-nu/MindCube) | **"Map-Then-Reason"** cognitive map scaffolding + RL | MindCube-Tiny 3B: `52.5% → 57.8% →` **61.33%** | **Easy on L4/A100** |
| **SplatTalk** | ICCV 2025 | [arXiv:2503.06271](https://arxiv.org/abs/2503.06271) · [GitHub](https://github.com/ngailapdi/SplatTalk) | Generalizable feed-forward 3DGS + VLM features → LLM tokens | ScanQA **61.7** CIDEr zero-shot (vs. LLaVA-OV 50.0) | L4 / A100 |
| **GaussianVLM** | arXiv Jul 2025 | [arXiv:2507.00886](https://arxiv.org/abs/2507.00886) · [GitHub](https://github.com/insait-institute/GaussianVLM) | SigLIP2-embedded 3DGS dual-sparsified **40K → 132 LLM tokens** | SQA3D **49.4%** EM (beats LEO 47.0, LL3DA 48.1) | Small weights; early-release repo |
| **Imagine3D-LLM** | NeurIPS 2026 | [arXiv:2609.38177](https://arxiv.org/abs/2609.38177) · [GitHub](https://github.com/cvlab-kaist/Imagine3D-LLM) | Decodes learnable thought tokens **into explicit 3DGS** before answering | SQA3D **63.8%** EM (vs. 56.5); ScanQA **29.9%** EM | A100 inference |

*(Also notable: **3D-R1**, [arXiv:2507.23478](https://arxiv.org/abs/2507.23478) · [GitHub](https://github.com/AIGeeksGroup/3D-R1), GRPO + Scene-30K CoT + dynamic view selection; **SceneSplat** ICCV 2025 Oral [arXiv:2503.18052](https://arxiv.org/abs/2503.18052) · `RunyiYang/SceneSplat_inference`.)*

---

## 3. Video-to-3DGS Reconstruction Survey (Colab Pro L4 / A100)

Converting a ~1-minute indoor phone video (`.mp4`/`.mov`) into a standard INRIA-format `.ply` Gaussian Splat on Colab Pro:

| Method | Venue / Year | Repo / HF Model | Pose-Free? | Native `.ply` Export? | Est. Runtime (1-min video) | Colab Pro L4 (24GB) / A100 (40GB) | Key Gotchas |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **AnySplat** | SIGGRAPH Asia 2025 | [InternRobotics/AnySplat](https://github.com/InternRobotics/AnySplat) · HF: `lhjiang/anysplat` | **Yes** | **Yes** (`export_ply`) | **~5–6 s** (24–48 views) | **Fastest pose-free**, cap ≤24–48 views | Pins Python 3.10, `torch==2.2.0+cu121`, `torch_scatter==2.1.2` (friction on modern Colab); resizes to `448×448`. |
| **Depth Anything 3 (DA3)** | 2025/2026 | [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) · HF: `DA3NESTED-GIANT-LARGE-1.1` | **Yes** | **Yes** (`infer_gs=True`, `gs_ply`) | Tens of s *(est.)* | A100 safer; L4 tight for many views | **CC-BY-NC 4.0 weights** (non-commercial only!); `infer_gs=True` only on Giant/Nested. |
| **VGGT-1B** | CVPR 2025 Best Paper | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) · HF: `facebook/VGGT-1B` | **Yes** | **No** (poses + depth + pts) | Seconds per chunk | **Easy on L4/A100** | **Best pose/init frontend** on modern Colab PyTorch! Pair directly with `gsplat` optimization → clean INRIA `.ply`. |
| **InstantSplat** | arXiv 2024/2025 | [NVlabs/InstantSplat](https://github.com/NVlabs/InstantSplat) | **Yes** (MASt3R) | **Yes** | <1 min (sparse views) | Feasible on sparse keyframes | Heavy MASt3R pairwise step on long videos. |
| **LongSplat** | ICCV 2025 | [NVlabs/LongSplat](https://github.com/NVlabs/LongSplat) | **Yes** (octree) | Unverified script | Minutes | A100 safer | Heavy custom CUDA submodules (`diff-gaussian-rasterization`, `simple-knn`). |
| **CUT3R / Fast3R** | CVPR 2025 | [CUT3R](https://github.com/CUT3R/CUT3R) · [Fast3R](https://github.com/facebookresearch/fast3r) | **Yes** | **No** (poses + pts) | Fast feed-forward | Feasible on L4/A100 | Geometry/pose frontends only (no `.ply` splats). |
| **DUSt3R / MASt3R** | CVPR/ECCV 2024 | [dust3r](https://github.com/naver/dust3r) · [mast3r](https://github.com/naver/mast3r) | **Yes** | **No** (poses + pts) | Minutes | <24–32 frames | O(N²) pairwise memory; superseded by VGGT / Fast3R / CUT3R. |
| **`ffmpeg` + `pycolmap` + `gsplat`** | Active OSS | [colmap](https://github.com/colmap/colmap) + [gsplat](https://github.com/nerfstudio-project/gsplat) | No (SfM) | **Yes** (`export_splats` / `--save_ply`) | ~5–15 min total | **#1 Quality Pick (L4 & A100)** | Textureless walls/blur hurt SfM. Note `pycolmap` 3.12+ rig refactor: `pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world`. *(Note: standalone `glomap` is now archived and merged into COLMAP as `global_mapper`.)* |
| **Nerfstudio (`splatfacto`)** | Active OSS | `ns-process-data video` → `ns-train splatfacto` | No (COLMAP) | **Yes** | ~10–25 min | Feasible | Heavier dependency tree in Colab than raw `pycolmap` + `gsplat`. |

**Why our new [`video_to_3dgs_colab.ipynb`](file:///e:/Programming%20Projects/Spatial%20semantics/video_to_3dgs_colab.ipynb) offers two practical tracks:**
- **Track A (`vggt_gsplat` — Pose-Free, Works on Modern Colab):** `VGGT-1B` predicts exact OpenCV camera poses + dense colored 3D points in seconds (even on textureless bedroom walls where COLMAP drops frames!), then runs a fast `gsplat` optimization loop (`DefaultStrategy` + L1/SSIM) and exports a guaranteed INRIA-format `my_room.ply`.
- **Track B (`colmap_gsplat` — Highest Final Sharpness):** Blur-filtered `ffmpeg` frames → `pycolmap` SfM → `gsplat` optimization → `my_room.ply`.
- *(Plus a documented reference snippet for **AnySplat** ~5 s feed-forward reconstruction if you ever spin up a dedicated Python 3.10 / PyTorch 2.2 environment.)*

---

## 4. Applied Techniques Mapped Directly to Our v2 Prototype

Every upgrade in [`spatial_3dgs_v2_reasoning.ipynb`](file:///e:/Programming%20Projects/Spatial%20semantics/spatial_3dgs_v2_reasoning.ipynb) directly implements a verified research finding:

| Research Finding / Paper | Failure Mode It Solves | Concrete Module in v2 Notebook |
| :--- | :--- | :--- |
| **MindCube** (*"Map-Then-Reason"*, **+20%**) & **GPT4Scene** (STO BEV markers) | Verbal CoT fails; VLMs guess from text priors without a spatial map. | **Ceiling-clipped Top-Down BEV Floorplan** + **`SceneMemory` Set-of-Mark annotations** (`[0] sofa`, `[1] slippers`, …) fed to the LLM *before* reasoning. |
| **ViewSpatial-Bench** (33% VLM vs. 93% human) | Egocentric bias & collapsing on *"to the chair's left / facing the TV"*. | **`compute_allocentric_relation(observer, facing, target, up)`** — exact orthonormal coordinate frame math in Python. |
| **VSI-Bench** (metric distance blindness) & **ZSVG3D** | LLMs hallucinate distances and pixel-size depth. | **`measure_distance_3d(obj_a, obj_b)`** — exact center-to-center Euclidean distance, surface gap, and vertical delta. |
| **REALM** (CVPR 2026) & **SplatScout** (2026) | Small tabletop objects (e.g. a red cup) vanish in global wide views; occluded 360° orbits hit walls/sofas. | **`zoom_inspect(...)`** active virtual camera zoom + **Unobstructed Close-Up Viewing Arc** fanning `[-42°, -14°, +14°, +42°]` from cameras that actually saw the target. |
| **FlashSplat** (ECCV 2024) | 2D frustum projection selects hidden background Gaussians behind objects. | **Alpha-weighted inverse pixel-to-Gaussian visibility voting** (`gsplat` autograd) + expected-depth anchoring + MAD outlier trimming. |
| **ReLaGS** (CVPR 2026) | Single-turn lookup forgets previously found objects. | **Persistent `SceneMemory` Object Registry** + multi-object neon highlighting + 3D connecting vector arrows. |
| **Interactive 3DGS Quality** | `rerun-sdk` `Points3D` looks like raw dot soup. | **`viser` + `cloudflared` tunnel** rendering true photorealistic ellipsoid Gaussian Splats (`add_gaussian_splats`) + crisp 3D boxes & labels! |

---

## 5. v1 → v2 → v3 Roadmap to a Native 3D LLM Modality

1. **v1 (Done ✅ — `spatial_3dgs_prototype.ipynb`):** Single-turn 3D grounding (*"Where is the chair next to the table?"*, *"Where is the pair of slippers?"*) working live in Colab Pro with `google/gemini-3.7-flash` + SAM 2.1 + `gsplat` voting.
2. **v2 (Ready to Run ✅ — `spatial_3dgs_v2_reasoning.ipynb` + `video_to_3dgs_colab.ipynb`):**
   - Scan **your own room** with a 30–60 s phone video → `my_room.ply`.
   - Load it into v2 → auto-build the **BEV Cognitive Map & Persistent 3D Object Registry** → ask multi-hop spatial, distance, perspective-taking, and zoom-in questions → orbit the true photorealistic highlighted 3DGS in **`viser`**!
3. **v3 (Next Research Milestone — Native 3D-Aware Brain on Colab Pro L4/A100):**
   - **Swap the controller brain** to an open **geometry-augmented spatial VLM** that fits L4 24GB:
     - **`Journey9ni/SpatialStack-Qwen3.5-4B`** (CVPR 2026, **67.5% VSI-Bench**, best L4 fit!).
     - Or **`zd11024/vgllm-qa-vggt-4b` / `vgllm-3d-vggt-4b`** (NeurIPS 2025, native 3D bbox support).
     - *(Or **SceneSplat** `RunyiYang/SceneSplat_inference` for native feed-forward per-Gaussian language vectors — verify CUDA/Pointcept wheels first.)*
   - **Solo Research Experiment (A100 40GB):** LoRA fine-tune a 3B–4B VLM (`Qwen2.5-VL-3B` / `SpatialStack-4B`) to *autonomously emit our v2 3D tool calls* (`zoom_inspect`, `measure_distance`, `perspective_check`) + *Map-Then-Reason* traces on `MindCube` / `VSI-Bench` / `VSI-SUPER`, proving measurable wins over pure video MLLMs on **unseen-view modeling** and **long-horizon object recall**!
