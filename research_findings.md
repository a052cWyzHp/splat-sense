# Spatial Semantics & 3D Gaussian Splatting for LLM Spatial Reasoning

**Research Synthesis & Google Colab Prototyping Blueprint**  
*Prepared: December 2026 | Target Goal: Feed a room-scale 3D Gaussian Splat (3DGS) to an LLM, ask natural-language spatial questions (e.g., "Where is the red cup?"), and highlight/point to the exact 3D Gaussians.*

> **Companion Report:** See [video_to_3d_and_spatial_reasoning.md](file:///e:/Programming%20Projects/Spatial%20semantics/video_to_3d_and_spatial_reasoning.md) for the follow-up survey on **Video-to-3DGS reconstruction** (`VGGT-1B`, `AnySplat`, `pycolmap` + `gsplat`), **video-based spatial reasoning MLLMs vs. explicit 3DGS** (`SpatialStack`, `GeoZip`, `Cambrian-S`, `Imagine3D-LLM`, `VG-LLM`, `VLM-3R`), and the **v1 → v2 → v3 roadmap**.

> **Verification Note:** All papers, arXiv IDs, venues, URLs, GitHub/Hugging Face repositories, benchmark scores, and VRAM/runtime figures in this document were gathered via live web search across five parallel research tracks. Where a paper does not publicly report peak VRAM, exact runtime, or a released codebase, that is explicitly flagged rather than guessed. Google Colab hardware feasibility ratings (Free T4 16GB vs. Pro L4 24GB / A100 40GB) distinguish between author-reported requirements and engineering estimates labeled *(est.)*.

---

## Table of Contents

1. [Executive Summary & Problem Framing](#1-executive-summary--problem-framing)
2. [Literature Survey](#2-literature-survey)
   - [2.1 Language-Embedded & Open-Vocabulary 3D Gaussian Splatting](#21-language-embedded--open-vocabulary-3d-gaussian-splatting)
   - [2.2 Native 3D Multimodal LLMs & Spatial Reasoning](#22-native-3d-multimodal-llms--spatial-reasoning)
   - [2.3 3D Visual Grounding, Referring Segmentation & 2D-to-3D Lifting](#23-3d-visual-grounding-referring-segmentation--2d-to-3d-lifting)
   - [2.4 Spatial Reasoning Benchmarks, Datasets & Known Failure Modes](#24-spatial-reasoning-benchmarks-datasets--known-failure-modes)
3. [Master Comparison Matrix](#3-master-comparison-matrix)
4. [Google Colab Tooling, Datasets & Visualization Stack](#4-google-colab-tooling-datasets--visualization-stack)
5. [Recommended Colab-Feasible Prototype Architectures (Ranked)](#5-recommended-colab-feasible-prototype-architectures-ranked)
6. [Next Steps & Decisions Needed Before Prototyping](#6-next-steps--decisions-needed-before-prototyping)

---

## 1. Executive Summary & Problem Framing

Giving an LLM the ability to understand a 3D Gaussian Splat of a room and answer *"Where is the red cup?"* by highlighting and pointing to it breaks down into **four coupled sub-problems**:

1. **3D Representation & Ingestion:** Standard LLMs ingest 1D token sequences and 2D image patches—not unstructured collections of hundreds of thousands of anisotropic 3D Gaussians `(xyz, scale, rotation, opacity, spherical harmonics)`. A system must either attach semantic features to Gaussians, tokenize 3D primitives directly, render pose-calibrated 2D RGB-D views, or cluster Gaussians into discrete 3D object nodes.
2. **Open-Vocabulary Semantic Grounding:** Closed-set 3D detectors trained on indoor benchmarks (e.g., Mask3D on ScanNet) frequently miss or merge small, cluttered, long-tail tabletop objects like a *"red cup"*. High-resolution open-vocabulary vision/language representations (CLIP, SigLIP2, DINOv2, Grounding DINO, SAM 2.1, or modern VLMs) are essential for recall.
3. **Spatial-Relational & Viewpoint Reasoning:** Matching *"red cup"* via cosine similarity is easy; resolving *"the red cup next to the sink on the far counter"* or *"to the chair's left"* fails catastrophically under bag-of-words CLIP embeddings or naive 2D prompting. Empirical benchmarks show LLMs/VLMs struggle heavily with perspective-taking, depth/metric scale, occlusion, and multi-view consistency.
4. **3D Highlighting & Pointing Output:** Answering in text alone (*"it's on the table"*) does not satisfy pointing. The pipeline must map the LLM's decision back to **precise 3D Gaussian IDs**, a **3D bounding box**, or a **3D pointer/arrow** that can be interactively inspected.

### Taxonomy of the 4 Main Architectural Paradigms

| Paradigm | Core Idea | Strengths | Weaknesses | Representative Works |
| :--- | :--- | :--- | :--- | :--- |
| **1. Language-Embedded 3D Gaussian Fields** | Attach compressed, quantized, or feed-forward CLIP/SigLIP/SAM features directly onto 3D Gaussians for fast cosine-similarity querying. | Direct per-Gaussian highlighting; ultra-fast querying (up to 384–476 FPS); persistent 3D semantics. | Often requires per-scene optimization (15–120 min) except newer feed-forward/training-free methods; CLIP struggles with complex spatial relations (*"next to"*). | LangSplat, LangSplatV2, Feature 3DGS, LEGaussians, FMGS, Semantic Gaussians, OpenGaussian, Occam's LGS, Dr. Splat, SceneSplat, ReferSplat |
| **2. Native 3D Multimodal LLMs (3D-MLLMs)** | Inject 3D point clouds, multi-view RGB-D "3D patches", videos with 3D positional encodings, or raw 3DGS tokens directly into an LLM. | Unified end-to-end conversational QA + spatial reasoning + (in newer models) native 3D bbox/mask output. | Heavy training/VRAM; point-cloud encoders drop small texture cues; some (like GaussianVLM) output text only without 3D pointing heads. | 3D-LLM, PointLLM, Chat-Scene, LL3DA, LEO, Grounded 3D-LLM, LLaVA-3D, Video-3D LLM, 3D-LLaVA, GPT4Scene, Ross3D, SpatialLM, GaussianVLM |
| **3. Zero-Shot Multi-View 2D-to-3D Lifting & VLM Agents** | Render RGB-D + exact camera poses from the 3DGS, let a strong 2D/spatial VLM or detector locate/mask the target in 2D, and lift pixel masks back onto exact 3D Gaussian IDs. | **Zero per-scene retraining**; preserves sharp 2D appearance for tiny objects; strongest relational reasoning via frontier/open VLMs; ideal for Free Colab T4. | Multi-view rendering & VLM calls add per-query latency/API cost; requires careful occlusion-aware multi-view voting/unprojection. | FlashSplat, VLM-Grounder, SeeGround, GVR, Z3D, REALM, ZeroSplat, SPAZER + Grounded-SAM-2 / MolmoPoint / Qwen3-VL / Gemini |
| **4. 3D Scene Graphs + Hybrid LLM Spatial Reasoning** | Segment a room into persistent 3D object nodes with pairwise spatial relation edges (GNN or LLM-inferred), then let an LLM reason over the structured graph. | Explicit, inspectable object-relation memory; fast amortized multi-turn querying; excels for multi-room/embodied robotics. | Offline segmentation/merging errors permanently drop small items (*"red cup"*); brittle on view-dependent or implicit prompts without visual fallback. | ConceptGraphs, HOV-SG, ReLaGS, GaussianGraph, SceneGraphGrounder, ZSVG3D, Transcrib3D |

### Headline Takeaway for Prototyping

Across 2025–2026 research, **Paradigm 3 (Zero-Shot Multi-View 2D-to-3D Lifting + VLM-Orchestrated Grounding)** clearly dominates for a practical, room-scale, Google Colab-feasible MVP: because 3DGS is inherently a fast photometric multi-view renderer with exact camera poses and expected depth (`RGB+ED`), rendering 4–12 views + invoking a spatial VLM (API-backed **Gemini** or local quantized **Qwen2.5-VL / Qwen3-VL / Molmo**) + refining masks with **SAM 2.1** + lifting via **alpha-weighted inverse visibility voting** (FlashSplat-style) delivers open-vocabulary precision, strong relational reasoning, and direct 3D Gaussian highlighting with **zero per-scene training**. As a next step, pairing it with **SceneSplat** / **Occam's LGS** (persistent features in seconds) or **ReLaGS** (CVPR 2026 scene graph) enables fast amortized querying.

---

## 2. Literature Survey

### 2.1 Language-Embedded & Open-Vocabulary 3D Gaussian Splatting

Early methods (2023–2024) distilled dense 2D CLIP/DINO/SAM features into per-scene 3DGS feature fields via slow optimization (25–120 minutes per room), suffering from alpha-blending boundary blur and bag-of-words language limits. Between 2025 and 2026, the field pivoted sharply toward **training-free direct lifting** (**Occam's LGS**, **FlashSplat**), **sparse/PQ compression** (**LangSplatV2**, **Dr. Splat**), **feed-forward pretrained 3DGS encoders** (**SceneSplat**), **complex referring expressions** (**ReferSplat**, **ZeroSplat**), and **relational 3D scene graphs** (**ReLaGS**, **GaussianGraph**).

#### Summary Table: Language-Embedded & Semantic 3DGS

| Method | Venue / Year | Links | Feature / Rep. | Per-Scene Train? | Spatial Relations? | Highlighting Output | Runtime / VRAM | Colab (T4 / L4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LangSplat** | CVPR 2024 (Highlight) | [arXiv:2312.16084](https://arxiv.org/abs/2312.16084) · [GitHub](https://github.com/minghanqin/LangSplat) | SAM hierarchy + scene autoencoder (3-D latent CLIP) | Yes (~30k iters) | Weak (CLIP) | 2D rendered relevancy (thresholdable to 3D) | ~25 min train; ~8.2 FPS query; ≥24 GB rec. | T4 tight / **L4 OK** |
| **Feature 3DGS** | CVPR 2024 (Highlight) | [arXiv:2312.03203](https://arxiv.org/abs/2312.03203) · [Project](https://feature-3dgs.github.io/) · [GitHub](https://github.com/ShijieZhou-UCLA/feature-3dgs) | Parallel N-D rasterization (CLIP-LSeg + SAM) | Yes | Very weak | Rendered feature sim / SAM prompts | Unverified exact GB (~24 GB class typical) | T4 tight / **L4 likely OK** |
| **LEGaussians** | CVPR 2024 / TPAMI 2025 | [arXiv:2311.18482](https://arxiv.org/abs/2311.18482) · [Project](https://buaavrcg.github.io/LEGaussians/) · [GitHub](https://github.com/buaavrcg/LEGaussians) | Vector-quantized CLIP+DINO + uncertainty attr. | Yes | Weak (CLIP) | Quantized semantic heatmaps | ~2 hrs train; **~20 GB VRAM** | T4 OOM / **L4 OK** |
| **FMGS** | arXiv 2024 / IJCV | [arXiv:2401.01970](https://arxiv.org/abs/2401.01970) · [Project](https://xingxingzuo.github.io/fmgs/) · [GitHub](https://github.com/google-research/foundation-model-embedded-3dgs) | Hybrid 3DGS + Multi-Res Hash Encoding (CLIP+DINO) | Yes | Weak (CLIP) | Hash-field query maps | Unverified exact GB | T4 uncertain / **L4 likely OK** |
| **Semantic Gaussians** | arXiv 2024 / TCSVT | [arXiv:2403.15624](https://arxiv.org/abs/2403.15624) · [GitHub](https://github.com/sharinka0715/semantic-gaussians) | Training-free 2D→3D CLIP projection + optional 3D net | **No** (proj. path) | Weak (CLIP) | Direct per-Gaussian cosine sim | Tested ≥16 GB VRAM | **T4 OK** / **L4 OK** |
| **Gaussian Grouping** | ECCV 2024 | [arXiv:2312.00732](https://arxiv.org/abs/2312.00732) · [GitHub](https://github.com/lkeab/gaussian-grouping) | 16-D Identity Encoding (SAM + DEVA + 3D KNN) | Yes (~30k iters) | None (IDs only) | Crisp discrete 3D instance masks | ~30–60 min; ~15–20+ GB (A100 eval) | T4 borderline / **L4 OK** |
| **SAGA** | AAAI 2025 | [arXiv:2312.00860](https://arxiv.org/abs/2312.00860) · [Project](https://jumpat.github.io/SAGA/) · [GitHub](https://github.com/Jumpat/SegAnyGAussians) | Scale-gated affinity features from SAM | Yes (~10k iters) | None (promptable) | **Exact 3D Gaussians (~4 ms)** | ~10 min train; unverified GB | **T4 likely OK** (downscale) / **L4 OK** |
| **FlashSplat** | ECCV 2024 | [arXiv:2409.07455](https://arxiv.org/abs/2409.07455) · [GitHub](https://github.com/florinshen/FlashSplat) | Exact linear program (LP) 2D→3D mask lifting | **No** | Delegated to 2D VLM | Exact 3D Gaussian IDs | **<30 s** (~50× faster); lightweight | **T4 OK** / **L4 OK** |
| **OpenGaussian** | NeurIPS 2024 | [arXiv:2406.02058](https://arxiv.org/abs/2406.02058) · [Project](https://3d-aigc.github.io/OpenGaussian) · [GitHub](https://github.com/yanmin-wu/OpenGaussian) | 2-stage instance codebook + 3D-2D CLIP assoc. | Yes (5 stages, 90k) | Weak (CLIP) | Crisp discrete 3D instance masks | Unverified total min/GB | T4 slow/tight / **L4 OK** |
| **SuperGSeg** | 3DV 2026 (Oral) | [arXiv:2412.10231](https://arxiv.org/abs/2412.10231) · [Project](https://supergseg.github.io/) · [GitHub](https://github.com/supergseg/supergseg) | Scaffold-GS + sparse Super-Gaussians | Yes (2×30k iters) | Hierarchical only | Super-Gaussian semantic/part masks | Designed for moderate VRAM | T4 uncertain / **L4 likely OK** |
| **Occam's LGS** | BMVC 2025 | [arXiv:2412.01807](https://arxiv.org/abs/2412.01807) · [GitHub](https://github.com/insait-institute/OccamLGS) | Probabilistic weighted multi-view full-D CLIP | **No** | Weak (CLIP) | Direct full-D cosine sim | **~16.4 s** (~31.9 s w/ IO); low VRAM | **T4 likely OK** / **L4 OK** |
| **Dr. Splat** | CVPR 2025 | [arXiv:2502.16652](https://arxiv.org/abs/2502.16652) · [Project](https://drsplat.github.io/) · [GitHub](https://github.com/kaist-ami/Dr-Splat) | Direct ray-hit CLIP registration + LVIS PQ codebook | Reg. pass (no opt.) | Mod.–weak | Direct 3D Gaussian referring (~6% storage) | ~1 hr & ~24 GB VRAM (high host RAM on large scenes) | T4 OOM risk / **L4 tight–OK** |
| **SceneSplat** | ICCV 2025 (Oral) | [arXiv:2503.18052](https://arxiv.org/abs/2503.18052) · [GitHub](https://github.com/unique1i/SceneSplat) · [Inf.](https://github.com/RunyiYang/SceneSplat_inference) | Feed-forward native 3DGS VL encoder (7K scenes) | **No** (single pass) | Weak–mod. | Direct per-Gaussian VL embeddings | **~14.4 s/scene** (>445× faster) | T4 possible (small) / **L4 OK** |
| **LangSplatV2** | NeurIPS 2025 | [arXiv:2507.07136](https://arxiv.org/abs/2507.07136) · [GitHub](https://github.com/ZhaoYujie2002/LangSplatV2) | Sparse codes over learned global dictionary | Yes | Weak (CLIP) | **384.6 FPS query / 476.2 FPS render** | A100 / ~24 GB+ target | T4 tight / **L4 OK** |
| **ReferSplat** | ICML 2025 (Oral) | [arXiv:2508.08252](https://arxiv.org/abs/2508.08252) · [GitHub](https://github.com/heshuting555/ReferSplat) | Position-aware Cross-Modal Interaction (Ref-LERF) | Yes (streamlined) | **Strong** | Exact referring 3D Gaussian mask | Unverified exact min/GB | T4 unverified / **L4 likely OK** |
| **ReLaGS** | CVPR 2026 | [arXiv:2603.17605](https://arxiv.org/abs/2603.17605) · [Project](https://dfki-av.github.io/ReLaGS/) · [GitHub](https://github.com/dfki-av/ReLaGS) | Hierarchical lang 3DGS + GNN 3D scene graph | Fast (~12.6 min) | **Very Strong** | Relation-guided 3D masks (**>200 FPS**) | Core **~7.5 GB** (>20 GB rec. full pipeline) | T4 core OK / **L4 OK** |

#### Detailed Per-Paper Breakdown

1. **LangSplat** *(Minghan Qin et al., CVPR 2024 Highlight)* — [arXiv:2312.16084](https://arxiv.org/abs/2312.16084) | [GitHub](https://github.com/minghanqin/LangSplat)
   - *Method & Querying:* Extracts hierarchical SAM masks (whole, part, subpart) + CLIP embeddings, trains a scene-specific autoencoder compressing 512-D CLIP into 3-D latent features per level on each Gaussian. At query time, renders 2D latent maps, decodes via MLP back to CLIP space, and computes LERF-style relevancy (~84.3% LERF localization accuracy; ~199× speedup over LERF at 1440×1080, ~8.2 FPS on A100).
   - *Colab & Trade-offs:* Core autoencoder uses ~4 GB, but full pipeline recommends ≥24 GB VRAM (L4/A100); ~25 min/scene on RTX 3090. Iconic baseline with sharp SAM boundaries, but heavy per-scene optimization, slow decoder bottleneck, alpha-blending blur on direct 3D selection, and zero relational reasoning.

2. **Feature 3DGS** *(Shijie Zhou et al., CVPR 2024 Highlight)* — [arXiv:2312.03203](https://arxiv.org/abs/2312.03203) | [Project](https://feature-3dgs.github.io/) | [GitHub](https://github.com/ShijieZhou-UCLA/feature-3dgs)
   - *Method & Querying:* Parallel N-D Gaussian rasterization distills dense CLIP-LSeg and SAM feature maps onto Gaussians with a CNN speed-up decoder upsampling e.g. 128-D rendered channels to 512-D. Supports text (LSeg cosine sim) and SAM point/box prompts for editing/highlighting.
   - *Colab & Trade-offs:* Exact peak VRAM/time unverified (24 GB class typical). Flexible general distillation, but 128-D per-Gaussian storage scales poorly to large rooms and LSeg underperforms modern VLMs.

3. **LEGaussians** *(Jin-Chuan Shi et al., CVPR 2024; extended TPAMI 2025)* — [arXiv:2311.18482](https://arxiv.org/abs/2311.18482) | [Project](https://buaavrcg.github.io/LEGaussians/) | [GitHub](https://github.com/buaavrcg/LEGaussians)
   - *Method & Querying:* Vector-quantizes CLIP+DINO into discrete semantic indices per Gaussian and adds a learnable uncertainty attribute to suppress multi-view floaters. Renders quantized maps decoded to CLIP space for relevancy queries.
   - *Colab & Trade-offs:* ~2 hrs/scene training and ~20 GB peak VRAM (OOM risk on Free T4; feasible on L4 24GB). Good noise suppression, but slow training and no instance/relational reasoning.

4. **FMGS** *(Xingxing Zuo et al., arXiv 2024 / IJCV)* — [arXiv:2401.01970](https://arxiv.org/abs/2401.01970) | [Project](https://xingxingzuo.github.io/fmgs/) | [GitHub](https://github.com/google-research/foundation-model-embedded-3dgs)
   - *Method & Querying:* Pairs 3D Gaussians with a separate Multi-Resolution Hash Encoding (Instant-NGP style) distilling CLIP+DINO with a pixel-alignment loss. Queries the hash grid at rendered/3D positions.
   - *Colab & Trade-offs:* Exact VRAM/runtime unverified. Official Google Research repo; hash grid keeps memory bounded for big scenes, though decoupling language from individual Gaussians complicates discrete object manipulation.

5. **Semantic Gaussians** *(Jun Guo et al., arXiv 2024 / IEEE TCSVT)* — [arXiv:2403.15624](https://arxiv.org/abs/2403.15624) | [GitHub](https://github.com/sharinka0715/semantic-gaussians)
   - *Method & Querying:* Training-free 2D-to-3D projection maps pretrained 2D encoder (e.g., CLIP) features directly onto 3D Gaussians via spatial correspondence, plus an optional 3D semantic network for faster inference.
   - *Colab & Trade-offs:* Tested on ≥16 GB VRAM (feasible on Free T4). Very easy prototyping with zero extra scene optimization and native per-Gaussian highlighting, though raw projection carries 2D occlusion/boundary noise and no relational reasoning.

6. **Gaussian Grouping** *(Mingqiao Ye et al., ECCV 2024)* — [arXiv:2312.00732](https://arxiv.org/abs/2312.00732) | [GitHub](https://github.com/lkeab/gaussian-grouping)
   - *Method & Querying:* Attaches a view-independent 16-D Identity Encoding supervised by SAM + DEVA video tracking masks and a 3D KNN spatial consistency loss (~30k iters, ~30–60 min). Outputs crisp discrete instance IDs for selection/editing (needs external Grounding DINO/CLIP/VLM for text queries).
   - *Colab & Trade-offs:* Evaluated on A100 (~15–20+ GB typical; L4 recommended). Clean discrete masks make an ideal object substrate for an LLM, though DEVA tracking can break on 360° room loop closures.

7. **SAGA** *(Jiazhong Cen et al., AAAI 2025)* — [arXiv:2312.00860](https://arxiv.org/abs/2312.00860) | [Project](https://jumpat.github.io/SAGA/) | [GitHub](https://github.com/Jumpat/SegAnyGAussians)
   - *Method & Querying:* Distills SAM masks into scale-gated affinity features per Gaussian (~10k iters, ~10 min) with a soft scale gate resolving whole/part/subpart granularity via physical 3D scale. Interactive 2D point/scribble/mask prompts segment exact 3D Gaussians in **~4 ms**.
   - *Colab & Trade-offs:* Exact VRAM unverified (downsampling flags make T4 likely feasible; L4 comfortable). Blazing interactive mask-lifting backend to trigger from an LLM/VLM's 2D point prompt, though not natively text-queryable.

8. **FlashSplat** *(Qiuhong Shen et al., ECCV 2024)* — [arXiv:2409.07455](https://arxiv.org/abs/2409.07455) | [GitHub](https://github.com/florinshen/FlashSplat)
   - *Method & Querying:* Exploits linearity of 3DGS alpha-composited mask rendering to solve 2D-to-3D mask lifting as a globally optimal **linear program (LP)** with background-bias noise robustness—zero gradient descent, **<30 s** (~50× faster than iterative baselines).
   - *Colab & Trade-offs:* Zero per-scene training; easily fits Free T4 16GB (exact GB unverified). **Ideal lifting primitive** for an LLM-in-the-loop MVP: any VLM/SAM 2D masks (even for relational queries) lift straight to exact 3D Gaussian IDs.

9. **OpenGaussian** *(Yanmin Wu et al., NeurIPS 2024)* — [arXiv:2406.02058](https://arxiv.org/abs/2406.02058) | [Project](https://3d-aigc.github.io/OpenGaussian) | [GitHub](https://github.com/yanmin-wu/OpenGaussian)
   - *Method & Querying:* Targets true **3D point-level** understanding without tracking: learns 3D-consistent instance features from SAM masks, discretizes via a two-stage coarse/fine position-aware codebook, and links discrete 3D clusters to 2D CLIP features. Text queries match clusters directly for sharp 3D Gaussian masks.
   - *Colab & Trade-offs:* Heavy 5-stage pipeline (90k total steps across stages 0–2.2 + ~1 min CLIP assoc.; exact total runtime/VRAM unverified). Much sharper 3D boundaries than LangSplat, though still CLIP-bound unless clusters/bboxes are passed to an LLM.

10. **SuperGSeg** *(Siyun Liang et al., 3DV 2026 Oral)* — [arXiv:2412.10231](https://arxiv.org/abs/2412.10231) | [Project](https://supergseg.github.io/) | [GitHub](https://github.com/supergseg/supergseg)
    - *Method & Querying:* Disentangles segmentation and language using Scaffold-GS neural Gaussians clustered into sparse **"Super-Gaussians"** (like 3D superpoints) that efficiently carry high-dimensional language features for semantic, instance, and part-level querying.
    - *Colab & Trade-offs:* Two 30k-iter stages (exact GB/minutes unverified; designed for moderate VRAM). Compact Super-Gaussians are naturally LLM-friendly, though 60k-iter per-scene training adds friction.

11. **Occam's LGS** *(Jiahuan Cheng et al., BMVC 2025)* — [arXiv:2412.01807](https://arxiv.org/abs/2412.01807) | [GitHub](https://github.com/insait-institute/OccamLGS)
    - *Method & Querying:* Training-free probabilistic multi-view aggregation attaches **full-dimensional** language embeddings directly to 3D Gaussians—dropping autoencoders and iterative distillation entirely. Integrates features in **~16.35 s** (~31.93 s with checkpoint I/O), **~100× faster** than LangSplat.
    - *Colab & Trade-offs:* Much lower VRAM than optimization baselines (exact GB unverified; likely T4 feasible). Arguably the **best fast training-free feature-field baseline** for Colab, though lacks strong instance separation and relational reasoning.

12. **Dr. Splat** *(Jun-Seong Kim et al., CVPR 2025)* — [arXiv:2502.16652](https://arxiv.org/abs/2502.16652) | [Project](https://drsplat.github.io/) | [GitHub](https://github.com/kaist-ami/Dr-Splat)
    - *Method & Querying:* Directly registers CLIP embeddings onto the dominant 3D Gaussians along each pixel ray (no rendering distillation), compressing vectors via a pretrained LVIS Product Quantization (PQ) codebook to **~6%** of raw float32 size. Direct text-to-Gaussian matching without 2D rendering.
    - *Colab & Trade-offs:* Heavy preprocessing/registration (~1 hr, ~24 GB VRAM, and high host RAM reported on large benchmarks). OOM risk on Free T4; tight-to-feasible on L4.

13. **SceneSplat** *(Yue Li et al., ICCV 2025 Oral)* — [arXiv:2503.18052](https://arxiv.org/abs/2503.18052) | [GitHub](https://github.com/unique1i/SceneSplat) | [Minimal Inference](https://github.com/RunyiYang/SceneSplat_inference) | [Benchmark](https://github.com/GaussianWorld/SceneSplat_Benchmark) *(follow-up: SceneSplat++ [arXiv:2506.08710](https://arxiv.org/abs/2506.08710))*
    - *Method & Querying:* **Feed-forward native 3DGS encoder** pretrained on **SceneSplat-7K** (7,916 indoor/outdoor scenes, >11B Gaussians; ~119–150 L4 GPU-days pretraining). Predicts per-Gaussian language-aligned embeddings from a raw `.ply` **in ~14.4 s/scene with zero 2D images and zero per-scene optimization**.
    - *Colab & Trade-offs:* PyTorch 2.5.1 / CUDA 12.4; L4 feasible (exact inference VRAM unverified). Game-changer when you only have a `.ply` file with no posed images; possible domain gap on unusual scans and still needs clustering/LLM for relational queries.

14. **LangSplatV2** *(Wanhua Li et al., NeurIPS 2025)* — [arXiv:2507.07136](https://arxiv.org/abs/2507.07136) | [GitHub](https://github.com/ZhaoYujie2002/LangSplatV2)
    - *Method & Querying:* Replaces LangSplat's slow MLP decoder with a **sparse coefficient code over a learned global dictionary**, enabling **476.2 FPS** feature rendering and **384.6 FPS** 3D open-vocabulary text querying (~42–47× faster than LangSplat).
    - *Colab & Trade-offs:* Per-scene optimization; paper targets A100 / ~24 GB+ VRAM (exact train minutes unverified). Great interactive speed, still CLIP-bound without relational reasoning.

15. **ReferSplat** *(Shuting He et al., ICML 2025 Oral)* — [arXiv:2508.08252](https://arxiv.org/abs/2508.08252) | [GitHub](https://github.com/heshuting555/ReferSplat)
    - *Method & Querying:* Defines **Referring 3DGS Segmentation (R3DGS)** and the **Ref-LERF** benchmark for complex free-form expressions (*"the red chair next to the table"*). Uses Position-aware Cross-Modal Interaction without autoencoder compression or DEVA tracking to predict exact 3D Gaussian masks.
    - *Colab & Trade-offs:* Exact train time/VRAM unverified (streamlined vs. LangSplat/Gaussian Grouping). **Closest direct task match** to referring queries on 3DGS, though still requires per-scene optimization/supervision.

16. **ReLaGS** *(Yaxu Xie et al., CVPR 2026)* — [arXiv:2603.17605](https://arxiv.org/abs/2603.17605) | [Project](https://dfki-av.github.io/ReLaGS/) | [GitHub](https://github.com/dfki-av/ReLaGS)
    - *Method & Querying:* Builds a hierarchical language-distilled 3DGS + open-vocabulary **3D semantic scene graph** using a scene-agnostic **GNN** (trained on 3RScan/3DSSG; optional VLM/Set-of-Marks mode) to predict inter-/intra-object relations without per-scene relational training. Relation-guided 3D queries highlight exact Gaussians at **>200 FPS**.
    - *Colab & Trade-offs:* **~12.6 min** total graph build (~4.7× faster than RelationField); core processing **max ~7.5 GB VRAM** (repo recommends >20 GB for full feature extraction pipeline). Strongest architectural blueprint for persistent relational 3DGS scenes.

**Additional Notable 2025–2026 Language-3DGS Works:**
- **REALM** *(CVPR 2026)* — [arXiv:2510.16410](https://arxiv.org/abs/2510.16410) · [GitHub](https://github.com/ChangyueShi/REALM-Code): Global-to-local MLLM-agent renders global views + close-up novel views from 3DGS for implicit/reasoning 3D Gaussian segmentation with **no 3D post-training** (also profiled in Section 2.2).
- **ZeroSplat** *(ECCV 2026)* — [arXiv:2607.18801](https://arxiv.org/abs/2607.18801) · [Project](https://inkmind-ai.github.io/ZeroSplat) · *GitHub unverified*: Introduces **GR3DGS** (0, 1, or N targets — handles *"is there a red cup?"* / *"all cups"*); training-free, zero-feature lifting of 2D VLM priors via multi-view geometry.
- **GaussianGraph** *(IROS)* — [arXiv:2503.04034](https://arxiv.org/abs/2503.04034) · [Project/Code](https://wangxihan-bit.github.io/GaussianGraph): Adaptive "Control-Follow" semantic clustering + 3D relation pruning for open-world 3DGS scene graphs.
- **SplatScout** *(arXiv 2026, ID unverified in search)*: Closed-loop VLM agent actively picks views for **part-level** referring queries (*"handle of the second drawer on the right"*); introduces `PartRef-ScanNet++`.
- **GenSplat** *(CVPR 2026)* / **LangFlash** *(arXiv 2026, ID unverified)*: Emerging work on generalized sparse-view language 3DGS and progressive MLLM-guided reasoning.

---

### 2.2 Native 3D Multimodal LLMs & Spatial Reasoning

Native 3D-MLLMs have evolved from object-only point-cloud captioners (**PointLLM**, **LL3DA**) and Mask3D proposal consumers (**Chat-Scene**) toward **multi-view RGB-D / video 3D-MLLMs** (**LLaVA-3D**, **Video-3D LLM**, **GPT4Scene**, **Ross3D**) that pair effortlessly with 3DGS rendered views, and finally **native 3DGS-primitive VLMs** (**GaussianVLM**, **MLLMSplat**).

#### Summary Table: Native 3D-MLLMs & 3DGS-LLM Systems

| Model | Venue / Year | Links | 3D Input Modality | Primary Output | LLM Size | Colab Feasibility (Inference) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **3D-LLM** | NeurIPS 2023 (Spotlight) | [arXiv:2307.12981](https://arxiv.org/abs/2307.12981) · [GitHub](https://github.com/UMass-Embodied-AGI/3D-LLM) | Multi-view 2D feats projected to 3D | Text + discrete 3D loc tokens | FlanT5-XL (3B) / OPT-6.7B | T4 (3B FP16) / L4 (6.7B) *(est.)* |
| **PointLLM** | ECCV 2024 Oral / TPAMI | [arXiv:2308.16911](https://arxiv.org/abs/2308.16911) · [GitHub](https://github.com/OpenRobotLab/PointLLM) | Raw object point cloud (`xyz+rgb`) | Text only | 7B / 13B (Vicuna) | T4 (4-bit) / L4 (7B FP16) *(est.)* |
| **Chat-Scene** | NeurIPS 2024 | [arXiv:2312.08168](https://arxiv.org/abs/2312.08168) · [GitHub](https://github.com/ZzZZCHS/Chat-Scene) | Mask3D proposals + 2D/3D obj feats | Text + `<OBJ_i>` IDs (mask/box) | Vicuna-7B | **L4 24GB** (reported 24GB GPU) |
| **LL3DA** | CVPR 2024 | [arXiv:2311.18651](https://arxiv.org/abs/2311.18651) · [GitHub](https://github.com/Open3DA/LL3DA) | Raw point cloud + user click/box *input* | Text only | OPT-1.3B + 111M | **T4 16GB (easy, FP16)** |
| **LEO** | ICML 2024 | [arXiv:2311.12871](https://arxiv.org/abs/2311.12871) · [GitHub](https://github.com/embodied-generalist/embodied-generalist) | Egocentric 2D + obj-centric 3D tokens | Text / grounding / actions | Vicuna-7B (OPT-1.3B base) | T4 (4-bit) / L4 (7B FP16) *(est.)* |
| **Grounded 3D-LLM** | arXiv 2024 | [arXiv:2405.10370](https://arxiv.org/abs/2405.10370) · [Project](https://groundedscenellm.github.io/grounded_3d-llm.github.io/) | Point cloud + superpoints/proposals | Text + `<ref>` → 3D mask/box | Tiny-Vicuna-1B / 7B / 13B | **T4 (1B)** / L4 (7B) *(est.)* |
| **Scene-LLM** | WACV 2025 | [arXiv:2403.11401](https://arxiv.org/abs/2403.11401) · *No official repo verified* | Global + egocentric 3D/2D feats | Text only | Unverified | Unverified |
| **SpatialRGPT** | NeurIPS 2024 | [arXiv:2406.01584](https://arxiv.org/abs/2406.01584) · [GitHub](https://github.com/AnjieCheng/SpatialRGPT) · [HF](https://huggingface.co/a8cheng/SpatialRGPT-VILA1.5-8B) | Single RGB + depth plugin + 2D region prompts | Text (distances/dirs/sizes) | 3B / 7B / Llama-3-8B | **L4 24GB** (~24GB w/ Depth+SAM) |
| **LLaVA-3D** | ICCV 2025 | [arXiv:2409.18125](https://arxiv.org/abs/2409.18125) · [GitHub](https://github.com/ZCMax/LLaVA-3D) | Multi-view RGB-D → 3D Patches (voxel pooled) | Text + **native 3D bboxes** | 7B (`ChaimZhu/LLaVA-3D-7B`) | T4 (4/8-bit) / **L4 24GB (BF16)** |
| **Video-3D LLM** | CVPR 2025 | [arXiv:2412.00493](https://arxiv.org/abs/2412.00493) · [GitHub](https://github.com/LaVi-Lab/Video-3D-LLM) | RGB video + depth/pose 3D PE (`x,y,z`) | Text + **9-DoF 3D bbox JSON** | 7B (LLaVA-Video-Qwen2-7B) | T4 (4-bit) / **L4 24GB** *(est.)* |
| **3D-LLaVA** | CVPR 2025 | [arXiv:2501.01163](https://arxiv.org/abs/2501.01163) · [GitHub](https://github.com/djiajunustc/3D-LLaVA) · [HF LoRA](https://huggingface.co/djiajunustc/3D-LLaVA-7B-LoRA) | Point cloud + Omni Superpoint Transformer | Text + **3D referring masks** | 7B (LLaVA-1.5 / Vicuna-7B) | T4 (4/8-bit) / **L4 24GB (FP16)** |
| **GPT4Scene** | ICLR 2026 | [arXiv:2501.01428](https://arxiv.org/abs/2501.01428) · [GitHub](https://github.com/Qi-Zhangyang/GPT4Scene-and-VLN-R1) | Video frames + BEV w/ consistent obj IDs | Text + object marker IDs | Qwen2-VL-7B | **L4 24GB** *(est.)* / A100 |
| **Ross3D** | ICCV 2025 | [arXiv:2504.01901](https://arxiv.org/abs/2504.01901) · [GitHub](https://github.com/Haochen-Wang409/ross3d) · [HF](https://huggingface.co/HaochenWang/llava-video-qwen2-7b-ross3d) | Multi-view RGB video (reconstructive tuning) | Text (QA, cap, ScanRefer) | 7B (`LLaVA-Video-Qwen2-7B`) | T4 (4-bit) / **L4 24GB** *(est.)* |
| **SpatialLM** | NeurIPS 2025 | [arXiv:2506.07491](https://arxiv.org/abs/2506.07491) · [GitHub](https://github.com/manycore-research/SpatialLM) | Point cloud (LiDAR / RGB-D / SLAM) | Structured walls/doors + **oriented 3D bboxes** (59 fixed classes) | Qwen-0.5B / Llama-1B | **T4 16GB (easy, 4–12 GB)** |
| **GaussianVLM** | arXiv Jul 2025 | [arXiv:2507.00886](https://arxiv.org/abs/2507.00886) · [GitHub](https://github.com/insait-institute/GaussianVLM) | **Native 3DGS** + SigLIP2 feats (~132 tokens) | Text only (ROI *input* only) | OPT-1.3B + SigLIP2-base | **T4 16GB (likely easy)** |
| **REALM** | CVPR 2026 | [arXiv:2510.16410](https://arxiv.org/abs/2510.16410) · [Project](https://ChangyueShi.github.io/REALM) · [GitHub](https://github.com/ChangyueShi/REALM-Code) | **3DGS** (global + close-up novel views) | **3D Gaussian mask** | MLLM-agent (backend-agnostic) | Depends on MLLM backend |

#### Key Per-Paper Highlights & Trade-offs

- **LLaVA-3D** *(ICCV 2025)* — Best **native 3D grounding decoder** bridge for 3DGS: render multi-view RGB + depth + camera poses straight from the splat (no Mask3D!), pool CLIP patches into 0.2m "3D Patches", and decode tight 3D bounding boxes via a dedicated grounding decoder while retaining 2D open-vocab semantics. Caveat: tune voxel size/viewpoints for tiny objects like cups.
- **Video-3D LLM** *(CVPR 2025)* — Feeds a rendered walkthrough video from the 3DGS + explicit `(x, y, z)` 3D position encodings into `LLaVA-Video-Qwen2-7B` and emits **9-DoF 3D bbox JSON** (`[x,y,z,dx,dy,dz,roll,pitch,yaw]`). Outperforms LLaVA-3D on ScanRefer with less training data; manage frame count on Colab VRAM.
- **3D-LLaVA** *(CVPR 2025)* — Uses an Omni Superpoint Transformer over point clouds (extracted from Gaussian centers) to emit **3D referring instance masks** directly with open HF LoRA weights (`djiajunustc/3D-LLaVA-7B-LoRA`). Caveat: sensitive to point-cloud density/superpoint quality vs. high-res RGB rendering.
- **GPT4Scene** *(ICLR 2026)* — Renders both egocentric views and a top-down orthographic BEV image (trivial with 3DGS!) with Set-of-Mark object IDs fed to `Qwen2-VL-7B`. Caveat: depends on an external detector/tracker stamping markers consistently (missed cups can't be picked).
- **GaussianVLM** *(arXiv Jul 2025)* — First true open-weights **native 3DGS-to-LLM** architecture: compresses ~40,000 SigLIP2-annotated Gaussians (via SceneSplat) down to **~132 tokens** for `OPT-1.3B` (weights on HF: `amhalacheva/GaussianVLM_SceneSplat`). Caveat: older OPT-1.3B LLM and **text-only output**—requires pairing with per-Gaussian SigLIP2 cosine similarity to highlight the target in 3D.
- **SpatialLM** *(NeurIPS 2025)* — Ultra-lightweight (`Qwen-0.5B` / `Llama-1B`, 4–12 GB VRAM) outputting clean oriented 3D room/furniture boxes (`manycore-research` on HF). Caveat: **fixed 59-class taxonomy**—cannot ground open-vocabulary queries like *"red cup next to the laptop"*.
- **SpatialRGPT** *(NeurIPS 2024)* & **SpatialBot-3B** *(ICRA 2025, [arXiv:2406.13642](https://arxiv.org/abs/2406.13642), [GitHub](https://github.com/BAAI-DCAI/SpatialBot))*: Excel at relative depth/distance/size questions from a single RGB+depth view (and **SpatialVLM**, CVPR 2024, [arXiv:2401.12168](https://arxiv.org/abs/2401.12168), closed weights), but output **text only** and require 2D region prompts as input.
- **Foundational Context:** **3D-LLM** (early multi-view→3D, dated FlanT5/OPT backbones), **PointLLM** (object-only, text-only), **Chat-Scene** (precursor Chat-3D [arXiv:2308.08769](https://arxiv.org/abs/2308.08769), TPAMI extension Chat-Scene++ [arXiv:2603.27507](https://arxiv.org/abs/2603.27507); clean `<OBJ_i>` pointing IDs, but bottlenecked by closed-set Mask3D), **LL3DA** (tiny OPT-1.3B, click-prompt *input* only), **LEO** (embodied generalist), **Grounded 3D-LLM** (`<ref>` tokens; mirrors `YilunChen01/Grounded-3D-LLM` / `Sage-PhysicalAI/Grounded_3D-LLM`, Tiny-Vicuna-1B fits T4), **Scene-LLM** (no verified public repo/weights), **Ross3D** (reconstructive video tuning on Qwen2-7B).

**Honorable Mentions (2025–2026 Adjacent 3D-MLLMs):**
- **MLLMSplat** *(CVPR 2026; arXiv/repo unverified)* — Training-free 3DGS tokenizer adapting 2D MLLMs (`Qwen2.5-VL` / `OmniGen2`) for understanding, generation, and editing.
- **VG-LLM** *(NeurIPS 2025, [arXiv:2505.24625](https://arxiv.org/abs/2505.24625), [GitHub](https://github.com/LaVi-Lab/VG-LLM))* — Video + 3D geometry encoder priors outputting Qwen2.5-VL 9-DoF 3D bbox JSON.
- **VLM-3R** *(CVPR 2026, [arXiv:2505.20279](https://arxiv.org/abs/2505.20279), [GitHub](https://github.com/VITA-Group/VLM-3R))* — Adds instruction-aligned 3D reconstruction + camera trajectory tokens to monocular video VLMs.
- **Spatial-MLLM** *([arXiv:2505.23747](https://arxiv.org/abs/2505.23747), [GitHub](https://github.com/THU-SI/Spatial-MLLM))* — Dual 2D + feed-forward 3D geometry encoder trained via SFT/GRPO.
- **3D-R1** *([arXiv:2507.23478](https://arxiv.org/abs/2507.23478), [GitHub](https://github.com/AIGeeksGroup/3D-R1))* — RL/GRPO reasoning foundation model for 3D VLMs with dynamic view selection and Scene-30K CoT data.
- **MLLM-For3D** *(NeurIPS 2025)* & **S²-MLLM** *(CVPR 2026)* — 3D reasoning segmentation & structural intra/inter-view grounding attention.

---

### 2.3 3D Visual Grounding, Referring Segmentation & 2D-to-3D Lifting

#### Summary Table: 16 Core Visual Grounding & Scene-Graph Papers

| Paper | Venue / Year | Links | Mechanism | Output | Training? | Colab Feasibility |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ScanRefer** | ECCV 2020 | [arXiv:1912.08830](https://arxiv.org/abs/1912.08830) · [GitHub](https://github.com/daveredrum/ScanRefer) | Supervised 3D detector + text fusion | Axis-aligned 3D bbox | Yes (ScanNet) | T4 (inf.) |
| **ReferIt3D** (Nr3D/Sr3D) | ECCV 2020 | [Project](https://referit3d.github.io/) · [Paper](https://link.springer.com/chapter/10.1007/978-3-030-58536-5_25) · [GitHub](https://github.com/referit3d/referit3d) | GNN neural listener over GT proposals | Selected 3D instance | Yes (proposals) | T4 (inf.) |
| **3D-VisTA** | ICCV 2023 | [arXiv:2308.04352](https://arxiv.org/abs/2308.04352) · [GitHub](https://github.com/ZiyuZhu/3D-VisTA) | Unified pre-trained Transformer (ScanScribe) | Selected 3D bbox | Pre-trained + FT | T4 (inf.) *(est.)* |
| **3D-GRAND** | CVPR 2025 | [arXiv:2406.05132](https://arxiv.org/abs/2406.05132) · [Project](https://3d-grand.github.io/) · [GitHub](https://github.com/3d-grand/3d_grand_demo) | 6.2M grounded inst. tuning + 3D-POPE | Text + 3D obj boxes/IDs | Dataset-trained | L4/A100 (T4 4-bit *est.*) |
| **OpenScene** | CVPR 2023 | [arXiv:2211.15654](https://arxiv.org/abs/2211.15654) · [GitHub](https://github.com/pengsongyou/openscene) | 2D CLIP/LSeg/OpenSeg→3D + Sparse UNet | Per-point heatmap/mask | Zero-shot query | **T4 OK** |
| **OpenMask3D** | NeurIPS 2023 | [arXiv:2306.13631](https://arxiv.org/abs/2306.13631) · [GitHub](https://github.com/OpenMask3D/openmask3d) | Mask3D proposals + multi-view SAM/CLIP | 3D instance masks | Zero-shot sem. | T4 tight / **L4 rec.** |
| **ConceptGraphs** | ICRA 2024 | [arXiv:2309.16650](https://arxiv.org/abs/2309.16650) · [Project](https://concept-graphs.github.io/) · [GitHub](https://github.com/concept-graphs/concept-graphs) | SAM+OpenCLIP nodes + LLM relation edges | Graph node / 3D cluster | Zero-shot (offline) | **API + L4 rec.** |
| **HOV-SG** | RSS 2024 | [arXiv:2403.17846](https://arxiv.org/abs/2403.17846) · [GitHub](https://github.com/hovsg/HOV-SG) | Floor→Room→Object hierarchy (75% smaller) | Graph node / nav pose | Zero-shot (offline) | **API + L4** (high RAM) |
| **LLM-Grounder** | ICRA 2024 | [arXiv:2309.12311](https://arxiv.org/abs/2309.12311) · [Project](https://chat-with-nerf.github.io/) · [GitHub](https://github.com/chat-with-nerf/chat-with-nerf) | GPT-4 decomposes → OpenScene/LERF → verify | 3D bbox / region | Zero-shot | **API + T4/L4** |
| **ZSVG3D** | CVPR 2024 | [arXiv:2311.15383](https://arxiv.org/abs/2311.15383) · [GitHub](https://github.com/CurryYuan/ZSVG3D) | Neuro-symbolic Python program over 3D modules | Selected 3D bbox/mask | Zero-shot | **API + T4/L4** |
| **Transcrib3D** | IROS 2024 | [arXiv:2404.19221](https://arxiv.org/abs/2404.19221) · [Project](https://ripl.github.io/Transcrib3D/) · [GitHub](https://github.com/ripl/Transcrib3D) | Transcribe 3D objects to text + LLM code loop | Selected 3D instance | Zero-shot | **API + T4** |
| **VLM-Grounder** | CoRL 2024 | [arXiv:2410.13860](https://arxiv.org/abs/2410.13860) · [GitHub](https://github.com/OpenRobotLab/VLM-Grounder) | Pure RGB keyframes + GPT-4o/GDINO1.5/SAM/PATS | Lifted 3D bbox | **Zero-shot** | **API + T4 OK** |
| **Reason3D** | 3DV 2025 | [arXiv:2405.17427](https://arxiv.org/abs/2405.17427) · [GitHub](https://github.com/KuanchihHuang/Reason3D) | Superpoint + frozen Flan-T5 (`[LOC]`, `[SEG]`) | Text + dense 3D mask | Task-trained | T4/L4 *(est.)* |
| **SeeGround** | CVPR 2025 | [arXiv:2412.04383](https://arxiv.org/abs/2412.04383) · [Project](https://seeground.github.io/) · [GitHub](https://github.com/iris0329/SeeGround) | Query-aligned rendered view + 3D obj text | Selected 3D bbox | Zero-shot | 8×A100 default (`72B`); API/7B alt |
| **GVR** | arXiv Sep 2025 | [arXiv:2509.15871](https://arxiv.org/abs/2509.15871) · [Demos](https://github.com/leviome/GVR_demos) *(full code unverified)* | **3DGS view retrieval** (SAM 2 + CLIP + GDINO) | **3D Gaussian mask** | **Zero-shot / no opt.** | **T4–L4 likely OK** |
| **Z3D** | arXiv Feb 2026 | [arXiv:2602.03361](https://arxiv.org/abs/2602.03361) · [GitHub](https://github.com/col14m/z3d) | Multi-view imgs + VLM reasoning + mask voting | 3D bbox / instance mask | **Zero-shot** | **API + T4/L4** |

#### Highlighted Metrics & Takeaways from Grounding Literature
- **3D-VisTA** *(ICCV 2023)*: **64.2%** overall on Nr3D (vs. 57.5% from scratch) and **+8.1% Acc@0.5** over prior SOTA on ScanRefer.
- **ZSVG3D** *(CVPR 2024)*: **36.4% Acc@0.25 / 32.7% Acc@0.5** on ScanRefer (zero-shot with Mask3D proposals); exact geometric functions prevent LLM arithmetic hallucination, though vulnerable to missing proposals.
- **VLM-Grounder** *(CoRL 2024)*: **51.6% Acc@0.25** on ScanRefer and **48.0%** on Nr3D **strictly zero-shot from RGB images only** — huge validation that reading high-res 2D views beats closed-set 3D detectors for small novel objects.
- **SeeGround** *(CVPR 2025)*: **44.1%** on ScanRefer and **46.1%** on Nr3D using dynamic view selection + `Qwen2-VL-72B-Instruct` (vLLM `tensor_parallel_size=8` default; smaller 7B/API reduces cost).
- **GVR** *(arXiv Sep 2025)*: **87.5% Acc / 56.2% IoU** on LERF-Mask and **95.4%** overall accuracy on 3D-OVS — **zero per-scene 3DGS distillation!** Builds semantic+depth "knowledge books" from SAM 2 + CLIP + Grounding DINO.
- **Z3D** *(arXiv Feb 2026)*: Up to **54.2% Acc@0.25 / 46.0% Acc@0.5** on ScanRefer and **~54.8%** on Nr3D via multi-view VLM reasoning + mask voting.
- **Additional 2025–2026 Zero-Shot Grounders:**
  - **SPAZER** *(NeurIPS; arXiv Jun 2025)* — [arXiv:2506.21924](https://arxiv.org/abs/2506.21924) · [GitHub](https://github.com/JZ-9962/SPAZER): GPT-4o spatial-semantic progressive reasoning agent (**+9.0%** ScanRefer, **+10.9%** Nr3D over prior ZS baselines).
  - **UZ3DVG** *(CVPR 2026)* — [CVF OA](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_UZ3DVG_Unaided_Zero-Shot_3D_Visual_Grounding_with_Generated_Language_Conditions_CVPR_2026_paper.html) · [GitHub](https://github.com/tanwb/UZ3DVG): Distills offline VLM pseudo-labels & reasoning chains into a lightweight point-cloud student running at **7.69 FPS (~38× faster)**.
  - **SceneGraphGrounder** *(arXiv May 2026, sub. IEEE RA-L)* — [arXiv:2605.21788](https://arxiv.org/abs/2605.21788): Visual-marker-prompted VLM lifts 2D relations into a persistent 3D scene graph for structured graph matching.

#### Key 2D Foundation, Pointing & Native-3D VLM Building Blocks (for 2D-to-3D Lifting)

| Building Block | Verified Ref / Repo | Grounding Output | Notes & Colab Feasibility |
| :--- | :--- | :--- | :--- |
| **Grounding DINO + SAM 2 / 2.1** (*Grounded-SAM-2*) | GDINO: [2303.05499](https://arxiv.org/abs/2303.05499) ([repo](https://github.com/IDEA-Research/GroundingDINO)) · SAM 2: [2408.00714](https://arxiv.org/abs/2408.00714) ([repo](https://github.com/facebookresearch/segment-anything-2)) · [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2) | Open-set 2D bbox + pixel mask + multi-view/orbit tracking | Workhorse lifting stack. Weak alone on relational expressions (*"next to the sink"*) — pair with a VLM/LLM query resolver. |
| **Molmo / MolmoAct / MolmoPoint** *(Ai2)* | Molmo: [2409.17146](https://arxiv.org/abs/2409.17146) · MolmoAct: [2508.07917](https://arxiv.org/abs/2508.07917) ([repo](https://github.com/allenai/molmoact)) · MolmoPoint: [2603.28069](https://arxiv.org/abs/2603.28069) (in [molmo2](https://github.com/allenai/molmo2)) | Precise **2D `(x, y)` click pointing** (MolmoPoint: **70.7%** PointBench, **61.1%** ScreenSpotPro) | Ideal for clicking exact targets on rendered 3DGS views to prompt SAM 2.1! Molmo-7B 4-bit fits T4 16GB. |
| **Qwen2.5-VL & Qwen3-VL** *(Alibaba)* | Qwen2.5-VL: [2502.13923](https://arxiv.org/abs/2502.13923) ([repo](https://github.com/QwenLM/Qwen2.5-VL)) · Qwen3-VL: [2511.21631](https://arxiv.org/abs/2511.21631) ([repo](https://github.com/QwenLM/Qwen3-VL), `cookbooks/3d_grounding.ipynb`) | 2D bboxes/points + **native 3D bbox JSON** | Qwen3-VL ships dense **2B/4B/8B/32B** & MoE variants. 3B–7B/8B (4-bit) fit T4/L4. |
| **Gemini API / Robotics-ER** *(Google DeepMind)* | [2503.20020](https://arxiv.org/abs/2503.20020) · `google-genai` docs (`gemini-2.5-flash`) | Normalized 2D (`0–1000`) & 3D bounding boxes, pointing, multi-view correspondence | **0 GB local VRAM** — lowest engineering friction for strong relational reasoning in a Free Colab T4 MVP. |

---

### 2.4 Spatial Reasoning Benchmarks, Datasets & Known Failure Modes

#### A. 14 Key Benchmarks & Evaluation Metrics

| Benchmark | Venue / Year | URL | Input Modality | Tasks & Metrics | Key Takeaway Scores / Findings |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ScanRefer** | ECCV 2020 | [arXiv:1912.08830](https://arxiv.org/abs/1912.08830) | ScanNet RGB-D + >51K texts | 3D visual grounding (Unique vs. Multiple) · **Acc@0.25 / 0.5** | Unique (~65–68%) far easier than Multiple distractors (~30–34%). |
| **ScanQA** | CVPR 2022 | [arXiv:2112.10482](https://arxiv.org/abs/2112.10482) | ScanNet RGB-D + free-form QA | 3D scene QA · **EM@1/10, BLEU, ROUGE-L, METEOR, CIDEr** | Early baselines ~60–70 CIDEr; modern 3D-LMMs/GPT4Scene reach **99–105+**. |
| **SQA3D** | ICLR 2023 | [arXiv:2210.07474](https://arxiv.org/abs/2210.07474) | Indoor scans + situated prompt | Situated perspective QA · **EM@1, Acc@0.5m** | **Human: 90.06%** vs. early ~26–47%; modern 3D VLMs ~51–63.5+ EM@1. |
| **OpenEQA** | CVPR 2024 | [Project](https://open-eqa.github.io/) · [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Majumdar_OpenEQA_Embodied_Question_Answering_in_the_Era_of_Foundation_Models_CVPR_2024_paper.html) | Video (**EM-EQA**) / active (**A-EQA**); >180 scenes | Open-vocab embodied QA · **LLM-Match** | **Human: 85.9–86.8%** vs. **GPT-4V: ~48.5–49.6%** (~42.6% spatial). |
| **BLINK** | ECCV 2024 | [arXiv:2404.12390](https://arxiv.org/abs/2404.12390) | Single-/multi-image | 14 perception/spatial tasks · **MCQ Acc** | **Human: ~95.7%**; GPT-4V/Gemini at release only ~13–15% over random. |
| **CV-Bench** *(Cambrian-1)* | NeurIPS 2024 (Oral) | [arXiv:2406.16860](https://arxiv.org/abs/2406.16860) | Single-image (2,638 ex.) | 2D relations/counting & 3D depth/dist. · **Acc** | DINOv2 excels on vision-centric metrics; Spatial Vision Aggregator helps. |
| **3DSRBench** | ICCV 2025 | [arXiv:2412.07825](https://arxiv.org/abs/2412.07825) | Single-image w/ 6D viewpoints | 12 spatial types · **Acc + FlipEval** (bias check) | Severe drop on height, orientation, fine localization, uncommon 6D views. |
| **VSI-Bench** | CVPR 2025 (Oral) | [arXiv:2412.14171](https://arxiv.org/abs/2412.14171) | Egocentric indoor videos | Distances, counts, sizes, layout · **Acc / MRA** | **Human: 79%** (+33 pts vs Gemini-1.5 Pro). **Verbal CoT/ToT fails**; cognitive maps help! |
| **SPAR-Bench** | NeurIPS 2025 D&B | [arXiv:2503.22976](https://arxiv.org/abs/2503.22976) | Single/multi-view/video (4.5K scenes) | 33 3D tasks (w/ SPAR-7M) · **Acc / MRA** | Scaling 3D-derived 2D spatial supervision boosts reasoning without rigid 3D encoders. |
| **ViewSpatial-Bench** | ECCV 2026 | [arXiv:2505.21500](https://arxiv.org/abs/2505.21500) | Single/multi-view | Egocentric vs. allocentric frames · **Acc** | **Human: 93%** vs. **GPT-4o / Gemini 2.0 Flash: 32.6–35.0%** (chance ~26.3%). |
| **MMSI-Bench** | ICLR 2026 | [arXiv:2505.23764](https://arxiv.org/abs/2505.23764) | Multi-image (1,000 human MCQs) | Overlap, reconstruction, multi-view logic · **Acc** | **Human: ~97%** vs. open-source **~30%**, frontier o3/GPT-5 class **~40%**. |
| **OmniSpatial** | arXiv Jun 2025 | [arXiv:2506.03135](https://arxiv.org/abs/2506.03135) | Images / scenes | 50 cognitive subcategories · **Acc** | **PointGraph** & **SpatialCoT** (novel-view CoT) help close gaps. |
| **MindCube** | ICLR 2026 | [arXiv:2506.21458](https://arxiv.org/abs/2506.21458) | Limited multi-view (unseen space) | Positions, Orientations, Dynamics · **Acc** | **"Map-Then-Reason"**: **37.8% → 57.8% (+20.0%)**; RL hits **61.3% (+23.5%)**. |
| **SceneBench** *(3DGS)* | arXiv Sep 2026 | [arXiv:2609.16233](https://arxiv.org/abs/2609.16233) | **966 3DGS scenes** (>183K nodes) | Hierarchical tree + spatial intel + QRA · **Acc** | VLMs hit **up to 85%** recognition, drop to **~60%** on counting & multi-step reasoning. |

*Targeted occlusion/uncertainty benchmarks (2025–2026):* **CAPTURe** ([arXiv:2504.15485](https://arxiv.org/abs/2504.15485), Apr 2025 — amodal occluded counting) and **SpatialUncertain** ([arXiv:2605.30557](https://arxiv.org/abs/2605.30557), May 2026 — viewpoint uncertainty under occlusion).

#### B. 10 Room-Scale 3D & 3DGS Datasets

| Dataset | URL | Format | Size / Scene Count | Access / License | Quick Colab Pick? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mip-NeRF 360** (+ INRIA `.ply`) | [Project](https://jonbarron.info/mipnerf360/) · INRIA `models.zip` | Multi-view RGB + **pre-trained 3DGS `.ply`** | 9 scenes (4 indoor: *bonsai, counter, kitchen, room*); raw 25–45 GB; INRIA `.ply` zip **14 GB** | **Open academic** (no gate) | **#1 Instant `.ply` pick** |
| **LERF / LERF-OVS** | [lerf.io](https://www.lerf.io) · [GitHub](https://github.com/kerrj/lerf) · [HF feats](https://huggingface.co/datasets/JUNHAKBAE/THGS-lerf-ovs-language-features) | Multi-view RGB + COLMAP + lang feature packs | 9 orig. / 4 core (`waldo_kitchen`, `teatime`, `figurines`, `ramen`); packs **2.1–9.5 GB** | **Open research mirrors** | **#1 Language-3DGS pick** |
| **3D-OVS** | [GitHub](https://github.com/Kunhao-Liu/3D-OVS) | Multi-view RGB + open-vocab seg labels | 10 scenes; few GBs each | **Open academic** | **Great pick** |
| **InteriorGS** | [HF: spatialverse/InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) | Compressed **3DGS `.ply`** + floorplans + semantics | 1,000 indoor scenes; **~43.8 GB** total | **Gated** (HF terms) | **Strong** (partial pulls) |
| **ScanNet fixed-XYZ 3DGS** | [HF: scannet_default_fixed_xyz_3dgs](https://huggingface.co/datasets/GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat) | Pre-trained 3DGS `.ply`/`.npy` (no feats) | **~13.1 GB** | **Gated** (ScanNet terms) | **Good mid-size pick** |
| **ScanNet++ v2 MCMC 3DGS** | [HF: scannetpp_v2_mcmc_3dgs](https://huggingface.co/datasets/GaussianWorld/scannetpp_v2_mcmc_3dgs) | Pre-trained 3DGS | 956 scenes (~1.43B Gaussians) | **Gated** (ScanNet++ terms) | Selective pulls only |
| **SceneSplat-7K** *(+ 49K)* | [HF: GaussianWorld/scene_splat_7k](https://huggingface.co/datasets/GaussianWorld/scene_splat_7k) | Pre-trained 3DGS `.ply` + `.npy` lang feats | 7,916 indoor scenes; **~2.76 TB** | **Gated** (source-dependent) | Selective pulls only |
| **ScanNet** | [scan-net.org](http://www.scan-net.org/) | RGB-D, meshes, semantics | 1,500+ scans; **~1–1.2 TB** | **Gated** (signed form) | Poor for full pull |
| **ScanNet++** | [scannetpp.mlsg.cit.tum.de](https://scannetpp.mlsg.cit.tum.de/) | DSLR, iPhone RGB-D, meshes | 1,006+ scenes; **1.5–9 TB** | **Gated** (approval + token) | Single scenes only |
| **3RScan / ARKitScenes** | [3RScan](https://github.com/WaldJohannaU/3RScan) · [ARKitScenes](https://github.com/apple/ARKitScenes) | RGB-D, meshes, GT 3D boxes | 1,482 / 5,047 scans; hundreds GB–>1 TB | **Gated** (online/Apple terms) | Single scans only |

#### C. 5 Key Survey Papers (2024–2026) & Documented Failure Modes

1. *When LLMs step into the 3D World: A Survey and Meta-Analysis* — X. Ma et al. (May 2024 / v2 Oct 2025) · [arXiv:2405.10255](https://arxiv.org/abs/2405.10255)
2. *How to Enable LLM with 3D Capacity? A Survey of Spatial Reasoning in LLM* — J. Zha et al. (IJCAI 2025) · [arXiv:2504.05786](https://arxiv.org/abs/2504.05786)
3. *Spatial Reasoning in Multimodal LLMs: A Survey of Tasks, Benchmarks and Methods* — W. Liu et al. (Nov 2025) · [arXiv:2511.15722](https://arxiv.org/abs/2511.15722)
4. *A Survey on 3D Gaussian Splatting Applications: Segmentation, Editing, and Generation* — S. He et al. (Aug 2025) · [arXiv:2508.09977](https://arxiv.org/abs/2508.09977)
5. *Language Embedding for 3D Scene Understanding* — M. C. Zaouali et al. (Aug 2025) · [arXiv:2508.05064](https://arxiv.org/abs/2508.05064) *(bonus: 3D & 4D World Modeling, [arXiv:2509.07996](https://arxiv.org/abs/2509.07996))*

**Top 7 Documented LLM/VLM 3D Spatial Failure Modes (Design Implications for Our Prototype):**
1. **Perspective-Taking & Egocentric Bias:** Models default to the camera's viewpoint and collapse on allocentric frames (*"to the chair's left"*), inverting left/right under rotation (*ViewSpatial-Bench*: 32.6–35% vs. 93% human; *3DSRBench*, *MindCube*). → *Mitigation:* Render a query-aligned viewpoint or supply explicit camera/object coordinate vectors.
2. **Depth, Scale & Metric Blindness:** Standard 2D encoders flatten 3D geometry; pixel size is confused with physical distance (*VSI-Bench*). → *Mitigation:* Always pass rendered **3DGS metric/expected depth** (`RGB+ED`) and compute exact 3D Euclidean distances/offsets in Python rather than asking the LLM to guess.
3. **Occlusion & Overconfident Hallucination:** Error rates spike under partial/full occlusion (*CAPTURe*), and VLMs "don't know when they don't know" (*SpatialUncertain*). → *Mitigation:* Multi-view orbiting + close-up novel-view inspection (**REALM** style) + requiring agreement across ≥2 views.
4. **Multi-View Inconsistency & Lack of Object Permanence:** Models contradict themselves across viewpoints due to lack of global 3D memory (*MMSI-Bench*: ~30–40% vs. 97% human). → *Mitigation:* Fuse 2D detections into a **single shared 3D Gaussian/point-cloud frame** via camera extrinsics & alpha-weighted visibility voting.
5. **Language-Prior Dominance & Verbal CoT Failure:** Longer text CoT/ToT **fails** to fix spatial errors (*VSI-Bench*); models guess from text co-occurrence instead of geometry. → *Mitigation:* Use explicit **cognitive maps / top-down BEV / 3D coordinates** (*MindCube*: +20% jump!) before reasoning.
6. **Compositional / Hierarchical Drop-Off:** Even on photorealistic 3DGS (*SceneBench*), VLMs drop from **85%** (basic recognition) to **~60%** (counting & multi-step relational logic). → *Mitigation:* Explicitly compute counts/distances over lifted 3D instance clusters.
7. **2D Projection Bottlenecks:** Simply scaling 2D image-text pretraining hits diminishing returns without explicit 3D geometric inductive bias.

---

## 3. Master Comparison Matrix

Side-by-side comparison of the **16 most relevant methods** for turning a room-scale 3DGS + natural-language query into highlighted 3D geometry:

| Method | Paradigm | 3D Input | LLM / VLM Used | Relational Reasoning | Output Precision | Open Code? | Train / Scene? | Est. Inference VRAM | Free Colab T4 (16GB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LangSplat** | Lang-3DGS | Posed RGB + 3DGS | CLIP + SAM (no LLM) | Weak (bag-of-words) | 2D map (threshold 3D) | [Yes](https://github.com/minghanqin/LangSplat) | Yes (~25 min) | ~4 GB query / ≥24 GB train | Tight (train) / OK (infer) |
| **LangSplatV2** | Lang-3DGS | Posed RGB + 3DGS | CLIP + SAM (no LLM) | Weak | High-D map (385 FPS) | [Yes](https://github.com/ZhaoYujie2002/LangSplatV2) | Yes | ≥24 GB target | Tight |
| **Occam's LGS** | Lang-3DGS | Posed RGB + 3DGS | Full-D CLIP (no LLM) | Weak | Per-Gaussian sim | [Yes](https://github.com/insait-institute/OccamLGS) | **No (~16 s)** | Low (unverified GB) | **Likely OK** |
| **OpenGaussian** | Lang-3DGS | Posed RGB + 3DGS | CLIP + SAM (no LLM) | Weak (clusters aid LLM) | **3D Gaussian mask** | [Yes](https://github.com/yanmin-wu/OpenGaussian) | Yes (90k steps) | Unverified | Slow / tight |
| **SceneSplat** | Lang-3DGS | **Raw 3DGS `.ply`** | Pretrained 3DGS VL enc. | Weak–Mod. | Per-Gaussian embeds | [Yes](https://github.com/RunyiYang/SceneSplat_inference) | **No (~14 s)** | Unverified (L4 class) | Possible (small room) |
| **ReferSplat** | Lang-3DGS | Posed RGB + 3DGS | Cross-modal text enc. | **Strong** | **3D Gaussian mask** | [Yes](https://github.com/heshuting555/ReferSplat) | Yes | Unverified | Unverified |
| **ReLaGS** | Scene Graph + 3DGS | Posed RGB + 3DGS | GNN + lang features | **Very Strong** | **3D mask + graph** | [Yes](https://github.com/dfki-av/ReLaGS) | Fast (~12.6 min) | **~7.5 GB core** (>20 GB full) | Core OK / full tight |
| **FlashSplat** | Lifting Primitive | Pre-trained 3DGS + 2D masks | Any external VLM/SAM | Delegated to VLM | **Exact Gaussian IDs** | [Yes](https://github.com/florinshen/FlashSplat) | **No (<30 s)** | Lightweight | **Yes** |
| **LLaVA-3D** | Native 3D-MLLM | Rendered RGB-D + poses | LLaVA-v1.5-7B | **Strong** | **Native 3D bbox** | [Yes](https://github.com/ZCMax/LLaVA-3D) | **No** | ~16–24 GB BF16 (4-bit less) | Tight (4/8-bit *est.*) |
| **Video-3D LLM** | Native 3D-MLLM | Rendered video + depth/pose | LLaVA-Video-Qwen2-7B | **Strong** | **9-DoF 3D bbox JSON** | [Yes](https://github.com/LaVi-Lab/Video-3D-LLM) | **No** | ~16–22 GB BF16 *(est.)* | Tight (4-bit *est.*) |
| **3D-LLaVA** | Native 3D-MLLM | Point cloud (superpoints) | LLaVA-1.5-7B + LoRA | **Strong** | **3D instance mask** | [Yes](https://github.com/djiajunustc/3D-LLaVA) | **No** | ~16–24 GB FP16 *(est.)* | Tight (4/8-bit *est.*) |
| **GaussianVLM** | Native 3DGS-MLLM | **Native 3DGS** + SigLIP2 | OPT-1.3B | Mod.–Strong (QA) | **Text only** | [Yes](https://github.com/insait-institute/GaussianVLM) | Feat. prep | Low (~1.3B, ~132 tok) | **Likely OK** |
| **SpatialLM** | Native 3D-MLLM | Point cloud | Qwen-0.5B / Llama-1B | Layout only (59 cls) | **Oriented 3D bbox** | [Yes](https://github.com/manycore-research/SpatialLM) | **No** | **4–12 GB** | **Yes (easy)** |
| **REALM** | VLM Agent + 3DGS | **3DGS** (novel close-ups) | Pluggable MLLM + SAM | **Very Strong** | **3D Gaussian mask** | [Yes](https://github.com/ChangyueShi/REALM-Code) | **No** | Backend-dependent | **Yes (w/ API)** |
| **VLM-Grounder** | Zero-Shot 2D→3D | Rendered RGB keyframes | GPT-4o + GDINO1.5 + SAM | **Very Strong** | Lifted 3D bbox | [Yes](https://github.com/OpenRobotLab/VLM-Grounder) | **No** | Low (API-backed) | **Yes (w/ API)** |
| **GVR** | Zero-Shot 2D→3DGS | Posed RGB + 3DGS | SAM 2 + CLIP + GDINO | Moderate (no VLM) | **3D Gaussian mask** | [Demos only](https://github.com/leviome/GVR_demos) | **No** | Moderate (2D models) | **Likely OK** |

---

## 4. Google Colab Tooling, Datasets & Visualization Stack

### Colab Baseline Hardware Caveats (2025–2026)
- **Rolling Runtime Drift:** Colab images shifted from Python 3.11 / CUDA 12.5 (2025) to Python 3.12–3.13 / PyTorch 2.10–2.11 / CUDA 13.0 in 2026 rolling runtimes. Always inspect `torch.__version__`, `torch.version.cuda`, and `sys.version` before choosing prebuilt wheels.
- **Free Colab T4 (`sm_75`, Turing, 16GB VRAM):** **No native `bfloat16`** (always use `torch.float16`, e.g., `bnb_4bit_compute_dtype=torch.float16`) and **no `flash-attention-2`** (use `attn_implementation="sdpa"` in `transformers`).
- **Colab Pro L4 (`sm_89`, 24GB) & A100 (`sm_80`, 40GB):** Support both `bfloat16` and `flash-attention-2`.

### A. 3DGS Processing & Rendering Libraries

| Library | URL | Role | Colab T4 Status | Key Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **`gsplat`** (`v1.5.3`, Apache-2.0) | [GitHub](https://github.com/nerfstudio-project/gsplat) | Primary CUDA rasterizer (`RGB+ED` / `D` / `ED` depth + alpha) | **Excellent** (native `sm_75`) | Prebuilt wheels at `docs.gsplat.studio/whl/ptXXcuYYY` lag newest `cp312/cp313`/`cu128–cu130`; fallback JIT build: `TORCH_CUDA_ARCH_LIST="7.5"` + `ninja`. |
| **`nerfstudio`** | Official `docs/colab.ipynb` | Full training/viewer suite | **Fragile** | Breaks often on rolling Colab PyTorch/CUDA/NumPy 2.x upgrades; overkill if only loading `.ply` files. |
| **`diff-gaussian-rasterization` / `simple-knn`** | Legacy submodules (`camenduru` forks) | Original INRIA rasterizer | **Poor** | Frequent `nvcc`/`setuptools` build errors. **Prefer `gsplat`.** |
| **`plyfile`** | [GitHub](https://github.com/dranjan/python-plyfile) | Pure-Python binary/ASCII `.ply` parser | **Excellent** | Zero build issues; exposes `x,y,z`, `scale_0..2` (log), `rot_0..3`, `opacity` (logit), `f_dc_0..2`. |
| **`open3d` (`≥0.20`)** | `pip install open3d` | Native 3DGS tensor I/O & `OffscreenRenderer` | **Good w/ caveat** | Needs Linux Vulkan ICD verification for headless `gaussianSplat` shader. |

### B. Interactive 3DGS Visualization in Colab

| Viewer | URL / Install | Direct Cell vs. Tunnel | Key Notes |
| :--- | :--- | :--- | :--- |
| **`rerun-sdk[notebook]`** | `pip install "rerun-sdk[notebook]"` | **Direct inline cell** (no tunnel!) | `rr.GaussianSplats3D` + `rr.Boxes3D` / `rr.Arrows3D`! Set `RERUN_NOTEBOOK_ASSET="inline"` if WASM hangs. Single-use queue per `rr.init()`. |
| **`viser`** | [GitHub](https://github.com/viser-project/viser) | **Tunnel rec.** (`cloudflared` quick tunnel) | Colab iframe proxy drops WebSockets; use free `cloudflared` (`*.trycloudflare.com`) or `pyngrok`. Requires converting scale/rot → `(N,3,3)` covariances. Best live slider/UI demo! |
| **SparkJS (`@sparkjsdev/spark`)** | [GitHub](https://github.com/sparkjsdev/spark) | HTML iframe (needs CORS/proxy URL) | World Labs Three.js `SplatMesh` + LoD streaming; native Three.js arrows/wireframes alongside `.ply`/`.spz`/`.splat`. |
| **`GaussianSplats3D`** | [GitHub](https://github.com/mkkellogg/GaussianSplats3D) | HTML iframe / proxy | Self-contained Three.js viewer; supports `.ksplat` conversion. |
| **PlayCanvas SuperSplat** | `superspl.at` | External URL (`?load=<url>`) | Zero-code inspection/sharing for publicly hosted `.ply` files. |
| **`plotly` (`go.Scatter3d`)** | Built-in / pip | **Direct inline cell** | Point centers only; lags above 50k–100k points (downsample to 20k–50k). Debug fallback only. |

### C. Four Practical Techniques to Highlight & Point to Target Gaussians

1. **Direct SH Color (`f_dc_0..2`) & Logit Opacity Editing:** Convert desired tint RGB via $\text{f\_dc} = (\text{RGB} - 0.5) / C_0$ ($C_0 = 0.28209479$), optionally zero `f_rest_*` for view-independent glow, and adjust logit `opacity` ($-\ln(1/\alpha - 1)$) to spotlight targets and dim the room. Instant, portable to every `.ply` viewer.
2. **Alpha-Weighted Inverse Pixel-to-Gaussian Visibility Voting (2D Masks → 3D IDs):** Since alpha compositing is linear in per-Gaussian color ($\mathbf{C} = \sum_n \mathbf{c}_n \alpha_n T_n$), accumulate each Gaussian's transmittance weight ($\alpha_n T_n$) across inside-mask vs. outside-mask pixels (either **FlashSplat**'s closed-form LP or a **pure-PyTorch `gsplat` autograd trick**: backprop $\mathcal{L} = \sum \mathbf{I}_{\text{mask}} \cdot \mathbf{C}$ onto dummy zero-init `colors` so $\partial \mathcal{L}/\partial c_n$ directly equals summed visibility inside the mask). Avoids selecting occluded background Gaussians behind the object. Alternatively, for a fast MVP, unproject 2D mask pixels with `gsplat`'s `render_mode="RGB+ED"` expected depth and snap nearby Gaussians.
3. **Baked Synthetic Pointer Arrow / Bounding-Box Gaussians:** Append synthetic high-opacity colored Gaussians forming a 3D arrow shaft/cone or 12-edge wireframe box directly into the exported `.ply` via `plyfile`. Self-contained and viewable anywhere, though slightly fuzzier than vector meshes.
4. **Native Vector Overlays (`viser` / `SparkJS` / `rerun-sdk`):** Keep the `.ply` untouched and draw crisp dynamic 3D arrows, coordinate frames, and bounding boxes in the viewer scene graph. Cleanest UX for multi-turn querying.

### D. Lightweight Vision & VLM Stack (Colab T4 16GB vs. L4 24GB)

| Model | Precision | Est. Inference VRAM | T4 (16GB, `sm_75`) | L4 (24GB, `sm_89`) |
| :--- | :--- | :--- | :--- | :--- |
| **DINOv2** (`s`/`b`/`l`) | FP16 | ~1.5–6 GB | **Easy** | **Easy** |
| **OpenCLIP / SigLIP 2** (`B`/`L`/`So400m`/`1B`) | FP16/BF16 | ~2–8.5 GB (`1B`: ~10–13 GB) | **Easy** up to `So400m` | **Easy** (all) |
| **Grounding DINO** (`swint_ogc`) | FP16 | ~3–4 GB solo | **Easy** | **Easy** |
| **SAM 2.1** (`hiera_small`/`base_plus`) | FP16 | ~2–5 GB solo | **Easy** | **Easy** |
| **Grounded SAM 2.1** (both resident) | FP16 | ~6–9 GB idle / ~11–14 GB peak | **Caution** (≤1024px) | **Comfortable** |
| **Qwen2.5-VL-3B-Instruct** | FP16 / 4-bit | ~8–10 GB / ~4–5.5 GB | **Easy** | **Easy** |
| **Qwen2.5-VL-7B-Instruct** | 4-bit (`bnb`, `fp16`) | ~7.5–10.5 GB (cap `max_pixels`!) | **Fits (4-bit)** | **Easy** |
| **Molmo-7B-D-0924** (native pointing) | 4-bit (`bnb`, `fp16`) | ~11–12.5 GB (~12–15 tok/s) | **Fits (4-bit)** | **Comfortable** |
| **Gemini API** (`gemini-2.5-flash`, `google-genai`) | Cloud API | **0 GB local VRAM** | **Ideal (0 GB)** | **Ideal (0 GB)** |

*(Note: **Molmo 2** / **Qwen3-VL 4B/8B** exact T4 VRAM benchmarks should be verified on the active Colab runtime before locking in.)*

### E. Verified Zero-Auth Public Sample Room `.ply` Splats

- **`kishimisu/3d-gaussian-splatting-webgl` — `room.ply` (270 MB, indoor room):** Direct download URL `https://huggingface.co/kishimisu/3d-gaussian-splatting-webgl/resolve/main/room.ply`
- **`Voxel51/gaussian_splatting` (indoor: `drjohnson`, `playroom`):** [HF Dataset](https://huggingface.co/datasets/Voxel51/gaussian_splatting) (check repo tree under `FO_dataset/<scene>/point_cloud_folder/` for exact `.ply` filename; sizes unverified).
- **`nerfbaselines/nerfbaselines-supplementary` (Mip-NeRF 360 `bonsai`, `counter`, `kitchen`):** [HF Dataset](https://huggingface.co/datasets/nerfbaselines/nerfbaselines-supplementary) (includes `.ksplat` demos and pretrained archives).
- **LERF-OVS (`waldo_kitchen`, `teatime`, `figurines`, `ramen` — COLMAP images + lang features):** [GDrive](https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view?usp=sharing) · [HF backup](https://huggingface.co/datasets/tusharsangam/langsplat-backup) · [Precomputed lang features](https://huggingface.co/datasets/JUNHAKBAE/THGS-lerf-ovs-language-features).

---

## 5. Recommended Colab-Feasible Prototype Architectures (Ranked)

### Option A — **Recommended MVP: Zero-Shot Multi-View 3DGS Lifting + VLM Spatial Reasoning** *(Free Colab T4 16GB)*
*Inspired by **VLM-Grounder**, **REALM**, **GVR**, and **FlashSplat**.*

- **Pipeline:**
  1. Download `room.ply` (270 MB) → load via `plyfile` into GPU tensors.
  2. Render 6–8 orbiting global views (`RGB+ED` + alpha) via **`gsplat`** (plus optional top-down BEV image to reduce perspective-taking errors, per *MindCube* / *GPT4Scene*).
  3. Send views + query (*"Where is the red cup?"*) to **Gemini API (`gemini-2.5-flash`)** *(0 GB local VRAM; or swap in sequential **Qwen2.5-VL-7B 4-bit** / **Molmo-7B 4-bit** for 100% open-weights)* → get normalized 2D bounding boxes / click points on ≥2 views. *(Optional close-up zoom pass à la **REALM** for tiny objects!)*
  4. Prompt **SAM 2.1 (`hiera_small`/`base_plus`, FP16)** to produce tight 2D masks → lift to **exact 3D Gaussian IDs** using `gsplat` expected-depth unprojection (fastest) or **alpha-weighted inverse visibility voting** (`colors` autograd / FlashSplat LP).
  5. Compute 3D centroid + oriented/axis-aligned bounding box; visualize inline in **`rerun-sdk[notebook]`** (zero tunnels!) or interactively via **`viser` + `cloudflared`** with highlighted target Gaussians + 3D pointer arrow.
- **Estimated VRAM / Setup:** **~4–7 GB peak** (with Gemini API) or **~12–13 GB peak sequential** (local 4-bit VLM + SAM 2.1). **Low–Medium setup complexity.**
- **Pros:** Zero per-scene training; works on **any** `.ply` room scan immediately; best small-object recall and relational reasoning (*"red cup next to the sink"*); runs comfortably on Free Colab T4.
- **Cons:** Per-query latency of a few seconds (rendering + VLM call); API mode requires internet + key.

### Option B — **Persistent Feature-Field / Hybrid 3DGS Stack** *(Colab T4 / Pro L4)*
*Built on **Occam's LGS** (~16 s), **SceneSplat** (~14 s), or **ReLaGS** (~12.6 min).*

- **Pipeline:**
  1. Run **Occam's LGS** (with posed images) or **SceneSplat** (raw `.ply` only, no images needed!) to attach language embeddings to every Gaussian in ~15–30 seconds — *or* **ReLaGS** (~12.6 min on L4) for a full 3D semantic scene graph.
  2. Cluster high-response Gaussians / Super-Gaussians into candidate objects with 3D centroids and bounding boxes.
  3. Pass the structured candidate list (plus rendered view crops) to an LLM to disambiguate spatial relations and return target Gaussian cluster IDs.
- **Estimated VRAM / Setup:** **T4 feasible** for Occam's LGS / ReLaGS core (~7.5 GB); **L4 24GB recommended** for SceneSplat / full ReLaGS / LangSplatV2 (385+ FPS queries). **Medium setup complexity.**
- **Pros:** Amortizes visual encoding so repeated queries on the same room run in milliseconds; ReLaGS adds an explicit queryable 3D scene graph.
- **Cons:** Bare CLIP/SigLIP similarity misses complex relational queries unless paired with an LLM/GNN layer; SceneSplat can exhibit domain gap on unusual in-the-wild captures.

### Option C — **End-to-End Native 3D-MLLM** *(Colab Pro L4 24GB / A100 40GB)*
*Built on **LLaVA-3D-7B** (`ZCMax/LLaVA-3D`), **Video-3D LLM** (`LaVi-Lab/Video-3D-LLM`), or **3D-LLaVA** (`djiajunustc/3D-LLaVA`).*

- **Pipeline:**
  1. Render 16–32 RGB-D frames + exact camera poses along a smooth orbit from the 3DGS room using `gsplat` (for LLaVA-3D / Video-3D LLM), or export Gaussian centers as a superpoint-segmented point cloud (for 3D-LLaVA).
  2. Feed directly into **`LLaVA-3D-7B`** (dedicated 3D bbox grounding decoder), **`Video-3D LLM`** (9-DoF 3D bbox JSON), or **`3D-LLaVA-7B-LoRA`** (3D referring mask).
  3. Draw the returned 3D box / mask over the 3DGS scene in `rerun-sdk` or `viser`.
- **Estimated VRAM / Setup:** **~16–24 GB VRAM** (BF16/FP16 on L4; T4 requires 4-bit/8-bit experimentation). **Medium–High setup complexity.**
- **Pros:** Single unified research model producing native 3D coordinates/boxes/masks; ideal if you want to experiment with end-to-end 3D-MLLM architectures.
- **Cons:** Higher VRAM ceiling (likely requires Colab Pro L4); coarser 0.2m voxel pooling or direct JSON bbox regression can be looser on tiny objects than Option A's SAM 2.1 mask lifting.

*(Lightweight T4 bonus experiment: **GaussianVLM** [OPT-1.3B, ~132 tokens] for native 3DGS conversational QA paired with SigLIP2 cosine heatmapping, or **SpatialLM-0.5B/1B** [4–12 GB VRAM] if you also want crisp oriented walls/doors/furniture boxes.)*

---

## 6. Next Steps & Decisions Needed Before Prototyping

Before writing the Colab prototype notebook, please confirm:

1. **Architecture Track:** Start with **Option A** (Recommended MVP: `gsplat` multi-view → VLM → SAM 2.1 → alpha-weighted 3DGS lifting), **Option B** (training-free feature field via `Occam's LGS` / `SceneSplat` or `ReLaGS`), or **Option C** (native 3D-MLLM via `LLaVA-3D` / `Video-3D LLM`)?
2. **Colab Tier:** **Free Colab T4 (16GB)** or **Colab Pro (L4 24GB / A100 40GB)**?
3. **LLM / VLM Backend:** Do you have a **Gemini API key** (0 GB local VRAM, fastest & strongest spatial reasoning) or do you want **100% local open-weights** (e.g., `Qwen2.5-VL-7B 4-bit` or `Molmo-7B 4-bit`)?
4. **Test Scene:** Start with the instant public indoor **`room.ply` (270 MB)** from Hugging Face, or do you already have your own room `.ply` scan to upload?
5. **Viewer Preference:** Inline **`rerun-sdk[notebook]`** (zero tunnels, static per run) or live interactive **`viser` via `cloudflared`** tunnel (sliders + click/query loop)?
