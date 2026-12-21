# Google Colab Pro Guide: Spatial 3DGS Suite

No local GPU required — everything runs in your browser on Google Colab Pro (**L4 GPU** recommended, or **A100 GPU**).

---

## Which Notebook Should I Open?

| Notebook | What It Does | When to Use It |
| :--- | :--- | :--- |
| **`spatial_3dgs_v2_reasoning.ipynb`** *(Recommended!)* | Active 3D Spatial Reasoning Agent: persistent **BEV cognitive map**, **3D Object Registry**, exact **distance & left/right perspective math**, **active close-up zoom**, unobstructed camera arc, and **live photorealistic `viser` 3DGS viewer** | Ask complex spatial questions (*"If I sit on the sofa facing the TV, what's closest and is it left or right?"*) |
| **`train_native_3dgs_llm.ipynb`** *(v3.0 Native)* | Two-stage native 3DGS-LLM trainer: frozen **`BAAI/Uni3D-Small`** + **Fourier 3D pos** + **2-layer SwiGLU projector** + **`Qwen/Qwen3-4B` QLoRA (`r=32, alpha=64`)** on 70 scenes / 34,000+ Q&A pairs | Train an open-weight LLM to read 3D object clouds directly with zero 2D renders or VLM APIs |
| **`eval_native_3dgs_llm.ipynb`** *(v3.0 Eval)* | Zero-API, zero-2D-render evaluator benchmarking trained v3.0 against untrained random-projector `Qwen3-4B` on held-out `presello_room.ply` & `my_room.ply` | Measure grounding, distance MAE, 8-octant perspective, color, VRAM, and latency inside Colab Pro |
| **`video_to_3dgs_colab.ipynb`** | Turns a 30–60 s **phone room video** (`.mp4`/`.mov`) into a standard **`my_room.ply`** Gaussian Splat (`vggt_gsplat` pose-free OR `colmap_gsplat` high quality) | Scan your own room (e.g. with a red cup!) and feed `my_room.ply` straight into v2 |
| **`spatial_3dgs_prototype.ipynb`** *(v1)* | Lightweight single-turn lookup (*"Where is the chair next to the table?"*) | Quick sanity check / minimal baseline |

For the research behind these choices, see [research_findings.md](file:///e:/Programming%20Projects/Spatial%20semantics/research_findings.md) and [video_to_3d_and_spatial_reasoning.md](file:///e:/Programming%20Projects/Spatial%20semantics/video_to_3d_and_spatial_reasoning.md).

---

## 1. Quick-Start in Google Colab Pro (4 Clicks)

1. Go to [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → choose `spatial_3dgs_v2_reasoning.ipynb` (or `video_to_3dgs_colab.ipynb`).
2. **Runtime → Change runtime type** → select **L4 GPU** *(recommended sweet spot)* or **A100 GPU** → **Save**.
3. Click the **🔑 Secrets** icon on the far-left sidebar → **Add new secret**:
   - **Name:** `OPENROUTER_API_KEY` *(exact spelling, all caps)*
   - **Value:** your key from [openrouter.ai/keys](https://openrouter.ai/keys)
   - Toggle **Notebook access** **ON**
   *(Prefer zero API keys? Change `VLM_BACKEND` in Step 4 to `qwen2.5-vl`.)*
4. Click **Runtime → Run all**.

---

## 2. Which VLM Backend Is Best?

| Option (`VLM_BACKEND`) | Key / Cost | Local VRAM | Spatial Reasoning | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`openrouter`** *(Default: `google/gemini-3.7-flash`)* | OpenRouter credits (`OPENROUTER_API_KEY`) | **0 GB** | **Strongest** (sees all 8 views + BEV at once) | Proven live on `room.ply`! Switch to `anthropic/claude-haiku-5.5` or any OpenRouter vision model from the same dropdown. |
| **`gemini`** (`gemini-2.5-flash`) | Google AI Studio (`GEMINI_API_KEY`) | **0 GB** | **Strongest** | Requires active Google AI Studio prepaid credits. |
| **`qwen2.5-vl`** (`Qwen2.5-VL-7B-Instruct`, 4-bit) | **Free, no key** | ~8–11 GB | Good | 100% local open-weights fallback. |

---

## 3. Running `spatial_3dgs_v2_reasoning.ipynb`

1. **Step 2:** Leave `SCENE_SOURCE = "huggingface_sample"` for instant `room.ply`, **or** pick `"upload_custom_ply"` to load your own `my_room.ply` from `video_to_3dgs_colab.ipynb`.
2. **Step 3:** Verify the **8-view contact sheet + Top-Down BEV floorplan**. Leave **`AUTO_RANSAC_FLOOR_ALIGN = True`** (new in v2.1 — automatically detected and fixed `room.ply`'s `27.08°` tilt with a `35°` wall/blanket safety guard!), and switch **`SCENE_PROFILE = "orchard_farm"`** for outdoor trees/crops (auto-uses `"inward"` cameras and disables ceiling clipping). If upside-down, change `UP_AXIS` (`-y`, `+y`, `+z`, `-z`) and re-run just Step 3 (`<1 s`).
3. **Step 7:** Leave `OBJECTS_TO_INDEX = "auto"` (or type a comma-separated list like `"sofa, footstool, pair of slippers, TV, side table"`) to build your **Persistent 3D Cognitive Map & De-Overlapped Annotated BEV** (with leader lines).
4. **Step 8:** Ask real spatial reasoning questions — including the new v2.1 **`detect_and_grade_instances`** tool for farms/orchards (*"Where are all the apples in this tree, and which ones are ripe vs. unripe?"*):
   - `"If I sit on the sofa facing the TV, which object is closest to my feet and is it to my left or right?"`
   - `"How far is the pair of slippers from the sofa?"`
   - `"Zoom in on the side table — what small objects are resting on it?"`
5. **Step 9 (`viser` Photorealistic 3DGS Viewer):** Prints a live **`https://*.trycloudflare.com`** link — open it in a new browser tab and **fly inside the room shell** to orbit the real Gaussian Splats with crisp 3D boxes and labels (no dot soup!).
6. **Step 10:** Downloads `highlighted_room_v2.ply` — drag and drop onto [superspl.at/editor](https://superspl.at/editor) for permanent sharing.

---

## 4. Scanning Your Own Room (`video_to_3dgs_colab.ipynb`)

1. Record a **30–60 s slow walkthrough** of your room (avoid fast whip-pans, mirrors, and dark corners; do one slow close loop around small tabletop targets like a red cup).
2. Upload `.mp4`/`.mov` in **Step 2**, mount Google Drive, **or** set **`VIDEO_SOURCE = "youtube_clip"`** (with `CLIP_START_SEC` + `CLIP_DURATION_SEC`) to slice a clean snippet via `yt-dlp`.
3. Tune **`MIN_SHARPNESS_RATIO`** (default `0.35`) in **Step 3** to automatically reject severely motion-blurred frames from handheld pans.
4. Keep `TRACK = "vggt_gsplat"` (**pose-free**, works great even on blank bedroom walls, ~2–5 min) — or try `colmap_gsplat` for maximum sharpness on richly textured rooms (~8–18 min).
5. Step 5 previews the reconstructed views and downloads **`my_room.ply`**, ready to upload into **v2 Step 2**.

---

## 5. Training & Evaluating Native 3DGS-LLM (`v3.0`)

1. Upload `native_3dgs_llm.py` and `build_3dgs_dataset.py` to `/content/` alongside your `.ply` scenes (`room.ply`, `presello_room.ply`, `my_room.ply`, `appleA.ply`).
2. Open **`train_native_3dgs_llm.ipynb`** on an **L4 GPU** (24 GB) or **A100 GPU**:
   - **Step 1:** Install `timm`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `plyfile`, `scipy`.
   - **Step 2:** Run `build_3dgs_dataset.py` to download/parse ScanNet scenes, encode objects via frozen `BAAI/Uni3D-Small`, and build the strictly zero-leakage Q&A splits (`stage1_train.jsonl`, `stage2_train.jsonl`, `val_scannet.jsonl`, `test_heldout_3dgs.jsonl`).
   - **Step 3 (Stage 1):** Freeze `Uni3D-Small` + `Qwen3-4B`; train only the 2-layer SwiGLU projector (`12.6M` params, ~5.7 GB VRAM).
   - **Step 4 (Stage 2):** Keep `Uni3D-Small` frozen; jointly train projector + `Qwen3-4B` QLoRA (`r=32, alpha=64`, ~6.5 GB VRAM).
   - **Step 5:** Optionally copy `/content/checkpoints_v3` to Google Drive for persistence across Colab sessions.
3. Open **`eval_native_3dgs_llm.ipynb`** to reload `/content/checkpoints_v3/stage2_final` and run **zero-API, zero-2D-render** inference against an untrained random-projector baseline on held-out `presello_room.ply` and `my_room.ply`.

---

## 6. Troubleshooting

| Issue | What to Do |
| :--- | :--- |
| **"No GPU detected!"** | **Runtime → Change runtime type → L4 GPU** (or A100/T4) → **Save**. |
| **Step 3 hangs / compiles slowly on `gsplat`** | On 2026 Colab Pro (`Python 3.13 / PyTorch 2.14+cu130 / NVIDIA L4`), `gsplat 1.5.3` JIT-compiles CUDA kernels on first render. All 3 notebooks now set `MAX_JOBS=2` (or `4` on high-RAM runtimes) in Step 1 to prevent container RAM freezes. If a compile was interrupted, run `!rm -rf ~/.cache/torch_extensions` and re-run Step 1 → Step 3. |
| **`402 RESOURCE_EXHAUSTED` on Gemini** | That means Google AI Studio prepaid credits are \$0. Use `VLM_BACKEND = "openrouter"` (default in v2) with `OPENROUTER_API_KEY`. |
| **Model missing on OpenRouter** | The `OPENROUTER_MODEL` dropdown has `allow-input: true` — type any active OpenRouter vision model ID (e.g. `google/gemini-3.7-flash`). |
| **Room looks upside-down in Step 3** | Change `UP_AXIS` (`-y`, `+y`, `+z`, `-z`) in Step 3 and re-run only Step 3. |
| **`viser` link doesn't open / blocked** | Re-run Step 9 once, or use Step 10's downloaded `.ply` in [superspl.at/editor](https://superspl.at/editor) (fly **inside** the room shell!). |
| **`pycolmap` finds no reconstruction** | Switch `TRACK` to `"vggt_gsplat"` in `video_to_3dgs_colab.ipynb` Step 1 — VGGT handles smooth/textureless walls far better than COLMAP. |
| **Out of memory with `qwen2.5-vl`** | Switch runtime to **L4 (24 GB)** or **A100 (40 GB)**, or use `VLM_BACKEND = "openrouter"` (0 GB VRAM). |
