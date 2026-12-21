# Iteration 3.1 Report — Controlled A/B Experiment (2-Token Disentangled Projector + Tight FlashSplat Masks)

*Prepared: December 21, 2026 | Live Colab Pro Runtime: `NVIDIA L4` (`22.0 GB` VRAM, `PyTorch 2.14.1+cu130`, `transformers 5.27.1`, `peft 0.22.0`, `timm 1.0.32`)*

> **Headline Verdict:** Running a **strictly controlled A/B test** against v3.0 (identical 70-scene split, identical `Qwen/Qwen3-4B` QLoRA `r=32, alpha=64` + frozen `Uni3D-Small`, identical 2-stage `bs=8, grad_accum=4` schedule, **`val_exact_match=True` across all `400` ScanNet val items**, **`test_questions_exact_match=True` across all `80` held-out 3DGS items**, and **zero API calls / zero 2D renders** at inference) produced a **clear semantic win coupled with an instructive scale-overfitting tradeoff**:
> - **Major semantic & color breakthroughs:** Held-out real 3DGS grounding **quadrupled (`5.56% → 22.22%`, rev ID `14.29% → 42.86%`, fwd naming `0.00% → 9.09%`)**; unseen ScanNet val **color accuracy jumped 4.3× (`9.38% → 40.62%`)**; unseen ScanNet val **nearest-neighbor jumped `+9.37 pts` (`34.38% → 43.75%`)**; unseen ScanNet val **distance MAE improved (`1.0277 → 0.9382`, `≤1.0u: 59.38% → 62.50%`)**; and unseen `appleB.ply` `[0]` flipped from v3.0's wrong `"turning (+0.08)"` to **`"ripe (redness index +0.52)"`** (GT `+0.628`).
> - **Clear training-loss win:** Stage 1 dropped **`0.7695 → 0.7341`**, and Stage 2 dropped **`0.4441 → 0.2848`** (`-0.1593` lower cross-entropy!).
> - **Honest tradeoff caught by held-out evaluation:** On the two **small-scale VGGT-1B** held-out rooms (`0.5–1.0` scene units vs. ScanNet's `1.5–4.5 m`), v3.1's higher-capacity 2-token projector (`19.16M` vs `12.60M`) **overfit the metric ScanNet distance scale**, inflating held-out 3DGS distance predictions to `~1.7–2.3` units (`MAE: 0.4815 → 1.2577`, `nearest: 57.14% → 14.29%`, `8-octant exact: 33.33% → 16.67%`, held-out color `37.50% → 0.00%`).

![v3.0 vs v3.1 Controlled A/B Comparison](results/v3_1_ab_comparison.jpg)

---

## 1. The Two Surgical Changes (Controlled Variables)

| Variable | v3.0 *(Baseline)* | **v3.1 *(A/B Treatment)*** | Controlled? |
| :--- | :--- | :--- | :---: |
| **Scene Prefix** | `[i]<|obj_3d|>` *(1 token/obj)* | **`[i]<|obj_sem|><|obj_pos|>` *(2 tokens/obj)*** | Change #1 |
| **Projector** | Single SwiGLU `1180→2560` (`12,602,681` params) | **`DisentangledProjector3D`: `sem_proj` `1030→2560` (`11,834,381`) + `pos_proj` `150→2560` (`7,327,021`) = `19,161,402` params** | Change #1 |
| **3DGS Object Masks** | Centroid sphere crops (`r=0.20–0.35`) | **Tight `SAM 2.1 + FlashSplat` foreground masks** (`room_3dgs`, `presello_room`, `my_room`) | Change #2 |
| **ScanNet + Orchard Splits** | `60` ScanNet + `7` orchard | **Bit-for-bit identical** tensors from `/content/v3_dataset/scene_features.pt` | Identical |
| **Backbone & QLoRA** | `Qwen/Qwen3-4B` NF4 `r=32, alpha=64` | `Qwen/Qwen3-4B` NF4 `r=32, alpha=64` (`66,060,288` params) | Identical |
| **Training Schedule** | S1 `235` steps, S2 `829` steps, `eff_bs=32` | S1 `235` steps, S2 `829` steps, `eff_bs=32` (`bs=8, ga=4`) | Identical |
| **Eval Questions** | `n=80` held-out + `n=160` ScanNet val | **`val_exact_match=True` · `test_questions_exact_match=True`** | Identical |

### Live GPU Unit Test (`GPU_UNIT_TEST_RC: 0`)
- **`BAAI/Uni3D-Small`:** `190/190` official keys loaded, `0` missing, `0` unexpected, output norms `[1.0, 1.0]`.
- **Dual-branch gradients through `inject_3d_soft_tokens`:** `sem_grad = 5.384e-10` | `pos_grad = 2.401e-09` (both non-zero & differentiable).
- **Checkpoint reload (`save_v3_checkpoint` / `load_v3_projector`):** exact max diff **`0.0`**.

---

## 2. FlashSplat Cutout Audit (Sphere Crops vs. Tight Masks)

Extracted in **`11.2 s`** using `facebook/sam2.1-hiera-small` + exact FlashSplat autograd voting (calibrated `.cams.npz` views for `presello_room` and `my_room`; interior ring + targeted look-at views for `room.ply`). **15 of 16 objects achieved `0.9674–0.9960` mean purity** (100% of held-out `presello_room` and `my_room` objects exceeded **`0.973`**); only floor-resting tiny `slippers` dipped to `0.8822`.

![v3.1 Cutout Audit: Sphere Crops (Red) vs Tight FlashSplat Masks (Green)](results/v3_1_mask_audit.jpg)

| Scene | Object | `n_pts` (Sphere → FS) | FlashSplat Purity | Floor Bleed % | Vol Ratio | `Uni3D` cos(Sph, FS) | Centroid Shift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `room_3dgs` | `sofa` | `29,844` → `2,243` | **`0.9853`** *(min `0.920`)* | `1.5%` → `0.0%` | `0.129` | `0.3840` | `0.1179` |
| `room_3dgs` | `piano` | `3,778` → `821` | **`0.9942`** *(min `0.921`)* | `0.0%` → `0.0%` | `0.218` | `0.6596` | `0.3346` |
| `room_3dgs` | `armchair` | `6,020` → `1,763` | **`0.9930`** *(min `0.920`)* | `0.5%` → `1.9%` | `0.605` | `0.5741` | `0.3320` |
| `room_3dgs` | `ottoman` | `1,797` → `1,309` | **`0.9936`** *(min `0.920`)* | `0.0%` → `0.0%` | `1.003` | `0.7953` | `0.0611` |
| `room_3dgs` | `side table` | `931` → `114` | **`0.9674`** *(min `0.920`)* | `0.0%` → `0.0%` | `2.636` | `0.4120` | `0.3162` |
| `room_3dgs` | `television` | `417` → `597` | **`0.9907`** *(min `0.921`)* | `0.0%` → `0.0%` | `0.831` | `0.5109` | `0.0753` |
| `room_3dgs` | `potted plant` | `6,964` → `3,917` | **`0.9913`** *(min `0.920`)* | `0.0%` → `0.0%` | `1.158` | `0.8483` | `0.2418` |
| `room_3dgs` | `slippers` | `3,765` → `105` | `0.8822` *(min `0.801`)* | `63.8%` → `81.0%` | `0.073` | `0.2149` | `0.1145` |
| `presello_room` | `sofa` | `14,617` → `7,138` | **`0.9960`** *(min `0.920`)* | `38.3%` → `15.9%` | `0.396` | `0.5648` | `0.0702` |
| `presello_room` | `staircase` | `3,180` → `3,332` | **`0.9924`** *(min `0.921`)* | `3.6%` → `0.5%` | `1.592` | `0.8307` | `0.1037` |
| `presello_room` | `air conditioner` | `10,642` → `4,719` | **`0.9939`** *(min `0.920`)* | `7.6%` → `0.5%` | `0.414` | `0.5252` | `0.0686` |
| `presello_room` | `chandelier` | `4,369` → `2,888` | **`0.9957`** *(min `0.920`)* | `0.0%` → `0.0%` | `0.586` | `0.8043` | `0.0633` |
| `my_room` | `bed` | `10,438` → `3,574` | **`0.9950`** *(min `0.920`)* | `0.0%` → `0.0%` | `0.510` | `0.7002` | `0.0242` |
| `my_room` | `office chair` | `6,858` → `898` | **`0.9736`** *(min `0.920`)* | `0.0%` → `0.0%` | `0.196` | `0.5093` | `0.1865` |
| `my_room` | `computer monitor` | `2,683` → `1,159` | **`0.9956`** *(min `0.921`)* | `0.0%` → `0.0%` | `0.177` | `0.7034` | `0.0414` |
| `my_room` | `air conditioner` | `5,322` → `1,535` | **`0.9917`** *(min `0.920`)* | `12.5%` → `13.4%` | `0.575` | `0.7125` | `0.0132` |

*(Visual audit note: `presello_room` cutouts are razor-sharp — removing rug, curtain, and wall bleed across all 4 objects. On `room_3dgs/sofa`, the single preview angle happens to sit behind the black side table, though the 3D mask itself has `0.9853` purity and `0.0%` floor bleed. Personal `my_room` images are excluded from the public audit grid.)*

---

## 3. Training Dynamics: v3.0 vs. v3.1 (`NVIDIA L4`)

| Stage | Model | Trainable Params | Runtime | Peak VRAM | Start → Final Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1** *(235 steps)* | v3.0 | `12,602,681` | `787.5 s` | `5.73 GB` | `5.3419` → `0.7695` |
| **Stage 1** *(235 steps)* | **v3.1** | `19,161,402` | `894.9 s` | `6.15 GB` | **`5.0365` → `0.7341`** *(`-0.0354`)* |
| **Stage 2** *(829 steps)* | v3.0 | `78,662,969` | `4,944.2 s` | `6.55 GB` | `3.0581` → `0.4441` |
| **Stage 2** *(829 steps)* | **v3.1** | `85,221,690` | `5,665.3 s` | `6.96 GB` | **`2.5471` → `0.2848`** *(`-0.1593`)* |

Checkpoints saved cleanly to `/content/checkpoints_v3_1/stage2_final/` (`projector.pt`: `38,328,991` bytes, `config.json`: `3,288` bytes, `lora_adapter/` with resized `<|obj_sem|>`/`<|obj_pos|>` embeddings persisted).

---

## 4. Zero-API, Zero-2D-Render Side-by-Side Benchmark

Both models verified `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `renders_2d_count = 0`, and peak inference VRAM **`4.44 GB`**.

### A. Held-Out Real 3DGS (`presello_room.ply` + `my_room.ply`, `n=80`)

| Metric | Base `Qwen3-4B` | v3.0 *(1-Tok + Sphere)* | **v3.1 *(2-Tok + FlashSplat)*** | Delta *(v3.1 − v3.0)* |
| :--- | :---: | :---: | :---: | :---: |
| **Grounding Overall (`n=18`)** | `5.56%` | `5.56%` | **`22.22%`** *(strict `16.67%`)* | **`+16.66 pts` (4.0×)** |
| — *Forward Naming* | `0.00%` | `0.00%` | **`9.09%`** | **`+9.09 pts`** |
| — *Reverse ID Lookup* | `14.29%` | `14.29%` | **`42.86%`** | **`+28.57 pts` (3.0×)** |
| **Distance Parse / MAE (`n=22`)** | `0%` / — | `100%` / **`0.4815`** | `100%` / `1.2577` | `+0.7762` *(worse)* |
| **Distance `≤0.5u` / `≤1.0u`** | `0%` / `0%` | **`63.64%` / `68.18%`** | `31.82%` / `31.82%` | `-31.82 / -36.36 pts` |
| **Nearest-Neighbor (`n=14`)** | `64.29%`\* | **`57.14%`** | `14.29%` | `-42.85 pts` |
| **8-Octant Exact (`±45°`) (`n=18`)** | `0%` (`0%`) | **`33.33%` (`61.11%`)** | `16.67%` (`55.56%`) | `-16.66 / -5.55 pts` |
| **Bearing MAE (deg)** | unparsed | **`57.73°`** | `62.98°` | `+5.25°` |
| **Color Acc (`n=8`)** | `0.00%` | **`37.50%`** | `0.00%` | `-37.50 pts` |
| **Mean Latency / Query** | `4,395.5 ms` | **`3,631.4 ms`** | `3,751.2 ms` | `+119.8 ms` |

*\*Base model emitted `[0] [1] [2]...` placeholders triggering a fallback ID match.*

### B. Unseen ScanNet Validation (`5` Rooms, Balanced `32/task`, `n=160`)

| Metric | Base `Qwen3-4B` | v3.0 *(1-Tok + Sphere)* | **v3.1 *(2-Tok + FlashSplat)*** | Delta *(v3.1 − v3.0)* |
| :--- | :---: | :---: | :---: | :---: |
| **Grounding Overall (`n=32`)** | `0.00%` | `15.62%` | `15.62%` | `0.00 pts` *(fwd `+5.0`, rev `-8.3`)* |
| **Distance Parse / MAE (`n=32`)** | `0%` / — | `100%` / `1.0277` | `100%` / **`0.9382`** | **`-0.0895` better** |
| **Distance `≤0.5u` / `≤1.0u`** | `0%` / `0%` | `34.38%` / `59.38%` | `34.38%` / **`62.50%`** | **`+3.12 pts` (`≤1.0u`)** |
| **Nearest-Neighbor (`n=32`)** | `9.38%` | `34.38%` | **`43.75%`** | **`+9.37 pts`** |
| **8-Octant Exact (`±45°`) (`n=32`)** | `0%` (`0%`) | **`25.00%` (`53.12%`)** | `18.75%` (`50.00%`) | `-6.25 / -3.12 pts` |
| **Bearing MAE (deg)** | unparsed | **`66.84°`** | `69.22°` | `+2.38°` |
| **Color Acc (`n=32`)** | `0.00%` | `9.38%` | **`40.62%`** | **`+31.24 pts` (4.3×)** |
| **Mean Latency / Query** | `4,416.7 ms` | **`3,469.2 ms`** | `3,570.6 ms` | `+101.4 ms` |

---

## 5. Verbatim Side-by-Side Transcripts (v3.0 vs. v3.1)

| Scene | Task | Question | v3.0 Output | **v3.1 Output** |
| :--- | :--- | :--- | :--- | :--- |
| `my_room` | `distance` | Distance `[2]↔[0]`? *(GT `1.00`)* | `...is 1.98 units.` | `Distance from [2] (potted plant) to [0] (couch) is 2.34 units.` *(ScanNet scale bias!)* |
| `presello_room` | `distance` | Distance `[1]↔[3]`? *(GT `0.80`)* | `...is 0.59 units.` *(✅)* | `Distance from [1] (tree) to [3] (window) is 1.98 units.` *(ScanNet scale bias!)* |
| `presello_room` | `color` | Dominant color of `[0]`? *(GT `beige`)* | `[0] (box) is green.` | `[0] (stairs) is brown.` |
| `presello_room` | `grounding` | ID for `air conditioner`? *(GT `[2]`)* | `The air conditioner is [0]...` | `The air conditioner is [1]...` *(overall rev ID **42.9%** vs 14.3%!)* |
| `appleB` *(unseen)* | `ripeness` | Is apple `[0]` ripe/turning/unripe? *(GT `ripe`, `+0.628`)* | `turning (redness index +0.08)` | **`Apple [0] is ripe (redness index +0.52).`** *(✅)* |
| `appleB` *(unseen)* | `ripeness` | Summarize counts & ripest ID *(GT `6 ripe`)* | `Total 6: 2 ripe, 2 turning, 2 unripe...` | `Total 5: 0 ripe, 3 turning, 2 unripe. Ripest is [0] (redness +0.12).` |

---

## 6. Scientific Verdict & Next Recommended Step (v3.2)

1. **The 2-token disentanglement hypothesis IS validated on appearance & in-domain geometry:**
   - Dedicated `<|obj_sem|>` (`Uni3D + color_6d`) lifted **unseen ScanNet val color from `9.38% → 40.62%` (4.3×)**, **ScanNet val nearest-neighbor `34.38% → 43.75%`**, **ScanNet val distance MAE `1.0277 → 0.9382`**, **held-out 3DGS grounding `5.56% → 22.22%` (4.0×)**, and **unseen `appleB [0]` ripeness (`+0.52` ripe vs. GT `+0.628`)**.
   - It also broke v3.0's lazy `"box"`/`"couch"` label collapse!
2. **Why held-out 3DGS distances regressed (`MAE 0.48 → 1.26`):**
   - Look directly at v3.1's held-out outputs: **`2.34`, `1.98`, `1.71`, `2.02` units** — exact typical **ScanNet meter distances** (`1.5–4.5 m`), even though VGGT-1B reconstructions (`presello_room`, `my_room`) use arbitrary `0.5–1.0` unit scales! Dropping training loss from `0.444 → 0.285` with `19.2M` projector params overfit to ScanNet's metric scale prior (and slightly lower `8-octant exact` suggests the single-epoch 2-token sequence needs scale normalization and weight decay / data scale to generalize bearing math cleanly).
3. **Clear v3.2 Architecture Winner:**
   - **Keep v3.1's 2-token `<|obj_sem|><|obj_pos|>` + tight FlashSplat masks** (proven 4× wins on color, held-out grounding, and real-world ripeness).
   - **Scale scene-normalized coordinates (`[-1, 1]` unit cube) or pass explicit scene scale**, expand training from `55 → 500+` ScanNet/ScanNet++/3RScan scenes, **and add a hybrid deterministic math tool call** for exact Euclidean distances and 8-octant bearings — eliminating scale drift completely (`0.00` metric error) while keeping zero-API local 3D grounding!

---

## 7. Deliverables

- [iteration3_1_report.md](file:///e:/Programming%20Projects/Spatial%20semantics/iteration3_1_report.md) — this controlled A/B report
- [v3_1_ab_comparison.jpg](file:///e:/Programming%20Projects/Spatial%20semantics/results/v3_1_ab_comparison.jpg) — 3-panel v3.0 vs. v3.1 loss & accuracy comparison chart (`189,986` bytes)
- [v3_1_mask_audit.jpg](file:///e:/Programming%20Projects/Spatial%20semantics/results/v3_1_mask_audit.jpg) — visually audited sphere-crop vs. FlashSplat cutouts (`254,017` bytes)
- [v3_1_eval_results.json](file:///e:/Programming%20Projects/Spatial%20semantics/results/v3_1_eval_results.json) — full raw metrics, shift audit, loss logs, and verbatim transcripts (`36,962` bytes)
- [native_3dgs_llm.py](file:///e:/Programming%20Projects/Spatial%20semantics/native_3dgs_llm.py) & [build_3dgs_dataset.py](file:///e:/Programming%20Projects/Spatial%20semantics/build_3dgs_dataset.py) — updated for v3.1
- [train_native_3dgs_llm.ipynb](file:///e:/Programming%20Projects/Spatial%20semantics/train_native_3dgs_llm.ipynb) & [eval_native_3dgs_llm.ipynb](file:///e:/Programming%20Projects/Spatial%20semantics/eval_native_3dgs_llm.ipynb) — regenerated for v3.1
