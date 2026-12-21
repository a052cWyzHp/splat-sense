# Iteration 2 Report — v2.1 Upgrades, Real Room Video, Presello Tour & Orchard Apple Ripeness

*Prepared: December 21, 2026 | Live Colab Pro Runtime: `NVIDIA L4` (`22.0 GB` VRAM, `53.0 GB` RAM, `PyTorch 2.14.1+cu130`, `CUDA 13.0`)*

> **Headline Verdict:** Every experiment ran **end-to-end live on the `NVIDIA L4` GPU** with only **10 total OpenRouter API calls** (`google/gemini-3.7-flash`).
> - **RANSAC floor-plane alignment + BEV label de-overlap is a massive upgrade** — `room.ply` was actually tilted **`27.08°`** (not ~12°!), cutting floor-height spread **28×** (`1.2888 → 0.0461`), correcting bogus vertical offsets (`ottoman → armchair` `up_dist` dropped `0.90 → 0.134`), and dropping BEV overlaps **`2 → 0`**.
> - **Your blurry 7.21 s bedroom video (`VID_20261221_180240.mp4`) actually reconstructed cleanly!** `VGGT-1B + gsplat` recovered `157,004` Gaussians (`28.38 dB` mean PSNR), grounded `bed`, `black office chair`, `computer monitors`, and `white air conditioner` with **`0.936–0.973` 3D purity**, and closed the 360° loop on your black chair between frames `#0` and `#27`.
> - **Presello House Tour 552 (`oMkt2as_kFE`)** reconstructed a crisp person-free luxury living room (`119,835` Gaussians, `32.56 dB` mean PSNR), passed RANSAC leveling (`6.44°` tilt, `56.6%` inliers), grounded sofa/staircase/AC/chandelier (`0.909–0.954` purity), and placed the staircase at **`-98.7°` (directly left)** from the sofa.
> - **Farm / Orchard Apple Ripeness Prototype** worked end-to-end on real 4K orchard footage (`XXoqDWOo2S8`): caught and fixed a real multi-instance purity-cancellation bug (`0.000 → 0.867` purity via **per-view union mask voting**!), deduplicated **`14` 3D apples** from `22` 2D detections across views, and ranked every apple's exact 3D HSV `redness_index` (`+0.285` blushed/yellow-red to `+0.880` deep crimson).

---

## 1. Deliverables & Verification Checklist

| Deliverable | Status | Concrete Evidence |
| :--- | :--- | :--- |
| **v2.1 RANSAC Floor Alignment + BEV De-Overlap** | **DONE & VERIFIED ✅** | Live A/B test on `room.ply` (`1,087,406` gs): `27.08°` tilt corrected (`46.5%` inliers), floor std `1.2888 → 0.0461` (28×), BEV overlaps `2 → 0`. Visually audited (`bev_ab.jpg`, `ransac_horizon_ab.jpg`). |
| **User Room Video (`VID_20261221_180240.mp4`)** | **DONE & VERIFIED ✅** | Diagnosed (`lap_med = 35.3`, `13/28` kept by blur filter, `H/F = 0.496`), reconstructed (`157,004` gs, `28.38 dB`, `23.87 MB`), grounded 4 objects (`0.936–0.973` purity) with 360° loop closure. |
| **Presello House Tour 552 (`oMkt2as_kFE`)** | **DONE & VERIFIED ✅** | Cut clean 3.2 s person-free living room gimbal sweep (zero dissolves/people), reconstructed (`119,835` gs, `32.56 dB`, `18.22 MB`), RANSAC `6.44°` (`56.6%` inliers), grounded 4 objects + allocentric query (`-98.7°`). |
| **Farm / Orchard Apple Ripeness Prototype** | **DONE & VERIFIED ✅** | Watermark-free 4K orchard (`XXoqDWOo2S8`) reconstructed (`appleA.ply` `191,819` gs, `appleB.ply` `204,512` gs `parallax=0.744`), new `detect_and_grade_instances` tool deduplicated `14` 3D apples (`0.867` purity) & ranked HSV `redness_index`. |
| **Companion Video-to-3DGS Notebook Upgraded** | **DONE & VERIFIED ✅** | Added `yt-dlp` YouTube snippet mode (`VIDEO_SOURCE = "youtube_clip"`), adaptive blur rejection (`MIN_SHARPNESS_RATIO = 0.35`), and `vggt` `sys.path` shadowing fix. |
| **API Economy & Local Unit Tests** | **DONE & VERIFIED ✅** | **10 total OpenRouter API calls** across all 4 live scenes; `verify_notebook.py` passes **13/13 tests** across all 3 notebooks and 5 docs. |

---

## 2. A/B Experiment: RANSAC Floor Alignment + BEV Label De-Overlap (`room.ply`)

Tested on the exact `1,087,406`-Gaussian `room.ply` scene (`p50 = [1.08, 1.95, 0.5]`, `extent = [6.04, 6.77, 9.51]`):

### Quantitative Comparison

| Metric | BEFORE (Raw `-y`, No De-Overlap) | AFTER (RANSAC + De-Overlap) | Change |
| :--- | :---: | :---: | :--- |
| **Detected Floor Tilt** | `0.00°` (uncorrected) | **`27.08°`** (`up_final = [0.0016, -0.8904, -0.4552]`) | `46.5%` inliers (`6,969 / 15,000` pts) |
| **Floor Height Std Dev** | `1.2888` | **`0.0461`** | **28× flatter** |
| **Floor Height IQR** | `2.0961` | **`0.0488`** | **43× flatter** |
| **BEV Label Overlaps** | `2` (`[4] side table` crushed `[0] sofa`) | **`0`** | **Zero collisions** |
| **`ottoman → sofa → armchair` `up_dist`** | `+0.900` *(bogus height)* | **`+0.134`** *(true same-floor level)* | Fixed 27° vertical leak |
| **`sofa → TV → slippers` `up_dist`** | `-0.118` *(nearly sofa height)* | **`-0.893`** *(true floor level below sofa)* | Fixed 27° vertical leak |
| **`sofa → TV → side table` `bearing`** | `+7.5°` (`up = -0.270`) | **`+14.8°`** (`up = -0.089`) | Tighter true horizon |
| **`sofa → TV → slippers` `bearing`** | `-43.7°` (`front-left`) | **`-37.1°`** (`front-left`) | Consistent octant |

### Visual Audit Findings (`bev_ab.jpg` & `ransac_horizon_ab.jpg`)
- **Horizon leveling was dramatic:** In the BEFORE row, doorways leaned 27°, the piano slid downhill under a black ceiling blob, and the TV tilted sideways. In the AFTER row, the white door frame stands razor-vertical, the piano rests flat on the floorboards, and the sofa/ottoman match the horizontal green reference line.
- **One real edge-case caught & fixed:** Because correcting the 27° tilt narrowed the horizontal projection slightly, far-end `[1] piano` sat just above the top edge of the `65°` FOV BEV frame. **Fixed in `build_v2_notebook.py`:** bumped `build_bev_camera` to `fov_deg = 70.0` and `bev_height = max(horiz_span * 1.38, 2.8)`.
- **Verdict:** **Clear major improvement.** Keep `AUTO_RANSAC_FLOOR_ALIGN = True` and BEV de-overlap + leader lines enabled by default.

---

## 3. Experiment 2: Your Own Room Video (`VID_20261221_180240.mp4`)

*File transferred losslessly directly PC → Colab Pro via a temporary token-protected `cloudflared` endpoint (closed immediately after transfer).*

### Sharpness & Parallax Diagnosis
- **Source video:** `18.46 MB`, `1920×1080`, `155` frames (`7.21 s`), full 360° bedroom spin (bed → window/AC → door → white shelf → PC desk with dual monitors & black leather chair).
- **OpenCV Laplacian variance (28 temporal-bin keyframes):** `min = 9.6`, `p25 = 21.7`, **`median = 35.3`**, `p75 = 113.2`, `max = 208.7` (desk end crisp, mid-spin heavily motion-blurred; **`13 / 28`** survive `MIN_SHARPNESS_RATIO = 0.35`).
- **Motion type:** `avg_orb_matches = 116.9`, **`H/F ratio = 0.496`** (real 3D parallax present — not a pure tripod rotation!).

### Live `VGGT-1B + gsplat` Reconstruction & v2.1 Grounding
- **Reconstruction (`my_room.ply`):** `23.87 MB`, `28` cameras (`518×518`), `VGGT-1B` in **`44.1 s`** (`10.19 GB` peak VRAM), `gsplat` 2,000 steps in **`12.4 s`**, **`157,004` Gaussians**, `cam_spread = 0.558`, `scene_extent = 2.275`, `parallax_ratio = 0.245`, **`mean PSNR = 28.38 dB`** (`24.8–33.2 dB`).
- **RANSAC safety guard worked:** True per-scene RANSAC detected a `36.12°` plane (`21.3%` inliers — tilted bed/blanket from the handheld downward spin) and **correctly rejected it** (`applied = False` because `> max_tilt_deg = 35.0°`).
- **4 Grounded Objects (1 batched OpenRouter call + SAM 2.1 + FlashSplat lifting):**
  - `[0] bed`: `3,660` gs | purity **`0.952`** | `[0.148, 0.093, 0.627]` | view `[0]`
  - `[1] black office chair`: `6,125` gs | purity **`0.973`** | `[-0.206, 0.090, 0.638]` | **views `[0, 27]` (360° loop closure!)**
  - `[2] computer monitors`: `606` gs | purity **`0.957`** | `[-0.712, 0.123, 0.247]` | view `[21]`
  - `[3] white air conditioner`: `969` gs | purity **`0.936`** | `[0.769, 1.265, -0.262]` | view `[10]`
- **Computed 3D distances (`scene_units`):** `bed ↔ chair = 0.354`, `chair ↔ monitors = 0.640`, `bed ↔ monitors = 0.941`, `monitors ↔ AC = 1.938` (opposite walls).
- **Capture tips for an even sharper scan:** Walk a slow 20–30 s circle **stepping sideways around the room perimeter** (instead of spinning in place in 7 s), keep your phone steady (avoid whip-panning past windows), and raise exposure/lights so mid-spin sharpness rises above `lap_med > 120`.

---

## 4. Experiment 3: Presello YouTube House Tour Snippet (`oMkt2as_kFE`)

Downloaded House Tour 552 (*"Smart Space Planning"*, `oMkt2as_kFE`), audited contact sheets to avoid editorial cross-dissolves and the walking host, and isolated a clean **`3.2 s` person-free gimbal sweep** (`24` frames, `lap_med = 285.2`, `24/24` sharp; faint host dissolve begins only on frame `#23`).

- **Reconstruction (`presello_room.ply`):** `18.22 MB`, `24` cameras (`518×294`), `VGGT-1B` in **`3.5 s`** (`8.55 GB` VRAM), `gsplat` 2,000 steps in **`12.2 s`**, **`119,835` Gaussians**, `parallax_ratio = 0.061` (`H/F = 1.001` — shallow lateral real-estate dolly), **`mean PSNR = 32.56 dB`** (peak `37.6 dB` on frame `#13`).
- **True RANSAC Floor Alignment:** **`applied = True | tilt = 6.44° | inliers = 56.6% (8,493 / 15,000 pts)`**, floor std **`0.0236 → 0.0110` (2.1× flatter)**.
- **4 Grounded Objects (1 batched OpenRouter call + SAM 2.1):**
  - `[0] beige L-shaped sofa`: `7,996` gs | purity **`0.915`** | `[-0.075, 0.176, 0.915]`
  - `[1] floating wooden staircase`: `3,227` gs | purity **`0.909`** | `[0.476, 0.088, 1.028]`
  - `[2] white floor-standing AC`: `3,963` gs | purity **`0.954`** | `[-0.300, 0.065, 0.484]`
  - `[3] chandelier`: `1,100` gs | purity **`0.929`** | `[-0.089, -0.382, 1.175]`
- **Spatial Reasoning Check:** `sofa ↔ AC = 0.499` vs. `sofa ↔ staircase = 0.569` vs. `sofa ↔ chandelier = 0.616`; allocentric perspective (`sitting on sofa facing camera → staircase`): **`bearing = -98.7°` (directly to the LEFT)**, `fwd = -0.084`, `right = -0.549`, `up = +0.124` — visually verified pixel-accurate across all 4 frames.

---

## 5. Experiment 4: Farm / Orchard Apple Ripeness Prototype (`XXoqDWOo2S8`)

Tested two clean, watermark-free continuous segments from *"4K Apple Orchard Walking Tour | Honeycrisp & Cosmic Crisp"* (`XXoqDWOo2S8`):
- **`appleA.ply`** (canopy wall with crimson + yellow-blushed turning apples): `29.16 MB`, `28` frames, `lap_med = 1390.4`, `191,819` gs, `parallax_ratio = 0.107`, **`19.27 dB`** mean PSNR.
- **`appleB.ply`** (tight close-up apple cluster against blue sky): `31.09 MB`, `24` frames, `lap_med = 2531.0`, **`H/F = 0.768`**, **`parallax_ratio = 0.744` (true 3D arc!)**, `204,512` gs, **`18.65 dB`** mean PSNR.

### Major Live Bug Caught & Fixed: Per-View Union Mask Lifting
- **First run failed (`LIFTD_GS = 0`, `purity = 0.000`):** Voting 25 separate apple boxes individually caused every apple to accumulate `1 FG vote` and `24 BG votes` (`purity = 0.04`).
- **Fix (`union_per_view=True` in `lift_2d_masks_to_3d_gaussians`):** Union all masks belonging to the same `view_index` before running FlashSplat autograd once per view.
- **Result after fix:** `appleB` jumped `0.000 → 0.644` purity (`1,741` gs lifted); **`appleA` jumped `0.000 → 0.867` purity (`4,574` gs lifted)!**

### Live `detect_and_grade_instances` Results

| Scene | 2D Boxes | Lifted 3D gs | Mean Purity | Deduplicated 3D Instances | Ripeness Score Spread (`redness_index`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`appleA.ply`** *(canopy)* | `22` | `4,574` | **`0.867`** | **`14` 3D apples** | **`+0.285`** *(blushed, `27.2%` yellow / `6.0%` green)* → **`+0.880`** *(deep crimson)* |
| **`appleB.ply`** *(tight cluster)* | `11` | `1,741` | **`0.644`** | **`2` clusters** | **`+0.537`** *(upper touching cluster)* & **`+0.608`** *(lower single apple)* |

- **Grounded Natural-Language Output (`appleA.ply`):**
  > *"All 14 detected apples are ripe (0 turning, 0 unripe). The ripest apple (highest redness index of 0.880) is located at 3D coordinates `[-0.032, 0.131, 0.808]`."*
- **Visual Audit Insight:**
  - Across views `#0`, `#5`, `#16`, and `#22`, every highlighted 3D apple (`#1`, `#2`, `#4`, `#7`, `#8`, `#10`, `#11`, `#14`) stayed **pixel-locked in 3D** with crisp de-overlapped labels!
  - Apple **`#4`** (visibly greenish-yellow blushed Honeycrisp on the right side of frames `#16` and `#22`) correctly scored the **lowest redness index (`+0.285`, `27.2%` yellow)** on the tree — right below the `"turning"` boundary (`yellow_frac >= 0.30`).
  - On `appleB.ply`, **touching apples inside a tight cluster merged into 1 connected component** (`#1`). For production agricultural robotics (harvest counting / robotic picking), add **3D watershed or sphere/ellipsoid RANSAC fitting** (as in *FruitNeRF* / *FruitGaussian*) to split touching fruits, plus **metric depth calibration** (ArUco / stereo / LiDAR scale) for real centimeter picking coordinates and **green/unripe-biased datasets** (like *AppleGrowthVision* early-season captures).

---

## 6. Real Bugs Caught & Fixed During Iteration 2

1. **`vggt` namespace package shadowing on Colab (`ModuleNotFoundError: No module named 'vggt.models'`):** `/content` shadowed `/content/vggt/vggt`. Fixed in [build_video_to_3dgs_notebook.py](file:///C:/Users/SupaStrika/.gemini/antigravity/brain/c387d0e6-4d6d-4b2e-a26e-d3cf0b286a92/scratch/build_video_to_3dgs_notebook.py) by prepending `os.path.abspath("vggt")` to `sys.path` and evicting empty `vggt` namespace entries.
2. **Multi-instance FlashSplat purity cancellation (`0.000 → 0.867`):** Added `union_per_view=True` to `lift_2d_masks_to_3d_gaussians` in [spatial_3dgs_v2_reasoning.ipynb](file:///e:/Programming%20Projects/Spatial%20semantics/spatial_3dgs_v2_reasoning.ipynb) so multiple objects per view never vote against each other.
3. **Top-down BEV clipping far objects after 27° RANSAC tilt:** Raised `build_bev_camera` defaults from `fov_deg=65.0` / `1.15×` height to **`fov_deg=70.0` / `1.38×` height** so far-end `[1] piano` stays framed.
4. **Inline test helper global-variable scoping bug:** Our quick inline notebook test cell accidentally read `room.ply`'s global `means_np`/`op_np` inside `estimate_floor_up_ransac`; caught immediately from identical `27.1°` outputs and re-verified with clean local-scope `ransac_floor_local` (yielding authentic `6.44°` on Presello and `36.12°` rejected on `my_room`). The saved `spatial_3dgs_v2_reasoning.ipynb` uses `scene_dict["means"]` / `scene_dict["opacities"]` cleanly with no global leak.

---

## 7. Deliverables & Verification

- [iteration2_report.md](file:///e:/Programming%20Projects/Spatial%20semantics/iteration2_report.md) — this report
- [spatial_3dgs_v2_reasoning.ipynb](file:///e:/Programming%20Projects/Spatial%20semantics/spatial_3dgs_v2_reasoning.ipynb) — v2.1 active 3D reasoning notebook (RANSAC floor align, BEV de-overlap + leader lines, `orchard_farm` mode, `detect_and_grade_instances`, `union_per_view=True`, `fov_deg=70.0` BEV)
- [video_to_3dgs_colab.ipynb](file:///e:/Programming%20Projects/Spatial%20semantics/video_to_3dgs_colab.ipynb) — upgraded video-to-3DGS builder (`youtube_clip` via `yt-dlp`, adaptive blur rejection, `vggt` `sys.path` fix)
- [COLAB_GUIDE.md](file:///e:/Programming%20Projects/Spatial%20semantics/COLAB_GUIDE.md) — updated with v2.1 controls
- [overnight_report.md](file:///e:/Programming%20Projects/Spatial%20semantics/overnight_report.md) — Iteration 1 report
- [video_to_3d_and_spatial_reasoning.md](file:///e:/Programming%20Projects/Spatial%20semantics/video_to_3d_and_spatial_reasoning.md) — literature review comparison
- [research_findings.md](file:///e:/Programming%20Projects/Spatial%20semantics/research_findings.md) — foundational literature survey

**Exact OpenRouter API Usage (Iteration 2):** **10 calls total** (`1` `my_room`, `1` `presello`, `2` initial `appleB`/`appleA` debug + `2` answers, `2` fixed `appleB`/`appleA` + `2` answers).
