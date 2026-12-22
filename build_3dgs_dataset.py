"""
build_3dgs_dataset.py — Large-Scale Native 3DGS Spatial Reasoning Dataset Builder.

Builds 60+ canonical +Z-up 3D scenes with frozen Uni3D-Small features, 3D color/HSV
ripeness stats, and 25,000+ verified spatial reasoning Q&A pairs:
  - 55 train ScanNet scenes + 5 strictly held-out val ScanNet scenes (ungated HF)
  - Real 3DGS training scenes on Colab: room.ply, appleA.ply, appleB.ply
  - 6 explicitly logged color-augmented orchard ripeness training scenes
    (derived from real appleA/appleB 3D clouds to balance ripe/turning/unripe!)
  - Strictly held-out real 3DGS test scenes: presello_room.ply & my_room.ply
    (zero leakage asserted via assert_zero_leakage!)

Outputs (in --out_dir, default /content/v3_dataset):
  - scene_features.pt       (per-scene uni3d [M,1024], color_6d [M,6], geom_6d [M,6], labels, colors)
  - stage1_train.jsonl      (~7,000+ projector alignment pairs)
  - stage2_train.jsonl      (26,000+ multi-task spatial reasoning pairs)
  - val_scannet.jsonl       (~400 pairs on 5 unseen ScanNet rooms)
  - test_heldout_3dgs.jsonl (~50 pairs on unseen presello_room.ply & my_room.ply)
  - dataset_stats.json      (exact counts & leakage verification)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from plyfile import PlyData

from native_3dgs_llm import (
    DEFAULT_HELD_OUT_SCENES,
    assert_zero_leakage,
    canonicalize_scene_to_z_up,
    compute_color_stats_6d,
    compute_octant_relation_zup,
    dominant_color_name_from_rgb,
    grade_ripeness_from_stats,
    load_uni3d_small,
    normalize_scene_geom_6d_unit_cube,
    preprocess_object_points,
    rotate_geom_6d_z_yaw,
)

EXCLUDED_LABELS = {
    "wall", "floor", "ceiling", "roof", "ground", "ceiling light",
    "windowframe", "doorframe", "column", "pillar", "beam", "object",
}

SCANNET_REPO = "zahidpichen/scannet-dataset"


def list_scannet_scenes(n_total: int = 60, seed: int = 42) -> list[str]:
    """Query ungated HF repo API for valid sceneXXXX_00 directories containing ply+segs+agg."""
    url = f"https://huggingface.co/api/datasets/{SCANNET_REPO}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
    by_scene: dict[str, set[str]] = {}
    for s in data.get("siblings", []):
        rf = s.get("rfilename", "")
        if "/" not in rf or not rf.startswith("scene"):
            continue
        sc, fn = rf.split("/", 1)
        by_scene.setdefault(sc, set()).add(fn)
    valid = []
    for sc, fns in sorted(by_scene.items()):
        if not sc.endswith("_00"):
            continue
        if (
            f"{sc}_vh_clean_2.ply" in fns
            and f"{sc}_vh_clean_2.0.010000.segs.json" in fns
            and f"{sc}.aggregation.json" in fns
        ):
            valid.append(sc)
    rng = random.Random(seed)
    rng.shuffle(valid)
    return valid[:n_total]


def _download_scannet_scene(scene_id: str, cache_dir: Path) -> dict[str, Path] | None:
    sdir = cache_dir / scene_id
    sdir.mkdir(parents=True, exist_ok=True)
    needed = {
        "ply": f"{scene_id}_vh_clean_2.ply",
        "segs": f"{scene_id}_vh_clean_2.0.010000.segs.json",
        "agg": f"{scene_id}.aggregation.json",
    }
    paths: dict[str, Path] = {}
    for key, fn in needed.items():
        dst = sdir / fn
        if not dst.exists() or dst.stat().st_size < 100:
            url = f"https://huggingface.co/datasets/{SCANNET_REPO}/resolve/main/{scene_id}/{fn}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            except Exception as exc:
                print(f"  [WARN] Failed downloading {scene_id}/{fn}: {exc}")
                return None
        paths[key] = dst
    return paths


def parse_scannet_scene(
    scene_id: str,
    paths: dict[str, Path],
    max_objects: int = 22,
    min_verts: int = 80,
) -> dict[str, Any] | None:
    try:
        ply = PlyData.read(str(paths["ply"]))
        v = ply["vertex"].data
        xyz_all = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        if {"red", "green", "blue"}.issubset(v.dtype.names):
            rgb_all = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32) / 255.0
        else:
            rgb_all = np.full_like(xyz_all, 0.5)

        segs_raw = json.loads(paths["segs"].read_text(encoding="utf-8"))
        seg_indices = np.asarray(segs_raw["segIndices"], dtype=np.int32)
        agg = json.loads(paths["agg"].read_text(encoding="utf-8"))
        if len(seg_indices) != len(xyz_all):
            return None

        # ScanNet is already ~+Z up, canonicalize XY center and floor z=0
        xyz_can, _, _ = canonicalize_scene_to_z_up(xyz_all, np.array([0.0, 0.0, 1.0], dtype=np.float32))

        seg_to_verts: dict[int, np.ndarray] = {}
        order = np.argsort(seg_indices, kind="stable")
        s_sorted = seg_indices[order]
        splits = np.nonzero(np.diff(s_sorted))[0] + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [len(s_sorted)]])
        for st, en in zip(starts, ends):
            seg_to_verts[int(s_sorted[st])] = order[st:en]

        objs = []
        for grp in agg.get("segGroups", []):
            lbl = str(grp.get("label", "")).strip().lower()
            if not lbl or lbl in EXCLUDED_LABELS or "wall" in lbl or "floor" in lbl:
                continue
            v_chunks = [seg_to_verts[int(sid)] for sid in grp.get("segments", []) if int(sid) in seg_to_verts]
            if not v_chunks:
                continue
            vidx = np.concatenate(v_chunks)
            if len(vidx) < min_verts:
                continue
            pts = xyz_can[vidx]
            cols = rgb_all[vidx]
            bmin = np.percentile(pts, 2, axis=0)
            bmax = np.percentile(pts, 98, axis=0)
            ext = np.maximum(bmax - bmin, 0.02)
            cent = 0.5 * (bmin + bmax)
            cstats = compute_color_stats_6d(cols)
            objs.append({
                "label": lbl,
                "pts": pts,
                "rgb": cols,
                "geom_6d": np.concatenate([cent, ext]).astype(np.float32),
                "color_6d": cstats,
                "color_name": dominant_color_name_from_rgb(float(cstats[0]), float(cstats[1]), float(cstats[2])),
                "domain": "indoor",
                "num_pts": int(len(vidx)),
                "raw_indices": vidx,
            })

        if len(objs) < 3:
            return None
        objs.sort(key=lambda o: o["num_pts"], reverse=True)
        objs = objs[:max_objects]
        return {"scene_id": scene_id, "domain": "indoor", "objects": objs}
    except Exception as exc:
        print(f"  [WARN] Failed parsing {scene_id}: {exc}")
        return None


def _load_3dgs_ply_np(ply_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    SH_C0 = 0.28209479177387814
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)
    rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(v["opacity"], dtype=np.float32), -20, 20)))
    return xyz, rgb, op


def build_scene_from_spheres(
    scene_id: str,
    ply_path: str,
    up_vec: list[float],
    object_specs: list[dict[str, Any]],
    domain: str = "indoor",
    radius_fallback: float = 0.35,
) -> dict[str, Any] | None:
    """Extract real Gaussian clouds around verified object centroids (fallback when masks aren't cached)."""
    if not Path(ply_path).exists():
        return None
    xyz, rgb, op = _load_3dgs_ply_np(ply_path)
    mask_op = op > 0.12
    xyz_c, R, offset = canonicalize_scene_to_z_up(xyz[mask_op], np.asarray(up_vec, dtype=np.float32))
    rgb_c = rgb[mask_op]

    objs = []
    for spec in object_specs:
        c_raw = np.asarray(spec["centroid"], dtype=np.float32)
        c_can = (R @ c_raw) - offset
        rad = float(spec.get("radius", radius_fallback))
        dists = np.linalg.norm(xyz_c - c_can[None, :], axis=-1)
        sel = dists <= rad
        if sel.sum() < 40:
            order = np.argsort(dists)[:256]
            sel = np.zeros(len(xyz_c), dtype=bool)
            sel[order] = True
        pts_o = xyz_c[sel]
        rgb_o = rgb_c[sel]
        bmin = np.percentile(pts_o, 2, axis=0)
        bmax = np.percentile(pts_o, 98, axis=0)
        ext = np.maximum(bmax - bmin, 0.02)
        cent = 0.5 * (bmin + bmax)
        cstats = compute_color_stats_6d(rgb_o)
        item = {
            "label": spec["label"],
            "pts": pts_o,
            "rgb": rgb_o,
            "geom_6d": np.concatenate([cent, ext]).astype(np.float32),
            "color_6d": cstats,
            "color_name": spec.get("color_name") or dominant_color_name_from_rgb(float(cstats[0]), float(cstats[1]), float(cstats[2])),
            "domain": domain,
            "num_pts": int(sel.sum()),
            "raw_indices": np.nonzero(mask_op)[0][sel],
        }
        if domain == "orchard":
            item["ripeness"] = spec.get("ripeness") or grade_ripeness_from_stats(float(cstats[3]), float(cstats[4]), 0.0)
        objs.append(item)
    return {"scene_id": scene_id, "domain": domain, "objects": objs}


def build_scene_from_flashsplat_masks(
    scene_id: str,
    masks_data: dict[str, Any],
    domain: str = "indoor",
) -> dict[str, Any] | None:
    """Use exact SAM 2.1 + FlashSplat foreground Gaussian masks (zero wall/floor sphere bleed!)."""
    entry = masks_data.get(scene_id)
    if not entry:
        return None
    objs = []
    for rec in entry["objects"]:
        cstats = np.asarray(rec["color_6d"], dtype=np.float32)
        objs.append({
            "label": rec["label"],
            "pts": np.asarray(rec["pts"], dtype=np.float32),
            "rgb": np.asarray(rec["rgb"], dtype=np.float32),
            "geom_6d": np.asarray(rec["geom_6d"], dtype=np.float32),
            "color_6d": cstats,
            "color_name": rec.get("color_name") or dominant_color_name_from_rgb(float(cstats[0]), float(cstats[1]), float(cstats[2])),
            "domain": domain,
            "num_pts": int(rec["num_pts"]),
            "raw_indices": np.asarray(rec["raw_indices"]),
            "mean_purity": float(rec.get("mean_purity", 1.0)),
            "mask_source": "flashsplat",
        })
    return {"scene_id": scene_id, "domain": domain, "objects": objs}


def build_real_and_orchard_3dgs_scenes(flashsplat_masks_path: str = "") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train_3dgs_scenes, heldout_3dgs_scenes) strictly separated."""
    train_3dgs: list[dict[str, Any]] = []
    heldout_3dgs: list[dict[str, Any]] = []
    fs_data: dict[str, Any] = {}
    if flashsplat_masks_path and Path(flashsplat_masks_path).exists():
        fs_data = torch.load(flashsplat_masks_path, map_location="cpu", weights_only=False)
        print(f"Loaded tight FlashSplat masks from {flashsplat_masks_path}: scenes={list(fs_data.keys())}")

    # --- Train: room.ply (verified RANSAC up from Iteration 2!) ---
    room_specs = [
        {"label": "sofa", "centroid": [-1.81, 2.25, 0.89], "radius": 0.95},
        {"label": "piano", "centroid": [-0.01, 4.99, -5.87], "radius": 0.85},
        {"label": "armchair", "centroid": [0.63, 0.71, 4.46], "radius": 0.75},
        {"label": "ottoman", "centroid": [-0.27, 1.61, 2.99], "radius": 0.55},
        {"label": "side table", "centroid": [-0.85, 2.52, 0.56], "radius": 0.45},
        {"label": "television", "centroid": [2.78, 1.97, -0.04], "radius": 0.75},
        {"label": "potted plant", "centroid": [1.89, 2.99, -1.91], "radius": 0.65},
        {"label": "slippers", "centroid": [0.953, 2.368, 2.63], "radius": 0.30},
    ]
    r_sc = build_scene_from_flashsplat_masks("room_3dgs", fs_data, "indoor") if "room_3dgs" in fs_data else build_scene_from_spheres("room_3dgs", "/content/room.ply", [0.0016, -0.8904, -0.4552], room_specs, "indoor")
    if r_sc:
        train_3dgs.append(r_sc)

    # --- Train: appleA.ply real orchard scene + 6 color-augmented ripeness-balanced orchard scenes ---
    appleA_specs = [
        {"label": "apple", "centroid": [0.02, -0.029, 0.815], "radius": 0.06},
        {"label": "apple", "centroid": [-0.07, -0.046, 0.885], "radius": 0.06},
        {"label": "apple", "centroid": [0.191, 0.149, 0.938], "radius": 0.06},
        {"label": "apple", "centroid": [0.344, 0.288, 1.06], "radius": 0.06},
        {"label": "apple", "centroid": [0.115, 0.17, 1.0], "radius": 0.06},
        {"label": "apple", "centroid": [0.152, 0.289, 0.802], "radius": 0.06},
        {"label": "apple", "centroid": [-0.101, -0.005, 0.931], "radius": 0.06},
        {"label": "apple", "centroid": [0.183, 0.006, 1.157], "radius": 0.06},
        {"label": "apple", "centroid": [0.317, 0.402, 1.022], "radius": 0.06},
        {"label": "apple", "centroid": [0.018, 0.076, 0.844], "radius": 0.06},
        {"label": "apple", "centroid": [-0.031, 0.128, 0.752], "radius": 0.05},
        {"label": "apple", "centroid": [0.095, 0.134, 0.841], "radius": 0.05},
    ]
    a_sc = build_scene_from_spheres("orchard_appleA", "/content/appleA.ply", [0.0, -1.0, 0.0], appleA_specs, "orchard", radius_fallback=0.06)
    if a_sc:
        train_3dgs.append(a_sc)
        # Create 6 color-augmented ripeness-balanced orchard scenes derived from real appleA 3D point clouds
        rng = np.random.default_rng(123)
        for aug_i in range(6):
            aug_objs = []
            for oi, ob in enumerate(a_sc["objects"]):
                pts_a = ob["pts"].copy()
                rgb_a = ob["rgb"].copy()
                mode = (oi + aug_i) % 3  # 0=ripe(red), 1=turning(yellow-red), 2=unripe(green)
                if mode == 0:
                    # Keep natural red tint or boost crimson
                    tint = np.array([0.78, 0.16, 0.18], dtype=np.float32) + rng.normal(0, 0.05, 3).astype(np.float32)
                    rgb_a = np.clip(0.25 * rgb_a + 0.75 * tint[None, :], 0.0, 1.0)
                elif mode == 1:
                    tint = np.array([0.84, 0.68, 0.18], dtype=np.float32) + rng.normal(0, 0.04, 3).astype(np.float32)
                    rgb_a = np.clip(0.20 * rgb_a + 0.80 * tint[None, :], 0.0, 1.0)
                else:
                    tint = np.array([0.24, 0.70, 0.20], dtype=np.float32) + rng.normal(0, 0.04, 3).astype(np.float32)
                    rgb_a = np.clip(0.20 * rgb_a + 0.80 * tint[None, :], 0.0, 1.0)
                g_a = rotate_geom_6d_z_yaw(ob["geom_6d"], aug_i * 55.0)
                g_a[:3] += rng.normal(0, 0.03, 3).astype(np.float32)
                cs = compute_color_stats_6d(rgb_a)
                yf = 0.75 if mode == 1 else 0.02
                rip = grade_ripeness_from_stats(float(cs[3]), float(cs[4]), yf)
                aug_objs.append({
                    "label": "apple",
                    "pts": pts_a,
                    "rgb": rgb_a,
                    "geom_6d": g_a,
                    "color_6d": cs,
                    "color_name": dominant_color_name_from_rgb(float(cs[0]), float(cs[1]), float(cs[2])),
                    "ripeness": rip,
                    "domain": "orchard",
                    "num_pts": int(len(pts_a)),
                    "raw_indices": ob["raw_indices"],
                })
            train_3dgs.append({"scene_id": f"orchard_color_aug_{aug_i}", "domain": "orchard", "augmented": True, "objects": aug_objs})

    # --- STRICTLY HELD-OUT TEST SCENES (NEVER IN TRAIN!) ---
    presello_specs = [
        {"label": "sofa", "centroid": [-0.075, 0.176, 0.915], "radius": 0.30, "color_name": "beige"},
        {"label": "staircase", "centroid": [0.476, 0.088, 1.028], "radius": 0.25, "color_name": "brown"},
        {"label": "air conditioner", "centroid": [-0.300, 0.065, 0.484], "radius": 0.22, "color_name": "white"},
        {"label": "chandelier", "centroid": [-0.089, -0.382, 1.175], "radius": 0.20, "color_name": "white"},
    ]
    p_sc = build_scene_from_flashsplat_masks("presello_room", fs_data, "indoor") if "presello_room" in fs_data else build_scene_from_spheres("presello_room", "/content/presello_room.ply", [0.0825, -0.9937, -0.0759], presello_specs, "indoor", radius_fallback=0.25)
    if p_sc:
        heldout_3dgs.append(p_sc)

    myroom_specs = [
        {"label": "bed", "centroid": [0.148, 0.093, 0.627], "radius": 0.35},
        {"label": "office chair", "centroid": [-0.206, 0.090, 0.638], "radius": 0.28},
        {"label": "computer monitor", "centroid": [-0.712, 0.123, 0.247], "radius": 0.22},
        {"label": "air conditioner", "centroid": [0.769, 1.265, -0.262], "radius": 0.26},
    ]
    m_sc = build_scene_from_flashsplat_masks("my_room", fs_data, "indoor") if "my_room" in fs_data else build_scene_from_spheres("my_room", "/content/my_room.ply", [0.0, -1.0, 0.0], myroom_specs, "indoor", radius_fallback=0.28)
    if m_sc:
        heldout_3dgs.append(m_sc)

    return train_3dgs, heldout_3dgs


def encode_scenes_uni3d(scenes: list[dict[str, Any]], device: str = "cuda", batch_size: int = 64) -> dict[str, Any]:
    """Run frozen Uni3D-Small over all objects across all scenes in fast GPU batches."""
    t0 = time.time()
    uni3d, load_info = load_uni3d_small(device=device)
    print("Uni3D-Small loaded:", json.dumps(load_info))

    all_pcs = []
    index_map = []
    for si, sc in enumerate(scenes):
        for oi, ob in enumerate(sc["objects"]):
            all_pcs.append(preprocess_object_points(ob["pts"], ob["rgb"], n_points=1024, seed=oi))
            index_map.append((si, oi))

    feats_out = np.zeros((len(all_pcs), 1024), dtype=np.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for st in range(0, len(all_pcs), batch_size):
            batch = torch.from_numpy(np.stack(all_pcs[st:st + batch_size], axis=0)).to(device)
            emb = uni3d(batch).float().cpu().numpy()
            feats_out[st:st + batch_size] = emb

    del uni3d
    torch.cuda.empty_cache()

    packed: dict[str, dict[str, Any]] = {}
    for (si, oi), feat in zip(index_map, feats_out):
        sc = scenes[si]
        sid = sc["scene_id"]
        if sid not in packed:
            packed[sid] = {
                "scene_id": sid,
                "domain": sc["domain"],
                "augmented": bool(sc.get("augmented", False)),
                "uni3d": [],
                "color_6d": [],
                "geom_6d": [],
                "labels": [],
                "color_names": [],
                "ripeness": [],
            }
        ob = sc["objects"][oi]
        packed[sid]["uni3d"].append(feat)
        packed[sid]["color_6d"].append(ob["color_6d"])
        packed[sid]["geom_6d"].append(ob["geom_6d"])
        packed[sid]["labels"].append(ob["label"])
        packed[sid]["color_names"].append(ob["color_name"])
        packed[sid]["ripeness"].append(ob.get("ripeness", ""))

    for sid, rec in packed.items():
        rec["uni3d"] = torch.from_numpy(np.stack(rec["uni3d"], axis=0).astype(np.float32))
        rec["color_6d"] = torch.from_numpy(np.stack(rec["color_6d"], axis=0).astype(np.float32))
        raw_g = np.stack(rec["geom_6d"], axis=0).astype(np.float32)
        norm_g, s_center, s_scale = normalize_scene_geom_6d_unit_cube(raw_g)
        rec["raw_geom_6d"] = torch.from_numpy(raw_g)
        rec["geom_6d"] = torch.from_numpy(norm_g)
        rec["scene_center"] = torch.from_numpy(s_center)
        rec["scene_scale"] = float(s_scale)

    # Sanity check diversity of Uni3D features
    sample_f = feats_out[:min(64, len(feats_out))]
    sim = sample_f @ sample_f.T
    off_diag = sim[~np.eye(len(sim), dtype=bool)]
    print(f"Encoded {len(all_pcs)} objects across {len(packed)} scenes in {time.time()-t0:.1f}s | cos_sim mean={off_diag.mean():.3f} std={off_diag.std():.3f}")
    return packed


def _make_qa_record(scene_id: str, perm: list[int], yaw_deg: float, task: str, question: str, answer: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "perm": perm,
        "yaw_deg": float(yaw_deg),
        "task": task,
        "question": question,
        "answer": answer,
        "meta": meta,
    }


def generate_qa_for_scenes(
    packed: dict[str, dict[str, Any]],
    scene_ids: list[str],
    target_total: int,
    seed: int = 42,
    stage: int = 2,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    if not scene_ids:
        return records

    per_scene = max(1, math.ceil(target_total / len(scene_ids)))
    yaws = [0.0, 90.0, 180.0, 270.0] if stage == 2 else [0.0, 180.0]
    if target_total <= 500:
        # Clean deterministic evaluation without random yaw
        yaws = [0.0]

    for sid in scene_ids:
        sc = packed[sid]
        m = len(sc["labels"])
        if m < 2:
            continue
        is_orchard = sc["domain"] == "orchard"
        g_base = sc["geom_6d"].numpy()
        scene_scale = float(sc.get("scene_scale", 1.0))
        labels = sc["labels"]
        cnames = sc["color_names"]
        rips = sc["ripeness"]
        cstats = sc["color_6d"].numpy()

        count = 0
        tries = 0
        while count < per_scene and tries < per_scene * 6:
            tries += 1
            yaw = rng.choice(yaws)
            perm = list(range(m))
            if target_total > 500:
                rng.shuffle(perm)
            g_rot = rotate_geom_6d_z_yaw(g_base[perm], yaw)
            p_lbls = [labels[k] for k in perm]
            p_cols = [cnames[k] for k in perm]
            p_rips = [rips[k] for k in perm]
            p_ri = [float(cstats[k, 3]) for k in perm]

            if stage == 1:
                t_pick = rng.choice(["grounding", "coord", "reverse", "color"])
                idx = rng.randrange(m)
                cx, cy, cz, ex, ey, ez = [round(float(x), 2) for x in g_rot[idx]]
                if t_pick == "grounding":
                    q = f"What object is [{idx}]?"
                    a = f"Object [{idx}] is a {p_lbls[idx]}."
                    meta = {"obj_id": idx, "label": p_lbls[idx]}
                elif t_pick == "coord":
                    q = f"Give the 3D center coordinates and bounding box size of [{idx}]."
                    a = f"[{idx}] ({p_lbls[idx]}) center=({cx:.2f}, {cy:.2f}, {cz:.2f}), size=({ex:.2f}, {ey:.2f}, {ez:.2f})."
                    meta = {"obj_id": idx, "centroid": [cx, cy, cz], "size": [ex, ey, ez]}
                elif t_pick == "reverse":
                    target_lbl = p_lbls[idx]
                    q = f"Which object ID is the {target_lbl}?"
                    a = f"The {target_lbl} is [{idx}]."
                    meta = {"obj_id": idx, "label": target_lbl}
                else:
                    if is_orchard and p_rips[idx]:
                        q = f"What is the ripeness of apple [{idx}]?"
                        a = f"Apple [{idx}] is {p_rips[idx]} (redness={p_ri[idx]:+.2f})."
                        meta = {"obj_id": idx, "ripeness": p_rips[idx]}
                    else:
                        q = f"What is the dominant color of [{idx}]?"
                        a = f"[{idx}] ({p_lbls[idx]}) is {p_cols[idx]}."
                        meta = {"obj_id": idx, "color": p_cols[idx]}
                records.append(_make_qa_record(sid, perm, yaw, t_pick, q, a, meta))
                count += 1
                continue

            # Stage 2 balanced 5-task mixture
            if is_orchard:
                task = rng.choices(
                    ["ripeness", "grounding", "distance", "nearest", "perspective"],
                    weights=[0.42, 0.14, 0.18, 0.12, 0.14],
                )[0]
            else:
                task = rng.choices(
                    ["grounding", "distance", "nearest", "perspective", "color"],
                    weights=[0.20, 0.24, 0.20, 0.26, 0.10],
                )[0]

            if task == "grounding":
                idx = rng.randrange(m)
                cx, cy, cz = [round(float(x), 2) for x in g_rot[idx, :3]]
                if rng.random() < 0.5:
                    q = f"What object is [{idx}] and where is it located?"
                    a = f"[{idx}] is a {p_lbls[idx]} at ({cx:.2f}, {cy:.2f}, {cz:.2f})."
                else:
                    q = f"Which object ID corresponds to the {p_lbls[idx]}?"
                    a = f"The {p_lbls[idx]} is [{idx}] at ({cx:.2f}, {cy:.2f}, {cz:.2f})."
                records.append(_make_qa_record(sid, perm, yaw, "grounding", q, a, {"obj_id": idx, "label": p_lbls[idx], "centroid": [cx, cy, cz]}))
            elif task == "distance":
                i, j = rng.sample(range(m), 2)
                dist = float(np.linalg.norm(g_rot[j, :3] - g_rot[i, :3]))
                q = f"What is the 3D Euclidean distance between [{i}] and [{j}]?"
                a = f"Distance from [{i}] ({p_lbls[i]}) to [{j}] ({p_lbls[j]}) is {dist:.2f} units."
                records.append(_make_qa_record(sid, perm, yaw, "distance", q, a, {"i": i, "j": j, "distance": round(dist, 4), "raw_distance": round(dist * scene_scale, 4), "scene_scale": round(scene_scale, 5)}))
            elif task == "nearest":
                i = rng.randrange(m)
                dists = [(float(np.linalg.norm(g_rot[j, :3] - g_rot[i, :3])), j) for j in range(m) if j != i]
                dists.sort(key=lambda x: x[0])
                nn_d, nn_j = dists[0]
                if rng.random() < 0.5 or len(dists) < 2:
                    q = f"Which object is closest to [{i}]?"
                    a = f"The closest object to [{i}] ({p_lbls[i]}) is [{nn_j}] ({p_lbls[nn_j]}) at {nn_d:.2f} units."
                    records.append(_make_qa_record(sid, perm, yaw, "nearest", q, a, {"query_id": i, "target_id": nn_j, "distance": round(nn_d, 4), "raw_distance": round(nn_d * scene_scale, 4), "scene_scale": round(scene_scale, 5)}))
                else:
                    a_j, b_j = rng.sample([j for j in range(m) if j != i], 2)
                    da = float(np.linalg.norm(g_rot[a_j, :3] - g_rot[i, :3]))
                    db = float(np.linalg.norm(g_rot[b_j, :3] - g_rot[i, :3]))
                    closer = a_j if da <= db else b_j
                    dc = min(da, db)
                    q = f"Which is closer to [{i}]: [{a_j}] or [{b_j}]?"
                    a = f"[{closer}] ({p_lbls[closer]}) is closer to [{i}] at {dc:.2f} units (vs {max(da,db):.2f})."
                    records.append(_make_qa_record(sid, perm, yaw, "nearest", q, a, {"query_id": i, "target_id": closer, "distance": round(dc, 4), "raw_distance": round(dc * scene_scale, 4), "scene_scale": round(scene_scale, 5)}))
            elif task == "perspective" and m >= 3:
                o_i, f_i, t_i = rng.sample(range(m), 3)
                rel = compute_octant_relation_zup(g_rot[o_i, :3].tolist(), g_rot[f_i, :3].tolist(), g_rot[t_i, :3].tolist())
                q = f"If I stand at [{o_i}] facing [{f_i}], where is [{t_i}] relative to me?"
                a = f"[{t_i}] ({p_lbls[t_i]}) is {rel['octant']} ({rel['clock_direction']}, bearing {rel['bearing_deg']:+.1f} deg)."
                records.append(_make_qa_record(sid, perm, yaw, "perspective", q, a, {"obs": o_i, "face": f_i, "tgt": t_i, "octant": rel["octant"], "bearing_deg": rel["bearing_deg"]}))
            elif task == "ripeness" and is_orchard:
                if rng.random() < 0.65:
                    idx = rng.randrange(m)
                    q = f"Is apple [{idx}] ripe, turning, or unripe?"
                    a = f"Apple [{idx}] is {p_rips[idx]} (redness index {p_ri[idx]:+.2f})."
                    records.append(_make_qa_record(sid, perm, yaw, "ripeness", q, a, {"obj_id": idx, "ripeness": p_rips[idx], "redness_index": round(p_ri[idx], 3)}))
                else:
                    ripe_ids = [k for k, rv in enumerate(p_rips) if rv == "ripe"]
                    turn_ids = [k for k, rv in enumerate(p_rips) if rv == "turning"]
                    unr_ids = [k for k, rv in enumerate(p_rips) if rv == "unripe"]
                    best_k = max(range(m), key=lambda k: p_ri[k])
                    q = "Summarize the apple ripeness counts and identify the ripest apple ID."
                    a = f"Total {m}: {len(ripe_ids)} ripe, {len(turn_ids)} turning, {len(unr_ids)} unripe. Ripest is [{best_k}] (redness {p_ri[best_k]:+.2f})."
                    records.append(_make_qa_record(sid, perm, yaw, "ripeness", q, a, {"ripe": len(ripe_ids), "turning": len(turn_ids), "unripe": len(unr_ids), "ripest_id": best_k}))
            else:
                idx = rng.randrange(m)
                q = f"What is the dominant color of [{idx}]?"
                a = f"[{idx}] ({p_lbls[idx]}) is {p_cols[idx]}."
                records.append(_make_qa_record(sid, perm, yaw, "color", q, a, {"obj_id": idx, "color": p_cols[idx]}))
            count += 1

    rng.shuffle(records)
    return records[:target_total] if len(records) > target_total else records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/content/v3_2_dataset")
    parser.add_argument("--scannet_cache", type=str, default="/content/scannet_cache")
    parser.add_argument("--n_scannet_train", type=int, default=250)
    parser.add_argument("--n_scannet_val", type=int, default=5)
    parser.add_argument("--fixed_val_scenes", type=str, default="", help="Comma-separated ScanNet val scene IDs to lock for A/B parity")
    parser.add_argument("--stage1_target", type=int, default=12000)
    parser.add_argument("--stage2_target", type=int, default=32000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--flashsplat_masks", type=str, default="", help="Optional .pt file from extract_flashsplat_masks.py")
    parser.add_argument("--unit_cube_norm", action=argparse.BooleanOptionalAction, default=True, help="Normalize every scene into canonical [-1,1]^3 unit cube")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.scannet_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover & download ScanNet scenes in parallel (fetch extra candidates in case any scene skips)
    fixed_val_ids = [s.strip() for s in args.fixed_val_scenes.split(",") if s.strip()]
    total_needed = args.n_scannet_train + args.n_scannet_val
    candidates = list_scannet_scenes(n_total=total_needed + 45, seed=42)
    if fixed_val_ids:
        candidates = list(dict.fromkeys(fixed_val_ids + candidates))
    print(f"Downloading/parsing up to {len(candidates)} candidate ScanNet scenes (locking {len(fixed_val_ids)} val IDs)...")
    t0 = time.time()
    scannet_by_id: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_download_scannet_scene, sid, cache_dir): sid for sid in candidates}
        for fut in concurrent.futures.as_completed(futs):
            sid = futs[fut]
            paths = fut.result()
            if paths is None:
                continue
            parsed = parse_scannet_scene(sid, paths)
            if parsed is not None:
                scannet_by_id[sid] = parsed
                if len(scannet_by_id) >= total_needed and all(v in scannet_by_id for v in fixed_val_ids):
                    break
    print(f"Parsed {len(scannet_by_id)} valid ScanNet scenes in {time.time()-t0:.1f}s.")
    if fixed_val_ids:
        val_scannet = [scannet_by_id[v] for v in fixed_val_ids if v in scannet_by_id]
        train_scannet = [scannet_by_id[k] for k in sorted(scannet_by_id.keys()) if k not in set(fixed_val_ids)][:args.n_scannet_train]
    else:
        scannet_parsed = [scannet_by_id[k] for k in sorted(scannet_by_id.keys())]
        val_scannet = scannet_parsed[:args.n_scannet_val]
        train_scannet = scannet_parsed[args.n_scannet_val:args.n_scannet_val + args.n_scannet_train]

    # 2. Load real 3DGS scenes + orchard ripeness scenes + strictly held-out test scenes
    train_3dgs, heldout_3dgs = build_real_and_orchard_3dgs_scenes(args.flashsplat_masks)
    all_scenes = train_scannet + val_scannet + train_3dgs + heldout_3dgs

    train_ids = [s["scene_id"] for s in train_scannet + train_3dgs]
    val_ids = [s["scene_id"] for s in val_scannet]
    test_ids = [s["scene_id"] for s in heldout_3dgs]
    assert_zero_leakage(train_ids, val_ids, test_ids, DEFAULT_HELD_OUT_SCENES)
    print(f"STRICT ZERO-LEAKAGE VERIFIED: train={len(train_ids)} | val={len(val_ids)} | heldout_test={test_ids}")

    # 3. Encode ALL objects via frozen Uni3D-Small
    packed = encode_scenes_uni3d(all_scenes, device="cuda" if torch.cuda.is_available() else "cpu")
    torch.save(packed, out_dir / "scene_features.pt")

    # 4. Generate verified Q&A JSONL splits
    s1_rows = generate_qa_for_scenes(packed, train_ids, target_total=args.stage1_target, seed=101, stage=1)
    s2_rows = generate_qa_for_scenes(packed, train_ids, target_total=args.stage2_target, seed=202, stage=2)
    val_rows = generate_qa_for_scenes(packed, val_ids, target_total=400, seed=303, stage=2)
    test_rows = generate_qa_for_scenes(packed, test_ids, target_total=80, seed=404, stage=2)

    write_jsonl(out_dir / "stage1_train.jsonl", s1_rows)
    write_jsonl(out_dir / "stage2_train.jsonl", s2_rows)
    write_jsonl(out_dir / "val_scannet.jsonl", val_rows)
    write_jsonl(out_dir / "test_heldout_3dgs.jsonl", test_rows)

    def _task_counts(rows):
        c: dict[str, int] = {}
        for r in rows:
            c[r["task"]] = c.get(r["task"], 0) + 1
        return c

    stats = {
        "total_scenes": len(packed),
        "train_scenes": len(train_ids),
        "train_scannet_scenes": len(train_scannet),
        "train_3dgs_real_and_aug_scenes": len(train_3dgs),
        "val_scannet_scenes": len(val_ids),
        "heldout_3dgs_scenes": test_ids,
        "total_objects": int(sum(len(v["labels"]) for v in packed.values())),
        "stage1_pairs": len(s1_rows),
        "stage1_tasks": _task_counts(s1_rows),
        "stage2_pairs": len(s2_rows),
        "stage2_tasks": _task_counts(s2_rows),
        "val_pairs": len(val_rows),
        "test_heldout_pairs": len(test_rows),
        "zero_leakage_verified": True,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("DATASET STATS:\n" + json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
