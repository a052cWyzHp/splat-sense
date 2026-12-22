"""
extract_2d_crop_features.py - v3.3A opt-in 2D+3D fusion features (offline, zero external API).

For every object in the locked v3.2 dataset this script renders ONE tight best-view 2D crop with
gsplat, encodes it with frozen SigLIP2, and stores the vector next to the untouched v3.2 features.
ScanNet meshes are rendered as small surface-aligned Gaussians, so ScanNet and real 3DGS crops come
from the same renderer. The v3.2 question files are copied byte-for-byte.

Outputs in --out_dir: scene_features.pt (v3.2 fields + crop2d, uni3d_aug, renders_2d_count),
crop2d_stats.json, appleB_crop2d.pt, and the unchanged stage1/stage2/val/test JSONL files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gsplat import rasterization
from PIL import Image
from plyfile import PlyData

from build_3dgs_dataset import build_real_and_orchard_3dgs_scenes, parse_scannet_scene
from native_3dgs_llm import (
    CROP2D_ENCODER_ID,
    CROP2D_FEAT_DIM,
    DEFAULT_HELD_OUT_SCENES,
    assert_zero_leakage,
    augment_points_3dgs_style,
    canonicalize_scene_to_z_up,
    load_uni3d_small,
    preprocess_object_points,
)

SH_C0 = 0.28209479177387814
CROP_PX = 384
VAL_SCENES = ("scene0005_00", "scene0013_00", "scene0014_00", "scene0016_00", "scene0024_00")
QA_FILES = ("stage1_train.jsonl", "stage2_train.jsonl", "val_scannet.jsonl", "test_heldout_3dgs.jsonl", "dataset_stats.json")
ROOM_UP = [0.0016, -0.8904, -0.4552]


# ---------------------------------------------------------------------------
# Scene loading: everything becomes a dict of Gaussian tensors on the GPU
# ---------------------------------------------------------------------------

def quats_from_normals(n: torch.Tensor) -> torch.Tensor:
    """wxyz quaternions rotating +Z onto each unit normal."""
    q = torch.stack([1.0 + n[:, 2], -n[:, 1], n[:, 0], torch.zeros_like(n[:, 0])], dim=-1)
    flip = q.norm(dim=-1) < 1e-4
    q[flip] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=n.device)
    return torch.nn.functional.normalize(q, dim=-1)


def load_scannet_gaussians(ply_path: Path, device: torch.device) -> dict[str, Any]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    rgb = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32) / 255.0
    xyz, _, _ = canonicalize_scene_to_z_up(xyz, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    f = torch.from_numpy(np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)).to(device)
    p = torch.from_numpy(xyz).to(device)
    fn = torch.linalg.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    nrm = torch.zeros_like(p)
    esum, ecnt = torch.zeros(len(p), device=device), torch.zeros(len(p), device=device)
    for k in range(3):
        nrm.index_add_(0, f[:, k], fn)
        e = (p[f[:, k]] - p[f[:, (k + 1) % 3]]).norm(dim=-1)
        esum.index_add_(0, f[:, k], e)
        ecnt.index_add_(0, f[:, k], torch.ones_like(e))
    nrm = torch.nn.functional.normalize(nrm, dim=-1)
    s = (0.60 * esum / ecnt.clamp(min=1)).clamp(0.004, 0.035)
    return {
        "means": p, "colors": torch.from_numpy(rgb).to(device), "normals": nrm,
        "quats": quats_from_normals(nrm), "scales": torch.stack([s, s, 0.25 * s], dim=-1),
        "opacities": torch.full((len(p),), 0.95, device=device),
    }


def load_3dgs_gaussians(ply_path: str, device: torch.device) -> dict[str, Any]:
    v = PlyData.read(ply_path)["vertex"].data
    col = lambda *ks: np.stack([v[k] for k in ks], axis=-1).astype(np.float32)
    rgb = np.clip(col("f_dc_0", "f_dc_1", "f_dc_2") * SH_C0 + 0.5, 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(v["opacity"], dtype=np.float32), -20, 20)))
    t = lambda a: torch.from_numpy(a).to(device)
    return {
        "means": t(col("x", "y", "z")), "colors": t(rgb), "normals": None,
        "quats": torch.nn.functional.normalize(t(col("rot_0", "rot_1", "rot_2", "rot_3")), dim=-1),
        "scales": t(np.exp(np.clip(col("scale_0", "scale_1", "scale_2"), -10, 4))), "opacities": t(op),
    }


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------

def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = (target - eye) / (np.linalg.norm(target - eye) + 1e-8)
    ref = up if abs(float(fwd @ up)) < 0.99 else np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, ref); right /= np.linalg.norm(right) + 1e-8
    R = np.stack([right, np.cross(fwd, right), fwd])
    M = np.eye(4, dtype=np.float32)
    M[:3, :3], M[:3, 3] = R, -R @ eye
    return M


def intrinsics(w: int, h: int, fov_deg: float) -> np.ndarray:
    fx = 0.5 * w / math.tan(math.radians(fov_deg) / 2)
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=np.float32)


def orbit_cameras(pts: np.ndarray, up: np.ndarray, w: int, h: int, fov: float = 55.0):
    """24 views (12 azimuths x 2 elevations) framing one object. Returns viewmats, Ks, near plane."""
    lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
    c, r = 0.5 * (lo + hi), max(0.5 * float(np.linalg.norm(hi - lo)), 0.08)
    d = 1.15 * r / math.sin(math.radians(fov) / 2)
    up = up / np.linalg.norm(up)
    ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ref, up); u /= np.linalg.norm(u)
    v = np.cross(up, u)
    vms = []
    for el in (12.0, 35.0):
        for k in range(12):
            a, e = 2 * math.pi * k / 12, math.radians(el)
            vms.append(look_at(c + d * (math.cos(e) * (math.cos(a) * u + math.sin(a) * v) + math.sin(e) * up), c, up))
    # Clip geometry well in front of the object (opposite walls), but keep adjacent walls as real occluders.
    return np.stack(vms), np.repeat(intrinsics(w, h, fov)[None], len(vms), 0), max(0.02, d - 1.5 * r)


def rasterize(g: dict[str, Any], cols: torch.Tensor, vms: torch.Tensor, Ks: torch.Tensor, w: int, h: int, near: float, sel=None):
    pick = (lambda t: t) if sel is None else (lambda t: t[sel])
    out, alpha, _ = rasterization(
        means=pick(g["means"]), quats=pick(g["quats"]), scales=pick(g["scales"]), opacities=pick(g["opacities"]),
        colors=cols, viewmats=vms, Ks=Ks, width=w, height=h, near_plane=near, render_mode="RGB", sh_degree=None,
    )
    return out, alpha


@torch.no_grad()
def best_view_crop(g: dict[str, Any], idx: torch.Tensor, cams, up: np.ndarray, obj_rgb: torch.Tensor | None = None):
    """Score candidate views by visible object area, zoom into the best one, return (uint8 crop, info)."""
    device = g["means"].device
    colors = g["colors"]
    if obj_rgb is not None:
        colors = colors.clone(); colors[idx] = obj_rgb
    flag = torch.zeros(len(colors), 1, device=device); flag[idx] = 1.0
    pts = g["means"][idx]
    if cams is None:
        w = h = 160
        vms, Ks, near = orbit_cameras(pts.cpu().numpy(), up, w, h)
    else:
        vms, Ks, w, h = cams
        near = 0.01
    vm_t, K_t = torch.from_numpy(vms).to(device), torch.from_numpy(Ks).to(device)
    n_views = len(vms)
    inframe = torch.zeros(n_views, device=device); facing = torch.ones(n_views, device=device)
    for i in range(n_views):
        pc = pts @ vm_t[i, :3, :3].T + vm_t[i, :3, 3]
        uv = pc @ K_t[i].T
        z = uv[:, 2].clamp(min=1e-6)
        inframe[i] = ((pc[:, 2] > near) & (uv[:, 0] / z > 0) & (uv[:, 0] / z < w) & (uv[:, 1] / z > 0) & (uv[:, 1] / z < h)).float().mean()
        if g["normals"] is not None:
            eye = -vm_t[i, :3, :3].T @ vm_t[i, :3, 3]
            facing[i] = ((g["normals"][idx] * (eye - pts)).sum(-1) > 0).float().mean()
    vis_l, solo_l = [], []
    for st in range(0, n_views, 12):
        a, b = vm_t[st:st + 12], K_t[st:st + 12]
        vis_l.append(rasterize(g, flag, a, b, w, h, near)[0][..., 0])
        solo_l.append(rasterize(g, flag[idx], a, b, w, h, near, sel=idx)[1][..., 0])
    vis, solo = torch.cat(vis_l), torch.cat(solo_l)
    area = vis.sum((1, 2)) / (w * h)
    frac = vis.sum((1, 2)) / solo.sum((1, 2)).clamp(min=1.0)
    score = frac.clamp(max=1.0) * inframe * facing * (area / (0.20 if cams is None else 0.08)).clamp(max=1.0).sqrt()
    bi = int(score.argmax())

    m = vis[bi]
    mask = m > 0.4
    if int(mask.sum()) < 12:
        mask = m > 0.4 * float(m.max())
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(xs) == 0:
        ys = xs = torch.tensor([w // 2, w // 2], device=device)
    q = torch.tensor([0.01, 0.99], device=device)
    x0, x1 = torch.quantile(xs.float(), q).tolist()
    y0, y1 = torch.quantile(ys.float(), q).tolist()
    side = max(x1 - x0 + 1, y1 - y0 + 1, 4.0) * 1.30
    s = CROP_PX / side
    Kz = K_t[bi].clone()
    Kz[:2] *= s
    Kz[0, 2] -= s * (0.5 * (x0 + x1 + 1) - 0.5 * side)
    Kz[1, 2] -= s * (0.5 * (y0 + y1 + 1) - 0.5 * side)
    out, al = rasterize(g, colors, vm_t[bi:bi + 1], Kz[None], CROP_PX, CROP_PX, near)
    img = (out[0, ..., :3] + (1.0 - al[0]) * 0.5).clamp(0, 1)
    info = {"view": bi, "score": round(float(score[bi]), 4), "visible_frac": round(float(frac[bi].clamp(max=1)), 4), "renders": 2 * n_views + 1}
    return (img * 255).byte().cpu().numpy(), info


# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_crops(imgs: list[np.ndarray], device: torch.device, bs: int = 64) -> np.ndarray:
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(CROP2D_ENCODER_ID)
    enc = AutoModel.from_pretrained(CROP2D_ENCODER_ID, dtype=torch.float32).to(device).eval()
    outs = []
    for st in range(0, len(imgs), bs):
        px = proc(images=[Image.fromarray(im) for im in imgs[st:st + bs]], return_tensors="pt").to(device)
        f = enc.vision_model(pixel_values=px["pixel_values"]).pooler_output
        outs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    del enc
    torch.cuda.empty_cache()
    feats = np.concatenate(outs).astype(np.float32)
    assert feats.shape == (len(imgs), CROP2D_FEAT_DIM) and np.isfinite(feats).all()
    return feats


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default="/content/v3_2_dataset")
    ap.add_argument("--out_dir", default="/content/v3_3a_dataset")
    ap.add_argument("--scannet_cache", default="/content/scannet_cache")
    ap.add_argument("--flashsplat_masks", default="/content/v3_1_flashsplat_masks.pt")
    ap.add_argument("--n_aug", type=int, default=2, help="3DGS-style Uni3D variants per ScanNet TRAIN object")
    ap.add_argument("--limit_scannet", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda")
    base, out = Path(args.base_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    packed = torch.load(base / "scene_features.pt", map_location="cpu", weights_only=False)
    held = set(DEFAULT_HELD_OUT_SCENES)
    train_ids = [s for s in packed if s not in held and s not in VAL_SCENES]
    assert_zero_leakage(train_ids, list(VAL_SCENES), sorted(held), DEFAULT_HELD_OUT_SCENES)

    crops: list[np.ndarray] = []
    index: list[tuple[str, int]] = []
    aug_pcs: list[np.ndarray] = []
    aug_index: list[tuple[str, int]] = []
    infos: dict[str, list[dict]] = {}

    def check_parity(sid: str, objs: list[dict]) -> None:
        rec = packed[sid]
        assert [o["label"] for o in objs] == list(rec["labels"]), f"label order mismatch in {sid}"
        d = np.abs(np.stack([o["geom_6d"] for o in objs]) - rec["raw_geom_6d"].numpy()).max()
        assert d < 1e-4, f"geometry mismatch in {sid}: {d}"

    # 1. ScanNet scenes
    sn = [s for s in packed if s.startswith("scene")]
    if args.limit_scannet:
        sn = list(VAL_SCENES) + [s for s in sn if s not in VAL_SCENES][:args.limit_scannet]
    for si, sid in enumerate(sn):
        d = Path(args.scannet_cache) / sid
        paths = {"ply": d / f"{sid}_vh_clean_2.ply", "segs": d / f"{sid}_vh_clean_2.0.010000.segs.json", "agg": d / f"{sid}.aggregation.json"}
        sc = parse_scannet_scene(sid, paths)
        check_parity(sid, sc["objects"])
        g = load_scannet_gaussians(paths["ply"], device)
        infos[sid] = []
        for oi, o in enumerate(sc["objects"]):
            im, info = best_view_crop(g, torch.from_numpy(o["raw_indices"]).to(device), None, np.array([0.0, 0.0, 1.0]))
            crops.append(im); index.append((sid, oi)); infos[sid].append(info)
            if sid not in VAL_SCENES:
                for k in range(args.n_aug):
                    seed = 100003 * (k + 1) + 977 * si + oi
                    ap_, ac_ = augment_points_3dgs_style(o["pts"], o["rgb"], seed)
                    aug_pcs.append(preprocess_object_points(ap_, ac_, 1024, seed)); aug_index.append((sid, oi))
        if (si + 1) % 25 == 0 or si + 1 == len(sn):
            print(f"[scannet] {si+1}/{len(sn)} scenes | {len(crops)} crops | {time.time()-t0:.0f}s", flush=True)

    # 2. Real / augmented / held-out 3DGS scenes
    tr3, ho3 = build_real_and_orchard_3dgs_scenes(args.flashsplat_masks)
    src = {"room_3dgs": ("/content/room.ply", ROOM_UP), "presello_room": ("/content/presello_room.ply", [0.0825, -0.9937, -0.0759]),
           "my_room": ("/content/my_room.ply", [0.0, -1.0, 0.0])}
    cache: dict[str, Any] = {}
    def scene_assets(ply: str):
        if ply not in cache:
            cache.clear()
            cams, cp = None, Path(ply + ".cams.npz")
            if cp.exists():
                z = np.load(cp)
                cams = (z["viewmats"].astype(np.float32), z["Ks"].astype(np.float32), int(z["wp"]), int(z["hp"]))
            cache[ply] = (load_3dgs_gaussians(ply, device), cams)
        return cache[ply]
    for sc in tr3 + ho3:
        sid = sc["scene_id"]
        check_parity(sid, sc["objects"])
        ply, up = src.get(sid, ("/content/appleA.ply", [0.0, -1.0, 0.0]))
        g, cams = scene_assets(ply)
        infos[sid] = []
        for oi, o in enumerate(sc["objects"]):
            recolor = torch.from_numpy(o["rgb"]).to(device) if sc.get("augmented") else None
            im, info = best_view_crop(g, torch.from_numpy(o["raw_indices"]).to(device), cams, np.array(up), recolor)
            crops.append(im); index.append((sid, oi)); infos[sid].append(info)
        print(f"[3dgs] {sid}: " + ", ".join(f"{o['label']}(v{i['view']} vis={i['visible_frac']:.2f})" for o, i in zip(sc["objects"], infos[sid])), flush=True)

    # 3. Unseen appleB clusters (same clustering code the evaluator uses)
    from run_eval_v3_3a import extract_appleb_clusters_3d
    ab = extract_appleb_clusters_3d("/content/appleB.ply")
    g, cams = scene_assets("/content/appleB.ply")
    ab_infos = []
    for oi, o in enumerate(ab["objects"]):
        im, info = best_view_crop(g, torch.from_numpy(o["raw_indices"]).to(device), cams, np.array([0.0, -1.0, 0.0]))
        crops.append(im); index.append(("appleB_unseen", oi)); ab_infos.append(info)
    cache.clear(); del g
    torch.cuda.empty_cache()

    # 4. Encode. Centering uses TRAIN objects only (raw SigLIP2 vectors share one large common direction).
    raw = encode_crops(crops, device)
    train_set = set(train_ids)
    is_tr = np.array([s in train_set for s, _ in index])
    mean = raw[is_tr].mean(axis=0)
    cen = raw - mean
    cen /= np.linalg.norm(cen, axis=-1, keepdims=True) + 1e-8
    print(f"[siglip2] {len(raw)} crops encoded | raw cos mean={float((raw[:256] @ raw[:256].T).mean()):.3f} -> centered={float((cen[:256] @ cen[:256].T).mean()):.3f}")
    by: dict[str, list[int]] = {}
    for i, (s, _) in enumerate(index):
        by.setdefault(s, []).append(i)
    ab_rows = by.pop("appleB_unseen")
    torch.save({"crop2d": torch.from_numpy(cen[ab_rows]), "renders_2d_count": sum(i["renders"] for i in ab_infos)}, out / "appleB_crop2d.pt")

    # 5. 3DGS-style Uni3D variants for ScanNet train objects
    if aug_pcs:
        u3d, _ = load_uni3d_small(device=device)
        fs = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, len(aug_pcs), 64):
                fs.append(u3d(torch.from_numpy(np.stack(aug_pcs[st:st + 64])).to(device)).float().cpu())
        fs = torch.cat(fs)
        aug_by: dict[str, dict[int, list[torch.Tensor]]] = {}
        for (s, oi), f in zip(aug_index, fs):
            aug_by.setdefault(s, {}).setdefault(oi, []).append(f)
        cos = []
        for s, d in aug_by.items():
            packed[s]["uni3d_aug"] = torch.stack([torch.stack(d[oi]) for oi in range(len(d))])  # [M, K, 1024]
            cos.append((packed[s]["uni3d_aug"] * packed[s]["uni3d"][:, None]).sum(-1).mean())
        print(f"[uni3d_aug] {len(fs)} variants | mean cos(clean, aug)={float(torch.stack(cos).mean()):.3f}")

    for s, rows in by.items():
        packed[s]["crop2d"] = torch.from_numpy(cen[rows])
        packed[s]["renders_2d_count"] = sum(i["renders"] for i in infos[s])
        packed[s]["crop_info"] = infos[s]
    torch.save(packed, out / "scene_features.pt")
    np.savez_compressed(out / "crops_debug.npz", imgs=np.stack([np.asarray(Image.fromarray(c).resize((160, 160))) for c in crops]), sid=np.array([s for s, _ in index]), oi=np.array([o for _, o in index]))
    for f in QA_FILES:
        shutil.copyfile(base / f, out / f)
        assert sha(base / f) == sha(out / f)
    vf = lambda ids: round(float(np.mean([i["visible_frac"] for s in ids if s in infos for i in infos[s]])), 3)
    stats = {
        "encoder": CROP2D_ENCODER_ID, "crop_px": CROP_PX, "n_crops": len(crops),
        "renders_2d_count_total": int(sum(i["renders"] for v in infos.values() for i in v) + sum(i["renders"] for i in ab_infos)),
        "centering": "train-object mean only", "n_train_objects_for_mean": int(is_tr.sum()), "n_aug": args.n_aug,
        "mean_visible_frac": {"train": vf(train_ids), "val_scannet": vf(VAL_SCENES), "heldout_3dgs": vf(sorted(held))},
        "qa_files_sha256": {f: sha(out / f) for f in QA_FILES}, "zero_leakage_verified": True, "total_time_s": round(time.time() - t0, 1),
    }
    (out / "crop2d_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2)); print("=== CROP2D DONE ===")


if __name__ == "__main__":
    main()
