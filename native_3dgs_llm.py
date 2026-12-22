"""
v3.0 Native 3D Gaussian Splat (3DGS) LLM Modality.

Architecture:
  3D Object Point Clouds (canonical +Z up, normalized XYZ + RGB)
      -> Frozen BAAI/Uni3D-Small (pure PyTorch FPS/KNN, zero pointnet2_ops!) -> [1024]
      -> 3D Color / HSV Ripeness Stats                                       -> [6]
      -> FourierPositionalEncoder3D([cx, cy, cz, ex, ey, ez], 12 bands)      -> [150]
      -> SwiGLUProjector3D (1180 -> 2560 -> 2560)                            -> [2560]
      -> Soft-Token Injection into Qwen/Qwen3-4B (QLoRA r=32, alpha=64, bf16)

Note: Pure-Python geometry/encoding helpers work without torch/numpy so unit tests
run cleanly in minimal environments; GPU classes require torch/timm/peft/transformers.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Optional

SCENE_START_TOKEN = "<|scene_start|>"
OBJ_SEM_TOKEN = "<|obj_sem|>"
OBJ_POS_TOKEN = "<|obj_pos|>"
OBJ_TOKEN = OBJ_SEM_TOKEN  # backwards-compat alias
SCENE_END_TOKEN = "<|scene_end|>"
SPECIAL_3D_TOKENS = [SCENE_START_TOKEN, OBJ_SEM_TOKEN, OBJ_POS_TOKEN, SCENE_END_TOKEN]

UNI3D_FEAT_DIM = 1024
COLOR_FEAT_DIM = 6
GEOM_RAW_DIM = 6
DEFAULT_NUM_FREQS = 12
DEFAULT_MIN_EXP = -2
POS_FEAT_DIM = GEOM_RAW_DIM + GEOM_RAW_DIM * 2 * DEFAULT_NUM_FREQS  # 150
SEM_INPUT_DIM = UNI3D_FEAT_DIM + COLOR_FEAT_DIM  # 1030
POS_INPUT_DIM = POS_FEAT_DIM  # 150
PROJECTOR_INPUT_DIM = SEM_INPUT_DIM + POS_INPUT_DIM  # 1180
QWEN3_4B_HIDDEN_DIM = 2560

# v3.3A opt-in 2D+3D semantic fusion. False = strict pure-3D mode (renders_2d_count = 0).
USE_2D_CROP_FUSION = False
CROP2D_ENCODER_ID = "google/siglip2-base-patch16-224"
CROP2D_FEAT_DIM = 768
FUSED_SEM_INPUT_DIM = SEM_INPUT_DIM + CROP2D_FEAT_DIM  # 1798


def semantic_input_dim(use_2d_crop_fusion: bool = USE_2D_CROP_FUSION) -> int:
    """Input width of the <|obj_sem|> branch: 1030 (pure 3D) or 1798 (Uni3D + color + SigLIP2 crop)."""
    return FUSED_SEM_INPUT_DIM if use_2d_crop_fusion else SEM_INPUT_DIM

DEFAULT_HELD_OUT_SCENES = ("presello_room", "my_room")


# ---------------------------------------------------------------------------
# Pure-Python / NumPy-optional math helpers (verified by local unit tests)
# ---------------------------------------------------------------------------

def rodrigues_align_to_z_up_py(up_vec: list[float] | tuple[float, ...]) -> list[list[float]]:
    """Exact 3x3 Rodrigues rotation matrix aligning normalize(up_vec) -> [0, 0, +1]."""
    ux, uy, uz = float(up_vec[0]), float(up_vec[1]), float(up_vec[2])
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    if n < 1e-8:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    ax, ay, az = ux / n, uy / n, uz / n
    # Target b = [0, 0, 1]; v = a x b = [ay, -ax, 0]; c = a . b = az
    c = az
    if c > 1.0 - 1e-7:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if c < -1.0 + 1e-7:
        # 180-deg rotation around X axis flips Z and Y
        return [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    vx, vy, vz = ay, -ax, 0.0
    k = 1.0 / (1.0 + c)
    # R = I + [v]_x + [v]_x^2 * k
    return [
        [1.0 + (-vz * vz - vy * vy) * k, -vz + (vx * vy) * k, vy + (vx * vz) * k],
        [vz + (vy * vx) * k, 1.0 + (-vz * vz - vx * vx) * k, -vx + (vy * vz) * k],
        [-vy + (vz * vx) * k, vx + (vz * vy) * k, 1.0 + (-vy * vy - vx * vx) * k],
    ]


def fourier_encode_6d_py(
    geom_6d: list[float] | tuple[float, ...],
    num_freqs: int = DEFAULT_NUM_FREQS,
    min_exp: int = DEFAULT_MIN_EXP,
) -> list[float]:
    """Pure-Python Fourier encoding of [cx, cy, cz, ex, ey, ez] -> 6 + 12*num_freqs (150)."""
    out = [float(x) for x in geom_6d]
    for e in range(min_exp, min_exp + num_freqs):
        freq = (2.0 ** e) * math.pi
        for x in geom_6d:
            out.append(math.sin(freq * float(x)))
        for x in geom_6d:
            out.append(math.cos(freq * float(x)))
    return out


def compute_octant_relation_zup(
    obs_xyz: list[float] | tuple[float, ...],
    face_xyz: list[float] | tuple[float, ...],
    tgt_xyz: list[float] | tuple[float, ...],
) -> dict[str, Any]:
    """Deterministic +Z-up right-hand-rule allocentric perspective transform."""
    fx = float(face_xyz[0]) - float(obs_xyz[0])
    fy = float(face_xyz[1]) - float(obs_xyz[1])
    fn = math.hypot(fx, fy)
    if fn < 1e-6:
        fx, fy = 1.0, 0.0
    else:
        fx, fy = fx / fn, fy / fn
    # Up = (0, 0, 1) => right = forward x up = (fy, -fx, 0)
    rx, ry = fy, -fx
    dx = float(tgt_xyz[0]) - float(obs_xyz[0])
    dy = float(tgt_xyz[1]) - float(obs_xyz[1])
    dz = float(tgt_xyz[2]) - float(obs_xyz[2])
    fwd_d = dx * fx + dy * fy
    rgt_d = dx * rx + dy * ry
    ang = math.degrees(math.atan2(rgt_d, fwd_d))
    clock_hr = int(round((ang % 360.0) / 30.0)) % 12
    clock_hr = 12 if clock_hr == 0 else clock_hr
    if abs(ang) <= 22.5:
        octant = "directly in front"
    elif 22.5 < ang <= 67.5:
        octant = "front-right"
    elif 67.5 < ang <= 112.5:
        octant = "directly to the right"
    elif 112.5 < ang <= 157.5:
        octant = "back-right"
    elif abs(ang) > 157.5:
        octant = "directly behind"
    elif -157.5 <= ang < -112.5:
        octant = "back-left"
    elif -112.5 <= ang < -67.5:
        octant = "directly to the left"
    else:
        octant = "front-left"
    return {
        "forward_dist": round(fwd_d, 3),
        "right_dist": round(rgt_d, 3),
        "up_dist": round(dz, 3),
        "bearing_deg": round(ang, 1),
        "clock_direction": f"{clock_hr} o'clock",
        "octant": octant,
    }


def build_scene_prefix(num_objects: int) -> str:
    """Pure 2-token disentangled soft-token scene prefix: zero object names, zero numeric coordinates, zero 2D renders."""
    slots = " ".join(f"[{i}]{OBJ_SEM_TOKEN}{OBJ_POS_TOKEN}" for i in range(num_objects))
    return f"{SCENE_START_TOKEN} {slots} {SCENE_END_TOKEN}"


def dominant_color_name_from_rgb(mean_r: float, mean_g: float, mean_b: float) -> str:
    """Coarse deterministic color label matching human indoor/orchard descriptions."""
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(max(0.0, min(1.0, mean_r)), max(0.0, min(1.0, mean_g)), max(0.0, min(1.0, mean_b)))
    if v < 0.22:
        return "black"
    if s < 0.16:
        return "white" if v > 0.72 else "gray"
    if h < 0.04 or h > 0.94:
        return "red"
    if h < 0.11:
        return "brown" if v < 0.55 else "orange"
    if h < 0.18:
        return "beige" if s < 0.42 else "yellow"
    if h < 0.45:
        return "green"
    if h < 0.72:
        return "blue"
    return "purple"


def grade_ripeness_from_stats(redness_idx: float, red_frac: float, yellow_frac: float = 0.0) -> str:
    if red_frac >= 0.35 or redness_idx >= 0.18:
        return "ripe"
    if red_frac >= 0.12 or yellow_frac >= 0.30 or redness_idx >= 0.0:
        return "turning"
    return "unripe"


def normalize_scene_geom_6d_py(
    geom_list: list[list[float]] | list[tuple[float, ...]],
) -> tuple[list[list[float]], list[float], float]:
    """Normalize scene object boxes [cx,cy,cz,ex,ey,ez] into canonical [-1, 1]^3 unit cube.
    Returns (norm_geom_6d, scene_center_3d, scene_scale). Preserves all 8-octant bearings & NN order."""
    if not geom_list:
        return [], [0.0, 0.0, 0.0], 1.0
    m = float(len(geom_list))
    sc_x = sum(float(g[0]) for g in geom_list) / m
    sc_y = sum(float(g[1]) for g in geom_list) / m
    sc_z = sum(float(g[2]) for g in geom_list) / m
    max_half = 1e-4
    for g in geom_list:
        max_half = max(
            max_half,
            abs(float(g[0]) - sc_x) + 0.5 * abs(float(g[3])),
            abs(float(g[1]) - sc_y) + 0.5 * abs(float(g[4])),
            abs(float(g[2]) - sc_z) + 0.5 * abs(float(g[5])),
        )
    norm_out = [
        [
            (float(g[0]) - sc_x) / max_half,
            (float(g[1]) - sc_y) / max_half,
            (float(g[2]) - sc_z) / max_half,
            abs(float(g[3])) / max_half,
            abs(float(g[4])) / max_half,
            abs(float(g[5])) / max_half,
        ]
        for g in geom_list
    ]
    return norm_out, [sc_x, sc_y, sc_z], max_half


def assert_zero_leakage(
    train_ids: list[str] | set[str],
    val_ids: list[str] | set[str],
    test_ids: list[str] | set[str],
    mandatory_held_out: tuple[str, ...] = DEFAULT_HELD_OUT_SCENES,
) -> None:
    tr, va, te = set(train_ids), set(val_ids), set(test_ids)
    assert not (tr & va), f"Train/Val leakage: {tr & va}"
    assert not (tr & te), f"Train/Test leakage: {tr & te}"
    for m in mandatory_held_out:
        assert m not in tr, f"Mandatory held-out scene leaked into train: {m}"


# ---------------------------------------------------------------------------
# NumPy helpers (used inside Colab & wherever numpy is installed)
# ---------------------------------------------------------------------------

try:
    import numpy as np

    def canonicalize_scene_to_z_up(
        pts: np.ndarray,
        up_vec: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rotate pts so up_vec -> [0,0,+1], center XY at median, put floor (p2 z) at z=0."""
        R = np.asarray(rodrigues_align_to_z_up_py(up_vec.tolist()), dtype=np.float32)
        pts_rot = np.asarray(pts, dtype=np.float32) @ R.T
        xy_c = np.median(pts_rot[:, :2], axis=0)
        z_floor = float(np.percentile(pts_rot[:, 2], 2.0))
        offset = np.array([xy_c[0], xy_c[1], z_floor], dtype=np.float32)
        return (pts_rot - offset[None, :]).astype(np.float32), R, offset

    def normalize_scene_geom_6d_unit_cube(geom_6d: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Center object boxes at mean centroid and scale by max half-extent into canonical [-1, 1]^3 cube."""
        g = np.asarray(geom_6d, dtype=np.float32)
        if g.ndim != 2 or len(g) == 0:
            return g.copy(), np.zeros(3, dtype=np.float32), 1.0
        scene_center = g[:, :3].mean(axis=0).astype(np.float32)
        half_ext = 0.5 * np.abs(g[:, 3:])
        scene_scale = max(float(np.max(np.abs(g[:, :3] - scene_center[None, :]) + half_ext)), 1e-4)
        norm_cent = (g[:, :3] - scene_center[None, :]) / scene_scale
        norm_ext = np.abs(g[:, 3:]) / scene_scale
        return np.concatenate([norm_cent, norm_ext], axis=-1).astype(np.float32), scene_center, scene_scale

    def rotate_geom_6d_z_yaw(geom_6d: np.ndarray, yaw_deg: float) -> np.ndarray:
        """Rotate canonical [cx, cy, cz, ex, ey, ez] around +Z axis (updates rotated AABB extents)."""
        rad = math.radians(float(yaw_deg))
        c, s = math.cos(rad), math.sin(rad)
        g = np.asarray(geom_6d, dtype=np.float32).copy()
        single = g.ndim == 1
        if single:
            g = g[None, :]
        cx, cy = g[:, 0].copy(), g[:, 1].copy()
        ex, ey = g[:, 3].copy(), g[:, 4].copy()
        g[:, 0] = c * cx - s * cy
        g[:, 1] = s * cx + c * cy
        g[:, 3] = np.abs(c) * ex + np.abs(s) * ey
        g[:, 4] = np.abs(s) * ex + np.abs(c) * ey
        return g[0] if single else g

    def compute_color_stats_6d(rgb_np: np.ndarray) -> np.ndarray:
        """Return [mean_r, mean_g, mean_b, redness_index, red_frac, green_frac] from [N,3] RGB in [0,1]."""
        rgb = np.clip(np.asarray(rgb_np, dtype=np.float32), 0.0, 1.0)
        if len(rgb) == 0:
            return np.zeros(COLOR_FEAT_DIM, dtype=np.float32)
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin
        h = np.zeros_like(cmax)
        nz = delta > 1e-6
        mr, mg, mb = nz & (cmax == r), nz & (cmax == g), nz & (cmax == b)
        h[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
        h[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
        h[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0
        h /= 6.0
        s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        v = cmax
        red_f = float((((h < 0.08) | (h > 0.90)) & (s > 0.25) & (v > 0.15)).mean())
        grn_f = float(((h >= 0.18) & (h <= 0.45) & (s > 0.20) & (v > 0.15)).mean())
        m_rgb = rgb.mean(axis=0)
        ri = float((m_rgb[0] - m_rgb[1]) / (m_rgb[0] + m_rgb[1] + 1e-5))
        return np.array([m_rgb[0], m_rgb[1], m_rgb[2], ri, red_f, grn_f], dtype=np.float32)

    def preprocess_object_points(
        xyz: np.ndarray,
        rgb: np.ndarray,
        n_points: int = 1024,
        seed: int = 0,
    ) -> np.ndarray:
        """Sample fixed n_points, center XYZ to mean 0, unit-sphere normalize, concat clamped RGB -> [n_points, 6]."""
        xyz_a = np.asarray(xyz, dtype=np.float32)
        rgb_a = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        if len(xyz_a) == 0:
            return np.zeros((n_points, 6), dtype=np.float32)
        rng = np.random.default_rng(seed)
        replace = len(xyz_a) < n_points
        sel = rng.choice(len(xyz_a), size=n_points, replace=replace)
        p = xyz_a[sel]
        c = rgb_a[sel]
        p = p - p.mean(axis=0, keepdims=True)
        scale = float(np.linalg.norm(p, axis=-1).max())
        if scale > 1e-6:
            p = p / scale
        return np.concatenate([p, c], axis=-1).astype(np.float32)

    def augment_points_3dgs_style(xyz: np.ndarray, rgb: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Make a clean ScanNet object cloud look like a reconstructed 3DGS object: one-sided
        occlusion, random dropout, position jitter, a few floaters, and exposure/color drift."""
        rng = np.random.default_rng(seed)
        p = np.asarray(xyz, dtype=np.float32)
        c = np.asarray(rgb, dtype=np.float32)
        size = max(float((p.max(axis=0) - p.min(axis=0)).max()), 1e-4)
        d = rng.normal(size=3)
        proj = p @ (d / (np.linalg.norm(d) + 1e-8)).astype(np.float32)
        keep = proj >= np.quantile(proj, rng.uniform(0.0, 0.10))
        keep &= rng.random(len(p)) < rng.uniform(0.60, 0.90)
        if keep.sum() >= 32:
            p, c = p[keep], c[keep]
        p = p + rng.normal(0.0, rng.uniform(0.001, 0.004) * size, p.shape).astype(np.float32)
        n_fl = int(rng.uniform(0.0, 0.005) * len(p))
        if n_fl > 0:
            lo, hi = p.min(axis=0) - 0.08 * size, p.max(axis=0) + 0.08 * size
            p = np.concatenate([p, rng.uniform(lo, hi, (n_fl, 3)).astype(np.float32)])
            c = np.concatenate([c, c[rng.integers(0, len(c), n_fl)]])
        gain, bias = rng.uniform(0.95, 1.05, 3), rng.uniform(-0.015, 0.015, 3)
        c = np.clip(c * gain + bias + rng.normal(0.0, 0.02, c.shape), 0.0, 1.0)
        return p.astype(np.float32), c.astype(np.float32)

except ImportError:
    np = None  # type: ignore


# ---------------------------------------------------------------------------
# PyTorch modules (loaded inside Colab Pro L4/A100)
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def fps_pytorch(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
        """Pure-PyTorch batched Farthest Point Sampling (zero pointnet2_ops CUDA build!)."""
        b, n, _ = xyz.shape
        device = xyz.device
        centroids = torch.zeros((b, npoint), dtype=torch.long, device=device)
        distance = torch.full((b, n), 1e10, device=device, dtype=xyz.dtype)
        farthest = torch.zeros((b,), dtype=torch.long, device=device)
        batch_indices = torch.arange(b, dtype=torch.long, device=device)
        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_indices, farthest, :].view(b, 1, 3)
            dist = torch.sum((xyz - centroid) ** 2, dim=-1)
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = torch.max(distance, dim=-1)[1]
        return centroids

    def knn_point_pytorch(nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
        sqrdists = torch.cdist(new_xyz.float(), xyz.float(), p=2.0) ** 2
        _, group_idx = torch.topk(sqrdists, k=min(nsample, xyz.shape[1]), dim=-1, largest=False, sorted=False)
        if group_idx.shape[-1] < nsample:
            pad = group_idx[..., :1].repeat(1, 1, nsample - group_idx.shape[-1])
            group_idx = torch.cat([group_idx, pad], dim=-1)
        return group_idx

    class _Uni3DGroup(nn.Module):
        def __init__(self, num_group: int = 512, group_size: int = 64):
            super().__init__()
            self.num_group = num_group
            self.group_size = group_size

        def forward(self, xyz: torch.Tensor, color: torch.Tensor):
            b, n, _ = xyz.shape
            fps_idx = fps_pytorch(xyz, min(self.num_group, n))
            center = torch.gather(xyz, 1, fps_idx.unsqueeze(-1).expand(-1, -1, 3))
            if center.shape[1] < self.num_group:
                pad_idx = torch.randint(0, n, (b, self.num_group - center.shape[1]), device=xyz.device)
                center = torch.cat([center, torch.gather(xyz, 1, pad_idx.unsqueeze(-1).expand(-1, -1, 3))], dim=1)
            idx = knn_point_pytorch(self.group_size, xyz, center)
            idx_base = torch.arange(0, b, device=xyz.device).view(-1, 1, 1) * n
            flat_idx = (idx + idx_base).view(-1)
            nb_xyz = xyz.reshape(b * n, 3)[flat_idx].view(b, self.num_group, self.group_size, 3)
            nb_rgb = color.reshape(b * n, 3)[flat_idx].view(b, self.num_group, self.group_size, 3)
            nb_xyz = nb_xyz - center.unsqueeze(2)
            features = torch.cat((nb_xyz, nb_rgb), dim=-1)
            return nb_xyz, center, features

    class _Uni3DEncoder(nn.Module):
        def __init__(self, encoder_channel: int = 512):
            super().__init__()
            self.first_conv = nn.Sequential(
                nn.Conv1d(6, 128, 1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 256, 1),
            )
            self.second_conv = nn.Sequential(
                nn.Conv1d(512, 512, 1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Conv1d(512, encoder_channel, 1),
            )

        def forward(self, point_groups: torch.Tensor) -> torch.Tensor:
            bs, g, n, _ = point_groups.shape
            x = point_groups.reshape(bs * g, n, 6).transpose(2, 1)
            feat = self.first_conv(x)
            feat_g = torch.max(feat, dim=2, keepdim=True)[0]
            feat = torch.cat([feat_g.expand(-1, -1, n), feat], dim=1)
            feat = self.second_conv(feat)
            feat_g = torch.max(feat, dim=2, keepdim=False)[0]
            return feat_g.reshape(bs, g, -1)

    class Uni3DSmallEncoder(nn.Module):
        """Exact weight-compatible BAAI/Uni3D-Small encoder without pointnet2_ops."""

        def __init__(
            self,
            num_group: int = 512,
            group_size: int = 64,
            pc_encoder_dim: int = 512,
            trans_dim: int = 384,
            embed_dim: int = UNI3D_FEAT_DIM,
        ):
            super().__init__()
            import timm
            self.group_divider = _Uni3DGroup(num_group=num_group, group_size=group_size)
            self.encoder = _Uni3DEncoder(encoder_channel=pc_encoder_dim)
            self.encoder2trans = nn.Linear(pc_encoder_dim, trans_dim)
            self.trans2embed = nn.Linear(trans_dim, embed_dim)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, trans_dim))
            self.cls_pos = nn.Parameter(torch.randn(1, 1, trans_dim))
            self.pos_embed = nn.Sequential(
                nn.Linear(3, 128),
                nn.GELU(),
                nn.Linear(128, trans_dim),
            )
            self.visual = timm.create_model("eva02_small_patch14_224", pretrained=False)
            self.embed_dim = embed_dim

        def forward(self, pc_xyzrgb: torch.Tensor) -> torch.Tensor:
            xyz = pc_xyzrgb[:, :, :3].contiguous()
            color = pc_xyzrgb[:, :, 3:].contiguous()
            _, center, features = self.group_divider(xyz, color)
            toks = self.encoder2trans(self.encoder(features))
            b = toks.size(0)
            cls_tok = self.cls_token.expand(b, -1, -1)
            cls_pos = self.cls_pos.expand(b, -1, -1)
            pos = self.pos_embed(center)
            x = torch.cat((cls_tok, toks), dim=1) + torch.cat((cls_pos, pos), dim=1)
            if hasattr(self.visual, "pos_drop"):
                x = self.visual.pos_drop(x)
            for blk in self.visual.blocks:
                x = blk(x)
            x = self.visual.norm(x[:, 0, :])
            if hasattr(self.visual, "fc_norm") and self.visual.fc_norm is not None:
                x = self.visual.fc_norm(x)
            x = self.trans2embed(x)
            return F.normalize(x.float(), dim=-1)

    def load_uni3d_small(device: str | torch.device = "cuda", num_group: int = 512, group_size: int = 64) -> tuple[Uni3DSmallEncoder, dict]:
        """Download and load official BAAI/Uni3D modelzoo/uni3d-s/model.pt weights."""
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(repo_id="BAAI/Uni3D", filename="modelzoo/uni3d-s/model.pt")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("module", raw.get("state_dict", raw))
        enc_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            kk = k
            if kk.startswith("module."):
                kk = kk[len("module."):]
            if kk.startswith("point_encoder."):
                kk = kk[len("point_encoder."):]
                enc_sd[kk] = v
        # Fallback if checkpoint keys already lack point_encoder prefix
        if not enc_sd:
            enc_sd = {k.replace("module.", ""): v for k, v in sd.items() if "logit_scale" not in k}

        model = Uni3DSmallEncoder(num_group=num_group, group_size=group_size)
        msg = model.load_state_dict(enc_sd, strict=False)
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        # Filter expected unused ViT 2D patch_embed / head keys
        core_missing = [k for k in msg.missing_keys if not k.startswith(("visual.patch_embed", "visual.head", "visual.pos_embed", "visual.cls_token"))]
        info = {
            "ckpt_path": ckpt_path,
            "loaded_keys": len(enc_sd),
            "missing_total": len(msg.missing_keys),
            "core_missing": core_missing,
            "unexpected_total": len(msg.unexpected_keys),
        }
        return model, info

    class FourierPositionalEncoder3D(nn.Module):
        """Encode [cx, cy, cz, ex, ey, ez] -> 6 + 12*num_freqs (150) continuous Fourier features."""

        def __init__(self, num_freqs: int = DEFAULT_NUM_FREQS, min_exp: int = DEFAULT_MIN_EXP):
            super().__init__()
            exps = torch.arange(min_exp, min_exp + num_freqs, dtype=torch.float32)
            self.register_buffer("freqs", (2.0 ** exps) * math.pi, persistent=False)
            self.out_dim = GEOM_RAW_DIM + GEOM_RAW_DIM * 2 * num_freqs

        def forward(self, geom_6d: torch.Tensor) -> torch.Tensor:
            # geom_6d: [..., 6]
            g = geom_6d.float()
            ang = g.unsqueeze(-1) * self.freqs  # [..., 6, F]
            sin_f = torch.sin(ang).reshape(*g.shape[:-1], -1)
            cos_f = torch.cos(ang).reshape(*g.shape[:-1], -1)
            return torch.cat([g, sin_f, cos_f], dim=-1)

    class SwiGLUProjector3D(nn.Module):
        """2-layer SwiGLU MLP mapping (Uni3D 1024 + Color 6 + FourierPos 150) -> Qwen3-4B (2560)."""

        def __init__(
            self,
            d_in: int = PROJECTOR_INPUT_DIM,
            d_hidden: int = QWEN3_4B_HIDDEN_DIM,
            d_llm: int = QWEN3_4B_HIDDEN_DIM,
            init_scale: float = 0.05,
        ):
            super().__init__()
            self.in_norm = nn.LayerNorm(d_in)
            self.w_gate = nn.Linear(d_in, d_hidden, bias=False)
            self.w_up = nn.Linear(d_in, d_hidden, bias=False)
            self.w_down = nn.Linear(d_hidden, d_llm, bias=False)
            self.out_norm = nn.LayerNorm(d_llm)
            self.out_scale = nn.Parameter(torch.tensor(float(init_scale)))
            nn.init.normal_(self.w_gate.weight, std=0.02)
            nn.init.normal_(self.w_up.weight, std=0.02)
            nn.init.normal_(self.w_down.weight, std=0.02)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_norm(x.to(self.in_norm.weight.dtype)).to(self.w_gate.weight.dtype)
            h = F.silu(self.w_gate(h)) * self.w_up(h)
            h = self.w_down(h)
            return self.out_norm(h) * self.out_scale

    class DisentangledProjector3D(nn.Module):
        """v3.1 2-Token Disentangled Projector: separate SwiGLU branches for semantic (<|obj_sem|>) and geometry (<|obj_pos|>)."""

        def __init__(
            self,
            d_sem_in: int = SEM_INPUT_DIM,
            d_pos_in: int = POS_INPUT_DIM,
            d_hidden: int = QWEN3_4B_HIDDEN_DIM,
            d_llm: int = QWEN3_4B_HIDDEN_DIM,
            init_scale: float = 0.05,
        ):
            super().__init__()
            self.d_sem_in = d_sem_in
            self.d_pos_in = d_pos_in
            self.d_hidden = d_hidden
            self.d_llm = d_llm
            self.sem_proj = SwiGLUProjector3D(d_in=d_sem_in, d_hidden=d_hidden, d_llm=d_llm, init_scale=init_scale)
            self.pos_proj = SwiGLUProjector3D(d_in=d_pos_in, d_hidden=d_hidden, d_llm=d_llm, init_scale=init_scale)

        def forward(self, sem_x: torch.Tensor, pos_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.sem_proj(sem_x), self.pos_proj(pos_x)

    class CoordinateRecoveryHead(nn.Module):
        """v3.4 training-only helper: read normalized [cx, cy, cz, ex, ey, ez] back from one projected <|obj_pos|> token.

        kind="linear" is a plain linear layer. It can satisfy the loss by amplifying tiny token differences.
        kind="bounded" looks only at the token's direction and has a fixed maximum gain, so the loss can fall
        only if the tokens themselves differ between objects.
        """

        def __init__(self, d_llm: int, kind: str = "bounded", gain: float = 2.0):
            super().__init__()
            if kind not in ("linear", "bounded"):
                raise ValueError(f"unknown coordinate head: {kind}")
            self.kind, self.gain = kind, float(gain)
            self.out = nn.Linear(d_llm, GEOM_RAW_DIM)

        def forward(self, pos_tokens: torch.Tensor) -> torch.Tensor:
            x = pos_tokens.to(self.out.weight.dtype)
            if self.kind == "linear":
                return self.out(x)
            return self.gain * F.linear(F.normalize(x, dim=-1), F.normalize(self.out.weight, dim=-1)) + self.out.bias

    def position_token_spread(pos_tokens: torch.Tensor) -> float:
        """How much one scene's <|obj_pos|> tokens differ: mean distance from their average, as a share of mean token size."""
        p = pos_tokens.detach().float()
        return float((p - p.mean(0)).norm(dim=-1).mean() / p.norm(dim=-1).mean())

    def build_semantic_input(
        uni3d: torch.Tensor,
        color_6d: torch.Tensor,
        crop2d: Optional[torch.Tensor] = None,
        use_2d_crop_fusion: bool = USE_2D_CROP_FUSION,
    ) -> torch.Tensor:
        """Concatenate <|obj_sem|> inputs. Pure-3D mode never touches crop2d; fused mode requires it."""
        if not use_2d_crop_fusion:
            return torch.cat([uni3d, color_6d], dim=-1)
        if crop2d is None:
            raise ValueError("use_2d_crop_fusion=True but this scene has no crop2d features")
        return torch.cat([uni3d, color_6d, crop2d], dim=-1)

    def inject_3d_soft_tokens(
        input_ids: torch.Tensor,
        text_embeds: torch.Tensor,
        sem_tokens_list: list[torch.Tensor],
        pos_tokens_list: list[torch.Tensor],
        sem_token_id: int,
        pos_token_id: int,
    ) -> torch.Tensor:
        """Differentiably replace each <|obj_sem|> and <|obj_pos|> placeholder embedding with projected 3D soft tokens."""
        out = text_embeds.clone()
        bsz = input_ids.shape[0]
        for b in range(bsz):
            sem_pos = (input_ids[b] == sem_token_id).nonzero(as_tuple=False).squeeze(-1)
            if sem_pos.numel() > 0:
                sem_toks = sem_tokens_list[b].to(out.dtype)
                k_s = min(int(sem_pos.numel()), int(sem_toks.shape[0]))
                out[b, sem_pos[:k_s]] = sem_toks[:k_s]
            geo_pos = (input_ids[b] == pos_token_id).nonzero(as_tuple=False).squeeze(-1)
            if geo_pos.numel() > 0:
                pos_toks = pos_tokens_list[b].to(out.dtype)
                k_p = min(int(geo_pos.numel()), int(pos_toks.shape[0]))
                out[b, geo_pos[:k_p]] = pos_toks[:k_p]
        return out

    def setup_qwen3_4b(
        model_id: str = "Qwen/Qwen3-4B",
        stage: int = 1,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        adapter_dir: Optional[str] = None,
    ):
        """Load Qwen/Qwen3-4B in 4-bit NF4 (bf16 compute) with <|scene_start|>/<|obj_sem|>/<|obj_pos|>/<|scene_end|>."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, PeftModel, get_peft_model

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        orig_len = len(tokenizer)
        added = tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_3D_TOKENS})
        sem_token_id = tokenizer.convert_tokens_to_ids(OBJ_SEM_TOKEN)
        pos_token_id = tokenizer.convert_tokens_to_ids(OBJ_POS_TOKEN)

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        llm = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )
        if added > 0:
            llm.resize_token_embeddings(len(tokenizer))
            with torch.no_grad():
                emb = llm.get_input_embeddings().weight
                mu = emb[:orig_len].float().mean(dim=0)
                emb[orig_len:] = mu.to(emb.dtype)
        llm.config.use_cache = False
        llm.enable_input_require_grads()
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if adapter_dir is not None:
            llm = PeftModel.from_pretrained(llm, adapter_dir, is_trainable=(stage == 2))
        elif stage == 2:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            llm = get_peft_model(llm, lora_cfg)
        else:
            for p in llm.parameters():
                p.requires_grad_(False)

        return llm, tokenizer, sem_token_id, pos_token_id

    def save_v3_checkpoint(
        out_dir: str | Path,
        projector: nn.Module,
        llm: Any = None,
        config: Optional[dict] = None,
    ) -> Path:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        torch.save(projector.state_dict(), p / "projector.pt")
        if llm is not None and hasattr(llm, "save_pretrained"):
            llm.save_pretrained(str(p / "lora_adapter"))
        if config is not None:
            (p / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return p

    def load_v3_projector(
        ckpt_dir: str | Path,
        device: str | torch.device = "cuda",
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[nn.Module, dict]:
        """Rebuild the projector. dtype=None uses the precision it was trained in (config "projector_dtype", bf16 before v3.4)."""
        p = Path(ckpt_dir)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8")) if (p / "config.json").exists() else {}
        if cfg.get("projector_type") == "disentangled_2tok":
            proj: nn.Module = DisentangledProjector3D(
                d_sem_in=int(cfg.get("d_sem_in", SEM_INPUT_DIM)),
                d_pos_in=int(cfg.get("d_pos_in", POS_INPUT_DIM)),
                d_hidden=int(cfg.get("d_hidden", QWEN3_4B_HIDDEN_DIM)),
                d_llm=int(cfg.get("d_llm", QWEN3_4B_HIDDEN_DIM)),
            )
        else:
            proj = SwiGLUProjector3D(
                d_in=int(cfg.get("d_in", PROJECTOR_INPUT_DIM)),
                d_hidden=int(cfg.get("d_hidden", QWEN3_4B_HIDDEN_DIM)),
                d_llm=int(cfg.get("d_llm", QWEN3_4B_HIDDEN_DIM)),
            )
        sd = torch.load(p / "projector.pt", map_location="cpu", weights_only=True)
        proj.load_state_dict(sd, strict=True)
        if dtype is None:
            dtype = torch.float32 if cfg.get("projector_dtype") == "fp32" else torch.bfloat16
        return proj.to(device=device, dtype=dtype), cfg

except ImportError:
    torch = None  # type: ignore
