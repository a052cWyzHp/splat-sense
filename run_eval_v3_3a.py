"""
run_eval_v3_3a.py - Zero-API evaluation on the locked splits, plus the paired v3.2 vs v3.3A comparison.

Works for both modes: the checkpoint's config.json says whether 2D crop fusion is on. Pure-3D checkpoints
assert renders_2d_count = 0; fused checkpoints report the true number of offline renders behind their crops.
Scoring functions are identical to v3.2.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

OCTANTS = [
    "directly in front",
    "front-right",
    "directly to the right",
    "back-right",
    "directly behind",
    "back-left",
    "directly to the left",
    "front-left",
]
OCTANT_INDEX = {o: i for i, o in enumerate(OCTANTS)}
COLORS = ["black", "white", "gray", "red", "brown", "orange", "beige", "yellow", "green", "blue", "purple"]


# Secondary metric only: ScanNet names some held-out objects differently (it says "couch", not "sofa").
LABEL_SYNONYMS = [
    {"sofa", "couch"}, {"staircase", "stairs", "stair"}, {"television", "tv"}, {"computer monitor", "monitor"},
    {"potted plant", "plant"}, {"chandelier", "ceiling lamp", "ceiling light"}, {"curtain", "curtains"},
    {"trash can", "trash bin", "garbage bin"}, {"refrigerator", "fridge"},
]


def label_synonyms(label: str) -> set[str]:
    return next((g for g in LABEL_SYNONYMS if label in g), {label})


def enforce_zero_api(renders_2d_count: int = 0, use_2d_fusion: bool = False) -> dict[str, Any]:
    os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("OPENAI_API_KEY", None)
    forbidden = ("gsplat", "openai", "google.genai", "anthropic", "rerun")
    loaded = [m for m in forbidden if m in sys.modules]
    assert not loaded, f"Forbidden module loaded during zero-API/zero-render eval: {loaded}"
    assert use_2d_fusion or renders_2d_count == 0, "Pure-3D mode must use zero 2D renders"
    return {
        "use_2d_crop_fusion": use_2d_fusion,
        "api_keys_cleared": True,
        "forbidden_modules_loaded": loaded,
        "openrouter_api_calls": 0,
        "gemini_api_calls": 0,
        "renders_2d_count": renders_2d_count,
    }


def extract_octant(text: str) -> str | None:
    low = text.lower()
    for o in sorted(OCTANTS, key=len, reverse=True):
        if o in low:
            return o
    return None


def extract_bearing_deg(text: str) -> float | None:
    m = re.search(r"bearing\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\s*(?:deg|°)?", text, re.I)
    if m:
        return float(m.group(1))
    m2 = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:deg|°)", text, re.I)
    if m2:
        return float(m2.group(1))
    return None


def extract_distance(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*units?", text, re.I)
    if m:
        return float(m.group(1))
    m2 = re.search(r"distance[^0-9]{0,40}(\d+\.\d+)", text, re.I)
    if m2:
        return float(m2.group(1))
    m3 = re.search(r"is\s+(\d+\.\d+)", text, re.I)
    if m3:
        return float(m3.group(1))
    return None


def extract_target_obj_id(text: str, exclude_ids: set[int] | None = None) -> int | None:
    excl = exclude_ids or set()
    for pat in (
        r"(?:closest|closer)[^\[\n]{0,40}\[(\d+)\]",
        r"is\s+\[(\d+)\]",
        r"^\[(\d+)\]",
    ):
        m = re.search(pat, text.strip(), re.I)
        if m:
            val = int(m.group(1))
            if val not in excl:
                return val
    ids = [int(x) for x in re.findall(r"\[(\d+)\]", text)]
    for val in ids:
        if val not in excl:
            return val
    return ids[0] if ids else None


def score_prediction(row: dict[str, Any], pred: str) -> dict[str, Any]:
    task = row["task"]
    meta = row["meta"]
    q_low = row["question"].lower()
    p_low = pred.lower()

    if task == "grounding":
        is_rev = "which object id" in q_low
        gt_id = int(meta["obj_id"])
        gt_lbl = str(meta["label"]).lower()
        pred_id = extract_target_obj_id(pred)
        id_ok = (pred_id == gt_id)
        lbl_ok = (gt_lbl in p_low) or any(tok in p_low for tok in gt_lbl.split() if len(tok) >= 4)
        ok = id_ok if is_rev else lbl_ok
        strict_ok = id_ok if is_rev else (gt_lbl in p_low)
        return {"correct": bool(ok), "strict_correct": bool(strict_ok),
                "synonym_correct": bool(id_ok if is_rev else any(re.search(rf"\b{re.escape(a)}\b", p_low) for a in label_synonyms(gt_lbl))),
                "subtask": "rev_id" if is_rev else "fwd_label"}

    if task == "distance":
        gt_norm = float(meta["distance"])
        s_scale = float(meta.get("scene_scale", 1.0))
        gt_raw = float(meta.get("raw_distance", gt_norm * s_scale))
        pr_norm = extract_distance(pred)
        if pr_norm is None:
            return {
                "parsed": False,
                "norm_abs_err": None,
                "norm_within_0_25": False,
                "raw_abs_err": None,
                "raw_within_0_5": False,
                "raw_within_1_0": False,
            }
        pr_raw = pr_norm * s_scale
        n_ae = abs(pr_norm - gt_norm)
        r_ae = abs(pr_raw - gt_raw)
        return {
            "parsed": True,
            "pred_norm": round(pr_norm, 4),
            "gt_norm": round(gt_norm, 4),
            "norm_abs_err": round(n_ae, 4),
            "norm_within_0_25": n_ae <= 0.25,
            "pred_raw": round(pr_raw, 4),
            "gt_raw": round(gt_raw, 4),
            "raw_abs_err": round(r_ae, 4),
            "raw_within_0_5": r_ae <= 0.5,
            "raw_within_1_0": r_ae <= 1.0,
            "scene_scale": round(s_scale, 5),
        }

    if task == "nearest":
        gt_t = int(meta["target_id"])
        q_id = int(meta["query_id"])
        pr_t = extract_target_obj_id(pred, exclude_ids={q_id})
        return {"correct": pr_t == gt_t, "pred_id": pr_t, "gt_id": gt_t}

    if task == "perspective":
        gt_o = str(meta["octant"]).lower()
        pr_o = extract_octant(pred)
        exact = (pr_o == gt_o)
        adj = False
        if pr_o is not None and gt_o in OCTANT_INDEX:
            d_oct = abs(OCTANT_INDEX[pr_o] - OCTANT_INDEX[gt_o])
            d_oct = min(d_oct, 8 - d_oct)
            adj = (d_oct <= 1)
        gt_b = float(meta["bearing_deg"])
        pr_b = extract_bearing_deg(pred)
        b_err = None
        if pr_b is not None:
            diff = abs(pr_b - gt_b) % 360.0
            b_err = min(diff, 360.0 - diff)
        return {"correct": exact, "adjacent_correct": adj, "parsed": pr_o is not None, "bearing_err": b_err, "pred_oct": pr_o, "gt_oct": gt_o}

    if task == "color":
        gt_c = str(meta["color"]).lower()
        pr_c = next((c for c in COLORS if re.search(rf"\b{c}\b", p_low)), None)
        return {"correct": pr_c == gt_c, "pred_color": pr_c, "gt_color": gt_c}

    if task == "ripeness":
        if "ripeness" in meta:
            gt_r = str(meta["ripeness"]).lower()
            pr_r = next((rv for rv in ("unripe", "turning", "ripe") if re.search(rf"\b{rv}\b", p_low)), None)
            return {"correct": pr_r == gt_r, "pred_rip": pr_r, "gt_rip": gt_r}
        return {"correct": False}

    return {}


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_t[r["task"]].append(r["score"])

    out: dict[str, Any] = {"n_total": len(results)}
    if "grounding" in by_t:
        g = by_t["grounding"]
        fwd = [x for x in g if x.get("subtask") == "fwd_label"]
        rev = [x for x in g if x.get("subtask") == "rev_id"]
        out["grounding_n"] = len(g)
        out["grounding_acc"] = round(sum(x["correct"] for x in g) / len(g), 4)
        out["grounding_synonym_acc"] = round(sum(x["synonym_correct"] for x in g) / len(g), 4)
        out["grounding_strict_acc"] = round(sum(x["strict_correct"] for x in g) / len(g), 4)
        out["grounding_fwd_acc"] = round(sum(x["correct"] for x in fwd) / len(fwd), 4) if fwd else None
        out["grounding_rev_acc"] = round(sum(x["correct"] for x in rev) / len(rev), 4) if rev else None
    if "distance" in by_t:
        d = by_t["distance"]
        parsed = [x for x in d if x["parsed"]]
        out["distance_n"] = len(d)
        out["distance_parse_rate"] = round(len(parsed) / len(d), 4)
        out["distance_norm_mae"] = round(sum(x["norm_abs_err"] for x in parsed) / len(parsed), 4) if parsed else None
        out["distance_norm_within_0_25_acc"] = round(sum(x["norm_within_0_25"] for x in d) / len(d), 4)
        out["distance_mae"] = round(sum(x["raw_abs_err"] for x in parsed) / len(parsed), 4) if parsed else None
        out["distance_within_0_5_acc"] = round(sum(x["raw_within_0_5"] for x in d) / len(d), 4)
        out["distance_within_1_0_acc"] = round(sum(x["raw_within_1_0"] for x in d) / len(d), 4)
    if "nearest" in by_t:
        nn = by_t["nearest"]
        out["nearest_n"] = len(nn)
        out["nearest_acc"] = round(sum(x["correct"] for x in nn) / len(nn), 4)
    if "perspective" in by_t:
        pv = by_t["perspective"]
        b_errs = [x["bearing_err"] for x in pv if x["bearing_err"] is not None]
        out["perspective_n"] = len(pv)
        out["perspective_parse_rate"] = round(sum(x["parsed"] for x in pv) / len(pv), 4)
        out["perspective_exact_acc"] = round(sum(x["correct"] for x in pv) / len(pv), 4)
        out["perspective_adj_acc"] = round(sum(x["adjacent_correct"] for x in pv) / len(pv), 4)
        out["perspective_bearing_mae_deg"] = round(sum(b_errs) / len(b_errs), 2) if b_errs else None
    if "color" in by_t:
        co = by_t["color"]
        out["color_n"] = len(co)
        out["color_acc"] = round(sum(x["correct"] for x in co) / len(co), 4)
    return out


def select_balanced_val(rows: list[dict[str, Any]], per_task: int = 32, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_t[r["task"]].append(r)
    chosen: list[dict[str, Any]] = []
    for t in sorted(by_t.keys()):
        pool = list(by_t[t])
        rng.shuffle(pool)
        chosen.extend(pool[:per_task])
    return chosen


def extract_appleb_clusters_3d(ply_path: str = "/content/appleB.ply") -> dict[str, Any] | None:
    if not Path(ply_path).exists():
        return None
    import numpy as np
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from native_3dgs_llm import (
        canonicalize_scene_to_z_up,
        compute_color_stats_6d,
        dominant_color_name_from_rgb,
        grade_ripeness_from_stats,
        normalize_scene_geom_6d_unit_cube,
    )

    SH_C0 = 0.28209479177387814
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)
    rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(v["opacity"], dtype=np.float32), -20, 20)))

    mask_op = op > 0.25
    raw_idx = np.nonzero(mask_op)[0]
    xyz_c, _, _ = canonicalize_scene_to_z_up(xyz[mask_op], np.array([0.0, -1.0, 0.0], dtype=np.float32))
    rgb_c = rgb[mask_op]

    r, g, b = rgb_c[:, 0], rgb_c[:, 1], rgb_c[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    d = cmax - cmin
    h = np.zeros_like(cmax)
    nz = d > 1e-6
    mr, mg, mb = nz & (cmax == r), nz & (cmax == g), nz & (cmax == b)
    h[mr] = ((g[mr] - b[mr]) / d[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / d[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / d[mb]) + 4.0
    h /= 6.0
    s = np.where(cmax > 1e-6, d / np.maximum(cmax, 1e-6), 0.0)
    apple_mask = ((h < 0.07) | (h > 0.92)) & (s > 0.35) & (cmax > 0.22) & (r > g + 0.12)
    a_pts = xyz_c[apple_mask]
    a_rgb = rgb_c[apple_mask]
    a_raw = raw_idx[apple_mask]
    if len(a_pts) < 60:
        return None
    if len(a_pts) > 8000:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(a_pts), size=8000, replace=False)
        a_pts, a_rgb, a_raw = a_pts[sel], a_rgb[sel], a_raw[sel]
    tree = cKDTree(a_pts)
    pairs = tree.query_pairs(r=0.055, output_type="ndarray")
    if len(pairs) == 0:
        return None
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(a_pts), len(a_pts)))
    n_comp, labels = connected_components(graph, directed=False)
    clusters = []
    for cid in range(n_comp):
        idx = np.where(labels == cid)[0]
        if len(idx) >= 40:
            clusters.append((len(idx), idx))
    clusters.sort(key=lambda x: x[0], reverse=True)
    clusters = clusters[:6]
    if len(clusters) < 2:
        return None

    objs = []
    raw_geoms = []
    for _, idx in clusters:
        p, c = a_pts[idx], a_rgb[idx]
        bmin, bmax = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
        ext = np.maximum(bmax - bmin, 0.02)
        cent = 0.5 * (bmin + bmax)
        raw_geoms.append(np.concatenate([cent, ext]).astype(np.float32))
        cs = compute_color_stats_6d(c)
        objs.append({
            "label": "apple",
            "pts": p,
            "rgb": c,
            "color_6d": cs,
            "color_name": dominant_color_name_from_rgb(float(cs[0]), float(cs[1]), float(cs[2])),
            "ripeness": grade_ripeness_from_stats(float(cs[3]), float(cs[4]), 0.0),
            "num_pts": int(len(idx)),
            "raw_indices": a_raw[idx],
        })
    norm_g, _, s_scale = normalize_scene_geom_6d_unit_cube(np.stack(raw_geoms, axis=0))
    for i, ob in enumerate(objs):
        ob["geom_6d"] = norm_g[i]
    return {"scene_id": "appleB_unseen", "domain": "orchard", "objects": objs, "scene_scale": float(s_scale)}


def run_eval_trained(ckpt_dir: str, dataset_dir: str, out_path: str, crop_ablation: str = "none", subdir: str = "stage2_final", max_new_tokens: int = 56) -> None:
    import numpy as np
    import torch
    from native_3dgs_llm import (
        FourierPositionalEncoder3D,
        build_scene_prefix,
        build_semantic_input,
        inject_3d_soft_tokens,
        load_uni3d_small,
        load_v3_projector,
        preprocess_object_points,
        rotate_geom_6d_z_yaw,
        setup_qwen3_4b,
    )

    ckpt_cfg = json.loads(Path(f"{ckpt_dir}/{subdir}/config.json").read_text())
    use_2d = bool(ckpt_cfg.get("use_2d_crop_fusion", False))
    assert use_2d or crop_ablation == "none", "Crop ablations only apply to fused checkpoints"
    safety = enforce_zero_api(0, use_2d)
    device = torch.device("cuda")

    apple_entry = None
    apple_raw = extract_appleb_clusters_3d("/content/appleB.ply")
    if apple_raw is not None:
        u3d, _ = load_uni3d_small(device=device)
        pcs = np.stack([preprocess_object_points(o["pts"], o["rgb"], 1024, i) for i, o in enumerate(apple_raw["objects"])], axis=0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = u3d(torch.from_numpy(pcs).to(device)).float().cpu()
        del u3d
        torch.cuda.empty_cache()
        apple_entry = {
            "uni3d": emb,
            "color_6d": torch.from_numpy(np.stack([o["color_6d"] for o in apple_raw["objects"]], axis=0)),
            "geom_6d": torch.from_numpy(np.stack([o["geom_6d"] for o in apple_raw["objects"]], axis=0)),
            "labels": [o["label"] for o in apple_raw["objects"]],
            "ripeness": [o["ripeness"] for o in apple_raw["objects"]],
            "redness": [round(float(o["color_6d"][3]), 3) for o in apple_raw["objects"]],
            "num_pts": [o["num_pts"] for o in apple_raw["objects"]],
            "scene_scale": apple_raw["scene_scale"],
        }
        if use_2d:
            apple_entry.update(torch.load(f"{dataset_dir}/appleB_crop2d.pt", map_location="cpu", weights_only=False))
        print(f"Encoded unseen appleB.ply: {len(apple_entry['labels'])} 3D clusters | scale={apple_raw['scene_scale']:.4f} | redness={apple_entry['redness']}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.time()
    s2_dir = f"{ckpt_dir}/{subdir}"
    llm, tok, sem_tok_id, pos_tok_id = setup_qwen3_4b(ckpt_cfg.get("model_id", "Qwen/Qwen3-4B"), stage=1, adapter_dir=f"{s2_dir}/lora_adapter")
    projector, cfg = load_v3_projector(s2_dir, device=device)
    proj_dtype = next(projector.parameters()).dtype
    print(f"Reloaded checkpoint from {s2_dir} | fusion_2d={use_2d} | crop_ablation={crop_ablation} | step={cfg.get('total_opt_steps')} | peak_train_vram={cfg.get('peak_vram_gb')}GB")

    if hasattr(llm, "gradient_checkpointing_disable"):
        llm.gradient_checkpointing_disable()
    llm.config.use_cache = True
    llm.eval()
    projector.eval()
    pos_enc = FourierPositionalEncoder3D().to(device)
    embed_fn = llm.get_input_embeddings()
    load_s = round(time.time() - t_load0, 1)

    packed = torch.load(f"{dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    heldout_rows = [json.loads(ln) for ln in Path(f"{dataset_dir}/test_heldout_3dgs.jsonl").read_text().splitlines() if ln.strip()]
    val_all = [json.loads(ln) for ln in Path(f"{dataset_dir}/val_scannet.jsonl").read_text().splitlines() if ln.strip()]
    val_rows = select_balanced_val(val_all, per_task=32, seed=42)
    if use_2d and crop_ablation == "zero":
        for rec in [*packed.values(), *([apple_entry] if apple_entry else [])]:
            if "crop2d" in rec:
                rec["crop2d"] = torch.zeros_like(rec["crop2d"])
    renders = 0
    if use_2d:
        renders = sum(int(packed[s]["renders_2d_count"]) for s in {r["scene_id"] for r in heldout_rows + val_rows})
        renders += int(apple_entry["renders_2d_count"]) if apple_entry else 0

    @torch.no_grad()
    def infer_one(sc: dict[str, Any], perm: list[int], yaw_deg: float, question: str, max_new_tokens: int = 56) -> tuple[str, float]:
        t0 = time.time()
        u = sc["uni3d"][perm].to(device)
        c = sc["color_6d"][perm].to(device)
        g = torch.from_numpy(rotate_geom_6d_z_yaw(sc["geom_6d"][perm].numpy(), yaw_deg)).to(device)
        crop = sc["crop2d"][perm].to(device) if use_2d else None
        sem_x = build_semantic_input(u, c, crop, use_2d).to(proj_dtype)
        pos_x = pos_enc(g).to(proj_dtype)
        s_tok, p_tok = projector(sem_x, pos_x)
        prefix = build_scene_prefix(len(perm))
        prompt = f"<|im_start|>user\n{prefix}\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        inp_emb = inject_3d_soft_tokens(ids, embed_fn(ids), [s_tok], [p_tok], sem_tok_id, pos_tok_id)
        out_ids = llm.generate(
            inputs_embeds=inp_emb,
            attention_mask=torch.ones(ids.shape, dtype=torch.long, device=device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id],
        )
        text = tok.decode(out_ids[0], skip_special_tokens=True).strip()
        dt_ms = (time.time() - t0) * 1000.0
        return text, dt_ms

    if heldout_rows:
        r0 = heldout_rows[0]
        _ = infer_one(packed[r0["scene_id"]], r0["perm"], r0["yaw_deg"], r0["question"], max_new_tokens=16)

    def eval_split(rows: list[dict[str, Any]], name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        recs, lats = [], []
        for idx, r in enumerate(rows):
            pred, ms = infer_one(packed[r["scene_id"]], r["perm"], r["yaw_deg"], r["question"], max_new_tokens)
            sc = score_prediction(r, pred)
            lats.append(ms)
            recs.append({
                "scene_id": r["scene_id"],
                "task": r["task"],
                "question": r["question"],
                "gt_answer": r["answer"],
                "pred_answer": pred,
                "meta": r["meta"],
                "score": sc,
                "latency_ms": round(ms, 1),
            })
            if (idx + 1) % 40 == 0 or (idx + 1) == len(rows):
                print(f"[{ckpt_cfg.get('version')} | {name}] {idx+1}/{len(rows)} | mean_ms={sum(lats)/len(lats):.1f}")
        metrics = aggregate_metrics(recs)
        metrics["mean_latency_ms"] = round(sum(lats) / len(lats), 1)
        metrics["median_latency_ms"] = round(sorted(lats)[len(lats) // 2], 1)
        return metrics, recs

    heldout_metrics, heldout_recs = eval_split(heldout_rows, "heldout_3dgs")
    val_metrics, val_recs = eval_split(val_rows, "val_scannet")

    apple_transcripts = []
    if apple_entry is not None:
        m = len(apple_entry["labels"])
        perm_a = list(range(m))
        for q_a in [
            "Summarize the apple ripeness counts and identify the ripest apple ID.",
            "Is apple [0] ripe, turning, or unripe?",
            f"Is apple [{m-1}] ripe, turning, or unripe?",
        ]:
            pred_a, ms_a = infer_one(apple_entry, perm_a, 0.0, q_a, max_new_tokens=48)
            apple_transcripts.append({"question": q_a, "pred_answer": pred_a, "latency_ms": round(ms_a, 1)})

    safety_post = enforce_zero_api(renders, use_2d)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    sample_tx: list[dict[str, Any]] = []
    seen_st = set()
    for r in heldout_recs:
        key = (r["scene_id"], r["task"])
        if key not in seen_st:
            seen_st.add(key)
            sample_tx.append({
                "scene_id": r["scene_id"],
                "task": r["task"],
                "question": r["question"],
                "gt_answer": r["gt_answer"],
                "pred_answer": r["pred_answer"],
                "latency_ms": r["latency_ms"],
                "score": r["score"],
            })

    payload = {
        "version": ckpt_cfg.get("version"),
        "ckpt_dir": ckpt_dir,
        "crop_ablation": crop_ablation,
        "load_time_s": load_s,
        "peak_vram_gb": peak_vram,
        "safety_pre": safety,
        "safety_post": safety_post,
        "heldout_3dgs_metrics": heldout_metrics,
        "val_scannet_metrics": val_metrics,
        "heldout_transcripts": sample_tx,
        "appleB_gt": None if apple_entry is None else {
            "n_clusters": len(apple_entry["labels"]),
            "ripeness": apple_entry["ripeness"],
            "redness": apple_entry["redness"],
            "num_pts": apple_entry["num_pts"],
            "scene_scale": round(apple_entry["scene_scale"], 4),
        },
        "appleB_transcripts": apple_transcripts,
        "records": {"heldout_3dgs": heldout_recs, "val_scannet": val_recs},
    }
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== EVAL DONE === peak_vram={peak_vram}GB | saved={out_path}")
    print("HELDOUT 3DGS:", json.dumps(heldout_metrics, indent=2))
    print("VAL SCANNET:", json.dumps(val_metrics, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="/content/checkpoints_v3_3a")
    ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
    ap.add_argument("--out", default="/content/eval_v3_3a_trained.json")
    ap.add_argument("--crop_ablation", choices=["none", "zero"], default="none", help="zero = blank the crop vector to measure how much the model relies on it")
    ap.add_argument("--subdir", default="stage2_final", help="Checkpoint folder inside --ckpt_dir")
    ap.add_argument("--max_new_tokens", type=int, default=56, help="v3.5 direction answers show their working and need about 180")
    args = ap.parse_args()
    run_eval_trained(args.ckpt_dir, args.dataset_dir, args.out, args.crop_ablation, args.subdir, args.max_new_tokens)


if __name__ == "__main__":
    main()
