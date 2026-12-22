"""
probe_height_v3_6.py - Are the held-out distance errors in the position tokens or in the LLM? Decodes every held-out object's
coordinates from <|obj_pos|> with the training-only coordinate head, and lists how common such heights are in training rooms.
"""
import argparse, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import CoordinateRecoveryHead, FourierPositionalEncoder3D, load_v3_projector
from run_train_v3_3a import Native3DQADataset

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--dataset_dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
cfg = json.loads(Path(f"{a.ckpt}/config.json").read_text())
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cfg["model_id"])
proj, _ = load_v3_projector(a.ckpt, device=torch.device("cpu")); proj.eval().float(); enc = FourierPositionalEncoder3D()
head = CoordinateRecoveryHead(cfg["d_llm"], cfg["coord_head"], cfg["coord_gain"]); head.load_state_dict(torch.load(f"{a.ckpt}/coord_head.pt", weights_only=True, map_location="cpu"))
packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
res = {}
with torch.no_grad():
    for name, fn in (("train", "stage2_train.jsonl"), ("val_scannet", "val_scannet.jsonl"), ("heldout_3dgs", "test_heldout_3dgs.jsonl")):
        ds = Native3DQADataset(f"{a.dataset_dir}/{fn}", packed, tok, use_2d_fusion=True); seen, rows = set(), []
        for r in ds.rows:
            if r["scene_id"] not in seen:
                seen.add(r["scene_id"]); rows.append(r)
        ds.rows, true, dec = rows, [], []
        for i in range(len(rows)):
            _, _, sem, geo = ds[i]; _, p = proj(sem.float(), enc(geo.float())); true.append(geo[:, :3].float()); dec.append(head(p)[:, :3])
        t, d = torch.cat(true), torch.cat(dec); z = t[:, 2]
        res[name] = {"objects": len(t), "token_mae_xyz": [round(float(v), 4) for v in (t - d).abs().mean(0)], "z_percentiles_0_1_5_50_95_99_100": [round(float(torch.quantile(z, q)), 3) for q in (0, .01, .05, .5, .95, .99, 1)],
                     "share_z_below_-0.5": round(float((z < -0.5).float().mean()), 5), "share_z_below_-0.8": round(float((z < -0.8).float().mean()), 5)}
        if name == "heldout_3dgs":
            res[name]["per_object"] = [{"scene": r["scene_id"], "true": [round(x, 2) for x in u.tolist()], "decoded_from_token": [round(x, 2) for x in v.tolist()]} for r, tt, dd in zip(rows, true, dec) for u, v in zip(tt, dd)]
Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res)); print("PROBE_DONE")
