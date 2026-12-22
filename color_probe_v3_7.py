"""
color_probe_v3_7.py - Follow-up after color_test_v3_7.py ruled out crops and augmentation. Decided after seeing those results.

  trained   up to 600 color questions the model was trained on. A low score means color was never learned, not just not transferred.
  swapped   the new_train questions, but every object gets another object's color numbers (same room; shape and crop stay its own).
            follows_numbers = answers matching the swapped-in color; keeps_own = answers matching the object's real color.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_test_v3_7 import answer, build_questions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--dataset_dir", required=True); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--n", type=int, default=600); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    seen, trained = set(), []
    for ln in Path(f"{a.dataset_dir}/stage2_train.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["task"] == "color" and packed[r["scene_id"]]["domain"] == "indoor" and (k := (r["scene_id"], r["perm"][r["meta"]["obj_id"]])) not in seen:
            seen.add(k); trained.append({**r, "yaw_deg": 0.0})
    rng = random.Random(0); trained = rng.sample(trained, min(a.n, len(trained)))
    mixed = {}
    for s, sc in packed.items():
        p = list(range(len(sc["labels"]))); rng.shuffle(p); mixed[s] = {**sc, "color_6d": sc["color_6d"][p], "color_names": [sc["color_names"][i] for i in p]}
    swapped = []
    for r in build_questions(packed, a.dataset_dir)["new_train"]:
        new = mixed[r["scene_id"]]["color_names"][r["perm"][r["meta"]["obj_id"]]]
        if new != r["meta"]["color"]:
            swapped.append({**r, "meta": {**r["meta"], "color": new, "own": r["meta"]["color"]}})
    swapped = rng.sample(swapped, min(a.n, len(swapped)))
    out = {}
    for item in a.ckpts:
        name, path = item.split("=", 1)
        t, s = answer(path, {"trained": trained}, packed, a.bs)["trained"], answer(path, {"swapped": swapped}, mixed, a.bs)["swapped"]
        out[name] = {"trained": {"n": t["n"], "accuracy": t["accuracy"]}, "swapped": {"n": s["n"], "follows_numbers": s["accuracy"], "keeps_own": round(sum(q["pred"] == r["meta"]["own"] for q, r in zip(s["records"], swapped)) / len(swapped), 4)}}
        Path(a.out).write_text(json.dumps(out, indent=1)); print(name, out[name], flush=True)
    print("PROBE_DONE")


if __name__ == "__main__":
    main()
