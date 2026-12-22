"""
worked_directions_v3_5.py - Rewrite direction answers so the working comes first and the direction comes last.

Plain Python on known geometry: no model writes any of this text. Questions, ground truth and all other tasks stay the same.

  old    [2] (chair) is front-left (10 o'clock, bearing -45.9 deg).
  short  [5] at (0.12, -0.40), [6] at (0.50, 0.33), [2] at (-0.31, 0.22). Bearing -63 deg, 10 o'clock: [2] (chair) is front-left.
  steps  same, with the two headings written out before the bearing:
         Facing (0.38, 0.73) heading 62 deg. Target (-0.43, 0.62) heading 125 deg. Bearing ...

Also writes dev_fresh.jsonl: new questions on training rooms, about object triples never asked in training. It is used to
choose between the two styles without touching the locked splits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from pathlib import Path

STYLES = ("short", "steps")
FILES = ("stage2_train.jsonl", "val_scannet.jsonl", "test_heldout_3dgs.jsonl")


def wrap_deg(a: int) -> int:
    """Whole degrees in (-180, 180]."""
    a = a % 360
    return a - 360 if a > 180 else a


def num(x: float) -> str:
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def worked_answer(row: dict, xy: list, style: str) -> str:
    """xy holds each object's normalized (x, y) in the frame the model sees. Height does not affect the bearing."""
    if style not in STYLES:
        raise ValueError(f"unknown style: {style}")
    m = row["meta"]
    o, f, t = m["obs"], m["face"], m["tgt"]
    old = re.match(r"^\[\d+\] \((.+)\) is .+ \((\d+ o'clock), bearing [+-][\d.]+ deg\)\.$", row["answer"])
    label, clock = old.group(1), old.group(2)
    p = {i: (round(float(xy[i][0]), 2), round(float(xy[i][1]), 2)) for i in (o, f, t)}
    bearing = wrap_deg(round(m["bearing_deg"]))
    out = ", ".join(f"[{i}] at ({num(p[i][0])}, {num(p[i][1])})" for i in (o, f, t)) + ". "
    if style == "steps":
        facing = wrap_deg(round(math.degrees(math.atan2(xy[f][1] - xy[o][1], xy[f][0] - xy[o][0]))))
        target = wrap_deg(facing - bearing)  # exact on paper: facing heading - target heading = bearing
        d = lambda i: f"({num(p[i][0] - p[o][0])}, {num(p[i][1] - p[o][1])})"
        out += f"Facing {d(f)} heading {facing} deg. Target {d(t)} heading {target} deg. "
    return out + f"Bearing {bearing} deg, {clock}: [{t}] ({label}) is {m['octant']}."


def main() -> None:
    import torch

    from build_3dgs_dataset import _make_qa_record
    from native_3dgs_llm import compute_octant_relation_zup, rotate_geom_6d_z_yaw

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/content/v3_3a_dataset")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--style", choices=STYLES, required=True)
    ap.add_argument("--n_dev", type=int, default=200, help="Fresh direction questions (plus half as many distance questions)")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in FILES and not (dst / f.name).exists():
            os.symlink(f, dst / f.name)
    packed = torch.load(src / "scene_features.pt", map_location="cpu", weights_only=False)
    geom = lambda r: rotate_geom_6d_z_yaw(packed[r["scene_id"]]["geom_6d"][r["perm"]].numpy(), r["yaw_deg"])
    read = lambda n: [json.loads(x) for x in (src / n).read_text().splitlines() if x.strip()]

    stats = {"style": a.style}
    for name in FILES:
        rows, worst, n = read(name), 0.0, 0
        for r in rows:
            if r["task"] != "perspective":
                continue
            g, m = geom(r), r["meta"]
            again = compute_octant_relation_zup(g[m["obs"], :3].tolist(), g[m["face"], :3].tolist(), g[m["tgt"], :3].tolist())
            gap = abs(again["bearing_deg"] - m["bearing_deg"]) % 360
            worst = max(worst, min(gap, 360 - gap))
            r["answer"] = worked_answer(r, g[:, :2].tolist(), a.style); n += 1
        assert worst <= 0.2, f"{name}: geometry does not reproduce the stored bearing ({worst} deg off)"
        (dst / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        stats[name] = {"rows": len(rows), "directions_rewritten": n, "worst_bearing_gap_deg": round(worst, 2)}

    train = read("stage2_train.jsonl")
    asked = {(r["scene_id"], *(r["perm"][r["meta"][k]] for k in ("obs", "face", "tgt"))) for r in train if r["task"] == "perspective"}
    pairs = {(r["scene_id"], *sorted(r["perm"][r["meta"][k]] for k in ("i", "j"))) for r in train if r["task"] == "distance"}
    yaws, rng, dev = sorted({r["yaw_deg"] for r in train}), random.Random(7), []
    scenes = sorted({r["scene_id"] for r in train if not r["scene_id"].startswith("orchard") and len(packed[r["scene_id"]]["geom_6d"]) >= 4})
    want = {"perspective": a.n_dev, "distance": a.n_dev // 2}
    while any(want.values()):
        sid, task = rng.choice(scenes), "perspective" if want["perspective"] else "distance"
        k = len(packed[sid]["geom_6d"]); perm = rng.sample(range(k), k); yaw = rng.choice(yaws)
        g = rotate_geom_6d_z_yaw(packed[sid]["geom_6d"][perm].numpy(), yaw); lb = [packed[sid]["labels"][i] for i in perm]
        o, f, t = rng.sample(range(k), 3)
        if task == "perspective":
            if (sid, perm[o], perm[f], perm[t]) in asked:
                continue
            rel = compute_octant_relation_zup(g[o, :3].tolist(), g[f, :3].tolist(), g[t, :3].tolist())
            r = _make_qa_record(sid, perm, yaw, task, f"If I stand at [{o}] facing [{f}], where is [{t}] relative to me?",
                                f"[{t}] ({lb[t]}) is {rel['octant']} ({rel['clock_direction']}, bearing {rel['bearing_deg']:+.1f} deg).",
                                {"obs": o, "face": f, "tgt": t, "octant": rel["octant"], "bearing_deg": rel["bearing_deg"]})
            r["answer"] = worked_answer(r, g[:, :2].tolist(), a.style)
        else:
            if (sid, *sorted((perm[o], perm[f]))) in pairs:
                continue
            d = float(((g[o, :3] - g[f, :3]) ** 2).sum() ** 0.5)
            r = _make_qa_record(sid, perm, yaw, task, f"What is the 3D Euclidean distance between [{o}] and [{f}]?",
                                f"Distance from [{o}] ({lb[o]}) to [{f}] ({lb[f]}) is {d:.2f} units.", {"i": o, "j": f, "distance": round(d, 4)})
        dev.append(r); want[task] -= 1
    (dst / "dev_fresh.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
    stats["dev_fresh.jsonl"] = {"rows": len(dev), "scenes": len({r["scene_id"] for r in dev})}
    (dst / "worked_directions.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1)); print("WORKED_DONE")


if __name__ == "__main__":
    main()
