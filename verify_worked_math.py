"""
verify_worked_math.py - Why did each worked direction answer (v3.5 / v3.6 "steps" format) go wrong?

Reads an evaluation JSON and never changes it. Needs only the Python standard library, except that --dataset_dir also needs
torch, to open scene_features.pt. No model, no GPU, no API.

  python verify_worked_math.py results/v3_5_eval_results.json
  python verify_worked_math.py /content/eval_v3_6.json --dataset_dir /content/v3_3a_dataset --out_json /content/worked_math_v3_6.json

Accepted input: "per_question" (committed result files) or "records" (run_eval_v3_3a.py and speed_v3_6.py output).

Every answer gets exactly one bucket. The first rule that matches wins:
   1. format_or_parse_error   a step is missing, cut off, or malformed (see "detail")
   2. label_or_id_mismatch    the steps or the final sentence are about other object IDs than the question
   3. exact_correct           the direction word is right
      -- from here on the direction word is wrong --
   4. tiny_baseline_miss      observer and facing/target object are under 0.05 apart in the floor plan
   5. the first written step that does not follow from the one before it:
      vector_offset_error, heading_atan2_error, bearing_sub_error, clock_lookup_error, octant_lookup_error
   6. boundary_rounding_miss  all steps hold, the answer is the direction next door, the true or the predicted bearing is
                              within 8 deg of the line between the two, and the bearing is at most 16 deg off
   7. coord_error             all steps hold, so the stated coordinates must be wrong. "detail" says whether that was
                              measured against the true positions or only inferred.

A wrong object *name* ("window" for "air conditioner") does not set the bucket, because it does not affect the geometry. It is
counted separately as "wrong name". So are right answers with a broken step, which are lucky rather than reasoned.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from run_eval_v3_3a import OCTANT_INDEX, OCTANTS, extract_bearing_deg, extract_octant

BUCKETS = (
    "exact_correct", "boundary_rounding_miss", "tiny_baseline_miss", "coord_error", "vector_offset_error", "heading_atan2_error",
    "bearing_sub_error", "clock_lookup_error", "octant_lookup_error", "label_or_id_mismatch", "format_or_parse_error",
)
STEP_BUCKETS = ("vector_offset_error", "heading_atan2_error", "bearing_sub_error", "clock_lookup_error", "octant_lookup_error")  # in writing order
SPLIT_NAMES = {"val_scannet": "ScanNet val", "heldout_3dgs": "Held-out 3DGS"}

BOUNDARY_DEG = 8.0     # the limit used in iteration3_5_report.md
TINY_BASELINE = 0.05   # normalized units
COORD_TOL = 0.05       # normalized units; v3.5's typical coordinate error is 0.02
OFFSET_TOL = 0.011     # one unit in the last written digit
HEADING_TOL = 2.0      # degrees, on top of what rounded coordinates can cause
SUBTRACT_TOL = 1.0     # degrees, as in dev_check_v3_5.py
ROUND_DEG = 0.55       # a whole-degree bearing can stand for anything this close

_XY = r"\((-?\d+\.\d+), (-?\d+\.\d+)\)"
_DEG = r"([+-]?\d{1,3}(?:\.\d+)?) deg"
_OCT = "|".join(sorted(OCTANTS, key=len, reverse=True))
RE_WORKED = re.compile(
    rf"\[(\d+)\] at {_XY}, \[(\d+)\] at {_XY}, \[(\d+)\] at {_XY}\. "
    rf"Facing {_XY} heading {_DEG}\. Target {_XY} heading {_DEG}\. "
    rf"Bearing {_DEG}, (\d{{1,2}}) o'clock: \[(\d+)\] \((.+?)\) is ({_OCT})\.")
RE_QUESTION = re.compile(r"stand at \[(\d+)\] facing \[(\d+)\], where is \[(\d+)\]")
RE_NAME = re.compile(rf"\[\d+\] \((.+?)\) is (?:{_OCT})")


def angle_gap(a: float, b: float) -> float:
    """Smallest angle between two directions, in [0, 180]. 179 and -179 are 2 degrees apart."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def bearing_octant(b: float) -> str:
    """Same boundaries as native_3dgs_llm.compute_octant_relation_zup (not imported: that module loads torch when it can)."""
    a = (b + 180.0) % 360.0 - 180.0
    k = math.ceil((abs(a) - 22.5) / 45.0)  # a bearing exactly on a boundary belongs to the octant nearer the front
    return OCTANTS[(k if a >= 0 else -k) % 8]


def bearing_clock(b: float) -> int:
    return int(round((b % 360.0) / 30.0)) % 12 or 12


def parse_worked(text: str) -> dict[str, Any] | None:
    """Every step of a complete worked answer, or None."""
    m = RE_WORKED.fullmatch(text.strip())
    if not m:
        return None
    g = m.groups()
    f = lambda i: float(g[i])
    return {
        "ids": (int(g[0]), int(g[3]), int(g[6])), "xy": [(f(1), f(2)), (f(4), f(5)), (f(7), f(8))],
        "facing_vec": (f(9), f(10)), "facing": f(11), "target_vec": (f(12), f(13)), "target": f(14),
        "bearing": f(15), "clock": int(g[16]), "final_id": int(g[17]), "label": g[18], "octant": g[19],
    }


def parse_failure(text: str) -> str:
    """What kind of unreadable answer is this?"""
    t = text.strip()
    if not t:
        return "empty"
    if re.match(r"\[\d+\] at ", t):
        return "malformed" if re.search(rf"\) is (?:{_OCT})\.", t) else "truncated"
    return "old_one_line_format" if RE_NAME.match(t) else "malformed"


def broken_steps(p: dict[str, Any]) -> list[str]:
    """Which written steps do not follow from the model's own previous step? Ground truth is not used."""
    obs, face, tgt = p["xy"]
    bad = set()
    for name, end in (("facing", face), ("target", tgt)):
        v = p[f"{name}_vec"]
        if max(abs(v[k] - (end[k] - obs[k])) for k in (0, 1)) > OFFSET_TOL + 1e-9:
            bad.add("vector_offset_error")
        size = math.hypot(*v)  # rounding two points to 0.01 can move the arrow's tip by up to 0.01415
        slack = math.degrees(math.asin(0.01415 / size)) if size > 0.01415 else 180.0
        if angle_gap(p[name], math.degrees(math.atan2(v[1], v[0]))) > HEADING_TOL + slack:
            bad.add("heading_atan2_error")
    if angle_gap(p["facing"] - p["target"], p["bearing"]) > SUBTRACT_TOL + 1e-9:
        bad.add("bearing_sub_error")
    near = [p["bearing"] + d for d in (-ROUND_DEG, 0.0, ROUND_DEG)]
    if p["clock"] not in {bearing_clock(b) for b in near}:
        bad.add("clock_lookup_error")
    if p["octant"] not in {bearing_octant(b) for b in near}:
        bad.add("octant_lookup_error")
    return [b for b in STEP_BUCKETS if b in bad]


def is_boundary_miss(true_oct: str, true_bearing: float, pred_oct: str, pred_bearing: float) -> bool:
    i, j = OCTANT_INDEX[true_oct], OCTANT_INDEX[pred_oct]
    if (j - i) % 8 not in (1, 7):
        return False
    line = 45.0 * i + (22.5 if (j - i) % 8 == 1 else -22.5)  # the line the answer crossed, not just any nearby line
    nearest = min(angle_gap(true_bearing, line), angle_gap(pred_bearing, line))
    return round(nearest, 6) <= BOUNDARY_DEG and round(angle_gap(true_bearing, pred_bearing), 6) <= 2 * BOUNDARY_DEG


def classify(q: dict[str, Any], true_xy: list | None = None) -> dict[str, Any]:
    """q: question, gt, pred, and optionally meta. true_xy: true positions of (observer, facing, target), if known."""
    text, meta = q["pred"], q.get("meta") or {}
    ids = tuple(meta[k] for k in ("obs", "face", "tgt")) if "obs" in meta else tuple(map(int, RE_QUESTION.search(q["question"]).groups()))
    true_oct = str(meta.get("octant") or extract_octant(q["gt"]))
    true_bearing = float(meta["bearing_deg"]) if "bearing_deg" in meta else extract_bearing_deg(q["gt"])
    out = {"bucket": None, "detail": "", "evaluator_correct": extract_octant(text) == true_oct, "true_octant": true_oct, "true_bearing": true_bearing}
    p = parse_worked(text)
    if p is None:
        return {**out, "bucket": "format_or_parse_error", "detail": parse_failure(text)}

    name = RE_NAME.search(q["gt"])
    lengths = [math.dist(p["xy"][0], p["xy"][k]) for k in (1, 2)]
    if true_xy is not None:
        lengths += [math.dist(true_xy[0], true_xy[k]) for k in (1, 2)]
    steps = broken_steps(p)
    out.update(pred_octant=p["octant"], pred_bearing=p["bearing"], bearing_err=round(angle_gap(p["bearing"], true_bearing), 1), broken_steps=steps,
               shortest_baseline=round(min(lengths), 4), wrong_name=bool(name and name.group(1).lower() != p["label"].lower()))
    if true_xy is not None:
        out["max_coord_err"] = round(max(math.dist(a, b) for a, b in zip(p["xy"], true_xy)), 4)

    if p["ids"] != ids or p["final_id"] != ids[2]:
        return {**out, "bucket": "label_or_id_mismatch", "detail": f"asked {list(ids)}, worked on {list(p['ids'])}, answered [{p['final_id']}]"}
    if p["octant"] == true_oct:
        return {**out, "bucket": "exact_correct"}
    if round(min(lengths), 6) < TINY_BASELINE:
        return {**out, "bucket": "tiny_baseline_miss"}
    if steps:
        return {**out, "bucket": steps[0]}
    if is_boundary_miss(true_oct, true_bearing, p["octant"], p["bearing"]):
        return {**out, "bucket": "boundary_rounding_miss"}
    detail = "inferred: no true positions given" if true_xy is None else "measured" if out["max_coord_err"] > COORD_TOL else "inferred: each point is within tolerance"
    return {**out, "bucket": "coord_error", "detail": detail}


def load_questions(data: dict[str, Any], key: str = "") -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Direction questions per split as {scene_id, question, gt, pred, meta}, plus the name of the answers that were read."""
    if "per_question" in data:
        rows = data["per_question"]
        names = [k for k in next(r for v in rows.values() for r in v) if k not in ("scene_id", "task", "question", "gt", "meta")]
        key = key or names[-1]  # the newest model comes last
        if key not in names:
            raise SystemExit(f"No answers named '{key}'. Available: {names}")
        pick = lambda r: {"scene_id": r["scene_id"], "question": r["question"], "gt": r["gt"], "pred": r[key], "meta": r.get("meta")}
    elif "records" in data:
        rows, key = data["records"], key or str(data.get("name") or data.get("version") or "answers")
        pick = lambda r: {"scene_id": r["scene_id"], "question": r["question"], "gt": r["gt_answer"], "pred": r["pred_answer"], "meta": r.get("meta")}
    else:
        raise SystemExit("Unknown format: expected a 'per_question' or a 'records' section")
    return {sp: [pick(r) for r in v if r["task"] == "perspective"] for sp, v in rows.items()}, key


def rotated_xy(scene: dict[str, Any], row: dict[str, Any], obj: int) -> tuple[float, float]:
    """An object's floor position as the model saw it: objects shuffled by perm, room turned by yaw_deg."""
    x, y = (float(c) for c in scene["geom_6d"][row["perm"][obj]][:2])
    a = math.radians(float(row["yaw_deg"]))
    return math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y


class TruePositions:
    """Looks up the true positions behind a question, and refuses any that do not reproduce its true bearing."""

    def __init__(self, rows: list[dict[str, Any]], scenes: dict[str, Any]):
        self.scenes, self.rows = scenes, {}
        for r in rows:
            if r["task"] == "perspective":
                self.rows.setdefault((r["scene_id"], r["question"]), []).append(r)

    @classmethod
    def from_dir(cls, path: str) -> "TruePositions":
        import torch
        d = Path(path)
        rows = [json.loads(x) for f in ("val_scannet.jsonl", "test_heldout_3dgs.jsonl") for x in (d / f).read_text(encoding="utf-8").splitlines() if x.strip()]
        return cls(rows, torch.load(d / "scene_features.pt", map_location="cpu", weights_only=False))

    def __call__(self, q: dict[str, Any]) -> list[tuple[float, float]]:
        ids = tuple(map(int, RE_QUESTION.search(q["question"]).groups()))
        want, best = extract_bearing_deg(q["gt"]), (math.inf, None)
        for r in self.rows.get((q["scene_id"], q["question"]), []):  # the same words can be asked about two different shuffles
            o, f, t = xy = [rotated_xy(self.scenes[q["scene_id"]], r, i) for i in ids]
            head = lambda p: math.degrees(math.atan2(p[1] - o[1], p[0] - o[0]))
            best = min(best, (angle_gap(head(f) - head(t), want), xy), key=lambda x: x[0])
        if best[0] > 0.6:  # stored bearings are rounded, to a whole degree in worked answers
            raise ValueError(f"The dataset does not reproduce this question, so it is probably the wrong --dataset_dir: {q['scene_id']}: {q['question']}")
        return best[1]


def analyze(data: dict[str, Any], key: str = "", positions: TruePositions | None = None) -> dict[str, Any]:
    splits, key = load_questions(data, key)
    res: dict[str, Any] = {"answers": key, "true_positions_used": positions is not None, "splits": {}, "questions": {}}
    for sp, qs in splits.items():
        recs = [{**{k: q[k] for k in ("scene_id", "question", "gt", "pred")}, **classify(q, positions(q) if positions else None)} for q in qs]
        n = Counter(r["bucket"] for r in recs)
        ok = [r for r in recs if r["bucket"] == "exact_correct"]
        res["questions"][sp] = recs
        res["splits"][sp] = {"n": len(recs), "readable": len(recs) - n["format_or_parse_error"], "buckets": {b: n[b] for b in BUCKETS}, "evaluator_correct": sum(r["evaluator_correct"] for r in recs),
                             "correct_with_broken_step": sum(bool(r["broken_steps"]) for r in ok), "wrong_name": sum(r.get("wrong_name", False) for r in recs),
                             "unreadable": dict(Counter(r["detail"] for r in recs if r["bucket"] == "format_or_parse_error"))}
    return res


def table(res: dict[str, Any]) -> str:
    sp = list(res["splits"])
    cols = [res["splits"][s] for s in sp]
    line = lambda name, v: f"| {name} | " + " | ".join(map(str, v)) + f" | {sum(v)} |"
    out = [f"Direction answers: {res['answers']} (true positions {'used' if res['true_positions_used'] else 'not given'})", "",
           "| Bucket | " + " | ".join(SPLIT_NAMES.get(s, s) for s in sp) + " | Total |", "| :--- |" + " ---: |" * (len(sp) + 1)]
    out += [line(b, [c["buckets"][b] for c in cols]) for b in BUCKETS]
    out += [line("**All questions**", [c["n"] for c in cols]), "", "Not buckets, counted separately (the last two out of readable answers):"]
    out += [f"  {name}: " + ", ".join(f"{SPLIT_NAMES.get(s, s)} {c[k]}/{c[of]}" for s, c in zip(sp, cols)) for name, k, of in (
        ("correct according to run_eval_v3_3a.py", "evaluator_correct", "n"),
        ("correct despite a broken step", "correct_with_broken_step", "readable"), ("wrong object name", "wrong_name", "readable"))]
    kinds = sum((Counter(c["unreadable"]) for c in cols), Counter())
    if kinds:
        out.append("  unreadable answers: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_json")
    ap.add_argument("--key", default="", help="Which answers to read from a 'per_question' file, e.g. v3_4 (default: the last one)")
    ap.add_argument("--dataset_dir", default="", help="Adds true object positions, so coord_error is measured instead of inferred (needs torch)")
    ap.add_argument("--out_json", default="", help="Write the per-question breakdown here")
    ap.add_argument("--show_misses", action="store_true", help="Print every answer that is not exact_correct")
    a = ap.parse_args(argv)
    if a.out_json and Path(a.out_json).resolve() == Path(a.eval_json).resolve():
        ap.error("--out_json must not overwrite the input file")
    res = analyze(json.loads(Path(a.eval_json).read_text(encoding="utf-8")), a.key, TruePositions.from_dir(a.dataset_dir) if a.dataset_dir else None)
    print(table(res))
    if a.show_misses:
        for sp, recs in res["questions"].items():
            for r in recs:
                if r["bucket"] != "exact_correct":
                    print(f"\n[{SPLIT_NAMES.get(sp, sp)}] {r['bucket']} {r['detail']}\n  Q    {r['question']}\n  TRUE {r['gt']}\n  PRED {r['pred']}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"\nSaved {a.out_json}")
    return res


if __name__ == "__main__":
    main()
