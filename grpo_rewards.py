"""
grpo_rewards.py - Deterministic rewards for GRPO (v3.3B and v3.7). Pure Python: no model, no API, no human labels.

total = FORMAT_REWARD (answer has the expected structure and object IDs) + task reward
  distance     0.15 / (0.15 + error), plus 0.5 when the error is within 0.15 normalized units
  perspective  1.0 exact octant, 0.5 neighbouring octant, 0 otherwise
  nearest      1.0 correct object ID, 0 otherwise
  grounding    1.0 correct object ID or label, 0 otherwise
An answer that breaks the format scores 0 in total, so the model cannot win by listing several options.

v3.7: when the row's reference answer is in the v3.5 "steps" format, the direction answer must show its working too.
  octant       1.0 exact, 0.5 neighbouring, 0 otherwise                         (against ground truth)
  bearing      up to 0.5, fading to 0 at 46 deg of error                        (against ground truth)
  consistency  up to 0.5, set by the weakest step: does each written step follow from the one before it?
Consistency alone could be won by inventing coordinates that suit a guess. When the row carries "true_xy" (the trainer adds
it), consistency is multiplied by how close the stated coordinates are to the real ones, so invented numbers earn nothing.
"""

from __future__ import annotations

import math
import re
from typing import Any

from run_eval_v3_3a import OCTANT_INDEX, OCTANTS

GRPO_TASKS = ("distance", "perspective", "nearest", "grounding")
FORMAT_REWARD = 0.2
DIST_SCALE = 0.15
DIST_BONUS = 0.5

_LBL = r"([a-z][a-z0-9 '/&-]{0,40})"
_NUM = r"(\d+\.\d{2})"
_XYZ = r"\(-?\d+\.\d{2}, -?\d+\.\d{2}, -?\d+\.\d{2}\)"
_OCT = "|".join(sorted(OCTANTS, key=len, reverse=True))
RE_DIST = re.compile(rf"Distance from \[(\d+)\] \({_LBL}\) to \[(\d+)\] \({_LBL}\) is {_NUM} units\.")
RE_CLOSEST = re.compile(rf"The closest object to \[(\d+)\] \({_LBL}\) is \[(\d+)\] \({_LBL}\) at {_NUM} units\.")
RE_CLOSER = re.compile(rf"\[(\d+)\] \({_LBL}\) is closer to \[(\d+)\] at {_NUM} units \(vs {_NUM}\)\.")
RE_PERSP = re.compile(rf"\[(\d+)\] \({_LBL}\) is ({_OCT}) \(\d+(?::30)? o'clock, bearing [+-]\d+\.\d deg\)\.")
_XY = r"\((-?\d+\.\d{2}), (-?\d+\.\d{2})\)"
RE_STEPS = re.compile(
    rf"\[(\d+)\] at {_XY}, \[(\d+)\] at {_XY}, \[(\d+)\] at {_XY}\. "
    rf"Facing {_XY} heading (-?\d{{1,3}}) deg\. Target {_XY} heading (-?\d{{1,3}}) deg\. "
    rf"Bearing (-?\d{{1,3}}) deg, (\d{{1,2}}) o'clock: \[(\d+)\] \({_LBL}\) is ({_OCT})\.")
RE_NAME = re.compile(rf"\[(\d+)\] is an? {_LBL} at {_XYZ}\.")
RE_FIND = re.compile(rf"The {_LBL} is \[(\d+)\] at {_XYZ}\.")


BEARING_WEIGHT = 0.5
CONSISTENCY_WEIGHT = 0.5
STEP_PARTS = ("octant", "bearing", "consistency", "coords")


def angle_gap(a: float, b: float) -> float:
    """Smallest angle between two directions, in [0, 180]. 179 and -179 are 2 degrees apart."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def bearing_octant(b: float) -> str:
    """Octant of a bearing, with the same boundaries as native_3dgs_llm.compute_octant_relation_zup."""
    a = (b + 180.0) % 360.0 - 180.0
    k = math.ceil((abs(a) - 22.5) / 45.0)  # each boundary belongs to the octant nearer the front
    return OCTANTS[(k if a >= 0 else -k) % 8]


def bearing_clock(b: float) -> int:
    return int(round((b % 360.0) / 30.0)) % 12 or 12


def _fade(gap: float, tol: float, width: float) -> float:
    """1 up to tol, then a straight line down to 0 at tol + width."""
    return max(0.0, min(1.0, 1.0 - (gap - tol) / width))


def parse_steps(text: str) -> dict[str, Any] | None:
    """Read a complete worked answer. None if any step is missing, reordered, or followed by extra text."""
    m = RE_STEPS.fullmatch(text.strip())
    if not m:
        return None
    g = m.groups()
    out = {
        "ids": (int(g[0]), int(g[3]), int(g[6])),
        "xy": [(float(g[k]), float(g[k + 1])) for k in (1, 4, 7)],
        "facing_vec": (float(g[9]), float(g[10])), "facing": int(g[11]),
        "target_vec": (float(g[12]), float(g[13])), "target": int(g[14]),
        "bearing": int(g[15]), "clock": int(g[16]), "final_id": int(g[17]), "label": g[18], "octant": g[19],
    }
    in_range = all(abs(out[k]) <= 180 for k in ("facing", "target", "bearing")) and 1 <= out["clock"] <= 12
    return out if in_range else None


def step_checks(p: dict[str, Any]) -> dict[str, float]:
    """Score every step against the model's own previous step (1 = follows, 0 = does not). Ground truth is not used.

    Correct answers are written with rounded numbers, so each check allows exactly what rounding can cause: 0.005 per
    coordinate can turn a short arrow by a lot, and a whole-degree bearing can sit on either side of a boundary.
    """
    obs, face, tgt = p["xy"]
    near = [p["bearing"] + d for d in (-0.55, 0.0, 0.55)]
    out = {}
    for name, end in (("facing", face), ("target", tgt)):
        v = p[f"{name}_vec"]
        gap = max(abs(v[k] - (end[k] - obs[k])) for k in (0, 1))
        out[f"{name}_offset"] = _fade(gap, 0.006, 0.1)
        size = math.hypot(*v)
        slack = math.degrees(math.asin(0.01415 / size)) if size > 0.01415 else 180.0
        out[f"{name}_heading"] = _fade(angle_gap(p[name], math.degrees(math.atan2(v[1], v[0]))), 1.1 + slack, 20.0)
    out["subtraction"] = _fade(angle_gap(p["facing"] - p["target"], p["bearing"]), 1.0, 20.0)
    out["clock"] = float(p["clock"] in {bearing_clock(b) for b in near})
    out["octant"] = float(p["octant"] in {bearing_octant(b) for b in near})
    return out


def score_steps(meta: dict[str, Any], text: str, true_xy: Any = None) -> dict[str, float] | None:
    """Reward parts for a worked direction answer, each in [0, 1]. None if the format or the object IDs are wrong."""
    p = parse_steps(text)
    if p is None or p["ids"] != (meta["obs"], meta["face"], meta["tgt"]) or p["final_id"] != meta["tgt"]:
        return None
    d = abs(OCTANT_INDEX[p["octant"]] - OCTANT_INDEX[meta["octant"]])
    coords = 1.0
    if true_xy is not None:
        worst = max(math.dist(xy, [float(c) for c in true_xy[i]][:2]) for i, xy in zip(p["ids"], p["xy"]))
        coords = _fade(worst, 0.03, 0.3)
    return {
        "octant": {0: 1.0, 1: 0.5}.get(min(d, 8 - d), 0.0),
        "bearing": _fade(angle_gap(p["bearing"], float(meta["bearing_deg"])), 1.0, 45.0),
        "consistency": coords * min(step_checks(p).values()),
        "coords": coords,
    }


def score_answer(row: dict[str, Any], text: str, finished: bool = True) -> dict[str, float]:
    """Return {'total', 'format', 'task'} for one generated answer, plus STEP_PARTS for a worked direction answer.

    finished=False means the answer hit the length cap.
    """
    task, meta, t = row["task"], row["meta"], text.strip()
    zero = {"total": 0.0, "format": 0.0, "task": 0.0}
    if not finished:
        return zero
    r, parts = 0.0, {}
    if task == "distance":
        m = RE_DIST.fullmatch(t)
        if not m or (int(m[1]), int(m[3])) != (meta["i"], meta["j"]):
            return zero
        err = abs(float(m[5]) - float(meta["distance"]))
        r = DIST_SCALE / (DIST_SCALE + err) + (DIST_BONUS if err <= DIST_SCALE else 0.0)
    elif task == "nearest":
        asked = [int(x) for x in re.findall(r"\[(\d+)\]", row["question"])]
        if "closest" in row["question"]:
            m = RE_CLOSEST.fullmatch(t)
            if not m or int(m[1]) != asked[0] or int(m[3]) == asked[0]:
                return zero
            pick = int(m[3])
        else:
            m = RE_CLOSER.fullmatch(t)
            if not m or int(m[3]) != asked[0] or int(m[1]) not in asked[1:]:
                return zero
            pick = int(m[1])
        r = float(pick == int(meta["target_id"]))
    elif task == "perspective" and RE_STEPS.fullmatch(row.get("answer", "")):  # this model was taught to show its working
        parts = score_steps(meta, t, row.get("true_xy"))
        if parts is None:
            return zero
        r = parts["octant"] + BEARING_WEIGHT * parts["bearing"] + CONSISTENCY_WEIGHT * parts["consistency"]
    elif task == "perspective":
        m = RE_PERSP.fullmatch(t)
        if not m or int(m[1]) != meta["tgt"]:
            return zero
        d = abs(OCTANT_INDEX[m[3]] - OCTANT_INDEX[meta["octant"]])
        r = {0: 1.0, 1: 0.5}.get(min(d, 8 - d), 0.0)
    elif task == "grounding":
        if "Which object ID" in row["question"]:
            m = RE_FIND.fullmatch(t)
            if not m or m[1] != meta["label"]:
                return zero
            r = float(int(m[2]) == int(meta["obj_id"]))
        else:
            m = RE_NAME.fullmatch(t)
            if not m or int(m[1]) != int(meta["obj_id"]):
                return zero
            r = float(m[2] == meta["label"])
    else:
        raise ValueError(f"No reward defined for task {task}")
    return {"total": FORMAT_REWARD + r, "format": FORMAT_REWARD, "task": r, **parts}


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float]:
    """GRPO advantage: how far each answer is above its own group's average, in standard deviations."""
    mu = sum(rewards) / len(rewards)
    sd = (sum((x - mu) ** 2 for x in rewards) / max(1, len(rewards) - 1)) ** 0.5
    return [0.0] * len(rewards) if sd < eps else [(x - mu) / (sd + eps) for x in rewards]


def is_ambiguous(row: dict[str, Any], labels: list[str]) -> bool:
    """'Which object ID is the chair?' has no single right answer when the scene holds several chairs."""
    return row["task"] == "grounding" and "Which object ID" in row["question"] and labels.count(row["meta"]["label"]) > 1
