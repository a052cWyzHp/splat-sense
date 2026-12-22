"""
grpo_rewards.py - Deterministic rewards for Phase 3.3B GRPO. Pure Python: no model, no API, no human labels.

total = FORMAT_REWARD (answer has the expected structure and object IDs) + task reward
  distance     0.15 / (0.15 + error), plus 0.5 when the error is within 0.15 normalized units
  perspective  1.0 exact octant, 0.5 neighbouring octant, 0 otherwise
  nearest      1.0 correct object ID, 0 otherwise
  grounding    1.0 correct object ID or label, 0 otherwise
An answer that breaks the format scores 0 in total, so the model cannot win by listing several options.
"""

from __future__ import annotations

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
RE_NAME = re.compile(rf"\[(\d+)\] is an? {_LBL} at {_XYZ}\.")
RE_FIND = re.compile(rf"The {_LBL} is \[(\d+)\] at {_XYZ}\.")


def score_answer(row: dict[str, Any], text: str, finished: bool = True) -> dict[str, float]:
    """Return {'total', 'format', 'task'} for one generated answer. finished=False means it hit the length cap."""
    task, meta, t = row["task"], row["meta"], text.strip()
    zero = {"total": 0.0, "format": 0.0, "task": 0.0}
    if not finished:
        return zero
    r = 0.0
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
    return {"total": FORMAT_REWARD + r, "format": FORMAT_REWARD, "task": r}


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float]:
    """GRPO advantage: how far each answer is above its own group's average, in standard deviations."""
    mu = sum(rewards) / len(rewards)
    sd = (sum((x - mu) ** 2 for x in rewards) / max(1, len(rewards) - 1)) ** 0.5
    return [0.0] * len(rewards) if sd < eps else [(x - mu) / (sd + eps) for x in rewards]


def is_ambiguous(row: dict[str, Any], labels: list[str]) -> bool:
    """'Which object ID is the chair?' has no single right answer when the scene holds several chairs."""
    return row["task"] == "grounding" and "Which object ID" in row["question"] and labels.count(row["meta"]["label"]) > 1
