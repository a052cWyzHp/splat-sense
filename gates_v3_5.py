"""
gates_v3_5.py - The three v3.4 gates, unchanged, plus two stricter checks. Fixed before v3.5 was trained.

Why stricter: v3.5 direction answers contain coordinates, so swapping positions raises their loss almost by construction,
and varied but random directions would satisfy the original collapse rule.

1b. Token swap without direction questions: the increase on all other questions beats v3.3C on those same questions, both splits.
2b. Real directions: exact accuracy beats the same answers dealt to random questions (p < 0.05), both splits.
"""

from __future__ import annotations

import numpy as np

from gates_v3_4 import SPLITS, all_gates


def swap_without_direction(diag: dict, ref_diag: dict) -> dict:
    out, rng = {}, np.random.default_rng(0)
    for sp in SPLITS:
        d = {}
        for k, src in (("new", diag), ("ref", ref_diag)):
            q = src["per_question"][sp]
            keep = np.array(q["task"]) != "perspective"
            d[k] = (np.array(q["pos_scrambled"]) - np.array(q["normal"]))[keep]
        x = d["new"]; ci = np.percentile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), [2.5, 97.5])
        bar = float(d["ref"].mean())
        out[sp] = {"n": len(x), "increase": round(float(x.mean()), 4), "ci95": [round(float(c), 4) for c in ci], "to_beat": round(bar, 4), "pass": bool(x.mean() > bar and ci[0] > 0)}
    return {"splits": out, "pass": all(v["pass"] for v in out.values())}


def v3_5_gates(records: dict, diag: dict, ref_diag: dict) -> dict:
    g = all_gates(records, diag)
    real = {sp: {"exact": v["exact"], "p": v["p_better_than_shuffled"], "pass": v["p_better_than_shuffled"] < 0.05} for sp, v in g["direction_collapse"]["splits"].items()}
    strict = {"token_swap_without_direction": swap_without_direction(diag, ref_diag), "real_directions": {"splits": real, "pass": all(v["pass"] for v in real.values())}}
    return {**g, "strict": strict, "all_pass_strict": bool(g["all_pass"] and all(v["pass"] for v in strict.values()))}
