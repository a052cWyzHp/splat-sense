"""
gates_v3_4.py - The three pass/fail gates for the v3.4 position-token repair. The rules were fixed before v3.4 was trained.

1. Token swap: giving objects each other's <|obj_pos|> raises the answer loss by more than v3.3C did, on both splits,
   and the 95% bootstrap interval of the increase stays above zero.
2. Direction collapse: no single direction makes up more than half of the 50 answers, and each split gets several directions.
3. Shuffled distances: the real distance answers beat the same answers dealt to random questions, on both splits (p < 0.05).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

SPLITS = ("val_scannet", "heldout_3dgs")
V33C_SWAP_INCREASE = {"val_scannet": 0.0435, "heldout_3dgs": 0.1186}


def swap_gate(diag: dict) -> dict:
    out, rng = {}, np.random.default_rng(0)
    for sp in SPLITS:
        q = diag["per_question"][sp]
        d = np.array(q["pos_scrambled"]) - np.array(q["normal"]); t = np.array(q["task"])
        ci = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
        out[sp] = {"n": len(d), "increase": round(float(d.mean()), 4), "ci95": [round(float(x), 4) for x in ci], "to_beat": V33C_SWAP_INCREASE[sp],
                   "by_task": {k: round(float(d[t == k].mean()), 4) for k in sorted(set(t))},
                   "pass": bool(d.mean() > V33C_SWAP_INCREASE[sp] and ci[0] > 0)}
    return {"splits": out, "pass": all(v["pass"] for v in out.values())}


def direction_gate(records: dict, n_perm: int = 10000) -> dict:
    out, every, rng = {}, [], np.random.default_rng(0)
    for sp in SPLITS:
        s = [r["score"] for r in records[sp] if r["task"] == "perspective"]
        pred, gt = [str(x["pred_oct"]) for x in s], np.array([x["gt_oct"] for x in s])
        every += pred
        acc = float(np.mean([x["correct"] for x in s]))
        null = np.array([(rng.permutation(pred) == gt).mean() for _ in range(n_perm)])
        out[sp] = {"n": len(s), "answers": dict(Counter(pred).most_common()), "truth": dict(Counter(gt.tolist()).most_common()),
                   "exact": round(acc, 4), "within_45": round(float(np.mean([x["adjacent_correct"] for x in s])), 4),
                   "exact_if_shuffled": round(float(null.mean()), 4), "p_better_than_shuffled": round(float((1 + (null >= acc - 1e-9).sum()) / (n_perm + 1)), 4)}
    top = Counter(every).most_common(1)[0]
    return {"splits": out, "most_common": top[0], "most_common_share": round(top[1] / len(every), 4), "answers_total": len(every),
            "pass": bool(top[1] / len(every) <= 0.5 and all(len(v["answers"]) > 1 for v in out.values()))}


def distance_gate(records: dict, n_perm: int = 10000) -> dict:
    out, rng = {}, np.random.default_rng(0)
    for sp in SPLITS:
        s = [r["score"] for r in records[sp] if r["task"] == "distance" and r["score"].get("parsed")]
        p, g = np.array([(x["pred_norm"], x["gt_norm"]) for x in s]).T
        mae = float(abs(p - g).mean()); null = np.array([abs(rng.permutation(p) - g).mean() for _ in range(n_perm)])
        pv = float((1 + (null <= mae + 1e-12).sum()) / (n_perm + 1))
        out[sp] = {"n": len(p), "mae": round(mae, 4), "mae_shuffled": round(float(null.mean()), 4), "p": round(pv, 4),
                   "corr": round(float(np.corrcoef(p, g)[0, 1]), 3) if p.std() > 0 else None,
                   "mae_best_constant": round(float(abs(np.median(g) - g).mean()), 4), "pass": bool(mae < null.mean() and pv < 0.05)}
    return {"splits": out, "pass": all(v["pass"] for v in out.values())}


def all_gates(records: dict, diag: dict) -> dict:
    g = {"token_swap": swap_gate(diag), "direction_collapse": direction_gate(records), "shuffled_distance": distance_gate(records)}
    return {**g, "all_pass": all(v["pass"] for v in g.values())}
