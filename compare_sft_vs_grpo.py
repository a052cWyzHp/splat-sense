"""
compare_sft_vs_grpo.py - Phase 3.3B: SFT (v3.3A) vs. SFT+GRPO (v3.3B) on the same locked questions.

Reuses the paired tests, table, and chart from compare_v3_2_v3_3a.py. Inside those helpers the first model is
keyed "v3_2" and the second "v3_3a"; the output JSON renames them to "sft" and "grpo".
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from compare_v3_2_v3_3a import SPLITS, chart, compare, pred_spread, table

NAMES = ("SFT (v3.3A)", "SFT + GRPO (v3.3B)")
RENAME = {"v3_2": "sft", "v3_3a": "grpo", "ci_v3_2": "ci_sft", "ci_v3_3a": "ci_grpo"}


def rename(o, m=RENAME):
    return {m.get(k, k): rename(v, m) for k, v in o.items()} if isinstance(o, dict) else o


def guess_check(recs: list[dict]) -> dict:
    """Does each distance answer belong to its question? If shuffling the answers costs nothing, they are guesses."""
    d = [(r["score"]["pred_norm"], r["score"]["gt_norm"]) for r in recs if r["task"] == "distance" and r["score"].get("parsed")]
    p, g = np.array(d).T
    rng = np.random.default_rng(0)
    return {"pred_mean": round(float(p.mean()), 3), "gt_mean": round(float(g.mean()), 3), "mae": round(float(abs(p - g).mean()), 4),
            "mae_answers_shuffled": round(float(np.mean([abs(rng.permutation(p) - g).mean() for _ in range(2000)])), 4),
            "mae_constant_at_pred_mean": round(float(abs(p.mean() - g).mean()), 4)}


def octant_mix(recs: list[dict]) -> dict:
    return dict(Counter(str(r["score"]["pred_oct"]) for r in recs if r["task"] == "perspective").most_common())


def draw(res: dict, path: str) -> None:
    back = {v: k for k, v in RENAME.items()}
    chart(rename(res["comparison_sft_vs_grpo"], back), rename(res["token_usage_diagnostic"], back), path, NAMES, ("#f47230", res["chart_color"]),
          "Splat-Sense: supervised training vs. supervised + GRPO", res["chart_note"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="/content/eval_v3_3a_trained.json")
    ap.add_argument("--grpo", default="/content/eval_v3_3b.json")
    ap.add_argument("--sft_diag", default="/content/diag_v3_3a.json")
    ap.add_argument("--grpo_diag", default="/content/diag_v3_3b.json")
    ap.add_argument("--grpo_config", default="/content/checkpoints_v3_3b/stage3_grpo/config.json")
    ap.add_argument("--gpu_test", default="/content/v3_3b_gpu_unit_test.json")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="/content/v3_3b_eval_results.json")
    ap.add_argument("--redraw_from", default="", help="Only redraw the chart from an existing results JSON")
    ap.add_argument("--chart", default="results/v3_3b_comparison.jpg")
    a = ap.parse_args()
    rd = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    if a.redraw_from:
        return draw(rd(a.redraw_from), a.chart)
    s, g = rd(a.sft), rd(a.grpo)
    cmp = {sp: compare(s["records"][sp], g["records"][sp]) for sp in SPLITS}
    slim = lambda e: {k: v for k, v in e.items() if k != "records"}
    out = {
        "sft": slim(s), "grpo": slim(g), "comparison_sft_vs_grpo": rename(cmp),
        "distance_prediction_spread": {sp: {"sft": pred_spread(s["records"][sp]), "grpo": pred_spread(g["records"][sp])} for sp in SPLITS},
        "distance_guess_check": {sp: {"sft": guess_check(s["records"][sp]), "grpo": guess_check(g["records"][sp])} for sp in SPLITS},
        "octant_answers": {sp: {"sft": octant_mix(s["records"][sp]), "grpo": octant_mix(g["records"][sp])} for sp in SPLITS},
        "answers_changed": {sp: sum(x["pred_answer"] != y["pred_answer"] for x, y in zip(s["records"][sp], g["records"][sp])) for sp in SPLITS},
        "token_usage_diagnostic": {"sft": rd(a.sft_diag), "grpo": rd(a.grpo_diag)}, "grpo_training": rd(a.grpo_config), "gpu_unit_test": rd(a.gpu_test),
        "chart_color": "#00b894", "chart_note": a.note,
        "per_question": {sp: [{"scene_id": x["scene_id"], "task": x["task"], "question": x["question"], "gt": x["gt_answer"], "sft": x["pred_answer"], "grpo": y["pred_answer"]}
                              for x, y in zip(s["records"][sp], g["records"][sp])] for sp in SPLITS},
    }
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(table(cmp, NAMES))
    for k in ("distance_guess_check", "distance_prediction_spread", "octant_answers", "answers_changed", "token_usage_diagnostic"):
        print(k, json.dumps(out[k]))
    print("SAFETY", json.dumps(g["safety_post"]), "| appleB", json.dumps(g["appleB_transcripts"]), "\n=== COMPARISON DONE ===")


if __name__ == "__main__":
    main()
