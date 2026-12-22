"""
color_compare_v3_7.py - Applies the rule fixed in color_test_v3_7.py: are the 2D crops or the point augmentation behind the color drop?
Merges the per-model color scores, runs the paired tests, and compares the new 0.6B runs with v3.5 on the usual 240 questions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_sft_vs_grpo import rename
from compare_v3_2_v3_3a import SPLITS, compare, mcnemar, table, wilson

BOTH_INPUTS_06B = ("v3_3c", "v3_4", "v3_5")  # crops and augmentation, 0.6B: shows the run-to-run spread
PAIRS = {"crops": ("v3_5", "no_crop"), "augmentation": ("no_crop", "no_crop_no_aug")}
EXTRA = {"both (0.6B)": ("v3_5", "no_crop_no_aug"), "v3.2 -> v3.3A (4B)": ("v3_2", "v3_3a"), "v3.2 -> v3.6 (4B)": ("v3_2", "v3_6")}


def paired(res: dict, old: str, new: str, split: str) -> dict:
    a, b = ([r["ok"] for r in res[k][split]["records"]] for k in (old, new))
    assert [r["gt"] for r in res[old][split]["records"]] == [r["gt"] for r in res[new][split]["records"]]
    g, l, p = mcnemar(a, b)
    return {"from": old, "to": new, "n": len(a), "old": round(sum(a) / len(a), 4), "new": round(sum(b) / len(b), 4), "gain": round((sum(b) - sum(a)) / len(a), 4), "fixed": g, "broken": l, "p": p}


def verdicts(res: dict) -> dict:
    top = max(res[k]["new_train"]["accuracy"] for k in BOTH_INPUTS_06B)
    out = {}
    for cause, (old, new) in PAIRS.items():
        t = paired(res, old, new, "new_train")
        rules = {"gain_at_least_5_points_and_significant": t["gain"] >= 0.05 and t["p"] < 0.05, "above_all_earlier_06b_models": res[new]["new_train"]["accuracy"] > top}
        out[cause] = {**t, "bar": top, **rules, "is_a_cause": all(rules.values()), "val": paired(res, old, new, "val")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", default="results/v3_7_color_results.json")
    a = ap.parse_args(); rd = lambda n: json.loads((Path(a.dir) / n).read_text(encoding="utf-8"))
    res = {k: v for f in ("color_old.json", "color_no_crop.json", "color_no_crop_no_aug.json") for k, v in rd(f).items()}
    base, cmps = rd("eval_v3_5.json"), {}
    for n in ("no_crop", "no_crop_no_aug"):
        e = rd(f"eval_{n}.json"); assert e["safety_post"]["openrouter_api_calls"] == e["safety_post"]["gemini_api_calls"] == e["safety_post"]["renders_2d_count"] == 0
        c = {sp: compare(base["records"][sp], e["records"][sp]) for sp in SPLITS}
        print(f"\n### v3.5 vs. {n}", table(c, ("v3.5", n)))
        cmps[n] = rename(c, {"v3_2": "v3_5", "v3_3a": n, "ci_v3_2": "ci_v3_5", "ci_v3_3a": "ci_" + n})
    slim = lambda v: {x: y for x, y in v.items() if x != "records"}
    out = {"verdicts": verdicts(res), "other_pairs": {k: {sp: paired(res, *p, sp) for sp in ("new_train", "val")} for k, p in EXTRA.items()},
           "models": {k: {x: ({**slim(y), "ci95": wilson(sum(r["ok"] for r in y["records"]), y["n"])} if x in ("new_train", "val") else y) for x, y in v.items()} for k, v in res.items()},
           "locked_240_vs_v3_5": cmps}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("verdicts", "other_pairs")}, indent=1))
    print({k: (v["new_train"]["accuracy"], v["val"]["accuracy"], v["token_check_val"]) for k, v in out["models"].items()})


if __name__ == "__main__":
    main()
