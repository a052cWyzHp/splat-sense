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


LABEL = {"v3_3c": "v3.3C", "v3_4": "v3.4", "v3_5": "v3.5", "no_crop": "No crops", "no_crop_no_aug": "No crops,\nno altered\ncopies", "v3_2": "v3.2", "v3_3a": "v3.3A", "v3_6": "v3.6"}


def chart(out: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, both, without, token = "#191919", "#666666", "#8a8a8a", "#7c4dff", "#00b894"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "xtick.color": ink, "ytick.color": ink2})
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), dpi=150, facecolor="white", gridspec_kw={"wspace": 0.14, "left": 0.05, "right": 0.985, "top": 0.72, "bottom": 0.2})
    M, xs = out["models"], [0, 1, 2, 3, 4, 5.6, 6.6, 7.6]
    for ax, title, sub in ((axs[0], "Color answers on training-room objects", "1,223 objects whose color was never asked in training. Whiskers are 95% intervals"),
                           (axs[1], "The object token holds more color than the model uses", "77 objects in 5 unseen rooms")):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=24); ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=9.5, color=ink2, va="bottom")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
        ax.set_xticks(xs, [LABEL[k] for k in LABEL], fontsize=9.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        for x, t in ((2, "0.6B models"), (6.6, "4B models")):
            ax.text(x, -0.235, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10, color=ink2)
    for x, k in zip(xs, LABEL):
        c = without if k in ("no_crop", "no_crop_no_aug", "v3_2") else both
        a, (lo, hi) = 100 * M[k]["new_train"]["accuracy"], [100 * v for v in M[k]["new_train"]["ci95"]]
        axs[0].bar(x, a, 0.62, color=c, lw=0); axs[0].plot([x, x], [lo, hi], color=ink, lw=1.1); axs[0].text(x, hi + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=10.5, color=ink)
        for off, v, col in ((-0.2, 100 * M[k]["val"]["accuracy"], c), (0.2, 100 * M[k]["token_check_val"]["name_accuracy"], token)):
            axs[1].bar(x + off, v, 0.37, color=col, lw=0); axs[1].text(x + off, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5, color=ink)
    fig.text(0.05, 0.935, "Splat-Sense color test: removing the image crops does not help the 0.6B model", fontsize=16, fontweight="bold", color=ink)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (both, without, token)], labels=["Trained with crops and altered copies", "Trained without crops", "Color name read directly from the object token"], loc="upper left", bbox_to_anchor=(0.043, 0.92), ncol=3, frameon=False, fontsize=10)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 90}); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", default="results/v3_7_color_results.json"); ap.add_argument("--chart", default="results/v3_7_color_test.jpg")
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
           "follow_up": {**rd("probe37a.json"), **rd("probe37b.json")}, "training": {n: rd(f"cfg_{n}.json") for n in ("no_crop", "no_crop_no_aug")},
           "locked_240_vs_v3_5": cmps}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n"); chart(out, a.chart)
    print(json.dumps({k: out[k] for k in ("verdicts", "other_pairs")}, indent=1))
    print({k: (v["new_train"]["accuracy"], v["val"]["accuracy"], v["token_check_val"]) for k, v in out["models"].items()})


if __name__ == "__main__":
    main()
