"""
compare_v3_4.py - v3.3C 0.6B vs. v3.4 0.6B on the same locked questions: paired table, the three gates, and the chart.

Reuses the paired tests from compare_v3_2_v3_3a.py (there the first model is keyed "v3_2" and the second "v3_3a";
the output JSON renames them to "v3_3c" and "v3_4").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_sft_vs_grpo import rename
from compare_v3_2_v3_3a import SPLITS, compare, table
from gates_v3_4 import all_gates

NAMES = ("v3.3C 0.6B", "v3.4 0.6B")
RENAME = {"v3_2": "v3_3c", "v3_3a": "v3_4", "ci_v3_2": "ci_v3_3c", "ci_v3_3a": "ci_v3_4"}
OCT = ["back-left", "directly to the left", "front-left", "directly in front", "front-right", "directly to the right", "back-right", "directly behind"]
SHORT = ["Back-\nleft", "Left", "Front-\nleft", "Front", "Front-\nright", "Right", "Back-\nright", "Behind"]


def chart(res: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, c1, c2, ref = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0", "#8a8a8a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    fig = plt.figure(figsize=(15, 9.6), dpi=150, facecolor="white")
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05], hspace=0.5, wspace=0.75, left=0.05, right=0.985, top=0.83, bottom=0.07)
    old, new = res["gates"]["v3_3c"], res["gates"]["v3_4"]

    def style(ax, title, sub=""):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=24)
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9.5, color=ink2, va="bottom")
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")

    def pair(ax, i, a, b, fmt, pad, tops=None):
        for v, off, c, t in ((a, -0.19, c1, tops and tops[0]), (b, 0.19, c2, tops and tops[1])):
            ax.bar(i + off, v, 0.34, color=c, lw=0)
            ax.text(i + off, max(v, 0, t or 0) + pad, fmt.format(v), ha="center", va="bottom", fontsize=9.5, color=ink)

    verdict = lambda g: "PASS" if g["pass"] else "FAIL"
    names = {"val_scannet": "ScanNet val", "heldout_3dgs": "Held-out 3DGS"}
    ax = fig.add_subplot(gs[0, 0:2]); a, b = old["token_swap"], new["token_swap"]
    style(ax, f"Gate 1, position swap: {verdict(b)}", "Rise in answer loss when positions are swapped")
    hi = max(x["splits"][s]["ci95"][1] for x in (a, b) for s in names)
    for i, s in enumerate(names):
        pair(ax, i, a["splits"][s]["increase"], b["splits"][s]["increase"], "{:.2f}", hi * 0.02, [a["splits"][s]["ci95"][1], b["splits"][s]["ci95"][1]])
        for x, off in ((a, -0.19), (b, 0.19)):
            ax.plot([i + off] * 2, x["splits"][s]["ci95"], color=ref, lw=1.1, solid_capstyle="butt")
    ax.set_xticks(range(2), names.values()); ax.set_ylim(min(0, 1.1 * min(x["splits"][s]["ci95"][0] for x in (a, b) for s in names)), hi * 1.15)

    ax = fig.add_subplot(gs[0, 2:4]); a, b = old["shuffled_distance"], new["shuffled_distance"]
    style(ax, f"Gate 3, distance error: {verdict(b)}", "Dashed line: error if the answers are shuffled")
    for i, s in enumerate(names):
        x, y = a["splits"][s], b["splits"][s]
        for v, off, c in ((x, -0.19, c1), (y, 0.19, c2)):
            ax.bar(i + off, v["mae"], 0.34, color=c, lw=0)
            ax.text(i + off, v["mae"] - 0.01, f"{v['mae']:.2f}", ha="center", va="top", fontsize=10.5, fontweight="bold", color="white")
            ax.plot([i + off - 0.17, i + off + 0.17], [v["mae_shuffled"]] * 2, color=ink, lw=1.6, ls=(0, (3, 2)))
    ax.set_xticks(range(2), names.values()); ax.set_ylim(0, 1.18 * max(v[k] for g in (a, b) for v in g["splits"].values() for k in ("mae", "mae_shuffled")))

    ax = fig.add_subplot(gs[0, 4:6]); style(ax, "Position token spread", "How much tokens differ between objects, ScanNet val")
    sp = res["position_token_spread_val"]
    for i, k in enumerate(("stage1", "stage2")):
        pair(ax, i, sp["v3_3c"][k], sp["v3_4"][k], "{:.2f}", 0.012)
    ax.set_xticks(range(2), ["After Stage 1", "After Stage 2"]); ax.set_ylim(0, 1.2 * max(v for m in sp.values() for v in m.values()))

    ax = fig.add_subplot(gs[1, 0:3]); a, b = old["direction_collapse"], new["direction_collapse"]
    style(ax, f"Gate 2, direction answers: {verdict(b)}", "All 50 direction questions; gray shows the true directions")
    tot = lambda g, f, o: sum(g["splits"][s][f].get(o, 0) for s in names)
    top = 0
    for i, o in enumerate(OCT):
        for v, off, c in ((tot(b, "truth", o), -0.27, "#c9c9c9"), (tot(a, "answers", o), 0, c1), (tot(b, "answers", o), 0.27, c2)):
            ax.bar(i + off, v, 0.24, color=c, lw=0); top = max(top, v)
            ax.text(i + off, v + 0.5, str(v), ha="center", va="bottom", fontsize=8.5, color=ink)
    ax.set_xticks(range(8), SHORT, fontsize=9); ax.set_ylim(0, top * 1.12)

    ax = fig.add_subplot(gs[1, 3:6]); style(ax, "Accuracy", "V = ScanNet val, H = held-out 3DGS; whiskers are 95% intervals")
    items = [(k, l, s) for k, l in (("grounding", "Grounding"), ("nearest", "Nearest"), ("oct", "Octant\nexact"), ("oct45", "Octant\n±45°"), ("color", "Color")) for s in names]
    x = [i // 2 * 2.3 + i % 2 for i in range(len(items))]
    for xi, (k, l, s) in zip(x, items):
        r = res["comparison"][s][k]
        for m, off, c in (("v3_3c", -0.19, c1), ("v3_4", 0.19, c2)):
            v, (lo, h) = 100 * r[m], [100 * t for t in r["ci_" + m]]
            ax.bar(xi + off, v, 0.34, color=c, lw=0); ax.plot([xi + off] * 2, [lo, h], color=ref, lw=1.1, solid_capstyle="butt")
            ax.text(xi + off, h + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=ink)
    ax.set_xticks(x, ["V" if s == "val_scannet" else "H" for _, _, s in items], fontsize=9)
    for i in range(0, len(items), 2):
        ax.text((x[i] + x[i + 1]) / 2, -9, items[i][1], ha="center", va="top", fontsize=9, color=ink)
    ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])

    fig.text(0.05, 0.955, "Splat-Sense v3.4: does the position-token repair work on the 0.6B model?", fontsize=16, fontweight="bold", color=ink)
    fig.text(0.05, 0.925, "Same 240 locked questions, same data and schedule. Zero external API calls.", fontsize=10.5, color=ink2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (c1, c2)], labels=NAMES, loc="upper right", bbox_to_anchor=(0.985, 0.975), ncol=2, frameon=False, fontsize=11)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 90}); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Folder with the eval_*, diag_*, cfg_* and extra JSON files copied from Colab")
    ap.add_argument("--out", default="results/v3_4_eval_results.json")
    ap.add_argument("--chart", default="results/v3_4_comparison.jpg")
    ap.add_argument("--redraw", action="store_true", help="Only redraw the chart from --out")
    a = ap.parse_args()
    if a.redraw:
        return chart(json.loads(Path(a.out).read_text(encoding="utf-8")), a.chart)
    rd = lambda n: json.loads((Path(a.dir) / n).read_text(encoding="utf-8"))
    E = {"v3_3c": rd("eval_v3_3c_student.json"), "v3_4": rd("eval_v3_4.json")}
    D = {"v3_3c": rd("diag_v3_3c_student_q.json"), "v3_4": rd("diag_v3_4.json")}
    s1, s2 = rd("cfg_stage1.json"), rd("cfg_stage2.json")
    for e in E.values():
        assert e["safety_post"]["openrouter_api_calls"] == e["safety_post"]["gemini_api_calls"] == 0
    cmp = {sp: compare(E["v3_3c"]["records"][sp], E["v3_4"]["records"][sp]) for sp in SPLITS}
    slim = lambda e: {k: v for k, v in e.items() if k != "records"}
    gates = {k: all_gates(E[k]["records"], D[k]) for k in E}
    for g in (gates["v3_3c"]["token_swap"], *gates["v3_3c"]["token_swap"]["splits"].values()):
        g["pass"] = None  # v3.3C sets this gate's bar, so it cannot pass or fail it
    res = {
        "gates": gates, "comparison": rename(cmp, RENAME),
        "position_token_spread_val": {"v3_3c": {"stage1": 0.136, "stage2": 0.241}, "v3_4": {f"stage{i}": c["position_token_final"]["val_scannet"]["spread"] for i, c in ((1, s1), (2, s2))}},
        "v3_3c_eval": slim(E["v3_3c"]), "v3_4_eval": slim(E["v3_4"]),
        "token_usage_diagnostic": {k: {x: y for x, y in v.items() if x != "per_question"} for k, v in D.items()},
        "v3_4_training": {"stage1": s1, "stage2": s2}, "extra": rd("extra.json"), **({"direction_probe": rd("probe.json")} if (Path(a.dir) / "probe.json").exists() else {}),
        "per_question": {sp: [{"scene_id": x["scene_id"], "task": x["task"], "question": x["question"], "gt": x["gt_answer"], "v3_3c": x["pred_answer"], "v3_4": y["pred_answer"]}
                              for x, y in zip(E["v3_3c"]["records"][sp], E["v3_4"]["records"][sp])] for sp in SPLITS},
    }
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    chart(res, a.chart)
    print(table(cmp, NAMES)); print(json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
