"""
compare_v3_5.py - v3.4 0.6B vs. v3.5 0.6B (worked direction answers) on the same locked questions: table, gates, chart.

Reuses the paired tests from compare_v3_2_v3_3a.py and the v3.4 results file, so only the v3.5 files are new.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_sft_vs_grpo import rename
from compare_v3_2_v3_3a import SPLITS, compare, table
from compare_v3_4 import OCT, SHORT
from gates_v3_5 import v3_5_gates

NAMES = ("v3.4 0.6B", "v3.5 0.6B")
RENAME = {"v3_2": "v3_4", "v3_3a": "v3_5", "ci_v3_2": "ci_v3_4", "ci_v3_3a": "ci_v3_5"}
SP = {"val_scannet": "ScanNet val", "heldout_3dgs": "Held-out 3DGS"}
COLOR = {"v3_3c": "#f47230", "v3_4": "#257de0", "v3_5": "#00b894"}
LABEL = {"v3_3c": "v3.3C", "v3_4": "v3.4 (position repair)", "v3_5": "v3.5 (worked directions)"}


def chart(res: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, ref = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "xtick.color": ink2, "ytick.color": ink2})
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.8), dpi=150, facecolor="white", gridspec_kw={"hspace": 0.5, "wspace": 0.16, "left": 0.05, "right": 0.985, "top": 0.83, "bottom": 0.07})
    G, C, verdict = res["gates"], res["comparison"], lambda ok: "PASS" if ok else "FAIL"

    def style(ax, title, sub):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=24)
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9.5, color=ink2, va="bottom")
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")

    def pct(ax):
        ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])

    ax = axs[0, 0]; style(ax, "Correct direction out of eight", "Dashed line: a formula on the coordinates stored in v3.4's position tokens")
    for i, s in enumerate(SP):
        for j, m in enumerate(("v3_3c", "v3_4", "v3_5")):
            v = 100 * G[m]["direction_collapse"]["splits"][s]["exact"]
            ax.bar(i + (j - 1) * 0.27, v, 0.25, color=COLOR[m], lw=0); ax.text(i + (j - 1) * 0.27, v - 3 if v > 50 else v + 1.5, f"{v:.0f}%", ha="center", va="top" if v > 50 else "bottom", fontsize=10.5, fontweight="bold" if v > 50 else "normal", color=ink)
        ax.plot([i - 0.42, i + 0.42], [100 * res["formula_on_tokens"][s]] * 2, color=ink, lw=1.6, ls=(0, (3, 2)))
    ax.set_xticks(range(2), SP.values()); pct(ax)

    ax = axs[0, 1]; g = G["v3_5"]["direction_collapse"]
    style(ax, f"Gate 2, direction answers: {verdict(g['pass'])}", "All 50 direction questions; gray shows the true directions")
    tot, top = lambda d, f, o: sum(d["splits"][s][f].get(o, 0) for s in SP), 0
    for i, o in enumerate(OCT):
        for v, off, c in ((tot(g, "truth", o), -0.27, "#c9c9c9"), (tot(G["v3_4"]["direction_collapse"], "answers", o), 0, COLOR["v3_4"]), (tot(g, "answers", o), 0.27, COLOR["v3_5"])):
            ax.bar(i + off, v, 0.24, color=c, lw=0); ax.text(i + off, v + 0.5, str(v), ha="center", va="bottom", fontsize=8.5, color=ink); top = max(top, v)
    ax.set_xticks(range(8), SHORT, fontsize=9); ax.set_ylim(0, top * 1.12)

    ax = axs[1, 0]; style(ax, f"Gate 3, distance error: {verdict(G['v3_5']['shuffled_distance']['pass'])}", "Lower is better. Dashed line: error if the answers are shuffled")
    for i, s in enumerate(SP):
        for j, m in enumerate(("v3_3c", "v3_4", "v3_5")):
            v = G[m]["shuffled_distance"]["splits"][s]; x = i + (j - 1) * 0.27
            ax.bar(x, v["mae"], 0.25, color=COLOR[m], lw=0); ax.text(x, v["mae"] - 0.008, f"{v['mae']:.2f}", ha="center", va="top", fontsize=10.5, fontweight="bold", color=ink)
            ax.plot([x - 0.125, x + 0.125], [v["mae_shuffled"]] * 2, color=ink, lw=1.6, ls=(0, (3, 2)))
    ax.set_xticks(range(2), SP.values()); ax.set_ylim(0, 0.46)

    ax = axs[1, 1]; style(ax, "Other tasks, v3.4 vs. v3.5", "V = ScanNet val, H = held-out 3DGS; whiskers are 95% intervals")
    items = [(k, l, s) for k, l in (("grounding", "Grounding"), ("nearest", "Nearest"), ("color", "Color")) for s in SP]
    xs = [i // 2 * 2.3 + i % 2 for i in range(len(items))]
    for x, (k, _, s) in zip(xs, items):
        for m, off in (("v3_4", -0.19), ("v3_5", 0.19)):
            r = C[s][k]; v, (lo, hi) = 100 * r[m], [100 * t for t in r["ci_" + m]]
            ax.bar(x + off, v, 0.34, color=COLOR[m], lw=0); ax.plot([x + off] * 2, [lo, hi], color=ref, lw=1.1)
            ax.text(x + off, hi + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=ink)
    ax.set_xticks(xs, ["V" if s == "val_scannet" else "H" for _, _, s in items], fontsize=9); pct(ax)
    for i in range(0, len(items), 2):
        ax.text((xs[i] + xs[i + 1]) / 2, -9, items[i][1], ha="center", va="top", fontsize=9.5, color=ink)

    fig.text(0.05, 0.955, res["chart_title"], fontsize=16, fontweight="bold", color=ink)
    fig.text(0.05, 0.925, "Same 240 locked questions and the same 0.6B model size. Zero external API calls.", fontsize=10.5, color=ink2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COLOR.values()], labels=list(LABEL.values()), loc="upper right", bbox_to_anchor=(0.99, 0.95), ncol=3, frameon=False, fontsize=10.5)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 90}); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="Folder with the JSON files copied from Colab")
    ap.add_argument("--title", default="Splat-Sense v3.5: does showing the working fix direction answers?")
    ap.add_argument("--out", default="results/v3_5_eval_results.json")
    ap.add_argument("--chart", default="results/v3_5_comparison.jpg")
    ap.add_argument("--redraw", action="store_true", help="Only redraw the chart from --out")
    a = ap.parse_args()
    if a.redraw:
        return chart({**json.loads(Path(a.out).read_text(encoding="utf-8")), "chart_title": a.title}, a.chart)
    rd = lambda n: json.loads((Path(a.dir) / n).read_text(encoding="utf-8"))
    prev = json.loads(Path("results/v3_4_eval_results.json").read_text(encoding="utf-8"))
    E, D, ref = {"v3_4": rd("eval_v3_4.json"), "v3_5": rd("eval_v3_5.json")}, {"v3_4": rd("diag_v3_4.json"), "v3_5": rd("diag_v3_5.json")}, rd("diag_v3_3c_student_q.json")
    for e in E.values():
        assert e["safety_post"]["openrouter_api_calls"] == e["safety_post"]["gemini_api_calls"] == 0
    cmp = {sp: compare(E["v3_4"]["records"][sp], E["v3_5"]["records"][sp]) for sp in SPLITS}
    slim = lambda e, k="records": {x: y for x, y in e.items() if x != k}
    res = {
        "chart_title": a.title,
        "gates": {"v3_3c": prev["gates"]["v3_3c"], **{k: v3_5_gates(E[k]["records"], D[k], ref) for k in E}},
        "comparison": rename(cmp, RENAME),
        "formula_on_tokens": {s: prev["direction_probe"][s]["formula_on_decoded_tokens"]["octant_exact"] for s in SP},
        "v3_4_eval": slim(E["v3_4"]), "v3_5_eval": slim(E["v3_5"]),
        "token_usage_diagnostic": {k: slim(v, "per_question") for k, v in D.items()},
        "style_pilots": {k: {"dev_fresh": slim(rd(f"dev_{k}.json")), "training": rd(f"cfg_{k}.json")} for k in ("v3_5_short", "v3_5_steps")},
        "dev_fresh_v3_4": slim(rd("dev_v3_4.json")),
        "per_question": {sp: [{"scene_id": x["scene_id"], "task": x["task"], "question": x["question"], "gt": x["gt_answer"], "v3_4": x["pred_answer"], "v3_5": y["pred_answer"]}
                              for x, y in zip(E["v3_4"]["records"][sp], E["v3_5"]["records"][sp])] for sp in SPLITS},
    }
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    chart(res, a.chart)
    print(table(cmp, NAMES)); print(json.dumps(res["gates"]["v3_5"], indent=1))
    print({k: {n: (v["dev_fresh"][n]) for n in ("exact", "within_45", "distance_mae", "mean_step_error", "answers")} for k, v in res["style_pilots"].items()})


if __name__ == "__main__":
    main()
