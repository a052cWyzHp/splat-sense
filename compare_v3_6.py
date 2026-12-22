"""
compare_v3_6.py - The v3.5 recipe on Qwen3-4B vs. the last 4B model (v3.3A) and the 0.6B model (v3.5): tables, gates, chart.

Uses the v3.5 gates unchanged (reference: v3.3C). One extra check, fixed before the v3.6 results existed: the token swap without
direction questions must also cost more than it does for v3.3A, the previous 4B model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_sft_vs_grpo import rename
from compare_v3_2_v3_3a import SPLITS, compare, table
from compare_v3_4 import OCT, SHORT
from gates_v3_5 import swap_without_direction, v3_5_gates

SP = {"val_scannet": "ScanNet val", "heldout_3dgs": "Held-out 3DGS"}
MODELS = {"v3_3a": ("v3.3A 4B", "#f47230"), "v3_5": ("v3.5 0.6B", "#00b894"), "v3_6": ("v3.6 4B (this run)", "#7c4dff")}


def chart(res: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, ref = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "xtick.color": ink2, "ytick.color": ink2})
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.8), dpi=150, facecolor="white", gridspec_kw={"hspace": 0.5, "wspace": 0.16, "left": 0.05, "right": 0.985, "top": 0.83, "bottom": 0.07})
    G, verdict = res["gates"], lambda ok: "PASS" if ok else "FAIL"

    def style(ax, title, sub):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=24)
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9.5, color=ink2, va="bottom")
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")

    def pct(ax):
        ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])

    def bars(ax, val, fmt, gap):
        for i, s in enumerate(SP):
            for j, (m, (_, c)) in enumerate(MODELS.items()):
                v, x = val(m, s), i + (j - 1) * 0.27
                ax.bar(x, v, 0.25, color=c, lw=0); ax.text(x, v + gap, fmt.format(v), ha="center", va="bottom" if gap > 0 else "top", fontsize=10.5, fontweight="normal" if gap > 0 else "bold", color=ink)
        ax.set_xticks(range(2), SP.values())

    ax = axs[0, 0]; style(ax, "Correct direction out of eight", "Exact answers on the locked direction questions (32 and 18)")
    bars(ax, lambda m, s: 100 * G[m]["direction_collapse"]["splits"][s]["exact"], "{:.0f}%", 1.5); pct(ax)

    ax = axs[0, 1]; g = G["v3_6"]["direction_collapse"]
    style(ax, f"Gate 2, direction answers: {verdict(g['pass'])}", "All 50 direction questions; gray shows the true directions")
    tot, top = lambda d, f, o: sum(d["splits"][s][f].get(o, 0) for s in SP), 0
    for i, o in enumerate(OCT):
        for v, off, c in ((tot(g, "truth", o), -0.27, "#c9c9c9"), (tot(G["v3_3a"]["direction_collapse"], "answers", o), 0, MODELS["v3_3a"][1]), (tot(g, "answers", o), 0.27, MODELS["v3_6"][1])):
            ax.bar(i + off, v, 0.24, color=c, lw=0); ax.text(i + off, v + 0.5, str(v), ha="center", va="bottom", fontsize=8.5, color=ink); top = max(top, v)
    ax.set_xticks(range(8), SHORT, fontsize=9); ax.set_ylim(0, top * 1.12)

    ax = axs[1, 0]; style(ax, f"Gate 3, distance error: {verdict(G['v3_6']['shuffled_distance']['pass'])}", "Lower is better. Dashed line: error if the answers are shuffled")
    bars(ax, lambda m, s: G[m]["shuffled_distance"]["splits"][s]["mae"], "{:.2f}", -0.008)
    for i, s in enumerate(SP):
        for j, m in enumerate(MODELS):
            x = i + (j - 1) * 0.27; ax.plot([x - 0.125, x + 0.125], [G[m]["shuffled_distance"]["splits"][s]["mae_shuffled"]] * 2, color=ink, lw=1.6, ls=(0, (3, 2)))
    ax.set_ylim(0, 0.65)

    ax = axs[1, 1]; style(ax, "Other tasks", "V = ScanNet val, H = held-out 3DGS; whiskers are 95% intervals")
    items = [(k, l, s) for k, l in (("grounding", "Grounding"), ("nearest", "Nearest"), ("color", "Color")) for s in SP]
    xs = [i // 2 * 2.3 + i % 2 for i in range(len(items))]
    for x, (k, _, s) in zip(xs, items):
        for m, off in zip(MODELS, (-0.28, 0, 0.28)):
            r = res["comparison_vs_v3_5" if m == "v3_5" else "comparison_vs_v3_3a"][s][k]; v, (lo, hi) = 100 * r[m], [100 * t for t in r["ci_" + m]]
            ax.bar(x + off, v, 0.25, color=MODELS[m][1], lw=0); ax.plot([x + off] * 2, [lo, hi], color=ref, lw=1.1)
            ax.text(x + off, hi + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=ink)
    ax.set_xticks(xs, ["V" if s == "val_scannet" else "H" for _, _, s in items], fontsize=9); pct(ax)
    for i in range(0, len(items), 2):
        ax.text((xs[i] + xs[i + 1]) / 2, -9, items[i][1], ha="center", va="top", fontsize=9.5, color=ink)

    fig.text(0.05, 0.955, res["chart_title"], fontsize=16, fontweight="bold", color=ink)
    fig.text(0.05, 0.925, "Same 240 locked questions for every model. One training run each. Zero external API calls.", fontsize=10.5, color=ink2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in MODELS.values()], labels=[n for n, _ in MODELS.values()], loc="upper right", bbox_to_anchor=(0.99, 0.95), ncol=3, frameon=False, fontsize=10.5)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 90}); plt.close(fig)


def by_pair(records: list[dict]) -> dict:
    """Held-out distance error for pairs with the one very low object ([3] in my_room) and for all other pairs."""
    g = {"with_low_object": [], "all_other": []}
    for r in records:
        if r["task"] == "distance":
            g["with_low_object" if r["scene_id"] == "my_room" and "[3]" in r["question"] else "all_other"].append(r["score"]["norm_abs_err"])
    return {k: {"n": len(v), "mae": round(sum(v) / len(v), 4), "max": round(max(v), 4), "within_025": sum(x <= 0.25 for x in v)} for k, v in g.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="Folder with the JSON files copied from Colab")
    ap.add_argument("--title", default="Splat-Sense v3.6: the 0.6B recipe also works on Qwen3-4B")
    ap.add_argument("--out", default="results/v3_6_eval_results.json")
    ap.add_argument("--chart", default="results/v3_6_comparison.jpg")
    ap.add_argument("--redraw", action="store_true", help="Only redraw the chart from --out")
    a = ap.parse_args()
    if a.redraw:
        return chart({**json.loads(Path(a.out).read_text(encoding="utf-8")), "chart_title": a.title}, a.chart)
    rd = lambda n: json.loads((Path(a.dir) / n).read_text(encoding="utf-8"))
    E = {"v3_3a": rd("eval_v3_3a_trained.json"), "v3_5": rd("eval_v3_5.json"), "v3_6": rd("eval_v3_6.json")}
    D, ref = {"v3_3a": rd("diag_v3_3a_q.json"), "v3_5": rd("diag_v3_5.json"), "v3_6": rd("diag_v3_6.json")}, rd("diag_v3_3c_student_q.json")
    dev = {"v3_3a": rd("dev_v3_3a.json"), "v3_5": rd("dev_v3_5_steps.json"), "v3_6": rd("dev_v3_6.json")}
    for e in E.values():
        assert e["safety_post"]["openrouter_api_calls"] == e["safety_post"]["gemini_api_calls"] == 0
    old = {"v3_2": rd("eval_v3_2_rerun.json"), "v3_3a": E["v3_3a"], "v3_5": E["v3_5"]}
    cmp = {k: {sp: compare(old[k]["records"][sp], E["v3_6"]["records"][sp]) for sp in SPLITS} for k in old}
    names = lambda k: {"v3_2": k, "v3_3a": "v3_6", "ci_v3_2": "ci_" + k, "ci_v3_3a": "ci_v3_6"}
    slim = lambda e, k="records": {x: y for x, y in e.items() if x != k}
    gates = {k: v3_5_gates(E[k]["records"], D[k], ref) for k in E}
    gates["v3_6"]["swap_without_direction_vs_v3_3a"] = swap_without_direction(D["v3_6"], D["v3_3a"])
    res = {
        "chart_title": a.title, "gates": gates,
        **{f"comparison_vs_{k}": rename(cmp[k], names(k)) for k in cmp},
        "v3_6_eval": slim(E["v3_6"]), "v3_6_training": {k: rd(f"cfg_{k}.json") for k in ("stage1", "stage2")},
        "token_usage_diagnostic": {k: slim(v, "per_question") for k, v in D.items()},
        "dev_fresh": {k: slim(v) for k, v in dev.items()}, "height_probe": rd("probe_v3_6.json"), "heldout_distance_by_pair": by_pair(E["v3_6"]["records"]["heldout_3dgs"]),
        "per_question": {sp: [{"scene_id": x["scene_id"], "task": x["task"], "question": x["question"], "gt": x["gt_answer"], "v3_3a": x["pred_answer"], "v3_5": y["pred_answer"], "v3_6": z["pred_answer"]}
                              for x, y, z in zip(*(E[k]["records"][sp] for k in E))] for sp in SPLITS},
    }
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    chart(res, a.chart)
    for k in cmp:
        print(table(cmp[k], ({"v3_2": "v3.2 4B"}.get(k) or MODELS[k][0], "v3.6 4B")))
    print(json.dumps(gates["v3_6"], indent=1))
    print({k: {n: v[n] for n in ("exact", "within_45", "distance_mae", "mean_step_error", "answers")} for k, v in dev.items()})


if __name__ == "__main__":
    main()
