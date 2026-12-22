"""
plot_speed_v3_3c.py - Phase 3.3C table and chart: latency of each serving setup next to its accuracy.

Reads results/v3_3c_speed_results.json (built from speed_v3_3c.py score files).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TARGET_MS = 300
METRICS = [("grounding_acc", "Grounding", "pct"), ("distance_norm_mae", "Dist. MAE, norm", "num"), ("nearest_acc", "Nearest", "pct"),
           ("perspective_exact_acc", "Octant exact", "pct"), ("color_acc", "Color", "pct")]


def table(runs: list[dict]) -> str:
    out = ["| Setup | Mean ms | Median ms | p95 ms | Same answers as 4B NF4 |", "| :--- | ---: | ---: | ---: | ---: |"]
    for r in runs:
        same = f"{100 * r['same_answer_as_4b_nf4']:.1f}%" if r.get("same_answer_as_4b_nf4") is not None else "n/a"
        out.append(f"| {r['label']} | {r['mean_ms']:.0f} | {r['median_ms']:.0f} | {r['p95_ms']:.0f} | {same} |")
    for sp, name in (("heldout_3dgs", "Held-out real 3DGS"), ("val_scannet", "Unseen ScanNet val")):
        out += [f"\n**{name}**\n", "| Setup | " + " | ".join(m[1] for m in METRICS) + " |", "| :--- |" + " ---: |" * len(METRICS)]
        for r in runs:
            out.append(f"| {r['label']} | " + " | ".join(f"{100 * r[sp][k]:.2f}%" if f == "pct" else f"{r[sp][k]:.4f}" for k, _, f in METRICS) + " |")
    return "\n".join(out)


def chart(runs: list[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    cols = {"4B": "#257de0", "0.6B": "#f47230"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": ink, "xtick.color": ink2, "ytick.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(15, 1.9 + 0.62 * len(runs)), dpi=150, facecolor="white", sharey=True, gridspec_kw={"width_ratios": [1.6, 1, 1], "wspace": 0.09})
    H = 1.9 + 0.62 * len(runs)
    fig.subplots_adjust(left=0.2, right=0.985, top=1 - 1.35 / H, bottom=0.45 / H)
    y = list(range(len(runs)))[::-1]
    panels = [("Mean time per question (ms)", [r["mean_ms"] for r in runs], "{:.0f}"),
              ("Grounding, ScanNet val (n=32)", [100 * r["val_scannet"]["grounding_acc"] for r in runs], "{:.0f}%"),
              ("Grounding, held-out 3DGS (n=18)", [100 * r["heldout_3dgs"]["grounding_acc"] for r in runs], "{:.0f}%")]
    for ax, (title, v, f) in zip(axes, panels):
        ax.barh(y, v, 0.58, color=[cols[r["size"]] for r in runs], lw=0)
        top = max(v) * 1.16 if ax is axes[0] else 75
        for yi, x in zip(y, v):
            near_line = ax is axes[0] and x < TARGET_MS  # keep the number clear of the dashed target line
            ax.text((TARGET_MS if near_line else x) + top * 0.012, yi, f.format(x), va="center", fontsize=10, color=ink)
        ax.set_xlim(0, top); ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=ink, pad=10)
        ax.grid(axis="x", color=grid, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bdbdbd")
    for ax in axes[1:]:
        ax.set_xticks(range(0, 51, 25), [f"{t}%" for t in range(0, 51, 25)])
    axes[0].set_yticks(y, [r["label"] for r in runs]); axes[0].set_ylim(-0.6, len(runs) - 0.4)
    axes[0].axvline(TARGET_MS, color=ink2, lw=1.2, ls=(0, (5, 3)))
    axes[0].text(TARGET_MS + 40, len(runs) - 1.5, "Target: 300 ms", fontsize=9.5, color=ink2, va="center")
    fig.text(0.012, 1 - 0.38 / H, "Phase 3.3C: serving speed and accuracy on the same 240 questions", fontsize=15.5, fontweight="bold")
    fig.text(0.012, 1 - 0.68 / H, "One question at a time on an NVIDIA L4. Greedy decoding, full-sentence answers.", fontsize=10.5, color=ink2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()], labels=["Qwen3-4B (v3.3B)", "Qwen3-0.6B student"], loc="upper right",
               bbox_to_anchor=(0.985, 1 - 0.14 / H), ncol=2, frameon=False)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 90}); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/v3_3c_speed_results.json")
    ap.add_argument("--chart", default="results/v3_3c_speed.jpg")
    a = ap.parse_args()
    runs = json.loads(Path(a.results).read_text(encoding="utf-8"))["runs"]
    print(table(runs)); chart(runs, a.chart)
