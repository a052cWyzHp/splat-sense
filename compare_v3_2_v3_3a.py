"""
compare_v3_2_v3_3a.py - Side-by-side v3.2 vs v3.3A table, paired significance tests, chart, and merged JSON.

Both models answer the same locked questions, so every difference is tested on question pairs:
exact McNemar for right/wrong metrics, paired bootstrap for distance error.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = {"heldout_3dgs": "Held-out real 3DGS", "val_scannet": "Unseen ScanNet val"}
ACC = [  # key, table label, chart label, task, score field, optional subtask
    ("grounding", "Grounding", "Grounding", "grounding", "correct", None),
    ("grounding_fwd", "Grounding: name the object", None, "grounding", "correct", "fwd_label"),
    ("grounding_rev", "Grounding: find the ID", None, "grounding", "correct", "rev_id"),
    ("grounding_syn", "Grounding, synonyms accepted", "Grounding\n(synonyms)", "grounding", "synonym_correct", None),
    ("dist_n025", "Distance within 0.25 norm", None, "distance", "norm_within_0_25", None),
    ("dist_r05", "Distance within 0.5 raw", "Distance\n≤0.5 raw", "distance", "raw_within_0_5", None),
    ("dist_r10", "Distance within 1.0 raw", None, "distance", "raw_within_1_0", None),
    ("nearest", "Nearest object", "Nearest", "nearest", "correct", None),
    ("oct", "8-octant exact", "Octant\nexact", "perspective", "correct", None),
    ("oct45", "8-octant within 45°", "Octant\n±45°", "perspective", "adjacent_correct", None),
    ("color", "Color", "Color", "color", "correct", None),
]


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    gain = sum(y and not x for x, y in zip(a, b))
    loss = sum(x and not y for x, y in zip(a, b))
    n = gain + loss
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / 2 ** n)
    return gain, loss, round(p, 4)


def compare(old: list[dict], new: list[dict]) -> dict:
    assert [(r["scene_id"], r["question"], r["gt_answer"]) for r in old] == [(r["scene_id"], r["question"], r["gt_answer"]) for r in new], "Question sets differ"
    out = {}
    for key, label, _, task, field, subt in ACC:
        idx = [i for i, r in enumerate(old) if r["task"] == task and (subt is None or r["score"].get("subtask") == subt)]
        a, b = [bool(old[i]["score"][field]) for i in idx], [bool(new[i]["score"][field]) for i in idx]
        g, l, p = mcnemar(a, b)
        out[key] = {"label": label, "n": len(idx), "v3_2": round(sum(a) / len(a), 4), "v3_3a": round(sum(b) / len(b), 4),
                    "fixed": g, "broken": l, "mcnemar_p": p, "ci_v3_2": wilson(sum(a), len(a)), "ci_v3_3a": wilson(sum(b), len(b))}
    rng = np.random.default_rng(0)
    for key, field, label, task in (("norm_mae", "norm_abs_err", "Distance MAE, norm", "distance"), ("raw_mae", "raw_abs_err", "Distance MAE, raw", "distance"), ("bearing_mae", "bearing_err", "Bearing MAE, deg", "perspective")):
        pr = [(o["score"][field], n["score"][field]) for o, n in zip(old, new) if o["task"] == task and o["score"].get(field) is not None and n["score"].get(field) is not None]
        d = np.array(pr); diff = d[:, 1] - d[:, 0]
        bs = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
        out[key] = {"label": label, "n": len(d), "v3_2": round(float(d[:, 0].mean()), 4), "v3_3a": round(float(d[:, 1].mean()), 4),
                    "diff": round(float(diff.mean()), 4), "diff_ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]}
    return out


def pred_spread(recs: list[dict]) -> dict:
    p = [r["score"]["pred_norm"] for r in recs if r["task"] == "distance" and r["score"].get("parsed")]
    g = [r["score"]["gt_norm"] for r in recs if r["task"] == "distance" and r["score"].get("parsed")]
    return {"pred_std": round(float(np.std(p)), 3), "gt_std": round(float(np.std(g)), 3), "pred_in_0.60_0.70": round(float(np.mean([0.6 <= x <= 0.7 for x in p])), 3),
            "corr": round(float(np.corrcoef(p, g)[0, 1]), 3) if np.std(p) > 0 else None}


def table(cmp: dict, names: tuple[str, str] = ("v3.2", "v3.3A")) -> str:
    L = []
    for sp, name in SPLITS.items():
        L += [f"\n**{name}**\n", f"| Metric | n | {names[0]} | {names[1]} | Change | Fixed / broken | p |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k, r in cmp[sp].items():
            if "mcnemar_p" in r:
                L.append(f"| {r['label']} | {r['n']} | {100*r['v3_2']:.2f}% | {100*r['v3_3a']:.2f}% | {100*(r['v3_3a']-r['v3_2']):+.2f} pp | {r['fixed']} / {r['broken']} | {r['mcnemar_p']:.3f} |")
            else:
                L.append(f"| {r['label']} | {r['n']} | {r['v3_2']:.4f} | {r['v3_3a']:.4f} | {r['diff']:+.4f} | 95% CI {r['diff_ci95'][0]:+.3f} to {r['diff_ci95'][1]:+.3f} | |")
    return "\n".join(L)


def chart(cmp: dict, diag: dict, path: str, names: tuple[str, str] = ("v3.2 (pure 3D)", "v3.3A (3D + 2D crop)"),
          colors: tuple[str, str] = ("#257de0", "#f47230"), title: str = "Splat-Sense v3.2 vs. v3.3A on the same locked questions",
          note: str = "Swapping position tokens between objects leaves\nthe loss unchanged: both models ignore them.") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, cols = "#191919", "#666666", "#e6e6e6", dict(zip(("v3_2", "v3_3a"), colors))
    names = dict(zip(("v3_2", "v3_3a"), names))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    fig = plt.figure(figsize=(15, 9.4), dpi=150, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.42, wspace=0.13, left=0.05, right=0.985, top=0.86, bottom=0.06)

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=10)
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd"); ax.tick_params(length=0)

    shown = [a for a in ACC if a[2]]
    for j, (sp, name) in enumerate(SPLITS.items()):
        ax = fig.add_subplot(gs[0, j]); n_tot = {"heldout_3dgs": 80, "val_scannet": 160}[sp]
        style(ax, f"{name}: accuracy ({n_tot} questions)")
        for i, a in enumerate(shown):
            r = cmp[sp][a[0]]
            for k, off in (("v3_2", -0.19), ("v3_3a", 0.19)):
                v, (lo, hi) = 100 * r[k], [100 * t for t in r["ci_" + k]]
                ax.bar(i + off, v, 0.34, color=cols[k], lw=0)
                ax.plot([i + off] * 2, [lo, hi], color="#8a8a8a", lw=1.1, solid_capstyle="butt")
                ax.text(i + off, hi + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=ink)
        ax.set_xticks(range(len(shown)), [f"{a[2]}\nn={cmp[sp][a[0]]['n']}" if "\n" in a[2] else f"{a[2]}\n\nn={cmp[sp][a[0]]['n']}" for a in shown], fontsize=9)
        ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])

    ax = fig.add_subplot(gs[1, 0]); style(ax, "Average distance error (lower is better)")
    items = [("heldout_3dgs", "norm_mae", "Held-out 3DGS\nnormalized"), ("heldout_3dgs", "raw_mae", "Held-out 3DGS\nraw units"), ("val_scannet", "norm_mae", "ScanNet val\nnormalized"), ("val_scannet", "raw_mae", "ScanNet val\nraw units")]
    for i, (sp, k, _) in enumerate(items):
        for v, off in (("v3_2", -0.15), ("v3_3a", 0.15)):
            y = cmp[sp][k][v]
            ax.bar(i + off, y, 0.27, color=cols[v], lw=0); ax.text(i + off, y + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=9, color=ink)
    ax.set_xticks(range(4), [t[2] for t in items], fontsize=9)
    ax.set_ylim(0, 1.18 * max(cmp[s][k][v] for s, k, _ in items for v in cols))

    ax = fig.add_subplot(gs[1, 1]); style(ax, "Does the model read each token? Answer loss, ScanNet val")
    conds = [("normal", "Tokens intact"), ("pos_scrambled", "Position tokens\nswapped"), ("sem_scrambled", "Semantic tokens\nswapped")]
    for i, (c, _) in enumerate(conds):
        for v, off in (("v3_2", -0.15), ("v3_3a", 0.15)):
            y = diag[v]["val_scannet"][c]["ALL"]
            ax.bar(i + off, y, 0.27, color=cols[v], lw=0); ax.text(i + off, y + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=9, color=ink)
    ax.set_xticks(range(3), [c[1] for c in conds], fontsize=9); ax.set_ylim(0, 1.2)
    ax.text(-0.29, 0.7, note, fontsize=10, color=ink2, ha="left", va="bottom")

    fig.text(0.05, 0.955, title, fontsize=16, fontweight="bold", color=ink)
    fig.text(0.05, 0.925, "Zero external API calls. Gray whiskers are 95% confidence intervals; small question counts make most of them wide.", fontsize=10.5, color=ink2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cols[k]) for k in cols], labels=[names[k] for k in cols], loc="upper right", bbox_to_anchor=(0.985, 0.975), ncol=2, frameon=False, fontsize=11)
    fig.savefig(path, dpi=150, facecolor="white", pil_kwargs={"quality": 90}); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="/content/eval_v3_2_rerun.json")
    ap.add_argument("--new", default="/content/eval_v3_3a_trained.json")
    ap.add_argument("--zero_crop", default="/content/eval_v3_3a_zerocrop.json")
    ap.add_argument("--published", default="/content/v3_2_eval_results.json")
    ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
    ap.add_argument("--old_ckpt", default="/content/checkpoints_v3_2")
    ap.add_argument("--new_ckpt", default="/content/checkpoints_v3_3a")
    ap.add_argument("--old_diag", default="/content/diag_v3_2.json", help="Output of diagnose_token_usage.py")
    ap.add_argument("--new_diag", default="/content/diag_v3_3a.json", help="Output of diagnose_token_usage.py")
    ap.add_argument("--redraw_from", default="", help="Only redraw the chart from an existing results JSON")
    ap.add_argument("--chart", default="/content/v3_3a_comparison.jpg")
    ap.add_argument("--out", default="/content/v3_3a_eval_results.json")
    a = ap.parse_args()
    rd = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    if a.redraw_from:
        r = rd(a.redraw_from)
        return chart(r["comparison_v3_2_vs_v3_3a"], r["token_usage_diagnostic"], a.chart)
    old, new, zero, pub = rd(a.old), rd(a.new), rd(a.zero_crop), rd(a.published)["v3_2_trained"]

    repro = {}
    for sp in SPLITS:
        k = f"{sp}_metrics"
        repro[sp] = {m: [pub[k][m], old[k][m]] for m in pub[k] if "latency" not in m and pub[k][m] != old[k][m]}
    print("Baseline metrics that differ from the published v3.2 JSON:", repro)
    cmp = {sp: compare(old["records"][sp], new["records"][sp]) for sp in SPLITS}
    cmp_zero = {sp: compare(new["records"][sp], zero["records"][sp]) for sp in SPLITS}

    import torch
    packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    val = {"scene0005_00", "scene0013_00", "scene0014_00", "scene0016_00", "scene0024_00"}
    freq = Counter(l for s, r in packed.items() if s not in val | {"presello_room", "my_room"} for l in r["labels"])
    vocab = {}
    for sp in SPLITS:
        rows = [(o, n) for o, n in zip(old["records"][sp], new["records"][sp]) if o["task"] == "grounding"]
        for name, f in (("label_seen_in_training", lambda c: c > 0), ("label_never_seen", lambda c: c == 0)):
            s = [(o["score"]["correct"], n["score"]["correct"]) for o, n in rows if f(freq.get(o["meta"]["label"], 0))]
            vocab.setdefault(sp, {})[name] = {"n": len(s), "v3_2_correct": sum(x for x, _ in s), "v3_3a_correct": sum(y for _, y in s)}

    cfg = lambda d, st: rd(f"{d}/{st}/config.json")
    logs = {"v3_2": (cfg(a.old_ckpt, "stage1")["loss_log"], cfg(a.old_ckpt, "stage2_final")["loss_log"]),
            "v3_3a": (cfg(a.new_ckpt, "stage1")["loss_log"], cfg(a.new_ckpt, "stage2_final")["loss_log"])}
    diag = {"v3_2": rd(a.old_diag), "v3_3a": rd(a.new_diag)}
    chart(cmp, diag, a.chart)
    slim = lambda e: {k: v for k, v in e.items() if k != "records"}
    recs = {sp: [{"scene_id": o["scene_id"], "task": o["task"], "question": o["question"], "gt": o["gt_answer"], "v3_2": o["pred_answer"], "v3_3a": n["pred_answer"]}
                 for o, n in zip(old["records"][sp], new["records"][sp])] for sp in SPLITS}
    out = {
        "v3_2_rerun": slim(old), "v3_3a_trained": slim(new), "v3_3a_crop_blanked": slim(zero),
        "comparison_v3_2_vs_v3_3a": cmp, "comparison_v3_3a_vs_crop_blanked": cmp_zero,
        "baseline_reproduction_diffs": repro, "grounding_by_label_vocabulary": vocab, "token_usage_diagnostic": diag,
        "distance_prediction_spread": {sp: {"v3_2": pred_spread(old["records"][sp]), "v3_3a": pred_spread(new["records"][sp])} for sp in SPLITS},
        "v3_3a_stage1_summary": {k: v for k, v in cfg(a.new_ckpt, "stage1").items() if k != "loss_log"},
        "v3_3a_stage2_summary": {k: v for k, v in cfg(a.new_ckpt, "stage2_final").items() if k != "loss_log"},
        "v3_3a_stage1_loss_log": logs["v3_3a"][0], "v3_3a_stage2_loss_log": logs["v3_3a"][1],
        "crop2d_stats": rd(f"{a.dataset_dir}/crop2d_stats.json"), "gpu_unit_test": rd(f"{a.dataset_dir}/gpu_unit_test.json"),
        "per_question": recs,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(table(cmp)); print("\nCROP BLANKED (v3.2 column = v3.3A, v3.3A column = crop zeroed)"); print(table(cmp_zero))
    print("\nVOCAB", json.dumps(vocab)); print("SPREAD", json.dumps(out["distance_prediction_spread"])); print("SAFETY", json.dumps(new["safety_post"]))
    print("=== COMPARISON DONE ===")


if __name__ == "__main__":
    main()
