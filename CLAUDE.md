# CLAUDE.md — Claude Code Entry Point (Splat-Sense)

Before making any edits or running any commands:

1. **Read [`AGENTS.md`](AGENTS.md) first** — it is the shared source of truth for architecture, dataset splits, hard constraints, privacy rules, cross-agent handoff protocol, and the current `## Active Handoff State`.
2. **Read [`iteration3_2_report.md`](iteration3_2_report.md) second** — it contains the verified `v3.2.0` metrics, `scene_scale` ruler analysis, verbatim transcripts, and exact diagnosis of what to fix next.
3. **Read [`iteration3_3a_report.md`](iteration3_3a_report.md) third** — it contains the v3.3A results and the finding that the position token is ignored. Then read [`iteration3_3b_report.md`](iteration3_3b_report.md) for the GRPO results and [`iteration3_3c_report.md`](iteration3_3c_report.md) for serving speed and the SceneSplat blocker. Read [`iteration3_4_report.md`](iteration3_4_report.md) for the position-token repair and the three gates, [`iteration3_5_report.md`](iteration3_5_report.md) for the direction fix, [`iteration3_6_report.md`](iteration3_6_report.md) for the current 4B results, and [`iteration3_7_report.md`](iteration3_7_report.md) last: it has the color test.

## Execution Environment

- **Remote GPU:** Run all GPU training, dataset feature extraction, and evaluation through **`colab-mcp`** on the user's connected **Google Colab Pro (`NVIDIA L4`, 22.0 GB VRAM)** runtime.
  - If `colab-mcp` reports `Unknown tool` after browser idle, call `open_colab_browser_connection` first (the Colab Pro VM remains alive in the background).
  - Run long jobs as detached subprocesses logging to `/content/*.log` with `bs=8, grad_accum=4`, 4-bit NF4, `bf16` compute, and **`SHOW_INLINE_PLOTS = False`** (save plots to disk / `results/`).
- **Local Verification:** Run `python verify_notebook.py` from the repository root before every commit.

## Critical Workflow Rules

- **Deterministic Python Only (No Claude Distillation):** Write deterministic Python code for dataset generation, feature extraction, training, evaluation, and verifiable-reward RL (GRPO). **Do NOT use Claude outputs as synthetic training text, labels, or distillation targets for `Qwen/Qwen3-4B`.**
- **Plain-English Rule:** Before writing code for any new ML technique, explain in 2–3 plain-English sentences what goes in, what comes out, and why it is needed.
- **Zero-API Pure-3D Baseline & Privacy:** Keep pure-3D eval strictly `openrouter_api_calls = 0`, `gemini_api_calls = 0`, `renders_2d_count = 0` (put any future 2D-crop fusion behind an explicit opt-in toggle). Keep `presello_room`, `my_room`, and the 5 locked ScanNet val rooms strictly held out (`zero_leakage_verified = true`). Never commit or embed personal room media (`git ls-files "*my*room*"` must remain empty).
- **Session End:** Update `## Active Handoff State` in `AGENTS.md`, run `python verify_notebook.py`, verify `git status -s` has no personal media or API keys, then commit and push to `origin main`.
