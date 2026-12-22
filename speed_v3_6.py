"""
speed_v3_6.py - Latency benchmark for models that show their working in direction answers (v3.5 / v3.6).

Same 240 locked questions, one at a time, greedy, timed from finished prompt to finished answer, as in speed_v3_3c.py. That script
is unchanged and still does the merging. What is new here:
  - two answer limits: --max_new (56) for short answers and --max_new_direction (180) for direction answers
  - latency, tokens per second and cut-off answers for every task, not only overall
  - prompts are built with the projector in the precision it was trained in. speed_v3_3c.py always uses bf16, which is wrong
    for the fp32 projectors of v3.4 and later, so its embeds.pt is not accepted here.

On Colab (W is a new, empty work folder for each checkpoint):
  python speed_v3_6.py prepare --ckpt /content/checkpoints_v3_6/stage2_final --work $W
  <quant_env>/bin/python quantize_w4_v3_3c.py --src $W/merged --dst $W/merged_w4            # only for w4_vllm
  python speed_v3_6.py run --quant bf16_hf --work $W --verify_math
  <vllm_env>/bin/python speed_v3_6.py run --quant fp8_vllm --work $W --verify_math           # also bf16_vllm, w4_vllm
Each run writes $W/<name>.json. verify_worked_math.py and "speed_v3_3c.py score --compare" can both read it.

Check the settings first, without a GPU, vLLM or a model:  python speed_v3_6.py run --quant fp8_vllm --work $W --dry_run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_eval_v3_3a import aggregate_metrics, enforce_zero_api, score_prediction, select_balanced_val

QUANTS = {  # name: (engine, model folder inside --work, vLLM online quantization)
    "bf16_hf": ("hf", "merged", ""),
    "bf16_vllm": ("vllm", "merged", ""),
    "fp8_vllm": ("vllm", "merged", "fp8"),
    "w4_vllm": ("vllm", "merged_w4", ""),
}
TASKS = ("grounding", "distance", "nearest", "perspective", "color")
MAX_MODEL_LEN = 1024
DEFAULT_DATASET = "/content/v3_3a_dataset"
COMMITTED = HERE / "results" / "v3_5_eval_results.json"  # holds the same 240 questions, without object features
EMBEDS = "embeds_v3_6.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prepare", "run"], help="prepare: merge the adapter and build the prompts. run: time, score and report")
    ap.add_argument("--work", required=True, help="Work folder. Use a new one for each checkpoint")
    ap.add_argument("--ckpt", default="", help="Checkpoint folder with config.json, projector.pt and lora_adapter/ (prepare only)")
    ap.add_argument("--quant", choices=list(QUANTS), help="Which engine and precision to time (run only)")
    ap.add_argument("--dataset_dir", default="", help=f"Default: {DEFAULT_DATASET}")
    ap.add_argument("--max_new", type=int, default=56, help="Answer limit in tokens for every task except direction")
    ap.add_argument("--max_new_direction", type=int, default=180, help="Answer limit in tokens for direction questions")
    ap.add_argument("--model_dir", default="", help="Model folder inside --work, if not the usual one")
    ap.add_argument("--name", default="", help="Name of the result file (default: the --quant value)")
    ap.add_argument("--gpu_util", type=float, default=0.8)
    ap.add_argument("--verify_math", action="store_true", help="Also run verify_worked_math.py on the direction answers")
    ap.add_argument("--dry_run", action="store_true", help="Check settings, questions and answer limits on CPU, then stop")
    a = ap.parse_args(argv)
    if a.mode == "prepare" and not a.ckpt:
        ap.error("prepare needs --ckpt")
    if a.mode == "run" and not a.quant:
        ap.error("run needs --quant")
    if min(a.max_new, a.max_new_direction) < 1 or max(a.max_new, a.max_new_direction) >= MAX_MODEL_LEN:
        ap.error(f"answer limits must be between 1 and {MAX_MODEL_LEN - 1}")
    if not 0 < a.gpu_util <= 1:
        ap.error("--gpu_util must be above 0 and at most 1")
    a.name = a.name or a.quant or "prepare"
    return a


def cap_for(task: str, a: argparse.Namespace) -> int:
    return a.max_new_direction if task == "perspective" else a.max_new


def latency_stats(ms: list[float]) -> dict[str, float]:
    """Same definitions as stats() in speed_v3_3c.py, so the numbers can be compared."""
    s = sorted(ms)
    return {"mean_ms": round(statistics.mean(s), 1), "median_ms": round(statistics.median(s), 1), "p95_ms": round(s[int(0.95 * (len(s) - 1))], 1)}


def summarize(recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Speed for all questions, all short answers together, and each task."""
    groups = {"overall": recs, "short_answers": [r for r in recs if r["task"] != "perspective"], **{t: [r for r in recs if r["task"] == t] for t in TASKS}}
    out = {}
    for name, g in groups.items():
        if g:
            n = [r["n_tokens"] for r in g]
            out[name] = {"n": len(g), **latency_stats([r["latency_ms"] for r in g]), "mean_tokens": round(statistics.mean(n), 1), "max_tokens": max(n),
                         "tokens_per_s": round(1000 * sum(n) / sum(r["latency_ms"] for r in g), 1), "cut_off": sum(r["cut_off"] for r in g)}
    return out


def speed_table(s: dict[str, dict[str, Any]]) -> str:
    out = ["| Questions | n | Mean ms | Median ms | p95 ms | Tokens (mean / max) | Tokens/s | Cut off |", "| :--- |" + " ---: |" * 7]
    out += [f"| {k} | {v['n']} | {v['mean_ms']:.0f} | {v['median_ms']:.0f} | {v['p95_ms']:.0f} | {v['mean_tokens']} / {v['max_tokens']} | {v['tokens_per_s']} | {v['cut_off']} |" for k, v in s.items()]
    return "\n".join(out)


def accuracy_table(acc: dict[str, dict[str, Any]]) -> str:
    keys = (("grounding_acc", "Grounding"), ("distance_norm_mae", "Dist. MAE, norm"), ("nearest_acc", "Nearest"), ("perspective_exact_acc", "Octant exact"),
            ("perspective_bearing_mae_deg", "Bearing MAE, deg"), ("color_acc", "Color"))
    show = lambda k, v: "n/a" if v is None else f"{100 * v:.2f}%" if k.endswith("_acc") else f"{v:.4g}"
    return "\n".join(["| Split | " + " | ".join(n for _, n in keys) + " |", "| :--- |" + " ---: |" * len(keys)]
                     + [f"| {sp} | " + " | ".join(show(k, m.get(k)) for k, _ in keys) + " |" for sp, m in acc.items()])


def load_rows(dataset_dir: str) -> dict[str, list[dict[str, Any]]]:
    """The locked questions, in the order of speed_v3_3c.py and run_eval_v3_3a.py."""
    rd = lambda f: [json.loads(x) for x in (Path(dataset_dir) / f).read_text(encoding="utf-8").splitlines() if x.strip()]
    return {"heldout_3dgs": rd("test_heldout_3dgs.jsonl"), "val_scannet": select_balanced_val(rd("val_scannet.jsonl"), per_task=32, seed=42)}


def prompt_text(n_objects: int, question: str) -> str:
    from native_3dgs_llm import build_scene_prefix
    return f"<|im_start|>user\n{build_scene_prefix(n_objects)}\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def check_rows(splits: dict[str, list[dict[str, Any]]], a: argparse.Namespace) -> int:
    """Raise if a question cannot be asked as written. Returns the longest possible prompt plus answer, in tokens."""
    import re
    from native_3dgs_llm import OBJ_POS_TOKEN, OBJ_SEM_TOKEN
    longest = 0
    for sp, rows in splits.items():
        if not rows:
            raise ValueError(f"{sp} has no questions")
        for i, r in enumerate(rows):
            where = f"{sp} question {i}"
            missing = {"scene_id", "task", "question", "answer", "meta", "perm", "yaw_deg"} - set(r)
            if missing:
                raise ValueError(f"{where}: missing {sorted(missing)}")
            if r["task"] not in TASKS:
                raise ValueError(f"{where}: unknown task '{r['task']}'")
            n = len(r["perm"])
            if sorted(r["perm"]) != list(range(n)):
                raise ValueError(f"{where}: perm is not a shuffle of {n} objects")
            if any(int(x) >= n for x in re.findall(r"\[(\d+)\]", r["question"])):
                raise ValueError(f"{where}: asks about an object that is not in the scene")
            text = prompt_text(n, r["question"])
            if (text.count(OBJ_SEM_TOKEN), text.count(OBJ_POS_TOKEN)) != (n, n):
                raise ValueError(f"{where}: the prompt does not hold one token pair per object")
            special = re.findall(r"<\|\w+\|>", text)  # one token each; ordinary text never needs more than one token per character
            bound = len(special) + len(text) - sum(map(len, special)) + cap_for(r["task"], a)
            if bound > MAX_MODEL_LEN:
                raise ValueError(f"{where}: prompt and answer may need {bound} tokens, over the limit of {MAX_MODEL_LEN}")
            longest = max(longest, bound)
    return longest


def check_features(scenes: dict[str, Any], splits: dict[str, list[dict[str, Any]]], fused: bool) -> None:
    want = {"uni3d": 1024, "color_6d": 6, "geom_6d": 6, **({"crop2d": 768} if fused else {})}
    for r in (r for rows in splits.values() for r in rows):
        for k, width in want.items():
            shape = tuple(scenes[r["scene_id"]][k].shape)
            if shape != (len(r["perm"]), width):
                raise ValueError(f"{r['scene_id']}: {k} has shape {shape}, expected {(len(r['perm']), width)}")


def missing_files(a: argparse.Namespace) -> list[str]:
    W = Path(a.work)
    if a.mode == "prepare":
        need = [Path(a.ckpt) / f for f in ("config.json", "projector.pt", "lora_adapter")]
    else:
        need = [W / EMBEDS, W / (a.model_dir or QUANTS[a.quant][1]) / "config.json"]
    return [str(p) for p in need if not p.exists()]


def dry_run(a: argparse.Namespace) -> dict[str, Any]:
    """Never imports vLLM and never touches CUDA."""
    folder = Path(a.dataset_dir or DEFAULT_DATASET)
    if a.dataset_dir and not folder.is_dir():
        raise SystemExit(f"--dataset_dir does not exist: {folder}")
    if folder.is_dir():
        splits = load_rows(str(folder))
        print(f"Questions: {folder}\nPrompts: OK, prompt plus answer needs at most {check_rows(splits, a)} of {MAX_MODEL_LEN} tokens")
        if importlib.util.find_spec("torch") and (folder / "scene_features.pt").exists():
            import torch
            cfg = Path(a.ckpt) / "config.json"
            fused = a.mode == "prepare" and cfg.exists() and bool(json.loads(cfg.read_text()).get("use_2d_crop_fusion"))
            check_features(torch.load(folder / "scene_features.pt", map_location="cpu", weights_only=False), splits, fused)
            print("Object features: OK")
        else:
            print("Object features: NOT CHECKED (needs torch and scene_features.pt)")
    else:
        splits = json.loads(COMMITTED.read_text(encoding="utf-8"))["per_question"]
        print(f"Questions: {COMMITTED.name}, because {folder} does not exist here\nPrompt and feature shapes: NOT CHECKED (they need the dataset)")
    routing = {t: {"n": sum(r["task"] == t for rows in splits.values() for r in rows), "limit": cap_for(t, a)} for t in TASKS}
    for t, v in routing.items():
        print(f"  {t:<12} {v['n']:>3} questions, at most {v['limit']} new tokens")
    n = sum(map(len, splits.values()))
    if n != 240 or n != sum(v["n"] for v in routing.values()):
        raise ValueError(f"Expected the 240 locked questions, found {n}")
    if a.mode == "run":
        engine, folder_name, online = QUANTS[a.quant]
        print(f"Engine: {engine} | model folder: {a.model_dir or folder_name} | online quantization: {online or 'none'} | result: {Path(a.work) / (a.name + '.json')}")
    missing = missing_files(a)
    print("Files: OK" if not missing else "Files still missing for the real run:\n  " + "\n  ".join(missing))
    print("DRY_RUN_OK")
    return {"routing": routing, "missing": missing}


def prepare(a: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from native_3dgs_llm import FourierPositionalEncoder3D, build_semantic_input, inject_3d_soft_tokens, load_v3_projector, rotate_geom_6d_z_yaw
    W, ds = Path(a.work), a.dataset_dir or DEFAULT_DATASET
    W.mkdir(parents=True, exist_ok=True)
    cfg, source = json.loads((Path(a.ckpt) / "config.json").read_text()), W / "merged_from.json"
    base, me = cfg.get("model_id", "Qwen/Qwen3-4B"), str(Path(a.ckpt).resolve())
    if (W / "merged").exists():
        if not source.exists() or json.loads(source.read_text())["ckpt"] != me:
            raise SystemExit(f"{W / 'merged'} is unfinished or belongs to another checkpoint. Use a new --work folder.")
        print("Merged model already there, reusing it")
    else:
        subprocess.run([sys.executable, str(HERE / "speed_v3_3c.py"), "merge", "--ckpt", a.ckpt, "--base", base, "--dataset_dir", ds, "--work", str(W)], check=True)
        source.write_text(json.dumps({"ckpt": me, "base": base}))
    splits = load_rows(ds)
    check_rows(splits, a)
    rows = [r for v in splits.values() for r in v]
    tok = AutoTokenizer.from_pretrained(W / "merged")
    llm = AutoModelForCausalLM.from_pretrained(W / "merged", dtype=torch.bfloat16, device_map="cuda").eval()
    emb, sid, pid = llm.get_input_embeddings(), tok.convert_tokens_to_ids("<|obj_sem|>"), tok.convert_tokens_to_ids("<|obj_pos|>")
    proj, _ = load_v3_projector(a.ckpt)  # no dtype given: use the precision it was trained in, like the evaluator
    proj.eval(); dt, fused, enc = next(proj.parameters()).dtype, bool(cfg.get("use_2d_crop_fusion", False)), FourierPositionalEncoder3D().cuda()
    scenes = torch.load(f"{ds}/scene_features.pt", map_location="cpu", weights_only=False)
    check_features(scenes, splits, fused)
    out, ms = [], []
    with torch.no_grad():
        for r in rows:
            torch.cuda.synchronize(); t = time.perf_counter()
            sc, pm = scenes[r["scene_id"]], r["perm"]
            sem = build_semantic_input(sc["uni3d"][pm], sc["color_6d"][pm], sc["crop2d"][pm] if fused else None, fused).cuda().to(dt)
            geo = torch.from_numpy(rotate_geom_6d_z_yaw(sc["geom_6d"][pm].numpy(), r["yaw_deg"])).cuda()
            s, p = proj(sem, enc(geo).to(dt))
            ids = tok(prompt_text(len(pm), r["question"]), return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            e = inject_3d_soft_tokens(ids, emb(ids), [s], [p], sid, pid)[0]
            torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1000); out.append(e.cpu())
    renders = sum(int(scenes[s]["renders_2d_count"]) for s in {r["scene_id"] for r in rows}) if fused else 0
    torch.save({"embeds": out, "eos": tok.convert_tokens_to_ids("<|im_end|>"), "questions": [r["question"] for r in rows], "projector_dtype": str(dt),
                "prompt_ms": latency_stats(ms[5:]), "version": cfg.get("version"), "ckpt": me, "fused": fused, "renders_2d_count": renders}, W / EMBEDS)
    print("PREPARE_DONE", {"projector": str(dt), "prompts": len(out), **latency_stats(ms[5:])})


Engine = Callable[[Any, int], "tuple[str, int, bool]"]  # (prompt embeddings, answer limit) -> (text, tokens written, cut off?)


def hf_engine(model_dir: Path, eos: int) -> Engine:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    llm = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()

    @torch.no_grad()
    def one(e, cap):
        e = e[None].to(llm.device)
        o = llm.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=llm.device), max_new_tokens=cap, do_sample=False,
                         eos_token_id=[eos], pad_token_id=tok.pad_token_id)[0].tolist()
        return tok.decode(o, skip_special_tokens=True).strip(), len(o), o[-1] != eos
    return one


def vllm_engine(model_dir: Path, eos: int, online: str, gpu_util: float) -> Engine:
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(model_dir), dtype="bfloat16", enable_prompt_embeds=True, max_model_len=MAX_MODEL_LEN, max_num_seqs=1,
              gpu_memory_utilization=gpu_util, enable_prefix_caching=False, **({"quantization": online} if online else {}))

    def one(e, cap):
        o = llm.generate({"prompt_embeds": e}, SamplingParams(temperature=0.0, max_tokens=cap, stop_token_ids=[eos]), use_tqdm=False)[0].outputs[0]
        return o.text.strip(), len(o.token_ids), o.finish_reason == "length"
    return one


def time_questions(splits: dict[str, list[dict[str, Any]]], embeds: list, one: Engine, a: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    """Ask every question once, each with its own answer limit. Records have the format of run_eval_v3_3a.py."""
    rows = [r for v in splits.values() for r in v]
    direction = next((i for i, r in enumerate(rows) if r["task"] == "perspective"), 0)
    for i in [*range(min(4, len(rows))), direction]:  # warm up on both answer lengths; not timed
        one(embeds[i], cap_for(rows[i]["task"], a))
    out, i = {}, 0
    for sp, v in splits.items():
        out[sp] = []
        for r in v:
            t = time.perf_counter()
            text, n, cut = one(embeds[i], cap_for(r["task"], a))
            ms = (time.perf_counter() - t) * 1000; i += 1
            out[sp].append({"scene_id": r["scene_id"], "task": r["task"], "question": r["question"], "gt_answer": r["answer"], "pred_answer": text, "meta": r["meta"],
                            "score": score_prediction(r, text), "latency_ms": round(ms, 3), "n_tokens": n, "cut_off": bool(cut)})
    return out


def build_report(a: argparse.Namespace, records: dict[str, list[dict[str, Any]]], extra: dict[str, Any]) -> dict[str, Any]:
    flat = [r for v in records.values() for r in v]
    speed = summarize(flat)
    res = {"name": a.name, "quant": a.quant, "limits": {"max_new": a.max_new, "max_new_direction": a.max_new_direction}, **extra,
           **{k: speed["overall"][k] for k in ("mean_ms", "median_ms", "p95_ms", "mean_tokens", "tokens_per_s", "cut_off")},
           "speed": speed, "accuracy": {sp: aggregate_metrics(v) for sp, v in records.items()}, "texts": [r["pred_answer"] for r in flat], "records": records}
    print(f"\n{a.name}: speed\n\n{speed_table(speed)}\n\nAccuracy\n\n{accuracy_table(res['accuracy'])}")
    if speed["overall"]["cut_off"]:
        print(f"\nWARNING: {speed['overall']['cut_off']} answers hit their limit. Raise --max_new or --max_new_direction before trusting these scores.")
    return res


def save_report(a: argparse.Namespace, res: dict[str, Any]) -> Path:
    """Save the timings first, so a problem in the optional maths check cannot lose a finished run."""
    out = Path(a.work) / f"{a.name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.verify_math:
        import verify_worked_math as vm
        ds = Path(a.dataset_dir or DEFAULT_DATASET)
        res["worked_math"] = vm.analyze(res, positions=vm.TruePositions.from_dir(str(ds)) if (ds / "scene_features.pt").exists() else None)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("\n" + vm.table(res["worked_math"]))
    return out


def run(a: argparse.Namespace) -> None:
    missing = missing_files(a)
    if missing:
        raise SystemExit("Missing: " + ", ".join(missing) + ". Run 'prepare' first (and quantize_w4_v3_3c.py for w4_vllm).")
    import torch
    W, (engine, folder, online) = Path(a.work), QUANTS[a.quant]
    d = torch.load(W / EMBEDS, weights_only=False)
    splits = load_rows(a.dataset_dir or DEFAULT_DATASET)
    check_rows(splits, a)
    if d["questions"] != [r["question"] for v in splits.values() for r in v]:
        raise SystemExit("The prepared prompts belong to other questions. Run 'prepare' again with this --dataset_dir.")
    safety = enforce_zero_api(d["renders_2d_count"], d["fused"])  # before vLLM starts: vLLM loads the openai package but calls no API
    model, t = W / (a.model_dir or folder), time.time()
    one = hf_engine(model, d["eos"]) if engine == "hf" else vllm_engine(model, d["eos"], online, a.gpu_util)
    load_s = round(time.time() - t, 1)
    records = time_questions(splits, d["embeds"], one, a)
    res = build_report(a, records, {"load_s": load_s, "safety": safety, **{k: d[k] for k in ("version", "ckpt", "projector_dtype", "prompt_ms")}})
    print(f"\nRUN_DONE {save_report(a, res)}")


def main(argv: list[str] | None = None) -> Any:
    a = parse_args(argv)
    return dry_run(a) if a.dry_run else prepare(a) if a.mode == "prepare" else run(a)


if __name__ == "__main__":
    main()
