"""
speed_v3_3c.py - Phase 3.3C latency benchmark. Every configuration answers the same 240 locked questions, one at a time.

  merge  fold the LoRA adapter into unquantized bf16 weights and save a plain Qwen3 checkpoint
  embeds save the prompt embeddings (text + 3D tokens) so any engine receives identical inputs
  hf     time merged bf16 greedy decoding in Hugging Face
  vllm   time the same prompts in vLLM (run with the separate vLLM environment)
  score  score answers with the normal evaluator and print one table
Latency covers one question from prompt embeddings to finished answer; projector time is reported separately.
"""
import argparse, json, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["merge", "embeds", "hf", "vllm", "score"])
ap.add_argument("--ckpt"); ap.add_argument("--base", default="Qwen/Qwen3-4B")
ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset"); ap.add_argument("--work", required=True)
ap.add_argument("--quant", default="", help="vLLM online quantization, e.g. fp8"); ap.add_argument("--model_dir", default="merged"); ap.add_argument("--name", default="run"); ap.add_argument("--max_new", type=int, default=56)
ap.add_argument("--gpu_util", type=float, default=0.8); ap.add_argument("--compare", nargs="*", default=[])
a = ap.parse_args(); W = Path(a.work); W.mkdir(parents=True, exist_ok=True)


def stats(ms):
    s = sorted(ms); return {"mean_ms": round(statistics.mean(s), 1), "median_ms": round(statistics.median(s), 1), "p95_ms": round(s[int(0.95 * (len(s) - 1))], 1)}


if a.mode == "vllm":
    import torch
    from vllm import LLM, SamplingParams
    d = torch.load(W / "embeds.pt", weights_only=False)
    kw = dict(quantization=a.quant) if a.quant else {}
    t = time.time()
    llm = LLM(model=str(W / a.model_dir), dtype="bfloat16", enable_prompt_embeds=True, max_model_len=1024, max_num_seqs=1, gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False, **kw)
    load = time.time() - t; sp = SamplingParams(temperature=0.0, max_tokens=a.max_new, stop_token_ids=[d["eos"]])
    for e in d["embeds"][:5]: llm.generate({"prompt_embeds": e}, sp, use_tqdm=False)
    ms, texts, n = [], [], []
    for e in d["embeds"]:
        t = time.perf_counter(); o = llm.generate({"prompt_embeds": e}, sp, use_tqdm=False)[0].outputs[0]
        ms.append((time.perf_counter() - t) * 1000); texts.append(o.text.strip()); n.append(len(o.token_ids))
    (W / f"{a.name}.json").write_text(json.dumps({"name": a.name, "load_s": round(load, 1), **stats(ms), "mean_tokens": round(statistics.mean(n), 1), "texts": texts}))
    print("RUN_DONE", a.name, stats(ms)); sys.exit()

import torch
from native_3dgs_llm import FourierPositionalEncoder3D, build_scene_prefix, build_semantic_input, inject_3d_soft_tokens, load_v3_projector, rotate_geom_6d_z_yaw
from run_eval_v3_3a import aggregate_metrics, score_prediction, select_balanced_val

rd = lambda f: [json.loads(l) for l in Path(f"{a.dataset_dir}/{f}").read_text().splitlines() if l.strip()]
held = rd("test_heldout_3dgs.jsonl"); rows = held + select_balanced_val(rd("val_scannet.jsonl"), per_task=32, seed=42)

if a.mode == "merge":
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from native_3dgs_llm import SPECIAL_3D_TOKENS
    tok = AutoTokenizer.from_pretrained(a.base); tok.add_special_tokens({"additional_special_tokens": SPECIAL_3D_TOKENS})
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cuda"); m.resize_token_embeddings(len(tok))
    m = PeftModel.from_pretrained(m, f"{a.ckpt}/lora_adapter").merge_and_unload(); m.to(torch.bfloat16)
    m.save_pretrained(W / "merged"); tok.save_pretrained(W / "merged"); print("MERGE_DONE", sum(p.numel() for p in m.parameters()))
elif a.mode in ("embeds", "hf"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(W / "merged")
    llm = AutoModelForCausalLM.from_pretrained(W / "merged", dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    if a.mode == "embeds":
        proj, cfg = load_v3_projector(a.ckpt, dtype=torch.bfloat16); proj.eval(); fused = bool(cfg.get("use_2d_crop_fusion", False))
        enc = FourierPositionalEncoder3D().cuda(); sc_all = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
        sid, pid = tok.convert_tokens_to_ids("<|obj_sem|>"), tok.convert_tokens_to_ids("<|obj_pos|>"); emb = llm.get_input_embeddings(); out, ms = [], []
        with torch.no_grad():
            for r in rows:
                torch.cuda.synchronize(); t = time.perf_counter(); sc, pm = sc_all[r["scene_id"]], r["perm"]
                sem = build_semantic_input(sc["uni3d"][pm], sc["color_6d"][pm], sc["crop2d"][pm] if fused else None, fused).cuda().bfloat16()
                geo = torch.from_numpy(rotate_geom_6d_z_yaw(sc["geom_6d"][pm].numpy(), r["yaw_deg"])).cuda(); s, p = proj(sem, enc(geo).bfloat16())
                ids = tok(f"<|im_start|>user\n{build_scene_prefix(len(pm))}\n{r['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", return_tensors="pt", add_special_tokens=False).input_ids.cuda()
                e = inject_3d_soft_tokens(ids, emb(ids), [s], [p], sid, pid)[0]; torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1000); out.append(e.cpu())
        torch.save({"embeds": out, "eos": eos}, W / "embeds.pt"); (W / "embeds.json").write_text(json.dumps(stats(ms[5:]))); print("EMBEDS_DONE", stats(ms[5:]))
    else:
        d = torch.load(W / "embeds.pt", weights_only=False); ms, texts, n = [], [], []
        def one(e):
            e = e[None].cuda(); o = llm.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device="cuda"), max_new_tokens=a.max_new, do_sample=False, eos_token_id=[eos], pad_token_id=tok.pad_token_id)
            return tok.decode(o[0], skip_special_tokens=True).strip(), o.shape[1]
        with torch.no_grad():
            for e in d["embeds"][:3]: one(e)
            for e in d["embeds"]:
                t = time.perf_counter(); x, k = one(e); ms.append((time.perf_counter() - t) * 1000); texts.append(x); n.append(k)
        (W / f"{a.name}.json").write_text(json.dumps({"name": a.name, **stats(ms), "mean_tokens": round(statistics.mean(n), 1), "texts": texts})); print("RUN_DONE", a.name, stats(ms))
else:
    ref, res = None, []
    for f in a.compare:
        d = json.loads(Path(f).read_text())
        if "records" in d:  # normal evaluator output (current NF4 + LoRA path)
            rec = d["records"]["heldout_3dgs"] + d["records"]["val_scannet"]; assert [r["question"] for r in rec] == [r["question"] for r in rows]
            d = {"name": Path(f).stem, **stats([r["latency_ms"] for r in rec]), "texts": [r["pred_answer"] for r in rec]}
        S = [{"task": r["task"], "score": score_prediction(r, t)} for r, t in zip(rows, d["texts"])]
        ref = ref or d["texts"]
        res.append({k: v for k, v in d.items() if k != "texts"} | {"file": f, "same_answer_as_first": round(sum(x == y for x, y in zip(ref, d["texts"])) / len(ref), 4),
                   "heldout_3dgs": aggregate_metrics(S[:len(held)]), "val_scannet": aggregate_metrics(S[len(held):])})
        print("ROW", json.dumps({k: v for k, v in res[-1].items() if k not in ("heldout_3dgs", "val_scannet")}))
    (W / f"{a.name}.json").write_text(json.dumps(res, indent=1)); print("SCORE_DONE")
