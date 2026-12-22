"""
dev_check_v3_5.py - Score a checkpoint on dev_fresh.jsonl (new questions on training rooms). Chooses between answer styles;
the locked evaluation splits are never read here. Zero external API calls.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import FourierPositionalEncoder3D, build_scene_prefix, inject_3d_soft_tokens, load_v3_projector, setup_qwen3_4b
from run_eval_v3_3a import score_prediction
from run_train_v3_3a import Native3DQADataset


def step_errors(gt: str, pred: str) -> dict:
    """Where does the working go wrong? Mean absolute error of each written step, read from the text."""
    xy = lambda s: [tuple(map(float, m)) for m in re.findall(r"\] at \((-?[\d.]+), (-?[\d.]+)\)", s)]
    ang = lambda s: [int(x) for x in re.findall(r"(?:heading|Bearing) (-?\d+) deg", s)]
    a, b, p, q = xy(gt), xy(pred), ang(gt), ang(pred)
    out = {"parsed": len(a) == len(b) and len(p) == len(q)}
    if out["parsed"]:
        out["coord"] = sum(math.dist(u, v) for u, v in zip(a, b)) / len(a)
        for n, u, v in zip(("facing", "target", "bearing") if len(p) == 3 else ("bearing",), p, q):
            out[n] = min(abs(u - v) % 360, 360 - abs(u - v) % 360)
        if len(q) == 3:
            gap = abs((q[0] - q[1]) - q[2]) % 360
            out["subtraction_ok"] = min(gap, 360 - gap) <= 1
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--rows", default="dev_fresh.jsonl"); ap.add_argument("--bs", type=int, default=25); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, cfg = torch.device("cuda"), json.loads(Path(f"{a.ckpt}/config.json").read_text())
    llm, tok, sid, pid = setup_qwen3_4b(cfg["model_id"], stage=1, adapter_dir=f"{a.ckpt}/lora_adapter")
    llm.gradient_checkpointing_disable(); llm.config.use_cache = True; llm.eval()
    proj, _ = load_v3_projector(a.ckpt, device=dev); proj.eval(); dt = next(proj.parameters()).dtype
    enc = FourierPositionalEncoder3D().to(dev)
    packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    ds = Native3DQADataset(f"{a.dataset_dir}/{a.rows}", packed, tok, use_2d_fusion=cfg["use_2d_crop_fusion"])
    eos, recs = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id], []
    for st in range(0, len(ds), a.bs):
        rows = ds.rows[st:st + a.bs]; pr, ps = [], []
        for i, r in enumerate(rows):
            _, _, sem, geo = ds[st + i]
            pr.append(proj(sem.to(dev).to(dt), enc(geo.to(dev)).to(dt)))
            ps.append(tok(f"<|im_start|>user\n{build_scene_prefix(len(geo))}\n{r['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).input_ids)
        n = max(map(len, ps))  # left padding, so every answer starts at the same place
        ids = torch.tensor([[tok.pad_token_id] * (n - len(p)) + p for p in ps], device=dev)
        att = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in ps], device=dev)
        emb = inject_3d_soft_tokens(ids, llm.get_input_embeddings()(ids), [p[0] for p in pr], [p[1] for p in pr], sid, pid)
        gen = llm.generate(inputs_embeds=emb, attention_mask=att, max_new_tokens=180, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos)
        recs += [{"task": r["task"], "gt": r["answer"], "pred": t.strip(), "score": score_prediction(r, t)} for r, t in zip(rows, tok.batch_decode(gen, skip_special_tokens=True))]
    d = [r for r in recs if r["task"] == "perspective"]; e = [r["score"] for r in recs if r["task"] == "distance" and r["score"].get("parsed")]
    avg = lambda v: round(float(sum(v)) / len(v), 4) if v else None
    steps = [step_errors(r["gt"], r["pred"]) for r in d]
    res = {"n_direction": len(d), "exact": avg([r["score"]["correct"] for r in d]), "within_45": avg([r["score"]["adjacent_correct"] for r in d]),
           "answers": dict(Counter(str(r["score"]["pred_oct"]) for r in d).most_common()), "truth": dict(Counter(r["score"]["gt_oct"] for r in d).most_common()),
           "n_distance": len(e), "distance_mae": avg([x["norm_abs_err"] for x in e]),
           "mean_step_error": {k: avg([s[k] for s in steps if k in s]) for k in ("parsed", "coord", "facing", "target", "subtraction_ok", "bearing")}, "records": recs}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=1)); print("\n".join(f"GT   {r['gt']}\nPRED {r['pred']}" for r in d[:3])); print("DEV_DONE")


if __name__ == "__main__":
    main()
