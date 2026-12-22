"""
color_test_v3_7.py - Why did color answers drop after v3.2? Bigger color test, plus a check of what the object token holds.

v3.3A added two inputs at once: 2D crop features and 3DGS-style point augmentation (which also shifts colors).
For every ScanNet object the correct color name is a fixed formula of the mean RGB that is already part of the <|obj_sem|> input.

Questions (one per object):
  new_train  training-room objects whose color was never asked in training
  val        every object in the 5 locked ScanNet rooms (never trained on)

Rule, fixed before the new runs existed (0.6B, everything else as in v3.5). A change counts as a cause if undoing it
  1. raises exact accuracy on new_train by at least 5 points with McNemar p < 0.05, and
  2. lands above all three earlier 0.6B models that have both inputs (v3.3C, v3.4, v3.5), which show the run-to-run spread.
no_crop vs. v3.5 tests the crops. no_crop_no_aug vs. no_crop tests the augmentation. If neither passes, the cause is elsewhere.

Token check: a ridge regression reads mean RGB back from <|obj_sem|> (fitted on training objects, scored on the unseen rooms),
and the color formula turns it into a name. High accuracy there means the token holds the color and the LLM fails to use it.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (FourierPositionalEncoder3D, build_scene_prefix, build_semantic_input, dominant_color_name_from_rgb,
                             inject_3d_soft_tokens, load_v3_projector, setup_qwen3_4b)
from run_eval_v3_3a import score_prediction

VAL = ("scene0005_00", "scene0013_00", "scene0014_00", "scene0016_00", "scene0024_00")
HELD = ("presello_room", "my_room")


def build_questions(packed: dict, dataset_dir: str) -> dict[str, list[dict]]:
    asked = set()
    for f in ("stage1_train.jsonl", "stage2_train.jsonl"):
        for ln in Path(f"{dataset_dir}/{f}").read_text().splitlines():
            r = json.loads(ln)
            if r["task"] == "color":
                asked.add((r["scene_id"], r["perm"][r["meta"]["obj_id"]]))
    out, rng = {"new_train": [], "val": []}, random.Random(0)
    for sid in sorted(packed):
        sc = packed[sid]
        if sid in HELD or sc["domain"] != "indoor":
            continue
        perm = list(range(len(sc["labels"]))); rng.shuffle(perm)
        for slot, obj in enumerate(perm):
            c = sc["color_names"][obj]
            assert dominant_color_name_from_rgb(*[float(v) for v in sc["color_6d"][obj][:3]]) == c
            if sid in VAL or (sid, obj) not in asked:
                out["val" if sid in VAL else "new_train"].append({"scene_id": sid, "perm": perm, "yaw_deg": 0.0, "task": "color", "question": f"What is the dominant color of [{slot}]?",
                                                                 "answer": f"[{slot}] ({sc['labels'][obj]}) is {c}.", "meta": {"obj_id": slot, "color": c}})
    return out


@torch.no_grad()
def token_check(proj, packed: dict, use_2d: bool, dev) -> dict:
    dt = next(proj.parameters()).dtype
    def grab(sids):
        x, y, n = [], [], []
        for s in sids:
            sc = packed[s]; sem = build_semantic_input(sc["uni3d"], sc["color_6d"], sc["crop2d"] if use_2d else None, use_2d)
            x.append(proj.sem_proj(sem.to(dev).to(dt)).double()); y.append(sc["color_6d"][:, :3].to(dev).double()); n += sc["color_names"]
        return torch.cat(x), torch.cat(y), n
    X, Y, _ = grab([s for s in sorted(packed) if s not in VAL + HELD and packed[s]["domain"] == "indoor"]); Z, W, names = grab(VAL)
    mx, sx, my = X.mean(0), X.std(0) + 1e-8, Y.mean(0); A = (X - mx) / sx
    w = torch.linalg.solve(A.T @ A + 100.0 * torch.eye(A.shape[1], device=dev, dtype=A.dtype), A.T @ (Y - my))
    p = ((Z - mx) / sx) @ w + my
    said = [dominant_color_name_from_rgb(*v) for v in p.tolist()]
    return {"n": len(names), "rgb_r2": round(float(1 - (p - W).pow(2).sum() / (W - W.mean(0)).pow(2).sum()), 4), "rgb_mae": round(float((p - W).abs().mean()), 4),
            "name_accuracy": round(sum(a == b for a, b in zip(said, names)) / len(names), 4)}


@torch.no_grad()
def answer(ckpt: str, qs: dict, packed: dict, bs: int) -> dict:
    dev, cfg = torch.device("cuda"), json.loads(Path(f"{ckpt}/config.json").read_text())
    use_2d = bool(cfg.get("use_2d_crop_fusion", False))
    llm, tok, sid, pid = setup_qwen3_4b(cfg["model_id"], stage=1, adapter_dir=f"{ckpt}/lora_adapter")
    llm.gradient_checkpointing_disable(); llm.config.use_cache = True; llm.eval()
    proj, _ = load_v3_projector(ckpt, device=dev); proj.eval(); dt = next(proj.parameters()).dtype
    enc, eos = FourierPositionalEncoder3D().to(dev), [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    res = {"model_id": cfg["model_id"], "use_2d_crop_fusion": use_2d, "aug_prob": cfg.get("aug_prob", 0.0), "token_check_val": token_check(proj, packed, use_2d, dev)}
    for split, rows in qs.items():
        recs, order = [None] * len(rows), sorted(range(len(rows)), key=lambda i: len(rows[i]["perm"]))
        for st in range(0, len(order), bs):
            ix = order[st:st + bs]; sem, pos, ps = [], [], []
            for i in ix:
                r = rows[i]; sc, pm = packed[r["scene_id"]], r["perm"]
                s, p = proj(build_semantic_input(sc["uni3d"][pm], sc["color_6d"][pm], sc["crop2d"][pm] if use_2d else None, use_2d).to(dev).to(dt), enc(sc["geom_6d"][pm].to(dev)).to(dt))
                sem.append(s); pos.append(p)
                ps.append(tok(f"<|im_start|>user\n{build_scene_prefix(len(pm))}\n{r['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).input_ids)
            n = max(map(len, ps))
            ids = torch.tensor([[tok.pad_token_id] * (n - len(p)) + p for p in ps], device=dev); att = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in ps], device=dev)
            emb = inject_3d_soft_tokens(ids, llm.get_input_embeddings()(ids), sem, pos, sid, pid)
            gen = llm.generate(inputs_embeds=emb, attention_mask=att, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos)
            for i, t in zip(ix, tok.batch_decode(gen, skip_special_tokens=True)):
                sc = score_prediction(rows[i], t); recs[i] = {"gt": sc["gt_color"], "pred": sc["pred_color"], "ok": bool(sc["correct"])}
        res[split] = {"n": len(recs), "accuracy": round(sum(r["ok"] for r in recs) / len(recs), 4), "answers": dict(Counter(str(r["pred"]) for r in recs).most_common()),
                      "truth": dict(Counter(r["gt"] for r in recs).most_common()), "records": recs}
    del llm, proj; gc.collect(); torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=folder ..."); ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    qs, out = build_questions(packed, a.dataset_dir), {}
    for item in a.ckpts:
        name, path = item.split("=", 1); out[name] = answer(path, qs, packed, a.bs)
        Path(a.out).write_text(json.dumps(out))
        print(name, {k: (v if k == "token_check_val" else v["accuracy"]) for k, v in out[name].items() if isinstance(v, dict)}, flush=True)
    print("COLOR_DONE")


if __name__ == "__main__":
    main()
