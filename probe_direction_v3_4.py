"""
probe_direction_v3_4.py - Why do direction answers collapse? Separates "the tokens lack the information" from "the LLM does not use it".

1. Token test: decode coordinates from <|obj_pos|> with the training-only coordinate head, then compute direction and distance by formula.
2. Learning test: the LLM answers direction and distance questions it was trained on. If those fail too, the skill was never learned.
"""
import argparse, json, random, sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (CoordinateRecoveryHead, FourierPositionalEncoder3D, build_scene_prefix, compute_octant_relation_zup,
                             inject_3d_soft_tokens, load_v3_projector, setup_qwen3_4b)
from run_eval_v3_3a import score_prediction, select_balanced_val
from run_train_v3_3a import Native3DQADataset

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
ap.add_argument("--n_train", type=int, default=100); ap.add_argument("--out", required=True); a = ap.parse_args()
dev = torch.device("cuda"); cfg = json.loads(Path(f"{a.ckpt}/config.json").read_text())
llm, tok, sid, pid = setup_qwen3_4b(cfg["model_id"], stage=1, adapter_dir=f"{a.ckpt}/lora_adapter"); llm.gradient_checkpointing_disable(); llm.config.use_cache = True; llm.eval()
proj, _ = load_v3_projector(a.ckpt, device=dev); proj.eval(); dt = next(proj.parameters()).dtype; enc = FourierPositionalEncoder3D().to(dev)
head = None
if Path(f"{a.ckpt}/coord_head.pt").exists():
    head = CoordinateRecoveryHead(cfg["d_llm"], cfg["coord_head"], cfg["coord_gain"] or 2.0).to(dev); head.load_state_dict(torch.load(f"{a.ckpt}/coord_head.pt", weights_only=True))
packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
res = {}
with torch.no_grad():
    for name, fn in (("train", "stage2_train.jsonl"), ("val_scannet", "val_scannet.jsonl"), ("heldout_3dgs", "test_heldout_3dgs.jsonl")):
        ds = Native3DQADataset(f"{a.dataset_dir}/{fn}", packed, tok, use_2d_fusion=True)
        if name == "train":
            ds.rows = [r for t in ("perspective", "distance") for r in random.Random(1).sample([r for r in ds.rows if r["task"] == t], a.n_train)]
        elif name == "val_scannet":
            ds.rows = select_balanced_val(ds.rows, per_task=32, seed=42)
        ds.rows = [r for r in ds.rows if r["task"] in ("perspective", "distance")]
        tk, lm, said = {"oct": [], "dist": []}, {"oct": [], "dist": []}, Counter()
        for i, r in enumerate(ds.rows):
            _, _, sem, geo = ds[i]; s, p = proj(sem.to(dev).to(dt), enc(geo.to(dev)).to(dt)); m = r["meta"]
            if head is not None:
                c = head(p)[:, :3].cpu()
                if r["task"] == "perspective":
                    tk["oct"].append(compute_octant_relation_zup(c[m["obs"]].tolist(), c[m["face"]].tolist(), c[m["tgt"]].tolist())["octant"] == m["octant"])
                else:
                    tk["dist"].append(abs(float((c[m["i"]] - c[m["j"]]).norm()) - m["distance"]))
            if name == "train":
                ids = tok(f"<|im_start|>user\n{build_scene_prefix(len(p))}\n{r['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                e = inject_3d_soft_tokens(ids, llm.get_input_embeddings()(ids), [s], [p], sid, pid)
                o = llm.generate(inputs_embeds=e, attention_mask=torch.ones_like(ids), max_new_tokens=56, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
                sc = score_prediction(r, tok.decode(o[0], skip_special_tokens=True))
                if r["task"] == "perspective":
                    lm["oct"].append(sc["correct"]); said[str(sc["pred_oct"])] += 1
                elif sc["parsed"]:
                    lm["dist"].append(sc["norm_abs_err"])
        avg = lambda v: round(sum(v) / len(v), 4) if v else None
        res[name] = {"formula_on_decoded_tokens": {"octant_exact": avg(tk["oct"]), "distance_mae": avg(tk["dist"]), "n": [len(tk["oct"]), len(tk["dist"])]}}
        if name == "train":
            res[name]["llm_on_its_own_training_questions"] = {"octant_exact": avg(lm["oct"]), "octant_answers": dict(said.most_common()), "octant_truth": dict(Counter(r["meta"]["octant"] for r in ds.rows if r["task"] == "perspective").most_common()), "distance_mae": avg(lm["dist"])}
Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("PROBE_DONE")
