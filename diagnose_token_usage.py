"""
diagnose_token_usage.py - Does the trained model actually read <|obj_sem|> and <|obj_pos|>?

Measures teacher-forced answer loss per task when one token stream is handed to the wrong object
(rolled by one slot). If scrambling a stream does not raise the loss, the model is ignoring it.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import CROP2D_FEAT_DIM, FourierPositionalEncoder3D, inject_3d_soft_tokens, load_v3_projector, setup_qwen3_4b
from run_train_v3_3a import Native3DQADataset, collate_3d


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
    ap.add_argument("--n_train", type=int, default=240)
    ap.add_argument("--subdir", default="stage2_final")
    ap.add_argument("--model_id", default="", help="Default: the base model named in the checkpoint config")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, bf16 = torch.device("cuda"), torch.bfloat16
    s2 = f"{a.ckpt_dir}/{a.subdir}"
    model_id = a.model_id or json.loads(Path(f"{s2}/config.json").read_text()).get("model_id", "Qwen/Qwen3-4B")
    llm, tok, sid, pid = setup_qwen3_4b(model_id=model_id, stage=1, adapter_dir=f"{s2}/lora_adapter")
    llm.gradient_checkpointing_disable(); llm.eval()
    proj, cfg = load_v3_projector(s2, device=dev); proj.eval(); pdt = next(proj.parameters()).dtype
    fused = bool(cfg.get("use_2d_crop_fusion", False))
    enc = FourierPositionalEncoder3D().to(dev)
    packed = torch.load(f"{a.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    out, per_q = {}, {}
    for split, fn in (("train", "stage2_train.jsonl"), ("val_scannet", "val_scannet.jsonl"), ("heldout_3dgs", "test_heldout_3dgs.jsonl")):
        ds = Native3DQADataset(f"{a.dataset_dir}/{fn}", packed, tok, use_2d_fusion=fused)
        if split == "train":
            ds.rows = random.Random(0).sample(ds.rows, a.n_train)
        res = {}
        for cond in ["normal", "pos_scrambled", "sem_scrambled"] + (["crop_scrambled"] if fused else []):
            by = defaultdict(list); each = []
            for st in range(0, len(ds), 8):
                rows = ds.rows[st:st + 8]
                ids, lb, at, sem, geo = collate_3d([ds[i] for i in range(st, st + len(rows))], tok.pad_token_id)
                if cond == "pos_scrambled":
                    geo = [g.roll(1, 0) for g in geo]
                elif cond == "sem_scrambled":
                    sem = [x.roll(1, 0) for x in sem]
                elif cond == "crop_scrambled":
                    sem = [torch.cat([x[:, :-CROP2D_FEAT_DIM], x[:, -CROP2D_FEAT_DIM:].roll(1, 0)], -1) for x in sem]
                ids, lb, at = ids.to(dev), lb.to(dev), at.to(dev)
                pr = [proj(x.to(dev).to(pdt), enc(g.to(dev)).to(pdt)) for x, g in zip(sem, geo)]
                emb = inject_3d_soft_tokens(ids, llm.get_input_embeddings()(ids), [p[0] for p in pr], [p[1] for p in pr], sid, pid)
                lg = llm(inputs_embeds=emb, attention_mask=at).logits[:, :-1].float()
                ce = F.cross_entropy(lg.transpose(1, 2), lb[:, 1:], ignore_index=-100, reduction="none")
                m = (lb[:, 1:] != -100).float()
                for r, l in zip(rows, ((ce * m).sum(1) / m.sum(1)).tolist()):
                    by[r["task"]].append(l); by["ALL"].append(l); each.append(round(l, 5))
            res[cond] = {t: round(sum(v) / len(v), 4) for t, v in sorted(by.items())}
            per_q.setdefault(split, {"task": [r["task"] for r in ds.rows]})[cond] = each
            print(split, cond, res[cond], flush=True)
        out[split] = res
    out["per_question"] = per_q
    Path(a.out).write_text(json.dumps(out, indent=1)); print("=== DIAG DONE ===")


if __name__ == "__main__":
    main()
