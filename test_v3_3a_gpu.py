"""
test_v3_3a_gpu.py - Live GPU unit test for the v3.3A fused projector, run before any long training job.

Checks on real training rows: every fused input block receives gradient, a saved checkpoint reloads with
exactly 0.0 output difference, and switching the toggle off restores the 1030-d pure-3D path.
"""

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (
    COLOR_FEAT_DIM, CROP2D_FEAT_DIM, POS_INPUT_DIM, SEM_INPUT_DIM, UNI3D_FEAT_DIM,
    DisentangledProjector3D, FourierPositionalEncoder3D, build_semantic_input, inject_3d_soft_tokens,
    load_v3_projector, save_v3_checkpoint, semantic_input_dim, setup_qwen3_4b,
)
from run_train_v3_3a import Native3DQADataset, collate_3d

DS = sys.argv[1] if len(sys.argv) > 1 else "/content/v3_3a_dataset"
V32 = "/content/checkpoints_v3_2/stage2_final"
dev, bf16 = torch.device("cuda"), torch.bfloat16
torch.manual_seed(0)
res = {}

packed = torch.load(f"{DS}/scene_features.pt", map_location="cpu", weights_only=False)
missing = [s for s, r in packed.items() if "crop2d" not in r or r["crop2d"].shape != (len(r["labels"]), CROP2D_FEAT_DIM)]
assert not missing, f"scenes without valid crop2d: {missing[:5]}"
assert all(torch.isfinite(r["crop2d"]).all() for r in packed.values())

llm, tok, sem_id, pos_id = setup_qwen3_4b(stage=2)
pos_enc = FourierPositionalEncoder3D().to(dev)
d_sem = semantic_input_dim(True)
assert d_sem == SEM_INPUT_DIM + CROP2D_FEAT_DIM == 1798
proj = DisentangledProjector3D(d_sem, POS_INPUT_DIM).to(dev, dtype=bf16)
ds = Native3DQADataset(f"{DS}/stage2_train.jsonl", packed, tok, use_2d_fusion=True, aug_prob=0.5)
ids, lbls, attn, sem_l, geo_l = collate_3d([ds[i] for i in range(4)], tok.pad_token_id)
ids, lbls, attn = ids.to(dev), lbls.to(dev), attn.to(dev)
assert all((ids[b] == sem_id).sum() == len(sem_l[b]) == (ids[b] == pos_id).sum() for b in range(4))

llm.train()
pairs = [proj(x.to(dev).to(bf16), pos_enc(g.to(dev)).to(bf16)) for x, g in zip(sem_l, geo_l)]
emb = inject_3d_soft_tokens(ids, llm.get_input_embeddings()(ids), [p[0] for p in pairs], [p[1] for p in pairs], sem_id, pos_id)
loss = llm(inputs_embeds=emb, attention_mask=attn, labels=lbls).loss
loss.backward()
gate, up = proj.sem_proj.w_gate.weight.grad.float(), proj.sem_proj.w_up.weight.grad.float()
blocks = {"uni3d": slice(0, UNI3D_FEAT_DIM), "color": slice(UNI3D_FEAT_DIM, UNI3D_FEAT_DIM + COLOR_FEAT_DIM), "crop2d": slice(SEM_INPUT_DIM, d_sem)}
res["loss"] = round(float(loss), 4)
res["grad_norms"] = {k: float(f"{(gate[:, s].norm() + up[:, s].norm()).item():.4g}") for k, s in blocks.items()}
res["grad_norms"]["pos_proj"] = float(f"{proj.pos_proj.w_down.weight.grad.float().norm().item():.4g}")
res["grad_norms"]["lora_B"] = float(f"{sum(p.grad.float().norm().item() for n, p in llm.named_parameters() if 'lora_B' in n and p.grad is not None):.4g}")
assert all(v > 0 for v in res["grad_norms"].values()), res["grad_norms"]
zero = [n for n, p in proj.named_parameters() if p.grad is None or float(p.grad.float().norm()) == 0.0]
assert not zero, f"projector params without gradient: {zero}"

proj.eval()
x, g = sem_l[0].to(dev).to(bf16), pos_enc(geo_l[0].to(dev)).to(bf16)
with tempfile.TemporaryDirectory() as td, torch.no_grad():
    a = proj(x, g)
    save_v3_checkpoint(td, proj, None, {"projector_type": "disentangled_2tok", "d_sem_in": d_sem, "d_pos_in": POS_INPUT_DIM, "use_2d_crop_fusion": True})
    re, cfg = load_v3_projector(td, device=dev, dtype=bf16)
    b = re.eval()(x, g)
    res["reload_max_abs_diff"] = max(float((p.float() - q.float()).abs().max()) for p, q in zip(a, b))
assert res["reload_max_abs_diff"] == 0.0 and cfg["use_2d_crop_fusion"] is True

sc = packed["presello_room"]
off = build_semantic_input(sc["uni3d"], sc["color_6d"], sc["crop2d"], use_2d_crop_fusion=False)
assert off.shape[-1] == semantic_input_dim(False) == 1030 and torch.equal(off, torch.cat([sc["uni3d"], sc["color_6d"]], -1))
if Path(V32).exists():
    old, _ = load_v3_projector(V32, device=dev, dtype=bf16)
    old(off.to(dev).to(bf16), pos_enc(sc["geom_6d"].to(dev)).to(bf16))
    res["v3_2_checkpoint_loads_in_pure3d_mode"] = True
try:
    build_semantic_input(sc["uni3d"], sc["color_6d"], None, True)
    raise SystemExit("fusion without crops should have failed")
except ValueError:
    res["fusion_without_crops_raises"] = True
res["sem_proj_params"] = sum(p.numel() for p in proj.sem_proj.parameters())
res["total_proj_params"] = sum(p.numel() for p in proj.parameters())
res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
Path(f"{DS}/gpu_unit_test.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2)); print("=== V3.3A GPU UNIT TEST PASSED ===")
