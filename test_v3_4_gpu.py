"""
test_v3_4_gpu.py - Live GPU checks for the v3.4 position-token repair, run before any long training job.

1. Projector weights and optimizer state stay fp32, and tokens become bf16 only when injected into the LLM.
2. The coordinate loss trains the position branch only; the language loss still trains both branches.
3. Starting from v3.3C's collapsed Stage 1 projector, does the coordinate loss alone pull the tokens apart, per head type?
4. A saved fp32 checkpoint reloads as fp32 with exactly 0.0 output difference.
"""

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (
    POS_INPUT_DIM, CoordinateRecoveryHead, DisentangledProjector3D, FourierPositionalEncoder3D, inject_3d_soft_tokens,
    load_v3_projector, position_token_spread, save_v3_checkpoint, semantic_input_dim, setup_qwen3_4b,
)
from run_train_v3_3a import Native3DQADataset, collate_3d

DS, V33C = "/content/v3_3a_dataset", "/content/checkpoints_v3_3c_student/stage1"
dev, f32 = torch.device("cuda"), torch.float32
torch.manual_seed(0)
res = {}
packed = torch.load(f"{DS}/scene_features.pt", map_location="cpu", weights_only=False)
llm, tok, sid, pid = setup_qwen3_4b("Qwen/Qwen3-0.6B", stage=2)
d = int(llm.config.hidden_size); enc = FourierPositionalEncoder3D().to(dev)
ds = Native3DQADataset(f"{DS}/stage2_train.jsonl", packed, tok, use_2d_fusion=True)
train_ids = sorted({r["scene_id"] for r in ds.rows})
geo_all = torch.cat([packed[s]["geom_6d"] for s in train_ids]).float()
res["largest_training_coordinate_offset"] = round(float((geo_all - geo_all.mean(0)).norm(dim=-1).max()), 3)

proj = DisentangledProjector3D(semantic_input_dim(True), POS_INPUT_DIM, d, d).to(dev, dtype=f32)
head = CoordinateRecoveryHead(d).to(dev)
opt = torch.optim.AdamW([*proj.parameters(), *head.parameters()], lr=1e-3)
ids, lbl, att, sem, geo = collate_3d([ds[i] for i in range(4)], tok.pad_token_id)
pr = [proj(x.to(dev), enc(g.to(dev))) for x, g in zip(sem, geo)]
emb = inject_3d_soft_tokens(ids.to(dev), llm.get_input_embeddings()(ids.to(dev)), [p[0] for p in pr], [p[1] for p in pr], sid, pid)
res["dtypes"] = {"projector_tokens": str(pr[0][1].dtype), "injected_embeddings": str(emb.dtype)}
assert pr[0][1].dtype == f32 and emb.dtype == torch.bfloat16
aux = torch.nn.functional.mse_loss(head(torch.cat([p[1] for p in pr])), torch.cat(geo).to(dev).float())
aux.backward(retain_graph=True)
gn = lambda m: float(sum(p.grad.float().norm() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5)
res["coord_loss_grad"] = {"pos_proj": gn(proj.pos_proj), "sem_proj": gn(proj.sem_proj)}
assert res["coord_loss_grad"]["pos_proj"] > 0 and res["coord_loss_grad"]["sem_proj"] == 0
opt.zero_grad(set_to_none=True)
llm(inputs_embeds=emb, attention_mask=att.to(dev), labels=lbl.to(dev)).loss.backward()
res["language_loss_grad"] = {"pos_proj": gn(proj.pos_proj), "sem_proj": gn(proj.sem_proj)}
assert min(res["language_loss_grad"].values()) > 0
opt.step()
kinds = {str(v.dtype) for s in opt.state.values() for v in s.values() if torch.is_tensor(v) and v.ndim} | {str(p.dtype) for p in proj.parameters()}
res["weight_and_optimizer_dtypes"] = sorted(kinds); assert kinds == {"torch.float32"}

G = [packed[s]["geom_6d"].float().to(dev) for s in train_ids if len(packed[s]["geom_6d"]) >= 3]
spread = lambda p: round(sum(position_token_spread(p.pos_proj(enc(g))) for g in G) / len(G), 3)
res["coordinate_loss_alone"] = {}
for kind in ("linear", "bounded"):
    torch.manual_seed(1)
    p, _ = load_v3_projector(V33C, device=dev, dtype=f32); h = CoordinateRecoveryHead(d, kind).to(dev)
    o = torch.optim.AdamW([*p.pos_proj.parameters(), *h.parameters()], lr=3e-4); r = {"spread_start": spread(p)}
    for step in range(300):
        b = torch.cat([G[i] for i in torch.randint(0, len(G), (8,)).tolist()])
        l = torch.nn.functional.mse_loss(h(p.pos_proj(enc(b))), b); o.zero_grad(); l.backward(); o.step()
    r.update(spread_end=spread(p), mse_end=round(float(l), 5)); res["coordinate_loss_alone"][kind] = r

with tempfile.TemporaryDirectory() as td, torch.no_grad():
    save_v3_checkpoint(td, proj.eval(), None, {"projector_type": "disentangled_2tok", "d_sem_in": semantic_input_dim(True), "d_hidden": d, "d_llm": d, "projector_dtype": "fp32"})
    q, _ = load_v3_projector(td, device=dev); assert next(q.parameters()).dtype == f32
    a, b = proj(sem[0].to(dev), enc(geo[0].to(dev))), q.eval()(sem[0].to(dev), enc(geo[0].to(dev)))
    res["reload_max_abs_diff"] = max(float((x - y).abs().max()) for x, y in zip(a, b)); assert res["reload_max_abs_diff"] == 0.0
res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
Path("/content/v3_4_gpu_unit_test.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1)); print("=== V3.4 GPU UNIT TEST PASSED ===")
