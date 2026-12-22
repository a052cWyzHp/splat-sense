"""test_v3_3b_gpu.py - Live GPU checks for the GRPO trainer: rewards on real answers, padding, gradients, update direction, reload."""
import argparse, json, random, tempfile
from collections import defaultdict
from pathlib import Path
import torch
from grpo_rewards import GRPO_TASKS, score_answer
from native_3dgs_llm import load_v3_projector, save_v3_checkpoint
from run_grpo_v3_3b import Policy

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/content/checkpoints_v3_3a/stage2_final"); ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
ap.add_argument("--out", default="/content/v3_3b_gpu_unit_test.json")
a = ap.parse_args(); torch.manual_seed(0); res = {}
rows = [json.loads(l) for l in Path(f"{a.dataset_dir}/stage2_train.jsonl").read_text().splitlines()]
low = defaultdict(int); n = defaultdict(int)
for r in rows:
    if r["task"] in GRPO_TASKS:
        n[r["task"]] += 1; low[r["task"]] += score_answer(r, r["answer"])["total"] < 1.19
res["reference_answers_below_full_reward"] = {t: f"{low[t]}/{n[t]}" for t in GRPO_TASKS}
print(res, flush=True)
pol = Policy(a.ckpt, a.dataset_dir)
rng = random.Random(1); q = [rng.choice([r for r in rows if r["task"] == t]) for t in GRPO_TASKS]
smp = pol.sample(q, 56); ans = [s[0] for s in smp]
pol.train_mode()
with torch.no_grad():
    together = pol.answer_logp(q, ans); alone = torch.cat([pol.answer_logp([r], [x]) for r, x in zip(q, ans)])
res["padding_max_logp_diff"] = round(float((together - alone).abs().max()), 4)
lp = pol.answer_logp(q, ans); adv = torch.tensor([1.0, -1.0, 1.0, -1.0], device=pol.dev); (-(adv * lp).mean()).backward()
g = lambda ps: round(float(sum(float(p.grad.float().pow(2).sum()) for p in ps if p.grad is not None) ** 0.5), 5)
res["grad_norm"] = {"lora": g(pol.lora), "sem_proj": g(pol.proj.sem_proj.parameters()), "pos_proj": g(pol.proj.pos_proj.parameters())}
opt = torch.optim.AdamW([{"params": pol.lora, "lr": 2e-5}, {"params": pol.proj.parameters(), "lr": 5e-5}], weight_decay=0.0); opt.step()
with torch.no_grad(): after = pol.answer_logp(q, ans)
res["update_moves_rewarded_answers_up"] = bool(((after - lp.detach()) * adv).mean() > 0)
with tempfile.TemporaryDirectory() as d:
    save_v3_checkpoint(d, pol.proj, None, {k: v for k, v in pol.cfg.items() if k != "loss_log"}); p2, _ = load_v3_projector(d, device=pol.dev, dtype=torch.float32)
    res["projector_reload_diff"] = max(float((x - y).abs().max()) for x, y in zip(pol.proj.state_dict().values(), p2.state_dict().values()))
res["samples"] = [{"task": r["task"], "gt": r["answer"], "sample": s[1], "reward": score_answer(r, s[1], s[2])} for r, s in zip(q, smp)]
res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
assert min(res["grad_norm"].values()) > 0 and res["projector_reload_diff"] == 0.0 and res["update_moves_rewarded_answers_up"] and res["padding_max_logp_diff"] < 0.1
Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("=== GPU TEST PASSED ===")
