"""
run_grpo_v3_3b.py - Stage 3: GRPO with deterministic geometry rewards, starting from a Stage 2 SFT checkpoint.

Each step: take 8 training questions, sample G=4 answers each, score them with grpo_rewards.py, and raise the
probability of answers that beat their own group's average. One policy update per batch of samples, so no
importance ratio is needed. Projector weights stay in fp32 here (bf16 can drop small updates).
"""
import argparse, json, math, random, sys, time
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (
    FourierPositionalEncoder3D, assert_zero_leakage, build_scene_prefix, build_semantic_input,
    inject_3d_soft_tokens, load_v3_projector, rotate_geom_6d_z_yaw, save_v3_checkpoint, setup_qwen3_4b,
)
from grpo_rewards import GRPO_TASKS, group_advantages, is_ambiguous, score_answer

VAL = ["scene0005_00", "scene0013_00", "scene0014_00", "scene0016_00", "scene0024_00"]


class Policy:
    """Qwen3 + LoRA + projector, with batched sampling and differentiable answer log-probabilities."""

    def __init__(self, ckpt: str, dataset_dir: str, device: str = "cuda"):
        self.dev = torch.device(device)
        model_id = json.loads(Path(f"{ckpt}/config.json").read_text()).get("model_id", "Qwen/Qwen3-4B")
        self.llm, self.tok, self.sid, self.pid = setup_qwen3_4b(model_id=model_id, stage=2, adapter_dir=f"{ckpt}/lora_adapter")
        self.proj, self.cfg = load_v3_projector(ckpt, device=self.dev, dtype=torch.float32)
        self.fused = bool(self.cfg.get("use_2d_crop_fusion", False))
        self.enc = FourierPositionalEncoder3D().to(self.dev)
        self.scenes = torch.load(f"{dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
        self.emb = self.llm.get_input_embeddings()
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        for m in self.llm.modules():  # sampling and training must see the same policy, so no dropout
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.lora = [p for p in self.llm.parameters() if p.requires_grad]

    def prompts(self, rows):
        """Left-padded prompt embeddings (projector output is differentiable)."""
        ids = [self.tok(f"<|im_start|>user\n{build_scene_prefix(len(r['perm']))}\n{r['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        add_special_tokens=False).input_ids for r in rows]
        L = max(map(len, ids))
        x = torch.full((len(rows), L), self.tok.pad_token_id, dtype=torch.long)
        a = torch.zeros((len(rows), L), dtype=torch.long)
        for i, t in enumerate(ids):
            x[i, L - len(t):] = torch.tensor(t); a[i, L - len(t):] = 1
        x, a = x.to(self.dev), a.to(self.dev)
        sems, poss = [], []
        for r in rows:
            sc, pm = self.scenes[r["scene_id"]], r["perm"]
            sem = build_semantic_input(sc["uni3d"][pm], sc["color_6d"][pm], sc["crop2d"][pm] if self.fused else None, self.fused).to(self.dev).float()
            geo = torch.from_numpy(rotate_geom_6d_z_yaw(sc["geom_6d"][pm].numpy(), r["yaw_deg"])).to(self.dev)
            s, p = self.proj(sem, self.enc(geo).float())
            sems.append(s); poss.append(p)
        return inject_3d_soft_tokens(x, self.emb(x).detach(), sems, poss, self.sid, self.pid), a

    @torch.no_grad()
    def sample(self, rows, max_new, greedy=False):
        self.llm.eval(); self.llm.gradient_checkpointing_disable(); self.llm.config.use_cache = True
        e, a = self.prompts(rows)
        kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
        out = self.llm.generate(inputs_embeds=e, attention_mask=a, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, eos_token_id=[self.eos], use_cache=True, **kw)
        res = []
        for o in out.tolist():
            fin = self.eos in o
            o = o[:o.index(self.eos) + 1] if fin else o
            res.append((o, self.tok.decode(o, skip_special_tokens=True).strip(), fin))
        return res

    def train_mode(self):
        self.llm.train(); self.llm.config.use_cache = False
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def answer_logp(self, rows, answers):
        """Mean per-token log-probability of each sampled answer."""
        e, a = self.prompts(rows)
        L = max(map(len, answers))
        c = torch.full((len(rows), L), self.tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(rows), L), dtype=torch.long)
        for i, t in enumerate(answers):
            c[i, :len(t)] = torch.tensor(t); m[i, :len(t)] = 1
        c, m = c.to(self.dev), m.to(self.dev)
        att = torch.cat([a, m], 1)
        lg = self.llm(inputs_embeds=torch.cat([e, self.emb(c).detach().to(e.dtype)], 1), attention_mask=att,
                      position_ids=(att.cumsum(1) - 1).clamp(min=0), logits_to_keep=L + 1).logits[:, :-1].float()
        lp = -F.cross_entropy(lg.transpose(1, 2), c, reduction="none")
        return (lp * m).sum(1) / m.sum(1)


def evaluate(pol, rows, max_new, bs=24):
    """Greedy reward on held-back *training-scene* questions. The locked eval splits are never touched here."""
    by = defaultdict(list)
    for i in range(0, len(rows), bs):
        for r, (_, t, fin) in zip(rows[i:i + bs], pol.sample(rows[i:i + bs], max_new, greedy=True)):
            s = score_answer(r, t, fin); by[r["task"]].append(s["task"]); by["format"].append(float(s["format"] > 0))
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(by.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", default="/content/checkpoints_v3_3a/stage2_final")
    ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
    ap.add_argument("--out_dir", default="/content/checkpoints_v3_3b/stage3_grpo")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--lora_lr", type=float, default=2e-5)
    ap.add_argument("--proj_lr", type=float, default=5e-5)
    ap.add_argument("--dev_per_task", type=int, default=48)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    pol = Policy(a.init_ckpt, a.dataset_dir)
    rows = [json.loads(l) for l in Path(f"{a.dataset_dir}/stage2_train.jsonl").read_text().splitlines() if l.strip()]
    assert_zero_leakage({r["scene_id"] for r in rows}, VAL, ["presello_room", "my_room"])
    pools, dropped = {t: [] for t in GRPO_TASKS}, 0
    for r in rows:
        if r["task"] not in pools: continue
        lab = pol.scenes[r["scene_id"]]["labels"]
        if is_ambiguous(r, [lab[k] for k in r["perm"]]): dropped += 1
        else: pools[r["task"]].append(r)
    rng = random.Random(a.seed); dev = []
    for t in GRPO_TASKS:
        rng.shuffle(pools[t]); dev += pools[t][:a.dev_per_task]; pools[t] = pools[t][a.dev_per_task:]
    print(f"zero_leakage_verified | pools={ {t: len(v) for t, v in pools.items()} } | ambiguous_dropped={dropped} | dev={len(dev)} | fused={pol.fused}")

    opt = torch.optim.AdamW([{"params": pol.lora, "lr": a.lora_lr}, {"params": list(pol.proj.parameters()), "lr": a.proj_lr}], weight_decay=0.0)
    warm = max(1, min(10, a.steps // 5))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    log, dev_log = [], [{"step": 0, **evaluate(pol, dev, a.max_new)}]
    print("DEV", dev_log[-1], flush=True)
    per, cur, t0 = a.prompts // len(GRPO_TASKS), {t: 0 for t in GRPO_TASKS}, time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, a.steps + 1):
        batch = []
        for t in GRPO_TASKS:
            for _ in range(per):
                batch.append(pools[t][cur[t] % len(pools[t])]); cur[t] += 1
        ex = [r for r in batch for _ in range(a.G)]
        smp = pol.sample(ex, a.max_new)
        sc = [score_answer(r, t, f) for r, (_, t, f) in zip(ex, smp)]
        adv = [x for g in range(len(batch)) for x in group_advantages([s["total"] for s in sc[g * a.G:(g + 1) * a.G]])]
        keep = [i for i, x in enumerate(adv) if x != 0.0]
        gn = 0.0
        if keep:
            pol.train_mode()
            for k in range(0, len(keep), a.micro):
                ix = keep[k:k + a.micro]
                lp = pol.answer_logp([ex[i] for i in ix], [smp[i][0] for i in ix])
                (-(torch.tensor([adv[i] for i in ix], device=pol.dev) * lp).sum() / len(ex)).backward()
            gn = float(torch.nn.utils.clip_grad_norm_(pol.lora, 1.0)); torch.nn.utils.clip_grad_norm_(pol.proj.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
        sched.step()
        rec = {"step": step, "active": len(keep), "grad_norm": round(gn, 3), "format": round(sum(s["format"] > 0 for s in sc) / len(sc), 3)}
        for t in GRPO_TASKS:
            v = [s["task"] for r, s in zip(ex, sc) if r["task"] == t]; rec[t] = round(sum(v) / len(v), 3)
        log.append(rec)
        if step == 1 or step % 10 == 0:
            w = log[-10:]; el = time.time() - t0
            print(f"[GRPO] {step}/{a.steps} | " + " ".join(f"{k}={sum(x[k] for x in w) / len(w):.3f}" for k in (*GRPO_TASKS, "format", "active", "grad_norm"))
                  + f" | vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB | {el:.0f}s eta={el / step * (a.steps - step):.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            dev_log.append({"step": step, **evaluate(pol, dev, a.max_new)}); print("DEV", dev_log[-1], flush=True)
    cfg = {**{k: v for k, v in pol.cfg.items() if k != "loss_log"}, "version": "v3.3B", "stage": 3, "init_ckpt": a.init_ckpt, "grpo_args": vars(a), "total_opt_steps": a.steps,
           "total_time_s": round(time.time() - t0, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "ambiguous_dropped": dropped, "dev_log": dev_log, "grpo_log": log}
    save_v3_checkpoint(a.out_dir, pol.proj, pol.llm, cfg)
    print(f"=== GRPO DONE === {cfg['total_time_s']}s | saved={a.out_dir}")


if __name__ == "__main__":
    main()
