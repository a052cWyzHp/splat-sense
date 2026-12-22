"""
PARKED FOR LATER. Not part of the v3.7 color test (iteration3_7_report.md); only the number is the same.
This script has never run on a GPU or on real v3.6 weights, and it has no results. Get the user's approval before running it.

run_grpo_v3_7.py - GRPO on a checkpoint that shows its working in direction answers (v3.5 / v3.6 format).

Same algorithm as run_grpo_v3_3b.py. What is new:
  - Direction answers may use 180 new tokens (--max_new_direction). The other tasks keep 56.
  - Direction rewards also check the written steps (grpo_rewards.py), using the true object positions.
  - The v3.4 coordinate loss stays on, so the position tokens cannot collapse again. Its weight and helper head are read
    from the checkpoint, and the updated head is saved as coord_head.pt, as in v3.6.
  - Save and resume, following v3.6's run_train_v3_3a.py: --save_every, --resume_mirror (Drive copy), --resume_from.

Run it only after v3.6 passes the gates:
  C=/content/checkpoints_v3_7; D=/content/drive/MyDrive/spatial_3dgs_v3_7_checkpoints; mkdir -p $C $D
  python run_grpo_v3_7.py --out_dir $C/stage3_grpo --save_every 50 --resume_mirror $D/resume_stage3_grpo.pt
  cp -r $C/stage3_grpo $D/
After a lost machine, repeat the command with --resume_from $D/resume_stage3_grpo.pt added.
For sweeps, give each run its own --out_dir name and its own --resume_mirror file.
Evaluate with: run_eval_v3_3a.py --ckpt_dir $C --subdir stage3_grpo --max_new_tokens 180
"""
import argparse, hashlib, json, math, os, random, shutil, sys, time
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import CoordinateRecoveryHead, assert_zero_leakage, rotate_geom_6d_z_yaw, save_v3_checkpoint
from grpo_rewards import FORMAT_REWARD, GRPO_TASKS, RE_STEPS, STEP_PARTS, group_advantages, is_ambiguous, score_answer
from run_grpo_v3_3b import VAL, Policy

NOT_COMPARED = ("resume_from", "resume_mirror", "save_every", "out_dir")  # flags that may change when resuming


def trainable_state(llm):
    return {n: p.detach().cpu() for n, p in llm.named_parameters() if p.requires_grad}


def save_resume(path, mirror, state):
    """Write to a temporary name first, so an interrupted save never replaces a good one."""
    for i, target in enumerate(t for t in (path, mirror) if t):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        if i == 0:
            torch.save(state, target + ".tmp")
        else:
            shutil.copyfile(path, target + ".tmp")
        os.replace(target + ".tmp", target)


def load_coord_head(ckpt, cfg, lambda_coord, device):
    """Return (weight, head). A negative lambda_coord means: use the weight the checkpoint was trained with."""
    lam = float(cfg.get("lambda_coord") or 0.0) if lambda_coord < 0 else lambda_coord
    if lam == 0:
        return 0.0, None
    path = Path(ckpt) / "coord_head.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Copy it from the v3.6 run, or pass --lambda_coord 0 to train without the coordinate loss.")
    head = CoordinateRecoveryHead(int(cfg["d_llm"]), cfg["coord_head"], cfg.get("coord_gain") or 2.0).to(device, dtype=torch.float32)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return lam, head


def true_geometry(scenes, row):
    """The scene exactly as the model sees it for this question: objects shuffled and the room rotated."""
    return torch.from_numpy(rotate_geom_6d_z_yaw(scenes[row["scene_id"]]["geom_6d"][row["perm"]].numpy(), row["yaw_deg"])).float()


def coord_loss(pol, head, rows):
    geo = torch.cat([true_geometry(pol.scenes, r) for r in rows]).to(pol.dev)
    return F.mse_loss(head(pol.proj.pos_proj(pol.enc(geo).float())), geo)


def check_references(rows, tok, a):
    """Stop before training if the reward or the length cap would punish the correct answers."""
    eos, longest = len(tok("<|im_end|>", add_special_tokens=False).input_ids), defaultdict(int)
    for r in rows:
        if r["task"] == "perspective" and not RE_STEPS.fullmatch(r["answer"]):
            raise ValueError(f"Direction answers must use the v3.5 'steps' format; wrong --dataset_dir? Got: {r['answer']}")
        s = score_answer(r, r["answer"])
        full = s["task"] >= {"distance": 1.45, "perspective": 1.98}.get(r["task"], 1.0)  # distance loses a little to rounding
        if s["format"] != FORMAT_REWARD or not full:
            raise ValueError(f"A correct {r['task']} answer does not earn the full reward: {s} for {r['answer']}")
        longest[r["task"]] = max(longest[r["task"]], len(tok(r["answer"], add_special_tokens=False).input_ids) + eos)
    for t, n in longest.items():
        cap = a.max_new_direction if t == "perspective" else a.max_new
        if n > cap:
            raise ValueError(f"The longest correct {t} answer needs {n} tokens but the cap is {cap}")
    return dict(longest)


def sample_capped(pol, rows, a, greedy=False):
    """Sample direction questions with the long cap and the rest with the short one. Keeps the input order."""
    out = [None] * len(rows)
    for is_dir, cap in ((False, a.max_new), (True, a.max_new_direction)):
        ix = [i for i, r in enumerate(rows) if (r["task"] == "perspective") == is_dir]
        if ix:
            for i, s in zip(ix, pol.sample([rows[i] for i in ix], cap, greedy=greedy)):
                out[i] = s
    return out


def summarize(rows, scores, finished):
    """Average task reward per task, the parts of the direction reward, and how many answers were cut off."""
    by = defaultdict(list)
    for r, s, fin in zip(rows, scores, finished):
        by[r["task"]].append(s["task"])
        by["format"].append(float(s["format"] > 0)); by["cut_off"].append(float(not fin))
        if r["task"] == "perspective":
            for k in STEP_PARTS:
                by[f"dir_{k}"].append(s.get(k, 0.0))
    return {k: round(sum(v) / len(v), 4) for k, v in by.items()}


def window_mean(log, key):
    """Average of a logged value over the steps that measured it."""
    v = [x[key] for x in log if x[key] is not None]
    return f"{sum(v) / len(v):.3f}" if v else "n/a"


def evaluate(pol, rows, a, bs=24):
    """Greedy reward on held-back *training-scene* questions. The locked eval splits are never touched here."""
    smp = [s for i in range(0, len(rows), bs) for s in sample_capped(pol, rows[i:i + bs], a, greedy=True)]
    return summarize(rows, [score_answer(r, t, f) for r, (_, t, f) in zip(rows, smp)], [s[2] for s in smp])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_ckpt", default="/content/checkpoints_v3_6/stage2_final")
    ap.add_argument("--dataset_dir", default="/content/v3_5_dataset_steps")
    ap.add_argument("--out_dir", default="/content/checkpoints_v3_7/stage3_grpo")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=56, help="New-token cap for distance, nearest and grounding")
    ap.add_argument("--max_new_direction", type=int, default=180, help="New-token cap for direction questions")
    ap.add_argument("--lora_lr", type=float, default=2e-5)
    ap.add_argument("--proj_lr", type=float, default=5e-5)
    ap.add_argument("--lambda_coord", type=float, default=-1.0, help="Coordinate-loss weight (-1 = as in the checkpoint, 0 = off)")
    ap.add_argument("--dev_per_task", type=int, default=48)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="v3.7")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_every", type=int, default=50, help="Save everything needed to continue every N steps (0 = off)")
    ap.add_argument("--resume_mirror", default="", help="Second copy of the resume file, e.g. on Drive, in case the machine is lost")
    ap.add_argument("--resume_from", default="", help="Continue from this resume file; all other flags must match the interrupted run")
    a = ap.parse_args(argv)
    if a.prompts < len(GRPO_TASKS) or a.prompts % len(GRPO_TASKS):
        ap.error(f"--prompts must be a multiple of {len(GRPO_TASKS)}")
    return a


def main(argv=None):
    a = parse_args(argv)
    cuda = a.device.startswith("cuda")
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    vram = lambda: torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    resume_path = f"{Path(a.out_dir).parent}/resume_{Path(a.out_dir).name}.pt"  # named after the run, so sweeps do not collide

    pol = Policy(a.init_ckpt, a.dataset_dir, a.device)  # always loads the projector in fp32
    lam, head = load_coord_head(a.init_ckpt, pol.cfg, a.lambda_coord, pol.dev)
    raw = Path(f"{a.dataset_dir}/stage2_train.jsonl").read_text()
    rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    assert_zero_leakage({r["scene_id"] for r in rows}, VAL, ["presello_room", "my_room"])
    pools, dropped = {t: [] for t in GRPO_TASKS}, 0
    for r in rows:
        if r["task"] not in pools: continue
        lab = pol.scenes[r["scene_id"]]["labels"]
        if is_ambiguous(r, [lab[k] for k in r["perm"]]): dropped += 1; continue
        if r["task"] == "perspective": r["true_xy"] = true_geometry(pol.scenes, r)[:, :2].tolist()
        pools[r["task"]].append(r)
    longest = check_references([r for v in pools.values() for r in v], pol.tok, a)
    rng = random.Random(a.seed); dev = []
    for t in GRPO_TASKS:
        rng.shuffle(pools[t]); dev += pools[t][:a.dev_per_task]; pools[t] = pools[t][a.dev_per_task:]
        assert pools[t], f"No training questions left for {t}"
    print(f"zero_leakage_verified | pools={ {t: len(v) for t, v in pools.items()} } | ambiguous_dropped={dropped} | dev={len(dev)} | fused={pol.fused}"
          f" | longest_reference_tokens={longest} | lambda_coord={lam}", flush=True)

    proj_params = list(pol.proj.parameters())
    groups = [{"params": pol.lora, "lr": a.lora_lr}, {"params": proj_params, "lr": a.proj_lr}]
    if head is not None:
        groups.append({"params": list(head.parameters()), "lr": a.proj_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    warm = max(1, min(10, a.steps // 5))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    per, cur, start, log = a.prompts // len(GRPO_TASKS), {t: 0 for t in GRPO_TASKS}, 0, []
    same = {**{k: v for k, v in vars(a).items() if k not in NOT_COMPARED}, "train_file_sha256": hashlib.sha256(raw.encode()).hexdigest()}

    if a.resume_from:
        rs = torch.load(a.resume_from, map_location="cpu", weights_only=False)
        diff = {k: (rs["args"].get(k), same.get(k)) for k in {*rs["args"], *same} if rs["args"].get(k) != same.get(k)}
        assert not diff, f"Settings differ from the interrupted run (saved, now): {diff}"
        missing = set(rs["llm"]) ^ set(trainable_state(pol.llm))
        assert not missing, f"Adapter weights do not match: {sorted(missing)[:3]}"
        pol.proj.load_state_dict(rs["projector"]); pol.llm.load_state_dict(rs["llm"], strict=False)
        if head is not None:
            head.load_state_dict(rs["coord_head"])
        opt.load_state_dict(rs["opt"]); sched.load_state_dict(rs["sched"])
        start, cur, log, dev_log = rs["step"], rs["cur"], rs["log"], rs["dev_log"]
        t0 = time.time() - rs["elapsed"]
        torch.set_rng_state(rs["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state_all(rs["cuda_rng"])
        print(f"[GRPO] resuming after step {start} from {a.resume_from}", flush=True)
        del rs
    else:
        dev_log = [{"step": 0, **evaluate(pol, dev, a)}]
        print("DEV", dev_log[-1], flush=True)
        t0 = time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    for step in range(start + 1, a.steps + 1):
        batch = []
        for t in GRPO_TASKS:
            for _ in range(per):
                batch.append(pools[t][cur[t] % len(pools[t])]); cur[t] += 1
        ex = [r for r in batch for _ in range(a.G)]
        smp = sample_capped(pol, ex, a)
        sc = [score_answer(r, t, f) for r, (_, t, f) in zip(ex, smp)]
        adv = [x for g in range(len(batch)) for x in group_advantages([s["total"] for s in sc[g * a.G:(g + 1) * a.G]])]
        keep = sorted((i for i, x in enumerate(adv) if x != 0.0), key=lambda i: len(smp[i][0]))  # similar lengths together: less padding
        gn, cm = 0.0, None  # None = the coordinate error was not measured in this step
        if keep:
            pol.train_mode()
            for k in range(0, len(keep), a.micro):
                ix = keep[k:k + a.micro]
                lp = pol.answer_logp([ex[i] for i in ix], [smp[i][0] for i in ix])
                (-(torch.tensor([adv[i] for i in ix], device=pol.dev) * lp).sum() / len(ex)).backward()
            if head is not None:
                mse = coord_loss(pol, head, batch); (lam * mse).backward(); cm = round(float(mse.detach()), 6)
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            gn = float(torch.nn.utils.clip_grad_norm_(pol.lora, 1.0)); torch.nn.utils.clip_grad_norm_(proj_params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
        sched.step()
        log.append({"step": step, "active": len(keep), "grad_norm": round(gn, 3), "coord_mse": cm, **summarize(ex, sc, [s[2] for s in smp])})
        if step == 1 or step % 10 == 0:
            w = log[-10:]; el = time.time() - t0
            print(f"[GRPO] {step}/{a.steps} | " + " ".join(f"{k}={window_mean(w, k)}" for k in w[-1] if k != "step")
                  + f" | vram={vram():.1f}GB | {el:.0f}s eta={el / step * (a.steps - step):.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            dev_log.append({"step": step, **evaluate(pol, dev, a)}); print("DEV", dev_log[-1], flush=True)
        if a.save_every > 0 and step % a.save_every == 0 and step < a.steps:
            save_resume(resume_path, a.resume_mirror, {
                "args": same, "projector": pol.proj.state_dict(), "llm": trainable_state(pol.llm),
                "coord_head": head.state_dict() if head is not None else None, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "step": step, "cur": cur, "log": log, "dev_log": dev_log, "elapsed": time.time() - t0,
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if cuda else []})
            print(f"[GRPO] resume point saved at step {step}", flush=True)

    cfg = {**{k: v for k, v in pol.cfg.items() if k != "loss_log"}, "version": a.tag, "stage": 3, "init_ckpt": a.init_ckpt, "init_version": pol.cfg.get("version"),
           "projector_dtype": "fp32", "lambda_coord": lam, "dataset_dir": a.dataset_dir, "grpo_args": vars(a), "total_opt_steps": a.steps, "total_time_s": round(time.time() - t0, 1),
           "peak_vram_gb": round(vram(), 2), "ambiguous_dropped": dropped, "dev_log": dev_log, "grpo_log": log}
    save_v3_checkpoint(a.out_dir, pol.proj, pol.llm, cfg)
    if head is not None:
        torch.save(head.state_dict(), f"{a.out_dir}/coord_head.pt")  # training helper only; evaluation never loads it
    print(f"=== GRPO DONE === {cfg['total_time_s']}s | saved={a.out_dir}")


if __name__ == "__main__":
    main()
