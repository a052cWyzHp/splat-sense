"""
run_train_v3_3a.py - Two-stage trainer (Stage 1 projector-only, Stage 2 projector + Qwen3-4B QLoRA).

Same schedule as v3.2. --enable_2d_fusion adds the SigLIP2 crop vector to <|obj_sem|> (1030 -> 1798 dims);
without it the script trains the strict pure-3D model.

v3.4 position-token repair (both off by default, which reproduces v3.3):
  --projector_fp32   keep projector weights and optimizer state in fp32; tokens become bf16 only at injection
  --lambda_coord X   add X * MSE(coordinates read back from <|obj_pos|>, true normalized geometry)
"""
import argparse, json, math, os, random, shutil, sys, time
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (
    CoordinateRecoveryHead, DisentangledProjector3D, FourierPositionalEncoder3D,
    CROP2D_ENCODER_ID, POS_INPUT_DIM,
    assert_zero_leakage, build_scene_prefix, build_semantic_input, semantic_input_dim, inject_3d_soft_tokens, rotate_geom_6d_z_yaw,
    position_token_spread, save_v3_checkpoint, setup_qwen3_4b,
)

class Native3DQADataset(Dataset):
    def __init__(self, jsonl_path: str, packed_scenes: dict, tokenizer, max_len: int = 320,
                 use_2d_fusion: bool = False, aug_prob: float = 0.0):
        self.rows = [json.loads(ln) for ln in Path(jsonl_path).read_text().splitlines() if ln.strip()]
        self.scenes = packed_scenes
        self.tok = tokenizer
        self.max_len = max_len
        self.use_2d = use_2d_fusion
        self.aug_prob = aug_prob

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        sc = self.scenes[r["scene_id"]]
        perm = r["perm"]
        u3d = sc["uni3d"][perm]
        if self.aug_prob > 0 and "uni3d_aug" in sc:
            # Per object: swap the clean Uni3D vector for a 3DGS-style augmented one with probability aug_prob
            aug = sc["uni3d_aug"][perm]
            pick = aug[torch.arange(len(perm)), torch.randint(0, aug.shape[1], (len(perm),))]
            u3d = torch.where(torch.rand(len(perm), 1) < self.aug_prob, pick, u3d)
        sem = build_semantic_input(u3d, sc["color_6d"][perm], sc["crop2d"][perm] if self.use_2d else None, self.use_2d)
        geom = torch.from_numpy(rotate_geom_6d_z_yaw(sc["geom_6d"][perm].numpy(), r["yaw_deg"]))
        prefix = build_scene_prefix(len(perm))
        prompt = f"<|im_start|>user\n{prefix}\n{r['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        full = prompt + r["answer"] + "<|im_end|>"
        p_ids = self.tok(prompt, add_special_tokens=False).input_ids
        f_ids = self.tok(full, add_special_tokens=False).input_ids[:self.max_len]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)):]
        return f_ids, labels, sem, geom

def collate_3d(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    lbls = torch.full((len(batch), max_l), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), max_l), dtype=torch.long)
    sem_l, geo_l = [], []
    for i, (fid, lb, x, g) in enumerate(batch):
        ids[i, :len(fid)] = torch.tensor(fid, dtype=torch.long)
        lbls[i, :len(lb)] = torch.tensor(lb, dtype=torch.long)
        attn[i, :len(fid)] = 1
        sem_l.append(x); geo_l.append(g)
    return ids, lbls, attn, sem_l, geo_l

@torch.no_grad()
def position_report(projector, pos_enc, coord_head, packed, scene_ids, device):
    """Position-token spread and (if a head exists) coordinate R^2 over whole scenes. Measurement only, never trained on."""
    dt, sp, pred, gt = next(projector.parameters()).dtype, [], [], []
    for sid in scene_ids:
        g = packed[sid]["geom_6d"].to(device).float()
        if len(g) < 3:
            continue
        p = projector.pos_proj(pos_enc(g).to(dt))
        sp.append(position_token_spread(p))
        if coord_head is not None:
            pred.append(coord_head(p)); gt.append(g)
    out = {"scenes": len(sp), "spread": round(sum(sp) / len(sp), 4)}
    if gt:
        pred, gt = torch.cat(pred), torch.cat(gt)
        out["coord_rmse"] = round(float((pred - gt).pow(2).mean().sqrt()), 4)
        out["coord_r2"] = round(float(1 - (pred - gt).pow(2).sum() / (gt - gt.mean(0)).pow(2).sum()), 4)
    return out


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--dataset_dir", default="/content/v3_3a_dataset")
    ap.add_argument("--ckpt_dir", default="/content/checkpoints_v3_3a")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--proj_lr", type=float, default=1e-3)
    ap.add_argument("--lora_lr", type=float, default=2e-4)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--enable_2d_fusion", action="store_true", help="Opt in to SigLIP2 crop fusion (off = strict pure 3D)")
    ap.add_argument("--aug_prob", type=float, default=0.0, help="Chance of using a 3DGS-style Uni3D variant per ScanNet train object")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model_id", default="Qwen/Qwen3-4B", help="Any Qwen3 size, e.g. Qwen/Qwen3-0.6B for the small v3.3C student")
    ap.add_argument("--projector_fp32", action="store_true", help="Keep projector weights and optimizer state in fp32")
    ap.add_argument("--lambda_coord", type=float, default=0.0, help="Weight of the coordinate-recovery loss (0 = off)")
    ap.add_argument("--coord_head", choices=["linear", "bounded"], default="bounded")
    ap.add_argument("--coord_gain", type=float, default=2.0, help="Fixed gain of the bounded coordinate head")
    ap.add_argument("--tag", default="", help="Version name for logs and config; default is v3.4 with the repair on, else v3.3A")
    ap.add_argument("--save_every", type=int, default=0, help="Save everything needed to continue every N steps (0 = off)")
    ap.add_argument("--resume_mirror", default="", help="Second copy of the resume file, e.g. on Drive, in case the machine is lost")
    ap.add_argument("--resume", default="", help="Continue from this resume file; all other flags must match the interrupted run")
    args = ap.parse_args()
    v34 = args.projector_fp32 or args.lambda_coord > 0
    tag = args.tag or ("v3.4" if v34 else "v3.3A")
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    d_sem = semantic_input_dim(args.enable_2d_fusion)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    packed = torch.load(f"{args.dataset_dir}/scene_features.pt", map_location="cpu", weights_only=False)
    jsonl = f"{args.dataset_dir}/stage{args.stage}_train.jsonl"
    train_scenes = {json.loads(ln)["scene_id"] for ln in Path(jsonl).read_text().splitlines() if ln.strip()}
    val_scenes = ["scene0005_00", "scene0013_00", "scene0014_00", "scene0016_00", "scene0024_00"]
    assert_zero_leakage(train_scenes, val_scenes, ["presello_room", "my_room"])
    print(f"zero_leakage_verified: {len(train_scenes)} train scenes")
    out_dir = f"{args.ckpt_dir}/stage1" if args.stage == 1 else f"{args.ckpt_dir}/stage2_final"

    print(f"=== {tag.upper()} STARTING STAGE {args.stage} === projector={'fp32' if args.projector_fp32 else 'bf16'} lambda_coord={args.lambda_coord} head={args.coord_head} fusion_2d={args.enable_2d_fusion} d_sem_in={d_sem} aug_prob={args.aug_prob} jsonl={jsonl} bs={args.bs} ga={args.grad_accum} proj_lr={args.proj_lr} lora_lr={args.lora_lr}")
    llm, tok, sem_tok_id, pos_tok_id = setup_qwen3_4b(args.model_id, stage=args.stage, lora_r=32, lora_alpha=64)
    d_llm = int(llm.config.hidden_size)
    pos_enc = FourierPositionalEncoder3D().to(device)
    projector = DisentangledProjector3D(d_sem, POS_INPUT_DIM, d_llm, d_llm).to(device, dtype=torch.float32 if args.projector_fp32 else torch.bfloat16)
    proj_dtype = next(projector.parameters()).dtype
    if args.stage == 2:
        s1_path = f"{args.ckpt_dir}/stage1/projector.pt"
        projector.load_state_dict(torch.load(s1_path, map_location="cpu", weights_only=True))
        print(f"Loaded Stage 1 disentangled projector from {s1_path}")
    coord_head = None
    if args.lambda_coord > 0:
        with torch.random.fork_rng(devices=[device]):  # leaves the data order identical to a run without the head
            coord_head = CoordinateRecoveryHead(d_llm, args.coord_head, args.coord_gain).to(device, dtype=torch.float32)
        if args.stage == 2:
            coord_head.load_state_dict(torch.load(f"{args.ckpt_dir}/stage1/coord_head.pt", map_location="cpu", weights_only=True))
    probe_scenes = sorted(train_scenes)[:60]
    spread_log = [{"step": 0, **position_report(projector, pos_enc, coord_head, packed, probe_scenes, device)}]
    print(f"[{tag} Stage {args.stage}] position tokens before training: {spread_log[0]}")

    n_sem = sum(p.numel() for p in projector.sem_proj.parameters() if p.requires_grad)
    n_pos = sum(p.numel() for p in projector.pos_proj.parameters() if p.requires_grad)
    n_proj = n_sem + n_pos
    n_lora = sum(p.numel() for p in llm.parameters() if p.requires_grad)
    print(f"Trainable params: sem_proj={n_sem:,} | pos_proj={n_pos:,} | total_proj={n_proj:,} | llm_lora={n_lora:,}")

    ds = Native3DQADataset(jsonl, packed, tok, max_len=320, use_2d_fusion=args.enable_2d_fusion, aug_prob=args.aug_prob)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=lambda b: collate_3d(b, tok.pad_token_id), num_workers=0)

    param_groups = [{"params": list(projector.parameters()), "lr": args.proj_lr}]
    if args.stage == 2:
        param_groups.append({"params": [p for p in llm.parameters() if p.requires_grad], "lr": args.lora_lr})
    if coord_head is not None:
        param_groups.append({"params": list(coord_head.parameters()), "lr": args.proj_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)

    total_steps = max(1, math.ceil(len(dl) * args.epochs / args.grad_accum))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(5, int(0.05 * total_steps))
    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    embed_fn = llm.get_input_embeddings()
    loss_log, opt_step, running_sum, running_n, running_coord = [], 0, 0.0, 0, 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    llm.train(); projector.train()
    stop_early = False

    base_meta = {
        "version": tag if args.enable_2d_fusion else f"{tag[:4]}-pure3d",
        "projector_dtype": "fp32" if args.projector_fp32 else "bf16",
        "lambda_coord": args.lambda_coord,
        "coord_head": args.coord_head if args.lambda_coord > 0 else None,
        "coord_gain": args.coord_gain if args.lambda_coord > 0 and args.coord_head == "bounded" else None,
        "projector_type": "disentangled_2tok",
        "d_sem_in": d_sem,
        "use_2d_crop_fusion": args.enable_2d_fusion,
        "crop2d_encoder": CROP2D_ENCODER_ID if args.enable_2d_fusion else None,
        "aug_prob": args.aug_prob,
        "dataset_dir": args.dataset_dir,
        "seed": args.seed,
        "d_pos_in": POS_INPUT_DIM,
        "d_hidden": d_llm,
        "d_llm": d_llm,
    }

    skip = -1
    if args.resume:
        rs = torch.load(args.resume, map_location="cpu", weights_only=False)
        same = {k: v for k, v in vars(args).items() if k not in ("resume", "resume_mirror", "save_every", "ckpt_dir")}
        assert rs["args"] == same, f"Flags differ from the interrupted run: {rs['args']} vs {same}"
        assert args.epochs == 1, "Resume supports one epoch"
        projector.load_state_dict(rs["projector"]); opt.load_state_dict(rs["opt"]); sched.load_state_dict(rs["sched"])
        missing = set(rs["llm"]) ^ set(trainable_state(llm))
        assert not missing, f"Adapter weights do not match: {sorted(missing)[:3]}"
        llm.load_state_dict(rs["llm"], strict=False)
        if coord_head is not None:
            coord_head.load_state_dict(rs["coord_head"])
        opt_step, skip, loss_log, spread_log = rs["opt_step"], rs["batch"], rs["loss_log"], rs["spread_log"]
        running_sum, running_n, running_coord = rs["running"]
        t0 = time.time() - rs["elapsed"]
        print(f"[{tag} Stage {args.stage}] resuming after step {opt_step} from {args.resume}")

    for ep in range(args.epochs):
        for bi, (ids, lbls, attn, sem_l, geo_l) in enumerate(dl):
            if bi <= skip:  # replay finished batches without training, so data order and augmentation stay identical
                if bi == skip:
                    torch.cuda.set_rng_state_all(rs["cuda_rng"])
                    assert torch.equal(torch.get_rng_state(), rs["cpu_rng"]), "Replayed data does not match the interrupted run"
                    del rs
                continue
            ids, lbls, attn = ids.to(device), lbls.to(device), attn.to(device)
            text_emb = embed_fn(ids)
            sem_list, pos_list = [], []
            for x, g in zip(sem_l, geo_l):
                sem_x = x.to(device).to(proj_dtype)
                pos_x = pos_enc(g.to(device)).to(proj_dtype)
                s_tok, p_tok = projector(sem_x, pos_x)
                sem_list.append(s_tok)
                pos_list.append(p_tok)
            inp_emb = inject_3d_soft_tokens(ids, text_emb, sem_list, pos_list, sem_tok_id, pos_tok_id)
            out = llm(inputs_embeds=inp_emb, attention_mask=attn, labels=lbls)
            loss = out.loss
            if coord_head is not None:
                coord_mse = torch.nn.functional.mse_loss(coord_head(torch.cat(pos_list)), torch.cat(geo_l).to(device).float())
                loss = loss + args.lambda_coord * coord_mse
                running_coord += float(coord_mse.item())
            (loss / args.grad_accum).backward()
            running_sum += float(out.loss.item()); running_n += 1  # "loss" in the log stays the language loss alone

            if (bi + 1) % args.grad_accum == 0 or (bi + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                if args.stage == 2:
                    torch.nn.utils.clip_grad_norm_([p for p in llm.parameters() if p.requires_grad], 1.0)
                if coord_head is not None:
                    torch.nn.utils.clip_grad_norm_(coord_head.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_steps:
                    avg_l = running_sum / max(1, running_n)
                    el = time.time() - t0
                    eta = (el / opt_step) * (total_steps - opt_step)
                    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    avg_c = running_coord / max(1, running_n)
                    aux = f" | coord_mse={avg_c:.5f}" if coord_head is not None else ""
                    print(f"[{tag} Stage {args.stage}] step {opt_step:4d}/{total_steps} | loss={avg_l:.4f}{aux} | lr={sched.get_last_lr()[0]:.2e} | vram={vram:.1f}GB | elapsed={el:.0f}s | eta={eta:.0f}s")
                    loss_log.append({"step": opt_step, "loss": round(avg_l, 4), **({"coord_mse": round(avg_c, 6)} if coord_head is not None else {}), "elapsed_s": round(el, 1)})
                    running_sum, running_n, running_coord = 0.0, 0, 0.0
                    if opt_step == 1 or opt_step % 125 == 0:
                        spread_log.append({"step": opt_step, **position_report(projector, pos_enc, coord_head, packed, probe_scenes, device)})
                        print(f"[{tag} Stage {args.stage}] position tokens at step {opt_step}: {spread_log[-1]}")
                if args.stage == 2 and opt_step in (250, 500):
                    save_v3_checkpoint(f"{args.ckpt_dir}/stage2_step{opt_step}", projector, llm, {**base_meta, "stage": 2, "step": opt_step})
                if args.save_every > 0 and opt_step % args.save_every == 0 and opt_step < total_steps:
                    save_resume(f"{args.ckpt_dir}/resume_stage{args.stage}.pt", args.resume_mirror, {
                        "args": {k: v for k, v in vars(args).items() if k not in ("resume", "resume_mirror", "save_every", "ckpt_dir")},
                        "projector": projector.state_dict(), "llm": trainable_state(llm), "coord_head": coord_head.state_dict() if coord_head is not None else None,
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "opt_step": opt_step, "batch": bi, "loss_log": loss_log, "spread_log": spread_log,
                        "running": (running_sum, running_n, running_coord), "elapsed": time.time() - t0,
                        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
                    print(f"[{tag} Stage {args.stage}] resume point saved at step {opt_step}", flush=True)
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    stop_early = True; break
        if stop_early:
            break

    total_time = round(time.time() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    final_pos = {name: position_report(projector, pos_enc, coord_head, packed, ids_, device) for name, ids_ in
                 (("train", sorted(train_scenes)), ("val_scannet", val_scenes), ("heldout_3dgs", ["presello_room", "my_room"]))}
    print(f"[{tag} Stage {args.stage}] FINAL position tokens: {json.dumps(final_pos)}")
    cfg = {
        **base_meta,
        "position_token_final": final_pos,
        "position_token_log": spread_log,
        "stage": args.stage,
        "model_id": args.model_id,
        "lora_r": 32 if args.stage == 2 else 0,
        "lora_alpha": 64 if args.stage == 2 else 0,
        "trainable_sem_proj_params": n_sem,
        "trainable_pos_proj_params": n_pos,
        "trainable_projector_params": n_proj,
        "trainable_lora_params": n_lora,
        "total_opt_steps": opt_step,
        "train_samples": len(ds),
        "total_time_s": total_time,
        "peak_vram_gb": peak_vram,
        "loss_log": loss_log,
    }
    save_v3_checkpoint(out_dir, projector, llm if args.stage == 2 else None, cfg)
    if coord_head is not None:
        torch.save(coord_head.state_dict(), f"{out_dir}/coord_head.pt")  # training helper only; evaluation never loads it
    print(f"=== {tag.upper()} STAGE {args.stage} DONE === {total_time}s | peak_vram={peak_vram}GB | saved={out_dir}")

if __name__ == "__main__":
    main()
