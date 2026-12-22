"""
run_train_v3_3a.py - Two-stage trainer (Stage 1 projector-only, Stage 2 projector + Qwen3-4B QLoRA).

Same schedule as v3.2. --enable_2d_fusion adds the SigLIP2 crop vector to <|obj_sem|> (1030 -> 1798 dims);
without it the script trains the strict pure-3D model.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_3dgs_llm import (
    DisentangledProjector3D, FourierPositionalEncoder3D,
    CROP2D_ENCODER_ID, POS_INPUT_DIM,
    assert_zero_leakage, build_scene_prefix, build_semantic_input, semantic_input_dim, inject_3d_soft_tokens, rotate_geom_6d_z_yaw,
    save_v3_checkpoint, setup_qwen3_4b,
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
    args = ap.parse_args()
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

    print(f"=== V3.3A STARTING STAGE {args.stage} === fusion_2d={args.enable_2d_fusion} d_sem_in={d_sem} aug_prob={args.aug_prob} jsonl={jsonl} bs={args.bs} ga={args.grad_accum} proj_lr={args.proj_lr} lora_lr={args.lora_lr}")
    llm, tok, sem_tok_id, pos_tok_id = setup_qwen3_4b(args.model_id, stage=args.stage, lora_r=32, lora_alpha=64)
    d_llm = int(llm.config.hidden_size)
    pos_enc = FourierPositionalEncoder3D().to(device)
    projector = DisentangledProjector3D(d_sem, POS_INPUT_DIM, d_llm, d_llm).to(device, dtype=torch.bfloat16)
    if args.stage == 2:
        s1_path = f"{args.ckpt_dir}/stage1/projector.pt"
        projector.load_state_dict(torch.load(s1_path, map_location="cpu", weights_only=True))
        print(f"Loaded Stage 1 disentangled projector from {s1_path}")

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
    loss_log, opt_step, running_sum, running_n = [], 0, 0.0, 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    llm.train(); projector.train()
    stop_early = False

    base_meta = {
        "version": "v3.3A" if args.enable_2d_fusion else "v3.3-pure3d",
        "projector_type": "disentangled_2tok",
        "d_sem_in": d_sem,
        "use_2d_crop_fusion": args.enable_2d_fusion,
        "crop2d_encoder": CROP2D_ENCODER_ID if args.enable_2d_fusion else None,
        "aug_prob": args.aug_prob,
        "seed": args.seed,
        "d_pos_in": POS_INPUT_DIM,
        "d_hidden": d_llm,
        "d_llm": d_llm,
    }

    for ep in range(args.epochs):
        for bi, (ids, lbls, attn, sem_l, geo_l) in enumerate(dl):
            ids, lbls, attn = ids.to(device), lbls.to(device), attn.to(device)
            text_emb = embed_fn(ids)
            sem_list, pos_list = [], []
            for x, g in zip(sem_l, geo_l):
                sem_x = x.to(device).to(torch.bfloat16)
                pos_x = pos_enc(g.to(device)).to(torch.bfloat16)
                s_tok, p_tok = projector(sem_x, pos_x)
                sem_list.append(s_tok)
                pos_list.append(p_tok)
            inp_emb = inject_3d_soft_tokens(ids, text_emb, sem_list, pos_list, sem_tok_id, pos_tok_id)
            out = llm(inputs_embeds=inp_emb, attention_mask=attn, labels=lbls)
            (out.loss / args.grad_accum).backward()
            running_sum += float(out.loss.item()); running_n += 1

            if (bi + 1) % args.grad_accum == 0 or (bi + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                if args.stage == 2:
                    torch.nn.utils.clip_grad_norm_([p for p in llm.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_steps:
                    avg_l = running_sum / max(1, running_n)
                    el = time.time() - t0
                    eta = (el / opt_step) * (total_steps - opt_step)
                    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(f"[v3.3A Stage {args.stage}] step {opt_step:4d}/{total_steps} | loss={avg_l:.4f} | lr={sched.get_last_lr()[0]:.2e} | vram={vram:.1f}GB | elapsed={el:.0f}s | eta={eta:.0f}s")
                    loss_log.append({"step": opt_step, "loss": round(avg_l, 4), "elapsed_s": round(el, 1)})
                    running_sum, running_n = 0.0, 0
                if args.stage == 2 and opt_step in (250, 500):
                    save_v3_checkpoint(f"{args.ckpt_dir}/stage2_step{opt_step}", projector, llm, {**base_meta, "stage": 2, "step": opt_step})
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    stop_early = True; break
        if stop_early:
            break

    total_time = round(time.time() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    cfg = {
        **base_meta,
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
    print(f"=== V3.3A STAGE {args.stage} DONE === {total_time}s | peak_vram={peak_vram}GB | saved={out_dir}")

if __name__ == "__main__":
    main()
