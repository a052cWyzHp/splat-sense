"""
scenesplat_check_v3_3c.py - Does SceneSplat run on our splats? Run inside its own environment (see scenesplat_install_v3_3c.sh).

Uses randomly initialized weights, because the published checkpoint is gated. It checks loading, shapes, and memory, not feature quality.
"""
import sys, json, time, types, importlib.util
R="/content/scenesplat/repo"; sys.path.insert(0,R)
import torch, numpy as np
import run_gs_pipeline as P
spec=importlib.util.spec_from_file_location("c",R+"/config/model_wo_normal/config_inference.py"); c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
cfg=dict(c.config); cfg.update(enable_flash=False)   # flash-attn would need a CUDA 12.4 compiler; plain attention computes the same thing
torch.manual_seed(0); m=P.PointTransformerV3(**cfg).cuda().eval()
print("params",sum(p.numel() for p in m.parameters()))
for ply in sys.argv[1:]:
    d=P.GaussianSplatDataLoader(ply,use_normal=False,data_type="ply").process_scene()
    s=object.__new__(P.SceneSplat); s.device="cuda"; s.model=m
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t=time.time(); o=s.forward(d); torch.cuda.synchronize()
    f=o.feat; print("FORWARD_OK",ply.split("/")[-1],"gaussians_after_grid",d["coord"].shape[0],"in_dim",d["feat"].shape[1],"out",tuple(f.shape),"finite",bool(torch.isfinite(f).all()),"sec",round(time.time()-t,2),"vram_gb",round(torch.cuda.max_memory_allocated()/2**30,2))
