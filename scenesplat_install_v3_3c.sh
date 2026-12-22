#!/bin/bash
# Isolated SceneSplat environment (Python 3.10, PyTorch 2.4.1, CUDA 12.4). Never touches the main gsplat environment.
mkdir -p /content/scenesplat && git clone --depth 1 https://github.com/RunyiYang/SceneSplat_inference /content/scenesplat/repo
set -x
cd /content/scenesplat
uv venv --python 3.10 env --seed
PY=env/bin/python
uv pip install --python $PY torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124 && echo OK_TORCH
uv pip install --python $PY numpy==1.26.4 spconv-cu124 && echo OK_SPCONV
uv pip install --python $PY torch-scatter --find-links https://data.pyg.org/whl/torch-2.4.1+cu124.html && echo OK_SCATTER
uv pip install --python $PY addict einops==0.8.1 scipy==1.15.2 plyfile==1.1 timm tqdm setuptools==69.1 ninja && echo OK_MISC
$PY -c "import torch,spconv.pytorch,torch_scatter;print('IMPORT_OK',torch.__version__,torch.version.cuda,torch.cuda.is_available())"
echo INSTALL_DONE
