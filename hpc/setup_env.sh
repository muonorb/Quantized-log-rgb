#!/bin/bash
# One-time setup on Explorer: cluster Anaconda + PyTorch (CUDA 12.8) in ~/.local
# Usage: bash hpc/setup_env.sh
module load anaconda3/2024.06
pip uninstall -y torch torchvision
pip install --user --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install --user --no-cache-dir opencv-python-headless
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
