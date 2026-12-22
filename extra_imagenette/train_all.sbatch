#!/bin/bash
# Trains the 3 models (sRGB, linear, log) at the same time, one GPU each (Slurm job array).
# Usage (from the extra_imagenette folder on the cluster): sbatch train_all.sbatch
#SBATCH --job-name=logrgb_inet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=results/slurm_%A_%a.out

KINDS=(srgb linear log)
module load anaconda3/2024.06 2>/dev/null || module load anaconda3
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; print('cuda ok:', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" || exit 1
python ../src/train.py --kind ${KINDS[$SLURM_ARRAY_TASK_ID]} --epochs ${EPOCHS:-100}
