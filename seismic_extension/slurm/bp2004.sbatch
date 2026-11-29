#!/bin/bash
# SLURM job for the BP 2004 notebook on a GPU server (used on the RTX 6000 Ada node, job 10547).
# Expects, in ~/dldas_bp2004: data/shots0601_0800.segy.gz, DLDAS_BP2004_synthetic.ipynb, run_nb.py, env.sh
# env.sh (one-time): activates the venv with tensorflow[and-cuda]==2.21.0 + tf-keras~=2.21.0, puts the pip
# nvidia/*/lib folders on LD_LIBRARY_PATH, and exports BP2004_DIR, DLDAS_ROOT, TF_USE_LEGACY_KERAS=1.
#SBATCH --job-name=bp2004
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out

GPU="$CUDA_VISIBLE_DEVICES"          # the GPU SLURM gave this job
source ~/dldas_bp2004/env.sh
export CUDA_VISIBLE_DEVICES="$GPU"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd ~/dldas_bp2004
echo "job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.used --format=csv
python run_nb.py DLDAS_BP2004_synthetic.ipynb 2>&1 | grep --line-buffered -v "oneDNN\|absl"
