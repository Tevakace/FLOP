#!/bin/bash
#SBATCH --job-name=nanochat_baseline
#SBATCH --partition=l40s          # L40S partition is sufficient; switch to h100 for faster speed
#SBATCH --gres=gpu:4              # Baseline defaults to single GPU training
#SBATCH --cpus-per-task=32        # L40S partition supports up to 8 cores per GPU
#SBATCH --time=03:00:00           # Baseline takes about 1.5-2 hours, 3 hours provides ample buffer
#SBATCH --output=baseline_%j.out
#SBATCH --error=baseline_%j.err

cd $HOME/Project2_ML  # Confirm this is your actual project path
source .venv/bin/activate

# Key: Point to scratch storage to avoid filling up home directory quota
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
mkdir -p $NANOCHAT_BASE_DIR

# Execute baseline (single GPU)
NPROC=4 bash runs/baseline.sh
