#!/usr/bin/env bash
#SBATCH --job-name=ddp-nccl-preview
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --time=00:10:00

# This is a sketch for GPU systems.
# A real script depends on site-specific modules, containers, CUDA, and PyTorch builds.

torchrun --nproc-per-node=4 train_gpu_ddp.py
