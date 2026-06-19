#!/usr/bin/env bash
#SBATCH --job-name=ddp-cpu-demo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --time=00:10:00

torchrun --nproc-per-node=4 examples/04-ddp-cpu/train_ddp_cpu.py
