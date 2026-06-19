# 8. Slurm and DDP

In HPC environments, Slurm allocates resources.

DDP then uses those resources to launch training processes.

A typical pattern:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4

torchrun --nproc-per-node=4 train.py
```

On multi-node systems, additional rendezvous settings are needed.
This repository keeps the Slurm example intentionally small.
