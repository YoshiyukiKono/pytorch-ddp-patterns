# pytorch-ddp-patterns

## Distributed Deep Learning Patterns

A compact Book-as-Code introduction to PyTorch DistributedDataParallel.

This book sits after:

```text
hpc-parallel-computing-patterns
openmp-shared-memory-patterns
mpi-distributed-memory-patterns
slurm-job-scheduling
```

and before:

```text
nccl-collective-communication-patterns
```

Core idea:

```text
MPI:
  AllReduce for distributed numerical computing

PyTorch DDP:
  Gradient AllReduce for distributed deep learning

NCCL:
  GPU collective communication backend often used by DDP
```

## What this book teaches

- single-process PyTorch training
- `torchrun`
- rank, local rank, world size
- process group
- DistributedSampler
- DistributedDataParallel
- gradient synchronization
- CPU-only DDP using `gloo`
- optional Slurm job script
- where NCCL enters on NVIDIA GPU systems

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run single-process training:

```bash
make single
```

Inspect ranks:

```bash
make ranks
```

Run CPU DDP:

```bash
make ddp-cpu
```

Run explicit AllReduce demo:

```bash
make allreduce
```

Docker path:

```bash
make docker-build
make docker-run
```

## Why CPU DDP first?

DDP is often associated with GPUs, but the essential concepts are:

- process
- rank
- data shard
- model replica
- gradient allreduce

These can be learned on CPU first. GPU/NCCL comes next.
