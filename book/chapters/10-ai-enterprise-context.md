# 10. AI Enterprise Context

In NVIDIA Enterprise AI or SUSE AI platform discussions, DDP is not the whole platform.

But it is part of the foundation.

A simplified stack:

```text
PyTorch / DDP
        ↓
NCCL
        ↓
CUDA / cuDNN / GPU Driver
        ↓
GPU Operator / Kubernetes or Slurm
        ↓
NVIDIA GPUs
```

Higher-level systems such as NeMo, Megatron, NIM, or platform tooling build on these ideas.

Understanding DDP makes the rest less mysterious.
