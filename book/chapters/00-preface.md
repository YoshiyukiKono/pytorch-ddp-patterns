# Preface: DDP as the AI Continuation of HPC

This book is about PyTorch DistributedDataParallel, usually called DDP.

DDP is often introduced as a PyTorch feature. That is true, but too narrow.

In this series, DDP is treated as the point where HPC communication patterns become modern AI training infrastructure.

```text
MPI AllReduce
  ↓
Gradient AllReduce
  ↓
PyTorch DDP
  ↓
NCCL on NVIDIA GPUs
```

The goal is not to train a useful model. The goal is to understand the shape of distributed deep learning.
