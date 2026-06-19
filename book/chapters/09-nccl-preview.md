# 9. NCCL Preview

On NVIDIA GPU systems, DDP usually uses NCCL as the backend.

```python
torch.distributed.init_process_group("nccl")
```

NCCL provides optimized GPU collective communication.

This is why the next book is:

```text
nccl-collective-communication-patterns
```

DDP is the training pattern. NCCL is the GPU communication engine.
