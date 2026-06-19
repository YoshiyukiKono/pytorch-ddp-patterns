# 4. Process Group

Before processes can communicate, they must initialize a process group.

```python
torch.distributed.init_process_group("gloo")
```

For CPU examples, this book uses `gloo`.

For NVIDIA GPU systems, PyTorch commonly uses `nccl`.

```text
gloo = CPU-friendly backend
nccl = NVIDIA GPU collective communication backend
```
