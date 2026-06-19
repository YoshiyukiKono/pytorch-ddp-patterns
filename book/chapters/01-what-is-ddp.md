# 1. What Is PyTorch DDP?

DDP stands for DistributedDataParallel.

The idea is simple:

```text
rank 0: model replica + data shard
rank 1: model replica + data shard
rank 2: model replica + data shard
rank 3: model replica + data shard
```

Each rank computes gradients from its own mini-batch.

Then DDP synchronizes gradients across ranks.

After synchronization, every model replica applies the same update.
