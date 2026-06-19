# 5. DistributedSampler

Each DDP process should see a different shard of data.

If all ranks train on the same examples, you waste compute.

`DistributedSampler` partitions the dataset across ranks.

```text
dataset
├── shard for rank 0
├── shard for rank 1
├── shard for rank 2
└── shard for rank 3
```

This is data parallelism.
