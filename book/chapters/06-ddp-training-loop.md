# 6. DDP Training Loop

A minimal DDP loop:

```text
initialize process group
create dataset and distributed sampler
create model
wrap model with DistributedDataParallel
for each batch:
    forward
    loss
    backward
    optimizer step
destroy process group
```

The important point:

DDP hooks into `backward()` and synchronizes gradients.
