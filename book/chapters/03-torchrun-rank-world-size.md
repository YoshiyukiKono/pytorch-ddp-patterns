# 3. torchrun, Rank, Local Rank, World Size

`torchrun` launches multiple training processes.

Key concepts:

- `RANK`: global process id
- `LOCAL_RANK`: process id on the local node
- `WORLD_SIZE`: total number of processes

These are close to MPI concepts:

```text
MPI rank       -> RANK
MPI size       -> WORLD_SIZE
node-local GPU -> LOCAL_RANK
```

For CPU examples, `LOCAL_RANK` still exists, but it does not map to a GPU.
