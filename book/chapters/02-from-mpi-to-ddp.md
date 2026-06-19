# 2. From MPI AllReduce to Gradient AllReduce

MPI teaches collective communication.

The most important collective for DDP is AllReduce.

In MPI:

```text
local value on each rank
  ↓
AllReduce
  ↓
global result on each rank
```

In DDP:

```text
local gradient on each rank
  ↓
AllReduce
  ↓
averaged gradient on each rank
```

This is why DDP belongs naturally after MPI.
