# 7. Gradient Synchronization

DDP does not average model weights directly after every step.

Instead, it synchronizes gradients.

Conceptually:

```text
rank 0 gradient: g0
rank 1 gradient: g1
rank 2 gradient: g2
rank 3 gradient: g3

average gradient = (g0 + g1 + g2 + g3) / 4
```

Each rank then applies the optimizer step using the synchronized gradient.
