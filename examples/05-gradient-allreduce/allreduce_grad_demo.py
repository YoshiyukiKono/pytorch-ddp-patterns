import torch
import torch.distributed as dist

def main():
    dist.init_process_group("gloo")

    rank = dist.get_rank()
    world = dist.get_world_size()

    # Pretend this is a local gradient computed by each rank.
    local_grad = torch.tensor([float(rank + 1), float((rank + 1) * 10)])

    print(f"before allreduce: rank={rank} local_grad={local_grad.tolist()}")

    synced_grad = local_grad.clone()
    dist.all_reduce(synced_grad, op=dist.ReduceOp.SUM)
    synced_grad /= world

    print(f"after allreduce mean: rank={rank} synced_grad={synced_grad.tolist()}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
