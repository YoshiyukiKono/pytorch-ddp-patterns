import os
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

def make_dataset(n=256):
    torch.manual_seed(42)
    x = torch.randn(n, 4)
    true_w = torch.tensor([[2.0], [-3.0], [0.5], [1.0]])
    y = x @ true_w + 0.1 * torch.randn(n, 1)
    return TensorDataset(x, y)

def main():
    dist.init_process_group("gloo")

    rank = dist.get_rank()
    world = dist.get_world_size()

    torch.manual_seed(100 + rank)

    dataset = make_dataset()
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=16, sampler=sampler)

    model = nn.Linear(4, 1)
    ddp_model = DDP(model)

    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.1)

    for epoch in range(3):
        sampler.set_epoch(epoch)
        total = 0.0

        for x, y in loader:
            optimizer.zero_grad()
            pred = ddp_model(x)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()

        print(f"rank={rank} epoch={epoch} local_loss={total / len(loader):.4f}")

    if rank == 0:
        print("DDP CPU training completed.")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
