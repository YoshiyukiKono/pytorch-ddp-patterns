import torch
import torch.distributed as dist
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

def main():
    dist.init_process_group("gloo")

    rank = dist.get_rank()
    world = dist.get_world_size()

    data = torch.arange(20)
    dataset = TensorDataset(data)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=False)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)

    seen = []
    for batch in loader:
        seen.extend(batch[0].tolist())

    print(f"rank={rank} world={world} sees={seen}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
