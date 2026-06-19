import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def make_dataset(n=256):
    torch.manual_seed(42)
    x = torch.randn(n, 4)
    true_w = torch.tensor([[2.0], [-3.0], [0.5], [1.0]])
    y = x @ true_w + 0.1 * torch.randn(n, 1)
    return TensorDataset(x, y)

def main():
    dataset = make_dataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(3):
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            pred = model(x)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch={epoch} loss={total / len(loader):.4f}")

if __name__ == "__main__":
    main()
