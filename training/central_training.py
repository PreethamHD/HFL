import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.resnet_small import get_resnet18
from utils.datasets import get_cifar10_loaders
from utils.comms import model_bytes


def evaluate(model, testloader: DataLoader, device: str = "cuda") -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def train_central(
    epochs: int = 40,
    lr: float = 0.1,
    batch_size: int = 128,
    device: str = "cuda",
):
    os.makedirs("results", exist_ok=True)

    trainset, testloader = get_cifar10_loaders(batch_size=batch_size)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

    model = get_resnet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 30], gamma=0.1)

    for epoch in range(epochs):
        model.train()
        for x, y in trainloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            acc = evaluate(model, testloader, device=device)
            print(f"[Central] Epoch {epoch+1}/{epochs}, test_acc={acc:.4f}")

    acc = evaluate(model, testloader, device=device)
    print(f"[Central] Final test accuracy: {acc:.4f}")

    ckpt_path = os.path.join("results", "central_resnet18.pth")
    torch.save(model.state_dict(), ckpt_path)
    bytes_model = model_bytes(model.state_dict())
    print(f"Saved central model to {ckpt_path}, approx. size (bytes): {bytes_model}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_central(device=device)
