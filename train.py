from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim

from src.data import get_loaders
from src.model import create_model


def train(
    source: str = "pytorch",
    epochs: int = 5,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    model_path: str = "models/mlp_mnist.pt",
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_loaders(source=source, batch_size=batch_size)
    model = create_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loaders.train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()  # Backpropagation: tinh gradient cho cac tham so.
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total
        test_acc = evaluate(model, loaders.test_loader, device)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"test_acc={test_acc:.4f}"
        )

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved model to {output_path}")
    return output_path


@torch.no_grad()
def evaluate(model: nn.Module, data_loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return correct / total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MLP classifier for MNIST.")
    parser.add_argument("--source", choices=["pytorch", "keras"], default="pytorch")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--model", default="models/mlp_mnist.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        source=args.source,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        model_path=args.model,
    )
