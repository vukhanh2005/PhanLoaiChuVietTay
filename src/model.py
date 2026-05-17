from __future__ import annotations

import torch
from torch import nn


class MLPClassifier(nn.Module):
    """Simple MLP for MNIST digit classification."""

    def __init__(
        self,
        input_size: int = 28 * 28,
        hidden_size_1: int = 256,
        hidden_size_2: int = 128,
        num_classes: int = 10,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden_size_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size_1, hidden_size_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size_2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def create_model() -> MLPClassifier:
    return MLPClassifier()
