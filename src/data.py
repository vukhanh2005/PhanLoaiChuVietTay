from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class DatasetLoaders:
    train_loader: DataLoader
    test_loader: DataLoader


def load_mnist_with_pytorch(batch_size: int = 128) -> DatasetLoaders:
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform,
    )
    return DatasetLoaders(
        train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        test_loader=DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
    )


def load_mnist_with_keras(batch_size: int = 128) -> DatasetLoaders:
    from keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = _normalize_keras_images(x_train)
    x_test = _normalize_keras_images(x_test)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    test_dataset = TensorDataset(
        torch.from_numpy(x_test),
        torch.from_numpy(y_test.astype(np.int64)),
    )
    return DatasetLoaders(
        train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        test_loader=DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
    )


def get_loaders(source: str, batch_size: int = 128) -> DatasetLoaders:
    source = source.lower().strip()
    if source == "pytorch":
        return load_mnist_with_pytorch(batch_size=batch_size)
    if source == "keras":
        return load_mnist_with_keras(batch_size=batch_size)
    raise ValueError("source must be 'pytorch' or 'keras'")


def _normalize_keras_images(images: np.ndarray) -> np.ndarray:
    images = images.astype(np.float32) / 255.0
    images = (images - 0.1307) / 0.3081
    return images[:, np.newaxis, :, :]
