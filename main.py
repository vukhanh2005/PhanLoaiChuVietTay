from __future__ import annotations

import argparse

from gui import DigitRecognizerGUI
from train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MLP MNIST model, then optionally open drawing GUI."
    )
    parser.add_argument("--source", choices=["pytorch", "keras"], default="pytorch")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--model", default="models/mlp_mnist.pt")
    parser.add_argument("--no-gui", action="store_true", help="Only train and save model.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_path = train(
        source=args.source,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        model_path=args.model,
    )

    if not args.no_gui:
        DigitRecognizerGUI(str(model_path)).run()
