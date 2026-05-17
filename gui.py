from __future__ import annotations

import argparse
from pathlib import Path
from tkinter import BOTH, BOTTOM, Button, Canvas, Frame, Label, Tk, messagebox

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from src.model import create_model


CANVAS_SIZE = 280
MODEL_IMAGE_SIZE = 28


class DigitRecognizerGUI:
    def __init__(self, model_path: str) -> None:
        self.root = Tk()
        self.root.title("Phan loai chu so viet tay - MLP")
        self.root.resizable(False, False)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x: int | None = None
        self.last_y: int | None = None

        Label(self.root, text="Ve mot chu so tu 0 den 9").pack(pady=(10, 4))
        self.canvas = Canvas(
            self.root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="crosshair",
        )
        self.canvas.pack(padx=12, pady=8)
        self.canvas.bind("<Button-1>", self._start_draw)
        self.canvas.bind("<B1-Motion>", self._paint)
        self.canvas.bind("<ButtonRelease-1>", self._stop_draw)

        actions = Frame(self.root)
        actions.pack(side=BOTTOM, fill=BOTH, padx=12, pady=(0, 12))
        Button(actions, text="Du doan", command=self.predict, width=16).pack(
            side="left",
            padx=(0, 8),
        )
        Button(actions, text="Xoa", command=self.clear, width=16).pack(side="left")

    def _load_model(self, model_path: str):
        path = Path(model_path)
        if not path.exists():
            messagebox.showerror(
                "Khong tim thay model",
                f"Khong tim thay file model:\n{path}\n\nHay train truoc bang main.py hoac train.py.",
            )
            raise FileNotFoundError(path)

        model = create_model().to(self.device)
        state_dict = torch.load(path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def run(self) -> None:
        self.root.mainloop()

    def _start_draw(self, event) -> None:
        self.last_x = event.x
        self.last_y = event.y

    def _paint(self, event) -> None:
        if self.last_x is None or self.last_y is None:
            self._start_draw(event)
            return

        width = 18
        self.canvas.create_line(
            self.last_x,
            self.last_y,
            event.x,
            event.y,
            fill="white",
            width=width,
            capstyle="round",
            smooth=True,
        )
        self.draw.line(
            [self.last_x, self.last_y, event.x, event.y],
            fill=255,
            width=width,
            joint="curve",
        )
        self.last_x = event.x
        self.last_y = event.y

    def _stop_draw(self, _event) -> None:
        self.last_x = None
        self.last_y = None

    def clear(self) -> None:
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

    def predict(self) -> None:
        if self.image.getbbox() is None:
            messagebox.showinfo("Ket qua", "Hay ve mot chu so truoc khi du doan.")
            return

        tensor = preprocess_canvas_image(self.image).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)
            confidence, prediction = probabilities.max(dim=1)

        messagebox.showinfo(
            "Ket qua du doan",
            f"So du doan: {prediction.item()}\nDo tin cay: {confidence.item() * 100:.2f}%",
        )


def preprocess_canvas_image(image: Image.Image) -> torch.Tensor:
    bbox = image.getbbox()
    if bbox is None:
        processed = Image.new("L", (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), 0)
    else:
        digit = image.crop(bbox)
        digit = _resize_digit_keep_aspect_ratio(digit, target_size=20)
        processed = Image.new("L", (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), 0)
        left, top = _center_digit_by_mass(digit)
        processed.paste(digit, (left, top))

    processed = ImageOps.autocontrast(processed)
    array = np.asarray(processed, dtype=np.float32) / 255.0
    array = (array - 0.1307) / 0.3081
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)
    return tensor


def _resize_digit_keep_aspect_ratio(digit: Image.Image, target_size: int) -> Image.Image:
    width, height = digit.size
    if width > height:
        new_width = target_size
        new_height = max(1, round(height * target_size / width))
    else:
        new_height = target_size
        new_width = max(1, round(width * target_size / height))
    return digit.resize((new_width, new_height), Image.Resampling.LANCZOS)


def _center_digit_by_mass(digit: Image.Image) -> tuple[int, int]:
    array = np.asarray(digit, dtype=np.float32)
    ys, xs = np.nonzero(array > 0)
    if len(xs) == 0:
        return (
            (MODEL_IMAGE_SIZE - digit.width) // 2,
            (MODEL_IMAGE_SIZE - digit.height) // 2,
        )

    weights = array[ys, xs]
    center_x = float(np.average(xs, weights=weights))
    center_y = float(np.average(ys, weights=weights))
    left = round((MODEL_IMAGE_SIZE / 2) - center_x)
    top = round((MODEL_IMAGE_SIZE / 2) - center_y)
    left = max(0, min(MODEL_IMAGE_SIZE - digit.width, left))
    top = max(0, min(MODEL_IMAGE_SIZE - digit.height, top))
    return left, top


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open GUI to recognize handwritten digits.")
    parser.add_argument("--model", default="models/mlp_mnist.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = DigitRecognizerGUI(args.model)
    app.run()
