"""Copilot Header: Synthetic dummy dataset generator for real-vs-ai project.
Creates simple colored pattern images to emulate two classes for rapid testing.
"""
from __future__ import annotations
import argparse
import os
import random
from typing import Tuple
from PIL import Image, ImageDraw

random.seed(42)


def make_real_image(size: Tuple[int, int]) -> Image.Image:
    img = Image.new("RGB", size, (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
    draw = ImageDraw.Draw(img)
    # draw random rectangles
    for _ in range(5):
        x1, y1 = random.randint(0, size[0]-10), random.randint(0, size[1]-10)
        x2, y2 = x1 + random.randint(5, 50), y1 + random.randint(5, 50)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255))
    return img


def make_ai_image(size: Tuple[int, int]) -> Image.Image:
    img = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(img)
    # simulate a simple face-like pattern
    w, h = size
    draw.ellipse([w*0.25, h*0.2, w*0.75, h*0.8], fill=(random.randint(50,200), 0, random.randint(50,200)))
    draw.ellipse([w*0.4, h*0.35, w*0.48, h*0.45], fill=(255,255,255))
    draw.ellipse([w*0.52, h*0.35, w*0.60, h*0.45], fill=(255,255,255))
    draw.rectangle([w*0.45, h*0.55, w*0.55, h*0.60], fill=(255,255,255))
    return img


def generate(out: str, n: int, size: int = 224) -> None:
    real_dir = os.path.join(out, "real")
    ai_dir = os.path.join(out, "ai")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(ai_dir, exist_ok=True)
    for i in range(n):
        make_real_image((size, size)).save(os.path.join(real_dir, f"real_{i}.png"))
        make_ai_image((size, size)).save(os.path.join(ai_dir, f"ai_{i}.png"))
    print(f"Dummy dataset created at {out} with {n*2} images.")


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic dummy dataset.")
    parser.add_argument("--out", type=str, default="dataset/dummy", help="Output directory")
    parser.add_argument("--n", type=int, default=50, help="Images per class")
    parser.add_argument("--size", type=int, default=224, help="Image size")
    args = parser.parse_args()
    generate(args.out, args.n, args.size)


if __name__ == "__main__":
    main()
