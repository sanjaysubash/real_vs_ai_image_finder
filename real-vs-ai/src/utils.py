"""Copilot Header: Utility helper functions for real-vs-ai project.
Includes image reading, JSON report saving, and label management.
"""
from __future__ import annotations
import io
import json
import os
from datetime import datetime
from typing import Dict, List
from PIL import Image

DEFAULT_LABELS = ["real", "ai"]


def read_image_bytes(b: bytes) -> Image.Image:
    """Load an image from raw bytes ensuring RGB mode."""
    img = Image.open(io.BytesIO(b))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def save_report_json(path: str, data: Dict) -> None:
    """Save a JSON report with timestamp appended inside the data."""
    data = dict(data)
    data["timestamp"] = datetime.utcnow().isoformat()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_labels(custom: List[str] | None = None) -> List[str]:
    """Return label list; defaulting to [real, ai]."""
    return custom if custom else DEFAULT_LABELS
