"""Copilot Header: Inference utilities and CLI for real-vs-ai project.
Loads trained model (or creates new) and performs predictions, including a predict_image_bytes helper.
"""
from __future__ import annotations
import argparse
import os
from typing import List, Dict
import numpy as np
from PIL import Image
import logging
logger = logging.getLogger(__name__)
import tensorflow as tf

from model_utils import create_model
from utils import read_image_bytes, load_labels
from explainability import find_last_conv_layer, make_gradcam_heatmap, overlay_heatmap, prepare_image_for_model

MODEL_PATH_DEFAULT = "saved_models/model.h5"
LABELS = load_labels()

_cached_model = None


def load_model(path: str = MODEL_PATH_DEFAULT) -> tf.keras.Model:
    global _cached_model
    if _cached_model is not None:
        return _cached_model
    if os.path.exists(path):
        logger.info(f"Loading trained model from {path}")
        _cached_model = tf.keras.models.load_model(path)
    else:
        logger.warning("Model file not found. Creating a new untrained model; predictions will be random.")
        _cached_model = create_model()
    return _cached_model


def predict_image_bytes(b: bytes) -> Dict:
    model = load_model()
    img = read_image_bytes(b)
    arr = prepare_image_for_model(img)
    preds = model.predict(arr, verbose=0)[0]
    label_index = int(np.argmax(preds))
    label = LABELS[label_index]
    confidence = float(preds[label_index])
    all_probs = {LABELS[i]: float(p) for i, p in enumerate(preds)}
    return {"label": label, "confidence": confidence, "all": all_probs}


def predict_paths(paths: List[str]) -> List[Dict]:
    results = []
    for p in paths:
        with open(p, "rb") as f:
            results.append({"path": p, **predict_image_bytes(f.read())})
    return results


def save_gradcam(image_path: str, out_path: str):
    model = load_model()
    with open(image_path, "rb") as f:
        img = read_image_bytes(f.read())
    arr = prepare_image_for_model(img)
    try:
        last_conv = find_last_conv_layer(model)
    except Exception as e:
        logger.error(f"Grad-CAM layer search failed: {e}")
        return
    heatmap = make_gradcam_heatmap(arr, model, last_conv)
    original = np.array(img.resize((224, 224)))
    overlay = overlay_heatmap(original, heatmap)
    Image.fromarray(overlay).save(out_path)
    logger.info(f"Grad-CAM saved to {out_path}")


def cli():
    parser = argparse.ArgumentParser(description="Inference CLI for real-vs-ai model.")
    parser.add_argument("--images", nargs="+", help="Image file paths")
    parser.add_argument("--model", type=str, default=MODEL_PATH_DEFAULT, help="Model path (.h5)")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM overlay for each image")
    args = parser.parse_args()

    if not args.images:
        parser.error("Provide at least one image path.")

    global _cached_model
    _cached_model = None
    load_model(args.model)

    results = predict_paths(args.images)
    for r in results:
        print(f"{r['path']}: label={r['label']} confidence={r['confidence']:.4f} probs={r['all']}")
        if args.gradcam:
            out_cam = os.path.splitext(r['path'])[0] + "_gradcam.png"
            save_gradcam(r['path'], out_cam)


if __name__ == "__main__":
    cli()
