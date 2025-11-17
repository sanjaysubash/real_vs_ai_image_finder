"""Copilot Header: Dataset utilities for real-vs-ai project.
Provides build_datasets and get_class_weights using image_dataset_from_directory.
"""
from __future__ import annotations
import os
from typing import Tuple, List
import numpy as np
import tensorflow as tf
from collections import Counter

AUTOTUNE = tf.data.AUTOTUNE


def build_datasets(
    data_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Build train and validation datasets from directory structure.

    Expects data_dir/class_name/*.jpg|png etc.
    Returns (train_ds, val_ds, class_names).
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int"
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int"
    )
    class_names = train_ds.class_names

    # Simple augmentation pipeline (avoid RandomBrightness not present in TF 2.15)
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomContrast(0.1),
    ])

    def augment(images, labels):
        return augmentation(images), labels

    train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)

    # Prefetch for performance
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names


def get_class_weights(data_dir: str) -> dict:
    """Compute class weights to handle imbalance.
    Returns dict: {class_index: weight}
    """
    counts = Counter()
    for cls in sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))):
        cls_path = os.path.join(data_dir, cls)
        n = len([f for f in os.listdir(cls_path) if not f.startswith('.')])
        counts[cls] = n
    if not counts:
        raise ValueError("No classes found to compute weights.")
    total = sum(counts.values())
    class_names = sorted(counts.keys())
    weights = {}
    for idx, name in enumerate(class_names):
        weights[idx] = total / (len(class_names) * counts[name]) if counts[name] > 0 else 0.0
    return weights
