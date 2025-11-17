"""Copilot Header: Unit tests for data utilities in real-vs-ai project."""
import os
from src.generate_dummy_dataset import generate
from src.data_utils import build_datasets


def test_build_datasets():
    out = "dataset/dummy_test"
    generate(out, n=5, size=64)  # smaller images okay
    train_ds, val_ds, class_names = build_datasets(out, img_size=(224, 224), batch_size=4, val_split=0.2)
    assert len(class_names) == 2
    batch = next(iter(train_ds))
    images, labels = batch
    assert images.shape[1:3] == (224, 224)
    assert labels.shape[0] == images.shape[0]
