"""Copilot Header: Unit tests for model utilities in real-vs-ai project."""
import tensorflow as tf
import numpy as np
from src.model_utils import create_model


def test_create_model_forward_pass():
    model = create_model()
    x = np.random.rand(1, 224, 224, 3).astype("float32")
    y = model.predict(x, verbose=0)
    assert y.shape == (1, 2)
    assert abs(float(np.sum(y)) - 1) < 1e-5
