"""Copilot Header: Model utilities for real-vs-ai project.
Defines create_model (transfer learning) and unfreeze_and_finetune.
"""
from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import layers, models
import logging
logger = logging.getLogger(__name__)

BACKBONES = {
    "EfficientNetB0": tf.keras.applications.EfficientNetB0,
    "MobileNetV2": tf.keras.applications.MobileNetV2,
}


def create_model(img_size=(224, 224, 3), backbone: str = "EfficientNetB0", num_classes: int = 2, lr: float = 1e-4):
    """Create a transfer learning model with specified backbone."""
    if backbone not in BACKBONES:
        logger.warning(f"Backbone {backbone} not recognized. Falling back to MobileNetV2.")
        backbone = "MobileNetV2"
    base_model_fn = BACKBONES[backbone]
    base_model = base_model_fn(include_top=False, weights="imagenet", input_shape=img_size, pooling=None)
    base_model.trainable = False

    inputs = layers.Input(shape=img_size)
    x = tf.keras.applications.efficientnet.preprocess_input(inputs) if backbone.startswith("EfficientNet") else tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name=f"{backbone}_real_vs_ai")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    logger.info(f"Model {model.name} created with backbone {backbone}.")
    return model


def unfreeze_and_finetune(model: tf.keras.Model, n_layers: int = 20, lr: float = 1e-5):
    """Unfreeze last n_layers of base model and recompile for fine-tuning."""
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break
    if base_model is None:
        logger.error("Base model not found for fine-tuning.")
        return model

    for layer in base_model.layers[-n_layers:]:
        layer.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    logger.info(f"Unfroze last {n_layers} layers for fine-tuning with lr={lr}.")
    return model
