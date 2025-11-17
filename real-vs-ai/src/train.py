"""Copilot Header: Training script for real-vs-ai project.
Trains transfer learning model and optionally fine-tunes last layers.
"""
from __future__ import annotations
import argparse
import os
import tensorflow as tf
import logging
logger = logging.getLogger(__name__)

from data_utils import build_datasets, get_class_weights
from model_utils import create_model, unfreeze_and_finetune

DEFAULT_MODEL_PATH = "saved_models/model.h5"


def train(args):
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    train_ds, val_ds, class_names = build_datasets(
        args.data, batch_size=args.batch, img_size=(224, 224), val_split=0.2, seed=42
    )
    logger.info(f"Classes: {class_names}")
    model = create_model(img_size=(224, 224, 3), backbone=args.backbone, num_classes=len(class_names), lr=args.lr)

    class_weights = None
    try:
        class_weights = get_class_weights(args.data)
        logger.info(f"Class weights: {class_weights}")
    except Exception as e:
        logger.warning(f"Could not compute class weights: {e}")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.save, save_best_only=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, monitor="val_loss"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2
    )

    if args.finetune_layers > 0 and args.finetune_epochs > 0:
        logger.info("Starting fine-tuning phase...")
        model = unfreeze_and_finetune(model, n_layers=args.finetune_layers, lr=args.finetune_lr)
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.finetune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=2
        )
        history.history["finetune"] = ft_history.history

    # Ensure final model saved
    model.save(args.save)
    logger.info(f"Training complete. Model saved to {args.save}")
    return history


def parse_args():
    parser = argparse.ArgumentParser(description="Train real-vs-ai model.")
    default_data = "dataset/dummy" if os.path.isdir("dataset/dummy") else "dataset"
    parser.add_argument("--data", type=str, default=default_data, help="Dataset directory root")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--backbone", type=str, default="EfficientNetB0", choices=["EfficientNetB0", "MobileNetV2"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--finetune_layers", type=int, default=0, help="Number of last layers to unfreeze")
    parser.add_argument("--finetune_epochs", type=int, default=0, help="Fine-tune epochs")
    parser.add_argument("--finetune_lr", type=float, default=1e-5, help="Learning rate for fine-tuning")
    return parser.parse_args()


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
