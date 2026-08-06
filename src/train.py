"""
CNN Model Training Pipeline for Handwritten Digit Recognition.

Automates dataset loading, image preprocessing, label one-hot encoding,
model training over 15 epochs, metric visualization, and native Keras model serialization.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import to_categorical

from src.dataset import MNISTDataReader
from src.model import build_digit_cnn_model
from src.preprocess import MNISTPreprocessor
from src.utils import (
    MODELS_DIR,
    RESULTS_DIR,
    NUM_CLASSES,
    ensure_directories_exist,
    logger,
)


class ModelTrainer:
    """Orchestrates CNN model training, progress tracking, plotting, and model saving."""

    def __init__(
        self,
        epochs: int = 15,
        batch_size: int = 64,
        val_split: float = 0.10,
        model_save_path: Optional[Path] = None,
    ) -> None:
        """Initialize ModelTrainer configuration.

        Args:
            epochs (int): Number of training epochs (default: 15).
            batch_size (int): Training mini-batch size (default: 64).
            val_split (float): Fraction of training data held out for validation (default: 0.10).
            model_save_path (Optional[Path]): Destination filepath for saved model.
              Defaults to models/digit_model.keras.
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.val_split = val_split
        self.model_save_path = (
            model_save_path if model_save_path is not None else MODELS_DIR / "digit_model.keras"
        )

        ensure_directories_exist([MODELS_DIR, RESULTS_DIR])
        self.model: Optional[keras.Model] = None
        self.history: Optional[keras.callbacks.History] = None

    def prepare_data(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fetch, preprocess, reshape, and one-hot encode MNIST training and testing sets.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                (x_train_processed, y_train_cat, x_test_processed, y_test_cat)
        """
        logger.info("Loading MNIST dataset for training pipeline...")
        reader = MNISTDataReader()
        (x_train, y_train), (x_test, y_test) = reader.load_data()

        preprocessor = MNISTPreprocessor()

        # Step 1: Normalize images to [0.0, 1.0] float range
        logger.info("Normalizing image pixel values...")
        x_train_norm = preprocessor.normalize_images(x_train)
        x_test_norm = preprocessor.normalize_images(x_test)

        # Step 2: Reshape tensors to 4D shape (N, 28, 28, 1)
        logger.info("Reshaping tensors for 2D Convolutional Neural Network...")
        x_train_reshaped = preprocessor.reshape_for_cnn(x_train_norm)
        x_test_reshaped = preprocessor.reshape_for_cnn(x_test_norm)

        # Step 3: Validate shape assertions
        preprocessor.validate_image_shape(x_train_reshaped)
        preprocessor.validate_image_shape(x_test_reshaped)

        # Step 4: Convert integer target labels to categorical one-hot vectors
        logger.info(f"Converting target labels to one-hot encoding ({NUM_CLASSES} classes)...")
        y_train_cat = to_categorical(y_train, num_classes=NUM_CLASSES)
        y_test_cat = to_categorical(y_test, num_classes=NUM_CLASSES)

        return x_train_reshaped, y_train_cat, x_test_reshaped, y_test_cat

    def train(self) -> Dict[str, Any]:
        """Execute the CNN training pipeline over specified epochs.

        Returns:
            Dict[str, Any]: Final metric results containing train/val accuracy and loss.

        Raises:
            RuntimeError: If training fails or model saving encounters errors.
        """
        x_train, y_train, x_test, y_test = self.prepare_data()

        # Build and compile CNN model
        self.model = build_digit_cnn_model()

        logger.info(
            f"Starting CNN model training: Epochs={self.epochs}, "
            f"Batch Size={self.batch_size}, Validation Split={self.val_split:.0%}"
        )

        try:
            self.history = self.model.fit(
                x_train,
                y_train,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=self.val_split,
                verbose=1,
            )

            logger.info("Model training completed successfully.")

            # Save model in native Keras format
            self.save_model()

            # Plot and save metric loss & accuracy figures
            self.plot_metrics()

            # Extract final epoch performance metrics
            final_metrics = self.display_final_metrics()
            return final_metrics

        except Exception as exc:
            logger.error(f"Error encountered during model training: {exc}")
            raise RuntimeError(f"Training Pipeline Error: {exc}") from exc

    def save_model(self) -> None:
        """Save the trained model to disk in native Keras format (.keras)."""
        if self.model is None:
            raise ValueError("No model available to save. Run train() first.")

        try:
            self.model.save(str(self.model_save_path))
            logger.info(f"Trained CNN model successfully saved to '{self.model_save_path}'.")
            print(f"\nModel saved successfully at: {self.model_save_path}")
        except Exception as exc:
            logger.error(f"Failed to save trained model to '{self.model_save_path}': {exc}")
            raise OSError(f"Model Save Exception: {exc}") from exc

    def plot_metrics(self) -> None:
        """Automatically generate and save training loss and accuracy graphs to results directory."""
        if self.history is None:
            raise ValueError("No training history found. Run train() first.")

        hist = self.history.history
        epochs_range = range(1, len(hist["accuracy"]) + 1)

        # Plot 1: Training & Validation Accuracy Graph
        plt.figure(figsize=(8, 6))
        plt.plot(epochs_range, hist["accuracy"], "b-o", linewidth=2, label="Training Accuracy")
        plt.plot(epochs_range, hist["val_accuracy"], "r-s", linewidth=2, label="Validation Accuracy")
        plt.title("CNN Training vs Validation Accuracy", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()

        acc_file = RESULTS_DIR / "accuracy.png"
        plt.savefig(acc_file, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Accuracy graph saved to '{acc_file}'.")

        # Plot 2: Training & Validation Loss Graph
        plt.figure(figsize=(8, 6))
        plt.plot(epochs_range, hist["loss"], "b-o", linewidth=2, label="Training Loss")
        plt.plot(epochs_range, hist["val_loss"], "r-s", linewidth=2, label="Validation Loss")
        plt.title("CNN Training vs Validation Loss", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss (Categorical Crossentropy)", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()

        loss_file = RESULTS_DIR / "loss.png"
        plt.savefig(loss_file, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Loss graph saved to '{loss_file}'.")

        print(f"Accuracy graph saved to: {acc_file}")
        print(f"Loss graph saved to    : {loss_file}")

    def display_final_metrics(self) -> Dict[str, float]:
        """Format and print final training vs validation metrics."""
        if self.history is None:
            raise ValueError("Training history not found.")

        hist = self.history.history
        final_train_acc = float(hist["accuracy"][-1])
        final_val_acc = float(hist["val_accuracy"][-1])
        final_train_loss = float(hist["loss"][-1])
        final_val_loss = float(hist["val_loss"][-1])

        print("\n" + "=" * 55)
        print("          FINAL MODEL TRAINING METRICS RESULT          ")
        print("=" * 55)
        print(f"  Training Accuracy   : {final_train_acc * 100:.2f}% ({final_train_acc:.4f})")
        print(f"  Validation Accuracy : {final_val_acc * 100:.2f}% ({final_val_acc:.4f})")
        print(f"  Training Loss       : {final_train_loss:.4f}")
        print(f"  Validation Loss     : {final_val_loss:.4f}")
        print("=" * 55 + "\n")

        return {
            "train_acc": final_train_acc,
            "val_acc": final_val_acc,
            "train_loss": final_train_loss,
            "val_loss": final_val_loss,
        }


def main() -> None:
    """Execution entry point for training CNN model."""
    trainer = ModelTrainer(epochs=15, batch_size=64, val_split=0.10)
    trainer.train()


if __name__ == "__main__":
    main()
