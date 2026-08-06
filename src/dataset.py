"""
MNIST Dataset Processing Module for Handwritten Digit Recognition.

This module automates downloading, loading, statistics extraction, and
visualization of the standard MNIST handwritten digits dataset using TensorFlow Keras.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.utils import (
    ensure_directories_exist,
    logger,
    NUM_CLASSES,
    RESULTS_DIR,
)


class MNISTDataReader:
    """Encapsulates loading, analyzing, and plotting the MNIST handwritten digits dataset."""

    def __init__(self) -> None:
        """Initialize the MNISTDataReader instance."""
        self.x_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.x_test: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None

    def load_data(
        self,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """Automatically load the MNIST dataset from TensorFlow Keras.

        Returns:
            Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
                ((x_train, y_train), (x_test, y_test)) containing train and test sets.

        Raises:
            RuntimeError: If data downloading or loading fails.
        """
        logger.info("Initiating load of MNIST dataset via TensorFlow Keras...")

        try:
            # Load raw MNIST dataset arrays (uint8 image data: 0 to 255)
            (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()

            self.x_train = x_tr
            self.y_train = y_tr
            self.x_test = x_te
            self.y_test = y_te

            logger.info("MNIST dataset successfully loaded into memory.")
            return (self.x_train, self.y_train), (self.x_test, self.y_test)

        except Exception as exc:
            logger.error(f"Failed to download or load MNIST dataset: {exc}")
            raise RuntimeError(f"MNIST Data Loading Failure: {exc}") from exc

    def get_dataset_summary(self) -> Dict[str, Any]:
        """Extract key dataset statistics and metadata.

        Returns:
            Dict[str, Any]: Dictionary containing dataset metrics:
                - num_train_images (int)
                - num_test_images (int)
                - image_height (int)
                - image_width (int)
                - image_dimensions (Tuple[int, int])
                - num_classes (int)

        Raises:
            ValueError: If dataset has not been loaded prior to analysis.
        """
        if self.x_train is None or self.x_test is None or self.y_train is None:
            raise ValueError("Dataset not loaded. Call 'load_data()' first.")

        num_train = int(self.x_train.shape[0])
        num_test = int(self.x_test.shape[0])
        img_height, img_width = int(self.x_train.shape[1]), int(self.x_train.shape[2])
        unique_classes = len(np.unique(self.y_train))

        summary = {
            "num_train_images": num_train,
            "num_test_images": num_test,
            "image_height": img_height,
            "image_width": img_width,
            "image_dimensions": (img_height, img_width),
            "num_classes": max(unique_classes, NUM_CLASSES),
        }
        return summary

    def print_dataset_summary(self) -> None:
        """Display dataset statistics prominently in console and log output."""
        summary = self.get_dataset_summary()

        print("\n" + "=" * 50)
        print("         MNIST DATASET SUMMARY METRICS         ")
        print("=" * 50)
        print(f"  Training Images Count   : {summary['num_train_images']:,}")
        print(f"  Testing Images Count    : {summary['num_test_images']:,}")
        print(
            f"  Image Dimensions (H x W): {summary['image_height']} x {summary['image_width']} pixels"
        )
        print(f"  Number of Classes       : {summary['num_classes']} (Digits 0-9)")
        print("=" * 50 + "\n")

        logger.info(
            f"Summary: {summary['num_train_images']} train samples, "
            f"{summary['num_test_images']} test samples, "
            f"shape {summary['image_dimensions']}, {summary['num_classes']} classes."
        )

    def display_sample_images(
        self,
        num_samples: int = 10,
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Plot the first N sample images with their ground-truth labels using Matplotlib.

        Args:
            num_samples (int): Number of sample images to display (default: 10).
            save_path (Optional[Union[str, Path]]): Destination filepath to save the plot figure.
              If None, defaults to results/mnist_samples.png.

        Raises:
            ValueError: If dataset is not loaded or num_samples is non-positive.
        """
        if self.x_train is None or self.y_train is None:
            raise ValueError("Dataset not loaded. Call 'load_data()' first.")

        if num_samples <= 0:
            raise ValueError("num_samples must be a positive integer.")

        ensure_directories_exist([RESULTS_DIR])
        if save_path is None:
            save_path = RESULTS_DIR / "mnist_samples.png"
        else:
            save_path = Path(save_path)

        logger.info(f"Generating visualization plot for first {num_samples} MNIST samples...")

        fig, axes = plt.subplots(2, 5, figsize=(12, 6))
        fig.suptitle("MNIST Dataset - First 10 Sample Images & Labels", fontsize=16, fontweight="bold")

        for idx in range(num_samples):
            row = idx // 5
            col = idx % 5
            ax = axes[row, col]

            # Display 28x28 grayscale pixel array
            ax.imshow(self.x_train[idx], cmap="gray")
            ax.set_title(f"Label: {self.y_train[idx]}", fontsize=12, fontweight="medium")
            ax.axis("off")

        plt.tight_layout()

        # Save plot figure to results directory
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Sample visualization saved successfully to '{save_path}'.")

        # Close figure window after saving to free memory resources
        plt.close(fig)
        print(f"Sample visualization plot saved to: {save_path}")


def main() -> None:
    """Execution entry point for testing dataset loading and analysis."""
    reader = MNISTDataReader()
    reader.load_data()
    reader.print_dataset_summary()
    reader.display_sample_images(num_samples=10)


if __name__ == "__main__":
    main()
