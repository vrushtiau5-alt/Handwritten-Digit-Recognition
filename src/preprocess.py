"""
Image Preprocessing Pipeline Module for Handwritten Digit Recognition.

Provides robust functions to normalize pixel intensity ranges, reshape array tensors
for 2D Convolutional Neural Networks, validate tensor shapes, and display processed outputs.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
from typing import Tuple, Optional, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.utils import (
    IMAGE_ROWS,
    IMAGE_COLS,
    IMAGE_CHANNELS,
    INPUT_SHAPE,
    RESULTS_DIR,
    ensure_directories_exist,
    logger,
)


class MNISTPreprocessor:
    """Encapsulates image preprocessing functions for CNN model ingestion."""

    @staticmethod
    def normalize_images(images: np.ndarray) -> np.ndarray:
        """Normalize image pixel intensity values from integer range [0, 255] to float range [0.0, 1.0].

        Args:
            images (np.ndarray): Input image array (uint8 or float).

        Returns:
            np.ndarray: Normalized image array with dtype float32 in range [0.0, 1.0].

        Raises:
            TypeError: If input images is not a numpy ndarray.
            ValueError: If input array is empty or contains non-numeric values.
        """
        if not isinstance(images, np.ndarray):
            logger.error("Normalization input is not a numpy array.")
            raise TypeError(f"Expected numpy.ndarray, got {type(images)}")

        if images.size == 0:
            logger.error("Normalization input array is empty.")
            raise ValueError("Input array for normalization cannot be empty.")

        try:
            # Cast array to 32-bit floating point precision
            normalized = images.astype(np.float32)

            # Rescale values if they exceed 1.0
            if normalized.max() > 1.0:
                normalized /= 255.0

            logger.info(
                f"Normalized images shape {normalized.shape} | "
                f"Min pixel: {normalized.min():.2f}, Max pixel: {normalized.max():.2f}"
            )
            return normalized

        except Exception as exc:
            logger.error(f"Error during image normalization: {exc}")
            raise RuntimeError(f"Image Normalization Error: {exc}") from exc

    @staticmethod
    def reshape_for_cnn(
        images: np.ndarray,
        target_rows: int = IMAGE_ROWS,
        target_cols: int = IMAGE_COLS,
        channels: int = IMAGE_CHANNELS,
    ) -> np.ndarray:
        """Reshape 3D image batch array (N, H, W) to 4D tensor shape (N, H, W, C) suitable for CNNs.

        Args:
            images (np.ndarray): Input 3D or 4D image array.
            target_rows (int): Expected image height in pixels (default: 28).
            target_cols (int): Expected image width in pixels (default: 28).
            channels (int): Color channel count (default: 1 for grayscale).

        Returns:
            np.ndarray: Reshaped 4D array with shape (N, target_rows, target_cols, channels).

        Raises:
            ValueError: If array dimensions or size are incompatible with target shape.
        """
        if not isinstance(images, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(images)}")

        num_samples = images.shape[0]

        try:
            if images.ndim == 3:
                reshaped = images.reshape((num_samples, target_rows, target_cols, channels))
            elif images.ndim == 4:
                reshaped = images.reshape((num_samples, target_rows, target_cols, channels))
            else:
                raise ValueError(
                    f"Unsupported array rank {images.ndim}. Expected 3D (N, H, W) or 4D (N, H, W, C)."
                )

            logger.info(f"Reshaped image tensor to 4D shape: {reshaped.shape}")
            return reshaped

        except Exception as exc:
            logger.error(f"Failed to reshape array with shape {images.shape}: {exc}")
            raise ValueError(f"Reshaping failed for input tensor: {exc}") from exc

    @staticmethod
    def validate_image_shape(
        images: np.ndarray,
        expected_shape: Optional[Tuple[int, ...]] = None,
    ) -> bool:
        """Validate whether an image tensor satisfies expected dimension requirements.

        Args:
            images (np.ndarray): Tensor array to validate.
            expected_shape (Optional[Tuple[int, ...]]): Target shape tuple suffix (e.g. (28, 28, 1)).
              If None, defaults to INPUT_SHAPE (28, 28, 1).

        Returns:
            bool: True if tensor shape is valid.

        Raises:
            ValueError: If image dimensions do not match the expected shape requirement.
        """
        if not isinstance(images, np.ndarray):
            raise TypeError(f"Input must be numpy.ndarray, got {type(images)}")

        if expected_shape is None:
            expected_shape = INPUT_SHAPE

        # Check tail dimensions (ignoring batch size N at index 0)
        actual_subshape = images.shape[1:]

        if actual_subshape != expected_shape:
            msg = (
                f"Validation Failure: Image sample shape {actual_subshape} "
                f"does not match expected shape {expected_shape}."
            )
            logger.error(msg)
            raise ValueError(msg)

        logger.info(f"Shape Validation Passed: Batch {images.shape} matches sub-shape {expected_shape}.")
        return True

    @staticmethod
    def display_processed_samples(
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_samples: int = 5,
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Visualize processed (normalized and reshaped) images alongside pixel intensity histograms.

        Args:
            images (np.ndarray): Preprocessed image batch array.
            labels (Optional[np.ndarray]): Target class labels corresponding to images.
            num_samples (int): Number of sample images to display (default: 5).
            save_path (Optional[Union[str, Path]]): Destination filepath to save output figure.
              Defaults to results/processed_samples.png.
        """
        ensure_directories_exist([RESULTS_DIR])
        if save_path is None:
            save_path = RESULTS_DIR / "processed_samples.png"
        else:
            save_path = Path(save_path)

        num_to_show = min(num_samples, images.shape[0])
        fig, axes = plt.subplots(2, num_to_show, figsize=(3 * num_to_show, 6))
        fig.suptitle("Preprocessed MNIST Samples & Pixel Distributions", fontsize=14, fontweight="bold")

        for idx in range(num_to_show):
            img = images[idx]

            # Display image in top row
            ax_img = axes[0, idx] if num_to_show > 1 else axes[0]
            display_img = img.squeeze() if img.ndim == 3 else img
            ax_img.imshow(display_img, cmap="gray", vmin=0.0, vmax=1.0)

            title_text = f"Sample #{idx + 1}"
            if labels is not None:
                title_text += f"\nLabel: {labels[idx]}"
            ax_img.set_title(title_text, fontsize=10)
            ax_img.axis("off")

            # Display pixel intensity distribution in bottom row
            ax_hist = axes[1, idx] if num_to_show > 1 else axes[1]
            ax_hist.hist(img.ravel(), bins=20, range=(0.0, 1.0), color="skyblue", edgecolor="black")
            ax_hist.set_title("Intensity Range", fontsize=9)
            ax_hist.set_xlabel("Pixel Value", fontsize=8)
            ax_hist.set_ylabel("Count", fontsize=8)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Processed sample visualization plot saved to '{save_path}'.")
        print(f"Processed sample visualization saved to: {save_path}")


def main() -> None:
    """Module entry point for testing preprocessing routines with sample data."""
    from src.dataset import MNISTDataReader

    # 1. Load data
    reader = MNISTDataReader()
    (x_train, y_train), _ = reader.load_data()

    # 2. Preprocess data
    preprocessor = MNISTPreprocessor()
    x_train_norm = preprocessor.normalize_images(x_train)
    x_train_reshaped = preprocessor.reshape_for_cnn(x_train_norm)

    # 3. Validate shape
    preprocessor.validate_image_shape(x_train_reshaped, expected_shape=(28, 28, 1))

    # 4. Display & save processed samples
    preprocessor.display_processed_samples(x_train_reshaped, labels=y_train, num_samples=5)


if __name__ == "__main__":
    main()
