"""
Image Augmentation and Computer Vision Transform Visualizer for Handwritten Digit Recognition.

Applies spatial rotations, scaling, translations, Gaussian noise, Gaussian blur, and brightness adjustments
to digit images, saving 3x3 visualization grids under results/augmentation/.

Author: AI/ML Engineering Team
License: MIT
"""

import time
from pathlib import Path
from typing import Union, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")  # Thread-safe headless backend
import matplotlib.pyplot as plt
import numpy as np

from src.utils import RESULTS_DIR, ensure_directories_exist, logger

AUGMENTATION_DIR: Path = RESULTS_DIR / "augmentation"


class ImageAugmentor:
    """Encapsulates image augmentation transformations and grid visualization."""

    @staticmethod
    def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by given angle in degrees."""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))

    @staticmethod
    def scale_image(img: np.ndarray, scale_factor: float) -> np.ndarray:
        """Scale image by scale factor while preserving original dimensions."""
        h, w = img.shape[:2]
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if scale_factor > 1.0:
            # Crop center
            start_y = (new_h - h) // 2
            start_x = (new_w - w) // 2
            return resized[start_y : start_y + h, start_x : start_x + w]
        else:
            # Pad border
            canvas = np.ones_like(img) * 255
            start_y = (h - new_h) // 2
            start_x = (w - new_w) // 2
            canvas[start_y : start_y + new_h, start_x : start_x + new_w] = resized
            return canvas

    @staticmethod
    def translate_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """Translate image by dx and dy pixels."""
        h, w = img.shape[:2]
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))

    @staticmethod
    def add_gaussian_noise(img: np.ndarray, mean: float = 0, std: float = 25) -> np.ndarray:
        """Add Gaussian noise to image array."""
        noise = np.random.normal(mean, std, img.shape).astype(np.float32)
        noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return noisy

    @staticmethod
    def apply_blur(img: np.ndarray, ksize: Tuple[int, int] = (5, 5)) -> np.ndarray:
        """Apply Gaussian blur filtering."""
        return cv2.GaussianBlur(img, ksize, 0)

    @staticmethod
    def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
        """Adjust image brightness scaling."""
        return cv2.convertScaleAbs(img, alpha=factor, beta=0)

    @classmethod
    def generate_augmentation_grid(
        cls,
        image_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Generate a 3x3 visualization grid of augmented image variations.

        Args:
            image_path (Union[str, Path]): Path to input image file.
            output_dir (Optional[Union[str, Path]]): Destination folder for grid image.

        Returns:
            Path: Path to saved 3x3 visualization grid PNG file.
        """
        out_dir = Path(output_dir) if output_dir else AUGMENTATION_DIR
        ensure_directories_exist([out_dir])

        img_path = Path(image_path)
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Could not load image at '{img_path}'.")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Generate 8 Transformations
        rot_pos = cls.rotate_image(img_rgb, 15)
        rot_neg = cls.rotate_image(img_rgb, -15)
        scaled = cls.scale_image(img_rgb, 1.2)
        translated = cls.translate_image(img_rgb, 5, -5)
        noisy = cls.add_gaussian_noise(img_rgb, std=30)
        blurred = cls.apply_blur(img_rgb, (5, 5))
        bright_high = cls.adjust_brightness(img_rgb, 1.4)
        bright_low = cls.adjust_brightness(img_rgb, 0.6)

        transforms = [
            ("Original Image", img_rgb),
            ("Rotated (+15°)", rot_pos),
            ("Rotated (-15°)", rot_neg),
            ("Scaled (1.2x Zoom)", scaled),
            ("Translated (Shift)", translated),
            ("Gaussian Noise", noisy),
            ("Gaussian Blur", blurred),
            ("High Brightness", bright_high),
            ("Low Brightness", bright_low),
        ]

        fig, axes = plt.subplots(3, 3, figsize=(9, 9))
        fig.suptitle("Handwritten Digit Data Augmentations Grid", fontsize=14, fontweight="bold", y=0.98)

        for idx, (title, transformed_img) in enumerate(transforms):
            row, col = divmod(idx, 3)
            ax = axes[row, col]
            ax.imshow(transformed_img)
            ax.set_title(title, fontsize=10, fontweight="semibold")
            ax.axis("off")

        plt.tight_layout()

        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        grid_filename = f"aug_grid_{timestamp_str}.png"
        grid_path = out_dir / grid_filename

        plt.savefig(grid_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Generated data augmentation 3x3 grid at '{grid_path}'.")
        return grid_path


if __name__ == "__main__":
    test_img = AUGMENTATION_DIR / "sample_digit.png"
    ensure_directories_exist([AUGMENTATION_DIR])
    if not test_img.exists():
        dummy = np.ones((100, 100, 3), dtype=np.uint8) * 255
        cv2.putText(dummy, "3", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)
        cv2.imwrite(str(test_img), dummy)
    grid_out = ImageAugmentor.generate_augmentation_grid(test_img)
    print(f"Created Augmentation Grid: {grid_out}")
