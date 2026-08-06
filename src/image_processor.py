"""
Image Preprocessing Pipeline Module for Custom Handwritten Digit Images.

Provides computer vision routines to process real-world handwritten images
(mobile photos, scanned documents, light/dark backgrounds) into standardized 28x28
float32 4D model tensors suitable for CNN inference.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
from typing import Tuple, Union, Optional

import cv2
import numpy as np
from PIL import Image

from src.utils import logger, IMAGE_ROWS, IMAGE_COLS, INPUT_SHAPE


class CustomImageProcessor:
    """Encapsulates image loading, noise reduction, Otsu thresholding, background auto-inversion,
    bounding-box digit cropping, aspect-ratio centered padding, and normalization routines.
    """

    @staticmethod
    def validate_image_signature(file_path: Union[str, Path]) -> bool:
        """Validate image magic header byte signatures to reject non-image files.

        Args:
            file_path (Union[str, Path]): Path to target file.

        Returns:
            bool: True if file signature matches PNG, JPEG, GIF, or BMP headers.
        """
        target_path = Path(file_path)
        if not target_path.exists():
            return False

        try:
            with open(target_path, "rb") as f:
                header = f.read(8)

            # Check magic signatures
            if header.startswith(b"\x89PNG\r\n\x1a\n"):
                return True  # PNG
            if header.startswith(b"\xff\xd8\xff"):
                return True  # JPEG/JPG
            if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):
                return True  # GIF
            if header.startswith(b"BM"):
                return True  # BMP
            return False
        except Exception:
            return False

    @staticmethod
    def load_image(file_path: Union[str, Path]) -> np.ndarray:
        """Load an image from disk using OpenCV with PIL fallback.

        Args:
            file_path (Union[str, Path]): Absolute or relative filepath to input image.

        Returns:
            np.ndarray: BGR or Grayscale image array.

        Raises:
            FileNotFoundError: If the image file path does not exist.
            ValueError: If the file is empty, corrupted, non-image, or unsupported.
        """
        target_path = Path(file_path)

        if not target_path.exists():
            msg = f"Missing Image File: The specified image path does not exist at '{target_path}'."
            logger.error(msg)
            raise FileNotFoundError(msg)

        if target_path.stat().st_size == 0:
            msg = f"Empty Image File: File '{target_path}' has 0 bytes size."
            logger.error(msg)
            raise ValueError(msg)

        if not CustomImageProcessor.validate_image_signature(target_path):
            msg = f"Security Error: File '{target_path.name}' failed magic byte image signature validation."
            logger.error(msg)
            raise ValueError(msg)

        try:
            # Read image using OpenCV
            img = cv2.imread(str(target_path))

            if img is None:
                # Fallback attempt using PIL
                with Image.open(target_path) as pil_img:
                    img = np.array(pil_img)
                    if img.ndim == 3 and img.shape[2] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            if img is None or img.size == 0:
                raise ValueError(f"Corrupted or unsupported image file at '{target_path}'.")

            logger.info(f"Loaded input image '{target_path.name}' with shape {img.shape}.")
            return img

        except Exception as exc:
            msg = f"Failed to load or parse image '{target_path}': {exc}"
            logger.error(msg)
            raise ValueError(msg) from exc

    @staticmethod
    def convert_to_grayscale(img: np.ndarray) -> np.ndarray:
        """Convert multi-channel image (BGR/RGB) to single-channel 8-bit grayscale array.

        Args:
            img (np.ndarray): Input image array.

        Returns:
            np.ndarray: Grayscale image array.
        """
        if img.ndim == 2:
            return img.copy()

        if img.ndim == 3:
            if img.shape[2] == 4:  # RGBA / BGRA
                img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            elif img.shape[2] == 3:  # BGR
                return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        raise ValueError(f"Unsupported image dimensions for grayscale conversion: shape {img.shape}")

    @staticmethod
    def remove_noise(img: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
        """Apply Gaussian Blur smoothing to eliminate camera noise and scanning artifacts.

        Args:
            img (np.ndarray): Input grayscale image.
            kernel_size (Tuple[int, int]): Gaussian kernel size (default: 5x5).

        Returns:
            np.ndarray: Noise-reduced grayscale image array.
        """
        return cv2.GaussianBlur(img, kernel_size, 0)

    @staticmethod
    def apply_threshold(img: np.ndarray) -> np.ndarray:
        """Apply Otsu's automatic binarization to produce a crisp binary mask.

        Args:
            img (np.ndarray): Single-channel grayscale image array.

        Returns:
            np.ndarray: Binary image array with pixel values 0 or 255.
        """
        _, binary_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary_img

    @staticmethod
    def invert_image_if_needed(img: np.ndarray) -> np.ndarray:
        """Ensure standard MNIST format (Black background = 0, White foreground digit = 255).
        Automatically inverts image if light/white background is detected.

        Args:
            img (np.ndarray): Binary image array.

        Returns:
            np.ndarray: Binary image with dark background and bright digit pixels.
        """
        # Calculate average pixel intensity along image borders
        h, w = img.shape
        border_pixels = np.concatenate(
            [
                img[0, :],  # Top edge
                img[h - 1, :],  # Bottom edge
                img[:, 0],  # Left edge
                img[:, w - 1],  # Right edge
            ]
        )

        mean_border_val = np.mean(border_pixels)

        # If borders are predominantly bright (>127), invert colors
        if mean_border_val > 127:
            logger.info("White background detected. Inverting image colors to MNIST standard.")
            return cv2.bitwise_not(img)

        return img.copy()

    @staticmethod
    def crop_digit(img: np.ndarray, min_area: int = 15) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Locate bounding box enclosing the foreground handwritten digit contours and crop tightly.

        Args:
            img (np.ndarray): Binary image (black background, white digit).
            min_area (int): Minimum contour area in pixels to ignore speckle noise.

        Returns:
            Tuple[np.ndarray, Tuple[int, int, int, int]]:
                (Cropped digit subarray, (x, y, width, height) bounding box)

        Raises:
            ValueError: If no valid digit contour is detected in the image.
        """
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter out minor noise contours
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]

        if not valid_contours:
            msg = "No Digit Detected: Image does not contain a distinguishable handwritten digit."
            logger.error(msg)
            raise ValueError(msg)

        # Merge bounding boxes of all valid digit contours
        x_min, y_min = img.shape[1], img.shape[0]
        x_max, y_max = 0, 0

        for cnt in valid_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            x_min = min(x_min, x)
            y_min = min(y_min, y)
            x_max = max(x_max, x + w)
            y_max = max(y_max, y + h)

        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        cropped = img[y_min:y_max, x_min:x_max]

        logger.info(f"Cropped digit bounding box: x={x_min}, y={y_min}, w={bbox[2]}, h={bbox[3]}.")
        return cropped, bbox

    @staticmethod
    def center_digit(img: np.ndarray, target_digit_size: int = 20) -> np.ndarray:
        """Pad cropped digit into a square aspect ratio and center inside a 28x28 canvas with 4px margin.

        Args:
            img (np.ndarray): Cropped 2D digit subarray.
            target_digit_size (int): Scale size for inner digit before border padding (default: 20px).

        Returns:
            np.ndarray: Centered 28x28 grayscale image matching MNIST layout.
        """
        h, w = img.shape

        # Create square bounding container
        max_dim = max(h, w)
        square = np.zeros((max_dim, max_dim), dtype=np.uint8)

        # Calculate offsets to center digit inside square
        pad_y = (max_dim - h) // 2
        pad_x = (max_dim - w) // 2
        square[pad_y : pad_y + h, pad_x : pad_x + w] = img

        # Resize inner digit to 20x20
        resized_digit = cv2.resize(
            square, (target_digit_size, target_digit_size), interpolation=cv2.INTER_AREA
        )

        # Add 4-pixel border padding to form 28x28 image
        pad_top = (IMAGE_ROWS - target_digit_size) // 2
        pad_bottom = IMAGE_ROWS - target_digit_size - pad_top
        pad_left = (IMAGE_COLS - target_digit_size) // 2
        pad_right = IMAGE_COLS - target_digit_size - pad_left

        centered = cv2.copyMakeBorder(
            resized_digit,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )

        return centered

    @staticmethod
    def resize_to_28x28(img: np.ndarray) -> np.ndarray:
        """Resize any image array directly to 28x28 resolution.

        Args:
            img (np.ndarray): 2D image array.

        Returns:
            np.ndarray: Resized 28x28 array.
        """
        if img.shape == (IMAGE_ROWS, IMAGE_COLS):
            return img.copy()
        return cv2.resize(img, (IMAGE_COLS, IMAGE_ROWS), interpolation=cv2.INTER_AREA)

    @staticmethod
    def normalize_pixels(img: np.ndarray) -> np.ndarray:
        """Scale 8-bit integer pixel values [0, 255] to float32 range [0.0, 1.0].

        Args:
            img (np.ndarray): 2D uint8 image array.

        Returns:
            np.ndarray: float32 normalized image array.
        """
        norm = img.astype(np.float32)
        if norm.max() > 1.0:
            norm /= 255.0
        return norm

    @staticmethod
    def reshape_for_model(img: np.ndarray) -> np.ndarray:
        """Format 28x28 2D normalized image array into 4D model tensor shape (1, 28, 28, 1).

        Args:
            img (np.ndarray): 28x28 2D float array.

        Returns:
            np.ndarray: 4D tensor with shape (1, 28, 28, 1).
        """
        if img.ndim == 2:
            return img.reshape((1, IMAGE_ROWS, IMAGE_COLS, 1))
        elif img.ndim == 3 and img.shape[-1] == 1:
            return img.reshape((1, IMAGE_ROWS, IMAGE_COLS, 1))
        elif img.ndim == 4:
            return img
        raise ValueError(f"Cannot format shape {img.shape} into 4D tensor (1, 28, 28, 1).")

    @classmethod
    def process_custom_image(
        cls,
        file_path: Union[str, Path],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Execute complete computer vision preprocessing pipeline on a custom image file.

        Pipeline Workflow:
            1. Load image file
            2. Convert to 8-bit grayscale
            3. Apply Gaussian noise reduction
            4. Binarize image via Otsu's thresholding
            5. Auto-invert background to dark (0) with white digit (255)
            6. Crop bounding box of digit contours
            7. Scale and center digit inside 28x28 canvas with margin
            8. Normalize pixel range to [0.0, 1.0] float32
            9. Reshape to 4D tensor (1, 28, 28, 1)

        Args:
            file_path (Union[str, Path]): Destination filepath to custom image.

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                (4D preprocessed model tensor, 2D centered visualization image array)
        """
        raw_img = cls.load_image(file_path)
        gray_img = cls.convert_to_grayscale(raw_img)
        blurred_img = cls.remove_noise(gray_img)
        binary_img = cls.apply_threshold(blurred_img)
        inverted_img = cls.invert_image_if_needed(binary_img)
        cropped_img, _ = cls.crop_digit(inverted_img)
        centered_img = cls.center_digit(cropped_img)
        normalized_img = cls.normalize_pixels(centered_img)
        tensor_img = cls.reshape_for_model(normalized_img)

        logger.info(f"Custom image '{Path(file_path).name}' processed into tensor shape {tensor_img.shape}.")
        return tensor_img, centered_img


if __name__ == "__main__":
    logger.info("CustomImageProcessor module loaded successfully.")
