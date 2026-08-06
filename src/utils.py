"""
Utility functions, project configuration constants, directory auto-creation,
and logging helpers for the Handwritten Digit Recognition system.

Author: AI/ML Engineering Team
License: MIT
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

# -----------------------------------------------------------------------------
# Configuration Constants
# -----------------------------------------------------------------------------

# Image Dimensions & Properties
IMAGE_ROWS: int = 28
IMAGE_COLS: int = 28
IMAGE_CHANNELS: int = 1
INPUT_SHAPE: Tuple[int, int, int] = (IMAGE_ROWS, IMAGE_COLS, IMAGE_CHANNELS)
NUM_CLASSES: int = 10

# Base Workspace Directory
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Project Paths
DATASET_DIR: Path = BASE_DIR / "dataset"
MODELS_DIR: Path = BASE_DIR / "models"
UPLOADS_DIR: Path = BASE_DIR / "uploads"
RESULTS_DIR: Path = BASE_DIR / "results"
TESTS_DIR: Path = BASE_DIR / "tests"
LOGS_DIR: Path = BASE_DIR / "results" / "logs"

PROJECT_DIRECTORIES: List[Path] = [
    DATASET_DIR,
    MODELS_DIR,
    UPLOADS_DIR,
    RESULTS_DIR,
    TESTS_DIR,
    LOGS_DIR,
]


# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------


def ensure_directories_exist(
    directories: Optional[List[Union[str, Path]]] = None
) -> None:
    """Recursively ensure that essential project directories exist.

    Args:
        directories (Optional[List[Union[str, Path]]]): List of directory paths to
          verify/create. Defaults to PROJECT_DIRECTORIES if None.

    Raises:
        OSError: If directory creation fails due to filesystem permissions or errors.
    """
    targets = directories if directories is not None else PROJECT_DIRECTORIES
    for directory in targets:
        dir_path = Path(directory)
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.error(f"Failed to create directory '{dir_path}': {exc}")
            raise OSError(f"Error creating directory {dir_path}: {exc}") from exc


def setup_logger(
    name: str = "HandwrittenDigitRec",
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return a standardized logger with console and file output handlers.

    Args:
        name (str): Logger identifier string. Defaults to 'HandwrittenDigitRec'.
        log_file (Optional[Union[str, Path]]): Filepath for log file output. If None,
          defaults to results/logs/app.log.
        level (int): Logging severity level. Defaults to logging.INFO.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers if already configured
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File Handler
    if log_file is None:
        ensure_directories_exist([LOGS_DIR])
        log_file = LOGS_DIR / "app.log"

    try:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as err:
        logger.warning(f"Could not initialize file logging handler: {err}")

    return logger


# Initialize global project logger
logger = setup_logger()


def save_image(
    image: np.ndarray,
    file_path: Union[str, Path],
    cmap: Optional[str] = None,
) -> bool:
    """Save an image numpy array to disk safely using OpenCV or PIL.

    Args:
        image (np.ndarray): Image array to save.
        file_path (Union[str, Path]): Target output file destination path.
        cmap (Optional[str]): Color map hint if applicable.

    Returns:
        bool: True if saving succeeded, False otherwise.
    """
    target_path = Path(file_path)

    try:
        # Ensure parent output directory exists
        target_path.parent.mkdir(parents=True, exist_ok=True)

        # Scale float arrays in range [0, 1] to uint8 [0, 255] if necessary
        if image.dtype in [np.float32, np.float64]:
            if image.max() <= 1.0:
                img_to_save = (image * 255.0).astype(np.uint8)
            else:
                img_to_save = image.astype(np.uint8)
        else:
            img_to_save = image.copy()

        # Remove trailing single channel dimension if present
        if img_to_save.ndim == 3 and img_to_save.shape[-1] == 1:
            img_to_save = img_to_save.squeeze(axis=-1)

        # Save image using OpenCV or PIL
        success = cv2.imwrite(str(target_path), img_to_save)
        if not success:
            # Fallback to PIL
            pil_img = Image.fromarray(img_to_save)
            pil_img.save(str(target_path))

        logger.info(f"Image successfully saved to '{target_path}'.")
        return True

    except Exception as exc:
        logger.error(f"Failed to save image to '{target_path}': {exc}")
        return False


def load_image(
    file_path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = (IMAGE_ROWS, IMAGE_COLS),
    grayscale: bool = True,
) -> np.ndarray:
    """Load an image file from disk and convert it to a NumPy array.

    Args:
        file_path (Union[str, Path]): Path to the input image file.
        target_size (Optional[Tuple[int, int]]): Desired output dimensions (height, width).
          Defaults to (28, 28).
        grayscale (bool): If True, convert image to single-channel grayscale.
          Defaults to True.

    Returns:
        np.ndarray: Loaded image array.

    Raises:
        FileNotFoundError: If the specified image path does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    image_path = Path(file_path)

    if not image_path.exists():
        logger.error(f"Image file not found at '{image_path}'.")
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    try:
        flags = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(str(image_path), flags)

        if img is None:
            # Fallback to PIL
            with Image.open(image_path) as pil_img:
                if grayscale:
                    pil_img = pil_img.convert("L")
                img = np.array(pil_img)

        if target_size is not None:
            img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)

        logger.info(f"Loaded image '{image_path}' with shape {img.shape}.")
        return img

    except Exception as exc:
        logger.error(f"Error loading image '{image_path}': {exc}")
        raise ValueError(f"Unable to read or parse image '{image_path}': {exc}") from exc


if __name__ == "__main__":
    ensure_directories_exist()
    logger.info("Project utility module loaded and verified successfully.")
