"""
Automated Pytest Suite for Data Augmentation Engine.

Author: AI/ML Engineering Team
License: MIT
"""

import cv2
import numpy as np
from pathlib import Path
import pytest
from src.augmentation import ImageAugmentor


def test_augmentation_grid_creation(tmp_path: Path) -> None:
    """Test generating 3x3 data augmentation visualization grid."""
    img_path = tmp_path / "digit.png"
    dummy = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(dummy, "4", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)
    cv2.imwrite(str(img_path), dummy)

    grid_path = ImageAugmentor.generate_augmentation_grid(img_path, output_dir=tmp_path)
    assert grid_path.exists()
    assert grid_path.suffix == ".png"
    assert grid_path.stat().st_size > 0
