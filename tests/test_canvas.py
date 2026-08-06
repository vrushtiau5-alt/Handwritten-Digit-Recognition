"""
Automated Pytest Unit Test Harness for Canvas Processing Module.

Author: AI/ML Engineering Team
License: MIT
"""

import base64
from pathlib import Path
import pytest
from src.canvas import CanvasProcessor


def test_canvas_decode_base64_success(tmp_path: Path) -> None:
    """Test successful decoding of Base64 image data URL."""
    # 1x1 white PNG pixel Base64 string
    sample_base64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="

    saved_path = CanvasProcessor.decode_base64_image(sample_base64, output_dir=tmp_path)
    assert saved_path.exists()
    assert saved_path.suffix == ".png"
    assert saved_path.stat().st_size > 0


def test_canvas_decode_empty_string() -> None:
    """Test that decoding empty string raises ValueError."""
    with pytest.raises(ValueError):
        CanvasProcessor.decode_base64_image("")


def test_canvas_decode_invalid_type() -> None:
    """Test that decoding non-string raises ValueError."""
    with pytest.raises(ValueError):
        CanvasProcessor.decode_base64_image(12345)  # type: ignore
