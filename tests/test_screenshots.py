"""
Automated Pytest Suite for Screenshot Exporter Utility.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
import pytest
from src.screenshots import ScreenshotExporter


def test_screenshot_exporter(tmp_path: Path) -> None:
    """Test generating all 5 synthetic UI screenshots."""
    exporter = ScreenshotExporter(screenshots_dir=tmp_path)
    paths = exporter.generate_all_screenshots()
    assert len(paths) == 5
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0
