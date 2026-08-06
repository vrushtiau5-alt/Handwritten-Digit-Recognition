"""
Automated Pytest Suite for Version Tracking and Release Information.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
import pytest
from src.utils import BASE_DIR


def test_version_file_exists_and_valid() -> None:
    """Test that VERSION file exists and contains v1.0.0."""
    version_file = BASE_DIR / "VERSION"
    assert version_file.exists()
    content = version_file.read_text().strip()
    assert content == "v1.0.0"


def test_changelog_file_exists_and_valid() -> None:
    """Test that CHANGELOG.md file exists and contains Day 1-7 logs."""
    changelog_file = BASE_DIR / "CHANGELOG.md"
    assert changelog_file.exists()
    content = changelog_file.read_text()
    assert "Day 7 Final Release" in content
    assert "v1.0.0" in content
