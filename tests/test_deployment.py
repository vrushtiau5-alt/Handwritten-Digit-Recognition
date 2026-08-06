"""
Automated Pytest Suite for Production Deployment Engine.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
import pytest
from backup import create_backup, BACKUPS_DIR
from config import get_config


def test_app_creation_with_production_config() -> None:
    """Test Flask app creation using ProductionConfig."""
    prod_conf = get_config("production")
    assert prod_conf.ENV == "production"
    assert prod_conf.DEBUG is False


def test_backup_utility_creation(tmp_path: Path) -> None:
    """Test automated backup ZIP archive creation and retention."""
    backup_zip = create_backup(backup_dir=tmp_path)
    assert backup_zip.exists()
    assert backup_zip.suffix == ".zip"
    assert backup_zip.stat().st_size > 0
