"""
Automated Backup Utility for Handwritten Digit Recognition System.

Compresses prediction history, application logs, upload folders, and system configuration
into timestamped ZIP archives stored in backups/ directory. Retains the latest 10 backups.

Author: AI/ML Engineering Team
License: MIT
"""

import time
import zipfile
from pathlib import Path
from typing import List, Union

from src.utils import BASE_DIR, UPLOADS_DIR, LOGS_DIR, ensure_directories_exist, logger

BACKUPS_DIR: Path = BASE_DIR / "backups"
HISTORY_DIR: Path = BASE_DIR / "history"
CONFIG_FILE: Path = BASE_DIR / "config.py"


def create_backup(backup_dir: Union[str, Path] = BACKUPS_DIR) -> Path:
    """Create a compressed ZIP archive containing critical system files and state.

    Args:
        backup_dir (Union[str, Path]): Destination directory for ZIP backup files.

    Returns:
        Path: Absolute filepath to created backup ZIP archive.

    Raises:
        RuntimeError: If backup archive creation fails.
    """
    out_dir = Path(backup_dir)
    ensure_directories_exist([out_dir])

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_filename = f"backup_{timestamp}.zip"
    backup_path = out_dir / backup_filename

    logger.info(f"Initiating system backup to '{backup_path}'...")

    try:
        with zipfile.ZipFile(backup_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            # 1. Backup Config File
            if CONFIG_FILE.exists():
                zipf.write(CONFIG_FILE, arcname="config.py")

            # 2. Backup Prediction History Directory
            if HISTORY_DIR.exists():
                for p in HISTORY_DIR.rglob("*"):
                    if p.is_file():
                        zipf.write(p, arcname=p.relative_to(BASE_DIR))

            # 3. Backup Application Logs Directory
            if LOGS_DIR.exists():
                for p in LOGS_DIR.rglob("*"):
                    if p.is_file():
                        zipf.write(p, arcname=p.relative_to(BASE_DIR))

            # 4. Backup Uploads Directory
            if UPLOADS_DIR.exists():
                for p in UPLOADS_DIR.rglob("*"):
                    if p.is_file():
                        zipf.write(p, arcname=p.relative_to(BASE_DIR))

        logger.info(f"Successfully created backup archive '{backup_path}' ({backup_path.stat().st_size} bytes).")
        clean_old_backups(out_dir, keep_latest=10)
        return backup_path

    except Exception as exc:
        msg = f"Failed to create system backup archive: {exc}"
        logger.error(msg)
        raise RuntimeError(msg) from exc


def clean_old_backups(backup_dir: Path, keep_latest: int = 10) -> None:
    """Retain only the most recent N backup files and delete older archives.

    Args:
        backup_dir (Path): Backup directory path.
        keep_latest (int): Number of recent backup archives to preserve.
    """
    try:
        backups: List[Path] = sorted(backup_dir.glob("backup_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if len(backups) > keep_latest:
            for old_file in backups[keep_latest:]:
                old_file.unlink()
                logger.info(f"Pruned old backup file '{old_file.name}'.")
    except Exception as exc:
        logger.warning(f"Error pruning old backup archives: {exc}")


if __name__ == "__main__":
    created_file = create_backup()
    print(f"Created Backup Archive: {created_file}")
