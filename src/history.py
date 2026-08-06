"""
Prediction History Management and Data Export Module for Handwritten Digit Recognition.

Manages persistent JSON prediction records in history/predictions_history.json,
providing filtering, sorting, record deletion, and CSV/JSON export capabilities.

Author: AI/ML Engineering Team
License: MIT
"""

import csv
import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.utils import BASE_DIR, ensure_directories_exist, logger

HISTORY_DIR: Path = BASE_DIR / "history"
HISTORY_FILE: Path = HISTORY_DIR / "predictions_history.json"


def parse_user_agent(user_agent_str: str) -> Tuple[str, str]:
    """Parse User-Agent string to extract Browser and Operating System names.

    Args:
        user_agent_str (str): Raw HTTP User-Agent header string.

    Returns:
        Tuple[str, str]: (Browser Name, Operating System Name).
    """
    ua = user_agent_str.lower()

    # Detect OS
    if "windows" in ua:
        os_name = "Windows"
    elif "macintosh" in ua or "mac os" in ua:
        os_name = "macOS"
    elif "android" in ua:
        os_name = "Android"
    elif "iphone" in ua or "ipad" in ua:
        os_name = "iOS"
    elif "linux" in ua:
        os_name = "Linux"
    else:
        os_name = "Unknown OS"

    # Detect Browser
    if "edg" in ua:
        browser_name = "Edge"
    elif "chrome" in ua and "chromium" not in ua:
        browser_name = "Chrome"
    elif "firefox" in ua:
        browser_name = "Firefox"
    elif "safari" in ua and "chrome" not in ua:
        browser_name = "Safari"
    else:
        browser_name = "Browser"

    return browser_name, os_name


class PredictionHistoryManager:
    """Encapsulates persistent prediction record storage, searching, sorting, and data exporting."""

    def __init__(self, history_filepath: Optional[Union[str, Path]] = None) -> None:
        """Initialize PredictionHistoryManager.

        Args:
            history_filepath (Optional[Union[str, Path]]): Filepath to JSON history file.
              Defaults to history/predictions_history.json.
        """
        self.history_filepath = (
            Path(history_filepath) if history_filepath is not None else HISTORY_FILE
        )
        ensure_directories_exist([self.history_filepath.parent])
        self._ensure_history_file_exists()

    def _ensure_history_file_exists(self) -> None:
        """Create initial empty JSON history array file if not present."""
        if not self.history_filepath.exists():
            try:
                with open(self.history_filepath, "w", encoding="utf-8") as f:
                    json.dump([], f, indent=2)
                logger.info(f"Initialized new prediction history file at '{self.history_filepath}'.")
            except Exception as exc:
                logger.error(f"Failed to initialize history file at '{self.history_filepath}': {exc}")

    def load_records(self) -> List[Dict[str, Any]]:
        """Load all prediction records from disk.

        Returns:
            List[Dict[str, Any]]: Array of prediction record dictionaries.
        """
        self._ensure_history_file_exists()
        try:
            with open(self.history_filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception as exc:
            logger.error(f"Error reading history file '{self.history_filepath}': {exc}")
            return []

    def _save_records(self, records: List[Dict[str, Any]]) -> bool:
        """Save prediction records array to disk.

        Args:
            records (List[Dict[str, Any]]): Array of record dictionaries.

        Returns:
            bool: True if saving succeeded.
        """
        try:
            with open(self.history_filepath, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            return True
        except Exception as exc:
            logger.error(f"Failed to save prediction history records: {exc}")
            return False

    def add_record(
        self,
        filename: str,
        prediction: int,
        confidence: float,
        latency_ms: float,
        source: str = "upload",
        ip: str = "127.0.0.1",
        user_agent: str = "",
        probabilities: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Add a new prediction record to persistent history.

        Args:
            filename (str): Name of processed image file.
            prediction (int): Predicted digit class (0-9).
            confidence (float): Percentage confidence score (0-100%).
            latency_ms (float): Processing latency in milliseconds.
            source (str): Source type ('upload' or 'canvas').
            ip (str): Client IP address.
            user_agent (str): Client browser User-Agent header.
            probabilities (Optional[List[float]]): Array of 10-digit class probabilities.

        Returns:
            Dict[str, Any]: Saved record dictionary.
        """
        browser_name, os_name = parse_user_agent(user_agent)

        record = {
            "id": uuid.uuid4().hex[:12],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "filename": filename,
            "prediction": int(prediction),
            "confidence": round(float(confidence), 2),
            "latency_ms": round(float(latency_ms), 2),
            "source": source,
            "ip": ip,
            "browser": browser_name,
            "os": os_name,
            "probabilities": probabilities or [],
        }

        records = self.load_records()
        records.insert(0, record)  # Newest records first
        self._save_records(records)

        logger.info(f"Added history record {record['id']} | Digit: {prediction} | Source: {source}")
        return record

    def get_history(
        self,
        search_query: Optional[str] = None,
        sort_by: str = "timestamp",
        order: str = "desc",
    ) -> List[Dict[str, Any]]:
        """Fetch, filter, and sort prediction records.

        Args:
            search_query (Optional[str]): Search keyword for filename or digit.
            sort_by (str): Field name to sort by ('timestamp', 'prediction', 'confidence', 'latency_ms').
            order (str): Sort direction ('asc' or 'desc').

        Returns:
            List[Dict[str, Any]]: Filtered and sorted array of prediction records.
        """
        records = self.load_records()

        # Apply Search Filter
        if search_query:
            query = search_query.strip().lower()
            records = [
                r for r in records
                if query in r["filename"].lower()
                or query in str(r["prediction"])
                or query in r["source"].lower()
            ]

        # Apply Sorting
        reverse_flag = (order.lower() == "desc")
        if sort_by in ["prediction", "confidence", "latency_ms", "timestamp"]:
            records.sort(key=lambda r: r.get(sort_by, 0), reverse=reverse_flag)

        return records

    def delete_record(self, record_id: str) -> bool:
        """Delete a single prediction record by ID.

        Args:
            record_id (str): Record identifier.

        Returns:
            bool: True if record was found and deleted, False otherwise.
        """
        records = self.load_records()
        initial_len = len(records)
        updated_records = [r for r in records if r["id"] != record_id]

        if len(updated_records) < initial_len:
            self._save_records(updated_records)
            logger.info(f"Deleted history record '{record_id}'.")
            return True
        return False

    def export_csv(self) -> str:
        """Export all history records as a CSV formatted string.

        Returns:
            str: CSV formatted string.
        """
        records = self.load_records()
        output = io.StringIO()
        fieldnames = ["id", "timestamp", "filename", "prediction", "confidence", "latency_ms", "source", "ip", "browser", "os"]

        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

        return output.getvalue()

    def export_json(self) -> str:
        """Export all history records as a formatted JSON string.

        Returns:
            str: Formatted JSON string.
        """
        records = self.load_records()
        return json.dumps(records, indent=2)


if __name__ == "__main__":
    manager = PredictionHistoryManager()
    logger.info(f"Loaded {len(manager.load_records())} prediction history records.")
