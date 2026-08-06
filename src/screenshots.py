"""
Project Screenshot Exporter Utility for Handwritten Digit Recognition System.

Programmatically generates synthetic high-resolution visual preview screenshots
for Home Page, Result View, Analytics Dashboard, History Log, and Drawing Canvas,
saving them under screenshots/ for documentation and README displays.

Author: AI/ML Engineering Team
License: MIT
"""

import time
from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np

from src.utils import BASE_DIR, ensure_directories_exist, logger

SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"


class ScreenshotExporter:
    """Generates synthetic UI preview screenshots for documentation and README displays."""

    def __init__(self, screenshots_dir: Union[str, Path] = SCREENSHOTS_DIR) -> None:
        """Initialize ScreenshotExporter.

        Args:
            screenshots_dir (Union[str, Path]): Destination directory for PNG screenshot assets.
        """
        self.screenshots_dir = Path(screenshots_dir)
        ensure_directories_exist([self.screenshots_dir])

    def generate_all_screenshots(self) -> List[Path]:
        """Generate PNG screenshots for all 5 major UI pages.

        Returns:
            List[Path]: List of filepaths to generated screenshot PNG files.
        """
        pages = ["homepage", "result", "dashboard", "history", "canvas"]
        created_paths = []

        for page_name in pages:
            file_path = self.screenshots_dir / f"{page_name}.png"
            img = self._render_synthetic_ui_preview(page_name)
            cv2.imwrite(str(file_path), img)
            created_paths.append(file_path)
            logger.info(f"Generated synthetic screenshot for '{page_name}' at '{file_path}'.")

        return created_paths

    def _render_synthetic_ui_preview(self, page_name: str) -> np.ndarray:
        """Render a synthetic 800x500 mock UI preview image for a given page name."""
        width, height = 800, 500
        # Dark Navy Blue header with Light Gray body canvas
        img = np.ones((height, width, 3), dtype=np.uint8) * 245

        # Draw Top Navigation Bar (Navy Blue)
        cv2.rectangle(img, (0, 0), (width, 60), (79, 70, 229), -1)
        cv2.putText(img, "Handwritten Digit Recognition System", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"Page Preview: {page_name.upper()}", (width - 250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 225, 255), 1, cv2.LINE_AA)

        # Draw Body Container Card
        cv2.rectangle(img, (30, 90), (width - 30, height - 40), (255, 255, 255), -1)
        cv2.rectangle(img, (30, 90), (width - 30, height - 40), (220, 220, 225), 2)

        if page_name == "homepage":
            cv2.putText(img, "Upload Photo or Draw Digit on Canvas", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (31, 41, 55), 2)
            cv2.rectangle(img, (60, 180), (450, 420), (240, 245, 255), -1)
            cv2.rectangle(img, (60, 180), (450, 420), (99, 102, 241), 2)
            cv2.putText(img, "Drag & Drop Image Here", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (99, 102, 241), 2)

        elif page_name == "result":
            cv2.putText(img, "CNN Prediction Result: Digit 7 (99.71% Confidence)", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (16, 185, 129), 2)
            cv2.circle(img, (160, 280), 70, (79, 70, 229), -1)
            cv2.putText(img, "7", (135, 315), cv2.FONT_HERSHEY_SIMPLEX, 3.5, (255, 255, 255), 8)
            cv2.putText(img, "Latency: 181 ms | Processing Pipeline Complete", (260, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (107, 114, 128), 1)

        elif page_name == "dashboard":
            cv2.putText(img, "Model Performance & Analytics Dashboard", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (79, 70, 229), 2)
            cv2.rectangle(img, (60, 180), (220, 260), (238, 242, 255), -1)
            cv2.putText(img, "Predictions: 42", (75, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (79, 70, 229), 2)

        elif page_name == "history":
            cv2.putText(img, "Prediction History Audit Logs", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (79, 70, 229), 2)
            cv2.rectangle(img, (60, 170), (740, 420), (249, 250, 251), -1)

        elif page_name == "canvas":
            cv2.putText(img, "Interactive 280x280 HTML5 Draw Digit Canvas", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (79, 70, 229), 2)
            cv2.rectangle(img, (260, 170), (540, 450), (255, 255, 255), -1)
            cv2.rectangle(img, (260, 170), (540, 450), (79, 70, 229), 3)
            cv2.putText(img, "3", (360, 350), cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 0, 0), 10)

        return img


if __name__ == "__main__":
    exporter = ScreenshotExporter()
    paths = exporter.generate_all_screenshots()
    print(f"Generated {len(paths)} Screenshots inside screenshots/ directory.")
