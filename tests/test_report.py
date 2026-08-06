"""
Automated Pytest Suite for PDF Report Generator.

Author: AI/ML Engineering Team
License: MIT
"""

import cv2
import numpy as np
from pathlib import Path
import pytest
from src.report import PDFReportGenerator, REPORTS_DIR


def test_pdf_report_generator_success(tmp_path: Path) -> None:
    """Test generating PDF report with dummy image and prediction results."""
    gen = PDFReportGenerator(reports_dir=tmp_path)

    # Create dummy image
    img_path = tmp_path / "digit_test.png"
    img_arr = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img_arr, "5", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)
    cv2.imwrite(str(img_path), img_arr)

    dummy_result = {
        "digit": 5,
        "confidence": 99.85,
        "execution_time_ms": 142.3,
        "probabilities": [0, 0, 0, 0, 0, 99.85, 0, 0, 0, 0],
    }

    pdf_file = gen.generate_prediction_report(dummy_result, img_path)
    assert pdf_file.exists()
    assert pdf_file.suffix == ".pdf"
    assert pdf_file.stat().st_size > 0
