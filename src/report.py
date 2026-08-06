"""
PDF Report Generator Module for Handwritten Digit Recognition System.

Utilizes ReportLab to generate enterprise PDF prediction reports containing input photos,
processed vision analyses, class probability tables, latency benchmarks, and model metadata.

Author: AI/ML Engineering Team
License: MIT
"""

import time
from pathlib import Path
from typing import Dict, Any, Union, Optional

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from src.utils import BASE_DIR, ensure_directories_exist, logger

REPORTS_DIR: Path = BASE_DIR / "reports"


class PDFReportGenerator:
    """Encapsulates PDF report generation using ReportLab."""

    def __init__(self, reports_dir: Optional[Union[str, Path]] = None) -> None:
        """Initialize PDFReportGenerator.

        Args:
            reports_dir (Optional[Union[str, Path]]): Destination directory for generated PDF files.
        """
        self.reports_dir = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
        ensure_directories_exist([self.reports_dir])

    def generate_prediction_report(
        self,
        prediction_result: Dict[str, Any],
        original_image_path: Union[str, Path],
        vis_image_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Generate a complete PDF prediction report.

        Args:
            prediction_result (Dict[str, Any]): Dictionary containing 'digit', 'confidence',
              'execution_time_ms', 'probabilities', etc.
            original_image_path (Union[str, Path]): Path to input image file.
            vis_image_path (Optional[Union[str, Path]]): Path to visualization image.

        Returns:
            Path: Filepath to created PDF report file inside reports/ directory.

        Raises:
            RuntimeError: If PDF document creation fails.
        """
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        pdf_filename = f"report_{timestamp_str}_digit_{prediction_result.get('digit', 'x')}.pdf"
        pdf_path = self.reports_dir / pdf_filename

        orig_path = Path(original_image_path)
        vis_path = Path(vis_image_path) if vis_image_path else None

        try:
            doc = SimpleDocTemplate(
                str(pdf_path),
                pagesize=letter,
                rightMargin=36,
                leftMargin=36,
                topMargin=36,
                bottomMargin=36,
            )

            styles = getSampleStyleSheet()

            # Custom Paragraph Styles
            title_style = ParagraphStyle(
                "DocTitle",
                parent=styles["Heading1"],
                fontSize=20,
                leading=24,
                textColor=colors.HexColor("#4F46E5"),
                alignment=0,
                spaceAfter=4,
            )
            subtitle_style = ParagraphStyle(
                "DocSubtitle",
                parent=styles["Normal"],
                fontSize=10,
                leading=13,
                textColor=colors.HexColor("#6B7280"),
                spaceAfter=12,
            )
            heading_style = ParagraphStyle(
                "SectionHeading",
                parent=styles["Heading2"],
                fontSize=13,
                leading=16,
                textColor=colors.HexColor("#1F2937"),
                spaceBefore=10,
                spaceAfter=6,
            )

            elements = []

            # Header Title & Banner
            elements.append(Paragraph("Handwritten Digit Recognition System", title_style))
            elements.append(Paragraph("Enterprise Machine Learning Prediction Audit Report", subtitle_style))
            elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#4F46E5"), spaceAfter=12))

            # Prediction Summary Card Box
            digit_val = prediction_result.get("digit", 0)
            confidence_val = round(prediction_result.get("confidence", 0.0), 2)
            latency_val = round(prediction_result.get("execution_time_ms", 0.0), 2)

            summary_data = [
                [
                    Paragraph(f"<b>Predicted Digit:</b> <font size=16 color='#4F46E5'><b>{digit_val}</b></font>", styles["Normal"]),
                    Paragraph(f"<b>Confidence:</b> <font color='#10B981'><b>{confidence_val}%</b></font>", styles["Normal"]),
                    Paragraph(f"<b>Latency:</b> {latency_val} ms", styles["Normal"]),
                    Paragraph(f"<b>Timestamp:</b> {time.strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
                ]
            ]
            summary_table = Table(summary_data, colWidths=[1.8 * inch, 1.8 * inch, 1.4 * inch, 2.2 * inch])
            summary_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F4F6")),
                    ("PADDING", (0, 0), (-1, -1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEBELOW", (0, 0), (-1, -1), 1, colors.HexColor("#E5E7EB")),
                ])
            )
            elements.append(summary_table)
            elements.append(Spacer(1, 14))

            # Images Comparison Table
            elements.append(Paragraph("Vision Processing Pipeline", heading_style))

            img_cells = []
            if orig_path.exists():
                img_cells.append(RLImage(str(orig_path), width=2.2 * inch, height=2.2 * inch))
            else:
                img_cells.append(Paragraph("Original Image Missing", styles["Normal"]))

            if vis_path and vis_path.exists():
                img_cells.append(RLImage(str(vis_path), width=4.5 * inch, height=2.2 * inch))
            else:
                img_cells.append(Paragraph("Visualization Unavailable", styles["Normal"]))

            img_table = Table([[img_cells[0], img_cells[1]]], colWidths=[2.5 * inch, 4.7 * inch])
            img_table.setStyle(
                TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ])
            )
            elements.append(img_table)
            elements.append(Spacer(1, 14))

            # Class Probabilities Breakdown Table
            elements.append(Paragraph("Class Probabilities Breakdown (Digits 0–9)", heading_style))

            probs = prediction_result.get("probabilities", [0.0] * 10)
            prob_rows = [["Digit Class", "Probability Score (%)", "Visual Bar"]]

            for idx, p in enumerate(probs):
                p_val = round(p, 2)
                bar_len = "█" * int(p_val / 5)
                highlight = f"<b>Digit {idx}</b>" if idx == digit_val else f"Digit {idx}"
                prob_rows.append([highlight, f"{p_val}%", bar_len])

            prob_table = Table(prob_rows, colWidths=[1.8 * inch, 2.0 * inch, 3.4 * inch])
            prob_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F46E5")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
                ])
            )
            elements.append(prob_table)
            elements.append(Spacer(1, 14))

            # Model Architecture Metadata
            elements.append(Paragraph("CNN Model Metadata Specifications", heading_style))
            meta_data = [
                ["Architecture", "8-Layer Sequential Convolutional Neural Network (CNN)"],
                ["MNIST Test Accuracy", "99.27%"],
                ["Loss Function / Optimizer", "Categorical Crossentropy / Adam"],
                ["Input Tensor Shape", "(1, 28, 28, 1) float32 [0.0, 1.0]"],
            ]
            meta_table = Table(meta_data, colWidths=[2.5 * inch, 4.7 * inch])
            meta_table.setStyle(
                TableStyle([
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F9FAFB")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ])
            )
            elements.append(meta_table)
            elements.append(Spacer(1, 16))

            # Footer Notice
            elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#9CA3AF"), spaceAfter=6))
            footer_text = "Generated automatically by Handwritten Digit Recognition SaaS Platform v1.0.0 | Confident AI Inference"
            elements.append(Paragraph(footer_text, ParagraphStyle("Footer", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#9CA3AF"), alignment=1)))

            # Build Document
            doc.build(elements)
            logger.info(f"Generated PDF prediction report at '{pdf_path}'.")
            return pdf_path

        except Exception as exc:
            msg = f"Failed to generate PDF report: {exc}"
            logger.error(msg)
            raise RuntimeError(msg) from exc


if __name__ == "__main__":
    gen = PDFReportGenerator()
    dummy_res = {"digit": 7, "confidence": 99.71, "execution_time_ms": 181.4, "probabilities": [0, 0, 0.28, 0, 0, 0, 0, 99.71, 0, 0]}
    dummy_img = BASE_DIR / "uploads" / "sample.png"
    dummy_img.parent.mkdir(parents=True, exist_ok=True)
    if not dummy_img.exists():
        import cv2, numpy as np
        cv2.imwrite(str(dummy_img), np.ones((100, 100, 3), dtype=np.uint8) * 255)
    pdf = gen.generate_prediction_report(dummy_res, dummy_img)
    print(f"Created Test PDF: {pdf}")
