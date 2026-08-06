"""
Automated Prediction Test Suite for Handwritten Digit Recognition.

Generates 10 distinct handwritten digit test samples (digits 0-9) using OpenCV drawing canvas,
executes the full preprocessing and inference pipeline, outputs tabular comparison results,
and computes overall prediction accuracy.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.predict import DigitPredictor
from src.utils import UPLOADS_DIR, RESULTS_DIR, logger, ensure_directories_exist


class PredictionTestSuite:
    """Automated test harness for verifying prediction engine accuracy across digits 0 through 9."""

    def __init__(
        self,
        samples_dir: Optional[Path] = None,
    ) -> None:
        """Initialize PredictionTestSuite.

        Args:
            samples_dir (Optional[Path]): Directory path to store test sample images.
              Defaults to uploads/test_samples/.
        """
        self.samples_dir = (
            samples_dir if samples_dir is not None else UPLOADS_DIR / "test_samples"
        )
        ensure_directories_exist([self.samples_dir, RESULTS_DIR])
        self.predictor = DigitPredictor()

    def generate_synthetic_digit_samples(self) -> List[Tuple[Path, int]]:
        """Synthesize 10 crisp handwritten-style digit images (0 to 9) using OpenCV rendering.

        Returns:
            List[Tuple[Path, int]]: List of tuples containing (filepath, expected_ground_truth_label).
        """
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        samples = []

        logger.info(f"Generating 10 test digit sample images inside '{self.samples_dir}'...")

        for digit in range(10):
            file_path = self.samples_dir / f"test_digit_{digit}.png"

            # Create 140x140 white background image (real-world camera photo simulation)
            img = np.ones((140, 140, 3), dtype=np.uint8) * 245

            # Render digit text simulating natural stroke width
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.5
            thickness = 8
            color = (15, 15, 15)  # Dark stroke

            # Get text bounding box size for precise centering
            (text_w, text_h), baseline = cv2.getTextSize(str(digit), font, font_scale, thickness)
            x = (140 - text_w) // 2
            y = (140 + text_h) // 2 - 5

            cv2.putText(img, str(digit), (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

            # Apply slight Gaussian blur to simulate realistic lens focus
            blurred = cv2.GaussianBlur(img, (3, 3), 0)
            cv2.imwrite(str(file_path), blurred)

            samples.append((file_path, digit))

        logger.info(f"Successfully generated 10 test images in '{self.samples_dir}'.")
        return samples

    def run_tests(self) -> Dict[str, Any]:
        """Execute automated prediction tests across all 10 sample images.

        Returns:
            Dict[str, Any]: Summary dictionary containing total_samples, correct_count,
              accuracy_pct, and individual detailed test logs.
        """
        sample_files = self.generate_synthetic_digit_samples()

        print("\n" + "=" * 75)
        print("          AUTOMATED PREDICTION SYSTEM TEST SUITE RESULTS          ")
        print("=" * 75)
        print(f"{'Sample Image':<22} | {'Expected':<8} | {'Predicted':<9} | {'Confidence':<12} | {'Match'}")
        print("-" * 75)

        correct_count = 0
        total_samples = len(sample_files)
        test_details = []

        for file_path, expected_label in sample_files:
            try:
                res = self.predictor.predict_image(file_path, visualize=True)
                pred_label = res["digit"]
                confidence = res["confidence"]

                is_match = (pred_label == expected_label)
                if is_match:
                    correct_count += 1
                match_str = "PASS [OK]" if is_match else "FAIL [X]"

                print(
                    f"{file_path.name:<22} | {expected_label:<8} | {pred_label:<9} | "
                    f"{confidence:>6.2f}%      | {match_str}"
                )

                test_details.append(
                    {
                        "file": file_path.name,
                        "expected": expected_label,
                        "predicted": pred_label,
                        "confidence": confidence,
                        "passed": is_match,
                    }
                )

            except Exception as exc:
                logger.error(f"Test error on sample '{file_path.name}': {exc}")
                print(f"{file_path.name:<22} | {expected_label:<8} | ERROR: {exc}")

        overall_accuracy = (correct_count / total_samples) * 100.0

        print("=" * 75)
        print(f"  Total Test Samples   : {total_samples}")
        print(f"  Correct Predictions  : {correct_count}")
        print(f"  Overall Test Accuracy: {overall_accuracy:.2f}%")
        print("=" * 75 + "\n")

        logger.info(f"Automated Test Harness Completed | Accuracy: {overall_accuracy:.2f}% ({correct_count}/{total_samples})")

        return {
            "total_samples": total_samples,
            "correct_count": correct_count,
            "accuracy_pct": overall_accuracy,
            "details": test_details,
        }


def main() -> None:
    """Execution entry point for automated prediction tests."""
    suite = PredictionTestSuite()
    suite.run_tests()


if __name__ == "__main__":
    main()
