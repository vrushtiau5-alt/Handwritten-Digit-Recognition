"""
Single Image and Batch Prediction Module for Handwritten Digit Recognition.

Loads trained CNN model, runs inference on custom image files or upload directories,
logs prediction performance, and generates visualization figures with probability bar charts.

Author: AI/ML Engineering Team
License: MIT
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.image_processor import CustomImageProcessor
from src.utils import (
    MODELS_DIR,
    RESULTS_DIR,
    UPLOADS_DIR,
    LOGS_DIR,
    ensure_directories_exist,
    logger,
)


class DigitPredictor:
    """Encapsulates CNN model loading, digit inference, visualization plotting,
    batch directory predictions, and prediction logging.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        prediction_log_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize DigitPredictor with target model path.

        Args:
            model_path (Optional[Union[str, Path]]): Filepath to digit_model.keras.
              Defaults to models/digit_model.keras.
            prediction_log_path (Optional[Union[str, Path]]): Filepath for prediction log file.
              Defaults to results/logs/prediction.log.
        """
        self.model_path = Path(model_path) if model_path is not None else MODELS_DIR / "digit_model.keras"
        self.prediction_log_path = (
            Path(prediction_log_path) if prediction_log_path is not None else LOGS_DIR / "prediction.log"
        )

        ensure_directories_exist([RESULTS_DIR, LOGS_DIR, RESULTS_DIR / "predictions"])
        self.model: Optional[keras.Model] = None
        self._init_prediction_logger()

    def _init_prediction_logger(self) -> None:
        """Initialize dedicated prediction file logger."""
        self.pred_logger = logging.getLogger("PredictionLogger")
        self.pred_logger.setLevel(logging.INFO)

        if not self.pred_logger.hasHandlers():
            formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            try:
                fh = logging.FileHandler(self.prediction_log_path, encoding="utf-8")
                fh.setFormatter(formatter)
                self.pred_logger.addHandler(fh)
            except Exception as err:
                logger.warning(f"Could not initialize prediction logger handler: {err}")

    def load_model(self) -> keras.Model:
        """Load serialized Keras CNN model.

        Returns:
            keras.Model: Loaded Keras model instance.

        Raises:
            FileNotFoundError: If model file does not exist.
            RuntimeError: If model loading fails.
        """
        if not self.model_path.exists():
            msg = f"Model File Missing: Cannot locate model at '{self.model_path}'. Train model first."
            logger.error(msg)
            raise FileNotFoundError(msg)

        try:
            logger.info(f"Loading trained CNN model from '{self.model_path}'...")
            self.model = keras.models.load_model(str(self.model_path))
            logger.info("CNN model successfully loaded.")
            return self.model
        except Exception as exc:
            logger.error(f"Failed to load CNN model from '{self.model_path}': {exc}")
            raise RuntimeError(f"Model Loading Error: {exc}") from exc

    def predict_image(
        self,
        image_path: Union[str, Path],
        visualize: bool = True,
    ) -> Dict[str, Any]:
        """Predict handwritten digit for a single image file.

        Args:
            image_path (Union[str, Path]): Destination filepath to image file.
            visualize (bool): If True, generates visualization plot in results/predictions/.

        Returns:
            Dict[str, Any]: JSON-compatible dictionary:
                {
                    "digit": int,
                    "confidence": float,
                    "probabilities": List[float],
                    "execution_time_ms": float,
                    "image_path": str,
                    "visualization_path": str
                }
        """
        start_time = time.perf_counter()
        target_path = Path(image_path)

        if self.model is None:
            self.load_model()

        # Step 1: Preprocess custom input image
        tensor_img, centered_2d = CustomImageProcessor.process_custom_image(target_path)

        # Step 2: Perform model inference
        predictions = self.model.predict(tensor_img, verbose=0)[0]
        predicted_digit = int(np.argmax(predictions))
        confidence_pct = float(predictions[predicted_digit] * 100.0)
        probabilities_list = [float(p * 100.0) for p in predictions]

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Step 3: Save visualization if requested
        vis_path_str = ""
        if visualize:
            vis_path = self.visualize_prediction(
                image_path=target_path,
                centered_img=centered_2d,
                predicted_digit=predicted_digit,
                confidence=confidence_pct,
                probabilities=probabilities_list,
            )
            vis_path_str = str(vis_path)

        result = {
            "digit": predicted_digit,
            "confidence": round(confidence_pct, 2),
            "probabilities": [round(p, 2) for p in probabilities_list],
            "execution_time_ms": round(elapsed_ms, 2),
            "image_path": str(target_path),
            "visualization_path": vis_path_str,
        }

        # Step 4: Log prediction details
        log_msg = (
            f"File: {target_path.name} | Predicted: {predicted_digit} | "
            f"Confidence: {confidence_pct:.2f}% | Latency: {elapsed_ms:.2f}ms"
        )
        self.pred_logger.info(log_msg)
        logger.info(log_msg)

        return result

    def predict_folder(
        self,
        folder_path: Union[str, Path] = UPLOADS_DIR,
    ) -> List[Dict[str, Any]]:
        """Batch predict all supported image files inside a directory.

        Args:
            folder_path (Union[str, Path]): Target folder path. Defaults to uploads/.

        Returns:
            List[Dict[str, Any]]: List of prediction dictionary outputs.
        """
        dir_path = Path(folder_path)

        if not dir_path.exists():
            msg = f"Directory Not Found: Folder '{dir_path}' does not exist."
            logger.error(msg)
            raise FileNotFoundError(msg)

        valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
        image_files = [f for f in dir_path.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions]

        if not image_files:
            print(f"\nNo supported image files found in '{dir_path}'.")
            return []

        print("\n" + "=" * 70)
        print(f"       BATCH PREDICTION RESULTS ({len(image_files)} Files in {dir_path.name}/)       ")
        print("=" * 70)
        print(f"{'Filename':<25} | {'Predicted':<10} | {'Confidence':<12} | {'Latency (ms)':<12}")
        print("-" * 70)

        results = []
        for img_path in sorted(image_files):
            try:
                res = self.predict_image(img_path, visualize=True)
                results.append(res)
                print(
                    f"{img_path.name:<25} | {res['digit']:<10} | "
                    f"{res['confidence']:>6.2f}%      | {res['execution_time_ms']:>8.2f} ms"
                )
            except Exception as exc:
                logger.error(f"Batch prediction error for '{img_path.name}': {exc}")
                print(f"{img_path.name:<25} | ERROR: {exc}")

        print("=" * 70 + "\n")
        return results

    def visualize_prediction(
        self,
        image_path: Path,
        centered_img: np.ndarray,
        predicted_digit: int,
        confidence: float,
        probabilities: List[float],
        save_dir: Optional[Path] = None,
    ) -> Path:
        """Create and save a 3-panel visualization figure containing original image,
        processed 28x28 image, prediction result text, and 10-digit probability bar chart.

        Args:
            image_path (Path): Path to original input image.
            centered_img (np.ndarray): Processed 28x28 grayscale array.
            predicted_digit (int): Model predicted class integer (0-9).
            confidence (float): Percentage confidence of top prediction.
            probabilities (List[float]): Percentage probabilities array for digits 0-9.
            save_dir (Optional[Path]): Destination output directory. Defaults to results/predictions/.

        Returns:
            Path: Filepath to saved visualization image.
        """
        output_dir = save_dir if save_dir is not None else RESULTS_DIR / "predictions"
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / f"pred_{image_path.stem}.png"

        # Load original image for visualization
        orig_img = CustomImageProcessor.load_image(image_path)

        fig = plt.figure(figsize=(12, 5))
        fig.suptitle(
            f"Handwritten Digit Prediction Analysis - {image_path.name}",
            fontsize=14,
            fontweight="bold",
        )

        # Subplot 1: Original Image
        ax1 = fig.add_subplot(1, 3, 1)
        if orig_img.ndim == 3:
            ax1.imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
        else:
            ax1.imshow(orig_img, cmap="gray")
        ax1.set_title("Original Input Image", fontsize=11)
        ax1.axis("off")

        # Subplot 2: Processed 28x28 Image
        ax2 = fig.add_subplot(1, 3, 2)
        ax2.imshow(centered_img, cmap="gray")
        ax2.set_title(
            f"Processed (28x28)\nPredicted: Digit {predicted_digit} ({confidence:.1f}%)",
            fontsize=11,
            color="darkblue",
            fontweight="bold",
        )
        ax2.axis("off")

        # Subplot 3: Probability Bar Chart
        ax3 = fig.add_subplot(1, 3, 3)
        digits = [str(i) for i in range(10)]
        colors = ["navy" if i == predicted_digit else "skyblue" for i in range(10)]
        bars = ax3.bar(digits, probabilities, color=colors, edgecolor="black", width=0.6)

        ax3.set_title("Class Probabilities (%)", fontsize=11)
        ax3.set_xlabel("Digit Class", fontsize=10)
        ax3.set_ylabel("Probability (%)", fontsize=10)
        ax3.set_ylim([0, 105])
        ax3.grid(axis="y", linestyle="--", alpha=0.6)

        # Highlight top probability value text
        for bar in bars:
            height = bar.get_height()
            if height > 5.0:
                ax3.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 1.5,
                    f"{height:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold" if height > 50 else "normal",
                )

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Prediction visualization saved to '{save_path}'.")
        return save_path


def main() -> None:
    """CLI entry point for running single image or folder predictions."""
    parser = argparse.ArgumentParser(description="Handwritten Digit Recognition - Prediction Module")
    parser.add_argument("--image", type=str, help="Path to single input image file")
    parser.add_argument("--folder", type=str, help="Path to folder containing images for batch prediction")
    args = parser.parse_args()

    predictor = DigitPredictor()

    if args.image:
        result = predictor.predict_image(args.image, visualize=True)
        print("\nPrediction JSON Output:")
        print(json.dumps(result, indent=2))
    elif args.folder:
        predictor.predict_folder(args.folder)
    else:
        # Default fallback: batch predict uploads folder if present or print usage instructions
        if UPLOADS_DIR.exists():
            predictor.predict_folder(UPLOADS_DIR)
        else:
            print("Usage: python -m src.predict --image uploads/sample.png")
            print("   or: python -m src.predict --folder uploads/")


if __name__ == "__main__":
    main()
