"""
Model Evaluation and Performance Metrics Module for Handwritten Digit Recognition.

Loads the serialized CNN model, evaluates performance on unseen test data,
prints classification reports, and generates a confusion matrix visualization.

Author: AI/ML Engineering Team
License: MIT
"""

from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import MNISTDataReader
from src.preprocess import MNISTPreprocessor
from src.utils import (
    MODELS_DIR,
    RESULTS_DIR,
    NUM_CLASSES,
    ensure_directories_exist,
    logger,
)


class ModelEvaluator:
    """Encapsulates loading trained models, running test set evaluations, and plotting confusion matrices."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
    ) -> None:
        """Initialize ModelEvaluator with target model file path.

        Args:
            model_path (Optional[Path]): Filepath to saved .keras model.
              Defaults to models/digit_model.keras.
        """
        self.model_path = model_path if model_path is not None else MODELS_DIR / "digit_model.keras"
        self.model: Optional[keras.Model] = None

    def load_saved_model(self) -> keras.Model:
        """Load serialized Keras model from disk.

        Returns:
            keras.Model: Loaded Keras model instance.

        Raises:
            FileNotFoundError: If model file does not exist.
            RuntimeError: If model loading fails.
        """
        if not self.model_path.exists():
            msg = f"Saved model not found at '{self.model_path}'. Run training first."
            logger.error(msg)
            raise FileNotFoundError(msg)

        try:
            logger.info(f"Loading trained CNN model from '{self.model_path}'...")
            self.model = keras.models.load_model(str(self.model_path))
            logger.info("Saved CNN model loaded successfully.")
            return self.model
        except Exception as exc:
            logger.error(f"Failed to load model from '{self.model_path}': {exc}")
            raise RuntimeError(f"Model Loading Failure: {exc}") from exc

    def prepare_test_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fetch and preprocess test dataset for model evaluation.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]:
                (x_test_reshaped, y_test_raw_labels, y_test_onehot_categorical)
        """
        reader = MNISTDataReader()
        _, (x_test, y_test) = reader.load_data()

        preprocessor = MNISTPreprocessor()
        x_test_norm = preprocessor.normalize_images(x_test)
        x_test_reshaped = preprocessor.reshape_for_cnn(x_test_norm)
        preprocessor.validate_image_shape(x_test_reshaped)

        y_test_cat = to_categorical(y_test, num_classes=NUM_CLASSES)
        return x_test_reshaped, y_test, y_test_cat

    def evaluate(self) -> Dict[str, Any]:
        """Run complete model evaluation on unseen test dataset.

        Returns:
            Dict[str, Any]: Evaluation metrics dictionary containing test_loss, test_acc,
              confusion matrix, and classification report string.
        """
        if self.model is None:
            self.load_saved_model()

        x_test, y_test_raw, y_test_cat = self.prepare_test_data()

        logger.info("Evaluating CNN model performance on test dataset...")
        test_loss, test_acc = self.model.evaluate(x_test, y_test_cat, verbose=0)

        # Generate predicted class probabilities and predicted labels
        y_pred_probs = self.model.predict(x_test, verbose=0)
        y_pred_labels = np.argmax(y_pred_probs, axis=1)

        # Print Test Metrics Output
        print("\n" + "=" * 55)
        print("           MODEL TEST EVALUATION METRICS           ")
        print("=" * 55)
        print(f"  Test Loss       : {test_loss:.4f}")
        print(f"  Test Accuracy   : {test_acc * 100:.2f}% ({test_acc:.4f})")
        print("=" * 55 + "\n")

        # Generate Classification Report
        clf_report = classification_report(
            y_test_raw,
            y_pred_labels,
            target_names=[f"Digit {i}" for i in range(10)],
            digits=4,
        )
        print("CLASSIFICATION REPORT:")
        print("-" * 55)
        print(clf_report)
        print("-" * 55 + "\n")

        # Compute Confusion Matrix
        cm = confusion_matrix(y_test_raw, y_pred_labels)

        # Generate and save confusion matrix visualization
        self.plot_confusion_matrix(cm)

        logger.info(f"Test Evaluation Complete | Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        return {
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "confusion_matrix": cm,
            "classification_report": clf_report,
        }

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Optional[Path] = None,
    ) -> None:
        """Plot and save confusion matrix heat map using Matplotlib.

        Args:
            cm (np.ndarray): 10x10 confusion matrix array.
            save_path (Optional[Path]): Output destination filepath.
              Defaults to results/confusion_matrix.png.
        """
        ensure_directories_exist([RESULTS_DIR])
        if save_path is None:
            save_path = RESULTS_DIR / "confusion_matrix.png"

        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)

        classes = [str(i) for i in range(10)]
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=classes,
            yticklabels=classes,
            title="MNIST Digit Recognition - Confusion Matrix",
            ylabel="True Target Label",
            xlabel="Predicted Class Label",
        )

        plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

        # Annotate heatmap cells with numerical counts
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                count = cm[i, j]
                ax.text(
                    j,
                    i,
                    f"{count:,}",
                    ha="center",
                    va="center",
                    color="white" if count > thresh else "black",
                    fontsize=9,
                    fontweight="bold" if i == j else "normal",
                )

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Confusion matrix plot saved to '{save_path}'.")
        print(f"Confusion matrix image saved to: {save_path}")


def main() -> None:
    """Execution entry point for evaluating saved model."""
    evaluator = ModelEvaluator()
    evaluator.evaluate()


if __name__ == "__main__":
    main()
