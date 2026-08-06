"""
Convolutional Neural Network (CNN) Model Architecture for Handwritten Digit Recognition.

This module defines, compiles, and provides summaries for the standard
8-layer CNN architecture optimized for MNIST digit classification.

Author: AI/ML Engineering Team
License: MIT
"""

from typing import Tuple, Optional

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

from src.utils import INPUT_SHAPE, NUM_CLASSES, logger


def build_digit_cnn_model(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build and compile the 8-layer Convolutional Neural Network (CNN).

    Architecture Specifications:
        - Layer 1: Conv2D (32 filters, 3x3 kernel, ReLU)
        - Layer 2: MaxPooling2D (2x2 pool size)
        - Layer 3: Conv2D (64 filters, 3x3 kernel, ReLU)
        - Layer 4: MaxPooling2D (2x2 pool size)
        - Layer 5: Flatten
        - Layer 6: Dense (128 neurons, ReLU)
        - Layer 7: Dropout (rate=0.5)
        - Layer 8: Dense (64 neurons, ReLU)
        - Output Layer: Dense (10 neurons, Softmax)

    Args:
        input_shape (Tuple[int, int, int]): Tensor dimensions (height, width, channels).
          Defaults to (28, 28, 1).
        num_classes (int): Total target classification categories. Defaults to 10.
        learning_rate (float): Adam optimizer initial learning rate. Defaults to 0.001.

    Returns:
        keras.Model: Compiled TensorFlow Keras Sequential model.

    Raises:
        ValueError: If input_shape or num_classes parameters are invalid.
    """
    if len(input_shape) != 3:
        logger.error(f"Invalid input shape {input_shape}. Must be 3D tuple (H, W, C).")
        raise ValueError(f"Expected 3D input shape tuple, got {input_shape}")

    if num_classes <= 1:
        logger.error(f"Invalid class count {num_classes}. Must be > 1.")
        raise ValueError(f"num_classes must be greater than 1, got {num_classes}")

    try:
        logger.info(f"Building CNN model with input shape {input_shape} and {num_classes} classes...")

        model = models.Sequential(
            [
                # Layer 1: Convolutional Layer 1
                layers.Conv2D(
                    filters=32,
                    kernel_size=(3, 3),
                    activation="relu",
                    input_shape=input_shape,
                    name="conv1_32x3x3",
                ),
                # Layer 2: Max Pooling Layer 1
                layers.MaxPooling2D(pool_size=(2, 2), name="pool1_2x2"),
                # Layer 3: Convolutional Layer 2
                layers.Conv2D(
                    filters=64,
                    kernel_size=(3, 3),
                    activation="relu",
                    name="conv2_64x3x3",
                ),
                # Layer 4: Max Pooling Layer 2
                layers.MaxPooling2D(pool_size=(2, 2), name="pool2_2x2"),
                # Layer 5: Flatten Layer
                layers.Flatten(name="flatten"),
                # Layer 6: Dense Hidden Layer 1
                layers.Dense(units=128, activation="relu", name="dense_128"),
                # Layer 7: Dropout Regularization
                layers.Dropout(rate=0.5, name="dropout_0.5"),
                # Layer 8: Dense Hidden Layer 2
                layers.Dense(units=64, activation="relu", name="dense_64"),
                # Output Layer: Dense Softmax Classification
                layers.Dense(units=num_classes, activation="softmax", name="output_softmax"),
            ],
            name="Handwritten_Digit_CNN",
        )

        # Configure Optimizer & Compile Model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        logger.info("CNN model compiled successfully with Adam optimizer and Categorical Crossentropy loss.")
        return model

    except Exception as exc:
        logger.error(f"Failed to build or compile CNN model: {exc}")
        raise RuntimeError(f"CNN Model Creation Error: {exc}") from exc


def print_model_summary(model: Optional[keras.Model] = None) -> None:
    """Print structural summary and trainable parameters count for the CNN model.

    Args:
        model (Optional[keras.Model]): Model instance to inspect. If None, builds default model.
    """
    if model is None:
        model = build_digit_cnn_model()

    print("\n" + "=" * 65)
    print("           CNN ARCHITECTURE STRUCTURAL SUMMARY           ")
    print("=" * 65)
    model.summary()
    print("=" * 65 + "\n")


if __name__ == "__main__":
    test_model = build_digit_cnn_model()
    print_model_summary(test_model)
