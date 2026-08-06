# Handwritten Digit Recognition System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.0-red.svg)](https://keras.io/)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade Deep Learning application for real-time handwritten digit classification (0–9) using the MNIST benchmark dataset, TensorFlow/Keras, OpenCV, and a Flask web service.

---

## 📌 Project Introduction

The **Handwritten Digit Recognition System** is designed to demonstrate an end-to-end computer vision and machine learning workflow. It encompasses data ingestion, data preprocessing, Convolutional Neural Network (CNN) model design, model training/evaluation, and web application deployment allowing users to draw or upload images for real-time digit recognition.

---

## 🎯 Objectives

1. **Modular Architecture**: Build a production-ready codebase adhering to PEP 8 standards, modular programming, robust exception handling, and full type hinting.
2. **Data Pipeline**: Seamlessly load, inspect, normalize, and reshape the standard MNIST dataset for deep learning models.
3. **Computer Vision Processing**: Utilize OpenCV and Pillow for advanced image input/output, noise reduction, Otsu binarization, auto-inversion, and digit cropping.
4. **Deep Learning Model**: Design and train a high-accuracy Convolutional Neural Network (CNN) capable of recognizing digits 0 through 9 with >98% accuracy.
5. **Interactive Web Interface**: Deploy an interactive web application allowing real-time canvas drawing and image uploads for inference.

---

## ✨ Features (Day 1, Day 2 & Day 3 Status)

- 📁 **Automated Directory Management**: Dynamically creates all required project directories on startup (`dataset/`, `models/`, `uploads/`, `results/`, etc.).
- 📊 **Automated MNIST Data Loader**: Downloads and validates the standard MNIST handwritten digits dataset using TensorFlow Keras datasets API.
- 🖼️ **Visualization & Inspection**: Auto-generates sample inspection plots of raw digits alongside target labels.
- ⚙️ **Robust Custom Image Preprocessor**: Converts real-world mobile photos and scans into MNIST-standard tensors via noise filtering, Otsu thresholding, light/dark auto-inversion, bounding box cropping, and aspect-ratio centering.
- 🧠 **Custom 8-Layer CNN Architecture**: Implements dual Conv2D + MaxPooling2D feature extractors followed by Dense classification layers and Dropout regularization.
- 📈 **Training Metrics & Graphs**: Tracks epoch performance and exports high-resolution loss (`results/loss.png`) and accuracy (`results/accuracy.png`) graphs.
- 📊 **Confusion Matrix & Classification Report**: Computes confusion matrix heatmap (`results/confusion_matrix.png`) and per-class precision/recall/F1 metrics.
- 🔮 **Inference & Batch Prediction Engine**: Supports single-image CLI inference and batch folder evaluation with latency tracking (<1 sec).
- 🖼️ **Prediction Probability Charts**: Generates 3-panel visual figures containing input photo, preprocessed 28x28 digit, top class, and 10-digit probability distribution bar charts.
- 📝 **Prediction Performance Logging**: Records prediction events, confidence scores, and latency metrics to `results/logs/prediction.log`.
- 🧪 **Automated Prediction Test Suite**: Includes automated test harness evaluating 10 sample digits.

---

## 🖼️ Custom Image Preprocessing & Prediction Workflow

```text
Input Custom Image (Photo/Scan)
       │
       ▼
1. Grayscale Conversion (CV_BGR2GRAY)
       │
       ▼
2. Gaussian Noise Filtering (5x5 Kernel)
       │
       ▼
3. Otsu Automatic Binarization
       │
       ▼
4. Border Intensity Check & Background Auto-Inversion
       │
       ▼
5. Contour Extraction & Bounding Box Digit Cropping
       │
       ▼
6. Square Aspect-Ratio Padding & Centering (28x28)
       │
       ▼
7. Pixel Normalization (0.0 to 1.0 float32)
       │
       ▼
8. Tensor Reshaping (1, 28, 28, 1)
       │
       ▼
9. CNN Model Inference (digit_model.keras)
       │
       ▼
JSON Prediction Output + Visualization Bar Chart
```

---

## 🖼️ Supported Image Formats

- `.png`
- `.jpg`, `.jpeg`
- `.bmp`
- `.tiff`
- `.webp`

---

## 🛠️ Technologies Used

| Category | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow 2.15+, Keras 3.0+ |
| **Computer Vision** | OpenCV (`opencv-python`), Pillow (PIL) |
| **Data & Metrics** | NumPy, Pandas, Matplotlib, Scikit-Learn |
| **Web Framework** | Flask 3.0+, Gunicorn |
| **Testing** | Pytest |

---

## 📂 Folder Structure

```text
Handwritten-Digit-Recognition/
│
├── app.py                  # Web Application Entrypoint
├── requirements.txt        # Production & Development Dependencies
├── README.md               # Project Documentation
├── .gitignore              # Git Ignore Specifications
├── LICENSE                 # MIT License
│
├── dataset/                # Raw & Processed Dataset Storage
├── models/                 # Serialized Models (digit_model.keras)
├── notebooks/              # Jupyter Notebooks for EDA & Experiments
│
├── src/                    # Core Source Code Modules
│   ├── dataset.py          # MNIST Data Loader & Inspection
│   ├── preprocess.py       # Image Normalization & Tensor Reshaping
│   ├── utils.py            # Project Utilities, Logging & Constants
│   ├── model.py            # CNN Model Architecture Definition
│   ├── train.py            # Model Training & Metric Visualization
│   ├── evaluate.py         # Test Set Evaluation & Confusion Matrix
│   ├── image_processor.py  # Custom Image Preprocessing Pipeline
│   ├── predict.py          # Single/Batch Prediction Engine
│   └── test_prediction.py  # Automated Test Harness
│
├── templates/              # HTML Templates for Flask Web App
├── static/                 # Static Assets (css, js, images)
│
├── uploads/                # Directory for User-Uploaded Images
│   └── test_samples/       # Generated Test Sample Images
├── results/                # Generated Plots, Metrics & Evaluation Output
│   ├── logs/               # Log Files (app.log, prediction.log)
│   ├── accuracy.png        # Training vs Validation Accuracy Graph
│   ├── loss.png            # Training vs Validation Loss Graph
│   ├── confusion_matrix.png# Test Set Confusion Matrix Heatmap
│   └── predictions/        # Prediction Visualizations & Bar Charts
└── tests/                  # Automated Test Cases
```

---

## 🚀 Execution Guide (Day 1, Day 2 & Day 3)

### Step 1: Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Model Training & Evaluation
```powershell
python -m src.train
python -m src.evaluate
```

### Step 3: Run Prediction on Single Custom Image
```powershell
python -m src.predict --image uploads/test_samples/test_digit_7.png
```

**Sample CLI JSON Output:**
```json
{
  "digit": 7,
  "confidence": 99.85,
  "probabilities": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 99.85, 0.0, 0.15],
  "execution_time_ms": 38.45,
  "image_path": "uploads/test_samples/test_digit_7.png",
  "visualization_path": "results/predictions/pred_test_digit_7.png"
}
```

### Step 4: Run Batch Directory Prediction
Predict all images inside `uploads/` folder:
```powershell
python -m src.predict --folder uploads/test_samples/
```

### Step 5: Execute Automated Test Harness
```powershell
python -m src.test_prediction
```

---

## 🛠️ Troubleshooting & Image Guidelines

| Issue | Root Cause | Built-in Resolution |
| :--- | :--- | :--- |
| **Light/White Background** | Mobile camera photos usually have dark ink on white paper | `invert_image_if_needed()` automatically detects bright borders and inverts pixel values to dark background with white digit. |
| **Camera Noise & Shadows** | Illumination variations in room lighting | `remove_noise()` applies Gaussian blur smoothing, and `apply_threshold()` uses Otsu's adaptive binarization. |
| **Digit Position / Size Variance** | User wrote digit in corner or at small scale | `crop_digit()` isolates the digit's bounding box, and `center_digit()` pads & resizes it centered inside a 28x28 canvas with a 4px margin. |
| **Empty / Non-digit Images** | File has no foreground contours | `crop_digit()` validates contour areas and raises a clear `ValueError("No Digit Detected")`. |

---

## 🔮 Future Scope

- **Flask Web Interface**: Build an interactive web app with an HTML5 drawing canvas for real-time digit recognition.
- **Model Deployment**: Package the web application using Gunicorn and Docker for cloud deployment.
