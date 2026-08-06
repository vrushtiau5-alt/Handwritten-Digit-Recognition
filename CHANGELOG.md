# Changelog & Release Notes — Handwritten Digit Recognition System

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [v1.0.0] - 2026-08-06 — Day 7 Final Release & Enterprise Polish

### Added
- **PDF Prediction Audit Report Generator**: Implemented `src/report.py` using ReportLab to generate downloadable PDF reports containing side-by-side vision images, prediction metrics, probability tables, and model metadata saved in `reports/`.
- **Computer Vision Data Augmentation Engine**: Implemented `src/augmentation.py` applying spatial rotation (+/-15°), scaling, translation, Gaussian noise, Gaussian blur, and brightness variations saved in `results/augmentation/`.
- **5 New Specialized Production Web Views**:
  - `/model-info` (`templates/model_info.html`): Displays 8-layer CNN architecture specifications, input shape, optimizer, loss function, test accuracy (99.27%), and architecture diagrams.
  - `/about` (`templates/about.html`): Details project objectives, tech stack, folder structure, developer info, GitHub/LinkedIn links, versioning, and MIT license.
  - `/system` (`templates/system.html`): Live system monitoring page displaying CPU %, RAM %, Python/TensorFlow/OpenCV/Flask versions, and server uptime auto-refreshing every 5 seconds.
  - `/settings` (`templates/settings.html`): User preference management for Dark/Light/Auto theme modes, UI animations toggle, and prediction sound effects stored in browser `localStorage`.
  - `/help` (`templates/help.html`): Interactive FAQ accordions, photo upload and canvas drawing guides, REST API usage snippets, and troubleshooting steps.
- **Unified Navigation Bar**: Updated Bootstrap 5 navbar across all 8 views for seamless navigation.
- **Screenshot Exporter Utility**: Created `src/screenshots.py` generating synthetic visual previews under `screenshots/`.
- **Version Tracking**: Created `VERSION` file (`v1.0.0`) and `/download-report/<filename>` PDF server endpoint.
- **Automated Test Suite Expansion**: Added `test_report.py`, `test_pages.py`, `test_settings.py`, `test_version.py` bringing test count to 35+ passing tests.

---

## [v0.6.0] - Day 6 Production Hardening & Deployment

### Added
- Multi-environment configuration manager (`config.py` & `.env.example`).
- Multi-stage slim `Dockerfile` (Python 3.13-slim) and `docker-compose.yml`.
- Cross-platform WSGI production server launcher (`run.py`) detecting Waitress (Windows) vs Gunicorn (Linux).
- Security headers middleware (`X-Frame-Options`, `X-Content-Type-Options`, `Content-Security-Policy`) and magic byte header signature validation (`src/image_processor.py`).
- Real-time system monitoring engine (`src/monitor.py`) exposing `GET /metrics`.
- Timed daily rotating file loggers (`logs/`) and automated backup utility (`backup.py`) saving ZIP archives under `backups/`.
- GitHub Actions CI workflow (`.github/workflows/python.yml`) and `docs/DEPLOYMENT.md`.

---

## [v0.5.0] - Day 5 SaaS Enterprise Upgrades

### Added
- Interactive 280x280 HTML5 Draw Digit Canvas (`src/canvas.py`) with mouse & mobile touch support, brush slider, undo stack, clear, download, and Base64 API inference.
- REST API Blueprint (`src/api.py`) exposing `/api/predict`, `/api/predict-canvas`, `/api/history`, `/api/stats`, `/api/version`, `/api/export/csv`, `/api/export/json`.
- Prediction History Manager (`src/history.py` & `templates/history.html`) with persistent JSON storage, search, sorting, deletion, and CSV/JSON downloads.
- Model Analytics Dashboard (`src/dashboard.py` & `templates/dashboard.html`) featuring Chart.js frequency distribution bar chart and confidence tier doughnut chart.
- Complete REST API Reference Manual (`docs/API.md`).

---

## [v0.4.0] - Day 4 Flask Web Application

### Added
- Production Flask web application (`src/web.py` & `app.py`) serving on port 5000.
- Drag & Drop image file upload interface with FileReader preview (`templates/index.html`).
- Prediction result view (`templates/result.html`) displaying predicted digit badge and 10-class probability progress bars.
- Dark/Light mode theme toggle button with `localStorage` persistence and glassmorphism styling (`static/css/style.css`, `static/js/script.js`).

---

## [v0.3.0] - Day 3 Vision Preprocessing Pipeline & CLI Predictor

### Added
- Real-world computer vision preprocessing pipeline (`src/image_processor.py`) handling noise reduction, Otsu binarization, background auto-inversion, digit bounding box cropping, and aspect-ratio centered padding.
- Single & batch prediction engine (`src/predict.py`) with visualization generator.
- CLI test harness (`src/test_prediction.py`) achieving 100% accuracy on sample digit photos.

---

## [v0.2.0] - Day 2 CNN Model Building & Training

### Added
- 8-Layer Sequential Convolutional Neural Network architecture (`src/model.py`).
- Model trainer (`src/train.py`) achieving 99.44% training accuracy and 99.30% validation accuracy.
- Model evaluator (`src/evaluate.py`) achieving **99.27% test accuracy** on 10,000 MNIST test samples.
- Saved trained Keras model (`models/digit_model.keras`) and metric plots (`results/accuracy.png`, `results/loss.png`, `results/confusion_matrix.png`).

---

## [v0.1.0] - Day 1 Project Initialization

### Added
- Created standard project folder structure.
- Generated `requirements.txt`, `README.md`, `.gitignore`, and `LICENSE`.
- MNIST dataset loader and inspection script (`src/dataset.py`).
