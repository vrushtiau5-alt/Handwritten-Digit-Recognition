# Handwritten Digit Recognition System (v1.0.0 Final Release)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)](https://tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com/)
[![ReportLab](https://img.shields.io/badge/ReportLab-PDF-red.svg)](https://www.reportlab.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](Dockerfile)
[![CI/CD Pipeline](https://github.com/user/repo/actions/workflows/python.yml/badge.svg)](.github/workflows/python.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade, production-ready Deep Learning platform for real-time handwritten digit classification (0–9) using TensorFlow/Keras, OpenCV, HTML5 Canvas, REST APIs, PDF Report Generation, Docker containerization, monitoring metrics, security hardening, and a cross-platform production WSGI server.

---

## 📌 System Architecture Diagram

```text
[ User / Client Browser ] ───► [ Nginx / Security Middleware ]
                                        │
                                        ▼
                            [ Cross-Platform WSGI Server ]
                            (Waitress / Gunicorn via run.py)
                                        │
                                        ▼
                            [ Flask Application Factory ]
                              ├── /api/predict (REST API)
                              ├── /api/predict-canvas (Base64)
                              ├── /download-report (PDF Reports)
                              ├── /metrics (System Monitoring)
                              └── /health (Health Status)
                                        │
                                        ▼
                            [ Computer Vision Pipeline ]
                              ├── Magic Signature Validation
                              ├── Otsu Binarization & Auto-Invert
                              └── Centered Aspect-Ratio Resizing
                                        │
                                        ▼
                            [ Pre-loaded CNN Model Singleton ]
                            (8-Layer Architecture | 99.27% Acc)
```

---

## ✨ Full Production Feature Roadmap (Days 1–7)

- 📄 **Automated PDF Report Generator**: Generates downloadable PDF prediction audit reports (`src/report.py`) using ReportLab containing vision images, prediction metrics, probability tables, and model metadata saved in `reports/`.
- 🖼 **Data Augmentation Engine**: Computer vision transform visualizer (`src/augmentation.py`) applying spatial rotation (+/-15°), scaling, translation, Gaussian noise, Gaussian blur, and brightness adjustments saved in `results/augmentation/`.
- 🎨 **HTML5 Interactive Draw Canvas**: Draw digits in browser with mouse or mobile touch screen, brush size slider (5–25px), undo stroke stack, clear, download PNG, and real-time Base64 API inference.
- 🔌 **RESTful API Architecture**: Complete REST API endpoints (`/api/predict`, `/api/predict-canvas`, `/api/history`, `/api/stats`, `/api/version`, `/api/export/csv`, `/api/export/json`).
- 📜 **Persistent History & Backups**: Stores prediction logs in `history/predictions_history.json` and includes automated archive compressor (`backup.py`) saving ZIP backups in `backups/`.
- 📊 **Model Analytics Dashboard**: Chart.js 10-digit class frequency bar chart and confidence tier doughnut chart.
- 🐳 **Docker & Docker Compose**: Multi-stage Python 3.13-slim container build with volume mounts and automated health checks (`docker compose up`).
- ⚡ **Cross-Platform WSGI Server**: Dynamic launcher (`run.py`) detecting OS platform and running Waitress on Windows or Gunicorn on Linux/macOS.
- 📈 **Real-time Monitoring Metrics**: `/metrics` JSON endpoint tracking CPU utilization, RAM usage, process memory, server uptime, total prediction count, and average latency (`psutil`).
- 🔒 **Security Hardening**: Enforces Security Headers (`X-Frame-Options`, `X-Content-Type-Options`, `Content-Security-Policy`), magic byte image signature validation (rejects non-image uploads), and 5MB payload limits.
- 🤖 **GitHub Actions CI/CD**: Automated integration testing workflow (`.github/workflows/python.yml`) testing Python 3.10–3.13 and building Docker images.
- 🧪 **Comprehensive Pytest Suite**: 35+ automated tests covering security, PDF reports, augmentation, pages, monitoring, config, deployment, canvas, and routes.

---

## 🌐 Web Application Pages & REST API Endpoints

| View / API | Endpoint Path | Description | Output Format |
| :--- | :--- | :--- | :--- |
| **Home** | `/` | Upload Photo & Draw Canvas tabs. | HTML View |
| **Analytics** | `/dashboard` | Chart.js Class Frequency & Confidence charts. | HTML View |
| **History** | `/history` | Filterable prediction audit logs table. | HTML View |
| **Model Info** | `/model-info` | 8-Layer CNN architecture & layer details. | HTML View |
| **System Info**| `/system` | CPU, RAM, Python/TF/CV2 versions & 5s auto-refresh.| HTML View |
| **Settings** | `/settings` | Dark/Light theme, animation & sound toggles. | HTML View |
| **Help & FAQ** | `/help` | Step-by-step guides, API snippets & FAQs. | HTML View |
| **About** | `/about` | Project goals, tech stack, developer info & license.| HTML View |
| **PDF Download**| `/download-report/<filename>` | Download PDF prediction report. | PDF File |
| **Predict API**| `POST /api/predict` | Multipart image upload prediction API. | JSON Payload |
| **Canvas API** | `POST /api/predict-canvas` | Base64 canvas drawing prediction API. | JSON Payload |
| **Metrics API**| `GET /metrics` | Real-time hardware CPU, RAM & latency metrics. | JSON Payload |

---

## 🐳 Docker Deployment

```bash
# Build Docker image
docker build -t handwritten-digit-recognition:latest .

# Run via Docker Compose
docker compose up -d
```

---

## 🚀 Execution & Testing Guide

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run Full Pytest Suite (35+ Tests)
```powershell
python -m pytest
```

### 3. Run Production WSGI Server
```powershell
python run.py
```

### 4. Generate Screenshots & Backups
```powershell
python src/screenshots.py
python backup.py
```

---

## 🚀 Future Scope & Roadmap

1. **Multi-Digit OCR Recognition**: Extend bounding-box cropping to recognize multi-digit strings (e.g. `45812`).
2. **Mobile Native App (Flutter)**: Build mobile apps communicating with `/api/predict`.
3. **Model Quantization (TensorFlow Lite)**: Convert model to `.tflite` for edge device execution.

---

## 📄 License

This project is licensed under the **MIT License**.
