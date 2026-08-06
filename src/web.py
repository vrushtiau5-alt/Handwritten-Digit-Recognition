"""
Flask Web Application Factory & Route Handlers for Handwritten Digit Recognition.

Provides web routes for interactive image uploads, HTML5 canvas drawing, history logs,
analytics dashboards, system diagnostics, model specifications, PDF report downloads,
REST API endpoints, monitoring metrics (/metrics), security headers, rotating logs,
health checks, security safeguards, and custom error pages.

Author: AI/ML Engineering Team
License: MIT
"""

import cv2
import flask
import logging
from logging.handlers import TimedRotatingFileHandler
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import tensorflow as tf

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    Response,
    send_from_directory,
)
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from config import get_config
from src.api import api_bp, HISTORY_MANAGER, ANALYTICS_ENGINE
from src.monitor import SystemMonitor
from src.predict import DigitPredictor
from src.report import PDFReportGenerator, REPORTS_DIR
from src.utils import (
    BASE_DIR,
    UPLOADS_DIR,
    RESULTS_DIR,
    MODELS_DIR,
    LOGS_DIR,
    ensure_directories_exist,
    logger,
)

# -----------------------------------------------------------------------------
# Web Application Configuration Constants
# -----------------------------------------------------------------------------
UPLOAD_FOLDER: Path = UPLOADS_DIR
RESULTS_FOLDER: Path = RESULTS_DIR
MODEL_PATH: Path = MODELS_DIR / "digit_model.keras"
MAX_CONTENT_LENGTH: int = 5 * 1024 * 1024  # 5 MB Maximum Upload Size Limit
ALLOWED_EXTENSIONS: set = {"png", "jpg", "jpeg"}

GLOBAL_PREDICTOR: Optional[DigitPredictor] = None
SYSTEM_MONITOR: SystemMonitor = SystemMonitor(history_manager=HISTORY_MANAGER)
REPORT_GENERATOR: PDFReportGenerator = PDFReportGenerator()


def allowed_file(filename: str) -> bool:
    """Check whether a filename possesses a permitted file extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def setup_web_logger() -> logging.Logger:
    """Configure dedicated web server logger with rotating file handlers in logs/."""
    ensure_directories_exist([LOGS_DIR])
    web_log_file = LOGS_DIR / "web.log"

    web_logger = logging.getLogger("WebLogger")
    web_logger.setLevel(logging.INFO)

    if not web_logger.hasHandlers():
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        try:
            handler = TimedRotatingFileHandler(
                filename=str(web_log_file),
                when="midnight",
                interval=1,
                backupCount=30,
                encoding="utf-8",
            )
            handler.setFormatter(formatter)
            web_logger.addHandler(handler)
        except Exception as err:
            logger.warning(f"Failed to set up web logging file handler: {err}")

    return web_logger


web_logger = setup_web_logger()


def create_app(config_class: Optional[Any] = None) -> Flask:
    """Create, configure, and return the Flask application instance."""
    global GLOBAL_PREDICTOR

    if config_class is None:
        config_class = get_config()

    ensure_directories_exist([
        UPLOAD_FOLDER,
        RESULTS_FOLDER,
        LOGS_DIR,
        RESULTS_FOLDER / "predictions",
        BASE_DIR / "history",
        BASE_DIR / "docs",
        BASE_DIR / "backups",
        BASE_DIR / "reports",
        BASE_DIR / "screenshots",
    ])

    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )

    app.config.from_object(config_class)
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    app.secret_key = getattr(config_class, "SECRET_KEY", "handwritten_digit_recognition_secret_key")

    # Register REST API Blueprint
    app.register_blueprint(api_bp)

    # Security Headers After-Request Middleware
    @app.after_request
    def add_security_headers(response: Response) -> Response:
        """Inject production security headers and static asset caching."""
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
            "font-src 'self' https://cdnjs.cloudflare.com https://fonts.gstatic.com; "
            "img-src 'self' data: blob:;"
        )
        if request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "public, max-age=31536000"
        return response

    # Pre-load CNN model predictor singleton once on server initialization
    logger.info("Initializing global model predictor singleton...")
    try:
        GLOBAL_PREDICTOR = DigitPredictor(model_path=MODEL_PATH)
        GLOBAL_PREDICTOR.load_model()
        logger.info("Global model predictor loaded successfully for web application.")
        web_logger.info("Server startup: CNN digit model pre-loaded successfully.")
    except Exception as exc:
        logger.error(f"Failed to pre-load model during web app creation: {exc}")
        web_logger.error(f"Server startup model load error: {exc}")
        GLOBAL_PREDICTOR = None

    # -------------------------------------------------------------------------
    # UI & Navigation Route Handlers
    # -------------------------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index() -> str:
        """Render application homepage with Upload and Canvas Draw tabs."""
        return render_template("index.html")

    @app.route("/history", methods=["GET"])
    def history_view() -> str:
        """Render Prediction History page."""
        search_q = request.args.get("search", "")
        sort_by = request.args.get("sort", "timestamp")
        order = request.args.get("order", "desc")

        records = HISTORY_MANAGER.get_history(search_query=search_q, sort_by=sort_by, order=order)
        return render_template("history.html", records=records, search=search_q, sort_by=sort_by, order=order)

    @app.route("/dashboard", methods=["GET"])
    def dashboard_view() -> str:
        """Render Model Analytics Dashboard page."""
        summary = ANALYTICS_ENGINE.get_analytics_summary()
        return render_template("dashboard.html", summary=summary)

    @app.route("/model-info", methods=["GET"])
    def model_info_view() -> str:
        """Render Model Information page."""
        return render_template("model_info.html")

    @app.route("/about", methods=["GET"])
    def about_view() -> str:
        """Render About Project page."""
        return render_template("about.html")

    @app.route("/system", methods=["GET"])
    def system_view() -> str:
        """Render System Information & Diagnostics page."""
        sys_info = {
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "tf_version": tf.__version__,
            "cv2_version": cv2.__version__,
            "flask_version": flask.__version__,
            "os_name": f"{platform.system()} {platform.release()}",
            "current_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        return render_template("system.html", sys_info=sys_info)

    @app.route("/settings", methods=["GET"])
    def settings_view() -> str:
        """Render Settings & Preferences page."""
        return render_template("settings.html")

    @app.route("/help", methods=["GET"])
    def help_view() -> str:
        """Render Help & FAQ page."""
        return render_template("help.html")

    @app.route("/metrics", methods=["GET"])
    def metrics() -> Tuple[Response, int]:
        """Expose JSON system resource monitoring and application metrics endpoint."""
        metrics_data = SYSTEM_MONITOR.get_metrics()
        return jsonify(metrics_data), 200

    @app.route("/download-report/<filename>", methods=["GET"])
    def download_report(filename: str) -> Response:
        """Serve generated PDF prediction audit reports."""
        return send_from_directory(str(REPORTS_DIR), filename, as_attachment=True)

    @app.route("/predict", methods=["POST"])
    def predict() -> Union[str, Tuple[str, int]]:
        """Handle image upload, run digit prediction, log event, and render result page."""
        start_time = time.perf_counter()
        client_ip = request.remote_addr or "127.0.0.1"
        user_agent_str = request.headers.get("User-Agent", "")

        if "file" not in request.files:
            web_logger.warning(f"IP: {client_ip} | Request rejected: No file part in request.")
            return render_template("error.html", title="Missing Upload", message="No image file was attached to the request."), 400

        file = request.files["file"]

        if file.filename == "":
            web_logger.warning(f"IP: {client_ip} | Request rejected: Empty filename.")
            return render_template("error.html", title="No File Selected", message="Please select an image file before clicking Predict."), 400

        if not allowed_file(file.filename):
            web_logger.warning(f"IP: {client_ip} | Request rejected: Invalid file format '{file.filename}'.")
            return render_template(
                "error.html",
                title="Unsupported File Format",
                message=f"File '{file.filename}' is not supported. Please upload a PNG, JPG, or JPEG image.",
            ), 400

        try:
            filename = secure_filename(file.filename)
            timestamp_str = time.strftime("%Y%m%d_%H%M%S")
            saved_filename = f"{timestamp_str}_{filename}"
            save_path = UPLOAD_FOLDER / saved_filename
            file.save(str(save_path))

            if GLOBAL_PREDICTOR is None or GLOBAL_PREDICTOR.model is None:
                raise RuntimeError("Digit model is not loaded. Please contact server administrator.")

            # Run prediction pipeline
            pred_result = GLOBAL_PREDICTOR.predict_image(save_path, visualize=True)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            # Record in Prediction History Manager
            HISTORY_MANAGER.add_record(
                filename=saved_filename,
                prediction=pred_result["digit"],
                confidence=pred_result["confidence"],
                latency_ms=elapsed_ms,
                source="upload",
                ip=client_ip,
                user_agent=user_agent_str,
                probabilities=pred_result["probabilities"],
            )

            original_image_url = url_for("uploaded_file", filename=saved_filename)
            vis_path = Path(pred_result.get("visualization_path", ""))
            vis_url = ""
            if vis_path.exists():
                vis_url = url_for("results_file", filename=f"predictions/{vis_path.name}")

            # Generate PDF Prediction Report
            pdf_path = REPORT_GENERATOR.generate_prediction_report(pred_result, save_path, vis_path)
            report_filename = pdf_path.name

            # Log web prediction event
            web_log_entry = (
                f"IP: {client_ip} | File: {saved_filename} | "
                f"Predicted: Digit {pred_result['digit']} | "
                f"Confidence: {pred_result['confidence']:.2f}% | "
                f"Latency: {elapsed_ms:.2f}ms | Source: upload | PDF: {report_filename}"
            )
            web_logger.info(web_log_entry)

            return render_template(
                "result.html",
                result=pred_result,
                filename=saved_filename,
                original_image_url=original_image_url,
                vis_url=vis_url,
                probabilities=pred_result["probabilities"],
                report_filename=report_filename,
            )

        except Exception as exc:
            logger.error(f"Error handling /predict request from IP {client_ip}: {exc}")
            web_logger.error(f"IP: {client_ip} | Prediction Error: {exc}")
            return render_template(
                "error.html",
                title="Prediction Error",
                message=f"An error occurred while processing your image: {str(exc)}",
            ), 500

    @app.route("/uploads/<path:filename>")
    def uploaded_file(filename: str) -> Response:
        """Serve uploaded image files."""
        return send_from_directory(str(UPLOAD_FOLDER), filename)

    @app.route("/results/<path:filename>")
    def results_file(filename: str) -> Response:
        """Serve output figures and prediction plots."""
        return send_from_directory(str(RESULTS_FOLDER), filename)

    @app.route("/health", methods=["GET"])
    def health() -> Tuple[Response, int]:
        """Health check endpoint returning model load status."""
        model_loaded = (GLOBAL_PREDICTOR is not None) and (GLOBAL_PREDICTOR.model is not None)
        status_code = 200 if model_loaded else 503
        return (
            jsonify(
                {
                    "status": "healthy" if model_loaded else "unhealthy",
                    "model_loaded": model_loaded,
                }
            ),
            status_code,
        )

    # -------------------------------------------------------------------------
    # Error Handlers
    # -------------------------------------------------------------------------

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_file(error: Exception) -> Tuple[str, int]:
        """Handle 413 File Entity Too Large errors (> 5MB)."""
        web_logger.warning("Upload rejected: File size exceeds 5MB limit.")
        return (
            render_template(
                "error.html",
                title="File Size Exceeds Limit",
                message="Uploaded file is too large. Maximum allowable file size is 5 MB.",
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(error: Exception) -> Tuple[str, int]:
        """Handle 404 Page Not Found errors."""
        return (
            render_template(
                "error.html",
                title="Page Not Found",
                message="The requested page URL does not exist on this server.",
            ),
            404,
        )

    @app.errorhandler(500)
    def handle_internal_error(error: Exception) -> Tuple[str, int]:
        """Handle 500 Internal Server errors."""
        return (
            render_template(
                "error.html",
                title="Server Error",
                message="An unexpected server error occurred. Please try again later.",
            ),
            500,
        )

    return app
