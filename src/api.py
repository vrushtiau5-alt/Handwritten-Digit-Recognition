"""
REST API Blueprint and Endpoint Handlers for Handwritten Digit Recognition.

Exposes RESTful endpoints for image upload inference, canvas Base64 inference,
prediction history retrieval, analytics statistics, model versioning, and CSV/JSON data exporting.

Author: AI/ML Engineering Team
License: MIT
"""

import time
from pathlib import Path
from typing import Dict, Any, Tuple, Union

from flask import Blueprint, jsonify, request, Response, make_response
from werkzeug.utils import secure_filename

from src.canvas import CanvasProcessor
from src.dashboard import AnalyticsEngine
from src.history import PredictionHistoryManager
from src.predict import DigitPredictor
from src.utils import MODELS_DIR, UPLOADS_DIR, logger

api_bp = Blueprint("api", __name__, url_prefix="/api")

# Module Singletons
PREDICTOR_SINGLETON = DigitPredictor(model_path=MODELS_DIR / "digit_model.keras")
HISTORY_MANAGER = PredictionHistoryManager()
ANALYTICS_ENGINE = AnalyticsEngine(history_manager=HISTORY_MANAGER)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename: str) -> bool:
    """Check allowed image file extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@api_bp.route("/predict", methods=["POST"])
def api_predict() -> Tuple[Response, int]:
    """REST API endpoint to predict digit from uploaded image file.

    Expects: Multipart Form Data with 'file' field.
    Returns: JSON response {prediction, confidence, latency_ms, probabilities}
    """
    start_time = time.perf_counter()
    client_ip = request.remote_addr or "127.0.0.1"

    if "file" not in request.files:
        return jsonify({"error": "No file attached to request", "status": 400}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename", "status": 400}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported format for '{file.filename}'. Allowed: png, jpg, jpeg", "status": 400}), 400

    try:
        filename = secure_filename(file.filename)
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        saved_filename = f"api_{timestamp_str}_{filename}"
        save_path = UPLOADS_DIR / saved_filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        file.save(str(save_path))

        res = PREDICTOR_SINGLETON.predict_image(save_path, visualize=True)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Record in Prediction History
        HISTORY_MANAGER.add_record(
            filename=saved_filename,
            prediction=res["digit"],
            confidence=res["confidence"],
            latency_ms=elapsed_ms,
            source="upload",
            ip=client_ip,
            user_agent=request.headers.get("User-Agent", ""),
            probabilities=res["probabilities"],
        )

        return (
            jsonify(
                {
                    "prediction": res["digit"],
                    "confidence": res["confidence"],
                    "latency_ms": round(elapsed_ms, 2),
                    "probabilities": res["probabilities"],
                    "filename": saved_filename,
                }
            ),
            200,
        )

    except Exception as exc:
        logger.error(f"API /predict error: {exc}")
        return jsonify({"error": str(exc), "status": 500}), 500


@api_bp.route("/predict-canvas", methods=["POST"])
def api_predict_canvas() -> Tuple[Response, int]:
    """REST API endpoint to predict digit from Base64 drawing canvas payload.

    Expects: JSON payload {"image": "data:image/png;base64,..."}
    Returns: JSON response {prediction, confidence, latency_ms, probabilities}
    """
    start_time = time.perf_counter()
    client_ip = request.remote_addr or "127.0.0.1"

    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "Missing 'image' base64 payload in JSON body", "status": 400}), 400

    base64_str = data["image"]

    try:
        # Decode and save Base64 canvas image
        canvas_path = CanvasProcessor.decode_base64_image(base64_str)

        # Run prediction
        res = PREDICTOR_SINGLETON.predict_image(canvas_path, visualize=True)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Record in Prediction History
        HISTORY_MANAGER.add_record(
            filename=canvas_path.name,
            prediction=res["digit"],
            confidence=res["confidence"],
            latency_ms=elapsed_ms,
            source="canvas",
            ip=client_ip,
            user_agent=request.headers.get("User-Agent", ""),
            probabilities=res["probabilities"],
        )

        return (
            jsonify(
                {
                    "prediction": res["digit"],
                    "confidence": res["confidence"],
                    "latency_ms": round(elapsed_ms, 2),
                    "probabilities": res["probabilities"],
                    "filename": canvas_path.name,
                }
            ),
            200,
        )

    except Exception as exc:
        logger.error(f"API /predict-canvas error: {exc}")
        return jsonify({"error": str(exc), "status": 500}), 500


@api_bp.route("/history", methods=["GET"])
def api_history() -> Tuple[Response, int]:
    """REST API endpoint returning prediction history records as JSON."""
    search_q = request.args.get("search", None)
    sort_by = request.args.get("sort", "timestamp")
    order = request.args.get("order", "desc")

    records = HISTORY_MANAGER.get_history(search_query=search_q, sort_by=sort_by, order=order)
    return jsonify({"count": len(records), "history": records}), 200


@api_bp.route("/history/<record_id>", methods=["DELETE"])
def api_delete_history(record_id: str) -> Tuple[Response, int]:
    """Delete a history record by ID."""
    success = HISTORY_MANAGER.delete_record(record_id)
    if success:
        return jsonify({"message": f"Record '{record_id}' deleted successfully.", "status": 200}), 200
    return jsonify({"error": f"Record '{record_id}' not found.", "status": 404}), 404


@api_bp.route("/stats", methods=["GET"])
def api_stats() -> Tuple[Response, int]:
    """REST API endpoint returning analytics statistics as JSON."""
    summary = ANALYTICS_ENGINE.get_analytics_summary()
    return jsonify(summary), 200


@api_bp.route("/version", methods=["GET"])
def api_version() -> Tuple[Response, int]:
    """REST API endpoint returning application version metadata."""
    return (
        jsonify(
            {
                "version": "1.0.0",
                "application": "Handwritten Digit Recognition System",
                "model_type": "Convolutional Neural Network (CNN)",
                "mnist_test_accuracy": 99.27,
                "author": "AI/ML Engineering Team",
            }
        ),
        200,
    )


@api_bp.route("/export/csv", methods=["GET"])
def api_export_csv() -> Response:
    """Download prediction history as a CSV file."""
    csv_data = HISTORY_MANAGER.export_csv()
    response = make_response(csv_data)
    response.headers["Content-Disposition"] = "attachment; filename=prediction_history.csv"
    response.headers["Content-Type"] = "text/csv"
    return response


@api_bp.route("/export/json", methods=["GET"])
def api_export_json() -> Response:
    """Download prediction history as a JSON file."""
    json_data = HISTORY_MANAGER.export_json()
    response = make_response(json_data)
    response.headers["Content-Disposition"] = "attachment; filename=prediction_history.json"
    response.headers["Content-Type"] = "application/json"
    return response
