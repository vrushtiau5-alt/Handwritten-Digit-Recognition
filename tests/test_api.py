"""
Automated Pytest REST API Integration Test Harness.

Author: AI/ML Engineering Team
License: MIT
"""

import base64
import cv2
import numpy as np
import pytest
from flask.testing import FlaskClient
from src.web import create_app


@pytest.fixture
def client() -> FlaskClient:
    """Fixture providing a Flask test client."""
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_api_version_endpoint(client: FlaskClient) -> None:
    """Test GET /api/version returns version metadata."""
    response = client.get("/api/version")
    assert response.status_code == 200
    data = response.get_json()
    assert data["version"] == "1.0.0"
    assert data["mnist_test_accuracy"] == 99.27


def test_api_stats_endpoint(client: FlaskClient) -> None:
    """Test GET /api/stats returns analytics metrics."""
    response = client.get("/api/stats")
    assert response.status_code == 200
    data = response.get_json()
    assert "total_predictions" in data
    assert "class_distribution" in data


def test_api_history_endpoint(client: FlaskClient) -> None:
    """Test GET /api/history returns prediction history array."""
    response = client.get("/api/history")
    assert response.status_code == 200
    data = response.get_json()
    assert "history" in data
    assert "count" in data


def test_api_predict_canvas_endpoint(client: FlaskClient) -> None:
    """Test POST /api/predict-canvas with valid Base64 image payload containing a digit."""
    # Create 140x140 image with digit 7 drawn on white background
    img = np.ones((140, 140, 3), dtype=np.uint8) * 255
    cv2.putText(img, "7", (35, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.5, (0, 0, 0), 8, cv2.LINE_AA)
    
    _, buffer = cv2.imencode(".png", img)
    base64_str = "data:image/png;base64," + base64.b64encode(buffer).decode("utf-8")

    response = client.post(
        "/api/predict-canvas",
        json={"image": base64_str},
    )
    assert response.status_code == 200
    data = response.get_json()
    assert "prediction" in data
    assert data["prediction"] == 7
    assert "confidence" in data
    assert "latency_ms" in data


def test_api_export_csv(client: FlaskClient) -> None:
    """Test GET /api/export/csv returns CSV file attachment."""
    response = client.get("/api/export/csv")
    assert response.status_code == 200
    assert "text/csv" in response.content_type
