"""
Automated Pytest Web Route Integration Test Harness.

Author: AI/ML Engineering Team
License: MIT
"""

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


def test_homepage_route(client: FlaskClient) -> None:
    """Test that homepage GET / returns 200 OK."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Handwritten Digit Recognition" in response.data


def test_history_route(client: FlaskClient) -> None:
    """Test that history GET /history returns 200 OK."""
    response = client.get("/history")
    assert response.status_code == 200
    assert b"Prediction History" in response.data


def test_dashboard_route(client: FlaskClient) -> None:
    """Test that dashboard GET /dashboard returns 200 OK."""
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert b"Analytics Dashboard" in response.data


def test_health_route(client: FlaskClient) -> None:
    """Test that health check GET /health returns 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_404_route(client: FlaskClient) -> None:
    """Test 404 error handler for invalid URL."""
    response = client.get("/non_existent_page_url")
    assert response.status_code == 404
    assert b"Page Not Found" in response.data
