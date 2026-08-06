"""
Automated Pytest Suite for Web Application Page Routes.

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


def test_model_info_page(client: FlaskClient) -> None:
    """Test GET /model-info returns 200 OK."""
    response = client.get("/model-info")
    assert response.status_code == 200
    assert b"CNN Model Specifications" in response.data


def test_about_page(client: FlaskClient) -> None:
    """Test GET /about returns 200 OK."""
    response = client.get("/about")
    assert response.status_code == 200
    assert b"About Handwritten Digit Recognition" in response.data


def test_system_page(client: FlaskClient) -> None:
    """Test GET /system returns 200 OK."""
    response = client.get("/system")
    assert response.status_code == 200
    assert b"System Diagnostics" in response.data


def test_settings_page(client: FlaskClient) -> None:
    """Test GET /settings returns 200 OK."""
    response = client.get("/settings")
    assert response.status_code == 200
    assert b"Application Preferences" in response.data


def test_help_page(client: FlaskClient) -> None:
    """Test GET /help returns 200 OK."""
    response = client.get("/help")
    assert response.status_code == 200
    assert b"User Guide & Frequently Asked Questions" in response.data
