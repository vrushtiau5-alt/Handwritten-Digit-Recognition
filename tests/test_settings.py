"""
Automated Pytest Suite for Application Settings and Preferences.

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


def test_settings_content_rendering(client: FlaskClient) -> None:
    """Test that settings view contains LocalStorage preference switches."""
    response = client.get("/settings")
    assert response.status_code == 200
    assert b"themeRadio" in response.data
    assert b"animationToggle" in response.data
    assert b"soundToggle" in response.data
