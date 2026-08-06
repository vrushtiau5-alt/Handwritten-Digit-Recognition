"""
Automated Pytest Suite for Security Hardening & File Signature Validation.

Author: AI/ML Engineering Team
License: MIT
"""

import io
from pathlib import Path
import pytest
from flask.testing import FlaskClient
from src.image_processor import CustomImageProcessor
from src.web import create_app


@pytest.fixture
def client() -> FlaskClient:
    """Fixture providing a Flask test client."""
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_security_headers(client: FlaskClient) -> None:
    """Test that security headers are present in response."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert "strict-origin-when-cross-origin" in response.headers.get("Referrer-Policy", "")
    assert "Content-Security-Policy" in response.headers


def test_magic_byte_signature_validation(tmp_path: Path) -> None:
    """Test magic byte signature validation for valid PNG vs text file disguised as PNG."""
    # 1. Valid PNG file
    png_file = tmp_path / "valid.png"
    png_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR...")
    assert CustomImageProcessor.validate_image_signature(png_file) is True

    # 2. Fake PNG file (text content)
    fake_file = tmp_path / "malicious.png"
    fake_file.write_bytes(b"<?php echo 'malicious code'; ?>")
    assert CustomImageProcessor.validate_image_signature(fake_file) is False


def test_invalid_magic_byte_upload_rejection(client: FlaskClient) -> None:
    """Test that uploading a fake image with invalid magic bytes returns 500 error."""
    fake_data = io.BytesIO(b"Not an image file byte payload")
    response = client.post(
        "/predict",
        data={"file": (fake_data, "fake.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 500
    assert b"failed magic byte image signature validation" in response.data or b"Prediction Error" in response.data
