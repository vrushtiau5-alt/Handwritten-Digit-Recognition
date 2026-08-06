"""
Automated Pytest Suite for System Monitoring Engine.

Author: AI/ML Engineering Team
License: MIT
"""

import pytest
from flask.testing import FlaskClient
from src.monitor import SystemMonitor
from src.web import create_app


@pytest.fixture
def client() -> FlaskClient:
    """Fixture providing a Flask test client."""
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_system_monitor_class() -> None:
    """Test SystemMonitor metrics computation."""
    monitor = SystemMonitor()
    metrics = monitor.get_metrics()
    assert metrics["status"] == "healthy"
    assert "uptime_seconds" in metrics
    assert "system_resources" in metrics
    assert "cpu_percent" in metrics["system_resources"]
    assert "application_metrics" in metrics


def test_metrics_endpoint(client: FlaskClient) -> None:
    """Test GET /metrics endpoint returns JSON monitoring data."""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert "model_status" in data
    assert data["model_status"]["preloaded"] is True
