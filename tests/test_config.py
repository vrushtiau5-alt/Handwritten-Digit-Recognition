"""
Automated Pytest Suite for Production Configuration Manager.

Author: AI/ML Engineering Team
License: MIT
"""

import os
import pytest
from config import get_config, DevelopmentConfig, TestingConfig, ProductionConfig


def test_development_config() -> None:
    """Test DevelopmentConfig attributes."""
    conf = get_config("development")
    assert conf.DEBUG is True
    assert conf.TESTING is False
    assert conf.ENV == "development"


def test_testing_config() -> None:
    """Test TestingConfig attributes."""
    conf = get_config("testing")
    assert conf.DEBUG is True
    assert conf.TESTING is True
    assert conf.ENV == "testing"


def test_production_config() -> None:
    """Test ProductionConfig attributes."""
    conf = get_config("production")
    assert conf.DEBUG is False
    assert conf.TESTING is False
    assert conf.ENV == "production"
    assert conf.SESSION_COOKIE_HTTPONLY is True
    assert conf.SESSION_COOKIE_SAMESITE == "Lax"


def test_get_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test default fallback config when FLASK_ENV is not set."""
    monkeypatch.delenv("FLASK_ENV", raising=False)
    conf = get_config()
    assert issubclass(conf, DevelopmentConfig)
