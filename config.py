"""
Production Configuration Manager for Handwritten Digit Recognition System.

Defines environment-specific configuration classes (DevelopmentConfig, TestingConfig, ProductionConfig)
and loads environment variables from .env files via python-dotenv.

Author: AI/ML Engineering Team
License: MIT
"""

import os
from pathlib import Path
from typing import Type, Dict

from dotenv import load_dotenv

from src.utils import BASE_DIR, MODELS_DIR

# Load environment variables from .env file if present
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)


class BaseConfig:
    """Base Configuration with default application parameters."""

    SECRET_KEY: str = os.getenv("SECRET_KEY", "handwritten_digit_recognition_secret_key_production")
    MAX_CONTENT_LENGTH: int = int(os.getenv("MAX_CONTENT_LENGTH", 5 * 1024 * 1024))  # 5 MB
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", str(MODELS_DIR / "digit_model.keras")))
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", 5000))
    ALLOWED_EXTENSIONS: set = {"png", "jpg", "jpeg"}
    TESTING: bool = False
    DEBUG: bool = False


class DevelopmentConfig(BaseConfig):
    """Development Environment Configuration."""

    ENV: str = "development"
    DEBUG: bool = True
    HOST: str = os.getenv("HOST", "127.0.0.1")


class TestingConfig(BaseConfig):
    """Automated Testing Environment Configuration."""

    ENV: str = "testing"
    TESTING: bool = True
    DEBUG: bool = True
    WTF_CSRF_ENABLED: bool = False


class ProductionConfig(BaseConfig):
    """Production Enterprise Environment Configuration."""

    ENV: str = "production"
    DEBUG: bool = False
    TESTING: bool = False
    HOST: str = os.getenv("HOST", "0.0.0.0")
    SESSION_COOKIE_SECURE: bool = os.getenv("SESSION_COOKIE_SECURE", "False").lower() in ("true", "1")
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"


CONFIG_MAP: Dict[str, Type[BaseConfig]] = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(env_name: str = None) -> Type[BaseConfig]:
    """Retrieve configuration class based on environment name or FLASK_ENV environment variable.

    Args:
        env_name (str, optional): Target environment ('development', 'testing', 'production').

    Returns:
        Type[BaseConfig]: Active Configuration Class.
    """
    if not env_name:
        env_name = os.getenv("FLASK_ENV", "development").lower()
    return CONFIG_MAP.get(env_name, DevelopmentConfig)


if __name__ == "__main__":
    active_conf = get_config()
    print(f"Active Config: {active_conf.ENV} | Host: {active_conf.HOST}:{active_conf.PORT} | Debug: {active_conf.DEBUG}")
