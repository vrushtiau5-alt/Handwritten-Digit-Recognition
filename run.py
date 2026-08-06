"""
Cross-Platform Production WSGI Web Server Launcher for Handwritten Digit Recognition System.

Detects the operating system platform dynamically and serves the application via
Waitress on Windows or Gunicorn on Linux/macOS.

Author: AI/ML Engineering Team
License: MIT
"""

import os
import platform
import sys
from typing import NoReturn

from config import get_config
from src.utils import logger
from src.web import create_app


def start_production_server() -> None:
    """Initialize application with production config and start cross-platform WSGI server."""
    config_obj = get_config()
    app = create_app()

    host = config_obj.HOST
    port = config_obj.PORT
    system_os = platform.system()

    logger.info(f"Starting Production WSGI Server on {system_os} ({host}:{port})...")

    if system_os == "Windows":
        try:
            from waitress import serve
            print("\n" + "=" * 65)
            print(f"      STARTING WAITRESS PRODUCTION SERVER ({system_os})")
            print("=" * 65)
            print(f"  Server Address : http://{host}:{port}")
            print(f"  Health Check   : http://{host}:{port}/health")
            print(f"  Metrics        : http://{host}:{port}/metrics")
            print(f"  Environment    : {config_obj.ENV}")
            print("=" * 65 + "\n")
            serve(app, host=host, port=port, threads=8)
        except ImportError:
            logger.error("Waitress package is missing. Install with 'pip install waitress'.")
            sys.exit(1)

    else:
        # Linux / macOS Production Environment
        try:
            import gunicorn.app.base

            class StandaloneApplication(gunicorn.app.base.BaseApplication):
                def __init__(self, flask_app, options=None):
                    self.options = options or {}
                    self.application = flask_app
                    super().__init__()

                def load_config(self):
                    for key, value in self.options.items():
                        if key in self.cfg.settings and value is not None:
                            self.cfg.set(key.lower(), value)

                def load(self):
                    return self.application

            options = {
                "bind": f"{host}:{port}",
                "workers": 4,
                "timeout": 120,
                "loglevel": "info",
            }
            print("\n" + "=" * 65)
            print(f"      STARTING GUNICORN PRODUCTION SERVER ({system_os})")
            print("=" * 65)
            print(f"  Server Address : http://{host}:{port}")
            print(f"  Health Check   : http://{host}:{port}/health")
            print(f"  Metrics        : http://{host}:{port}/metrics")
            print(f"  Environment    : {config_obj.ENV}")
            print("=" * 65 + "\n")
            StandaloneApplication(app, options).run()

        except (ImportError, ModuleNotFoundError):
            logger.warning("Gunicorn not available on this platform. Falling back to Waitress server.")
            from waitress import serve
            serve(app, host=host, port=port, threads=8)


if __name__ == "__main__":
    start_production_server()
