"""
Handwritten Digit Recognition System - Flask Server Entrypoint

This application initializes and starts the Flask web application server,
enabling users to upload custom handwritten digit images via a web interface
for real-time deep learning inference using the pre-trained CNN model.

Author: AI/ML Engineering Team
License: MIT
"""

import sys
from pathlib import Path

# Ensure project root is present in Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.web import create_app

app = create_app()

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("      STARTING HANDWRITTEN DIGIT RECOGNITION WEB SERVER      ")
    print("=" * 65)
    print("  Server Address : http://127.0.0.1:5000")
    print("  Health Check   : http://127.0.0.1:5000/health")
    print("  Model Loaded   : models/digit_model.keras")
    print("=" * 65 + "\n")

    app.run(host="127.0.0.1", port=5000, debug=True)
