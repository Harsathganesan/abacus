"""Root entry point launching the separated backend/ and frontend/ application."""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "backend"))

from backend.app import create_app, decode  # noqa: E402, F401

app = create_app()

if __name__ == "__main__":
    print("Teacher PIN:", app.config["TEACHER_PIN"])
    try:
        import cryptography  # noqa: F401
        ssl_ctx = "adhoc"
    except ImportError:
        ssl_ctx = None
    app.run(host="0.0.0.0", port=5000, ssl_context=ssl_ctx)

