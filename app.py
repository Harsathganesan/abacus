"""Root entry point launching the separated backend/ and frontend/ FastAPI application."""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "backend"))

from backend.app import create_app, decode  # noqa: E402, F401

app = create_app()

if __name__ == "__main__":
    import uvicorn
    print("Teacher PIN:", app.config["TEACHER_PIN"])
    uvicorn.run(app, host="0.0.0.0", port=5000)
