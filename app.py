"""Root entry point launching the separated backend/ and frontend/ FastAPI application."""
import os
import socket
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "backend"))

from backend.app import create_app, decode  # noqa: E402, F401

app = create_app()


def _pick_port(preferred: int = 5000) -> int:
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return preferred


if __name__ == "__main__":
    import uvicorn
    port = _pick_port(int(os.environ.get("PORT", "5000")))
    print("Teacher PIN:", app.config["TEACHER_PIN"])
    print(f"Open in browser: http://127.0.0.1:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
