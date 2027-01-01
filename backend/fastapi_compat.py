"""FastAPI/Starlette compatibility helpers for templates, sessions, CSRF, and TestClient."""
import contextvars
import io
import json
import os
import secrets
from typing import Any, Dict, Optional

# pyrefly: ignore[missing-import]
from fastapi import HTTPException
# pyrefly: ignore[missing-import]
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
# pyrefly: ignore[missing-import]
from fastapi.templating import Jinja2Templates

_ctx_var: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("req_ctx", default=None)


class _FormProxy(dict):
    def get(self, key, default=None, type=None):
        val = super().get(key, default)
        if val is None or type is None:
            return val
        try:
            return type(val)
        except (TypeError, ValueError):
            return default


class _UploadedFileWrapper:
    def __init__(self, filename: str, raw: bytes):
        self.filename = filename or "upload.jpg"
        self._raw = raw

    def read(self) -> bytes:
        return self._raw


class _RequestProxy:
    @property
    def _ctx(self) -> Dict[str, Any]:
        ctx = _ctx_var.get()
        if ctx is None:
            raise RuntimeError("No active FastAPI request context")
        return ctx

    @property
    def method(self) -> str:
        return self._ctx["request"].method

    @property
    def path(self) -> str:
        return self._ctx["request"].url.path

    @property
    def headers(self):
        return self._ctx["request"].headers

    @property
    def args(self):
        return _FormProxy(self._ctx["request"].query_params)

    @property
    def form(self):
        return self._ctx["form"]

    @property
    def files(self):
        return self._ctx["files"]

    @property
    def is_json(self) -> bool:
        ct = self._ctx["request"].headers.get("content-type", "")
        return "application/json" in ct.lower()

    def get_json(self, silent=False):
        raw = self._ctx.get("raw_body") or b""
        if not raw:
            return None if silent else {}
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            if silent:
                return None
            raise

    @property
    def endpoint(self) -> Optional[str]:
        route = self._ctx["request"].scope.get("route")
        return getattr(route, "name", None) if route else None


class _SessionProxy:
    def _s(self) -> dict:
        ctx = _ctx_var.get()
        if ctx is None:
            raise RuntimeError("No active FastAPI session")
        return ctx["request"].session

    def get(self, key, default=None):
        return self._s().get(key, default)

    def __getitem__(self, key):
        return self._s()[key]

    def __setitem__(self, key, val):
        self._s()[key] = val

    def pop(self, key, default=None):
        return self._s().pop(key, default)

    def setdefault(self, key, default=None):
        return self._s().setdefault(key, default)

    def clear(self):
        self._s().clear()

    def __contains__(self, key):
        return key in self._s()


request = _RequestProxy()
session = _SessionProxy()


def set_request_context(raw_request, form=None, files=None, raw_body=b""):
    return _ctx_var.set({
        "request": raw_request,
        "form": _FormProxy(form or {}),
        "files": files or {},
        "raw_body": raw_body,
    })


def reset_request_context(tok):
    _ctx_var.reset(tok)


def flash(message: str):
    flashes = session.setdefault("_flashes", [])
    flashes.append(message)


def get_flashed_messages():
    return session.pop("_flashes", [])


def jsonify(data: Any, status_code: int = 200):
    return JSONResponse(content=data, status_code=status_code)


def abort(status_code: int, detail: str = ""):
    raise HTTPException(status_code=status_code, detail=detail or None)


def redirect(location: str, code: int = 302):
    return RedirectResponse(url=location, status_code=code)


def send_from_directory(directory: str, filename: str):
    safe = os.path.normpath(filename).lstrip("\\/")
    full = os.path.abspath(os.path.join(directory, safe))
    if not full.startswith(os.path.abspath(directory)) or not os.path.isfile(full):
        abort(404)
    return FileResponse(full)


def make_url_for(app):
    def url_for(endpoint: str, **values):
        if endpoint == "static":
            fname = values.pop("filename", "")
            url = f"/static/{fname.lstrip('/')}"
            if values:
                qs = "&".join(f"{k}={v}" for k, v in values.items())
                url = f"{url}?{qs}"
            return url
        return str(app.url_path_for(endpoint, **values))
    return url_for


def make_render_template(templates: Jinja2Templates):
    def render_template(template_name: str, **context):
        ctx = _ctx_var.get()
        raw_req = ctx["request"]
        tmpl = templates.get_template(template_name)
        html = tmpl.render({"request": raw_req, "session": session, **context})
        return HTMLResponse(content=html)
    return render_template


class _CompatResponse:
    def __init__(self, resp):
        self._resp = resp
        self.status_code = resp.status_code
        self.headers = resp.headers
        self.data = resp.content
        self.text = resp.text
        self.mimetype = resp.headers.get("content-type", "").split(";")[0].strip()

    def get_data(self, as_text=False):
        return self._resp.text if as_text else self._resp.content

    def get_json(self):
        try:
            return self._resp.json()
        except Exception:
            return None


class _CompatTestClient:
    def __init__(self, fastapi_app):
        # pyrefly: ignore[missing-import]
        from fastapi.testclient import TestClient
        self._client = TestClient(fastapi_app)

    def _split_data_and_files(self, data):
        if not isinstance(data, dict):
            return data, None
        form_data = {}
        files = {}
        for k, v in data.items():
            if isinstance(v, tuple) and len(v) >= 2 and hasattr(v[0], "read"):
                bio, fname = v[0], v[1]
                if hasattr(bio, "seek"):
                    bio.seek(0)
                files[k] = (fname or "upload.bin", bio.read(), "application/octet-stream")
            else:
                form_data[k] = v
        return form_data, (files or None)

    def get(self, url, **kwargs):
        kwargs.setdefault("follow_redirects", False)
        return _CompatResponse(self._client.get(url, **kwargs))

    def post(self, url, **kwargs):
        kwargs.setdefault("follow_redirects", False)
        ct = kwargs.pop("content_type", None)
        if ct and "json" in ct.lower() and isinstance(kwargs.get("data"), (str, bytes)):
            kwargs["content"] = kwargs.pop("data")
            hdrs = dict(kwargs.get("headers") or {})
            hdrs.setdefault("Content-Type", ct)
            kwargs["headers"] = hdrs
        elif "data" in kwargs and isinstance(kwargs["data"], dict) and "files" not in kwargs:
            form_data, files = self._split_data_and_files(kwargs["data"])
            kwargs["data"] = form_data
            if files:
                kwargs["files"] = files
        return _CompatResponse(self._client.post(url, **kwargs))

    def put(self, url, **kwargs):
        kwargs.setdefault("follow_redirects", False)
        kwargs.pop("content_type", None)
        return _CompatResponse(self._client.put(url, **kwargs))

    def delete(self, url, **kwargs):
        kwargs.setdefault("follow_redirects", False)
        return _CompatResponse(self._client.delete(url, **kwargs))
