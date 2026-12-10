"""A small HTTP server (Python standard library only) that serves the studio
interface and a JSON API.

API
---
GET    /api/operations                          menus and operation specs
GET    /api/state?display=imshow                open images, their steps, generated code
GET    /api/functions                           every OpenCV function (name, signature, brief)
GET    /api/functions/<name>                    one function with its arguments and documentation
POST   /api/images                              open an image (raw bytes; X-Filename header)
DELETE /api/images                              close all images
DELETE /api/images/<id>                         close one image
POST   /api/images/<id>/steps                   add a step {"op", "params"?, "after"?}
DELETE /api/images/<id>/steps                   remove all steps except reading the image
POST   /api/images/<id>/steps/<sid>             change parameters {"params": {...}}
DELETE /api/images/<id>/steps/<sid>             delete a step
GET    /api/images/<id>/steps/<sid>/display.png the step's result for the viewer
GET    /api/images/<id>/steps/<sid>/download.png the step's result as a file
"""

from __future__ import annotations

import json
import mimetypes
import socket
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2

from . import __version__
from .catalog import build_catalog, summary_list
from .codegen import generate_script
from .operations import MENUS, OPERATIONS, OpError
from .session import Session

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD = 300 * 1024 * 1024  # 300 MB


class StudioHandler(BaseHTTPRequestHandler):
    session: Session  # set on the subclass created by make_server()
    server_version = f"OpenCVStudio/{__version__}"

    # ---- helpers ---------------------------------------------------------
    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, status: int, body: bytes, ctype: str, cache: bool = False,
              filename: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        if filename:
            self.send_header("Content-Disposition",
                             f"attachment; filename*=UTF-8''{quote(filename)}")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _error(self, status: int, message: str):
        self._json({"error": message}, status)

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            raise OpError("File is too large (limit 300 MB)")
        return self.rfile.read(length)

    def _json_body(self) -> dict:
        raw = self._body()
        return json.loads(raw) if raw else {}

    def _state(self, extra: dict | None = None) -> dict:
        query = parse_qs(urlparse(self.path).query)
        display = (query.get("display") or ["imshow"])[0]
        with self.session.lock:
            docs = list(self.session.images.values())
            code, spans = generate_script(self.session.ordered_docs(), display)
            state = {
                "images": [self.session.doc_dict(d) for d in docs],
                "code": code,
                "spans": spans,
                "opencv_version": cv2.__version__,
            }
        if extra:
            state.update(extra)
        return state

    def _route(self):
        url = urlparse(self.path)
        return [unquote(p) for p in url.path.split("/") if p]

    def _dispatch(self, handler):
        try:
            handler(self._route())
        except KeyError as e:
            self._error(404, str(e.args[0]) if e.args else "Not found")
        except (OpError, json.JSONDecodeError) as e:
            self._error(400, str(e))
        except Exception as e:  # report unexpected problems instead of hanging
            self._error(500, f"Internal error: {e}")

    # ---- GET ---------------------------------------------------------------
    def do_GET(self):
        self._dispatch(self._get)

    def _get(self, parts):
        if not parts:
            return self._static("index.html")
        if parts[0] == "static" and len(parts) >= 2:
            return self._static("/".join(parts[1:]))
        if parts == ["api", "operations"]:
            return self._json({"menus": MENUS,
                               "operations": [op.to_dict() for op in OPERATIONS.values()]})
        if parts == ["api", "state"]:
            return self._json(self._state())
        if parts == ["api", "functions"]:
            return self._json({"functions": summary_list()})
        if len(parts) == 3 and parts[:2] == ["api", "functions"]:
            entry = build_catalog().get(parts[2])
            if not entry:
                raise KeyError(f"Unknown function {parts[2]}")
            return self._json(entry)
        if (len(parts) == 6 and parts[:2] == ["api", "images"] and parts[3] == "steps"
                and parts[5] in ("display.png", "download.png")):
            doc = self.session.get(parts[2])
            step = doc.steps[doc.index(parts[4])]
            if parts[5] == "display.png":
                return self._send(200, step.display_png(), "image/png", cache=True)
            return self._send(200, step.download_png(), "image/png",
                              filename=f"{step.var}.png")
        raise KeyError("Not found")

    # ---- POST --------------------------------------------------------------
    def do_POST(self):
        self._dispatch(self._post)

    def _post(self, parts):
        s = self.session
        if parts == ["api", "images"]:
            name = unquote(self.headers.get("X-Filename") or "image")
            doc = s.add(name, self._body())
            return self._json(self._state({"opened": doc.id}))
        if len(parts) == 4 and parts[:2] == ["api", "images"] and parts[3] == "steps":
            body = self._json_body()
            step = s.add_step(parts[2], body.get("op", ""), body.get("params"),
                              body.get("after"))
            return self._json(self._state({"selected": step.id}))
        if len(parts) == 5 and parts[:2] == ["api", "images"] and parts[3] == "steps":
            body = self._json_body()
            s.update_step(parts[2], parts[4], body.get("params", {}))
            return self._json(self._state())
        raise KeyError("Not found")

    # ---- DELETE ------------------------------------------------------------
    def do_DELETE(self):
        self._dispatch(self._delete)

    def _delete(self, parts):
        s = self.session
        if parts == ["api", "images"]:
            s.clear()
        elif len(parts) == 3 and parts[:2] == ["api", "images"]:
            s.remove(parts[2])
        elif len(parts) == 4 and parts[:2] == ["api", "images"] and parts[3] == "steps":
            s.clear_steps(parts[2])
        elif len(parts) == 5 and parts[:2] == ["api", "images"] and parts[3] == "steps":
            s.delete_step(parts[2], parts[4])
        else:
            raise KeyError("Not found")
        return self._json(self._state())

    # ---- static files ------------------------------------------------------
    def _static(self, rel: str):
        path = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in path.parents or not path.is_file():
            raise KeyError("Not found")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        return self._send(200, path.read_bytes(), ctype)


def _free_port(preferred: int, host: str) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return sock.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port found")


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("Handler", (StudioHandler,), {"session": Session()})
    return ThreadingHTTPServer((host, _free_port(port, host)), handler)


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def launch(port: int = 8765, host: str = "127.0.0.1",
           open_browser: bool = True, block: bool | None = None):
    """Start OpenCV Studio.

    On a computer it opens a browser tab. In Google Colab it shows the studio
    inside the notebook. Returns the server object when not blocking.
    """
    colab = _in_colab()
    if block is None:
        block = not colab
    server = make_server(host, port)
    port = server.server_address[1]
    url = f"http://{host}:{port}/"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    if colab:
        from google.colab import output  # type: ignore
        output.serve_kernel_port_as_iframe(port, height=820)
    else:
        print(f"OpenCV Studio is running at {url}  (press Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)

    if not block:
        return server
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\nStopping OpenCV Studio.")
        server.shutdown()
    return None
