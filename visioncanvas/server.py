"""A small HTTP server (Python standard library only) that serves the studio
interface and a JSON API.

API
---
GET    /api/operations                          menus and operation specs
GET    /api/state?display=imshow                open images, their steps, generated code
GET    /api/functions                           every OpenCV function (name, signature, brief)
GET    /api/functions/<name>                    one function with its arguments and documentation
GET    /api/formats                             image formats OpenCV can write here
GET    /api/images/<id>/steps/<sid>/save?format=jpg&quality=90   one result as a file
GET    /api/save-all?format=png&scope=final|steps&image=<id>     a ZIP of results + the code
GET    /api/plugins                             custom function files, folder and template
GET    /api/plugins/<file>                      the source of an editable custom function file
POST   /api/plugins                             save {"name", "source"} and reload
DELETE /api/plugins/<file>                      delete a custom function file and reload
POST   /api/plugins/reload                      reload all custom function files

Every /api request except display.png must carry the session token (header
X-Studio-Token or query parameter t). The token is written into the page the
studio serves, so other websites cannot send commands to the studio.
POST   /api/images                              open an image (raw bytes; X-Filename header)
DELETE /api/images                              close all images
DELETE /api/images/<id>                         close one image
POST   /api/images/<id>/steps                   add a step {"op", "params"?, "after"?}
DELETE /api/images/<id>/steps                   remove all steps except reading the image
POST   /api/images/<id>/steps/<sid>             change parameters {"params": {...}}
POST   /api/images/<id>/steps/<sid>/code        replace the step by edited code {"code", "output"}
POST   /api/images/<id>/steps/<sid>/move        move a step {"to": index}
POST   /api/undo, /api/redo                     undo / redo the last change
DELETE /api/images/<id>/steps/<sid>             delete a step
GET    /api/images/<id>/steps/<sid>/display.png the step's result for the viewer
GET    /api/images/<id>/steps/<sid>/download.png the step's result as a file
"""

from __future__ import annotations

import json
import mimetypes
import secrets
import socket
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2

from . import __version__, export, plugins
from .catalog import build_catalog, summary_list
from .codegen import generate_script
from .operations import MENUS, OPERATIONS, OpError, pycode
from .session import Session, sanitize

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD = 300 * 1024 * 1024  # 300 MB


class StudioHandler(BaseHTTPRequestHandler):
    session: Session  # set on the subclass created by make_server()
    token: str = ""
    allowed_hosts: set = set()  # empty = do not check the Host header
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
                "history": self.session.history(),
            }
        if extra:
            state.update(extra)
        return state

    def _route(self):
        url = urlparse(self.path)
        return [unquote(p) for p in url.path.split("/") if p]

    def _authorized(self, parts) -> bool:
        host = (self.headers.get("Host") or "").lower()
        if self.allowed_hosts and host not in self.allowed_hosts:
            return False  # protects against DNS rebinding
        if not parts or parts[0] != "api":
            return True
        if len(parts) == 6 and parts[5] == "display.png":
            return True   # images shown with <img>; ids are random and unguessable
        query = parse_qs(urlparse(self.path).query)
        given = self.headers.get("X-Studio-Token") or (query.get("t") or [""])[0]
        return secrets.compare_digest(given, self.token)

    def _dispatch(self, handler):
        try:
            parts = self._route()
            if not self._authorized(parts):
                return self._error(403, "Forbidden: open the studio from the address it printed.")
            handler(parts)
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
        if parts == ["favicon.ico"]:
            return self._static("favicon.ico")
        if parts[0] == "static" and len(parts) >= 2:
            return self._static("/".join(parts[1:]))
        if parts == ["api", "operations"]:
            return self._json({"menus": MENUS,
                               "operations": [op.to_dict() for op in OPERATIONS.values()],
                               "allow_code": pycode.SETTINGS["allow_code"]})
        if parts == ["api", "state"]:
            return self._json(self._state())
        if parts == ["api", "formats"]:
            return self._json({"formats": export.formats()})
        if parts == ["api", "plugins"]:
            return self._json(self._plugins_state())
        if len(parts) == 3 and parts[:2] == ["api", "plugins"]:
            return self._json({"name": parts[2], "source": plugins.read_file(parts[2])})
        if parts == ["api", "save-all"]:
            return self._save_all()
        if parts == ["api", "functions"]:
            return self._json({"functions": summary_list()})
        if len(parts) == 3 and parts[:2] == ["api", "functions"]:
            entry = build_catalog().get(parts[2])
            if not entry:
                raise KeyError(f"Unknown function {parts[2]}")
            return self._json(entry)
        if (len(parts) == 6 and parts[:2] == ["api", "images"] and parts[3] == "steps"
                and parts[5] in ("display.png", "save")):
            doc = self.session.get(parts[2])
            step = doc.steps[doc.index(parts[4])]
            if parts[5] == "display.png":
                return self._send(200, step.display_png(), "image/png", cache=True)
            if step.output is None:
                raise OpError("This step has no result to save.")
            ext, quality = self._format_args()
            data = export.encode(step.output, ext, quality)
            return self._send(200, data, "application/octet-stream",
                              filename=f"{step.var}.{ext}")
        raise KeyError("Not found")

    # ---- POST --------------------------------------------------------------
    def do_POST(self):
        self._dispatch(self._post)

    def _post(self, parts):
        s = self.session
        if parts == ["api", "plugins"]:
            self._require_code()
            body = self._json_body()
            pf = plugins.save_file(str(body.get("name", "")), str(body.get("source", "")))
            self.session.recompute_all()
            return self._json({**self._plugins_state(), "saved": pf.path.name,
                               "error": pf.error, **self._state()})
        if parts in (["api", "undo"], ["api", "redo"]):
            label = s.undo() if parts[1] == "undo" else s.redo()
            return self._json(self._state({"done": label}))
        if (len(parts) == 6 and parts[:2] == ["api", "images"] and parts[3] == "steps"
                and parts[5] == "move"):
            s.move_step(parts[2], parts[4], int(self._json_body().get("to", 1)))
            return self._json(self._state())
        if parts == ["api", "plugins", "reload"]:
            plugins.load_all()
            self.session.recompute_all()
            return self._json({**self._plugins_state(), **self._state()})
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
        if (len(parts) == 6 and parts[:2] == ["api", "images"] and parts[3] == "steps"
                and parts[5] == "code"):
            self._require_code()
            body = self._json_body()
            s.set_step_code(parts[2], parts[4], str(body.get("code", "")),
                            str(body.get("output", "")))
            return self._json(self._state())
        raise KeyError("Not found")

    # ---- DELETE ------------------------------------------------------------
    def do_DELETE(self):
        self._dispatch(self._delete)

    def _delete(self, parts):
        s = self.session
        if len(parts) == 3 and parts[:2] == ["api", "plugins"]:
            self._require_code()
            plugins.delete_file(parts[2])
            s.recompute_all()
            return self._json({**self._plugins_state(), **self._state()})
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

    def _require_code(self):
        if not pycode.SETTINGS["allow_code"]:
            raise OpError("Editing code is turned off (the studio was started with --no-code).")

    # ---- saving ---------------------------------------------------------------
    def _format_args(self):
        query = parse_qs(urlparse(self.path).query)
        ext = (query.get("format") or ["png"])[0].lower().lstrip(".")
        q = (query.get("quality") or [""])[0]
        return ext, (int(q) if q.lstrip("-").isdigit() else None)

    def _save_all(self):
        query = parse_qs(urlparse(self.path).query)
        scope = (query.get("scope") or ["final"])[0]
        image_id = (query.get("image") or [""])[0]
        ext, quality = self._format_args()
        files = {}
        with self.session.lock:
            docs = self.session.ordered_docs()
            if scope == "steps":
                doc = self.session.get(image_id)
                for i, st in enumerate(doc.steps):
                    if st.output is not None:
                        files[f"{i:02d}_{st.var}.{ext}"] = export.encode(st.output, ext, quality)
                zip_name = f"{doc.var}_steps.zip"
            else:
                for doc in docs:
                    last = next((st for st in reversed(doc.steps) if st.output is not None), None)
                    if last is not None:
                        stem = sanitize(Path(doc.filename).stem)
                        files[f"{stem}_result.{ext}"] = export.encode(last.output, ext, quality)
                zip_name = "visioncanvas_results.zip"
            code, _ = generate_script(docs, "imshow")
        files["visioncanvas_code.py"] = code.encode()
        return self._send(200, export.zip_files(files), "application/zip", filename=zip_name)

    def _plugins_state(self) -> dict:
        return {
            "plugins": {"folder": str(plugins.DEFAULT_DIR), "files": plugins.list_files(),
                        "template": plugins.TEMPLATE},
            "menus": MENUS,
            "operations": [op.to_dict() for op in OPERATIONS.values()],
            "allow_code": pycode.SETTINGS["allow_code"],
        }

    # ---- static files ------------------------------------------------------
    def _static(self, rel: str):
        path = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in path.parents or not path.is_file():
            raise KeyError("Not found")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".svg":
            ctype = "image/svg+xml"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        body = path.read_bytes()
        if path.name == "index.html":
            body = body.replace(b"{{STUDIO_TOKEN}}", self.token.encode())
        return self._send(200, body, ctype, cache=path.suffix in (".svg", ".ico"))


def _free_port(preferred: int, host: str) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return sock.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port found")


def make_server(host: str = "127.0.0.1", port: int = 8765,
                check_host: bool = True) -> ThreadingHTTPServer:
    port = _free_port(port, host)
    hosts = set()
    if check_host and host in ("127.0.0.1", "localhost"):
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    handler = type("Handler", (StudioHandler,), {
        "session": Session(), "token": secrets.token_urlsafe(24), "allowed_hosts": hosts})
    return ThreadingHTTPServer((host, port), handler)


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def launch(port: int = 8765, host: str = "127.0.0.1",
           open_browser: bool = True, block: bool | None = None, plugin_dirs=(),
           allow_code: bool = True):
    """Start VisionCanvas.

    On a computer it opens a browser tab. In Google Colab it shows the studio
    inside the notebook. ``plugin_dirs`` are extra folders with custom functions
    (the folder ~/.visioncanvas/plugins is always used). ``allow_code=False``
    turns off Python code steps and editing custom functions in the browser.
    Returns the server object when not blocking.
    """
    pycode.SETTINGS["allow_code"] = allow_code
    try:
        cv2.setLogLevel(2)  # only OpenCV errors in the console, not its warnings
    except (AttributeError, cv2.error):
        pass
    colab = _in_colab()
    if block is None:
        block = not colab
    plugins.EXTRA_DIRS[:] = [Path(d).expanduser().resolve() for d in plugin_dirs]
    copied = plugins.migrate_old_folder()
    if copied:
        print(f"Copied {len(copied)} custom function file(s) from {plugins.OLD_DIR} "
              f"to {plugins.DEFAULT_DIR}.")
    plugins.load_all()
    for pf in plugins.FILES.values():
        if pf.error:
            print(f"Custom function file {pf.path}: {pf.error.splitlines()[-1]}")
    server = make_server(host, port, check_host=not colab)
    port = server.server_address[1]
    url = f"http://{host}:{port}/"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    if colab:
        from google.colab import output  # type: ignore
        output.serve_kernel_port_as_iframe(port, height=820)
    else:
        print(f"VisionCanvas is running at {url}  (press Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)

    if not block:
        return server
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\nStopping VisionCanvas.")
        server.shutdown()
    return None
