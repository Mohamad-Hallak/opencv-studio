"""Custom functions: add your own operations without changing the studio.

Write a normal Python function that takes an image and returns an image, and
decorate it with ``@custom_operation``. Put the file in the plugins folder
(``~/.visioncanvas/plugins`` by default, or a folder given with ``--plugins``),
or write it in the studio with *Functions → Custom functions → New*.

    import cv2
    from visioncanvas import Param, custom_operation

    @custom_operation(
        title="Posterize",
        menu="Custom",
        icon="palette",
        summary="Reduces the number of brightness levels.",
        params=[Param("levels", "Levels", "int", 4, min=2, max=32)],
    )
    def posterize(img, levels):
        step = 256 // levels
        return (img // step) * step

The function receives the input image first, then one keyword argument per
parameter. It returns the result image, or ``(image, {"Label": value})`` to
also show values in the Result panel. Raise ``ValueError("message")`` to show a
message to the user, e.g. when the input has the wrong number of channels.

The exported Python script contains the plugin file's code (without the
decorators), so it runs without VisionCanvas installed.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .icons import DEFAULT_ICON, all_icon_names
from .operations import OPERATIONS, register, unregister
from .operations.base import OpError, Operation, Param, color_code, num

DEFAULT_DIR = Path.home() / ".visioncanvas" / "plugins"
OLD_DIR = Path.home() / ".opencv_studio" / "plugins"      # folder used before the rename (v0.5)
OWN_PACKAGES = ("visioncanvas", "opencv_studio")          # imports removed from exported code
FILENAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60}\.py$")

_pending: list = []          # operations created while a plugin file is being imported
FILES: dict = {}             # path -> PluginFile
EXTRA_DIRS: list = []        # read-only folders given with --plugins


@dataclass
class PluginFile:
    path: Path
    editable: bool
    op_ids: list = field(default_factory=list)
    error: str | None = None
    imports: list = field(default_factory=list)   # import lines for the generated script
    body: str = ""                                # the file without decorators and studio imports


def custom_operation(title: str, params=(), menu: str = "Custom", icon: str = DEFAULT_ICON,
                     summary: str = "", out_name: str | None = None, doc_url: str = ""):
    """Turn a function ``f(img, **params) -> image`` into a studio operation."""
    def decorate(func):
        name = func.__name__
        params_list = list(params)

        def run(img, **values):
            args = {k: (tuple(v) if isinstance(v, list) else v) for k, v in values.items()}
            try:
                result = func(img, **args)
            except OpError:
                raise
            except Exception as e:  # noqa: BLE001 - show the plugin's message
                raise OpError(f"{title}: {e}") from None
            returns_pair = isinstance(result, tuple)
            out, extra = result if returns_pair else (result, {})
            if not isinstance(out, np.ndarray):
                raise OpError(f"{title} must return an image (a NumPy array), "
                              f"not {type(out).__name__}.")
            return out, {**dict(extra), "_pair": returns_pair}

        def code(s, d, p, info):
            args = [s] + [f"{prm.name}={_literal(prm, p[prm.name])}" for prm in params_list]
            call = f"{name}({', '.join(args)})"
            if info.get("call", {}).get("_pair"):
                return f"{d}, {d}_info = {call}\nprint({d}_info)"
            return f"{d} = {call}"

        op = Operation(
            id=f"custom_{name}", title=title, menu=menu, function=f"{name}() — custom",
            doc_url=doc_url, summary=summary or (func.__doc__ or "").strip().split("\n")[0],
            params=params_list, code=code, run=run, out_name=out_name or f"{name}_result",
            icon=icon if icon in all_icon_names() else DEFAULT_ICON,
        )
        op.plugin_function = name
        _pending.append(op)
        func.studio_operation = op
        return func
    return decorate


def _literal(param: Param, value) -> str:
    if param.type == "color":
        return color_code(value)
    if param.type == "image":
        return str(value)                 # the variable name of the other image
    if param.type in ("choice", "text"):
        return repr(str(value))
    if param.type == "bool":
        return repr(bool(value))
    return num(value)


# ----------------------------------------------------------------- source for the script
def _script_parts(source: str):
    """Split a plugin file into (import lines, code without decorators/studio imports)."""
    tree = ast.parse(source)
    lines = source.splitlines()
    drop = set()
    imports = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            text = ast.get_source_segment(source, node) or ""
            module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if (module or "").split(".")[0] not in OWN_PACKAGES:
                imports.append(text)
            drop.update(range(node.lineno - 1, node.end_lineno))
        elif (isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)
              and isinstance(node.value.value, str) and node is tree.body[0]):
            drop.update(range(node.lineno - 1, node.end_lineno))   # module docstring
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if getattr(target, "id", getattr(target, "attr", "")) == "custom_operation":
                    drop.update(range(dec.lineno - 1, dec.end_lineno))
    body = "\n".join(ln for i, ln in enumerate(lines) if i not in drop)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return imports, body


# ----------------------------------------------------------------- loading
def plugin_dirs() -> list:
    return [DEFAULT_DIR, *EXTRA_DIRS]


def unload_all() -> None:
    for pf in FILES.values():
        for op_id in pf.op_ids:
            unregister(op_id)
    FILES.clear()


def migrate_old_folder() -> list:
    """Copy custom functions from the pre-rename folder (~/.opencv_studio/plugins) once.

    The copies import from ``visioncanvas``; the old folder is left untouched.
    """
    if DEFAULT_DIR.exists() or not OLD_DIR.is_dir():
        return []
    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in sorted(OLD_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"\bopencv_studio\b", "visioncanvas", text)
        (DEFAULT_DIR / path.name).write_text(text, encoding="utf-8")
        copied.append(path.name)
    return copied


def _allow_old_imports() -> None:
    """Let plugin files written for v0.5 (``from opencv_studio import ...``) still load."""
    sys.modules.setdefault("opencv_studio", sys.modules[__package__])


def load_all() -> None:
    unload_all()
    for folder in plugin_dirs():
        if folder.is_dir():
            for path in sorted(folder.glob("*.py")):
                load_file(path, editable=(folder == DEFAULT_DIR))


def load_file(path: Path, editable: bool = False) -> PluginFile:
    pf = PluginFile(path=path, editable=editable)
    FILES[str(path)] = pf
    _pending.clear()
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(f"visioncanvas_plugin_{digest}", path)
    try:
        source = path.read_text(encoding="utf-8")
        pf.imports, pf.body = _script_parts(source)
        _allow_old_imports()
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:  # noqa: BLE001 - report any problem in the file
        pf.error = _short_traceback(path)
        _pending.clear()
        return pf
    ops = list(_pending)
    _pending.clear()
    if not ops:
        pf.error = "No function in this file uses @custom_operation."
    for op in ops:
        if op.id in OPERATIONS:
            pf.error = (f"{op.plugin_function}() is defined twice (another file or a built-in "
                        f"operation uses the same name).")
            continue
        op.plugin_file = str(path)
        register(op)
        pf.op_ids.append(op.id)
    return pf


def _short_traceback(path: Path) -> str:
    lines = traceback.format_exc().strip().splitlines()
    keep = [ln for ln in lines if str(path) in ln or not ln.startswith("  File")]
    text = "\n".join(keep[-6:])
    return text.replace(str(path), path.name)


def plugin_file_for(op) -> PluginFile | None:
    return FILES.get(getattr(op, "plugin_file", None) or "")


# ----------------------------------------------------------------- editing in the studio
def list_files() -> list:
    return [{
        "name": pf.path.name,
        "folder": str(pf.path.parent),
        "editable": pf.editable,
        "error": pf.error,
        "functions": [OPERATIONS[i].title for i in pf.op_ids if i in OPERATIONS],
    } for pf in FILES.values()]


def read_file(name: str) -> str:
    return _editable_path(name).read_text(encoding="utf-8")


def save_file(name: str, source: str) -> PluginFile:
    path = _editable_path(name)
    if len(source) > 200_000:
        raise OpError("The file is too large.")
    try:
        compile(source, name, "exec")
    except SyntaxError as e:
        raise OpError(f"Syntax error on line {e.lineno}: {e.msg}") from None
    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    load_all()
    return FILES[str(path)]


def delete_file(name: str) -> None:
    path = _editable_path(name)
    if path.exists():
        path.unlink()
    load_all()


def _editable_path(name: str) -> Path:
    if not FILENAME.match(name or ""):
        raise OpError("Use a file name like my_functions.py (letters, digits and _ only).")
    return DEFAULT_DIR / name


TEMPLATE = '''"""My custom functions for VisionCanvas.

Every function decorated with @custom_operation appears in the menu given by
`menu`. It receives the input image (a NumPy array) and one keyword argument
per parameter, and returns the result image. Return (image, {"Label": value})
to also show values in the Result panel; raise ValueError("...") to show a
message to the user.

Parameter types: "int", "float", "bool", "choice", "text", "color" (B, G, R)
and "image" (a second image).
"""
import cv2
import numpy as np

from visioncanvas import Choice, Param, custom_operation


@custom_operation(
    title="Sepia tone",
    menu="Custom",
    icon="color-filter",
    summary="Gives the photo a warm brown tone, like an old photograph.",
    params=[Param("strength", "Strength", "float", 1.0, min=0, max=1, step=0.05,
                  help="0 keeps the original colours, 1 is full sepia.")],
)
def sepia(img, strength):
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Sepia needs a colour (BGR) image.")
    kernel = np.array([[0.131, 0.534, 0.272],    # new B from (B, G, R)
                       [0.168, 0.686, 0.349],    # new G
                       [0.189, 0.769, 0.393]])   # new R
    toned = cv2.transform(img, kernel)
    return cv2.addWeighted(img, 1 - strength, toned, strength, 0)
'''
