"""A catalog of every OpenCV function available in the installed version.

The Python bindings of OpenCV include a documentation string for each function,
starting with its signature, for example::

    GaussianBlur(src, ksize, sigmaX[, dst[, sigmaY[, borderType[, hint]]]]) -> dst
    .   @brief Blurs an image using a Gaussian filter.
    .   @param src input image; ...

This module reads those strings so the studio can offer *every* function
without writing a description for each one by hand.
"""

from __future__ import annotations

import inspect
import re
import types
from functools import lru_cache

import cv2

SIGNATURE = re.compile(r"^(?P<name>\w+)\((?P<args>.*)\)\s*->\s*(?P<ret>.*)$")

# Names of a first argument that is the input image.
IMAGE_ARGS = {"src", "image", "img", "src1", "_src", "grayImage", "gray", "frame", "input",
              "_image", "I", "inputImage", "_img"}

# Functions that must not be called from the studio: they open windows (and would
# block the server), read or write files on disk, or change global settings.
_DENY_PREFIXES = ("imshow", "imwrite", "imread", "imcount", "imdecodemulti", "namedwindow",
                  "waitkey", "pollkey", "destroy", "movewindow", "resizewindow", "setwindow",
                  "getwindow", "createtrackbar", "createbutton", "gettrackbar", "settrackbar",
                  "setmousecallback", "selectroi", "startwindowthread", "display",
                  "addtext", "fontqt", "setopenglcontext", "setopengldrawcallback",
                  "updatewindow", "read", "write", "load", "save", "set", "redirecterror",
                  "haveimage", "videoio", "samples", "registerlayer", "unregisterlayer",
                  "dumpall", "test", "imencodeanimation", "imreadanimation")
_DENY_MODULES = {"cv2.utils", "cv2.samples", "cv2.cuda", "cv2.gapi", "cv2.Error",
                 "cv2.mat_wrapper", "cv2.misc", "cv2.typing", "cv2.version", "cv2.data",
                 "cv2.load_config_py2", "cv2.load_config_py3", "cv2.config", "cv2.ogl",
                 "cv2.qt", "cv2.ipp", "cv2.ocl", "cv2.parallel", "cv2.videoio_registry",
                 "cv2.instr", "cv2.detail", "cv2.datasets", "cv2.viz3d"}


def _clean_doc(lines: list) -> str:
    out = []
    for ln in lines:
        ln = re.sub(r"^\.\s{0,3}", "", ln.rstrip())
        out.append(ln)
    return "\n".join(out).strip()


def _split_args(arg_text: str):
    cut = arg_text.find("[")
    required = arg_text if cut < 0 else arg_text[:cut]
    optional = "" if cut < 0 else arg_text[cut:]
    req = [a for a in re.findall(r"\w+", required)]
    opt = [a for a in re.findall(r"\w+", optional)]
    return req, opt


def _parse_params(doc: str) -> dict:
    params = {}
    current = None
    for line in doc.splitlines():
        m = re.match(r"\s*@param\s+(\w+)\s*(.*)", line)
        if m:
            current = m.group(1)
            params[current] = m.group(2).strip()
        elif current and line.strip() and not line.strip().startswith("@"):
            params[current] += " " + line.strip()
        else:
            current = None
    return {k: re.sub(r"\s+", " ", v)[:400] for k, v in params.items()}


def _brief(doc: str) -> str:
    m = re.search(r"@brief\s+(.*?)(?:\n\s*\n|\n\s*@|$)", doc, re.S)
    text = m.group(1) if m else doc.split("\n\n")[0]
    text = re.sub(r"@cite\s+\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:300]


def parse_docstring(qualname: str, doc: str) -> list:
    """Return the overloads of one function: signature, arguments, returns, help."""
    lines = (doc or "").splitlines()
    starts = [i for i, ln in enumerate(lines) if SIGNATURE.match(ln.strip())]
    overloads = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        m = SIGNATURE.match(lines[start].strip())
        body = _clean_doc(lines[start + 1:end])
        req, opt = _split_args(m.group("args"))
        ret_text = m.group("ret").strip()
        returns = [] if ret_text in ("None", "") else [r.strip() for r in ret_text.split(",")]
        param_help = _parse_params(body)
        args = []
        for name in req + opt:
            args.append({
                "name": name,
                "required": name in req,
                # Optional arguments that are also returned are output buffers (dst, ...).
                "output": name in returns and name not in req,
                "help": param_help.get(name, ""),
            })
        first = req[0] if req else ""
        overloads.append({
            "signature": f"{qualname}({m.group('args')}) -> {ret_text}",
            "args": args,
            "returns": returns,
            "image_arg": first if first in IMAGE_ARGS else None,
            "in_place": bool(first) and first in returns and first in req,
            "brief": _brief(body),
            "doc": body[:4000],
        })
    return overloads


def _denied(module_name: str, name: str) -> bool:
    if module_name in _DENY_MODULES:
        return True
    return name.lower().startswith(_DENY_PREFIXES)


@lru_cache(maxsize=1)
def build_catalog() -> dict:
    """Map 'cv2.GaussianBlur' / 'cv2.fisheye.undistortImage' -> entry."""
    catalog = {}
    seen_modules = set()
    queue = [cv2]
    while queue:
        mod = queue.pop()
        if mod.__name__ in seen_modules:
            continue
        seen_modules.add(mod.__name__)
        for name in dir(mod):
            if name.startswith("_"):
                continue
            try:
                obj = getattr(mod, name)
            except Exception:  # noqa: BLE001 - some attributes fail on access
                continue
            if isinstance(obj, types.ModuleType):
                if obj.__name__.startswith("cv2.") and obj.__name__ not in _DENY_MODULES:
                    queue.append(obj)
                continue
            if inspect.isclass(obj) or not callable(obj) or _denied(mod.__name__, name):
                continue
            qualname = f"{mod.__name__}.{name}"
            overloads = parse_docstring(qualname, getattr(obj, "__doc__", "") or "")
            if not overloads:
                continue
            catalog[qualname] = {
                "name": qualname,
                "module": mod.__name__,
                "overloads": overloads,
                "brief": overloads[0]["brief"],
                "takes_image": any(o["image_arg"] for o in overloads),
            }
    return dict(sorted(catalog.items(), key=lambda kv: kv[0].lower()))


def resolve(qualname: str):
    """Return the Python function for 'cv2.xxx' or 'cv2.module.xxx' (catalog entries only)."""
    if qualname not in build_catalog():
        raise KeyError(f"{qualname} is not available in the studio")
    obj = cv2
    for part in qualname.split(".")[1:]:
        obj = getattr(obj, part)
    return obj


def summary_list() -> list:
    return [{"name": e["name"], "brief": e["brief"], "takes_image": e["takes_image"],
             "signature": e["overloads"][0]["signature"]}
            for e in build_catalog().values()]
