"""Building blocks for describing an OpenCV operation.

An ``Operation`` describes one function of the studio completely:

* where it appears in the menus,
* its parameters (type, range, default, help text),
* the Python code it generates (``code``),
* the function that actually runs it (``run``),
* optional checks on the input image (``needs``).

The browser builds menus and parameter panels from these descriptions, so a
contributor adds a new function by writing one ``Operation`` and nothing else.
The test suite checks automatically that the generated code gives exactly the
same result as ``run``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import cv2
import numpy as np


class OpError(ValueError):
    """A problem the user can fix (wrong input type, invalid value...)."""


# ----------------------------------------------------------------- helpers
def channels(img: np.ndarray) -> int:
    return 1 if img.ndim == 2 else img.shape[2]


GRAY_HINT = "Add Color → Convert colour space (COLOR_BGR2GRAY) before this step."
BINARY_HINT = ("Add Color → Convert colour space (COLOR_BGR2GRAY) and then a "
               "Threshold or Canny step before this one.")


def require_channels(img: np.ndarray, allowed: tuple, what: str, hint: str = "") -> None:
    ch = channels(img)
    if ch not in allowed:
        need = " or ".join(str(a) for a in allowed)
        raise OpError(f"{what} needs an image with {need} channel(s), but this "
                      f"image has {ch}. {hint}".strip())


def require_uint8(img: np.ndarray, what: str) -> None:
    if img.dtype != np.uint8:
        raise OpError(f"{what} needs an 8-bit image (uint8), but this image is "
                      f"{img.dtype}. Re-open it with IMREAD_COLOR or IMREAD_GRAYSCALE.")


def num(v) -> str:
    """Format a number as a Python literal."""
    return repr(v)


def _parse_color(value) -> list:
    """Accept [b, g, r] or '#rrggbb' and return [b, g, r] (OpenCV order)."""
    if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value.strip()):
        v = value.strip()
        r, g, b = int(v[1:3], 16), int(v[3:5], 16), int(v[5:7], 16)
        return [b, g, r]
    try:
        b, g, r = (int(round(float(x))) for x in value)
    except (TypeError, ValueError):
        raise OpError("A colour must be '#rrggbb' or [B, G, R]") from None
    return [min(255, max(0, c)) for c in (b, g, r)]


def color_code(c) -> str:
    return f"({c[0]}, {c[1]}, {c[2]})"


# ----------------------------------------------------------------- parameters
@dataclass
class Choice:
    value: str
    label: str
    help: str = ""


Ref = Union[int, float, str, Callable[[tuple], Any], None]


def _resolve(ref: Ref, shape: tuple):
    if callable(ref):
        return ref(shape)
    if ref == "width":
        return int(shape[1])
    if ref == "height":
        return int(shape[0])
    return ref


@dataclass
class Param:
    name: str
    label: str
    type: str  # "int", "float", "bool", "choice", "color", "text" or "image"
    default: Ref
    help: str = ""
    min: Ref = None
    max: Ref = None
    step: float = 1
    odd: bool = False
    choices: list = field(default_factory=list)
    # For "image" parameters: which image to use by default.
    # "other_image" = the latest result of another open image (else the first step);
    # "first_step" = the image read in step 0 of the same pipeline.
    prefer: str = "other_image"

    def limits(self, shape: tuple) -> dict:
        return {"min": _resolve(self.min, shape), "max": _resolve(self.max, shape)}

    def clean(self, value, shape: tuple):
        lim = self.limits(shape)
        lo, hi = lim["min"], lim["max"]
        if self.type == "choice":
            value = str(value)
            if value not in {c.value for c in self.choices}:
                raise OpError(f"{value!r} is not a valid value for {self.label}")
            return value
        if self.type == "bool":
            return bool(value)
        if self.type == "image":
            return None if value in (None, "") else str(value)
        if self.type == "text":
            text = "".join(ch for ch in str(value) if ch.isprintable())[:200]
            return text
        if self.type == "color":
            return _parse_color(value)
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise OpError(f"{self.label} must be a number") from None
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
        if self.type == "int":
            value = int(round(value))
            if self.odd and value % 2 == 0:
                value = value + 1 if (hi is None or value + 1 <= hi) else value - 1
            return value
        return float(round(value, 4))

    def to_dict(self) -> dict:
        return {
            "name": self.name, "label": self.label, "type": self.type,
            "help": self.help, "step": self.step, "odd": self.odd, "prefer": self.prefer,
            "choices": [c.__dict__ for c in self.choices],
        }


# ----------------------------------------------------------------- operations
CodeFn = Callable[[str, str, dict, dict], str]


@dataclass
class Operation:
    id: str
    title: str
    menu: str
    function: str                      # e.g. "cv2.GaussianBlur", shown in the UI
    doc_url: str
    summary: str
    params: list
    code: CodeFn                       # (src, dst, params, input_info) -> Python code
    run: Callable[..., Any]            # (image, **params) -> image or (image, extra)
    out_name: Union[str, Callable[[dict], str]] = "result"
    imports: tuple = ()                # e.g. ("numpy",)
    needs: Optional[Callable[[np.ndarray, dict], None]] = None
    channel_names: Optional[Callable[[dict], list]] = None
    separator: bool = False            # draw a line above this item in the menu
    wants_context: bool = False        # run() also receives context= (earlier results)
    icon: str = ""                     # Tabler icon name (see opencv_studio/icons.py)

    # -- parameters --------------------------------------------------------
    def defaults(self, shape: tuple) -> dict:
        return {p.name: p.clean(_resolve(p.default, shape), shape) for p in self.params}

    def clean(self, values: dict, shape: tuple) -> dict:
        out = self.defaults(shape)
        for p in self.params:
            if p.name in values:
                out[p.name] = p.clean(values[p.name], shape)
        return out

    def limits(self, shape: tuple) -> dict:
        return {p.name: p.limits(shape) for p in self.params}

    def var_name(self, params: dict) -> str:
        return self.out_name(params) if callable(self.out_name) else self.out_name

    # -- execution ----------------------------------------------------------
    def execute(self, img: np.ndarray, params: dict, context: Optional[dict] = None):
        if self.needs:
            self.needs(img, params)
        try:
            if self.wants_context:
                result = self.run(img, context=context or {}, **params)
            else:
                result = self.run(img, **params)
        except cv2.error as e:
            lines = [ln for ln in str(e).strip().splitlines() if ln.strip()]
            raise OpError("OpenCV error: " + (lines[-1] if lines else str(e))) from None
        except OpError:
            raise
        except Exception as e:  # noqa: BLE001 - show the problem instead of crashing
            raise OpError(f"Unexpected error in {self.title}: {type(e).__name__}: {e}") from None
        if isinstance(result, tuple):
            out, extra = result
        else:
            out, extra = result, {}
        if out is None or out.size == 0:
            raise OpError("The result is empty. Try different parameter values.")
        return out, extra

    def to_dict(self) -> dict:
        return {
            "id": self.id, "title": self.title, "menu": self.menu,
            "function": self.function, "doc_url": self.doc_url,
            "summary": self.summary, "separator": self.separator, "icon": self.icon,
            "custom": getattr(self, "plugin_file", None) is not None,
            "params": [p.to_dict() for p in self.params],
        }
