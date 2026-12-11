"""Functions menu: call *any* OpenCV function.

Hand-written operations (the other menus) have sliders and explanations. This
operation covers everything else: the user picks a function from the catalog
(built from OpenCV's own documentation strings) and types each argument as a
Python value, for example ``(5, 5)`` or ``cv2.THRESH_BINARY``.
"""

from __future__ import annotations

import re

import numpy as np

from ..catalog import build_catalog, resolve
from ..safe_eval import ExprError, names_used, safe_eval
from .base import OpError, Operation

# Return values with these names are preferred as the image to show.
PREFERRED = ("dst", "edges", "image", "img", "out", "mask", "labels", "result", "markers",
             "retval")


def _snake(name: str) -> str:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"\W+", "_", name).strip("_").lower() or "result"


def is_image(v) -> bool:
    if not isinstance(v, np.ndarray) or v.dtype == object or v.size == 0:
        return False
    if v.ndim == 2:
        return min(v.shape) > 1
    return v.ndim == 3 and v.shape[2] in (1, 3, 4) and min(v.shape[:2]) > 1


def describe(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    if isinstance(v, str):
        return repr(v if len(v) <= 60 else v[:57] + "...")
    if isinstance(v, np.ndarray):
        if v.size <= 9:
            return f"array {np.array2string(v, precision=4, separator=', ')}"
        return f"array of shape {v.shape}, {v.dtype}"
    if isinstance(v, (list, tuple)):
        inner = f" of {type(v[0]).__name__}" if len(v) else ""
        if len(v) <= 4 and all(isinstance(x, (int, float, np.number)) for x in v):
            return "(" + ", ".join(describe(x) for x in v) + ")"
        return f"{len(v)} items{inner}"
    if v is None:
        return "None"
    return type(v).__name__


def overload_of(params: dict) -> dict:
    entry = build_catalog().get(params.get("function") or "")
    if not entry:
        raise OpError("Choose a function first (Functions → Search all OpenCV functions…).")
    i = int(params.get("overload") or 0)
    return entry["overloads"][min(max(i, 0), len(entry["overloads"]) - 1)]


def _arguments(ov: dict, args: dict):
    """(name, text, required) for every argument the user can set, in order."""
    for a in ov["args"]:
        if a["output"]:
            continue
        yield a["name"], (args.get(a["name"]) or "").strip(), a["required"]


def _run_call(img, function, overload, args, show, context):
    ov = overload_of({"function": function, "overload": overload})
    fn = resolve(function)
    names = context.get("names", {})
    positional, keywords = [], {}
    for name, text, required in _arguments(ov, args):
        if name == ov["image_arg"] and not text:
            value = img.copy()                       # the input of this step
        elif not text:
            if required:
                raise OpError(f"Enter a value for '{name}'.")
            continue
        else:
            used = {n: names[n].copy() for n in names_used(text) if n in names}
            try:
                value = safe_eval(text, used)
            except ExprError as e:
                raise OpError(f"{name}: {e}") from None
        if required:
            positional.append(value)
        else:
            keywords[name] = value
    try:
        result = fn(*positional, **keywords)
    except TypeError as e:
        raise OpError(f"{function}: {e}") from None

    returns = ov["returns"]
    values = [] if not returns else ([result] if len(returns) == 1 else list(result))
    chosen = None
    if show and show != "auto":
        if show not in returns:
            raise OpError(f"{function} does not return '{show}'.")
        if not is_image(values[returns.index(show)]):
            raise OpError(f"'{show}' is not an image ({describe(values[returns.index(show)])}).")
        chosen = show
    else:
        candidates = [r for r in PREFERRED if r in returns] + returns
        for r in candidates:
            if is_image(values[returns.index(r)]):
                chosen = r
                break

    extra = {r: describe(v) for r, v in zip(returns, values) if r != chosen}
    extra["_shown"] = chosen
    extra["_kinds"] = {r: _kind(v) for r, v in zip(returns, values)}
    if chosen is None:
        extra["Shown"] = "no image result, so the input is shown"
        return img, extra
    out = values[returns.index(chosen)]
    if out.ndim == 3 and out.shape[2] == 1:
        out = out[:, :, 0]
        extra["_squeezed"] = True
    return out, extra


def _kind(v) -> str:
    if isinstance(v, np.ndarray):
        return "array"
    if isinstance(v, (list, tuple)):
        return "sequence"
    if isinstance(v, (int, float, str, bool, np.number)) or v is None:
        return "scalar"
    return "object"


def _code(s, d, p, info):
    ov = overload_of(p)
    function = p["function"]
    pos, kws = [], []
    for name, text, required in _arguments(ov, p.get("args", {})):
        if name == ov["image_arg"] and not text:
            text = f"{s}.copy()" if ov["in_place"] else s
        elif not text:
            continue
        if required:
            pos.append(text)
        else:
            kws.append(f"{name}={text}")
    call = f"{function}({', '.join(pos + kws)})"
    run_info = info.get("call", {})
    shown = run_info.get("_shown")
    kinds = run_info.get("_kinds", {})
    returns = ov["returns"]
    names = [d if r == shown else f"{d}_{_snake(r)}" for r in returns]
    lines = [call] if not returns else [f"{', '.join(names)} = {call}"]
    for r, n in zip(returns, names):
        if r == shown:
            continue
        kind = kinds.get(r, "scalar")
        if kind == "array":
            lines.append(f'print("{r}:", {n}.shape)')
        elif kind == "sequence":
            lines.append(f'print("{r}:", len({n}), "items")')
        else:
            lines.append(f'print("{r}:", {n})')
    if shown is None:
        lines.append(f"{d} = {s}  # no image result, so the input is passed on")
    elif run_info.get("_squeezed"):
        lines.append(f"{d} = {d}[:, :, 0]  # (h, w, 1) -> (h, w)")
    return "\n".join(lines)


class CallOperation(Operation):
    """An operation whose parameters come from the chosen function's signature."""

    def defaults(self, shape):
        return {"function": "", "overload": 0, "args": {}, "show": "auto"}

    def clean(self, values, shape):
        out = self.defaults(shape)
        function = str(values.get("function") or "")
        if function not in build_catalog():
            raise OpError(f"Unknown function: {function or '(none)'}")
        out["function"] = function
        n = len(build_catalog()[function]["overloads"])
        try:
            out["overload"] = min(max(int(values.get("overload") or 0), 0), n - 1)
        except (TypeError, ValueError):
            out["overload"] = 0
        ov = overload_of(out)
        allowed = {name for name, _, _ in _arguments(ov, {})}
        args = values.get("args") or {}
        out["args"] = {k: str(v)[:300].replace("\n", " ")
                       for k, v in args.items() if k in allowed and str(v).strip()}
        show = str(values.get("show") or "auto")
        out["show"] = show if show == "auto" or show in ov["returns"] else "auto"
        return out

    def limits(self, shape):
        return {}

    def var_name(self, params):
        return _snake((params.get("function") or "result").split(".")[-1])


CALL = CallOperation(
    id="call", title="OpenCV function", menu="Functions",
    function="any cv2 function",
    doc_url="https://docs.opencv.org/4.x/",
    summary="Calls any OpenCV function. Type each argument as a Python value; leave the "
            "image argument empty to use the result of the previous step.",
    params=[],
    code=_code,
    run=_run_call,
    wants_context=True,
)

OPERATIONS = [CALL]
