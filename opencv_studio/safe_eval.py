"""Safe evaluation of the argument values typed into the "any OpenCV function" tool.

Users type Python expressions such as ``(5, 5)``, ``cv2.THRESH_BINARY + cv2.THRESH_OTSU``,
``np.pi / 180`` or ``np.ones((3, 3), np.uint8)``. Running them with ``eval`` would
allow any Python code, so this module evaluates a small, safe subset instead:

* numbers, strings, True/False/None, tuples and lists
* arithmetic (+ - * / // % and |, &, unary minus)
* constants ``cv2.NAME`` and ``np.pi`` / ``np.e`` / NumPy dtypes
* a few NumPy constructors (``np.array``, ``np.ones``, ``np.zeros``, ``np.eye``,
  ``np.float32``, ``np.uint8``, ...) with a size limit
* names of images from earlier steps (given in ``names``)

Anything else raises ``ExprError`` with a short explanation.
"""

from __future__ import annotations

import ast
import operator

import cv2
import numpy as np


class ExprError(ValueError):
    pass


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.BitOr: operator.or_, ast.BitAnd: operator.and_,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}

_NP_CONSTANTS = {"pi": np.pi, "e": np.e, "inf": np.inf}
_NP_DTYPES = {name: getattr(np, name) for name in
              ("uint8", "int8", "uint16", "int16", "int32", "float32", "float64", "intp")}
_NP_FUNCS = {"array", "ones", "zeros", "eye", "full", "float32", "float64", "uint8",
             "int32", "uint16"}
MAX_ELEMENTS = 4_000_000
MAX_LENGTH = 300


def _size_ok(value) -> None:
    if isinstance(value, np.ndarray) and value.size > MAX_ELEMENTS:
        raise ExprError("That array is too large.")


def safe_eval(text: str, names: dict | None = None):
    names = names or {}
    text = (text or "").strip()
    if not text:
        raise ExprError("Empty value")
    if len(text) > MAX_LENGTH:
        raise ExprError(f"Values are limited to {MAX_LENGTH} characters.")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ExprError(f"Not a valid Python value: {text}") from None
    return _eval(tree.body, names)


def _eval(node, names):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool, type(None))):
            return node.value
        raise ExprError("Unsupported constant")
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_eval(e, names) for e in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand, names))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left, names), _eval(node.right, names)
        if isinstance(node.op, ast.Mult) and (isinstance(left, (str, list, tuple)) or
                                              isinstance(right, (str, list, tuple))):
            raise ExprError("Repeating sequences with * is not supported.")
        result = _BINOPS[type(node.op)](left, right)
        _size_ok(result)
        return result
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise ExprError(f"Unknown name '{node.id}'. You can use the variables of earlier "
                        f"steps: {', '.join(sorted(names)) or 'none'}.")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        module, attr = node.value.id, node.attr
        if module == "cv2":
            value = getattr(cv2, attr, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return value
            raise ExprError(f"cv2.{attr} is not an OpenCV constant.")
        if module == "np":
            if attr in _NP_CONSTANTS:
                return _NP_CONSTANTS[attr]
            if attr in _NP_DTYPES:
                return _NP_DTYPES[attr]
            raise ExprError(f"np.{attr} is not allowed here.")
        raise ExprError(f"Only cv2.* and np.* names are allowed, not {module}.{attr}.")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "np" \
            and node.func.attr in _NP_FUNCS:
        args = [_eval(a, names) for a in node.args]
        kwargs = {}
        for kw in node.keywords:
            if kw.arg != "dtype":
                raise ExprError("Only the dtype= keyword is allowed in NumPy calls.")
            kwargs["dtype"] = _eval(kw.value, names)
        if node.func.attr in ("ones", "zeros", "full", "eye") and args:
            shape = args[0] if isinstance(args[0], (tuple, list)) else (args[0],)
            if int(np.prod([int(s) for s in shape])) > MAX_ELEMENTS:
                raise ExprError("That array is too large.")
        try:
            result = getattr(np, node.func.attr)(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - report NumPy's message
            raise ExprError(f"np.{node.func.attr}: {e}") from None
        _size_ok(result)
        return result
    raise ExprError("Only numbers, tuples, lists, strings, cv2/np constants, simple "
                    "arithmetic and np.array(...) are allowed.")


def names_used(text: str) -> set:
    """Plain names (not cv2/np) used in an expression, e.g. earlier step variables."""
    try:
        tree = ast.parse(text or "", mode="eval")
    except SyntaxError:
        return set()
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in ("cv2", "np"):
            used.add(node.id)
    return used
