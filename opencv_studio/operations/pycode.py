"""Python code steps: run code the user wrote or edited.

A code step runs its code with ``cv2``, ``np`` and the results of the earlier
steps (by their variable names) available. After the code runs, the variable
named in ``output`` must hold the result image. The code is copied unchanged
into the exported script, so the studio and the script always agree.

Code steps run Python on the computer where the studio runs. They are only
reachable from the studio's own page (see the token in server.py) and can be
turned off with ``opencv-studio --no-code``.
"""

from __future__ import annotations

import io
import keyword
import traceback
from contextlib import redirect_stdout

import cv2
import numpy as np

from .base import OpError, Operation

SETTINGS = {"allow_code": True}
_PROTECTED = {"cv2", "np"}


def valid_output(name: str) -> str:
    name = (name or "").strip()
    if not name.isidentifier() or keyword.iskeyword(name) or name in _PROTECTED:
        raise OpError(f"'{name}' is not a valid variable name for the result.")
    return name


def _run_code(img, code, output, context):
    if not SETTINGS["allow_code"]:
        raise OpError("Running your own code is turned off (the studio was started with --no-code).")
    namespace = {"cv2": cv2, "np": np, "__name__": "__studio__"}
    for name, value in context.get("names", {}).items():
        namespace[name] = value.copy()   # never change the stored results of earlier steps
    printed = io.StringIO()
    try:
        compiled = compile(code, "<step>", "exec")
    except SyntaxError as e:
        raise OpError(f"Syntax error on line {e.lineno}: {e.msg}") from None
    try:
        with redirect_stdout(printed):
            exec(compiled, namespace)  # noqa: S102 - the user's own code, by design
    except Exception as e:  # noqa: BLE001 - report the line that failed
        line = next((f.lineno for f in reversed(traceback.extract_tb(e.__traceback__))
                     if f.filename == "<step>"), None)
        where = f"Line {line}: " if line else ""
        raise OpError(f"{where}{type(e).__name__}: {e}") from None
    if output not in namespace:
        raise OpError(f"The code must assign the result to '{output}'.")
    out = namespace[output]
    if not isinstance(out, np.ndarray) or out.size == 0 or out.ndim not in (2, 3):
        raise OpError(f"'{output}' must be an image (a 2-D or 3-D NumPy array), "
                      f"not {type(out).__name__}.")
    text = printed.getvalue().strip()
    return out, ({"Printed": text[-400:]} if text else {})


class CodeOperation(Operation):
    def defaults(self, shape):
        return {"code": "", "output": "my_result"}

    def clean(self, values, shape):
        code = str(values.get("code", ""))
        if len(code) > 100_000:
            raise OpError("The code is too long.")
        return {"code": code.replace("\r\n", "\n"),
                "output": valid_output(str(values.get("output") or "my_result"))}

    def limits(self, shape):
        return {}

    def var_name(self, params):
        return params.get("output") or "my_result"


CODE = CodeOperation(
    id="code", title="Python code step", menu="Functions", function="your own Python code",
    doc_url="https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html",
    summary="Runs Python code you write. cv2, np and the results of earlier steps are "
            "available by name; assign the result image to the output variable.",
    params=[],
    code=lambda s, d, p, i: p["code"],
    run=_run_code,
    wants_context=True,
    icon="code",
    separator=True,
)

OPERATIONS = [CODE]
