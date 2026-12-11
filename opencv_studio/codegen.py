"""Turns the session into a runnable Python script.

``generate_script`` returns the code and, for every step, the range of lines
that belongs to it, so the browser can highlight the code of the selected step.
"""

from __future__ import annotations

from pathlib import PurePath

from .operations import channels, get_operation
from .plugins import plugin_file_for
from .session import image_params, sanitize

DISPLAY_MODES = ("imshow", "matplotlib")


def _py_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def step_code(doc, i: int) -> str:
    """The Python code of step ``i`` of ``doc`` (without the comment line)."""
    st = doc.steps[i]
    op = get_operation(st.op_id)
    if i == 0:
        return op.code(_py_string(doc.filename), st.var, st.params, {})
    prev = doc.steps[i - 1]
    params = dict(st.params)
    info = {"channels": channels(prev.output) if prev.output is not None else 3,
            "shape": tuple(prev.output.shape) if prev.output is not None else None,
            "call": {k: v for k, v in st.extra.items() if k.startswith("_")}}
    for p in image_params(op):
        ref = st.refs.get(p.name)
        if ref is not None and ref.output is not None:
            params[p.name] = ref.var
            info[f"{p.name}_shape"] = tuple(ref.output.shape)
            info[f"{p.name}_channels"] = channels(ref.output)
        else:
            params[p.name] = "None  # (missing image)"
            info[f"{p.name}_shape"] = info["shape"]
            info[f"{p.name}_channels"] = info["channels"]
    return op.code(prev.var, st.var, params, info)


def generate_script(docs, display: str = "imshow"):
    """``docs`` must be in dependency order (see ``Session.ordered_docs``)."""
    if display not in DISPLAY_MODES:
        display = "imshow"
    docs = list(docs)
    lines: list = []
    spans: dict = {}

    needs_numpy = any("numpy" in get_operation(st.op_id).imports or
                      (st.op_id == "call" and "np." in str(st.params.get("args", {}))) or
                      st.op_id == "code"
                      for d in docs for st in d.steps)
    plugin_files = []
    for d in docs:
        for st in d.steps:
            pf = plugin_file_for(get_operation(st.op_id))
            if pf and pf not in plugin_files:
                plugin_files.append(pf)

    header = ["import cv2"]
    if needs_numpy:
        header.append("import numpy as np")
    if display == "matplotlib" and docs:
        header.append("import matplotlib.pyplot as plt")
    for pf in plugin_files:
        for imp in pf.imports:
            if imp not in header:
                header.append(imp)
    lines.extend(header)
    lines.append("")
    for pf in plugin_files:
        lines.append(f"# ----- Custom functions from {pf.path.name} -----")
        lines.extend(pf.body.splitlines())
        lines.append("# ----- end of custom functions -----")
        lines.append("")

    if not docs:
        lines.append("# Use File → Open image… to read an image.")
        return "\n".join(lines) + "\n", spans

    for doc in docs:
        if len(docs) > 1:
            lines.append(f"# ===== {doc.filename} =====")
        for i, st in enumerate(doc.steps):
            op = get_operation(st.op_id)
            start = len(lines)
            if i == 0:
                lines.append("# Read the image. OpenCV stores colour pixels in BGR order, "
                             "not RGB.")
                lines.extend(step_code(doc, 0).splitlines())
                if st.output is not None:
                    lines.append(f"print({st.var}.shape, {st.var}.dtype)  "
                                 f"# {tuple(st.output.shape)} {st.output.dtype}")
            else:
                title = (st.params.get("function") if st.op_id == "call" else
                         "Python code (edited)" if st.op_id == "code" else op.title)
                lines.append(f"# Step {i}: {title}")
                if st.error:
                    lines.append(f"# Warning: this step failed in the studio: {st.error}")
                if st.op_id == "call" and not st.params.get("function"):
                    lines.append("# (no function chosen yet)")
                else:
                    lines.extend(step_code(doc, i).splitlines())
            spans[st.id] = [start, len(lines) - 1]
            lines.append("")

        if len(doc.steps) > 1:
            out = f"{sanitize(PurePath(doc.filename).stem)}_result.png"
            lines.append(f'cv2.imwrite("{out}", {doc.steps[-1].var})  # save the result')
            lines.append("")

    # Which images to show: the original and the final result of each pipeline.
    shown = []
    for doc in docs:
        shown.append(doc.steps[0])
        if len(doc.steps) > 1:
            shown.append(doc.steps[-1])

    if display == "imshow":
        lines.append("# Show the images in windows; press any key to close them.")
        for st in shown:
            lines.append(f'cv2.imshow("{st.var}", {st.var})')
        lines.append("cv2.waitKey(0)")
        lines.append("cv2.destroyAllWindows()")
    else:
        lines.append("# Show the images in a notebook. Matplotlib expects RGB, so colour "
                     "images are converted first.")
        for st in shown:
            ch = channels(st.output) if st.output is not None else 3
            names = st.channel_names
            lines.append("plt.figure()")
            if ch == 1:
                lines.append(f'plt.imshow({st.var}, cmap="gray")')
            elif ch == 4:
                lines.append(f"plt.imshow(cv2.cvtColor({st.var}, cv2.COLOR_BGRA2RGBA))")
            elif names == ["R", "G", "B"]:
                lines.append(f"plt.imshow({st.var})  # already RGB")
            else:
                lines.append(f"plt.imshow(cv2.cvtColor({st.var}, cv2.COLOR_BGR2RGB))")
            lines.append(f'plt.title("{st.var}")')
            lines.append('plt.axis("off")')
        lines.append("plt.show()")

    return "\n".join(lines) + "\n", spans
