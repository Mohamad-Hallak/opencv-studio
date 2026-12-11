"""In-memory state of one studio session.

Each open image has a *pipeline*: a list of steps. Step 0 always reads the
file (cv2.imread); every following step works on the output of the step
before it. Changing or deleting a step recomputes the steps after it.

Some operations use a second image (for example blending or masking). Their
"image" parameters refer to a step of the same pipeline or of another open
image ("imageId:stepId"). When that image changes, the pipelines that use it
are recomputed too; references that would create a loop are not offered.
"""

from __future__ import annotations

import copy
import functools
import itertools
import keyword
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Optional

import cv2
import numpy as np

from .catalog import build_catalog
from .operations import OPERATIONS, OpError, channels, get_operation

# Names used inside the generated code; step variables must not overwrite them.
RESERVED = {
    "cv2", "np", "plt", "kernel", "M", "h", "w", "t", "a", "x", "y", "x1", "y1", "x2",
    "y2", "gx", "gy", "lower", "upper", "clahe", "contours", "hierarchy", "lines",
    "corners", "faces", "cascade", "objects", "print", "len", "int", "range", "other",
    "match", "result", "min_val", "max_val", "min_loc", "max_loc", "top_left", "th", "tw",
    "soft", "table", "hist", "pts", "colour", "i", "c", "box", "cx", "cy", "r", "approx",
    "hull", "n", "labels", "stats", "centroids", "response", "detector", "keypoints",
    "circles", "dist", "data", "points", "qr", "src_pts", "dst_pts", "mask", "gamma",
    "sketch_gray", "sketch_color", "tx", "ty", "area", "keep", "model", "bgr", "f", "px", "py",
}

_versions = itertools.count(1)


def sanitize(text: str) -> str:
    name = re.sub(r"\W+", "_", text.lower(), flags=re.ASCII).strip("_") or "img"
    if name[0].isdigit():
        name = f"img_{name}"
    if keyword.iskeyword(name) or name in RESERVED:
        name = f"{name}_img"
    return name


def unique(name: str, taken: set) -> str:
    base, i = name, 2
    while name in taken:
        name = f"{base}_{i}"
        i += 1
    taken.add(name)
    return name


def make_var_name(filename: str, taken: set) -> str:
    """'My Photo-1.jpg' -> 'my_photo_1' (unique within ``taken``)."""
    return unique(sanitize(PurePath(filename).stem), set(taken))


def default_channel_names(n: int) -> list:
    return {1: ["Gray"], 3: ["B", "G", "R"], 4: ["B", "G", "R", "A"]}.get(
        n, [f"ch{i}" for i in range(n)])


def to_display(img: np.ndarray) -> np.ndarray:
    """Convert any OpenCV image to 8-bit so the browser can show it."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img // 257).astype(np.uint8)
    if img.dtype == np.bool_:
        return img.astype(np.uint8) * 255
    out = np.nan_to_num(img.astype(np.float64))
    return cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def array_info(a: np.ndarray) -> dict:
    return {
        "width": int(a.shape[1]), "height": int(a.shape[0]),
        "channels": channels(a), "dtype": str(a.dtype), "shape": list(a.shape),
        "min": float(np.nanmin(a)) if a.size else 0.0,
        "max": float(np.nanmax(a)) if a.size else 0.0,
    }


def _encode(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Could not encode the image")
    return buf.tobytes()


def image_params(op) -> list:
    return [p for p in op.params if p.type == "image"]


# ----------------------------------------------------------------- undo / redo
MAX_HISTORY = 100
COALESCE_SECONDS = 2.0   # slider changes to one step within this time are one undo entry


@dataclass
class Snapshot:
    label: str
    docs: list   # [{"id", "filename", "data", "steps": [(id, op_id, params)]}]


def recorded(label, coalesce: bool = False):
    """Make a Session method undoable: remember the state before it runs."""
    def decorate(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            with self.lock:
                text = label(self, *args, **kwargs) if callable(label) else label
                before = self._snapshot(text)
                result = method(self, *args, **kwargs)      # an error records nothing
                key = (method.__name__,) + tuple(args[:2]) if coalesce else None
                self._commit(before, key)
                return result
        return wrapper
    return decorate


def _op_title(op_id: str) -> str:
    try:
        return get_operation(op_id).title
    except KeyError:
        return op_id


@dataclass
class Step:
    id: str
    op_id: str
    params: dict
    output: Optional[np.ndarray] = None
    input_shape: Optional[tuple] = None
    extra: dict = field(default_factory=dict)
    error: Optional[str] = None
    channel_names: list = field(default_factory=list)
    version: int = 0
    var: str = ""
    refs: dict = field(default_factory=dict)   # image parameter -> Step it uses
    _png: Optional[bytes] = None

    def display_png(self) -> bytes:
        if self.output is None:
            raise KeyError("This step has no result")
        if self._png is None:
            self._png = _encode(to_display(self.output))
        return self._png

    def download_png(self) -> bytes:
        if self.output is None:
            raise KeyError("This step has no result")
        out = self.output
        if out.dtype not in (np.uint8, np.uint16):
            out = to_display(out)
        return _encode(out)

    def public_extra(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in self.extra.items() if not k.startswith("_")}


@dataclass
class ImageDoc:
    id: str
    filename: str
    data: bytes
    steps: list = field(default_factory=list)

    @property
    def var(self) -> str:
        return self.steps[0].var

    def index(self, step_id: str) -> int:
        for i, st in enumerate(self.steps):
            if st.id == step_id:
                return i
        raise KeyError(f"No step with id {step_id}")


class Session:
    def __init__(self) -> None:
        self.images: dict = {}
        self.lock = threading.RLock()
        self.undo_stack: list = []
        self.redo_stack: list = []
        self._last_key = None
        self._last_time = 0.0

    # ============================================================ images
    @recorded(lambda self, filename, data: f"Open {PurePath(filename).name}")
    def add(self, filename: str, data: bytes) -> ImageDoc:
        with self.lock:
            op = get_operation("imread")
            doc = ImageDoc(id=uuid.uuid4().hex[:8], filename=PurePath(filename).name or "image",
                           data=data)
            doc.steps.append(Step(id=uuid.uuid4().hex[:8], op_id="imread",
                                  params=op.defaults((1, 1))))
            self.images[doc.id] = doc
            self.assign_names()
            self._compute(doc, 0)
            if doc.steps[0].error:
                del self.images[doc.id]
                self.assign_names()
                raise OpError(doc.steps[0].error)
            return doc

    def get(self, image_id: str) -> ImageDoc:
        try:
            return self.images[image_id]
        except KeyError:
            raise KeyError(f"No open image with id {image_id}") from None

    @recorded("Close image")
    def remove(self, image_id: str) -> None:
        with self.lock:
            dependents = self._dependents(image_id)
            self.images.pop(image_id, None)
            self.assign_names()
            for doc in self.ordered_docs():
                if doc.id in dependents:
                    self._compute(doc, 0)

    @recorded("Close all images")
    def clear(self) -> None:
        with self.lock:
            self.images.clear()

    def recompute_all(self) -> None:
        """Run every pipeline again (e.g. after custom functions were reloaded)."""
        with self.lock:
            self.assign_names()
            for doc in self.ordered_docs():
                self._compute(doc, 1)
            self.assign_names()

    # ============================================================ steps
    @recorded(lambda self, image_id, op_id, *a, **k: f"Add {_op_title(op_id)}")
    def add_step(self, image_id: str, op_id: str, params: Optional[dict] = None,
                 after: Optional[str] = None) -> Step:
        """Insert a step after step ``after`` (default: at the end)."""
        with self.lock:
            doc = self.get(image_id)
            if op_id not in OPERATIONS:
                raise OpError(f"Unknown operation: {op_id}")
            op = get_operation(op_id)
            if op_id == "imread":
                raise OpError("Use File → Open image… to open another image.")
            idx = doc.index(after) + 1 if after else len(doc.steps)
            source = doc.steps[idx - 1].output
            if source is None:
                raise OpError("The selected step has no result to work on. Fix or "
                              "delete the failed step first.")
            params = dict(params or {})
            if op_id == "code" and not params.get("code"):
                prev = doc.steps[idx - 1].var
                params = {"output": params.get("output") or "my_result",
                          "code": f"# Write any Python here. cv2, np and earlier results "
                                  f"({prev}, ...) are available.\n"
                                  f"# Assign the result image to the output variable.\n"
                                  f"{params.get('output') or 'my_result'} = {prev}.copy()\n"}
            step = Step(id=uuid.uuid4().hex[:8], op_id=op_id,
                        params=op.clean(params, source.shape))
            for p in image_params(op):
                if not step.params.get(p.name):
                    step.params[p.name] = self._default_ref(doc, idx, p.prefer)
            doc.steps.insert(idx, step)
            self.assign_names()
            self._compute(doc, idx)
            # Do not keep a step that cannot run. Call and code steps are kept, because
            # they are completed afterwards in the parameter panel or code editor.
            if step.error and op_id not in ("call", "code"):
                doc.steps.pop(idx)
                self.assign_names()
                self._compute(doc, idx)
                raise OpError(step.error)
            self.assign_names()
            self._propagate(doc)
            return step

    @recorded(lambda self, image_id, step_id, params: "Change " + _op_title(
        self.get(image_id).steps[self.get(image_id).index(step_id)].op_id), coalesce=True)
    def update_step(self, image_id: str, step_id: str, params: dict) -> Step:
        with self.lock:
            doc = self.get(image_id)
            idx = doc.index(step_id)
            step = doc.steps[idx]
            old = dict(step.params)
            op = get_operation(step.op_id)
            shape = step.input_shape or (1, 1)
            step.params = op.clean({**step.params, **params}, shape)
            self.assign_names()
            self._compute(doc, idx)
            if step.error and idx == 0:
                step.params = old
                self._compute(doc, idx)
                raise OpError(doc.steps[0].error or "Could not read the image")
            self.assign_names()
            self._propagate(doc)
            return step

    @recorded("Edit code", coalesce=True)
    def set_step_code(self, image_id: str, step_id: str, code: str, output: str) -> Step:
        """Replace a step by a Python code step (or change the code of one)."""
        with self.lock:
            doc = self.get(image_id)
            idx = doc.index(step_id)
            if idx == 0:
                raise OpError("The first step reads the image file. Edit the code of a later "
                              "step, or add a Python code step after it.")
            op = get_operation("code")
            step = doc.steps[idx]
            step.op_id = "code"
            step.params = op.clean({"code": code, "output": output}, step.input_shape or (1, 1))
            self.assign_names()
            self._compute(doc, idx)
            self.assign_names()
            self._propagate(doc)
            return step

    @recorded(lambda self, image_id, step_id: "Delete " + _op_title(
        self.get(image_id).steps[self.get(image_id).index(step_id)].op_id))
    def delete_step(self, image_id: str, step_id: str) -> None:
        with self.lock:
            doc = self.get(image_id)
            idx = doc.index(step_id)
            if idx == 0:
                raise OpError("The first step reads the image and cannot be deleted. "
                              "Use File → Close image instead.")
            doc.steps.pop(idx)
            self.assign_names()
            self._compute(doc, idx)
            self.assign_names()
            self._propagate(doc)

    @recorded("Remove all steps")
    def clear_steps(self, image_id: str) -> None:
        with self.lock:
            doc = self.get(image_id)
            del doc.steps[1:]
            self.assign_names()
            self._propagate(doc)

    @recorded("Move step")
    def move_step(self, image_id: str, step_id: str, to_index: int) -> None:
        """Move a step to position ``to_index`` (1 = right after reading the image)."""
        with self.lock:
            doc = self.get(image_id)
            idx = doc.index(step_id)
            if idx == 0:
                raise OpError("The first step reads the image and always stays first.")
            to_index = max(1, min(int(to_index), len(doc.steps) - 1))
            if to_index == idx:
                return
            doc.steps.insert(to_index, doc.steps.pop(idx))
            self.assign_names()
            self._compute(doc, min(idx, to_index))
            self.assign_names()
            self._propagate(doc)

    # ============================================================ undo / redo
    def _snapshot(self, label: str) -> Snapshot:
        return Snapshot(label, [{
            "id": d.id, "filename": d.filename, "data": d.data,
            "steps": [(st.id, st.op_id, copy.deepcopy(st.params)) for st in d.steps],
        } for d in self.images.values()])

    def _commit(self, before: Snapshot, key=None) -> None:
        now = time.monotonic()
        same_action = key is not None and key == self._last_key
        self._last_key, last_time, self._last_time = key, self._last_time, now
        if same_action and now - last_time < COALESCE_SECONDS:
            return                       # e.g. dragging a slider: keep the first snapshot
        self.undo_stack.append(before)
        del self.undo_stack[:-MAX_HISTORY]
        self.redo_stack.clear()

    def undo(self) -> str:
        with self.lock:
            if not self.undo_stack:
                raise OpError("Nothing to undo.")
            entry = self.undo_stack.pop()
            self.redo_stack.append(self._snapshot(entry.label))
            self._restore(entry)
            return entry.label

    def redo(self) -> str:
        with self.lock:
            if not self.redo_stack:
                raise OpError("Nothing to redo.")
            entry = self.redo_stack.pop()
            self.undo_stack.append(self._snapshot(entry.label))
            self._restore(entry)
            return entry.label

    def history(self) -> dict:
        return {"undo": self.undo_stack[-1].label if self.undo_stack else None,
                "redo": self.redo_stack[-1].label if self.redo_stack else None}

    def _restore(self, snap: Snapshot) -> None:
        """Return to a snapshot, recomputing only what changed."""
        self._last_key = None
        old, new, changed = self.images, {}, {}
        for d in snap.docs:
            saved = [(sid, op, copy.deepcopy(params)) for sid, op, params in d["steps"]]
            doc = old.get(d["id"])
            if doc is None:
                doc = ImageDoc(id=d["id"], filename=d["filename"], data=d["data"])
                doc.steps = [Step(id=sid, op_id=op, params=params) for sid, op, params in saved]
                changed[doc.id] = 0
            else:
                current = [(st.id, st.op_id, st.params) for st in doc.steps]
                if current != saved:
                    first = next((i for i, (a, b) in enumerate(zip(current, saved)) if a != b),
                                 min(len(current), len(saved)))
                    doc.steps = doc.steps[:first] + [Step(id=sid, op_id=op, params=params)
                                                     for sid, op, params in saved[first:]]
                    changed[doc.id] = first
            new[doc.id] = doc
        removed = set(old) - set(new)
        self.images = new
        self.assign_names()
        touched = set(changed) | removed
        for doc in self.ordered_docs():
            start = changed.get(doc.id)
            if any(self._depends_on(doc.id, t) for t in touched if t != doc.id):
                start = 0
            if start is not None and start < len(doc.steps):
                self._compute(doc, start)
        self.assign_names()

    # ============================================================ references
    def lookup(self, ref: Optional[str]):
        """'imageId:stepId' -> (doc, index) or None."""
        if not ref or ":" not in ref:
            return None
        image_id, step_id = ref.split(":", 1)
        doc = self.images.get(image_id)
        if not doc:
            return None
        try:
            return doc, doc.index(step_id)
        except KeyError:
            return None

    def _deps(self, doc: ImageDoc) -> set:
        """Ids of other images that this image's steps use."""
        out = set()
        for st in doc.steps:
            for p in image_params(get_operation(st.op_id)):
                ref = st.params.get(p.name) or ""
                image_id = ref.split(":", 1)[0]
                if image_id and image_id != doc.id:
                    out.add(image_id)
        return out

    def _depends_on(self, a: str, b: str, seen=None) -> bool:
        """Does image ``a`` use image ``b``, directly or indirectly?"""
        seen = seen or set()
        if a in seen or a not in self.images:
            return False
        seen.add(a)
        deps = self._deps(self.images[a])
        return b in deps or any(self._depends_on(d, b, seen) for d in deps)

    def _dependents(self, image_id: str) -> set:
        return {d for d in self.images if d != image_id and self._depends_on(d, image_id)}

    def image_choices(self, doc: ImageDoc, idx: int) -> list:
        """Steps an image parameter of step ``idx`` may use: earlier steps of the same
        pipeline, and any step of another image that does not depend on this one."""
        out = []
        for i in range(idx):
            st = doc.steps[i]
            out.append((f"{doc.id}:{st.id}", f"{st.var}  (step {i} here)", st))
        for other in self.images.values():
            if other.id == doc.id or self._depends_on(other.id, doc.id):
                continue
            for i, st in enumerate(other.steps):
                out.append((f"{other.id}:{st.id}", f"{st.var}  ({other.filename}, step {i})", st))
        return out

    def _default_ref(self, doc: ImageDoc, idx: int, prefer: str) -> str:
        if prefer == "other_image":
            others = [d for d in self.images.values()
                      if d.id != doc.id and not self._depends_on(d.id, doc.id)]
            if others:
                last = others[-1]
                good = [s for s in last.steps if s.output is not None]
                if good:
                    return f"{last.id}:{good[-1].id}"
        return f"{doc.id}:{doc.steps[0].id}"

    def ordered_docs(self) -> list:
        """Images in an order where every image comes after the images it uses."""
        order, done = [], set()

        def visit(doc_id, stack=()):
            if doc_id in done or doc_id in stack or doc_id not in self.images:
                return
            for dep in sorted(self._deps(self.images[doc_id]),
                              key=lambda d: list(self.images).index(d) if d in self.images else 0):
                visit(dep, stack + (doc_id,))
            done.add(doc_id)
            order.append(self.images[doc_id])

        for doc_id in list(self.images):
            visit(doc_id)
        return order

    def _propagate(self, doc: ImageDoc) -> None:
        dependents = self._dependents(doc.id)
        for other in self.ordered_docs():
            if other.id in dependents:
                self._compute(other, 0)

    # ============================================================ computing
    def _compute(self, doc: ImageDoc, start: int = 0) -> None:
        """Run the pipeline of ``doc`` from step ``start`` to the end."""
        for i in range(start, len(doc.steps)):
            st = doc.steps[i]
            op = get_operation(st.op_id)
            st.version = next(_versions)
            st._png = None
            st.refs = {}
            if i == 0:
                inp, st.input_shape = doc.data, None
            else:
                prev = doc.steps[i - 1]
                if prev.output is None:
                    st.output, st.extra = None, {}
                    st.error = "Skipped because an earlier step failed."
                    continue
                inp = prev.output
                st.input_shape = tuple(inp.shape)
                try:
                    st.params = op.clean(st.params, inp.shape)
                except OpError as e:
                    st.output, st.extra, st.error = None, {}, str(e)
                    continue
            try:
                run_params = self._resolve_images(doc, i, st, op)
                context = {"names": {s.var: s.output for s in doc.steps[:i]
                                     if s.output is not None and s.var}}
                out, extra = op.execute(inp, run_params, context)
            except OpError as e:
                st.output, st.extra, st.error = None, {}, str(e)
                continue
            st.output, st.extra, st.error = out, extra, None
            if op.channel_names:
                st.channel_names = op.channel_names(st.params)
            elif i > 0 and channels(out) == channels(inp):
                st.channel_names = list(doc.steps[i - 1].channel_names)
            else:
                st.channel_names = default_channel_names(channels(out))

    def _resolve_images(self, doc: ImageDoc, idx: int, st: Step, op) -> dict:
        params = dict(st.params)
        allowed = {ref for ref, _, _ in self.image_choices(doc, idx)}
        for p in image_params(op):
            ref = st.params.get(p.name)
            found = self.lookup(ref)
            if not found:
                raise OpError(f"{p.label}: the image it used is no longer open. "
                              f"Choose another one.")
            if ref not in allowed:
                raise OpError(f"{p.label}: that image cannot be used here, because it "
                              f"comes later or would create a loop.")
            other_doc, other_idx = found
            other = other_doc.steps[other_idx]
            if other.output is None:
                raise OpError(f"{p.label}: the step it uses ({other.var}) has no result.")
            st.refs[p.name] = other
            params[p.name] = other.output
        return params

    # ============================================================ names
    def assign_names(self) -> None:
        """Give every step a unique, readable Python variable name."""
        taken = set(RESERVED) | {getattr(op, "plugin_function", "") for op in OPERATIONS.values()}
        for doc in self.images.values():
            for i, st in enumerate(doc.steps):
                if st.op_id == "code":
                    # The user's code assigns this exact name, so it is not changed.
                    st.var = st.params.get("output") or "my_result"
                    taken.add(st.var)
                    continue
                if i == 0:
                    base = sanitize(PurePath(doc.filename).stem)
                else:
                    base = sanitize(get_operation(st.op_id).var_name(st.params))
                st.var = unique(base, taken)

    # ============================================================ state for the browser
    def step_dict(self, doc: ImageDoc, idx: int) -> dict:
        st = doc.steps[idx]
        op = get_operation(st.op_id)
        d = {
            "id": st.id, "op": st.op_id, "title": op.title, "var": st.var,
            "params": st.params,
            "limits": op.limits(st.input_shape) if st.input_shape else {},
            "info": array_info(st.output) if st.output is not None else None,
            "channel_names": st.channel_names,
            "extra": st.public_extra(),
            "error": st.error, "version": st.version,
        }
        if image_params(op):
            choices = [{"value": ref, "label": label}
                       for ref, label, _ in self.image_choices(doc, idx)]
            d["image_choices"] = choices
        if st.op_id in ("call", "code"):
            d["names"] = [s.var for s in doc.steps[:idx] if s.output is not None]
            d["input_var"] = doc.steps[idx - 1].var if idx > 0 else ""
        if st.op_id == "call":
            entry = build_catalog().get(st.params.get("function"))
            d["call"] = entry
            d["title"] = st.params.get("function", "OpenCV function")
            d["names"] = [s.var for s in doc.steps[:idx] if s.output is not None]
            d["input_var"] = doc.steps[idx - 1].var if idx > 0 else ""
        return d

    def doc_dict(self, doc: ImageDoc) -> dict:
        return {
            "id": doc.id, "filename": doc.filename, "var": doc.var,
            "file_size": len(doc.data),
            "steps": [self.step_dict(doc, i) for i in range(len(doc.steps))],
        }
