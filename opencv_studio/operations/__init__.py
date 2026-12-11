"""All operations available in the studio, grouped by menu.

To add a function to the studio itself: describe it as an ``Operation`` in the
module of its menu (or a new module), add it to that module's ``OPERATIONS``
list, and run the tests. To add a function without changing the studio, write
a custom function instead (see ``opencv_studio/plugins.py``).
"""

from ..icons import DEFAULT_ICON, OPERATION_ICONS
from . import (call, color, combine, detect, draw, filters, geometry, io, morphology, pycode,
               threshold)
from .base import Choice, OpError, Operation, Param, channels

# Order of the menus in the menu bar (File, Edit, View and Help are built in).
# Custom functions may add menus; they are placed before "Functions".
MENUS = ["Image", "Color", "Filter", "Threshold", "Morphology", "Edges", "Detect",
         "Combine", "Draw", "Functions"]
BUILTIN_MENUS = list(MENUS)

OPERATIONS: dict = {}


def register(op: Operation) -> None:
    if op.id in OPERATIONS:
        raise ValueError(f"Duplicate operation id: {op.id}")
    if not op.icon:
        op.icon = OPERATION_ICONS.get(op.id, DEFAULT_ICON)
    OPERATIONS[op.id] = op
    if op.menu not in MENUS and op.menu != "File":
        MENUS.insert(MENUS.index("Functions"), op.menu)


def unregister(op_id: str) -> None:
    OPERATIONS.pop(op_id, None)
    used = {op.menu for op in OPERATIONS.values()}
    MENUS[:] = [m for m in MENUS if m in BUILTIN_MENUS or m in used]


for module in (io, geometry, color, filters, threshold, morphology, detect, combine, draw,
               call, pycode):
    for op in module.OPERATIONS:
        register(op)


def _missing(op_id: str) -> Operation:
    def run(img, **params):
        raise OpError("This custom function is no longer loaded. Restore or fix its file "
                      "(Functions → Custom functions), or delete this step.")
    return Operation(id=op_id, title=f"Missing: {op_id.removeprefix('custom_')}",
                     menu="Custom", function="(custom function)", doc_url="", summary="",
                     params=[], code=lambda s, d, p, i: f"# (missing custom function {op_id})",
                     run=run, icon="alert-triangle")


def get_operation(op_id: str) -> Operation:
    try:
        return OPERATIONS[op_id]
    except KeyError:
        if op_id.startswith("custom_"):
            return _missing(op_id)  # a custom function that was removed or failed to load
        raise KeyError(f"Unknown operation: {op_id}") from None


__all__ = ["MENUS", "OPERATIONS", "get_operation", "register", "unregister", "Operation",
           "Param", "Choice", "OpError", "channels"]
