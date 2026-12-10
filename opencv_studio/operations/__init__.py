"""All operations available in the studio, grouped by menu.

To add a function: describe it as an ``Operation`` in the module of its menu
(or a new module), add it to that module's ``OPERATIONS`` list, and run the
tests. Nothing else needs to change.
"""

from . import call, color, combine, detect, draw, filters, geometry, io, morphology, threshold
from .base import Choice, OpError, Operation, Param, channels

# Order of the menus in the menu bar (File, Edit, View and Help are built in).
MENUS = ["Image", "Color", "Filter", "Threshold", "Morphology", "Edges", "Detect",
         "Combine", "Draw", "Functions"]

OPERATIONS: dict = {}
for module in (io, geometry, color, filters, threshold, morphology, detect, combine, draw,
               call):
    for op in module.OPERATIONS:
        if op.id in OPERATIONS:
            raise RuntimeError(f"Duplicate operation id: {op.id}")
        OPERATIONS[op.id] = op


def get_operation(op_id: str) -> Operation:
    try:
        return OPERATIONS[op_id]
    except KeyError:
        raise KeyError(f"Unknown operation: {op_id}") from None


__all__ = ["MENUS", "OPERATIONS", "get_operation", "Operation", "Param", "Choice",
           "OpError", "channels"]
