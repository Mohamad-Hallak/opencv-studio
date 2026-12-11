"""OpenCV Studio: apply OpenCV functions through menus and see the Python code."""

__version__ = "0.4.1"

from .operations.base import Choice, Param  # noqa: E402
from .plugins import custom_operation  # noqa: E402
from .server import launch  # noqa: E402

__all__ = ["launch", "custom_operation", "Param", "Choice", "__version__"]
