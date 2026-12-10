"""Reading images (always the first step of a pipeline)."""

import cv2
import numpy as np

from .base import Choice, OpError, Operation, Param

DOC = "https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html"

_FLAGS = [
    Choice("IMREAD_COLOR", "Colour (default)",
           "Always 3 channels in BGR order. Any alpha channel is dropped and "
           "16-bit images are converted to 8-bit."),
    Choice("IMREAD_GRAYSCALE", "Grayscale",
           "Converts the image to a single 8-bit channel while reading."),
    Choice("IMREAD_UNCHANGED", "Unchanged",
           "Keeps the file as it is: alpha channel (BGRA) and bit depth "
           "(for example 16-bit PNG) are preserved."),
    Choice("IMREAD_REDUCED_COLOR_2", "Colour, half size",
           "Colour, and the width and height are divided by 2 while decoding."),
    Choice("IMREAD_REDUCED_COLOR_4", "Colour, quarter size",
           "Colour, and the width and height are divided by 4 while decoding."),
    Choice("IMREAD_REDUCED_GRAYSCALE_2", "Grayscale, half size",
           "Grayscale, and the width and height are divided by 2."),
]
_FLAGS = [c for c in _FLAGS if hasattr(cv2, c.value)]


def _run(data: bytes, flags: str):
    # cv2.imdecode reads from memory exactly as cv2.imread reads from disk.
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), getattr(cv2, flags))
    if img is None:
        raise OpError("OpenCV could not decode this file. Is it a supported image format?")
    return img


IMREAD = Operation(
    id="imread",
    title="Open image",
    menu="File",
    function="cv2.imread",
    doc_url=DOC,
    summary="Loads an image from a file into a NumPy array.",
    params=[Param("flags", "Read mode (flags)", "choice", "IMREAD_COLOR",
                  help="How OpenCV decodes the file.", choices=_FLAGS)],
    # The path is filled in by the code generator.
    code=lambda s, d, p, i: f'{d} = cv2.imread("{s}", cv2.{p["flags"]})',
    run=_run,
    out_name="img",
)

OPERATIONS = [IMREAD]
