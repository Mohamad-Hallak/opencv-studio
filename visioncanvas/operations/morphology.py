"""Morphology menu: shape-based operations, mostly on binary masks."""

import cv2

from .base import BINARY_HINT, Choice, Operation, Param, require_channels, require_uint8

DOC = "https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html"

_SHAPE = Param("shape", "Kernel shape", "choice", "MORPH_RECT", choices=[
    Choice("MORPH_RECT", "Rectangle"),
    Choice("MORPH_ELLIPSE", "Ellipse"),
    Choice("MORPH_CROSS", "Cross"),
], help="Shape of the structuring element.")
_KSIZE = Param("ksize", "Kernel size", "int", 3, min=1, max=31,
               help="Size of the structuring element; larger values have a stronger effect.")
_ITER = Param("iterations", "Iterations", "int", 1, min=1, max=10,
              help="How many times the operation is repeated.")


def _kernel_code(p):
    return f"kernel = cv2.getStructuringElement(cv2.{p['shape']}, ({p['ksize']}, {p['ksize']}))\n"


def _kernel(shape, ksize):
    return cv2.getStructuringElement(getattr(cv2, shape), (ksize, ksize))


ERODE = Operation(
    id="erode", title="Erode", menu="Threshold", function="cv2.erode", doc_url=DOC,
    separator=True,
    summary="Shrinks white regions: a pixel stays white only if the whole kernel "
            "around it is white. Removes small white noise.",
    params=[_SHAPE, _KSIZE, _ITER],
    code=lambda s, d, p, i: (_kernel_code(p) +
                             f"{d} = cv2.erode({s}, kernel, iterations={p['iterations']})"),
    run=lambda img, shape, ksize, iterations: cv2.erode(img, _kernel(shape, ksize),
                                                        iterations=iterations),
    out_name="eroded",
)

DILATE = Operation(
    id="dilate", title="Dilate", menu="Threshold", function="cv2.dilate", doc_url=DOC,
    summary="Grows white regions: a pixel becomes white if any pixel under the "
            "kernel is white. Fills small holes and joins broken parts.",
    params=[_SHAPE, _KSIZE, _ITER],
    code=lambda s, d, p, i: (_kernel_code(p) +
                             f"{d} = cv2.dilate({s}, kernel, iterations={p['iterations']})"),
    run=lambda img, shape, ksize, iterations: cv2.dilate(img, _kernel(shape, ksize),
                                                         iterations=iterations),
    out_name="dilated",
)

_OPS = {
    "MORPH_OPEN": ("Opening (erode, then dilate)", "Removes small white specks.", "opened"),
    "MORPH_CLOSE": ("Closing (dilate, then erode)", "Fills small black holes.", "closed"),
    "MORPH_GRADIENT": ("Gradient (dilate − erode)", "Outlines of the shapes.", "gradient"),
    "MORPH_TOPHAT": ("Top hat (image − opening)", "Small bright details.", "tophat"),
    "MORPH_BLACKHAT": ("Black hat (closing − image)", "Small dark details.", "blackhat"),
}

MORPH_EX = Operation(
    id="morphology_ex", title="Opening, closing and more", menu="Threshold",
    function="cv2.morphologyEx", doc_url=DOC,
    summary="Combinations of erosion and dilation.",
    params=[Param("op", "Operation", "choice", "MORPH_OPEN",
                  choices=[Choice(k, v[0], v[1]) for k, v in _OPS.items()]),
            _SHAPE,
            Param("ksize", "Kernel size", "int", 5, min=1, max=31), _ITER],
    code=lambda s, d, p, i: (_kernel_code(p) +
                             f"{d} = cv2.morphologyEx({s}, cv2.{p['op']}, kernel, "
                             f"iterations={p['iterations']})"),
    run=lambda img, op, shape, ksize, iterations: cv2.morphologyEx(
        img, getattr(cv2, op), _kernel(shape, ksize), iterations=iterations),
    out_name=lambda p: _OPS[p["op"]][2],
)


def _distance(img, distanceType, maskSize):
    dist = cv2.distanceTransform(img, getattr(cv2, distanceType), int(maskSize))
    return cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U), \
        {"Largest distance (px)": round(float(dist.max()), 2)}


def _need_binary(img, p):
    require_channels(img, (1,), "Distance transform", BINARY_HINT)
    require_uint8(img, "Distance transform")


DISTANCE = Operation(
    id="distance_transform", title="Distance transform", menu="Threshold",
    function="cv2.distanceTransform", doc_url="https://docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html",
    separator=True,
    summary="For every white pixel, the distance to the nearest black pixel. Bright "
            "centres show the 'skeleton' and thickness of shapes, e.g. of pen strokes.",
    params=[Param("distanceType", "Distance", "choice", "DIST_L2", choices=[
                Choice("DIST_L2", "Euclidean (L2)"), Choice("DIST_L1", "City block (L1)"),
                Choice("DIST_C", "Chessboard (C)")]),
            Param("maskSize", "Mask size", "choice", "5", choices=[
                Choice("3", "3"), Choice("5", "5"), Choice("0", "Precise (0)")])],
    code=lambda s, d, p, i: (
        f"dist = cv2.distanceTransform({s}, cv2.{p['distanceType']}, {p['maskSize']})  # float32\n"
        f"{d} = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)  # to show it"),
    run=_distance, out_name="distance",
    needs=_need_binary,
)

OPERATIONS = [ERODE, DILATE, MORPH_EX, DISTANCE]
