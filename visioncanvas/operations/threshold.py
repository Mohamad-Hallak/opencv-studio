"""Threshold menu: turning images into binary masks."""

import cv2
import numpy as np

from .base import (Choice, GRAY_HINT, Operation, Param, num, require_channels,
                   require_uint8)

DOC_MISC = "https://docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html"
DOC_ARRAY = "https://docs.opencv.org/4.x/d2/de8/group__core__array.html"

_TYPES = [
    Choice("THRESH_BINARY", "Binary", "maxval where pixel > thresh, otherwise 0."),
    Choice("THRESH_BINARY_INV", "Binary inverted", "0 where pixel > thresh, otherwise maxval."),
    Choice("THRESH_TRUNC", "Truncate", "Values above thresh are set to thresh."),
    Choice("THRESH_TOZERO", "To zero", "Values at or below thresh become 0."),
    Choice("THRESH_TOZERO_INV", "To zero inverted", "Values above thresh become 0."),
]


def _flags(p):
    flags = f"cv2.{p['type']}"
    if p["method"] != "manual":
        flags += f" + cv2.{p['method']}"
    return flags


def _check_threshold(img, p):
    if p["method"] != "manual":
        what = "Otsu" if p["method"] == "THRESH_OTSU" else "Triangle"
        require_channels(img, (1,), f"{what} thresholding", GRAY_HINT)
        require_uint8(img, f"{what} thresholding")


def _threshold(img, thresh, maxval, type, method):
    flags = getattr(cv2, type)
    if method != "manual":
        flags += getattr(cv2, method)
    t, out = cv2.threshold(img, thresh, maxval, flags)
    extra = {"Threshold used": t} if method != "manual" else {}
    return out, extra


def _threshold_code(s, d, p, i):
    if p["method"] == "manual":
        return f"_, {d} = cv2.threshold({s}, {p['thresh']}, {p['maxval']}, {_flags(p)})"
    name = "Otsu" if p["method"] == "THRESH_OTSU" else "Triangle"
    return (f"t, {d} = cv2.threshold({s}, 0, {p['maxval']}, {_flags(p)})\n"
            f'print("Threshold chosen by {name}:", t)')


THRESHOLD = Operation(
    id="threshold", title="Threshold", menu="Threshold", function="cv2.threshold",
    doc_url=DOC_MISC,
    summary="Compares every pixel with one threshold value. Otsu and Triangle choose "
            "the threshold automatically from the histogram.",
    params=[
        Param("method", "Method", "choice", "manual", choices=[
            Choice("manual", "Manual threshold"),
            Choice("THRESH_OTSU", "Otsu (automatic)",
                   "Finds the threshold that best separates two groups of pixels. "
                   "Needs a grayscale 8-bit image; the thresh value is ignored."),
            Choice("THRESH_TRIANGLE", "Triangle (automatic)",
                   "Good when one group of pixels is much larger than the other."),
        ]),
        Param("thresh", "Threshold (thresh)", "int", 127, min=0, max=255,
              help="Ignored when Otsu or Triangle is selected."),
        Param("maxval", "Max value (maxval)", "int", 255, min=0, max=255,
              help="Value given to pixels that pass."),
        Param("type", "Type", "choice", "THRESH_BINARY", choices=_TYPES),
    ],
    code=_threshold_code,
    run=_threshold,
    out_name="thresh",
    needs=_check_threshold,
)


def _adaptive_check(img, p):
    require_channels(img, (1,), "Adaptive threshold", GRAY_HINT)
    require_uint8(img, "Adaptive threshold")


ADAPTIVE = Operation(
    id="adaptive_threshold", title="Adaptive threshold", menu="Threshold",
    function="cv2.adaptiveThreshold", doc_url=DOC_MISC,
    summary="Computes a different threshold for each pixel from its neighbourhood. "
            "Handles uneven lighting, e.g. photographed documents and handwriting.",
    params=[
        Param("adaptiveMethod", "Adaptive method", "choice", "ADAPTIVE_THRESH_GAUSSIAN_C",
              choices=[Choice("ADAPTIVE_THRESH_GAUSSIAN_C", "Gaussian-weighted mean"),
                       Choice("ADAPTIVE_THRESH_MEAN_C", "Mean of the neighbourhood")]),
        Param("thresholdType", "Type", "choice", "THRESH_BINARY", choices=_TYPES[:2]),
        Param("blockSize", "Block size", "int", 11, min=3, max=101, step=2, odd=True,
              help="Size of the neighbourhood; must be odd."),
        Param("C", "C", "float", 2.0, min=-30, max=30, step=0.5,
              help="Subtracted from the local mean. Larger values give a cleaner "
                   "background."),
        Param("maxValue", "Max value", "int", 255, min=0, max=255),
    ],
    code=lambda s, d, p, i: (
        f"{d} = cv2.adaptiveThreshold({s}, {p['maxValue']}, cv2.{p['adaptiveMethod']},\n"
        + " " * len(f"{d} = cv2.adaptiveThreshold(")
        + f"cv2.{p['thresholdType']}, {p['blockSize']}, {num(p['C'])})"),
    run=lambda img, adaptiveMethod, thresholdType, blockSize, C, maxValue:
        cv2.adaptiveThreshold(img, maxValue, getattr(cv2, adaptiveMethod),
                              getattr(cv2, thresholdType), blockSize, C),
    out_name="adaptive",
    needs=_adaptive_check,
)


def _in_range(img, l0, l1, l2, u0, u1, u2):
    lower = np.array([l0, l1, l2])
    upper = np.array([u0, u1, u2])
    return cv2.inRange(img, lower, upper)


IN_RANGE = Operation(
    id="in_range", title="Colour range mask (inRange)", menu="Threshold",
    function="cv2.inRange", doc_url=DOC_ARRAY, separator=True,
    summary="White where all three channels lie between the lower and upper bounds, "
            "black elsewhere. Usually applied after BGR → HSV to select a colour.",
    params=[
        Param("l0", "Lower channel 0 (B or H)", "int", 0, min=0, max=255,
              help="In HSV, hue runs from 0 to 179."),
        Param("l1", "Lower channel 1 (G or S)", "int", 80, min=0, max=255),
        Param("l2", "Lower channel 2 (R or V)", "int", 80, min=0, max=255),
        Param("u0", "Upper channel 0 (B or H)", "int", 179, min=0, max=255),
        Param("u1", "Upper channel 1 (G or S)", "int", 255, min=0, max=255),
        Param("u2", "Upper channel 2 (R or V)", "int", 255, min=0, max=255),
    ],
    code=lambda s, d, p, i: (
        f"lower = np.array([{p['l0']}, {p['l1']}, {p['l2']}])\n"
        f"upper = np.array([{p['u0']}, {p['u1']}, {p['u2']}])\n"
        f"{d} = cv2.inRange({s}, lower, upper)"),
    run=_in_range,
    out_name="mask",
    imports=("numpy",),
    needs=lambda img, p: require_channels(
        img, (3,), "inRange", "Use it on a colour (BGR or HSV) image."),
)

OPERATIONS = [THRESHOLD, ADAPTIVE, IN_RANGE]
