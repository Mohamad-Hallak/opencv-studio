"""Edges and Detect menus: gradients, edges, contours, lines, corners, faces."""

import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .base import (BINARY_HINT, GRAY_HINT, Choice, OpError, Operation, Param, channels,
                   num, require_channels, require_uint8)

DOC_FEATURE = "https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html"
DOC_FILTER = "https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html"
DOC_SHAPE = "https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html"
DOC_CASCADE = "https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html"

_KSIZE_CHOICES = [Choice("1", "1"), Choice("3", "3 (default)"), Choice("5", "5"),
                  Choice("7", "7")]


# ----------------------------------------------------------------- edges
def _need_8bit(what):
    return lambda img, p: require_uint8(img, what)


CANNY = Operation(
    id="canny", title="Canny edges", menu="Detect", function="cv2.Canny", doc_url=DOC_FEATURE,
    summary="The classic edge detector. Gradients above threshold2 are edges; gradients "
            "between the thresholds are kept only if connected to a strong edge.",
    params=[
        Param("threshold1", "Lower threshold", "int", 100, min=0, max=500),
        Param("threshold2", "Upper threshold", "int", 200, min=0, max=500,
              help="A ratio of about 2:1 or 3:1 to the lower threshold usually works well."),
        Param("apertureSize", "Sobel aperture", "choice", "3",
              choices=[Choice("3", "3 (default)"), Choice("5", "5"), Choice("7", "7")],
              help="Larger apertures detect more (and noisier) edges; with 5 or 7 "
                   "the thresholds usually need to be much higher."),
        Param("L2gradient", "Accurate gradient (L2gradient)", "bool", False,
              help="Use the exact gradient magnitude instead of |gx| + |gy|."),
    ],
    code=lambda s, d, p, i: (f"{d} = cv2.Canny({s}, {p['threshold1']}, {p['threshold2']}, "
                             f"apertureSize={p['apertureSize']}, "
                             f"L2gradient={p['L2gradient']})"),
    run=lambda img, threshold1, threshold2, apertureSize, L2gradient: cv2.Canny(
        img, threshold1, threshold2, apertureSize=int(apertureSize), L2gradient=L2gradient),
    out_name="edges",
    needs=_need_8bit("Canny"),
    channel_names=lambda p: ["Edge"],
)


def _sobel(img, direction, ksize):
    k = int(ksize)
    if direction == "x":
        return cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=k))
    if direction == "y":
        return cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=k))
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=k)
    return cv2.convertScaleAbs(cv2.magnitude(gx, gy))


def _sobel_code(s, d, p, i):
    k = p["ksize"]
    if p["direction"] == "x":
        return (f"{d} = cv2.convertScaleAbs(cv2.Sobel({s}, cv2.CV_64F, 1, 0, ksize={k}))"
                f"  # dx=1, dy=0")
    if p["direction"] == "y":
        return (f"{d} = cv2.convertScaleAbs(cv2.Sobel({s}, cv2.CV_64F, 0, 1, ksize={k}))"
                f"  # dx=0, dy=1")
    return (f"gx = cv2.Sobel({s}, cv2.CV_64F, 1, 0, ksize={k})\n"
            f"gy = cv2.Sobel({s}, cv2.CV_64F, 0, 1, ksize={k})\n"
            f"{d} = cv2.convertScaleAbs(cv2.magnitude(gx, gy))")


SOBEL = Operation(
    id="sobel", title="Sobel gradient", menu="Detect", function="cv2.Sobel",
    doc_url=DOC_FILTER,
    summary="First derivative of the image: bright where brightness changes quickly. "
            "Computed in 64-bit floats (CV_64F) so negative slopes are not lost, then "
            "converted back to 8-bit.",
    params=[
        Param("direction", "Direction", "choice", "magnitude", choices=[
            Choice("x", "x (vertical edges)"),
            Choice("y", "y (horizontal edges)"),
            Choice("magnitude", "Magnitude √(gx² + gy²)"),
        ]),
        Param("ksize", "Kernel size", "choice", "3", choices=_KSIZE_CHOICES),
    ],
    code=_sobel_code,
    run=_sobel,
    out_name="sobel",
)

LAPLACIAN = Operation(
    id="laplacian", title="Laplacian", menu="Detect", function="cv2.Laplacian",
    doc_url=DOC_FILTER,
    summary="Second derivative of the image; responds to edges in all directions. "
            "Very sensitive to noise, so blur first.",
    params=[Param("ksize", "Kernel size", "choice", "3", choices=_KSIZE_CHOICES)],
    code=lambda s, d, p, i: (f"{d} = cv2.convertScaleAbs(cv2.Laplacian({s}, cv2.CV_64F, "
                             f"ksize={p['ksize']}))"),
    run=lambda img, ksize: cv2.convertScaleAbs(cv2.Laplacian(img, cv2.CV_64F,
                                                             ksize=int(ksize))),
    out_name="laplacian",
)


def _scharr(img, direction):
    if direction == "x":
        return cv2.convertScaleAbs(cv2.Scharr(img, cv2.CV_64F, 1, 0))
    if direction == "y":
        return cv2.convertScaleAbs(cv2.Scharr(img, cv2.CV_64F, 0, 1))
    gx = cv2.Scharr(img, cv2.CV_64F, 1, 0)
    gy = cv2.Scharr(img, cv2.CV_64F, 0, 1)
    return cv2.convertScaleAbs(cv2.magnitude(gx, gy))


def _scharr_code(s, d, p, i):
    if p["direction"] == "x":
        return f"{d} = cv2.convertScaleAbs(cv2.Scharr({s}, cv2.CV_64F, 1, 0))"
    if p["direction"] == "y":
        return f"{d} = cv2.convertScaleAbs(cv2.Scharr({s}, cv2.CV_64F, 0, 1))"
    return (f"gx = cv2.Scharr({s}, cv2.CV_64F, 1, 0)\n"
            f"gy = cv2.Scharr({s}, cv2.CV_64F, 0, 1)\n"
            f"{d} = cv2.convertScaleAbs(cv2.magnitude(gx, gy))")


SCHARR = Operation(
    id="scharr", title="Scharr gradient", menu="Detect", function="cv2.Scharr",
    doc_url=DOC_FILTER,
    summary="Like Sobel with a 3 × 3 kernel, but more accurate for diagonal edges.",
    params=[Param("direction", "Direction", "choice", "magnitude", choices=[
        Choice("x", "x (vertical edges)"), Choice("y", "y (horizontal edges)"),
        Choice("magnitude", "Magnitude √(gx² + gy²)")])],
    code=_scharr_code, run=_scharr, out_name="scharr",
)


# ----------------------------------------------------------------- detection
def _need_binary(what):
    def check(img, p):
        require_channels(img, (1,), what, BINARY_HINT)
        require_uint8(img, what)
    return check


def _contours(img, mode, method, thickness):
    contours, hierarchy = cv2.findContours(img, getattr(cv2, mode), getattr(cv2, method))
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(out, contours, -1, (0, 255, 0), thickness)
    return out, {"Contours found": len(contours)}


CONTOURS = Operation(
    id="contours", title="Find contours", menu="Detect",
    function="cv2.findContours + cv2.drawContours", doc_url=DOC_SHAPE, separator=True,
    summary="Finds the outlines of the white shapes in a binary image and draws them "
            "in green. Contours are the basis for counting, measuring and "
            "segmenting objects (for example characters in handwriting).",
    params=[
        Param("mode", "Retrieval mode", "choice", "RETR_EXTERNAL", choices=[
            Choice("RETR_EXTERNAL", "External only", "Only the outermost contours."),
            Choice("RETR_LIST", "All (no hierarchy)", "Every contour, including holes."),
            Choice("RETR_TREE", "All, full hierarchy", "Every contour, with parent/child "
                   "relations in hierarchy."),
            Choice("RETR_CCOMP", "Two-level hierarchy", "Outer boundaries and holes."),
        ]),
        Param("method", "Approximation", "choice", "CHAIN_APPROX_SIMPLE", choices=[
            Choice("CHAIN_APPROX_SIMPLE", "Simple", "Stores only the corner points of "
                   "straight segments."),
            Choice("CHAIN_APPROX_NONE", "None", "Stores every boundary point."),
        ]),
        Param("thickness", "Line thickness", "int", 2, min=1, max=10,
              help="Thickness of the drawn outlines (−1 in code would fill them)."),
    ],
    code=lambda s, d, p, i: (
        f"contours, hierarchy = cv2.findContours({s}, cv2.{p['mode']}, cv2.{p['method']})\n"
        f'print(len(contours), "contours found")\n'
        f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)  # colour copy to draw on\n"
        f"cv2.drawContours({d}, contours, -1, (0, 255, 0), {p['thickness']})"
        f"  # -1: all contours"),
    run=_contours,
    out_name="contour_img",
    needs=_need_binary("Find contours"),
    channel_names=lambda p: ["B", "G", "R"],
)


def _hough(img, threshold, minLineLength, maxLineGap):
    lines = cv2.HoughLinesP(img, 1, np.pi / 180, threshold=threshold,
                            minLineLength=minLineLength, maxLineGap=maxLineGap)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    return out, {"Lines found": 0 if lines is None else len(lines)}


HOUGH_LINES = Operation(
    id="hough_lines", title="Detect lines (Hough)", menu="Detect",
    function="cv2.HoughLinesP", doc_url=DOC_FEATURE, separator=True,
    summary="Finds straight line segments in an edge image (usually the output of "
            "Canny) and draws them in red.",
    params=[
        Param("threshold", "Votes threshold", "int", 50, min=1, max=300,
              help="Minimum number of edge points that must lie on a line."),
        Param("minLineLength", "Minimum line length", "int", 50, min=0, max=1000),
        Param("maxLineGap", "Maximum gap", "int", 10, min=0, max=200,
              help="Largest gap between points that still counts as one line."),
    ],
    code=lambda s, d, p, i: (
        f"lines = cv2.HoughLinesP({s}, 1, np.pi / 180, threshold={p['threshold']},\n"
        f"                        minLineLength={p['minLineLength']}, "
        f"maxLineGap={p['maxLineGap']})\n"
        f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)\n"
        f"if lines is not None:\n"
        f"    for x1, y1, x2, y2 in lines.reshape(-1, 4):\n"
        f"        cv2.line({d}, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)"),
    run=_hough,
    out_name="lines_img",
    imports=("numpy",),
    needs=_need_binary("Hough line detection"),
    channel_names=lambda p: ["B", "G", "R"],
)


def _corners(img, maxCorners, qualityLevel, minDistance):
    corners = cv2.goodFeaturesToTrack(img, maxCorners=maxCorners, qualityLevel=qualityLevel,
                                      minDistance=minDistance)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if corners is not None:
        for x, y in corners.reshape(-1, 2):
            cv2.circle(out, (int(x), int(y)), 4, (0, 0, 255), -1)
    return out, {"Corners found": 0 if corners is None else len(corners)}


def _need_gray(what):
    def check(img, p):
        require_channels(img, (1,), what, GRAY_HINT)
        require_uint8(img, what)
    return check


CORNERS = Operation(
    id="corners", title="Detect corners", menu="Detect", function="cv2.goodFeaturesToTrack",
    doc_url=DOC_FEATURE, separator=True,
    summary="Finds the strongest corners (Shi-Tomasi method) and marks them with red dots. "
            "Corners are used for tracking and image alignment.",
    params=[
        Param("maxCorners", "Maximum corners", "int", 100, min=1, max=1000),
        Param("qualityLevel", "Quality level", "float", 0.01, min=0.001, max=0.5, step=0.001,
              help="Corners weaker than this fraction of the best corner are rejected."),
        Param("minDistance", "Minimum distance", "float", 10.0, min=1, max=100, step=1,
              help="Minimum distance in pixels between two corners."),
    ],
    code=lambda s, d, p, i: (
        f"corners = cv2.goodFeaturesToTrack({s}, maxCorners={p['maxCorners']}, "
        f"qualityLevel={num(p['qualityLevel'])},\n"
        f"                                  minDistance={num(p['minDistance'])})\n"
        f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)\n"
        f"if corners is not None:\n"
        f"    for x, y in corners.reshape(-1, 2):\n"
        f"        cv2.circle({d}, (int(x), int(y)), 4, (0, 0, 255), -1)"),
    run=_corners,
    out_name="corners_img",
    needs=_need_gray("Corner detection"),
    channel_names=lambda p: ["B", "G", "R"],
)

# ----------------------------------------------------------------- faces
# Haar cascades (Viola-Jones). OpenCV 5 removed them from the standard
# opencv-python package; they are still in opencv-contrib-python and in OpenCV 4.
_ALL_MODELS = {
    "haarcascade_frontalface_default.xml": "Faces (frontal)",
    "haarcascade_frontalface_alt2.xml": "Faces (frontal, alternative)",
    "haarcascade_profileface.xml": "Faces (profile)",
    "haarcascade_eye.xml": "Eyes",
    "haarcascade_smile.xml": "Smiles",
    "haarcascade_upperbody.xml": "Upper bodies",
    "haarcascade_fullbody.xml": "Full bodies",
    "haarcascade_frontalcatface.xml": "Cat faces",
    "haarcascade_russian_plate_number.xml": "Licence plates (Russian)",
}


def _cascade_folder():
    """(folder, Python expression for the folder) where the cascade files are, or None."""
    data = getattr(cv2, "data", None)
    if data is not None and os.path.isfile(os.path.join(data.haarcascades, next(iter(_ALL_MODELS)))):
        return data.haarcascades, "cv2.data.haarcascades"
    # conda installs keep them elsewhere
    for folder in (os.path.join(sys.prefix, "Library", "etc", "haarcascades"),
                   os.path.join(sys.prefix, "share", "opencv4", "haarcascades"),
                   os.path.join(sys.prefix, "Library", "share", "opencv4", "haarcascades")):
        if os.path.isfile(os.path.join(folder, next(iter(_ALL_MODELS)))):
            return folder + os.sep, repr(folder + os.sep)
    return None


_FOLDER = _cascade_folder()
HAAR_AVAILABLE = hasattr(cv2, "CascadeClassifier") and _FOLDER is not None
_MODELS = ({k: v for k, v in _ALL_MODELS.items() if os.path.isfile(os.path.join(_FOLDER[0], k))}
           if HAAR_AVAILABLE else dict(_ALL_MODELS))
HAAR_MISSING = (f"Haar cascades are not part of your OpenCV ({cv2.__version__}): OpenCV 5 moved "
                f"them to the opencv-contrib-python package. Use Detect → Detect faces (YuNet) "
                f"instead, or install opencv-contrib-python (see the README).")


@lru_cache(maxsize=16)
def _cascade(model):
    cascade = cv2.CascadeClassifier(_FOLDER[0] + model)
    if cascade.empty():
        raise OpError("The detection model (Haar cascade) could not be loaded.")
    return cascade


def _faces(img, model, scaleFactor, minNeighbors, minSize):
    objects = _cascade(model).detectMultiScale(img, scaleFactor=scaleFactor,
                                               minNeighbors=minNeighbors,
                                               minSize=(minSize, minSize))
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if channels(img) == 1 else img.copy()
    for x, y, w, h in objects:
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
    return out, {"Objects found": len(objects)}


def _faces_code(s, d, p, i):
    copy = (f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)" if i["channels"] == 1
            else f"{d} = {s}.copy()")
    folder = _FOLDER[1] if _FOLDER else "cv2.data.haarcascades"
    return (
        f'cascade = cv2.CascadeClassifier({folder} + "{p["model"]}")\n'
        f"objects = cascade.detectMultiScale({s}, scaleFactor={num(p['scaleFactor'])}, "
        f"minNeighbors={p['minNeighbors']},\n"
        f"                                   minSize=({p['minSize']}, {p['minSize']}))\n"
        f'print(len(objects), "found")\n'
        f"{copy}\n"
        f"for x, y, w, h in objects:\n"
        f"    cv2.rectangle({d}, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)")


def _check_haar(img, p):
    if not HAAR_AVAILABLE:
        raise OpError(HAAR_MISSING)
    require_channels(img, (1, 3), "Object detection")
    require_uint8(img, "Object detection")


FACES = Operation(
    id="faces", title="Detect faces, eyes, people (Haar cascade)", menu="Detect",
    function="cv2.CascadeClassifier", doc_url=DOC_CASCADE,
    summary="Classic Viola–Jones detectors (2001). Draws a green box around each object "
            "found. Not included in the standard OpenCV 5 package.",
    params=[
        Param("model", "Detect", "choice", next(iter(_MODELS)),
              choices=[Choice(k, v) for k, v in _MODELS.items()]),
        Param("scaleFactor", "Scale factor", "float", 1.1, min=1.01, max=2, step=0.01,
              help="How much the image is shrunk at each search scale. Smaller values "
                   "find more objects but are slower."),
        Param("minNeighbors", "Minimum neighbours", "int", 5, min=1, max=20,
              help="Higher values give fewer false detections."),
        Param("minSize", "Minimum size (px)", "int", 30, min=10, max=500),
    ],
    code=_faces_code,
    run=_faces,
    out_name="detected",
    needs=_check_haar,
)

# YuNet: a small neural-network face detector built into OpenCV (cv2.FaceDetectorYN,
# OpenCV >= 4.5.4, also in the standard OpenCV 5 package). Model from the OpenCV
# model zoo (MIT licence), bundled in opencv_studio/models.
YUNET_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet"


def _yunet(img, score_threshold, nms_threshold, landmarks):
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if channels(img) == 1 else img
    detector = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (bgr.shape[1], bgr.shape[0]),
                                         score_threshold, nms_threshold, 5000)
    _, faces = detector.detect(bgr)
    out = bgr.copy()
    if faces is not None:
        for f in faces:
            x, y, w, h = map(int, f[:4])
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if landmarks:
                for px, py in f[4:14].reshape(5, 2):
                    cv2.circle(out, (int(px), int(py)), 3, (0, 0, 255), -1)
    return out, {"Faces found": 0 if faces is None else len(faces)}


def _yunet_code(s, d, p, i):
    src = s
    lines = [f"model = {str(YUNET_MODEL)!r}  # from {YUNET_URL}"]
    if i["channels"] == 1:
        lines.append(f"bgr = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)  # YuNet needs 3 channels")
        src = "bgr"
    lines += [
        f"detector = cv2.FaceDetectorYN.create(model, \"\", ({src}.shape[1], {src}.shape[0]),",
        f"                                     {num(p['score_threshold'])}, "
        f"{num(p['nms_threshold'])}, 5000)",
        f"_, faces = detector.detect({src})  # one row per face: x, y, w, h, 5 landmarks, score",
        f'print(0 if faces is None else len(faces), "faces found")',
        f"{d} = {src}.copy()",
        "if faces is not None:",
        "    for f in faces:",
        "        x, y, w, h = map(int, f[:4])",
        f"        cv2.rectangle({d}, (x, y), (x + w, y + h), (0, 255, 0), 2)",
    ]
    if p["landmarks"]:
        lines += ["        for px, py in f[4:14].reshape(5, 2):  # eyes, nose tip, mouth corners",
                  f"            cv2.circle({d}, (int(px), int(py)), 3, (0, 0, 255), -1)"]
    return "\n".join(lines)


def _check_yunet(img, p):
    if not hasattr(cv2, "FaceDetectorYN"):
        raise OpError(f"YuNet needs OpenCV 4.5.4 or newer (you have {cv2.__version__}).")
    if not YUNET_MODEL.is_file():
        raise OpError(f"The YuNet model file is missing: {YUNET_MODEL}")
    require_channels(img, (1, 3), "Face detection")
    require_uint8(img, "Face detection")


YUNET = Operation(
    id="faces_yunet", title="Detect faces (YuNet, neural network)", menu="Detect",
    function="cv2.FaceDetectorYN", doc_url="https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html",
    separator=True,
    summary="A small, fast neural network built into OpenCV. Finds faces in many poses and "
            "marks eyes, nose and mouth corners. More accurate than Haar cascades.",
    params=[
        Param("score_threshold", "Confidence threshold", "float", 0.9, min=0.1, max=0.99,
              step=0.01, help="Faces with a lower confidence score are ignored."),
        Param("nms_threshold", "Overlap threshold (NMS)", "float", 0.3, min=0.05, max=0.9,
              step=0.05, help="Overlapping boxes above this overlap are merged."),
        Param("landmarks", "Show landmarks", "bool", True),
    ],
    code=_yunet_code, run=_yunet, out_name="faces_img",
    needs=_check_yunet,
    channel_names=lambda p: ["B", "G", "R"],
)


# ----------------------------------------------------------------- more detection
def _circles(img, dp, minDist, param1, param2, minRadius, maxRadius):
    circles = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=dp, minDist=minDist, param1=param1,
                               param2=param2, minRadius=minRadius, maxRadius=maxRadius)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if circles is not None:
        for x, y, r in circles.reshape(-1, 3):
            cv2.circle(out, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 2)
    return out, {"Circles found": 0 if circles is None else len(circles.reshape(-1, 3))}


HOUGH_CIRCLES = Operation(
    id="hough_circles", title="Detect circles (Hough)", menu="Detect",
    function="cv2.HoughCircles", doc_url=DOC_FEATURE,
    summary="Finds circles in a grayscale image (blur it first) and draws them in green. "
            "Canny edges are computed inside the function.",
    params=[
        Param("dp", "Accumulator resolution (dp)", "float", 1.2, min=1, max=3, step=0.1),
        Param("minDist", "Minimum distance between centres", "float", 20.0, min=1, max=500,
              step=1),
        Param("param1", "Canny upper threshold (param1)", "float", 100.0, min=1, max=300, step=1),
        Param("param2", "Votes threshold (param2)", "float", 30.0, min=1, max=200, step=1,
              help="Lower values find more (and more false) circles."),
        Param("minRadius", "Minimum radius", "int", 0, min=0, max=1000),
        Param("maxRadius", "Maximum radius", "int", 0, min=0, max=2000, help="0 = no limit."),
    ],
    code=lambda s, d, p, i: (
        f"circles = cv2.HoughCircles({s}, cv2.HOUGH_GRADIENT, dp={num(p['dp'])}, "
        f"minDist={num(p['minDist'])},\n"
        f"                           param1={num(p['param1'])}, param2={num(p['param2'])}, "
        f"minRadius={p['minRadius']}, maxRadius={p['maxRadius']})\n"
        f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)\n"
        f"if circles is not None:\n"
        f"    for x, y, r in circles.reshape(-1, 3):  # centre and radius\n"
        f"        cv2.circle({d}, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 2)"),
    run=_circles, out_name="circles_img",
    needs=_need_gray("Circle detection"),
)

_SHAPES = {
    "box": "Bounding boxes (boundingRect)",
    "rotated": "Rotated rectangles (minAreaRect)",
    "circle": "Enclosing circles (minEnclosingCircle)",
    "hull": "Convex hulls (convexHull)",
    "approx": "Simplified polygons (approxPolyDP)",
}


def _shapes(img, shape, min_area, epsilon, mode):
    contours, hierarchy = cv2.findContours(img, getattr(cv2, mode), cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for c in contours:
        if shape == "box":
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        elif shape == "rotated":
            box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.int32)
            cv2.drawContours(out, [box], 0, (0, 255, 0), 2)
        elif shape == "circle":
            (cx, cy), r = cv2.minEnclosingCircle(c)
            cv2.circle(out, (int(cx), int(cy)), int(r), (0, 255, 0), 2)
        elif shape == "hull":
            cv2.drawContours(out, [cv2.convexHull(c)], 0, (0, 255, 0), 2)
        else:
            approx = cv2.approxPolyDP(c, epsilon * cv2.arcLength(c, True), True)
            cv2.drawContours(out, [approx], 0, (0, 255, 0), 2)
    return out, {"Shapes drawn": len(contours)}


def _shapes_code(s, d, p, i):
    draw = {
        "box": ["x, y, w, h = cv2.boundingRect(c)",
                f"cv2.rectangle({d}, (x, y), (x + w, y + h), (0, 255, 0), 2)"],
        "rotated": ["box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.int32)  # 4 corners",
                    f"cv2.drawContours({d}, [box], 0, (0, 255, 0), 2)"],
        "circle": ["(cx, cy), r = cv2.minEnclosingCircle(c)",
                   f"cv2.circle({d}, (int(cx), int(cy)), int(r), (0, 255, 0), 2)"],
        "hull": [f"cv2.drawContours({d}, [cv2.convexHull(c)], 0, (0, 255, 0), 2)"],
        "approx": [f"approx = cv2.approxPolyDP(c, {num(p['epsilon'])} * cv2.arcLength(c, True), True)",
                   f"cv2.drawContours({d}, [approx], 0, (0, 255, 0), 2)"],
    }[p["shape"]]
    return "\n".join([
        f"contours, hierarchy = cv2.findContours({s}, cv2.{p['mode']}, cv2.CHAIN_APPROX_SIMPLE)",
        f"contours = [c for c in contours if cv2.contourArea(c) >= {p['min_area']}]"
        f"  # ignore small specks",
        f'print(len(contours), "shapes")',
        f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)",
        "for c in contours:",
        *("    " + ln for ln in draw),
    ])


CONTOUR_SHAPES = Operation(
    id="contour_shapes", title="Shapes around contours", menu="Detect",
    function="cv2.boundingRect, minAreaRect, convexHull...", doc_url=DOC_SHAPE,
    summary="Finds the contours of a binary image, ignores small ones, and draws a shape "
            "around each: the usual way to locate words, characters or objects.",
    params=[
        Param("shape", "Shape", "choice", "box",
              choices=[Choice(k, v) for k, v in _SHAPES.items()]),
        Param("min_area", "Minimum area (px²)", "int", 50, min=0, max=20000,
              help="Contours with a smaller area (cv2.contourArea) are skipped."),
        Param("epsilon", "Simplification (for polygons)", "float", 0.02, min=0.001, max=0.2,
              step=0.001, help="Fraction of the contour length; larger values give fewer corners."),
        Param("mode", "Retrieval mode", "choice", "RETR_EXTERNAL", choices=[
            Choice("RETR_EXTERNAL", "External only"), Choice("RETR_LIST", "All contours")]),
    ],
    code=_shapes_code, run=_shapes, out_name="shapes_img", imports=("numpy",),
    needs=_need_binary("Shapes around contours"),
    channel_names=lambda p: ["B", "G", "R"],
)


def _components(img, connectivity):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(img, connectivity=int(connectivity))
    out = cv2.applyColorMap(cv2.convertScaleAbs(labels, alpha=255 / max(n - 1, 1)),
                            cv2.COLORMAP_JET)
    out[labels == 0] = 0
    return out, {"Components": n - 1}


COMPONENTS = Operation(
    id="connected_components", title="Connected components", menu="Detect",
    function="cv2.connectedComponentsWithStats", doc_url=DOC_SHAPE,
    summary="Gives every separate white region its own number (label) and colours each "
            "label differently. stats holds the area and bounding box of each region.",
    params=[Param("connectivity", "Connectivity", "choice", "8", choices=[
        Choice("8", "8 (diagonal neighbours touch)"), Choice("4", "4 (only up/down/left/right)")])],
    code=lambda s, d, p, i: (
        f"n, labels, stats, centroids = cv2.connectedComponentsWithStats({s}, "
        f"connectivity={p['connectivity']})\n"
        f'print(n - 1, "components (label 0 is the background)")\n'
        f"{d} = cv2.applyColorMap(cv2.convertScaleAbs(labels, alpha=255 / max(n - 1, 1)), "
        f"cv2.COLORMAP_JET)\n"
        f"{d}[labels == 0] = 0  # background stays black"),
    run=_components, out_name="components",
    needs=_need_binary("Connected components"),
    channel_names=lambda p: ["B", "G", "R"],
)


def _harris(img, blockSize, ksize, k, threshold):
    response = cv2.cornerHarris(np.float32(img), blockSize, int(ksize), k)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out[response > threshold * response.max()] = (0, 0, 255)
    return out, {"Corner pixels": int((response > threshold * response.max()).sum())}


HARRIS = Operation(
    id="harris", title="Harris corners", menu="Detect", function="cv2.cornerHarris",
    doc_url=DOC_FEATURE,
    summary="Computes a corner score for every pixel and marks the strongest in red.",
    params=[
        Param("blockSize", "Neighbourhood (blockSize)", "int", 2, min=2, max=10),
        Param("ksize", "Sobel aperture", "choice", "3", choices=[
            Choice("3", "3"), Choice("5", "5"), Choice("7", "7")]),
        Param("k", "Harris k", "float", 0.04, min=0.01, max=0.2, step=0.005),
        Param("threshold", "Threshold (fraction of the strongest)", "float", 0.01, min=0.001,
              max=0.5, step=0.001),
    ],
    code=lambda s, d, p, i: (
        f"response = cv2.cornerHarris(np.float32({s}), {p['blockSize']}, {p['ksize']}, "
        f"{num(p['k'])})\n"
        f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)\n"
        f"{d}[response > {num(p['threshold'])} * response.max()] = (0, 0, 255)  # red corners"),
    run=_harris, out_name="harris_img", imports=("numpy",),
    needs=_need_gray("Harris corners"),
    channel_names=lambda p: ["B", "G", "R"],
)

_DETECTORS = {
    "ORB_create": "ORB (fast, free)",
    "SIFT_create": "SIFT (scale-invariant)",
    "AKAZE_create": "AKAZE",
    "BRISK_create": "BRISK",
    "FastFeatureDetector_create": "FAST (corners only)",
}
_DETECTORS = {k: v for k, v in _DETECTORS.items() if hasattr(cv2, k)}


def _keypoints(img, detector, rich):
    keypoints = getattr(cv2, detector)().detect(img, None)
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS if rich else cv2.DRAW_MATCHES_FLAGS_DEFAULT
    out = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0), flags=flags)
    return out, {"Keypoints": len(keypoints)}


KEYPOINTS = Operation(
    id="keypoints", title="Detect keypoints (ORB, SIFT...)", menu="Detect",
    function="cv2.ORB_create / cv2.SIFT_create", doc_url="https://docs.opencv.org/4.x/d5/d51/group__features2d__main.html",
    summary="Finds distinctive points that can be recognized again in other images; the "
            "basis of image matching, panoramas and tracking.",
    params=[
        Param("detector", "Detector", "choice", "ORB_create",
              choices=[Choice(k, v) for k, v in _DETECTORS.items()]),
        Param("rich", "Show size and orientation", "bool", True),
    ],
    code=lambda s, d, p, i: (
        f"detector = cv2.{p['detector']}()\n"
        f"keypoints = detector.detect({s}, None)\n"
        f'print(len(keypoints), "keypoints")\n'
        f"{d} = cv2.drawKeypoints({s}, keypoints, None, color=(0, 255, 0),\n"
        f"                         flags=cv2."
        f"{'DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS' if p['rich'] else 'DRAW_MATCHES_FLAGS_DEFAULT'})"),
    run=_keypoints, out_name="keypoints_img",
    needs=lambda img, p: (require_channels(img, (1, 3), "Keypoint detection"),
                          require_uint8(img, "Keypoint detection")),
    channel_names=lambda p: ["B", "G", "R"],
)


def _qr(img):
    data, points, _ = cv2.QRCodeDetector().detectAndDecode(img)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if channels(img) == 1 else img.copy()
    if points is not None:
        cv2.polylines(out, [points.astype(np.int32).reshape(-1, 2)], True, (0, 255, 0), 3)
    return out, {"QR text": data if data else "(none decoded)"}


def _qr_code(s, d, p, i):
    copy = (f"cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)" if i["channels"] == 1 else f"{s}.copy()")
    return (f"qr = cv2.QRCodeDetector()\n"
            f"data, points, _ = qr.detectAndDecode({s})\n"
            f'print("QR code text:", data)\n'
            f"{d} = {copy}\n"
            f"if points is not None:\n"
            f"    cv2.polylines({d}, [points.astype(np.int32).reshape(-1, 2)], True, (0, 255, 0), 3)")


QR = Operation(
    id="qr_code", title="Read QR code", menu="Detect", function="cv2.QRCodeDetector",
    doc_url="https://docs.opencv.org/4.x/de/dc3/classcv_1_1QRCodeDetector.html",
    summary="Finds a QR code, outlines it in green and decodes its text.",
    params=[], code=_qr_code, run=_qr, out_name="qr_img", imports=("numpy",),
    needs=lambda img, p: (require_channels(img, (1, 3), "QR code reading"),
                          require_uint8(img, "QR code reading")),
)

OPERATIONS = [CANNY, SOBEL, SCHARR, LAPLACIAN, CONTOURS, CONTOUR_SHAPES, COMPONENTS,
              HOUGH_LINES, HOUGH_CIRCLES, CORNERS, HARRIS, KEYPOINTS, YUNET, FACES, QR]
