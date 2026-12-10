"""Image menu: size, orientation and cropping."""

import cv2
import numpy as np

from .base import Choice, Operation, Param, color_code, num

DOC_TRANSFORM = "https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html"
DOC_ARRAY = "https://docs.opencv.org/4.x/d2/de8/group__core__array.html"

_INTERP = [
    Choice("INTER_LINEAR", "Bilinear (default)", "Good general-purpose choice."),
    Choice("INTER_AREA", "Area", "Best for shrinking: averages pixels and avoids moiré."),
    Choice("INTER_CUBIC", "Bicubic", "Smoother results when enlarging; slower."),
    Choice("INTER_NEAREST", "Nearest neighbour", "Fastest; blocky when enlarging. "
           "Keeps label/mask values unchanged."),
    Choice("INTER_LANCZOS4", "Lanczos", "Sharpest enlargement; slowest."),
]

RESIZE = Operation(
    id="resize", title="Resize", menu="Image", function="cv2.resize",
    doc_url=DOC_TRANSFORM,
    summary="Changes the width and height of the image by a scale factor.",
    params=[
        Param("scale", "Scale factor (fx = fy)", "float", 0.5, min=0.05, max=4, step=0.05,
              help="0.5 halves the width and height; 2 doubles them."),
        Param("interpolation", "Interpolation", "choice", "INTER_LINEAR", choices=_INTERP,
              help="How new pixel values are computed."),
    ],
    code=lambda s, d, p, i: (f"{d} = cv2.resize({s}, None, fx={num(p['scale'])}, "
                             f"fy={num(p['scale'])}, interpolation=cv2.{p['interpolation']})"),
    run=lambda img, scale, interpolation: cv2.resize(
        img, None, fx=scale, fy=scale, interpolation=getattr(cv2, interpolation)),
    out_name="resized",
)

ROTATE90 = Operation(
    id="rotate90", title="Rotate 90° / 180°", menu="Image", function="cv2.rotate",
    doc_url=DOC_ARRAY, separator=True,
    summary="Rotates the image by a multiple of 90 degrees without losing any pixels.",
    params=[Param("rotateCode", "Rotation", "choice", "ROTATE_90_CLOCKWISE", choices=[
        Choice("ROTATE_90_CLOCKWISE", "90° clockwise"),
        Choice("ROTATE_180", "180°"),
        Choice("ROTATE_90_COUNTERCLOCKWISE", "90° counter-clockwise"),
    ])],
    code=lambda s, d, p, i: f"{d} = cv2.rotate({s}, cv2.{p['rotateCode']})",
    run=lambda img, rotateCode: cv2.rotate(img, getattr(cv2, rotateCode)),
    out_name="rotated",
)


def _rotate(img, angle, scale):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, M, (w, h))


ROTATE = Operation(
    id="rotate_angle", title="Rotate by angle", menu="Image",
    function="cv2.getRotationMatrix2D + cv2.warpAffine", doc_url=DOC_TRANSFORM,
    summary="Rotates around the centre by any angle. Corners that leave the frame "
            "are cut off and empty areas become black.",
    params=[
        Param("angle", "Angle (degrees)", "float", 30.0, min=-180, max=180, step=1,
              help="Positive values rotate counter-clockwise."),
        Param("scale", "Scale", "float", 1.0, min=0.1, max=3, step=0.05,
              help="Zoom applied together with the rotation."),
    ],
    code=lambda s, d, p, i: (
        f"h, w = {s}.shape[:2]\n"
        f"M = cv2.getRotationMatrix2D((w / 2, h / 2), {num(p['angle'])}, {num(p['scale'])})"
        f"  # 2x3 affine matrix\n"
        f"{d} = cv2.warpAffine({s}, M, (w, h))"),
    run=_rotate,
    out_name="rotated",
)

FLIP = Operation(
    id="flip", title="Flip", menu="Image", function="cv2.flip", doc_url=DOC_ARRAY,
    summary="Mirrors the image horizontally, vertically or both.",
    params=[Param("flipCode", "Direction (flipCode)", "choice", "1", choices=[
        Choice("1", "Horizontal (1)", "Mirror left ↔ right."),
        Choice("0", "Vertical (0)", "Upside down."),
        Choice("-1", "Both (-1)", "Same as rotating by 180°."),
    ])],
    code=lambda s, d, p, i: f"{d} = cv2.flip({s}, {p['flipCode']})",
    run=lambda img, flipCode: cv2.flip(img, int(flipCode)),
    out_name="flipped",
)

CROP = Operation(
    id="crop", title="Crop", menu="Image", function="NumPy slicing", doc_url=DOC_ARRAY,
    separator=True,
    summary="Keeps a rectangle of the image. OpenCV images are NumPy arrays, so "
            "cropping is slicing: rows (y) first, then columns (x).",
    params=[
        Param("x", "x (left)", "int", lambda sh: sh[1] // 4, min=0,
              max=lambda sh: sh[1] - 1),
        Param("y", "y (top)", "int", lambda sh: sh[0] // 4, min=0,
              max=lambda sh: sh[0] - 1),
        Param("w", "Width", "int", lambda sh: max(1, sh[1] // 2), min=1, max="width"),
        Param("h", "Height", "int", lambda sh: max(1, sh[0] // 2), min=1, max="height"),
    ],
    code=lambda s, d, p, i: (f"{d} = {s}[{p['y']}:{p['y'] + p['h']}, "
                             f"{p['x']}:{p['x'] + p['w']}]  # [y1:y2, x1:x2]"),
    run=lambda img, x, y, w, h: np.ascontiguousarray(img[y:y + h, x:x + w]),
    out_name="cropped",
)

RESIZE_TO = Operation(
    id="resize_to", title="Resize to exact size", menu="Image", function="cv2.resize",
    doc_url=DOC_TRANSFORM,
    summary="Resizes to a given width and height (the aspect ratio may change).",
    params=[
        Param("width", "Width (px)", "int", lambda sh: max(1, sh[1] // 2), min=1, max=8000),
        Param("height", "Height (px)", "int", lambda sh: max(1, sh[0] // 2), min=1, max=8000),
        Param("interpolation", "Interpolation", "choice", "INTER_AREA", choices=_INTERP),
    ],
    code=lambda s, d, p, i: (f"{d} = cv2.resize({s}, ({p['width']}, {p['height']}), "
                             f"interpolation=cv2.{p['interpolation']})  # (width, height)"),
    run=lambda img, width, height, interpolation: cv2.resize(
        img, (width, height), interpolation=getattr(cv2, interpolation)),
    out_name="resized",
)

_PYR = {"pyrDown": ("Half size", "Blurs, then removes every second row and column."),
        "pyrUp": ("Double size", "Doubles the size, then blurs.")}

PYRAMID = Operation(
    id="pyramid", title="Image pyramid (half / double)", menu="Image",
    function="cv2.pyrDown / cv2.pyrUp", doc_url="https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html",
    summary="One level of a Gaussian image pyramid, used in multi-scale processing.",
    params=[Param("direction", "Direction", "choice", "pyrDown",
                  choices=[Choice(k, v[0], v[1]) for k, v in _PYR.items()])],
    code=lambda s, d, p, i: f"{d} = cv2.{p['direction']}({s})",
    run=lambda img, direction: getattr(cv2, direction)(img),
    out_name=lambda p: "smaller" if p["direction"] == "pyrDown" else "larger",
)


def _translate(img, tx, ty):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (w, h))


TRANSLATE = Operation(
    id="translate", title="Shift (translate)", menu="Image", function="cv2.warpAffine",
    doc_url=DOC_TRANSFORM,
    summary="Moves the image by tx pixels to the right and ty pixels down, using a 2×3 "
            "affine matrix.",
    params=[Param("tx", "Shift right (tx)", "int", lambda sh: sh[1] // 10,
                  min=lambda sh: -sh[1], max="width"),
            Param("ty", "Shift down (ty)", "int", lambda sh: sh[0] // 10,
                  min=lambda sh: -sh[0], max="height")],
    code=lambda s, d, p, i: (f"h, w = {s}.shape[:2]\n"
                             f"M = np.float32([[1, 0, {p['tx']}], [0, 1, {p['ty']}]])"
                             f"  # [[1, 0, tx], [0, 1, ty]]\n"
                             f"{d} = cv2.warpAffine({s}, M, (w, h))"),
    run=_translate, out_name="shifted", imports=("numpy",),
)


def _perspective(img, x1, y1, x2, y2, x3, y3, x4, y4, out_w, out_h):
    src_pts = np.float32([[x1, y1], [x2, y2], [x3, y3], [x4, y4]])
    dst_pts = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(img, M, (out_w, out_h))


def _corner(n, label, fx, fy):
    return [Param(f"x{n}", f"{label} x", "int", lambda sh: int(sh[1] * fx), min=0,
                  max=lambda sh: sh[1] - 1),
            Param(f"y{n}", f"{label} y", "int", lambda sh: int(sh[0] * fy), min=0,
                  max=lambda sh: sh[0] - 1)]


PERSPECTIVE = Operation(
    id="perspective", title="Perspective correction", menu="Image",
    function="cv2.getPerspectiveTransform + cv2.warpPerspective", doc_url=DOC_TRANSFORM,
    summary="Maps four corners (for example of a photographed page) to a straight "
            "rectangle: a 'scanner' view of a document.",
    params=[*_corner(1, "Top-left", 0.1, 0.1), *_corner(2, "Top-right", 0.9, 0.1),
            *_corner(3, "Bottom-right", 0.9, 0.9), *_corner(4, "Bottom-left", 0.1, 0.9),
            Param("out_w", "Output width", "int", "width", min=10, max=8000),
            Param("out_h", "Output height", "int", "height", min=10, max=8000)],
    code=lambda s, d, p, i: (
        f"src_pts = np.float32([[{p['x1']}, {p['y1']}], [{p['x2']}, {p['y2']}], "
        f"[{p['x3']}, {p['y3']}], [{p['x4']}, {p['y4']}]])  # TL, TR, BR, BL\n"
        f"dst_pts = np.float32([[0, 0], [{p['out_w']} - 1, 0], "
        f"[{p['out_w']} - 1, {p['out_h']} - 1], [0, {p['out_h']} - 1]])\n"
        f"M = cv2.getPerspectiveTransform(src_pts, dst_pts)  # 3x3 homography\n"
        f"{d} = cv2.warpPerspective({s}, M, ({p['out_w']}, {p['out_h']}))"),
    run=_perspective, out_name="warped", imports=("numpy",),
)

_BORDERS = [
    Choice("BORDER_CONSTANT", "Constant colour"),
    Choice("BORDER_REPLICATE", "Replicate edge pixels"),
    Choice("BORDER_REFLECT", "Reflect (mirror)"),
    Choice("BORDER_REFLECT_101", "Reflect 101 (OpenCV's default for filters)"),
    Choice("BORDER_WRAP", "Wrap around"),
]


def _pad(img, top, bottom, left, right, borderType, value):
    if borderType == "BORDER_CONSTANT":
        return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                  value=tuple(value))
    return cv2.copyMakeBorder(img, top, bottom, left, right, getattr(cv2, borderType))


def _pad_code(s, d, p, i):
    value = (f", value={color_code(p['value'])}" if p["borderType"] == "BORDER_CONSTANT"
             else "")
    return (f"{d} = cv2.copyMakeBorder({s}, {p['top']}, {p['bottom']}, {p['left']}, "
            f"{p['right']}, cv2.{p['borderType']}{value})")


PAD = Operation(
    id="pad", title="Add border (padding)", menu="Image", function="cv2.copyMakeBorder",
    doc_url="https://docs.opencv.org/4.x/d2/de8/group__core__array.html",
    summary="Adds pixels around the image. The border types are the same ones filters "
            "use at the image edges.",
    params=[Param("top", "Top", "int", 20, min=0, max=500),
            Param("bottom", "Bottom", "int", 20, min=0, max=500),
            Param("left", "Left", "int", 20, min=0, max=500),
            Param("right", "Right", "int", 20, min=0, max=500),
            Param("borderType", "Border type", "choice", "BORDER_CONSTANT", choices=_BORDERS),
            Param("value", "Colour (constant border)", "color", [255, 255, 255])],
    code=_pad_code, run=_pad, out_name="padded",
)

OPERATIONS = [RESIZE, RESIZE_TO, PYRAMID, ROTATE90, ROTATE, FLIP, TRANSLATE, CROP,
              PERSPECTIVE, PAD]
