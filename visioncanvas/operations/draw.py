"""Draw menu: shapes and text.

OpenCV's drawing functions change the image they are given, so the generated
code first makes a copy (a colour copy if the image is grayscale).
"""

import cv2

from .base import Choice, Operation, Param, channels, color_code, num

DOC = "https://docs.opencv.org/4.x/d6/d6e/group__imgproc__draw.html"


def _canvas(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if channels(img) == 1 else img.copy()


def _canvas_code(s, d, info):
    if info["channels"] == 1:
        return f"{d} = cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)  # colour copy to draw on"
    return f"{d} = {s}.copy()  # drawing changes the image, so work on a copy"


def _color(img, c):
    """BGR colour; on images with transparency also make the drawing opaque."""
    return (c[0], c[1], c[2], 255) if channels(img) == 4 else (c[0], c[1], c[2])


def _color_code(info, c):
    return f"({c[0]}, {c[1]}, {c[2]}, 255)" if info["channels"] == 4 else color_code(c)


_COLOR = Param("color", "Colour", "color", [0, 0, 255], help="Stored as (B, G, R).")


def _thickness(default=2, allow_fill=True):
    return Param("thickness", "Thickness", "int", default, min=-1 if allow_fill else 1, max=30,
                 help="−1 fills the shape." if allow_fill else "")


def _x(name, label, default):
    return Param(name, label, "int", default, min=0, max=lambda sh: sh[1] - 1)


def _y(name, label, default):
    return Param(name, label, "int", default, min=0, max=lambda sh: sh[0] - 1)


def _rect(img, x1, y1, x2, y2, color, thickness):
    out = _canvas(img)
    cv2.rectangle(out, (x1, y1), (x2, y2), _color(img, color), thickness)
    return out


RECTANGLE = Operation(
    id="draw_rectangle", title="Rectangle", menu="Combine & Draw", function="cv2.rectangle",
    doc_url=DOC, separator=True, summary="Draws a rectangle from corner (x1, y1) to corner (x2, y2).",
    params=[_x("x1", "x1 (left)", lambda sh: sh[1] // 4), _y("y1", "y1 (top)", lambda sh: sh[0] // 4),
            _x("x2", "x2 (right)", lambda sh: sh[1] * 3 // 4),
            _y("y2", "y2 (bottom)", lambda sh: sh[0] * 3 // 4), _COLOR, _thickness()],
    code=lambda s, d, p, i: (_canvas_code(s, d, i) + "\n" +
                             f"cv2.rectangle({d}, ({p['x1']}, {p['y1']}), ({p['x2']}, {p['y2']}), "
                             f"{_color_code(i, p['color'])}, {p['thickness']})"),
    run=_rect, out_name="drawn",
)


def _circle(img, cx, cy, radius, color, thickness):
    out = _canvas(img)
    cv2.circle(out, (cx, cy), radius, _color(img, color), thickness)
    return out


CIRCLE = Operation(
    id="draw_circle", title="Circle", menu="Combine & Draw", function="cv2.circle", doc_url=DOC,
    summary="Draws a circle with the given centre and radius.",
    params=[_x("cx", "Centre x", lambda sh: sh[1] // 2), _y("cy", "Centre y", lambda sh: sh[0] // 2),
            Param("radius", "Radius", "int", lambda sh: max(1, min(sh[:2]) // 4), min=1,
                  max=lambda sh: max(sh[:2])),
            _COLOR, _thickness()],
    code=lambda s, d, p, i: (_canvas_code(s, d, i) + "\n" +
                             f"cv2.circle({d}, ({p['cx']}, {p['cy']}), {p['radius']}, "
                             f"{_color_code(i, p['color'])}, {p['thickness']})"),
    run=_circle, out_name="drawn",
)


def _line(img, x1, y1, x2, y2, color, thickness, arrow):
    out = _canvas(img)
    fn = cv2.arrowedLine if arrow else cv2.line
    fn(out, (x1, y1), (x2, y2), _color(img, color), thickness)
    return out


LINE = Operation(
    id="draw_line", title="Line or arrow", menu="Combine & Draw", function="cv2.line", doc_url=DOC,
    summary="Draws a straight line (or an arrow) between two points.",
    params=[_x("x1", "x1", lambda sh: sh[1] // 8), _y("y1", "y1", lambda sh: sh[0] // 8),
            _x("x2", "x2", lambda sh: sh[1] * 7 // 8), _y("y2", "y2", lambda sh: sh[0] * 7 // 8),
            _COLOR, _thickness(3, allow_fill=False),
            Param("arrow", "Arrow head (cv2.arrowedLine)", "bool", False)],
    code=lambda s, d, p, i: (_canvas_code(s, d, i) + "\n" +
                             f"cv2.{'arrowedLine' if p['arrow'] else 'line'}({d}, "
                             f"({p['x1']}, {p['y1']}), ({p['x2']}, {p['y2']}), "
                             f"{_color_code(i, p['color'])}, {p['thickness']})"),
    run=_line, out_name="drawn",
)

_FONTS = [
    Choice("FONT_HERSHEY_SIMPLEX", "Simplex (sans-serif)"),
    Choice("FONT_HERSHEY_DUPLEX", "Duplex"),
    Choice("FONT_HERSHEY_COMPLEX", "Complex (serif)"),
    Choice("FONT_HERSHEY_TRIPLEX", "Triplex"),
    Choice("FONT_HERSHEY_SCRIPT_SIMPLEX", "Script (handwriting style)"),
    Choice("FONT_HERSHEY_PLAIN", "Plain (small)"),
]


def _text(img, text, x, y, fontFace, fontScale, color, thickness):
    out = _canvas(img)
    cv2.putText(out, text, (x, y), getattr(cv2, fontFace), fontScale, _color(img, color),
                thickness, cv2.LINE_AA)
    return out


TEXT = Operation(
    id="draw_text", title="Text", menu="Combine & Draw", function="cv2.putText", doc_url=DOC,
    summary="Writes text; (x, y) is the bottom-left corner of the first letter. "
            "OpenCV's built-in fonts support English letters only.",
    params=[Param("text", "Text", "text", "OpenCV"),
            _x("x", "x", lambda sh: sh[1] // 10), _y("y", "y (baseline)", lambda sh: sh[0] // 2),
            Param("fontFace", "Font", "choice", "FONT_HERSHEY_SIMPLEX", choices=_FONTS),
            Param("fontScale", "Size (fontScale)", "float", 1.5, min=0.2, max=10, step=0.1),
            _COLOR, _thickness(2, allow_fill=False)],
    code=lambda s, d, p, i: (_canvas_code(s, d, i) + "\n" +
                             f"cv2.putText({d}, {p['text']!r}, ({p['x']}, {p['y']}), "
                             f"cv2.{p['fontFace']}, {num(p['fontScale'])},\n"
                             f"            {_color_code(i, p['color'])}, {p['thickness']}, "
                             f"cv2.LINE_AA)"),
    run=_text, out_name="drawn",
)

OPERATIONS = [RECTANGLE, CIRCLE, LINE, TEXT]
