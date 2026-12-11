"""Combine menu: operations that use two images.

The second image is an "image" parameter: any earlier step of the same pipeline
or a step of another open image. If its size or number of channels differs, it
is converted to match, and the generated code shows how.
"""

import cv2
import numpy as np

from .base import (Choice, GRAY_HINT, OpError, Operation, Param, channels, num,
                   require_channels, require_uint8)

DOC_ARRAY = "https://docs.opencv.org/4.x/d2/de8/group__core__array.html"
DOC_OBJDETECT = "https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html"
DOC_PHOTO = "https://docs.opencv.org/4.x/d7/d8b/group__photo__inpaint.html"


# ----------------------------------------------------------------- matching helpers
def adapt(img, other, what="The second image"):
    """Convert ``other`` to the channels and size of ``img``."""
    ch, och = channels(img), channels(other)
    if och != ch:
        if och == 1 and ch == 3:
            other = cv2.cvtColor(other, cv2.COLOR_GRAY2BGR)
        elif och == 3 and ch == 1:
            other = cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
        else:
            raise OpError(f"{what} has {och} channels and this image has {ch}; "
                          f"convert one of them first.")
    if other.shape[:2] != img.shape[:2]:
        other = cv2.resize(other, (img.shape[1], img.shape[0]))
    if other.dtype != img.dtype:
        raise OpError(f"Both images must have the same data type "
                      f"({img.dtype} and {other.dtype}).")
    return other


def adapt_code(s, o, info, key):
    """Code lines doing what ``adapt`` does; returns (lines, name of the matched image)."""
    lines, cur = [], o
    ch, och = info["channels"], info[f"{key}_channels"]
    if och != ch:
        conv = "COLOR_GRAY2BGR" if (och == 1 and ch == 3) else "COLOR_BGR2GRAY"
        lines.append(f"other = cv2.cvtColor({cur}, cv2.{conv})  # same channels as {s}")
        cur = "other"
    if tuple(info[f"{key}_shape"][:2]) != tuple(info["shape"][:2]):
        lines.append(f"other = cv2.resize({cur}, ({s}.shape[1], {s}.shape[0]))"
                     f"  # same size as {s}")
        cur = "other"
    return lines, cur


def _other(label="Second image", prefer="other_image", help=""):
    return Param("other", label, "image", None, prefer=prefer,
                 help=help or "Any earlier step, or a step of another open image.")


def _two_image_op(id, title, function, summary, run_expr, code_expr, out_name,
                  extra_params=(), separator=False):
    """Operations of the form dst = f(src, other, ...)."""
    def run(img, other, **p):
        return run_expr(img, adapt(img, other), **p)

    def code(s, d, p, info):
        lines, o = adapt_code(s, p["other"], info, "other")
        lines.append(f"{d} = {code_expr(s, o, p)}")
        return "\n".join(lines)

    return Operation(
        id=id, title=title, menu="Combine & Draw", function=function, doc_url=DOC_ARRAY,
        summary=summary, params=[_other(), *extra_params], code=code, run=run,
        out_name=out_name, separator=separator)


BLEND = _two_image_op(
    "blend", "Blend two images", "cv2.addWeighted",
    "Weighted sum: alpha · image + (1 − alpha) · second image. Used for overlays "
    "and transitions.",
    lambda img, o, alpha: cv2.addWeighted(img, alpha, o, round(1 - alpha, 4), 0),
    lambda s, o, p: f"cv2.addWeighted({s}, {num(p['alpha'])}, {o}, "
                    f"{num(round(1 - p['alpha'], 4))}, 0)",
    "blended",
    [Param("alpha", "Weight of this image (alpha)", "float", 0.5, min=0, max=1, step=0.05,
           help="The second image gets 1 − alpha.")])

ARITHMETIC = _two_image_op(
    "add_subtract", "Add or subtract", "cv2.add / cv2.subtract",
    "Pixel-wise addition or subtraction. OpenCV saturates the result to 0–255 "
    "(NumPy's + would wrap around instead).",
    lambda img, o, operation: getattr(cv2, operation)(img, o),
    lambda s, o, p: f"cv2.{p['operation']}({s}, {o})",
    "combined",
    [Param("operation", "Operation", "choice", "add", choices=[
        Choice("add", "Add (this + second)"),
        Choice("subtract", "Subtract (this − second)")])])

ABSDIFF = _two_image_op(
    "absdiff", "Absolute difference", "cv2.absdiff",
    "|this − second| for every pixel. Shows what changed between two images, e.g. "
    "two frames of a video or an image before and after a filter.",
    lambda img, o: cv2.absdiff(img, o),
    lambda s, o, p: f"cv2.absdiff({s}, {o})",
    "difference")

BITWISE = _two_image_op(
    "bitwise", "Bitwise AND / OR / XOR", "cv2.bitwise_and",
    "Combines two masks pixel by pixel: AND keeps what is white in both, OR what "
    "is white in either, XOR what is white in exactly one.",
    lambda img, o, operation: getattr(cv2, operation)(img, o),
    lambda s, o, p: f"cv2.{p['operation']}({s}, {o})",
    "combined",
    [Param("operation", "Operation", "choice", "bitwise_and", choices=[
        Choice("bitwise_and", "AND"), Choice("bitwise_or", "OR"), Choice("bitwise_xor", "XOR")])],
    separator=True)


# ----------------------------------------------------------------- mask-based
def _need_mask(what):
    def check(img, p):
        require_channels(img, (1,), what, "This step must be a mask (for example the "
                         "result of Threshold or Colour range mask).")
        require_uint8(img, what)
    return check


def _mask_for(mask, image):
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    return mask


def _mask_code(s, info, key):
    if tuple(info[f"{key}_shape"][:2]) != tuple(info["shape"][:2]):
        return ([f"mask = cv2.resize({s}, ({{img}}.shape[1], {{img}}.shape[0]), "
                 f"interpolation=cv2.INTER_NEAREST)"], "mask")
    return [], s


def _apply_mask_code(s, d, p, info):
    lines, m = _mask_code(s, info, "image")
    lines = [ln.replace("{img}", p["image"]) for ln in lines]
    lines.append(f"{d} = cv2.bitwise_and({p['image']}, {p['image']}, mask={m})"
                 f"  # keep pixels where the mask is white")
    return "\n".join(lines)


APPLY_MASK = Operation(
    id="apply_mask", title="Apply this mask to an image", menu="Combine & Draw",
    function="cv2.bitwise_and", doc_url=DOC_ARRAY,
    summary="Keeps the pixels of an image where this step (a mask) is white and makes "
            "the rest black. Typical use: Convert to HSV → Colour range mask → Apply mask "
            "to the original image.",
    params=[Param("image", "Image to mask", "image", None, prefer="first_step",
                  help="Usually the original image (step 0).")],
    code=_apply_mask_code,
    run=lambda img, image: cv2.bitwise_and(image, image, mask=_mask_for(img, image)),
    out_name="masked",
    needs=_need_mask("Apply mask"),
)


def _inpaint(img, image, inpaintRadius, flags):
    require_uint8(image, "Inpainting")
    require_channels(image, (1, 3), "Inpainting")
    return cv2.inpaint(image, _mask_for(img, image), inpaintRadius, getattr(cv2, flags))


def _inpaint_code(s, d, p, info):
    lines, m = _mask_code(s, info, "image")
    lines = [ln.replace("{img}", p["image"]) for ln in lines]
    lines.append(f"{d} = cv2.inpaint({p['image']}, {m}, {p['inpaintRadius']}, "
                 f"cv2.{p['flags']})  # fill the white areas of the mask")
    return "\n".join(lines)


INPAINT = Operation(
    id="inpaint", title="Inpaint (repair) masked area", menu="Combine & Draw",
    function="cv2.inpaint", doc_url=DOC_PHOTO,
    summary="Fills the white areas of this mask in an image using the surrounding "
            "pixels. Removes scratches, text or small objects.",
    params=[
        Param("image", "Image to repair", "image", None, prefer="first_step"),
        Param("inpaintRadius", "Radius", "int", 3, min=1, max=30,
              help="Neighbourhood considered around each filled pixel."),
        Param("flags", "Method", "choice", "INPAINT_TELEA", choices=[
            Choice("INPAINT_TELEA", "Telea (fast marching)"),
            Choice("INPAINT_NS", "Navier–Stokes")]),
    ],
    code=_inpaint_code, run=_inpaint, out_name="repaired",
    needs=_need_mask("Inpaint"),
)


# ----------------------------------------------------------------- template matching
_TM = {"TM_CCOEFF_NORMED": "max", "TM_CCORR_NORMED": "max", "TM_SQDIFF_NORMED": "min"}


def _template(img, other, method):
    other = _convert_channels(img, other)
    th, tw = other.shape[:2]
    if th > img.shape[0] or tw > img.shape[1]:
        raise OpError("The template must be smaller than the image. Crop it first "
                      "(Image → Crop on the template's pipeline).")
    match = cv2.matchTemplate(img, other, getattr(cv2, method))
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(match)
    top_left = min_loc if _TM[method] == "min" else max_loc
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if channels(img) == 1 else img.copy()
    cv2.rectangle(out, top_left, (top_left[0] + tw, top_left[1] + th), (0, 0, 255), 2)
    score = min_val if _TM[method] == "min" else max_val
    return out, {"Best match at (x, y)": f"{top_left}", "Score": round(float(score), 4)}


def _convert_channels(img, other):
    ch, och = channels(img), channels(other)
    if och == ch:
        return other
    if och == 1 and ch == 3:
        return cv2.cvtColor(other, cv2.COLOR_GRAY2BGR)
    if och == 3 and ch == 1:
        return cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
    raise OpError("The template and the image need the same number of channels.")


def _template_code(s, d, p, info):
    t = p["other"]
    lines = []
    ch, och = info["channels"], info["other_channels"]
    if och != ch:
        conv = "COLOR_GRAY2BGR" if (och == 1 and ch == 3) else "COLOR_BGR2GRAY"
        lines.append(f"other = cv2.cvtColor({t}, cv2.{conv})  # same channels as {s}")
        t = "other"
    best = "min_loc" if _TM[p["method"]] == "min" else "max_loc"
    score = "min_val" if _TM[p["method"]] == "min" else "max_val"
    copy = (f"cv2.cvtColor({s}, cv2.COLOR_GRAY2BGR)" if ch == 1 else f"{s}.copy()")
    lines += [
        f"match = cv2.matchTemplate({s}, {t}, cv2.{p['method']})",
        "min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(match)",
        f"top_left = {best}  # best match ({'lowest' if best == 'min_loc' else 'highest'} score)",
        f"th, tw = {t}.shape[:2]",
        f"{d} = {copy}",
        f"cv2.rectangle({d}, top_left, (top_left[0] + tw, top_left[1] + th), (0, 0, 255), 2)",
        f'print("best match at", top_left, "score", {score})',
    ]
    return "\n".join(lines)


TEMPLATE = Operation(
    id="template_match", title="Find template (template matching)", menu="Combine & Draw",
    function="cv2.matchTemplate", doc_url=DOC_OBJDETECT, separator=True,
    summary="Slides a small image (the template) over this image and marks the place "
            "where it fits best with a red box.",
    params=[
        _other("Template", help="A smaller image to look for, e.g. a crop of another image."),
        Param("method", "Method", "choice", "TM_CCOEFF_NORMED", choices=[
            Choice("TM_CCOEFF_NORMED", "Correlation coefficient (normalized)",
                   "Best match = highest score (1.0 is perfect)."),
            Choice("TM_CCORR_NORMED", "Cross-correlation (normalized)",
                   "Best match = highest score."),
            Choice("TM_SQDIFF_NORMED", "Squared difference (normalized)",
                   "Best match = lowest score (0.0 is perfect)."),
        ]),
    ],
    code=_template_code, run=_template, out_name="found",
)

OPERATIONS = [BLEND, ARITHMETIC, ABSDIFF, BITWISE, APPLY_MASK, INPAINT, TEMPLATE]
