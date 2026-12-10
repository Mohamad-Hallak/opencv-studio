"""Filter menu: smoothing and sharpening."""

import cv2
import numpy as np

from .base import (Choice, OpError, Operation, Param, channels, num, require_channels,
                   require_uint8)

DOC = "https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html"

BLUR = Operation(
    id="blur", title="Average blur", menu="Filter", function="cv2.blur", doc_url=DOC,
    summary="Replaces each pixel by the mean of the pixels in a ksize × ksize box.",
    params=[Param("ksize", "Kernel size", "int", 5, min=1, max=51,
                  help="Size of the averaging box. Larger values blur more.")],
    code=lambda s, d, p, i: f"{d} = cv2.blur({s}, ({p['ksize']}, {p['ksize']}))",
    run=lambda img, ksize: cv2.blur(img, (ksize, ksize)),
    out_name="blurred",
)

GAUSSIAN = Operation(
    id="gaussian_blur", title="Gaussian blur", menu="Filter", function="cv2.GaussianBlur",
    doc_url=DOC,
    summary="Weighted average in which nearby pixels count more. The most common way "
            "to reduce noise before thresholding or edge detection.",
    params=[
        Param("ksize", "Kernel size", "int", 5, min=1, max=51, step=2, odd=True,
              help="Must be odd. Larger values blur more."),
        Param("sigmaX", "sigmaX", "float", 0.0, min=0, max=20, step=0.1,
              help="Standard deviation of the Gaussian. 0 lets OpenCV compute it "
                   "from the kernel size."),
    ],
    code=lambda s, d, p, i: (f"{d} = cv2.GaussianBlur({s}, ({p['ksize']}, {p['ksize']}), "
                             f"sigmaX={num(p['sigmaX'])})"),
    run=lambda img, ksize, sigmaX: cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigmaX),
    out_name="blurred",
)


def _check_median(img, p):
    if p["ksize"] > 5 and img.dtype != np.uint8:
        raise OpError("Median blur with a kernel larger than 5 needs an 8-bit image.")


MEDIAN = Operation(
    id="median_blur", title="Median blur", menu="Filter", function="cv2.medianBlur",
    doc_url=DOC,
    summary="Replaces each pixel by the median of its neighbourhood. Excellent for "
            "salt-and-pepper noise and keeps edges sharper than averaging.",
    params=[Param("ksize", "Kernel size", "int", 5, min=3, max=31, step=2, odd=True,
                  help="Must be odd.")],
    code=lambda s, d, p, i: f"{d} = cv2.medianBlur({s}, {p['ksize']})",
    run=lambda img, ksize: cv2.medianBlur(img, ksize),
    out_name="median",
    needs=_check_median,
)

BILATERAL = Operation(
    id="bilateral", title="Bilateral filter", menu="Filter", function="cv2.bilateralFilter",
    doc_url=DOC,
    summary="Smooths flat areas while keeping edges sharp, by averaging only pixels "
            "that are both close and similar in colour. Slower than other blurs.",
    params=[
        Param("d", "Diameter (d)", "int", 9, min=1, max=25,
              help="Size of the pixel neighbourhood."),
        Param("sigmaColor", "sigmaColor", "float", 75.0, min=1, max=250, step=1,
              help="How different colours may be and still be averaged together."),
        Param("sigmaSpace", "sigmaSpace", "float", 75.0, min=1, max=250, step=1,
              help="How far apart pixels may be and still influence each other."),
    ],
    code=lambda s, d, p, i: (f"{d} = cv2.bilateralFilter({s}, {p['d']}, "
                             f"{num(p['sigmaColor'])}, {num(p['sigmaSpace'])})"),
    run=lambda img, d, sigmaColor, sigmaSpace: cv2.bilateralFilter(img, d, sigmaColor,
                                                                   sigmaSpace),
    out_name="smoothed",
    needs=lambda img, p: require_channels(img, (1, 3), "Bilateral filter"),
)


def _sharpen(img, amount):
    a = amount
    kernel = np.array([[0, -a, 0], [-a, 1 + 4 * a, -a], [0, -a, 0]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


SHARPEN = Operation(
    id="sharpen", title="Sharpen", menu="Filter", function="cv2.filter2D", doc_url=DOC,
    separator=True,
    summary="Convolves the image with a sharpening kernel. filter2D applies any "
            "kernel you define, so this is also how custom filters are written.",
    params=[Param("amount", "Amount", "float", 1.0, min=0.1, max=3, step=0.1,
                  help="Weight of the neighbours that are subtracted.")],
    code=lambda s, d, p, i: (
        f"a = {num(p['amount'])}  # sharpening amount\n"
        f"kernel = np.array([[0, -a, 0], [-a, 1 + 4 * a, -a], [0, -a, 0]], dtype=np.float32)\n"
        f"{d} = cv2.filter2D({s}, -1, kernel)  # -1: same depth as the input"),
    run=_sharpen,
    out_name="sharpened",
    imports=("numpy",),
)

DOC_PHOTO = "https://docs.opencv.org/4.x/d1/d79/group__photo__denoise.html"
DOC_NPR = "https://docs.opencv.org/4.x/df/dac/group__photo__render.html"


def _denoise(img, h, templateWindowSize, searchWindowSize):
    if channels(img) == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, templateWindowSize,
                                               searchWindowSize)
    return cv2.fastNlMeansDenoising(img, None, h, templateWindowSize, searchWindowSize)


def _denoise_code(s, d, p, i):
    if i["channels"] == 3:
        return (f"{d} = cv2.fastNlMeansDenoisingColored({s}, None, {num(p['h'])}, "
                f"{num(p['h'])}, {p['templateWindowSize']}, {p['searchWindowSize']})")
    return (f"{d} = cv2.fastNlMeansDenoising({s}, None, {num(p['h'])}, "
            f"{p['templateWindowSize']}, {p['searchWindowSize']})")


DENOISE = Operation(
    id="denoise", title="Non-local means denoising", menu="Filter",
    function="cv2.fastNlMeansDenoising", doc_url=DOC_PHOTO, separator=True,
    summary="Removes noise by averaging similar patches from the whole neighbourhood, "
            "not just adjacent pixels. Very effective, but slow on large images.",
    params=[
        Param("h", "Strength (h)", "float", 10.0, min=1, max=40, step=1,
              help="Higher values remove more noise and more detail."),
        Param("templateWindowSize", "Patch size", "int", 7, min=3, max=15, step=2, odd=True),
        Param("searchWindowSize", "Search window", "int", 21, min=7, max=35, step=2, odd=True,
              help="Larger windows are slower."),
    ],
    code=_denoise_code, run=_denoise, out_name="denoised",
    needs=lambda img, p: (require_uint8(img, "Denoising"),
                          require_channels(img, (1, 3), "Denoising")),
)


def _unsharp(img, sigma, amount):
    soft = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, soft, -amount, 0)


UNSHARP = Operation(
    id="unsharp", title="Unsharp mask", menu="Filter",
    function="cv2.GaussianBlur + cv2.addWeighted", doc_url=DOC,
    summary="The classic photographic sharpening: image + amount · (image − blurred image).",
    params=[Param("sigma", "Radius (sigma)", "float", 2.0, min=0.5, max=20, step=0.5),
            Param("amount", "Amount", "float", 1.0, min=0.1, max=5, step=0.1)],
    code=lambda s, d, p, i: (
        f"soft = cv2.GaussianBlur({s}, (0, 0), {num(p['sigma'])})  # (0, 0): size from sigma\n"
        f"{d} = cv2.addWeighted({s}, 1 + {num(p['amount'])}, soft, -{num(p['amount'])}, 0)"),
    run=_unsharp, out_name="sharpened",
)


def _need_color8(what):
    def check(img, p):
        require_channels(img, (3,), what, "These effects need a colour (BGR) image.")
        require_uint8(img, what)
    return check


def _sigma_params(sigma_s, sigma_r):
    return [Param("sigma_s", "Spatial extent (sigma_s)", "float", sigma_s, min=1, max=200, step=1,
                  help="How far (in pixels) the effect reaches."),
            Param("sigma_r", "Colour range (sigma_r)", "float", sigma_r, min=0.01, max=1,
                  step=0.01, help="How different colours may be and still be smoothed together.")]


def _effect(id, title, function, summary, sigma_s, sigma_r, out_name):
    """Photo effects of the form dst = cv2.function(src, sigma_s=..., sigma_r=...)."""
    fn = getattr(cv2, function)
    return Operation(
        id=id, title=title, menu="Filter", function=f"cv2.{function}", doc_url=DOC_NPR,
        summary=summary, params=_sigma_params(sigma_s, sigma_r),
        code=lambda s, d, p, i: (f"{d} = cv2.{function}({s}, sigma_s={num(p['sigma_s'])}, "
                                 f"sigma_r={num(p['sigma_r'])})"),
        run=lambda img, sigma_s, sigma_r: fn(img, sigma_s=sigma_s, sigma_r=sigma_r),
        out_name=out_name, needs=_need_color8(title))


STYLIZE = _effect("stylization", "Stylization (watercolour)", "stylization",
                  "Turns the photo into a painting-like image with flat colour regions.",
                  60.0, 0.45, "stylized")
DETAIL = _effect("detail_enhance", "Detail enhancement", "detailEnhance",
                 "Boosts fine detail and texture.", 10.0, 0.15, "detailed")

EDGE_PRESERVE = Operation(
    id="edge_preserving", title="Edge-preserving smoothing", menu="Filter",
    function="cv2.edgePreservingFilter", doc_url=DOC_NPR,
    summary="Smooths textures while keeping strong edges, like a fast bilateral filter.",
    params=[Param("flags", "Algorithm", "choice", "RECURS_FILTER", choices=[
                Choice("RECURS_FILTER", "Recursive filter (faster)"),
                Choice("NORMCONV_FILTER", "Normalized convolution (smoother)")]),
            *_sigma_params(60.0, 0.4)],
    code=lambda s, d, p, i: (f"{d} = cv2.edgePreservingFilter({s}, flags=cv2.{p['flags']}, "
                             f"sigma_s={num(p['sigma_s'])}, sigma_r={num(p['sigma_r'])})"),
    run=lambda img, flags, sigma_s, sigma_r: cv2.edgePreservingFilter(
        img, flags=getattr(cv2, flags), sigma_s=sigma_s, sigma_r=sigma_r),
    out_name="smoothed", needs=_need_color8("Edge-preserving smoothing"),
)


def _sketch(img, sigma_s, sigma_r, shade_factor, output):
    sketch_gray, sketch_color = cv2.pencilSketch(img, sigma_s=sigma_s, sigma_r=sigma_r,
                                                 shade_factor=shade_factor)
    return sketch_gray if output == "gray" else sketch_color


SKETCH = Operation(
    id="pencil_sketch", title="Pencil sketch", menu="Filter", function="cv2.pencilSketch",
    doc_url=DOC_NPR,
    summary="Makes a pencil drawing. The function returns two images: a grayscale and a "
            "colour sketch.",
    params=[Param("sigma_s", "Spatial extent (sigma_s)", "float", 60.0, min=1, max=200, step=1),
            Param("sigma_r", "Colour range (sigma_r)", "float", 0.07, min=0.01, max=1,
                  step=0.01),
            Param("shade_factor", "Shading", "float", 0.05, min=0, max=0.1, step=0.005),
            Param("output", "Show", "choice", "gray", choices=[
                Choice("gray", "Grayscale sketch"), Choice("color", "Colour sketch")])],
    code=lambda s, d, p, i: (
        f"sketch_gray, sketch_color = cv2.pencilSketch({s}, sigma_s={num(p['sigma_s'])}, "
        f"sigma_r={num(p['sigma_r'])},\n"
        f"                                             shade_factor={num(p['shade_factor'])})\n"
        f"{d} = sketch_{p['output']}"),
    run=_sketch, out_name="sketch",
    needs=_need_color8("Pencil sketch"),
)

OPERATIONS = [BLUR, GAUSSIAN, MEDIAN, BILATERAL, SHARPEN, UNSHARP, DENOISE,
              EDGE_PRESERVE, DETAIL, STYLIZE, SKETCH]
