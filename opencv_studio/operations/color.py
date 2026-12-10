"""Color menu: colour spaces, channels, brightness and histograms."""

import cv2
import numpy as np

from .base import (Choice, GRAY_HINT, OpError, Operation, Param, channels, num,
                   require_channels, require_uint8)

DOC_COLOR = "https://docs.opencv.org/4.x/d8/d01/group__imgproc__color__conversions.html"
DOC_ARRAY = "https://docs.opencv.org/4.x/d2/de8/group__core__array.html"
DOC_HIST = "https://docs.opencv.org/4.x/d6/dc7/group__imgproc__hist.html"

# code -> (label, help, allowed input channels, output variable, output channel names)
_CONVERSIONS = {
    "COLOR_BGR2GRAY": ("BGR → Gray", "One brightness channel: 0.299 R + 0.587 G + 0.114 B. "
                       "Most detection functions need this.", (3, 4), "gray", ["Gray"]),
    "COLOR_BGR2HSV": ("BGR → HSV", "Hue (0–179), Saturation, Value. Good for selecting "
                      "colours with In range. The viewer shows the channels as if they "
                      "were B, G, R, so the colours look strange.", (3,), "hsv", ["H", "S", "V"]),
    "COLOR_BGR2LAB": ("BGR → Lab", "Lightness and two colour axes; distances match human "
                      "perception better.", (3,), "lab", ["L", "a", "b"]),
    "COLOR_BGR2YCrCb": ("BGR → YCrCb", "Brightness (Y) and two colour-difference channels; "
                        "used in skin detection and JPEG.", (3,), "ycrcb", ["Y", "Cr", "Cb"]),
    "COLOR_BGR2RGB": ("BGR → RGB", "Swaps red and blue. Needed before showing images with "
                      "matplotlib or passing them to most deep-learning libraries. "
                      "(Shown here, red and blue look swapped.)", (3,), "rgb", ["R", "G", "B"]),
    "COLOR_GRAY2BGR": ("Gray → BGR", "Three identical channels, so you can draw in colour "
                       "on a grayscale image.", (1,), "bgr", ["B", "G", "R"]),
    "COLOR_BGR2HLS": ("BGR → HLS", "Hue, Lightness, Saturation.", (3,), "hls", ["H", "L", "S"]),
    "COLOR_BGRA2BGR": ("BGRA → BGR", "Removes the alpha (transparency) channel.", (4,),
                       "bgr", ["B", "G", "R"]),
    "COLOR_BGR2BGRA": ("BGR → BGRA", "Adds an alpha channel (fully opaque).", (3,),
                       "bgra", ["B", "G", "R", "A"]),
    "COLOR_HSV2BGR": ("HSV → BGR", "Back from HSV, e.g. after changing hue or saturation.",
                      (3,), "bgr", ["B", "G", "R"]),
    "COLOR_LAB2BGR": ("Lab → BGR", "Back from Lab.", (3,), "bgr", ["B", "G", "R"]),
    "COLOR_YCrCb2BGR": ("YCrCb → BGR", "Back from YCrCb.", (3,), "bgr", ["B", "G", "R"]),
    "COLOR_HLS2BGR": ("HLS → BGR", "Back from HLS.", (3,), "bgr", ["B", "G", "R"]),
    "COLOR_RGB2BGR": ("RGB → BGR", "Swaps red and blue back.", (3,), "bgr", ["B", "G", "R"]),
}


def _check_cvt(img, p):
    _, _, allowed, _, _ = _CONVERSIONS[p["code"]]
    require_channels(img, allowed, p["code"])


CVT_COLOR = Operation(
    id="cvtcolor", title="Convert colour space", menu="Color", function="cv2.cvtColor",
    doc_url=DOC_COLOR,
    summary="Converts the image from one colour space to another.",
    params=[Param("code", "Conversion (code)", "choice", "COLOR_BGR2GRAY", choices=[
        Choice(k, v[0], v[1]) for k, v in _CONVERSIONS.items()])],
    code=lambda s, d, p, i: f"{d} = cv2.cvtColor({s}, cv2.{p['code']})",
    run=lambda img, code: cv2.cvtColor(img, getattr(cv2, code)),
    out_name=lambda p: _CONVERSIONS[p["code"]][3],
    needs=_check_cvt,
    channel_names=lambda p: _CONVERSIONS[p["code"]][4],
)

EXTRACT_CHANNEL = Operation(
    id="extract_channel", title="Extract channel", menu="Color", function="cv2.split",
    doc_url=DOC_ARRAY,
    summary="Takes one channel of a multi-channel image as a grayscale image.",
    params=[Param("channel", "Channel", "choice", "0", choices=[
        Choice("0", "Channel 0 (B, H, L or Y)"),
        Choice("1", "Channel 1 (G, S, a or Cr)"),
        Choice("2", "Channel 2 (R, V, b or Cb)"),
    ], help="cv2.split returns a list of channels; the index selects one.")],
    code=lambda s, d, p, i: f"{d} = cv2.split({s})[{p['channel']}]",
    run=lambda img, channel: cv2.split(img)[int(channel)],
    out_name="channel",
    needs=lambda img, p: require_channels(img, (3, 4), "Extract channel"),
    channel_names=lambda p: ["Value"],
)

BRIGHTNESS = Operation(
    id="brightness_contrast", title="Brightness and contrast", menu="Color",
    function="cv2.convertScaleAbs", doc_url=DOC_ARRAY, separator=True,
    summary="Computes |alpha · pixel + beta| and saturates to 0–255.",
    params=[
        Param("alpha", "Contrast (alpha)", "float", 1.2, min=0, max=3, step=0.05,
              help="Multiplies every pixel. Above 1 increases contrast."),
        Param("beta", "Brightness (beta)", "float", 20.0, min=-100, max=100, step=1,
              help="Added to every pixel. Positive values brighten."),
    ],
    code=lambda s, d, p, i: (f"{d} = cv2.convertScaleAbs({s}, alpha={num(p['alpha'])}, "
                             f"beta={num(p['beta'])})"),
    run=lambda img, alpha, beta: cv2.convertScaleAbs(img, alpha=alpha, beta=beta),
    out_name="adjusted",
)

INVERT = Operation(
    id="invert", title="Invert", menu="Color", function="cv2.bitwise_not", doc_url=DOC_ARRAY,
    summary="Replaces every value v with 255 − v (a photographic negative).",
    params=[],
    code=lambda s, d, p, i: f"{d} = cv2.bitwise_not({s})",
    run=lambda img: cv2.bitwise_not(img),
    out_name="inverted",
)


def _need_gray8(what):
    def check(img, p):
        require_channels(img, (1,), what, GRAY_HINT)
        require_uint8(img, what)
    return check


EQUALIZE = Operation(
    id="equalize_hist", title="Equalize histogram", menu="Color",
    function="cv2.equalizeHist", doc_url=DOC_HIST, separator=True,
    summary="Spreads the brightness values over the full range to improve global contrast.",
    params=[],
    code=lambda s, d, p, i: f"{d} = cv2.equalizeHist({s})",
    run=lambda img: cv2.equalizeHist(img),
    out_name="equalized",
    needs=_need_gray8("Equalize histogram"),
)


def _clahe(img, clipLimit, tile):
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(tile, tile))
    return clahe.apply(img)


def _need_gray(img, p):
    require_channels(img, (1,), "CLAHE", GRAY_HINT)


CLAHE = Operation(
    id="clahe", title="CLAHE (adaptive equalization)", menu="Color",
    function="cv2.createCLAHE", doc_url=DOC_HIST,
    summary="Equalizes the histogram in small tiles, with a limit that prevents "
            "noise from being amplified. Often better than global equalization.",
    params=[
        Param("clipLimit", "Clip limit", "float", 2.0, min=0.5, max=10, step=0.1,
              help="Higher values give stronger local contrast (and more noise)."),
        Param("tile", "Tile grid size", "int", 8, min=2, max=16,
              help="The image is divided into tile × tile regions."),
    ],
    code=lambda s, d, p, i: (
        f"clahe = cv2.createCLAHE(clipLimit={num(p['clipLimit'])}, "
        f"tileGridSize=({p['tile']}, {p['tile']}))\n"
        f"{d} = clahe.apply({s})"),
    run=_clahe,
    out_name="enhanced",
    needs=_need_gray,
)

_COLORMAPS = [c for c in ["COLORMAP_JET", "COLORMAP_VIRIDIS", "COLORMAP_TURBO",
                          "COLORMAP_INFERNO", "COLORMAP_MAGMA", "COLORMAP_PLASMA",
                          "COLORMAP_HOT", "COLORMAP_BONE", "COLORMAP_OCEAN", "COLORMAP_RAINBOW",
                          "COLORMAP_COOL", "COLORMAP_PARULA"] if hasattr(cv2, c)]

COLORMAP = Operation(
    id="colormap", title="Apply colour map", menu="Color", function="cv2.applyColorMap",
    doc_url="https://docs.opencv.org/4.x/d3/d50/group__imgproc__colormap.html", separator=True,
    summary="Turns brightness values into colours (false colour). Makes small "
            "differences in depth maps, heat maps or X-rays easier to see.",
    params=[Param("colormap", "Colour map", "choice", "COLORMAP_JET", choices=[
        Choice(c, c.replace("COLORMAP_", "").title()) for c in _COLORMAPS])],
    code=lambda s, d, p, i: f"{d} = cv2.applyColorMap({s}, cv2.{p['colormap']})",
    run=lambda img, colormap: cv2.applyColorMap(img, getattr(cv2, colormap)),
    out_name="colored",
    needs=lambda img, p: (require_uint8(img, "Colour maps"),
                          require_channels(img, (1, 3), "Colour maps")),
    channel_names=lambda p: ["B", "G", "R"],
)


def _gamma(img, gamma):
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)


GAMMA = Operation(
    id="gamma", title="Gamma correction", menu="Color", function="cv2.LUT",
    doc_url=DOC_ARRAY,
    summary="Brightens dark areas (gamma > 1) or darkens bright areas (gamma < 1) "
            "using a look-up table: a list of 256 output values, one per input value.",
    params=[Param("gamma", "Gamma", "float", 1.5, min=0.1, max=5, step=0.05)],
    code=lambda s, d, p, i: (
        f"gamma = {num(p['gamma'])}\n"
        f"table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)])"
        f".astype(np.uint8)\n"
        f"{d} = cv2.LUT({s}, table)  # replaces every value v by table[v]"),
    run=_gamma, out_name="corrected", imports=("numpy",),
    needs=lambda img, p: require_uint8(img, "Gamma correction"),
)

NORMALIZE = Operation(
    id="normalize", title="Normalize (stretch range)", menu="Color", function="cv2.normalize",
    doc_url=DOC_ARRAY,
    summary="Stretches the values linearly so the smallest becomes alpha and the "
            "largest becomes beta (min–max normalization).",
    params=[Param("alpha", "New minimum (alpha)", "int", 0, min=0, max=255),
            Param("beta", "New maximum (beta)", "int", 255, min=0, max=255)],
    code=lambda s, d, p, i: (f"{d} = cv2.normalize({s}, None, {p['alpha']}, {p['beta']}, "
                             f"cv2.NORM_MINMAX)"),
    run=lambda img, alpha, beta: cv2.normalize(img, None, alpha, beta, cv2.NORM_MINMAX),
    out_name="normalized",
)

_HIST_COLORS = {1: [(255, 255, 255)], 3: [(255, 0, 0), (0, 255, 0), (0, 0, 255)]}


def _histogram(img):
    hist_img = np.zeros((300, 512, 3), dtype=np.uint8)
    for i, colour in enumerate(_HIST_COLORS[channels(img)]):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, 290, cv2.NORM_MINMAX)
        pts = np.column_stack((np.arange(256) * 2, 299 - hist.ravel())).astype(np.int32)
        cv2.polylines(hist_img, [pts], False, colour, 2)
    return hist_img


def _histogram_code(s, d, p, i):
    colours = ("[(255, 255, 255)]" if i["channels"] == 1 else
               "[(255, 0, 0), (0, 255, 0), (0, 0, 255)]")
    comment = "  # one curve per channel: B, G, R" if i["channels"] == 3 else ""
    return (f"{d} = np.zeros((300, 512, 3), dtype=np.uint8)  # empty plot\n"
            f"for i, colour in enumerate({colours}):{comment}\n"
            f"    hist = cv2.calcHist([{s}], [i], None, [256], [0, 256])  # 256 bins\n"
            f"    cv2.normalize(hist, hist, 0, 290, cv2.NORM_MINMAX)  # fit the plot height\n"
            f"    pts = np.column_stack((np.arange(256) * 2, 299 - hist.ravel())).astype(np.int32)\n"
            f"    cv2.polylines({d}, [pts], False, colour, 2)")


HISTOGRAM = Operation(
    id="histogram", title="Show histogram", menu="Color", function="cv2.calcHist",
    doc_url=DOC_HIST,
    summary="Draws how many pixels have each brightness value (0 on the left, 255 on the "
            "right), one curve per channel. The result is a plot, not the image.",
    params=[],
    code=_histogram_code, run=_histogram, out_name="hist_plot", imports=("numpy",),
    needs=lambda img, p: (require_uint8(img, "The histogram"),
                          require_channels(img, (1, 3), "The histogram")),
    channel_names=lambda p: ["B", "G", "R"],
)

OPERATIONS = [CVT_COLOR, EXTRACT_CHANNEL, BRIGHTNESS, GAMMA, NORMALIZE, INVERT,
              EQUALIZE, CLAHE, HISTOGRAM, COLORMAP]
