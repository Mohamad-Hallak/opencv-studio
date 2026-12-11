"""Saving results in different image formats (cv2.imencode / cv2.imwrite)."""

from __future__ import annotations

import io
import zipfile

import cv2
import numpy as np

from .operations import OpError, channels

# ext -> label, quality option (cv2 flag name, min, max, default, label), keeps 16-bit, keeps alpha
_FORMATS = [
    ("png", "PNG (lossless)", ("IMWRITE_PNG_COMPRESSION", 0, 9, 3, "Compression (0–9)"), True, True),
    ("jpg", "JPEG", ("IMWRITE_JPEG_QUALITY", 1, 100, 95, "Quality"), False, False),
    ("webp", "WebP", ("IMWRITE_WEBP_QUALITY", 1, 101, 90, "Quality (101 = lossless)"), False, True),
    ("avif", "AVIF", ("IMWRITE_AVIF_QUALITY", 1, 100, 90, "Quality"), False, True),
    ("tif", "TIFF", None, True, True),
    ("bmp", "BMP", None, False, False),
    ("jp2", "JPEG 2000", ("IMWRITE_JPEG2000_COMPRESSION_X1000", 0, 1000, 1000,
                          "Quality (× 1000)"), True, False),
]


def _have_writer(ext: str) -> bool:
    try:
        return bool(cv2.haveImageWriter(f"image.{ext}"))
    except cv2.error:
        return False


def formats() -> list:
    out = []
    for ext, label, opt, deep, alpha in _FORMATS:
        if not _have_writer(ext) or (opt and not hasattr(cv2, opt[0])):
            continue
        out.append({
            "ext": ext, "label": label, "keeps_16bit": deep, "keeps_alpha": alpha,
            "option": None if not opt else {"flag": opt[0], "min": opt[1], "max": opt[2],
                                            "default": opt[3], "label": opt[4]},
        })
    return out


def _spec(ext: str):
    for f in formats():
        if f["ext"] == ext:
            return f
    raise OpError(f"OpenCV cannot write .{ext} files on this computer.")


def prepare(img: np.ndarray, ext: str):
    """Convert ``img`` to what the format supports. Returns (image, notes)."""
    spec = _spec(ext)
    notes = []
    if img.dtype not in (np.uint8, np.uint16):
        img = cv2.normalize(np.nan_to_num(img.astype(np.float64)), None, 0, 255,
                            cv2.NORM_MINMAX).astype(np.uint8)
        notes.append("values scaled to 0–255 (8-bit)")
    if img.dtype == np.uint16 and not spec["keeps_16bit"]:
        img = (img // 257).astype(np.uint8)
        notes.append("16-bit reduced to 8-bit")
    if channels(img) == 4 and not spec["keeps_alpha"]:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        notes.append("transparency (alpha) removed")
    return img, notes


def encode(img: np.ndarray, ext: str, quality: int | None = None) -> bytes:
    spec = _spec(ext)
    img, _ = prepare(img, ext)
    params = []
    if spec["option"]:
        opt = spec["option"]
        q = opt["default"] if quality is None else int(quality)
        params = [getattr(cv2, opt["flag"]), max(opt["min"], min(opt["max"], q))]
    try:
        ok, buf = cv2.imencode(f".{ext}", img, params)
    except cv2.error:
        ok = False
    if not ok:
        hint = " JPEG 2000 needs larger images." if ext == "jp2" else ""
        raise OpError(f"OpenCV could not save this image as {spec['label']}.{hint}")
    return buf.tobytes()


def zip_files(files: dict) -> bytes:
    """``files``: name -> bytes."""
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return mem.getvalue()
