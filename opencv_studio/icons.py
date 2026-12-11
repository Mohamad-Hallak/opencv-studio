"""Icon names (Tabler Icons, MIT licence) used by the studio.

The icons are bundled in ``static/icons.svg``. ``OPERATION_ICONS`` gives the
default icon of each built-in operation; an ``Operation(icon=...)`` or a custom
function's ``icon=`` overrides it. ``EXTRA_ICONS`` are bundled so contributors
can choose them for custom functions. To bundle more, add names here and run
``python tools/build_icons.py``.
"""

OPERATION_ICONS = {
    "imread": "photo", "resize": "resize", "resize_to": "dimensions", "pyramid": "stack-2",
    "rotate90": "rotate-clockwise-2", "rotate_angle": "rotate", "flip": "flip-vertical",
    "translate": "arrows-move", "crop": "crop", "perspective": "perspective", "pad": "border-outer",
    "cvtcolor": "color-swatch", "extract_channel": "layers-subtract",
    "brightness_contrast": "brightness", "gamma": "brightness-half", "normalize": "arrows-diff",
    "invert": "contrast", "equalize_hist": "chart-histogram", "clahe": "grid-dots",
    "histogram": "chart-area-line", "colormap": "palette",
    "blur": "blur", "gaussian_blur": "droplet", "median_blur": "filter", "bilateral": "droplet-half-2",
    "sharpen": "triangle", "unsharp": "focus-2", "denoise": "sparkles", "edge_preserving": "wave-sine",
    "detail_enhance": "zoom-in-area", "stylization": "brush", "pencil_sketch": "pencil",
    "threshold": "adjustments-horizontal", "adaptive_threshold": "adjustments-alt",
    "in_range": "color-picker", "erode": "arrows-minimize", "dilate": "arrows-maximize",
    "morphology_ex": "shape", "distance_transform": "ruler-measure",
    "canny": "line-dashed", "sobel": "chart-line", "scharr": "trending-up", "laplacian": "wave-square",
    "contours": "polygon", "contour_shapes": "box-model-2", "connected_components": "components",
    "hough_lines": "line", "hough_circles": "circle-dashed", "corners": "border-corners",
    "harris": "point", "keypoints": "target", "faces": "user-scan", "faces_yunet": "face-id", "qr_code": "qrcode",
    "blend": "layers-intersect-2", "add_subtract": "plus-minus", "absdiff": "arrows-diff",
    "bitwise": "logic-and", "apply_mask": "mask", "inpaint": "eraser", "template_match": "search",
    "draw_rectangle": "rectangle", "draw_circle": "circle", "draw_line": "arrow-up-right",
    "draw_text": "typography", "call": "function", "code": "code",
}

# Icons of menus, toolbar actions and dialogs.
UI_ICONS = [
    "folder-open", "device-floppy", "arrow-back-up", "trash", "code", "copy", "download",
    "zoom-in", "zoom-out", "maximize", "zoom-reset", "x", "layout-sidebar-right",
    "layout-sidebar-right-collapse", "layout-bottombar", "layout-bottombar-collapse",
    "layout-navbar", "help", "info-circle", "keyboard", "puzzle", "plus", "edit", "refresh",
    "folder", "eye", "file-zip", "book", "photo-down", "settings", "clear-all", "check",
    "alert-triangle", "chevron-down", "chevron-up", "files", "file-code", "photo-cog",
    "search", "arrow-forward-up", "grip-vertical", "arrow-up", "arrow-down", "player-play",
]

# Bundled for custom functions (choose with icon="...").
EXTRA_ICONS = [
    "adjustments", "aperture", "atom", "bolt", "bulb", "camera", "chart-dots", "chart-pie",
    "circles", "cloud", "color-filter", "contrast-2", "cube", "diamond", "dna", "eye-check",
    "fingerprint", "flame", "flask", "focus", "frame", "grain", "hand-finger", "heart",
    "hexagon", "id", "infinity", "key", "lasso", "leaf", "letter-case", "math",
    "microscope", "moon", "mountain", "omega", "paint", "pencil-bolt", "photo-edit",
    "photo-scan", "prism", "radar", "robot", "scan", "scissors", "signature", "snowflake",
    "spiral", "square-rounded", "star", "sun", "texture", "tools", "vector", "wand", "world",
    "writing", "zoom-scan", "brain", "chart-bar", "grid-pattern", "hierarchy", "masks-theater",
    "shadow", "sparkles", "temperature", "tornado", "versions", "wave-saw-tool",
]

DEFAULT_ICON = "puzzle"


def all_icon_names() -> list:
    return sorted(set(OPERATION_ICONS.values()) | set(UI_ICONS) | set(EXTRA_ICONS) | {DEFAULT_ICON})
