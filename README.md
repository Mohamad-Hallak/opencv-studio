<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Mohamad-Hallak/visioncanvas/HEAD/docs/brand/visioncanvas-logo-on-dark.svg">
    <img alt="VisionCanvas" src="https://raw.githubusercontent.com/Mohamad-Hallak/visioncanvas/HEAD/docs/brand/visioncanvas-logo-on-light.svg" width="420">
  </picture>
</p>

## Demo

https://github.com/user-attachments/assets/de68831a-ac89-407a-83ab-af2ce68c4e11



# VisionCanvas

**Apply OpenCV functions through menus, adjust their parameters, and see the equivalent Python code.**

OpenCV has hundreds of functions, and many of their parameters only make sense
once you see what they do to an image. VisionCanvas is a browser-based
workbench, similar in spirit to an image editor: you choose an operation from a
menu, adjust its parameters, see the result immediately, and read (or export)
the exact Python code that produces it.

> **Version 0.6** — the project was renamed from *OpenCV Studio* to **VisionCanvas**
> (the command is now `visioncanvas`). Features: 65 hand-written operations with explanations, access to
> **every** OpenCV function of the installed version (about 450 in OpenCV 4.11,
> 800 with the contrib modules), **your own custom functions**, a **code panel you
> can type into**, reordering of steps, and full **undo/redo**.

## Features

- **Pipelines.** Every operation works on the result of the previous one. The
  **History** panel lists the steps; select any step to view its result, change
  its parameters (later steps update automatically), insert a new step after it,
  delete it, or **drag it to a new position** (or Alt+↑ / Alt+↓).
- **Undo and redo** every change — adding, deleting and moving steps, parameter
  changes and code edits — with Ctrl+Z and Ctrl+Y, as many times as you like.
- **One search box for everything** (top right, Ctrl+K): the studio's operations
  with sliders and every function of your OpenCV.
- **Two images.** Operations in the *Combine* menu (blend, difference, masks,
  template matching, inpainting) use a second image: any earlier step, or a step
  of another open image. If the sizes or channels differ, the second image is
  converted, and the generated code shows how.
- **Every OpenCV function.** *Functions → Search all OpenCV functions…* (Ctrl+K)
  lists every function of the installed OpenCV, read from OpenCV's own
  documentation. Pick one and type its arguments as Python values, such as
  `(5, 5)`, `cv2.THRESH_BINARY` or `np.ones((3, 3), np.uint8)`; earlier results
  can be used by name.
- **Python code that matches exactly.** The code panel always shows a complete,
  runnable script; the lines of the selected step are highlighted. Copy it or
  download it as a `.py` file, with display code for a desktop window
  (`cv2.imshow`) or a notebook (`matplotlib`).
- **Helpful errors.** If an operation needs a different input (for example a
  grayscale image), the studio says so and tells you which step to add first.
- **Inspect the data.** Hover over the image to see the pixel position, the NumPy
  index (`img[y, x]`) and the value of each channel (B G R, H S V, ...). The
  Result panel shows the shape, data type and value range, plus results such as
  the number of contours, the threshold Otsu chose or the text of a QR code.
- **Compare.** Hold the Space bar to see the input of the selected step.
- **Type directly into the code.** The code panel is a real code editor (syntax
  colours, line numbers, undo). Click into the code of any step and change it, as
  in VS Code; the step runs your code when you press Ctrl+Enter or move to another
  step (Esc cancels), and becomes a *Python code step*. Imports, reading the file
  and the display code are protected. You can also add an empty code step.
- **Custom functions.** Write your own operation as a normal Python function with
  one decorator (*Functions → New custom function…*). It appears in the menus and
  the toolbar with controls for its parameters, and its source code is included
  in the exported script.
- **Toolbar with icons.** A command toolbar in the style of CAD programs: seven tabs,
  one coloured icon per operation. The menu bar keeps only File, Edit, View and Help.
- **Flexible layout.** Close or resize the side panel (Ctrl+B), the code panel
  (Ctrl+J) and the toolbar (Ctrl+Shift+T); drag the bars between panels.
- **Save in many formats.** PNG, JPEG, WebP, TIFF, BMP, JPEG 2000 and AVIF (when
  your OpenCV supports it), with quality settings, the matching `cv2.imwrite`
  code, and a ZIP of all results or of every step.
- Several images in tabs, drag and drop, zoom.

## Operations

| Toolbar tab | Operations |
|---|---|
| **Image** | Resize · Resize to exact size · Image pyramid · Rotate 90°/180° · Rotate by angle · Flip · Shift · Crop · Perspective correction · Add border |
| **Color** | Convert colour space (Gray, HSV, Lab, YCrCb, HLS, RGB and back) · Extract channel · Brightness and contrast · Gamma correction · Normalize · Invert · Equalize histogram · CLAHE · Show histogram · Apply colour map |
| **Filter** | Average, Gaussian, median and bilateral blur · Sharpen · Unsharp mask · Non-local means denoising · Edge-preserving smoothing · Detail enhancement · Stylization · Pencil sketch |
| **Threshold** | Threshold (manual, Otsu, Triangle) · Adaptive threshold · Colour range mask (`inRange`) · Erode · Dilate · Opening, closing, gradient, top hat, black hat · Distance transform |
| **Detect** | Canny · Sobel · Scharr · Laplacian · Find contours · Shapes around contours · Connected components · Lines and circles (Hough) · Corners (Shi-Tomasi, Harris) · Keypoints (ORB, SIFT, ...) · Faces with landmarks (YuNet) · Faces, eyes, bodies (Haar cascades) · QR codes |
| **Combine & Draw** | Blend · Add or subtract · Absolute difference · Bitwise AND/OR/XOR · Apply mask · Inpaint · Template matching · Rectangle · Circle · Line or arrow · Text |
| **Functions** | Any other OpenCV function · Python code step · Custom functions |
| *your own tabs* | Custom functions appear in the tab named by their `menu` |

## Install and run

```bash
git clone https://github.com/Mohamad-Hallak/visioncanvas.git
cd visioncanvas
pip install -e .
visioncanvas            # or: python -m visioncanvas
```

A browser tab opens at `http://127.0.0.1:8765/`. Options: `--port 9000`, `--no-browser`,
`--plugins FOLDER` (extra folder of custom functions), `--no-code` (turn off code
editing, e.g. on a shared classroom server).

From Python or a Jupyter notebook:

```python
import visioncanvas
visioncanvas.launch()
```

In **Google Colab**, `launch()` shows the studio inside the notebook (experimental).

Works with OpenCV 4.x and 5.x.

**OpenCV 5 note.** The standard OpenCV 5 package (`opencv-python`) no longer
includes the Haar cascade detectors (faces, eyes, bodies) or the AKAZE and BRISK
keypoint detectors; they moved to `opencv-contrib-python`. Face detection still
works out of the box with *Detect → Detect faces (YuNet)*, a neural-network
detector built into OpenCV whose model is bundled with the studio. To get the
Haar cascades and the extra modules (`ximgproc`, `xphoto`, ...), replace the
standard package with the contrib one (never install both):

```bash
pip uninstall opencv-python opencv-python-headless
pip install opencv-contrib-python-headless
```

## Keyboard shortcuts

| Key | Action |
|---|---|
| Ctrl+O / Ctrl+S | Open image / save the result (choose the format) |
| Ctrl+Enter / Esc | Run / cancel your edit in the code panel |
| Ctrl+B / Ctrl+J / Ctrl+Shift+T | Side panel / code panel / toolbar |
| Ctrl+K | Search operations and all OpenCV functions |
| Ctrl+Z / Ctrl+Y | Undo / redo (inside the code panel: undo / redo typing) |
| Alt+↑ / Alt+↓ | Move the selected step up / down |
| Delete | Delete the selected step |
| ↑ / ↓ | Select the previous / next step |
| Hold Space | Compare with the input of the selected step |
| 0 / 1 / + / − | Fit / 100% / zoom in / zoom out |

## How it works

```
Browser (HTML/CSS/JS, no build step)  ⇄  JSON API  ⇄  Python server (standard library)  →  OpenCV
```

The browser only displays things. All image processing happens in Python with
real OpenCV, so the generated code behaves exactly like the studio.

| File | Purpose |
|---|---|
| `visioncanvas/operations/` | **One description per hand-written operation**, grouped by menu |
| `visioncanvas/catalog.py` | Reads OpenCV's documentation strings to list every function |
| `visioncanvas/safe_eval.py` | Safely evaluates the argument values typed for any function |
| `visioncanvas/session.py` | Open images, their pipelines, and references between images |
| `visioncanvas/codegen.py` | Turns the pipelines into a Python script |
| `visioncanvas/plugins.py` | Custom functions: the decorator, loading and editing |
| `visioncanvas/operations/pycode.py` | Python code steps (edited code) |
| `visioncanvas/export.py` | Saving in different image formats |
| `visioncanvas/icons.py`, `tools/build_icons.py` | Icon names and the script that bundles them |
| `tools/editor/` | Source of the code editor (CodeMirror 6); `npm install && npm run build` writes `static/editor.bundle.js` |
| `visioncanvas/server.py` | HTTP server, JSON API and `launch()` |
| `visioncanvas/static/` | The browser interface |

### Security

The studio runs on your own computer and listens only on `127.0.0.1`. Every
request must carry a random token that is written into the studio's page, and
the Host header is checked, so other websites you visit cannot send commands to
it. Python code steps and custom functions run Python code on your computer, just
like a Jupyter notebook; start the studio with `--no-code` to turn them off.

### Safety of the "any function" tool

Arguments are **not** passed to Python's `eval`. They are parsed and only
numbers, strings, tuples, lists, simple arithmetic, `cv2.*` constants, a few
NumPy constructors (with a size limit) and names of earlier results are
accepted. Functions that open windows, read or write files, or change global
settings are not offered. The server listens only on `127.0.0.1`.

Limitations: functions that need OpenCV objects as arguments (for example a list
of keypoints from a detector object) cannot be built from typed values; use the
hand-written operations or the exported code for those.

## Writing a custom function

Custom functions are the easiest way to contribute: no change to the studio is
needed. Use *Functions → New custom function…*, or put a `.py` file in
`~/.visioncanvas/plugins` (or a folder given with `--plugins`). Files from the
old folder `~/.opencv_studio/plugins` are copied there automatically the first
time VisionCanvas starts, and files that still import `opencv_studio` keep working:

```python
import cv2
import numpy as np
from visioncanvas import Param, custom_operation

@custom_operation(
    title="Sepia tone", menu="Custom", icon="color-filter",
    summary="Gives the photo a warm brown tone.",
    params=[Param("strength", "Strength", "float", 1.0, min=0, max=1, step=0.05)],
)
def sepia(img, strength):
    if img.ndim != 3:
        raise ValueError("Sepia needs a colour (BGR) image.")   # shown to the user
    kernel = np.array([[0.131, 0.534, 0.272],
                       [0.168, 0.686, 0.349],
                       [0.189, 0.769, 0.393]])
    return cv2.addWeighted(img, 1 - strength, cv2.transform(img, kernel), strength, 0)
```

The function receives the input image and one keyword argument per parameter and
returns the result image, or `(image, {"Label": value})` to show values in the
Result panel. Parameter types: `int`, `float`, `bool`, `choice`, `text`, `color`
and `image` (a second image). `icon` is a [Tabler icon](https://tabler.io/icons)
name from `visioncanvas/icons.py`. The exported script contains your file's code
(without the decorator), so it runs without VisionCanvas. Share the `.py` file to
share your functions.

## Adding a hand-written operation to the studio

Every operation is described once, as an `Operation`. The menus and parameter
panels are built from these descriptions, so no front-end work is needed.
For example, Gaussian blur (`visioncanvas/operations/filters.py`):

```python
GAUSSIAN = Operation(
    id="gaussian_blur", title="Gaussian blur", menu="Filter",
    function="cv2.GaussianBlur", doc_url=DOC,
    summary="Weighted average in which nearby pixels count more.",
    params=[
        Param("ksize", "Kernel size", "int", 5, min=1, max=51, odd=True,
              help="Must be odd. Larger values blur more."),
        Param("sigmaX", "sigmaX", "float", 0.0, min=0, max=20, step=0.1),
    ],
    # the code shown to the user ...
    code=lambda src, dst, p, info:
        f"{dst} = cv2.GaussianBlur({src}, ({p['ksize']}, {p['ksize']}), sigmaX={p['sigmaX']!r})",
    # ... and the function the studio runs
    run=lambda img, ksize, sigmaX: cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigmaX),
    out_name="blurred",
)
```

Parameter types: `int`, `float`, `bool`, `choice`, `color`, `text` and `image`
(a second image). Add the operation to its module's `OPERATIONS` list and run
the tests: they check automatically, for every operation and for random
parameter values, that the **generated code produces exactly the same result as
the studio**.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Roadmap

1. Batch processing: apply a pipeline to a whole folder of images
2. Video: split a video into frames; process frames
3. Pick points on the image with the mouse (crop, perspective, drawing)
4. Running on Google Colab and Kaggle

## License

Apache License 2.0 (see `LICENSE`). Icons: [Tabler Icons](https://tabler.io/icons),
MIT License (see `visioncanvas/static/ICONS-LICENSE.txt`). Code editor:
[CodeMirror](https://codemirror.net), MIT License (see
`visioncanvas/static/EDITOR-LICENSES.txt`). Face model: YuNet from
the [OpenCV model zoo](https://github.com/opencv/opencv_zoo), MIT License (see
`visioncanvas/models/LICENSE-yunet.txt`).

## Logo

The logo is a 3×3 Gaussian kernel whose weights fade from the centre outward,
with a lens at the centre. The files are in `docs/brand/` (SVG and PNG, for dark
and light backgrounds). Colours: `#4c8dff`, `#2f5fb8`, `#24406f`, `#0f1a30`;
wordmark set in Inter (converted to outlines). The code is Apache 2.0, but the
VisionCanvas name and logo identify this project: please don't use them for a
different product.

## Trademark notice

VisionCanvas is an independent open-source project. It is not affiliated with,
sponsored by, or endorsed by the Open Source Vision Foundation or the OpenCV
project. "OpenCV" is a trademark of the Open Source Vision Foundation and is used
here only to describe the library that VisionCanvas works with.
