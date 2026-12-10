# OpenCV Studio

**Apply OpenCV functions through menus, adjust their parameters, and see the equivalent Python code.**

OpenCV has hundreds of functions, and many of their parameters only make sense
once you see what they do to an image. OpenCV Studio is a browser-based
workbench, similar in spirit to an image editor: you choose an operation from a
menu, adjust its parameters, see the result immediately, and read (or export)
the exact Python code that produces it.

> **Version 0.3** — 64 hand-written operations with explanations, plus access to
> **every** OpenCV function of the installed version (about 450 in OpenCV 4.11,
> 800 with the contrib modules).

## Features

- **Pipelines.** Every operation works on the result of the previous one. The
  **History** panel lists the steps; select any step to view its result, change
  its parameters (later steps update automatically), insert a new step after it,
  or delete it.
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
- Several images in tabs, drag and drop, zoom, save any result as PNG.

## Operations

| Menu | Operations |
|---|---|
| **Image** | Resize · Resize to exact size · Image pyramid · Rotate 90°/180° · Rotate by angle · Flip · Shift · Crop · Perspective correction · Add border |
| **Color** | Convert colour space (Gray, HSV, Lab, YCrCb, HLS, RGB and back) · Extract channel · Brightness and contrast · Gamma correction · Normalize · Invert · Equalize histogram · CLAHE · Show histogram · Apply colour map |
| **Filter** | Average, Gaussian, median and bilateral blur · Sharpen · Unsharp mask · Non-local means denoising · Edge-preserving smoothing · Detail enhancement · Stylization · Pencil sketch |
| **Threshold** | Threshold (manual, Otsu, Triangle) · Adaptive threshold · Colour range mask (`inRange`) |
| **Morphology** | Erode · Dilate · Opening, closing, gradient, top hat, black hat · Distance transform |
| **Edges** | Canny · Sobel · Scharr · Laplacian |
| **Detect** | Find contours · Shapes around contours (bounding boxes, rotated rectangles, circles, hulls, polygons) · Connected components · Lines and circles (Hough) · Corners (Shi-Tomasi, Harris) · Keypoints (ORB, SIFT, ...) · Faces, eyes, bodies (Haar cascades) · QR codes |
| **Combine** | Blend · Add or subtract · Absolute difference · Bitwise AND/OR/XOR · Apply mask · Inpaint · Template matching |
| **Draw** | Rectangle · Circle · Line or arrow · Text |
| **Functions** | Any other OpenCV function |

## Install and run

```bash
git clone https://github.com/Mohamad-Hallak/opencv-studio.git
cd opencv-studio
pip install -e .
opencv-studio            # or: python -m opencv_studio
```

A browser tab opens at `http://127.0.0.1:8765/`. Options: `--port 9000`, `--no-browser`.

From Python or a Jupyter notebook:

```python
import opencv_studio
opencv_studio.launch()
```

In **Google Colab**, `launch()` shows the studio inside the notebook (experimental).

Works with OpenCV 4.x and 5.x. To get the extra modules (`ximgproc`, `xphoto`,
...) in the function search, install `opencv-contrib-python` instead of
`opencv-python`.

## Keyboard shortcuts

| Key | Action |
|---|---|
| Ctrl+O / Ctrl+S | Open image / save the selected result |
| Ctrl+K | Search all OpenCV functions |
| Ctrl+Z | Undo the last step |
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
| `opencv_studio/operations/` | **One description per hand-written operation**, grouped by menu |
| `opencv_studio/catalog.py` | Reads OpenCV's documentation strings to list every function |
| `opencv_studio/safe_eval.py` | Safely evaluates the argument values typed for any function |
| `opencv_studio/session.py` | Open images, their pipelines, and references between images |
| `opencv_studio/codegen.py` | Turns the pipelines into a Python script |
| `opencv_studio/server.py` | HTTP server, JSON API and `launch()` |
| `opencv_studio/static/` | The browser interface |

### Safety of the "any function" tool

Arguments are **not** passed to Python's `eval`. They are parsed and only
numbers, strings, tuples, lists, simple arithmetic, `cv2.*` constants, a few
NumPy constructors (with a size limit) and names of earlier results are
accepted. Functions that open windows, read or write files, or change global
settings are not offered. The server listens only on `127.0.0.1`.

Limitations: functions that need OpenCV objects as arguments (for example a list
of keypoints from a detector object) cannot be built from typed values; use the
hand-written operations or the exported code for those.

## Adding a hand-written operation

Every operation is described once, as an `Operation`. The menus and parameter
panels are built from these descriptions, so no front-end work is needed.
For example, Gaussian blur (`opencv_studio/operations/filters.py`):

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

Apache License 2.0 (see `LICENSE`).
