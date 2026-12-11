"""Tests for VisionCanvas.

The most important test is ``test_generated_code_reproduces_every_operation``:
for every operation, with default and random parameter values, it runs the
generated Python script and checks that it produces exactly the same arrays
as the studio. A new operation is covered automatically.
"""

import json
import os
import random
import threading
import urllib.request

import cv2
import numpy as np
import pytest

from visioncanvas.codegen import generate_script
from visioncanvas.operations import OPERATIONS, OpError
from visioncanvas.server import make_server
from visioncanvas.session import Session, make_var_name


# ---------------------------------------------------------------- fixtures
def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_test_image():
    h, w = 120, 160
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :].repeat(h, 0)
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None].repeat(w, 1)
    img = np.dstack([x, y, 255 - x]).astype(np.uint8)
    cv2.circle(img, (50, 60), 30, (40, 200, 255), -1)
    cv2.rectangle(img, (95, 25), (145, 95), (255, 255, 255), -1)
    cv2.line(img, (0, 110), (159, 105), (0, 0, 0), 2)
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 2, img.shape[:2]) * rng.integers(0, 40, img.shape[:2])
    img = cv2.add(img, np.dstack([noise] * 3).astype(np.uint8))
    return img


@pytest.fixture
def color_png():
    return png_bytes(make_test_image())


# Steps that may have to come first so an operation gets a suitable input.
PREFIXES = [
    [],
    [("cvtcolor", {"code": "COLOR_BGR2GRAY"})],
    [("cvtcolor", {"code": "COLOR_BGR2GRAY"}), ("threshold", {"method": "THRESH_OTSU"})],
    [("cvtcolor", {"code": "COLOR_BGR2GRAY"}), ("canny", {})],
]


def build_pipeline(session, data, op_id):
    """Open the test image and add ``op_id`` after the first prefix that works."""
    for prefix in PREFIXES:
        s = Session()
        doc = s.add("test image.png", data)
        try:
            for pid, params in prefix:
                s.add_step(doc.id, pid, params)
            step = s.add_step(doc.id, op_id)
            return s, doc, step
        except OpError:
            continue
    raise AssertionError(f"No prefix makes {op_id} work")


def run_generated(session, tmp_path, data, files=None):
    """Run the generated script (without the display part) and return its variables."""
    (tmp_path / "test image.png").write_bytes(data)
    for name, content in (files or {}).items():
        (tmp_path / name).write_bytes(content)
    code, spans = generate_script(session.ordered_docs(), "imshow")
    reading = code.split("# Show the images")[0]
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        ns = {}
        exec(compile(reading, "generated.py", "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns, code, spans


def random_params(op, shape, rng):
    out = {}
    for p in op.params:
        lim = p.limits(shape)
        if p.type == "image":
            continue                      # keep the default image
        if p.type == "color":
            out[p.name] = [rng.randint(0, 255) for _ in range(3)]
        elif p.type == "text":
            out[p.name] = rng.choice(["Hi", "OpenCV 5", "a'b\\c\"d"])
        elif p.type == "choice":
            out[p.name] = rng.choice([c.value for c in p.choices])
        elif p.type == "bool":
            out[p.name] = rng.random() < 0.5
        elif p.type == "int":
            out[p.name] = rng.randint(lim["min"], lim["max"])
        else:
            out[p.name] = rng.uniform(lim["min"], lim["max"])
    return out


# ---------------------------------------------------------------- core property
STEP_OPS = [op_id for op_id in OPERATIONS if op_id not in ("imread", "call")]


@pytest.mark.parametrize("op_id", STEP_OPS)
def test_generated_code_reproduces_every_operation(op_id, color_png, tmp_path):
    from visioncanvas.operations import detect
    if op_id == "faces" and not detect.HAAR_AVAILABLE:
        s = Session()
        doc = s.add("photo.png", color_png)
        with pytest.raises(OpError, match="opencv-contrib-python"):
            s.add_step(doc.id, "faces")
        return
    session, doc, step = build_pipeline(Session(), color_png, op_id)
    op = OPERATIONS[op_id]
    rng = random.Random(op_id)
    trials = [{}] + [random_params(op, step.input_shape, rng) for _ in range(4)]
    for n, params in enumerate(trials):
        session.update_step(doc.id, step.id, params)
        assert not (step.error or "").startswith("Unexpected"), step.error
        assert n > 0 or step.error is None, f"defaults fail: {step.error}"
        if step.error:  # some random combinations are legitimately invalid
            continue
        ns, code, _ = run_generated(session, tmp_path, color_png)
        assert_matches(session, ns, code)


def assert_matches(session, ns, code):
    for doc in session.images.values():
        for st in doc.steps:
            if st.output is None:
                continue
            assert st.var in ns, f"{st.var} missing from generated code:\n{code}"
            assert np.array_equal(ns[st.var], st.output), (
                f"{st.op_id} with {st.params}: generated code differs from the studio\n{code}")


def test_every_operation_is_described():
    for op in OPERATIONS.values():
        assert op.title and op.summary and op.doc_url.startswith("https://docs.opencv.org/")
        for p in op.params:
            assert p.type in {"int", "float", "bool", "choice", "color", "text", "image"}
            if p.type == "choice":
                assert p.choices, f"{op.id}.{p.name} has no choices"


# ---------------------------------------------------------------- pipeline behaviour
def test_pipeline_recomputes_later_steps(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    gray = s.add_step(doc.id, "cvtcolor", {"code": "COLOR_BGR2GRAY"})
    blur = s.add_step(doc.id, "gaussian_blur", {"ksize": 3})
    first_blur = blur.output.copy()
    s.update_step(doc.id, gray.id, {"code": "COLOR_BGR2HSV"})
    assert blur.output.ndim == 3 and not np.array_equal(blur.output.shape, first_blur.shape)
    assert [st.var for st in doc.steps] == ["photo", "hsv", "blurred"]


def test_invalid_step_is_rejected_with_a_helpful_message(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    with pytest.raises(OpError, match="COLOR_BGR2GRAY"):
        s.add_step(doc.id, "equalize_hist")
    assert len(doc.steps) == 1


def test_later_step_fails_when_earlier_step_changes(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    gray = s.add_step(doc.id, "cvtcolor", {"code": "COLOR_BGR2GRAY"})
    eq = s.add_step(doc.id, "equalize_hist")
    s.update_step(doc.id, gray.id, {"code": "COLOR_BGR2HSV"})
    assert eq.error and eq.output is None
    s.delete_step(doc.id, gray.id)          # removing the conversion keeps the error
    assert doc.steps[1].error
    s.clear_steps(doc.id)
    assert len(doc.steps) == 1


def test_insert_after_selected_step(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    gray = s.add_step(doc.id, "cvtcolor", {"code": "COLOR_BGR2GRAY"})
    s.add_step(doc.id, "canny")
    mid = s.add_step(doc.id, "gaussian_blur", after=gray.id)
    assert [st.op_id for st in doc.steps] == ["imread", "cvtcolor", "gaussian_blur", "canny"]
    assert doc.steps[2] is mid


def test_params_are_cleaned():
    op = OPERATIONS["gaussian_blur"]
    p = op.clean({"ksize": 4, "sigmaX": 99}, (100, 100, 3))
    assert p["ksize"] % 2 == 1 and p["sigmaX"] == 20
    crop = OPERATIONS["crop"].clean({"w": 10_000}, (50, 80, 3))
    assert crop["w"] == 80


def test_crop_adapts_when_image_gets_smaller(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    resize = s.add_step(doc.id, "resize", {"scale": 1.0})
    crop = s.add_step(doc.id, "crop", {"x": 100, "w": 60})
    s.update_step(doc.id, resize.id, {"scale": 0.25})
    assert crop.error is None and crop.params["x"] < doc.steps[1].output.shape[1]


def test_unchanged_keeps_alpha():
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[..., 3] = 128
    s = Session()
    doc = s.add("a.png", png_bytes(rgba))
    assert doc.steps[0].output.shape[2] == 3
    s.update_step(doc.id, doc.steps[0].id, {"flags": "IMREAD_UNCHANGED"})
    assert doc.steps[0].output.shape[2] == 4
    assert doc.steps[0].channel_names == ["B", "G", "R", "A"]


def test_16bit_image_can_be_displayed():
    img = (np.arange(100, dtype=np.uint16).reshape(10, 10) * 600)
    s = Session()
    doc = s.add("deep.png", png_bytes(img))
    s.update_step(doc.id, doc.steps[0].id, {"flags": "IMREAD_UNCHANGED"})
    assert doc.steps[0].output.dtype == np.uint16
    assert doc.steps[0].display_png().startswith(b"\x89PNG")


def test_non_image_is_rejected():
    with pytest.raises(OpError):
        Session().add("notes.txt", b"hello")


def test_channel_names_follow_the_colour_space(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    s.add_step(doc.id, "cvtcolor", {"code": "COLOR_BGR2HSV"})
    blur = s.add_step(doc.id, "blur")
    assert blur.channel_names == ["H", "S", "V"]


@pytest.mark.parametrize("op_id", ["faces", "faces_yunet"])
def test_face_detection_on_grayscale_input(op_id, color_png, tmp_path):
    from visioncanvas.operations import detect
    if op_id == "faces" and not detect.HAAR_AVAILABLE:
        pytest.skip("this OpenCV has no Haar cascades")
    s = Session()
    doc = s.add("test image.png", color_png)
    s.add_step(doc.id, "cvtcolor", {"code": "COLOR_BGR2GRAY"})
    faces = s.add_step(doc.id, op_id)
    assert faces.output.ndim == 3
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert "COLOR_GRAY2BGR" in code
    assert np.array_equal(ns[faces.var], faces.output)


# ---------------------------------------------------------------- names and code
@pytest.mark.parametrize("filename, expected", [
    ("cat.jpg", "cat"),
    ("My Photo-1.PNG", "my_photo_1"),
    ("2024 scan.tif", "img_2024_scan"),
    ("import.png", "import_img"),
    ("faces.jpg", "faces_img"),   # 'faces' is used inside generated code
    ("mask.png", "mask_img"),
    ("صورة.png", "img"),
])
def test_var_names(filename, expected):
    assert make_var_name(filename, set()) == expected


def test_names_are_unique_across_images(color_png):
    s = Session()
    a = s.add("photo.png", color_png)
    b = s.add("b.png", color_png)
    s.add_step(a.id, "cvtcolor")
    s.add_step(b.id, "cvtcolor")
    assert a.steps[1].var == "gray" and b.steps[1].var == "gray_2"


def test_spans_point_at_each_step(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    st = s.add_step(doc.id, "gaussian_blur")
    code, spans = generate_script(s.ordered_docs())
    lines = code.splitlines()
    first, last = spans[st.id]
    assert "GaussianBlur" in "\n".join(lines[first:last + 1])


def test_matplotlib_code(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    s.add_step(doc.id, "cvtcolor", {"code": "COLOR_BGR2RGB"})
    code, _ = generate_script(s.ordered_docs(), "matplotlib")
    assert "import matplotlib.pyplot as plt" in code
    assert "plt.imshow(rgb)  # already RGB" in code
    assert "cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)" in code


# ---------------------------------------------------------------- HTTP API
def test_http_api(color_png):
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    token = server.RequestHandlerClass.token

    def call(path, data=None, method="GET", headers=None):
        req = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"X-Studio-Token": token, **(headers or {})})
        return json.load(urllib.request.urlopen(req))

    try:
        ops = call("/api/operations")
        assert len(ops["operations"]) == len(OPERATIONS) and "Filter" in ops["menus"]
        assert len(ops["menus"]) == 7

        state = call("/api/images", color_png, "POST", {"X-Filename": "blue%20sky.png"})
        img_id = state["opened"]
        assert state["images"][0]["var"] == "blue_sky"

        state = call(f"/api/images/{img_id}/steps",
                     json.dumps({"op": "cvtcolor"}).encode(), "POST")
        step_id = state["selected"]
        assert state["images"][0]["steps"][1]["info"]["channels"] == 1
        assert step_id in state["spans"]

        state = call(f"/api/images/{img_id}/steps/{step_id}",
                     json.dumps({"params": {"code": "COLOR_BGR2HSV"}}).encode(), "POST")
        assert state["images"][0]["steps"][1]["var"] == "hsv"

        png = urllib.request.urlopen(
            f"{base}/api/images/{img_id}/steps/{step_id}/display.png").read()
        assert png.startswith(b"\x89PNG")

        try:
            call(f"/api/images/{img_id}/steps", json.dumps({"op": "contours"}).encode(), "POST")
            raise AssertionError("expected an error")
        except urllib.error.HTTPError as e:
            assert e.code == 400 and "channel" in json.load(e)["error"]

        state = call(f"/api/images/{img_id}/steps/{step_id}", method="DELETE")
        assert len(state["images"][0]["steps"]) == 1

        assert b"VisionCanvas" in urllib.request.urlopen(f"{base}/").read()
        # the logo and the browser-tab icon are served without the token
        logo = urllib.request.urlopen(f"{base}/static/logo.svg")
        assert logo.headers["Content-Type"] == "image/svg+xml" and b"<svg" in logo.read()
        ico = urllib.request.urlopen(f"{base}/favicon.ico").read()
        assert ico[:4] == b"\x00\x00\x01\x00"     # ICO header
    finally:
        server.shutdown()


# ---------------------------------------------------------------- two images
def small_png(color=(0, 0, 255)):
    img = np.zeros((40, 50, 3), np.uint8)
    img[:] = color
    cv2.circle(img, (25, 20), 12, (255, 255, 255), -1)
    return png_bytes(img)


@pytest.mark.parametrize("op_id", ["blend", "add_subtract", "absdiff", "bitwise", "template_match"])
def test_two_image_operations_with_another_image(op_id, color_png, tmp_path):
    s = Session()
    second = s.add("second.png", small_png())
    doc = s.add("test image.png", color_png)
    if op_id == "template_match":
        s.add_step(second.id, "crop", {"x": 10, "y": 5, "w": 25, "h": 25})
    step = s.add_step(doc.id, op_id)
    assert step.refs["other"].var.startswith(("second", "cropped"))
    # the code of the second image must come first in the script
    order = [d.filename for d in s.ordered_docs()]
    assert order.index("second.png") < order.index("test image.png")
    ns, code, _ = run_generated(s, tmp_path, color_png, {"second.png": small_png()})
    assert_matches(s, ns, code)
    assert "cv2.resize" in code or op_id == "template_match"


def test_second_image_changes_propagate(color_png):
    s = Session()
    second = s.add("second.png", small_png())
    doc = s.add("photo.png", color_png)
    blend = s.add_step(doc.id, "blend")
    before = blend.output.copy()
    s.add_step(second.id, "invert")
    s.update_step(doc.id, blend.id, {"other": f"{second.id}:{second.steps[1].id}"})
    assert not np.array_equal(before, blend.output)
    s.update_step(second.id, second.steps[1].id, {})     # recompute: no error
    s.remove(second.id)                                   # the referenced image closes
    assert blend.error and "no longer open" in blend.error


def test_no_loops_between_images(color_png):
    s = Session()
    a = s.add("a1.png", color_png)
    b = s.add("b1.png", color_png)
    s.add_step(b.id, "blend", {"other": f"{a.id}:{a.steps[0].id}"})   # b uses a
    st = s.add_step(a.id, "blur")
    # a may not use b now (it would create a loop) -> b is not offered
    refs = [ref for ref, _, _ in s.image_choices(a, 2)]
    assert not any(ref.startswith(b.id) for ref in refs)
    with pytest.raises(OpError, match="loop"):
        s.add_step(a.id, "blend", {"other": f"{b.id}:{b.steps[0].id}"})


@pytest.mark.parametrize("op_id", ["apply_mask", "inpaint"])
def test_mask_operations(op_id, color_png, tmp_path):
    s = Session()
    doc = s.add("test image.png", color_png)
    s.add_step(doc.id, "cvtcolor")
    s.add_step(doc.id, "threshold", {"thresh": 200})
    st = s.add_step(doc.id, op_id)
    assert st.output.shape == doc.steps[0].output.shape
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert_matches(s, ns, code)


def test_qr_code_is_decoded(tmp_path):
    qr = cv2.QRCodeEncoder.create().encode("VisionCanvas")
    qr = cv2.copyMakeBorder(cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
                            20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    data = png_bytes(qr)
    s = Session()
    doc = s.add("test image.png", data)
    st = s.add_step(doc.id, "qr_code")
    assert st.extra["QR text"] == "VisionCanvas"
    ns, code, _ = run_generated(s, tmp_path, data)
    assert_matches(s, ns, code)


def test_draw_on_image_with_alpha(tmp_path):
    rgba = np.zeros((30, 40, 4), np.uint8)
    data = png_bytes(rgba)
    s = Session()
    doc = s.add("test image.png", data)
    s.update_step(doc.id, doc.steps[0].id, {"flags": "IMREAD_UNCHANGED"})
    st = s.add_step(doc.id, "draw_rectangle", {"color": "#ff0000", "thickness": -1})
    assert st.params["color"] == [0, 0, 255]
    assert st.output[15, 20].tolist() == [0, 0, 255, 255]   # opaque red
    ns, code, _ = run_generated(s, tmp_path, data)
    assert_matches(s, ns, code)


# ---------------------------------------------------------------- any OpenCV function
CALLS = [
    ("cv2.GaussianBlur", {"ksize": "(7, 7)", "sigmaX": "0"}, "auto"),
    ("cv2.threshold", {"thresh": "100", "maxval": "255", "type": "cv2.THRESH_BINARY"}, "auto"),
    ("cv2.rectangle", {"pt1": "(5, 5)", "pt2": "(60, 40)", "color": "(0, 255, 0)",
                       "thickness": "-1"}, "auto"),
    ("cv2.getGaussianKernel", {"ksize": "5", "sigma": "1.5"}, "auto"),
    ("cv2.filter2D", {"ddepth": "-1", "kernel": "np.ones((3, 3), np.float32) / 9"}, "auto"),
    ("cv2.cvtColor", {"code": "cv2.COLOR_BGR2HSV"}, "auto"),
    ("cv2.addWeighted", {"alpha": "0.7", "src2": "photo", "beta": "0.3", "gamma": "0"}, "auto"),
    ("cv2.copyMakeBorder", {"top": "5", "bottom": "5", "left": "5", "right": "5",
                            "borderType": "cv2.BORDER_REFLECT"}, "auto"),
]


@pytest.mark.parametrize("function, args, show", CALLS)
def test_call_any_function(function, args, show, color_png, tmp_path):
    (tmp_path / "photo.png").write_bytes(color_png)
    s = Session()
    doc = s.add("photo.png", color_png)
    s.add_step(doc.id, "gaussian_blur")
    st = s.add_step(doc.id, "call", {"function": function, "args": args, "show": show})
    assert st.error is None
    code, _ = generate_script(s.ordered_docs())
    ns = {}
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        exec(compile(code.split("# Show the images")[0], "generated.py", "exec"), ns)
    finally:
        os.chdir(cwd)
    assert np.array_equal(ns[st.var], st.output), code


def test_call_on_binary_image_and_no_image_result(color_png, tmp_path):
    s = Session()
    doc = s.add("test image.png", color_png)
    s.add_step(doc.id, "cvtcolor")
    s.add_step(doc.id, "threshold", {"method": "THRESH_OTSU"})
    cc = s.add_step(doc.id, "call", {"function": "cv2.connectedComponents", "args": {}})
    assert cc.output.dtype == np.int32 and cc.extra["_shown"] == "labels"
    fc = s.add_step(doc.id, "call", {"function": "cv2.findContours", "args": {
        "image": "thresh", "mode": "cv2.RETR_EXTERNAL", "method": "cv2.CHAIN_APPROX_SIMPLE"}})
    assert fc.extra["_shown"] is None and "contours" in fc.public_extra()
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert_matches(s, ns, code)


def test_call_rejects_unsafe_or_wrong_input(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    # A call step is kept so its arguments can be filled in; the error explains what is wrong.
    st = s.add_step(doc.id, "call", {"function": "cv2.GaussianBlur", "args": {}})
    assert "Enter a value for 'ksize'" in st.error
    s.update_step(doc.id, st.id, {"args": {"ksize": "__import__('os')", "sigmaX": "0"}})
    assert st.error.startswith("ksize:")
    s.update_step(doc.id, st.id, {"args": {"ksize": "(4, 4)", "sigmaX": "0"}})   # even size
    assert st.error.startswith("OpenCV error")
    s.update_step(doc.id, st.id, {"args": {"ksize": "(5, 5)", "sigmaX": "0"}})
    assert st.error is None
    with pytest.raises(OpError):
        s.add_step(doc.id, "call", {"function": "cv2.imwrite", "args": {}})


def test_catalog_has_every_function_type():
    from visioncanvas.catalog import build_catalog
    cat = build_catalog()
    assert len(cat) > 400
    assert "cv2.GaussianBlur" in cat and "cv2.imshow" not in cat and "cv2.imwrite" not in cat
    assert all(e["overloads"] for e in cat.values())


# ---------------------------------------------------------------- security
def test_api_requires_the_session_token(color_png):
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    token = server.RequestHandlerClass.token
    try:
        for path, method, data in [("/api/state", "GET", None), ("/api/images", "POST", color_png),
                                   ("/api/plugins", "POST", b'{"name": "x.py", "source": ""}')]:
            req = urllib.request.Request(base + path, data=data, method=method)
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req)
            assert e.value.code == 403
        # wrong Host header (DNS rebinding) is refused even with the token
        req = urllib.request.Request(base + "/api/state",
                                     headers={"X-Studio-Token": token, "Host": f"evil.com:{port}"})
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(req)
        # the page itself carries the token
        html = urllib.request.urlopen(base + "/").read().decode()
        assert token in html
    finally:
        server.shutdown()


# ---------------------------------------------------------------- saving
@pytest.mark.parametrize("ext", [f["ext"] for f in __import__("visioncanvas.export",
                                                               fromlist=["x"]).formats()])
def test_save_formats(ext):
    from visioncanvas import export
    for img in [make_test_image(), cv2.cvtColor(make_test_image(), cv2.COLOR_BGR2BGRA),
                (cv2.cvtColor(make_test_image(), cv2.COLOR_BGR2GRAY).astype(np.uint16) * 200),
                np.linspace(0, 1, 160 * 120, dtype=np.float32).reshape(120, 160)]:
        data = export.encode(img, ext, None)
        back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert back is not None and back.shape[:2] == img.shape[:2]
        spec = next(f for f in export.formats() if f["ext"] == ext)
        if back.ndim == 3 and back.shape[2] == 4:
            assert spec["keeps_alpha"]
        if back.dtype == np.uint16:
            assert spec["keeps_16bit"]


def test_save_all_zip(color_png):
    import io, zipfile
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    token = server.RequestHandlerClass.token
    try:
        req = urllib.request.Request(f"{base}/api/images", data=color_png, method="POST",
                                     headers={"X-Studio-Token": token, "X-Filename": "page.png"})
        img_id = json.load(urllib.request.urlopen(req))["opened"]
        req = urllib.request.Request(f"{base}/api/images/{img_id}/steps", method="POST",
                                     data=b'{"op": "cvtcolor"}', headers={"X-Studio-Token": token})
        state = json.load(urllib.request.urlopen(req))
        step_id = state["selected"]
        jpg = urllib.request.urlopen(f"{base}/api/images/{img_id}/steps/{step_id}/save"
                                     f"?format=jpg&quality=80&t={token}").read()
        assert jpg[:2] == b"\xff\xd8"
        z = urllib.request.urlopen(f"{base}/api/save-all?format=webp&scope=steps&image={img_id}"
                                   f"&t={token}").read()
        names = zipfile.ZipFile(io.BytesIO(z)).namelist()
        assert names == ["00_page.webp", "01_gray.webp", "visioncanvas_code.py"]
    finally:
        server.shutdown()


# ---------------------------------------------------------------- custom functions
PLUGIN = """
import cv2
import numpy as np

from visioncanvas import Choice, Param, custom_operation

LEVELS_DEFAULT = 4   # module-level constant used by the function


def _helper(img, step):
    return (img // step) * step


@custom_operation(title="Posterize", menu="My tools", icon="palette",
                  params=[Param("levels", "Levels", "int", LEVELS_DEFAULT, min=2, max=32),
                          Param("mode", "Mode", "choice", "all", choices=[
                              Choice("all", "All channels"), Choice("first", "First channel")]),
                          Param("tint", "Tint", "color", [255, 0, 0])])
def posterize(img, levels, mode, tint):
    out = _helper(img, 256 // levels)
    if mode == "first" and out.ndim == 3:
        out = out.copy()
        out[:, :, 1:] = img[:, :, 1:]
    count = int(len(np.unique(out)))
    return out, {"Distinct values": count}


@custom_operation(title="Needs colour", params=[])
def needs_colour(img):
    if img.ndim != 3:
        raise ValueError("Needs a colour image.")
    return img
"""


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    from visioncanvas import plugins
    folder = tmp_path / "plugins"
    folder.mkdir()
    monkeypatch.setattr(plugins, "DEFAULT_DIR", folder)
    yield folder
    plugins.unload_all()


def test_custom_function_appears_and_matches_generated_code(plugin_dir, color_png, tmp_path):
    from visioncanvas import plugins
    from visioncanvas.operations import MENUS
    pf = plugins.save_file("my_tools.py", PLUGIN)
    assert pf.error is None and set(pf.op_ids) == {"custom_posterize", "custom_needs_colour"}
    assert "My tools" in MENUS and "Custom" in MENUS
    s = Session()
    doc = s.add("test image.png", color_png)
    st = s.add_step(doc.id, "custom_posterize", {"levels": 3, "mode": "first", "tint": "#00ff00"})
    assert st.extra["Distinct values"] > 1
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert "@custom_operation" not in code and "visioncanvas" not in code
    assert "def posterize(img, levels, mode, tint):" in code and "LEVELS_DEFAULT = 4" in code
    assert "posterize(test_image, levels=3, mode='first', tint=(0, 255, 0))" in code
    assert_matches(s, ns, code)


def test_custom_function_errors_are_shown(plugin_dir, color_png):
    from visioncanvas import plugins
    plugins.save_file("my_tools.py", PLUGIN)
    s = Session()
    doc = s.add("photo.png", color_png)
    s.add_step(doc.id, "cvtcolor")
    with pytest.raises(OpError, match="Needs colour: Needs a colour image"):
        s.add_step(doc.id, "custom_needs_colour")
    pf = plugins.save_file("broken.py", "import cv2\nfrom visioncanvas import custom_operation\n"
                                        "x = 1 / 0\n")
    assert "ZeroDivisionError" in pf.error
    with pytest.raises(OpError, match="Syntax error"):
        plugins.save_file("bad.py", "def (:\n")
    with pytest.raises(OpError, match="file name"):
        plugins.save_file("../evil.py", "x = 1")


def test_removed_custom_function_marks_step(plugin_dir, color_png):
    from visioncanvas import plugins
    plugins.save_file("my_tools.py", PLUGIN)
    s = Session()
    doc = s.add("photo.png", color_png)
    st = s.add_step(doc.id, "custom_posterize")
    plugins.delete_file("my_tools.py")
    s.recompute_all()
    assert "no longer loaded" in st.error
    generate_script(s.ordered_docs())    # still produces a script
    s.session_dict = [s.doc_dict(d) for d in s.images.values()]   # and browser state


def test_template_is_a_working_custom_function(plugin_dir, color_png, tmp_path):
    from visioncanvas import plugins
    pf = plugins.save_file("my_functions.py", plugins.TEMPLATE)
    assert pf.error is None
    s = Session()
    doc = s.add("test image.png", color_png)
    s.add_step(doc.id, "custom_sepia", {"strength": 0.8})
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert_matches(s, ns, code)


def test_plugins_written_for_old_name_still_work(plugin_dir, color_png, tmp_path, monkeypatch):
    """Files from v0.5 (OpenCV Studio) are copied once, and old imports keep working."""
    from visioncanvas import plugins
    old = tmp_path / "old_plugins"
    old.mkdir()
    old_source = PLUGIN.replace("from visioncanvas import", "from opencv_studio import")
    (old / "my_tools.py").write_text(old_source)
    new = tmp_path / "new_plugins"
    monkeypatch.setattr(plugins, "OLD_DIR", old)
    monkeypatch.setattr(plugins, "DEFAULT_DIR", new)
    assert plugins.migrate_old_folder() == ["my_tools.py"]
    assert "from visioncanvas import" in (new / "my_tools.py").read_text()
    assert (old / "my_tools.py").read_text() == old_source          # old folder untouched
    assert plugins.migrate_old_folder() == []                       # only once
    # a file that still imports the old name (e.g. in a --plugins folder) loads too
    pf = plugins.load_file(old / "my_tools.py")
    assert pf.error is None and "custom_posterize" in pf.op_ids
    s = Session()
    doc = s.add("test image.png", color_png)
    s.add_step(doc.id, "custom_posterize", {"levels": 3})
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert "opencv_studio" not in code
    assert_matches(s, ns, code)


# ---------------------------------------------------------------- editing the Python code
def test_edit_step_code_matches_script(color_png, tmp_path):
    s = Session()
    doc = s.add("test image.png", color_png)
    gray = s.add_step(doc.id, "cvtcolor")
    blur = s.add_step(doc.id, "gaussian_blur")
    edges = s.add_step(doc.id, "canny")
    # The user edits the blur step's code: a different kernel, plus a line of their own.
    s.set_step_code(doc.id, blur.id,
                    "blurred = cv2.GaussianBlur(gray, (9, 9), 0)\n"
                    "blurred = cv2.addWeighted(blurred, 0.5, test_image[:, :, 1], 0.5, 0)\n"
                    "print('mean', blurred.mean())",
                    "blurred")
    assert blur.op_id == "code" and blur.error is None and "mean" in blur.extra["Printed"]
    assert edges.error is None            # later steps were recomputed with the new code
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert "cv2.GaussianBlur(gray, (9, 9), 0)" in code
    assert_matches(s, ns, code)


def test_code_step_errors_point_to_the_line(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    st = s.add_step(doc.id, "code")
    assert st.error is None and st.var == "my_result"     # the starter code works
    s.set_step_code(doc.id, st.id, "x = 1\ny = photo.shape[\n", "my_result")
    assert st.error.startswith("Syntax error on line 2")
    s.set_step_code(doc.id, st.id, "a1 = photo\nmy_result = cv2.GaussianBlur(a1, (4, 4), 0)", "my_result")
    assert st.error.startswith("Line 2: error") or st.error.startswith("Line 2:")
    s.set_step_code(doc.id, st.id, "z = 3", "my_result")
    assert "must assign the result to 'my_result'" in st.error
    s.set_step_code(doc.id, st.id, "my_result = 5", "my_result")
    assert "must be an image" in st.error
    with pytest.raises(OpError):
        s.set_step_code(doc.id, st.id, "x = 1", "not valid")
    with pytest.raises(OpError, match="first step"):
        s.set_step_code(doc.id, doc.steps[0].id, "x = 1", "x")


def test_code_cannot_change_earlier_results(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    before = doc.steps[0].output.copy()
    s.add_step(doc.id, "code", {"code": "photo[:] = 0\nmy_result = photo", "output": "my_result"})
    assert np.array_equal(doc.steps[0].output, before)


def test_no_code_option(color_png):
    from visioncanvas.operations import pycode
    pycode.SETTINGS["allow_code"] = False
    try:
        s = Session()
        doc = s.add("photo.png", color_png)
        st = s.add_step(doc.id, "code")
        assert "turned off" in st.error
    finally:
        pycode.SETTINGS["allow_code"] = True



# ---------------------------------------------------------------- reordering and undo / redo
def test_move_step_changes_the_order_and_the_code(color_png, tmp_path):
    s = Session()
    doc = s.add("test image.png", color_png)
    gray = s.add_step(doc.id, "cvtcolor")
    blur = s.add_step(doc.id, "gaussian_blur")
    canny = s.add_step(doc.id, "canny")
    s.move_step(doc.id, canny.id, 2)                  # Canny before the blur
    assert [st.op_id for st in doc.steps] == ["imread", "cvtcolor", "canny", "gaussian_blur"]
    ns, code, _ = run_generated(s, tmp_path, color_png)
    assert code.index("cv2.Canny(gray") < code.index("cv2.GaussianBlur(edges")
    assert_matches(s, ns, code)
    with pytest.raises(OpError):
        s.move_step(doc.id, doc.steps[0].id, 2)


def test_undo_redo_every_kind_of_change(color_png):
    s = Session()
    doc = s.add("photo.png", color_png)
    gray = s.add_step(doc.id, "cvtcolor")
    blur = s.add_step(doc.id, "gaussian_blur", {"ksize": 3})
    for k in (5, 7, 9, 11):                           # dragging a slider: one undo entry
        s.update_step(doc.id, blur.id, {"ksize": k})
    s.move_step(doc.id, blur.id, 1)
    s.set_step_code(doc.id, gray.id, "gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)", "gray")
    s.delete_step(doc.id, gray.id)
    states = lambda: [(st.op_id, dict(st.params)) for st in doc.steps]
    final = states()
    assert s.history()["undo"] == "Delete Python code step"
    assert s.undo() == "Delete Python code step" and doc.steps[2].op_id == "code"
    assert s.undo() == "Edit code" and doc.steps[2].op_id == "cvtcolor"
    assert s.undo() == "Move step" and [st.op_id for st in doc.steps][1:] == ["cvtcolor", "gaussian_blur"]
    assert s.undo() == "Change Gaussian blur" and doc.steps[2].params["ksize"] == 3
    assert all(st.error is None and st.output is not None for st in doc.steps)
    for _ in range(4):
        s.redo()
    assert states() == final and doc.steps[1].params["ksize"] == 11
    with pytest.raises(OpError, match="Nothing to redo"):
        s.redo()
    s.undo()
    s.add_step(doc.id, "invert")                     # a new change clears the redo list
    assert s.history()["redo"] is None


def test_undo_open_and_close_images(color_png):
    s = Session()
    a = s.add("a.png", color_png)
    b = s.add("b.png", color_png)
    s.add_step(b.id, "blend", {"other": f"{a.id}:{a.steps[0].id}"})
    s.remove(a.id)
    assert b.steps[1].error
    s.undo()                                          # a is open again, the blend works
    assert a.id in s.images and b.steps[1].error is None
    s.undo(); s.undo(); s.undo()
    assert not s.images
    with pytest.raises(OpError, match="Nothing to undo"):
        s.undo()
