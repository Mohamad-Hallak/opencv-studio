"use strict";

/* OpenCV Studio — browser interface.
 *
 * The browser only displays things. All image processing happens in Python;
 * this file sends user actions to the JSON API (see server.py) and renders the
 * state it gets back: open images, their pipeline of steps, and the code.
 */

// ------------------------------------------------------------------ settings
function loadSetting(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function saveSetting(key, value) {
  try { localStorage.setItem(key, value); } catch { /* storage unavailable, e.g. in Colab */ }
}

// ------------------------------------------------------------------ state
const state = {
  menus: [],          // operation menus in order, e.g. ["Image", "Color", ...]
  ops: {},            // operation specs by id
  images: [],         // open images with their steps
  code: "",
  spans: {},          // step id -> [first line, last line] in the code
  activeId: null,     // active image
  selected: {},       // image id -> selected step id
  display: loadSetting("display") || "imshow",
  zoom: 1,
  fit: true,
  comparing: false,
};
const cache = new Map();  // "imageId/stepId" -> { version, img, pixels }

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

// ------------------------------------------------------------------ API
async function api(path, options = {}) {
  const sep = path.includes("?") ? "&" : "?";
  const res = await fetch(`${path}${sep}display=${state.display}`, options);
  let data;
  try { data = await res.json(); } catch { throw new Error(`Server error (${res.status})`); }
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

const postJSON = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

function applyState(data) {
  state.images = data.images;
  state.code = data.code;
  state.spans = data.spans || {};
  if (data.opencv_version) $("cv-version").textContent = `OpenCV ${data.opencv_version}`;
  if (!state.images.some((i) => i.id === state.activeId)) {
    state.activeId = state.images.length ? state.images[state.images.length - 1].id : null;
  }
  for (const im of state.images) {
    if (!im.steps.some((s) => s.id === state.selected[im.id])) {
      state.selected[im.id] = im.steps[im.steps.length - 1].id;
    }
  }
  for (const key of cache.keys()) {
    const [imageId, stepId] = key.split("/");
    const im = state.images.find((i) => i.id === imageId);
    if (!im || !im.steps.some((s) => s.id === stepId)) cache.delete(key);
  }
  render();
}

// ------------------------------------------------------------------ selection helpers
function activeImage() {
  return state.images.find((i) => i.id === state.activeId) || null;
}
function selectedIndex(im) {
  const i = im.steps.findIndex((s) => s.id === state.selected[im.id]);
  return i < 0 ? im.steps.length - 1 : i;
}
function selectedStep(im) {
  return im ? im.steps[selectedIndex(im)] : null;
}
function selectStep(im, index) {
  if (!im || index < 0 || index >= im.steps.length) return;
  state.selected[im.id] = im.steps[index].id;
  render();
}

// ------------------------------------------------------------------ actions
async function openFiles(files) {
  for (const file of [...files]) {
    setStatus(`Opening ${file.name}…`);
    try {
      const data = await api("/api/images", {
        method: "POST",
        headers: { "X-Filename": encodeURIComponent(file.name),
                   "Content-Type": "application/octet-stream" },
        body: file,
      });
      state.activeId = data.opened;
      state.fit = true;
      applyState(data);
      setStatus(`Opened ${file.name}`);
    } catch (err) {
      showError(`${file.name}: ${err.message}`);
    }
  }
}

async function addStep(opId, params = {}) {
  const im = activeImage();
  if (!im) { showError("Open an image first (File → Open image…)."); return; }
  const after = selectedStep(im).id;
  try {
    const data = await postJSON(`/api/images/${im.id}/steps`, { op: opId, params, after });
    state.selected[im.id] = data.selected;
    applyState(data);
    setStatus(`Added: ${params.function || state.ops[opId].title}`);
  } catch (err) {
    showError(err.message);
  }
}

// Parameter changes are sent one request at a time; while a request is running,
// newer values are collected and sent together when it finishes.
let pending = null;
let inflight = false;
function queueUpdate(imageId, stepId, params) {
  if (pending && pending.stepId === stepId) Object.assign(pending.params, params);
  else pending = { imageId, stepId, params: { ...params } };
  if (!inflight) flushUpdates();
}
async function flushUpdates() {
  inflight = true;
  while (pending) {
    const job = pending;
    pending = null;
    try {
      applyState(await postJSON(`/api/images/${job.imageId}/steps/${job.stepId}`,
                                { params: job.params }));
    } catch (err) {
      showError(err.message);
    }
  }
  inflight = false;
}

async function deleteStep(im, step) {
  const idx = im.steps.findIndex((s) => s.id === step.id);
  if (idx <= 0) { showError("The first step reads the image. Use File → Close image instead."); return; }
  state.selected[im.id] = im.steps[idx - 1].id;
  try {
    applyState(await api(`/api/images/${im.id}/steps/${step.id}`, { method: "DELETE" }));
    setStatus(`Deleted: ${step.title}`);
  } catch (err) { showError(err.message); }
}

async function closeImage(id) {
  if (!id) return;
  applyState(await api(`/api/images/${id}`, { method: "DELETE" }));
}

async function refresh() {
  applyState(await api("/api/state"));
}

function copyCode() {
  navigator.clipboard.writeText(state.code).then(
    () => setStatus("Code copied to the clipboard"),
    () => showError("The browser blocked clipboard access; select the code and copy it."));
}

function download(url, filename) {
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
}

function downloadCode() {
  const url = URL.createObjectURL(new Blob([state.code], { type: "text/x-python" }));
  download(url, "opencv_studio_code.py");
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function saveResult() {
  const im = activeImage();
  const st = selectedStep(im);
  if (!st || !st.info) { showError("There is no result to save."); return; }
  download(`/api/images/${im.id}/steps/${st.id}/download.png`, `${st.var}.png`);
}

const actions = {
  "open": () => $("file-input").click(),
  "save": saveResult,
  "close": () => closeImage(state.activeId),
  "close-all": async () => applyState(await api("/api/images", { method: "DELETE" })),
  "copy-code": copyCode,
  "download-code": downloadCode,
  "undo": () => {
    const im = activeImage();
    if (im && im.steps.length > 1) deleteStep(im, im.steps[im.steps.length - 1]);
    else setStatus("Nothing to undo");
  },
  "delete-step": () => { const im = activeImage(); if (im) deleteStep(im, selectedStep(im)); },
  "clear-steps": async () => {
    const im = activeImage();
    if (im) applyState(await api(`/api/images/${im.id}/steps`, { method: "DELETE" }));
  },
  "fit": () => { state.fit = true; drawCanvas(); },
  "actual": () => setZoom(1),
  "zoom-in": () => setZoom(currentZoom() * 1.25),
  "zoom-out": () => setZoom(currentZoom() / 1.25),
  "docs": () => {
    const st = selectedStep(activeImage());
    window.open(state.ops[st ? st.op : "imread"].doc_url, "_blank", "noopener");
  },
  "shortcuts": () => $("shortcuts").showModal(),
  "about": () => $("about").showModal(),
};

// ------------------------------------------------------------------ menus
function buildOperationMenus() {
  const viewMenu = $("view-menu");
  for (const name of state.menus) {
    const menu = document.createElement("div");
    menu.className = "menu";
    menu.dataset.menu = name;
    const title = document.createElement("button");
    title.className = "menu-title";
    title.textContent = name;
    const items = document.createElement("div");
    items.className = "menu-items";
    const ops = Object.values(state.ops).filter((o) => o.menu === name);
    ops.forEach((op, i) => {
      if (op.separator && i > 0) items.append(document.createElement("hr"));
      const b = document.createElement("button");
      b.title = op.summary;
      const label = document.createElement("span");
      const fn = document.createElement("span");
      fn.className = "fn";
      if (op.id === "call") {
        label.textContent = "Search all OpenCV functions…";
        fn.textContent = "Ctrl+K";
        b.addEventListener("click", () => { closeMenus(); openFunctionBrowser(); });
      } else {
        label.textContent = op.title;
        fn.textContent = op.function.split(" + ")[0].split(" / ")[0];
        b.addEventListener("click", () => { closeMenus(); addStep(op.id); });
      }
      b.append(label, fn);
      items.append(b);
    });
    menu.append(title, items);
    viewMenu.before(menu);
  }
}

function closeMenus() {
  document.querySelectorAll(".menu.open").forEach((m) => m.classList.remove("open"));
}

function wireMenus() {
  document.querySelectorAll(".menu").forEach((menu) => {
    const title = menu.querySelector(".menu-title");
    title.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasOpen = menu.classList.contains("open");
      closeMenus();
      if (!wasOpen) menu.classList.add("open");
    });
    title.addEventListener("mouseenter", () => {
      if (document.querySelector(".menu.open") && !menu.classList.contains("open")) {
        closeMenus();
        menu.classList.add("open");
      }
    });
  });
  document.addEventListener("click", closeMenus);
  document.querySelectorAll("[data-action]").forEach((el) => {
    el.addEventListener("click", () => { closeMenus(); actions[el.dataset.action]?.(); });
  });
}

// ------------------------------------------------------------------ rendering
let lastSelectionKey = "";

function render() {
  const im = activeImage();
  const st = selectedStep(im);
  const selectionKey = im ? `${im.id}/${st.id}` : "";
  const selectionChanged = selectionKey !== lastSelectionKey;
  lastSelectionKey = selectionKey;

  renderTabs();
  renderHistory();
  renderParams();
  renderInfo();
  renderCode(selectionChanged);
  $("compare").hidden = !im || selectedIndex(im) === 0;
  drawCanvas();
}

function renderTabs() {
  const tabs = $("tabs");
  tabs.replaceChildren();
  for (const im of state.images) {
    const tab = document.createElement("div");
    tab.className = "tab" + (im.id === state.activeId ? " active" : "");
    tab.setAttribute("role", "tab");
    tab.title = im.filename;
    const label = document.createElement("span");
    label.textContent = im.filename;
    const x = document.createElement("button");
    x.className = "x";
    x.textContent = "×";
    x.setAttribute("aria-label", `Close ${im.filename}`);
    x.addEventListener("click", (e) => { e.stopPropagation(); closeImage(im.id); });
    tab.append(label, x);
    tab.addEventListener("click", () => { state.activeId = im.id; state.fit = true; render(); });
    tabs.append(tab);
  }
  $("empty").hidden = state.images.length > 0;
  canvas.hidden = state.images.length === 0;
}

function extraText(extra) {
  return Object.entries(extra).map(([k, v]) => `${k}: ${v}`).join(", ");
}

function renderHistory() {
  const list = $("history");
  list.replaceChildren();
  const im = activeImage();
  $("history-hint").hidden = !im || im.steps.length > 1;
  if (!im) return;
  const sel = selectedIndex(im);
  im.steps.forEach((st, i) => {
    const li = document.createElement("li");
    li.className = (i === sel ? "selected " : "") + (st.error ? "failed" : "");
    const num = document.createElement("span");
    num.className = "h-num";
    num.textContent = i;
    const body = document.createElement("span");
    body.className = "h-body";
    const title = document.createElement("span");
    title.className = "h-title";
    title.textContent = st.title;
    const sub = document.createElement("span");
    sub.className = "h-sub";
    if (st.error) {
      sub.textContent = "Failed — select to see why";
    } else {
      const code = document.createElement("code");
      code.textContent = st.var;
      sub.append(code);
      const extra = extraText(st.extra);
      if (extra) sub.append(` · ${extra}`);
      else if (i === 0) sub.append(` · ${im.filename}`);
    }
    body.append(title, sub);
    li.append(num, body);
    if (i > 0) {
      const del = document.createElement("button");
      del.className = "h-del";
      del.textContent = "×";
      del.title = "Delete this step";
      del.setAttribute("aria-label", `Delete step ${i}`);
      del.addEventListener("click", (e) => { e.stopPropagation(); deleteStep(im, st); });
      li.append(del);
    }
    li.addEventListener("click", () => selectStep(im, i));
    list.append(li);
  });
}

// --- parameters ---------------------------------------------------------
let paramsKey = "";
let paramControls = {};   // name -> { set(value), help? }

function renderParams() {
  const box = $("params");
  const im = activeImage();
  const st = selectedStep(im);
  if (!st) {
    paramsKey = "";
    $("params-title").textContent = "Parameters";
    box.replaceChildren(Object.assign(document.createElement("p"),
      { className: "muted", textContent: "Open an image to begin." }));
    return;
  }
  const key = [im.id, st.id, st.op, JSON.stringify(st.limits), JSON.stringify(st.image_choices || []),
               st.params.function || "", st.params.overload || 0].join("/");
  if (key === paramsKey) {          // same step: update values, keep the controls
    for (const [name, ctl] of Object.entries(paramControls)) {
      ctl.set(st.op === "call" ? (st.params.args || {})[name] : st.params[name]);
    }
    renderStepError(st);
    return;
  }
  paramsKey = key;
  paramControls = {};
  const op = state.ops[st.op];
  $("params-title").textContent = `Step ${selectedIndex(im)}: ${st.op === "call" ? "OpenCV function" : op.title}`;
  box.replaceChildren();

  const err = document.createElement("div");
  err.id = "step-error";
  err.className = "step-error";
  box.append(err);
  renderStepError(st);
  if (st.op === "call") { renderCallParams(box, im, st); return; }

  const head = document.createElement("p");
  head.className = "fn-head";
  const fn = document.createElement("code");
  fn.textContent = op.function;
  const link = Object.assign(document.createElement("a"),
    { href: op.doc_url, target: "_blank", rel: "noopener", textContent: "documentation" });
  head.append(fn, ` — ${op.summary} `, link);
  box.append(head);

  if (!op.params.length) {
    box.append(Object.assign(document.createElement("p"),
      { className: "muted", textContent: "This function has no parameters." }));
  }
  for (const p of op.params) box.append(paramControl(im, st, p));
}

function renderStepError(st) {
  const err = $("step-error");
  if (!err) return;
  err.hidden = !st.error;
  err.textContent = st.error || "";
}

function paramControl(im, st, p) {
  const wrap = document.createElement("div");
  wrap.className = "param";
  const id = `param-${p.name}`;
  const head = document.createElement("div");
  head.className = "param-label";
  const label = Object.assign(document.createElement("label"), { htmlFor: id, textContent: p.label });
  const argName = Object.assign(document.createElement("code"), { textContent: p.name });
  head.append(label, argName);
  wrap.append(head);
  const help = document.createElement("p");
  help.className = "help";
  const send = (value) => queueUpdate(im.id, st.id, { [p.name]: value });
  const isActive = (el) => document.activeElement === el;

  if (p.type === "choice") {
    const sel = document.createElement("select");
    sel.id = id;
    for (const c of p.choices) {
      sel.append(Object.assign(document.createElement("option"), { value: c.value, textContent: c.label }));
    }
    const describe = () => {
      const c = p.choices.find((c) => c.value === sel.value);
      help.replaceChildren();
      if (c && /^[A-Z][A-Z0-9_]+$/.test(c.value)) {
        help.append(Object.assign(document.createElement("code"), { textContent: `cv2.${c.value}` }));
        if (c.help) help.append(" — ");
      }
      help.append((c && c.help) || p.help || "");
      help.hidden = !help.textContent;
    };
    sel.addEventListener("change", () => { describe(); send(sel.value); });
    paramControls[p.name] = { set: (v) => { if (!isActive(sel)) { sel.value = v; describe(); } } };
    paramControls[p.name].set(st.params[p.name]);
    describe();
    wrap.append(sel, help);
    return wrap;
  }

  if (p.type === "image") {
    const sel = document.createElement("select");
    sel.id = id;
    for (const c of st.image_choices || []) {
      sel.append(Object.assign(document.createElement("option"), { value: c.value, textContent: c.label }));
    }
    sel.addEventListener("change", () => send(sel.value));
    paramControls[p.name] = { set: (v) => { if (!isActive(sel)) sel.value = v; } };
    paramControls[p.name].set(st.params[p.name]);
    help.textContent = p.help;
    help.hidden = !p.help;
    wrap.append(sel, help);
    return wrap;
  }

  if (p.type === "color") {
    const row = document.createElement("div");
    row.className = "color-row";
    const pick = Object.assign(document.createElement("input"), { type: "color", id });
    const text = document.createElement("code");
    const hex = (bgr) => "#" + [bgr[2], bgr[1], bgr[0]].map((c) => c.toString(16).padStart(2, "0")).join("");
    pick.addEventListener("input", () => {
      const v = pick.value;
      text.textContent = `(B, G, R) = (${parseInt(v.slice(5, 7), 16)}, ${parseInt(v.slice(3, 5), 16)}, ${parseInt(v.slice(1, 3), 16)})`;
      send(v);
    });
    paramControls[p.name] = { set: (v) => {
      if (!v) return;
      if (!isActive(pick)) pick.value = hex(v);
      text.textContent = `(B, G, R) = (${v[0]}, ${v[1]}, ${v[2]})`;
    } };
    paramControls[p.name].set(st.params[p.name]);
    row.append(pick, text);
    help.textContent = p.help;
    help.hidden = !p.help;
    wrap.append(row, help);
    return wrap;
  }

  if (p.type === "text") {
    const input = Object.assign(document.createElement("input"), { type: "text", id, maxLength: 200 });
    let timer;
    input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => send(input.value), 250); });
    paramControls[p.name] = { set: (v) => { if (!isActive(input)) input.value = v ?? ""; } };
    paramControls[p.name].set(st.params[p.name]);
    help.textContent = p.help;
    help.hidden = !p.help;
    wrap.append(input, help);
    return wrap;
  }

  if (p.type === "bool") {
    const lab = document.createElement("label");
    lab.className = "check";
    const box = Object.assign(document.createElement("input"), { type: "checkbox", id });
    box.addEventListener("change", () => send(box.checked));
    lab.append(box, "Enabled");
    paramControls[p.name] = { set: (v) => { box.checked = !!v; } };
    paramControls[p.name].set(st.params[p.name]);
    help.textContent = p.help;
    help.hidden = !p.help;
    wrap.append(lab, help);
    return wrap;
  }

  // int or float: slider + number box
  const lim = st.limits[p.name] || {};
  const step = p.odd ? 2 : p.step;
  const row = document.createElement("div");
  row.className = "row";
  const range = Object.assign(document.createElement("input"),
    { type: "range", id, min: lim.min, max: lim.max, step });
  const number = Object.assign(document.createElement("input"),
    { type: "number", min: lim.min, max: lim.max, step });
  number.setAttribute("aria-label", p.label);
  const parse = (v) => (p.type === "int" ? parseInt(v, 10) : parseFloat(v));
  range.addEventListener("input", () => { number.value = range.value; send(parse(range.value)); });
  number.addEventListener("change", () => {
    if (number.value === "" || Number.isNaN(parse(number.value))) return;
    range.value = number.value;
    send(parse(number.value));
  });
  paramControls[p.name] = {
    set: (v) => {
      if (!isActive(range)) range.value = v;
      if (!isActive(number)) number.value = v;
    },
  };
  paramControls[p.name].set(st.params[p.name]);
  row.append(range, number);
  let text = p.help || "";
  if (p.odd && !/odd/i.test(text)) text = (text ? text + " " : "") + "(Odd numbers only.)";
  help.textContent = text;
  help.hidden = !text;
  wrap.append(row, help);
  return wrap;
}

// --- parameters of a call step (any OpenCV function) -----------------------------
function renderCallParams(box, im, st) {
  const entry = st.call;
  if (!entry) { box.append("Choose a function with Functions → Search all OpenCV functions…"); return; }
  const ovIndex = st.params.overload || 0;
  const ov = entry.overloads[ovIndex];

  box.append(Object.assign(document.createElement("p"), { className: "call-sig", textContent: ov.signature }));
  if (ov.brief) box.append(Object.assign(document.createElement("p"), { className: "fn-head", textContent: ov.brief }));

  if (entry.overloads.length > 1) {
    const wrap = document.createElement("div");
    wrap.className = "param";
    wrap.append(Object.assign(document.createElement("label"), { textContent: "Variant (overload)" }));
    const sel = document.createElement("select");
    entry.overloads.forEach((o, i) => sel.append(Object.assign(document.createElement("option"),
      { value: i, textContent: o.signature.replace(/^cv2\./, "") })));
    sel.value = ovIndex;
    sel.addEventListener("change", () => queueUpdate(im.id, st.id, { overload: parseInt(sel.value, 10) }));
    wrap.append(sel);
    box.append(wrap);
  }

  if (ov.doc) {
    const det = document.createElement("details");
    det.className = "call-doc";
    det.append(Object.assign(document.createElement("summary"), { textContent: "Documentation" }),
               Object.assign(document.createElement("pre"), { textContent: ov.doc }));
    box.append(det);
  }

  const hint = document.createElement("p");
  hint.className = "vars-hint";
  hint.append("Type values as Python, e.g. ", code("(5, 5)"), ", ", code("cv2.THRESH_BINARY"), " or ",
              code("np.ones((3, 3), np.uint8)"), ". Earlier results: ");
  st.names.forEach((n, i) => { if (i) hint.append(", "); hint.append(code(n)); });
  box.append(hint);

  const inputs = {};
  const collect = () => Object.fromEntries(Object.entries(inputs)
    .map(([k, el]) => [k, el.value.trim()]).filter(([, v]) => v));
  for (const a of ov.args) {
    if (a.output) continue;
    const wrap = document.createElement("div");
    wrap.className = "param";
    const head = document.createElement("div");
    head.className = "param-label";
    const label = Object.assign(document.createElement("label"), { htmlFor: `arg-${a.name}` });
    label.append(code(a.name));
    label.append(Object.assign(document.createElement("span"),
      { className: "badge" + (a.required ? " req" : ""), textContent: a.required ? "required" : "optional" }));
    head.append(label);
    const input = Object.assign(document.createElement("input"), { type: "text", id: `arg-${a.name}`,
      spellcheck: false, autocomplete: "off" });
    const isImage = a.name === ov.image_arg;
    input.placeholder = isImage ? `${st.input_var}  (the input of this step)`
      : (a.required ? "required" : "leave empty for the default");
    input.value = (st.params.args || {})[a.name] || "";
    input.addEventListener("change", () => queueUpdate(im.id, st.id, { args: collect() }));
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") input.blur(); });
    inputs[a.name] = input;
    paramControls[a.name] = { set: (v) => { if (document.activeElement !== input) input.value = v || ""; } };
    const help = document.createElement("p");
    help.className = "help";
    const text = isImage ? "Leave empty to use the result of the previous step. " + (a.help || "") : a.help;
    help.textContent = text.length > 260 ? text.slice(0, 257) + "…" : text;
    help.title = text;
    help.hidden = !text;
    wrap.append(head, input, help);
    box.append(wrap);
  }

  if (ov.returns.length) {
    const wrap = document.createElement("div");
    wrap.className = "param";
    wrap.append(Object.assign(document.createElement("label"), { textContent: "Show this result" }));
    const sel = document.createElement("select");
    sel.append(Object.assign(document.createElement("option"), { value: "auto", textContent: "Automatic (first image)" }));
    for (const r of ov.returns) sel.append(Object.assign(document.createElement("option"), { value: r, textContent: r }));
    sel.value = st.params.show || "auto";
    sel.addEventListener("change", () => queueUpdate(im.id, st.id, { show: sel.value }));
    wrap.append(sel, Object.assign(document.createElement("p"), { className: "help",
      textContent: `Returns: ${ov.returns.join(", ")}. Results that are not images appear under Result.` }));
    box.append(wrap);
  }
}

function code(text) {
  return Object.assign(document.createElement("code"), { textContent: text });
}

// --- function browser -----------------------------------------------------------
let functionList = null;
let fnActive = 0;
let fnShown = [];

async function openFunctionBrowser() {
  if (!activeImage()) { showError("Open an image first (File → Open image…)."); return; }
  const dlg = $("functions");
  $("fn-search").value = "";
  dlg.showModal();
  $("fn-search").focus();
  if (!functionList) {
    try {
      functionList = (await (await fetch("/api/functions")).json()).functions;
    } catch (err) {
      showError("Could not load the list of functions.");
      dlg.close();
      return;
    }
  }
  renderFunctionResults();
}

function renderFunctionResults() {
  const q = $("fn-search").value.trim().toLowerCase();
  const imageOnly = $("fn-image-only").checked;
  let list = functionList.filter((f) => !imageOnly || f.takes_image);
  if (q) {
    const terms = q.split(/\s+/);
    const score = (f) => {
      const short = f.name.split(".").pop().toLowerCase();
      if (short === q) return 0;
      if (short.startsWith(q)) return 1;
      if (short.includes(q)) return 2;
      return 3;
    };
    list = list.filter((f) => terms.every((t) => `${f.name} ${f.brief}`.toLowerCase().includes(t)))
      .sort((a, b) => score(a) - score(b) || a.name.length - b.name.length);
  }
  $("fn-count").textContent = `${list.length} of ${functionList.length} functions`;
  fnShown = list.slice(0, 200);
  fnActive = 0;
  const ol = $("fn-results");
  ol.replaceChildren();
  fnShown.forEach((f, i) => {
    const li = document.createElement("li");
    li.className = i === 0 ? "active" : "";
    li.title = f.signature;
    li.append(Object.assign(document.createElement("span"), { className: "fn-name", textContent: f.name }),
              Object.assign(document.createElement("span"), { className: "fn-brief", textContent: f.brief }));
    li.addEventListener("click", () => pickFunction(f.name));
    ol.append(li);
  });
  if (list.length > fnShown.length) {
    ol.append(Object.assign(document.createElement("li"), { className: "fn-more",
      textContent: `${list.length - fnShown.length} more — type to narrow the search` }));
  }
}

function moveFunctionSelection(delta) {
  const items = [...$("fn-results").children].filter((li) => !li.classList.contains("fn-more"));
  if (!items.length) return;
  items[fnActive]?.classList.remove("active");
  fnActive = Math.max(0, Math.min(items.length - 1, fnActive + delta));
  items[fnActive].classList.add("active");
  items[fnActive].scrollIntoView({ block: "nearest" });
}

function pickFunction(name) {
  $("functions").close();
  addStep("call", { function: name });
}

$("fn-search").addEventListener("input", renderFunctionResults);
$("fn-image-only").addEventListener("change", renderFunctionResults);
$("fn-search").addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { e.preventDefault(); moveFunctionSelection(1); }
  if (e.key === "ArrowUp") { e.preventDefault(); moveFunctionSelection(-1); }
  if (e.key === "Enter" && fnShown[fnActive]) { e.preventDefault(); pickFunction(fnShown[fnActive].name); }
});

// --- result information ------------------------------------------------------
function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 ** 2).toFixed(2)} MB`;
}

function renderInfo() {
  const dl = $("info");
  dl.replaceChildren();
  const im = activeImage();
  const st = selectedStep(im);
  const add = (k, v, cls) => {
    dl.append(Object.assign(document.createElement("dt"), { textContent: k }),
              Object.assign(document.createElement("dd"), { textContent: v, className: cls || "" }));
  };
  if (!st) { add("", "No image open."); return; }
  if (!st.info) { add("Result", "None — this step failed."); return; }
  const i = st.info;
  add("Variable", st.var);
  add("Size", `${i.width} × ${i.height} px`);
  add("Channels", `${i.channels} (${st.channel_names.join(", ")})`);
  add("Data type", i.dtype);
  add("Shape", `(${i.shape.join(", ")})`);
  add("Value range", `${+i.min.toFixed(3)} – ${+i.max.toFixed(3)}`);
  if (selectedIndex(im) === 0) {
    add("File", im.filename);
    add("File size", formatBytes(im.file_size));
  }
  for (const [k, v] of Object.entries(st.extra)) add(k, String(v), "extra");
}

// --- code -------------------------------------------------------------------
function highlightLine(src) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const re = /(#.*$)|("(?:\\.|[^"\\])*")|\b(import|from|as|def|return|for|in|if|else|is|not|None|True|False|while)\b|\b(\d+(?:\.\d+)?)\b|\b([A-Za-z_]\w*)(?=\()/g;
  let out = "", last = 0, m;
  while ((m = re.exec(src))) {
    out += esc(src.slice(last, m.index));
    const cls = m[1] ? "com" : m[2] ? "str" : m[3] ? "kw" : m[4] ? "num" : "fn";
    out += `<span class="tok-${cls}">${esc(m[0])}</span>`;
    last = re.lastIndex;
  }
  return out + esc(src.slice(last));
}

function renderCode(scroll) {
  const pre = $("code");
  const st = selectedStep(activeImage());
  const span = st ? state.spans[st.id] : null;
  const lines = state.code.replace(/\n$/, "").split("\n");
  pre.innerHTML = lines.map((ln, i) => {
    const hl = span && i >= span[0] && i <= span[1] ? " hl" : "";
    return `<span class="ln${hl}">${highlightLine(ln) || " "}</span>`;
  }).join("");
  if (scroll && span) {
    const first = pre.children[span[0]];
    if (first) {
      const top = first.offsetTop - pre.offsetTop;
      if (top < pre.scrollTop || top > pre.scrollTop + pre.clientHeight - 40) {
        pre.scrollTop = Math.max(0, top - 30);
      }
    }
  }
}

// ------------------------------------------------------------------ viewer
// Which step is on screen: the selected one, its input while comparing, or the
// nearest earlier step with a result if the selected step failed.
function displayedStep() {
  const im = activeImage();
  if (!im) return null;
  let i = selectedIndex(im);
  let note = "";
  if (state.comparing && i > 0) { i -= 1; note = `Input of the step: ${im.steps[i].var}`; }
  while (i > 0 && !im.steps[i].info) {
    i -= 1;
    note = `This step failed — showing ${im.steps[i].var}`;
  }
  return { im, step: im.steps[i], note };
}

function loadStepImage(im, st) {
  const key = `${im.id}/${st.id}`;
  const cached = cache.get(key);
  if (cached && cached.version === st.version) return Promise.resolve(cached);
  if (cached && cached.loading === st.version) return cached.promise;
  const promise = new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const off = document.createElement("canvas");
      off.width = img.naturalWidth;
      off.height = img.naturalHeight;
      const octx = off.getContext("2d", { willReadFrequently: true });
      octx.drawImage(img, 0, 0);
      const entry = { version: st.version, img,
                      pixels: octx.getImageData(0, 0, off.width, off.height) };
      cache.set(key, entry);
      resolve(entry);
    };
    img.onerror = reject;
    img.src = `/api/images/${im.id}/steps/${st.id}/display.png?v=${st.version}`;
  });
  cache.set(key, { ...(cached || {}), loading: st.version, promise });
  return promise;
}

function fitZoom(w, h) {
  const vp = $("viewport");
  return Math.min(1, (vp.clientWidth - 32) / w, (vp.clientHeight - 32) / h);
}

function currentZoom() {
  const d = displayedStep();
  if (!d || !d.step.info) return state.zoom;
  return state.fit ? fitZoom(d.step.info.width, d.step.info.height) : state.zoom;
}

function setZoom(z) {
  state.zoom = Math.min(32, Math.max(0.02, z));
  state.fit = false;
  drawCanvas();
}

let shown = null;  // { im, step } currently painted on the canvas

function drawCanvas() {
  const d = displayedStep();
  const viewing = $("viewing");
  if (!d || !d.step.info) { shown = null; viewing.hidden = true; return; }
  viewing.hidden = !d.note;
  viewing.textContent = d.note;
  loadStepImage(d.im, d.step).then((entry) => {
    const now = displayedStep();
    if (!now || now.step.id !== d.step.id || now.step.version !== entry.version) return;
    const z = currentZoom();
    canvas.width = entry.img.naturalWidth;
    canvas.height = entry.img.naturalHeight;
    canvas.style.width = `${Math.max(1, Math.round(canvas.width * z))}px`;
    canvas.style.height = `${Math.max(1, Math.round(canvas.height * z))}px`;
    canvas.style.imageRendering = z >= 1 ? "pixelated" : "auto";
    ctx.drawImage(entry.img, 0, 0);
    shown = { im: d.im, step: d.step, entry };
    $("status-zoom").textContent = `${Math.round(z * 100)}%${state.fit ? " (fit)" : ""}`;
  }).catch(() => showError("Could not load the image from the server."));
}

canvas.addEventListener("mousemove", (e) => {
  if (!shown) return;
  const { step, entry } = shown;
  const z = canvas.getBoundingClientRect().width / canvas.width;
  const x = Math.floor(e.offsetX / z), y = Math.floor(e.offsetY / z);
  if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return;
  const k = (y * canvas.width + x) * 4, d = entry.pixels.data;
  // The PNG stores array channel 0 as blue, 1 as green, 2 as red, 3 as alpha.
  const byChannel = [d[k + 2], d[k + 1], d[k], d[k + 3]];
  const names = step.channel_names;
  let val = step.info.channels === 1
    ? `${names[0]} ${d[k]}`
    : names.map((n, i) => `${n} ${byChannel[i]}`).join("  ");
  if (step.info.dtype !== "uint8") val += "  (8-bit preview)";
  $("status-pos").textContent = `x ${x}, y ${y}  →  ${step.var}[${y}, ${x}]`;
  $("status-val").textContent = val;
});
canvas.addEventListener("mouseleave", () => {
  $("status-pos").textContent = "";
  $("status-val").textContent = "";
});
window.addEventListener("resize", () => { if (state.fit) drawCanvas(); });

function setComparing(on) {
  if (state.comparing === on) return;
  state.comparing = on;
  $("compare").classList.toggle("active", on);
  drawCanvas();
}
const compareBtn = $("compare");
compareBtn.addEventListener("pointerdown", () => setComparing(true));
["pointerup", "pointerleave", "pointercancel"].forEach((t) =>
  compareBtn.addEventListener(t, () => setComparing(false)));

// ------------------------------------------------------------------ messages
let statusTimer;
function setStatus(msg, isError = false) {
  const el = $("status-msg");
  el.textContent = msg;
  el.classList.toggle("error", isError);
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => { el.textContent = ""; }, isError ? 8000 : 3000);
}

let toastTimer;
function showError(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  setStatus(msg, true);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 7000);
}
$("toast").addEventListener("click", () => { $("toast").hidden = true; });

// ------------------------------------------------------------------ keyboard
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    openFunctionBrowser();
    return;
  }
  if (e.target.closest("input, select, textarea, dialog")) return;
  const mod = e.ctrlKey || e.metaKey;
  const key = e.key.toLowerCase();
  if (mod && key === "o") { e.preventDefault(); actions.open(); return; }
  if (mod && key === "s") { e.preventDefault(); actions.save(); return; }
  if (mod && key === "z") { e.preventDefault(); actions.undo(); return; }
  if (mod || e.altKey) return;
  const im = activeImage();
  if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); actions["delete-step"](); return; }
  if (e.key === "ArrowUp" && im) { e.preventDefault(); selectStep(im, selectedIndex(im) - 1); return; }
  if (e.key === "ArrowDown" && im) { e.preventDefault(); selectStep(im, selectedIndex(im) + 1); return; }
  if (e.key === " ") { e.preventDefault(); if (!e.repeat) setComparing(true); return; }
  const map = { "0": "fit", "1": "actual", "+": "zoom-in", "=": "zoom-in", "-": "zoom-out" };
  if (map[e.key]) { e.preventDefault(); actions[map[e.key]](); }
  if (e.key === "Escape") closeMenus();
});
document.addEventListener("keyup", (e) => { if (e.key === " ") setComparing(false); });

// ------------------------------------------------------------------ files
$("file-input").addEventListener("change", (e) => {
  openFiles(e.target.files);
  e.target.value = "";
});
$("empty-open").addEventListener("click", () => actions.open());

const vp = $("viewport");
["dragenter", "dragover"].forEach((t) => vp.addEventListener(t, (e) => {
  e.preventDefault();
  vp.classList.add("drag");
}));
["dragleave", "drop"].forEach((t) => vp.addEventListener(t, () => vp.classList.remove("drag")));
vp.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) openFiles(e.dataTransfer.files);
});

// ------------------------------------------------------------------ display setting
const displaySel = $("display-mode");
displaySel.value = state.display;
displaySel.addEventListener("change", () => {
  state.display = displaySel.value;
  saveSetting("display", state.display);
  refresh();
});

// ------------------------------------------------------------------ start
(async function init() {
  try {
    const res = await fetch("/api/operations");
    const data = await res.json();
    state.menus = data.menus;
    for (const op of data.operations) state.ops[op.id] = op;
    buildOperationMenus();
    wireMenus();
    await refresh();
  } catch (err) {
    wireMenus();
    showError(`Could not reach the OpenCV Studio server: ${err.message}`);
  }
})();
