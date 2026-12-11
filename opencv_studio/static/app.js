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
// The server writes a random token into the page; every API request sends it, so
// other websites cannot send commands to the studio.
const TOKEN = document.querySelector('meta[name="studio-token"]')?.content || "";

function authFetch(path, options = {}) {
  return fetch(path, { ...options, headers: { ...(options.headers || {}), "X-Studio-Token": TOKEN } });
}

async function api(path, options = {}) {
  const sep = path.includes("?") ? "&" : "?";
  const res = await authFetch(`${path}${sep}display=${state.display}`, options);
  let data;
  try { data = await res.json(); } catch { throw new Error(`Server error (${res.status})`); }
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

const postJSON = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

function applyState(data) {
  state.history = data.history || { undo: null, redo: null };
  updateHistoryLabels();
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

async function undoRedo(which) {
  const label = state.history?.[which];
  if (!label) { setStatus(which === "undo" ? "Nothing to undo" : "Nothing to redo"); return; }
  try {
    const data = await api(`/api/${which}`, { method: "POST" });
    applyState(data);
    setStatus(`${which === "undo" ? "Undone" : "Redone"}: ${data.done}`);
  } catch (err) { showError(err.message); }
}

function updateHistoryLabels() {
  const h = state.history || {};
  const set = (id, base, label, key) => {
    const el = $(id);
    if (!el) return;
    el.title = label ? `${base}: ${label} (${key})` : `Nothing to ${base.toLowerCase()}`;
    el.disabled = false;
    el.classList.toggle("dim", !label);
  };
  set("quick-undo", "Undo", h.undo, "Ctrl+Z");
  set("quick-redo", "Redo", h.redo, "Ctrl+Y");
  const mu = $("menu-undo"), mr = $("menu-redo");
  if (mu) mu.querySelector(".mi-left").lastChild.textContent = h.undo ? `Undo: ${h.undo}` : "Undo";
  if (mr) mr.querySelector(".mi-left").lastChild.textContent = h.redo ? `Redo: ${h.redo}` : "Redo";
}

async function moveStep(im, step, to) {
  try {
    applyState(await postJSON(`/api/images/${im.id}/steps/${step.id}/move`, { to }));
    setStatus(`Moved: ${step.title}`);
  } catch (err) { showError(err.message); }
}

function moveSelected(delta) {
  const im = activeImage();
  if (!im) return;
  const i = selectedIndex(im);
  if (i === 0) { setStatus("The first step reads the image and always stays first."); return; }
  const to = i + delta;
  if (to < 1 || to >= im.steps.length) return;
  moveStep(im, im.steps[i], to);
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

// ------------------------------------------------------------------ icons
const SVG_NS = "http://www.w3.org/2000/svg";
// Colour of each menu's icons, like the coloured command groups of CAD programs.
const MENU_COLORS = {
  File: "#9aa4b8", Image: "#4c8dff", Color: "#c08cff", Filter: "#35c7bd", Threshold: "#f2b84b",
  Morphology: "#ff8fb1", Edges: "#ff9d5c", Detect: "#6bd49a", Combine: "#56c7ff", Draw: "#ff6b6b",
  Functions: "#d7dbe3",
};
const CUSTOM_COLOR = "#e0c65a";
const menuColor = (menu) => MENU_COLORS[menu] || CUSTOM_COLOR;

function icon(name, cls = "icon") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", cls);
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `/static/icons.svg#ti-${name || "puzzle"}`);
  svg.append(use);
  return svg;
}

// Add the icon named in data-icon to buttons written in index.html.
function decorateIcons(root = document) {
  root.querySelectorAll("[data-icon]:not([data-iconized])").forEach((el) => {
    el.dataset.iconized = "1";
    const ic = icon(el.dataset.icon);
    if (el.closest(".menu-items")) {
      const left = document.createElement("span");
      left.className = "mi-left";
      [...el.childNodes].filter((n) => n.nodeName !== "KBD").forEach((n) => left.append(n));
      left.prepend(ic);
      el.prepend(left);
    } else {
      el.prepend(ic);
    }
  });
}

// ------------------------------------------------------------------ saving
let formatList = null;
let saveScope = "step";

async function openSaveDialog(scope = "step") {
  const im = activeImage();
  if (!im) { showError("Open an image first (File → Open image…)."); return; }
  if (!formatList) {
    try { formatList = (await (await authFetch("/api/formats")).json()).formats; }
    catch { showError("Could not load the list of image formats."); return; }
    const sel = $("save-format");
    sel.replaceChildren(...formatList.map((f) => Object.assign(document.createElement("option"),
      { value: f.ext, textContent: `${f.label} (.${f.ext})` })));
    sel.value = loadSetting("save-format") || "png";
    if (!sel.value) sel.value = "png";
  }
  saveScope = scope;
  $("save-scope").value = scope;
  updateSaveDialog(true);
  $("save-dialog").showModal();
}

function currentFormat() {
  return formatList.find((f) => f.ext === $("save-format").value) || formatList[0];
}

function updateSaveDialog(resetQuality = false) {
  const f = currentFormat();
  saveScope = $("save-scope").value;
  const opt = f.option;
  const range = $("save-quality"), num = $("save-quality-num");
  [range, num, $("save-quality-label")].forEach((el) => { el.hidden = !opt; });
  range.parentElement.hidden = !opt;
  if (opt) {
    $("save-quality-label").textContent = opt.label;
    for (const el of [range, num]) { el.min = opt.min; el.max = opt.max; }
    if (resetQuality || +range.value > opt.max || +range.value < opt.min) {
      const saved = parseInt(loadSetting(`quality-${f.ext}`), 10);
      range.value = num.value = Number.isNaN(saved) ? opt.default : saved;
    }
  }
  // What has to change for this format, and the matching Python code.
  const im = activeImage();
  const steps = saveScope === "step" ? [selectedStep(im)]
    : saveScope === "steps" ? im.steps.filter((s) => s.info)
    : state.images.map((d) => [...d.steps].reverse().find((s) => s.info)).filter(Boolean);
  const notes = new Set();
  const lines = [];
  const params = opt ? `, [cv2.${opt.flag}, ${range.value}]` : "";
  for (const st of steps) {
    if (!st || !st.info) continue;
    let v = st.var;
    if (!["uint8", "uint16"].includes(st.info.dtype)) {
      notes.add("values scaled to 0–255 (8-bit)");
      lines.push(`${v}_8bit = cv2.normalize(${v}, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)`);
      v = `${v}_8bit`;
    } else if (st.info.dtype === "uint16" && !f.keeps_16bit) {
      notes.add("16-bit reduced to 8-bit");
      lines.push(`${v}_8bit = (${v} // 257).astype("uint8")`);
      v = `${v}_8bit`;
    }
    if (st.info.channels === 4 && !f.keeps_alpha) {
      notes.add("transparency (alpha) removed");
      lines.push(`${v}_bgr = cv2.cvtColor(${v}, cv2.COLOR_BGRA2BGR)`);
      v = `${v}_bgr`;
    }
    lines.push(`cv2.imwrite("${st.var}.${f.ext}", ${v}${params})`);
  }
  $("save-notes").textContent = notes.size ? `For ${f.label}: ${[...notes].join("; ")}.` : "";
  $("save-code").innerHTML = lines.map(highlightLine).join("\n");
  $("save-title").textContent = saveScope === "step" ? "Save result" : "Save results as a ZIP file";
}

async function doSave() {
  const f = currentFormat();
  const im = activeImage();
  const st = selectedStep(im);
  const quality = f.option ? `&quality=${$("save-quality").value}` : "";
  let url, name;
  if (saveScope === "step") {
    if (!st.info) { showError("This step has no result to save."); return; }
    url = `/api/images/${im.id}/steps/${st.id}/save?format=${f.ext}${quality}`;
    name = `${st.var}.${f.ext}`;
  } else {
    url = `/api/save-all?format=${f.ext}${quality}&scope=${saveScope}&image=${im.id}`;
    name = saveScope === "steps" ? `${im.var}_steps.zip` : "opencv_studio_results.zip";
  }
  saveSetting("save-format", f.ext);
  if (f.option) saveSetting(`quality-${f.ext}`, $("save-quality").value);
  try {
    const res = await authFetch(url);
    if (!res.ok) {
      let msg = res.statusText;
      try { msg = (await res.json()).error; } catch { /* not JSON */ }
      throw new Error(msg);
    }
    const blobUrl = URL.createObjectURL(await res.blob());
    download(blobUrl, name);
    setTimeout(() => URL.revokeObjectURL(blobUrl), 2000);
    $("save-dialog").close();
    setStatus(`Saved ${name}`);
  } catch (err) {
    showError(err.message);
  }
}

$("save-format").addEventListener("change", () => updateSaveDialog(true));
$("save-scope").addEventListener("change", () => updateSaveDialog());
$("save-quality").addEventListener("input", () => { $("save-quality-num").value = $("save-quality").value; updateSaveDialog(); });
$("save-quality-num").addEventListener("change", () => { $("save-quality").value = $("save-quality-num").value; updateSaveDialog(); });
$("save-go").addEventListener("click", doSave);

// ------------------------------------------------------------------ panels
const PANELS = { sidebar: "no-sidebar", code: "no-code", toolbar: "no-toolbar" };

function setPanel(name, visible) {
  document.body.classList.toggle(PANELS[name], !visible);
  saveSetting(`panel-${name}`, visible ? "1" : "0");
  requestAnimationFrame(() => { if (state.fit) drawCanvas(); });
}
function togglePanel(name) {
  setPanel(name, document.body.classList.contains(PANELS[name]));
}
for (const name of Object.keys(PANELS)) {
  if (loadSetting(`panel-${name}`) === "0") document.body.classList.add(PANELS[name]);
}

// Drag the thin bars between the panels to resize them.
function makeSplitter(el, onMove, key) {
  el.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    el.classList.add("dragging");
    document.body.classList.add("dragging-split");
    const move = (ev) => onMove(ev);
    const up = () => {
      el.removeEventListener("pointermove", move);
      el.classList.remove("dragging");
      document.body.classList.remove("dragging-split");
      const ws = document.querySelector(".workspace");
      saveSetting(key, ws.style.getPropertyValue(key === "sidebar-w" ? "--sidebar-w" : "--code-h"));
      if (state.fit) drawCanvas();
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up, { once: true });
  });
}
const workspace = document.querySelector(".workspace");
makeSplitter($("vsplit"), (e) => {
  const w = Math.min(Math.max(window.innerWidth - e.clientX, 240), window.innerWidth * 0.6);
  workspace.style.setProperty("--sidebar-w", `${Math.round(w)}px`);
}, "sidebar-w");
makeSplitter($("hsplit"), (e) => {
  const rect = workspace.getBoundingClientRect();
  const h = Math.min(Math.max(rect.bottom - e.clientY, 80), rect.height * 0.75);
  workspace.style.setProperty("--code-h", `${Math.round(h)}px`);
}, "code-h");
for (const [key, prop] of [["sidebar-w", "--sidebar-w"], ["code-h", "--code-h"]]) {
  const v = loadSetting(key);
  if (v) workspace.style.setProperty(prop, v);
}

// ------------------------------------------------------------------ custom functions
let pluginState = null;
let editingFile = null;

async function openCustomDialog(startNew = false) {
  try {
    pluginState = (await (await authFetch("/api/plugins")).json()).plugins;
  } catch {
    showError("Could not load the custom functions.");
    return;
  }
  renderCustomList();
  $("custom-dialog").showModal();
  if (startNew) newCustomFile();
}

function showCustomView(edit) {
  $("custom-list-view").hidden = edit;
  $("custom-edit-view").hidden = !edit;
}

function renderCustomList() {
  showCustomView(false);
  $("custom-folder").textContent = pluginState.folder;
  const ul = $("custom-files");
  ul.replaceChildren();
  if (!pluginState.files.length) {
    ul.append(Object.assign(document.createElement("li"), { className: "cf-empty",
      textContent: "No custom functions yet. Click “New custom function” to write one." }));
  }
  for (const f of pluginState.files) {
    const li = document.createElement("li");
    li.append(icon(f.error ? "alert-triangle" : "puzzle"));
    const body = document.createElement("div");
    body.className = "cf-body";
    body.append(Object.assign(document.createElement("span"), { className: "cf-name", textContent: f.name }));
    body.append(Object.assign(document.createElement("span"), { className: "cf-funcs",
      textContent: f.functions.length ? f.functions.join(" · ") : "(no functions loaded)" }));
    if (!f.editable) body.append(Object.assign(document.createElement("span"),
      { className: "cf-funcs", textContent: `Read-only, from ${f.folder}` }));
    if (f.error) body.append(Object.assign(document.createElement("span"), { className: "cf-error", textContent: f.error }));
    li.append(body);
    if (f.editable) {
      const edit = Object.assign(document.createElement("button"), { textContent: "Edit" });
      edit.addEventListener("click", () => editCustomFile(f.name));
      const del = Object.assign(document.createElement("button"), { textContent: "Delete" });
      del.addEventListener("click", async () => {
        if (del.dataset.confirm !== "1") { del.dataset.confirm = "1"; del.textContent = "Click again to delete"; return; }
        try {
          const data = await api(`/api/plugins/${encodeURIComponent(f.name)}`, { method: "DELETE" });
          afterPluginChange(data);
          setStatus(`Deleted ${f.name}`);
        } catch (err) { showError(err.message); }
      });
      li.append(edit, del);
    }
    ul.append(li);
  }
}

function newCustomFile() {
  const names = new Set(pluginState.files.map((f) => f.name));
  let name = "my_functions.py";
  for (let i = 2; names.has(name); i++) name = `my_functions_${i}.py`;
  openEditor(name, pluginState.template);
}

async function editCustomFile(name) {
  try {
    const data = await api(`/api/plugins/${encodeURIComponent(name)}`);
    openEditor(name, data.source);
  } catch (err) { showError(err.message); }
}

function openEditor(name, source) {
  editingFile = name;
  $("custom-name").value = name;
  $("custom-source").value = source;
  $("custom-error").hidden = true;
  showCustomView(true);
  $("custom-source").focus();
}

async function saveCustomFile() {
  const name = $("custom-name").value.trim();
  const err = $("custom-error");
  try {
    const data = await postJSON("/api/plugins", { name, source: $("custom-source").value });
    afterPluginChange(data);
    editingFile = name;
    if (data.error) {
      err.textContent = data.error;
      err.hidden = false;
      return;
    }
    err.hidden = true;
    const file = pluginState.files.find((f) => f.name === name);
    const n = file ? file.functions.length : 0;
    setStatus(`Saved ${name}: ${n} custom function${n === 1 ? "" : "s"} loaded`);
    renderCustomList();
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
}

// After custom functions change: new menus, toolbar buttons and recomputed images.
function afterPluginChange(data) {
  pluginState = data.plugins;
  setOperations(data);
  applyState(data);
  if (!$("custom-list-view").hidden) renderCustomList();
}

$("custom-new").addEventListener("click", newCustomFile);
$("custom-back").addEventListener("click", renderCustomList);
$("custom-save").addEventListener("click", saveCustomFile);
$("custom-reload").addEventListener("click", async () => {
  try { afterPluginChange(await api("/api/plugins/reload", { method: "POST" })); setStatus("Custom functions reloaded"); }
  catch (err) { showError(err.message); }
});
$("custom-source").addEventListener("keydown", (e) => {
  const ta = e.target;
  if (e.key === "Tab") {           // indent with four spaces instead of leaving the editor
    e.preventDefault();
    const { selectionStart: a, selectionEnd: b } = ta;
    ta.setRangeText("    ", a, b, "end");
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); saveCustomFile(); }
});

// ------------------------------------------------------------------ actions
const actions = {
  "open": () => $("file-input").click(),
  "save": () => openSaveDialog("step"),
  "save-all": () => openSaveDialog("final"),
  "close": () => closeImage(state.activeId),
  "close-all": async () => applyState(await api("/api/images", { method: "DELETE" })),
  "copy-code": copyCode,
  "download-code": downloadCode,
  "undo": () => undoRedo("undo"),
  "redo": () => undoRedo("redo"),
  "move-up": () => moveSelected(-1),
  "move-down": () => moveSelected(1),
  "delete-step": () => { const im = activeImage(); if (im) deleteStep(im, selectedStep(im)); },
  "clear-steps": async () => {
    const im = activeImage();
    if (im) applyState(await api(`/api/images/${im.id}/steps`, { method: "DELETE" }));
  },
  "functions": () => openSearch(),
  "custom": () => openCustomDialog(false),
  "new-custom": () => openCustomDialog(true),
  "toggle-sidebar": () => togglePanel("sidebar"),
  "toggle-code": () => togglePanel("code"),
  "toggle-toolbar": () => togglePanel("toolbar"),
  "fit": () => { state.fit = true; drawCanvas(); },
  "actual": () => setZoom(1),
  "zoom-in": () => setZoom(currentZoom() * 1.25),
  "zoom-out": () => setZoom(currentZoom() / 1.25),
  "docs": () => {
    const st = selectedStep(activeImage());
    const url = state.ops[st ? st.op : "imread"]?.doc_url;
    if (url) window.open(url, "_blank", "noopener");
    else setStatus("No documentation link for this step");
  },
  "shortcuts": () => $("shortcuts").showModal(),
  "about": () => $("about").showModal(),
};

function runAction(name) {
  closeMenus();
  const fn = actions[name];
  if (fn) Promise.resolve(fn()).catch((err) => showError(err.message));
}

// ------------------------------------------------------------------ toolbar
// Operations are offered in two places only: the toolbar tabs and the search box.
function setOperations(data) {
  state.allowCode = data.allow_code !== false;
  showCodeDirty(false);
  state.menus = data.menus;
  state.ops = {};
  for (const op of data.operations) state.ops[op.id] = op;
  buildRibbon();
}

function opsOf(menu) {
  return Object.values(state.ops).filter((o) => o.menu === menu && o.id !== "imread");
}

let ribbonTab = loadSetting("ribbon-tab") || "Image";

function buildRibbon() {
  const tabs = $("ribbon-tab-list");
  tabs.replaceChildren();
  if (!state.menus.includes(ribbonTab)) ribbonTab = state.menus[0];
  for (const name of state.menus) {
    const t = Object.assign(document.createElement("button"),
      { className: "ribbon-tab" + (name === ribbonTab ? " active" : ""), textContent: name });
    t.setAttribute("role", "tab");
    t.style.setProperty("--cat", menuColor(name));
    t.addEventListener("click", () => { ribbonTab = name; saveSetting("ribbon-tab", name); buildRibbon(); });
    tabs.append(t);
  }
  const row = $("ribbon-buttons");
  row.replaceChildren();
  row.style.setProperty("--cat", menuColor(ribbonTab));
  const button = (label, iconName, title, onClick) => {
    const b = Object.assign(document.createElement("button"), { className: "rbtn", title });
    b.append(icon(iconName), Object.assign(document.createElement("span"), { className: "rlabel", textContent: label }));
    b.addEventListener("click", onClick);
    return b;
  };
  opsOf(ribbonTab).forEach((op, i) => {
    if (op.separator && i > 0) row.append(Object.assign(document.createElement("span"), { className: "rsep" }));
    if (op.id === "call") {
      row.append(button("All OpenCV functions", "search", "Search all OpenCV functions (Ctrl+K)", () => openSearch()));
    } else {
      row.append(button(op.title, op.icon, `${op.title} — ${op.function}\n${op.summary}`, () => addStep(op.id)));
    }
  });
  if (ribbonTab === "Functions") {
    row.append(Object.assign(document.createElement("span"), { className: "rsep" }));
    row.append(button("Custom functions", "puzzle", "Your own operations written in Python", () => runAction("custom")));
    row.append(button("New custom function", "plus", "Write a new operation in Python", () => runAction("new-custom")));
  }
}

function closeMenus() {
  document.querySelectorAll(".menu.open").forEach((m) => m.classList.remove("open"));
}

function wireMenu(menu) {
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
}

function wireStaticControls() {
  document.querySelectorAll(".menu:not(.op-menu)").forEach(wireMenu);
  document.addEventListener("click", closeMenus);
  document.querySelectorAll("[data-action]").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (el.closest("form[method=dialog]")) return;
      e.stopPropagation();
      runAction(el.dataset.action);
    });
  });
  decorateIcons();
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
    const grip = document.createElement("span");
    grip.className = "h-grip" + (i === 0 ? " none" : "");
    grip.title = "Drag to move this step";
    grip.append(icon("grip-vertical"));
    if (i > 0) {
      li.draggable = true;
      li.addEventListener("dragstart", (e) => {
        e.dataTransfer.setData("text/x-step", String(i));
        e.dataTransfer.effectAllowed = "move";
        li.classList.add("dragging");
      });
      li.addEventListener("dragend", () => li.classList.remove("dragging"));
    }
    li.addEventListener("dragover", (e) => {
      if (!e.dataTransfer.types.includes("text/x-step")) return;
      e.preventDefault();
      const after = e.offsetY > li.clientHeight / 2 || i === 0;
      li.classList.toggle("drop-after", after);
      li.classList.toggle("drop-before", !after);
    });
    li.addEventListener("dragleave", () => li.classList.remove("drop-after", "drop-before"));
    li.addEventListener("drop", (e) => {
      const from = parseInt(e.dataTransfer.getData("text/x-step"), 10);
      const after = li.classList.contains("drop-after");
      li.classList.remove("drop-after", "drop-before");
      if (Number.isNaN(from)) return;
      e.preventDefault();
      let to = after ? i + 1 : i;
      if (from < to) to -= 1;
      to = Math.max(1, to);
      if (to !== from) moveStep(im, im.steps[from], to);
    });
    const num = document.createElement("span");
    num.className = "h-num";
    num.textContent = i;
    const op = state.ops[st.op];
    const ic = icon(st.error ? "alert-triangle" : (op ? op.icon : "puzzle"));
    ic.style.color = st.error ? "var(--danger)" : menuColor(op ? op.menu : "Custom");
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
    li.append(grip, num, ic, body);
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
  $("params-title").textContent = `Step ${selectedIndex(im)}: ${st.op === "call" ? "OpenCV function" : op ? op.title : st.title}`;
  box.replaceChildren();

  const err = document.createElement("div");
  err.id = "step-error";
  err.className = "step-error";
  box.append(err);
  renderStepError(st);
  if (!op) {
    box.append(Object.assign(document.createElement("p"), { className: "muted",
      textContent: "This custom function is not loaded. Restore its file or delete this step." }));
    return;
  }
  if (st.op === "call") { renderCallParams(box, im, st); return; }
  if (st.op === "code") { renderCodeParams(box, im, st); return; }

  const head = document.createElement("p");
  head.className = "fn-head";
  const fn = document.createElement("code");
  fn.textContent = op.function;
  head.append(fn, ` — ${op.summary} `);
  if (op.doc_url) {
    head.append(Object.assign(document.createElement("a"),
      { href: op.doc_url, target: "_blank", rel: "noopener", textContent: "documentation" }));
  }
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

// --- Python code steps ------------------------------------------------------------
function renderCodeParams(box, im, st) {
  const p = (text) => Object.assign(document.createElement("p"), { className: "fn-head", textContent: text });
  box.append(p("Your own Python code. It runs with cv2, np and the results of earlier steps; " +
                "the result image must be assigned to the output variable."));
  const info = document.createElement("p");
  info.className = "vars-hint";
  info.append("Output variable: ", code(st.var), ". Earlier results: ");
  st.names.forEach((n, i) => { if (i) info.append(", "); info.append(code(n)); });
  box.append(info);
  const btn = Object.assign(document.createElement("button"), { className: "primary" });
  btn.append(icon("edit"), " Edit the code");
  btn.addEventListener("click", () => {
    if (document.body.classList.contains("no-code")) setPanel("code", true);
    codeEditor.focusStep(st.id);
  });
  box.append(btn);
}

// --- search box: studio operations, commands and every OpenCV function ---------------
let functionList = null;
let searchItems = [];
let searchActive = 0;

function searchCommands() {
  return [
    { kind: "command", title: "Python code step", sub: "Write your own Python code as a step",
      icon: "code", menu: "Functions", run: () => addStep("code") },
    { kind: "command", title: "Custom functions…", sub: "Your own operations written in Python",
      icon: "puzzle", menu: "Custom", run: () => runAction("custom") },
    { kind: "command", title: "New custom function…", sub: "Write a new operation in Python",
      icon: "plus", menu: "Custom", run: () => runAction("new-custom") },
  ];
}

async function openSearch(text) {
  const input = $("search-input");
  input.focus();
  if (text !== undefined) input.value = text;
  input.select();
  $("search-panel").hidden = false;
  renderSearch();
  if (!functionList) {
    try {
      functionList = (await (await authFetch("/api/functions")).json()).functions;
      renderSearch();
    } catch { showError("Could not load the list of OpenCV functions."); }
  }
}

function closeSearch() {
  $("search-panel").hidden = true;
}

function renderSearch() {
  const q = $("search-input").value.trim().toLowerCase();
  const terms = q.split(/\s+/).filter(Boolean);
  const imageOnly = $("search-image-only").checked;
  const matches = (text) => terms.every((t) => text.toLowerCase().includes(t));
  const score = (name) => {
    const n = name.toLowerCase();
    if (!q) return 3;
    if (n === q) return 0;
    if (n.startsWith(q)) return 1;
    return n.includes(q) ? 2 : 3;
  };

  const studio = [...Object.values(state.ops).filter((o) => o.id !== "imread" && o.id !== "call" && o.id !== "code")
    .map((o) => ({ kind: "op", title: o.title, sub: `${o.function} — ${o.summary}`, icon: o.icon, menu: o.menu,
                   run: () => addStep(o.id), key: `${o.title} ${o.function} ${o.summary} ${o.menu}` })),
    ...searchCommands().map((c) => ({ ...c, key: `${c.title} ${c.sub}` }))]
    .filter((x) => matches(x.key))
    .sort((a, b) => score(a.title) - score(b.title));
  const fns = (functionList || [])
    .filter((f) => (!imageOnly || f.takes_image) && matches(`${f.name} ${f.brief}`))
    .sort((a, b) => score(a.name.split(".").pop()) - score(b.name.split(".").pop()) || a.name.length - b.name.length)
    .map((f) => ({ kind: "fn", title: f.name, sub: f.brief || f.signature, icon: "function", menu: "Functions",
                   run: () => addStep("call", { function: f.name }) }));

  const shownStudio = q ? studio.slice(0, 12) : studio.slice(0, 8);
  const shownFns = fns.slice(0, q ? 60 : 20);
  searchItems = [...shownStudio, ...shownFns];
  searchActive = 0;
  $("search-count").textContent = functionList
    ? `${studio.length} studio operations · ${fns.length} OpenCV functions`
    : `${studio.length} studio operations · loading OpenCV functions…`;

  const ol = $("search-results");
  ol.replaceChildren();
  const group = (text) => ol.append(Object.assign(document.createElement("li"), { className: "group", textContent: text }));
  const item = (x, i) => {
    const li = document.createElement("li");
    li.className = "item" + (i === 0 ? " active" : "");
    li.setAttribute("role", "option");
    li.style.setProperty("--cat", menuColor(x.menu));
    const body = document.createElement("span");
    body.className = "s-body";
    const title = document.createElement("span");
    title.className = "s-title";
    if (x.kind === "fn") title.append(code(x.title)); else title.textContent = x.title;
    body.append(title, Object.assign(document.createElement("span"), { className: "s-sub", textContent: x.sub }));
    li.append(icon(x.icon), body,
              Object.assign(document.createElement("span"), { className: "s-tag", textContent: x.kind === "fn" ? "cv2" : x.menu }));
    li.addEventListener("mousedown", (e) => { e.preventDefault(); pickSearch(i); });
    li.addEventListener("mousemove", () => setSearchActive(i));
    ol.append(li);
  };
  if (shownStudio.length) group("Studio operations (with sliders)");
  shownStudio.forEach((x, i) => item(x, i));
  if (shownFns.length) group(`OpenCV functions${fns.length > shownFns.length ? ` (first ${shownFns.length} of ${fns.length})` : ""}`);
  shownFns.forEach((x, i) => item(x, shownStudio.length + i));
  if (!searchItems.length) group("Nothing found");
}

function setSearchActive(i) {
  const items = [...$("search-results").querySelectorAll(".item")];
  if (!items.length) return;
  items[searchActive]?.classList.remove("active");
  searchActive = Math.max(0, Math.min(items.length - 1, i));
  items[searchActive].classList.add("active");
  items[searchActive].scrollIntoView({ block: "nearest" });
}

function pickSearch(i) {
  const x = searchItems[i];
  if (!x) return;
  closeSearch();
  $("search-input").value = "";
  $("search-input").blur();
  if (x.kind !== "command" && !activeImage()) { showError("Open an image first (File → Open image…)."); return; }
  x.run();
}

$("search-input").addEventListener("focus", () => openSearch());
$("search-input").addEventListener("input", renderSearch);
$("search-image-only").addEventListener("change", renderSearch);
$("search-input").addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { e.preventDefault(); setSearchActive(searchActive + 1); }
  else if (e.key === "ArrowUp") { e.preventDefault(); setSearchActive(searchActive - 1); }
  else if (e.key === "Enter") { e.preventDefault(); pickSearch(searchActive); }
  else if (e.key === "Escape") { e.preventDefault(); closeSearch(); e.target.blur(); }
});
document.addEventListener("mousedown", (e) => { if (!e.target.closest("#search-box")) closeSearch(); });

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

// The code panel is an editor. Only the bodies of steps 1, 2, ... can be changed;
// an edited step runs when the cursor leaves it, on Ctrl+Enter, or when the editor
// loses focus, and then becomes a "Python code step".
let originalBodies = {};   // step id -> code before editing

function codeRegions() {
  const lines = state.code.split("\n");
  const starts = [];
  let pos = 0;
  for (const ln of lines) { starts.push(pos); pos += ln.length + 1; }
  const regions = [];
  originalBodies = {};
  for (const im of state.images) {
    im.steps.forEach((st, i) => {
      const span = state.spans[st.id];
      if (i === 0 || !span || !state.allowCode) return;
      let first = span[0] + 1;
      while (first <= span[1] && /^# (Warning: this step failed|\(no function chosen yet\))/.test(lines[first])) first++;
      if (first > span[1]) first = span[1];
      const from = starts[first], to = starts[span[1]] + lines[span[1]].length;
      regions.push({ stepId: st.id, from, to });
      originalBodies[st.id] = state.code.slice(from, to);
    });
  }
  return regions;
}

let codeStale = false;
function renderCode(scroll, force = false) {
  const st = selectedStep(activeImage());
  if (codeEditor.isDirty() && !force) { codeStale = true; codeEditor.select(st ? st.id : null, false); return; }
  codeStale = false;
  codeEditor.setContent(state.code, codeRegions(), st ? st.id : null);
  codeEditor.select(st ? st.id : null, scroll);
  showCodeDirty(false);
}

function showCodeDirty(dirty) {
  $("code-dirty").hidden = !dirty;
  $("code-hint").hidden = dirty || !state.allowCode;
}

function findStep(stepId) {
  for (const im of state.images) {
    const st = im.steps.find((s) => s.id === stepId);
    if (st) return { im, st };
  }
  return null;
}

async function commitCode(edits) {
  let data = null;
  for (const e of edits) {
    if (originalBodies[e.stepId] === e.code) continue;       // typed and changed back
    const found = findStep(e.stepId);
    if (!found) continue;
    try {
      data = await postJSON(`/api/images/${found.im.id}/steps/${e.stepId}/code`, { code: e.code, output: found.st.var });
    } catch (err) {
      showError(err.message);
    }
  }
  if (data) {
    applyState(data);
    const errs = edits.map((e) => findStep(e.stepId)).filter((f) => f && f.st.error);
    if (errs.length) showError(`Your code (step ${errs[0].im.steps.indexOf(errs[0].st)}): ${errs[0].st.error}`);
    else setStatus("Code applied");
  }
  renderCode(false, true);
}

const codeEditor = window.StudioEditor.create($("code-host"), {
  onCommit: commitCode,
  onDirty: showCodeDirty,
  onRevert: () => { renderCode(false, true); setStatus("Edit cancelled"); },
  onCursorStep: (stepId) => {
    const found = findStep(stepId);
    if (!found) return;
    state.activeId = found.im.id;
    state.selected[found.im.id] = stepId;
    render();
  },
});
$("code-run").addEventListener("click", () => codeEditor.commit());
$("code-cancel").addEventListener("click", () => { renderCode(false, true); setStatus("Edit cancelled"); });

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
  const mod = e.ctrlKey || e.metaKey;
  const key = e.key.toLowerCase();
  const inEditor = !!e.target.closest(".cm-editor");
  if (mod && key === "k") { e.preventDefault(); openSearch(); return; }
  if (mod && !e.target.closest("dialog")) {
    if (key === "b") { e.preventDefault(); togglePanel("sidebar"); return; }
    if (key === "j") { e.preventDefault(); togglePanel("code"); return; }
    if (e.shiftKey && key === "t") { e.preventDefault(); togglePanel("toolbar"); return; }
  }
  // Inside the code editor, typing shortcuts (Ctrl+Z, Ctrl+Y, ...) belong to the editor.
  if (inEditor || e.target.closest("input, select, textarea, dialog")) return;
  if (mod && key === "o") { e.preventDefault(); actions.open(); return; }
  if (mod && key === "s") { e.preventDefault(); actions.save(); return; }
  if (mod && (key === "y" || (key === "z" && e.shiftKey))) { e.preventDefault(); actions.redo(); return; }
  if (mod && key === "z") { e.preventDefault(); actions.undo(); return; }
  const im = activeImage();
  if (e.altKey && e.key === "ArrowUp") { e.preventDefault(); moveSelected(-1); return; }
  if (e.altKey && e.key === "ArrowDown") { e.preventDefault(); moveSelected(1); return; }
  if (mod || e.altKey) return;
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
  wireStaticControls();
  try {
    const res = await authFetch("/api/operations");
    if (!res.ok) throw new Error((await res.json()).error || res.statusText);
    setOperations(await res.json());
    await refresh();
  } catch (err) {
    showError(`Could not reach the OpenCV Studio server: ${err.message}`);
  }
})();
