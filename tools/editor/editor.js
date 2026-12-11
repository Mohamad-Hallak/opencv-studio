// The Python code panel of OpenCV Studio: a CodeMirror 6 editor in which only the
// bodies of the steps can be edited. Build with:  npm install && npm run build
//
// window.StudioEditor.create(parent, { onCommit, onCursorStep, onDirty }) returns
//   setContent(text, regions, selectedStepId)  regions: [{stepId, from, to}] (offsets)
//   select(stepId, scroll)                      highlight the selected step
//   isDirty()                                   edits that have not run yet
//   commit()                                    run the edited steps now
//   revert()                                    throw the edits away
//   focusStep(stepId)                           put the cursor at the end of a step

import { EditorState, StateField, StateEffect, RangeSetBuilder, Annotation, Transaction } from "@codemirror/state";
import { EditorView, keymap, lineNumbers, highlightActiveLine, Decoration, drawSelection } from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { python } from "@codemirror/lang-python";
import { syntaxHighlighting, HighlightStyle, indentUnit, bracketMatching } from "@codemirror/language";
import { tags as t } from "@lezer/highlight";
import { searchKeymap, highlightSelectionMatches } from "@codemirror/search";

const external = Annotation.define();          // content set by the studio, not typed
// Annotations for changes made by the studio: not typing, and not undoable in the editor.
const studioChange = () => [external.of(true), Transaction.addToHistory.of(false)];
const setRegions = StateEffect.define();
const setSelected = StateEffect.define();

// Editable step bodies; they move and grow as the user types.
const regionsField = StateField.define({
  create: () => ({ list: [], dirty: new Set(), selected: null }),
  update(value, tr) {
    let { list, dirty, selected } = value;
    let replaced = false;
    for (const e of tr.effects) {
      // New regions are already in the coordinates of the new document.
      if (e.is(setRegions)) { list = e.value.list; dirty = new Set(); selected = e.value.selected; replaced = true; }
      if (e.is(setSelected)) selected = e.value;
    }
    if (tr.docChanged && !replaced && !tr.annotation(external)) {
      dirty = new Set(dirty);
      list = list.map((r) => {
        let touched = false;
        tr.changes.iterChangedRanges((fromA, toA) => { if (fromA >= r.from && toA <= r.to) touched = true; });
        if (touched) dirty.add(r.stepId);
        return { ...r, from: tr.changes.mapPos(r.from, -1), to: tr.changes.mapPos(r.to, 1) };
      });
    }
    return { list, dirty, selected };
  },
});

// Changes are only allowed inside one editable region.
const onlyInRegions = EditorState.changeFilter.of((tr) => {
  if (tr.annotation(external)) return true;
  const { list } = tr.startState.field(regionsField);
  let ok = true;
  tr.changes.iterChangedRanges((fromA, toA) => {
    if (!list.some((r) => fromA >= r.from && toA <= r.to)) ok = false;
  });
  return ok;
});

// Line decorations: read-only lines, the selected step, edited steps.
const lineClasses = EditorView.decorations.compute([regionsField, "doc"], (state) => {
  const { list, dirty, selected } = state.field(regionsField);
  const builder = new RangeSetBuilder();
  const doc = state.doc;
  const cls = [];
  for (let i = 1; i <= doc.lines; i++) cls[i] = "cm-ro";
  for (const r of list) {
    const a = doc.lineAt(r.from).number, b = doc.lineAt(r.to).number;
    for (let i = a; i <= b; i++) {
      cls[i] = "cm-edit" + (r.stepId === selected ? " cm-sel" : "") + (dirty.has(r.stepId) ? " cm-dirty" : "");
    }
    if (r.stepId === selected && a > 1) cls[a - 1] = (cls[a - 1] || "") + " cm-sel cm-sel-head";
  }
  for (let i = 1; i <= doc.lines; i++) {
    const line = doc.line(i);
    builder.add(line.from, line.from, Decoration.line({ class: cls[i] }));
  }
  return builder.finish();
});

const highlight = HighlightStyle.define([
  { tag: t.keyword, color: "#c792ea" },
  { tag: [t.string, t.special(t.string)], color: "#c3e88d" },
  { tag: t.comment, color: "#6e7380", fontStyle: "italic" },
  { tag: [t.number, t.bool, t.null], color: "#f78c6c" },
  { tag: [t.function(t.variableName), t.function(t.propertyName)], color: "#82aaff" },
  { tag: t.propertyName, color: "#d7dbe3" },
  { tag: t.operator, color: "#89ddff" },
]);

const theme = EditorView.theme({
  "&": { height: "100%", fontSize: "12.5px", backgroundColor: "var(--code-bg)", color: "var(--text)" },
  ".cm-scroller": { fontFamily: 'ui-monospace, "Cascadia Code", Consolas, monospace', lineHeight: "1.55" },
  ".cm-content": { caretColor: "#fff" },
  ".cm-gutters": { backgroundColor: "var(--code-bg)", color: "#5b5e66", border: "none" },
  ".cm-activeLine": { backgroundColor: "rgba(255,255,255,0.03)" },
  "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, ::selection": { backgroundColor: "#2b4a7a !important" },
  ".cm-ro": { opacity: "0.62" },
  ".cm-sel": { backgroundColor: "rgba(76, 141, 255, 0.10)", boxShadow: "inset 3px 0 0 #4c8dff" },
  ".cm-sel-head": { opacity: "1" },
  ".cm-dirty": { boxShadow: "inset 3px 0 0 #f2b84b", backgroundColor: "rgba(242, 184, 75, 0.08)" },
  ".cm-cursor": { borderLeftColor: "#fff" },
}, { dark: true });

export function create(parent, callbacks = {}) {
  let lastStep = null;
  let view;

  const commit = () => {
    const { list, dirty } = view.state.field(regionsField);
    if (!dirty.size) return false;
    const edits = list.filter((r) => dirty.has(r.stepId))
      .map((r) => ({ stepId: r.stepId, code: view.state.sliceDoc(r.from, r.to) }));
    callbacks.onCommit?.(edits);
    return true;
  };

  const stepAt = (state, pos) => state.field(regionsField).list.find((r) => pos >= r.from && pos <= r.to);

  const listener = EditorView.updateListener.of((u) => {
    const rf = u.state.field(regionsField);
    if (u.docChanged && !u.transactions.some((tr) => tr.annotation(external))) {
      callbacks.onDirty?.(rf.dirty.size > 0);
    }
    if (u.selectionSet && u.view.hasFocus) {
      const r = stepAt(u.state, u.state.selection.main.head);
      const id = r ? r.stepId : null;
      if (id !== lastStep) {
        const previous = lastStep;
        lastStep = id;
        if (previous && rf.dirty.has(previous)) commit();      // left an edited step
        if (id) callbacks.onCursorStep?.(id);
      }
    }
  });

  view = new EditorView({
    parent,
    state: EditorState.create({
      doc: "",
      extensions: [
        lineNumbers(), history(), drawSelection(), highlightActiveLine(), bracketMatching(),
        highlightSelectionMatches(), python(), syntaxHighlighting(highlight), indentUnit.of("    "),
        regionsField, onlyInRegions, lineClasses, theme, listener,
        EditorView.domEventHandlers({ blur: () => { setTimeout(() => { if (!view.hasFocus) commit(); }, 0); } }),
        keymap.of([
          { key: "Mod-Enter", run: () => { commit(); return true; } },
          { key: "Mod-s", run: () => { commit(); return true; }, preventDefault: true },
          { key: "Escape", run: () => { if (view.state.field(regionsField).dirty.size) { callbacks.onRevert?.(); return true; } return false; } },
          indentWithTab, ...defaultKeymap, ...historyKeymap, ...searchKeymap,
        ]),
      ],
    }),
  });

  return {
    view,
    isDirty: () => view.state.field(regionsField).dirty.size > 0,
    commit,
    setContent(text, regions, selected) {
      // Keep the cursor in the same step (and the same place in it) where possible.
      const head = view.state.selection.main.head;
      const old = stepAt(view.state, head);
      const offset = old ? head - old.from : null;
      const scroll = view.scrollDOM.scrollTop;
      const tr = { annotations: studioChange(), filter: false, effects: setRegions.of({ list: regions, selected }) };
      if (text !== view.state.doc.toString()) tr.changes = { from: 0, to: view.state.doc.length, insert: text };
      view.dispatch(tr);
      if (old && view.hasFocus) {
        const r = regions.find((x) => x.stepId === old.stepId);
        if (r) view.dispatch({ selection: { anchor: Math.min(r.from + offset, r.to) }, annotations: studioChange() });
      }
      view.scrollDOM.scrollTop = scroll;
    },
    select(stepId, scroll) {
      view.dispatch({ effects: setSelected.of(stepId) });
      if (!scroll) return;
      const r = view.state.field(regionsField).list.find((x) => x.stepId === stepId);
      if (r) view.dispatch({ effects: EditorView.scrollIntoView(r.from, { y: "nearest", yMargin: 40 }) });
    },
    focusStep(stepId) {
      const r = view.state.field(regionsField).list.find((x) => x.stepId === stepId);
      if (!r) return;
      lastStep = stepId;
      view.focus();
      view.dispatch({ selection: { anchor: r.to }, effects: EditorView.scrollIntoView(r.to, { y: "center" }) });
    },
  };
}

window.StudioEditor = { create };
