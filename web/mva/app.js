// The multivariate page: the building blocks wired together. Open a table, refine it with recipe steps that
// write their own Python, fit PCA or PLS, and work with linked views: a lasso on the score plot selects rows in
// the table, the SPE and T² charts and every header; excluding rows refits and keeps them on every plot, hollow,
// projected through the model that never saw them; and "Why are these rows different?" ranks the variables
// that move the group, with the raw data beside the bars. "Cross-validate" scores every number of components on
// values the model never saw, only when asked, since it fits the model many times over.

import { bindView } from "./link.js";
import { Selection, goneFrom, idsComeFrom, readingOf, sameRowsIn } from "./selection.js";
import { DataTable } from "./table.js";
import {
  barFigure,
  closedSentence,
  columnsSentence,
  columnsTitle,
  componentsFigure,
  componentsSentence,
  contributionItems,
  explanationSentence,
  explanationTable,
  fewerComponents,
  fittedFrom,
  goneSentence,
  largestShift,
  loadingFigure,
  percents,
  projectSentence,
  chartNote,
  sameModel,
  scoreFigure,
  sequenceFigure,
  speLimits,
  t2Limits,
} from "./views.js";

/** The Plotly.js that Python's plotly ships, unless the build names another in the app's wheels/manifest.json. */
const PLOTLY_JS = "4.1.1";

const $ = (id) => document.getElementById(id);
const store = new Selection();
/** The model a file starts with. X is every numeric column that is neither a Y nor left out. */
const firstVariant = () => ({ kind: "PCA", n_components: 3, y_columns: [], left_out: [], name: "Model 1" });
const state = {
  table: null,
  recipe: null,
  opened: 0, // counts the tables shown, so an answer about an earlier one is known for what it is
  variant: firstVariant(),
  others: [], // the project's other models, which the page keeps for "Save project" and does not show
  // The project's models as stored, the modelKey of the one it opened with, and what that was fitted from; null for a
  // plain file.
  project: null,
  fit: null,
  modelKey: null, // the model last asked for; the fit on the page is that one, unless it could not be fitted
  views: [],
  cv: null,
  cvKey: null,
};
let dataTable = null;
let explanation = null;

// ---------------------------------------------------------------------------
// Python: the worker, or the test's native answers
// ---------------------------------------------------------------------------

let worker = null;
let next = 0;
const waiting = new Map();

function status(text, kind = "busy") {
  $("status").textContent = text;
  $("status").dataset.state = kind;
}

function startWorker() {
  const started = new Worker("worker.js", { type: "module" }); // Pyodide refuses a classic worker
  started.onmessage = ({ data }) => {
    if (data.status) return status(data.status, data.state);
    waiting.get(data.id)?.(data.reply);
    waiting.delete(data.id);
  };
  return started;
}

async function call(fn, payload = {}) {
  const text = window.__mvaNative
    ? await window.__mvaNative(fn, JSON.stringify(payload))
    : await new Promise((resolve) => {
        worker ??= startWorker();
        const id = next++;
        waiting.set(id, resolve);
        worker.postMessage({ id, fn, payload: JSON.stringify(payload) });
      });
  const reply = JSON.parse(text);
  if (!reply.ok) throw new Error(reply.error);
  return reply;
}

/** Run an action, saying what it does, then what it answers (or "Ready"), or what went wrong if it fails. */
async function act(what, action) {
  status(`${what}...`);
  try {
    status((await action()) || "Ready", "ok");
  } catch (err) {
    status(String(err.message ?? err), "error");
  }
}

// ---------------------------------------------------------------------------
// Plotly, loaded once
// ---------------------------------------------------------------------------

let plotlyLoading = null;
function plotly() {
  plotlyLoading ??= fetch("../wheels/manifest.json", { cache: "no-store" })
    .then((res) => (res.ok ? res.json() : {}))
    .catch(() => ({}))
    .then(
      ({ plotly_js: version = PLOTLY_JS }) =>
        new Promise((resolve, reject) => {
          const script = document.createElement("script");
          script.src = `https://cdn.jsdelivr.net/npm/plotly.js-dist-min@${version}/plotly.min.js`;
          script.onload = () => resolve(window.Plotly);
          script.onerror = () => reject(new Error(`Plotly.js ${version} could not be loaded`));
          document.head.append(script);
        }),
    );
  return plotlyLoading;
}

// ---------------------------------------------------------------------------
// The table and the recipe
// ---------------------------------------------------------------------------

/**
 * Forget what is held about rows by their ids, and the charts, whose points carry them: the ids now name other
 * rows in `next`. Only showTable calls this and startOver, and every table passes through showTable. The rows that were
 * excluded from the model shown are kept by the ids they have in `next`, for "Save project" to compare with what it
 * writes; the project's other models cannot be changed on the page, so a count is enough for them.
 */
function forgetRows(next) {
  const were = [...(state.variant.forgotten ?? []), ...store.excluded()];
  const found = sameRowsIn(were, state.recipe, next);
  state.variant.forgotten = [...new Set(found.filter((id) => id !== null)), ...found.filter((id) => id === null)];
  store.forget();
  state.others = state.others.map((other) => ({
    ...other,
    excluded: [],
    forgotten: (other.forgotten ?? 0) + other.excluded.length,
  }));
  forgetFit();
  forgetExplanation();
}

/** Begin again, as on a page just opened: nothing the reader chose for the table before, or computed from it, stays. */
function startOver() {
  store.forget();
  state.variant = firstVariant();
  leaveProject();
  showVariant();
  forgetFit();
  forgetExplanation();
  forgetCrossValidation();
}

/** The table on the page is not the project's any more: nothing says it is, and saving writes the shown model only. */
function leaveProject() {
  state.others = [];
  state.project = null;
}

/** Put the model's choices in their controls. */
function showVariant() {
  $("kind").value = state.variant.kind;
  $("components").value = state.variant.n_components;
}

/** Put a sentence in its place on the page, where it stays, as the status line does not; "" for nothing to say. */
function sayBeside(id, text) {
  $(id).textContent = text;
  $(id).hidden = !text;
}

/**
 * Show a table. The reader's exclusions and sets stay only while the row ids come from where they did (a recipe step,
 * or the same file read in the same way), so that they name the same rows. The model stays while the file is read
 * in the same way. A `project` brings its own of each, and a `file` opened by itself ends the project before it.
 * What was there before and is not there after is said beside the table.
 */
function showTable(reply, { project = false, file = false } = {}) {
  const before = state.recipe;
  const held = { excluded: store.excluded(), sets: store.sets() };
  const { others } = state;
  const readAlike = !before || (!project && readingOf(before) === readingOf(reply.recipe));
  const sameIds = !before || idsComeFrom(before) === idsComeFrom(reply.recipe);
  if (!readAlike) startOver();
  else if (!sameIds) forgetRows(reply);
  if (file) leaveProject();
  state.opened += 1;
  state.table = reply;
  state.recipe = reply.recipe;
  if (project) takeProject(reply);
  const lost = readAlike && !sameIds ? others.map(({ name, excluded }) => ({ name, rows: excluded.length })) : [];
  const replaced = project && !sameIds && (store.excluded().size > 0 || store.sets().length > 0);
  const said = [goneSentence(goneFrom(held, store, sameIds), lost, replaced ? "replaced" : project)];
  if (file && others.length) said.push(closedSentence(others));
  sayBeside("rows-note", said.filter(Boolean).join(" "));
  store.clear();
  dataTable?.destroy();
  dataTable = new DataTable($("table"), {
    rowIds: reply.rowIds,
    columns: reply.columns.map((c) => ({ id: c.id, values: c.values })),
    selection: store,
  });
  $("steps").replaceChildren(
    ...reply.steps.map((text) => Object.assign(document.createElement("li"), { textContent: text })),
  );
  drawSets();
  $("code").textContent = reply.code;
  $("undo").disabled = !reply.recipe.steps.length;
  $("save-project").disabled = false;
}

/** Put a project's first model, its exclusions and its sets on the page, over the project's table. */
function takeProject({ variants, selections }) {
  const [first, ...others] = variants;
  if (first) {
    // A stored model that names no X columns takes every numeric column, as the page does.
    const { x_columns: x, y_columns: y } = first;
    state.variant = {
      kind: first.kind,
      n_components: first.n_components,
      y_columns: y,
      left_out: x.length ? numericColumns().filter((c) => !x.includes(c) && !y.includes(c)) : [],
      name: first.name,
    };
    state.others = others;
    showVariant();
    store.exclude(first.excluded);
    state.project = { stored: variants, key: modelKey(), opened: null };
  }
  for (const [name, rows] of Object.entries(selections)) store.saveSet(name, rows);
}

async function addStep(step) {
  const recipe = { ...state.recipe, steps: [...state.recipe.steps, step] };
  showTable(await call("api_apply", { recipe }));
  await refit();
}

// ---------------------------------------------------------------------------
// The model and its linked views
// ---------------------------------------------------------------------------

const numericColumns = () => state.table.columns.filter((c) => c.numeric).map((c) => c.id);

function variant() {
  const numeric = numericColumns();
  const y = state.variant.y_columns.filter((c) => numeric.includes(c));
  return {
    kind: state.variant.kind,
    n_components: state.variant.n_components,
    x_columns: numeric.filter((c) => !y.includes(c) && !state.variant.left_out.includes(c)),
    y_columns: y,
    // Those in the table: a step can have dropped an excluded row, which comes back excluded when it is undone.
    excluded: state.table.rowIds.filter((id) => store.isExcluded(id)),
  };
}

/** Everything the model depends on: the table, and each choice about the model. */
const modelKey = () => JSON.stringify({ recipe: state.recipe, variant: variant() });

/**
 * Fit the model the page now asks for. Every change of the table, the excluded rows or the model ends here, so
 * this is the one place where what was computed from the model before is taken off the page or marked as old.
 */
async function refit() {
  if (!state.table) return;
  const asked = modelKey();
  if (asked !== state.modelKey) forgetExplanation();
  state.modelKey = asked;
  const asks = variant();
  const leftOut = numericColumns().filter((c) => !asks.x_columns.includes(c) && !asks.y_columns.includes(c));
  let reply;
  try {
    reply = await call("api_fit", { recipe: state.recipe, variant: asks });
  } catch (err) {
    if (asked === state.modelKey) {
      describeModel("These charts show the model before the last change, which could not be fitted. It has ");
      await drawComponents();
    }
    throw err;
  }
  if (asked !== state.modelKey) return; // the reader changed the model while this one was fitted
  state.fit = { ...reply, variant: asks, leftOut };
  if (state.project) {
    state.fit.from = fittedFrom(state.fit, state.table);
    if (asked === state.project.key) state.project.opened ??= state.fit.from;
  }
  $("code").textContent = reply.code + (state.cv && !cvStale() ? `\n${state.cv.code}` : "");
  $("cross-validate").disabled = false;
  describeModel();
  showToolbar();
  const Plotly = await plotly();
  if (!state.fit) return; // another file was opened while Plotly loaded
  if (!state.views.length) await bindViews(Plotly);
  else state.views.forEach((view) => view.redraw());
  await drawComponents();
}

/** Whether a fit is of the model the project opened with, however the settings came to it. */
const isOpened = (fit) => state.project.opened !== null && sameModel(fit.from, state.project.opened);

function describeModel(before = "") {
  const fit = state.fit;
  $("model-summary").textContent = fit
    ? `${before}${fit.rowIds.length - fit.excluded.length} rows fitted, ${fit.excluded.length} excluded; R²X ${percents(fit.r2x)}`
    : "";
  for (const chart of ["scores", "spe", "t2"]) {
    sayBeside(`${chart}-note`, fit ? chartNote(fit, chart) : "");
  }
  sayBeside("components-note", fit ? fewerComponents(fit) : "");
  sayBeside(
    "project-note",
    state.project ? projectSentence(state.project.stored, fit !== null && !isOpened(fit)) : "",
  );
  $("model-columns").hidden = !fit;
  if (!fit) return;
  $("model-columns-title").textContent = columnsTitle(fit);
  $("model-columns-list").textContent = columnsSentence(fit);
  $("use-all-columns").hidden = !fit.leftOut.length;
}

function forgetFit() {
  state.fit = null;
  state.modelKey = null;
  state.views.forEach((view) => view.destroy());
  state.views = [];
  $("cross-validate").disabled = true;
  describeModel();
  showToolbar();
}

async function bindViews(Plotly) {
  const fit = () => state.fit;
  // A point is hollow when the fit on screen projected it, not the moment the store excludes it: until the
  // refit arrives the plots still show the old fit, and its points were all fitted.
  const fitted = (s) => ({ ...s, excluded: new Set(fit().excluded) });
  state.views = [
    bindView(
      $("scores"),
      store,
      "rows",
      (s) => scoreFigure(fit(), fitted(s)),
      { Plotly },
    ),
    bindView(
      $("loadings"),
      store,
      "cols",
      (s) => loadingFigure(fit(), s),
      { Plotly },
    ),
    bindView(
      $("spe"),
      store,
      "rows",
      (s) =>
        sequenceFigure([{ name: "SPE", ids: fit().rowIds, y: fit().SPE }], fitted(s), {
          limits: speLimits(fit()),
          yTitle: speLimits(fit()).length ? "SPE" : "SPE (no residual left)",
        }),
      { Plotly },
    ),
    bindView(
      $("t2"),
      store,
      "rows",
      (s) =>
        sequenceFigure([{ name: "T²", ids: fit().rowIds, y: fit().T2 }], fitted(s), {
          limits: t2Limits(fit()),
          yTitle: "T²",
        }),
      { Plotly },
    ),
  ];
  await Promise.all(state.views.map((view) => view.ready));
}

// ---------------------------------------------------------------------------
// How many components? On request only
// ---------------------------------------------------------------------------

/** What a cross-validation depends on: the table and the model, but not the model's number of components. */
const cvKey = () => JSON.stringify({ recipe: state.recipe, variant: { ...variant(), n_components: 1 } });
const cvStale = () => state.cvKey !== cvKey();

function forgetCrossValidation() {
  state.cv = null;
  state.cvKey = null;
  $("cv-panel").hidden = true;
}

async function crossValidate() {
  const key = cvKey();
  const opened = state.opened;
  const reply = await call("api_cross_validate", { recipe: state.recipe, variant: variant() });
  // Of a model since changed it is drawn faded; of a table since replaced it says nothing.
  if (opened !== state.opened) return;
  state.cv = reply;
  state.cvKey = key;
  $("cv-panel").hidden = false;
  if (state.fit && !cvStale()) $("code").textContent = `${state.fit.code}\n${state.cv.code}`;
  await drawComponents();
}

async function drawComponents() {
  if (!state.cv) return;
  const Plotly = await plotly();
  if (!state.cv) return; // another file was opened while Plotly loaded
  const stale = cvStale();
  const current = state.fit ? state.fit.scores.length : state.variant.n_components;
  const figure = componentsFigure(state.cv, { current, stale });
  $("cv-sentence").textContent =
    (stale ? "The model has changed since this cross-validation: cross-validate again. " : "") +
    componentsSentence(state.cv, current);
  $("cv-notes").textContent = state.cv.notes.length ? ` Some fits warned: ${state.cv.notes.join(" ")}` : "";
  const div = $("cv");
  await Plotly.react(div, figure.data, figure.layout, { displaylogo: false, responsive: true });
  if (!div.dataset.bound) {
    div.dataset.bound = "yes";
    div.on("plotly_click", ({ points }) => points[0] && useComponents(points[0].x));
  }
}

function useComponents(n) {
  state.variant.n_components = Math.max(1, Math.min(20, Number(n) || 1));
  $("components").value = state.variant.n_components;
  act("Refitting", refit);
}

// ---------------------------------------------------------------------------
// Why are these rows different?
// ---------------------------------------------------------------------------

function forgetExplanation() {
  explanation?.forEach((view) => view.destroy());
  explanation = null;
  $("explanation").hidden = true;
}

/**
 * Why a group of rows differs from the rest, about one component throughout: the one of those on the score plot
 * where the group sits furthest from the rest. The variables are ranked by their contribution to that component,
 * so the bars, the sentence, the table and the raw data all name the same ones.
 */
async function explainGroup(group) {
  const ask = (components) =>
    call("api_explain", { recipe: state.recipe, variant: variant(), group, components, top: 3 });
  const plotted = await ask(state.fit.scores.length > 1 ? [1, 2] : [1]);
  const component = largestShift(plotted.scoreDifference);
  const own = await ask([Number(component.replace("PC", ""))]);
  return { ...own, scoreDifference: plotted.scoreDifference, component };
}

async function explain() {
  const asked = state.modelKey;
  const group = [...store.selected("rows")];
  const reply = await explainGroup(group);
  const Plotly = await plotly();
  if (asked !== state.modelKey) return; // the model changed meanwhile: this explains one no longer on the page
  forgetExplanation();
  $("explanation").hidden = false;
  $("explanation-sentence").textContent = explanationSentence(reply, group.length);
  const items = contributionItems(reply);
  const views = [
    bindView(
      $("contributions"),
      store,
      "cols",
      (s) =>
        barFigure(items, s, {
          sort: true,
          yTitle: `Contribution to the shift in ${reply.component.replace("PC", "t")}`,
        }),
      { Plotly },
    ),
  ];
  $("summary").replaceChildren(
    ...explanationTable(reply).map((cells, row) => {
      const tr = document.createElement("tr");
      tr.append(
        ...cells.map((text) => Object.assign(document.createElement(row ? "td" : "th"), { textContent: text })),
      );
      return tr;
    }),
  );
  // Every container first, then the charts: a chart drawn while it is the grid's only child takes the whole width.
  const group_ = new Set(reply.evidence.group);
  const boxes = reply.evidence.series.map((series) => {
    const div = document.createElement("div");
    div.setAttribute("role", "img");
    div.setAttribute("aria-label", `${series.name} in run order, the selected rows marked`);
    return div;
  });
  $("evidence").replaceChildren(...boxes);
  reply.evidence.series.forEach((series, k) => {
    views.push(
      bindView(
        boxes[k],
        store,
        "rows",
        (s) =>
          sequenceFigure(
            [{ name: series.name, ids: reply.evidence.rowIds, y: series.values }],
            { ...s, excluded: new Set(state.fit.excluded) },
            { group: group_, yTitle: series.name },
          ),
        { Plotly },
      ),
    );
  });
  explanation = views;
  await Promise.all(views.map((view) => view.ready));
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

const base64Of = (buffer) => {
  const bytes = new Uint8Array(buffer);
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
};

async function openFile(file) {
  const buffer = await file.arrayBuffer();
  const options = {};
  if (!/\.xlsx?$/i.test(file.name)) {
    // A CSV whose first header is empty, as pandas writes an index, has its row ids in the first column.
    const first = new TextDecoder().decode(buffer.slice(0, 4096)).split(/\r?\n/, 1)[0];
    if (/^\s*[,;\t]/.test(first)) options.index_col = 0;
    if (first.split(";").length > first.split(",").length) options.sep = ";";
  }
  showTable(await call("api_open", { name: file.name, content: base64Of(buffer), options }), { file: true });
  await refit();
}

async function saveProject() {
  const { recipe } = state;
  const ids = new Set(state.table.rowIds);
  // The file names rows of its own table, so it holds the rows of a set, and the excluded rows of a model, that are
  // still in it. The page keeps the others, which undoing the step brings back, and says what the file is without.
  const lost = [];
  const without = (count, what, why = "no longer in the table") => {
    if (count) lost.push(`Saved without ${what(count)}, ${why}.`);
  };
  const excludedOf = (name) => (n) => `${n} excluded ${n === 1 ? "row" : "rows"} of the model "${name}"`;
  const sets = store.setsIn(state.table.rowIds);
  for (const { name, gone } of sets) without(gone, (n) => `${n} ${n === 1 ? "row" : "rows"} of the set "${name}"`);
  const shown = { ...variant(), name: state.variant.name };
  const idsMoved = "because the row ids may now name other rows";
  without(store.excluded().size - shown.excluded.length, excludedOf(shown.name));
  // Of the rows whose exclusion was dropped with their ids, those the reader has not excluded again. One the table
  // does not tell (null) can be among those excluded now, so it is counted only when there are none.
  const again = store.excluded();
  const stillFitted = (id) => (id === null ? !again.size : !again.has(id));
  without((state.variant.forgotten ?? []).filter(stillFitted).length, excludedOf(shown.name), idsMoved);
  // The project's other models go back in as they came. One the table can no longer fit (a recipe step dropped its
  // column) would stop the whole project from being written, so it is left out.
  const others = [];
  for (const { forgotten = 0, ...other } of state.others) {
    const kept = { ...other, excluded: other.excluded.filter((id) => ids.has(id)) };
    try {
      await call("api_fit", { recipe, variant: kept });
    } catch (err) {
      lost.push(`Saved without the model "${other.name}", which this table cannot fit: ${err.message}`);
      continue;
    }
    others.push(kept);
    without(other.excluded.length - kept.excluded.length, excludedOf(other.name));
    without(forgotten, excludedOf(other.name), idsMoved);
  }
  const reply = await call("api_save", {
    recipe,
    variants: [shown, ...others],
    selections: Object.fromEntries(sets.map(({ name, rows }) => [name, [...rows]])),
  });
  const bytes = Uint8Array.from(atob(reply.content), (c) => c.charCodeAt(0));
  const link = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([bytes], { type: "application/zip" })),
    download: `${recipe.source.name.replace(/\.[^.]+$/, "")}.mvproj`,
  });
  link.click();
  URL.revokeObjectURL(link.href);
  return lost.join(" ");
}

async function openProject(file) {
  const reply = await call("api_load", { content: base64Of(await file.arrayBuffer()) });
  showTable(reply, { project: true });
  await refit();
  if (!reply.reproduces)
    throw new Error(`Opened, but the fits stored with it differ from the fits made now (written by ${reply.library}).`);
}

// ---------------------------------------------------------------------------
// The toolbar follows the store
// ---------------------------------------------------------------------------

store.subscribe((changes) => {
  showToolbar();
  if (changes.has("sets")) drawSets();
  // An action that also changes the table or the model refits itself, before this is called.
  if (changes.has("excluded") && state.table && modelKey() !== state.modelKey) act("Refitting", refit);
});

function showToolbar() {
  const rows = store.selected("rows");
  const cols = store.selected("cols");
  $("selection-count").textContent =
    rows.size || cols.size ? `${rows.size} rows and ${cols.size} columns selected` : "Nothing selected";
  const anyExcluded = [...rows].some((id) => store.isExcluded(id));
  $("exclude").disabled = !rows.size || [...rows].every((id) => store.isExcluded(id));
  $("include").disabled = !anyExcluded;
  $("save-set").disabled = !rows.size;
  $("explain").disabled = !rows.size || !state.fit;
  $("drop-rows").disabled = !rows.size;
  $("drop-columns").disabled = !cols.size;
  $("use-y").disabled = !cols.size;
}

function drawSets() {
  $("sets").replaceChildren(
    ...store.setsIn(state.table?.rowIds ?? []).map(({ name, rows, gone, colour }) => {
      const button = document.createElement("button");
      button.type = "button";
      const swatch = Object.assign(document.createElement("span"), { className: "swatch" });
      swatch.style.background = colour;
      button.append(swatch, `${name} (${rows.size}${gone ? `, and ${gone} no longer in the table` : ""})`);
      button.addEventListener("click", () => store.select("rows", rows));
      return button;
    }),
  );
}

// ---------------------------------------------------------------------------
// The page's controls
// ---------------------------------------------------------------------------

$("open-example").addEventListener("click", () =>
  act("Opening the LDPE example", async () => {
    showTable(await call("api_open", { example: "ldpe" }), { file: true });
    await refit();
  }),
);
$("open-file").addEventListener(
  "change",
  (e) => e.target.files[0] && act("Opening the file", () => openFile(e.target.files[0])),
);
$("open-project").addEventListener(
  "change",
  (e) => e.target.files[0] && act("Opening the project", () => openProject(e.target.files[0])),
);
$("save-project").addEventListener("click", () => act("Saving the project", saveProject));
$("exclude").addEventListener("click", () => store.exclude(store.selected("rows")));
$("include").addEventListener("click", () => store.include(store.selected("rows")));
$("save-set").addEventListener("click", () => {
  const name = prompt("Name this set of rows", `Set ${store.sets().length + 1}`);
  if (name) store.saveSet(name);
});
$("explain").addEventListener("click", () => act("Explaining the selection", explain));
$("drop-rows").addEventListener("click", () => {
  const reason = prompt("Why are these rows dropped? The reason is kept with the recipe.", "");
  if (reason === null) return;
  act("Dropping rows", () => addStep({ kind: "drop_rows", rows: rowLabels(store.selected("rows")), reason }));
});
$("drop-columns").addEventListener("click", () =>
  act("Dropping columns", () => addStep({ kind: "drop_columns", columns: [...store.selected("cols")] })),
);
$("use-y").addEventListener("click", () => {
  state.variant.y_columns = [...store.selected("cols")];
  store.clear("cols");
  act("Refitting", refit);
});
$("use-all-columns").addEventListener("click", () => {
  state.variant.left_out = [];
  act("Refitting", refit);
});
$("kind").addEventListener("change", (e) => {
  state.variant.kind = e.target.value;
  act("Refitting", refit);
});
$("components").addEventListener("change", (e) => useComponents(e.target.value));
$("cross-validate").addEventListener("click", () => act("Cross-validating every number of components", crossValidate));
$("add-filter").addEventListener("click", () =>
  act("Filtering rows", () => addStep({ kind: "filter_rows", expression: $("filter").value })),
);
$("add-column").addEventListener("click", () =>
  act("Adding the column", () =>
    addStep({ kind: "add_column", name: $("new-name").value, expression: $("new-expression").value }),
  ),
);
$("undo").addEventListener("click", () =>
  act("Undoing the last step", async () => {
    showTable(await call("api_apply", { recipe: { ...state.recipe, steps: state.recipe.steps.slice(0, -1) } }));
    await refit();
  }),
);

/** The table's own row labels for ids the store holds as text, as the recipe must name them. */
const rowLabels = (ids) => {
  const labels = new Map(state.table.rowIds.map((id, i) => [id, state.table.rowLabels[i]]));
  return [...ids].map((id) => labels.get(id));
};

window.__mva = { store, state, call, explainGroup };
status(window.__mvaNative ? "Ready" : "Starting Python...", window.__mvaNative ? "ok" : "busy");
if (!window.__mvaNative)
  call("api_version").then(
    ({ version }) => status(`Ready: process-improve ${version}`, "ok"),
    () => {},
  );
