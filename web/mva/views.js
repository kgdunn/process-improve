// Linked views: the Plotly figures of the multivariate app, built from plain points and the selection's state.
// Every function here returns a figure ({ data, layout }) and touches nothing else, so tests/web/mva runs it
// under Node; web/mva/link.js draws the figures and turns the reader's clicks and lassos into selections.
//
// A point is { id, x, y, label?, color?, size?, symbol?, hover? }. `id` names the row (or the column) in the
// selection store; `colour` is a number (a color scale) or a category (a palette); `size` a number, drawn with
// the marker's area in proportion; `symbol` a category. A state is what Selection.snapshot() returns.

/** Colors for categories: Okabe-Ito, which reads apart with every color vision; black last. */
export const CATEGORY_COLOURS = [
  "#0072B2",
  "#E69F00",
  "#009E73",
  "#CC79A7",
  "#56B4E9",
  "#D55E00",
  "#F0E442",
  "#000000",
];

/** Plotly's marker symbols for categories, each with a hollow form ("-open") for an excluded point. */
export const CATEGORY_SYMBOLS = [
  "circle",
  "square",
  "diamond",
  "triangle-up",
  "triangle-down",
  "pentagon",
  "hexagon",
  "star",
];

/** The colors of a contribution's sign: one hue each way, as in the designed-experiments app. */
export const SIGN_COLOURS = { positive: "#E69F00", negative: "#0072B2" };

/** The page's colors when the caller passes none: the light theme. */
export const LIGHT = { fg: "#1a1a1a", muted: "#666666", line: "#d0d0d0", bg: "#ffffff", accent: "#0072B2" };

/** Marker diameters, in pixels: the usual one, the smallest and largest a size encoding draws. */
export const MARKER = { size: 9, min: 6, max: 26 };

/** At more points than this a scatter is drawn with WebGL, which draws fast but does not animate. */
export const WEBGL_ABOVE = 1500;

/** The opacity of a point that is not selected, while something is. */
export const FADED = 0.25;

/** The eight places Plotly can put a point's label, clockwise from the right. */
const POSITIONS = [
  "middle right",
  "top right",
  "top center",
  "top left",
  "middle left",
  "bottom left",
  "bottom center",
  "bottom right",
];

/** The title of a component's axis, with the percent of variance it explains in square brackets: "t1 [27.7%]". */
export function componentTitle(prefix, component, r2) {
  const percent = Number.isFinite(r2) ? ` [${(100 * r2).toFixed(1)}%]` : "";
  return `${prefix}${component}${percent}`;
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** That the model has fewer components than the box beside it asks for, and why; "" when it has as many. */
export function fewerComponents({ scores, variables, variant }) {
  if (scores.length >= variant.n_components) return "";
  return (
    `The model has ${plural(scores.length, "component")}, not the ${variant.n_components} asked for: ` +
    `a model has no more components than X has columns, and X has ${variables.length}.`
  );
}

/** How many columns the fitted model uses, the heading of their list; `fit` is the page's fit, with its variant. */
export function columnsTitle({ variables, variant, leftOut }) {
  const all = variables.length + variant.y_columns.length + leftOut.length;
  const y = variant.kind === "PLS" ? ` and ${variant.y_columns.length} as Y` : "";
  return `The model uses ${variables.length} of ${plural(all, "column")} of numbers as X${y}`;
}

/** Which columns those are, and which are not in the model. */
export function columnsSentence({ variables, variant, leftOut }) {
  const parts = [`X: ${variables.join(", ")}.`];
  const y = variant.y_columns;
  if (y.length) parts.push(`${variant.kind === "PLS" ? "Y" : "Chosen as Y, which PCA does not use"}: ${y.join(", ")}.`);
  if (leftOut.length) parts.push(`Left out of the model: ${leftOut.join(", ")}.`);
  return parts.join(" ");
}

/**
 * What was on the page before a table was shown and is not there now, and why; "" when nothing is gone. `gone` is
 * goneFrom's count, `others` the project's other models with the count of exclusions each has lost. `project` is set
 * for a project that was opened: "replaced" when it brings exclusions or sets of its own whose ids come from elsewhere,
 * since those can name the same rows, and then nothing may be gone.
 */
export function goneSentence({ excluded, sets }, others, project) {
  const parts = [];
  if (excluded) parts.push(plural(excluded, "excluded row"));
  for (const { name, whole, rows } of sets) parts.push(whole ? `the set "${name}"` : `${plural(rows, "row")} of the set "${name}"`);
  for (const { name, rows } of others) if (rows) parts.push(`${plural(rows, "excluded row")} of the model "${name}"`);
  if (!parts.length) return "";
  if (project === "replaced")
    return `The project's own exclusions and sets replaced those of the table before: ${parts.join(", ")}.`;
  const why = project ? "Opening the project replaced what was there" : "The row ids of this table may name other rows";
  return `Not kept from the table before: ${parts.join(", ")}. ${why}.`;
}

/** That a file opened by itself is not the project: its other models are not saved with the page's work any more. */
export const closedSentence = (others) =>
  `The project was closed: "Save project" does not write its other ${others.length === 1 ? "model" : "models"}, ` +
  `${others.map((v) => `"${v.name}"`).join(", ")}, any more.`;

/**
 * What a variant over a table is fitted from, to tell whether another one is the same model: its kind, the components
 * it can have (X gives no more than its columns), its columns, and their values in the rows it does not exclude.
 * Settings and steps that change none of these change no model.
 */
export function fittedFrom({ kind, n_components: asked, x_columns: x, y_columns, excluded }, table) {
  const left = new Set(excluded);
  const rows = table.rowIds.flatMap((id, i) => (left.has(id) ? [] : [i]));
  const y = kind === "PLS" ? y_columns : [];
  const valuesOf = new Map(table.columns.map((c) => [c.id, c.values]));
  return {
    settings: JSON.stringify([kind, Math.min(asked, x.length), x, y]),
    values: [...x, ...y].map((name) => rows.map((i) => valuesOf.get(name)[i])),
  };
}

/** Whether two answers of fittedFrom are of one model. */
export const sameModel = (a, b) =>
  a.settings === b.settings &&
  a.values.every((column, k) => column.length === b.values[k].length && column.every((v, i) => v === b.values[k][i]));

/**
 * What a project's models have to do with the one on the page, written again at each fit. What was opened is said in
 * the past, which no later change makes false; `changed` says whether the fit shown is of another model than that one.
 * `stored` holds the project's models as its file has them. "" when its only model opened as it was stored.
 */
export function projectSentence(stored, changed) {
  const named = (v) => `"${v.name}" (${v.kind}, ${plural(v.n_components, "component")})`;
  const [first, ...others] = stored;
  const parts = [];
  if (others.length) parts.push(`The project held ${stored.length} models and opened with the first, ${named(first)}.`);
  const both = first.x_columns.filter((c) => first.y_columns.includes(c)).join(", ");
  if (both)
    parts.push(
      `The model ${named(first)} was stored with ${both} both as X and as Y. The page cannot fit that, so it opened ` +
        `without ${both} in X, and with other numbers than the stored ones.`,
    );
  if (parts.length && changed) parts.push("The model on the page has been changed since.");
  if (others.length)
    parts.push(
      `"Save project" also writes the others, ${others.map(named).join(", ")}, and says what it could not keep of them.`,
    );
  return parts.join(" ");
}

/** A number to three significant figures, or "not defined" for one the reply marks as not defined (null). */
export const significant = (value, digits = 3) =>
  Number.isFinite(value) ? String(Number(value.toPrecision(digits))) : "not defined";

/** Fractions as percents: "64.8 + 33.0%". A model of columns that do not change has no variance to explain. */
export const percents = (fractions) =>
  fractions.every(Number.isFinite)
    ? `${fractions.map((r) => (100 * r).toFixed(1)).join(" + ")}%`
    : "not defined: the columns of X do not change";

const LEVELS = [
  ["0.95", "95%"],
  ["0.99", "99%"],
];

/**
 * The T² lines, each for the kind of row it judges: a row the model was fitted to pulls the model towards itself,
 * so its T² has a lower limit than that of a row the model left out. With no row left out there is one kind.
 */
export function t2Limits(fit) {
  const lines = (name, words, look) =>
    LEVELS.map(([level, label]) => ({ value: fit.limits[level][name], label: label + words, ...look })).filter(
      (limit) => limit.value !== null,
    );
  if (!fit.excluded.length) return lines("T2", "", {});
  return [
    ...lines("T2", ", fitted rows", {}),
    ...lines("T2 new rows", ", excluded rows (hollow)", { dash: "dot", side: "left" }),
  ];
}

/** The SPE lines; a model with every component leaves no residual, so its SPE has no limit (null) and no line. */
export const speLimits = (fit) =>
  LEVELS.map(([level, label]) => ({ value: fit.limits[level].SPE, label })).filter((limit) => limit.value !== null);

/** The score plot's T² ellipses, one for each kind of row on it, as t2Limits. */
export function t2Ellipses(fit) {
  if (!fit.ellipse.x) return [];
  if (!fit.excluded.length) return [{ ...fit.ellipse, name: "T² limit, 95%" }];
  return [
    { ...fit.ellipse, name: "T² limit, 95%, fitted rows" },
    { ...fit["ellipse new rows"], name: "T² limit, 95%, excluded rows (hollow)", dash: "dot" },
  ];
}

/**
 * What a chart ("scores", "spe" or "t2") needs said: which line, or ellipse, belongs to which point, and what the
 * score plot shows of one component. It stands under the chart and is read out with it; "" for nothing to say.
 */
export function chartNote(fit, chart) {
  const parts = [];
  if (chart === "scores" && fit.scores.length === 1)
    parts.push("The model has one component, so its scores are drawn against the order of the rows in the table.");
  if (fit.excluded.length) parts.push(rowKindsNote(fit, chart));
  return parts.filter(Boolean).join(" ");
}

function rowKindsNote(fit, chart) {
  const filled = "Filled points are the rows the model was fitted to";
  const hollow = "Hollow points are the rows left out of it";
  if (chart === "spe")
    return speLimits(fit).length ? `${filled}, and both lines are computed from those rows. ${hollow}.` : "";
  if (chart === "scores")
    return fit.ellipse.x
      ? `${filled}: compare them with the dashed ellipse. ${hollow}: compare them with the dotted ellipse.`
      : `${filled}. ${hollow}.`;
  const values = (name) => LEVELS.map(([level, label]) => `${significant(fit.limits[level][name])} (${label})`);
  return (
    `${filled}: compare them with the dashed lines, ${values("T2").join(" and ")}. ` +
    `${hollow}: compare them with the dotted lines, ${values("T2 new rows").join(" and ")}. ` +
    "A row the model was fitted to pulls the model towards itself, so its limit is the lower one."
  );
}

/** How a list of values encodes: "number" when every value present is a finite number, else "category". */
export function encodingKind(values) {
  const present = values.filter((v) => v !== null && v !== undefined && v !== "");
  return present.length && present.every((v) => typeof v === "number" && Number.isFinite(v)) ? "number" : "category";
}

/**
 * The smallest and the largest of a list of numbers. One pass, never Math.min(...values): each value would be an
 * argument of the call, and a browser refuses a call with some 120,000 of them.
 */
export function extent(values) {
  let [low, high] = [Infinity, -Infinity];
  for (const v of values) {
    if (v < low) low = v;
    if (v > high) high = v;
  }
  return [low, high];
}

/** Marker diameters with the area in proportion to each value: MARKER.min at the smallest, MARKER.max at the largest. */
export function markerSizes(values, { min = MARKER.min, max = MARKER.max } = {}) {
  const finite = values.filter((v) => Number.isFinite(v));
  if (!finite.length) return values.map(() => MARKER.size);
  const [lo, high] = extent(finite);
  const span = high - lo;
  return values.map((v) => {
    if (!Number.isFinite(v)) return min;
    const fraction = span > 0 ? (v - lo) / span : 0.5;
    return Math.sqrt(min * min + fraction * (max * max - min * min));
  });
}

/** The categories of a list of values, in the order they first appear, each with its color and symbol. */
export function categories(values) {
  const seen = [];
  for (const v of values) if (v !== null && v !== undefined && !seen.includes(String(v))) seen.push(String(v));
  return seen.map((name, k) => ({
    name,
    colour: CATEGORY_COLOURS[k % CATEGORY_COLOURS.length],
    symbol: CATEGORY_SYMBOLS[k % CATEGORY_SYMBOLS.length],
  }));
}

/**
 * Which points carry a label: the hovered one, the selected ones, and the most extreme of the rest, up to
 * `limit` in all. Extreme is the distance from the center in units of each axis's spread, so a label goes
 * where a reader looks first. `labels` is "auto", "all" or "none".
 */
export function chooseLabels(points, state, { labels = "auto", limit = 12 } = {}) {
  if (labels === "none") return new Set();
  if (labels === "all") return new Set(points.map((p) => p.id));
  const chosen = new Set();
  if (state.hovered !== null && points.some((p) => p.id === state.hovered)) chosen.add(state.hovered);
  for (const p of points) if (chosen.size < limit && state.selected.has(p.id)) chosen.add(p.id);
  const sx = spread(points.map((p) => p.x));
  const sy = spread(points.map((p) => p.y));
  const ranked = points
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && !chosen.has(p.id))
    .map((p) => ({ id: p.id, d: (p.x / sx) ** 2 + (p.y / sy) ** 2 }))
    .sort((a, b) => b.d - a.d);
  for (const { id } of ranked) {
    if (chosen.size >= limit) break;
    chosen.add(id);
  }
  return chosen;
}

/**
 * Where each labeled point's label goes: on the side away from its nearest neighbors, so a label never sits
 * on another point. Returns one Plotly textposition per point (unlabeled points get "middle right").
 */
export function labelPositions(points, labelled, { neighbours = 5 } = {}) {
  const sx = spread(points.map((p) => p.x));
  const sy = spread(points.map((p) => p.y));
  const scaled = points.map((p) => [p.x / sx, p.y / sy]);
  return points.map((p, i) => {
    if (!labelled.has(p.id) || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return POSITIONS[0];
    const near = scaled
      .map((q, j) => ({ j, d: (q[0] - scaled[i][0]) ** 2 + (q[1] - scaled[i][1]) ** 2 }))
      .filter(({ j, d }) => j !== i && Number.isFinite(d))
      .sort((a, b) => a.d - b.d)
      .slice(0, neighbours);
    if (!near.length) return POSITIONS[0];
    // Push away from the neighbors, the nearest weighing most; with none in the way, away from the center.
    let dx = 0;
    let dy = 0;
    for (const { j, d } of near) {
      const w = 1 / (d + 1e-6);
      dx += w * (scaled[i][0] - scaled[j][0]);
      dy += w * (scaled[i][1] - scaled[j][1]);
    }
    if (Math.hypot(dx, dy) < 1e-9) [dx, dy] = scaled[i];
    const octant = Math.round(Math.atan2(dy, dx) / (Math.PI / 4));
    return POSITIONS[(octant + 8) % 8];
  });
}

const spread = (values) => {
  const finite = values.filter(Number.isFinite);
  if (finite.length < 2) return 1;
  const mean = finite.reduce((a, b) => a + b, 0) / finite.length;
  const sd = Math.sqrt(finite.reduce((a, b) => a + (b - mean) ** 2, 0) / (finite.length - 1));
  return sd > 0 ? sd : 1;
};

/**
 * Each point's look: color, diameter, symbol (hollow when excluded), opacity (faded while something else is
 * selected), and outline (dark around a selected point). `encode` names how points carry color, size and
 * symbol: { color: "number" | "category" | null, size: bool, symbol: bool }.
 */
export function pointStyles(points, state, encode, colours = LIGHT) {
  const anySelected = state.selected.size > 0;
  const colourOf = colourScale(
    points.map((p) => p.colour),
    encode.colour,
    colours,
  );
  const symbolCats = encode.symbol ? categories(points.map((p) => p.symbol)) : [];
  const sizes = encode.size ? markerSizes(points.map((p) => p.size)) : points.map(() => MARKER.size);
  const inSet = setMembership(state.sets);
  return points.map((p, i) => {
    const selected = state.selected.has(p.id);
    const hovered = state.hovered === p.id;
    const excluded = state.excluded.has(p.id);
    const base = encode.symbol ? (symbolCats.find((c) => c.name === String(p.symbol))?.symbol ?? "circle") : "circle";
    const setColour = inSet.get(p.id);
    return {
      colour: encode.colour ? colourOf(p.colour) : (setColour ?? colours.accent),
      size: sizes[i] * (hovered ? 1.6 : 1),
      symbol: excluded ? `${base}-open` : base,
      opacity: anySelected && !selected && !hovered ? FADED : 1,
      outline: selected ? colours.fg : excluded ? "rgba(0,0,0,0)" : colours.bg,
      outlineWidth: selected ? 2 : 1,
    };
  });
}

/** Each row in a saved set, with the color of the last set it is in. */
const setMembership = (sets) => {
  const out = new Map();
  for (const { rows, colour } of sets ?? []) for (const id of rows) out.set(id, colour);
  return out;
};

/** A function from a value to its color: Viridis-like for numbers, the category palette for categories. */
function colourScale(values, kind, colours) {
  if (kind === "category") {
    const cats = categories(values);
    return (v) => cats.find((c) => c.name === String(v))?.colour ?? colours.muted;
  }
  if (kind !== "number") return () => colours.accent;
  const finite = values.filter(Number.isFinite);
  const [lo, high] = extent(finite);
  const span = high - lo || 1;
  return (v) => (Number.isFinite(v) ? viridis((v - lo) / span) : colours.muted);
}

/** A color of the Viridis scale, which keeps its order in gray and with every color vision; t in [0, 1]. */
export function viridis(t) {
  const stops = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const k = Math.min(stops.length - 2, Math.floor(x));
  const mix = (a, b) => Math.round(a + (b - a) * (x - k));
  const [r1, g1, b1] = rgb(stops[k]);
  const [r2, g2, b2] = rgb(stops[k + 1]);
  return `rgb(${mix(r1, r2)}, ${mix(g1, g2)}, ${mix(b1, b2)})`;
}

const rgb = (hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));

/** The component on which the group sits furthest from the rest: { PC1: -1.2, PC2: 0.3 } gives "PC1". */
export const largestShift = (scoreDifference) =>
  Object.entries(scoreDifference).reduce((a, b) => (Math.abs(b[1]) > Math.abs(a[1]) ? b : a))[0];

/** The bars of an explanation: each variable's contribution to the shift on the component it is about. */
export const contributionItems = (reply) =>
  reply.variables.map((id, k) => ({ id, value: reply.contributions[reply.component][k] }));

/** One variable's row of an explanation's summary; `values` counts its values in the rows compared against. */
function summaryOf(reply, name) {
  const k = reply.variables.indexOf(name);
  const reference = new Set(reply.reference);
  const { values } = reply.evidence.series.find((s) => s.name === name);
  return {
    group: reply.summary["group mean"][k],
    rest: reply.summary["reference mean"][k],
    difference: reply.summary.difference[k],
    sds: reply.summary["difference in reference SDs"][k],
    values: reply.evidence.rowIds.filter((id, i) => reference.has(id) && Number.isFinite(values[i])).length,
  };
}

/**
 * What an explanation says, in words. A value the reply marks as not defined (null) is said to be so, with the
 * reason: a variable that does not change in the other rows has no standard deviation there to compare with, and
 * it can still be the plainest difference there is (a valve that was open in the group only).
 */
export function explanationSentence(reply, n) {
  const moves = Object.entries(reply.scoreDifference).map(([pc, d]) => {
    const t = pc.replace("PC", "t");
    return Number.isFinite(d)
      ? `${Math.abs(d).toFixed(2)} ${d < 0 ? "lower" : "higher"} on ${t}`
      : `at a distance that is not defined on ${t}`;
  });
  const drawn = reply.component.replace("PC", "t");
  const about =
    moves.length > 1
      ? `The shift is largest on ${drawn}, so the bars, the table and the charts below are about ${drawn}. `
      : "";
  const [name] = reply.top;
  return (
    `The ${plural(n, "selected row")} ${n === 1 ? "sits" : "sit"} ${moves.join(" and ")} than the other ` +
    `${plural(reply.reference.length, "fitted row")}, on average. ${about}` +
    `${name} contributes most: ${averageOf(name, summaryOf(reply, name))}`
  );
}

function averageOf(name, { group, rest, difference, sds, values }) {
  if (!Number.isFinite(group)) return "its average is not defined, because the selected rows have no value of it.";
  if (!Number.isFinite(rest)) return "the rest's average is not defined, because the other rows have no value of it.";
  if (Number.isFinite(sds))
    return `its average is ${Math.abs(sds).toFixed(1)} standard deviations ${sds < 0 ? "below" : "above"} the rest's.`;
  const why = values > 1 ? `${name} does not change in the other rows` : `the other rows have one value of ${name}`;
  return (
    `its average is ${significant(Math.abs(difference))} ${difference < 0 ? "below" : "above"} the rest's, ` +
    `in its own units. That difference in standard deviations is not defined, because ${why}.`
  );
}

/** The table under the bars, a header and a row for each top variable, as text. */
export function explanationTable(reply) {
  const cell = (value) => (Number.isFinite(value) ? value.toPrecision(4) : "not defined");
  return [
    ["Variable", "Group mean", "Rest mean", "Difference", "Difference, in SDs of the rest"],
    ...reply.top.map((name) => {
      const { group, rest, difference, sds, values } = summaryOf(reply, name);
      const why = values > 1 ? ": no change in the rest" : ": too few values in the rest";
      const known = Number.isFinite(sds) || !Number.isFinite(difference);
      return [name, cell(group), cell(rest), cell(difference), cell(sds) + (known ? "" : why)];
    }),
  ];
}

/** Text safe to put in a Plotly label or hover, which Plotly reads as a little HTML. */
export const plain = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

/**
 * A scatter of points, linked by their ids: a score plot (rows) or a loading plot (columns).
 *
 * options: {
 *   xTitle, yTitle,            the axis titles (componentTitle writes a score plot's)
 *   colourTitle, sizeTitle,    what the color and size encode, for the legend and the color bar
 *   labels: "auto" | "all" | "none", maxLabels,
 *   ellipses: [{ x: [], y: [], name, dash }],   the T² ellipses, or any closed curves
 *   origin: true,              dotted lines through zero; "y" for the one at y = 0 only
 *   annotations: [{ id, text }],       an arrow at a point, with its text
 *   height, colors
 * }
 */
export function scatterFigure(points, state, options = {}) {
  const colours = options.colours ?? LIGHT;
  const encode = {
    colour: points.some((p) => p.colour !== undefined && p.colour !== null)
      ? encodingKind(points.map((p) => p.colour))
      : null,
    size: points.some((p) => Number.isFinite(p.size)),
    symbol: points.some((p) => p.symbol !== undefined && p.symbol !== null),
  };
  const styles = pointStyles(points, state, encode, colours);
  const labelled = chooseLabels(points, state, { labels: options.labels, limit: options.maxLabels });
  const positions = labelPositions(points, labelled);
  const type = points.length > WEBGL_ABOVE ? "scattergl" : "scatter";

  // Fitted and excluded points are two traces, so the legend can tell them apart; draw order puts the
  // excluded, hollow ones on top, where they cannot hide behind the cloud.
  const groups = [
    { name: "Fitted", keep: (p) => !state.excluded.has(p.id) },
    { name: "Excluded, projected", keep: (p) => state.excluded.has(p.id) },
  ];
  const data = [];
  for (const group of groups) {
    const index = points.map((p, i) => i).filter((i) => group.keep(points[i]));
    if (!index.length) continue;
    data.push({
      type,
      mode: "markers+text",
      name: group.name,
      x: index.map((i) => points[i].x),
      y: index.map((i) => points[i].y),
      customdata: index.map((i) => points[i].id),
      text: index.map((i) => (labelled.has(points[i].id) ? plain(points[i].label ?? points[i].id) : "")),
      textposition: index.map((i) => positions[i]),
      textfont: { size: 11, color: colours.fg },
      hovertext: index.map((i) => plain(points[i].hover ?? points[i].label ?? points[i].id)),
      hoverinfo: "text",
      marker: {
        color: index.map((i) => styles[i].colour),
        size: index.map((i) => styles[i].size),
        symbol: index.map((i) => styles[i].symbol),
        opacity: index.map((i) => styles[i].opacity),
        line: { color: index.map((i) => styles[i].outline), width: index.map((i) => styles[i].outlineWidth) },
      },
      selectedpoints: null, // the store draws the selection; Plotly's own dimming would fight it
      showlegend: groups.every((g) => points.some(g.keep)),
    });
  }
  if (encode.colour === "category")
    data.push(
      ...categoryKeys(
        points.map((p) => p.colour),
        options.colourTitle,
        type,
      ),
    );
  for (const { name, x, y, dash = "dash" } of options.ellipses ?? []) {
    data.push({
      type: "scatter",
      mode: "lines",
      name,
      x,
      y,
      line: { color: colours.muted, dash, width: 1 },
      hoverinfo: "skip",
    });
  }
  const [vertical, horizontal] = originLines(colours);
  const shapes = options.origin === false ? [] : options.origin === "y" ? [horizontal] : [vertical, horizontal];
  return {
    data,
    layout: {
      height: options.height ?? 420,
      margin: { l: 60, r: 20, t: 20, b: 50 },
      paper_bgcolor: colours.bg,
      plot_bgcolor: colours.bg,
      font: { color: colours.fg },
      xaxis: { title: { text: options.xTitle ?? "" }, zeroline: false, gridcolor: colours.line },
      yaxis: { title: { text: options.yTitle ?? "" }, zeroline: false, gridcolor: colours.line },
      dragmode: "lasso",
      hovermode: "closest",
      shapes,
      annotations: pointAnnotations(points, options.annotations ?? [], colours),
      legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
      selections: [],
    },
  };
}

/**
 * The score plot: t1 against t2, each kind of row with its T² ellipse. A model of one component has no t2 to
 * draw, so its t1 stands against the order of the rows in the table.
 */
export function scoreFigure(fit, state) {
  const [t1, t2] = fit.scores;
  const title = (a) => componentTitle("t", a, fit.r2x[a - 1]);
  if (!t2)
    return scatterFigure(
      fit.rowIds.map((id, i) => ({ id, x: i + 1, y: t1[i], label: id })),
      state,
      { xTitle: "Order of the rows in the table", yTitle: title(1), origin: "y" },
    );
  return scatterFigure(
    fit.rowIds.map((id, i) => ({ id, x: t1[i], y: t2[i], label: id })),
    state,
    { xTitle: title(1), yTitle: title(2), ellipses: t2Ellipses(fit) },
  );
}

/** The loading plot: p1 against p2, or a bar of p1 for each variable of a model of one component. */
export function loadingFigure(fit, state) {
  const [p1, p2] = fit.loadings;
  const title = (a) => componentTitle("p", a, fit.r2x[a - 1]);
  if (!p2)
    return barFigure(
      fit.variables.map((id, k) => ({ id, value: p1[k] })),
      state,
      { yTitle: title(1), height: 420 },
    );
  return scatterFigure(
    fit.variables.map((id, k) => ({ id, x: p1[k], y: p2[k] })),
    state,
    { xTitle: title(1), yTitle: title(2), labels: "all" },
  );
}

/** Legend entries for the color categories: one empty trace each, so the legend shows what each color is. */
function categoryKeys(values, title, type) {
  return categories(values).map((c, k) => ({
    type,
    mode: "markers",
    x: [null],
    y: [null],
    name: plain(c.name),
    legendgroup: "colour",
    legendgrouptitle: k === 0 && title ? { text: plain(title) } : undefined,
    marker: { color: c.colour, size: MARKER.size },
    hoverinfo: "skip",
  }));
}

/** Dashed lines through the origin, in paper coordinates along their axis. */
const originLines = (colours) => [
  {
    type: "line",
    xref: "x",
    yref: "paper",
    x0: 0,
    x1: 0,
    y0: 0,
    y1: 1,
    line: { color: colours.muted, dash: "dot", width: 1 },
  },
  {
    type: "line",
    xref: "paper",
    yref: "y",
    x0: 0,
    x1: 1,
    y0: 0,
    y1: 0,
    line: { color: colours.muted, dash: "dot", width: 1 },
  },
];

/** An arrow at each named point, with its text, small, as the text that discusses it points there. */
function pointAnnotations(points, wanted, colours) {
  return wanted
    .map(({ id, text }) => {
      const p = points.find((q) => q.id === id);
      if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
      return {
        x: p.x,
        y: p.y,
        text: plain(text),
        showarrow: true,
        arrowhead: 2,
        arrowsize: 1,
        arrowwidth: 1,
        arrowcolor: colours.fg,
        ax: 40,
        ay: -40,
        font: { size: 11, color: colours.fg },
        bgcolor: colours.bg,
      };
    })
    .filter(Boolean);
}

/**
 * A bar per item, linked by id: contributions, loadings of one component, VIP. Bars take the color of their
 * sign; a selected item is outlined, the rest faded while one is selected.
 *
 * items: [{ id, value, label? }]; options: { yTitle, limits: [{ value, label }], sort: bool, height, colors }
 */
export function barFigure(items, state, options = {}) {
  const colours = options.colours ?? LIGHT;
  const shown = options.sort ? [...items].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)) : items;
  const anySelected = state.selected.size > 0;
  return {
    data: [
      {
        type: "bar",
        x: shown.map((it) => plain(it.label ?? it.id)),
        y: shown.map((it) => it.value),
        customdata: shown.map((it) => it.id),
        marker: {
          color: shown.map((it) => (it.value >= 0 ? SIGN_COLOURS.positive : SIGN_COLOURS.negative)),
          opacity: shown.map((it) => (anySelected && !state.selected.has(it.id) ? FADED : 1)),
          line: {
            color: shown.map((it) => (state.selected.has(it.id) ? colours.fg : colours.bg)),
            width: shown.map((it) => (state.selected.has(it.id) || state.hovered === it.id ? 2 : 0)),
          },
        },
        hovertemplate: "%{x}: %{y:.3g}<extra></extra>",
        selectedpoints: null,
      },
    ],
    layout: {
      height: options.height ?? 320,
      margin: { l: 60, r: 20, t: 20, b: 90 },
      paper_bgcolor: colours.bg,
      plot_bgcolor: colours.bg,
      font: { color: colours.fg },
      xaxis: { tickangle: -45, automargin: true },
      yaxis: { title: { text: options.yTitle ?? "" }, gridcolor: colours.line, zerolinecolor: colours.muted },
      shapes: (options.limits ?? []).map((limit) => limitLine(limit, colours)),
      annotations: (options.limits ?? []).map((limit) => limitLabel(limit, colours)),
      dragmode: "select",
      selections: [],
      bargap: 0.25,
    },
  };
}

/**
 * A line per series in run order, with the rows of a group marked: the raw data behind a contribution bar, or a
 * T² or SPE chart against its limits. Rows are linked by id; an excluded row is hollow, in the group or not.
 *
 * series: [{ name, ids: [], y: [] }]; options: { group: Set of ids, yTitle, colors,
 *   limits: [{ value, label, dash: "dash" | "dot", side: "right" | "left" }] }, side being its label's
 */
export function sequenceFigure(series, state, options = {}) {
  const colours = options.colours ?? LIGHT;
  const group = options.group ?? new Set();
  const data = series.flatMap((s, k) => {
    const colour = CATEGORY_COLOURS[k % CATEGORY_COLOURS.length];
    const order = s.ids.map((_, i) => i + 1);
    const marked = s.ids.map((id, i) => i).filter((i) => group.has(s.ids[i]) || state.selected.has(s.ids[i]));
    return [
      {
        type: "scatter",
        mode: "lines+markers",
        name: plain(s.name),
        x: order,
        y: s.y,
        customdata: s.ids,
        text: s.ids.map(plain),
        hovertemplate: "%{text}: %{y:.4g}<extra></extra>",
        line: { color: colour, width: 1.5 },
        marker: {
          color: colour,
          size: 5,
          symbol: s.ids.map((id) => (state.excluded.has(id) ? "circle-open" : "circle")),
        },
        selectedpoints: null,
      },
      {
        type: "scatter",
        mode: "markers",
        name: `${plain(s.name)}: the group`,
        x: marked.map((i) => order[i]),
        y: marked.map((i) => s.y[i]),
        customdata: marked.map((i) => s.ids[i]),
        hoverinfo: "skip",
        // Solid and outlined, as a selected point is on a scatter: hollow means excluded, and only that.
        marker: {
          color: colour,
          size: 9,
          symbol: marked.map((i) => (state.excluded.has(s.ids[i]) ? "circle-open" : "circle")),
          line: { color: colours.fg, width: 1.5 },
        },
        showlegend: false,
      },
    ];
  });
  return {
    data,
    layout: {
      height: options.height ?? 260,
      margin: { l: 60, r: 20, t: 10, b: 40 },
      paper_bgcolor: colours.bg,
      plot_bgcolor: colours.bg,
      font: { color: colours.fg },
      xaxis: {
        title: { text: options.xTitle ?? "Run order" },
        gridcolor: colours.line,
        dtick: series[0]?.ids.length > 40 ? undefined : 5,
      },
      yaxis: { title: { text: options.yTitle ?? "" }, gridcolor: colours.line },
      shapes: (options.limits ?? []).map((limit) => limitLine(limit, colours)),
      annotations: (options.limits ?? []).map((limit) => limitLabel(limit, colours)),
      legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
      dragmode: "select",
      selections: [],
    },
  };
}

/** The color of R², the fit to the rows the model saw, beside Q²'s accent: R² is the reference, Q² the answer. */
export const R2_COLOUR = "#b8b8b8";

/**
 * R² and Q² per number of components, side by side, Q² with one standard error: where Q² stops rising
 * while R² keeps going, the extra components fit noise. A bar's x is its number of components, so a click
 * names the count to use.
 * cv: the glue's cross-validation reply; options: { current: the count in use, stale: the model changed since }
 */
export function componentsFigure(cv, options = {}) {
  const colours = options.colours ?? LIGHT;
  const outline = (colour) => ({
    color: cv.components.map((a) => (a === options.current ? colours.fg : colour)),
    width: cv.components.map((a) => (a === options.current ? 2 : 0)),
  });
  const bars = (name, values, colour, extra = {}) => ({
    type: "bar",
    name,
    x: cv.components,
    y: values,
    marker: { color: colour, line: outline(colour), opacity: options.stale ? FADED : 1 },
    hovertemplate: `${name}, %{x} components: %{y:.3f}<extra></extra>`,
    ...extra,
  });
  const best = cv.components.indexOf(cv.recommended);
  const q2 = `Q²${cv.block}`;
  return {
    data: [
      bars(`R²${cv.block}, fitted rows`, cv.r2, R2_COLOUR),
      bars(`${q2}, held out`, cv.q2, colours.accent, {
        error_y: { type: "data", array: cv.q2se, visible: true, color: colours.muted, thickness: 1, width: 3 },
        customdata: cv.q2se,
        hovertemplate: `${q2}, %{x} components: %{y:.3f} ± %{customdata:.3f}<extra></extra>`,
      }),
    ],
    layout: {
      height: options.height ?? 280,
      margin: { l: 60, r: 20, t: 10, b: 40 },
      paper_bgcolor: colours.bg,
      plot_bgcolor: colours.bg,
      font: { color: colours.fg },
      barmode: "group",
      bargap: 0.2,
      xaxis: { title: { text: "Number of components" }, dtick: 1, gridcolor: colours.line },
      yaxis: { title: { text: "Cumulative R² and Q²" }, gridcolor: colours.line, zerolinecolor: colours.muted },
      legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
      annotations:
        best < 0 || cv.note
          ? []
          : [
              {
                x: cv.recommended,
                y: Math.max(cv.r2[best] ?? 0, (cv.q2[best] ?? 0) + (cv.q2se[best] ?? 0)),
                text: "recommended",
                showarrow: true,
                arrowhead: 2,
                ax: 0,
                ay: -24,
                font: { size: 10, color: colours.fg },
              },
            ],
      dragmode: false,
    },
  };
}

/** What the chart says, in a sentence or two, for the reader and for a screen reader; `current` is the count in use. */
export function componentsSentence(cv, current) {
  const where =
    cv.heldOut === "cells"
      ? "single cells held out of the fitted rows, each predicted from the rest of its row"
      : "whole rows held out of the fit, their Y predicted from their X";
  const k = cv.components.indexOf(current);
  const fixed = (value) => (Number.isFinite(value) ? value.toFixed(2) : "not available");
  const using =
    k < 0
      ? ""
      : ` With ${current}: Q²${cv.block} ${fixed(cv.q2[k])} ± ${fixed(cv.q2se[k])}, R²${cv.block} ${fixed(cv.r2[k])}.`;
  // With no component supported there is no recommendation to give: the note says why, and what the count is.
  const answer =
    cv.note || `Recommended: ${cv.recommended} component${cv.recommended === 1 ? "" : "s"}, by ${cv.rule}.`;
  return (
    `${answer}${using} ` +
    `Q²${cv.block} is R²${cv.block} measured on ${where} by a model that never saw them (${cv.folds} fits per count).`
  );
}

const limitLine = ({ value, dash = "dash" }, colours) => ({
  type: "line",
  xref: "paper",
  yref: "y",
  x0: 0,
  x1: 1,
  y0: value,
  y1: value,
  line: { color: colours.muted, dash, width: 1 },
});

const limitLabel = (limit, colours) => ({
  xref: "paper",
  yref: "y",
  x: limit.side === "left" ? 0 : 1,
  y: limit.value,
  xanchor: limit.side ?? "right",
  yanchor: "bottom",
  text: plain(limit.label ?? ""),
  showarrow: false,
  font: { size: 10, color: colours.muted },
});
