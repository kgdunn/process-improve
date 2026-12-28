// Charts: Plotly.js, loaded once from jsDelivr at the version the Python plotly package
// names, drawing the library's figures and the page's coefficient chart in the page's
// colors. Every chart sits beside a table that holds its numbers, so a CDN that cannot
// be reached costs the picture, not the result. Nothing runs against the document until a
// chart is built or drawn, so tests/web/js imports this module under Node.

// "marked" is this module's own word for a run
import { VERDICT_WORDS, confidencePercent, decimalMark, marked as inMark, termSpan, withUnits } from "./numbers.js";

const CDN = (version) => `https://cdn.jsdelivr.net/npm/plotly.js-dist-min@${version}/plotly.min.js`;
/**
 * Plotly's settings for a chart. A card has no toolbar, which sat over its legend and its color bar's title: a
 * figure's own window (figure.js) has one, with room for it. Two of Plotly's buttons are never shown. The one to
 * save an image saves the shape on the screen: the window saves the figure in a shape the reader chooses. The
 * one to share a chart sends it to Plotly's servers, and a study's data stays in the reader's browser.
 */
const plotConfig = (toolbar) => ({
  displaylogo: false,
  displayModeBar: toolbar,
  showSendToCloud: false,
  modeBarButtonsToRemove: ["select2d", "lasso2d", "toImage", "sendChartToCloud"],
});

let loading = null;

/**
 * The digest the build pinned Plotly.js to: its manifest's plotly_js_integrity, the SHA-384 of the copy the Python
 * plotly package ships, which is jsDelivr's byte for byte. The manifest is beside this module, so every page of the
 * app reads the same one. "" where there is none (web/ served as it is) or it names another version.
 */
async function pinnedDigest(version) {
  try {
    const res = await fetch(new URL("wheels/manifest.json", import.meta.url));
    const manifest = res.ok ? await res.json() : {};
    return manifest.plotly_js === version ? (manifest.plotly_js_integrity ?? "") : "";
  } catch {
    return "";
  }
}

/**
 * Load Plotly.js once; later calls get the copy already loading, whatever version they name. Pinned by its digest,
 * a copy the CDN changed is refused: the script runs in the page, which holds a locker's key (locker.js), and shares its
 * storage with every page of the app.
 */
export function loadPlotly(version) {
  loading ??= pinnedDigest(version).then(
    (integrity) =>
      new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.crossOrigin = "anonymous"; // a response the service worker can read, and so keep (sw.js); and checked
        if (integrity) script.integrity = integrity;
        script.src = CDN(version);
        script.onload = () => resolve(window.Plotly);
        script.onerror = () => {
          loading = null;
          reject(new Error(`Plotly.js ${version} could not be loaded from ${CDN(version)}`));
        };
        document.head.append(script);
      }),
  );
  return loading;
}

/**
 * The colors a figure is being made in, while it is: a figure whose colors are the page's own reads them with
 * palette() as it is made, and an image of it for a report or a file is made in the light theme's (chartImage).
 */
let making = null;
function madeIn(colours, make) {
  making = colours;
  try {
    return make();
  } finally {
    making = null;
  }
}

/** The page's colors, read from its CSS, so the charts follow the light and dark themes. */
export function palette() {
  if (making) return making;
  const css = getComputedStyle(document.documentElement);
  const read = (name) => css.getPropertyValue(name).trim();
  return {
    fg: read("--fg"),
    muted: read("--muted"),
    line: read("--line"),
    panel: read("--panel"),
    accent: read("--accent"),
    warn: read("--warn"),
    ok: read("--ok"),
    error: read("--error"),
  };
}

/**
 * The true values' marker: a diamond with a white face and a dark edge, as the book draws a mark
 * that sits on bars. It reads on the orange and the blue bars, and on a light or a dark page,
 * where any one color would be too like one of them.
 */
export const TRUE_MARKER = { symbol: "diamond", size: 12, color: "#ffffff", line: { width: 1.5, color: "#1a1a1a" } };

/**
 * A legend entry with nothing drawn on the plot: a line in the legend that says what a line on the
 * plot is, such as an interval, so the chart needs no caption to explain it.
 */
export const legendKey = (name, color, dash = "solid") => ({
  type: "scatter",
  mode: "lines",
  name,
  x: [null],
  y: [null],
  line: { color, width: 2, dash },
  hoverinfo: "skip",
});

/** The size of an axis title's letters, which Plotly draws a fifth larger than the figure's other text. */
const TITLE_SIZE = 14;

/**
 * ``text`` on as many lines as it takes to fit in ``room`` pixels, broken at its spaces. Plotly draws an axis
 * title on one line and cuts what does not fit, and a title holds the reader's own names and units, of any
 * length. A letter is taken as 0.55 of its size wide, which is a little more than this text averages.
 */
export function wrapped(text, room, size = TITLE_SIZE) {
  const most = Math.max(8, Math.floor(room / (0.55 * size)));
  const lines = [];
  for (const word of String(text).split(" ")) {
    const last = lines.length - 1;
    if (last >= 0 && lines[last].length + 1 + word.length <= most) lines[last] += ` ${word}`;
    else lines.push(word);
  }
  return lines.join("<br>");
}

/**
 * Where a figure in three dimensions is seen from: far enough back that its corners and their labels are in
 * view. Plotly fits the scene to the room's height, and cuts its sides off in a narrow room: a cube seen from
 * here is about 0.9 times as wide as it is tall, so in a room narrower than that the camera stands back by as much.
 * ``FLOOR`` is how far out the eye stands over the floor of the scene, and ``HEIGHT`` how far above its middle.
 */
const FLOOR = 2.33;
const HEIGHT = 1.1;
const SCENE_SHAPE = 0.9;
/**
 * The room a scene's axes take outside its cube, which Plotly cuts off at the edge of the figure. Their numbers
 * and titles hang out at each side by about ``SCENE_HANG`` pixels, so the cube is fitted to the room less that. A
 * title is broken into lines of about ``SCENE_TITLE`` pixels, which puts long units under their name. The camera
 * looks at a point ``SCENE_DROP`` under the middle of the scene, which lifts the scene and leaves the titles under
 * it in view.
 */
const SCENE_HANG = 50;
const SCENE_HANG_SMALL = 40;
const SCENE_TITLE = 100;
const SCENE_DROP = -0.16;
const SCENE_SMALL = 400;

/**
 * The views a figure in three dimensions may start from, as angles round its upright axis, in degrees: 20 either
 * side of each of the four diagonals. Down an axis one face of the scene hides the one behind it, and down a
 * diagonal the near upright edge hides the far one, so that the corners of a cube lie on each other; turned 20
 * degrees off a diagonal, a cube's corners are as far apart on the screen as they get at this height. The first is
 * the view a figure with nothing to choose by gets.
 */
const VIEWS = [45, 135, 225, 315].flatMap((diagonal) => [diagonal - 20, diagonal + 20]);

/** Each number of ``values`` as its fraction of the way from the least of them to the greatest, 0 to 1. */
function fractions(values) {
  const flat = values.flat();
  const [least, most] = [Math.min(...flat), Math.max(...flat)];
  const fraction = (v) => (most > least ? (v - least) / (most - least) : 0.5);
  return values.map((row) => (Array.isArray(row) ? row.map(fraction) : fraction(row)));
}

/**
 * How much of a surface faces an eye that looks down ``towards`` (a unit vector from the scene to the eye): the
 * area of the surface as that eye sees it, with the parts seen from behind left out. The surface is a height over
 * a grid, in a scene drawn as a cube, so each axis is taken as its fraction of its own range. A cell that rises by
 * ``zx`` along x and ``zy`` along y has the normal (-zx, -zy, 1), and its area as the eye sees it is that normal
 * along ``towards``, times the cell's floor.
 */
function facing({ x, y, z }, towards) {
  const [xs, ys, zs] = [fractions(x), fractions(y), fractions(z)];
  let seen = 0;
  for (let i = 0; i + 1 < ys.length; i++) {
    for (let j = 0; j + 1 < xs.length; j++) {
      const [dx, dy] = [xs[j + 1] - xs[j], ys[i + 1] - ys[i]];
      if (!dx || !dy) continue;
      const zx = (zs[i][j + 1] - zs[i][j] + zs[i + 1][j + 1] - zs[i + 1][j]) / (2 * dx);
      const zy = (zs[i + 1][j] - zs[i][j] + zs[i + 1][j + 1] - zs[i][j + 1]) / (2 * dy);
      seen += Math.max(0, -zx * towards[0] - zy * towards[1] + towards[2]) * Math.abs(dx * dy);
    }
  }
  return seen;
}

/** How far apart the two closest of some points are on the screen of an eye that looks down ``towards``. */
function apart({ x, y, z }, towards) {
  const [xs, ys, zs] = [fractions(x), fractions(y), fractions(z)];
  const flat = Math.hypot(towards[0], towards[1]);
  const right = [-towards[1] / flat, towards[0] / flat, 0];
  const up = [(-towards[2] * towards[0]) / flat, (-towards[2] * towards[1]) / flat, flat];
  const at = xs.map((_, i) => [right, up].map((axis) => axis[0] * xs[i] + axis[1] * ys[i] + axis[2] * zs[i]));
  let least = Infinity;
  for (let i = 0; i < at.length; i++) {
    for (let j = i + 1; j < at.length; j++) least = Math.min(least, Math.hypot(at[i][0] - at[j][0], at[i][1] - at[j][1]));
  }
  return least;
}

/**
 * The two views of VIEWS from which a surface reads as its flat plot does: its first factor from left to right, and
 * its second from the front to the back, as the flat plot has it from the bottom to the top. A surface starts from
 * the better of the two when that one shows at least ``NEAR_BEST`` of what the best view shows, so that a reader
 * who switches from the flat plot finds the axes where they were.
 */
const AS_FLAT = [245, 295];
const NEAR_BEST = 0.8;

/**
 * Where a figure in three dimensions is first seen from, chosen from what it draws (``data``, its traces): of the
 * eight views of VIEWS, the one that shows the most. For a surface that is the view the most of it faces, which
 * stands the eye on its low side, so that it rises away from the reader and hides none of itself. For points, such
 * as the corners of a cube, it is the view that keeps the two closest of them furthest apart. A view takes the
 * place of one before it only by showing 2% more, so two that show the same, as a cube's do, keep the first.
 *
 * A surface has a flat plot beside it, and starts as that plot reads (AS_FLAT) where little is lost by it: a surface
 * that rises toward the reader there hides itself, and keeps the view that shows the most.
 */
export function startingEye(data = []) {
  const surface = data.find((t) => t.type === "surface" && Array.isArray(t.z?.[0]) && Array.isArray(t.x) && Array.isArray(t.y));
  const points = data.find((t) => t.type === "scatter3d" && String(t.mode ?? "").includes("markers") && t.x?.length > 1);
  const shows = surface ? (towards) => facing(surface, towards) : points ? (towards) => apart(points, towards) : () => 0;
  const far = Math.hypot(FLOOR, HEIGHT);
  const views = VIEWS.map((degrees) => {
    const turn = (degrees * Math.PI) / 180;
    const eye = { x: FLOOR * Math.cos(turn), y: FLOOR * Math.sin(turn), z: HEIGHT };
    return { degrees, eye, shown: shows([eye.x / far, eye.y / far, eye.z / far]) };
  });
  const most = (best, view) => (view.shown > best.shown * 1.02 ? view : best);
  const best = views.reduce(most);
  if (!surface) return best.eye;
  const flat = views.filter((view) => AS_FLAT.includes(view.degrees)).reduce(most);
  return flat.shown >= NEAR_BEST * best.shown ? flat.eye : best.eye;
}

/**
 * A contour's lines and their numbers, where a figure states none: the lines in the page's own color, the numbers
 * in its ink with a halo in the page's color. A ramp runs from as light as the page to as dark as its ink, so a
 * black line is lost on its darkest bands, and a line in the page's color only on the band that fades into the
 * page (#1242); no one color of number reads on every band, but with a halo one does. These are defaults of the
 * figure, not settings of each trace: Plotly keeps the levels it chose in a trace's own ``contours``, and a copy
 * of that with a font added would be drawn again without them.
 */
export function contourDefaults(colours) {
  const halo = ["1px 1px", "-1px -1px", "1px -1px", "-1px 1px"].map((at) => `${at} 1px ${colours.panel}`).join(", ");
  return { contours: { labelfont: { color: colours.fg, shadow: halo } }, line: { color: colours.panel } };
}

/** The room around a figure's plot, where the figure states none: its axes' numbers and titles. */
const MARGIN = { l: 56, r: 16, t: 12, b: 52 };

/** The width of a chart's image in a report, in CSS pixels, for a figure that fills whatever room it is given. */
export const REPORT_WIDTH = 720;

/**
 * The size of a figure's image in a report, from its ``layout``, its ``height`` on the page and the room its color
 * bar takes (``bar``): as wide as the report for a figure that fills its room. A surface with equal axes keeps its
 * plot square, so at that width it is drawn small in the middle with its color bar far to its right: its image is
 * as wide as the square and the bar. A figure in three dimensions is about as wide as it is tall (#1242).
 */
export function reportShape(layout, height, bar = 0) {
  if (layout.scene) return { width: height + bar, height };
  if (!layout.xaxis?.scaleanchor && !layout.yaxis?.scaleanchor) return { width: REPORT_WIDTH, height };
  const margin = { ...MARGIN, ...(layout.margin || {}) };
  return { width: height - margin.t - margin.b + margin.l + margin.r + bar, height };
}

/**
 * Restyle a figure's layout for the room it is drawn in: the page's colors, its size, no title, the legend
 * below. ``width`` is the room's, in pixels, where it is known, and ``bar`` the part of it a color bar takes:
 * each axis title is then wrapped to fit its axis, and a scene in three dimensions is seen whole. ``free`` is
 * for a figure in a window of its own, whose shape is the reader's to give: its axes fill the room. ``eye`` is
 * where a scene in three dimensions is first seen from (startingEye).
 */
export function pageLayout(layout, height, colours = palette(), { width = 0, bar = 0, free = false, eye = startingEye() } = {}) {
  const margin = { ...MARGIN, ...(layout.margin || {}) };
  // Plotly writes an axis's and a pointer's numbers itself: its decimal mark, then the mark between thousands.
  const separators = decimalMark() === "comma" ? ", " : ".,";
  const axis = (given, room = 0) => {
    const title = given?.title?.text;
    return {
      ...(given || {}),
      // A title with markup of its own is left as it is written.
      ...(title && room > 0 && !title.includes("<") ? { title: { ...given.title, text: wrapped(title, room) } } : {}),
      gridcolor: colours.line,
      zerolinecolor: colours.muted,
      linecolor: colours.line,
      color: colours.muted,
      automargin: true,
    };
  };
  const restyled = {
    ...layout,
    height,
    autosize: true,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { ...(layout.font || {}), color: colours.fg, size: 12 },
    margin,
    // No box around the legend: the library's own figures draw one, in black on a white page.
    legend: { orientation: "h", x: 0, y: -0.22, bgcolor: "rgba(0,0,0,0)", borderwidth: 0, ...(layout.legend || {}) },
    // What the pointer rests on is named in the page's own colors: the library's label is white, for a white page.
    hoverlabel: { bgcolor: colours.panel, bordercolor: colours.line, font: { color: colours.fg, size: 12 } },
    separators,
    template: { ...layout.template, data: { ...layout.template?.data, contour: [contourDefaults(colours)] } },
    // The axes of a chart of panels beyond the first (xaxis2, yaxis2, ...), in the page's colors too.
    ...Object.fromEntries(Object.keys(layout).filter((key) => /^[xy]axis\d+$/.test(key)).map((key) => [key, axis(layout[key])])),
    xaxis: axis(layout.xaxis, width && width - margin.l - margin.r - bar),
    yaxis: axis(layout.yaxis, height - margin.t - margin.b),
  };
  // A figure drawn with equal axes (a response surface in coded units) keeps its data
  // range and shrinks its plot area instead, rather than stretching an axis to fill a card.
  if (free) {
    for (const key of ["scaleanchor", "scaleratio"]) for (const axis of [restyled.xaxis, restyled.yaxis]) delete axis[key];
  } else if (restyled.yaxis.scaleanchor || restyled.xaxis.scaleanchor) {
    restyled.xaxis.constrain = "domain";
    restyled.yaxis.constrain = "domain";
  }
  if (layout.scene) {
    // A chart in three dimensions has its axes in a scene of its own, and needs no room for the flat ones.
    const { xaxis, yaxis, zaxis } = layout.scene;
    // In a narrow room the cube is small and its axes' words are not: smaller letters, and fewer numbers up its side.
    const small = width > 0 && width - bar < SCENE_SMALL;
    const room = width - bar - 2 * (small ? SCENE_HANG_SMALL : SCENE_HANG);
    const back = width > bar ? Math.max(1, (SCENE_SHAPE * height) / Math.max(room, 1)) : 1;
    const camera = { eye: { x: eye.x * back, y: eye.y * back, z: eye.z * back }, center: { x: 0, y: 0, z: SCENE_DROP } };
    const titled = (given, more = {}) => {
      const dressed = axis(given, SCENE_TITLE);
      if (!small) return dressed;
      return { ...dressed, ...more, tickfont: { size: 11 }, title: { ...dressed.title, font: { size: 12 } } };
    };
    restyled.scene = { camera, ...layout.scene, xaxis: titled(xaxis), yaxis: titled(yaxis), zaxis: titled(zaxis, { nticks: 5 }) };
    restyled.margin = { l: 0, r: 0, t: 0, b: 0 };
  }
  delete restyled.width;
  delete restyled.title;
  return restyled;
}

/** The kinds of trace that show their values on a color bar beside the plot. */
const SCALED = new Set(["contour", "heatmap", "surface"]);
const hasBar = (trace) => SCALED.has(trace.type) && trace.showscale !== false;

/** The width a color bar takes from the plot, as pageData() draws it: the bar, its numbers and its title. */
const BAR = 64;

// ---------------------------------------------------------------- one run, marked wherever it is drawn
// A point out of line on one chart is a run, and the reader wants that run on the other charts and in the run sheet.
// A trace that draws a point for each run says so (meta "runs") and holds each point's run in its customdata: the
// library's plots of the residuals and of the runs on a response surface (bootstrap.py), and the page's own chart of
// the runs at each level. The run the pointer rests on is marked on every such chart; a press keeps it marked.
//
// The mark is a ring around the run's point, drawn as a shape of the chart's layout. Restyling the points
// themselves would draw the chart's traces again, which makes Plotly let go of the point under the pointer and
// take it up again: each of those is the pointer leaving a run and resting on it, as far as a listener can tell,
// and the mark would chase itself. A shape is drawn over the traces and leaves them, and the pointer, alone.
let marked = null; // the run marked now, by its place in the order the runs were made
let pinned = false; // whether a press marked it: it then stays when the pointer moves off
let rested = null; // where the pointer rests on a run: a chart, or null for a table's row and for nowhere

/** The run marked now, or null. */
export const markedRun = () => marked;

/** What an app does when the marked run changes: mark the run's row in its tables. */
let onMark = () => {};
export const onRunMarked = (heard) => (onMark = heard);

const drawsRuns = (trace) => trace.meta === "runs";
const runAt = (held) => (Array.isArray(held) ? held[0] : held);

/** How the ring of a marked run is named among a chart's shapes, and its radius in pixels: a point's is 4. */
export const RUN_RING = "marked-run";
const RING_RADIUS = 9;

/**
 * The rings that mark ``run`` on a chart with these traces, in ``colour``: one around each point that is the
 * run's, a fixed size on the screen whatever the chart's axes. None for no run, or for a chart without the run.
 */
export function runRings(data, run, colour) {
  if (run === null) return [];
  return data.filter(drawsRuns).flatMap((trace) =>
    (trace.customdata ?? []).flatMap((held, i) => {
      if (runAt(held) !== run) return [];
      const ring = { type: "circle", name: RUN_RING, xref: trace.xaxis ?? "x", yref: trace.yaxis ?? "y", layer: "above" };
      const size = { xsizemode: "pixel", ysizemode: "pixel", x0: -RING_RADIUS, x1: RING_RADIUS, y0: -RING_RADIUS, y1: RING_RADIUS };
      return [{ ...ring, ...size, xanchor: trace.x[i], yanchor: trace.y[i], line: { color: colour, width: 3 } }];
    }),
  );
}

/** Draw the marked run's rings on every chart of the runs, in place of the rings before. */
function drawRings() {
  for (const [div, shown] of drawn) {
    if (div.isConnected && div.data?.some(drawsRuns)) {
      const shapes = [...shown.shapes, ...runRings(div.data, marked, palette().warn)];
      Promise.resolve(window.Plotly.relayout(div, { shapes })).catch(() => {}); // a chart taken down meanwhile
    }
  }
}

/**
 * Mark ``run`` on every chart and tell the app, unless it is marked already. The app hears at once. The charts
 * are drawn a moment later, and once for a pointer that crosses several runs on its way: a chart drawn while
 * Plotly is still handling the press that marked the run, which a browser plays a second time as a mouse's after a
 * tap, is drawn in the middle of Plotly's own work on it.
 */
const RINGS_AFTER = 40; // milliseconds
let rings = null;
function mark(run) {
  if (run === marked) return;
  marked = run;
  onMark(marked);
  clearTimeout(rings);
  rings = setTimeout(drawRings, RINGS_AFTER);
}

/**
 * The pointer rests on ``run``, or on none (null): marked while it does, unless a press holds another. ``on`` is
 * the chart that says so, or null for a table's row. A chart says the pointer has left it a moment after it has,
 * by when the pointer may rest on a run elsewhere: leaving is heard only from where the pointer was resting.
 */
export function restOnRun(run, on = null) {
  if (run === null && on !== rested && rested?.isConnected !== false) return; // a chart taken down says nothing more
  rested = run === null ? null : on;
  if (!pinned) mark(run);
}

/** A press on ``run``: it stays marked until it is pressed again. Null lets go of the run a press marked. */
export function pressRun(run) {
  pinned = run !== null && !(pinned && run === marked);
  mark(pinned ? run : null);
}

/** Have a chart mark the run its points are rested on and pressed: once for each chart. */
const listening = new WeakSet();
function listenForRuns(div) {
  if (listening.has(div)) return;
  listening.add(div);
  // A zoom is a new range for an axis (or a new least fraction, on a triangle); a double press puts every axis back.
  div.on("plotly_relayout", (event) => {
    if (Object.keys(event ?? {}).some((key) => /axis\d*\.(range(\[\d\])?|min)$/.test(key))) offerReset(div, true);
  });
  div.on("plotly_doubleclick", () => offerReset(div, false));
  const run = (event) => event.points.filter((point) => drawsRuns(point.data)).map((point) => runAt(point.customdata))[0];
  div.on("plotly_hover", (event) => run(event) !== undefined && restOnRun(run(event), div));
  div.on("plotly_unhover", () => restOnRun(null, div));
  div.on("plotly_click", (event) => {
    const pressed = run(event);
    // A tap raises Plotly's click twice, for the touch and for the mouse a browser plays after it: one press.
    const again = pressed === lastPress.run && performance.now() - lastPress.at < 700;
    if (pressed === undefined || again) return;
    lastPress = { run: pressed, at: performance.now() };
    pressRun(pressed);
  });
}
let lastPress = { run: null, at: 0 };

/**
 * A figure's traces as the page draws them: a color bar is narrow, with its title along its side. Plotly's own
 * is wide, with its title on top, and takes a third of a card's width from the plot.
 */
export function pageData(data, colours = LIGHT) {
  const slim = (bar = {}) => ({ thickness: 12, outlinewidth: 0, ...bar, title: { side: "right", ...(bar.title || {}) } });
  return data.map((trace) => {
    const changes = {};
    if (hasBar(trace)) changes.colorbar = slim(trace.colorbar);
    if (isSurfaceRamp(trace.colorscale)) changes.colorscale = rampFor(colours);
    return Object.keys(changes).length ? { ...trace, ...changes } : trace;
  });
}

/** Whether a figure from Python holds the library's ramp for a surface, which the page keeps a copy of. */
const isSurfaceRamp = (scale) => JSON.stringify(scale ?? null).toLowerCase() === JSON.stringify(SURFACE).toLowerCase();

/** A figure's layout ``meta`` asking for its lines to be named where they end: bootstrap.NAME_LINES. */
export const NAME_LINES = "name-lines";

/** The most lines a chart names on the plot: past four, the names crowd one another and the legend does better. */
const NAMED_LINES = 4;

/** How many times its longest name a plot must be wide to name its lines: narrower, the names would cover it. */
const NAMES_ROOM = 3;

/** The least distance between two names on the plot, in pixels: a line of their text. */
const NAME_GAP = 14;

/**
 * The names of a chart's lines on the plot, beside the legend (#1242): each just above its line's right end, in
 * the line's color, with a halo in the page's color so that it reads over the plot. For a figure that asks for
 * them (``layout.meta``, NAME_LINES) with four lines or fewer, in a room ``width`` wide enough for them. ``high``
 * is the plot's height in pixels: two names nearer than a line of text are moved apart.
 */
export function lineNames(data, layout, high, width, colours = LIGHT) {
  if (layout.meta !== NAME_LINES) return [];
  const lines = data.filter(
    (t) => t.name && t.meta === undefined && t.showlegend !== false && /lines/.test(t.mode ?? "lines") && t.x?.length,
  );
  if (!lines.length || lines.length > NAMED_LINES) return [];
  const longest = 7 * Math.max(...lines.map((t) => String(t.name).length)); // pixels, near enough at 12 px
  if (!(width - MARGIN.l - MARGIN.r >= NAMES_ROOM * longest)) return [];
  const values = data.flatMap((t) => (t.y ?? []).filter(Number.isFinite));
  const span = Math.max(...values) - Math.min(...values);
  const pixels = span > 0 ? high / span : 0; // near enough: Plotly pads its range a little
  const halo = ["1px 1px", "-1px -1px", "1px -1px", "-1px 1px"].map((at) => `${at} 1px ${colours.panel}`).join(", ");
  const ends = lines.map((t) => ({ t, x: t.x.at(-1), y: t.y.at(-1) })).sort((a, b) => a.y - b.y);
  let under = -Infinity;
  return ends.map(({ t, x, y }) => {
    const at = Math.max(y * pixels, under + NAME_GAP);
    under = at;
    const font = { size: 12, color: t.line?.color ?? t.marker?.color, shadow: halo };
    const yshift = 2 + at - y * pixels;
    return { x, y, text: t.name, showarrow: false, xanchor: "right", yanchor: "bottom", yshift, font };
  });
}

/**
 * A chart as the page draws it in a room ``width`` pixels by ``height``, in ``colours``: its traces and its
 * layout. A chart with Plotly's toolbar is the one in a figure's own window, where the reader gives it its shape.
 */
function dressed(shown, height, colours, width) {
  const figure = madeIn(colours, shown.make);
  const data = pageData(figure.data, colours);
  const room = { width, bar: data.some(hasBar) ? BAR : 0, free: shown.toolbar };
  if (figure.layout?.scene) room.eye = startingEye(data);
  const layout = pageLayout(figure.layout || {}, height, colours, room);
  const named = lineNames(data, figure.layout || {}, height - layout.margin.t - layout.margin.b, width, colours);
  if (named.length) layout.annotations = [...(layout.annotations ?? []), ...named];
  shown.shapes = layout.shapes ?? []; // the figure's own, which the ring of a marked run is drawn after
  return { data, layout: { ...layout, shapes: [...shown.shapes, ...runRings(data, marked, colours.warn)] } };
}

/**
 * What each chart on the page was drawn from, so it can be drawn again: in the new colors when the theme
 * changes, and to fit when its room does.
 */
const drawn = new Map();
let draws = 0;

/** The room a chart has: its width, and its height too where the chart fills it (``height`` null). */
const roomOf = (div, shown) => `${div.clientWidth}x${shown.height ?? div.clientHeight}`;

/**
 * Watches every chart's room. Plotly draws a chart at the width its box has at that moment and leaves it there,
 * so the first chart of a row, drawn before its neighbor was added, stayed a whole row wide; and one drawn while
 * its part of the page was hidden had no width to take. A chart whose room changes is drawn again to fit it.
 */
let rooms = null;
const watch = (div) => {
  rooms ??= new ResizeObserver((entries) => {
    for (const { target } of entries) {
      const shown = drawn.get(target);
      if (!shown) rooms.unobserve(target);
      else if (target.clientWidth && roomOf(target, shown) !== shown.room) refit(target, shown);
    }
  });
  rooms.observe(div);
};

/** Draw a chart again in the room it has now; a change of room while it is drawing is drawn once more, after. */
async function refit(div, shown) {
  shown.again = true;
  if (shown.fitting) return;
  shown.fitting = true;
  try {
    while (shown.again && drawn.get(div) === shown) {
      shown.again = false;
      await react(div, shown);
    }
  } finally {
    shown.fitting = false;
  }
}

/**
 * Draw a figure into a div. ``figure`` is the figure, or a function that makes it, for one whose
 * colors are the page's own (palette()): it is made again whenever the chart is redrawn. A ``height`` of null
 * fills the div's own height. With ``toolbar``, Plotly's buttons to zoom and turn the figure are shown.
 * ``python`` gives the code that draws the figure with the library, for the figure's own window to show.
 */
export async function draw(div, figure, version, height = 340, { toolbar = false, python = null } = {}) {
  const make = typeof figure === "function" ? figure : () => figure;
  for (const old of drawn.keys()) if (!old.isConnected) forget(old);
  // The reader's zoom, or the way a figure is turned, is kept while this figure is drawn again, and no longer.
  const shown = { make, version, height, toolbar, python, revision: ++draws };
  drawn.set(div, shown);
  offerWindow(div);
  // To a reader who cannot see it, a chart is one picture, named by its heading: its numbers are in a table beside it.
  if (!div.hasAttribute("role")) div.setAttribute("role", "img");
  if (!div.hasAttribute("aria-label")) div.setAttribute("aria-label", wordsOf(div).title);
  await react(div, shown);
  offerReset(div, false); // a figure drawn anew is at its own view
  watch(div);
  (window.requestIdleCallback ?? setTimeout)(() => figureWindow().catch(() => {})); // asked for again at a press
}

/**
 * Offer, in a chart's head, to put its zoom back: or take the offer away. A drag across a chart on a card zooms
 * it, and a double press, which nothing on the page says, was the one way back (a tester's report). The press draws
 * the figure again as it was first drawn. A figure's own window has Plotly's toolbar for this, and no offer.
 *
 * The offer is an icon alone, an arrow that circles back, named for a reader who cannot see it and for a pointer
 * that rests on it: it comes and goes beside Expand, and words there pushed a card's heading onto a second line.
 */
function offerReset(div, zoomed) {
  if (div.closest("dialog.figure")) return;
  const card = div.closest("figure.chart");
  const above = div.previousElementSibling;
  const head = card ? card.querySelector(".chart__head") : above?.matches(".chart__head") ? above : null;
  let button = head?.querySelector(".reset-zoom");
  if (!zoomed) {
    if (button?.contains(document.activeElement)) head.querySelector(".expand")?.focus(); // the keyboard stays in the head
    button?.remove();
    return;
  }
  if (!head || button) return;
  button = document.createElement("button");
  button.type = "button";
  button.className = "link reset-zoom";
  button.setAttribute("aria-label", "Reset zoom: draw this chart as it was");
  button.title = "Reset zoom";
  button.append(icon("reset"));
  button.onclick = () => {
    const shown = drawn.get(div);
    if (!shown) return;
    shown.revision = ++draws; // a new revision: Plotly lets go of the reader's zoom
    react(div, shown).then(() => offerReset(div, false));
  };
  const expand = head.querySelector(".expand");
  if (expand) expand.before(button);
  else head.append(button);
}

/**
 * The module of a figure's own window (figure.js), asked for once: when the browser is first idle after a chart
 * is drawn, so it costs the page's start nothing and a first press of Expand opens at once. A load that fails,
 * with no network and no copy of the page kept, is tried again the next time it is asked for: under an address
 * of its own, since a browser keeps a module's failure as long as the page is open.
 */
let windowModule = null;
let loads = 0;
function figureWindow() {
  windowModule ??= import(loads++ ? `./figure.js?load=${loads}` : "./figure.js").catch((error) => {
    windowModule = null;
    throw error;
  });
  return windowModule;
}

/**
 * Where a pointer is on a chart drawn over two flat axes, in the chart's own numbers: [x, y], each held to its
 * axis's range, or null when the chart is not drawn. Plotly keeps where it put each axis on the div it drew in.
 */
export function plotPoint(div, clientX, clientY) {
  const { xaxis, yaxis } = div._fullLayout ?? {};
  if (!xaxis?._length || !yaxis?._length) return null;
  const box = div.getBoundingClientRect();
  const along = (axis, fraction) => axis.range[0] + Math.min(1, Math.max(0, fraction)) * (axis.range[1] - axis.range[0]);
  return [
    along(xaxis, (clientX - box.left - xaxis._offset) / xaxis._length),
    along(yaxis, 1 - (clientY - box.top - yaxis._offset) / yaxis._length),
  ];
}

/** What a chart was drawn from, as draw() was given it; undefined for a div with no chart. */
export const figureOf = (div) => drawn.get(div);

/** Forget what a chart was drawn from, and stop watching its room: a chart that has left the page is let go. */
function forget(div) {
  drawn.delete(div);
  rooms?.unobserve(div);
}

/** Take a chart down, and forget what it was drawn from. */
export function erase(div) {
  forget(div);
  listening.delete(div); // Plotly takes a chart's listeners down with it
  window.Plotly?.purge(div);
}

/**
 * The charts a reader can see beside ``div``, in the page's order, ``div`` among them: those of the same dialog,
 * or of the page when it is in none. A figure's window steps through them.
 */
export function figuresBeside(div) {
  const beside = [...drawn.keys()].filter(
    (other) => other.isConnected && other.getClientRects().length && !other.closest("dialog.figure") && other.closest("dialog") === div.closest("dialog"),
  );
  return beside.sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));
}

/** A chart's heading and what is written under it, as its card has them, for its own window. */
export function wordsOf(div) {
  const card = div.closest("figure.chart");
  const said = (node) => node?.textContent.replace(/\s+/g, " ").trim();
  const title =
    said(card?.querySelector("h3, h4")) ||
    div.getAttribute("aria-label") ||
    said(div.closest("details")?.querySelector("summary")) ||
    "Figure";
  const captions = [...(card?.querySelectorAll("figcaption") ?? [])].filter((caption) => !caption.hidden);
  return { title, caption: captions.map(said).join(" ") };
}

/** The pictures that are a chart's buttons, drawn in the button's own color: each is named for a reader who cannot see it. */
const ICON = {
  expand: "M9.5 2.5h4v4M13.5 2.5 9 7M6.5 13.5h-4v-4M2.5 13.5 7 9", // an arrow to each of two opposite corners
  save: "M8 2.5v8M4.5 7.5 8 11l3.5-3.5M2.5 13.5h11", // an arrow down onto a line
  reset: "M3 2.5v3.2h3.2M3.02 5.68A5.5 5.5 0 1 1 2.58 8.96", // an arrow that circles back to where it began
};

/** One of the charts' icons (ICON), drawn in the words' color at their size (style.css .chart__icon). */
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("chart__icon");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICON[name]);
  svg.append(path);
  return svg;
}

/**
 * Put a chart's two buttons on its card, once each. Expand, at the right of its heading, opens the chart in a
 * window of its own (figure.js) to look at it closely. Save, under the chart at its right, opens the same window
 * with the keyboard at "Save image", where the shape, the PNG, the SVG and the copy are: it is on the card so that
 * a reader sees a figure can be taken into a report or a slide. Every chart is drawn by draw(), so every chart
 * has both. A chart in a card has the card's heading; one with no card has Expand alone, above it.
 */
function offerWindow(div) {
  if (div.closest("dialog.figure")) return; // the window's own chart
  const offer = (cls, words, label, at) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `link ${cls}`;
    button.setAttribute("aria-label", label);
    button.title = words; // the icon alone is on the card: its word to a pointer that rests on it
    // The word is kept for a reader who cannot see the icon, and shown when there is something to say: a failure.
    const said = document.createElement("span");
    said.className = "sr";
    said.textContent = words;
    button.append(said, icon(at ? "save" : "expand"));
    button.onclick = async () => {
      try {
        await (await figureWindow()).openFigure(div, at);
      } catch {
        said.textContent = "Could not open: no network";
        said.classList.remove("sr");
        setTimeout(() => {
          said.textContent = words;
          said.classList.add("sr");
        }, 4000);
      }
    };
    return button;
  };
  // Save is under the chart at its right: in the row a card has there already (a switch between its views, at the
  // left), or alone.
  const under = div.nextElementSibling;
  const row = under?.matches(".chart__foot") ? under : null;
  if (!(row ? row.querySelector(":scope > .save-figure") : under?.matches(".save-figure"))) {
    const save = offer("save-figure", "Save", "Save or copy this figure as an image: it opens in a window of its own, with the ways to save it", "png");
    if (row) row.append(save);
    else div.after(save);
  }
  const card = div.closest("figure.chart");
  const above = div.previousElementSibling;
  let head = card ? card.querySelector(".chart__head") : above?.matches(".chart__head") ? above : null;
  if (head?.querySelector(".expand")) return;
  if (!head) {
    head = document.createElement("div");
    head.className = "chart__head";
    const heading = card?.querySelector("h3, h4");
    if (heading) heading.replaceWith(head);
    else div.before(head);
    if (heading) head.append(heading);
  }
  head.append(offer("expand", "Expand", "Expand this figure: open it in a window of its own, to look at it closely"));
}

/** The light theme's colors, as style.css gives them: a report is read on white, whatever theme the page shows. */
export const LIGHT = {
  fg: "#1d1d1f",
  muted: "#5f6368",
  line: "#d6d9d6",
  panel: "#ffffff",
  accent: "#2c5f7c",
  warn: "#a35f00",
  ok: "#1e7b3a",
  error: "#b3261e",
};

/** The dark theme's colors, as style.css gives them: a figure saved for a dark slide or page (#1242). */
export const DARK = {
  fg: "#e8e8e6",
  muted: "#a0a4a8",
  line: "#34373b",
  panel: "#1c1e21",
  accent: "#7fb0ea",
  warn: "#e2a95a",
  ok: "#7fd49a",
  error: "#f2877f",
};

/**
 * A chart the page drew, as an image for a report or a file: a data URL. It is on white in the light theme's axes
 * and text, or in the theme of ``colours`` (DARK, say). It is ``width`` CSS pixels wide and ``height`` tall (its
 * height on the page, when none is given), and drawn ``scale`` times that for print. With a ``title``, the image
 * carries it, as one that leaves the page must. Null for a div no chart was drawn in.
 */
export async function chartImage(
  div,
  width = REPORT_WIDTH,
  { height = null, title = "", format = "png", scale = 2, colours = LIGHT } = {},
) {
  const shown = drawn.get(div);
  if (!shown || !window.Plotly) return null;
  const tall = height ?? shown.height ?? div.clientHeight;
  const { data, layout: fitted } = dressed(shown, tall, colours, width);
  const layout = { ...fitted, width, autosize: false, paper_bgcolor: colours.panel, plot_bgcolor: colours.panel };
  if (title) {
    const head = 34; // room for the title, above a legend that sits over the plot
    layout.margin = { ...layout.margin, t: layout.margin.t + head };
    layout.title = { text: title, x: 0.01, xanchor: "left", y: 1, yref: "container", yanchor: "top", pad: { t: 10 } };
    layout.title.font = { size: 16, color: colours.fg };
  }
  return window.Plotly.toImage({ data, layout }, { format, width, height: tall, scale });
}

/** The size of the image of the chart drawn in ``div``, as a report shows it (reportShape). */
export function reportSize(div) {
  const shown = drawn.get(div);
  if (!shown) return { width: REPORT_WIDTH, height: null };
  const figure = madeIn(LIGHT, shown.make);
  const bar = (figure.data || []).some(hasBar) ? BAR : 0;
  return reportShape(figure.layout || {}, shown.height ?? div.clientHeight, bar);
}

/** Draw every chart on the page again, in the colors of the theme it shows now. */
export async function redrawAll() {
  for (const [div, shown] of drawn) {
    if (div.isConnected) await react(div, shown);
    else forget(div);
  }
}

async function react(div, shown) {
  const Plotly = await loadPlotly(shown.version);
  shown.room = roomOf(div, shown);
  const { data, layout } = dressed(shown, shown.height ?? div.clientHeight, palette(), div.clientWidth);
  layout.uirevision = shown.revision;
  // Under a finger, a drag on a card scrolls the page, as a drag anywhere else on it does, and does not zoom the
  // chart: the figure's own window is where it is zoomed. A chart in three dimensions is still turned by a drag:
  // Plotly gives a scene its figure's drag mode, so a scene's figure keeps its own.
  if (!shown.toolbar && !layout.scene && window.matchMedia("(pointer: coarse)").matches) layout.dragmode = false;
  if (shown.toolbar) {
    // In the window a drag zooms, or turns a scene, whatever it does on the card: a box dragged there to choose
    // points (the catalog's map) chooses nothing here, and Plotly leaves it drawn until a double click.
    delete layout.dragmode;
    // The toolbar has a row of its own above the plot, in the page's colors.
    const { muted, accent } = palette();
    layout.margin = { ...layout.margin, t: Math.max(layout.margin.t, 36) };
    layout.modebar = { bgcolor: "rgba(0,0,0,0)", color: muted, activecolor: accent };
  }
  await Plotly.react(div, data, layout, plotConfig(shown.toolbar));
  listenForRuns(div);
}

/**
 * Give two contour figures one color scale and one set of contour levels, so the fitted
 * surface and the true one can be read against each other.
 */
export function shareContourScale(...figures) {
  const values = figures.flatMap((f) => f.data[0].z.flat().filter(Number.isFinite));
  const low = Math.min(...values);
  const high = Math.max(...values);
  const size = niceStep((high - low) / 12);
  for (const figure of figures) {
    Object.assign(figure.data[0], {
      zauto: false,
      zmin: low,
      zmax: high,
      autocontour: false,
      contours: { ...(figure.data[0].contours || {}), start: Math.floor(low / size) * size, end: high, size },
    });
  }
}

/** A round step near the one asked for: 1, 2 or 5 times a power of ten. */
export function niceStep(raw) {
  if (!(raw > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * power).find((step) => step >= raw);
}

/**
 * The estimated coefficients with their intervals at the study's level, one row per term, and the true
 * value beside each when the results were simulated. The intercept is left out: it sits
 * on another scale.
 */
/**
 * The height of a chart with a row per term: room for every term's label, plus the legend above
 * the plot and the axis below it, which a fixed height took from the rows on a narrow screen.
 */
export const termRowsHeight = (n) => Math.max(240, 28 * n + 130);

/** A legend above the plot, where it never meets the axis title below it, however narrow the card. */
const LEGEND_ABOVE = { orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom" };

/** A category axis down the side with every term's label, the first term at the top. */
const termAxis = (labels) => ({
  type: "category",
  categoryorder: "array",
  categoryarray: labels,
  autorange: "reversed",
  tickmode: "linear",
  dtick: 1,
});

export function coefficientFigure(coefficients, simulated, colours = palette(), { mixture = false } = {}) {
  const terms = coefficients.filter((c) => c.term !== "Intercept");
  const labels = terms.map((c) => c.label);
  const above = terms.map((c) => (c.ci_high === null || c.ci_high === undefined ? 0 : c.ci_high - c.coefficient));
  const below = terms.map((c) => (c.ci_low === null || c.ci_low === undefined ? 0 : c.coefficient - c.ci_low));
  const data = [
    {
      type: "scatter",
      mode: "markers",
      name: "Estimate",
      legendrank: 1,
      x: terms.map((c) => c.coefficient),
      y: labels,
      marker: { color: colours.accent, size: 9 },
      error_x: {
        type: "data",
        symmetric: false,
        array: above,
        arrayminus: below,
        color: colours.accent,
        thickness: 2,
        width: 0,
      },
      hovertemplate: "%{y}: %{x:.4g}<extra></extra>",
    },
  ];
  if (terms.some((c) => c.ci_low !== null && c.ci_low !== undefined)) {
    data.push({ ...legendKey(`${confidencePercent()} interval`, colours.accent), legendrank: 2 });
  }
  if (simulated) {
    // Drawn first, under the estimates, so a dot on its true value shows inside the diamond.
    data.unshift({
      type: "scatter",
      mode: "markers",
      name: "True value",
      legendrank: 3,
      x: terms.map((c) => c.true_value ?? 0),
      y: labels,
      marker: TRUE_MARKER,
      hovertemplate: "%{y}, true: %{x:.4g}<extra></extra>",
    });
  }
  return {
    data,
    layout: {
      // A mixture is fitted in its proportions: a component's coefficient is its response alone, in the response's units.
      xaxis: { title: { text: mixture ? "Coefficient" : "Coefficient, coded units" }, zeroline: true },
      yaxis: termAxis(labels),
      legend: LEGEND_ABOVE,
      showlegend: true,
    },
    height: termRowsHeight(terms.length),
  };
}

/** The book's colors for a coefficient's sign: the colorblind-safe Okabe-Ito orange and blue. */
export const SIGN_COLOURS = { positive: "#E69F00", negative: "#0072B2" };

/** Where a curve is drawn across a factor's range, in coded units: from its low end to its high end. */
const ACROSS = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1];

/**
 * A finding's word-sized pictures, drawn from the coefficients of the terms it is about (bootstrap._findings names
 * them, and the ``picture`` each takes): a list of pictures, each a list of lines, each a list of [x, y] with x
 * across a factor's range in coded units and y how far the fitted response is from its value at the center.
 *
 * - ``slope``: a picture for each term, the factor's own effect from its low end to its high end.
 * - ``curve``: the response across the factor whose square the term is, its own effect with the square's.
 * - ``pair``: the first factor's effect at the second's low end, then at its high end, both through the center:
 *   the second factor's own effect would only lift one line over the other, and it has a picture of its own.
 * - ``flat``: one level line, for terms not told from the noise.
 */
export function pictureLines(finding, coefficients) {
  const b = (term) => coefficients.find((c) => c.term === term)?.coefficient ?? 0;
  const line = (slope) => [
    [-1, 0 - slope],
    [1, slope],
  ];
  const [term] = finding.terms ?? [];
  if (finding.picture === "slope") return finding.terms.map((one) => [line(b(one))]);
  if (finding.picture === "flat") return [[line(0)]];
  if (finding.picture === "curve") {
    const factor = /^I\((.+) \*\* 2\)$/.exec(term)?.[1];
    return [[ACROSS.map((x) => [x, b(factor) * x + b(term) * x * x])]];
  }
  if (finding.picture === "pair") {
    const [first] = term.split(":");
    return [[line(b(first) - b(term)), line(b(first) + b(term))]];
  }
  return [];
}

/** How a line of a picture runs, in a word or two: it rises, falls, peaks or dips inside the range, or is level. */
export function trendWords(points) {
  const heights = points.map(([, y]) => y);
  const [first, last] = [heights[0], heights.at(-1)];
  const [low, high] = [Math.min(...heights), Math.max(...heights)];
  const slack = 1e-9 * Math.max(1, Math.abs(low), Math.abs(high));
  if (high - low <= slack) return "is level";
  if (high > Math.max(first, last) + slack) return "peaks inside the range";
  if (low < Math.min(first, last) - slack) return "dips inside the range";
  return last > first ? "rises" : "falls";
}

/** What a picture of a finding shows, in words, for a reader who does not see it: ``lines`` is one of pictureLines. */
export function pictureWords(finding, lines) {
  if (finding.picture === "pair") {
    const second = finding.terms[0].split(":")[1];
    const [low, high] = lines.map(trendWords);
    if (low !== high) return `Two lines: at the low end of ${second} the response ${low}, at its high end it ${high}.`;
    const steeper = Math.abs(lines[1][1][1]) > Math.abs(lines[0][1][1]) ? "high" : "low";
    return `Two lines: the response ${low} at both ends of ${second}, faster at its ${steeper} end.`;
  }
  if (finding.picture === "flat") return "A level line: no change is told from the noise.";
  const shape = finding.picture === "curve" ? "curve" : "line";
  return `A ${shape} that ${trendWords(lines[0])}.`;
}

/**
 * The largest distance from the center that any line reaches in the pictures of a list of findings (``pictures``
 * holds what pictureLines gives for each): the one scale every picture of the list is drawn to.
 */
export const pictureReach = (pictures) => Math.max(0, ...pictures.flat(3).map(([, y]) => Math.abs(y)));

/**
 * The effects in the response's own units: how far each term moves the response over the factors' ranges, the
 * largest at the top, orange for a rise and blue for a fall, each with its interval when the fit has one.
 * With the smallest change worth finding (``change``, in the response's units) a band marks the changes smaller
 * than it: an effect inside the band may be real, and still smaller than the reader cares about. A term's verdict
 * against that change (bootstrap._verdict), when it has one, is said where the pointer rests on its bar. ``label``
 * and ``units`` name the response on the axis. The true sizes are marked when the results were simulated.
 */
export function effectsFigure(coefficients, { simulated = false, change = null, label = "the response", units = "" } = {}, colours = palette()) {
  const terms = coefficients
    .filter((c) => c.term !== "Intercept")
    .map((c) => ({ ...c, span: termSpan(c.term) }))
    .sort((a, b) => Math.abs(b.span * b.coefficient) - Math.abs(a.span * a.coefficient));
  const labels = terms.map((c) => c.label);
  const intervals = terms.some((c) => c.ci_high !== null && c.ci_high !== undefined);
  const verdict = (c) => (c.verdict ? `, ${VERDICT_WORDS[c.verdict].toLowerCase()}` : "");
  const judged = terms.some((c) => c.verdict);
  const bars = (positive) => {
    const picked = terms.filter((c) => c.coefficient > 0 === positive);
    return {
      type: "bar",
      orientation: "h",
      name: positive ? "Raises it" : "Lowers it",
      x: picked.map((c) => c.span * c.coefficient),
      y: picked.map((c) => c.label),
      marker: { color: positive ? SIGN_COLOURS.positive : SIGN_COLOURS.negative },
      error_x: intervals
        ? { type: "data", array: picked.map((c) => c.span * (c.ci_high - c.coefficient)), color: colours.fg, thickness: 1.5, width: 5 }
        : { visible: false },
      ...(judged ? { customdata: picked.map(verdict) } : {}),
      hovertemplate: `%{y}: %{x:.4g}${judged ? "%{customdata}" : ""}<extra></extra>`,
    };
  };
  const data = [bars(true), bars(false)].filter((trace) => trace.x.length > 0);
  if (intervals) data.push(legendKey(`${confidencePercent()} interval`, colours.fg));
  if (simulated) {
    data.push({
      type: "scatter",
      mode: "markers",
      name: "True effect",
      x: terms.map((c) => c.span * (c.true_value ?? 0)),
      y: labels,
      marker: TRUE_MARKER,
      hovertemplate: "%{y}, true effect: %{x:.4g}<extra></extra>",
    });
  }
  const band = Number.isFinite(change) && change > 0;
  if (band) data.push(legendKey("Smaller than the change worth finding", colours.muted, "dot"));
  return {
    data,
    layout: {
      barmode: "overlay",
      xaxis: { title: { text: `Change in ${withUnits(label, units)} over the range` }, zeroline: true },
      yaxis: termAxis(labels),
      legend: LEGEND_ABOVE,
      showlegend: true,
      shapes: band
        ? [
            {
              type: "rect",
              name: "change-worth-finding",
              xref: "x",
              yref: "paper",
              x0: -change,
              x1: change,
              y0: 0,
              y1: 1,
              layer: "below",
              fillcolor: colours.muted,
              opacity: 0.18,
              line: { color: colours.muted, dash: "dot", width: 1 },
            },
          ]
        : [],
    },
    height: termRowsHeight(terms.length),
  };
}

/**
 * The coefficients as the book's Pareto plot draws them: each one's size as a bar, the largest at
 * the top, orange for a positive coefficient and blue for a negative one. With residual degrees of
 * freedom each bar carries its interval at the study's level; with none, Lenth's margins of error (``lenth``, which
 * the analysis gives on the effects' scale, twice the coefficients') are drawn on the coefficients'
 * scale, dashed for ME and dotted for SME. The true sizes are marked when the results were simulated.
 */
export function paretoFigure(coefficients, simulated, lenth = null, colours = palette()) {
  const terms = coefficients
    .filter((c) => c.term !== "Intercept")
    .sort((a, b) => Math.abs(b.coefficient) - Math.abs(a.coefficient));
  const labels = terms.map((c) => c.label);
  const intervals = terms.some((c) => c.ci_high !== null && c.ci_high !== undefined);
  const bars = (positive) => {
    const picked = terms.filter((c) => c.coefficient > 0 === positive);
    return {
      type: "bar",
      orientation: "h",
      name: positive ? "Positive" : "Negative",
      x: picked.map((c) => Math.abs(c.coefficient)),
      y: picked.map((c) => c.label),
      customdata: picked.map((c) => c.coefficient),
      marker: { color: positive ? SIGN_COLOURS.positive : SIGN_COLOURS.negative },
      error_x: intervals
        ? { type: "data", array: picked.map((c) => c.ci_high - c.coefficient), color: colours.fg, thickness: 1.5, width: 5 }
        : { visible: false },
      hovertemplate: "%{y}: %{customdata:.4g}<extra></extra>",
    };
  };
  const data = [bars(true), bars(false)].filter((trace) => trace.x.length > 0);
  if (intervals) data.push(legendKey(`${confidencePercent()} interval`, colours.fg));
  if (simulated) {
    data.push({
      type: "scatter",
      mode: "markers",
      name: "True size",
      x: terms.map((c) => Math.abs(c.true_value ?? 0)),
      y: labels,
      marker: TRUE_MARKER,
      hovertemplate: "%{y}, true size: %{x:.4g}<extra></extra>",
    });
  }
  const margins = !intervals && lenth ? [["ME", "dash"], ["SME", "dot"]].filter(([key]) => Number.isFinite(lenth[key])) : [];
  const named = { ME: "Margin of error (ME)", SME: "Simultaneous margin of error (SME)" };
  data.push(...margins.map(([key, dash]) => legendKey(named[key], colours.muted, dash)));
  return {
    data,
    layout: {
      barmode: "overlay",
      xaxis: { title: { text: "|coefficient|, coded units" }, rangemode: "tozero" },
      yaxis: termAxis(labels),
      legend: LEGEND_ABOVE,
      showlegend: true,
      shapes: margins.map(([key, dash]) => ({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: lenth[key] / 2,
        x1: lenth[key] / 2,
        y0: 0,
        y1: 1,
        line: { color: colours.muted, dash, width: 1.5 },
      })),
      annotations: margins.map(([key]) => ({
        xref: "x",
        yref: "paper",
        x: lenth[key] / 2,
        y: 1,
        xanchor: "left",
        yanchor: "top",
        xshift: 3,
        text: key,
        showarrow: false,
        font: { size: 11, color: colours.muted },
      })),
    },
    height: termRowsHeight(terms.length),
  };
}

// ---------------------------------------------------------------- a mixture's pictures
/**
 * The Scientific colour maps a study's surfaces and maps are drawn in (Crameri, F., 2018, Scientific colour maps,
 * Zenodo, doi:10.5281/zenodo.1243862; MIT license, copyright (c) Fabio Crameri): nine colors each, dark for one
 * end and light for the other. Mirrors COLOR_MAPS of the library's visualization/colors.py, which says how each
 * is sampled; tests/web/page/test_parity.py holds the two equal.
 */
export const COLOUR_MAPS = {
  batlow: ["#011959", "#114360", "#226061", "#4d734d", "#828231", "#c09036", "#f29d6d", "#fdb4b6", "#faccfa"],
  devon: ["#2c1a4c", "#293467", "#275186", "#376aae", "#6583d2", "#9b9ce8", "#bbb5f1", "#d2cef6", "#eae8fb"],
  lajolla: ["#191900", "#372411", "#67342a", "#a64644", "#d9604e", "#e58851", "#edae54", "#f7da74", "#fffecb"],
  grayC: ["#131313", "#2f2f2f", "#474747", "#5e5e5e", "#747474", "#898989", "#a0a0a0", "#bbbbbb", "#dcdcdc"],
};

/** The map of a study that chose none; mirrors the library's DEFAULT_COLOR_MAP. */
export const DEFAULT_COLOUR_MAP = "batlow";

/** What the Settings list calls each map; its colors are drawn beside its name. */
export const COLOUR_MAP_WORDS = { batlow: "Batlow", devon: "Devon", lajolla: "La Jolla", grayC: "Gray" };

let chosenMap = DEFAULT_COLOUR_MAP;
let flipped = false;

/**
 * Choose the map the charts are drawn in from here on: a study's own, or the default for a name the page lacks.
 * ``flip`` draws it from its other end: a low value then stands out from the page, and a high one fades into it.
 */
export function setColourMap(name, flip = false) {
  chosenMap = Object.hasOwn(COLOUR_MAPS, name) ? name : DEFAULT_COLOUR_MAP;
  flipped = flip === true;
}

/** Whether the charts are drawn with the map flipped. */
export const colourMapFlipped = () => flipped;

/** The map the charts are drawn in now. */
export const colourMap = () => chosenMap;

/** A map as Plotly takes it, a low value fading into the page: its light end on a light page, its dark end on a dark one. */
export function rampOf(name, dark = false) {
  const hexes = dark ? COLOUR_MAPS[name] : [...COLOUR_MAPS[name]].reverse();
  return hexes.map((hex, i) => [i / (hexes.length - 1), hex]);
}

/**
 * The Scientific colour maps for a value with a sign (Crameri, 2018, as above), blue for negative and red for
 * positive: vik, near white at zero, and berlin, near black at zero. Mirrors the library's DIVERGING_COLOR_MAPS.
 */
export const DIVERGING_COLOUR_MAPS = {
  vik: ["#001261", "#034481", "#307da6", "#94bed2", "#ece5e0", "#dbaa8d", "#c27041", "#912d06", "#590008"],
  berlin: ["#9eb0ff", "#519fd3", "#286886", "#14303e", "#190c09", "#411201", "#7d341e", "#be6f63", "#ffadad"],
};

/** The diverging map as Plotly takes it, zero fading into the page: vik on a light page, berlin on a dark one. */
export function divergingRamp(dark = false) {
  const hexes = DIVERGING_COLOUR_MAPS[dark ? "berlin" : "vik"];
  return hexes.map((hex, i) => [i / (hexes.length - 1), hex]);
}

/** The library's own ramp for a surface, by which the page knows a surface in a figure from Python. */
export const SURFACE = rampOf(DEFAULT_COLOUR_MAP);

/** How light a color written as #rgb or #rrggbb is: 0 for black, 1 for white. */
export function lightness(hex) {
  const digits = hex.length === 4 ? [...hex.slice(1)].map((digit) => digit + digit).join("") : hex.slice(1);
  const [red, green, blue] = [0, 2, 4].map((at) => parseInt(digits.slice(at, at + 2), 16) / 255);
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

/** Whether ``colours`` are a dark page's: its text is the light part of it. */
export const isDark = (colours) => lightness(colours.fg) > 0.5;

/** The ramp to draw in ``colours``: the chosen map, a low value fading into the page. */
export const rampFor = (colours) => rampOf(chosenMap, isDark(colours) !== flipped);

/** A map's colors from a low value to a high one, as the charts on the page draw it now: the Settings show them. */
export const shownColours = (name) => rampOf(name, isDark(palette()) !== flipped).map(([, hex]) => hex);

/** A run's marker on a surface: a white face and a dark edge, which read on its light and its dark blues alike. */
const RUN_MARKER = { symbol: "circle", size: 10, color: "#ffffff", line: { width: 1.5, color: "#1a1a1a" } };

/** A quantity's name with its units, as an axis or a color bar shows it. */

/**
 * The lowest and highest response a ternary plot colors: over the fitted values, and the true ones when the
 * results were simulated, so the fitted and the true surface share one scale.
 */
export function ternaryRange(ternary) {
  // A triangle drawn at settings of process variables has the range over every setting: its colors then mean the same
  // whichever it is drawn at (bootstrap._range_over_process).
  if (ternary.range) return ternary.range;
  const values = [...ternary.grid.fitted, ...(ternary.grid.true ?? [])].filter(Number.isFinite);
  return [Math.min(...values), Math.max(...values)];
}

/**
 * A mixture of three components over its triangle (``ternary``, as api_plots gives it): each blend of the grid
 * colored by the response, the ``fitted`` one or the ``true`` one, and the runs marked on top. Each corner is
 * a pure component, labeled with its name; ``range`` is the color scale's ends, shared by the fitted and the
 * true surface. ``best``, the best blend's proportions by component, puts a star there.
 */
export function ternaryFigure(
  ternary,
  { response, units = "", values = "fitted", range = ternaryRange(ternary), best = null, process = "" },
  colours = palette(),
) {
  const [a, b, c] = ternary.components;
  const { grid, runs } = ternary;
  const axis = (title) => ({
    title: { text: title, font: { size: 13 } },
    min: 0,
    linecolor: colours.muted,
    gridcolor: colours.line,
    tickfont: { color: colours.muted, size: 10 },
  });
  const at = `${a} %{a:.3f}<br>${b} %{b:.3f}<br>${c} %{c:.3f}`;
  return {
    data: [
      {
        type: "scatterternary",
        mode: "markers",
        name: values === "true" ? "True response" : "Fitted response",
        a: grid.a,
        b: grid.b,
        c: grid.c,
        customdata: grid[values],
        marker: {
          symbol: "circle",
          size: 7,
          color: grid[values],
          colorscale: rampFor(colours),
          cmin: range[0],
          cmax: range[1],
          line: { width: 0 },
          colorbar: { title: { text: withUnits(response, units) }, thickness: 12, len: 0.8 },
        },
        hovertemplate: `${at}<br>${response}: %{customdata:.4g}<extra></extra>`,
        showlegend: false,
      },
      {
        type: "scatterternary",
        mode: "markers",
        name: "Runs",
        a: runs.a,
        b: runs.b,
        c: runs.c,
        customdata: runs.y,
        marker: RUN_MARKER,
        hovertemplate: `${at}<br>${response}, run: %{customdata:.4g}<extra></extra>`,
        showlegend: false,
      },
      ...(best
        ? [
            {
              type: "scatterternary",
              mode: "markers",
              name: BEST_BLEND,
              a: [best[a]],
              b: [best[b]],
              c: [best[c]],
              marker: BEST_MARKER,
              cliponaxis: false,
              hovertemplate: `${BEST_BLEND}<br>${at}<extra></extra>`,
              showlegend: false,
            },
          ]
        : []),
    ],
    layout: {
      // A triangle of three of four components or more sums to what the others leave (``ternary.sum``).
      ternary: { sum: ternary.sum ?? 1, bgcolor: "rgba(0,0,0,0)", aaxis: axis(a), baxis: axis(b), caxis: axis(c) },
      margin: { l: 36, r: 36, t: 36, b: 36 },
      showlegend: false,
      // The settings of the process variables the blends are drawn at (``process``), named on the picture itself,
      // over its left corner: a saved picture and a report keep them, which the boxes under the card do not reach.
      ...(process
        ? { annotations: [{ text: process, xref: "paper", yref: "paper", x: 0, y: 1, xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: 12, color: colours.muted } }] }
        : {}),
    },
  };
}

/** Okabe and Ito's colorblind-safe colors, one per component of a Cox trace plot. */
const COMPONENT_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"];

/** What the star on a mixture's pictures marks. */
export const BEST_BLEND = "Best blend";

/**
 * A mixture of four components or more, along each component's Cox direction (``cox``, as api_plots gives it):
 * the fitted response as the component's fraction moves from the reference blend, the others keeping their
 * proportions to each other, a line per component; with the true process, its response dotted in the same color.
 * Drawn through the best blend (``cox.through`` is "best"), the lines cross there, at its prediction ``best``,
 * where a star marks it. ``process`` names the settings of the process variables the lines are drawn at, on the axis.
 */
export function coxFigure(cox, { response, units = "", best = null, process = "" }, colours = palette()) {
  const data = cox.traces.flatMap((trace, i) => {
    const color = COMPONENT_COLOURS[i % COMPONENT_COLOURS.length];
    const fitted = {
      type: "scatter",
      mode: "lines",
      name: trace.component,
      legendgroup: trace.component,
      x: trace.change,
      y: trace.fitted,
      line: { color, width: 2.5 },
      hovertemplate: `${trace.component} %{x:+.3f}: %{y:.4g}<extra></extra>`,
    };
    if (!trace.true) return [fitted];
    const truth = {
      type: "scatter",
      mode: "lines",
      name: `${trace.component}, true`,
      legendgroup: trace.component,
      showlegend: false,
      x: trace.change,
      y: trace.true,
      line: { color, width: 1.5, dash: "dot" },
      hovertemplate: `${trace.component} %{x:+.3f}, true: %{y:.4g}<extra></extra>`,
    };
    return [fitted, truth];
  });
  if (cox.traces.some((trace) => trace.true)) data.push(legendKey("True process", colours.muted, "dot"));
  if (best !== null) {
    data.push({
      type: "scatter",
      mode: "markers",
      name: BEST_BLEND,
      x: [0],
      y: [best],
      marker: BEST_MARKER,
      cliponaxis: false,
      showlegend: false,
      hovertemplate: `${BEST_BLEND}: %{y:.4g}<extra></extra>`,
    });
  }
  const from = cox.through === "best" ? "the best blend" : "the reference blend";
  return {
    data,
    layout: {
      xaxis: { title: { text: `Change in the component's proportion from ${from}${process ? `, at ${process}` : ""}` }, zeroline: true },
      yaxis: { title: { text: withUnits(`Fitted ${response}`, units) } },
      legend: LEGEND_ABOVE,
      showlegend: true,
    },
  };
}

/** What the chart of one factor's levels marks beside each level's runs. */
export const levelAverage = () => `Average, with its ${confidencePercent()} interval`;

/**
 * How far a run's dot sits from its level's line, a fraction of the space between two levels: spread by the run's
 * number, so dots at the same result stand apart, and the same run sits in the same place each time it is drawn.
 */
export const spreadOf = (run) => ((((run * 0.6180339887) % 1) + 1) % 1 - 0.5) * 0.3;

/**
 * A study of one factor (``comparison``, as the analysis gives it): every run's result as a dot at its level, and
 * beside the dots the level's average with its interval at the study's level, from that level's runs alone. The spread of the dots
 * within a level is the noise a difference between the levels is judged against.
 */
export function levelsFigure(comparison, { response, units = "", factorUnits = "" }, colours = palette()) {
  const levels = comparison.levels;
  const at = levels.map((_, i) => i);
  const named = levels.map((level) => (typeof level.level === "number" ? `${level.level}` : level.level));
  const runs = {
    type: "scatter",
    mode: "markers",
    name: "Runs",
    meta: "runs", // each point is a run, named in its customdata: marked with the run on every other chart
    x: levels.flatMap((level, i) => level.runs.map((r) => i + spreadOf(r.run))),
    y: levels.flatMap((level) => level.runs.map((r) => r.value)),
    customdata: levels.flatMap((level, i) => level.runs.map((r) => [r.run, named[i]])),
    marker: { color: withAlpha(colours.accent, 0.7), size: 8, line: { width: 1, color: colours.accent } },
    hovertemplate: "Run %{customdata[0]}, at %{customdata[1]}: %{y:.4g}<extra></extra>",
  };
  const spread = levels.map((level) => level.ci_low !== null && level.ci_low !== undefined);
  const averages = {
    type: "scatter",
    mode: "markers",
    name: levelAverage(),
    x: at.map((i) => i + 0.3),
    y: levels.map((level) => level.mean),
    customdata: named,
    marker: { color: colours.fg, size: 11, symbol: "line-ew", line: { width: 3, color: colours.fg } },
    error_y: {
      type: "data",
      symmetric: false,
      array: levels.map((level, i) => (spread[i] ? level.ci_high - level.mean : 0)),
      arrayminus: levels.map((level, i) => (spread[i] ? level.mean - level.ci_low : 0)),
      color: colours.fg,
      thickness: 2,
      width: 6,
    },
    hovertemplate: "Average at %{customdata}: %{y:.4g}<extra></extra>",
  };
  return {
    data: [runs, averages],
    layout: {
      xaxis: {
        title: { text: withUnits(comparison.factor, factorUnits) },
        tickvals: at,
        ticktext: named,
        range: [-0.6, levels.length - 0.4],
        zeroline: false,
      },
      yaxis: { title: { text: withUnits(response, units) } },
      legend: LEGEND_ABOVE,
      showlegend: true,
    },
  };
}

/** Write a model term as the page shows it: ``I(T ** 2)`` as ``T²`` and ``T:P`` as ``T·P``. */
// Only a colon between two names is a product, so a sentence's own colons are left alone.
export const prettyTerm = (term) => term.replace(/I\((\w+) \*\* 2\)/g, "$1²").replace(/(\w):(?=\w)/g, "$1·");

/** Plotly's default sequence of trace colors, so a curve's color can be fixed whatever else is drawn. */
const PLOTLY_COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];

/**
 * FDS curves of several designs on one chart: each design's prediction variance, in units
 * of the noise variance, sorted over points spread evenly through the cube. The right end
 * of a curve is its worst case, G.
 */
export function fdsFigure(fds, { region = false, hidden = new Set() } = {}) {
  const over = region ? "the settings you can run" : "the cube"; // with limits, the curves are over what they leave
  // A design the reader hides is not drawn. Plotly would then hand its color to the next curve, so each curve's
  // color is fixed by its place in the list, in Plotly's own sequence.
  const data = Object.entries(fds).map(([label, curve], i) => ({
    type: "scatter",
    mode: "lines",
    name: label,
    visible: !hidden.has(label),
    x: curve.fraction,
    y: curve.variance,
    line: { width: 2, color: PLOTLY_COLOURS[i % PLOTLY_COLOURS.length] },
    hovertemplate: `${label}: %{y:.3g} or less over %{x:.0%} of ${over}<extra></extra>`,
  }));
  return {
    data,
    layout: {
      xaxis: { title: { text: `Fraction of ${over}` }, tickformat: ".0%", range: [0, 1] },
      yaxis: { title: { text: "Prediction variance / σ²" }, rangemode: "tozero" },
      showlegend: true,
    },
  };
}

/**
 * One design's correlation map: r, with its sign, between its main effects, squares and two-factor
 * interactions, in that order, with lines between the three blocks. A term that does not
 * vary in the design has no correlation, and its row and column are blank.
 */
export function correlationFigure(terms, matrix, k, colours = palette()) {
  const labels = terms.map(prettyTerm);
  const n = labels.length;
  const line = { width: 1, color: colours.muted };
  const shapes = [k, 2 * k]
    .filter((b) => b < n)
    .flatMap((b) => [
      { type: "line", xref: "x", yref: "y", x0: b - 0.5, x1: b - 0.5, y0: -0.5, y1: n - 0.5, line },
      { type: "line", xref: "x", yref: "y", x0: -0.5, x1: n - 0.5, y0: b - 0.5, y1: b - 0.5, line },
    ]);
  return {
    data: [
      {
        type: "heatmap",
        x: labels,
        y: labels,
        z: matrix,
        // A correlation has a sign: blue for two terms that move opposite ways, red for two that move together,
        // and the color of the page for none.
        zmin: -1,
        zmax: 1,
        colorscale: divergingRamp(isDark(colours)),
        // The colors need their key now that they have a sign: the bar, marked at -1, 0 and +1.
        showscale: true,
        colorbar: { tickvals: [-1, 0, 1], ticktext: ["-1", "0", "+1"], len: 0.6, title: { text: "r" } },
        hovertemplate: "%{y} with %{x}: r = %{z:.2f}<extra></extra>",
      },
    ],
    layout: {
      xaxis: { type: "category", tickangle: -45, showgrid: false },
      yaxis: { type: "category", autorange: "reversed", showgrid: false },
      shapes,
      showlegend: false,
    },
  };
}

// ---------------------------------------------------------------- the best settings for the response's goal
/**
 * The best settings' marker on a response surface: a star with a white face and a dark edge, as the true values'
 * diamond, so it reads on every color of the surface, on a light page or a dark one.
 */
export const BEST_MARKER = { symbol: "star", size: 18, color: "#ffffff", line: { width: 1.5, color: "#1a1a1a" } };

/**
 * Mark the best settings on a response surface drawn over the factors ``pair``: a star at their coded settings,
 * which the surface's axes are in, drawn whole even at the edge of the plot. ``text`` is what hovering over it says.
 * The legend names it beside the runs, so a saved picture says what the star is. Returns the figure, the star its
 * last trace.
 */
export function markBest(figure, coded, pair, text) {
  figure.data.push({
    type: "scatter",
    mode: "markers",
    name: "Best settings",
    x: [coded[pair[0]]],
    y: [coded[pair[1]]],
    marker: BEST_MARKER,
    cliponaxis: false,
    hovertemplate: `${text}<extra></extra>`,
  });
  return figure;
}

/** How the chart of how tightly to hold each factor names its two moves, and what a pale bar is. */
export const MOVES = { down: "Lowered 5% of its range", up: "Raised 5% of its range" };
export const PALE = "Outside your ranges or limits";

/** The height of the chart of how tightly to hold each factor: two bars a factor, and the legend and the axis. */
export const sensitivityHeight = (n) => Math.max(200, 54 * n + 120);

/**
 * How tightly to hold each factor at the best settings: for each factor in the model, the change in the predicted
 * response when it alone is lowered, and when it is raised, by 5% of its range, the others held at their best
 * settings. The factor that moves the prediction most is at the top. A move that leaves the ranges or the limits is
 * drawn pale: those settings cannot be run, and the model is extrapolating there. ``words`` are the response's
 * {label, units}; each item of ``sensitivity`` is as bootstrap.best_settings gives it, with the factor's ``units``.
 */
export function sensitivityFigure(sensitivity, { label, units = "" }, colours = palette()) {
  const size = (s) => Math.max(Math.abs(s.down), Math.abs(s.up));
  const rows = sensitivity.filter((s) => s.in_model).sort((a, b) => size(b) - size(a));
  const names = rows.map((s) => s.name);
  const colour = { down: colours.warn, up: colours.accent };
  const step = (s) => `${inMark(String(Number(s.step.toPrecision(4))))}${s.units ? ` ${s.units}` : ""}`;
  const bars = (side) => ({
    type: "bar",
    orientation: "h",
    name: MOVES[side],
    x: rows.map((s) => s[side]),
    y: names,
    marker: { color: colour[side], opacity: rows.map((s) => (s[`${side}_runnable`] ? 1 : 0.3)), line: { width: 0 } },
    customdata: rows.map(
      (s) => `${side === "down" ? "lowered" : "raised"} ${step(s)}${s[`${side}_runnable`] ? "" : `, ${PALE.toLowerCase()}`}`,
    ),
    hovertemplate: `%{y} %{customdata}: %{x:+.3g}${units ? ` ${units}` : ""}<extra></extra>`,
  });
  const data = [bars("down"), bars("up")];
  if (rows.some((s) => !s.down_runnable || !s.up_runnable)) {
    // A key, not data: a scatter takes no place among the grouped bars, as a third bar trace would.
    data.push({
      type: "scatter",
      mode: "markers",
      name: PALE,
      x: [null],
      y: [null],
      marker: { symbol: "square", size: 12, color: colours.muted, opacity: 0.3 },
      hoverinfo: "skip",
    });
  }
  return {
    data,
    layout: {
      barmode: "group",
      bargap: 0.25,
      xaxis: { title: { text: `Change in ${withUnits(label, units)}` }, zeroline: true },
      yaxis: termAxis(names),
      legend: LEGEND_ABOVE,
      showlegend: true,
    },
    height: sensitivityHeight(rows.length),
  };
}

// ---------------------------------------------------------------- the settings that balance the responses
/** A color of the page's, ``#2c5f7c``, as an rgba with this opacity, for a shading that lets the lines through. */
export function withAlpha(colour, alpha) {
  const hex = String(colour).trim().replace(/^#/, "");
  const full = hex.length === 3 ? [...hex].map((c) => c + c).join("") : hex;
  if (!/^[0-9a-f]{6}$/i.test(full)) return colour;
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Each response's line on the overlay, in turn: a color of the page's and a dash, so a line reads without its color. */
export const RESPONSE_DASHES = ["solid", "dash", "dot", "dashdot", "longdash"];
export const responseColours = (colours) => [colours.accent, colours.warn, colours.ok, colours.error, colours.fg];

/** The star on the overlay at the balanced settings: the best settings' marker, which reads on every shading. */
export const BALANCED = "Balanced settings";

/** The star on a mixture's overlay, at the balanced blend. */
export const BALANCED_BLEND = "Balanced blend";

/** What the overlay's shading means, as its legend says it. */
export const SHADED = "Every response acceptable";
/** What the dots of the runs are, as a legend names them. */
export const RUNS_MADE = "Runs you made";
/** What the star of the chart of the settings that give the targets marks. */
export const FOUND = "Settings found";
/** What that star marks on a mixture's triangle, and the star of the triangle of a specification. */
export const FOUND_BLEND = "Blend found";
export const SUREST_BLEND = "Surest blend";

/** What the star of the chart of a specification marks: the settings its other factors are held at. */
export const WHAT_IF_SETTINGS = "What-if settings";
/** What the shading of that chart means. */
export const IN_WINDOWS = "Every response inside its window";

/** A response's window as that chart's legend names it: bounded below, above, or on both sides. */
export const windowName = (r) => boundaryName({ ...r, goal: r.high === null ? "maximize" : r.low === null ? "minimize" : "target" });

/** A line of equal chance on that chart, as its legend names it. */
export const chanceName = (chance) => `${Math.round(100 * chance)}% chance a new run meets every window`;

/** The dash of each line of equal chance, the surest last and solid. */
const CHANCE_DASHES = ["dot", "solid"];

/** A response's line on that chart, as the legend names it: the response at its target, in its units. */
export const targetName = (r) => `${r.label} at ${inMark(String(Number(Number(r.target).toPrecision(4))))}${r.units === "%" ? "%" : r.units ? ` ${r.units}` : ""}`;
export const GREYED = "Outside your limits";

/**
 * What a response's line on the overlay is, as the legend names it: the boundary of the results it accepts, in its
 * units. ``r`` is the response as bootstrap.balance gives it, its acceptable range from ``low`` to ``high``.
 */
export function boundaryName(r) {
  const at = (x) => `${inMark(String(Number(Number(x).toPrecision(4))))}${r.units === "%" ? "%" : r.units ? ` ${r.units}` : ""}`;
  if (r.goal === "maximize") return `${r.label}: ${at(r.low)} and above`;
  if (r.goal === "minimize") return `${r.label}: ${at(r.high)} and below`;
  return `${r.label}: ${at(r.low).replace(/%$/, "")} to ${at(r.high)}`;
}

/** Whether a response's acceptable boundary crosses the settings the overlay draws, so it has a line there. */
export function boundaryDrawn(surface) {
  const values = surface.z.flat();
  const [lo, hi] = [Math.min(...values), Math.max(...values)];
  return surface.levels.some((level) => level > lo && level < hi);
}

/**
 * The overlay of the responses' acceptable ranges over two factors, the others at the balanced settings: shaded where
 * every response is acceptable (a desirability above 0), each response's acceptable boundary a labeled line, grayed
 * where a limit on the settings rules the setting out, and a star at the balanced settings. ``overlay`` is
 * bootstrap.balance's, in coded units, ticked with the factors' own settings; ``responses`` are the reply's, for each
 * response's words and range; ``axes`` names each axis with its units. The settings that give a target draw the same
 * picture (bootstrap.target_settings): there each response has one line, along which it is predicted at its target,
 * ``named`` as the legend should have it; nothing is shaded (the overlay's ``acceptable`` is null); ``star`` says what
 * the star marks; and the overlay's ``runs`` are drawn as dots. A specification draws it too (bootstrap.specification):
 * its overlay's ``probability`` is the chance that a new run meets every window, drawn as a line for each of its
 * ``chances``.
 */
export function overlayFigure(overlay, responses, axes, colours = palette(), { shaded = SHADED, star = BALANCED, named = boundaryName } = {}) {
  const { grid } = overlay;
  const byName = Object.fromEntries(responses.map((r) => [r.name, r]));
  const lineColours = responseColours(colours);
  // A shading is a constraint on a mask of 1s and 0s. Plotly fills the side a constraint rules out, so each keeps what
  // is below 0.5 and fills the 1s. It draws only where the mask crosses 0.5, so each mask gets a border of 0s beyond
  // the axes, outside what is shown: a mask of 1s everywhere still crosses there, and is shaded whole.
  const step = grid.length > 1 ? grid[1] - grid[0] : 1;
  const padded = [grid[0] - step, ...grid, grid.at(-1) + step];
  const pad = (z) => [Array(padded.length).fill(0), ...z.map((row) => [0, ...row, 0]), Array(padded.length).fill(0)];
  const region = (z, fill, name) => ({
    type: "contour",
    x: padded,
    y: padded,
    z: pad(z),
    name,
    showscale: false,
    showlegend: false,
    hoverinfo: "skip",
    contours: { type: "constraint", operation: "<", value: 0.5 },
    fillcolor: fill,
    line: { width: 0 },
  });
  const data = overlay.acceptable ? [region(overlay.acceptable, withAlpha(colours.accent, 0.22), shaded)] : [];
  if (overlay.runnable) data.push(region(overlay.runnable.map((row) => row.map((v) => 1 - v)), withAlpha(colours.muted, 0.45), GREYED));
  overlay.responses.forEach((surface, i) => {
    const r = byName[surface.name];
    const colour = lineColours[i % lineColours.length];
    const dash = RESPONSE_DASHES[i % RESPONSE_DASHES.length];
    // One level is drawn as the first of two, the second beyond every value, as a contour of start and end alike is not.
    const values = surface.z.flat();
    const beyond = Math.max(...values) - Math.min(...values) + 1;
    const [low, high = low] = surface.levels;
    data.push({
      type: "contour",
      x: grid,
      y: grid,
      z: surface.z,
      name: named(r),
      showscale: false,
      showlegend: false,
      autocontour: false,
      contours: {
        coloring: "none",
        start: low,
        end: high > low ? high : low + beyond,
        size: high > low ? high - low : beyond,
        showlabels: true,
        labelformat: ".4~g",
        labelfont: { size: 11, color: colour },
      },
      line: { color: colour, width: 2.5, dash },
      hovertemplate: `${r.label}: %{z:.4g}${r.units ? ` ${r.units}` : ""}<extra></extra>`,
    });
  });
  // The lines of equal chance that a new run meets a specification, where the overlay has that chance: each line that
  // crosses the settings drawn, in the page's own color, the surest solid.
  const chanced = (overlay.probability?.flat() ?? []).filter((v) => v !== null);
  const chances = (overlay.chances ?? []).filter((chance) => chanced.some((v) => v >= chance) && chanced.some((v) => v < chance));
  chances.forEach((chance, i) => {
    data.push({
      type: "contour",
      x: grid,
      y: grid,
      z: overlay.probability,
      name: chanceName(chance),
      showscale: false,
      showlegend: false,
      autocontour: false,
      // One level is drawn as the first of two, the second beyond any chance.
      // Only the surest line is labeled: the line of an even chance lies on a window's own end, which has its label.
      contours: { coloring: "none", start: chance, end: chance + 2, size: 2, showlabels: i === chances.length - 1, labelformat: ".0%", labelfont: { size: 11, color: colours.fg } },
      line: { color: colours.fg, width: 2, dash: CHANCE_DASHES[CHANCE_DASHES.length - chances.length + i] },
      hovertemplate: "Chance a new run meets every window: %{z:.0%}<extra></extra>",
    });
  });
  data.push(
    ...(overlay.acceptable
      ? [{ type: "scatter", mode: "markers", name: shaded, x: [null], y: [null], marker: { symbol: "square", size: 12, color: withAlpha(colours.accent, 0.35) }, hoverinfo: "skip" }]
      : []),
    ...(overlay.runnable
      ? [{ type: "scatter", mode: "markers", name: GREYED, x: [null], y: [null], marker: { symbol: "square", size: 12, color: withAlpha(colours.muted, 0.55) }, hoverinfo: "skip" }]
      : []),
    // A boundary that misses the settings drawn has no line, so no key: the caption says why.
    ...overlay.responses.flatMap((surface, i) =>
      boundaryDrawn(surface) ? [legendKey(named(byName[surface.name]), lineColours[i % lineColours.length], RESPONSE_DASHES[i % RESPONSE_DASHES.length])] : [],
    ),
    ...chances.map((chance, i) => legendKey(chanceName(chance), colours.fg, CHANCE_DASHES[CHANCE_DASHES.length - chances.length + i])),
    // The runs the models are fitted to, where the overlay has them: each place over the two factors, once.
    ...(overlay.runs?.length
      ? [
          {
            type: "scatter",
            mode: "markers",
            name: RUNS_MADE,
            x: overlay.runs.map(([x]) => x),
            y: overlay.runs.map(([, y]) => y),
            marker: { color: colours.fg, size: 7 },
            cliponaxis: false,
            hoverinfo: "skip",
          },
        ]
      : []),
    {
      type: "scatter",
      mode: "markers",
      name: star,
      x: [overlay.at[0]],
      y: [overlay.at[1]],
      marker: BEST_MARKER,
      cliponaxis: false,
      hovertemplate: `${star}<extra></extra>`,
    },
  );
  const axis = (name) => ({
    title: { text: axes[name] ?? name },
    range: [-1, 1],
    showgrid: false,
    zeroline: false,
    ...(overlay.ticks?.[name] ?? {}),
  });
  return {
    data,
    layout: {
      xaxis: axis(overlay.x),
      yaxis: { ...axis(overlay.y), scaleanchor: "x" },
      legend: LEGEND_ABOVE,
      showlegend: true,
      margin: { t: 8 },
    },
    height: 420 + 22 * Math.ceil((overlay.responses.length + 1 + (overlay.acceptable ? 1 : 0) + (overlay.runs?.length ? 1 : 0) + chances.length) / 2),
  };
}

/**
 * The overlay of the responses' acceptable ranges over the triangle of a mixture's three components: the blends where
 * every response is acceptable shaded, each response's acceptable boundary a line in its color and dash, and a star
 * at the balanced blend. ``overlay`` is bootstrap.balance's for a mixture: its grid of blends, each response's
 * prediction there and its boundary as segments of line; ``responses`` are the reply's, for each response's words.
 *
 * The triangle of a target and of a specification is drawn the same way (bootstrap._target_blend and
 * _window_triangle): ``shaded``, ``star`` and ``named`` say what the shading, the star and a response's line are.
 * Nothing is shaded without ``overlay.acceptable``, and no star is drawn without ``overlay.at``. ``overlay.chances``
 * adds a line for each chance that a new run meets a specification, and ``overlay.runs`` the blends the runs were made at.
 */
export function blendOverlayFigure(overlay, responses, colours = palette(), { shaded = SHADED, star = BALANCED_BLEND, named = boundaryName } = {}) {
  const [a, b, c] = overlay.components;
  const byName = Object.fromEntries(responses.map((r) => [r.name, r]));
  const lineColours = responseColours(colours);
  const kept = (values) => values.filter((_, k) => overlay.acceptable[k]);
  const at = `${a} %{a:.3f}<br>${b} %{b:.3f}<br>${c} %{c:.3f}`;
  const data = overlay.acceptable
    ? [
        {
          type: "scatterternary",
          mode: "markers",
          name: shaded,
          a: kept(overlay.a),
          b: kept(overlay.b),
          c: kept(overlay.c),
          marker: { symbol: "circle", size: 7, color: withAlpha(colours.accent, 0.35), line: { width: 0 } },
          hoverinfo: "skip",
        },
      ]
    : [];
  overlay.responses.forEach((surface, i) => {
    const r = byName[surface.name];
    const line = { color: lineColours[i % lineColours.length], width: 2.5, dash: RESPONSE_DASHES[i % RESPONSE_DASHES.length] };
    // A boundary that misses the blends drawn has no line, so no key: the caption says why.
    surface.lines.forEach((segments, j) => {
      data.push({
        type: "scatterternary",
        mode: "lines",
        name: named(r),
        legendgroup: surface.name,
        showlegend: j === 0 && boundaryDrawn(surface),
        a: segments.a,
        b: segments.b,
        c: segments.c,
        line,
        hoverinfo: "skip",
      });
    });
  });
  // The lines of equal chance that a new run meets a specification: each that crosses the blends drawn, the surest solid.
  const chances = (overlay.chances ?? []).filter((line) => line.a.some((v) => v !== null));
  chances.forEach(({ chance, ...segments }, i) => {
    const line = { color: colours.fg, width: 2, dash: CHANCE_DASHES[CHANCE_DASHES.length - chances.length + i] };
    data.push({ type: "scatterternary", mode: "lines", name: chanceName(chance), ...segments, line, hoverinfo: "skip" });
  });
  const runs = overlay.runs ?? [];
  if (runs.length) {
    const of = (k) => runs.map((blend) => blend[k]);
    data.push({ type: "scatterternary", mode: "markers", name: RUNS_MADE, a: of(0), b: of(1), c: of(2), marker: { color: colours.fg, size: 7 }, cliponaxis: false, hoverinfo: "skip" });
  }
  if (overlay.at) {
    data.push({
      type: "scatterternary",
      mode: "markers",
      name: star,
      a: [overlay.at[0]],
      b: [overlay.at[1]],
      c: [overlay.at[2]],
      marker: BEST_MARKER,
      cliponaxis: false,
      hovertemplate: `${star}<br>${at}<extra></extra>`,
    });
  }
  const axis = (title) => ({
    title: { text: title, font: { size: 13 } },
    min: 0,
    linecolor: colours.muted,
    gridcolor: colours.line,
    tickfont: { color: colours.muted, size: 10 },
  });
  return {
    data,
    layout: {
      ternary: { sum: overlay.sum ?? 1, bgcolor: "rgba(0,0,0,0)", aaxis: axis(a), baxis: axis(b), caxis: axis(c) },
      legend: { ...LEGEND_ABOVE, y: 1.09 }, // clear of the name of the component at the top corner
      showlegend: true,
      margin: { l: 36, r: 36, t: 48, b: 36 },
    },
    height: 440 + 22 * Math.ceil((overlay.responses.length + 2 + chances.length + (runs.length ? 1 : 0)) / 2),
  };
}

// ---------------------------------------------------------------- the trade-offs between the responses
/** What each mark of the trade-off chart is, as its legend names it. */
export const TRADE_MARKS = {
  tried: "Settings tried",
  far: "Tried, far from your runs",
  front: "Best trade-off",
  runs: RUNS_MADE,
  chosen: "Settings chosen",
  nearly: "Nearly as good",
};

/** What an axis says of a response with a goal: its name and units, and which way is better. */
export function goalAxis(response) {
  const better = { maximize: "more is better", minimize: "less is better" }[response.goal] ?? `nearer ${response.target} is better`;
  return `${withUnits(response.label, response.units)}: ${better}`;
}

/**
 * The trade-off between two responses, ``across`` and ``up`` (each a response of the balance: its ``name``,
 * ``label``, ``units``, ``goal`` and ``target``). ``tried`` holds, for each candidate setting kept, its place among
 * the candidates (``at``), its two predictions, whether it is far from the runs and the words of its settings; a
 * candidate is a point, paler when it is far from the runs, and colored by ``colour`` (its ``label``, ``units`` and a
 * value for each candidate kept) when one is given. ``front`` is the best trade-off among them, as their places in
 * ``tried``. ``runs`` are the runs made, each with its number and its two results; ``balanced`` and ``chosen`` the
 * two predictions at the balanced settings and at the settings the reader chose (with ``spread``, half of each
 * prediction interval, when the models give one); ``nearly`` the alternatives nearly as good.
 */
export function tradeOffFigure({ across, up, tried, front, colour = null, runs = [], balanced, chosen = null, nearly = [] }, colours = palette()) {
  const cloud = (far) => {
    const kept = tried.filter((one) => Boolean(one.far) === far);
    const tint = colour
      ? { color: kept.map((one) => colour.values[one.at]), colorscale: rampFor(colours), cmin: colour.least, cmax: colour.most }
      : { color: colours.muted };
    return {
      type: "scatter",
      mode: "markers",
      name: far ? TRADE_MARKS.far : TRADE_MARKS.tried,
      meta: "tried",
      x: kept.map((one) => one.across),
      y: kept.map((one) => one.up),
      customdata: kept.map((one) => one.at),
      text: kept.map((one) => one.words),
      marker: {
        ...tint,
        size: 6,
        opacity: far ? 0.22 : 0.6,
        ...(colour && !far ? { showscale: true, colorbar: { title: { text: withUnits(colour.label, colour.units) } } } : {}),
      },
      hovertemplate: `%{text}<br>${across.label}: %{x:.4g}<br>${up.label}: %{y:.4g}<extra></extra>`,
    };
  };
  const point = (name, at, marker, more = {}) => ({
    type: "scatter",
    mode: "markers",
    name,
    x: at.map((one) => one.across),
    y: at.map((one) => one.up),
    marker,
    hovertemplate: `${name}<br>${across.label}: %{x:.4g}<br>${up.label}: %{y:.4g}<extra></extra>`,
    ...more,
  });
  const spread = (half) => (half === null || half === undefined ? { visible: false } : { type: "data", array: [half], color: colours.fg, thickness: 1.5, width: 5 });
  const data = [cloud(true), cloud(false)].filter((trace) => trace.x.length);
  // The line is joined from left to right: a response with a target is as good on either side of it, so the best
  // settings in order of how good they are would cross the target and come back.
  const joined = [...front].sort((a, b) => tried[a].across - tried[b].across);
  data.push({
    type: "scatter",
    mode: "lines",
    name: TRADE_MARKS.front,
    x: joined.map((i) => tried[i].across),
    y: joined.map((i) => tried[i].up),
    line: { color: colours.accent, width: 2.5 },
    hoverinfo: "skip",
  });
  if (runs.length) {
    data.push({
      ...point(TRADE_MARKS.runs, runs, { color: colours.fg, size: 7 }),
      mode: "markers+text",
      meta: "runs", // each point is a run, named in its customdata: marked with the run on every other chart
      customdata: runs.map((run) => [run.run]),
      text: runs.map((run) => String(run.run)),
      textposition: "top center",
      textfont: { size: 10, color: colours.fg },
      hovertemplate: `Run %{customdata[0]}<br>${across.label}: %{x:.4g}<br>${up.label}: %{y:.4g}<extra></extra>`,
    });
  }
  if (nearly.length) data.push(point(TRADE_MARKS.nearly, nearly, { ...BEST_MARKER, size: 13, symbol: "star-open", color: colours.fg }));
  if (balanced) data.push(point(BALANCED, [balanced], BEST_MARKER)); // none when the chart is at other levels
  if (chosen) {
    const marker = { ...TRUE_MARKER, color: colours.accent };
    data.push(point(TRADE_MARKS.chosen, [chosen], marker, { error_x: spread(chosen.spread?.across), error_y: spread(chosen.spread?.up) }));
  }
  return {
    data,
    layout: {
      xaxis: { title: { text: goalAxis(across) } },
      yaxis: { title: { text: goalAxis(up) } },
      legend: LEGEND_ABOVE,
      showlegend: true,
      hovermode: "closest",
    },
    height: 440,
  };
}

// ---------------------------------------------------------------- a curve each run gives
/** What the curve chart's legend calls each line, and the band it shades. */
export const CURVE_LINES = {
  curve: "Predicted curve",
  // Read when a chart is drawn, so each band is named at the study's own level.
  get pointwise() {
    return `${confidencePercent()} band at each point`;
  },
  get simultaneous() {
    return `${confidencePercent()} band over the whole curve`;
  },
  target: "Target",
};

/** The names of what the what-if map marks, as its legend lists them. */
export const MAP_MARKS = { set: "The What-if row", best: "The best settings", beyond: "Beyond the runs" };

/**
 * The what-if map: a response's fitted surface over two factors, the others where the dials have them
 * (best.js surfaceOf gives ``surface``). It fades where the settings lie beyond the runs, marks where the dials
 * are (``at``, the two factors' settings) and the best settings (``best``, or null when they are not known). The
 * page takes a drag on it, so Plotly's own drag is off. ``words`` is the response's ``label`` and ``units``, and
 * ``axes`` the two factors, each its ``name`` and ``units``.
 */
export function mapFigure(surface, { label, units = "", axes, at, best = null }, colours = palette()) {
  const veil = withAlpha(isDark(colours) ? "#141517" : "#ffffff", 0.62);
  const faded = surface.beyond.some((row) => row.some(Boolean));
  // A mark at an end of a range is drawn whole, over the axis: the best settings are often in a corner.
  const mark = (name, [x, y], marker) => ({ type: "scatter", mode: "markers", name, x: [x], y: [y], marker, cliponaxis: false, hovertemplate: `${name}<extra></extra>` });
  const data = [
    {
      type: "contour",
      x: surface.x,
      y: surface.y,
      z: surface.z,
      name: label,
      colorscale: SURFACE,
      showscale: false,
      showlegend: false,
      contours: { coloring: "heatmap", showlabels: true, labelformat: ".4~g" },
      line: { width: 0.75, color: withAlpha(colours.fg, 0.55) },
      hovertemplate: `${label}: %{z:.4g}${units ? ` ${units}` : ""}<extra></extra>`,
    },
    ...(faded
      ? [
          { type: "heatmap", x: surface.x, y: surface.y, z: surface.beyond, zmin: 0, zmax: 1, colorscale: [[0, "rgba(0,0,0,0)"], [1, veil]], showscale: false, hoverinfo: "skip", meta: "beyond" }, // prettier-ignore
          { type: "scatter", mode: "markers", name: MAP_MARKS.beyond, x: [null], y: [null], marker: { symbol: "square", size: 12, color: veil, line: { width: 1, color: colours.line } }, hoverinfo: "skip" }, // prettier-ignore
        ]
      : []),
    ...(best ? [mark(MAP_MARKS.best, best, BEST_MARKER)] : []),
    mark(MAP_MARKS.set, at, { symbol: "circle", size: 14, color: colours.panel, line: { width: 2.5, color: colours.fg } }),
  ];
  const axis = (one, values) => ({ title: { text: withUnits(one.name, one.units) }, range: [values[0], values.at(-1)], fixedrange: true });
  return {
    data,
    layout: { xaxis: axis(axes[0], surface.x), yaxis: axis(axes[1], surface.y), dragmode: false, legend: LEGEND_ABOVE, showlegend: true },
  };
}

/** The color of a campaign's round on its charts: Okabe and Ito's, in turn. */
const roundColour = (round) => COMPONENT_COLOURS[(round - 1) % COMPONENT_COLOURS.length];

/** What a campaign's charts call the line of the best result so far, and a round's own range. */
export const CAMPAIGN_MARKS = { best: "Best so far", target: "Target", range: "its ranges" };

/**
 * How a campaign's runs are listed: in the order they were made, or, with a round whose order is not known (logic.js
 * orderUnknown), round by round only.
 */
export const campaignOrder = (unordered) => (unordered ? "round by round" : "in the order they were made");

/**
 * Every run of a campaign in the order they were made (campaign.js campaignRuns): a mark each, colored by its
 * round, with the best result so far as a stepped line (campaign.js bestSoFar gives ``best``; nulls draw none) and
 * the target as a level line when the goal is one. ``words`` is the response's ``label`` and ``units``, with its
 * ``goal`` and ``target``. ``unordered`` says that the order of some round is not known: a best so far would then
 * depend on an order nobody knows, and is not drawn.
 */
export function campaignRunsFigure(runs, best, { label, units = "", goal = "", target = null, unordered = false }, colours = palette()) {
  const place = runs.map((_, i) => i + 1);
  const rounds = [...new Set(runs.map((run) => run.round))];
  const data = rounds.map((round) => {
    const mine = runs.map((run, i) => (run.round === round ? i : -1)).filter((i) => i >= 0);
    return {
      type: "scatter",
      mode: "markers",
      name: `Round ${round}`,
      x: mine.map((i) => place[i]),
      y: mine.map((i) => runs[i].value),
      customdata: mine.map((i) => runs[i].run + 1),
      marker: { size: 9, color: roundColour(round), line: { width: 1, color: colours.panel } },
      hovertemplate: `Round ${round}, run %{customdata}<br>${label}: %{y:.4g}${units ? ` ${units}` : ""}<extra></extra>`,
    };
  });
  if (!unordered && best.some((value) => value !== null)) {
    data.push({ type: "scatter", mode: "lines", name: CAMPAIGN_MARKS.best, x: place, y: best, line: { shape: "hv", width: 2, color: colours.fg }, hoverinfo: "skip" });
  }
  const aimed = goal === "target" && Number.isFinite(Number(target)) && target !== "" && target !== null;
  if (aimed && runs.length) {
    const level = Number(target);
    data.push({ type: "scatter", mode: "lines", name: CAMPAIGN_MARKS.target, x: [0.5, runs.length + 0.5], y: [level, level], line: { width: 1.5, dash: "dash", color: colours.muted }, hoverinfo: "skip" }); // prettier-ignore
  }
  return {
    data,
    layout: {
      xaxis: { title: { text: `Runs, ${campaignOrder(unordered)}` }, range: [0.5, runs.length + 0.5], dtick: Math.max(1, Math.ceil(runs.length / 12)), tick0: 1 },
      yaxis: { title: { text: withUnits(label, units) } },
      legend: LEGEND_ABOVE,
      showlegend: true,
    },
  };
}

/**
 * The map of a campaign over two factors: every run of every round where it was made, colored by its round, and
 * each round's model as contours inside that round's own ranges and nowhere else. ``rounds`` holds, for each round
 * drawn, its ``round``, the runs' places ``x`` and ``y``, and its ``surface`` over its own ranges (best.js
 * surfaceOf: ``x``, ``y`` and ``z``), or null for a round with no model to draw. A box marks each round's ranges.
 * ``words`` is the response's ``label`` and ``units``, and ``axes`` the two factors, each its ``name`` and ``units``.
 */
export function campaignMapFigure(rounds, { label, units = "", axes }, colours = palette()) {
  const drawn = rounds.filter((one) => one.surface);
  const every = drawn.flatMap((one) => one.surface.z.flat());
  const [least, most] = [Math.min(...every), Math.max(...every)];
  const surfaces = drawn.map((one, i) => ({
    type: "contour",
    x: one.surface.x,
    y: one.surface.y,
    z: one.surface.z,
    name: `Round ${one.round}: ${label}`,
    meta: { round: one.round },
    colorscale: SURFACE,
    zmin: least, // one scale for every round, so a color is one value of the response wherever it is
    zmax: most,
    showscale: i === 0,
    colorbar: { title: { text: withUnits(label, units), side: "right" }, thickness: 12, len: 0.8 },
    showlegend: false,
    contours: { coloring: "heatmap", showlabels: true, labelformat: ".4~g" },
    line: { width: 0.75, color: withAlpha(colours.fg, 0.55) },
    hovertemplate: `Round ${one.round}, ${label}: %{z:.4g}${units ? ` ${units}` : ""}<extra></extra>`,
  }));
  const runs = rounds.map((one) => ({
    type: "scatter",
    mode: "markers",
    name: `Round ${one.round}`,
    x: one.x,
    y: one.y,
    cliponaxis: false,
    marker: { size: 9, color: roundColour(one.round), line: { width: 1.5, color: colours.panel } },
    hovertemplate: `Round ${one.round}<br>${axes[0].name}: %{x:.4g}<br>${axes[1].name}: %{y:.4g}<extra></extra>`,
  }));
  // Each round's ranges as a box in its color: where its model is drawn, and where it says nothing.
  const shapes = drawn.map((one) => ({
    type: "rect",
    x0: one.surface.x[0],
    x1: one.surface.x.at(-1),
    y0: one.surface.y[0],
    y1: one.surface.y.at(-1),
    line: { width: 2, color: roundColour(one.round) },
    fillcolor: "rgba(0,0,0,0)",
    layer: "above",
  }));
  const axis = (one) => ({ title: { text: withUnits(one.name, one.units) } });
  return { data: [...surfaces, ...runs], layout: { xaxis: axis(axes[0]), yaxis: axis(axes[1]), shapes, legend: LEGEND_ABOVE, showlegend: true } };
}

/**
 * A curve predicted at the what-if panel's settings (best.js curveAt), over the ``points`` along it: the curve, the
 * band at each point shaded, at the study's level, and the band over the whole curve dashed. ``words`` holds the curve's label and
 * units and the points' (``along``, ``alongUnits``). A ``target`` the reader gave, ``{points, values}``, is dotted,
 * with a gap where it has no value.
 */
export function curveFigure(points, predicted, words, target = null, colours = palette()) {
  const { label = "Curve", units = "", along = "Along the curve", alongUnits = "" } = words;
  const shade = withAlpha(colours.accent, 0.22);
  const line = (name, x, y, style, more = {}) => ({ type: "scatter", mode: "lines", name, x, y, line: style, hoverinfo: "skip", ...more });
  const edge = { color: colours.accent, width: 1, dash: "dash" };
  const data = [
    line(CURVE_LINES.pointwise, points, predicted.pointwise[0], { width: 0, color: shade }, { showlegend: false }),
    line(CURVE_LINES.pointwise, points, predicted.pointwise[1], { width: 0, color: shade }, { fill: "tonexty", fillcolor: shade }),
    line(CURVE_LINES.simultaneous, points, predicted.simultaneous[0], edge, { legendgroup: "whole" }),
    line(CURVE_LINES.simultaneous, points, predicted.simultaneous[1], edge, { legendgroup: "whole", showlegend: false }),
    {
      ...line(CURVE_LINES.curve, points, predicted.curve, { color: colours.accent, width: 2.5 }),
      hoverinfo: undefined,
      hovertemplate: "%{x:.4g}: %{y:.4g}<extra></extra>",
    },
  ];
  if (target) data.push(line(CURVE_LINES.target, target.points, target.values, { color: colours.fg, width: 2, dash: "dot" }, { connectgaps: false }));
  return {
    data,
    layout: {
      xaxis: { title: { text: withUnits(along, alongUnits) } },
      yaxis: { title: { text: withUnits(label, units) } },
      legend: LEGEND_ABOVE,
      showlegend: true,
    },
  };
}
