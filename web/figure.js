// web/figure.js: a figure in a window of its own, over the page, to look at closely: as large as the window allows,
// in a shape the reader chooses, with Plotly's buttons to zoom and turn it, and saved as an image in that shape.
// charts.js loads this module once a first chart is drawn and the browser is idle, so the page's start waits for none of it.

import { DARK, LIGHT, chartImage, draw, erase, figureOf, figuresBeside, wordsOf } from "./charts.js";
import { closeOnBackdrop } from "./dialogs.js";

/** The shapes a figure can be given at a press, each as its width over its height; "Fill" takes all the room there is. */
export const SHAPES = { Fill: null, "16:9": 16 / 9, "4:3": 4 / 3, "1:1": 1 };

/** The shape a figure opens in: near the one the library itself draws its figures in, 700 by 500. */
export const FIRST_SHAPE = "4:3";

/** The smallest a figure is drawn, in pixels, and how far one press of an arrow key resizes it. */
export const SMALLEST = { width: 240, height: 200 };
const STEP = 24;

/** The width a saved image is drawn at, in CSS pixels, as a report's charts are; and how many times that for print. */
const SAVED_WIDTH = 720;
const SAVED_SCALE = 3;

/** The largest box of ``ratio`` (width over height) that fits in ``room``; all of the room for no ratio. */
export function fitted(ratio, room) {
  if (!ratio) return { ...room };
  const width = Math.min(room.width, room.height * ratio);
  return { width: Math.round(width), height: Math.round(width / ratio) };
}

/** ``size`` kept no smaller than a figure can be read at, and no larger than ``room``. */
export function within(size, room) {
  const keep = (side) => Math.round(Math.max(Math.min(SMALLEST[side], room[side]), Math.min(size[side], room[side])));
  return { width: keep("width"), height: keep("height") };
}

/** A file's name for a figure, from its title: "Predictions at the corners" gives predictions-at-the-corners.png. */
export function fileName(title, format) {
  const stem = title
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  return `${stem || "figure"}.${format}`;
}

/** The file a data URL holds: Plotly gives a PNG in base64, and an SVG as text. */
export function blobOf(dataUrl) {
  const [head, body] = [dataUrl.slice(5, dataUrl.indexOf(",")), dataUrl.slice(dataUrl.indexOf(",") + 1)];
  const type = head.split(";")[0];
  if (!head.endsWith(";base64")) return new Blob([decodeURIComponent(body)], { type });
  return new Blob([Uint8Array.from(atob(body), (letter) => letter.charCodeAt(0))], { type });
}

const MARKUP = `
  <div class="sheet__head">
    <h2 id="figure-title"></h2>
    <span class="figure__steps">
      <button type="button" class="link" data-do="before" aria-label="The figure before this one">‹</button>
      <span class="hint" data-part="place"></span>
      <button type="button" class="link" data-do="after" aria-label="The figure after this one">›</button>
    </span>
    <button type="button" class="link" data-do="close" aria-label="Close this figure">✕</button>
  </div>
  <div class="figure__tools">
    <span class="views" role="group" aria-label="The figure's shape">
      ${Object.keys(SHAPES)
        .map((name) => `<button type="button" data-shape="${name}" aria-pressed="false">${name}</button>`)
        .join("")}
    </span>
    <span class="figure__saves">
      <button type="button" class="link" data-do="png" aria-label="Save image, as a PNG file">Save image</button>
      <button type="button" class="link" data-do="svg" aria-label="Save as vector, an SVG file">Save as vector</button>
      <button type="button" class="link" data-do="copy" aria-label="Copy the image">Copy</button>
      <label class="figure__dark"><input type="checkbox" data-part="dark"> Dark background</label>
    </span>
    <span class="hint" role="status"></span>
  </div>
  <div class="figure__frame">
    <div class="plot" role="img"></div>
    <button type="button" class="figure__grip" aria-label="Resize the figure: drag this corner, or press the arrow keys"></button>
  </div>
  <p class="hint figure__caption"></p>
  <details class="python">
    <summary>Show Python code<span class="python__for"> for this</span><span class="visually-hidden">: the figure</span></summary>
    <p class="hint">The process-improve code that draws this figure, after the code of the analysis it draws:
      copy it and it runs as it is. The page then puts the axes in your own units and its own colors.</p>
    <pre><code></code></pre>
    <button type="button" class="link" data-do="code">Copy the code</button>
  </details>`;

let dialog = null;
let opened = null; // what the window shows: {title, size}
let shape = FIRST_SHAPE; // the shape last chosen, which the next figure opens in; null once one is resized by hand
let chosen = null; // the size last dragged to, when ``shape`` is null

/** Where the shape a reader last gave a figure is kept, so the next visit's figures open in it. */
export const SHAPE_KEY = "factorial-figure-shape";

/** The shape kept, as ``{shape, chosen}``: a name of SHAPES, or a size dragged to. The first shape for none, or one unread. */
export function keptShape(text) {
  try {
    const kept = JSON.parse(text);
    if (kept in SHAPES) return { shape: kept, chosen: null };
    if (kept.width > 0 && kept.height > 0) return { shape: null, chosen: { width: kept.width, height: kept.height } };
  } catch {
    /* nothing kept, or not as this page keeps it */
  }
  return { shape: FIRST_SHAPE, chosen: null };
}

/** Keep the shape for the next visit; a browser that refuses storage keeps it for this one. */
function keepShape() {
  try {
    localStorage.setItem(SHAPE_KEY, JSON.stringify(shape ?? chosen));
  } catch {
    /* storage refused */
  }
}

const part = (selector) => dialog.querySelector(selector);

/**
 * The room a figure has in the window: the window's width inside its edges, and the height the figure has now
 * with what the window can still grow by, up to the browser's own height (style.css).
 */
function room() {
  const frame = part(".figure__frame");
  const edge = getComputedStyle(dialog);
  const inside = dialog.clientWidth - parseFloat(edge.paddingLeft) - parseFloat(edge.paddingRight);
  const borders = dialog.offsetHeight - dialog.clientHeight;
  const spare = parseFloat(edge.maxHeight) - borders - dialog.scrollHeight;
  return {
    width: Math.floor(inside - (frame.offsetWidth - frame.clientWidth)),
    height: Math.floor(frame.clientHeight + spare),
  };
}

/** Give the figure a size, within the room there is: the chart inside is drawn again to fit, by charts.js. */
function resize(size) {
  opened.size = within(size, room());
  Object.assign(part(".figure__frame").style, { width: `${opened.size.width}px`, height: `${opened.size.height}px` });
  for (const button of dialog.querySelectorAll("[data-shape]")) button.setAttribute("aria-pressed", String(button.dataset.shape === shape));
}

/** Give the figure the shape last chosen, as large as the room allows; or the size last dragged to. */
const reshape = () => resize(shape ? fitted(SHAPES[shape], room()) : chosen);

/** Resize by hand: the figure keeps that size, and no named shape. */
function drag(size) {
  shape = null;
  chosen = size;
  resize(size);
  chosen = opened.size;
}

/** Show the figure ``by`` places on from this one, among those the reader can see beside it: round to the first. */
function step(by) {
  const beside = figuresBeside(opened.source);
  const at = beside.indexOf(opened.source);
  if (beside.length > 1) show(beside[(Math.max(at, 0) + by + beside.length) % beside.length]);
}

const say = (text) => (part("[role=status]").textContent = text);

/** The figure as a file, in the shape the window shows it, with its title: on white in the light theme, or dark. */
async function image(format) {
  const { width, height } = opened.size;
  const tall = Math.round((SAVED_WIDTH * height) / width);
  const colours = part("[data-part=dark]").checked ? DARK : LIGHT;
  const how = { height: tall, title: opened.title, format, scale: SAVED_SCALE, colours };
  return blobOf(await chartImage(part(".plot"), SAVED_WIDTH, how));
}

async function save(format) {
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(await image(format));
  anchor.download = fileName(opened.title, format);
  dialog.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 10_000);
  say(`Saved as ${anchor.download}.`);
}

async function copyImage() {
  try {
    // Safari takes the image only as a promise, made while the press is being handled.
    await navigator.clipboard.write([new ClipboardItem({ "image/png": image("png") })]);
    say("Copied: paste it into a slide or a document.");
  } catch {
    say("The browser would not copy the image: save it instead.");
  }
}

async function copyCode() {
  const code = part("code");
  try {
    await navigator.clipboard.writeText(code.textContent);
    say("Code copied: paste it into a script or a notebook.");
  } catch {
    getSelection().selectAllChildren(code); // for the reader to copy from the keyboard
    say("Selected: copy it with Ctrl+C or ⌘C.");
  }
}

const DOES = {
  close: () => dialog.close(),
  before: () => step(-1),
  after: () => step(1),
  png: () => save("png"),
  svg: () => save("svg"),
  copy: copyImage,
  code: copyCode,
};

/** The corner that resizes the figure: dragged with a mouse, a finger or a pen, or moved with the arrow keys. */
function installGrip(grip) {
  let from = null;
  grip.addEventListener("pointerdown", (event) => {
    from = { x: event.clientX, y: event.clientY, ...opened.size };
    grip.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  grip.addEventListener("pointermove", (event) => {
    // The window stays in the middle of the screen, so its corner moves half as far as the figure grows.
    if (from) drag({ width: from.width + 2 * (event.clientX - from.x), height: from.height + 2 * (event.clientY - from.y) });
  });
  for (const end of ["pointerup", "pointercancel"]) {
    grip.addEventListener(end, () => {
      if (from) keepShape();
      from = null;
    });
  }
  const KEYS = { ArrowRight: [STEP, 0], ArrowLeft: [-STEP, 0], ArrowDown: [0, STEP], ArrowUp: [0, -STEP] };
  grip.addEventListener("keydown", (event) => {
    const [wider, taller] = KEYS[event.key] ?? [];
    if (wider === undefined) return;
    event.preventDefault();
    event.stopPropagation(); // the arrows resize here: on the rest of the window they step through the figures
    drag({ width: opened.size.width + wider, height: opened.size.height + taller });
    keepShape();
  });
}

function build() {
  dialog = document.createElement("dialog");
  dialog.className = "sheet figure";
  dialog.setAttribute("aria-labelledby", "figure-title");
  dialog.innerHTML = MARKUP;
  document.body.append(dialog);
  closeOnBackdrop(dialog);
  installGrip(part(".figure__grip"));
  dialog.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button?.dataset.shape) {
      shape = button.dataset.shape;
      keepShape();
      reshape();
    } else if (button?.dataset.do) {
      DOES[button.dataset.do]();
    }
  });
  // The arrow keys step through the figures, except where they have work of their own: in the code, which they scroll.
  dialog.addEventListener("keydown", (event) => {
    const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (by && !event.target.closest("pre, input, select, textarea")) step(by);
  });
  // The chart is taken down with the window: a browser keeps only so many charts in three dimensions at once.
  dialog.addEventListener("close", () => erase(part(".plot")));
  window.addEventListener("resize", () => dialog.open && reshape());
  part("[data-do=copy]").hidden = !(window.ClipboardItem && navigator.clipboard?.write);
  let kept = null;
  try {
    kept = localStorage.getItem(SHAPE_KEY);
  } catch {
    /* storage refused */
  }
  ({ shape, chosen } = keptShape(kept));
}

/** Show the chart drawn in ``div`` in the window, in place of the one it shows: its words, its code and its figure. */
async function show(div) {
  const shown = figureOf(div);
  if (!shown) return;
  const { title, caption } = wordsOf(div);
  const beside = figuresBeside(div);
  opened = { title, source: div };
  part("#figure-title").textContent = title;
  part(".figure__caption").textContent = caption;
  part(".plot").setAttribute("aria-label", title);
  part(".figure__steps").hidden = beside.length < 2;
  part("[data-part=place]").textContent = `${beside.indexOf(div) + 1} of ${beside.length}`;
  const code = shown.python?.() ?? "";
  part("details.python").hidden = !code;
  part("details.python").open = false;
  part("code").textContent = code;
  say("");
  reshape(); // the caption's lines decide the room the figure has
  await draw(part(".plot"), shown.make, shown.version, null, { toolbar: true });
}

/**
 * Open the chart drawn in ``div`` in a window of its own, under its card's heading and over its caption. It is
 * drawn again there from what the page drew it from, with the code that draws it, when it has some. From there the
 * reader steps to the charts beside it on the page. ``at`` names one of the window's buttons (its ``data-do``) to
 * put the keyboard at, for a reader who opened it to save the figure.
 */
export async function openFigure(div, at) {
  if (!figureOf(div)) return;
  if (!dialog) build();
  if (!dialog.open) dialog.showModal();
  await show(div);
  if (at) part(`[data-do=${at}]`).focus(); // opened to save the figure: the keyboard is at the way to
}
