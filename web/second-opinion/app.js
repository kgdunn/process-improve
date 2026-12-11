// The review page. It offers three ways to a second opinion on a report of a designed experiment: send in a report
// of your own, open one of three stored examples, or run the reviewer on a computer of your own (index.html says
// how). This file serves the first two.
//
// A report of the reader's own is read here: its text is taken out of the file in this browser's Python, and only
// the text is sent, with the reader's address confirmed by a mailed code, to the review relay on the site's server
// (own.js). A language model there reviews it. Each tool the model calls runs here, as a row of the table, and the
// review is drawn here once it passes the checker, with the Python code that reproduces it and a link that opens
// its runs in Factorial. The form is off until the relay says it takes reports.
//
// A table of runs of the reader's own needs no language model and no relay: fixed rules review it (table.js, and
// process_improve.review.rules in the worker). The reader pastes the table or chooses its file, corrects what the
// page guessed each column to be, and every calculation the rules ask for runs here as a row of the same table.
//
// An example is a made-up report, the review of it and the record of the review's tool calls, all made before and
// written beside the page by the build (examples.json). Opening one draws all three from that file: no language
// model reads the report again, and Python does not start. A reader can then run the calculations again in this
// browser's own Python. The table shows every call while it happens: its step, its tool, what the tool does, when
// it started, how long it took and how it ended. Rows known before the first call wait in grey and turn to the
// page's own ink as each runs; rows not known are added as their calls start. The review is checked against what
// the calls gave here, and drawn again. Nothing leaves the device: the tools, the checker and the page that draws
// the review all run in the worker (worker.js, bootstrap.py).

import { HANDED } from "../campaign.js";
import { markdown } from "../features.js";
import { installFeedback } from "../feedback.js";
import { codeOf, dayOf, endingName, histogram, pareto, toolName, totals, weekSaid } from "./counts.js";
import { MAX_FILE, QUIT, ask, cells, converse, door, kept, linkTo, lost, patiently, present, same, sentence, shaped, studyOf, unanswered, unheard, writing } from "./own.js";
import { KINDS, STATES, clock, elapsed, ended, planned, pretty, progress, reason, recorded, started, tokens } from "./steps.js";
import { ROLES, WORKBOOK, asText, confirmed, missing, named, sample, shapeOf, summary, titled, unmade } from "./table.js";

const $ = (id) => document.getElementById(id);

/**
 * What the page holds: each tool's short line, the examples, the one on show, the table's rows and its calls, and
 * which rows show their result (`view`): the ones the reader opened, the ones the reader closed, and `latest`, the
 * last call to end, which the page opens itself while the reader waits for the next. `table` says that what the
 * reader gave is a table of runs, and not a report.
 */
const state = { about: {}, code: null, examples: [], example: null, table: false, rows: [], known: true, recorded: null, calls: [], report: null, view: null, quit: false };

/** No row shows its result: the table is another review's now. */
const folded = () => ({ opened: new Set(), closed: new Set(), latest: null });
state.view = folded();

// ---------------------------------------------------------------------------
// Python: the worker, or the test's native answers
// ---------------------------------------------------------------------------

let worker = null;
let next = 0;
const waiting = new Map();

/** Whether the line that says what is happening is on the screen: the reader is watching a review being made. */
function watched() {
  const { top, bottom } = $("status").getBoundingClientRect();
  return bottom > 0 && top < window.innerHeight;
}

/** Whether a pointer is down: the page is then not scrolled, so the button the press began on stays under it. */
let pressed = false;
document.addEventListener("pointerdown", () => { pressed = true; }, true);
for (const kind of ["pointerup", "pointercancel"]) document.addEventListener(kind, () => { pressed = false; }, true);

/**
 * Change what is on show, and keep the line that says what is happening on the screen through it. The table over
 * that line grows as calls are added, so the line would leave the screen with the reader still waiting for it. A
 * reader who has scrolled to another part of the page is left there, and so is one whose press is not yet over: a
 * scroll would move the button out from under it, and the browser would send no click (#1686).
 */
function following(change) {
  const follows = watched() && !pressed;
  change();
  if (follows) $("status").scrollIntoView({ block: "nearest" });
}

let ticking = null; // the timer of the status line's clock, while a wait is counted

/**
 * Say what the page is doing. `since` is when a wait began, in ms: its time is then counted beside the words, each
 * second, until the status says something else. A reader sees that the page still waits, and for how long. `count`
 * is how much the model has written so far, beside the time: it changes every few seconds, so it is no part of the
 * words, which a screen reader reads out when they change.
 */
function status(text, kind = "busy", since = null, count = "") {
  const words = $("status").querySelector(".status__text");
  following(() => {
    $("status").hidden = false;
    $("status").dataset.state = kind;
    if (words.textContent !== text) words.textContent = text;
  });
  const [written, waited] = [$("status").querySelector(".status__count"), $("status").querySelector(".status__clock")];
  Object.assign(written, { hidden: !count, textContent: count });
  clearInterval(ticking);
  waited.hidden = since === null;
  if (since === null) return;
  const tick = () => (waited.textContent = elapsed(Date.now() - since));
  tick();
  ticking = setInterval(tick, 1000);
}

function startWorker() {
  status("Starting Python in your browser...");
  const made = new Worker("worker.js", { type: "module" }); // Pyodide refuses a classic worker
  made.onmessage = ({ data }) => {
    if (data.status) return status(data.status, data.state);
    waiting.get(data.id)?.(data.reply);
    waiting.delete(data.id);
  };
  // worker.js itself did not load or run: nothing will answer, so each call that waits is told
  made.onerror = (event) => {
    event.preventDefault();
    const reason = `Could not start Python: ${event.message || "the page's worker did not load"}`;
    status(reason, "error");
    if (made === worker) stopPython(reason);
  };
  return made;
}

/** End Python, and give each call that waits for it `reason` as its answer: the next call starts Python afresh. */
function stopPython(reason) {
  worker?.terminate();
  worker = null;
  const answers = [...waiting.values()];
  waiting.clear();
  for (const answer of answers) answer(JSON.stringify({ ok: false, error: reason, failed: true }));
}

/**
 * Call one of bootstrap.py's entry points; resolves to its answer, and throws the reason when it refuses.
 *
 * `failed` says that Python itself did not answer (worker.js): it did not start, or it broke. A worker in that
 * state answers nothing more, and a call keeps nothing in Python, so Python is started afresh and asked once more.
 * The second failure is thrown.
 */
async function call(fn, payload = {}, afresh = true) {
  const text = window.__reviewNative
    ? await window.__reviewNative(fn, JSON.stringify(payload))
    : await new Promise((resolve) => {
        worker ??= startWorker();
        const id = next++;
        waiting.set(id, resolve);
        worker.postMessage({ id, fn, payload: JSON.stringify(payload) });
      });
  const reply = JSON.parse(text);
  if (reply.failed) {
    stopPython(reply.error);
    if (afresh && !own.quit) return call(fn, payload, false); // not for a review its reader stopped
  }
  // a refusal of bootstrap.py's says what to change
  if (!reply.ok) throw Object.assign(new Error(reply.error), { failed: Boolean(reply.failed) });
  return reply;
}

// ---------------------------------------------------------------------------
// The table of calls
// ---------------------------------------------------------------------------

/** A cell with its words; `label` names it where the table is drawn as cards, on a narrow screen. */
function cell(className, text, label) {
  const made = Object.assign(document.createElement("td"), { className, textContent: text });
  made.setAttribute("role", "cell");
  if (label) made.dataset.label = label;
  return made;
}

function drawRow(row) {
  const line = document.createElement("tr");
  line.setAttribute("role", "row");
  line.dataset.state = row.state;
  line.dataset.id = row.id;
  const tool = cell("steps__tool", "");
  tool.append(Object.assign(document.createElement("code"), { textContent: row.tool }));
  const about = cell("steps__about", row.about);
  if (row.why) about.append(Object.assign(document.createElement("span"), { className: "steps__why", textContent: row.why }));
  if (row.settings) about.append(Object.assign(document.createElement("span"), { className: "steps__settings", textContent: row.settings }));
  const at = cell("steps__started", "", "Started");
  if (row.started) at.append(Object.assign(document.createElement("time"), { dateTime: row.started.toISOString(), textContent: clock(row.started) }));
  const took = cell("steps__took", row.ms === null ? "" : String(row.ms), "Took, ms");
  const ending = cell("steps__state", STATES[row.state]);
  line.append(cell("steps__step", String(row.step)), tool, about, at, took, ending);
  const record = row.ms === null ? null : state.calls.find((each) => each.id === row.id);
  if (!record) return [line];
  const open = shown(row);
  const view = Object.assign(document.createElement("button"), { type: "button", className: "steps__view", textContent: open ? "Hide result" : "View result" });
  view.dataset.id = row.id;
  view.setAttribute("aria-label", `${view.textContent} of step ${row.step}`);
  view.setAttribute("aria-expanded", String(open));
  ending.append(view);
  return open ? [line, drawResult(row, record)] : [line];
}

/** Whether a row shows its result: the reader opened it, or it is the last call to end and the reader left it open. */
const shown = (row) => state.view.opened.has(row.id) || (state.view.latest === row.id && !state.view.closed.has(row.id));

/** The most characters of an input or an output that a row shows: a longer one is cut, and says so. */
const SHOWN_MOST = 40_000;

/**
 * A call's input or output, laid out and colored as JSON. Every piece is put on the page as text, so whatever a
 * report or a tool wrote in it is shown, and never run. Each line is its own block: one that is too long for the
 * screen goes on under itself, set in from where it began (review.css).
 */
function colored(value) {
  const whole = pretty(value);
  const text = whole.slice(0, SHOWN_MOST);
  const block = Object.assign(document.createElement("pre"), { className: "json", tabIndex: 0 });
  const span = (className, piece) => Object.assign(document.createElement("span"), { className, textContent: piece });
  for (const each of text.split("\n")) {
    const line = span("json__line", "");
    line.style.setProperty("--indent", String(each.length - each.trimStart().length));
    line.append(...(typeof value === "string" ? [each] : tokens(each).map(([kind, piece]) => (kind ? span(`json__${kind}`, piece) : piece))), "\n");
    block.append(line);
  }
  if (whole.length > text.length) block.append(span("json__cut", `... cut here: the first ${text.length.toLocaleString()} of ${whole.length.toLocaleString()} characters.`));
  return block;
}

/** The rows' results that are drawn, each by its call's record: a row that is drawn again keeps its own. */
const results = new WeakMap();

/**
 * The row under a call's row that shows what the call was given and what it gave back, as the record of the call
 * holds them. The reader checks the review's numbers here: the input is what the reviewer skill wrote, and the
 * output is what the tool computed from it, whose name opens its code.
 */
function drawResult(row, record) {
  if (results.has(record)) return results.get(record);
  const line = document.createElement("tr");
  line.className = "steps__result";
  line.id = `result-${row.id}`;
  line.setAttribute("role", "row");
  const part = (title, value) => {
    const box = Object.assign(document.createElement("div"), { className: "result__part" });
    const named = Object.assign(document.createElement("p"), { className: "result__title" });
    named.append(...title);
    box.append(named, colored(value));
    return box;
  };
  const href = codeOf(state.code, row.tool);
  const tool = Object.assign(document.createElement(href ? "a" : "code"), { textContent: row.tool, ...(href ? { href, target: "_blank", rel: "noopener" } : {}) });
  const when = state.recorded ? "when the review was made" : "on this device";
  const both = Object.assign(document.createElement("div"), { className: "result" });
  both.append(part(["Input: what the reviewer skill asked the tool to compute"], record.input), part(["Output: what ", tool, ` computed ${when}`], record.output));
  const held = cell("steps__io", "");
  held.colSpan = 6;
  held.append(both);
  line.append(held);
  results.set(record, line);
  return line;
}

/** Each row drawn last, by its id: what it showed, its call's record, and its elements. */
let drawn = new Map();

/**
 * Draw the table's rows. A row that shows what it showed before keeps its elements, and only the rows that
 * changed are put in: a press that began on a row's button while the next call ended would otherwise end on a new
 * button, and the browser would send no click (#1686). A result that is open keeps the place the reader scrolled
 * it to, and the button the reader is on stays the one in use when its row is made anew, as a reader who works by
 * keyboard would otherwise lose it.
 */
function drawRows() {
  const body = $("steps").querySelector("tbody");
  const at = document.activeElement?.closest?.(".steps__view")?.dataset.id;
  const scrolled = [...body.querySelectorAll("pre.json")].map((block) => [block, block.scrollTop]);
  const before = drawn;
  drawn = new Map();
  const wanted = state.rows.flatMap((row) => {
    const record = row.ms === null ? null : state.calls.find((each) => each.id === row.id);
    const shows = JSON.stringify([row.step, row.tool, row.about, row.why, row.settings, row.started, row.ms, row.state, shown(row)]);
    const last = before.get(row.id);
    const nodes = last?.shows === shows && last.record === record ? last.nodes : drawRow(row);
    drawn.set(row.id, { shows, record, nodes });
    return nodes;
  });
  const keep = new Set(wanted);
  for (const node of [...body.children]) if (!keep.has(node)) node.remove();
  wanted.forEach((node, place) => {
    if (body.children[place] !== node) body.insertBefore(node, body.children[place] ?? null);
  });
  for (const [block, top] of scrolled) block.scrollTop = top;
  if (at) [...body.querySelectorAll(".steps__view")].find((view) => view.dataset.id === at)?.focus({ preventScroll: true });
}

/** The line under the table. Once the review is written no step is waited for, though it called no tool. */
const sofar = () => progress(state.rows, { ...state, made: Boolean(state.report) });

function draw() {
  following(() => {
    drawRows();
    $("steps").setAttribute("aria-busy", String(state.rows.some((row) => row.state === "running")));
    $("progress").textContent = sofar();
  });
}

/** Open or close a row's result when its button is used. The reader's choice then holds for that row. */
function toggle(event) {
  const id = event.target.closest?.(".steps__view")?.dataset.id;
  const row = state.rows.find((each) => each.id === id);
  if (!row) return;
  const [to, from] = shown(row) ? [state.view.closed, state.view.opened] : [state.view.opened, state.view.closed];
  from.delete(id);
  to.add(id);
  drawRows();
}

// ---------------------------------------------------------------------------
// The review, once the last call has ended
// ---------------------------------------------------------------------------

/** A file made here, for a link to save: the address of its bytes, which the page gives back when it is replaced. */
function fileFor(link, text, type) {
  if (link.href.startsWith("blob:")) URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(new Blob([text], { type }));
}

/** What watches the review on show, its size and the page's color mode: stopped when another review is drawn. */
const watching = [];

/**
 * Show the review's page in its frame. The frame runs no script (its sandbox allows none), so text a reviewer took
 * from a document cannot act on this page whatever it holds. The page's own script is taken out before the frame
 * gets it, with the button it served, since the page's button copies; a link to a study opens in a new tab. Once
 * drawn, the frame is as tall as the review, so the page scrolls and the frame does not, and it follows the page's
 * color mode. The framed page is told that it never scrolls: on a phone a frame that could scroll holds a swipe
 * that was meant for the page.
 *
 * A tag in the review ("T1", "aliasing") is a link to a place in it, written "#T1". A frame filled from srcdoc
 * reads a link against this page's address, so that link meant this page, at "#T1": following it loaded this page
 * into the frame, which the site lets no frame show, and the frame went blank. Written against the frame's own
 * address (FRAMED), the link goes to its place with no script: the browser scrolls this page to it, and the place
 * is ringed (PLACED) so that a reader sees where the tag led.
 */
const FRAMED = "about:srcdoc";
// The framed page ends as one of its sections does: the page's own section follows it, in the same sheet (review.css).
const PLACED = ":target { outline: 3px solid var(--accent); outline-offset: 4px; } [id] { scroll-margin-top: 16px; } main { padding-bottom: 28px; }";

function frameReview(html) {
  const frame = $("report");
  for (const watcher of watching.splice(0)) watcher.disconnect();
  const review = new DOMParser().parseFromString(html, "text/html");
  for (const dead of review.querySelectorAll("script, #copy, #copied")) dead.remove();
  for (const link of review.querySelectorAll('a[href^="https:"]')) link.setAttribute("target", "_blank");
  for (const link of review.querySelectorAll('a[href^="#"]')) link.setAttribute("href", FRAMED + link.getAttribute("href"));
  review.head.append(Object.assign(review.createElement("style"), { textContent: PLACED }));
  review.documentElement.style.overflow = "hidden";
  frame.addEventListener(
    "load",
    () => {
      const inside = frame.contentDocument;
      const fit = () => {
        frame.style.height = `${inside.body.offsetHeight}px`;
      };
      const mode = () => {
        const theme = document.documentElement.dataset.theme;
        if (theme) inside.documentElement.dataset.theme = theme;
        else delete inside.documentElement.dataset.theme;
      };
      const size = new ResizeObserver(fit);
      const theme = new MutationObserver(mode);
      size.observe(inside.body);
      theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
      watching.push(size, theme);
      mode();
      fit();
    },
    { once: true },
  );
  frame.srcdoc = `<!DOCTYPE html>${review.documentElement.outerHTML}`;
}

function showReview(made, source) {
  state.report = made;
  $("verdict").textContent = made.rating;
  $("open-study").hidden = !source.link;
  if (source.link) Object.assign($("open-study"), { href: source.link, textContent: `Open the ${source.said} in Factorial` });
  fileFor($("save-report"), made.html, "text/html");
  fileFor($("save-calls"), state.calls.map((each) => JSON.stringify(each)).join("\n") + "\n", "application/jsonl");
  $("copied").textContent = "";
  $("no-study").hidden = Boolean(source.link) || !source.why;
  $("no-study").textContent = source.link || !source.why ? "" : `No link opens these runs in Factorial: ${sentence(source.why)}`;
  frameReview(made.html);
  $("faults").hidden = true;
  $("review").hidden = false;
}

/** Fold away the result the page opened itself while the reader waited: the wait is over. */
function settle() {
  if (state.view.latest === null) return;
  state.view.latest = null;
  drawRows();
}

/** Show the review that was made, and take a reader who watched it being made to it. */
function ready(made, source) {
  const follows = watched();
  settle();
  showReview(made, source);
  $("progress").replaceChildren(sofar(), " ", Object.assign(document.createElement("a"), { href: "#report-title", textContent: "Read the review." }));
  status(`The review is ready: ${made.rating}.`, "ok");
  // once its frame is as tall as the review: the page is then long enough to bring the heading to the top
  if (follows) $("report").addEventListener("load", () => $("report-title").scrollIntoView(), { once: true });
}

/**
 * Say why no review is drawn: each fault the checker found, or how the review ended, on its own line, and then
 * `todo`, what the reader can do about it. A reader who watched the review being made has the reason on the screen.
 * `chosen` says the reader ended the review: nothing failed, so nothing is said in red.
 */
function showFaults(reason, todo = "", chosen = false) {
  const follows = watched();
  settle();
  const lines = reason.split("\n").filter(Boolean).map((line) => Object.assign(document.createElement("li"), { className: chosen ? "said" : "", textContent: line }));
  if (todo) lines.push(Object.assign(document.createElement("li"), { className: "todo", textContent: todo }));
  $("faults").replaceChildren(...lines);
  $("faults").hidden = false;
  $("review").hidden = true;
  if (chosen) status("You stopped the review.", "ok");
  else status("No review was drawn: the reason is under the table.", "error");
  if (follows) $("faults").scrollIntoView({ block: "nearest" });
}

// ---------------------------------------------------------------------------
// A stored example: its report, its calls as recorded, and its review
// ---------------------------------------------------------------------------

/** The examples, each a link that opens it: its title, and what kind of report it is. */
function listExamples() {
  const items = state.examples.map((each) => {
    const link = Object.assign(document.createElement("a"), { href: `#${each.name}`, textContent: each.review.title });
    const kind = Object.assign(document.createElement("span"), { className: "hint", textContent: KINDS[each.review.reading.state] });
    const item = document.createElement("li");
    item.append(link, kind);
    return item;
  });
  $("examples").replaceChildren(...items);
}

/** Show an example as it was stored: nothing is computed, and nothing is read again. */
function show(example) {
  Object.assign(state, { example, calls: example.calls, known: true, recorded: new Date(example.calls[0].started), view: folded(), quit: false });
  state.rows = recorded(example.calls, state.about);
  $("shown-title").textContent = example.review.title;
  $("shown-kind").textContent = `${KINDS[example.review.reading.state]}. It is made up, with faults put there on purpose.`;
  $("document-open").textContent = "Read the report";
  showReport(example.document, true);
  $("kept").hidden = true;
  $("status").hidden = true;
  $("again").hidden = false;
  $("run").textContent = "Run them again on this device";
  draw();
  showReview(example.stored, example);
  for (const link of $("examples").querySelectorAll("a")) {
    if (link.hash === `#${example.name}`) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
  $("shown").hidden = false;
  $("shown-title").focus();
}

/** The example the address names after its "#", if it names one. */
function route() {
  if (own.running) return; // the table is the running review's: an example opens once it has ended
  const named = state.examples.find((each) => `#${each.name}` === location.hash);
  if (named && named !== state.example) show(named);
}

// ---------------------------------------------------------------------------
// One review, from its first call to its page
// ---------------------------------------------------------------------------

/**
 * Run a review. `source.calls` holds its calls, {id, tool, input}: a list, or anything that gives them one at a
 * time as a reviewer asks for them. `source.known` says the list is whole before the first call runs, so every row
 * is shown from the start; without it a row is added as its call starts. `source.review` is the review to check
 * against what the calls give here, with the `document` it quotes and the `link` that opens its runs in Factorial.
 */
async function run(source) {
  $("run").disabled = true;
  Object.assign(state, { known: Boolean(source.known), recorded: null, rows: source.known ? planned(source.calls, state.about) : [], calls: [], report: null, view: folded(), quit: false });
  $("faults").hidden = true;
  $("review").hidden = true;
  $("shown").hidden = false;
  draw();
  try {
    for await (const each of source.calls) {
      state.rows = started(state.rows, each, state.about, new Date());
      draw();
      const { call: record } = await call("api_call", each);
      state.calls.push(record);
      state.rows = ended(state.rows, record);
      draw();
    }
    status("Checking the review against these results...");
    ready(await call("api_report", { review: source.review, calls: state.calls, document: source.document, link: source.link, said: source.said }), source);
  } catch (err) {
    showFaults(String(err.message || err));
  }
  $("run").textContent = "Run the calculations again";
  $("run").disabled = false;
}

// ---------------------------------------------------------------------------
// A report of the reader's own: the form, the relay, and the review as it is made
// ---------------------------------------------------------------------------

/** The reader's report: what the relay says of itself, the text read from the file, and the review that passed. */
const own = { info: null, name: "", kind: "", text: "", shape: "", review: null, running: false, kept: false, failed: 0, quit: false };

/** How many calls in a row Python itself may fail to answer, each asked twice, before the review stops. */
const FAILED_MOST = 3;

/** What a report of each kind is, in the line over its text. */
const READ_FROM = { docx: "a Word document", pdf: "a PDF", xlsx: "an Excel workbook", text: "a file of plain text" };

/** Say something under a control of the form: plainly, as a step to take ("todo"), or as a failure ("error"). */
function tell(id, words, kind = "") {
  $(id).textContent = words;
  $(id).className = `hint review__said ${kind}`.trim();
}

/** How a refusal reads: the relay could not do it (red), or it says what to change or when to come back (ochre). */
const refusal = (err) => (err.failed || !err.status || err.status >= 500 ? "error" : "todo");

/** One chart of bars on their side: a row for each bar, with what it is called, its bar and count, and the running total. */
function drawBars(table, rows, name, link = () => null) {
  const cell = (tag, className, ...holds) => {
    const made = Object.assign(document.createElement(tag), { className });
    made.append(...holds);
    return made;
  };
  const drawn = rows.map((row) => {
    const mark = cell("span", "bars__mark");
    mark.style.setProperty("--part", row.part);
    mark.hidden = !row.count; // an empty bin of the histogram has no bar, and still says 0
    const href = row.rest ? null : link(row.name);
    // a long name may break after an underscore, so a narrow screen leaves room for the bar
    const words = name(row).split(/(?<=_)/).flatMap((part, at) => (at ? [document.createElement("wbr"), part] : [part]));
    const called = href ? cell("a", "", ...words) : cell("span", "", ...words);
    if (href) Object.assign(called, { href, target: "_blank", rel: "noopener" });
    const line = cell("tr", "", cell("th", "", called), cell("td", "", cell("span", "bars__bar", mark, row.count.toLocaleString())), cell("td", "bars__running", `${row.running}%`));
    line.firstChild.scope = "row";
    return line;
  });
  // each bar leaves the room its chart's longest count needs, and no more
  table.style.setProperty("--digits", Math.max(1, ...rows.map((row) => row.count.toLocaleString().length)));
  table.tBodies[0].replaceChildren(...drawn);
}

/**
 * Show what the relay has counted, in a box folded to one line over the form: the reviews made in the past week,
 * from the first one on, and, once it gives its counts, four numbers in the box and three charts of the calls under
 * the form. A week with no review heads the box with the numbers' title. A relay of before this line gives no `week`.
 */
function drawCounts() {
  const { counts, week } = own.info ?? {};
  if (!(week > 0) && !counts) return;
  if (week > 0) {
    const [number, counted] = weekSaid(week);
    $("week").replaceChildren(Object.assign(document.createElement("strong"), { textContent: number }), ` ${counted}`);
  } else $("week").textContent = $("sofar-title").textContent;
  $("sofar-title").hidden = !(week > 0);
  $("sofar-few").hidden = Boolean(counts);
  $("sofar-more").hidden = !counts;
  $("sofar").hidden = false;
  if (!counts) return;
  const total = ([name, number]) => {
    const pair = document.createElement("div");
    pair.append(Object.assign(document.createElement("dt"), { textContent: name }), Object.assign(document.createElement("dd"), { textContent: number }));
    return pair;
  };
  $("counts-totals").replaceChildren(...totals(counts).map(total));
  Object.assign($("counts-since"), { dateTime: counts.since, textContent: dayOf(counts.since) });
  drawBars($("counts-tools"), pareto(counts.tools), toolName, (tool) => codeOf(state.code, tool));
  drawBars($("counts-endings"), pareto(counts.outcomes), endingName);
  drawBars($("counts-times"), histogram(counts.milliseconds), (row) => row.name);
  $("counts").hidden = false;
}

/** Open the form if the relay says it takes reports; say so if it has no room right now; else leave it off. */
async function openDoor() {
  own.info = await ask("").catch(() => null); // no relay answers: the form stays off, under "Not open yet"
  drawCounts();
  const how = door(own.info, location.search);
  const [note, fields] = [$("own-closed"), $("own").querySelector("fieldset")];
  if (how === "full") note.replaceChildren(Object.assign(document.createElement("strong"), { textContent: "No room right now." }), " No more reports are taken for the moment. Try again later.");
  note.hidden = how === "open";
  fields.disabled = how !== "open" || own.running; // a review that this tab carries on with holds the form until it ends
  if (how === "open") fields.removeAttribute("aria-describedby");
  else fields.setAttribute("aria-describedby", note.id);
}

/** A file's bytes as base64, which is how they cross into Python. */
const base64 = (file) =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(",") + 1));
    reader.onerror = () => reject(new Error("the browser could not read the file"));
    reader.readAsDataURL(file);
  });

/** A new element that holds `text` as text, so that no word of a report is read as HTML. */
const worded = (tag, text, className = "") => Object.assign(document.createElement(tag), { textContent: text, className });

/** A table of a report: its first row is its head, unless it is its only row. It scrolls sideways where it is too wide. */
function tableOf(rows) {
  const row = (cells, tag) => {
    const made = document.createElement("tr");
    made.append(...cells.map((cell) => worded(tag, cell)));
    return made;
  };
  const [head, body, table, scroll] = ["thead", "tbody", "table", "div"].map((tag) => document.createElement(tag));
  const headed = rows.length > 1 ? 1 : 0;
  head.append(...rows.slice(0, headed).map((cells) => row(cells, "th")));
  body.append(...rows.slice(headed).map((cells) => row(cells, "td")));
  table.append(head, body);
  scroll.append(table);
  return scroll;
}

/**
 * One block of a report that was read from a file (`shaped`), as the page's element: a heading under the page's
 * own, a list, a table, the label of a page or a sheet, the lines of a page as they were set, or a paragraph.
 */
function blockOf({ kind, lines }) {
  if (/[1-6]/.test(kind)) return worded(`h${Math.min(Number(kind) + 3, 6)}`, lines[0]); // under "The report", an h3
  if (kind === "i") {
    const list = document.createElement("ul");
    list.append(...lines.map((line) => worded("li", line)));
    return list;
  }
  if (kind === "r") return tableOf(lines.map(cells));
  if (kind === "c") return tableOf(lines.map((line) => line.split("\t")));
  if (kind === "s") return worded("pre", lines.join("\n"));
  if (kind === "m") return worded("p", lines[0].replace(/^\[(.)(.*)\]$/, (_, first, rest) => first.toUpperCase() + rest), "review__mark");
  return worded("p", lines[0]);
}

/**
 * Put a report's text on show. One `written` in Markdown is drawn as its reader would see it: headings, paragraphs,
 * lists and tables, by the reader of Markdown the user guide is drawn with (features.js), which escapes every
 * character. A report is a file of anyone's, so what is drawn of it keeps no attribute: no id for this page's code
 * to find in place of its own, no address to follow, and no picture. Its headings go under the page's own. One
 * read from a Word document, a PDF or a workbook comes with its `shape`, what each line of the text is, and is
 * drawn by it: the same words in the same order, as headings, lists, tables and pages. Any other report is shown
 * as its text was read.
 */
function showReport(text, written, shape = "") {
  const [plain, read] = [$("document"), $("document-read")];
  plain.textContent = text;
  read.classList.toggle("review__read--file", Boolean(shape && !written));
  if (shape && !written) {
    read.replaceChildren(...shaped(text, shape).map(blockOf));
    [plain.hidden, read.hidden] = [true, false];
    return;
  }
  const drawn = written ? new DOMParser().parseFromString(markdown(text), "text/html").body : null;
  for (const each of drawn?.querySelectorAll("*") ?? []) {
    for (const { name } of [...each.attributes]) each.removeAttribute(name);
    const level = each.tagName.match(/^H([1-6])$/)?.[1];
    if (level) {
      const lower = document.createElement(`h${Math.min(Number(level) + 3, 6)}`); // under "The report", an h3
      lower.append(...each.childNodes);
      each.replaceWith(lower);
    } else if (each.tagName === "A") each.replaceWith(...each.childNodes);
    else if (each.tagName === "IMG") each.remove();
  }
  read.replaceChildren(...(drawn?.childNodes ?? []));
  [plain.hidden, read.hidden] = [Boolean(written), !written];
}

/**
 * Put what the reader gave on show, and a table with no row yet: the report (`own`) as the reviewer skill reads
 * its text, or a table of runs, {name, kind: "table", text, shape}, as the rules read it.
 */
function showOwn(given = own) {
  Object.assign(state, { example: null, table: given.kind === "table", rows: [], calls: [], known: false, recorded: null, report: null, view: folded(), quit: false });
  if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  for (const link of $("examples").querySelectorAll("a")) link.removeAttribute("aria-current");
  $("shown-title").textContent = given.name;
  const report = `Your report: the text of ${READ_FROM[given.kind]}, as the reviewer skill reads it, without its layout and its pictures.`;
  $("shown-kind").textContent = given.kind === "table" ? "Your table of runs, as the rules read it. No language model reads it, and it stays on your device." : report;
  $("document-open").textContent = given.kind === "table" ? "See the table" : "Read the report";
  showReport(given.text, /\.md$/i.test(given.name), given.kind === "text" ? "" : given.shape);
  $("kept").hidden = true;
  $("again").hidden = true;
  $("faults").hidden = true;
  $("review").hidden = true;
  $("status").hidden = true;
  draw();
  $("shown").hidden = false;
}

/** Take the text out of the file the reader chose, here, and show it: it is what is sent. */
async function chosen() {
  const file = $("file").files[0];
  $("yourself-file").textContent = file?.name ?? "<name of your file>"; // the instruction to run it yourself names this file
  Object.assign(own, { name: "", kind: "", text: "", shape: "" });
  if (!file) return tell("file-said", "");
  if (file.size > MAX_FILE) return tell("file-said", `That file is larger than ${MAX_FILE / 2 ** 20} MB, the most a report may be.`, "todo");
  tell("file-said", `Reading ${file.name}. Python starts first, which takes about a minute the first time.`);
  try {
    const read = await call("api_read", { name: file.name, data: await base64(file), most: own.info.characters });
    if ($("file").files[0] !== file) return; // another file was chosen meanwhile: its own reading says the rest
    Object.assign(own, { name: file.name, kind: read.kind, text: read.text, shape: read.shape ?? "" });
    tell("file-said", `${read.characters.toLocaleString("en")} characters were read. They are under "The report", below: read there what is sent.`);
    showOwn();
  } catch (err) {
    if ($("file").files[0] === file) tell("file-said", sentence(err.message), err.failed ? "error" : "todo");
  }
}

/** Mail the reader a code, to confirm the address is theirs. */
async function sendCode() {
  const email = $("email").value.trim();
  if (!email || !$("email").checkValidity()) return tell("code-said", "Type your email address first.", "todo");
  $("send-code").disabled = true;
  tell("code-said", "Sending the code...");
  try {
    const { minutes } = await ask("code", { email });
    tell("code-said", `A code is on its way to ${email}. It is good for ${minutes} minutes.`);
    $("code").focus();
  } catch (err) {
    tell("code-said", sentence(err.message), refusal(err));
  }
  $("send-code").disabled = false;
}

/**
 * Answer one call of the reviewer here. A tool call is a row of the table, numbered as the trace numbers it; the
 * reviewer reading a tool's inputs, and its check of the review, are a line of the status. A check that passes
 * leaves the review it passed. When the review is kept as a case, a tool call's line of the trace goes with what
 * it gave.
 */
async function answerHere({ name, input }) {
  try {
    if (name === "call") {
      const each = { id: `T${state.calls.length + 1}`, tool: String(input.tool), input: input.input, why: input.why };
      state.rows = started(state.rows, each, state.about, new Date());
      draw();
      status("Running the calculation the reviewer skill asked for, on this device...");
      const { call: record, result } = await call("api_answer", { name, input, id: each.id });
      state.calls.push(record);
      state.rows = ended(state.rows, record);
      state.view.latest = record.id; // something to read while the model takes in what this call gave
      draw();
      return { ...result, record: own.kept ? kept(record) : null };
    }
    status(name === "check" ? "Checking the review against these results..." : `The reviewer skill is reading how ${input.tool} is called...`);
    const { result } = await call("api_answer", name === "check" ? { name, input, calls: state.calls, document: own.text } : { name, input });
    if (result.passed) own.review = input.review;
    return { ...result, record: null };
  } catch (err) {
    // The model is told, and can go on. Not when Python itself keeps failing: this device then cannot make the
    // review, which stops here, and not after as many turns as the relay allows.
    own.failed = err.failed ? own.failed + 1 : 0;
    state.rows = state.rows.map((each) => (each.state === "running" ? { ...each, state: "crashed" } : each)); // its row waits no more
    draw();
    if (own.failed >= FAILED_MOST) throw err;
    return unanswered(err.message);
  }
}

/**
 * Draw the review that passed: its page, the Python code, the calls, and the link that opens its runs in Factorial.
 * It is the review of the reader's report, with the text it quotes, unless another is given.
 */
async function drawOwn(review = own.review, text = own.text) {
  status("Drawing the review...");
  const asked = { review, calls: state.calls };
  const study = await call("api_study", asked).catch((err) => ({ design: null, said: err.message }));
  const opens = { link: null, said: study.said, why: study.said };
  try {
    if (study.design) opens.link = await linkTo(studyOf(study));
  } catch (err) {
    opens.why = err.message;
  }
  ready(await call("api_report", { ...asked, document: text, link: opens.link, said: opens.said }), opens);
}

// ---------------------------------------------------------------------------
// A table of runs of the reader's own: fixed rules review it, and no language model reads anything
// ---------------------------------------------------------------------------

/** The reader's table as Python read it, the title of its review, and the text of a report on the same runs. */
const runs = { read: null, title: "", report: "" };

/**
 * One row of the form for each column: its name over its first values, which the reader knows it by, and what it
 * is, which the reader corrects.
 */
function drawColumns() {
  const rows = runs.read.columns.map((column, at) => {
    const choice = document.createElement("select");
    choice.setAttribute("aria-label", `What the column ${column.name} is`);
    choice.append(...Object.entries(ROLES).map(([role, words]) => new Option(words, role, role === column.role, role === column.role)));
    const [row, name, last] = [document.createElement("tr"), Object.assign(worded("th", named(column)), { scope: "row" }), document.createElement("td")];
    name.append(worded("span", sample(runs.read.rows, at), "hint"));
    last.append(choice);
    row.append(name, last);
    return row;
  });
  $("runs-columns").querySelector("tbody").replaceChildren(...rows);
  for (const id of ["runs-columns", "runs-report-step", "review-runs"]) $(id).hidden = false;
}

/**
 * Read the table the reader pasted, or the `file` the reader chose, in this browser's Python, and show its columns.
 * A file's name is the title of the review, or `title` is, for a table that came with one.
 */
async function readRuns(file = null, title = "") {
  const text = $("runs-text").value;
  if (!file && !text.trim()) return tell("runs-said", "Paste your table first, or choose a file.", "todo");
  if (file && file.size > MAX_FILE) return tell("runs-said", `That file is larger than ${MAX_FILE / 2 ** 20} MB, the most a table may be.`, "todo");
  $("read-runs").disabled = true;
  tell("runs-said", "Reading the table. Python starts first, which takes about a minute the first time.");
  try {
    const given = file && (WORKBOOK.test(file.name) ? { xlsx_base64: await base64(file) } : { text: await file.text() });
    Object.assign(runs, { read: await call("api_table", given || { text }), title: file ? titled(file.name) : title });
    tell("runs-said", summary(runs.read));
    drawColumns();
  } catch (err) {
    tell("runs-said", sentence(err.message), err.failed ? "error" : "todo");
  }
  $("read-runs").disabled = false;
}

/**
 * Put the form for a table of runs on the page, with the words that go with it (data-runs). It is off the page for
 * now, so that the page asks for one thing, a report: only "Get a second opinion" in Factorial, which opens the page
 * at "#runs", shows it.
 */
function withRuns() {
  if (location.hash !== "#runs") return;
  for (const part of document.querySelectorAll("[data-runs]")) part.hidden = false;
}

/**
 * Take the run sheet Factorial left for this page (HANDED), once, and read it as a table that was pasted. Its rows
 * are in the order the app lists the runs to be made, so that box is ticked for the reader to untick.
 */
function takeHanded() {
  let given = null;
  try {
    given = JSON.parse(localStorage.getItem(HANDED));
    localStorage.removeItem(HANDED);
  } catch {
    /* storage refused, or not what the app writes: nothing was handed over */
  }
  if (location.hash !== "#runs" || typeof given?.text !== "string") return;
  $("runs-text").value = given.text;
  $("runs-ordered").checked = true;
  readRuns(null, String(given.title ?? "").slice(0, 120));
}

/** Take the text out of a report on the same runs, here: its numbers are compared with what the tools compute. */
async function readReport() {
  const file = $("runs-report").files[0];
  runs.report = "";
  if (!file) return tell("report-said", "");
  if (file.size > MAX_FILE) return tell("report-said", `That file is larger than ${MAX_FILE / 2 ** 20} MB, the most a report may be.`, "todo");
  tell("report-said", `Reading ${file.name}...`);
  try {
    const read = await call("api_read", { name: file.name, data: await base64(file) });
    if ($("runs-report").files[0] !== file) return; // another file was chosen meanwhile: its own reading says the rest
    runs.report = read.text;
    tell("report-said", `${read.characters.toLocaleString("en")} characters were read. The review compares its numbers with what the tools compute.`);
  } catch (err) {
    if ($("runs-report").files[0] === file) tell("report-said", sentence(err.message), err.failed ? "error" : "todo");
  }
}

/**
 * Review a table by the rules. Python lists the calls the rules need, each with its reason, and each runs here as a
 * row of the table. What a call gave can ask for one more (a fit again, without a run far out of line), so the list
 * is asked for again until it holds no call that is not made. The review is then written from what the calls gave,
 * and checked and drawn as any other.
 */
async function byRule(table) {
  const plan = async () => (await call("api_rules_plan", { table, calls: state.calls })).calls;
  let next = await plan();
  state.rows = planned(next, state.about);
  while (next.length) {
    for (const each of next) {
      state.rows = started(state.rows, each, state.about, new Date());
      draw();
      status("Running a calculation the rules ask for, on this device...");
      const { call: record } = await call("api_call", asked(each));
      state.calls.push(record);
      state.rows = ended(state.rows, record);
      draw();
    }
    next = unmade(await plan(), state.calls);
  }
  status("Writing the review from these results...");
  const { review, document: quoted } = await call("api_rules_review", { table, calls: state.calls, report: runs.report });
  showReport(quoted, false, shapeOf(quoted, table.rows.length)); // with the report whose numbers were compared
  await drawOwn(review, quoted);
}

/** Review the reader's table as its columns are named in the form: on this device, from its first call to its page. */
/**
 * Let the site count a review that fixed rules wrote. No relay saw the review, so the page asks for one small file,
 * past every cache, and the web server's log holds that line (deploy/factorial/usage.py). The request holds nothing
 * of the table. With no network, or in a copy of the site without the file, nothing is counted.
 */
const counted = () => fetch("by-rule.txt", { cache: "no-store" }).catch(() => {});

async function reviewRuns(event) {
  event.preventDefault();
  if (own.running) return tell("runs-own-said", "A review is being made. Wait until it ends, or stop it.", "todo");
  const roles = Array.from($("runs-columns").querySelectorAll("select"), (each) => each.value);
  if (missing(roles)) return tell("runs-own-said", missing(roles), "todo");
  const table = confirmed(runs.read, roles, $("runs-ordered").checked, runs.title);
  const text = asText(table);
  own.running = true;
  $("review-runs").disabled = true;
  tell("runs-own-said", 'The review is running: watch it under "The calculations", below.');
  showOwn({ name: runs.title || "Your table of runs", kind: "table", text, shape: shapeOf(text, table.rows.length) });
  $("shown-title").focus({ preventScroll: true });
  status("Asking the rules which calculations this table needs...");
  $("steps-title").scrollIntoView(); // the form is above, and the review is made here
  try {
    await byRule(table);
    tell("runs-own-said", "");
    counted();
  } catch (err) {
    tell("runs-own-said", "");
    showFaults(sentence(err.message), err.failed ? "" : "Change what each column is, in the form above, and review the runs again.");
  }
  own.running = false;
  $("review-runs").disabled = false;
}

/**
 * Where this tab keeps what it needs to carry on with the review it is making: the review's name at the relay, the
 * report's text, the calls made so far, and the turn it last gave. A tab that is loaded again, or that the device
 * put away and brought back, reads it and goes on. It is this tab's alone, and it is removed when the review ends.
 */
const RUNNING = "second-opinion-running";

/** Keep the turn that is about to be given, with what a tab loaded again needs to go on from it. */
function remember(body) {
  const why = Object.fromEntries(state.rows.filter((row) => row.why).map((row) => [row.id, row.why]));
  const held = { session: own.session, case: own.case, name: own.name, kind: own.kind, text: own.text, shape: own.shape, calls: state.calls, why, review: own.review, body };
  try {
    sessionStorage.setItem(RUNNING, JSON.stringify(held));
  } catch {
    forget(); // no room for it, or no storage: a tab loaded again then starts afresh, and the review itself goes on
  }
}

function forget() {
  try {
    sessionStorage.removeItem(RUNNING);
  } catch {
    // no storage: nothing was kept
  }
}

/** The review this tab was making, as `remember` kept it, or null. */
function remembered() {
  try {
    const held = JSON.parse(sessionStorage.getItem(RUNNING));
    const whole = held && typeof held.session === "string" && typeof held.text === "string" && Array.isArray(held.calls) && held.body?.session === held.session;
    return whole && held.kind in READ_FROM ? held : null;
  } catch {
    return null;
  }
}

/**
 * Keep the screen on while a review runs, where the browser can: a phone that sleeps stops the calculations, and
 * loses the relay's answer. The browser lets go of the screen when the tab is hidden, so it is asked again when
 * the tab is back.
 */
let screenOn = Promise.resolve(null); // the browser's hold on the screen, or none: it changes one step at a time
function keepAwake() {
  screenOn = screenOn
    .then(async (held) => {
      const wanted = own.running && document.visibilityState === "visible";
      if (wanted) return held && !held.released ? held : navigator.wakeLock?.request("screen");
      await held?.release();
      return null;
    })
    .catch(() => null); // the browser said no (a low battery, or no permission): the review runs all the same
}
document.addEventListener("visibilitychange", keepAwake);

// A phone or a tablet that shows another app freezes this page and closes its connection, and a request that waited
// then fails when the reader comes back. The relay went on with the review meanwhile, so the page asks again at once
// (`present` in own.js): `left` says whether the page was hidden since it was last asked, and `back` resolves once
// the page is on the screen.
let hid = false;
document.addEventListener("visibilitychange", () => {
  hid ||= document.visibilityState === "hidden";
});
const left = () => {
  const was = hid || document.visibilityState === "hidden";
  hid = false;
  return was;
};
const back = () =>
  new Promise((go) => {
    const look = () => {
      if (document.visibilityState !== "visible") return;
      document.removeEventListener("visibilitychange", look);
      go();
    };
    document.addEventListener("visibilitychange", look);
    look();
  });

/** How often the page asks the relay what the model is writing, while it waits for the model's answer, in ms. */
const PROGRESS_MS = 2000;

/** How many times in a row the relay says a turn has its answer before the page gives up its wait for that answer. */
const LOST_ASKS = 2;

/**
 * How many times the page gives up its wait for one turn's answer. A slow link can take longer to carry a long
 * answer than the relay takes to say the answer is ready: after these, the page waits for the answer to come.
 */
const DROPS_MOST = 3;

/**
 * While `waits()` says the page waits for the model's answer, ask the relay what the model is writing, and tell
 * `heard` that, with whether the relay has answered `given()`, the turn the page waits on, and that turn. A page
 * that is put away asks nothing. An answer that fails is left out: the clock counts on. A relay that has no such
 * step is asked no more. One that had it and now knows no such review has ended the review: the turn the page
 * waits on is told how, so it counts as answered. Returns what stops the asking.
 */
function listen(session, waits, given, heard) {
  let [on, known] = [true, false];
  (async () => {
    while (on) {
      await new Promise((go) => setTimeout(go, PROGRESS_MS));
      if (!on || !waits() || document.visibilityState !== "visible") continue;
      const turn = given();
      try {
        const said = await ask("progress", { session });
        known = true;
        // `ended`: the review is over at the relay, so the turn this page waits on has its answer, as after a 404
        if (on && waits()) heard(said.progress, said.ended === true || (Boolean(turn) && same(Object.keys(turn.results), said.answered)), turn);
      } catch (err) {
        if (err.status !== 404) continue;
        if (!known) return;
        if (on && waits()) heard(null, true, turn);
      }
    }
  })();
  return () => {
    on = false;
  };
}

/** How long a tab waits for a review's name before it takes the review to be another tab's, in ms. */
const TAB_MS = 3000;

/**
 * Make a review in one tab. A tab that is duplicated takes a copy of what `remember` kept, and two tabs that gave
 * the relay the same review's turns would end it for both when one fell behind. So a tab holds the review's name
 * while it makes it (Web Locks). A tab that was loaded again is given the name as soon as its old page is gone. A
 * copy is not, since the tab it was copied from holds it: it keeps nothing, and is a page like any other. A
 * browser without such locks makes the review all the same.
 */
async function alone(session, work) {
  if (!navigator.locks || !AbortSignal.timeout) return work();
  try {
    return await navigator.locks.request(`${RUNNING}:${session}`, { signal: AbortSignal.timeout(TAB_MS) }, work);
  } catch (err) {
    if (!["TimeoutError", "AbortError"].includes(err.name)) throw err;
    return forget();
  }
}

/** What the page adds when the relay gave the address its review back. */
const GIVEN_BACK = "This one does not count as your review of today: ask for a new code, and send the report again.";

/**
 * Carry a review to its end: each call answered here as it is asked. `first` is what the relay's "start" gave.
 * `body` is the turn a tab that was loaded again had last given: it is given again, and the review goes on.
 */
async function carry(first, body = null) {
  const fields = $("own").querySelector("fieldset");
  Object.assign(own, { running: true, session: first.session, case: first.case, kept: Boolean(first.case), failed: 0, quit: false }); // the relay names the case it will keep
  fields.disabled = true;
  keepAwake();
  tell("own-said", 'The review is running: watch it under "The calculations", below. Keep this page open.');
  $("kept").textContent = `This report is kept under the name ${first.case}, with its calculations and its review. To have it deleted, send us that name through Feedback, at the top of this page.`;
  $("kept").hidden = !own.kept;
  $("shown-title").focus({ preventScroll: true });
  // What the wait for the model's answer says: what the relay says the model is writing, once it says so (`heard`).
  // The answer that takes the longest is the review itself.
  const thinking = (since, heard = null) => {
    const first = "The reviewer skill is reading your report, and deciding what to compute first. This can take a minute or two...";
    const next = "The reviewer skill is reading these results. It then asks for another calculation, or writes the review, which can take a minute or two...";
    const said = writing(heard);
    status(said?.words ?? (state.calls.length ? next : first), "busy", since, said?.count);
  };
  let asked = { given: null, at: Date.now() }; // the turn the page waits on: one that is given again keeps its time
  let waits = true; // the page waits for the model's answer: not while a call runs here, or a turn is to be given again
  let drop = null; // gives up the request of the turn the page waits on
  let ready = 0; // how many times in a row the relay said that turn has its answer, while the page still waits for it
  let drops = 0; // how many times the page gave up its wait for that turn's answer
  let over = false; // the review has ended here: a turn that waited to be given again is given no more
  $("stop").hidden = false; // before the status is brought to the screen: on a phone the button makes its line taller
  thinking(asked.at);
  $("steps-title").scrollIntoView(); // the form is above, and the review is made here: the page then follows it
  // A connection can die with no sign of it: the relay's answer is ready, and never comes. The relay says which
  // turn it has answered, so the page gives that request up and gives the turn again, which is answered at once.
  const hears = (heard, answered, given) => {
    if (heard?.writing) thinking(asked.at, heard);
    ready = answered && given === asked.given ? ready + 1 : 0;
    if (ready < LOST_ASKS || drops >= DROPS_MOST) return;
    drops += 1;
    drop?.abort();
  };
  const deaf = listen(first.session, () => waits, () => asked.given, hears);
  // The reader can stop the review: what the page waits on is given up, a calculation that runs is ended with
  // Python, and nothing more is asked or answered for it.
  const never = new Promise(() => {});
  let quit = null;
  const stopped = new Promise((_resolve, reject) => {
    quit = reject;
  });
  $("stop").onclick = () => {
    if (over) return;
    [own.quit, over, waits] = [true, true, false];
    $("stop").hidden = true;
    forget(); // a tab that is loaded again from here has no review to go on with
    status("Stopping the review...");
    drop?.abort();
    state.rows = state.rows.map((each) => (each.state === "running" ? { ...each, state: "stopped" } : each)); // its calculation ends with Python
    state.quit = true;
    draw();
    stopPython("the review was stopped");
    quit(Object.assign(new Error("you stopped the review"), { status: QUIT }));
  };
  // A turn that waits to be given again outlives a review that was stopped: it then gives nothing, and says nothing.
  const turn = (given) => {
    if (over) return never;
    if (asked.given !== given) [asked, drops] = [{ given, at: Date.now() }, 0];
    waits = true;
    thinking(asked.at);
    const send = () => {
      if (over) return never;
      [drop, ready] = [new AbortController(), 0];
      return ask("turn", given, fetch, drop.signal);
    };
    return present(send, { left, back });
  };
  const answer = (call) => {
    waits = false;
    return over ? never : answerHere(call);
  };
  const waiting = (ms) => {
    if (over) return;
    waits = false;
    status(`No answer came back. Nothing is lost: asking again in ${ms / 1000} seconds...`);
  };
  const cut = (err) => `The review stopped: ${sentence(err.message)}\nWe are sorry: the review was cut short, and the fault is not in your report.`;
  let end;
  let failed = null;
  try {
    end = await Promise.race([converse(first, answer, { turn, waiting, saved: remember, body }), stopped]).finally(deaf);
  } catch (err) {
    // The relay is told, so that it ends the review now and says whether the address has it back. It leaves an
    // answer the model is writing, which can take it a few seconds: it then says the model still answers, and
    // is asked again. One that has ended says how it ended, and a relay that cannot be reached says nothing.
    [failed, waits] = [err, false];
    end = await patiently(() => ask("stop", { session: first.session, status: err.status ?? 0 }), { again: lost, waits: [2000, 5000], still: 3000 }).catch(() => null);
  }
  // The review has ended at the relay, and nothing is left to stop: a review that passed is drawn, even when its
  // reader stopped it as it passed, or the answer that said so was lost.
  const stoppedHere = own.quit;
  over = true;
  $("stop").hidden = true;
  $("stop").onclick = null;
  try {
    if (end?.done === "passed" && own.review) {
      [own.quit, state.quit] = [false, false];
      await drawOwn();
    } else if (failed) showFaults(stoppedHere ? "You stopped the review.\nNo review was made of this report." : cut(failed), end?.again ? GIVEN_BACK : "", stoppedHere);
    else showFaults(`${end.said}\nNo review was made of this report.`, end.again ? GIVEN_BACK : "");
  } catch (err) {
    showFaults(cut(err));
  }
  forget();
  tell("own-said", "");
  Object.assign(own, { running: false, quit: false });
  keepAwake();
  await openDoor(); // the relay is asked again: this review held a place, and the day may have no room left
}

/** Send the report's text to the relay, and carry its review to the end. */
async function review(event) {
  event.preventDefault();
  if (own.running) return;
  const [email, code] = [$("email").value.trim(), $("code").value.trim()];
  if (!own.text) return tell("own-said", "Choose your report first.", "todo");
  if (!email || !$("email").checkValidity()) return tell("own-said", "Type your email address, and ask for the code.", "todo");
  if (!/^[0-9]{6}$/.test(code)) return tell("own-said", "Type the six digits of the code from the email.", "todo");
  const fields = $("own").querySelector("fieldset");
  Object.assign(own, { running: true, review: null });
  fields.disabled = true;
  tell("own-said", "Sending your report's text...");
  let first;
  try {
    // An answer that is lost on its way is asked for again: the relay gives the same review, and starts no second.
    const sent = { email, code, document: { kind: own.kind, text: own.text }, keep: $("keep").checked };
    const waiting = (ms) => tell("own-said", `No answer came back. Sending it again in ${ms / 1000} seconds...`);
    first = await patiently(() => ask("start", sent), { again: unheard, waiting });
  } catch (err) {
    tell("own-said", sentence(err.message), refusal(err));
    Object.assign(own, { running: false });
    fields.disabled = false;
    return;
  }
  $("code").value = ""; // a code is good for one review
  showOwn();
  await alone(first.session, () => carry(first));
}

/** Carry on with the review this tab was making when it was loaded again. */
async function resume() {
  const held = remembered();
  if (!held || own.running) return;
  await alone(held.session, async () => {
    Object.assign(own, { name: held.name, kind: held.kind, text: held.text, shape: held.shape ?? "", review: held.review });
    showOwn();
    const rows = recorded(held.calls, state.about).map((row) => ({ ...row, why: reason(held.why?.[row.id]) }));
    Object.assign(state, { calls: held.calls, rows });
    draw();
    await carry({ session: held.session, case: held.case }, held.body);
  });
}

/** A stored call as the page asks for it again: its id, its tool and its input, without what it gave before. */
const asked = ({ id, tool, input }) => ({ id, tool, input });

async function start() {
  try {
    const stored = await fetch("examples.json", { cache: "no-store" });
    if (!stored.ok) throw new Error(`The examples could not be read (HTTP ${stored.status}).`);
    const { tools, code, examples } = await stored.json();
    state.about = Object.fromEntries(tools.map((tool) => [tool.name, tool.about]));
    Object.assign(state, { code, examples });
    drawCounts(); // again, now that each tool's name can link to its code
    $("tools-count").textContent = String(tools.length);
    listExamples();
    route();
  } catch (err) {
    $("examples").replaceChildren(Object.assign(document.createElement("li"), { className: "error", textContent: String(err.message || err) }));
  }
  resume(); // after the examples: a table's row names its tool in the words they hold
}

/** What is on show, in a word or two that hold nothing of a reader's report: the form, an example by its name, or a review of the reader's own. */
const onShow = () => ($("shown").hidden ? "the form" : (state.example?.name ?? (state.table ? "your table" : "your report")));

// Feedback, from the button in the page's top line and from the review's ninth section: what the page adds names
// the build and what is on show, and no word of a report. The reader sees the list, and the screenshot, before Send.
installFeedback({
  context: () => ({
    commit: state.code?.commit ?? null,
    tab: `Second opinion: ${onShow()}`,
    browser: navigator.userAgent,
    window: `${window.innerWidth} x ${window.innerHeight}`,
  }),
  shows: "your report and its review",
});

$("run").addEventListener("click", () => run({ ...state.example, calls: state.example.calls.map(asked), known: true }));
$("copy-script").addEventListener("click", async () => {
  await navigator.clipboard.writeText(state.report.script);
  $("copied").textContent = "Copied.";
});
$("own").addEventListener("submit", review);
$("runs").addEventListener("submit", reviewRuns);
$("read-runs").addEventListener("click", () => readRuns());
$("runs-file").addEventListener("change", () => readRuns($("runs-file").files[0] ?? null));
$("runs-report").addEventListener("change", readReport);
$("file").addEventListener("change", chosen);
$("send-code").addEventListener("click", sendCode);
window.addEventListener("hashchange", route);
// The way to run it on a computer of your own is folded away: the link to it opens it, and so does its address.
const unfold = () => {
  $("yourself-more").open = true;
};
for (const link of document.querySelectorAll('a[href="#yourself"]')) link.addEventListener("click", unfold);
$("steps").querySelector("tbody").addEventListener("click", toggle);
if (location.hash === "#yourself") unfold();
// A tab that is loaded again carries on with its review, and one that is closed loses it: the browser asks first.
window.addEventListener("beforeunload", (event) => {
  if (own.running) event.preventDefault();
});

// For the browser tests, and for a reviewer that gives its calls one at a time: the page's state, and its runner.
window.__review = { state, run, own, runs };

start();
openDoor();
withRuns();
takeHanded();
