// The review page. It offers three ways to a second opinion on a report of a designed experiment: send in a report
// of your own (not open: the form in index.html is off, and says so), open one of three stored examples, or run the
// reviewer on a computer of your own (index.html says how). This file serves the examples.
//
// An example is a made-up report, the review of it and the record of the review's tool calls, all made before and
// written beside the page by the build (examples.json). Opening one draws all three from that file: no language
// model reads the report again, and Python does not start. A reader can then run the calculations again in this
// browser's own Python. The table shows every call while it happens: its step, its tool, what the tool does, when
// it started, how long it took and how it ended. Rows known before the first call wait in grey and turn to the
// page's own ink as each runs; rows not known are added as their calls start. The review is checked against what
// the calls gave here, and drawn again. Nothing leaves the device: the tools, the checker and the page that draws
// the review all run in the worker (worker.js, bootstrap.py).

import { KINDS, STATES, clock, ended, planned, progress, recorded, started } from "./steps.js";

const $ = (id) => document.getElementById(id);

/** What the page holds: each tool's short line, the examples, the one on show, the table's rows and its calls. */
const state = { about: {}, examples: [], example: null, rows: [], known: true, recorded: null, calls: [], report: null };

// ---------------------------------------------------------------------------
// Python: the worker, or the test's native answers
// ---------------------------------------------------------------------------

let worker = null;
let next = 0;
const waiting = new Map();

function status(text, kind = "busy") {
  $("status").hidden = false;
  $("status").dataset.state = kind;
  $("status").querySelector(".status__text").textContent = text;
}

function startWorker() {
  status("Starting Python in your browser...");
  const made = new Worker("worker.js", { type: "module" }); // Pyodide refuses a classic worker
  made.onmessage = ({ data }) => {
    if (data.status) return status(data.status, data.state);
    waiting.get(data.id)?.(data.reply);
    waiting.delete(data.id);
  };
  made.onerror = (event) => {
    event.preventDefault();
    status(`Could not start Python: ${event.message || "the page's worker did not load"}`, "error");
  };
  return made;
}

/** Call one of bootstrap.py's entry points; resolves to its answer, and throws the reason when it refuses. */
async function call(fn, payload = {}) {
  const text = window.__reviewNative
    ? await window.__reviewNative(fn, JSON.stringify(payload))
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
  if (row.settings) about.append(Object.assign(document.createElement("span"), { className: "steps__settings", textContent: row.settings }));
  const at = cell("steps__started", "", "Started");
  if (row.started) at.append(Object.assign(document.createElement("time"), { dateTime: row.started.toISOString(), textContent: clock(row.started) }));
  const took = cell("steps__took", row.ms === null ? "" : String(row.ms), "Took, ms");
  const ending = cell("steps__state", STATES[row.state]);
  line.append(cell("steps__step", String(row.step)), tool, about, at, took, ending);
  return line;
}

function draw() {
  $("steps").querySelector("tbody").replaceChildren(...state.rows.map(drawRow));
  $("steps").setAttribute("aria-busy", String(state.rows.some((row) => row.state === "running")));
  $("progress").textContent = progress(state.rows, { known: state.known, recorded: state.recorded });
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
 * color mode.
 */
function frameReview(html) {
  const frame = $("report");
  for (const watcher of watching.splice(0)) watcher.disconnect();
  const review = new DOMParser().parseFromString(html, "text/html");
  for (const dead of review.querySelectorAll("script, #copy, #copied")) dead.remove();
  for (const link of review.querySelectorAll('a[href^="https:"]')) link.setAttribute("target", "_blank");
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
  frameReview(made.html);
  $("faults").hidden = true;
  $("review").hidden = false;
}

/** Say why no review is drawn: each fault the checker found, on its own line. */
function showFaults(reason) {
  const lines = reason.split("\n").filter(Boolean);
  $("faults").replaceChildren(...lines.map((line) => Object.assign(document.createElement("li"), { textContent: line })));
  $("faults").hidden = false;
  $("review").hidden = true;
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
  Object.assign(state, { example, calls: example.calls, known: true, recorded: new Date(example.calls[0].started) });
  state.rows = recorded(example.calls, state.about);
  $("shown-title").textContent = example.review.title;
  $("shown-kind").textContent = `${KINDS[example.review.reading.state]}. It is made up, with faults put there on purpose.`;
  $("document").textContent = example.document;
  $("status").hidden = true;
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
  Object.assign(state, { known: Boolean(source.known), recorded: null, rows: source.known ? planned(source.calls, state.about) : [], calls: [], report: null });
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
    const made = await call("api_report", { review: source.review, calls: state.calls, document: source.document, link: source.link, said: source.said });
    showReview(made, source);
    $("progress").append(" ", Object.assign(document.createElement("a"), { href: "#report-title", textContent: "Read the review." }));
    status(`The review is ready: ${made.rating}.`, "ok");
  } catch (err) {
    showFaults(String(err.message || err));
    status("No review was drawn: the reason is under the table.", "error");
  }
  $("run").textContent = "Run the calculations again";
  $("run").disabled = false;
}

/** A stored call as the page asks for it again: its id, its tool and its input, without what it gave before. */
const asked = ({ id, tool, input }) => ({ id, tool, input });

async function start() {
  try {
    const stored = await fetch("examples.json", { cache: "no-store" });
    if (!stored.ok) throw new Error(`The examples could not be read (HTTP ${stored.status}).`);
    const { tools, examples } = await stored.json();
    state.about = Object.fromEntries(tools.map((tool) => [tool.name, tool.about]));
    state.examples = examples;
    $("tools-count").textContent = String(tools.length);
    listExamples();
    route();
  } catch (err) {
    $("examples").replaceChildren(Object.assign(document.createElement("li"), { className: "error", textContent: String(err.message || err) }));
  }
}

$("run").addEventListener("click", () => run({ ...state.example, calls: state.example.calls.map(asked), known: true }));
$("copy-script").addEventListener("click", async () => {
  await navigator.clipboard.writeText(state.report.script);
  $("copied").textContent = "Copied.";
});
$("own").addEventListener("submit", (event) => event.preventDefault()); // not open: nothing is sent anywhere
window.addEventListener("hashchange", route);

// For the browser tests, and for a reviewer that gives its calls one at a time: the page's state, and its runner.
window.__review = { state, run };

start();
