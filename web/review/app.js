// The review page: a report of a designed experiment is checked with the tools of process-improve, each run in
// this browser's own Python, and the review is drawn once the last one ends. The table shows every call while it
// happens: its step, its tool, what the tool does, when it started, how long it took and how it ended. Rows known
// before the first call wait in grey and turn to the page's own ink as each runs; rows not known are added as
// their calls start. Nothing a reader gives the page leaves the device: the tools, the checker and the page that
// draws the review all run in the worker (worker.js, bootstrap.py).

import { STATES, clock, ended, planned, progress, started } from "./steps.js";

const $ = (id) => document.getElementById(id);

/** What the page holds: each tool's short line, the example, the table's rows, the calls made and the review drawn. */
const state = { about: {}, example: null, rows: [], known: true, calls: [], report: null };

// ---------------------------------------------------------------------------
// Python: the worker, or the test's native answers
// ---------------------------------------------------------------------------

let worker = null;
let next = 0;
const waiting = new Map();

function status(text, kind = "busy") {
  $("status").dataset.state = kind;
  $("status").querySelector(".status__text").textContent = text;
}

function startWorker() {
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
  $("progress").textContent = progress(state.rows, { known: state.known });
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
  frameReview(made.html);
  $("faults").hidden = true;
  $("review").hidden = false;
  $("report-section").hidden = false;
}

/** Say why no review is drawn: each fault the checker found, on its own line. */
function showFaults(reason) {
  const lines = reason.split("\n").filter(Boolean);
  $("faults").replaceChildren(...lines.map((line) => Object.assign(document.createElement("li"), { textContent: line })));
  $("faults").hidden = false;
  $("review").hidden = true;
  $("report-section").hidden = false;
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
  Object.assign(state, { known: Boolean(source.known), rows: source.known ? planned(source.calls, state.about) : [], calls: [], report: null });
  $("report-section").hidden = true;
  $("steps-section").hidden = false;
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
    $("progress").append(" ", Object.assign(document.createElement("a"), { href: "#report-title", textContent: "Read the report." }));
    status(`The report is ready: ${made.rating}.`, "ok");
  } catch (err) {
    showFaults(String(err.message || err));
    status("No report was drawn: the reason is under the table.", "error");
  }
  $("run").textContent = "Run the checks again";
  $("run").disabled = false;
}

async function start() {
  try {
    const [tools, example] = await Promise.all([
      call("api_tools"),
      fetch("example.json", { cache: "no-store" }).then((res) => {
        if (!res.ok) throw new Error(`example.json could not be read (HTTP ${res.status})`);
        return res.json();
      }),
    ]);
    state.about = Object.fromEntries(tools.tools.map((tool) => [tool.name, tool.about]));
    state.example = example;
    $("document").textContent = example.document;
    $("tools-count").textContent = String(tools.tools.length);
    if (window.__reviewNative) status("Ready", "ok");
    $("run").disabled = false;
  } catch (err) {
    if ($("status").dataset.state !== "error") status(String(err.message || err), "error");
  }
}

$("run").addEventListener("click", () => run({ ...state.example, known: true }));
$("copy-script").addEventListener("click", async () => {
  await navigator.clipboard.writeText(state.report.script);
  $("copied").textContent = "Copied.";
});

// For the browser tests, and for a reviewer that gives its calls one at a time: the page's state, and its runner.
window.__review = { state, run };

start();
