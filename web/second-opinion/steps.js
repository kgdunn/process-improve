// The review page's table of tool calls, apart from the document: which rows it holds, what state each is in, and
// the words and numbers a row shows. A row waits (grey), runs, and ends one of four ways. When the calls are known
// before the first one runs, every row is there from the start; when they are not, a row is added as its call
// starts. A stored review's calls were made before: their rows show what the record of each holds. A tool that is
// called again says how its call differs from the one before, so that no two rows read the same. This module
// touches no document, so it is tested under Node.js.

/** What a row's last column says for each state: the four endings are the trace's own outcomes. */
export const STATES = {
  waiting: "Waiting",
  running: "Running",
  ok: "Done",
  refused: "Refused",
  invalid: "Not accepted",
  crashed: "Failed",
  stopped: "Stopped", // by the reader, while it ran: it is no outcome of a call, and no call is recorded for it
};

/** How a call that did not end as "Done" ended, for the line under the table: what follows "Step 3". */
export const ENDINGS = {
  refused: "was refused: the tool answered that it cannot work with this input",
  invalid: "was not accepted: the input did not match what the tool takes",
  crashed: "failed: the tool stopped on a fault of its own",
};

/** The longest line of a call's settings that a row shows. */
export const SETTINGS_MOST = 140;

/** Whether a value of a call's input is a setting, which a row shows, and not data: a short value, or a short list. */
const brief = (value) => ["string", "number", "boolean"].includes(typeof value) && String(value).length <= 40;
const setting = (value) => brief(value) || (Array.isArray(value) && value.length > 0 && value.length <= 6 && value.every(brief));

/** Whether a value of a call's input is data: a table of runs, or anything else that holds more than a short list. */
const data = (value) => typeof value === "object" && value !== null && !setting(value);

/** A setting as a row can show it: a long text, such as a model's formula, by its start. */
const clipped = (value) => (typeof value === "string" && value.length > 40 ? `${value.slice(0, 39)}…` : value);

/** The parts of a row's second line, as one line that is no longer than a row shows. */
function inLine(parts) {
  const line = parts.join(" · ");
  return line.length > SETTINGS_MOST ? `${line.slice(0, SETTINGS_MOST - 1)}…` : line;
}

/**
 * A call's settings in a line, apart from its data: each short value, or short list of words, of its input
 * ("analysis_type: anova, residual_diagnostics"). A table of runs is left out.
 */
export function settings(input = {}) {
  const named = Object.entries(input).filter(([, value]) => setting(value));
  return inLine(named.map(([key, value]) => `${key}: ${[value].flat().join(", ")}`));
}

/**
 * What a row says when its tool was called before, in the row `before`: how this call differs from that one, in
 * place of the tool's line a second time. Its settings are the ones it changed, and the ones it left out.
 */
function again(input = {}, before) {
  const was = before.input ?? {};
  const other = Object.keys(input).filter((key) => JSON.stringify(input[key]) !== JSON.stringify(was[key]));
  const set = other.filter((key) => !data(input[key]));
  const left = Object.keys(was).filter((key) => !(key in input));
  const how = [other.length > set.length && "on other data", (set.length || left.length) && "with other settings"].filter(Boolean);
  const changed = settings(Object.fromEntries(set.map((key) => [key, clipped(input[key])])));
  return {
    about: how.length ? `As step ${before.step}, ${how.join(" and ")}` : `The same call as step ${before.step}`,
    settings: inLine([changed, left.length ? `without ${left.join(", ")}` : ""].filter(Boolean)),
  };
}

/**
 * A row for a call that has not started: its step, its tool, what the tool does, and its settings. `rows` are the
 * rows before it: the last of them for the same tool is the call this one is told apart from.
 */
function row(call, step, about, rows) {
  const before = [...rows].reverse().find((each) => each.tool === call.tool);
  const said = before ? again(call.input, before) : { about: about[call.tool] ?? "", settings: settings(call.input) };
  return { step, id: call.id, tool: call.tool, input: call.input, ...said, why: reason(call.why), state: "waiting", started: null, ms: null };
}

/** The most characters of a call's reason that a row shows. */
export const WHY_MOST = 240;

/**
 * Why a call is made, as the reviewer skill says it of a reader's own report: one line, cut where it is too long
 * for a row. A stored call has none.
 */
export function reason(why) {
  const line = typeof why === "string" ? why.replace(/\s+/g, " ").trim() : "";
  return line.length > WHY_MOST ? `${line.slice(0, WHY_MOST - 1).trimEnd()}…` : line;
}

/** The rows of calls known before the first runs: all of them, waiting. */
export const planned = (calls, about) => calls.reduce((rows, call) => [...rows, row(call, rows.length + 1, about, rows)], []);

/** The rows once a call has started at the time `at`: its own row runs, or, were it not planned, a new one does. */
export function started(rows, call, about, at) {
  const known = rows.some((each) => each.id === call.id);
  const all = known ? rows : [...rows, row(call, rows.length + 1, about, rows)];
  return all.map((each) => (each.id === call.id ? { ...each, state: "running", started: at } : each));
}

/** The rows once a call has ended: its row takes the trace's outcome and the time Python measured, in milliseconds. */
export function ended(rows, record) {
  const state = record.outcome in STATES ? record.outcome : "crashed";
  return rows.map((each) => (each.id === record.id ? { ...each, state, ms: Math.round(record.seconds * 1000) } : each));
}

/** The rows of calls made before, as the record of each holds it: when it started, how long it took, how it ended. */
export const recorded = (calls, about) => calls.reduce((rows, call) => ended(started(rows, call, about, new Date(call.started)), call), []);

/** A value of JSON on one line, with room after each comma and colon. */
const inline = (value) => {
  if (Array.isArray(value)) return `[${value.map(inline).join(", ")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value).map(([key, each]) => `${JSON.stringify(key)}: ${inline(each)}`).join(", ")}}`;
  return JSON.stringify(value) ?? "null";
};

/**
 * A call's input or output, laid out to be read: anything that fits in `width` characters stays on one line, so a
 * run of a design is one line and a matrix is one line for each of its rows. A text is shown as it is.
 */
export function pretty(value, width = 72, indent = "") {
  if (typeof value === "string" && !indent) return value;
  const line = inline(value);
  if (value === null || typeof value !== "object" || indent.length + line.length <= width) return line;
  const deeper = `${indent}  `;
  const parts = Array.isArray(value) ? value.map((each) => pretty(each, width, deeper)) : Object.entries(value).map(([key, each]) => `${JSON.stringify(key)}: ${pretty(each, width, deeper)}`);
  return `${Array.isArray(value) ? "[" : "{"}\n${parts.map((part) => deeper + part).join(",\n")}\n${indent}${Array.isArray(value) ? "]" : "}"}`;
}

const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;

/**
 * The text of `pretty`, cut into pieces to color: each is [kind, text], where the kind is "key", "string", "number",
 * "word" (true, false or null) or "" for what stands between them. Together the pieces are the text, whole.
 */
export function tokens(text) {
  const pieces = [];
  let at = 0;
  for (const found of text.matchAll(TOKEN)) {
    const [, quoted, colon, word, number] = found;
    if (found.index > at) pieces.push(["", text.slice(at, found.index)]);
    if (quoted) pieces.push([colon ? "key" : "string", quoted], ...(colon ? [["", colon]] : []));
    else pieces.push([word ? "word" : "number", word ?? number]);
    at = found.index + found[0].length;
  }
  if (at < text.length) pieces.push(["", text.slice(at)]);
  return pieces;
}

/** What kind of report a review read, by the state the review gives it. */
export const KINDS = {
  plan_only: "A plan, with no results yet",
  data_no_analysis: "Results, with no analysis yet",
  analysis_done: "A finished analysis",
};

/** The day of a date, as a sentence says it: 8 December 2026. */
export const day = (date) => date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });

/** The time of day a call started, to the second, as the reader's own clock shows it: 14:03:07. */
export function clock(date) {
  const two = (n) => String(n).padStart(2, "0");
  return `${two(date.getHours())}:${two(date.getMinutes())}:${two(date.getSeconds())}`;
}

/** How long a wait has lasted, as a stopwatch shows it: 0:07, 2:05. */
export const elapsed = (ms) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/**
 * The line under the table: how far the calls have got, and once all have ended, how long they took together.
 * `recorded` is the date of calls that were made before, when the review was: the line then says so. `quit` says
 * the reader stopped the review, and `made` that the review is written: no step is waited for.
 */
export function progress(rows, { known, recorded = null, quit = false, made = false }) {
  const done = rows.filter((each) => each.ms !== null);
  const running = rows.find((each) => each.state === "running");
  if (running) return `Step ${running.step}${known ? ` of ${rows.length}` : ""}: ${running.tool} is running.`;
  const stopped = rows.find((each) => each.state === "stopped");
  if (stopped) return `Step ${stopped.step}: ${stopped.tool} was stopped.`;
  if (quit && !rows.length) return "No step ran.";
  if (made && !rows.length) return "No tool was run: the review needed no calculation.";
  if (!rows.length || done.length < rows.length) return known ? `${plural(rows.length, "step")} to run.` : "Waiting for the first step.";
  const total = done.reduce((sum, each) => sum + each.ms, 0);
  const apart = rows.filter((each) => each.state !== "ok");
  const said = apart.map((each) => `Step ${each.step} ${ENDINGS[each.state]}.`);
  const ran = recorded ? `ran on ${day(recorded)}, when the review was made, in ${total} ms.` : `ran on this device in ${total} ms.`;
  return [`${plural(rows.length, "step")} ${ran}`, ...said].join(" ");
}
