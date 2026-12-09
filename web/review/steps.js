// The review page's table of tool calls, apart from the document: which rows it holds, what state each is in, and
// the words and numbers a row shows. A row waits (grey), runs, and ends one of four ways. When the calls are known
// before the first one runs, every row is there from the start; when they are not, a row is added as its call
// starts. A stored review's calls were made before: their rows show what the record of each holds. This module
// touches no document, so it is tested under Node.js.

/** What a row's last column says for each state: the four endings are the trace's own outcomes. */
export const STATES = {
  waiting: "Waiting",
  running: "Running",
  ok: "Done",
  refused: "Refused",
  invalid: "Not accepted",
  crashed: "Failed",
};

/** How a call that did not end as "Done" ended, for the line under the table: what follows "Step 3". */
export const ENDINGS = {
  refused: "was refused: the tool answered that it cannot work with this input",
  invalid: "was not accepted: the input did not match what the tool takes",
  crashed: "failed: the tool stopped on a fault of its own",
};

/** The longest line of a call's settings that a row shows. */
export const SETTINGS_MOST = 140;

/**
 * A call's settings in a line, apart from its data: each short value, or short list of words, of its input. Two
 * calls of one tool then read apart ("analysis_type: anova, residual_diagnostics"), and a table of runs is left out.
 */
export function settings(input = {}) {
  const short = (value) => ["string", "number", "boolean"].includes(typeof value) && String(value).length <= 40;
  const parts = [];
  for (const [key, value] of Object.entries(input)) {
    if (short(value)) parts.push(`${key}: ${value}`);
    else if (Array.isArray(value) && value.length && value.length <= 6 && value.every(short)) parts.push(`${key}: ${value.join(", ")}`);
  }
  const line = parts.join(" · ");
  return line.length > SETTINGS_MOST ? `${line.slice(0, SETTINGS_MOST - 1)}…` : line;
}

/** A row for a call that has not started: its step, its tool, what the tool does, and its settings. */
function row(call, step, about) {
  return {
    step,
    id: call.id,
    tool: call.tool,
    about: about[call.tool] ?? "",
    settings: settings(call.input),
    state: "waiting",
    started: null,
    ms: null,
  };
}

/** The rows of calls known before the first runs: all of them, waiting. */
export const planned = (calls, about) => calls.map((call, at) => row(call, at + 1, about));

/** The rows once a call has started at the time `at`: its own row runs, or, were it not planned, a new one does. */
export function started(rows, call, about, at) {
  const known = rows.some((each) => each.id === call.id);
  const all = known ? rows : [...rows, row(call, rows.length + 1, about)];
  return all.map((each) => (each.id === call.id ? { ...each, state: "running", started: at } : each));
}

/** The rows once a call has ended: its row takes the trace's outcome and the time Python measured, in milliseconds. */
export function ended(rows, record) {
  const state = record.outcome in STATES ? record.outcome : "crashed";
  return rows.map((each) => (each.id === record.id ? { ...each, state, ms: Math.round(record.seconds * 1000) } : each));
}

/** The rows of calls made before, as the record of each holds it: when it started, how long it took, how it ended. */
export const recorded = (calls, about) => calls.reduce((rows, call) => ended(started(rows, call, about, new Date(call.started)), call), []);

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

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/**
 * The line under the table: how far the calls have got, and once all have ended, how long they took together.
 * `recorded` is the date of calls that were made before, when the review was: the line then says so.
 */
export function progress(rows, { known, recorded = null }) {
  const done = rows.filter((each) => each.ms !== null);
  const running = rows.find((each) => each.state === "running");
  if (running) return `Step ${running.step}${known ? ` of ${rows.length}` : ""}: ${running.tool} is running.`;
  if (!rows.length || done.length < rows.length) return known ? `${plural(rows.length, "step")} to run.` : "Waiting for the first step.";
  const total = done.reduce((sum, each) => sum + each.ms, 0);
  const apart = rows.filter((each) => each.state !== "ok");
  const said = apart.map((each) => `Step ${each.step} ${ENDINGS[each.state]}.`);
  const ran = recorded ? `ran on ${day(recorded)}, when the review was made, in ${total} ms.` : `ran on this device in ${total} ms.`;
  return [`${plural(rows.length, "step")} ${ran}`, ...said].join(" ");
}
