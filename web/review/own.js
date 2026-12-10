// A reader's own report, apart from the document: the steps of the review relay, the conversation with it while a
// review runs, and the study that the review's link opens.
//
// The relay (deploy/factorial/review_relay.py, behind the site's web server) holds the language model, which has
// no tools. This browser has the tools, and no model. So the relay hands over each call the model asks for, the
// page answers it in its own Python (bootstrap.py's api_answer), and the relay gives the model that answer. The
// review is done when a check made here passes. This module touches no document, so it is tested under Node.js.

import { LINK_KEY, checkCampaign, packCampaign, studyFormat } from "../campaign.js";

/** Where the relay answers. */
export const RELAY = "/api/review";

/** The address a study opens at: a review made on a preview of the site links to the site itself. */
export const SITE = "https://factori.al/";

/** The largest file a report is read from, in bytes (MAX_FILE in bootstrap.py). */
export const MAX_FILE = 10 * 2 ** 20;

/** Words of the relay or of Python as a sentence: theirs start small, and end with no full stop. */
export function sentence(words) {
  const said = String(words ?? "").trim();
  return said && `${said[0].toUpperCase()}${said.slice(1)}${/[.!?]$/.test(said) ? "" : "."}`;
}

/** How long the page waits for an answer of the relay's, in ms: a turn waits for the model, which has 300 seconds. */
export const ANSWER_MS = 60_000;
export const TURN_MS = 330_000;

/** The status the page gives "stop" when its reader stopped the review (QUIT in the relay). */
export const QUIT = 499;

/** One signal that ends when either of two does: a request's time limit, and the page giving the request up. */
function either(limit, drop) {
  if (!limit || !drop) return limit ?? drop ?? undefined;
  const both = new AbortController();
  for (const each of [limit, drop]) {
    if (each.aborted) both.abort(each.reason);
    each.addEventListener("abort", () => both.abort(each.reason), { once: true });
  }
  return both.signal;
}

/**
 * Ask the relay for one step: "" to hear whether it takes reports, or "code", "start", "turn", "stop" or "progress"
 * with what the step takes. Resolves to its answer. A refusal is thrown in the relay's own words, with the HTTP status as
 * `status`, and `heard` says the words are the relay's: a proxy that answers in its place is not heard, nor is an
 * answer that was cut off on its way. A request that got no answer has no status: it failed on its way, or it was
 * given up after `TURN_MS` (a turn) or `ANSWER_MS`, so that a connection that died in silence cannot hold a review.
 * `drop` is a signal with which the page gives the request up itself: what is thrown then says `dropped`.
 */
export async function ask(step, body, send = fetch, drop = null) {
  const options = body === undefined ? { cache: "no-store" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const signal = either(AbortSignal.timeout?.(step === "turn" ? TURN_MS : ANSWER_MS), drop); // an old browser has no time limit, and waits
  const unanswered = (words, more) => Object.assign(new Error(words, more), { dropped: Boolean(drop?.aborted) });
  let response;
  try {
    response = await send(step ? `${RELAY}/${step}` : RELAY, { ...options, signal });
  } catch (err) {
    throw unanswered(err.name === "TimeoutError" ? "the review service did not answer in time" : "the review service could not be reached", { cause: err });
  }
  const reply = await response.json().catch(() => null);
  if (!reply?.ok) throw Object.assign(unanswered(reply?.error ?? `the review service did not answer (HTTP ${response.status})`), { status: response.status, heard: Boolean(reply) });
  return reply;
}

/**
 * Whether the form is open to this reader, from what the relay says of itself: "closed" when it has no budget, or
 * answers nothing; "full" when it has one and takes no report right now; "open" otherwise. During a trial the relay
 * takes reports from a few addresses only, and the form opens only at the page's address with "?trial" after it.
 */
export function door(info, search = "") {
  if (!info?.set_up) return "closed";
  if (info.trial && !new URLSearchParams(search).has("trial")) return "closed";
  return info.open ? "open" : "full";
}

/** How long the page waits before it gives the relay a turn again, in ms: once for each wait. */
export const AGAIN = [5000, 20000, 60000];

/** While the model still answers a turn: how long the page waits to ask again, in ms, and how many times it asks. */
export const STILL = 10000;
export const STILL_MOST = 120;

/**
 * Whether a request got no answer of the relay's at all: it failed on its way, a proxy answered in its place, or
 * the answer was cut off before its end.
 */
export const unheard = (err) => !err.heard;

/**
 * Whether a turn got no answer that the page can go on with: none of the relay's (`unheard`), or HTTP 502 or above,
 * which are the relay's own words for a model that did not answer and for no room.
 */
export const lost = (err) => unheard(err) || err.status >= 502;

/**
 * Send the relay a request that it answers the same when it is given twice, until an answer comes: resolves to it.
 *
 * `send()` makes the request. When `again(err)` says its answer did not come, it is sent again after each of
 * `waits`: `waiting(ms)` is told, and `pause(ms)` waits. An answer that was lost may still be in the making: the
 * relay then says so (HTTP 409), and the page asks again each `still` ms, which uses up no wait. Any other
 * refusal, and the one after the last wait, is thrown.
 */
export async function patiently(send, { again = lost, waits = AGAIN, still = STILL, pause = (ms) => new Promise((go) => setTimeout(go, ms)), waiting = () => {} } = {}) {
  const left = { waits: [...waits], stills: STILL_MOST };
  for (;;) {
    try {
      return await send();
    } catch (err) {
      const making = err.status === 409 && left.stills-- > 0;
      const ms = making ? still : again(err) ? left.waits.shift() : undefined;
      if (ms === undefined) throw err;
      if (!making) waiting(ms);
      await pause(ms);
    }
  }
}

/**
 * Send a request, and send it again each time no answer came while the page was put away. A phone or a tablet
 * that shows another app freezes the page and closes its connection, while the relay goes on with the review: so
 * the reader loses nothing, and this uses up no wait of `patiently`. `left()` says whether the page was hidden
 * since `left` was last asked, `back()` resolves once the page is on the screen, and `said()` is told before the
 * request is sent again. A request that the page gave up itself (`dropped`: the relay said its answer was ready,
 * and it did not come) is sent again in the same way. An answer of the relay's, and any other failure with the
 * page on the screen, are thrown.
 */
export async function present(send, { left, back, said = () => {} }) {
  for (;;) {
    left(); // what was before this request is not its absence
    try {
      return await send();
    } catch (err) {
      if (err.heard || !(err.dropped || left())) throw err;
      await back();
      said();
    }
  }
}

/**
 * Whether the relay has answered the turn that holds these results. "progress" gives `answered`, the ids of the
 * results of the last turn it answered. A page that still waits for that turn's answer has lost it on its way.
 */
export const same = (ids, answered) => Array.isArray(answered) && answered.length === ids.length && ids.every((id) => answered.includes(id));

/** What a review's parts hold, as the status says them: the relay names the part the model has reached. */
export const PARTS = {
  schema_version: "its version",
  title: "its title",
  summary: "its summary",
  findings: "what it found",
  reading: "how it read your report",
  checks: "the design and the analysis",
  claims: "the report's numbers, computed again",
  conclusions: "whether the conclusions follow",
  next_steps: "what to do next",
  not_checked: "what it did not check",
};

/** The kinds of line that make one block with the lines of that kind after them: a list, a table, a page as set. */
const JOINED = new Set(["i", "r", "c", "s"]);

/**
 * A report that was read from a file, in the blocks the page draws. `shape` holds one character for each line of
 * `text`, which says what the line is (bootstrap.py's PARAGRAPH and the others): a heading by its level, a
 * paragraph, an item of a list, a row of a table, a mark of where a page or a sheet starts, a line of a page as it
 * was set. Returns [{kind, lines}]: a blank line makes no block, and ends the one before it. A line the shape
 * says nothing of is a paragraph.
 */
export function shaped(text, shape) {
  const blocks = [];
  let before = " ";
  text.split("\n").forEach((line, at) => {
    const kind = shape[at] ?? "p";
    if (kind === before && JOINED.has(kind)) blocks.at(-1).lines.push(line);
    else if (kind !== " ") blocks.push({ kind, lines: [line] });
    before = kind;
  });
  return blocks;
}

/**
 * The cells of one row of a table that was read from a Word file: bootstrap.py joins them with " | ", and a line
 * loses the spaces at its ends, so a row whose first or last cell is empty starts or ends at the bar itself.
 */
export const cells = (line) => ` ${line} `.split(" | ").map((cell) => cell.trim());

/**
 * What the status says while the model writes its answer, from what the relay's "progress" gave: `words`, which
 * change only when the model starts something else, so a screen reader reads out a handful of them, and `count`,
 * how much is written, which changes all the time and goes beside the clock. Null when the relay says nothing to
 * tell: the model is not asked now, or has written nothing yet.
 */
export function writing(heard, locale) {
  if (!heard?.writing) return null;
  const { tool, part, reached, parts } = heard;
  const words = {
    thinking: "The reviewer skill is working out its next step...",
    text: "The reviewer skill is working out its next step...",
    spec: `The reviewer skill is looking up how ${tool || "a tool"} is called...`,
    call: `The reviewer skill is writing the input of ${tool ? `${tool}, its next calculation` : "its next calculation"}...`,
    check: `The reviewer skill is writing the review${reached ? `, part ${reached} of ${parts}${PARTS[part] ? `: ${PARTS[part]}` : ""}` : ""}...`,
    revise: `The reviewer skill is correcting the review${PARTS[part] ? `: ${PARTS[part]}` : ""}...`,
  }[heard.writing];
  if (!words) return null;
  return { words, count: heard.characters > 0 ? `${heard.characters.toLocaleString(locale)} characters written` : "" };
}

/**
 * Carry one review from the relay's first answer to its end.
 *
 * `first` is what "start" gave: the review's `session` and no call yet, so the first turn holds no result, and the
 * model is first asked by it. `answer(asked)` resolves to what one call, {id, name, input}, gave here, as the relay
 * takes it: with `record`, the call's line of the trace when the review is kept as a case, and null when it is not.
 * `turn(body)` gives the relay a turn's results. A turn may be given twice: the relay keeps nothing of one the model
 * did not answer, and answers one it has answered as it did before. So each turn is given `patiently`, with what is
 * left of the options. `saved(body)` is told of each turn before it is first given: a page that is loaded again
 * passes the last one as `body`, which is given again, and the review goes on from the relay's answer to it.
 * Resolves to {done, said}: how the review ended, in a word and in a sentence.
 */
export async function converse(first, answer, { turn, saved = () => {}, body = null, ...patience }) {
  let [reply, next] = [first, body];
  while (next || reply.calls) {
    if (!next) {
      const results = {};
      for (const asked of reply.calls) results[asked.id] = await answer(asked);
      next = { session: first.session, results };
      saved(next);
    }
    const given = next;
    reply = await patiently(() => turn(given), patience);
    next = null;
  }
  return reply;
}

/** What a call gave when this page's Python could not answer it at all: the model is told so, and can go on. */
export const unanswered = (reason) => ({
  output: `The call could not be made in the reader's browser: ${reason}`,
  error: true,
  outcome: "crashed",
  seconds: 0,
  refused_parts: 0,
  passed: false,
  record: null,
});

/** The most characters of one call's line of the trace that go to a kept case (the relay takes RECORD_CHARACTERS). */
export const RECORD_MOST = 100_000;

/**
 * One call's line of the trace, as it goes to the relay to be kept with a case. A longer line goes without what the
 * tool gave, which is nearly all of it, and says how long that was: the call's input is there to run it again.
 */
export function kept(record) {
  if (JSON.stringify(record).length <= RECORD_MOST) return record;
  const { output, ...rest } = record;
  return { ...rest, output: null, output_characters: JSON.stringify(output).length };
}

/** The parts of a design that a study keeps, and the longest title it takes (checkCampaign in ../campaign.js). */
const KEPT = ["spec", "columns", "rows", "model", "n_runs", "facts", "outside_range"];
const TITLE_MOST = 200;

/**
 * The study a review's link opens, as the site's build makes one (_campaign in scripts/build_web_app.py): the design
 * the app's own Python made of the review's runs, and a result, or a blank, for each run.
 */
export function studyOf({ title, design, responses }) {
  return {
    v: studyFormat(design.spec),
    title: String(title).slice(0, TITLE_MOST),
    design: Object.fromEntries(KEPT.map((key) => [key, design[key]])),
    responses,
    sources: responses.map((value) => (value === null ? null : "entered")),
    model: "",
  };
}

/** The link that opens a study in Factorial. The study is checked first, as the app checks any link it is given. */
export async function linkTo(study) {
  checkCampaign(study);
  return `${SITE}${LINK_KEY}${await packCampaign(study)}`;
}
