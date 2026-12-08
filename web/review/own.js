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

/**
 * Ask the relay for one step: "" to hear whether it takes reports, or "code", "start" or "turn" with what the step
 * takes. Resolves to its answer. A refusal is thrown in the relay's own words, with the HTTP status as `status`.
 */
export async function ask(step, body, send = fetch) {
  const options = body === undefined ? { cache: "no-store" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await send(step ? `${RELAY}/${step}` : RELAY, options);
  const reply = await response.json().catch(() => null);
  if (!reply?.ok) throw Object.assign(new Error(reply?.error ?? `the review service did not answer (HTTP ${response.status})`), { status: response.status });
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

/**
 * Carry one review from the relay's first answer to its end.
 *
 * `first` is what "start" gave: the review's `session`, and the calls the model asks for or how the review ended
 * already. `answer(asked)` resolves to what one call, {id, name, input}, gave here, as the relay takes it: with
 * `record`, the call's line of the trace when the review is kept as a case, and null when it is not.
 * `turn(body)` gives the relay a turn's results. The relay keeps nothing of a turn the model did not answer (HTTP
 * 502) or that it had no room for (503), so that turn is given again after each of `waits`: `waiting(ms)` is told,
 * and `pause(ms)` waits. Resolves to {done, said}: how the review ended, in a word and in a sentence.
 */
export async function converse(first, answer, { turn, waits = AGAIN, pause = (ms) => new Promise((go) => setTimeout(go, ms)), waiting = () => {} }) {
  let reply = first;
  while (reply.calls) {
    const results = {};
    for (const asked of reply.calls) results[asked.id] = await answer(asked);
    const body = { session: first.session, results };
    for (const ms of [...waits, null]) {
      try {
        reply = await turn(body);
        break;
      } catch (err) {
        if (ms === null || ![502, 503].includes(err.status)) throw err;
        waiting(ms);
        await pause(ms);
      }
    }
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
