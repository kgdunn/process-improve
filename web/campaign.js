// A campaign as the page keeps it: one design, its results, where they came from, and the model
// they are analyzed with. The page saves each one in this browser (store.js) and can carry one
// in a link, compressed into the part of the address after "#", which a browser never sends to
// any server. Nothing here touches the document, so tests/web/js runs it under Node.
//
// A campaign read back, from this browser or from a link someone sent, is checked field by
// field before the page uses any of it: a link is text anyone can write.

import { SIGNIFICANCE_LEVELS } from "./numbers.js";

/**
 * The latest format of a campaign this page reads; one of a later format is refused, not guessed at. Each study is
 * saved in the lowest format that holds it (studyFormat), so a page from before a format opens every study it can.
 * Format 2 holds a study of one factor, which a page of format 1 could not analyze. Format 3 holds a categorical
 * factor that lists its levels: three or more, or two that read as numbers, which an earlier page would misread.
 * Format 4 holds a study of more than FEW_FACTORS factors, whose factor list an earlier page refuses as too long.
 * Format 5 holds the settings the reader kept from the what-if panel, which an earlier page would drop on its next save.
 * Format 6 holds a curve each run gives (``spec.curve`` and ``curves``), which an earlier page would drop too.
 * Format 7 holds the runs set aside from a fit, and format 8 the targets and the windows typed in Learn: dropped too.
 * Format 9 holds the study a study builds on (``builds_on``), which links the rounds of a campaign: dropped too.
 * Format 10 holds the planned settings of the runs made at other settings (``planned``): dropped too, and with them
 * the way back to the plan.
 * Format 11 holds a design that sets a factor once for a group of runs (``options.hard_to_change``), whose list of
 * factors an earlier page refuses as no setting of a design.
 * Format 12 holds the settings of a study (``settings``), such as the color map its charts are drawn in. From this
 * format on, a page keeps a setting it does not know and takes no notice of it, so a later setting that only changes
 * how a study looks needs no format of its own. A setting that changes a number or a verdict still does.
 * Format 13 holds a significance level of a study's own, which an earlier page would judge at 0.05.
 * Format 14 holds what the study's trade-off chart shows (``trade``), which an earlier page would drop.
 * Format 15 holds a factor's possible range (``possible`` in the design), past which no run can be made: an earlier
 * page would drop it and offer such runs.
 * Format 16 holds how each run is made, in the reader's own words (``procedure``): dropped too.
 * Format 17 holds a goal whose desirability is the smooth curve (``shape`` "smooth" in ``goals``), a shape an earlier
 * page does not know: it would refuse the study as one it cannot read, and not say that a later page can.
 * Format 18 holds a design whose runs come in two kinds of plot (``options.very_hard_to_change``), whose second
 * column of plots an earlier page would not read, and whose factors set once for each plot it would judge wrongly.
 * Format 19 holds a response that is pass and fail, or a count (``kind`` in its description), whose results an
 * earlier page would fit as measured amounts.
 */
export const CAMPAIGN_VERSION = 19;

/** The format of a study of one factor; a study of more factors keeps format 1. */
export const ONE_FACTOR_FORMAT = 2;

/** The format of a study with a categorical factor that lists its levels; two labels alone keep an earlier format. */
export const LEVELS_FORMAT = 3;

/** The format of a study of more than FEW_FACTORS factors; a study of fewer keeps an earlier format. */
export const MANY_FACTORS_FORMAT = 4;

/** The format of a study with settings kept from the what-if panel (``what_if``); a study without keeps an earlier format. */
export const WHAT_IF_FORMAT = 5;

/** The format of a study that measures a curve on each run; a study without one keeps an earlier format. */
export const CURVE_FORMAT = 6;

/** The format of a study with runs set aside from a fit (``set_aside``); a study without any keeps an earlier format. */
export const SET_ASIDE_FORMAT = 7;

/** The format of a study that keeps a response's target or its window, typed in Learn (``targets``, ``windows``). */
export const TARGETS_FORMAT = 8;

/** The format of a study that builds on an earlier one (``builds_on``); a study that stands alone keeps an earlier format. */
export const ROUNDS_FORMAT = 9;

/** The format of a study with a run made at settings that differ from the plan (``planned``). */
export const PLANNED_FORMAT = 10;

/** The format of a study whose design sets a factor once for a group of runs, a whole plot (``options.hard_to_change``). */
export const WHOLE_PLOT_FORMAT = 11;

/** The format of a study with settings of its own (``settings``); a study with none keeps an earlier format. */
export const SETTINGS_FORMAT = 12;

/**
 * The format of a study judged at a significance level of its own (``settings.significance_level``). The level
 * changes what the study finds, so a page from before the setting refuses the study and never judges it at 0.05.
 */
export const SIGNIFICANCE_FORMAT = 13;

/** The format of a study that keeps what its trade-off chart shows (``trade``): its axes, limits, levels and choice. */
export const TRADE_FORMAT = 14;

/** The format of a study whose factors have a possible range (``possible``): settings past it cannot be made. */
export const POSSIBLE_FORMAT = 15;

/** The format of a study that says how each run is made (``procedure``), and the most characters of it a study holds. */
export const PROCEDURE_FORMAT = 16;
export const PROCEDURE_HELD = 2000;

/** The format of a study with a goal whose desirability is the smooth curve (``shape`` "smooth" in ``goals``). */
export const SMOOTH_FORMAT = 17;

/** The format of a study whose runs come in two kinds of plot (``options.very_hard_to_change``). */
export const TWO_PLOTS_FORMAT = 18;

/** The format of a study with a response that is pass and fail, or a count. */
export const KINDS_FORMAT = 19;

/** What a study's trade-off chart colors its points by when it is the overall desirability, as app.js names it. */
export const OVERALL_D = "(D)";

/** The most settings a study holds, known to this page or not. */
export const SETTINGS_HELD = 32;

/** The most factors a study of format 3 or earlier holds: a page of those formats refuses more. */
export const FEW_FACTORS = 12;

/** The most points along a curve a study reads each run's curve at; mirrors bootstrap.MAX_CURVE_POINTS. */
export const CURVE_POINTS_HELD = 1000;

/**
 * The lowest format that holds a study of this specification, which the study is saved in. ``study`` holds what it
 * keeps besides its runs and results, under the study's own keys: ``what_if``, ``set_aside``, ``targets``, ``windows``,
 * ``builds_on``, ``planned``, ``settings``, ``trade``, ``procedure`` and ``goals``.
 */
export function studyFormat(spec, study = {}) {
  const { what_if: kept = [], set_aside: setAside = {}, targets = {}, windows = {}, builds_on: builtOn = [], planned = {} } = study;
  if ([spec.response_info, ...(spec.responses ?? [])].some((info) => info?.kind)) return KINDS_FORMAT;
  if (spec.options?.very_hard_to_change?.length) return TWO_PLOTS_FORMAT;
  if (Object.values(study.goals ?? {}).some((goal) => goal.shape === "smooth")) return SMOOTH_FORMAT;
  if (study.procedure) return PROCEDURE_FORMAT;
  if (Object.keys(spec.possible ?? {}).length) return POSSIBLE_FORMAT;
  if (Object.keys(study.trade ?? {}).length) return TRADE_FORMAT;
  if (study.settings?.significance_level !== undefined) return SIGNIFICANCE_FORMAT;
  if (Object.keys(study.settings ?? {}).length) return SETTINGS_FORMAT;
  if (spec.options?.hard_to_change?.length) return WHOLE_PLOT_FORMAT;
  if (Object.keys(planned).length) return PLANNED_FORMAT;
  if (builtOn.length) return ROUNDS_FORMAT;
  if (Object.keys(targets).length || Object.keys(windows).length) return TARGETS_FORMAT;
  if (Object.values(setAside).some((runs) => runs.length)) return SET_ASIDE_FORMAT;
  if (spec.curve) return CURVE_FORMAT;
  if (kept.length) return WHAT_IF_FORMAT;
  if (spec.factors.length > FEW_FACTORS) return MANY_FACTORS_FORMAT;
  if (spec.factors.some((f) => Array.isArray(f.levels))) return LEVELS_FORMAT;
  return spec.factors.length === 1 ? ONE_FACTOR_FORMAT : 1;
}

/** The most factors a study has; mirrors bootstrap.MAX_FACTORS, as logic.js does. */
export const FACTORS_HELD = 40;

/** The most columns of a run sheet: every factor, and room for the responses and its orders, blocks and marks. */
const COLUMNS_HELD = FACTORS_HELD + 20;

/** Where a link carries its campaign: the address's fragment, after this. */
export const LINK_KEY = "#c=";

/**
 * Where Factorial leaves a study's run sheet for Second opinion (second-opinion/), in the browser's storage: {title, text},
 * the text as CSV. "Get a second opinion", beside the run sheet, writes it and opens that page at "#runs"; the page
 * takes it out once, and reads it as a table that was pasted.
 */
export const HANDED = "second-opinion-runs";

/** The most a link may unpack to: a campaign of the largest designs the page makes is far smaller. */
const MAX_BYTES = 2 ** 20;

/** The named models the analysis offers, a mixture's Scheffé models last; "" is the model the design was made for. */
export const MODELS = ["", "main_effects", "interactions", "quadratic", "scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic"];

/** What a study may aim to learn: the models designs are compared on; mirrors process_improve.experiments.compare.MODELS. */
export const AIMS = ["main_effects", "interactions", "main_quadratic", "quadratic"];

/** What the reader can want of the response; mirrors bootstrap.GOALS. */
const GOAL_VALUES = ["maximize", "minimize", "target", "learn"];

/** What a response can be besides a measured amount; mirrors bootstrap.RESULT_KINDS. */
const KIND_VALUES = ["pass_fail", "count"];

/** The most units a run of a pass and fail response tests; mirrors bootstrap.MAX_TRIALS. */
export const TRIALS_HELD = 100000;

const SOURCES = ["simulated", "entered", null];

/** Refuse a campaign, saying what is wrong with it. */
function refuse(what) {
  throw new Error(`This design could not be opened: ${what}.`);
}

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const isText = (v, most = 200) => typeof v === "string" && v.length <= most;
const isFiniteNumber = (v) => typeof v === "number" && Number.isFinite(v);

function text(value, what, most = 200) {
  if (!isText(value, most)) refuse(`${what} is not text`);
  return value;
}

function list(value, what, most) {
  if (!Array.isArray(value)) refuse(`${what} is not a list`);
  if (value.length > most) refuse(`${what} is too long`);
  return value;
}

/** A level as the page holds it: a number, or a label for a categorical factor. */
function level(value, what) {
  if (isFiniteNumber(value) || isText(value, 64)) return value;
  return refuse(`${what} is neither a number nor a label`);
}

/** The most levels a categorical factor takes, and the longest label; mirror logic.js MAX_LEVELS and LABEL_MOST. */
export const MAX_LEVELS = 8;
export const LABEL_MOST = 64;

/** A categorical factor's levels: two to MAX_LEVELS labels, each once; two of them are its low and high too. */
function levels(f, i) {
  const all = list(f.levels, `factor ${i + 1}'s levels`, MAX_LEVELS).map((v) => text(v, `a level of factor ${i + 1}`, LABEL_MOST));
  if (all.length < 2 || new Set(all).size < all.length) refuse(`factor ${i + 1}'s levels are not two or more labels, each once`);
  return { type: "categorical", levels: all, ...(all.length === 2 ? { low: all[0], high: all[1] } : {}), units: "" };
}

function factor(f, i) {
  if (!isObject(f)) refuse(`factor ${i + 1} is not a factor`);
  const name = text(f.name, `factor ${i + 1}'s name`, 64);
  if (f.type !== undefined || f.levels !== undefined) {
    if (f.type !== "categorical") refuse(`factor ${i + 1}'s type is unknown`);
    return { name, ...levels(f, i) };
  }
  return {
    name,
    low: level(f.low, `factor ${i + 1}'s low level`),
    high: level(f.high, `factor ${i + 1}'s high level`),
    units: f.units === undefined ? "" : text(f.units, `factor ${i + 1}'s units`, 32),
  };
}

/**
 * The settings the design was made with: numbers, short text, or the true and false Python reads back (``crossed``
 * only these); and the factors that are hard to change and very hard to change, lists of names, which Python checks
 * against the study's factors.
 */
function options(value) {
  if (value === undefined || value === null) return {};
  if (!isObject(value)) refuse("the design's settings are not settings");
  const out = {};
  for (const [key, v] of Object.entries(value)) {
    if (!/^[a-z_]{1,32}$/.test(key)) refuse(`the design's setting ${JSON.stringify(key).slice(0, 40)} is unknown`);
    if (key === "hard_to_change" || key === "very_hard_to_change") {
      const words = key === "hard_to_change" ? "hard to change" : "very hard to change";
      out[key] = list(v, `the factors that are ${words}`, FACTORS_HELD).map((name) => text(name, `a factor that is ${words}`, 64));
      continue;
    }
    // Whether the plots cross is read as true or false alone: the text "false" would read as true in JavaScript.
    if (key === "crossed" && typeof v !== "boolean") refuse("the design's setting crossed is not true or false");
    if (!(isFiniteNumber(v) || isText(v, 64) || typeof v === "boolean")) refuse(`the design's setting ${key} is not a value`);
    out[key] = v;
  }
  return out;
}

/**
 * A study's settings, such as ``colour_map``: each a short text, a number, or true or false, under a name in small
 * letters. A setting this page does not know is kept as it came and has no effect here, so a study from a later
 * page opens, and is saved again with it. What a setting this page knows may hold is for the page to judge where
 * it is used: a color map it lacks is drawn as the default.
 */
export function studySettings(value) {
  if (value === undefined || value === null) return {};
  if (!isObject(value)) refuse("its settings are not settings");
  const entries = Object.entries(value);
  if (entries.length > SETTINGS_HELD) refuse("its settings are too many");
  for (const [key, v] of entries) {
    if (!/^[a-z][a-z_]{0,31}$/.test(key)) refuse(`its setting ${JSON.stringify(key).slice(0, 40)} has no name the page reads`);
    if (!(isFiniteNumber(v) || isText(v, 64) || typeof v === "boolean")) refuse(`its setting ${key} is not a value`);
  }
  // A look the page lacks is drawn as the default; a level it lacks would change what the study finds, so it is refused.
  const level = value.significance_level;
  if (level !== undefined && !SIGNIFICANCE_LEVELS.includes(level)) refuse(`it is judged at a significance level this page does not offer, ${JSON.stringify(level)}`);
  return Object.fromEntries(entries);
}

/**
 * What a design's specification says of its response besides its column's name: the reader's own
 * name for it, its units, the goal, and the numbers the reader knows of it. A field of the wrong
 * kind is refused; a goal this page does not know is dropped, so a later page can add one.
 */
function responseInfo(value) {
  if (!isObject(value)) refuse("the response's description is not one");
  const out = {};
  if (value.label !== undefined) out.label = text(value.label, "the response's name", 64);
  if (value.units !== undefined) out.units = text(value.units, "the response's units", 32);
  if (GOAL_VALUES.includes(value.goal)) out.goal = value.goal;
  // A kind this page does not know is refused, not dropped: dropped, its results would be fitted as measured amounts.
  if (value.kind !== undefined && value.kind !== null) {
    if (!KIND_VALUES.includes(value.kind)) refuse("the response's kind is not one this page knows");
    out.kind = value.kind;
  }
  if (value.trials !== undefined && value.trials !== null) {
    const whole = Number.isInteger(value.trials) && value.trials >= 1 && value.trials <= TRIALS_HELD;
    if (out.kind !== "pass_fail" || !whole) refuse("the response's number tested in each run is not one");
    out.trials = value.trials;
  }
  for (const key of ["target", "typical", "noise", "smallest_change"]) {
    if (value[key] === undefined || value[key] === null) continue;
    const positive = key === "noise" || key === "smallest_change";
    if (!isFiniteNumber(value[key]) || (positive && value[key] <= 0)) refuse(`the response's ${key.replace("_", " ")} is not a number`);
    out[key] = value[key];
  }
  return out;
}

/**
 * The most limits a study can have on its settings, and the most characters of a limit and of its note:
 * as bootstrap.py holds them, and logic.js (tests/web/page/test_parity.py keeps the three in step).
 */
export const LIMITS_HELD = { count: 8, expression: 500, note: 80 };

/** A control character, which no limit or note typed on the page holds. */
const CONTROL = /[\u0000-\u001f\u007f]/;

/**
 * The limits on a study's settings, checked for their shape only: Python reads each one when it is used.
 * Each is its text, its type when that is one Python writes, and its note when it has one; anything else
 * is dropped, and a list that is not one of limits is refused.
 */
export function checkConstraints(value) {
  const limits = list(value, "the limits on the settings", LIMITS_HELD.count);
  return limits.map((c, i) => {
    if (!isObject(c)) refuse(`limit ${i + 1} is not a limit`);
    const expression = text(c.expression, `limit ${i + 1}`, LIMITS_HELD.expression);
    if (CONTROL.test(expression)) refuse(`limit ${i + 1} is not one line of text`);
    const out = { expression };
    if (c.type === "linear" || c.type === "nonlinear") out.type = c.type;
    if (c.note !== undefined && c.note !== "") {
      out.note = text(c.note, `limit ${i + 1}'s note`, LIMITS_HELD.note);
      if (CONTROL.test(out.note)) refuse(`limit ${i + 1}'s note is not one line of text`);
    }
    return out;
  });
}

/**
 * The most settings a study keeps from the what-if panel, and the most characters of the name each is kept under:
 * as bootstrap.py holds them (tests/web/page/test_parity.py keeps the two in step).
 */
export const SCENARIOS_HELD = { count: 20, name: 80 };

/**
 * The settings the reader kept from the what-if panel, each under a name, checked for their shape only: a name of one
 * line, each name once, and each setting a number or a level, by its factor's name. Whether they still fit the
 * factors is judged where the page lists them (best.js scenarioProblem), so a study edited since still opens.
 */
function keptSettings(value) {
  const kept = list(value, "the kept settings", SCENARIOS_HELD.count).map((s, i) => {
    if (!isObject(s) || !isObject(s.settings)) refuse(`kept settings ${i + 1} are not a name and settings`);
    const name = text(s.name, `the name of kept settings ${i + 1}`, SCENARIOS_HELD.name);
    if (!name.trim() || CONTROL.test(name)) refuse(`the name of kept settings ${i + 1} is not one line of text`);
    const settings = Object.entries(s.settings);
    if (settings.length > FACTORS_HELD) refuse(`kept settings ${i + 1} set too many factors`);
    return { name, settings: Object.fromEntries(settings.map(([f, v]) => [text(f, "a factor's name", 64), level(v, `the setting of ${f}`)])) };
  });
  if (new Set(kept.map((s) => s.name)).size !== kept.length) refuse("two of its kept settings share a name");
  return kept;
}

/** The most studies a study builds on. The page writes one; the list leaves room for a study that joins two. */
export const BUILT_ON_HELD = 4;

/**
 * The studies a study builds on, checked for their shape: each the ``id`` that names the earlier study for good, the
 * ``sha256`` of its runs and results when this one was built on it (study-file.js runsDigest; null when the browser
 * could not work one out), and its ``title`` then, which names the round where the earlier study itself is not at
 * hand. Whether that study is in this browser, and whether it has changed since, is judged where the page lists the
 * rounds (roundsOf).
 */
export function checkBuiltOn(value) {
  if (value === undefined || value === null) return [];
  return list(value, "the studies it builds on", BUILT_ON_HELD).map((one, i) => {
    if (!isObject(one)) refuse(`study ${i + 1} it builds on is not named`);
    const id = text(one.id, `the name of study ${i + 1} it builds on`, 100);
    if (!id.trim() || CONTROL.test(id)) refuse(`the name of study ${i + 1} it builds on is not one line of text`);
    const digest = one.sha256 === undefined || one.sha256 === null ? null : text(one.sha256, `the digest of study ${i + 1} it builds on`, 64);
    if (digest !== null && !/^[0-9a-f]{64}$/.test(digest)) refuse(`the digest of study ${i + 1} it builds on is not a SHA-256`);
    const title = one.title === undefined || one.title === null ? "" : text(one.title, `the title of study ${i + 1} it builds on`, 200);
    return { id, sha256: digest, ...(title ? { title } : {}) };
  });
}

/**
 * The rounds of the campaign a study belongs to, the first round first: the study it builds on and those before
 * that, itself, and every study built on any of them, each with the ``round`` it is. ``records`` are the studies
 * this browser keeps, each with its ``id``; ``id`` names the study on the page. A round is ``{ id, round, title,
 * record }``. One this browser does not keep ends the walk back: it is named from the link to it, ``missing``,
 * with no record. ``digests`` gives the digest of each record's runs and results by its id (study-file.js
 * runsDigest): a round built on runs that have changed since is ``stale``. A study that stands alone is one round.
 */
export function roundsOf(records, id, digests = new Map()) {
  const byId = new Map(records.map((record) => [record.id, record]));
  const parent = (record) => record.builds_on?.[0] ?? null;
  let first = byId.get(id);
  if (!first) return [];
  const walked = new Set([first.id]); // a file written by hand may name two studies as each other's parent
  while (parent(first) && byId.has(parent(first).id) && !walked.has(parent(first).id)) {
    first = byId.get(parent(first).id);
    walked.add(first.id);
  }
  const lost = parent(first) && !byId.has(parent(first).id) ? parent(first) : null;
  const rounds = lost ? [{ id: lost.id, round: 1, title: lost.title ?? "", record: null, missing: true }] : [];
  const listed = new Set();
  const list = (record, round) => {
    if (listed.has(record.id)) return;
    listed.add(record.id);
    const on = parent(record);
    const known = on && on.sha256 && digests.get(on.id);
    rounds.push({ id: record.id, round, title: record.title ?? "", record, ...(known && known !== on.sha256 ? { stale: true } : {}) });
    const later = records.filter((one) => parent(one)?.id === record.id).sort((a, b) => (a.created ?? 0) - (b.created ?? 0));
    for (const one of later) list(one, round + 1);
  };
  list(first, lost ? 2 : 1);
  return rounds;
}

/**
 * The best result so far among some results, for a response's goal: the greatest to maximize, the least to minimize,
 * the nearest to a target. ``info`` is the response as the brief describes it (its ``goal`` and ``target``). Returns
 * ``{ value, run }``, the run by its place on the run sheet; null with no result yet, or a goal that names no best
 * (to learn, or a target not typed).
 */
export function bestResult(responses, info = {}) {
  const short = shortOf(info);
  const got = (responses ?? []).map((value, run) => ({ value, run })).filter((one) => isFiniteNumber(one.value));
  if (!short || !got.length) return null;
  return got.reduce((best, one) => (short(one.value) < short(best.value) ? one : best));
}

/**
 * How the runs along a path of steepest ascent stand, from their results in the path's order (null for a run not yet
 * made) and the response's goal: the path is followed while each run does better than the one before. ``best`` is
 * the place of the best run so far, ``worse`` that of the first run that did worse than the run before it (the
 * path stops there), and ``next`` that of the run to make next; each null when there is none.
 */
export function pathVerdict(values, info = {}) {
  const short = shortOf(info);
  const blank = values.findIndex((value) => !isFiniteNumber(value));
  const made = blank < 0 ? values.length : blank;
  if (!short || !made) return { best: null, worse: null, next: values.length ? 0 : null };
  let worse = null;
  for (let i = 1; i < made && worse === null; i++) if (short(values[i]) > short(values[i - 1])) worse = i;
  return { best: (worse ?? made) - 1, worse, next: worse === null && made < values.length ? made : null };
}

/** How far a result falls short of a response's goal, as a function of the result: the less, the better. Null for a goal that names no best. */
function shortOf(info = {}) {
  const target = info.target === "" || info.target === null || info.target === undefined ? NaN : Number(info.target);
  if (info.goal === "target") return Number.isFinite(target) ? (v) => Math.abs(v - target) : null;
  return { maximize: (v) => -v, minimize: (v) => v }[info.goal] ?? null;
}

/**
 * Every run of a campaign's rounds that has a result for its round's first response, round by round and each round
 * in the order its runs were made: ``{ round, run, value, at }``, the run by its place on its round's run sheet.
 * ``at`` is where the run was made in the two factors of ``pair``, by their names, or null for a round whose run
 * sheet lacks one of them (or with no pair asked for). A round this browser does not keep has no runs here.
 */
export function campaignRuns(rounds, pair = null) {
  return rounds.flatMap((one) => {
    if (!one.record) return [];
    const { columns, rows } = one.record.design;
    const places = pair ? pair.map((name) => columns.indexOf(name)) : [];
    const there = (row) => (pair && places.every((place) => place >= 0 && isFiniteNumber(row[place])) ? places.map((place) => row[place]) : null);
    return one.record.responses
      .map((value, run) => ({ round: one.round, run, value, at: there(rows[run]) }))
      .filter((made) => isFiniteNumber(made.value));
  });
}

/**
 * The best result so far after each of some runs, in their order, for a response's goal (see bestResult); null
 * throughout for a goal that names no best.
 */
export function bestSoFar(runs, info = {}) {
  const short = shortOf(info);
  let best = null;
  return runs.map(({ value }) => {
    if (!short) return null;
    best = best === null || short(value) < short(best) ? value : best;
    return best;
  });
}

/**
 * What a move costs, in runs, beside the runs the study has already: "8 more runs: 23 in this study". There is no
 * budget to hold it against. What a campaign may spend is often decided a round at a time, and a good first round
 * frees more, so the page states the price and leaves the judging to the reader. With no ``made``, the runs are a
 * new study's own and nothing is added up: "15 runs".
 */
export function priceWords(runs, made = null) {
  const price = `${runs} ${made === null ? "" : "more "}run${runs === 1 ? "" : "s"}`;
  return made === null ? price : `${price}: ${made + runs} in this study`;
}

/**
 * The runs a campaign holds so far, in words, from its rounds (see roundsOf): every run of every round this browser
 * keeps, whether or not it has its result. A round that is not kept here is not counted, and the words say so.
 */
export function campaignSoFar(rounds) {
  const kept = rounds.filter((one) => one.record);
  const runs = kept.reduce((sum, one) => sum + one.record.design.rows.length, 0);
  const numbers = new Set(rounds.map((one) => one.round)).size;
  const missing = kept.length < rounds.length;
  return (
    `${missing ? "At least " : ""}${runs} runs so far in this campaign, over ${numbers} rounds.` +
    (missing ? " A round that is not in this browser is not counted." : "")
  );
}

/** The most responses a study measures; mirrors bootstrap.MAX_RESPONSES, as logic.js does. */
export const RESPONSES_HELD = 5;

/**
 * A study's responses, when it lists several: each its column's name and its description, the first being the
 * study's ``response``. A study of one response lists none, as before the page measured several.
 */
function responseList(value, first) {
  const listed = list(value, "the responses", RESPONSES_HELD);
  const out = listed.map((r, i) => {
    if (!isObject(r)) refuse(`response ${i + 1} is not a response`);
    return { name: text(r.name, `response ${i + 1}'s name`, 64), ...responseInfo(Object.fromEntries(Object.entries(r).filter(([k]) => k !== "name"))) };
  });
  if (out.length < 2 || out[0].name !== first) refuse("its responses do not start with its response");
  if (new Set(out.map((r) => r.name)).size !== out.length) refuse("two of its responses share a name");
  return out;
}

/** The names of a checked specification's responses, the first first. */
const responseNames = (s) => (s.responses ? s.responses.map((r) => r.name) : [s.response]);

function spec(value) {
  if (!isObject(value)) refuse("it holds no design");
  const factors = list(value.factors, "the factor list", FACTORS_HELD).map(factor);
  if (factors.length < 1) refuse("it has no factors");
  const out = {
    design_type: text(value.design_type, "the design type", 40),
    factors,
    response: text(value.response ?? "y", "the response's name", 64),
    model: text(value.model ?? "", "the design's model", 40),
    options: options(value.options),
  };
  if (value.version !== undefined) out.version = value.version;
  if (value.response_info !== undefined && value.response_info !== null) out.response_info = responseInfo(value.response_info);
  if (value.responses !== undefined && value.responses !== null) {
    out.responses = responseList(value.responses, out.response);
    const { name: _, ...first } = out.responses[0]; // the list describes the first response, as response_info does
    if (Object.keys(first).length) out.response_info = first;
    else delete out.response_info;
  }
  if (AIMS.includes(value.aim)) out.aim = value.aim;
  if (value.constraints !== undefined && value.constraints !== null) {
    const limits = checkConstraints(value.constraints);
    if (limits.length) out.constraints = limits;
  }
  if (value.analysis_transforms !== undefined && value.analysis_transforms !== null) {
    const kept = transforms(value.analysis_transforms, responseNames(out));
    if (Object.keys(kept).length) out.analysis_transforms = kept;
  }
  if (value.curve !== undefined && value.curve !== null) out.curve = curveOf(value.curve);
  if (value.possible !== undefined && value.possible !== null) {
    const kept = possibleOf(value.possible, factors);
    if (Object.keys(kept).length) out.possible = kept;
  }
  return out;
}

/**
 * Each numeric factor's possible range, by its name: the lowest and highest settings the process can take, either
 * null. Python checks that the factor's range lies inside it.
 */
function possibleOf(value, factors) {
  if (!isObject(value)) refuse("its possible ranges are not ranges");
  const numeric = new Set(factors.filter((f) => !f.levels && typeof f.low === "number").map((f) => f.name));
  const out = {};
  for (const [name, bounds] of Object.entries(value)) {
    if (!numeric.has(name)) refuse(`a possible range is for ${JSON.stringify(name).slice(0, 40)}, which is no numeric factor`);
    if (!Array.isArray(bounds) || bounds.length !== 2 || !bounds.every((b) => b === null || isFiniteNumber(b))) {
      refuse(`the possible range of ${name} is not two numbers or blanks`);
    }
    if (bounds.some((b) => b !== null)) out[name] = [...bounds];
  }
  return out;
}

/**
 * The curve each run gives, as bootstrap._checked_curve takes it: the reader's words for it and its units, and its
 * ``argument``, what the points along it are, with their ``values``: 3 to CURVE_POINTS_HELD numbers, each above the
 * one before. Every run is read at the same points.
 */
function curveOf(value) {
  if (!isObject(value) || !isObject(value.argument)) refuse("its curve is not one");
  const words = (of, what) => ({
    ...(of.label === undefined ? {} : { label: text(of.label, `${what}'s name`, 64) }),
    ...(of.units === undefined ? {} : { units: text(of.units, `${what}'s units`, 32) }),
  });
  const values = list(value.argument.values, "the points along its curve", CURVE_POINTS_HELD);
  if (values.length < 3 || !values.every((v, i) => isFiniteNumber(v) && (i === 0 || v > values[i - 1]))) {
    refuse("the points along its curve are not 3 or more numbers, each above the one before");
  }
  return { ...words(value, "the curve"), argument: { ...words(value.argument, "the points along the curve"), values: [...values] } };
}

/** Each run's curve: null until it is read, else one number, or a blank, per point along the curve. */
function curvesOf(value, n, points) {
  if (value === undefined || value === null) return Array(n).fill(null);
  if (list(value, "its curves", n).length !== n) refuse("its curves are not one per run");
  return value.map((curve) => {
    if (curve === null) return null;
    const read = list(curve, "a run's curve", points);
    if (read.length !== points || !read.every((v) => v === null || isFiniteNumber(v))) {
      refuse("a run's curve is not one number, or a blank, per point along it");
    }
    return [...read];
  });
}

/** The transforms a study's responses are analyzed with, by their columns (keys of bootstrap.TRANSFORMS). */
export const TRANSFORMS = ["log", "sqrt", "inverse"];

/**
 * Each response's transform, as a study keeps it in its design's specification: one of TRANSFORMS, by a response's
 * column. A transform the page does not offer is refused; one of a response the study no longer measures is dropped,
 * as bootstrap._checked_transforms drops it.
 */
function transforms(value, names) {
  if (!isObject(value)) refuse("its responses' transforms are not a list by response");
  const out = {};
  for (const [name, transform] of Object.entries(value)) {
    if (!TRANSFORMS.includes(transform)) refuse(`the transform ${JSON.stringify(transform).slice(0, 40)} is unknown`);
    if (names.includes(name)) out[name] = transform;
  }
  return out;
}

/**
 * The model to analyze with: "" (the design's own), a named model, or {terms}, each a list of factor names. Terms
 * the search for a simpler model picked from the study's results are marked ``picked``, so a later visit says so
 * still; a page from before the mark reads the terms and leaves it out.
 */
export function checkModel(value, factorNames) {
  if (typeof value === "string") {
    if (!MODELS.includes(value)) refuse(`the model ${JSON.stringify(value).slice(0, 40)} is unknown`);
    return value;
  }
  if (!isObject(value)) refuse("the model is neither a name nor a list of terms");
  const terms = list(value.terms, "the model's terms", 200).map((term) => {
    const names = list(term, "a term", 3);
    if (names.length < 1 || !names.every((n) => factorNames.includes(n))) refuse("a term names a factor the design lacks");
    return [...names];
  });
  return value.picked === true ? { terms, picked: true } : { terms };
}

/** What the design is, as Python described it when it was made: its center runs and a sentence per fact. */
function facts(value) {
  if (value === undefined || value === null) return null;
  if (!isObject(value)) refuse("the design's facts are not facts");
  return {
    center_runs: Number.isInteger(value.center_runs) && value.center_runs >= 0 ? value.center_runs : 0,
    notes: list(value.notes ?? [], "the design's notes", 50).map((note) => text(note, "a note on the design", 2000)),
  };
}

/** One response's simulated process: its terms, its noise and seed, its equation and the factors it leaves out. */
function process(value) {
  if (!isObject(value)) refuse("its simulation is not one");
  const truth = list(value.truth, "the true process", 100).map((t) => {
    if (!isObject(t) || !isText(t.term, 100) || !isFiniteNumber(t.coefficient)) refuse("a term of the true process is not one");
    return { term: t.term, coefficient: t.coefficient };
  });
  if (!isFiniteNumber(value.sigma) || !Number.isInteger(value.seed)) refuse("its simulation's noise or seed is not a number");
  return {
    sigma: value.sigma,
    seed: value.seed,
    equation: text(value.equation ?? "", "the true process's equation", 4000),
    inactive: list(value.inactive ?? [], "the inactive factors", FACTORS_HELD).map((n) => text(n, "an inactive factor", 64)),
    truth,
  };
}

/**
 * The process the results were simulated from: the first response's, as for a study of one response, and with
 * several, each later response's in ``more``, by its column (``later`` names them).
 */
function simulation(value, later = []) {
  if (value === undefined || value === null) return null;
  const first = process(value);
  const out = {
    scenario: text(value.scenario ?? "", "the simulated process", 40),
    label: text(value.label ?? "", "the simulated process's name", 100),
    sigma: first.sigma,
    seed: first.seed,
    equation: first.equation,
    inactive: first.inactive,
    truth: first.truth,
  };
  if (value.more !== undefined && value.more !== null) {
    if (!isObject(value.more) || !Object.keys(value.more).every((name) => later.includes(name))) refuse("its simulation names a response it does not measure");
    out.more = Object.fromEntries(Object.entries(value.more).map(([name, one]) => [name, process(one)]));
  }
  return out;
}

/**
 * Check a campaign read back from this browser or from a link, and return a copy holding only
 * what the page uses, or throw an Error saying, in a sentence the page can show, what is wrong.
 */
export function checkCampaign(data) {
  if (!isObject(data)) refuse("it is not a design");
  if (!Number.isInteger(data.v) || data.v < 1 || data.v > CAMPAIGN_VERSION) {
    refuse(`it was saved in format ${JSON.stringify(data.v)}, and this page reads formats 1 to ${CAMPAIGN_VERSION}`);
  }
  if (!isObject(data.design)) refuse("it holds no design");
  const design = data.design;
  const s = spec(design.spec);
  const columns = list(design.columns, "the run sheet's columns", COLUMNS_HELD).map((c) => text(c, "a column's name", 64));
  const names = responseNames(s);
  for (const name of [...s.factors.map((f) => f.name), ...names]) {
    if (!columns.includes(name)) refuse(`the run sheet has no column ${JSON.stringify(name)}`);
  }
  const rows = list(design.rows, "the run sheet", 2000).map((row) => {
    if (list(row, "a run", columns.length).length !== columns.length) refuse("a run does not fill the run sheet's columns");
    return row.map((cell) => (cell === null || isFiniteNumber(cell) || isText(cell, 64) ? cell : refuse("a cell of the run sheet is not a value")));
  });
  if (rows.length < 1) refuse("it has no runs");
  const n = rows.length;
  const [responses, sources] = results(data.responses, data.sources, n);
  const factorNames = s.factors.map((f) => f.name);
  const kept = data.what_if === undefined || data.what_if === null ? [] : keptSettings(data.what_if);
  const aside = setAside(data.set_aside, names, n);
  const [targets, windows] = [typedTargets(data.targets, names), typedWindows(data.windows, names)];
  const built = checkBuiltOn(data.builds_on);
  const planned = plannedSettings(data.planned, s.factors, n);
  const settings = studySettings(data.settings);
  const trade = tradeKept(data.trade, names, s.factors);
  // How each run is made, in the reader's words: any text, of several lines, or none.
  const procedure = data.procedure === undefined || data.procedure === null ? "" : text(data.procedure, "its procedure", PROCEDURE_HELD);
  const later = names.length > 1 ? laterResults(data, names.slice(1), n, factorNames, names[0]) : {};
  const { goals } = later;
  const out = {
    v: studyFormat(s, { what_if: kept, set_aside: aside, targets, windows, builds_on: built, planned, settings, trade, procedure, goals }),
    title: data.title === undefined ? "" : text(data.title, "its title", 200),
    design: {
      spec: s,
      columns,
      rows,
      model: text(design.model ?? s.model, "the design's model", 40),
      n_runs: n,
      facts: facts(design.facts),
      outside_range: list(design.outside_range ?? [], "the factors outside their ranges", FACTORS_HELD).map((name) =>
        text(name, "a factor outside its range", 64),
      ),
    },
    responses,
    sources,
    simulation: simulation(data.simulation, names.slice(1)),
    simulate: simulateSettings(data.simulate),
    model: checkModel(data.model ?? "", factorNames),
  };
  Object.assign(out, later);
  if (data.source !== undefined && data.source !== null) out.source = studySource(data.source);
  if (kept.length) out.what_if = kept;
  if (Object.keys(aside).length) out.set_aside = aside;
  if (Object.keys(targets).length) out.targets = targets;
  if (Object.keys(windows).length) out.windows = windows;
  if (built.length) out.builds_on = built;
  if (Object.keys(planned).length) out.planned = planned;
  if (Object.keys(settings).length) out.settings = settings;
  if (Object.keys(trade).length) out.trade = trade;
  if (procedure) out.procedure = procedure;
  if (s.curve) out.curves = curvesOf(data.curves, n, s.curve.argument.values.length);
  return out;
}

/**
 * Where a study from the design catalog comes from, as the catalog wrote it (build_web_app.study_source): the
 * source's citation, where it prints the runs, that place's web address, the study's id in the catalog and how many
 * of the numbers the source prints Learn shows beside its own. The address must be a web page's and the id a file
 * name's, since the page links to the one and fetches catalog/printed/<id>.json by the other.
 */
function studySource(data) {
  if (!isObject(data)) refuse("its source is not a citation");
  const url = text(data.url ?? "", "its source's address", 500);
  if (url && !/^https?:\/\/[^\s]+$/.test(url)) refuse("its source's address is not a web address");
  const catalog = text(data.catalog ?? "", "its id in the catalog", 120);
  if (catalog && !/^[\w.-]+$/.test(catalog)) refuse("its id in the catalog is not one the catalog gives");
  const printed = data.printed ?? 0;
  if (!Number.isInteger(printed) || printed < 0) refuse("the count of its printed numbers is not a count");
  return { cite: text(data.cite, "its source's citation", 500), where: text(data.where ?? "", "where its source prints it"), url, catalog, printed };
}

/**
 * The runs set aside from each response's fit: for a response's column, the places on the run sheet (from 0) of the
 * runs its model is fitted without. Their results stay on the run sheet. A response with none set aside is left out.
 */
/**
 * The planned settings of the runs made at other settings: for a run, by its place on the run sheet, each numeric
 * factor's planned setting where the run was made at another. The run sheet holds the settings the runs were made at.
 */
function plannedSettings(data, factors, n) {
  if (data === undefined || data === null) return {};
  if (!isObject(data)) refuse("its planned settings are not listed by run");
  const numeric = factors.filter((f) => !Array.isArray(f.levels) && isFiniteNumber(f.low)).map((f) => f.name);
  const out = {};
  for (const [index, row] of Object.entries(data)) {
    if (!/^\d{1,4}$/.test(index) || Number(index) >= n) refuse("a planned setting is of a run the run sheet does not have");
    if (!isObject(row)) refuse("a run's planned settings are not listed by factor");
    for (const [name, value] of Object.entries(row)) {
      if (!numeric.includes(name)) refuse("a planned setting is of a factor that takes no number");
      if (!isFiniteNumber(value)) refuse("a planned setting is not a number");
    }
    if (Object.keys(row).length) out[Number(index)] = { ...row };
  }
  return out;
}

function setAside(data, names, n) {
  if (data === undefined || data === null) return {};
  if (!isObject(data)) refuse("its runs set aside are not listed by response");
  const out = {};
  for (const [name, runs] of Object.entries(data)) {
    if (!names.includes(name)) refuse(`it sets runs aside for ${JSON.stringify(name)}, which the study does not measure`);
    const places = list(runs, "the runs set aside", n);
    if (!places.every((i) => Number.isInteger(i) && i >= 0 && i < n)) refuse("a run set aside is not one of the run sheet's");
    const sorted = [...new Set(places)].sort((a, b) => a - b);
    if (sorted.length) out[name] = sorted;
  }
  return out;
}

/** What a study keeps by its responses' columns, as pairs: refused when it names a response the study does not measure. */
/**
 * What a study's trade-off chart shows, as Learn left it: the responses on its axes (``across``, ``up``), what colors
 * its points (``colour``: a response, or the overall desirability), each response's limits (``limits``, its two ends,
 * null for one open), the level each categorical factor is drawn at (``levels``), and the settings chosen
 * (``chosen``, by factor). The settings tried are not kept: Learn draws them again, and finds the choice among them.
 */
function tradeKept(value, names, factors) {
  if (value === undefined || value === null) return {};
  if (!isObject(value)) refuse("its trade-off chart is not described");
  const out = {};
  for (const axis of ["across", "up"]) {
    if (value[axis] === undefined) continue;
    if (!names.includes(value[axis])) refuse(`its trade-off chart's ${axis} axis is no response it measures`);
    out[axis] = value[axis];
  }
  if (value.colour !== undefined) {
    if (value.colour !== OVERALL_D && !names.includes(value.colour)) refuse("its trade-off chart is colored by no response it measures");
    out.colour = value.colour;
  }
  const end = (v) => v === null || isFiniteNumber(v);
  const limits = byResponse(value.limits, names, "its trade-off chart's limits").map(([name, ends]) =>
    Array.isArray(ends) && ends.length === 2 && ends.every(end) ? [name, [...ends]] : refuse(`the trade-off limit of ${name} is not its two ends`),
  );
  if (limits.length) out.limits = Object.fromEntries(limits);
  const byName = Object.fromEntries(factors.map((f) => [f.name, f]));
  const levelsOf = (f) => f.levels ?? [f.low, f.high];
  const categorical = (f) => f && (f.type === "categorical" || typeof f.low === "string");
  if (value.levels !== undefined) {
    if (!isObject(value.levels)) refuse("its trade-off chart's levels are not listed by factor");
    for (const [name, level] of Object.entries(value.levels)) {
      if (!categorical(byName[name]) || !levelsOf(byName[name]).includes(level)) refuse(`its trade-off chart is drawn at no level of ${name}`);
    }
    if (Object.keys(value.levels).length) out.levels = { ...value.levels };
  }
  if (value.chosen !== undefined) {
    if (!isObject(value.chosen)) refuse("its trade-off chart's choice is not settings");
    for (const [name, v] of Object.entries(value.chosen)) {
      const f = byName[name];
      const fits = f && (categorical(f) ? levelsOf(f).includes(v) : isFiniteNumber(v));
      if (!fits) refuse(`its trade-off chart's choice sets ${JSON.stringify(name).slice(0, 40)} to no value it takes`);
    }
    out.chosen = { ...value.chosen };
  }
  return out;
}

function byResponse(value, names, what) {
  if (value === undefined || value === null) return [];
  if (!isObject(value)) refuse(`${what} are not listed by response`);
  const stray = Object.keys(value).find((name) => !names.includes(name));
  if (stray !== undefined) refuse(`${what} name ${JSON.stringify(stray)}, which the study does not measure`);
  return Object.entries(value);
}

/**
 * What each response should be, as the reader typed it in Learn's "Settings that give a target": a number, by the
 * response's column. The settings that give them are not kept: Learn finds them again from the results.
 */
function typedTargets(value, names) {
  const kept = byResponse(value, names, "its targets");
  return Object.fromEntries(kept.map(([name, target]) => [name, isFiniteNumber(target) ? target : refuse(`the target of ${name} is not a number`)]));
}

/**
 * The window each response must fall in, as typed in Learn's "Settings that meet a specification": its least and its
 * greatest value, by the response's column, an end left open being null. A window with neither end is not kept.
 * Only their kind is checked: Python says when an end lies past the other, as it does while one is typed.
 */
function typedWindows(value, names) {
  const end = (v) => v === null || isFiniteNumber(v);
  const kept = byResponse(value, names, "its windows").map(([name, ends]) =>
    Array.isArray(ends) && ends.length === 2 && ends.every(end) ? [name, [...ends]] : refuse(`the window of ${name} is not its two ends`),
  );
  return Object.fromEntries(kept.filter(([, ends]) => ends.some((v) => v !== null)));
}

/** One response's results and their sources: a number or a blank per run, and where each came from. */
function results(values, marks, n) {
  const responses = values === undefined ? Array(n).fill(null) : list(values, "the results", n);
  if (responses.length !== n || !responses.every((v) => v === null || isFiniteNumber(v))) refuse("its results are not one number, or a blank, per run");
  const sources = marks === undefined ? responses.map((v) => (v === null ? null : "entered")) : list(marks, "the results' sources", n);
  if (sources.length !== n || !sources.every((v) => SOURCES.includes(v))) refuse("its results' sources are not one per run");
  return [[...responses], [...sources]];
}

/**
 * The later responses' results, their sources and the model each is analyzed with, by their columns, as a
 * campaign of several responses keeps them beside the first's: ``more_responses``, ``more_sources`` and
 * ``more_models``. A response without results yet has none, and one without a model is analyzed as designed. What
 * the reader set of each response's goal in the balance, ``goals``, is kept when there is some.
 */
function laterResults(data, names, n, factorNames, first) {
  const keyed = (value, what) => {
    if (value === undefined || value === null) return {};
    if (!isObject(value) || !Object.keys(value).every((name) => names.includes(name))) refuse(`${what} name a response it does not measure`);
    return value;
  };
  const values = keyed(data.more_responses, "its results");
  const marks = keyed(data.more_sources, "its results' sources");
  const models = keyed(data.more_models, "its models");
  const out = { more_responses: {}, more_sources: {}, more_models: {} };
  for (const name of names) {
    [out.more_responses[name], out.more_sources[name]] = results(values[name], marks[name], n);
    out.more_models[name] = checkModel(models[name] ?? "", factorNames);
  }
  if (data.goals !== undefined && data.goals !== null) out.goals = balanceGoals(data.goals, [first, ...names]);
  return out;
}

/** The shapes a response's desirability can have in the balance; mirrors bootstrap.SHAPES and SMOOTH, as best.js does. */
export const GOAL_SHAPES = ["less", "even", "more", "much_more", "smooth"];

/**
 * What the reader set of each response's goal in the balance, by its column: its acceptable range (``low``,
 * ``high``), its importance from 1 to 5 and its shape. Each is checked for its kind; Python checks they hold together.
 */
function balanceGoals(value, names) {
  if (!isObject(value) || !Object.keys(value).every((name) => names.includes(name))) refuse("its goals name a response it does not measure");
  return Object.fromEntries(
    Object.entries(value).map(([name, goal]) => {
      if (!isObject(goal)) refuse(`the goal of ${name} is not one`);
      const out = {};
      for (const key of ["low", "high"]) {
        if (goal[key] === undefined) continue;
        if (!isFiniteNumber(goal[key])) refuse(`the acceptable range of ${name} is not a number`);
        out[key] = goal[key];
      }
      if (goal.importance !== undefined) {
        if (![1, 2, 3, 4, 5].includes(goal.importance)) refuse(`the importance of ${name} is not 1 to 5`);
        out.importance = goal.importance;
      }
      if (goal.shape !== undefined) {
        if (!GOAL_SHAPES.includes(goal.shape)) refuse(`the shape of ${name}'s desirability is unknown`);
        out.shape = goal.shape;
      }
      return [name, out];
    }),
  );
}

/** How the reader last simulated results: the process, the noise and the seed, each only when it is one. */
function simulateSettings(value) {
  const simulate = isObject(value) ? value : {};
  return {
    scenario: isText(simulate.scenario, 40) ? simulate.scenario : null,
    sigma: isFiniteNumber(simulate.sigma) && simulate.sigma > 0 ? simulate.sigma : null,
    seed: Number.isInteger(simulate.seed) ? simulate.seed : null,
  };
}

// ---------------------------------------------------------------- a brief in a link
/**
 * What an address holds after "#" when it carries a brief: what a study will measure and change, with no design made.
 * An assistant that plans a study with the package's tools ends with such a link (process_improve.experiments.app_link,
 * which names the key and the format as this page does: tests/web/page/test_parity.py). The page puts the brief in its
 * form for the reader to check, and makes the design itself.
 */
export const BRIEF_KEY = "#b=";

/** The latest format of a brief this page reads; one of a later format is refused, not guessed at. */
export const BRIEF_FORMAT = 1;

/** One response of a brief in a link, as the form's row takes it: its name in the reader's words, as text. */
function briefResponse(r, i) {
  if (!isObject(r)) refuse(`response ${i + 1} is not a response`);
  const label = text(r.name, `response ${i + 1}'s name`, LABEL_MOST);
  const units = r.units === undefined ? "" : text(r.units, `response ${i + 1}'s units`, 32);
  const goal = r.goal === undefined ? "learn" : r.goal;
  if (!GOAL_VALUES.includes(goal)) refuse(`response ${i + 1}'s goal is not one this page knows`);
  if ((goal === "target") !== isFiniteNumber(r.target)) refuse(`response ${i + 1} needs a target with the goal to hit one, and only then`);
  return { label, units, goal, target: goal === "target" ? String(r.target) : "" };
}

/**
 * Check the brief a link carries, and return it as the page keeps a brief not yet made into a design: the first
 * response apart from the later ones, and each limit as its text. A link is text anyone can write, and what it
 * holds is shown to the reader as a study to check. So a part the page cannot read refuses the whole brief, and
 * the reader is never shown one with a factor or a limit left out.
 */
export function checkBrief(data) {
  if (!isObject(data) || !Number.isInteger(data.brief) || data.brief < 1) refuse("the link holds no study");
  if (data.brief > BRIEF_FORMAT) refuse(`it was written in a later format (${data.brief}) than this page reads (${BRIEF_FORMAT})`);
  const factors = list(data.factors, "the list of factors", FACTORS_HELD).map(factor);
  const [first, ...later] = list(data.responses, "the list of responses", RESPONSES_HELD).map(briefResponse);
  if (!factors.length || !first) refuse("it names no factor, or no response");
  const expressions = data.constraints === undefined ? [] : list(data.constraints, "the limits on the settings", LIMITS_HELD.count);
  const limits = checkConstraints(expressions.map((expression) => ({ expression })));
  if (data.aim !== undefined && !AIMS.includes(data.aim)) refuse("what it aims to learn is not an aim this page knows");
  return {
    response: { ...first, typical: "", noise: "", smallest_change: "" },
    responses: later,
    factors,
    aim: data.aim ?? null,
    limits,
    design: null,
    builds_on: [],
  };
}

// ---------------------------------------------------------------- links
export function toBase64Url(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function fromBase64Url(text) {
  if (!/^[A-Za-z0-9_-]*$/.test(text)) refuse("the link has been cut or changed");
  const binary = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

/** Read a stream to its end, refusing more than ``most`` bytes: a link must not unpack to anything larger. */
async function readAll(stream, most) {
  const reader = stream.getReader();
  const parts = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.length;
    if (total > most) {
      await reader.cancel();
      refuse("the link unpacks to more than a design");
    }
    parts.push(value);
  }
  const out = new Uint8Array(total);
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** A campaign as JSON, deflated: what a link carries in URL-safe base64, and a locker (locker.js) sealed. */
export async function deflateCampaign(campaign) {
  const json = new Blob([JSON.stringify(campaign)]);
  return readAll(json.stream().pipeThrough(new CompressionStream("deflate-raw")), MAX_BYTES);
}

/** Pack a campaign into the text a link carries after LINK_KEY: JSON, deflated, in URL-safe base64. */
export async function packCampaign(campaign) {
  return toBase64Url(await deflateCampaign(campaign));
}

/** The bytes a link carries after its key; throws an Error with a sentence for the page. */
function linkBytes(text) {
  try {
    return fromBase64Url(text);
  } catch (err) {
    if (err.message.startsWith("This design could not be opened")) throw err;
    return refuse("the link has been cut or changed"); // atob's own error, for text of no length base64 can have
  }
}

/** Unpack and check the campaign a link carries; throws an Error with a sentence for the page. */
export async function unpackCampaign(text) {
  return inflateCampaign(linkBytes(text));
}

/** Unpack and check the brief a link carries (BRIEF_KEY); throws an Error with a sentence for the page. */
export async function unpackBrief(text) {
  return checkBrief(await inflated(linkBytes(text)));
}

/** Inflate and check a deflated campaign, a link's or a locker's; throws an Error with a sentence for the page. */
export async function inflateCampaign(deflated) {
  return checkCampaign(await inflated(deflated));
}

/** What deflated bytes hold, a link's or a locker's, read as JSON and not yet checked. */
async function inflated(deflated) {
  let json;
  try {
    const bytes = new Blob([deflated]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    json = new TextDecoder("utf-8", { fatal: true }).decode(await readAll(bytes, MAX_BYTES));
  } catch (err) {
    if (err.message.startsWith("This design could not be opened")) throw err;
    refuse("the link has been cut or changed");
  }
  try {
    return JSON.parse(json);
  } catch {
    return refuse("the link has been cut or changed");
  }
}

/** What a link carries: the design, and its results only if asked; never this browser's own bookkeeping. */
export function shareable(campaign, withResults) {
  const { v, title, design, model } = campaign;
  const { spec, columns, rows, facts, outside_range } = design;
  const out = { v, title, design: { spec, columns, rows, model: design.model, facts, outside_range }, model };
  if (campaign.more_models) out.more_models = campaign.more_models;
  if (campaign.goals) out.goals = campaign.goals;
  if (campaign.what_if) out.what_if = campaign.what_if; // settings: what they predict is worked out from the results
  if (campaign.targets) out.targets = campaign.targets; // what Learn was asked: its answers are found again
  if (campaign.windows) out.windows = campaign.windows;
  if (campaign.builds_on) out.builds_on = campaign.builds_on; // names the round before: a link carries this study alone
  if (campaign.procedure) out.procedure = campaign.procedure; // how the runs are made goes with the runs to make
  if (withResults) {
    Object.assign(out, { responses: campaign.responses, sources: campaign.sources, simulation: campaign.simulation });
    if (campaign.more_responses) Object.assign(out, { more_responses: campaign.more_responses, more_sources: campaign.more_sources });
    if (campaign.curves) out.curves = campaign.curves;
    if (campaign.set_aside) out.set_aside = campaign.set_aside; // which results a fit goes without: no use without them
    out.simulate = campaign.simulate;
  }
  return out;
}

// ---------------------------------------------------------------- the book's examples
/**
 * The query parameter a link names one of the book's examples by: https://factori.al/?book=pollutant.
 * A query rather than a fragment, as a design's link uses: the book's pages read a link's fragment
 * as an anchor of their own, and the name of the book's example is nothing of the reader's.
 */
export const BOOK_PARAM = "book";

/** The query parameter a link names an example of another published source by: https://factori.al/?example=<name>. */
export const EXAMPLE_PARAM = "example";

/** The name ``?example=`` gives the worked example the page was built with; the build lets no other example take it. */
export const WORKED = "worked";

/**
 * The tab the app's links into the book open in: one tab, which a later link finds again by this name and goes to,
 * so that reading the book beside a study does not leave a row of tabs.
 */
export const BOOK_TAB = "pid-book";

/** Whether an address is one of the book's, Process Improvement using Data at learnche.org/pid. */
export const inBook = (href) => /^https:\/\/learnche\.org\/pid(?:[/?#]|$)/.test(String(href));

/**
 * How a link out of the app opens, as the attributes of its <a>. A link into the book opens in the book's tab. A
 * browser finds a tab by its name only from the tab that opened it, so the link does not cut that tie
 * (rel="opener"): with it cut (rel="noopener") every link opened a tab of its own. The book is this app's own
 * site. A link to any other site opens a new tab each time, which cannot reach back into the app's.
 */
export const tabOf = (href) => (inBook(href) ? { target: BOOK_TAB, rel: "opener" } : { target: "_blank", rel: "noopener" });

/**
 * The query parameter a link names a part of the page by, beside the example it opens:
 * https://factori.al/?example=worked&show=best. The page then opens at that part. The list of what Factorial does
 * (features.html) asks so with "Show me". The name is the part's id in index.html.
 */
export const SHOW_PARAM = "show";

/**
 * The query parameter a link says where it was posted by: https://factori.al/?ref=linkedin. The site's usage report
 * counts the visits such a link brought (deploy/factorial/usage.py); the page does nothing with the word.
 */
export const REF_PARAM = "ref";

/** The part of the page a link asks to be shown: its name if it is one a part could have, else null. */
export function partName(text) {
  return typeof text === "string" && text.length <= 40 && BOOK_NAME.test(text) ? text : null;
}

/** A book example's name: lowercase words and numbers joined by hyphens, such as two-level-pollutant. */
const BOOK_NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

/** Check the name of the book's example a link carries, before anything is fetched for it. */
export function bookName(text) {
  const name = String(text);
  if (name.length > 64 || !BOOK_NAME.test(name)) refuse(`${JSON.stringify(name.slice(0, 64))} is not the name of an example in the book`);
  return name;
}

/**
 * Find the book's example ``name`` in book/index.json, and return the name as the index gives it:
 * the page fetches only a file the index lists, never one a link makes up.
 */
export function indexedName(index, name) {
  const listed = isObject(index) && Array.isArray(index.examples) ? index.examples : [];
  const found = listed.find((example) => isObject(example) && example.name === name);
  if (!found || !BOOK_NAME.test(found.name)) refuse(`the book has no example named ${JSON.stringify(name)}`);
  return found.name;
}

/** A web address an example links to, which must be https. */
function address(value, what) {
  const url = text(value, what, 300);
  if (!url.startsWith("https://")) refuse(`${what} is not a web address`);
  return url;
}

/**
 * Check one of the examples as the build writes book/<name>.json: its name, its title, the page
 * of the book it is on (or, for another published source, its citation, where in the source its
 * runs are printed and the source's address), a note on how the page holds it, and the campaign it opens.
 */
export function checkBookExample(data, name) {
  if (!isObject(data) || data.name !== name) refuse(`the book's example ${JSON.stringify(name)} could not be read`);
  const cited = data.source !== undefined;
  if (cited && !isObject(data.source)) refuse("its source could not be read");
  return {
    name,
    title: text(data.title, "its title"),
    book: cited ? null : address(data.book, "its page in the book"),
    source: cited
      ? {
          cite: text(data.source.cite, "its source", 300),
          where: text(data.source.where, "where its source prints it", 300),
          url: address(data.source.url, "its source"),
        }
      : null,
    note: text(data.note ?? "", "its note", 1000),
    campaign: checkCampaign(data.campaign),
  };
}

/** Whether two campaigns are the same design with the same title, results and model: a book's example as it was left. */
export function sameCampaign(a, b) {
  const held = (c) => JSON.stringify([c.title, c.responses, c.model, c.more_responses ?? null, c.more_models ?? null, c.curves ?? null]);
  return designKey(a.design) === designKey(b.design) && held(a) === held(b);
}

// ---------------------------------------------------------------- words
/**
 * A campaign's name in the list of saved studies: the design and the factors it varies, after the
 * response it is about when the reader described one ("Yield [%], maximize: Box-Behnken in T, P and F").
 */
export function campaignTitle(designLabel, factorNames, response = "") {
  const names = factorNames.length > 1 ? `${factorNames.slice(0, -1).join(", ")} and ${factorNames.at(-1)}` : factorNames.join("");
  return `${response ? `${response}: ` : ""}${designLabel} in ${names}`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** When a campaign was saved, as a person says it: "just now", "5 minutes ago", "yesterday", "3 Oct 2026". */
export function timeAgo(then, now = Date.now()) {
  const minutes = Math.floor((now - then) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} minute${minutes === 1 ? "" : "s"} ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} hour${hours === 1 ? "" : "s"} ago`;
  const day = (t) => {
    const d = new Date(t);
    return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  };
  const days = Math.round((day(now) - day(then)) / 86_400_000);
  if (days <= 1) return "yesterday";
  if (days < 7) return `${days} days ago`;
  const d = new Date(then);
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}

/**
 * How far a campaign has got: "15 runs, 9 results in", "15 runs, all results in", or "15 runs, no results yet".
 * ``responses`` holds a value per run, null for a run still to do: for a study of several responses, a run is
 * done when every response has its result (see campaignDone).
 */
export function progress(responses) {
  const n = responses.length;
  const done = responses.filter((v) => v !== null).length;
  const runs = `${n} run${n === 1 ? "" : "s"}`;
  if (done === 0) return `${runs}, no results yet`;
  return done === n ? `${runs}, all results in` : `${runs}, ${done} results in`;
}

// ---------------------------------------------------------------- results coming back
/**
 * What makes two campaigns the same design: its type, its factors' levels, its response and its runs,
 * whatever their results. A factor's name and units are labels, which the reader can change on a run
 * sheet already made, so results sent back from a copy shared before a rename still find their design.
 */
export function designKey(design) {
  const { spec, columns, rows } = design;
  const names = responseNames(spec);
  const at = new Set(names.map((name) => columns.indexOf(name)));
  const place = new Map(spec.factors.map((f, i) => [f.name, i]));
  return JSON.stringify([
    spec.design_type,
    spec.factors.map((f) => f.levels ?? [f.low, f.high]),
    names.length > 1 ? names : spec.response, // a study of one response keys as it always has
    columns.map((c) => place.get(c) ?? c),
    rows.map((row) => row.filter((_, i) => !at.has(i))),
  ]);
}

/** Whether each run of a checked campaign is done: it has a result for every response. */
export function campaignDone(c) {
  const later = Object.values(c.more_responses ?? {});
  return c.responses.map((v, i) => v !== null && later.every((values) => values[i] !== null));
}

/**
 * Bring results that came back by link into the same design saved here: each run without a
 * result here takes the link's; a run with a result here keeps it, even where the link's differs.
 * Returns the results and their sources, how many were added, and how many differed and were kept.
 * A study of several responses merges each response's in turn, as ``more_responses`` and ``more_sources``.
 */
export function mergeResults(here, incoming) {
  const merged = mergeOne(here.responses, here.sources, incoming.responses, incoming.sources);
  const out = { responses: merged.responses, sources: merged.sources, added: merged.added, kept: merged.kept };
  if (here.more_responses) {
    out.more_responses = {};
    out.more_sources = {};
    for (const name of Object.keys(here.more_responses)) {
      const blank = here.more_responses[name].map(() => null);
      const one = mergeOne(
        here.more_responses[name],
        here.more_sources[name],
        incoming.more_responses?.[name] ?? blank,
        incoming.more_sources?.[name] ?? blank,
      );
      out.more_responses[name] = one.responses;
      out.more_sources[name] = one.sources;
      out.added += one.added;
      out.kept += one.kept;
    }
  }
  if (here.curves) {
    // a curve is one result: a run without one here takes the link's, and one here is kept
    const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    out.curves = here.curves.map((curve, i) => curve ?? incoming.curves?.[i] ?? null);
    out.added += here.curves.filter((curve, i) => curve === null && incoming.curves?.[i]).length;
    out.kept += here.curves.filter((curve, i) => curve !== null && incoming.curves?.[i] && !same(curve, incoming.curves[i])).length;
  }
  return out;
}

/** Merge one response's results that came back by link into those here, as mergeResults says. */
function mergeOne(hereValues, hereSources, values, sources) {
  const responses = [...hereValues];
  const merged = [...hereSources];
  let added = 0;
  let kept = 0;
  values.forEach((value, i) => {
    if (value === null) return;
    if (responses[i] === null) {
      responses[i] = value;
      merged[i] = sources[i] ?? "entered";
      added += 1;
    } else if (responses[i] !== value) {
      kept += 1;
    }
  });
  return { responses, sources: merged, added, kept };
}
