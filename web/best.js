// The best settings for the response's goal: what Learn says of them, and the confirmation runs made
// at them. Python finds them (bootstrap.best_settings) and says where they lie as facts; this module
// turns the facts into the page's sentences and keeps the run sheet's confirmation runs. Nothing here
// touches the document, so tests/web/js runs it under Node.

/** The run sheet's column marking a confirmation run, and what it holds for one; mirrors bootstrap.CONFIRMATION and CONFIRMS. */
import { confidencePercent, heldWords, hundredths, levelPercent, marked, percentWords, significance } from "./numbers.js";

export const CONFIRMATION = "Confirmation run";
export const CONFIRMS = "yes";
/** What that column holds for a run on the path of steepest ascent (or descent); mirrors bootstrap.ON_PATH. */
export const ON_PATH = "path";

/** How many confirmation runs the page adds at the best settings; mirrors bootstrap.CONFIRMATION_RUNS. */
export const CONFIRMATION_RUNS = 3;

/** How far each factor moves for the chart of how tightly to hold it: this fraction of its range; mirrors bootstrap.NUDGE. */
export const NUDGE = 0.05;

/** A number as a sentence gives it: four significant figures, with no trailing zeros. */
export const num = (x) => marked(String(Number(Number(x).toPrecision(4))));

/** The same number for a box of type number, which takes a point whatever the reader's mark. */
export const numPlain = (x) => String(Number(Number(x).toPrecision(4)));

/** A quantity with its units: "200 degC", "68.25%" (no space before a percent sign), or the number alone. */
export const withUnit = (x, units = "") => (!units ? num(x) : units === "%" ? `${num(x)}%` : `${num(x)} ${units}`);

/**
 * An interval as the page writes it: "61.2 to 68.4%", or with ``join`` "and", for "between ... and ...". A transformed
 * response's interval, put back in its units, can have no bound on one side (bootstrap._put_back gives null there):
 * "61.2% or more", "up to 68.4%".
 */
export function rangeWords([low, high], units = "", join = "to") {
  if (high === null || high === undefined) return `${withUnit(low, units)} or more`;
  if (low === null || low === undefined) return `up to ${withUnit(high, units)}`;
  return `${num(low)} ${join} ${withUnit(high, units)}`;
}

/**
 * A number on a transform's scale put back in the response's units, as bootstrap._put_back puts it: a prediction
 * becomes the response's median. ``transform`` is a key of bootstrap.TRANSFORMS (log, sqrt or inverse, which fits
 * -1/y), or none. A square root below 0 is a result of 0; -1/y at 0 or above, like a log too large to put back, is a
 * result without bound: null. Null stays null, and an interval is put back end by end.
 */
export function putBack(value, transform) {
  if (!transform || value === null || value === undefined) return value;
  if (Array.isArray(value)) return value.map((v) => putBack(v, transform));
  if (transform === "sqrt") return Math.max(value, 0) ** 2;
  if (transform === "inverse") return value < 0 ? -1 / value : null;
  const out = Math.exp(value);
  return Number.isFinite(out) ? out : null;
}

/** Join words as a sentence does: "A", "A and B", "A, B and C". */
const listed = (items) => (items.length > 1 ? `${items.slice(0, -1).join(", ")} and ${items.at(-1)}` : items.join(""));

/** A factor's best setting as the page writes it: "T = 200 degC", or "Supplier at B" for a categorical factor. */
export function settingWords(setting, units = "") {
  return setting.kind === "categorical" ? `${setting.name} at ${setting.value}` : `${setting.name} = ${withUnit(setting.value, units)}`;
}

/** What the response does past an end or a limit, for the goal: "a higher Yield", "a lower Yield", "Yield nearer its target". */
function better(best, label) {
  if (best.goal === "maximize") return `a higher ${label}`;
  if (best.goal === "minimize") return `a lower ${label}`;
  return `${label} nearer its target`;
}

/** What the surface does along a factor inside its range, when others are at an end of theirs. */
const ALONG = { maximum: "at its peak", minimum: "at its lowest", saddle: "at a saddle", ridge: "on a ridge" };

/**
 * Where a factor's best setting lies, as the table of settings says it: at an end of its range, and whether the goal
 * may be better past it; inside it, and at the surface's peak along it; or not in the model.
 */
export function whereWords(setting, best = null, { label = "" } = {}) {
  if (!setting.in_model) return "not in the model";
  if (setting.kind === "categorical") return "the better level";
  if (setting.end) {
    const past = setting.end === "high" ? "above" : "below";
    return setting.beyond ? `${setting.end} end; ${better(best, label)} may lie ${past}` : `${setting.end} end of its range`;
  }
  const along = best?.stationary && !best.stationary.inside && best.stationary.factors.includes(setting.name);
  return along ? `inside its range, ${ALONG[best.stationary.kind]}` : "inside its range";
}

/** The goal in words, for the response named ``label``: "the highest Yield", "the lowest Yield". */
const SUPERLATIVE = { maximize: "highest", minimize: "lowest" };

/**
 * What the panel says first: the prediction the best settings give, and that it is the goal's best. The settings
 * themselves follow in a table. ``words`` is the response's {label, units}.
 */
export function leadSentence(best, { label, units }) {
  const predicted = withUnit(best.predicted, units);
  if (best.goal !== "target") return `These settings give the ${SUPERLATIVE[best.goal]} ${label} the model predicts: ${predicted}.`;
  if (best.reached) return `These settings give ${label} on its target, ${withUnit(best.target, units)}, as the model predicts.`;
  return `No setting in your ranges reaches the target of ${withUnit(best.target, units)}. These come closest: ${predicted}.`;
}

/** Where a mixture's blends may lie: within the bounds, and the limits too when the study has any. */
const withinBounds = (limits) => (limits ? "within your bounds and limits" : "within your bounds");

/**
 * What the intervals of the analysis on the page (bootstrap.analyze_runs) are of, for the sentences that give them.
 * ``transform`` is the scale its model is fitted on, or null. A prediction put back from that scale is the response's
 * median there, and so are its interval's ends, as the library says it (``prediction_scale`` and
 * ``predicted_in_response_units`` of optimize_responses). ``blocked`` says that the model holds the blocks: every
 * prediction is then for the average block, and its interval, where the fit gives one, leaves out how far blocks differ.
 * ``hard`` names the factors of the design (its ``spec``) that are set once for a group of runs, null with none: every
 * prediction and its intervals are of the ordinary fit, which takes each run as set up afresh, and the coefficients of
 * the split-plot fit, ``split``, once the results are enough for one (bootstrap._split_plot). ``intervals`` says that
 * the fit has runs left for the noise: without them it gives no interval and no chance, and nothing is said of either.
 */
export const intervalsOf = (analysis, spec = null) => ({
  transform: analysis?.transform ?? null,
  blocked: Boolean(typeof analysis?.summary?.mse_residual === "number" && analysis.coefficients.some((c) => c.block)),
  hard: spec?.options?.hard_to_change?.length ? [...(spec.options.very_hard_to_change ?? []), ...spec.options.hard_to_change] : null,
  split: Boolean(analysis?.split_plot),
  intervals: typeof analysis?.summary?.mse_residual === "number",
});

/** What an interval of the ordinary fit takes for granted where some factors are set once for a group of runs. */
const setUpAfresh = ({ hard = null } = {}) => (hard ? ", as if each run were set up afresh" : "");

/**
 * Where a study's predictions come from when some factors are set once for a group of runs, in a sentence; "" with none.
 * It names what leaves the groups out only where the fit gives one: the intervals, or under the windows the ``chance``.
 */
export function groupsLeftOut({ hard = null, split = false, intervals = false } = {}, chance = false) {
  if (!hard) return "";
  const once = `${listed(hard)} ${hard.length === 1 ? "is" : "are"} set once for a group of runs`;
  const out = "out how far one group's results differ from another's";
  const leaves = intervals ? `${chance ? "the chance leaves" : "their intervals leave"} ${out}` : "";
  return split
    ? `${once}. The equation allows for that. The predictions do not: they come from a second fit, which takes each run as set up ` +
        `afresh, so they can differ from what the equation gives${leaves ? `, and ${leaves}` : ""}.`
    : `${once}. The predictions take each run as set up afresh${leaves ? `, so ${leaves}` : ""}.`;
}

/**
 * What the prediction intervals of a study in blocks leave out, in a sentence; "" for a study with none. Under the
 * windows, which give a ``chance`` and no interval, the sentence is of the chance.
 */
export const blocksLeftOut = ({ blocked = false } = {}, chance = false) =>
  blocked
    ? `${chance ? "The chance is" : "Each prediction interval is"} for a run in the average block. A run made on another day, or ` +
      `with another batch, also differs by its own block, which the ${chance ? "chance" : "interval"} leaves out.`
    : "";

/** What a confidence interval is for: the mean response, or its median when it is put back from a transform's scale. */
const middleOf = ({ transform = null } = {}) => (transform ? "median" : "mean");

/** How an average of results is taken for a response fitted on a transform's scale, as a sentence adds it to "average". */
const averagedOn = (transform) =>
  transform ? `, taken on the ${{ log: "log", sqrt: "square-root", inverse: "inverse" }[transform]} scale and put back,` : "";

/**
 * The answer Learn opens with, from the best settings: what to do (``heading``), each setting on a line of its own
 * (``settings``, each a factor's {name, value}, the value with its units), and what the model expects there with
 * its interval for the mean (``expect``). Each number is written as the panel of the best settings writes it. Null
 * with no settings to state: a goal of learning, a target not yet typed, or a model no term of which changes the
 * response. ``words`` is the response's {label, units}; ``blend`` words a mixture's best blend; ``of`` is intervalsOf.
 */
export function answerWords(best, { label, units }, { blend = false, limits = false, of = {} } = {}) {
  if (!best?.settings) return null;
  const these = (settings, one, several) => (settings.length === 1 ? one : several);
  // A blend with process variables is blended of its components, then run at the settings of the process: its
  // components come first, whatever the factors' order.
  const process = blend ? processOf(best) : [];
  const ordered = [...best.settings.filter((setting) => !process.includes(setting)), ...process];
  const heading = !blend
    ? `Run at ${these(ordered, "this setting", "these settings")}`
    : process.length
      ? `Use this blend, at ${these(process, "this process setting", "these process settings")}`
      : "Use this blend";
  const settings = ordered.map((setting) => ({
    name: setting.name,
    value: setting.kind === "categorical" ? String(setting.value) : withUnit(setting.value, setting.units),
  }));
  const level = `${Math.round(100 * (best.level ?? 0.95))}%`;
  const mean = best.confidence ? ` (${level} confidence interval for the ${middleOf(of)}${setUpAfresh(of)}: ${rangeWords(best.confidence, units)})` : "";
  const predicted = `${withUnit(best.predicted, units)}${mean}`;
  const expect =
    best.goal !== "target"
      ? `The model predicts the ${SUPERLATIVE[best.goal]} ${label} there: ${predicted}.`
      : best.reached
        ? `The model predicts ${label} on its target there: ${withUnit(best.target, units)}${mean}.`
        : `No ${blend ? `blend ${withinBounds(limits)}` : "setting in your ranges"} reaches the target of ` +
          `${withUnit(best.target, units)}: ${blend ? "this one comes" : "these come"} closest, at ${predicted}.`;
  return { heading, settings, expect };
}

/** A leverage as the page writes it: two significant figures, enough to compare with the runs'. */
const lev = (h) => marked(String(Number(Number(h).toPrecision(2))));

/**
 * The checks under Learn's answer: whether to rely on it, from what the analysis (``analysis``, as
 * bootstrap.analyze_runs gives it) and the best settings (``best``, or null) already say. Nothing is judged here:
 * Python marks the runs to look at again, a lack of fit, a model with no clear term, predictions that change too
 * little over the runs to read the surface, and settings beyond the runs.
 *
 * Each check is {key, state, title, says, numbers}. ``state`` is "ok", "look" (read this before relying on the
 * answer) or "unknown" (these runs cannot tell); ``title`` is the verdict in a few words, ``says`` a sentence, and
 * ``numbers`` the statistic behind it, or "". The fit, the runs one by one, and the repeated runs are always
 * there; the reach of the runs only with settings to check.
 *
 * This module stands alone, so the page's other words come in as ``tell``: ``said(kind)``, the sentence Learn's
 * findings give for a kind of finding, or ""; ``number(x)`` and ``p(x)``, a statistic and a p-value as the tables
 * write them; ``percent(x)``, a fraction as a whole percentage (logic.js findingWords, fmt, pval and percentWords); and
 * ``label``, the response's name, so the fit's verdict says what the model explains the variation of.
 */
export function learnChecks(analysis, best, tell, { blend = false } = {}) {
  const found = (kind) => (analysis.findings ?? []).filter((finding) => finding.kind === kind);
  const { said, number: fmt, p: pval, percent: wholePercent, label } = tell;
  const known = (x) => x !== null && x !== undefined;
  const s = analysis.summary;
  const fits = [
    ["R²", s.r_squared],
    ["Adjusted R²", s.r_squared_adj],
    ["Predicted R²", s.r_squared_pred],
  ];
  const statistics = fits.filter(([, x]) => known(x)).map(([name, x]) => `${name} = ${fmt(x)}`).join(", ");
  const checks = [];

  if (found("saturated").length) {
    checks.push({ key: "fit", state: "unknown", title: "No runs left to judge the fit", says: said("saturated"), numbers: "Residual degrees of freedom = 0" });
  } else if (found("exact").length) {
    checks.push({ key: "fit", state: "unknown", title: "No noise to judge by", says: said("exact"), numbers: statistics });
  } else if (found("none").length || best?.unclear) {
    const says = best?.unclear ? (blend ? blendUnclearSaid() : unclearSaid()) : said("none");
    checks.push({ key: "fit", state: "look", title: "No clear effect", says, numbers: statistics });
  } else {
    const [fit] = found("fit");
    const [imprecise] = found("imprecise");
    if (imprecise) {
      const numbers = `${statistics}, adequate precision = ${fmt(imprecise.precision)}`;
      checks.push({ key: "fit", state: "look", title: "The predictions hardly change", says: said("imprecise"), numbers });
    } else {
      const title = fit ? `The model explains ${wholePercent(fit.explained)} of the variation in ${label}` : "The model's fit";
      checks.push({ key: "fit", state: "ok", title, says: said("fit"), numbers: statistics });
    }
  }

  const [unusual] = found("unusual");
  if (!analysis.diagnostics?.length) {
    const says = "The model uses every run, so no run can be compared with what the model expects of it.";
    checks.push({ key: "runs", state: "unknown", title: "No run can be judged alone", says, numbers: "" });
  } else if (unusual) {
    const title = unusual.runs.length === 1 ? `Run ${unusual.runs[0]} is unusual` : `${unusual.runs.length} runs are unusual`;
    checks.push({ key: "runs", state: "look", title, says: said("unusual"), numbers: "" });
  } else {
    const says = "No run's result is far from what the model expects of it.";
    checks.push({ key: "runs", state: "ok", title: "No unusual runs", says, numbers: `${analysis.diagnostics.length} runs compared` });
  }

  const lof = analysis.lack_of_fit;
  if (lof?.df_pure_error && !known(lof.p_value)) {
    // Runs were repeated, and the test cannot be made: the note says why.
    checks.push({ key: "repeats", state: "unknown", title: "The repeats cannot judge the model", says: lof.note ?? "", numbers: "" });
  } else if (!lof || !known(lof.p_value)) {
    const says = "No run was repeated, so these runs cannot tell a missing term from noise.";
    checks.push({ key: "repeats", state: "unknown", title: "No repeated runs", says, numbers: "" });
  } else {
    const freedom = `${lof.df_pure_error} degree${lof.df_pure_error === 1 ? "" : "s"} of freedom`;
    const numbers = `Lack of fit: F = ${fmt(lof.f_statistic)}, p = ${pval(lof.p_value)}; pure error from the repeated runs, ${freedom}`;
    const says = lof.significant ? said("lack_of_fit") : "The repeated runs agree with the model about as closely as with each other.";
    const [state, title] = lof.significant ? ["look", "A term may be missing"] : ["ok", "The repeats agree with the model"];
    checks.push({ key: "repeats", state, title, says, numbers });
  }

  if (best?.settings) {
    const numbers = `Leverage ${lev(best.leverage)}; the runs' is ${lev(best.max_leverage)} at most`;
    const beyond = (blend ? blendExtrapolation : extrapolationSentence)(best);
    const within = `${blend ? `${blendOf(best)} lies` : "These settings lie"} where the runs can speak for the prediction.`;
    const [state, title] = beyond ? ["look", "Beyond the runs"] : ["ok", "Within the runs' reach"];
    checks.push({ key: "reach", state, title, says: beyond || within, numbers });
  }
  return checks;
}

/**
 * How well the model knows the response at the best settings, a row each for a small table: its two intervals, and
 * its leverage beside the runs'. Each row is its ``label``, the ``term`` in the label the glossary entry ``key``
 * defines, and its ``value``. ``of`` is intervalsOf.
 */
export function intervalRows(best, { units }, of = {}) {
  const level = `${Math.round(100 * (best.level ?? 0.95))}%`;
  const range = (pair) => rangeWords(pair, units);
  const rows = [];
  if (best.confidence) {
    const label = `${level} confidence interval for the ${middleOf(of)}${setUpAfresh(of)}`;
    rows.push({ label, term: "confidence interval", key: "confidence-interval", value: range(best.confidence) });
  }
  if (best.prediction) {
    const label = `${level} prediction interval for one new run${of.blocked ? " in the average block" : ""}${setUpAfresh(of)}`;
    rows.push({ label, term: "prediction interval", key: "prediction-interval", value: range(best.prediction) });
  }
  const value = `${lev(best.leverage)}, ${best.extrapolating ? "above" : "within"} the runs': ${lev(best.max_leverage)} at most`;
  rows.push({ label: "Leverage", term: "Leverage", key: "leverage", value });
  return rows;
}

/** What the panel says when the fit has no estimate of the noise, as it uses every run or fits each exactly; else nothing. */
export const noIntervalSentence = (best) =>
  best.confidence ? "" : "These runs leave no noise to judge by, so the model gives no interval here.";

/** What the panel says when the best settings lean on the model beyond the runs; else nothing. */
export const extrapolationSentence = (best) =>
  best.extrapolating ? "These settings lie beyond the runs, so the prediction leans on the model there: confirm it with a run." : "";

/**
 * The way a next study could move its ranges, along the steepest ascent (or descent): each factor that moves, up or
 * down, by its fraction of half its range, to two significant figures, as a direction is, not a setting. ``factors``
 * are the spec's, for their ranges and units. A factor whose effect the runs do not tell from the noise
 * (``best.ascent_unclear``) is said to move by what may be noise, unless no term is clear, which the panel says already.
 */
export function ascentSentence(best, factors, possible = {}) {
  const slopes = Object.entries(best.ascent ?? {});
  if (!slopes.length) return "";
  const range = Object.fromEntries(factors.map((f) => [f.name, f]));
  const step = ([name, slope]) => {
    const f = range[name];
    const { full, held } = moveAlong(f, slope, possible);
    const way = slope > 0 ? "up" : "down";
    // What the range can be set to may hold the move short of the path's, or leave it none (nextRanges).
    const short = Math.abs(held) < Math.abs(full) ? (held ? " (as far as it can be set)" : ` (it is as far ${way} as it can be set)`) : "";
    return { name, slope, way, short, moves: held !== 0, size: withUnit(rounded(Math.abs(held)), f.units ?? "") };
  };
  const steps = slopes.map(step).sort((a, b) => Math.abs(b.slope) - Math.abs(a.slope));
  const quiet = best.unclear ? [] : steps.filter((s) => s.moves && (best.ascent_unclear ?? []).includes(s.name)).map((s) => s.name);
  const one = quiet.length === 1;
  const noise = quiet.length
    ? ` At the ${levelPercent()} level, these runs do not tell what ${listed(quiet)} ${one ? "does" : "do"} from the noise, so ` +
      `${one ? "its range" : "their ranges"} may as well stay where ${one ? "it is" : "they are"}.`
    : "";
  if (steps.length === 1) {
    const [only] = steps;
    return `A next study ${only.moves ? "could" : "cannot"} move the range of ${only.name} ${only.way}${only.short}.${noise}`;
  }
  const said = (s) => (s.moves ? `${s.name} ${s.way} ${s.size}${s.short}` : `${s.name} not at all${s.short}`);
  return `A next study could move the ranges along the ${climb(best)}: ${steps.map(said).join(", ")}.${noise}`;
}

/**
 * How far the steepest ascent (or descent) moves a factor's range: ``full``, the slope's fraction of half the range to
 * two significant figures, and ``held``, the same kept where the range would pass a possible setting.
 */
function moveAlong(f, slope, possible) {
  const full = Number(((slope * (f.high - f.low)) / 2).toPrecision(2));
  const [lowest, highest] = possibleEnds(possible, f.name);
  return { full, held: Math.max(lowest - f.low, Math.min(highest - f.high, full)) };
}

/** The way the goal improves fastest, as a sentence names it: the steepest descent to minimize or to come down to a target, else the steepest ascent. */
export const climb = (best) =>
  best.goal === "minimize" || (best.goal === "target" && best.predicted > best.target) ? "steepest descent" : "steepest ascent";

/**
 * Whether the best settings point to a next study with moved ranges: the goal may be better past an end of a factor's
 * range that the model holds, no limit on the settings stands in the way, and there is a way to move. A target the
 * settings reach is met inside the ranges, so it points nowhere.
 */
export function movesOn(best) {
  if (best.goal === "target" && best.reached) return false;
  if ((best.limits ?? []).some((l) => l.beyond)) return false;
  return (best.settings ?? []).some((s) => s.in_model && s.beyond) && Object.keys(best.ascent ?? {}).length > 0;
}

/**
 * The factors of the next study the best settings point to: each factor the steepest ascent (or descent) moves has its
 * range shifted by its fraction of half the range, to two significant figures, as ascentSentence says it; the others, and
 * every categorical factor, keep theirs. ``factors`` are the spec's, and ``possible`` its lowest and highest possible
 * settings by factor: a range that would pass one is moved back whole, as bootstrap._moved brings it back.
 */
export function nextRanges(best, factors, possible = {}) {
  const slopes = best.ascent ?? {};
  return factors.map((f) => {
    if (!(f.name in slopes) || typeof f.low !== "number") return { ...f };
    const { held } = moveAlong(f, slopes[f.name], possible);
    return { ...f, low: rounded(f.low + held), high: rounded(f.high + held) };
  });
}

/** A factor's lowest and highest possible settings, an end not given as no bound. */
const possibleEnds = (possible, name) => [possible[name]?.[0] ?? -Infinity, possible[name]?.[1] ?? Infinity];

/**
 * The factors of a new study centered on a run: each numeric factor's range as wide as it is, with the run's setting
 * at its middle, and cut where it would pass the factor's lowest or highest possible setting (``possible``, as the
 * spec has them). ``cut`` names the factors whose range was.
 */
export function rangesAbout(factors, run, possible = {}) {
  const cut = [];
  const ranges = factors.map((f) => {
    if (typeof f.low !== "number" || !Number.isFinite(Number(run[f.name]))) return { ...f };
    const [lowest, highest] = possibleEnds(possible, f.name);
    const middle = Math.min(highest, Math.max(lowest, Number(run[f.name])));
    const half = (f.high - f.low) / 2;
    const [low, high] = [Math.max(lowest, rounded(middle - half)), Math.min(highest, rounded(middle + half))];
    if (high - low < 2 * half * (1 - 1e-9)) cut.push(f.name);
    return { ...f, low, high };
  });
  return { ranges, cut };
}

/** The shape of the fitted surface at a stationary point inside the ranges, as the page says it. */
const SHAPES = {
  maximum: "the top of the fitted surface",
  minimum: "the bottom of the fitted surface",
  saddle: "a saddle of the fitted surface",
  ridge: "on a ridge of the fitted surface, along which settings predict about the same",
};

/**
 * What the table of settings cannot say, a sentence each: the way a next study could move its ranges, the limits the
 * settings are on, a stationary point inside the ranges, a target that other settings reach too, and the factors
 * the model leaves out. The rest (each factor at an end, and past it) the table says.
 */
export function whereSentences(best, factors, { label }, possible = {}) {
  const said = [];
  const settings = best.settings ?? [];
  if (best.goal === "target" && best.reached) {
    said.push("Other settings reach the target too: its contour on the response surface shows them.");
  } else {
    const limits = best.limits ?? [];
    for (const limit of limits) {
      const which = `limit ${limit.index + 1}, ${limit.expression}`;
      said.push(
        limit.beyond
          ? `These settings are on your ${which}: the model predicts ${better(best, label)} past it, but those settings cannot be run.`
          : `These settings are on your ${which}.`,
      );
    }
    if (movesOn(best)) said.push(ascentSentence(best, factors, possible));
    if (best.stationary?.inside) said.push(`These settings are a stationary point: ${SHAPES[best.stationary.kind]}.`);
  }
  for (const s of settings.filter((s) => !s.in_model)) {
    said.push(
      s.kind === "categorical"
        ? `${s.name} is not in the model, so either level serves; these settings use ${s.value}.`
        : `${s.name} is not in the model, so it does not change the prediction; these settings hold it at the center.`,
    );
  }
  return said;
}

/** What the chart of how tightly to hold each factor leaves out: the factors the model does not hold; else nothing. */
export function sensitivityCaption(best) {
  const left = (best.sensitivity ?? []).filter((s) => !s.in_model).map((s) => s.name);
  if (!left.length) return "";
  return `${listed(left)} ${left.length === 1 ? "is" : "are"} not in the model, so moving ${left.length === 1 ? "it" : "them"} changes nothing.`;
}

/** The caution when no term of the model is clearly larger than the noise. */
export const unclearSaid = () =>
  `No term of the model is clearly larger than the noise (every p-value is ${marked(String(significance()))} or above), so these settings may follow the noise.`;

/** What the panel says for a goal of learning, or a target not yet typed; of a mixture's best blend with ``blend``. */
export function noGoalSentence(best, { label }, { blend = false } = {}) {
  if (best.goal === "target") {
    return `Type the target for ${label} in the brief, and the page finds the ${blend ? "blend that reaches" : "settings that reach"} it.`;
  }
  return `Set a goal for ${label} in the brief, to maximize, minimize or hit a target, and the page finds the best ${blend ? "blend" : "settings"} here.`;
}

/** What the panel says when no term of the model changes the response; of a mixture's blends with ``blend``. */
export const flatSentence = ({ label }, { blend = false } = {}) =>
  blend
    ? `The model predicts the same ${label} for every blend, so no blend is better than another.`
    : `No term of the model changes ${label}, so no setting is better than another.`;

/**
 * What an average of confirmation runs inside, or outside, its prediction interval says of the model there, in
 * the words of the library's next step (next_step._stop and _after_a_miss). Neither is proof: a right model's average
 * falls outside as often as the significance level says.
 */
const averageSays = (inside, there) =>
  inside
    ? `the runs agree with the model ${there}.`
    : `the model misses something ${there}, or the miss is chance: about 1 average in ${Math.round(1 / significance())} falls outside when the model is right.`;

/** What a group's average may owe to the block its runs were made in, or to being made after one setting of a factor. */
const besideBlocks = ({ blocked = false, hard = null } = {}) =>
  (blocked
    ? " The interval is for runs in the average block: runs made on another day also differ by their own block, which " +
      "alone can put their average outside it, or bring it inside."
    : "") +
  (hard
    ? ` The interval takes each run as set up afresh: runs made after one setting of ${listed(hard)} differ together from ` +
      "those of another group, which alone can put their average outside it."
    : "");

/**
 * What the page says of one group of confirmation runs: where they are, and once their results are in, whether
 * their average falls inside the prediction interval for an average of that many runs, and what that means.
 * ``where`` names the place the runs test: "these settings", or "this blend" for a mixture's; ``of`` is intervalsOf.
 */
export function confirmationSentences(group, factors, { label, units }, where = "these settings", of = {}) {
  const unitsOf = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const at = listed(
    factors.map((f) => (typeof group.at[f.name] === "string" ? `${f.name} at ${group.at[f.name]}` : `${f.name} = ${withUnit(group.at[f.name], unitsOf[f.name])}`)),
  );
  const runs = (n) => `${n} run${n === 1 ? "" : "s"}`;
  const head = `${group.runs} confirmation ${group.runs === 1 ? "run" : "runs"} at ${at}.`;
  const range = group.interval ? rangeWords(group.interval, units) : null;
  if (!group.done) {
    const bounded = group.interval && group.interval.every((end) => end !== null);
    const between = group.interval ? (bounded ? `between ${rangeWords(group.interval, units, "and")}` : rangeWords(group.interval, units)) : null;
    const expect = between ? ` When their average${averagedOn(of.transform)} is ${between}, the runs agree with the model there.` : "";
    return [`${head} Enter their results in [Run].${expect}${between ? besideBlocks(of) : ""}`];
  }
  const some = group.done < group.runs ? ` ${group.done} of ${group.runs} results are in.` : "";
  if (!range) {
    return [`${head}${some} These runs leave no noise to judge by, so the page cannot judge their average.`];
  }
  const how = group.done > 1 ? averagedOn(of.transform) : ""; // one result is its own average on any scale
  const average = `The average of ${group.done === 1 ? "the one result" : `their ${runs(group.done)}`}${how || ","} ${withUnit(group.mean, units)},`;
  const interval = `the ${confidencePercent()} prediction interval for ${how ? "such an average" : "the average"} of ${runs(group.done)}, ${range}`;
  return group.inside
    ? [`${head}${some}`, `${average} is inside ${interval}: ${averageSays(true, `at ${where}`)}${besideBlocks(of)}`]
    : [
        `${head}${some}`,
        `${average} is outside ${interval}: ${averageSays(false, `at ${where}`)} Look for a term it lacks, or a change in the process.${besideBlocks(of)}`,
      ];
}

// ---------------------------------------------------------------- a mixture's best blend
/**
 * What the panel says first of a mixture's best blend: the prediction it gives, and that it is the goal's best. The
 * proportions follow in a table. ``words`` is the response's {label, units}.
 */
export function blendLead(best, { label, units }, { limits = false } = {}) {
  const predicted = withUnit(best.predicted, units);
  const blend = blendOf(best);
  if (best.goal !== "target") return `${blend} gives the ${SUPERLATIVE[best.goal]} ${label} the model predicts: ${predicted}.`;
  if (best.reached) return `${blend} gives ${label} on its target, ${withUnit(best.target, units)}, as the model predicts.`;
  const none = `No blend ${withinBounds(limits)}${processOf(best).length ? ", at any setting of the process," : ""}`;
  return `${none} reaches the target of ${withUnit(best.target, units)}. This one comes closest: ${predicted}.`;
}

/** The process variables of a best blend: its settings that are factors with a range. None for a mixture alone. */
const processOf = (best) => (best.settings ?? []).filter((setting) => setting.kind === "numeric");

/** What a sentence calls the best blend: with process variables, the blend is the best one at their settings. */
const blendOf = (best) => (processOf(best).length ? "This blend, at these process settings," : "This blend");

/**
 * Where a component's proportion lies, as the table of the best blend says it: at its lower or upper bound, and
 * whether the goal may be better past a bound you set, or between its bounds.
 */
export function blendWhere(setting, best = null, { label = "" } = {}) {
  if (!setting.end) return "between its bounds";
  const [which, bound, past] = setting.end === "high" ? ["upper", setting.high, "above"] : ["lower", setting.low, "below"];
  const at = `at its ${which} bound, ${num(bound)}`;
  return setting.beyond ? `${at}; ${better(best, label)} may lie ${past}` : at;
}

/**
 * What the table of the best blend cannot say, a sentence each: a target that other blends reach too, or a blend with
 * every component between its bounds, which is then the top (or the bottom) of the fitted surface.
 */
export function blendSentences(best) {
  if (best.goal === "target") return best.reached ? ["Other blends reach the target too."] : [];
  if ((best.settings ?? []).some((s) => s.end)) return [];
  const all = processOf(best).length ? "Every component is between its bounds, and every process variable inside its range" : "Every component is between its bounds";
  return [`${all}: this blend is the ${best.goal === "maximize" ? "top" : "bottom"} of the fitted surface.`];
}

/** What the panel says when the best blend leans on the model beyond the runs; else nothing. */
export const blendExtrapolation = (best) =>
  best.extrapolating ? `${blendOf(best)} lies beyond the runs, so the prediction leans on the model there: confirm it with a run.` : "";

/** The caution when no test of a mixture's model finds anything clearly larger than the noise. */
export const blendUnclearSaid = () =>
  `No test of the model finds the blends differ by more than the noise (every p-value is ${marked(String(significance()))} or above), so this blend may follow the noise.`;

/** What the chart of how tightly to weigh out each component moves: each along its Cox direction. */
export const BLEND_SENSITIVITY =
  "Each component is moved with the others keeping their proportions to each other, so the blend still sums to 1.";

/** The same chart of a blend with process variables: a process variable moves alone, the blend as it is. */
export const BLEND_PROCESS_SENSITIVITY = `${BLEND_SENSITIVITY} Each process variable is moved alone.`;

/**
 * How the confirmation runs weigh out the best blend: each proportion rounded, and the component that takes what the
 * rounding leaves, so the blend still sums to 1 (bootstrap._weighed).
 */
export function weighingSentence(best) {
  const { decimals = null, adjusted = null } = best.rounding ?? {};
  if (decimals === null) return "The confirmation runs use the blend as the search found it.";
  const each = `The confirmation runs weigh out each proportion to ${marked((10 ** -decimals).toFixed(decimals))}`;
  return adjusted ? `${each}, and ${adjusted} takes what the rounding leaves, so the blend still sums to 1.` : `${each}; the blend still sums to 1.`;
}

/**
 * The caption of the response surface drawn through the best settings: the factors not drawn are held at their
 * best settings. The legend, not the caption, names the dots and the star (charts.markBest), as a saved picture
 * keeps its legend and leaves the caption behind.
 */
export function bestContourCaption(_, { shaded = false, held = [], factors = [], chosen = false } = {}) {
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const at = (h) => (typeof h.value === "string" ? `${h.name} at ${h.value}` : `${h.name} at ${withUnit(h.value, units[h.name])}`);
  const others = held.length ? `, with ${listed(held.map(at))}, ${held.length === 1 ? "its best setting" : "their best settings"}` : "";
  const grey = shaded ? "; gray: settings outside your limits" : "";
  // The axes and the boxes under the surface name the two factors: the caption does not name them again.
  const which = factors.length === 2 ? "both factors" : chosen ? "the two factors you chose" : "the two factors with the largest main effects"; // logic.pairWords
  return `Drawn over ${which}${others}${grey}.`;
}

// ---------------------------------------------------------------- the run sheet's confirmation runs
/** The places on a run sheet of the runs its confirmation column marks with ``mark``, in order. */
function markedRows(design, mark) {
  const at = design.columns.indexOf(CONFIRMATION);
  if (at < 0) return [];
  return design.rows.flatMap((row, i) => (String(row[at] ?? "").trim().toLowerCase() === mark ? [i] : []));
}

/** What that column holds for a run of the design that failed, and has no result; mirrors bootstrap.FAILED. */
export const FAILED = "failed";

/** The places on a run sheet of the runs that failed, in order: runs of the design with no result to come. */
export const failedRows = (design) => markedRows(design, FAILED);

/**
 * A run sheet with the run at ``place`` marked as failed, or (``failed`` false) as a run to make again. The sheet
 * gains its confirmation column with the first mark and loses it with the last. Returns the new columns and rows.
 */
export function withFailed(design, place, failed) {
  const has = design.columns.includes(CONFIRMATION);
  let columns = has ? [...design.columns] : [...design.columns, CONFIRMATION];
  const at = columns.indexOf(CONFIRMATION);
  let rows = design.rows.map((row, i) => {
    const copy = has ? [...row] : [...row, null];
    if (i === place) copy[at] = failed ? FAILED : null;
    return copy;
  });
  if (rows.every((row) => !String(row[at] ?? "").trim())) {
    columns = columns.filter((_, j) => j !== at);
    rows = rows.map((row) => row.filter((_, j) => j !== at));
  }
  return { columns, rows };
}

/** The places on a run sheet of its confirmation runs, in order. */
export const confirmationRows = (design) => markedRows(design, CONFIRMS);

/** The places on a run sheet of its runs along the path of steepest ascent, in the path's order. */
export const pathRows = (design) => markedRows(design, ON_PATH);

/** The places on a run sheet of the runs that are no runs of its design: its confirmation runs and its runs on the path. */
export const apartRows = (design) => [...confirmationRows(design), ...pathRows(design)].sort((a, b) => a - b);

/**
 * The run sheet without its confirmation runs and its runs on the path: what the model is fitted to, and what the
 * picture of the limits draws.
 */
export function designRows(design) {
  const apart = new Set(apartRows(design));
  const at = design.columns.indexOf(CONFIRMATION);
  const columns = at < 0 ? design.columns : design.columns.filter((_, j) => j !== at);
  const keep = (row) => (at < 0 ? row : row.filter((_, j) => j !== at));
  return { columns, rows: design.rows.filter((_, i) => !apart.has(i)).map(keep), kept: design.rows.map((_, i) => !apart.has(i)) };
}

/**
 * Add ``count`` confirmation runs at the settings ``at`` (each factor's value, or a categorical factor's level) to
 * the end of a run sheet. They take the next places in the run order, no place in the standard order and no block,
 * and the run sheet gains its confirmation column the first time. Returns the new columns and rows.
 */
export const withConfirmationRuns = (design, at, count = CONFIRMATION_RUNS) => withMarkedRuns(design, Array(count).fill(at), CONFIRMS);

/**
 * Add the runs along a path of steepest ascent to the end of a run sheet, in the path's order, which is the order
 * they are made in: ``path`` holds each run's settings. As confirmation runs, they are no runs of the design.
 */
export const withPathRuns = (design, path) => withMarkedRuns(design, path, ON_PATH);

/** Add runs at the settings given, one each, to the end of a run sheet, marked ``mark`` in its confirmation column. */
function withMarkedRuns(design, settings, mark) {
  const has = design.columns.includes(CONFIRMATION);
  const columns = has ? [...design.columns] : [...design.columns, CONFIRMATION];
  const rows = design.rows.map((row) => (has ? [...row] : [...row, null]));
  const order = columns.indexOf("Run order");
  const last = Math.max(0, ...rows.map((row) => Number(row[order]) || 0));
  settings.forEach((at, i) => {
    rows.push(columns.map((c) => (c === "Run order" ? last + i + 1 : c === CONFIRMATION ? mark : c in at ? at[c] : null)));
  });
  return { columns, rows };
}

/**
 * Take a run sheet's confirmation runs away, with their results and sources. ``results`` and ``marks`` hold each
 * response's results and their sources, by its column.
 */
export const withoutConfirmationRuns = (design, results, marks, curves = null) => withoutRuns(design, confirmationRows(design), results, marks, curves);

/** Take a run sheet's runs on the path away, with their results and sources. */
export const withoutPathRuns = (design, results, marks, curves = null) => withoutRuns(design, pathRows(design), results, marks, curves);

/** A run sheet less the runs at the places ``gone``; its confirmation column goes too once it marks no run. */
function withoutRuns(design, gone, results, marks, curves) {
  const out = new Set(gone);
  const kept = design.rows.map((_, i) => !out.has(i));
  const at = design.columns.indexOf(CONFIRMATION);
  let rows = design.rows.filter((_, i) => kept[i]);
  let columns = design.columns;
  if (at >= 0 && rows.every((row) => !String(row[at] ?? "").trim())) {
    columns = columns.filter((_, j) => j !== at);
    rows = rows.map((row) => row.filter((_, j) => j !== at));
  }
  const keep = (byName) => Object.fromEntries(Object.entries(byName).map(([name, values]) => [name, values.filter((_, i) => kept[i])]));
  return { columns, rows, results: keep(results), marks: keep(marks), curves: curves && curves.filter((_, i) => kept[i]) };
}

/** Whether a run sheet holds confirmation runs at these settings already, the settings ``at`` as the page adds them. */
export function confirmedAt(design, at) {
  return confirmationRows(design).some((i) => Object.entries(at).every(([name, value]) => design.rows[i][design.columns.indexOf(name)] === value));
}

// ---------------------------------------------------------------- the settings that balance the responses
/**
 * How strongly the good end of a response's acceptable range counts, as the balance's table words it; mirrors
 * bootstrap.SHAPES, and bootstrap.SMOOTH after them: the curve that never reaches 0 past the ends of the range.
 */
export const GOOD_END = { less: "Less", even: "Evenly", more: "More", much_more: "Much more", smooth: "Smoothly" };

/** The shape a response's desirability has unless the reader chooses another; mirrors bootstrap.SHAPE. */
export const SHAPE = "even";

/** The importances a response can have, and the one it has unless the reader sets it; mirror bootstrap.IMPORTANCES and IMPORTANCE. */
export const IMPORTANCES = [1, 2, 3, 4, 5];
export const IMPORTANCE = 3;

/** A desirability as the page writes it: two decimals, enough to compare one response's with another's, and 0 or 1 only when it is. */
export const dWords = hundredths;

/** A response's goal as the balance's table says it: "Maximize", "Minimize", or "Target 63%". */
export function goalWords(r) {
  if (r.goal === "maximize") return "Maximize";
  if (r.goal === "minimize") return "Minimize";
  return `Target ${withUnit(r.target, r.units)}`;
}

/**
 * What a response's acceptable range still needs, as the reader types it, in bootstrap._balance_goal's words; "" when
 * it is ready. ``low`` and ``high`` are the numbers typed, null for a box left blank (its default holds).
 */
export function goalProblem(r, low, high) {
  const from = low ?? r.default_low;
  const to = high ?? r.default_high;
  if (!Number.isFinite(from) || !Number.isFinite(to) || !(from < to)) {
    return `The acceptable range of ${r.label} must run from a lower value to a higher one.`;
  }
  if (r.goal === "target" && !(from < r.target && r.target < to)) {
    return `The target of ${r.label}, ${num(r.target)}, must lie inside its acceptable range.`;
  }
  return "";
}

/**
 * What the balance panel says first: how good the balance is, as the overall desirability D. With D of 0, no setting
 * makes every response acceptable, and the settings shown are those that come closest. Of a mixture's blend with
 * ``blend``.
 */
export function balanceLead(b, { blend = false, limits = false } = {}) {
  if (b.composite <= 0) {
    return blend
      ? `No blend ${withinBounds(limits)} makes every response acceptable. This one comes closest: widen an acceptable range to find a balance.`
      : "No setting in your ranges makes every response acceptable. These settings come closest: widen an acceptable range to find a balance.";
  }
  const these = blend ? "This blend" : "These settings";
  if (b.composite >= 1) return `${these} ${blend ? "makes" : "make"} every response as good as it gets: an overall desirability of 1.`;
  return `${these} ${blend ? "balances" : "balance"} the responses best: an overall desirability of ${dWords(b.composite)}.`;
}

/**
 * Which response holds the overall desirability down most, and by how much: the one whose desirability, counted by its
 * importance, is lowest. Its importance is said when the importances differ. Nothing when every response is as good
 * as it gets; with D of 0, the responses not acceptable at these settings.
 */
export function limitingSentence(b, { blend = false } = {}) {
  if (b.composite >= 1) return "";
  if (b.composite <= 0) {
    const out = b.responses.filter((r) => r.d <= 0).map((r) => r.label);
    return `At ${blend ? "this blend" : "these settings"} ${listed(out)} ${out.length === 1 ? "is" : "are"} not acceptable: a desirability of 0.`;
  }
  const r = b.responses.find((one) => one.name === b.limiting);
  const differ = new Set(b.responses.map((one) => one.importance)).size > 1;
  return `${r.label} holds the overall desirability down most: its desirability is ${dWords(r.d)}${differ ? `, at importance ${r.importance}` : ""}.`;
}

/**
 * Each response at the balanced settings, a row each for a table: its name, its prediction, its prediction
 * interval for one new run at the study's level, and its desirability.
 */
export function balanceRows(b) {
  return b.responses.map((r) => [
    r.label,
    withUnit(r.predicted, r.units),
    r.prediction ? rangeWords(r.prediction, r.units) : "",
    dWords(r.d),
  ]);
}

/** The leverage at the balanced settings, for the model that leans furthest on the runs, as a sentence. */
export function balanceLeverage(b) {
  const r = b.responses.find((one) => one.name === b.leverage_of);
  const where = b.extrapolating ? "above" : "within";
  return `The leverage here is ${lev(b.leverage)} for ${r.label}'s model, ${where} its runs': ${lev(b.max_leverage)} at most.`;
}

/**
 * What the table of settings cannot say of the balanced settings: the limits they are on, and the factors no response's
 * model holds, each held at the center or at its first level.
 */
export function balanceWhere(b) {
  const said = (b.limits ?? []).map((limit) => `These settings are on your limit ${limit.index + 1}, ${limit.expression}.`);
  for (const s of (b.settings ?? []).filter((one) => !one.in_model)) {
    said.push(
      s.kind === "categorical"
        ? `${s.name} is in no response's model, so either level serves; these settings use ${s.value}.`
        : `${s.name} is in no response's model, so it changes nothing; these settings hold it at the center.`,
    );
  }
  return said;
}

/**
 * The caption of the overlay of the acceptable ranges: the two factors drawn and why, where the others are held,
 * and what the shading, the lines, the gray and the star mean. ``factors`` are the spec's, for their units.
 */
export function overlayCaption(overlay, factors = [], responses = []) {
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const at = (h) => (typeof h.value === "string" ? `${h.name} at ${h.value}` : `${h.name} at ${withUnit(h.value, units[h.name])}`);
  const held = overlay.held ?? [];
  const others = held.length ? `, with ${listed(held.map(at))}, ${held.length === 1 ? "its balanced setting" : "their balanced settings"}` : "";
  const grey = overlay.runnable ? "; gray: settings outside your limits" : "";
  const { everywhere, nowhere } = missedBoundaries(overlay, responses);
  const missed = (labels, said) => (labels.length ? ` No line for ${listed(labels)}: ${labels.length === 1 ? "it is" : "they are"} ${said}.` : "");
  const narrow = everywhere.length ? " Narrow a range in the table to draw its boundary." : "";
  return (
    `Drawn over ${overlay.x} and ${overlay.y}, the two factors that move the responses' desirabilities most${others}. ` +
    `Shaded where every response is acceptable; each line is a response's acceptable boundary${grey}; the star marks the balanced settings.` +
    missed(everywhere, "acceptable at every setting drawn") +
    narrow +
    missed(nowhere, "not acceptable at any setting drawn")
  );
}

/**
 * The caption of a mixture's overlay of the acceptable ranges over its triangle: what the shading, the lines and the
 * star mean, and why a response has no line. ``responses`` are the balance's, for each one's label, goal and range.
 */
export function blendOverlayCaption(overlay, responses = []) {
  const { everywhere, nowhere } = missedBoundaries(overlay, responses);
  const missed = (labels, said) => (labels.length ? ` No line for ${listed(labels)}: ${labels.length === 1 ? "it is" : "they are"} ${said}.` : "");
  const narrow = everywhere.length ? " Narrow a range in the table to draw its boundary." : "";
  return (
    `${triangleWords(overlay)} Shaded where every response is ` +
    "acceptable; each line is a response's acceptable boundary; the star marks the balanced blend." +
    missed(everywhere, "acceptable at every blend drawn") +
    narrow +
    missed(nowhere, "not acceptable at any blend drawn")
  );
}

/**
 * What a mixture's triangle is, as the caption of each chart drawn over it starts. Of four components or more it is of
 * three, the others held (``overlay.held``, each name with its fraction) at the blend the chart is drawn through.
 */
const triangleWords = (overlay) =>
  overlay.held && !Array.isArray(overlay.held)
    ? `Each point is a blend with ${heldWords(overlay.held)}; the other three share the rest, and each corner is where one of them takes all of it.`
    : "Each corner is a pure component and each point a blend the bounds allow.";

/**
 * Why a mixture of four components or more has no triangle here: it is drawn over three, the others held at the blend
 * found, and there is no such blend, or the others leave the three nothing to share.
 */
export const NO_BLEND_OVERLAY =
  "With four components or more the triangle is drawn through the blend found, with three of them on it; here there is no such blend, or the others leave the three nothing, so none is drawn.";

/**
 * The responses whose acceptable boundary misses the settings the overlay draws, by what that means: acceptable at
 * every setting drawn, or at none. ``responses`` are the balance's, for each one's label, goal and range.
 */
export function missedBoundaries(overlay, responses = []) {
  const byName = Object.fromEntries(responses.map((r) => [r.name, r]));
  const everywhere = [];
  const nowhere = [];
  for (const surface of overlay.responses ?? []) {
    const r = byName[surface.name];
    if (!r) continue;
    const values = surface.z.flat();
    const [lo, hi] = [Math.min(...values), Math.max(...values)];
    if (surface.levels.some((level) => level > lo && level < hi)) continue;
    const ok = (r.goal === "minimize" || lo >= r.low) && (r.goal === "maximize" || hi <= r.high);
    (ok ? everywhere : nowhere).push(r.label);
  }
  return { everywhere, nowhere };
}

/**
 * What the page says of one group of confirmation runs, response by response: where they are, and for each response
 * with a goal, once its results are in, whether their average falls inside the prediction interval for an average of
 * that many runs. ``responses`` are the balance's, for each one's words. Returns the sentences and the group's state:
 * ``inside`` when every response's average is, ``outside`` when one is not, else ``waiting``. ``of`` is intervalsOf.
 */
export function balanceConfirmation(group, factors, responses, of = {}) {
  const unitsOf = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const words = Object.fromEntries(responses.map((r) => [r.name, r]));
  const at = listed(
    factors.map((f) => (typeof group.at[f.name] === "string" ? `${f.name} at ${group.at[f.name]}` : `${f.name} = ${withUnit(group.at[f.name], unitsOf[f.name])}`)),
  );
  const said = [`${group.runs} confirmation ${group.runs === 1 ? "run" : "runs"} at ${at}.`];
  for (const v of group.responses) {
    const { label, units } = words[v.name];
    if (!v.done) {
      said.push(`${label}: no result yet; enter it in [Run].`);
      continue;
    }
    if (!v.interval) {
      said.push(`${label}: these runs leave no noise to judge by, so the page cannot judge its average.`);
      continue;
    }
    const how = v.done > 1 ? averagedOn(v.transform) : "";
    const average = `the average of ${v.done === 1 ? "the one result" : `${v.done} results`}${how || ","} ${withUnit(v.mean, units)}`;
    const range = `${num(v.interval[0])} to ${withUnit(v.interval[1], units)}`;
    said.push(
      `${label}: ${average}, is ${v.inside ? "inside" : "outside"} the ${confidencePercent()} prediction interval, ${range}: ` +
        averageSays(v.inside, "here"),
    );
  }
  const judged = group.responses.filter((v) => v.inside !== null);
  if (judged.length && besideBlocks(of)) said.push(besideBlocks(of).trim());
  if (judged.length > 1) said.push("Each response is judged alone, so the more there are, the likelier one is outside by chance.");
  const state = judged.some((v) => !v.inside) ? "outside" : judged.length === group.responses.length ? "inside" : "waiting";
  return { said, state };
}

/** What stands where other blends nearly as good would, when the bounds leave none far enough from the balanced one for the search to list. */
export const BLENDS_TOO_CLOSE =
  "The search lists another blend nearly as good only when it lies far from the balanced one, and your bounds leave no blend that far. " +
  "Press a point on the chart to see what another blend gives.";

// ---------------------------------------------------------------- what if: each model at the reader's settings
/**
 * The columns the models are fitted on at the reader's settings: a numeric factor's setting coded from its range, -1 at
 * its low end and +1 at its high end, as bootstrap._coded_column codes it, and a categorical factor's level as the
 * columns Python wrote for it (bootstrap._coding). A mixture's component is its proportion as it is, as its Scheffé
 * model is fitted. ``factors`` is bootstrap.predictors' ``factors``; ``settings`` holds each factor's number in its own
 * units, or its level.
 */
export function columnsAt(factors, settings) {
  const columns = {};
  for (const f of factors) {
    if (f.kind === "component") columns[f.name] = settings[f.name];
    else if (f.kind === "numeric") columns[f.name] = (settings[f.name] - (f.high + f.low) / 2) / ((f.high - f.low) / 2);
    else Object.assign(columns, f.columns[f.levels.indexOf(settings[f.name])]);
  }
  return columns;
}

/**
 * A response's prediction at the columns of some settings (see columnsAt), from its fit as bootstrap.predictors sends
 * it, as bootstrap._FittedModel.at gives it: the prediction, its confidence interval for the mean and prediction
 * interval for one new run (null without residual degrees of freedom), and the leverage there, with whether it is
 * above the largest of the runs', as best_settings judges it. Each term is the product of the columns it names. A
 * response fitted on a transform's scale (its ``transform``) has its prediction and intervals put back in its units.
 */
export function predictAt(fit, columns) {
  const { predicted, leverage } = modelAt(fit, columns);
  const extrapolating = leverage > fit.max_leverage * (1 + 1e-9) + 1e-12;
  const out = { predicted, confidence: null, prediction: null, leverage, max_leverage: fit.max_leverage, extrapolating };
  if (fit.mse === null || fit.t === null) return putBackAt(out, fit.transform);
  const mean = fit.t * Math.sqrt(fit.mse * leverage);
  const single = fit.t * Math.sqrt(fit.mse * (1 + leverage));
  const intervals = { confidence: [predicted - mean, predicted + mean], prediction: [predicted - single, predicted + single] };
  return putBackAt({ ...out, ...intervals }, fit.transform);
}

/** A fit's prediction at the columns of some settings, on the scale it is fitted on, and the leverage there. */
function modelAt(fit, columns) {
  const row = fit.terms.map((parts) => parts.reduce((product, name) => product * columns[name], 1));
  const predicted = row.reduce((sum, x, i) => sum + x * fit.coefficients[i], 0);
  const spread = row.map((_, i) => fit.inverse[i].reduce((sum, v, j) => sum + v * row[j], 0));
  const leverage = Math.max(0, row.reduce((sum, x, i) => sum + x * spread[i], 0)); // never below 0 but by round-off
  return { predicted, leverage };
}

/**
 * A prediction as the runs a reader might get at the columns of some settings (see columnsAt), least first: one for
 * each of the fit's ``run_quantiles``, the t values of equally likely runs (bootstrap.PREDICTED_RUNS of them), about
 * the prediction with the spread of one new run there. The least and the greatest are the two ends of predictAt's
 * prediction interval, so the two cannot disagree. In the response's units; null without residual degrees of
 * freedom, or when a transform cannot put one of them back.
 */
export function runsAt(fit, columns) {
  if (fit.mse === null || !fit.run_quantiles) return null;
  const { predicted, leverage } = modelAt(fit, columns);
  const single = Math.sqrt(fit.mse * (1 + leverage));
  const runs = putBack(fit.run_quantiles.map((q) => predicted + q * single), fit.transform);
  return runs.every(Number.isFinite) ? runs : null; // each transform rises with the scale it is fitted on, so the order holds
}

/** Whether each of some runs is inside a window, ``[least, most]`` with null for an end left open; with no window, every one. */
export const insideWindow = (runs, [least, most] = [null, null]) => runs.map((run) => (least === null || run >= least) && (most === null || run <= most));

/**
 * The goal a response is judged against in the what-if table, ``{ band: [least, most], from }`` with null for an end
 * left open, or null when it has none. The window the reader typed for it under a specification comes first
 * (``window``, as state.window.windows holds it); else its acceptable range in the balance (``balanced``, its entry in
 * bootstrap.balance's responses), by its goal: at least the low end to maximize, at most the high end to minimize,
 * the whole range for a target.
 */
export function goalBand(window, balanced) {
  if (window && window.some((end) => end !== null)) return { band: [window[0], window[1]], from: "window" };
  if (!balanced || !Number.isFinite(balanced.low) || !Number.isFinite(balanced.high)) return null;
  const band = { maximize: [balanced.low, null], minimize: [null, balanced.high] }[balanced.goal] ?? [balanced.low, balanced.high];
  return { band, from: "balance" };
}

/** A goal band in words, as the what-if table's head writes it: "52.7 to 67.9%", "at least 52.7%", "at most 66.5 $/kg". */
export function goalBandWords([least, most], units = "") {
  if (least !== null && most !== null) return `${num(least)} to ${withUnit(most, units)}`;
  return least !== null ? `at least ${withUnit(least, units)}` : `at most ${withUnit(most, units)}`;
}

/** The chance that Student's t on ``df`` degrees of freedom, a whole number, is at most ``t``: its closed form, a finite sum. */
function atMostT(t, df) {
  if (!Number.isFinite(t)) return t > 0 ? 1 : 0;
  const angle = Math.atan(t / Math.sqrt(df));
  const cos = Math.cos(angle);
  const odd = df % 2 === 1;
  let term = odd ? cos : 1;
  let sum = df > 1 ? term : 0;
  for (let j = odd ? 3 : 2; j < df; j += 2) {
    term *= ((j - 1) / j) * cos * cos;
    sum += term;
  }
  const between = odd ? (2 / Math.PI) * (angle + Math.sin(angle) * sum) : Math.sin(angle) * sum; // the chance of -t to t
  return (1 + between) / 2;
}

/** An end of a goal band on the scale a transform fits on (putBack's inverse): a result past the least there can be is no bound. */
function onScale(end, transform) {
  if (!transform) return end;
  if (transform === "sqrt") return end < 0 ? -Infinity : Math.sqrt(end);
  if (end <= 0) return -Infinity;
  return transform === "log" ? Math.log(end) : -1 / end;
}

/**
 * The chance that one new run at the columns of some settings (see columnsAt) is inside a goal band, ``[least, most]``
 * with null for an end left open: from the same prediction, spread and degrees of freedom as predictAt's prediction
 * interval, on the scale the response is fitted on. Null without residual degrees of freedom.
 */
export function chanceInside(fit, columns, [least, most]) {
  if (fit.mse === null || !fit.df) return null;
  const { predicted, leverage } = modelAt(fit, columns);
  const single = Math.sqrt(fit.mse * (1 + leverage));
  const below = (end) => atMostT((onScale(end, fit.transform) - predicted) / single, fit.df);
  // A square root fitted below 0 is a result of 0 (putBack), and 0 is inside a band that starts there.
  const open = least === null || (fit.transform === "sqrt" && least <= 0);
  return Math.max(0, (most === null ? 1 : below(most)) - (open ? 0 : below(least)));
}

/**
 * How a prediction stands against its goal band, by ``interval`` (the prediction interval for one new run) and
 * ``chance`` (chanceInside, that one new run is inside the band); both null for a model with no runs left to estimate
 * the noise, which is judged by the prediction alone. ``level`` is 0 when the whole interval is inside, 3 when it is
 * all outside, and between them 1 when a new run is at least as likely inside as not, else 2: a prediction inside a
 * band much narrower than the interval is no sign that a run will be. ``met`` is whether the goal is met or likely
 * met (levels 0 and 1). The word is "inside" and so on for a band with two ends, "meets" and so on for one with one.
 */
export function goalVerdict(predicted, interval, [least, most], chance) {
  const inside = (v) => (least === null || v >= least) && (most === null || v <= most);
  // An end that cannot be put back from a transform's scale has no bound (see rangeWords).
  const [lo, hi] = interval ? [interval[0] ?? -Infinity, interval[1] ?? Infinity] : [predicted, predicted];
  const reaches = (least === null || hi >= least) && (most === null || lo <= most);
  const level = inside(lo) && inside(hi) ? 0 : !reaches ? 3 : chance !== null && chance >= 0.5 ? 1 : 2;
  const words = least !== null && most !== null ? VERDICT_TWO_ENDS : VERDICT_ONE_END;
  return { level, met: level <= 1, word: words[level] };
}

/**
 * The best run so far, as the what-if table's headline names it. Of the runs measured for every response judged (those
 * with a band in ``bands``, by name; with none, ``lead`` alone), the one inside the most goals, then the best for the
 * goal of ``lead``, the response Learn shows: the highest to maximize, the lowest to minimize, the closest to a target.
 * ``results`` holds each response's results by name, one per run, null where not measured. Returns the run's ``place``
 * on the run sheet, how many goals it ``met`` and how many are ``judged``; or null when no run is measured.
 */
export function bestRun(results, bands, lead) {
  const judged = Object.keys(bands).length ? Object.keys(bands) : [lead.name];
  const toward = { maximize: (v) => v, minimize: (v) => -v }[lead.goal] ?? ((v) => -Math.abs(v - lead.target));
  const runs = (results[lead.name] ?? []).map((_, place) => place);
  let best = null;
  for (const place of runs) {
    const values = [...new Set([...judged, lead.name])].map((name) => results[name]?.[place]);
    if (!values.every(Number.isFinite)) continue;
    const met = judged.filter((name) => bands[name] && insideWindow([results[name][place]], bands[name])[0]).length;
    const score = toward(results[lead.name][place]);
    if (!best || met > best.met || (met === best.met && score > best.score)) best = { place, met, score };
  }
  return best && { place: best.place, met: best.met, judged: Object.keys(bands).length };
}

/** The words of goalVerdict's levels, for a band with two ends and for one with one. */
export const VERDICT_TWO_ENDS = ["inside", "likely inside", "probably outside", "outside"];
export const VERDICT_ONE_END = ["meets", "likely meets", "probably misses", "misses"];

/**
 * Where to draw runs as dots that pile up where the runs are close: each run's column of ``columns`` across
 * ``[low, high]``, and its place in that column's pile, 0 at the foot.
 */
export function dotPiles(runs, [low, high], columns) {
  const piled = new Map();
  return runs.map((run) => {
    const column = Math.min(columns - 1, Math.max(0, Math.floor(((run - low) / (high - low || 1)) * columns)));
    piled.set(column, (piled.get(column) ?? -1) + 1);
    return { column, level: piled.get(column) };
  });
}

/**
 * The runs in words: how far they reach, and how many are inside what they are judged against, ``within`` ("your
 * window", "its goal"), when they are judged. ``words`` is the response's ``label`` and ``units``; ``inside`` is
 * insideWindow's answer.
 */
export function runsWords(runs, inside, { label, units }, within = null) {
  const reach = `${label} as ${runs.length} runs you might get: ${rangeWords([runs[0], runs.at(-1)], units)}.`;
  return within ? `${reach} ${inside.filter(Boolean).length} of them are inside ${within}.` : reach;
}

/** A prediction and its intervals on a transform's scale, put back in the response's units; the leverage as it is. */
function putBackAt(at, transform) {
  if (!transform) return at;
  return { ...at, ...Object.fromEntries(["predicted", "confidence", "prediction"].map((key) => [key, putBack(at[key], transform)])) };
}

/**
 * A curve predicted at the columns of some settings (see columnsAt), from its fit as bootstrap.functional sends it,
 * with the bands, at the study's level, that the library's FunctionalFit.predict gives there. The curve is ``mean`` plus the model row times
 * ``map``, at each of ``points``; each bootstrap replicate's is the same from its own. The band at each point is the
 * curve plus or minus ``t`` times the replicates' standard deviation there. The band over the whole curve takes the
 * ``level`` quantile of each replicate's largest departure, in those standard deviations, times ``widening``.
 */
export function curveAt(fit, columns) {
  const row = fit.terms.map((parts) => parts.reduce((product, name) => product * columns[name], 1));
  const along = (mean, map) => mean.map((m, g) => row.reduce((sum, x, j) => sum + x * map[j][g], m));
  const curve = along(fit.mean, fit.map);
  const replicates = fit.replicates.map((r) => along(r.mean, r.map));
  const error = curve.map((_, g) => spread(replicates.map((r) => r[g])));
  const largest = replicates.map((r) => Math.max(...r.map((v, g) => (error[g] > 0 ? Math.abs(v - curve[g]) / error[g] : 0))));
  const critical = fit.widening * quantile(largest, fit.level);
  const band = (k) => [curve.map((c, g) => c - k * error[g]), curve.map((c, g) => c + k * error[g])];
  return { curve, error, pointwise: band(fit.t), simultaneous: band(critical), critical };
}

/** The standard deviation of some numbers, about their mean, over one fewer than there are. */
function spread(values) {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  return Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (values.length - 1));
}

/** The ``q`` quantile of some numbers, between the two nearest by a straight line, as numpy's quantile gives it. */
function quantile(values, q) {
  const sorted = [...values].sort((a, b) => a - b);
  const at = (sorted.length - 1) * q;
  const low = Math.floor(at);
  return low + 1 < sorted.length ? sorted[low] + (at - low) * (sorted[low + 1] - sorted[low]) : sorted[low];
}

/**
 * Where the what-if panel starts, and comes back to: the balanced settings while the responses are balanced, else the
 * best settings for the goal of the response Learn shows, else each numeric factor at the center of its range and each
 * categorical one at its first level. ``factors`` is bootstrap.predictors' ``factors``; ``balance`` and ``best`` are
 * what bootstrap.balance and best_settings answered, or null. Returns ``from``, which of the three, and the settings.
 */
export function whatIfStart(factors, balance, best) {
  const [from, found] = balance?.settings ? ["balanced", balance.settings] : best?.settings ? ["best", best.settings] : ["center", []];
  const given = Object.fromEntries(found.map((s) => [s.name, s.value]));
  const blend = middleBlend(factors);
  const middle = (f) => (f.kind === "component" ? blend[f.name] : f.kind === "numeric" ? (f.low + f.high) / 2 : f.levels[0]);
  return { from, settings: Object.fromEntries(factors.map((f) => [f.name, given[f.name] ?? middle(f)])) };
}

/** How near to 1 a blend's proportions must sum, against round-off. */
const BLEND_TOLERANCE = 1e-9;

const blendParts = (factors) => factors.filter((f) => f.kind === "component");
const rounded = (value) => Number(value.toPrecision(12)); // 0.3, not 0.30000000000000004

/**
 * The blend the what-if panel starts at with no best blend to start from: each component at its lower bound, and
 * what that leaves of the whole shared by the room each has above it. With no bounds, each takes an equal part.
 */
export function middleBlend(factors) {
  const parts = blendParts(factors);
  const left = 1 - parts.reduce((sum, f) => sum + f.low, 0);
  const room = parts.reduce((sum, f) => sum + (f.high - f.low), 0);
  return Object.fromEntries(parts.map((f) => [f.name, rounded(f.low + (room > 0 ? (left * (f.high - f.low)) / room : 0))]));
}

/**
 * The proportions a component can take, the others within their bounds: its own bounds, narrowed where the others'
 * bounds leave it more, or less, of the whole than they would.
 */
export function blendRange(factors, name) {
  const parts = blendParts(factors);
  const f = parts.find((one) => one.name === name);
  const others = parts.filter((one) => one !== f);
  const lows = others.reduce((sum, one) => sum + one.low, 0);
  const highs = others.reduce((sum, one) => sum + one.high, 0);
  return [Math.max(f.low, 1 - highs), Math.min(f.high, 1 - lows)];
}

/**
 * A blend with one component moved to ``value``: the others share what is left of the whole as they shared it before,
 * each in proportion to how far it was above its lower bound (its Cox direction), so the proportions still sum to 1.
 * The value is first held to what the others' bounds allow (blendRange), and a component that would pass its upper
 * bound stops there, the rest shared among the others. Returns every component's proportion.
 */
export function blendMoved(factors, settings, name, value) {
  const parts = blendParts(factors);
  const [least, most] = blendRange(factors, name);
  const at = Math.min(most, Math.max(least, value));
  const out = { [name]: rounded(at) };
  let free = parts.filter((f) => f.name !== name);
  let left = 1 - at - free.reduce((sum, f) => sum + f.low, 0); // to share above the others' lower bounds
  const above = (f) => Math.max(0, settings[f.name] - f.low);
  const weight = free.some((f) => above(f) > 0) ? above : (f) => f.high - f.low;
  for (let capped = true; capped && free.length; ) {
    capped = false;
    const total = free.reduce((sum, f) => sum + weight(f), 0);
    for (const f of free) {
      const part = total > 0 ? (left * weight(f)) / total : left / free.length;
      if (part > f.high - f.low + BLEND_TOLERANCE) {
        out[f.name] = f.high; // at its upper bound: the others share what is left
        left -= f.high - f.low;
        free = free.filter((one) => one !== f);
        capped = true;
        break;
      }
    }
  }
  const total = free.reduce((sum, f) => sum + weight(f), 0);
  for (const f of free) out[f.name] = rounded(f.low + (total > 0 ? (left * weight(f)) / total : left / free.length));
  return out;
}

/** The What-if row's preset of where it starts, by whatIfStart's ``from``, and of the middle of the ranges. */
export const WHAT_IF_PRESET = {
  balanced: "the best for every goal",
  best: "the best settings",
  center: "the middle",
};

/**
 * Whether settings the panel holds still fit the factors: every factor has one, a number inside its range or one of
 * its levels. Settings kept from before an analysis are kept after it when they do.
 */
export const settingsFit = (factors, settings) => Boolean(settings) && scenarioProblem(factors, settings) === null;

/**
 * Why the models do not predict at settings kept from the panel, in a sentence, or null when they do: a factor the
 * settings do not set, a number outside its factor's range, a level the factor does not have, or a limit on the
 * settings they break (``broken``, as bootstrap.outside_limits answered). A study or a workbook edited since the settings
 * were kept can hold the first three. ``factors`` is bootstrap.predictors' ``factors``; ``units`` each factor's units.
 */
/** The comparison that holds where a limit for one level's own does not: "not (... and T > 170)" is T <= 170. */
const OTHERWISE = { ">": "<=", ">=": "<", "<": ">=", "<=": ">" };

/**
 * A limit as a sentence shows it. A limit for one level of a categorical factor, which Python reads as
 * ``not (RM == 'A' and conc > 1.5)``, reads "conc <= 1.5 when RM is A"; two levels never run together read
 * "never RM is A and Line is 2 together". Any other limit is shown as it is written.
 */
export function limitWords(expression) {
  // shortcut: a label that holds " and " is not split right, and the limit is then shown as written.
  const inner = /^not \((.+)\)$/.exec(expression);
  if (!inner) return expression;
  const when = [];
  const holds = [];
  for (const part of inner[1].split(" and ")) {
    const level = /^(\S+) == '(.*)'$/.exec(part);
    const compared = /^(.+) (<=|>=|<|>) (.+)$/.exec(part);
    if (level) when.push(`${level[1]} is ${level[2].replaceAll("\\'", "'")}`);
    else if (compared) holds.push(`${compared[1]} ${OTHERWISE[compared[2]]} ${compared[3]}`);
    else return expression;
  }
  if (!when.length || holds.length > 1) return expression;
  return holds.length ? `${holds[0]} when ${when.join(" and ")}` : `never ${when.join(" and ")} together`;
}

export function scenarioProblem(factors, settings, units = {}, broken = []) {
  const not = "so the models do not predict there";
  const parts = blendParts(factors);
  if (parts.length && parts.every((f) => Number.isFinite(settings[f.name]))) {
    const whole = parts.reduce((sum, f) => sum + settings[f.name], 0);
    if (Math.abs(whole - 1) > 1e-6) return `This blend's proportions sum to ${num(whole)}, not to 1, ${not}.`;
  }
  for (const f of factors) {
    const v = settings[f.name];
    if (v === undefined) return `These settings do not set ${f.name}, ${not}.`;
    if (f.kind === "categorical") {
      if (!f.levels.includes(v)) return `${f.name} at ${v} is none of its levels, ${listed(f.levels)}, ${not}.`;
      continue;
    }
    const [low, high] = [Math.min(f.low, f.high), Math.max(f.low, f.high)];
    if (!(Number.isFinite(v) && v >= low && v <= high)) {
      const value = typeof v === "number" ? withUnit(v, units[f.name]) : v;
      return `${f.name} = ${value} is outside its range, ${num(low)} to ${withUnit(high, units[f.name])}, ${not}.`;
    }
  }
  if (!broken.length) return null;
  return `These settings break ${listed(broken.map((limit) => `your limit ${limit.index + 1}, ${limitWords(limit.expression)}`))}, ${not}.`;
}

/** Settings as the list of kept settings writes them: "T = 175 degC, Catalyst at B", for each factor they set. */
export function settingsWords(factors, settings, units = {}) {
  return factors
    .filter((f) => f.name in settings)
    .map((f) => settingWords({ kind: f.kind, name: f.name, value: settings[f.name] }, units[f.name]))
    .join(", ");
}

/**
 * The name settings are kept under, from what the reader typed (on one line, at most ``held.name`` characters), or
 * "Settings 1" and on when nothing was typed, and what stops them being kept, in a sentence, or null: the study keeps
 * ``held.count`` already, or keeps settings under that name. ``kept`` is the study's, each {name, settings}.
 */
export function keptAs(typed, kept, held) {
  const taken = new Set(kept.map((s) => s.name));
  let name = typed.replace(/[\s\u0000-\u001f\u007f-\u009f]+/g, " ").trim().slice(0, held.name).trim();
  if (name && taken.has(name)) return { name, problem: `Settings are kept as ${name} already: give these another name.` };
  for (let n = kept.length + 1; !name || taken.has(name); n++) name = `Settings ${n}`;
  if (kept.length >= held.count) return { name, problem: `A study keeps ${held.count} settings at most: delete one to keep these.` };
  return { name, problem: null };
}

/** How many points a numeric factor's profile is drawn through, its two ends among them. */
export const PROFILE_POINTS = 25;

/**
 * One factor's profile for a response: what the response's model predicts as that factor alone moves, the others
 * where ``settings`` has them. ``fit`` is the response's, as bootstrap.predictors sends it, and ``factors`` its list.
 * A numeric factor has a point at each of PROFILE_POINTS values from its low end to its high end, a categorical one
 * at each of its levels. Each point is its ``value`` with what predictAt gives there: ``predicted``, the
 * ``confidence`` interval for the mean (null when the fit has no run left to measure the noise), and whether the
 * settings lie beyond the runs (``extrapolating``).
 */
export function profileOf(fit, factors, settings, name) {
  const f = factors.find((one) => one.name === name);
  const blend = f.kind === "component";
  // A component moves along its Cox direction, over the proportions the others' bounds allow it.
  const [low, high] = blend ? blendRange(factors, name) : [Math.min(f.low, f.high), Math.max(f.low, f.high)];
  const across = Array.from({ length: PROFILE_POINTS }, (_, i) => low + ((high - low) * i) / (PROFILE_POINTS - 1));
  return (f.kind === "categorical" ? f.levels : across).map((value) => {
    const moved = blend ? blendMoved(factors, settings, name, value) : { [name]: value };
    const { predicted, confidence, extrapolating } = predictAt(fit, columnsAt(factors, { ...settings, ...moved }));
    return { value, predicted, confidence, extrapolating };
  });
}

/**
 * The lowest and the highest that any of the ``profiles`` reaches, band and all: the one scale a row of profiles is
 * drawn to, so a steeper line is a larger effect. A level response is given room about its value. ``within`` is a
 * range to hold as well, which keeps the scale still while the reader drags.
 */
export function profileRange(profiles, within = null) {
  const reached = profiles.flat().flatMap((point) => [point.predicted, ...(point.confidence ?? [])]);
  const all = [...reached, ...(within ?? [])].filter(Number.isFinite);
  if (!all.length) return null;
  const [low, high] = [Math.min(...all), Math.max(...all)];
  const room = high > low ? 0 : Math.max(Math.abs(low) * 0.05, 0.5);
  return [low - room, high + room];
}

/**
 * A profile's line as the pieces it is drawn in: each a run of neighboring points that are all within the runs, or
 * all beyond them (``beyond``), which the page draws dashed. A piece beyond the runs starts and ends at the points
 * within them that it joins, so the line has no gap.
 */
export function profilePieces(points) {
  const pieces = [];
  points.forEach((point, i) => {
    const last = pieces.at(-1);
    if (last && last.beyond === point.extrapolating) last.points.push(point);
    else pieces.push({ beyond: point.extrapolating, points: last && point.extrapolating ? [points[i - 1], point] : [point] });
    if (last && last.beyond && !point.extrapolating) last.points.push(point);
  });
  return pieces;
}

/**
 * A profile in words, for a reader who does not see it: the response at the factor's two ends (or at each level of
 * a categorical factor), where it is highest when that is inside the range, and whether part of it lies beyond the
 * runs. ``words`` is the response's ``label`` and ``units``; ``units`` the factor's.
 */
export function profileWords(f, points, { label, units }, factorUnits = "") {
  const at = (point) => `${withUnit(point.predicted, units)} at ${f.kind === "categorical" ? point.value : withUnit(point.value, factorUnits)}`;
  const beyond = points.some((point) => point.extrapolating) ? " Part of it lies beyond the runs." : "";
  if (f.kind === "categorical") return `${label} at each level of ${f.name}: ${listed(points.map(at))}.${beyond}`;
  const [first, last] = [points[0], points.at(-1)];
  const top = points.reduce((best, point) => (point.predicted > best.predicted ? point : best));
  const bottom = points.reduce((best, point) => (point.predicted < best.predicted ? point : best));
  const inside = [first, last].includes(top) ? ([first, last].includes(bottom) ? "" : `, lowest at ${at(bottom)}`) : `, highest at ${at(top)}`;
  const others = f.kind === "component" ? "the other components sharing the rest as they do now" : "the other factors where they are set";
  return `${label} against ${f.name}, ${others}: ${at(first)}, ${at(last)}${inside}.${beyond}`;
}

/** How many points along each side a response's map is drawn through, its two ends among them. */
export const MAP_POINTS = 21;

/**
 * The two factors a response's map is drawn over: the two ``chosen`` when both are numeric factors of the study,
 * else its first two numeric factors; null for a study with fewer than two, which has no map.
 */
export function mapPair(factors, chosen = null) {
  const numeric = factors.filter((f) => f.kind === "numeric").map((f) => f.name);
  if (chosen?.length === 2 && chosen[0] !== chosen[1] && chosen.every((name) => numeric.includes(name))) return chosen;
  return numeric.length < 2 ? null : numeric.slice(0, 2);
}

/**
 * A response's map: what its model predicts over two factors (``pair``), the others where ``settings`` has them.
 * ``x`` and ``y`` are MAP_POINTS values of the first and the second factor, from its low end to its high end;
 * ``z[j][i]`` is the prediction at ``x[i]`` and ``y[j]``, and ``beyond[j][i]`` is 1 where those settings lie beyond
 * the runs, as predictAt judges it, and 0 where they do not.
 */
export function surfaceOf(fit, factors, settings, pair) {
  const side = (name) => {
    const f = factors.find((one) => one.name === name);
    const [low, high] = [Math.min(f.low, f.high), Math.max(f.low, f.high)];
    return Array.from({ length: MAP_POINTS }, (_, i) => low + ((high - low) * i) / (MAP_POINTS - 1));
  };
  const [x, y] = pair.map(side);
  const at = y.map((second) => x.map((first) => predictAt(fit, columnsAt(factors, { ...settings, [pair[0]]: first, [pair[1]]: second }))));
  return { x, y, z: at.map((row) => row.map((one) => one.predicted)), beyond: at.map((row) => row.map((one) => Number(one.extrapolating))) };
}

/** The step of a numeric factor's slider: about a hundredth of its range, as 1, 2 or 5 times a power of ten. */
export function sliderStep(f) {
  const raw = Math.abs(f.high - f.low) / 100;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 5].find((m) => m * power >= raw) ?? 10) * power;
  return Number(step.toPrecision(1)); // 0.3, not 0.30000000000000004
}

/**
 * Each response at the what-if settings, a row each for a table: its name, its prediction, its confidence interval
 * for the mean and its prediction interval for one new run, both at the study's level, and its leverage beside the runs' largest. ``responses`` is
 * bootstrap.predictors' list, each with ``at``, what predictAt gave at the settings; one without results, or whose
 * model cannot be fitted, says so in its row.
 */
export function whatIfRows(responses) {
  const range = (pair, units) => (pair ? rangeWords(pair, units) : "none");
  return responses.map((r) => {
    if (r.waiting) return [r.label, "No results yet: enter them in [Run].", "", "", ""];
    if (r.error) return [r.label, r.error, "", "", ""];
    const { at } = r;
    const leverage = `${lev(at.leverage)}, ${at.extrapolating ? "above" : "within"} ${lev(at.max_leverage)}`;
    return [r.label, withUnit(at.predicted, r.units), range(at.confidence, r.units), range(at.prediction, r.units), leverage];
  });
}

/**
 * What the panel says beside the table: the limits the settings break, numbered as the brief lists them; the models
 * the settings lean on beyond their runs; and the models with no runs left to estimate the noise. ``broken`` is what
 * bootstrap.outside_limits answered.
 */
export function whatIfSentences(responses, broken = []) {
  const said = broken.map((limit) => `These settings break your limit ${limit.index + 1}, ${limitWords(limit.expression)}.`);
  const beyond = responses.filter((r) => r.at?.extrapolating).map((r) => r.label);
  if (beyond.length === 1) {
    said.push(`These settings lie beyond the runs for ${beyond[0]}'s model: confirm its prediction with a run.`);
  } else if (beyond.length) {
    said.push(`These settings lie beyond the runs for the models of ${listed(beyond)}: confirm their predictions with a run.`);
  }
  const bare = responses.filter((r) => r.at && !r.at.confidence).map((r) => r.label);
  if (bare.length) {
    const whose = bare.length === 1 ? `${bare[0]}'s model, so it gives` : `the models of ${listed(bare)}, so they give`;
    said.push(`These runs leave no noise to judge by for ${whose} no interval.`);
  }
  return said;
}

// ---------------------------------------------------------------- the trade-offs between the responses
/**
 * How far a response's value falls short of what its goal asks for, to compare two values by: the smaller, the
 * better. To maximize, a larger value is better; to minimize, a smaller one; for a target, one nearer the target.
 */
export const shortfall = (goal, value) =>
  goal.goal === "maximize" ? -value : goal.goal === "minimize" ? value : Math.abs(value - goal.target);

/**
 * Which candidate settings meet every limit the reader typed: ``responses`` holds each response's prediction at
 * every candidate (bootstrap.trade_offs), and ``limits`` a response's two ends, the least and the most it may be,
 * null for an end left open. A candidate with no prediction for a limited response, one past its transform's range,
 * does not meet the limit.
 */
export function meetsLimits(responses, limits) {
  const n = Object.values(responses)[0]?.length ?? 0;
  const ends = Object.entries(limits).filter(([name, [low, high]]) => name in responses && (low !== null || high !== null));
  return Array.from({ length: n }, (_, i) =>
    ends.every(([name, [low, high]]) => {
      const value = responses[name][i];
      return value !== null && (low === null || value >= low) && (high === null || value <= high);
    }),
  );
}

/**
 * The best trade-off between two responses among the candidates kept: those that no other candidate kept beats
 * on both. ``across`` and ``up`` are each candidate's shortfall on the two responses (see ``shortfall``). Returns
 * their places among the candidates, from the best on the first response to the best on the second. It is found
 * among the settings tried, so it is as close to the true trade-off as they are dense.
 */
export function frontier(across, up, kept) {
  const order = across.map((_, i) => i).filter((i) => kept[i] && across[i] !== null && up[i] !== null);
  order.sort((a, b) => across[a] - across[b] || up[a] - up[b]);
  const front = [];
  let best = Infinity;
  for (const i of order) {
    if (up[i] < best) {
      front.push(i);
      best = up[i];
    }
  }
  return front;
}

// ---------------------------------------------------------------- the settings that give a target
/** "the target" for one response with a target, "every target" for more. */
const theTargets = (found) => (found.responses.length === 1 ? "the target" : "every target");

/** Whether the models can give the targets inside the ranges, as the sentence over the settings found says it. */
export function targetLead(found, { limits = false, blend = false } = {}) {
  if (blend) {
    return found.reached
      ? `This blend gives ${theTargets(found)}, by the models.`
      : `No blend ${withinBounds(limits)} gives ${theTargets(found)}, by the models. This one comes closest.`;
  }
  if (found.reached) return `These settings give ${theTargets(found)}, by the models.`;
  const inside = limits ? "inside your ranges and limits" : "inside your ranges";
  return `No settings ${inside} give ${theTargets(found)}, by the models. These come closest.`;
}

/**
 * How many of the settings tried give the targets, and which of them the answer is; nothing when none does.
 * ``found`` is bootstrap.target_settings' reply: the fraction (``fraction``) of the ``tried`` settings, each response within
 * ``near`` of the range of its results from its target.
 */
export function targetFraction(found, { blend = false, limits = false } = {}) {
  if (!found.reached || !found.fraction) return "";
  const percent = Number((100 * found.fraction).toPrecision(2));
  const many = percent < 0.1 ? "Fewer than 1 in 1,000" : percent >= 100 && found.fraction < 1 ? "More than 99%" : `About ${marked(String(percent))}%`;
  const one = found.responses.length === 1;
  const which = blend
    ? `more than one blend does. This is the one nearest the middle of the blends your bounds${limits ? " and limits" : ""} allow.`
    : "more than one setting does. These are the ones nearest the center of your ranges, where your runs are gathered.";
  return (
    `${many} of the ${found.tried.toLocaleString("en")} ${blend ? "blends" : "settings"} tried give ${theTargets(found)} to within ` +
    `${marked(String(Number((100 * found.near).toPrecision(2))))}% of the range of ${one ? "the response's" : "each response's"} results: ${which}`
  );
}

/** The rows of the table of each response at the settings found: its target, its prediction and its interval. */
export function targetRows(found) {
  return found.responses.map((r) => [
    r.label,
    withUnit(r.target, r.units),
    withUnit(r.predicted, r.units),
    r.prediction ? rangeWords(r.prediction, r.units) : "",
  ]);
}

/**
 * What one factor must be for a response to meet its target, the others held: a sentence for each setting that does,
 * or the nearest the response comes. ``solved`` is bootstrap.solve_for's reply; ``held`` says where the other factors
 * are, as settingsWords writes them; ``units`` are the factor's and the response's, and ``label`` the response's.
 */
export function solveSentences(solved, { held = "", units = "", label = solved.response, responseUnits = "" } = {}) {
  const others = held ? `With ${held} held, ` : "";
  const target = `${label} ${withUnit(solved.target, responseUnits)}`;
  if (!solved.solutions.length) {
    const closest = `${withUnit(solved.nearest.predicted, responseUnits)}, at ${solved.factor} = ${withUnit(solved.nearest.value, units)}`;
    return [`${others}no setting of ${solved.factor} in its range gives ${target}, by the model. The prediction comes closest at ${closest}.`];
  }
  return solved.solutions.map((s) => {
    const said = `${others}${solved.factor} = ${withUnit(s.value, units)} gives ${target}, by the model.`;
    if (!s.interval) return `${said} These runs leave no noise to judge by, so it has no interval.`;
    const [low, high] = s.interval;
    const from = low === null ? "the low end of its range" : withUnit(low, units);
    const to = high === null ? "the high end of its range" : withUnit(high, units);
    return `${said} From ${from} to ${to}, the ${confidencePercent()} confidence interval of the prediction still holds the target.`;
  });
}

/**
 * The caption of the chart of the settings that give the targets: the two factors drawn and where the others are held,
 * what a line, the star, the dots and the gray mean, and the responses with no line, which no setting drawn brings to
 * its target. ``overlay`` and ``responses`` are bootstrap.target_settings'; ``factors`` the spec's, for their units.
 */
export function targetCaption(overlay, factors = [], responses = []) {
  const blend = overlay.kind === "ternary"; // a mixture's chart is over the triangle of its three components
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const at = (h) => (typeof h.value === "string" ? `${h.name} at ${h.value}` : `${h.name} at ${withUnit(h.value, units[h.name])}`);
  const held = blend ? [] : (overlay.held ?? []); // a triangle's held components are in its own words
  const others = held.length ? `, with ${listed(held.map(at))}, as at the settings found` : "";
  const where = blend ? triangleWords(overlay) : `Drawn over ${overlay.x} and ${overlay.y}${others}.`;
  const one = blend ? "blend" : "setting";
  const lines =
    overlay.responses.length === 1
      ? `The line is where the response is predicted at its target: every ${one} on it gives the target.`
      : `Each line is where a response is predicted at its target: every ${one} on it gives that target, and where the lines cross, the ${blend ? "blend gives" : "settings give"} every target.`;
  const label = Object.fromEntries(responses.map((r) => [r.name, r.label]));
  const undrawn = overlay.responses
    .filter(({ z, levels }) => !(levels[0] > Math.min(...z.flat()) && levels[0] < Math.max(...z.flat())))
    .map((surface) => label[surface.name] ?? surface.name);
  const missed = undrawn.length ? ` No line for ${listed(undrawn)}: no ${one} drawn brings ${undrawn.length === 1 ? "it to its target" : "them to their targets"}.` : "";
  const grey = overlay.runnable ? " Gray: settings outside your limits." : "";
  return `${where} ${lines} The star marks the ${blend ? "blend" : "settings"} found, and the dots your runs.${grey}${missed}`;
}

// ---------------------------------------------------------------- the settings that meet a specification
/** A fraction as the page writes it: "17%", "3.4%", "less than 0.1%", and "more than 99%" for one that is not all of it. */
export function fractionWords(fraction) {
  const percent = 100 * fraction;
  if (percent > 0 && percent < 0.1) return `less than ${marked("0.1")}%`;
  return percent >= 10 ? percentWords(fraction) : `${marked(String(Number(percent.toFixed(1))))}%`;
}

/** "the window" for one response with a window, "every window" for more. */
const theWindows = (found) => (found.responses.length === 1 ? "its window" : "every window");

/** The categorical factors a specification is judged with, each at its level, as a clause; nothing without any. */
const heldClause = (found) => (found.held.length ? `, with ${listed(found.held.map((h) => `${h.name} at ${h.value}`))}` : "");

/**
 * Over what fraction of the settings the models predict every response inside its window, as the sentence that leads the
 * section. ``found`` is bootstrap.specification's reply; ``limits`` says the study has limits on its settings.
 */
export function windowLead(found, { limits = false, blend = false } = {}) {
  const inside = blend ? withinBounds(limits) : limits ? "inside your ranges and limits" : "inside your ranges";
  const each = found.responses.length === 1 ? "the response" : "every response";
  const [one, many] = blend ? ["blend", "blends"] : ["setting", "settings"];
  if (found.fraction === 0) return `By the models, no ${one} ${inside} gives ${each} inside ${theWindows(found)}${heldClause(found)}.`;
  return `By the models, ${fractionWords(found.fraction)} of the ${many} ${inside} give ${each} inside ${theWindows(found)}${heldClause(found)}.`;
}

/**
 * What the windows give at each combination of the categorical factors' levels, as a table's columns and rows: the
 * fraction of the settings predicted inside every window there, the highest chance that one new run meets them ("none
 * given" without runs to estimate the noise), and which combination What if has, since the sentences and the chart
 * are of that one. ``found`` is bootstrap.specification's reply. Null for a study with no categorical factor.
 */
export function windowLevels(found) {
  const levels = found.levels ?? [];
  if (!levels.length) return null;
  const rows = levels.map((row) => [
    ...row.levels.map((level) => String(level.value)),
    fractionWords(row.fraction),
    row.surest === null ? "none given" : fractionWords(row.surest),
    row.here ? "yes" : "",
  ]);
  // Each combination costs a judging of every setting tried, so a study with very many has its first ones judged.
  const inAll = found.levels_in_all ?? levels.length;
  const note = inAll > levels.length ? `The first ${levels.length} of the ${inAll} combinations of levels are judged here. Set What if to another to judge it.` : null;
  return { columns: [...levels[0].levels.map((level) => level.name), "Settings that meet it", "Highest chance", "Under What if"], rows, note };
}

/**
 * How surely one new run meets the windows: the fraction of the settings at which it does with each chance drawn, and
 * that the responses' errors were taken as correlated when they were (``found.search.correlation``), or why
 * no chance can be given. Nothing when no setting is predicted inside the windows.
 */
export function windowChance(found, { blend = false } = {}) {
  if (found.fraction === 0) return "";
  const all = found.responses.length === 1 ? "its window" : "every window";
  const [one, many] = blend ? ["blend", "blends"] : ["setting", "settings"];
  // Said when it is so: with too few runs to estimate it, the responses' errors are taken as independent.
  const together = found.search?.correlation ? " The responses' errors are taken as correlated as the residuals of their fits are, and the doubt in that correlation is counted." : "";
  if (!found.likely) return `These runs leave no noise to judge by, so the chance that a new run meets ${all} cannot be given.`;
  const [low, high] = Object.keys(found.likely).map(Number).sort((a, b) => a - b);
  const at = (chance) => found.likely[String(chance)];
  const words = (chance) => `${Math.round(100 * chance)}%`;
  if (at(high) === 0) {
    const half = at(low) === 0 ? `, nor of ${words(low)}` : `; it does with ${words(low)} or more at ${fractionWords(at(low))} of them`;
    return `At no ${one} does one new run meet ${all} with a chance of ${words(high)} or more${half}. The noise is wide beside the window, or the runs are few.${together}`;
  }
  return (
    `One new run meets ${all} with a chance of ${words(high)} or more at ${fractionWords(at(high))} of the ${many}, and of ` +
    `${words(low)} or more at ${fractionWords(at(low))}. A prediction inside a window is not a run inside it: the noise and the fit's own doubt count too.${together}`
  );
}

/**
 * Where one new run is surest to meet the windows, and how sure. ``factors`` are the study's with their kinds, and
 * ``units`` each one's units, as settingsWords takes them. Nothing when no chance can be given.
 */
export function surestSentence(found, factors, units = {}, { blend = false } = {}) {
  if (!found.surest) return "";
  const all = found.responses.length === 1 ? "its window" : "every window";
  const chance = found.surest.probability;
  const at = `${blend ? "the blend " : ""}${settingsWords(factors, found.surest.settings, units)}`;
  return `A new run is surest to meet ${all} at ${at}: a chance of ${fractionWords(chance)}.`;
}

/**
 * The caption of the chart of a specification: the two factors drawn and where the others are held, and what the
 * shading, the lines, the lines of equal chance, the star, the dots and the gray mean.
 */
export function windowCaption(overlay, factors = []) {
  const blend = overlay.kind === "ternary"; // a mixture's chart is over the triangle of its three components
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const at = (h) => (typeof h.value === "string" ? `${h.name} at ${h.value}` : `${h.name} at ${withUnit(h.value, units[h.name])}`);
  const held = blend ? [] : (overlay.held ?? []); // a triangle's held components are in its own words
  const others = held.length ? `, with ${listed(held.map(at))}, as What if has ${held.length === 1 ? "it" : "them"}` : "";
  // The triangle has each chance as a line of its own; the chart over two factors, the chances and their surface.
  const drawn = (line) => line.a.some((v) => v !== null); // a chance no blend reaches has no line
  const chances = blend ? (overlay.chances ?? []).filter(drawn).map((line) => line.chance) : overlay.probability ? overlay.chances : [];
  const chance = chances.length
    ? ` Inside the line of ${Math.round(100 * Math.max(...chances))}%, a new run meets every window at least that often: the fit's doubt and the noise are counted.`
    : "";
  const grey = overlay.runnable ? " Gray: settings outside your limits." : "";
  // A triangle of three of four components or more draws no runs: one is on it only if it holds the others alike.
  const dots = overlay.runs?.length ? ", and the dots your runs" : "";
  const surest = overlay.at ? ` The star marks the blend at which a new run is surest to meet them${dots}.` : dots ? " The dots are your runs." : "";
  const star = blend ? surest : " The star marks the settings What if holds, and the dots your runs.";
  return (
    `${blend ? triangleWords(overlay) : `Drawn over ${overlay.x} and ${overlay.y}${others}.`} Shaded where every response is predicted inside its window; each ` +
    `colored line is the end of a response's window.${chance}${star}${grey}`
  );
}
