// The page's own logic, apart from the page: what it counts, decides, formats and sorts.
// Nothing here touches the document, so tests/web/js runs it under Node (node --test), and
// tests/web/page/test_parity.py holds the rules that mirror web/bootstrap.py to it.

/** Spare runs an optimal design gets beyond its model's coefficients; mirrors bootstrap.SPARE_RUNS. */
import { VERDICT_WORDS, confidencePercent, decimalMark, heldWords, hundredths, levelPercent, marked, percentWords, pointed, pval, significance, termSpan, withUnits } from "./numbers.js";

export const SPARE_RUNS = 4;

/** Count the coefficients, intercept included, of each named model in k numeric factors. */
export function nTerms(k, model) {
  const pairs = (k * (k - 1)) / 2;
  return 1 + k + (model === "main_effects" ? 0 : pairs) + (model === "quadratic" ? k : 0);
}

/**
 * Count the coefficients, intercept included, of a named model over these factors; mirrors
 * bootstrap._n_coefficients. A categorical factor has no square, and one of three levels or more is a column per
 * level but one, in its main effect and in each interaction.
 */
export function nCoefficients(factors, model) {
  const columns = factors.map((f) => (isCategorical(f) ? levelsOf(f).length - 1 : 1));
  const mains = columns.reduce((sum, c) => sum + c, 0);
  const pairs = (mains * mains - columns.reduce((sum, c) => sum + c * c, 0)) / 2; // each pair of factors' products
  const squares = factors.filter((f) => !isCategorical(f)).length;
  return 1 + mains + (model === "main_effects" ? 0 : pairs) + (model === "quadratic" ? squares : 0);
}

/** The space-filling designs, made for no model; mirrors bootstrap.SPACE_FILLING. */
export const SPACE_FILLING = ["maximin_lhs", "sobol"];

/** Runs a factor in a space-filling design, unless the reader gives a number; mirrors bootstrap.SPACE_FILLING_RUNS. */
export const SPACE_FILLING_RUNS = 10;

/**
 * The runs a design that takes a number of runs opens with, as bootstrap.py gives them: SPACE_FILLING_RUNS a factor
 * for a space-filling design, else the coefficients of the model it is made for and SPARE_RUNS more.
 */
export const defaultBudget = (designType, factors, model) => {
  const k = factors.length;
  if (SPACE_FILLING.includes(designType)) return SPACE_FILLING_RUNS * k;
  return designType === "omars" ? screeningRuns(k) + OMARS_EXTRA_RUNS : nCoefficients(factors, model) + SPARE_RUNS;
};

/** The runs of the smallest definitive screening design in k factors: a conference matrix's foldover and a center run. */
export const screeningRuns = (k) => (k % 2 === 0 ? 2 * k + 1 : 2 * k + 3);

/** The runs an OMARS design opens with above a definitive screening design's; mirrors bootstrap.OMARS_EXTRA_RUNS. */
export const OMARS_EXTRA_RUNS = 4;

/** What the Runs box says of an OMARS design: it has an odd number of runs, and the fewest it takes. */
export const omarsHint = (k) =>
  `The smallest definitive screening design has ${screeningRuns(k)} runs here. An OMARS design has an odd number: ` +
  `the largest within the number you give is made, from ${screeningRuns(k) + 2}.`;

/** The resolution a fraction in k factors opens on: IV, or III when three factors allow no more. */
export const defaultResolution = (k) => Math.max(3, Math.min(4, k));

/** The resolutions the page offers a fraction, lowest first; mirrors bootstrap.RESOLUTIONS. */
export const RESOLUTIONS = [3, 4, 5];

/**
 * The highest resolution of a fraction in k factors the page makes, as bootstrap._resolution reads it: k, up to V,
 * and IV past MAX_INTERACTION_FACTORS factors, since V is made to estimate the interactions the page does not model.
 */
export const highestResolution = (k) => Math.min(k, screensOnly(k) ? 4 : Math.max(...RESOLUTIONS));

/** A resolution in roman numerals, as a fraction's is written. */
export const ROMAN = { 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII" };

/** A cell of the trade-off grid whose runs are the full factorial's 2^k. */
export const FULL = "full";

/**
 * The trade-off grid's rows, run counts, and its columns, numbers of factors: 3 to 11, the fractions the library
 * holds a table of. The page makes fractions in up to 24 factors, and the grid says so past its last column.
 */
export const TRADE_OFF_RUNS = [4, 8, 16, 32, 64, 128];
export const TRADE_OFF_FACTORS = [3, 4, 5, 6, 7, 8, 9, 10, 11];

/** What the grid says to a brief of more factors than its last column: "" for one it has a column for. */
export const tradeOffBeyond = (k) =>
  k > TRADE_OFF_FACTORS.at(-1)
    ? `The grid shows fractions in ${TRADE_OFF_FACTORS[0]} to ${TRADE_OFF_FACTORS.at(-1)} factors; the page finds the fraction in your ${k} when it makes the design.`
    : "";

const F = FULL;
const _ = null;

/**
 * The trade-off of a two-level fraction, a row per run count and a column per number of factors, as
 * process_improve.experiments.trade_off.trade_off_table finds it: each cell is the resolution of the
 * minimum-aberration fraction, FULL where the runs are the full factorial's, and null where the factors
 * do not fit in the runs. Below the full factorial the runs would only repeat it, which Replicates does,
 * so those cells are null too. tests/web/page/test_parity.py compares every cell with the library's.
 */
export const TRADE_OFF = [
  // 3  4  5  6  7  8  9 10 11 factors
  [3, _, _, _, _, _, _, _, _], // 4 runs
  [F, 4, 3, 3, 3, _, _, _, _], // 8 runs
  [_, F, 5, 4, 4, 4, 3, 3, 3], // 16 runs
  [_, _, F, 6, 4, 4, 4, 4, 4], // 32 runs
  [_, _, _, F, 7, 5, 4, 4, 4], // 64 runs
  [_, _, _, _, F, 8, 6, 5, 5], // 128 runs
];

/** The grid's cell at a run count and a number of factors: a resolution, FULL, or null. */
export function tradeOffCell(runs, k) {
  const row = TRADE_OFF_RUNS.indexOf(runs);
  const column = TRADE_OFF_FACTORS.indexOf(k);
  return row < 0 || column < 0 ? null : TRADE_OFF[row][column];
}

/** What a cell shows: Full, its resolution in roman numerals, or nothing. */
export const cellText = (cell) => (cell === FULL ? "Full" : cell === null ? "" : ROMAN[cell]);

/** The band a cell is colored by: the full factorial or resolution V and above, IV, III; null for no design. */
export const cellBand = (cell) => (cell === null ? null : cell === FULL || cell >= 5 ? "high" : cell === 4 ? "iv" : "iii");

/**
 * The runs of the fraction the page makes in k factors at a resolution: the fewest of the grid's whose
 * fraction reaches it, as the library takes the minimum-aberration fraction with the fewest runs that does.
 * Null when the grid has no column for k.
 */
export function fractionRuns(k, resolution) {
  const reaches = (runs) => typeof tradeOffCell(runs, k) === "number" && tradeOffCell(runs, k) >= resolution;
  return TRADE_OFF_RUNS.find(reaches) ?? null;
}

/** The resolution the form asks for to make a fraction cell: the cell's own, or the highest the page offers (V). */
export const cellResolution = (cell) => Math.min(cell, Math.max(...RESOLUTIONS));

/**
 * The design a pick of a cell sets, or null for a cell the page cannot make: the full factorial for a FULL
 * cell; else a fraction at the cell's resolution, or at V for a higher one, when the page makes that
 * resolution in exactly the cell's runs. In seven factors resolution IV takes 16 runs, so the 32-run cell
 * of resolution IV is not offered.
 */
export function cellDesign(runs, k) {
  const cell = tradeOffCell(runs, k);
  if (cell === null) return null;
  if (cell === FULL) return { design_type: "full_factorial" };
  const resolution = cellResolution(cell);
  return fractionRuns(k, resolution) === runs ? { design_type: "fractional_factorial", resolution } : null;
}

/** The select value that asks for an axial distance typed as a number. */
export const AXIAL_DISTANCE = "distance";

/** The axial distance the form asks for: a named choice, or the number typed beside it (null while blank). */
export const axialDistance = (choice, typed) => (choice === AXIAL_DISTANCE ? numberOrNull(typed) : choice);

/** Whether two numbers agree as Python's math.isclose finds them, to a relative 1e-9. */
const isClose = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));

/**
 * Whether a design needs a center run to fit the squares, because its other runs all lie on one
 * sphere: a Box-Behnken design's do, and a CCD's whose axial distance is the corners' own, the
 * square root of the k factors. The page asks for one at any rotatable CCD, as bootstrap.py
 * does, and a DSD counts its own built-in center run among them.
 */
export const needsCentre = (designType, alpha, k) =>
  ["box_behnken", "dsd"].includes(designType) ||
  (designType === "ccd" && (alpha === "rotatable" || (typeof alpha === "number" && isClose(alpha * alpha, k))));

/** The analysis model's select value for a model of the terms the reader ticks. */
export const CHOSEN_TERMS = "terms";

/** The most factors a study has; mirrors bootstrap.MAX_FACTORS. */
export const MAX_FACTORS = 40;

/** The repository the app is built from, where a version's commit can be read. */
export const REPOSITORY = "https://github.com/kgdunn/process-improve";

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/** A day in words, as a version is dated: "13 November 2026" for "2026-11-13", and null for what is not a day. */
export function dayWords(day) {
  const [, year, month, date] = /^(\d{4})-(\d{2})-(\d{2})$/.exec(day ?? "") ?? [];
  const named = MONTHS[Number(month) - 1];
  return named && Number(date) >= 1 && Number(date) <= 31 ? `${Number(date)} ${named} ${year}` : null;
}

/** The day of a Date in words, day first whatever the browser's language: "13 November 2026", in ``timeZone`` or the reader's own. */
export const dayOn = (date, timeZone = undefined) =>
  date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone });

/**
 * A moment in words, in the reader's own time zone and on a 24-hour clock, as the footer dates a version:
 * "13 November 2026, 16:42" for "2026-11-13T16:42:07+01:00" read in that zone; null for what is no moment.
 */
export function momentWords(moment) {
  const at = new Date(typeof moment === "string" ? moment : Number.NaN);
  if (Number.isNaN(at.getTime())) return null;
  const two = (n) => String(n).padStart(2, "0");
  return `${dayOn(at)}, ${two(at.getHours())}:${two(at.getMinutes())}`;
}

/**
 * The version of the app a build names, as a report of a problem carries it: the whole commit, then the day it was
 * made when the build knows it; null with no commit, as in a preview that was not built.
 */
export const versionText = (commit, day) => (commit ? [commit, dayWords(day)].filter(Boolean).join(", ") : null);

/** The commit as the footer shows it: its first seven characters, which name it as GitHub does. */
export const shortCommit = (commit) => commit.slice(0, 7);

/** What the page calls the blocks, where a term of the model moves with them. */
export const THE_BLOCKS = "the blocks";

/** Past this correlation two terms are one column to the runs: no fit tells them apart at all. */
const ONE_COLUMN = 0.999;

/**
 * What the correlation map of a study's runs says, in sentences: the reply of api_correlations (``found``), whose
 * pairs are those that matter to the model the design estimates. Two of the model's terms that move together are
 * each known less precisely, and the blocks of a blocked design count as one; a term that moves with one the model
 * leaves out is aliased with it, and takes its effect. Only terms that are one column to the runs "cannot" be told
 * apart: short of that the words say how nearly. The three largest pairs are said, and how many more the table
 * lists. A term of the model that is at one value in every run (``constant``) is said first. ``shown`` writes a term as the page shows it.
 */
export function correlationWords(found, shown = (term) => term) {
  const { pairs, n_pairs: count, listed_from: listed, together_from: together, inseparable_from: inseparable, constant = [] } = found;
  const still = constant.length
    ? [`${listNames(constant.map(shown))} ${constant.length === 1 ? "does" : "do"} not change over these runs, so they say nothing of ${constant.length === 1 ? "its effect" : "their effects"}.`]
    : [];
  if (!count) {
    return [...still, `Over these runs no term of the model moves with another, or with a term the model leaves out, as far as |r| = ${marked(String(listed))}.`];
  }
  const said = pairs.slice(0, 3).map(({ a, b, r, both, blocks }) => {
    const [first, second] = [shown(a), blocks ? THE_BLOCKS : shown(b)];
    const written = r > 1 - 1e-9 ? "1" : hundredths(r);
    const size = `(|r| ${/^\d/.test(written) ? "= " : ""}${written})`; // "|r| = 0.996", and "|r| more than 0.9999"
    if (both) {
      if (r > ONE_COLUMN) return `${first} and ${second} cannot be told apart over these runs ${size}: the model can hold one of them, not both.`;
      if (r >= inseparable) return `${first} and ${second} can hardly be told apart over these runs ${size}: with both in the model, neither is known precisely.`;
      const little = r < together ? "a little " : "";
      return `${first} and ${second} move together ${little}over these runs ${size}, so each is known ${little}less precisely than it would be alone.`;
    }
    if (r > ONE_COLUMN) return `${first} is aliased with ${second}, which the model leaves out ${size}: an effect of ${second} shows as ${first}'s.`;
    if (r >= inseparable) return `${first} is nearly aliased with ${second}, which the model leaves out ${size}: almost all of an effect of ${second} shows as ${first}'s.`;
    return `${first} is partly aliased with ${second}, which the model leaves out ${size}: an effect of ${second} shifts the estimate of ${first}.`;
  });
  const more = count - said.length;
  if (more > 0) said.push(`${more} more ${more === 1 ? "pair moves" : "pairs move"} together as far; the table lists the largest.`);
  return [...still, ...said];
}

/** The most factors the page models the interactions of; mirrors bootstrap.MAX_INTERACTION_FACTORS. */
export const MAX_INTERACTION_FACTORS = 12;

/** The named models with every two-factor interaction, which a study of more factors than that is not fitted with. */
export const INTERACTION_MODELS = ["interactions", "quadratic"];

/** Whether a study of k factors is fitted for its main effects, or the terms the reader names, and nothing more. */
export const screensOnly = (k) => k > MAX_INTERACTION_FACTORS;

/** The four stages of a study as a sentence names them, each with the key the page shows it by (app.js showPhase). */
export const STAGE_KEYS = { Design: "plan", Run: "run", Learn: "learn", Next: "next" };

/**
 * A sentence cut at the stages it names, for the page to make each a link with the stage's dot (app.js staged).
 * A sentence names a stage in square brackets, "enter them in [Run]": the Run of "Run 3" and of "Run order" is
 * then never taken for one. A part is a string, or ``{ stage, name }`` for a stage.
 */
export function stageParts(text) {
  const parts = String(text ?? "").split(/\[(Design|Run|Learn|Next)\]/); // no text is no part, as textContent has it
  return parts.map((part, i) => (i % 2 ? { stage: STAGE_KEYS[part], name: part } : part)).filter((part) => part !== "");
}

/**
 * What the page says of a study of k factors, more than it models the interactions of: the aims and the models
 * it keeps to, and why. "" for fewer factors. ``where`` is "brief" for the aim, or "learn" for the model.
 */
export function screeningSentence(k, where) {
  if (!screensOnly(k)) return "";
  const why = `${k} factors have ${(k * (k - 1)) / 2} two-factor interactions, more than a screening design has runs.`;
  if (where === "learn") return `Past ${MAX_INTERACTION_FACTORS} factors, [Learn] fits the main effects, or the terms you choose: ${why}`;
  return `Past ${MAX_INTERACTION_FACTORS} factors, a study finds which factors matter, and a fraction is made at resolution III or IV: ${why}`;
}

/** Every way of picking `size` of the items, in order: the pairs or triples of factors for interactions. */
export function combinations(items, size) {
  if (size === 0) return [[]];
  return items.flatMap((item, i) => combinations(items.slice(i + 1), size - 1).map((rest) => [item, ...rest]));
}

/**
 * Every term a model of these factors may hold, as the page lists them to press: {term, label, group},
 * where a term is a list of factor names: one for a main effect, two or three for an interaction,
 * and one name twice for a square, as bootstrap.py reads them. Past MAX_INTERACTION_FACTORS factors,
 * whose interactions are too many to list (40 factors have 9880 of three), the interactions listed are
 * those the reader named: the ones in ``named``, the terms now in the model.
 *
 * Terms the design cannot tell apart are one term. ``aliases`` is the design's groups of them, each a list of
 * labels with the one to keep first (bootstrap._aliased_groups): the first is written with the others,
 * "A·B = C·D", and the others are not listed, unless the model holds one of them, which must stay in reach.
 */
export function candidateTerms(factors, named = [], aliases = []) {
  const names = factors.map((f) => f.name);
  const group = (label, terms) => terms.map((term) => ({ term, label: termLabel(term), group: label }));
  const interactions = screensOnly(names.length)
    ? group("Interactions you name", named.filter((term) => term.length > 1 && term[0] !== term[1] && term.every((n) => names.includes(n))))
    : [...group("Two-factor interactions", combinations(names, 2)), ...group("Three-factor interactions", combinations(names, 3))];
  const every = [...group("Main effects", names.map((n) => [n])), ...interactions, ...group("Squares", squared(factors))];
  const inModel = new Set(named.map(termLabel));
  const others = new Set(aliases.flatMap((same) => same.slice(1)).filter((label) => !inModel.has(label)));
  const sameAs = new Map(aliases.map((same) => [same[0], same.slice(1).filter((label) => others.has(label))]));
  return every
    .filter(({ label }) => !others.has(label))
    .map((one) => (sameAs.get(one.label)?.length ? { ...one, label: [one.label, ...sameAs.get(one.label)].join(" = ") } : one));
}

/**
 * The main effects a term put into a model brings with it: those of its factors the model lacks. A main effect
 * brings none. ``terms`` is the model with the term in it or not.
 */
export function mainEffectsBrought(terms, term) {
  if (term.length < 2) return [];
  const held = new Set(terms.filter((one) => one.length === 1).map((one) => one[0]));
  return [...new Set(term)].filter((name) => !held.has(name)).map((name) => [name]);
}

/** What the page says when a term put in brought main effects with it: "T·P brought T and P with it." */
export const broughtWords = (term, brought) => `${termLabel(term)} brought ${listNames(brought.map(termLabel))} with it.`;

/** The interaction of two factors as a term, its factors in the design's order; null for a factor and itself. */
export const interactionOf = (a, b, names) => (a === b ? null : [a, b].sort((x, y) => names.indexOf(x) - names.indexOf(y)));

/** The squares a model may hold: one per numeric factor, since a categorical one is +1 at both its levels. */
const squared = (factors) => factors.filter((f) => !isCategorical(f)).map((f) => [f.name, f.name]);

/** A term as the page writes it: T, T·P, T·P·F, or T² for a square. */
export const termLabel = (term) => (term.length === 2 && term[0] === term[1] ? `${term[0]}²` : term.join("·"));

/** The terms of a named model, as lists of factor names: where a list of terms to tick starts. */
export function namedModelTerms(model, factors) {
  const names = factors.map((f) => f.name);
  const terms = names.map((n) => [n]);
  if (model === "interactions" || model === "quadratic") terms.push(...combinations(names, 2));
  if (model === "quadratic" || model === "main_quadratic") terms.push(...squared(factors));
  return terms;
}

/** The kinds of term each model holds: main effects, two-factor interactions, squares. */
const KINDS = {
  main_effects: ["main"],
  interactions: ["main", "interaction"],
  main_quadratic: ["main", "square"],
  quadratic: ["main", "interaction", "square"],
};

/** Whether a model holds every kind of term another does: the full quadratic holds them all. */
export const holds = (model, aim) => (KINDS[aim] ?? []).every((kind) => (KINDS[model] ?? []).includes(kind));

/**
 * The model a new run sheet's results are analyzed with: "" for the design's own when it holds what
 * the study aims to learn; else the aim's, when the design can fit it (``fits``, as the comparison
 * found), as a named model or, for main effects and squares, as their terms; else the design's own.
 */
export function analysisModel(designModel, aim, fits, factors) {
  if (!aim || !fits || holds(designModel, aim)) return "";
  return aim === "main_quadratic" ? { terms: namedModelTerms(aim, factors) } : aim;
}

/** The designs that take a categorical factor; mirrors bootstrap.CATEGORICAL_DESIGNS. */
export const CATEGORICAL_DESIGNS = ["full_factorial", "fractional_factorial", "plackett_burman", "taguchi", "d_optimal", "i_optimal", "a_optimal"];

/** Of those, the designs that take a categorical factor of three levels or more; mirrors bootstrap.SEVERAL_LEVEL_DESIGNS. */
export const SEVERAL_LEVEL_DESIGNS = ["full_factorial", "taguchi", "d_optimal", "i_optimal", "a_optimal"];

/** The most levels a categorical factor takes; mirrors bootstrap.MAX_LEVELS. */
export const MAX_LEVELS = 8;

/** The longest label a level may have; mirrors bootstrap.LABEL_MOST. */
export const LABEL_MOST = 64;

/**
 * The design the page holds but does not make, as bootstrap.GIVEN names it: runs taken as they are
 * given, such as a design a book prints, opened from the design catalog. It takes categorical factors
 * and limits on the settings, and keeps its runs as they are.
 */
export const GIVEN = "given";

// ---------------------------------------------------------------- mixtures
/**
 * The mixture designs, as bootstrap.MIXTURES names them: the factors are the components of a blend, each a
 * proportion between its lower and upper bounds, and every run's proportions sum to 1.
 */
export const MIXTURES = ["simplex_lattice", "simplex_centroid", "extreme_vertices", "mixture_process"];

/** Whether a design type is a mixture's. */
export const isMixture = (designType) => MIXTURES.includes(designType);

/**
 * The mixture design a recipe starts with, from each factor's range as typed, [low, high] with null for a blank
 * box: with a range that is no proportion (a temperature), the design that takes process variables; with a bound on
 * a part, or limits on the blends (``limited``), the one that keeps to them; else the simplex lattice. The reader may
 * choose another from the list.
 */
export function recipeDesign(ranges, limited = false) {
  const beyond = (end) => end !== null && (end < 0 || end > 1);
  if (ranges.some((range) => range.some(beyond))) return "mixture_process";
  const bounded = ranges.some(([low, high]) => (low ?? 0) > 0 || (high ?? 1) < 1);
  return bounded || limited ? "extreme_vertices" : "simplex_lattice";
}

/**
 * The mixture design whose factors are components and process variables, such as a temperature: a factor is a
 * process variable when its ``process`` is true. Mirrors bootstrap.BLEND_PROCESS, MIN_COMPONENTS and PROCESS_MODELS.
 */
export const BLEND_PROCESS = "mixture_process";
export const withProcess = (designType) => designType === BLEND_PROCESS;
export const MIN_COMPONENTS = 2;

/**
 * The coefficients of a mixture's model with its process variables: the blending model's terms in ``q`` components,
 * each changed by each of ``m`` process variables (``enters`` "crossed") or with one term more for each ("added").
 */
export function blendProcessTerms(q, m, blending, enters) {
  const terms = q + (blending === "scheffe_linear" ? 0 : (q * (q - 1)) / 2);
  return enters === "added" ? terms + m : terms * (1 + m);
}

/** The models a mixture is analyzed with; mirrors bootstrap.MIXTURE_MODELS. */
export const MIXTURE_MODELS = ["scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic"];

/** A component's bound as the form sends it: a blank box is the bound's default, 0 for the lower and 1 for the upper. */
export const proportionValue = (text, blank) => (String(text ?? "").trim() === "" ? blank : levelValue(text));

/**
 * What a component's bounds need, in a sentence the page shows under the table; "" when they are ready. A
 * blank box is 0 or 1. The rules are those bootstrap.py applies to a mixture's components.
 */
export function componentProblem({ name, low, high }, { process = false, design = "" } = {}) {
  const who = String(name ?? "").trim() || "A component without a name";
  const [lower, upper] = [proportionValue(low, 0), proportionValue(high, 1)];
  if (typeof lower !== "number" || typeof upper !== "number" || !Number.isFinite(lower) || !Number.isFinite(upper)) {
    return `${who}: enter its lower and upper proportions as numbers, or leave them blank for 0 and 1.`;
  }
  if (lower < 0 || upper > 1) {
    // In the design that takes process variables (``process``) the row's own switch says so; any other mixture
    // names that design (``design``, its name in the list).
    const way = process
      ? `If ${who} is no part of the blend, mark it as a process variable.`
      : `For a process variable, such as a temperature, choose the design '${design}' and mark ${who} as one.`;
    return `${who} runs from ${lower} to ${upper}, which is no proportion: each component of a mixture lies between 0 and 1, so 20% is entered as 0.2. ${way}`;
  }
  if (!(lower < upper)) return `${who}: its lower proportion must be below its upper proportion.`;
  return "";
}

/** The components whose bounds cut the simplex: a lower proportion above 0, or an upper one below 1. */
export const boundedComponents = (factors) => factors.filter((f) => f.low > 0 || f.high < 1).map((f) => f.name);

/**
 * What a mixture's components, each ready on its own, still need together for the design type, in a sentence;
 * "" when nothing. The lower proportions must sum to less than 1 and the upper ones to more than 1; extreme
 * vertices need a bound, and the simplex designs none. ``factors`` are as the form sends them for a mixture. A
 * mixture with process variables needs two components or more and a process variable or more, ``most`` factors
 * at most, and takes its components with bounds or without.
 */
export function mixtureProblem(every, designType, label, most = 8, limited = false) {
  const process = withProcess(designType);
  const factors = process ? every.filter((f) => !f.process) : every;
  const [q, m] = [factors.length, every.length - factors.length];
  if (process && (q < MIN_COMPONENTS || !m || q + m > most)) {
    return (
      `The ${label} design takes ${MIN_COMPONENTS} components or more and 1 process variable or more, ${most} factors ` +
      `at most; you have ${q} component${q === 1 ? "" : "s"} and ${m} process variable${m === 1 ? "" : "s"}.`
    );
  }
  const sum = (key) => factors.reduce((total, f) => total + f[key], 0);
  const figures = (x) => marked(String(Number(x.toPrecision(4))));
  if (sum("low") > 1 - 1e-9) {
    return (
      `The lower proportions sum to ${figures(sum("low"))}, and must sum to less than 1: above 1 no blend gives every ` +
      "component its lower proportion, and at 1 only one blend does. Lower some of them."
    );
  }
  if (sum("high") < 1 + 1e-9) {
    return (
      `The upper proportions sum to ${figures(sum("high"))}, and must sum to more than 1: below 1 no blend of the ` +
      "components reaches 1, and at 1 only one does. Raise some of them."
    );
  }
  if (process) return ""; // an optimal design: its components have bounds or none
  const bounded = boundedComponents(factors);
  if (designType === "extreme_vertices" && !bounded.length && !limited) {
    return (
      "Extreme vertices are for a mixture with bounds: give a component a lower or upper proportion, or a limit, or " +
      "choose the simplex lattice or simplex centroid."
    );
  }
  if (designType !== "extreme_vertices" && bounded.length) {
    return (
      `The ${label} design covers every blend, each component from 0 to 1, and ${listNames(bounded)} ` +
      `${bounded.length === 1 ? "has" : "have"} bounds: choose extreme vertices for a mixture with bounds.`
    );
  }
  return "";
}

/** Whether text typed as a level is a label, such as old: neither blank nor a number (nor inf or nan). */
export function isLabel(text) {
  const t = String(text ?? "").trim();
  return t !== "" && Number.isNaN(Number(t)) && !/^[+-]?(inf(inity)?|nan)$/i.test(t);
}

/** A level as the form sends it: a label as its text, a blank box as null, and anything else as a number. */
export const levelValue = (text) => (isLabel(pointed(text)) ? String(text).trim() : numberOrNull(String(pointed(text) ?? "")));

/**
 * Whether a factor is categorical: its type says so, as the brief and a study of several levels send it, or both its
 * levels are labels, as every study before them kept a factor of two.
 */
export const isCategorical = (f) => f?.type === "categorical" || (isLabel(f?.low) && isLabel(f?.high));

/** A categorical factor's levels, in their order: its list of levels, or its two labels. */
export const levelsOf = (f) => (Array.isArray(f.levels) ? [...f.levels] : [f.low, f.high]);

/** Whether a factor is categorical with three levels or more: a column of the model per level but one. */
export const isSeveral = (f) => isCategorical(f) && levelsOf(f).length > 2;

/**
 * A categorical factor as the brief sends it: its type and its levels, any text, with a factor of two levels' first
 * and second as its low and high too, as the two-level designs read them.
 */
export function categoricalFactor(name, levels, units = "") {
  const two = levels.length === 2 ? { low: levels[0], high: levels[1] } : {};
  return { name, type: "categorical", levels: [...levels], ...two, units };
}

/** What a level reads as, to tell two apart: the number it is (1 and 1.0 alike), or its text. */
const levelKey = (text) => {
  const t = String(text).trim();
  return t !== "" && !Number.isNaN(Number(t)) ? `#${Number(t)}` : t;
};

/**
 * What a categorical factor's levels need, in a sentence the page shows under the table as the reader adds them;
 * "" when they are ready. The rules are those bootstrap.py applies: 2 to MAX_LEVELS labels, none blank, none longer
 * than LABEL_MOST characters, and no two alike, nor two that read as the same number.
 */
export function labelsProblem(name, levels) {
  const who = String(name ?? "").trim() || "A factor without a name";
  const texts = levels.map((v) => String(v ?? "").trim());
  if (texts.length < 2) return `${who}: give it two levels or more, such as A and B.`;
  if (texts.length > MAX_LEVELS) return `${who}: give it at most ${MAX_LEVELS} levels; it has ${texts.length}.`;
  if (texts.includes("")) return `${who}: a level is blank; give each level a label.`;
  const long = texts.find((t) => t.length > LABEL_MOST);
  if (long) return `${who}: the level ${long.slice(0, 20)}... is longer than ${LABEL_MOST} characters.`;
  const seen = new Map();
  for (const t of texts) {
    const key = levelKey(t);
    if (seen.has(key)) return seen.get(key) === t ? `${who}: ${t} is listed twice.` : `${who}: ${seen.get(key)} and ${t} read as the same number.`;
    seen.set(key, t);
  }
  return "";
}

/** A factor's two types, as the Type column offers them. */
export const NUMERIC = "numeric";
export const CATEGORICAL = "categorical";

/** What a level box holds: "blank", a "number" or a "label". */
export const levelKind = (text) => (String(text ?? "").trim() === "" ? "blank" : isLabel(text) ? "label" : "number");

/**
 * The type a factor's two levels give it: categorical for two labels, numeric for two numbers.
 * Anything in between (a blank box, or a label beside a number) keeps the type the reader chose.
 */
export function factorType(low, high, chosen) {
  const kinds = [levelKind(low), levelKind(high)];
  if (kinds.every((k) => k === "label")) return CATEGORICAL;
  if (kinds.every((k) => k === "number")) return NUMERIC;
  return chosen;
}

/**
 * What a factor's levels need for its type, in a sentence the page shows under the table as the
 * reader types; "" when they are ready. The rules are those bootstrap.py applies to the levels.
 */
export function levelProblem({ name, low, high, levels }, type) {
  const who = String(name ?? "").trim() || "A factor without a name";
  const kinds = [levelKind(low), levelKind(high)];
  if (type === CATEGORICAL) return labelsProblem(name, levels ?? [low, high]);
  if (kinds.includes("blank") || kinds.includes("label")) {
    return `${who}: give a number for both the low and the high value, or make it categorical to give it labels.`;
  }
  if (!(Number(low) < Number(high))) return `${who}: the low value must be below the high value.`;
  return "";
}

/** Read a number box as the page sends it: a blank box as null, rather than as Number("") = 0. */
export const numberOrNull = (text) => (text.trim() === "" ? null : Number(text));

/** The response a blank box names: y, as Python names it when it makes the design. */
export const DEFAULT_RESPONSE = "y";

/** The run sheet's column of each run's block, which no factor or response may be named; mirrors bootstrap.BLOCK. */
export const BLOCK = "Block";
/** The run sheet's column of each run's whole plot, in a design with a factor that is hard to change; mirrors bootstrap.WHOLE_PLOT. */
export const WHOLE_PLOT = "Whole plot";
/** The run sheet's second column of plots, in a design with two kinds; mirrors bootstrap.SUB_PLOT, PLOT_ROW, PLOT_COLUMN. */
export const SUB_PLOT = "Sub-plot";
export const PLOT_ROW = "Plot row";
export const PLOT_COLUMN = "Plot column";

/**
 * The run sheet's column for a response the reader names in words: "Yield" stays Yield, and "Tensile
 * strength (MPa)" becomes Tensile_strength_MPa. Only ASCII letters, digits and _, so Python and every
 * spreadsheet read it alike, and never a factor's name or Block: y when nothing is left.
 */
export function responseName(label, factorNames = []) {
  const plain = String(label ?? "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  let name = plain.replace(/[^A-Za-z0-9_]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40).replace(/_+$/, "");
  if (!name) name = DEFAULT_RESPONSE;
  if (/^[0-9]/.test(name)) name = `y_${name}`;
  const taken = new Set([...factorNames, BLOCK]);
  if (!taken.has(name)) return name;
  let i = 2;
  while (taken.has(`${name}_${i}`)) i += 1;
  return `${name}_${i}`;
}

/** What the reader can want of the response, as the response card words it; the keys are bootstrap.GOALS. */
export const GOALS = { maximize: "Maximize", minimize: "Minimize", target: "Hit a target", learn: "Just learn" };

/**
 * What a response can be besides a measured amount, which has no kind: the keys are bootstrap.RESULT_KINDS. A pass and fail
 * result is the number of the units tested in a run that passed; a count is a whole number of events in a run.
 */
export const RESULT_KINDS = { pass_fail: "Pass or fail", count: "Count" };

/** The most units a run of a pass and fail response tests; mirrors bootstrap.MAX_TRIALS. */
export const MAX_TRIALS = 100000;

/** Whether ``trials``, as typed, is a number of units a run can test: a whole number from 1 to MAX_TRIALS. */
const wholeTrials = (trials) => Number.isInteger(trials) && trials >= 1 && trials <= MAX_TRIALS;

// ---------------------------------------------------------------- several responses
/** The most responses a study measures; mirrors bootstrap.MAX_RESPONSES. */
export const MAX_RESPONSES = 5;

/**
 * A study's responses, the first first, as bootstrap._responses reads a specification: each is its column's
 * ``name`` and its description. A study made before the page measured several holds one, ``response``,
 * described by ``response_info``; one with several lists them all in ``responses``.
 */
export function responsesOf(spec) {
  if (Array.isArray(spec?.responses) && spec.responses.length) return spec.responses;
  return [{ name: spec?.response ?? DEFAULT_RESPONSE, ...(spec?.response_info ?? {}) }];
}

/** A response's description without its column's name: what a specification's ``response_info`` holds. */
export const infoOf = ({ name: _, ...info }) => info;

/**
 * What a specification keeps of its responses, as bootstrap._stored_responses writes it: the first one's name
 * and description, as a study of one response has always kept them, and with several the whole list.
 */
export function storedResponses(responses) {
  const [first] = responses;
  const info = infoOf(first);
  return {
    response: first.name,
    ...(Object.keys(info).length ? { response_info: info } : {}),
    ...(responses.length > 1 ? { responses } : {}),
  };
}

/** A specification with its responses replaced: the first one's name and description, and the list with several. */
export function withResponses(spec, responses) {
  const { response_info: _, responses: __, ...rest } = spec;
  return { ...rest, ...storedResponses(responses) };
}

/** Each response's results, by its column: no result yet for any of ``n`` runs. */
export const noResults = (names, n) => Object.fromEntries(names.map((name) => [name, Array(n).fill(null)]));

/** Whether a value is a result: a number typed, simulated or read, not a blank. */
const isResult = (v) => v !== null && v !== undefined;

/**
 * Whether each run is complete: it has a result for every response. ``results`` holds each response's results
 * by its column, and ``names`` are the columns. A run with some of its results counts for those responses only.
 */
export function completeRuns(results, names) {
  const n = Math.max(0, ...names.map((name) => results[name]?.length ?? 0));
  return Array.from({ length: n }, (_, i) => names.every((name) => isResult(results[name]?.[i])));
}

/** Whether any response has a result yet. */
export const anyResult = (results) => Object.values(results).some((values) => values.some(isResult));

/**
 * The runs that have some of their results and not all: their places on the run sheet. Each response is fitted
 * to the runs that have its result, so these count for some responses and not for others.
 */
export function partialRuns(results, names) {
  const complete = completeRuns(results, names);
  return complete.flatMap((done, i) => (!done && names.some((name) => isResult(results[name]?.[i])) ? [i] : []));
}

/**
 * The results as the page sends them to Python, and as a campaign keeps them: the first response's in
 * ``responses``, as a study of one response always has, and each later one's in ``more_responses``, by its
 * column, only when there are several. ``key`` names the pair: ``responses``, or ``sources`` for their sources.
 */
export function splitResults(names, byName, key = "responses") {
  const [first, ...more] = names;
  const out = { [key]: byName[first] ?? [] };
  if (more.length) out[`more_${key}`] = Object.fromEntries(more.map((name) => [name, byName[name] ?? []]));
  return out;
}

/**
 * Each response's results as its model is fitted to them: a run set aside from a response's fit has no result for
 * it. ``setAside`` holds, for a response's column, the places on the run sheet of the runs set aside.
 */
export function fittedResults(results, setAside = {}) {
  return Object.fromEntries(
    Object.entries(results).map(([name, values]) => {
      const aside = new Set(setAside[name] ?? []);
      return [name, values.map((value, i) => (aside.has(i) ? null : value))];
    }),
  );
}

/** A response's runs set aside, kept to those the run sheet has a result for: a run with none is only still to do. */
export const asideOf = (setAside, results, name) => (setAside[name] ?? []).filter((i) => (results[name]?.[i] ?? null) !== null);

/** One more run set aside from a response's fit, or one put back: the places set aside, in order. */
export function toggleAside(setAside, name, place) {
  const now = new Set(setAside[name] ?? []);
  if (now.has(place)) now.delete(place);
  else now.add(place);
  return { ...setAside, [name]: [...now].sort((a, b) => a - b) };
}

/**
 * What Learn says of the runs set aside from the fit it shows, by their run order: "" for none. From the second
 * run on it says what setting runs aside one after another does: with a run gone the noise is estimated smaller,
 * so the next run looks more unusual than it did, and a reader can go on until the model fits what is left.
 */
export function asideWords(runs) {
  if (!runs.length) return "";
  const one = runs.length === 1;
  const said = `Run${one ? "" : "s"} ${listNames(runs.map(String))} ${one ? "is" : "are"} set aside: the model is fitted without ${one ? "it" : "them"}.`;
  if (one) return said;
  return `${said} Each fit judges the runs that remain afresh, and with less noise left a run looks more unusual than it did: set a run aside for a reason you know of, not for its residual alone.`;
}

/** The reverse of splitResults: each response's results by its column, from the first's list and the others'. */
export function joinResults(names, first, more = {}) {
  const [head, ...rest] = names;
  const n = first?.length ?? 0;
  return { [head]: first ?? [], ...Object.fromEntries(rest.map((name) => [name, more?.[name] ?? Array(n).fill(null)])) };
}

/**
 * What Learn says of the runs that have some of their results and not all, with several responses: ``runs`` are
 * their numbers, as the run sheet's Run order gives them, and each response is fitted to the runs that have its
 * result: the one analyzed, named ``label``, to ``fitted`` runs.
 */
export function partialSentence(runs, label, fitted) {
  const one = runs.length === 1;
  const which = one ? `Run ${runs[0]} has some of its results` : `Runs ${listNames(runs.map(String))} have some of their results`;
  return `${which}, not all. Each response is fitted to the runs that have its result: ${label} to ${fitted}.`;
}

/**
 * The responses as a study's title names them: one as responseTitle does ("Yield [%], maximize"), several by
 * their names ("Yield, Cost and Purity").
 */
export function responsesTitle(responses) {
  if (responses.length === 1) return responseTitle(infoOf(responses[0]), responses[0].name);
  return listNames(responses.map((r) => r.label || r.name));
}

/**
 * What the brief's responses still need, a sentence each, as the reader types: the later responses must differ
 * in name from the first and from each other. ``labels`` are the names typed, in order, blanks left out.
 */
export function responseLabelProblems(labels) {
  const seen = new Set();
  const said = [];
  for (const label of labels.map((l) => String(l ?? "").trim()).filter(Boolean)) {
    const key = label.toLowerCase();
    if (seen.has(key)) said.push(`${label}: two responses cannot share a name.`);
    seen.add(key);
  }
  return [...new Set(said)];
}

/**
 * The run sheet's columns for the brief's responses: each named from its label as responseName names it, unlike
 * every factor and every response before it. ``kept`` gives a column a response holds already, by its place.
 */
export function responseColumns(labels, factorNames = [], kept = []) {
  const taken = [...factorNames, ...kept.filter(Boolean)];
  return labels.map((label, i) => {
    if (kept[i]) return kept[i];
    const name = responseName(label, taken);
    taken.push(name);
    return name;
  });
}

export { withUnits }; // a quantity's name with its units, "T [degC]" (numbers.js)

/**
 * The response as the study's title names it: "Yield [%], maximize", "Purity [%], target 99.5",
 * "Hardness", or the column's name for a design made before the page asked for more.
 */
export function responseTitle(info, name = DEFAULT_RESPONSE) {
  const head = withUnits(info?.label || name || DEFAULT_RESPONSE, info?.units ?? "");
  if (info?.goal === "maximize") return `${head}, maximize`;
  if (info?.goal === "minimize") return `${head}, minimize`;
  if (info?.goal === "target") return isFiniteNumber(info.target) ? `${head}, target ${info.target}` : `${head}, on target`;
  return head;
}

const isFiniteNumber = (v) => typeof v === "number" && Number.isFinite(v);

/** How many factors the question's one line names before it counts the rest. */
const FACTORS_NAMED = 6;

/**
 * A factor as the question's one line names it: "T 150 to 200 degC", "Supplier: A, B or C", or the name alone
 * while a setting is still to come.
 */
export function factorWords(factor) {
  if (factor.type === "categorical") {
    const levels = (factor.levels ?? []).map(String);
    if (levels.length < 2) return factor.name;
    return `${factor.name}: ${levels.slice(0, -1).join(", ")} or ${levels.at(-1)}`;
  }
  if (factor.low === null || factor.low === undefined || factor.high === null || factor.high === undefined) return factor.name;
  return `${factor.name} ${marked(`${factor.low} to ${factor.high}`)}${factor.units ? ` ${factor.units}` : ""}`;
}

/**
 * The question in one line, as Run and Learn show it in place of the brief: what is measured (``title``, as the
 * study's bar names it), what is changed, and what is to be learned (``aim``, the chosen aim's heading). A part
 * not given yet is left out; with nothing given the line says so.
 */
export function questionLine(title, factors, aim = "") {
  const named = factors.slice(0, FACTORS_NAMED).map(factorWords);
  const more = factors.length - named.length;
  const changed = more > 0 ? `${named.join(", ")} and ${more} more` : listNames(named);
  const parts = [title, changed, aim && `to learn ${aim.charAt(0).toLowerCase()}${aim.slice(1)}`].filter(Boolean);
  return parts.length ? parts.join(" · ") : "Nothing is asked yet";
}

/** The center points the ladder's last two steps hold: the page's own count for a design with center points. */
const LADDER_CENTERS = 3;

/**
 * The ladder for a study of ``k`` numeric factors, two to five: designs as steps, each holding the runs of the one
 * before, so a reader can start small and add runs. Each step is {key, name, learns, runs, added, design_type,
 * options, aim}: the runs it has in all, those it adds to the step before (its own runs for the first), and the
 * design and the aim the form takes for it. No steps outside two to five factors.
 *
 * A half of the corners (three factors or more), every corner, center points, then axial points on the faces: the
 * last is a face-centered central composite design, which holds the factorial and its center points.
 */
export function ladderSteps(k) {
  if (!Number.isInteger(k) || k < 2 || k > 5) return [];
  const corners = 2 ** k;
  const steps = [
    ...(k >= 3
      ? [{ key: "half", name: "Half the corners", learns: "which factors matter", runs: corners / 2, design_type: "fractional_factorial", options: { resolution: k, n_center_points: 0 }, aim: "main_effects" }]
      : []),
    { key: "corners", name: "Every corner", learns: "how the factors act together", runs: corners, design_type: "full_factorial", options: { n_center_points: 0 }, aim: "interactions" },
    { key: "center", name: "Center points", learns: "whether the response curves, and how much runs differ", runs: corners + LADDER_CENTERS, design_type: "full_factorial", options: { n_center_points: LADDER_CENTERS }, aim: "interactions" },
    { key: "axial", name: "Axial points", learns: "where the best settings are", runs: corners + 2 * k + LADDER_CENTERS, design_type: "ccd", options: { n_center_points: LADDER_CENTERS, alpha: "face_centered" }, aim: "quadratic" },
  ];
  return steps.map((step, i) => ({ ...step, added: step.runs - (i ? steps[i - 1].runs : 0) }));
}

/** The ladder's step a plan stands on, by its design and settings as the form holds them, or null for none. */
export function ladderStepOf(steps, { design_type: designType, n_center_points: centers, resolution }) {
  const on = (step) =>
    step.design_type === designType &&
    (designType === "fractional_factorial" ? step.options.resolution === resolution && centers === 0 : step.options.n_center_points === centers);
  return steps.find(on)?.key ?? null;
}

/**
 * What the run sheet says of the runs made at settings that differ from the plan, by their run numbers: which they
 * are, and what the fit does with them.
 */
export function offPlanWords(runs) {
  const which = runs.length === 1 ? `Run ${runs[0]} was` : `Runs ${listNames(runs.map(String))} were`;
  return `${which} made at settings that differ from the plan. The model is fitted on the settings really made, so the design is no longer the balanced one that was planned.`;
}

/**
 * The question read back as one sentence, as Design opens with it: "Find the settings of T and P that give the
 * highest Yield." ``responses`` are the brief's, each {label, goal, target, units}; ``factors`` are its factors;
 * ``blend`` words a mixture, whose settings are a blend. With no goal to reach the study is to learn how the
 * factors change what is measured. "" until there is both a response and a factor to name.
 */
export function questionSentence(responses, factors, { blend = false } = {}) {
  const measured = responses.filter((r) => r.label);
  const names = factors.slice(0, FACTORS_NAMED).map((f) => f.name);
  if (!measured.length || !names.length) return "";
  if (factors.length > names.length) names.push(`${factors.length - names.length} more`);
  const wanted = measured.flatMap((r) => {
    if (r.goal === "maximize") return [`the highest ${r.label}`];
    if (r.goal === "minimize") return [`the lowest ${r.label}`];
    if (r.goal !== "target") return [];
    const target = isFiniteNumber(r.target) ? ` of ${marked(String(r.target))}${r.units ? ` ${r.units}` : ""}` : "";
    return [`${r.label} on its target${target}`];
  });
  if (!wanted.length) return `Learn how ${listNames(names)} change ${listNames(measured.map((r) => r.label))}.`;
  return `Find the ${blend ? "blend" : "settings"} of ${listNames(names)} that ${blend ? "gives" : "give"} ${listNames(wanted)}.`;
}

/**
 * The power the designs are compared at, in the reader's words: the smallest change worth finding,
 * from a factor's low setting to its high one, and the coefficient in noise standard deviations it
 * is (half the change, over the noise); null without both numbers, when the default of one noise
 * standard deviation holds.
 */
export function powerScale(info) {
  if (!isFiniteNumber(info?.noise) || !isFiniteNumber(info?.smallest_change)) return null;
  if (info.noise <= 0 || info.smallest_change <= 0) return null;
  return { change: info.smallest_change, coefficient: info.smallest_change / (2 * info.noise) };
}

/** A variable name, as Python's str.isidentifier reads one: a letter or _, then letters, digits and _. */
const IDENTIFIER = /^[\p{ID_Start}_][\p{ID_Continue}]*$/u;

/** Python's keywords (keyword.kwlist), which a model formula cannot name a factor with. */
const KEYWORDS = new Set(
  ("False None True and as assert async await break class continue def del elif else except finally for from global "
    + "if import in is lambda nonlocal not or pass raise return try while with yield").split(" "),
);

/** Symbols that names often hold, as words, so that a suggested name keeps their meaning. */
const SYMBOL_WORDS = { "%": "pct", "°": "deg", "#": "num" };

/** A character a suggested name keeps: one the library's \w and Python's identifiers both take after a letter. */
const KEPT = /^(?=[\p{L}\p{N}_])\p{ID_Continue}$/u;

/**
 * A name close to ``name`` that a model can hold, made as the library's suggest_identifier makes it:
 * "Water %" gives Water_pct, "Temp (°C)" Temp_deg_C, "2nd stage" x2nd_stage and "lambda" lambda_.
 */
export function suggestName(name) {
  let text = String(name ?? "");
  for (const [symbol, word] of Object.entries(SYMBOL_WORDS)) text = text.replaceAll(symbol, ` ${word} `);
  text = [...text].map((char) => (KEPT.test(char) ? char : " ")).join("");
  text = text.replace(/[ _]+/g, "_").replace(/^_|_$/g, "");
  if (!/^[A-Za-z]/.test(text)) text = `x${text}`;
  return KEYWORDS.has(text) ? `${text}_` : text;
}

/**
 * What a factor's name needs, in a sentence the page shows as the reader types; "" when it is ready.
 * The rules are those bootstrap.py applies: a variable name and not a Python keyword, unlike every
 * other factor's, and unlike ``taken``, the run sheet's other columns a factor renamed on it cannot take
 * (its results, its blocks). A name that breaks the first rule comes with one that keeps it.
 */
export function nameProblem(name, others = [], place = 1, taken = []) {
  const n = String(name ?? "").trim();
  if (!n) return `Factor ${place} needs a name.`;
  if (!IDENTIFIER.test(n)) return `${n}: a name is letters, digits and _, and starts with a letter, such as ${suggestName(n)}.`;
  if (KEYWORDS.has(n)) return `${n}: Python keeps this word for itself, so a model cannot name it; try ${suggestName(n)}.`;
  if (others.includes(n)) return `${n}: two factors cannot share a name.`;
  if (taken.includes(n)) return `${n}: the run sheet has a ${n} column already.`;
  return "";
}

/**
 * What the factor table renames, when that is all it changes: ``after`` holds the design's factors in
 * the same places with the same levels, and only names or units differ. Returns each old name's new
 * one, or null when the number of factors or a level differs, or when nothing does.
 */
export function renaming(before, after) {
  const sameLevels = (f, i) => f.low === after[i].low && f.high === after[i].high;
  if (before.length !== after.length || !before.every(sameLevels)) return null;
  const relabelled = (f, i) => f.name !== after[i].name || (f.units ?? "") !== (after[i].units ?? "");
  return before.some(relabelled) ? Object.fromEntries(before.map((f, i) => [f.name, after[i].name])) : null;
}

/** Chosen model terms, each a list of factor names, with the factors renamed as ``names`` maps them. */
export const renameTerms = (terms, names) => terms.map((term) => term.map((name) => names[name] ?? name));

/**
 * The response as the reader describes it, cleaned as bootstrap.py cleans it: the words trimmed and an
 * empty one left out, the goal (with its target only when the goal is one), and only the numbers that
 * are numbers; the noise and the smallest change only above 0. ``fields`` holds the boxes' text.
 */
export function describeResponse(fields) {
  const info = {};
  for (const key of ["label", "units"]) {
    const text = String(fields[key] ?? "").trim();
    if (text) info[key] = text;
  }
  info.goal = GOALS[fields.goal] ? fields.goal : "learn";
  if (RESULT_KINDS[fields.kind]) info.kind = fields.kind;
  const number = (key) => {
    const text = String(fields[key] ?? "").trim();
    const value = text === "" ? null : Number(text);
    return value !== null && Number.isFinite(value) ? value : null;
  };
  if (info.goal === "target" && number("target") !== null) info.target = number("target");
  if (info.kind === "pass_fail") {
    delete info.units; // its result is a number of units passing, out of the number each run tests
    const trials = String(fields.trials ?? "").trim() === "" ? 1 : number("trials");
    if (wholeTrials(trials)) info.trials = trials;
  }
  // What the reader knows of a response sizes the design for a measured amount; a pass and fail result or a count
  // has no run-to-run noise of its own to size it by.
  if (info.kind) return info;
  if (number("typical") !== null) info.typical = number("typical");
  for (const key of ["noise", "smallest_change"]) if (number(key) > 0) info[key] = number(key);
  return info;
}

/** What a pass and fail response's number of units tested in each run still needs: a sentence, or "" for none. */
export function trialsProblem(fields) {
  if (fields.kind !== "pass_fail") return "";
  const text = String(fields.trials ?? "").trim();
  if (text === "" || wholeTrials(Number(text))) return "";
  const name = String(fields.label ?? "").trim() || "A pass and fail response";
  return `${name}: the number tested in each run must be a whole number from 1 to ${MAX_TRIALS.toLocaleString("en-GB")}.`;
}

/** What the response's numbers still need, a sentence each; the rules are bootstrap.py's. */
export function responseProblems(fields) {
  if (RESULT_KINDS[fields.kind]) return []; // what is known of a measured amount is not asked of one (describeResponse)
  const said = [];
  const given = (key) => String(fields[key] ?? "").trim() !== "";
  if (given("noise") && !(Number(fields.noise) > 0)) said.push("The run-to-run noise must be a number above 0.");
  if (given("smallest_change") && !(Number(fields.smallest_change) > 0)) {
    said.push("The smallest change worth finding must be a number above 0.");
  }
  return said;
}

/** The model an optimal design is built for, for each aim: the smallest it takes that contains it; mirrors bootstrap.OPTIMAL_MODEL. */
export const OPTIMAL_MODEL = {
  main_effects: "main_effects",
  interactions: "interactions",
  main_quadratic: "quadratic",
  quadratic: "quadratic",
};

/** From this many factors a study starts from the screening aim, which the reader can change. */
export const SCREEN_FROM = 5;

/**
 * The aim a study starts from: which factors matter, for many factors, or for one, whose two levels are compared;
 * else where each one's effect curves.
 */
export const defaultAim = (k) => (k === 1 || k >= SCREEN_FROM ? "main_effects" : "main_quadratic");

/**
 * Count the coefficients, intercept included, of the model an aim names, over these factors: a categorical factor of
 * k levels has k - 1 columns, and so has each of its interactions per column of the other factor; no square of a
 * categorical one.
 */
export function aimTerms(factors, aim) {
  const columns = factors.map((f) => (isCategorical(f) ? Math.max(1, levelsOf(f).length - 1) : 1));
  const mains = columns.reduce((a, b) => a + b, 0);
  let pairs = 0;
  if (aim === "interactions" || aim === "quadratic") {
    for (let i = 0; i < columns.length; i++) for (let j = i + 1; j < columns.length; j++) pairs += columns[i] * columns[j];
  }
  const squares = aim === "main_quadratic" || aim === "quadratic" ? factors.filter((f) => !isCategorical(f)).length : 0;
  return 1 + mains + pairs + squares;
}

/** Spare runs a design must leave for the noise to be the one picked when the reader has not chosen one. */
export const SPARE_FOR_NOISE = 3;

/**
 * The designs of a comparison as Design lists them, sorted by their runs, those that can fit the model
 * first: each design's type, its short name, its runs, the runs left over to estimate the noise, and
 * its power for each kind of term the model has (null for a kind it lacks, or with no runs left over).
 * ``made`` is the comparison's designs in the order scored, each {design_type, label}.
 */
export function candidateRows(result, made) {
  const rows = result.designs.map((sized, i) => {
    const v = result.values[sized];
    return {
      design_type: made[i].design_type,
      label: made[i].label,
      runs: v.runs,
      fits: Boolean(v.fits),
      spare: v.fits ? v.residual_df : null,
      power: { main: v.power_main ?? null, interaction: v.power_interaction ?? null, quadratic: v.power_quadratic ?? null },
      order: i,
    };
  });
  return rows.sort((a, b) => Number(b.fits) - Number(a.fits) || a.runs - b.runs || a.order - b.order);
}

/**
 * The order of the detailed comparison's columns: the designs that can fit the model first, then those that cannot,
 * whose measures are mostly blank, each group in the order scored; and the designs the reader has hidden (their
 * labels in ``hidden``) after all of those, in the same order. Each is the design's place in ``result.designs``.
 */
export function comparisonOrder(result, hidden = new Set()) {
  const places = result.designs.map((_, i) => i);
  const fits = (i) => Boolean(result.values[result.designs[i]]?.fits);
  const ordered = [...places.filter(fits), ...places.filter((i) => !fits(i))];
  const shown = (i) => !hidden.has(result.designs[i]);
  return [...ordered.filter(shown), ...ordered.filter((i) => !shown(i))];
}

/**
 * The design picked when the reader has not chosen one: of those that can fit the model, the fewest
 * runs that leave SPARE_FOR_NOISE to estimate the noise, else the fewest runs; null when none fits.
 */
export function pickCandidate(rows) {
  const fitting = rows.filter((r) => r.fits);
  const spare = fitting.filter((r) => r.spare >= SPARE_FOR_NOISE);
  return (spare[0] ?? fitting[0] ?? null)?.design_type ?? null;
}

/**
 * What Design says of the design it picked for a reader who has not chosen one: why that one, by pickCandidate's rule.
 * ``rows`` are candidateRows', ``picked`` the design type the plan holds; "" when the rule would not pick it.
 */
export function pickSentence(rows, picked) {
  if (!picked || pickCandidate(rows) !== picked) return "";
  const row = rows.find((r) => r.design_type === picked);
  const spare = row.spare >= SPARE_FOR_NOISE;
  const why = spare
    ? `the fewest runs with ${SPARE_FOR_NOISE} or more spare`
    : `the fewest runs, as none here has ${SPARE_FOR_NOISE} spare`;
  return `Picked for you: ${row.label}, ${why}.`;
}

/**
 * The comparison's measures a design can stand out on among the designs listed, each with the words the list names it
 * with: the fewest runs, the precision of the coefficients and of the predictions, the correlation between the
 * second-order terms, and the power for each kind of term. Each is a key of the comparison's values.
 */
export const STANDOUTS = [
  ["runs", "fewest runs"],
  ["a", "precise coefficients"],
  ["d", "joint precision"],
  ["i", "precise predictions"],
  ["g", "precise worst-case prediction"],
  ["max_r", "least correlated terms"],
  ["power_main", "power for main effects"],
  ["power_interaction", "power for interactions"],
  ["power_quadratic", "power for curvature"],
];

/** How close to the best value a design's must be, as a fraction of the best, to share the lead on a measure. */
export const STANDOUT_TIE = 0.01;

/**
 * What each design that fits the model does best of those that fit, by its design type: each measure of STANDOUTS on
 * which it is best, or within STANDOUT_TIE of the best, while some other design that fits is not. A measure no design
 * leads alone, as when every design has the same, is left out; with fewer than two designs that fit, none stands out.
 * Each is {key, words}. ``result`` is the comparison's, ``made`` its designs in the order scored.
 */
export function standouts(result, made) {
  const lower = new Set(result.measures.filter((m) => m.direction === "lower").map((m) => m.key).concat("runs"));
  const fitting = result.designs
    .map((sized, i) => ({ type: made[i].design_type, values: result.values[sized] }))
    .filter((d) => d.values.fits);
  const out = Object.fromEntries(fitting.map((d) => [d.type, []]));
  if (fitting.length < 2) return out;
  for (const [key, words] of STANDOUTS) {
    const known = fitting.filter((d) => typeof d.values[key] === "number" && Number.isFinite(d.values[key]));
    if (known.length < 2) continue;
    const values = known.map((d) => d.values[key]);
    const best = lower.has(key) ? Math.min(...values) : Math.max(...values);
    const near = (x) => Math.abs(x - best) <= STANDOUT_TIE * Math.abs(best);
    const leaders = known.filter((d) => near(d.values[key]));
    if (leaders.length === known.length) continue;
    for (const d of leaders) out[d.type].push({ key, words });
  }
  return out;
}

/**
 * Why Design lists none of some designs the page offers, a sentence for each reason: the factor count a design takes,
 * by the bound the brief's count breaks, the designs of numeric factors when the brief has a categorical one, and the
 * two-level designs when it has a categorical factor of three levels or more. ``leftOut`` is api_candidates', ``k``
 * the brief's factor count, ``categorical`` the names of its categorical factors and ``several`` its factors of three
 * levels or more. Limits on the settings leave designs out too, and the comparison's own note says so, so they get
 * no sentence here.
 */
export function leftOutSentences(leftOut, k, categorical = [], several = []) {
  const said = [];
  const bounds = new Map();
  for (const d of leftOut.filter((one) => one.reason === "factors")) {
    const bound = k < d.low ? `${d.low} factors or more` : `at most ${d.high} factors`;
    bounds.set(bound, [...(bounds.get(bound) ?? []), d.label]);
  }
  const verb = (labels, singular, plural) => (labels.length === 1 ? `is not listed: it ${singular}` : `are not listed: they ${plural}`);
  for (const [bound, labels] of bounds) {
    said.push(`${listNames(labels)} ${verb(labels, "takes", "take")} ${bound}, and the brief has ${k}.`);
  }
  const numeric = leftOut.filter((one) => one.reason === "categorical").map((d) => d.label);
  if (numeric.length && categorical.length) {
    const are = categorical.length === 1 ? "is" : "are";
    said.push(`${listNames(numeric)} ${verb(numeric, "needs", "need")} numeric factors, and ${listNames(categorical)} ${are} categorical.`);
  }
  const twoLevel = leftOut.filter((one) => one.reason === "levels").map((d) => d.label);
  if (twoLevel.length && several.length) {
    const levels = several.map((f) => `${f.name} has ${levelsOf(f).length}`);
    said.push(`${listNames(twoLevel)} ${verb(twoLevel, "takes", "take")} factors of two levels, and ${listNames(levels)}.`);
  }
  return said;
}

/** A power as the page prints it: a whole percentage, and nothing for one there is none of. */
export const percent = (p) => (p === null || p === undefined ? "" : percentWords(p));

/** ``percent`` for a cell of a table, where the words would wrap: "> 99%" and "< 1%". */
export const percentCell = (p) => percent(p).replace("more than ", "> ").replace("less than ", "< ");

/**
 * The change the designs' power is for, in the reader's words: the smallest change worth finding in
 * the response's units, else two noise standard deviations, which the comparison's default is.
 */
export function changeWords(info) {
  const scale = powerScale(info);
  if (!scale) return "a change of two noise standard deviations";
  return `a change of ${marked(String(scale.change))}${info.units ? ` ${info.units}` : ""}`;
}

/** The run sheet's progress, as the Run tab's badge shows it: "15 runs", or "9 of 15" once results come in. */
export function runBadge(responses) {
  const n = responses.length;
  const done = responses.filter((v) => v !== null && v !== undefined).length;
  if (!n) return "";
  return done ? `${done} of ${n}` : `${n} runs`;
}

/** Join names as a sentence does: "A", "A and B", "A, B and C". */
export const listNames = (names) =>
  names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names.join("");

/** A number to four significant figures, or nothing for a value the fit could not give. */
export { heldWords, percentWords, pval }; // words and formats kept beside the decimal mark they write with
export const fmt = (x) => (x === null || x === undefined ? "" : marked(Number(x).toPrecision(4)));

const isNumber = (v) => typeof v === "number" && Number.isFinite(v);
const isWhole = (v) => Math.abs(v - Math.round(v)) < 1e-9 * Math.max(1, Math.abs(v));
/** Two values a reader should see as different: more than 1% apart. */
const apart = (a, b) => Math.abs(a - b) > 0.01 * Math.max(Math.abs(a), Math.abs(b));

/**
 * The decimals one row of the detailed comparison prints with, the same for every design so the
 * row's numbers line up. A row of whole numbers prints whole. Otherwise the row starts at two
 * significant figures of its largest value, and takes one more decimal, twice at most, while two
 * values more than 1% apart would print alike.
 */
export function rowDecimals(numbers) {
  if (!numbers.length || numbers.every(isWhole)) return 0;
  const largest = Math.max(...numbers.map(Math.abs));
  const first = Math.max(0, 1 - Math.floor(Math.log10(largest)));
  const alike = (d) => numbers.some((a, i) => numbers.slice(i + 1).some((b) => apart(a, b) && a.toFixed(d) === b.toFixed(d)));
  let decimals = first;
  while (decimals < first + 2 && alike(decimals)) decimals += 1;
  return decimals;
}

/**
 * One row of the detailed comparison as the page shows it: each design's value as text, and how
 * near it is to the row's best. `good` runs from 0, the row's worst, to 1, its best, read off the
 * printed numbers so that values printed alike score alike. Only the designs `ranked` marks are
 * scored, and only they set the row's decimals, best and worst: a design that cannot fit the model
 * prints its value, unscored. `good` is null for those, for a missing value, for a measure that
 * prefers no direction (the feasibility rows), and when every design scored prints the same.
 *
 * @param {(number|null)[]} values each design's value, in the table's order
 * @param {string} direction "higher" or "lower", whichever the measure prefers; "" for neither
 * @param {boolean[]} [ranked] which designs are scored; all of them when left out
 * @returns {{text: string, good: number|null}[]}
 */
export function comparedRow(values, direction, ranked = values.map(() => true)) {
  const rankedNumbers = values.filter((v, j) => isNumber(v) && ranked[j]);
  const decimals = rowDecimals(rankedNumbers.length ? rankedNumbers : values.filter(isNumber));
  const printed = values.map((v) => (isNumber(v) ? Number(v.toFixed(decimals)) : null));
  const scored = printed.filter((v, j) => v !== null && ranked[j]);
  const low = Math.min(...scored);
  const spread = Math.max(...scored) - low;
  const directed = spread > 0 && (direction === "higher" || direction === "lower");
  // A power or a correlation that is not 0 or 1 is not written as if it were (hundredths).
  const notQuite = (v, j) => (v === 0 || v === 1) && values[j] > 0 && values[j] < 1;
  return printed.map((v, j) => ({
    text: v === null ? "" : notQuite(v, j) ? hundredths(values[j]) : marked(v.toFixed(decimals)),
    good: v === null || !ranked[j] || !directed ? null : direction === "higher" ? (v - low) / spread : 1 - (v - low) / spread,
  }));
}

/**
 * A fit's coefficients in the order their table lists them: the smallest p-value first, so what the runs are surest of
 * heads the table, and the intercept last, however small its p-value, since it says where the response sits and not
 * what a factor does. Two p-values too small to tell apart go by the size of the estimate against its standard error.
 * A coefficient with no p-value, as when the model uses every run, comes after the rest; such rows keep the order of
 * the model, which is the order they are given in.
 */
export function bySignificance(coefficients) {
  const none = (c) => c.p_value === null || c.p_value === undefined;
  const intercept = (c) => c.term === "Intercept";
  const size = (c) => (c.std_error ? Math.abs(c.coefficient / c.std_error) : 0);
  const sooner = (a, b) => a.p_value - b.p_value || size(b) - size(a);
  return [...coefficients].sort(
    (a, b) => intercept(a) - intercept(b) || none(a) - none(b) || (none(a) ? 0 : sooner(a, b)),
  );
}

/** The variance inflation factor above which a term is correlated enough for a note; bootstrap.py's VIF_HIGH. */
export const VIF_HIGH = 5;

/**
 * Whether the coefficients table shows each term's VIF: only when some term's is above VIF_HIGH, as the
 * analysis's note says, so an orthogonal design (every VIF 1) gets no column of ones. A block's own VIF
 * does not count, as the note leaves it out.
 */
export const showsVif = (coefficients) =>
  coefficients.some((c) => !c.block && typeof c.vif === "number" && c.vif > VIF_HIGH);

/**
 * The terms an analysis fitted, as a formula ``evaluate_design`` reads to give their VIFs: the blocks
 * first, as the fit has them, then each term of the model, less the intercept.
 */
export function fittedFormula(coefficients) {
  const terms = coefficients.filter((c) => !c.block && c.term !== "Intercept").map((c) => c.term);
  return [...(coefficients.some((c) => c.block) ? [BLOCK] : []), ...terms].join(" + ");
}

/** Each transform a response can be analyzed with, as a sentence names it; mirrors the words of bootstrap.TRANSFORMS. */
export const TRANSFORM_WORDS = { log: "log", sqrt: "square root", inverse: "inverse" };

/**
 * What the analysis says of Box-Cox's lambda for the model fitted to the results as measured (``box_cox`` of
 * bootstrap.analyze_runs), or null when there is nothing to say: no lambda, or one that agrees with the transform
 * fitted. ``apply`` is the transform its button fits ("" for the results as measured), or null for words alone,
 * when the interval holds none of the transforms the page offers. ``label`` names the response.
 */
export function boxCoxSentence(hint, label) {
  if (!hint) return null;
  const two = (v) => marked(String(Number(v.toPrecision(2))));
  const [low, high] = hint.ci;
  const said = `Box-Cox's λ is ${two(hint.lambda)} (${confidencePercent()} interval ${two(low)} to ${two(high)})`;
  if (hint.suggests) {
    if (hint.suggests === hint.current) return null;
    const words = TRANSFORM_WORDS[hint.suggests];
    return { words: `${said}: it points to the ${words} of ${label}.`, apply: hint.suggests, button: `Analyze its ${words}` };
  }
  if (low <= 1 && 1 <= high) {
    if (!hint.current) return null;
    return { words: `${said}: ${label} needs no transform.`, apply: "", button: `Analyze ${label} as measured` };
  }
  return { words: `${said}: it points to a power of ${label} this page does not offer.`, apply: null, button: "" };
}

/**
 * The fit at a glance, a line each, as the page lists them: the runs fitted, any still to do and any that failed,
 * then the fit statistics. One the fit cannot give is left out, and a missing predicted R² is explained.
 */
export function fitStatistics(s, completed, pending = [], failed = []) {
  const known = (x) => x !== null && x !== undefined;
  const stats = [
    ["R²", s.r_squared],
    ["Adjusted R²", s.r_squared_adj],
    ["Predicted R²", s.r_squared_pred],
  ];
  // A run with leverage 1 is fitted exactly whatever its result, so the fit without it cannot predict it.
  const predicted = !known(s.r_squared)
    ? ["R² cannot be computed: the results do not vary"]
    : known(s.r_squared_pred)
    ? []
    : ["Predicted R² cannot be computed: at least one run cannot be predicted from the others"];
  return [
    `${completed} completed runs`,
    ...(pending.length ? [`Still to run: ${pending.join(", ")}`] : []),
    ...(failed.length ? [`Failed: ${failed.join(", ")}`] : []),
    ...stats.filter(([, x]) => known(x)).map(([name, x]) => `${name} = ${fmt(x)}`),
    ...predicted,
    `Residual degrees of freedom = ${s.df_residual}`,
  ];
}

/** Blank cells (an unfilled response) sort last in either direction. */
export const isBlank = (v) => v === null || v === undefined || v === "";

/** What a cell's text can lead with before its number: a sign or words that make the number a bound, or the sign of a ratio. */
const LEAD = /^(?:([<≤]|less than|at most)|([>≥]|more than|at least)|×)\s*/i;

/** A cell's number for sorting, including text that leads with one in the reader's decimal mark ("< 0.0001", "4,623 to 5,300"). */
export function sortNumber(v) {
  if (typeof v === "number") return v;
  const text = String(v).replace(LEAD, "");
  return parseFloat(decimalMark() === "comma" ? text.replace(/^([-+]?\d*),(?=\d)/, "$1.") : text);
}

/** Which side of its number a cell's text says it is on: -1 under it, 1 over it, 0 at it. */
function sideOf(v) {
  const [, under, over] = LEAD.exec(String(v)) ?? [];
  return under ? -1 : over ? 1 : 0;
}

/**
 * Order two non-blank cells: numbers numerically, a bound such as "< 0.0001" on its side of the number itself, then
 * everything else alphabetically, numbers within text in order.
 */
export function compareCells(a, b) {
  const na = sortNumber(a);
  const nb = sortNumber(b);
  if (!Number.isNaN(na) && !Number.isNaN(nb)) return na - nb || sideOf(a) - sideOf(b);
  return String(a).localeCompare(String(b), undefined, { numeric: true });
}

/** Text made safe to place in HTML. */
export const escape = (v) =>
  String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);


/**
 * One cell of a CSV file: a number as it is, text in quotes where it holds a comma, a quote or a line break. Text a
 * spreadsheet would run as a formula (it starts with =, +, - or @) is given a leading apostrophe, so it stays text.
 */
function csvCell(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") return String(value);
  const text = /^[=+\-@]/.test(String(value)) ? `'${value}` : String(value);
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

/** A table as CSV text (RFC 4180): its headings, then a line for each row, each ended by a line break. */
export const csvOf = (columns, rows) => [columns, ...rows].map((row) => `${row.map(csvCell).join(",")}\r\n`).join("");

/**
 * The run sheet as CSV: its columns as the page lists them, each response's column holding the results the page
 * has, a blank for a run still to do.
 */
export function runSheetCsv(design, results) {
  const at = Object.fromEntries(Object.keys(results).map((name) => [name, design.columns.indexOf(name)]));
  const rows = design.rows.map((row, i) => {
    const filled = [...row];
    for (const [name, values] of Object.entries(results)) if (at[name] >= 0) filled[at[name]] = values[i] ?? null;
    return filled;
  });
  return csvOf(design.columns, rows);
}

/** A number to three figures, as a finding says one: 7.9, 12.6, 1230. */
const figures = (value, digits = 3) => marked(String(Number(Number(value).toPrecision(digits))));

/**
 * Two chances as percentages, to as few decimals (up to 3) as tell them apart and keep a chance that is not 0 or 1
 * off 0% and 100%: "59%" and "89%", but "98.6%" and "99.4%", and "0.1%" and "0.4%".
 */
export function chancesWords(from, to) {
  const at = (p, places) => `${(p * 100).toFixed(places)}%`;
  const blurred = (places) =>
    at(from, places) === at(to, places) || [from, to].some((p) => p > 0 && p < 1 && [at(0, places), at(1, places)].includes(at(p, places)));
  let places = 0;
  while (places < 3 && blurred(places)) places += 1;
  return [at(from, places), at(to, places)];
}

/** A quantity with its units after it, or alone. */
const amountIn = (text, units) => (units ? `${text} ${units}` : text);

/** One of the other real factors, as the finding that lists them says it: its name and which way it moves the response. */
export const alsoWords = (one) => `${one.name} (${one.up ? "raises" : "lowers"} it)`;

/** Each kind of finding (bootstrap._findings), as a function of it and of the response's ``label`` and ``units``. */
const FINDINGS = {
  leads(f, { label, units }) {
    const span = f.categorical
      ? `changing ${f.factor} from ${f.low} to ${f.high}`
      : `raising ${f.factor} from ${amountIn(`${figures(f.low, 4)} to ${figures(f.high, 4)}`, f.factor_units)}`;
    const does =
      f.ratio !== undefined
        ? `${f.up ? "multiplies" : "divides"} ${label} by ${figures(f.ratio)}`
        : f.change !== undefined
          ? `${f.up ? "raises" : "lowers"} ${label} by ${amountIn(figures(f.change), units)}`
          : `${f.up ? "raises" : "lowers"} ${label}`;
    return `${f.factor} matters most: ${span} ${does}, on average.`;
  },
  // A generalized linear model's leading factor (a pass and fail result or a count): the model's mean at its low and
  // its high, the others at their middle, as the chance a unit passes or as the count.
  leads_mean(f, { label }) {
    const span = f.categorical
      ? `changing ${f.factor} from ${f.low} to ${f.high}`
      : `raising ${f.factor} from ${amountIn(`${figures(f.low, 4)} to ${figures(f.high, 4)}`, f.factor_units)}`;
    const does = f.chance
      ? `the chance that a unit passes from ${chancesWords(f.from, f.to).join(" to ")}`
      : `${label} from ${figures(f.from)} to ${figures(f.to)} a run`;
    return `${f.factor} matters most: ${span} ${f.up ? "raises" : "lowers"} ${does}, with the other factors at their middle.`;
  },
  leads_unsteadily: (f, { label }) => `${f.factor} matters most, though ${label} does not rise or fall steadily with it: see how below.`,
  // A generalized linear model's leading factor that acts only through an interaction or a square: its terms say how.
  leads_through: (f, { label }) =>
    `${f.factor} matters most, through ${listNames(f.through)}: ${label} does not rise or fall steadily with ${f.factor} alone.`,
  worth(f, { units }) {
    const than = { more: "more than", less: "less than", same: "the same as" }[f.than];
    return `That is ${than} the ${amountIn(figures(f.worth), units)} you said is worth finding.`;
  },
  also: (f) => `Also real: ${f.factors.map(alsoWords).join(", ")}.`,
  none: (_, { label }) => `No factor's effect on ${label} stands out from the noise.`,
  // The test's own answer, with its level: a term it does not find may still act.
  no_sign: (f) =>
    `At the ${levelPercent()} level, these runs do not tell from the noise: ${f.names.join(", ")}. ` +
    `That does not show that ${f.names.length === 1 ? "it does" : "they do"} nothing.`,
  // The "?" of the table's Verdict column says how each verdict reads the interval, so a finding names the terms only.
  verdict(f, { units }) {
    const more = f.verdict === "cannot_tell" ? ` More runs would settle ${f.names.length === 1 ? "it" : "them"}.` : "";
    return `${VERDICT_WORDS[f.verdict]}, against the ${amountIn(figures(f.worth), units)} change worth finding: ${f.names.join(", ")}.${more}`;
  },
  tangled: (f) =>
    `${listNames(f.factors)} moved together with other factors in these runs, so the runs cannot judge ` +
    `${f.factors.length === 1 ? "it" : "any of them"} alone.`,
  depends: (f) => `The effect of ${f.factor} depends on ${f.on}: interpret the two together, not one at a time.`,
  curves: (f, { label }) => `${label} curves over ${f.factor}: its best setting may lie inside the range, not at an end.`,
  exact: (f, { label }) =>
    `${f.alike ? `Every result for ${label} is the same` : `The model fits every result for ${label} exactly`}, ` +
    `so these runs leave no noise to judge by: ${f.tested ? "only the tests that count orders and ranks stand" : "no effect can be tested"}.`,
  fit(f, { label }) {
    if (f.explained === null) return `There is no variation in ${label} for the model to explain.`; // a ratio that does not exist
    const seen = `The model explains ${percentWords(f.explained)} of the variation in ${label}`;
    return f.unseen === null ? `${seen}.` : `${seen}, and about ${percentWords(f.unseen)} in runs it has not seen.`;
  },
  saturated: (f) =>
    "The model uses every run, so none is left to measure the noise with: " +
    (f.lenth ? "the effects are judged by Lenth's method." : "no effect can be tested."),
  // The ratio is cut to a tenth, never rounded up: one just under the library's 4 must not read as 4.
  imprecise: (f, { label }) =>
    `The model's predictions of ${label} change over these runs by only ${marked(String(Math.floor(f.precision * 10) / 10))} times ` +
    "their uncertainty: too little to trust the shape of the surface, or a best setting taken from it.",
  lack_of_fit: () => "The repeated runs agree more closely than the model fits them: a term may be missing.",
  overdispersed: (f) =>
    `The runs vary more than the model expects of ${f.chance ? "units that pass or fail independently" : "a count of independent events"}: ` +
    "a term may be missing, so the p-values look surer than they are.",
  unusual(f) {
    const runs = f.runs.length === 1 ? `Run ${f.runs[0]}'s result is` : `The results of runs ${f.runs.join(", ")} are`;
    return `${runs} far from what the model expects: check before trusting the fit.`;
  },
};

/**
 * What the analysis found (``findings``, as bootstrap._findings lists them), each in a sentence about the response
 * (its ``label`` and ``units``). A kind of finding this page does not know, from a later bootstrap.py, is left out.
 */
export const findingWords = (findings, response) =>
  (findings ?? []).filter((finding) => finding.kind in FINDINGS).map((finding) => FINDINGS[finding.kind](finding, response));

/**
 * The numbers behind a finding, as the table of coefficients has them: for each term it is about, its coefficient
 * with its interval at the study's level and the p-value when the fit could test it. ``fmt`` and ``pval`` write them as the table does.
 * A verdict judges an effect in the response's units, so its numbers are the effect and its interval, as the
 * coefficients' Effects view draws them.
 */
export function findingNumbers(finding, coefficients, fmt, pval) {
  const found = (finding.terms ?? []).map((term) => coefficients.find((c) => c.term === term)).filter(Boolean);
  if (finding.kind === "verdict") {
    return found
      .map((c) => {
        const span = termSpan(c.term);
        return `${c.label}: effect ${fmt(span * c.coefficient)} (${confidencePercent()} interval ${fmt(span * c.ci_low)} to ${fmt(span * c.ci_high)})`;
      })
      .join("; ");
  }
  return found
    .map((c) => {
      const tested = c.std_error !== null && c.std_error !== undefined;
      const interval = tested ? ` (${confidencePercent()} interval ${fmt(c.ci_low)} to ${fmt(c.ci_high)})` : "";
      const p = pval(c.p_value) ? `, p ${pval(c.p_value).startsWith("<") ? "" : "= "}${pval(c.p_value)}` : "";
      return `${c.label}: coefficient ${fmt(c.coefficient)}${interval}${p}`;
    })
    .join("; ");
}

/** A model's chosen terms as one text, whatever order they or their factors were ticked in. */
export const termsKey = (terms) => JSON.stringify(terms.map((term) => [...term].sort()).sort());

/**
 * What Learn says, after what the results say, of a model whose terms the search for a simpler one picked from
 * the results it is fitted to: every p-value and interval below it was computed as if the terms had been chosen
 * before the runs were made.
 */
export const PICKED_WORDS =
  "The terms of this model were picked from these same results, by the search for a simpler model, so its p-values and intervals look surer than they are: confirm the model with new runs.";

/** What a call to Python is answered with when the reader stopped it. */
export const STOPPED = "Stopped, as you asked: nothing was changed.";

/**
 * What the search for a simpler model found (``found``, as api_simpler_model gives it), in a sentence: the terms the
 * results support, the fitted terms left out, and any brought in. ``fmt`` writes a number as the tables do.
 */
export function simplerWords(found, fmt) {
  if (!found.kept.length) return "No term of the model stands out from the noise: the results support none of them.";
  if (!found.changed) return "The results support every term of the model as it is.";
  const without = found.dropped.length ? `, without ${listNames(found.dropped)}` : "";
  const more = found.added.length ? `, and with ${listNames(found.added)}` : "";
  return (
    `The results support ${listNames(found.kept)}${without}${more}. Adjusted R² would be ${fmt(found.adjusted_r_squared)}. ` +
    "Terms picked from the results look surer afterwards than they are: confirm them with new runs."
  );
}


/**
 * What a triangle's caption adds for a mixture with process variables, drawn at the settings the picture names and
 * the boxes under it choose: its color scale is the response's range over every setting
 * (bootstrap._range_over_process). The Cox directions name their settings on their axis.
 */
const PROCESS_COLORS = " The colors keep their meaning when you change a setting.";

/** How the caption of a response surface says which two factors it is drawn over. */
export const pairWords = (chosen, factors = []) =>
  factors.length === 2 ? "both factors" : chosen ? "the two factors you chose" : "the two factors with the largest main effects";

/**
 * Every chart of Learn, in the order the page draws them: its heading (``title``); what it shows and how to read
 * it (``caption``, a sentence or a function of the surface's two factors and what the page knows of them); the
 * glossary's entry for its heading (``glossary``); and its ``height`` when not the usual. A chart under "More
 * charts" is marked ``more``, and one shown in another's card, by a switch there, names that card as its ``view``:
 * tests/web/page/test_parity.py keeps those two kinds the charts bootstrap.MORE_CHARTS draws.
 */
export const CHARTS = {
  coefficients: { title: "Coefficients" },
  levels: {
    title: "The runs at each level",
    // Read when the chart is drawn, so the interval is named at the study's own level.
    get caption() {
      return (
        `Each dot is a run, and beside the dots is the level's average with its ${confidencePercent()} interval. The spread of the dots ` +
        "within a level is the noise a difference between the levels is judged against."
      );
    },
  },
  contour: {
    title: "Fitted response surface",
    glossary: "response-surface",
    /**
     * With limits on the settings the surface is grayed where a setting cannot be run, and when the
     * center of the ranges cannot be run, the others are held at a central setting that can (``held``,
     * in their own units). The two factors are named on the axes and in the boxes under the surface, so the
     * caption does not name them again. A study of two factors has no others to hold.
     */
    caption: (_, { shaded = false, held = [], factors = [], chosen = false } = {}) => {
      const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
      const others = held.length
        ? `, with ${listNames(held.map((h) => `${h.name} at ${inUnits(h.value, units[h.name])}`))}, since the center of ` +
          "the ranges cannot be run"
        : factors.length === 2
          ? ""
          : ", with the others at their center";
      const grey = shaded ? "; gray: settings outside your limits" : "";
      return `Drawn over ${pairWords(chosen, factors)}${others}${grey}.`;
    },
  },
  true_contour: {
    title: "True response surface",
    glossary: "true-process",
    caption: "The process the results were simulated from, on the same scale.",
  },
  ternary: {
    title: "Fitted response over the blends",
    /**
     * With the best blend found, a star marks it (``starred``). Of four components or more, the triangle is of three,
     * the others held (``blendHeld``, each name with its fraction): its corners are where one of the three takes all they share.
     */
    caption: (_, { starred = false, blendHeld = null, process = false } = {}) =>
      (blendHeld
        ? `Each point is a blend, colored by the fitted response, with ${heldWords(blendHeld)}; the other three share the ` +
          `rest, and each corner is where one of them takes all of it${starred ? ". The star is the best blend" : ""}.`
        : "Each corner is a pure component and each point a blend, colored by the fitted response, over the blends the " +
          `bounds allow; the white dots are the runs${process ? " made at the process settings it names" : ""}` +
          `${starred ? ", and the star the best blend" : ""}.`) + (process ? PROCESS_COLORS : ""),
  },
  true_ternary: {
    title: "True response over the blends",
    caption: "The process the results were simulated from, on the same scale.",
  },
  cox: {
    title: "Fitted response along each Cox direction",
    /** With the best blend found, the lines go through it and a star marks it (``starred``); else through the reference blend. */
    caption: (_, { starred = false } = {}) =>
      starred
        ? "Each line changes one component's fraction of the best blend while the others keep their proportions to each " +
          "other; the lines cross at the best blend, which the star marks."
        : "Each line changes one component's fraction of the reference blend, the centroid of the design's blends, while " +
          "the others keep their proportions to each other; the lines cross at the reference blend.",
  },
  residuals: {
    title: "Residuals against fitted values",
    glossary: "residuals",
    caption: "A curve or a funnel points to a missing term or a changing noise level.",
  },
  half_normal: {
    title: "Half-normal plot of the effects",
    glossary: "half-normal",
    caption: "Effects far above the line, past Lenth's margin of error, are likely real.",
  },
  // Under "More charts": what the factors do, then whether to trust the model.
  perturbation: {
    title: "Each factor's effect on the prediction",
    more: true,
    caption: (_, { banded = false } = {}) =>
      "Each line moves one factor from its low to its high setting with the others at their center. A steep line is a " +
      "factor that matters; a bent one has an optimum inside its range." +
      (banded ? " The band around a line is how well the model knows it: a wide band is a line that could lie elsewhere." : ""),
  },
  main_effects: {
    title: "Average result at each setting",
    more: true,
    caption: (_, { averaged = false, middle = false } = {}) =>
      "The average of the runs made at each setting of a factor, whatever the others were at: these are your results. " +
      "Each factor has a panel of its own, with its runs as grey points behind the averages." +
      (averaged
        ? " The bar at each is the model's interval for the mean at that setting, with the other factors averaged over " +
          "the runs: an average far outside its bar is one the model does not account for."
        : "") +
      (middle
        ? " A factor marked * has runs at its middle setting where the other factors' squares or interactions differ " +
          "from those at its ends: a bend in its line need not be its own."
        : ""),
  },
  interaction: {
    title: "Interaction of the two factors",
    more: true,
    caption: (pair) =>
      `One line for each setting of ${pair[0]}, over the settings of ${pair[1]}: averages of your results. Lines that ` +
      `are not parallel indicate that the effect of ${pair[1]} depends on ${pair[0]}.`,
  },
  normal_probability: {
    title: "Residuals against the normal distribution",
    more: true,
    caption:
      "Residuals that follow the line behave as random noise does. One far from the line is a run to look at again: " +
      "press it, and it is marked on every chart and in the run sheet.",
  },
  residuals_order: {
    title: "Residuals in the order the runs were made",
    unordered: "Residuals in the order of the table", // its title in a study whose order made is not known (chartTitle)
    more: true,
    caption: (_, { unordered = false } = {}) =>
      unordered
        ? "The order the runs of the table were made in is not known: a drift or a step along its rows need not be one in time."
        : "A drift or a step says something changed while the runs were made, which the model does not know of.",
  },
  prediction_variance: {
    title: "Where the predictions are least certain",
    more: true,
    caption:
      "The variance of a prediction, relative to the noise of one run, over the same two factors. It depends on where " +
      "the runs are, not on their results: predictions are firmest where it is lowest.",
  },
  // The fitted surface's other view, in its own card: a switch under the contours draws this in their place
  // (app.js surfaceSwitch), so it has no card of its own. Its title names its code in a notebook of the study.
  surface_3d: {
    title: "Fitted response surface, in three dimensions",
    view: "contour",
    caption: "The same surface, as a shape to turn: drag it.",
  },
  // A figure in three dimensions is small on a card two to a row: it takes a row of its own, after the cards that
  // share theirs, so that none of those stands beside a gap (#1242).
  cube: {
    title: "Predictions at the corners",
    more: true,
    wide: true,
    height: 420,
    caption: "The model's prediction at each combination of the low and high settings of three factors: drag to turn it.",
  },
};

/**
 * What a reader can do in Factorial, one to read while Python starts (app.js showFact), under the words "Did you
 * know that in Factorial you can:". So each opens with a verb, and is short enough to take in at a glance: FACT_WORDS
 * words at most, and FACT_CHARS characters, which is two rows on the narrowest phone in a wide font: the page keeps
 * that room before it knows the fact (style.css #fact-text), so a longer one would move it. A stage a fact names is
 * in square brackets, as in every sentence of the page (stageParts). About one
 * in three is of the app itself (where a study is kept, how it leaves); the rest are of designed experiments. They
 * are in the order a reader meets them, a visit each, the two kinds mixed.
 */
export const FACT_WORDS = 13;
export const FACT_CHARS = 70;
export const FACTS = [
  "Design a mixture, a recipe whose parts must add up to one.",
  "Say which settings cannot be run, and the design avoids them.",
  "Keep your data on your device: Python runs in this tab.",
  "See curvature while you screen, with a definitive screening design.",
  "Practice on made-up results before you spend a real run.",
  "Work with no network, after one visit.",
  "Give each part of a mixture a minimum and a maximum limit.",
  "Set a hard-to-change factor once per group of runs: a split-plot.",
  "See Python code that gives the same numbers, at every step.",
  "Choose the number of runs of a three-level OMARS screening design.",
  "Follow better results beyond your ranges: [Next] lists runs toward them.",
  "Come back later: every study is saved in this browser.",
  "Find which of many factors matter, in few runs, with Plackett-Burman.",
  "See, before any run, which effects your runs cannot separate.",
  "Take a study away as a workbook, notebook, report or link.",
  "Fit a D-, I- or A-optimal design to the runs you can afford.",
  "Group runs into blocks, such as days or batches.",
  "Send a whole study as a link that our server never sees.",
  "Map a curved response with central composite or Box-Behnken designs.",
  "Find settings that serve several responses best together, in [Learn].",
  "Work on a study together, encrypted so the server cannot read it.",
  "Explore a response of unknown shape with a space-filling design.",
  "Use a category, such as a supplier, as a factor.",
  "Start small, then add runs: each step says what you learn.",
  "Run your own copy: Factorial is open source.",
];

/**
 * The fact a visit shows: each of FACTS in turn, then the first again. ``seen`` is how many visits showed one in
 * this browser, as the page keeps it; anything that is no such count (nothing kept yet, or a browser that keeps
 * nothing) is none, and shows the first.
 */
export function factFor(seen) {
  const count = Number(seen);
  return FACTS[Number.isInteger(count) && count > 0 ? count % FACTS.length : 0];
}

/**
 * The walkthrough of the worked example, for a reader new to designed experiments: a note for each stage, in the
 * stages' order. ``why`` says what the stage is for, in the example's own terms, and ``look`` what to look at
 * there. The page shows the note of the stage on show while the walkthrough is on (app.js renderTour).
 */
export const TOUR = [
  {
    phase: "plan",
    stage: "Design",
    why:
      "A reactor makes a product, and the aim is the highest yield. Three settings might change it: temperature, " +
      "pressure and flow. Changing one at a time takes more runs and cannot show how the settings act together, so " +
      "the runs are planned to change all three at once.",
    look: "Look at the question, each factor's range (how far you are willing to move it), and the design: 15 runs.",
  },
  {
    phase: "run",
    stage: "Run",
    why:
      "Each row is one run to make on the plant, at exactly these settings. The order is random, so that a drift " +
      "over the day, such as a warming room or a tiring operator, is not taken for the effect of a setting.",
    look: "Look at the run sheet and its results. Here they are simulated; in your own study you type them in.",
  },
  {
    phase: "learn",
    stage: "Learn",
    why:
      "A model is fitted to the 15 results: an equation that gives the yield at any settings inside the ranges, " +
      "also at settings that were never run. It says which settings matter, by how much, and how sure that is.",
    look: "Look at the answer first: where to run, and the yield to expect there, with its interval. Then at what each factor does.",
  },
  {
    phase: "next",
    stage: "Next",
    why:
      "One experiment seldom ends the search. Here the best settings are at the edge of the ranges, at the highest " +
      "temperature and the lowest pressure, so better settings may lie further that way.",
    look: "Look at what the results call for: a few runs along the path where the yield rises fastest, or a new study with the ranges moved.",
  },
];

/**
 * "Why this step?", over each stage of a study of the reader's own: what TOUR says of the worked example, said of any
 * study, by stage. ``why`` says what the stage is for, and ``how`` what to do there. Each holds for a study made
 * here and for one read from a table the reader has.
 */
export const WHY = {
  plan: {
    why:
      "A study starts from a question: what you measure, and the factors, the settings that might change it. " +
      "Changing one factor at a time takes more runs and cannot show how the factors act together, so the runs are " +
      "planned to change all of them at once.",
    how: "Name what you measure, then each factor and how far you are willing to move it. Then choose a design: each says how many runs it takes and what it can tell you.",
  },
  run: {
    why:
      "Each row is one run: the settings to set, and the result measured there. A design's runs are put in a random " +
      "order, so that a drift over the day, such as a warming room or a tiring operator, is not taken for the effect " +
      "of a factor.",
    how: "Make the runs in the order shown, and type each result in as you get it.",
  },
  learn: {
    why:
      "A model is fitted to your results: an equation that gives the result at any settings inside the ranges, also " +
      "at settings you never ran. It says which factors matter, by how much, and how sure that is.",
    how: "Read the answer first, at the top. Then look at what each factor does, and at the charts under it.",
  },
  next: {
    why:
      "One experiment seldom ends the search. The best settings may lie outside the ranges you tried, or the results " +
      "may leave a question that a few more runs can settle.",
    how: "Look at what your results call for: confirm the best settings with a run, move toward better ones, or stop.",
  },
};

/**
 * Whether the order a study's runs were made in is not known, as its import said (bootstrap.ORDER_UNKNOWN). Only
 * runs as given can say so: a design the page made has its order, whatever a link or a file says.
 */
export const orderUnknown = (spec) => spec?.design_type === GIVEN && spec.options?.order_unknown === true;

/** A chart's heading in the study of ``spec``: one that names the order made does not where that is not known. */
export const chartTitle = (key, spec) => (orderUnknown(spec) && CHARTS[key].unordered) || CHARTS[key].title;

/** Each chart's heading, and what each shows and how to read it: read from CHARTS. */
export const TITLES = Object.fromEntries(Object.entries(CHARTS).map(([key, chart]) => [key, chart.title]));
export const CAPTIONS = Object.fromEntries(
  Object.entries(CHARTS)
    .filter(([, chart]) => chart.caption)
    .map(([key, chart]) => [key, chart.caption]),
);

/** The charts under "More charts", in their order. */
export const MORE_CHARTS = Object.keys(CHARTS).filter((key) => CHARTS[key].more);

/** The height of a chart on a row of its own (``wide``) in a room wider than a phone's: its scene as tall as that. */
const WIDE_HEIGHT = 540;

/** A chart's height on the page, in pixels, in a room ``width`` wide: a wide one is taller where the room is wide. */
export const chartHeight = (key, width = 0) =>
  CHARTS[key]?.wide && width > 600 ? WIDE_HEIGHT : (CHARTS[key]?.height ?? 340);

/** The most times each run of a design is made: bootstrap.MAX_REPLICATES. */
export const MAX_REPLICATES = 10;

/** The most runs at each level of a design in one factor, which are its replicates: bootstrap.MAX_LEVEL_RUNS. */
export const MAX_LEVEL_RUNS = 50;

/**
 * The tests of the difference between one factor's two levels, as the comparison lists them: each test's name, the
 * glossary entry that says what it is, and what it assumes, a few words for the table.
 */
export const COMPARISON_TESTS = {
  pooled: { name: "t-test", key: "pooled-t", how: "one variance for both levels" },
  welch: { name: "Welch's t-test", key: "welch-t", how: "each level's own variance" },
  randomization: { name: "Randomization test", key: "randomization-test", how: "every split of the runs" },
  rank_sum: { name: "Rank-sum test", key: "rank-sum", how: "the order of the results" },
};

/**
 * The tests of the difference between one factor's two levels run in pairs, a block of two runs, one at each level:
 * each test's name, its glossary entry and what it rests on, as for ``COMPARISON_TESTS``.
 */
export const PAIRED_TESTS = {
  paired: { name: "Paired t-test", key: "paired-t", how: "the difference within each pair" },
  sign_flip: { name: "Randomization test", key: "randomization-test", how: "every swap within the pairs" },
  signed_rank: { name: "Signed-rank test", key: "signed-rank", how: "the order of the differences" },
};

/**
 * A study of one factor's two levels in a sentence: how far apart their averages are and which way, and whether the
 * interval for the difference at the study's level, from the t-test with one variance for both levels (the model's own), holds zero.
 * Runs in pairs (``difference.paired``, the number of pairs) are compared within each pair, by the paired t-test.
 * ``words`` are the response's name and units and the factor's units; null without a difference to say.
 */
export function comparisonSentence(comparison, { response, units = "", factorUnits = "" }) {
  const d = comparison?.difference;
  const pooled = d?.tests.find((t) => t.test === (d.paired ? "paired" : "pooled"));
  if (!pooled || pooled.ci_low === null || pooled.ci_high === null) return null;
  const num = (x) => marked(String(Number(Number(x).toPrecision(4))));
  const after = (u) => (!u ? "" : u === "%" ? "%" : ` ${u}`); // no space before a percent sign
  const at = (level) => `${level}${after(factorUnits)}`;
  const size = `${num(Math.abs(d.estimate))}${after(units)}`;
  const way = d.estimate < 0 ? "lower" : "higher";
  const interval = `${num(pooled.ci_low)} to ${num(pooled.ci_high)}`;
  const verdict =
    pooled.ci_low <= 0 && pooled.ci_high >= 0
      ? `holds zero, so these runs do not show that ${at(d.to)} and ${at(d.from)} differ by more than their noise`
      : `lies ${pooled.ci_low > 0 ? "above" : "below"} zero, so the difference is larger than the noise in these runs`;
  const lead = d.paired
    ? `Within the ${d.paired} pairs, ${response} is on average ${size} ${way} at ${at(d.to)} than at ${at(d.from)}.`
    : `On average, ${response} is ${size} ${way} at ${at(d.to)} than at ${at(d.from)}.`;
  return `${lead} The ${confidencePercent()} interval for the difference, ${interval}, ${verdict}.`;
}

/** How many ways a difference is tested, as the heading over its tests says it. */
export const testedWays = (n) => `tested ${["no", "one", "two", "three", "four"][n]} way${n === 1 ? "" : "s"}`;

/** Said of levels whose runs agree exactly, over the tests that stand. */
export const RANKS_ALONE =
  "These runs agree exactly at each level, so there is no noise for a t-test or an analysis of variance. The tests below need none: they count orders and ranks.";

/** What the Kruskal-Wallis test says where it stands alone: the levels' runs agree, so no analysis of variance is made. */
export function ranksSentence(several) {
  const check = several.checks.find((one) => one.test === "kruskal_wallis");
  if (!check) return null;
  return `The Kruskal-Wallis test, which ranks the results, ${check.p_value < significance() ? "finds" : "does not show"} that the levels differ.`;
}

/**
 * What a comparison of three levels or more says (``comparison.several``), in a sentence: whether the one-way analysis
 * of variance finds that the levels' averages differ by more than the noise in the runs, at the study's level. Null while
 * the runs leave no degree of freedom for the noise.
 */
export function severalSentence(comparison, { response }) {
  const test = comparison?.several?.test;
  if (!test) return null;
  const k = comparison.levels.length;
  const value = test.p_value < 0.0001 ? "below 0.0001" : `of ${pval(test.p_value)}`;
  const p = `the one-way analysis of variance gives a p-value ${value}`;
  return test.p_value < significance()
    ? `The averages of ${response} at the ${k} levels differ by more than the noise in these runs: ${p}. Tukey's ` +
        "intervals below say which pairs differ."
    : `These runs do not show that the averages of ${response} at the ${k} levels differ by more than their noise: ${p}.`;
}

/**
 * The checks of what the one-way analysis of variance assumes, as a comparison of three levels or more lists them
 * (``several.checks``): each check's name, its glossary entry and what it reads, as for ``COMPARISON_TESTS``.
 */
export const LEVEL_CHECKS = {
  bartlett: { name: "Bartlett's test", key: "bartlett", how: "whether each level's runs spread alike" },
  kruskal_wallis: { name: "Kruskal-Wallis test", key: "kruskal-wallis", how: "the order of the results" },
};

/**
 * What each check of a comparison of three levels or more means for its one-way analysis of variance, a sentence a
 * check, at the study's level: whether the levels' runs spread alike, as the noise pooled from them all takes them to,
 * and whether the ranks of the results, which assume no normal noise, say what the averages say. A sentence says
 * when Bartlett's test is left out. No sentence without a comparison of three levels or more.
 */
export function checkSentences(comparison) {
  const several = comparison?.several;
  if (!several?.checks) return [];
  const found = Object.fromEntries(several.checks.map((check) => [check.test, check.p_value < significance()]));
  const sentences = [];
  if (!("bartlett" in found)) {
    sentences.push("Bartlett's test needs two runs or more at each level, and results at each level that are not all alike.");
  } else {
    const pooled = "the one-way analysis of variance, Tukey's intervals and Dunnett's intervals";
    sentences.push(
      found.bartlett
        ? `Bartlett's test finds that the runs at some levels spread more than at others: ${pooled} pool one noise ` +
            "from every level, so their p-values and intervals are approximate here."
        : "Bartlett's test does not show that the runs at some levels spread more than at others, so these runs are " +
            `consistent with the one noise that ${pooled} pool from every level.`,
    );
  }
  if (!("kruskal_wallis" in found)) return sentences;
  const lead = "The Kruskal-Wallis test, which ranks the results and so does not assume normal noise,";
  const anova = "the one-way analysis of variance";
  const said = {
    "true,true": "also finds that the levels differ.",
    "true,false":
      `finds that the levels differ, though ${anova} does not, as can happen when one result far from the ` +
      "others widens the noise more than it moves the ranks.",
    "false,true":
      `does not show that the levels differ, though ${anova} does: the ranks keep the order of the results, not ` +
      "how far apart they are.",
    "false,false": `does not show that the levels differ, nor does ${anova}.`,
  };
  sentences.push(`${lead} ${said[`${found.kruskal_wallis},${several.test.p_value < significance()}`]}`);
  return sentences;
}

// ---------------------------------------------------------------- the readings repeated at a setting
/** Taguchi's signal-to-noise ratios in words, by the names bootstrap.SN_KINDS gives each goal's. */
export const SN_WORDS = { larger: "larger is better", smaller: "smaller is better", nominal: "nominal is best" };

/**
 * What the readings repeated at each setting say (the analysis's ``spread``), in sentences: which factor moves the
 * spread most, and at which level the spread is smallest; the level of each factor with the highest signal-to-noise
 * ratio, as Taguchi's first step sets them, the factor that moves the ratio most first; for a target, the adjustment
 * factor his second step moves the mean with; and the runs left out. ``factorUnits`` gives each factor's units.
 */
export function spreadSentences(spread, { response, units = "", factorUnits = {} }) {
  const num = (x) => marked(String(Number(Number(x).toPrecision(3))));
  const after = (u) => (!u ? "" : u === "%" ? "%" : ` ${u}`); // no space before a percent sign
  const at = (f, level) => `${f.name} at ${level}${after(factorUnits[f.name])}`;
  const lines = [];
  const spreads = spread.factors.find((f) => f.rank.ln_std_dev === 1 && f.best.ln_std_dev !== undefined);
  if (spreads) {
    const each = listNames(spreads.levels.map((l) => `${num(l.ln_std_dev)} at ${l.level}${after(factorUnits[spreads.name])}`));
    lines.push(
      `${spreads.name} moves the spread of ${response} most, its ln s ${each}: the spread is smallest with ` +
        `${at(spreads, spreads.best.ln_std_dev)}.`,
    );
  }
  const ratio = spread.factors.filter((f) => f.best.sn !== undefined).sort((a, b) => a.rank.sn - b.rank.sn);
  if (spread.kind && ratio.length) {
    lines.push(
      `The signal-to-noise ratio (${SN_WORDS[spread.kind]}) is highest with ${listNames(ratio.map((f) => at(f, f.best.sn)))}` +
        `${ratio.length > 1 ? ", the factor that moves it most first" : ""}.`,
    );
  }
  const adjusts = spread.factors.find((f) => f.name === spread.adjustment);
  if (adjusts) {
    lines.push(
      `To move the mean to the target, ${adjusts.name} is the adjustment factor: it moves the mean most for its ` +
        `effect on the spread, by ${num(adjusts.delta.mean)}${after(units)} over its levels and ln s by ` +
        `${num(adjusts.delta.ln_std_dev)}.`,
    );
  }
  const out = spread.left_out;
  if (out.length) {
    lines.push(`${out.length === 1 ? "Run" : "Runs"} ${listNames(out.map(String))}, read once at ${out.length === 1 ? "its setting, is" : "their settings, are"} left out.`);
  }
  return lines;
}

// ---------------------------------------------------------------- results pasted from a spreadsheet
/** The headings, in lower case, a pasted column of run numbers may have: the run sheet's own, and the usual others. */
export const RUN_HEADINGS = ["run order", "run", "run number", "run no.", "run #"];

/** A block of cells as a spreadsheet copies it: a line a row, its cells split by tabs; a trailing blank line dropped. */
export function pastedCells(text) {
  const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
  while (lines.length && lines.at(-1) === "") lines.pop(); // a line of tabs is a row of blank cells, and stays
  return lines.map((line) => line.split("\t").map((cell) => cell.trim()));
}

/**
 * A pasted cell as a result: null for a blank, a number however a spreadsheet writes it (2.5 or 2,5, with a hyphen
 * or a minus sign, with spaces between its thousands), and undefined for text that is no number.
 */
export function pastedNumber(cell) {
  const text = String(cell).replace(/[\s  ]/g, "").replace(/−/g, "-");
  if (text === "") return null;
  const decimal = !text.includes(".") && text.split(",").length === 2 ? text.replace(",", ".") : text;
  const value = Number(decimal);
  return Number.isFinite(value) ? value : undefined;
}

/** The words a pass and fail result is typed as when each run tests one unit, with the number each stands for. */
const PASS_FAIL_WORDS = { pass: 1, fail: 0 };

/** A whole number as typed, its thousands marked by commas or not: "18", "99,000". As bootstrap.WHOLE. */
const WHOLE = String.raw`\d{1,3}(?:,\d{3})+|\d+`;
const wholeOf = (text) => Number(text.replaceAll(",", ""));

/** How many of its units a pass and fail result says passed, written as a spreadsheet would: "18 of 20" or "18/20". */
const OUT_OF = new RegExp(`^(${WHOLE})\\s*(?:of|/)\\s*(${WHOLE})$`);

/** How many units each run of a pass and fail response tests; none for another kind, which has no top. */
const unitsTested = (info) => (info?.kind === "pass_fail" ? (info.trials ?? 1) : null);

/**
 * A result typed or pasted for a response, by its description (describeResponse): ``{value}``, null for a blank, or
 * ``{problem}``, the words "takes ..." saying what the box takes. A measured amount takes any number. A pass and fail
 * result is how many of the units a run tests passed: pass or fail when it tests one, else a whole number up to the
 * number tested, or "18 of 20" with that number. A count takes a whole number of 0 or more.
 */
export function readResult(text, info = {}) {
  const said = String(text).trim().toLowerCase();
  if (said === "") return { value: null };
  if (!info.kind) {
    const value = pastedNumber(said);
    return value === undefined ? { problem: "takes a number" } : { value };
  }
  const tested = unitsTested(info);
  const [, passed, of] = said.match(OUT_OF) ?? [];
  const value =
    tested === 1 && Object.hasOwn(PASS_FAIL_WORDS, said)
      ? PASS_FAIL_WORDS[said]
      : tested !== null && passed !== undefined && wholeOf(of) === tested
        ? wholeOf(passed)
        : new RegExp(`^(?:${WHOLE})$`).test(said)
          ? wholeOf(said)
          : pastedNumber(said);
  if (Number.isInteger(value) && value >= 0 && (tested === null || value <= tested)) return { value };
  if (tested === null) return { problem: "takes a whole number of 0 or more" };
  return { problem: tested === 1 ? "takes pass or fail, or 1 or 0" : `takes how many of the ${tested} units tested passed, from 0 to ${tested}` };
}

/** A response's result as its run sheet box shows it: pass or fail when each run tests one unit; "" for none. */
export function shownResult(value, info = {}) {
  if (value === null || value === undefined) return "";
  if (unitsTested(info) === 1 && (value === 0 || value === 1)) return value ? "pass" : "fail";
  return String(value);
}

/** What a response's run sheet column says of its results, under its name: its units, or what a pass and fail result counts. */
export function resultUnits(info = {}) {
  const tested = unitsTested(info);
  if (tested === null) return info.units ?? "";
  return tested === 1 ? "pass or fail" : `of ${tested.toLocaleString("en-GB")}`;
}

/** Whether a pasted cell reads as a result of some kind, so a first line of them is not taken for headings. */
const resultLike = (cell) => pastedNumber(cell) !== undefined || /^(pass|fail)$/i.test(cell) || OUT_OF.test(cell.toLowerCase());

/** A heading as it names a column, in lower case and without the units after it: "Yield (%)" names yield. */
const headingKey = (text) => text.replace(/\s*[([].*$/, "").trim().toLowerCase();

/**
 * Where each line of a pasted block goes when its rows are matched by run number: the row index of each line's
 * run (``at`` the column holding them), or a problem: a run the sheet does not have, or one given twice.
 */
function rowsByRun(lines, at, sheet, first) {
  const rowOf = new Map(sheet.runs.map((run, i) => [run, i]));
  const seen = new Set();
  const rows = [];
  for (const [j, line] of lines.entries()) {
    const run = pastedNumber(line[at] ?? "");
    const where = `Line ${first + j} of what you pasted`;
    if (!rowOf.has(run)) return { problem: `${where} is for run ${line[at] || "(none)"}, which the run sheet does not have.` };
    if (seen.has(run)) return { problem: `${where} is for run ${run} again.` };
    seen.add(run);
    rows.push(rowOf.get(run));
  }
  return { rows };
}

/** The rows a pasted block of ``count`` lines fills in place: down the sheet as it is shown, from the row pasted into. */
function rowsInPlace(count, sheet, at) {
  const start = sheet.order.indexOf(at.index);
  if (start + count > sheet.order.length) {
    const room = sheet.order.length - start;
    return { problem: `You pasted ${count} lines, and the run sheet shows ${room} runs from the one pasted into down.` };
  }
  return { rows: sheet.order.slice(start, start + count) };
}

/** The response columns a pasted block of ``width`` columns of results fills: from the one pasted into, across. */
function columnsInPlace(width, sheet, at) {
  const names = sheet.names.slice(sheet.names.indexOf(at.name));
  if (width > names.length) {
    const from = sheet.labels[at.name] ?? at.name;
    return { problem: `You pasted ${width} columns of results, and the run sheet has ${names.length} from ${from} on.` };
  }
  return { names: names.slice(0, width) };
}

/**
 * How a pasted block maps onto the run sheet: the row and the response column of each of its cells, or a problem.
 * A first line of headings names the columns: the one headed Run order (or Run) matches each line to its run, and
 * each one headed by a response's name or column holds its results, the others (the factors', say) passed over;
 * without a Run order column the lines go in place. With no headings, a first column of run numbers, each on the
 * sheet once, matches the lines to their runs; else the block goes in place.
 */
function pastedPlan(cells, sheet, at) {
  const heading = cells[0].some((cell) => cell !== "" && !resultLike(cell));
  if (heading) {
    const [head, ...lines] = cells;
    const label = (name) => (sheet.labels[name] ?? name).toLowerCase();
    const names = head.map((h) => sheet.names.find((name) => [name.toLowerCase(), label(name)].includes(headingKey(h))) ?? null);
    if (!names.some(Boolean)) {
      const wanted = listNames(sheet.names.map((name) => sheet.labels[name] ?? name));
      return { problem: `No heading of what you pasted names a response of the run sheet: ${wanted}.` };
    }
    const runAt = head.findIndex((h) => RUN_HEADINGS.includes(headingKey(h)));
    const rows = runAt >= 0 ? rowsByRun(lines, runAt, sheet, 2) : rowsInPlace(lines.length, sheet, at);
    const how = runAt >= 0 ? "matched to the runs by the Run order column" : null;
    return rows.problem ? rows : { lines, first: 2, rows: rows.rows, names, how };
  }
  const width = Math.max(...cells.map((line) => line.length));
  const byRun = width >= 2 ? rowsByRun(cells, 0, sheet, 1) : { problem: "one column" };
  if (!byRun.problem) {
    const columns = columnsInPlace(width - 1, sheet, at);
    if (columns.problem) return columns;
    const how = "matched to the runs by the run numbers in the first column";
    return { lines: cells, first: 1, rows: byRun.rows, names: [null, ...columns.names], how };
  }
  const rows = rowsInPlace(cells.length, sheet, at);
  const columns = columnsInPlace(width, sheet, at);
  return rows.problem ? rows : columns.problem ? columns : { lines: cells, first: 1, rows: rows.rows, names: columns.names, how: null };
}

/**
 * Where the results of a block pasted into the run sheet go, as a spreadsheet copies it (see pastedPlan). ``sheet``
 * is {runs, order, names, labels, infos}: each row's run number, the row indices in the order the sheet shows them,
 * the response columns, each response's name as the reader gave it, and its description, which says the kind of
 * result each cell is read as (readResult). ``at`` is the box pasted into, {index, name}.
 * Returns {values: [{index, name, value}], said}, or {problem} for a block that does not fit, of which nothing is
 * pasted. A blank cell leaves the result there as it is.
 */
export function placePasted(cells, sheet, at) {
  if (!cells.length) return { values: [], said: "Nothing to paste: every cell was blank." };
  const plan = pastedPlan(cells, sheet, at);
  if (plan.problem) return { problem: `${plan.problem} Nothing was pasted.` };
  const values = [];
  for (const [j, line] of plan.lines.entries()) {
    for (const [c, name] of plan.names.entries()) {
      if (!name) continue;
      const info = sheet.infos?.[name] ?? {};
      const { value, problem } = readResult(line[c] ?? "", info);
      if (problem) {
        const why = info.kind ? `: ${sheet.labels[name] ?? name} ${problem}` : ", which is not a number";
        return { problem: `Line ${plan.first + j} of what you pasted holds "${line[c]}"${why}. Nothing was pasted.` };
      }
      if (value !== null) values.push({ index: plan.rows[j], name, value });
    }
  }
  const touched = sheet.names.filter((name) => values.some((v) => v.name === name)).map((name) => sheet.labels[name] ?? name);
  const how = plan.how ?? `down the run sheet from run ${sheet.runs[at.index]}`;
  const said = values.length
    ? `Pasted ${values.length} result${values.length === 1 ? "" : "s"} of ${listNames(touched)}, ${how}.`
    : "Nothing to paste: every cell was blank.";
  return { values, said };
}

// ---------------------------------------------------------------- curves pasted from a spreadsheet
/**
 * Curves pasted from a spreadsheet: a first row holding the points along the curve (the times, say), each heading
 * its column, then a row for each run. A column headed by a run number's heading ("Run order", as the workbook's
 * Curves sheet has) sends each row to its run, so rows can come in any order; without one, the rows are the runs in
 * the run sheet's order, from the first. Other headings, such as "Std order", are left out. ``runs`` holds the run
 * sheet's run numbers in its order, and ``most`` the most points a curve holds.
 *
 * Returns ``{points, curves}``, with a curve per run of the sheet (null for a run no row gives, or whose row is
 * blank; null for a blank cell), or ``{problem}``, a sentence saying what is wrong.
 */
export function pastedCurves(text, runs, most) {
  const lines = pastedCells(text).filter((line) => line.some((cell) => cell !== ""));
  if (lines.length < 2) return { problem: "Paste a first row of the points along the curve, then a row for each run." };
  const [head, ...body] = lines;
  const at = head.flatMap((cell, j) => (typeof pastedNumber(cell) === "number" ? [j] : []));
  const points = at.map((j) => pastedNumber(head[j]));
  if (points.length < 3 || points.some((p, i) => i > 0 && p <= points[i - 1])) {
    return { problem: "The first row needs 3 or more points along the curve, each after the one before." };
  }
  if (points.length > most) return { problem: `A curve is read at ${most} points at most; this one has ${points.length}.` };
  const byRun = head.findIndex((cell) => RUN_HEADINGS.includes(headingKey(cell)));
  if (byRun < 0 && body.length > runs.length) return { problem: `There are ${body.length} rows of curves for ${runs.length} runs.` };
  const curves = runs.map(() => null);
  for (const [i, line] of body.entries()) {
    const row = byRun < 0 ? i : runs.indexOf(pastedNumber(line[byRun] ?? ""));
    if (row < 0) return { problem: `Row ${i + 2} is for run ${line[byRun]}, which the run sheet does not have.` };
    if (curves[row]) return { problem: `Run ${runs[row]} has two rows of curves.` };
    const values = at.map((j) => pastedNumber(line[j] ?? ""));
    if (values.includes(undefined)) return { problem: `Row ${i + 2} holds text where a number goes.` };
    curves[row] = values.every((v) => v === null) ? null : values;
  }
  return { points, curves };
}

/**
 * A target curve pasted as the runs' curves are (pastedCurves): the row of points along it, then the row of the
 * values wanted, at the ``points`` the runs' curves are read at. Returns ``{values}``, null at a point left free,
 * or ``{problem}``.
 */
export function pastedTarget(text, points, most) {
  if (pastedCells(text).filter((line) => line.some((cell) => cell !== "")).length < 2) {
    return { problem: "Paste the row of points along the curve, then the row of values you want." };
  }
  const pasted = pastedCurves(text, [1], most);
  if (pasted.problem) return pasted;
  const near = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));
  if (pasted.points.length !== points.length || !pasted.points.every((p, i) => near(p, points[i]))) {
    return { problem: "The target's points are not the ones the runs' curves are read at: copy that row from the curves." };
  }
  return { values: pasted.curves[0] };
}

/** What the curve chart's caption says: what the model follows, from how many runs, and what each band holds. */
export function curveSaid(fit) {
  const shapes = fit.components.filter((c) => c.kept).length;
  return (
    `From ${fit.runs} runs' curves, the model follows ${shapes === 1 ? "one shape" : `${shapes} shapes`} in how they differ. ` +
    `The shaded band holds the mean curve at these settings at each point ${confidencePercent()} of the time; the dashed lines hold the whole of it.`
  );
}

/** What Run says of a study's curves: how many runs have theirs, and how many points along the curve each is read at. */
export function curvesSaid(curve, curves) {
  const read = curves.filter(Boolean).length;
  const along = curve.argument.label ? ` along ${curve.argument.label}` : "";
  return `Curves for ${read} of ${curves.length} runs, each read at ${curve.argument.values.length} points${along}.`;
}

// ---------------------------------------------------------------- limits on the settings
/** The most limits a study can have on its settings; mirrors bootstrap.MAX_CONSTRAINTS. */
export const MAX_CONSTRAINTS = 8;

/** The most characters of a limit's note, which the page shows beside it and never reads; mirrors bootstrap.NOTE_LENGTH. */
export const NOTE_LENGTH = 80;

/** The longest limit Python reads; mirrors process_improve.experiments.designs_constrained.MAX_EXPRESSION_LENGTH. */
export const EXPRESSION_LENGTH = 500;

/** The designs that keep every run inside limits on the settings; mirrors bootstrap.REGION_DESIGNS. */
export const REGION_DESIGNS = ["d_optimal", "i_optimal", "a_optimal"];

/** The most coefficients of the model an optimal design is made for; mirrors bootstrap.MAX_OPTIMAL_TERMS. */
export const MAX_OPTIMAL_TERMS = 91;

/** The seconds a search takes in a browser, at most, for each coefficient and each factor; mirrors bootstrap.SEARCH_SECONDS. */
export const SEARCH_SECONDS = { d_optimal: 0.016, i_optimal: 0.07, a_optimal: 0.06 };

/** A search expected to take this many seconds or more is the reader's to start; mirrors bootstrap.SLOW_SEARCH. */
export const SLOW_SEARCH = 5;

/**
 * The seconds a design's search is expected to take, at most: 0 for a design not searched for
 * (bootstrap._search_seconds). ``pace`` is how many times slower than the rates this device searches (#1298).
 */
export const searchSeconds = (designType, k, model, pace = 1) =>
  (SEARCH_SECONDS[designType] ?? 0) * nTerms(k, model) * k * pace;

/** The most a pace is taken to be; mirrors bootstrap.MAX_PACE. */
export const MAX_PACE = 100;

/**
 * The pace of this device after a comparison's reply: how many times slower than the rates of SEARCH_SECONDS it
 * searched, at least 1, as the rates are the most a search took. ``measured`` is the reply's, null when it timed none.
 */
export const paceAfter = (pace, measured) => (measured ? Math.min(MAX_PACE, Math.max(1, measured)) : pace);

/** A wait in words, as roughly as it is known: to 10 seconds under 45, and to half a minute from there. */
export function waitWords(seconds) {
  if (seconds < 45) return `about ${Math.max(10, Math.round(seconds / 10) * 10)} seconds`;
  const minutes = Math.round(seconds / 30) / 2;
  return minutes === 1 ? "about a minute" : `about ${minutes} minutes`;
}

/**
 * What a reader may type or paste in a limit for an operator, and the operator a limit is written with;
 * mirrors bootstrap._SYMBOLS: the signs for at most, at least and not equal, the minus sign and the en
 * dash, the multiplication sign and the middle dot, the division sign, and ^ for a power, as a
 * spreadsheet writes it.
 */
export const LIMIT_SYMBOLS = {
  "≤": "<=",
  "≥": ">=",
  "≠": "!=",
  "−": "-",
  "–": "-",
  "×": "*",
  "·": "*",
  "÷": "/",
  "^": "**",
};

/**
 * A limit's text in tokens, as Python reads it: a number (so the e of 1e5 is no name), a name, a
 * run of spaces, or any other character. A name followed by "(" is a function's, such as sqrt.
 */
const TOKEN =
  /(0[xXoObB][\dA-Fa-f_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?[jJ]?)|([\p{ID_Start}_][\p{ID_Continue}]*)|(\s+)|([^])/gu;

function limitTokens(text) {
  const tokens = [...String(text).matchAll(TOKEN)].map(([whole, number, name, space]) => ({
    text: whole,
    kind: number ? "number" : name ? "name" : space ? "space" : "other",
  }));
  for (const [i, token] of tokens.entries()) {
    const next = tokens.slice(i + 1).find((t) => t.kind !== "space");
    token.called = token.kind === "name" && next?.text === "(";
  }
  return tokens;
}

/**
 * A limit with each factor's name replaced by its place in the brief (#0, #1, ...), spaces dropped and
 * typed signs read as the operators they stand for: what keys a run sheet to the limits it was made
 * with. Renaming a factor leaves it as it was; changing a limit, or the order of the factors, does not.
 */
export function positional(expression, names) {
  const read = Object.entries(LIMIT_SYMBOLS).reduce((text, [sign, op]) => text.replaceAll(sign, op), String(expression));
  return limitTokens(read)
    .filter((t) => t.kind !== "space")
    .map((t) => (t.kind === "name" && !t.called && names.includes(t.text) ? `#${names.indexOf(t.text)}` : t.text))
    .join("");
}

/**
 * A limit with its factors renamed as ``names`` maps them (old name to new), all at once, so a swap
 * works; a function's name, such as sqrt, and the spacing typed are left as they were.
 */
export const renameLimit = (expression, names) =>
  limitTokens(expression)
    .map((t) => (t.kind === "name" && !t.called && Object.hasOwn(names, t.text) ? names[t.text] : t.text))
    .join("");

/** A straight limit written from its left side and its bounds, as a bound box rebuilds it; null for an open side. */
export function withBounds(lhs, low, high) {
  if (low !== null && high !== null) return `${low} <= ${lhs} <= ${high}`;
  if (high !== null) return `${lhs} <= ${high}`;
  return `${lhs} >= ${low}`;
}

/**
 * Text with ``piece`` put in place of the selection from ``start`` to ``end``, set apart by a space from
 * a name, a number or a bracket beside it, so a name tapped in after another does not join it; and where
 * the caret goes after it.
 */
export function insertAt(text, start, end, piece) {
  const before = text.slice(0, start);
  const after = text.slice(end);
  const lead = /[\p{ID_Continue})]$/u.test(before) ? " " : "";
  const trail = /^[\p{ID_Continue}(]/u.test(after) ? " " : "";
  const placed = `${lead}${piece}${trail}`;
  return { text: `${before}${placed}${after}`, caret: start + lead.length + piece.length };
}

/**
 * A percent to ``digits`` decimals, a half to the even neighbor. Rounding a half up writes an eighth and
 * the seven eighths it leaves as 13% and 88%; to the even neighbor they are 12% and 88%, so a fraction and
 * what it leaves always sum to 100%.
 */
function evenPercent(percent, digits) {
  const scaled = percent * 10 ** digits;
  const below = Math.floor(scaled);
  const half = Math.abs(scaled - below - 0.5) < 1e-6;
  return (half ? below + (below % 2) : Math.round(scaled)) / 10 ** digits;
}

/**
 * A fraction of the factors' ranges as the page writes it: a whole percent, a tenth within 1% of none or of
 * all, and never a false 0% or 100%. A fraction and what it leaves sum to 100%, so a lone limit's "rules out"
 * agrees with the "leave" written beside it.
 */
export function fractionText(fraction) {
  if (fraction <= 0) return "none";
  if (fraction < 0.001) return "less than 0.1%";
  if (fraction > 0.999 && fraction < 1) return "more than 99.9%";
  const digits = fraction < 0.01 || (fraction > 0.99 && fraction < 1) ? 1 : 0;
  return `${marked(evenPercent(100 * fraction, digits).toFixed(digits))}%`;
}

/**
 * What one limit does over the factors' ranges, as the panel says it under the limit: the fraction it rules
 * out and how many corners of the ranges, from api_limits' description of it. "" for a limit that cannot be
 * read, which says its problem instead.
 */
/**
 * A limit that holds at one level of a categorical factor, as Python reads it: "when ``factor`` is ``level``,
 * ``numeric`` is at most (or at least) ``value``" is written as the settings never run, those at that level
 * beyond the value.
 */
export function levelLimit(factor, level, numeric, side, value) {
  const quoted = `'${String(level).replaceAll("\\", "\\\\").replaceAll("'", "\\'")}'`;
  return `not (${factor} == ${quoted} and ${numeric} ${side === "least" ? "<" : ">"} ${value})`;
}

/**
 * What the next step says of the runs that failed (bootstrap._failed_limit): which failed, and the straight limit that
 * rules out their settings and keeps every run that gave a result, or why there is none.
 */
export function failedLimitWords(proposed) {
  const { runs } = proposed;
  const named = runs.length === 1 ? `Run ${runs[0]} failed` : `Runs ${listNames(runs.map(String))} failed`;
  if (proposed.problem) return `${named}. ${proposed.problem}`;
  return (
    `${named}. The limit ${proposed.expression} rules out their settings and keeps every run that gave a result. ` +
    `It rules out ${fractionText(proposed.removed)} of your ranges.`
  );
}

/** Whether a study's runs are made in blocks, so that runs added later are a block of their own (bootstrap.add_runs). */
export const inBlocks = (spec) => (spec.options?.n_blocks ?? 1) > 1;

/** What is said beside the boxes for a run made at other settings: in a study run in blocks, what one run can tell. */
export const ownRunWords = (spec) =>
  "An exploratory run made before this design, or any run made beside it. It joins the end of the run sheet, where you type its result" +
  (inBlocks(spec)
    ? ". This study is run in blocks, and the run is a block of its own: it changes no effect and does not help to judge the noise, but it moves every prediction, as [Learn] says once its result is in."
    : ", and the model is fitted on it with the rest.");

/** What one run suggested for a study run in blocks can tell once it is made, and what tells more; null otherwise. */
export const oneSuggestedWords = (spec, runs) =>
  inBlocks(spec) && runs === 1
    ? "This study is run in blocks, and one run added is a block of its own: it changes no effect and does not help to judge the noise, but it moves every prediction. Runs added together are one block, which tells more: ask for two or more."
    : null;

/**
 * Why fewer runs are suggested than were asked for (bootstrap.suggest_runs's `repeated`): rounded as a plant sets
 * them, some of the model's runs are the same run as one above.
 */
export function repeatedWords(repeated, left) {
  const some = repeated === 1 ? "One run" : `${repeated} runs`;
  const same = repeated === 1 ? "would be the same as a run above once rounded as a plant sets it" : "would each be the same as a run above once rounded as a plant sets them";
  return (
    `${some} of the ${repeated + left} asked for ${same}, so ${left === 1 ? "1 run is" : `${left} runs are`} suggested: ` +
    "the model put runs closer together than a plant sets them apart. Make these, then ask again with their results."
  );
}

export function limitEffect(entry, probes, mixture = false) {
  if (entry.problem) return "";
  // A limit for some levels of a categorical factor: said in words first, then what it does at the levels shown.
  const when = entry.when ? Object.entries(entry.when).map(([name, level]) => `${name} is ${level}`).join(" and ") : null;
  if (when && !entry.at_levels) return `Never run when ${when}.`;
  if (when && entry.holds === null) return `When ${when}: ${entry.at_levels}. It rules out nothing at the levels shown.`;
  if (when) return `When ${when}: ${entry.at_levels}. ${limitEffect({ ...entry, when: null }, probes)}`;
  if (entry.redundant === "alone") return mixture ? "Rules out no blend your bounds allow." : "Rules out nothing within your ranges.";
  if (entry.redundant === "others") return "Rules out nothing the other limits do not.";
  // From here the limit rules out a part of the ranges, even one too thin for the sample or the rounding to see.
  const part = entry.removed > 0 ? fractionText(entry.removed) : "less than 0.1%";
  const said = `Rules out ${part} of ${mixture ? "the blends your bounds allow" : "your ranges"}`;
  if (!probes || !entry.removes) return `${said}.`;
  const corners = entry.removes.filter((row) => row !== probes.center).length;
  const centre = entry.removes.includes(probes.center) ? ", and their center" : "";
  return `${said}: ${corners || "none"} of the ${probes.center} corners${centre}.`;
}

/** A value in a factor's units, as the panel writes it: four significant figures, and the units after. */
const inUnits = (value, units) => `${marked(String(Number(Number(value).toPrecision(4))))}${units ? ` ${units}` : ""}`;

/**
 * What all the limits leave of the factors' ranges, a sentence each, from api_limits' reply: the fraction
 * kept, whether the center of the ranges can still be run, and each range they narrow, in the factors'
 * units. Each is ``{text, error}``. A refusal that holds the brief back comes first, unless it is a
 * limit's own problem, which is said under that limit.
 */
export function limitsSummary(reply, factors) {
  const read = reply.constraints.filter((c) => !c.problem);
  const own = reply.constraints.some((c) => c.problem === reply.refusal);
  const said = reply.refusal && !own ? [{ text: reply.refusal, error: true }] : [];
  if (!read.length || reply.empty) return said;
  // Some setting can be run, and a limit that rules out anything leaves less than all, however thin either part.
  const cuts = read.some((c) => c.redundant !== "alone");
  const kept =
    reply.kept <= 0 ? "less than 0.1%" : cuts && reply.kept >= 1 ? "more than 99.9%" : fractionText(reply.kept);
  const whole = reply.mixture ? "the blends your bounds allow to make" : "your ranges to run";
  said.push({ text: `The limits leave ${kept} of ${whole}.`, error: false });
  if (!reply.center_allowed) said.push({ text: "The center of the ranges cannot be run.", error: false });
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  for (const b of reply.bounds ?? []) {
    const u = units[b.name];
    const text =
      b.low !== null && b.high !== null
        ? `So ${b.name} stays between ${inUnits(b.low, "")} and ${inUnits(b.high, u)}.`
        : b.high !== null
          ? `So ${b.name} never goes above ${inUnits(b.high, u)}.`
          : `So ${b.name} never goes below ${inUnits(b.low, u)}.`;
    said.push({ text, error: false });
  }
  return said;
}

/** A setting of the factors as the page names it: "T 200 degC, P 3 bar, F 10 L/min", each value to four figures. */
export function settingLabel(values, columns, factors) {
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  return columns.map((name, j) => `${name} ${inUnits(values[j], units[name])}`).join(", ");
}

/** From this many numeric factors the table of corners can be narrowed, factor by factor, to the corners wanted. */
export const FILTER_CORNERS_FROM = 5;

/** The most rows of corners shown at once; more come on request. */
export const CORNERS_SHOWN = 32;

/** The most numeric factors whose corners the table lists for marking; mirrors bootstrap.PROBE_FACTORS. */
export const PROBE_FACTORS = 8;

/** What the panel says in place of the table of corners for more numeric factors than it lists; "" for fewer. */
export const cornersBeyond = (k) =>
  k > PROBE_FACTORS
    ? `The table of corners to mark lists up to ${PROBE_FACTORS} numeric factors: your ${k} have ${(2 ** k).toLocaleString("en")} corners, too many to mark one by one.`
    : "";

/**
 * The rows of the table of corners a reader's filters leave: each factor ``"low"``, ``"high"`` or
 * ``"any"`` (the default), by column. The center is no corner, and is left to the caller.
 */
export function filterCorners(rows, columns, factors, filters = {}) {
  const ends = Object.fromEntries(factors.map((f) => [f.name, f]));
  return rows
    .map((row, i) => [row, i])
    .filter(([row]) =>
      columns.every((name, j) => {
        const want = filters[name] ?? "any";
        return want === "any" || row[j] === (want === "low" ? ends[name].low : ends[name].high);
      }),
    )
    .map(([, i]) => i);
}

/**
 * The question asked of one factor when a proposed limit is adjusted from its corner: with the others
 * held at the corner, how far the factor can go before the limit is met. From a factor's high end it
 * "can go up to" the cut; from its low end it "must be at least" the cut.
 */
export const cutWords = (cut, factor) => (cut.at === factor.high ? "can go up to" : "must be at least");

/** The settings a proposed limit rules out that the reader did not mark, and no limit rules out already. */
export const alsoRuledOut = (proposal, marked, ruledOutBy) =>
  (proposal.removes ?? []).filter((row) => !marked.includes(row) && !ruledOutBy[row]?.length);

/** Up to this many corners a sentence names one by one; from more, the first two and how many others. */
const CORNERS_NAMED = 3;

/**
 * Settings of the table of corners named in a sentence, by their rows of ``probes``. One corner is named
 * by its settings. Corners that make up a face of the ranges are named by what they share ("the 2
 * corners where T is 200 degC and P is 3 bar"), since that is how a reader marks them; other corners
 * one by one, up to three. The center of the ranges comes last.
 */
export function cornersWords(rows, probes, factors) {
  const units = Object.fromEntries(factors.map((f) => [f.name, f.units ?? ""]));
  const { columns } = probes;
  const corners = rows.filter((row) => row !== probes.center);
  const label = (row) => settingLabel(probes.rows[row], columns, factors);
  const parts = [];
  if (corners.length === 1) parts.push(`the corner ${label(corners[0])}`);
  if (corners.length > 1) {
    const fixed = columns.filter((_, j) => new Set(corners.map((row) => probes.rows[row][j])).size === 1);
    const at = (name) => `${name} is ${inUnits(probes.rows[corners[0]][columns.indexOf(name)], units[name])}`;
    if (corners.length === 2 ** (columns.length - fixed.length)) {
      parts.push(fixed.length ? `the ${corners.length} corners where ${listNames(fixed.map(at))}` : "every corner");
    } else {
      const named =
        corners.length <= CORNERS_NAMED ? corners.map(label) : [...corners.slice(0, 2).map(label), `and ${corners.length - 2} more`];
      parts.push(`the ${corners.length} corners (${named.join("; ")})`);
    }
  }
  if (rows.includes(probes.center)) parts.push("the center of the ranges");
  return parts.join(", and ");
}

// ---------------------------------------------------------------- color mode
/** The color modes the switch in the header offers: the system's, light and dark, as the book's does. */
export const MODES = ["auto", "light", "dark"];

/**
 * The mode the switch goes to next, in the book's order: from the system's own to the opposite of
 * what the system shows, so the first press always changes the page, then to the other.
 */
export function nextMode(current, systemDark) {
  const order = systemDark ? ["auto", "light", "dark"] : ["auto", "dark", "light"];
  return order[(order.indexOf(current) + 1) % order.length];
}

/** The theme a mode shows, given whether the system is dark. */
export const shownTheme = (mode, systemDark) => (mode === "auto" ? (systemDark ? "dark" : "light") : mode);

// ---------------------------------------------------------------- the numbers a catalog study's source prints
/**
 * One part of a term as a key: "A²" and "I(A ** 2)" as "A^2", "C(diet, Sum)" as "diet", anything else as it is.
 * Mirrors build_web_app.term_part, which wrote the parts a printed number is read by.
 */
export function termPart(text) {
  const t = String(text).trim();
  const square = t.match(/^I\(\s*([\p{L}\p{N}_]+)\s*\*\*\s*2\s*\)$/u) ?? t.match(/^([\p{L}\p{N}_]+)²$/u);
  if (square) return `${square[1]}^2`;
  const factor = t.match(/^C\(\s*([\p{L}\p{N}_]+)/u);
  return factor ? factor[1] : t;
}

/** The parts of a term as one key, whatever their order: ["B", "A"], "A·B" and "A:B" alike. */
const partsKey = (parts) => [...new Set(parts.map(termPart))].sort().join(" ");

/** A model's terms as one key, whatever their order: the page's fit, against the model a source prints a number for. */
export const modelKey = (terms) => terms.map((t) => [...t].sort().join("*")).sort().join(" + ");

/** A model's terms as the page labels them: "A + B + A·B + A²". */
export const modelTermsWords = (terms) =>
  terms.map((t) => (t.length === 2 && t[0] === t[1] ? `${t[0]}²` : t.join("·"))).join(" + ");

/** A number of the page's comparison of one factor's levels: Tukey's or Dunnett's pairs, or a level's average. */
function comparisonNumber(found, { method, head, a, b, key }) {
  if (head === "by_level") {
    const level = (found?.levels ?? []).find((lv) => String(lv.level) === a);
    return level && key === "mean" ? level.mean : null;
  }
  const several = found?.several;
  if (!several || !["tukey", "dunnett"].includes(method) || (method === "dunnett" && String(several.control) !== b)) return null;
  const rows =
    method === "tukey"
      ? (several.pairs ?? [])
          .filter((p) => [String(p.from), String(p.to)].sort().join("\n") === [a, b].sort().join("\n"))
          .map((p) => [p, String(p.to) === a ? 1 : -1])
      : (several.versus ?? []).filter((x) => String(x.level) === a).map((x) => [x, 1]);
  if (!rows.length) return null;
  const [[row, sign]] = rows;
  const difference = sign * row.estimate;
  const half = (row.ci_high - row.ci_low) / 2;
  const values = { difference, ci_low: difference - half, ci_high: difference + half, half_width: half, p: row.p_value, p_value: row.p_value };
  return values[key] ?? null;
}

/**
 * The page's own number for a number a source prints, read where build_web_app.printed_numbers says it sits in
 * the page's analysis (``read``); null where the analysis has no such number. ``runs`` counts the results fitted:
 * the total's degrees of freedom are one fewer. An effect is twice its coefficient; a factor the source codes high to
 * low turns the sign over, and the ends of an interval with it.
 */
export function printedValue(result, read, runs) {
  const number = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  if (read.table === "total_df") return runs - 1;
  if (read.table === "summary") return number(result.summary?.[read.field]);
  if (read.table === "anova") {
    const want = partsKey(read.source);
    const row = (result.anova ?? []).find((r) => partsKey(String(r.source).split(/[:·]/)) === want);
    return row ? number(row[read.field]) : null;
  }
  if (read.table === "comparison") return number(comparisonNumber(result.comparison, read));
  if (read.table !== "coefficients") return null;
  const rows = new Map((result.coefficients ?? []).map((c) => [partsKey(String(c.label).split("·")), c]));
  const found = read.rows.map(([parts, sign]) => [rows.get(partsKey(parts)), sign]);
  if (!found.length || found.some(([row]) => !row) || (found.length > 1 && read.field !== "coefficient")) return null;
  const [[row, sign]] = found;
  let value;
  if (read.field === "std_error" || read.field === "p_value") value = row[read.field];
  else if ((read.field === "ci_low" || read.field === "ci_high") && sign < 0) value = -row[read.field === "ci_low" ? "ci_high" : "ci_low"];
  else value = found.reduce((sum, [r, s]) => sum + s * r[read.field], 0);
  return number(value) === null ? null : value * read.sign * read.times;
}

/**
 * Whether a number agrees with the one printed, to within the source's rounding, as the catalog holds it
 * (reference_catalogue._agrees): within ``allowed`` of ``target``, or beyond it on the side a bound such as "< 0.001"
 * gives.
 */
export function printedAgrees(value, { target, bound, allowed }) {
  const near = Math.abs(value - target) <= allowed;
  if (bound === "<") return value < target || near;
  if (bound === ">") return value > target || near;
  return near;
}

/**
 * The page's number written as the source writes the printed one, a digit more: so -205.19375 beside "-205.2" reads
 * -205.19, and a number printed as 1.25E+08 is written with four significant digits.
 */
export function printedLike(value, printed) {
  const text = String(printed).replace("−", "-").replace(/[, ]/g, "").trim();
  const digits = text.match(/^[+-]?(\d*)\.?(\d*)(?:[eE]([+-]?\d+))?%?$/); // none for a bound such as "< 0.001"
  if (!digits) return Number(value.toPrecision(3)).toString();
  const [, whole, decimals, exponent] = digits;
  if (exponent !== undefined) return value.toExponential(Math.min(8, (whole + decimals).replace(/^0+/, "").length));
  return value.toFixed(Math.min(8, decimals.length + 1));
}

/** A plan above this fraction of a field's experiments is larger than most, below its complement smaller than most. */
const MOST = 0.75;

/**
 * How a plan, ``{factors, runs}``, compares with a field's published experiments (``points``, each
 * ``[factors, runs, kind, how many]``), in a sentence: by its runs once it has a design, else by its factors. ""
 * without a plan or a field.
 */
export function planVerdict(points, plan) {
  if (!plan?.factors || !points?.length) return "";
  const mine = plan.runs ?? plan.factors;
  let below = 0;
  let above = 0;
  let total = 0;
  for (const [factors, runs, , count] of points) {
    const theirs = plan.runs ? runs : factors;
    total += count;
    if (theirs < mine) below += count;
    else if (theirs > mine) above += count;
  }
  if (plan.runs) {
    if (below >= MOST * total) return "Your plan is larger than most here.";
    if (above >= MOST * total) return "Your plan is smaller than most here.";
    return "Your plan is a typical size here.";
  }
  if (below >= MOST * total) return "You have more factors than most experiments here.";
  if (above >= MOST * total) return "You have fewer factors than most experiments here.";
  return "Experiments here often have as many factors as yours.";
}

/** A value of a numeric factor on the scale every design is drawn on: -1 at the low end of its range, +1 at the high. */
export const codedLevel = (value, f) => (2 * Number(value) - Number(f.low) - Number(f.high)) / (Number(f.high) - Number(f.low));

/**
 * Some runs as points of the space that numeric ``factors`` span, for a picture of it: each run's level of every
 * factor, coded (see codedLevel), one point for each setting the runs took however often they took it. A run is
 * its settings by the factors' names; one without a number for a factor is left out.
 */
export function spacePoints(runs, factors) {
  const points = new Map();
  for (const run of runs) {
    const point = factors.map((f) => (isFiniteNumber(run[f.name]) ? codedLevel(run[f.name], f) : NaN));
    if (point.every(Number.isFinite)) points.set(point.map((level) => level.toFixed(3)).join(" "), point);
  }
  return [...points.values()];
}

/**
 * A box the reader moved or resized over the page, held inside the ``room`` it has: ``{left, top, width, height}`` in
 * pixels, each side no smaller than ``least`` (or than the room, when that is smaller), no larger than the room, and
 * the whole box inside it. The What-if map floats so (app.js floatMap).
 */
export function boxWithin(box, room, least) {
  const side = (size, most, floor) => Math.round(Math.min(most, Math.max(Math.min(floor, most), size)));
  const [width, height] = [side(box.width, room.width, least.width), side(box.height, room.height, least.height)];
  const along = (at, from, span, size) => Math.round(Math.min(from + span - size, Math.max(from, at)));
  return { left: along(box.left, room.left, room.width, width), top: along(box.top, room.top, room.height, height), width, height };
}

/**
 * A box kept as text (JSON of its left, top, width and height, and whether it was floating when it was kept), or null
 * for none kept, or one not kept as a box.
 */
export function keptBox(text) {
  try {
    const { left, top, width, height, floating } = JSON.parse(text);
    if (![left, top, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return null;
    return { left, top, width, height, floating: floating === true };
  } catch {
    return null; // nothing kept, or not as this page keeps it
  }
}
