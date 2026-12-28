// The decimal mark the page writes its numbers with: a period unless the study's settings say a comma. A number
// is formatted as it always was, with a point, and passed through marked() where it is shown. What a machine
// reads stays with a point: a box of type number, the Python code, a link and the study's file. This module
// needs no document, so it is tested under Node.js. The study's significance level is kept here too: the page's
// words and its tests read it where they name an interval or judge a p-value. So are how far a term moves the
// response and the words of each verdict on its interval, which the findings and the charts both write.

/** The decimal marks a study's settings choose among, by the names the settings keep; the first is the default. */
export const DECIMAL_MARKS = { period: ".", comma: "," };

let mark = ".";

/** Write numbers with this mark from here on: "comma", or the period for any other name. */
export function setDecimalMark(name) {
  mark = name === "comma" ? "," : ".";
}

/** The name of the mark numbers are written with now: "period" or "comma". */
export const decimalMark = () => (mark === "," ? "comma" : "period");

/** A number with a decimal point in a text: no part of a name (x1.x2, v1.2) or of a version (3.13.0). */
const DECIMAL = /(^|[^\p{L}\p{N}_.])(\d+)\.(\d+)(?!\d*\.\d)/gu;

/** A text whose numbers are written with a decimal point, as the page shows it: each with the reader's mark. */
export const marked = (text) => (mark === "." ? text : String(text).replace(DECIMAL, "$1$2,$3"));

/**
 * A quantity's name with its units, as a heading, an axis or a study's title shows it: "T [degC]", or the name
 * alone. Units are in square brackets wherever the app writes them after a name; bootstrap._with_units mirrors it.
 */
export const withUnits = (name, units) => (units ? `${name} [${units}]` : name);

/**
 * A number typed with the reader's mark, written with a point: "1,5" is "1.5" while the mark is a comma. Text that
 * is no such number is as it was, so a label such as "A,B" stays a label.
 */
export const pointed = (text) => (mark === "," && /^\s*[-+]?\d*,\d+\s*$/.test(String(text)) ? String(text).replace(",", ".") : text);

/**
 * An equation Python wrote, "Yield = 61.95 + 3.95·T", with the reader's mark in each of its numbers. Only what
 * follows the "=" is changed: the response's name before it is the reader's own text.
 */
export function markedEquation(equation) {
  if (mark === ".") return equation;
  const at = String(equation).indexOf(" = ");
  if (at < 0) return equation;
  return equation.slice(0, at) + marked(equation.slice(at));
}

/** The significance levels a study's settings choose among, as bootstrap.py takes them. */
export const SIGNIFICANCE_LEVELS = [0.01, 0.05, 0.1];
/** The level of a study that sets none, as every study before the setting. */
export const DEFAULT_SIGNIFICANCE = 0.05;

let level = DEFAULT_SIGNIFICANCE;

/** Judge every test at this significance level from here on; a level the page does not offer is the default. */
export function setSignificance(value) {
  level = SIGNIFICANCE_LEVELS.includes(value) ? value : DEFAULT_SIGNIFICANCE;
}

/** The study's significance level: a p-value below it is a finding. */
export const significance = () => level;

/** The confidence of every interval, one minus the significance level, as the page writes it: "95%". */
export const confidencePercent = () => `${Math.round((1 - level) * 100)}%`;

/** The study's significance level as the page writes it in a sentence: "5%". */
export const levelPercent = () => `${Math.round(level * 100)}%`;

/** A fraction as a whole percentage: one that is not none or all of it is never "0%" or "100%", but "less than 1%" or "more than 99%". */
export function percentWords(fraction) {
  const whole = Math.round(100 * fraction);
  if (whole >= 100 && fraction < 1) return "more than 99%";
  return whole <= 0 && fraction > 0 ? "less than 1%" : `${whole}%`;
}

/**
 * A number from 0 to 1 to two decimals, such as a desirability, a leverage or a correlation; to one or two more where
 * two would write it as the 0 or the 1 it is not: "0.004", "0.996", "more than 0.9999". 0 and 1 are read past round-off.
 */
export function hundredths(x) {
  const [value, whole] = [Number(x), Math.round(Number(x))];
  if (Math.abs(value - whole) < 1e-9) return marked(whole.toFixed(2));
  const text = [2, 3, 4].map((digits) => value.toFixed(digits)).find((one) => Number(one) !== whole);
  return marked(text ?? (whole ? "more than 0.9999" : "less than 0.0001"));
}

/**
 * A p-value to four decimals, or "< 0.0001"; to as many more as it takes where four would write it as the significance
 * level it is judged against, or as 1, and it is neither: 0.04996 is a finding at 0.05, and "0.0500" would not say so.
 */
export function pval(p) {
  if (p === null || p === undefined) return "";
  if (p < 0.0001) return marked("< 0.0001");
  const reads = (digits) => [level, 1].some((line) => Math.abs(p - line) > 1e-9 && Number(p.toFixed(digits)) === line);
  let digits = 4;
  while (reads(digits)) digits += 1; // ten decimals tell apart what is more than 1e-9 apart
  return marked(p.toFixed(digits));
}

/** The components a triangle holds, in words: "D held at 0.25", "C at 0.2 and D at 0.1 held". */
export function heldWords(held) {
  const parts = Object.entries(held).map(([name, fraction]) => `${name} at ${marked(String(Number(Number(fraction).toPrecision(3))))}`);
  return parts.length === 1 ? `${parts[0].replace(" at ", " held at ")}` : `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)} held`;
}

/**
 * How far a term moves the response over the factors' ranges, as a multiple of its coefficient in coded units: a
 * factor from its low end to its high end is two coded units, and so is an interaction across its factors' ends; a
 * square moves the response by its coefficient from the center to an end. Mirrors bootstrap._swing.
 */
export const termSpan = (term) => (/^I\(.+ \*\* 2\)$/.test(term) ? 1 : 2);

/** Each verdict on an effect against the smallest change worth finding (bootstrap._verdict), in a few words. */
export const VERDICT_WORDS = { matters: "Matters", cannot_tell: "Cannot tell yet", too_small: "Too small to matter" };
