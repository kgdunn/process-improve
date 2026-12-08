// What the reviewer has done so far, apart from the document: the review relay counts its journal once a day (the
// `counts` it answers with: deploy/factorial/review_relay.py), and the page shows four numbers and two Pareto charts
// of them, the tool calls by tool and by how each ended. This module makes the numbers and each chart's rows.
// It touches no document, so it is tested under Node.js.

import { STATES } from "./steps.js";

/** Where the package's code is read. */
export const REPOSITORY = "https://github.com/kgdunn/process-improve";

/** The most rows a chart shows: past it, the last row adds up the rest. */
export const ROWS_MOST = 10;

/**
 * The rows of a Pareto chart, from [name, count] pairs ranked most first. Each row holds its `name`, its `count`,
 * `part` (its bar's length as a fraction of the longest bar) and `running` (the total down to this row, as a
 * percentage of all). Past `most` rows the rest are added up in one last row, whose `rest` says how many it holds.
 */
export function pareto(ranked, most = ROWS_MOST) {
  const sum = (pairs) => pairs.reduce((total, [, count]) => total + count, 0);
  const rows = ranked.slice(0, ranked.length > most ? most - 1 : most).map(([name, count]) => ({ name, count, rest: 0 }));
  const left = ranked.slice(rows.length);
  if (left.length) rows.push({ name: null, count: sum(left), rest: left.length });
  const [total, longest] = [sum(ranked), Math.max(...rows.map((row) => row.count))];
  let soFar = 0;
  return rows.map((row) => ({ ...row, part: row.count / longest, running: Math.round((100 * (soFar += row.count)) / total) }));
}

/** What a row of the tools' chart is called: the tool, the rest added up, or a name the build has no tool for. */
export function toolName({ name, rest }) {
  if (rest) return `${rest} other tools`;
  return name === "?" ? "Not a tool" : name;
}

/** What a row of the endings' chart is called: the word the table of calls uses for that ending. */
export const endingName = ({ name, rest }) => (rest ? `${rest} other endings` : (STATES[name] ?? "Not known"));

/**
 * The address of a tool's code: the file and line the build found it at (`code.tools`), at the commit the page was
 * built from, so the code that opens is the code that ran. Null for a name with no code: the row is then plain text.
 */
export function codeOf(code, tool) {
  const where = code?.tools?.[tool];
  return where ? `${REPOSITORY}/blob/${code.commit ?? "main"}/${where}` : null;
}

/**
 * The four numbers over the charts, each as [what it counts, the number]: the reports, what their reviews cost,
 * the tool calls, and the calls that ended well. The calls are added up from the chart of how they ended.
 */
export function totals({ reviews, dollars, outcomes }, locale) {
  const count = (pairs) => pairs.reduce((total, [, n]) => total + n, 0).toLocaleString(locale);
  return [
    ["Reports reviewed", reviews.toLocaleString(locale)],
    ["Total cost", dollars.toLocaleString(locale, { style: "currency", currency: "USD" })],
    ["Tool calls", count(outcomes)],
    ["Successful results", count(outcomes.filter(([outcome]) => outcome === "ok"))],
  ];
}

/** The last day the counts hold, in words. */
export const dayOf = (through, locale) => new Date(`${through}T00:00:00Z`).toLocaleDateString(locale, { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
