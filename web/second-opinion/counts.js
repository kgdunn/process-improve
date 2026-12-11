// What the reviewer has done so far, apart from the document: the review relay counts its journal once a day (the
// `counts` it answers with: deploy/factorial/review_relay.py), and the page shows four numbers and two Pareto charts
// of them, the tool calls by tool and by how each ended, and a histogram of the calls' times. This module makes
// the numbers and each chart's rows.
// It touches no document, so it is tested under Node.js.

import { STATES, day } from "./steps.js";

/** Where the package's code is read. */
export const REPOSITORY = "https://github.com/kgdunn/process-improve";

/** The most rows a chart shows: past it, the last row adds up the rest. */
export const ROWS_MOST = 10;

/** Give each row its `part` (its bar's length as a fraction of the longest bar) and `running` (the total down to it, in percent). */
function bars(rows) {
  const [total, longest] = [rows.reduce((sum, row) => sum + row.count, 0), Math.max(...rows.map((row) => row.count))];
  let soFar = 0;
  return rows.map((row) => ({ ...row, part: longest ? row.count / longest : 0, running: total ? Math.round((100 * (soFar += row.count)) / total) : 0 }));
}

/**
 * The rows of a Pareto chart, from [name, count] pairs ranked most first. Each row holds its `name`, its `count`,
 * `part` and `running`. Past `most` rows the rest are added up in one last row, whose `rest` says how many it holds.
 */
export function pareto(ranked, most = ROWS_MOST) {
  const rows = ranked.slice(0, ranked.length > most ? most - 1 : most).map(([name, count]) => ({ name, count, rest: 0 }));
  const left = ranked.slice(rows.length);
  if (left.length) rows.push({ name: null, count: left.reduce((sum, [, count]) => sum + count, 0), rest: left.length });
  return bars(rows);
}

/**
 * The rows of a histogram on its side: one for each bin of time, the shortest first, whatever it holds. `edges`
 * are the borders between the bins in milliseconds, and `calls` how many calls each bin holds (one more than the
 * edges). A row is named for its bin: under the first edge, from one edge to the next, or the last edge or more.
 */
export function histogram({ edges, calls }, locale) {
  const say = (edge) => edge.toLocaleString(locale);
  const name = (at) => (at === 0 ? `Under ${say(edges[0])}` : at === edges.length ? `${say(edges[at - 1])} or more` : `${say(edges[at - 1])} to ${say(edges[at])}`);
  return bars(calls.map((count, at) => ({ name: name(at), count, rest: 0 })));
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
 * the median time of a tool call, and the numbers of the reports that the tools computed again.
 */
export function totals({ reviews, dollars, recomputed, milliseconds }, locale) {
  const median = milliseconds.median.toLocaleString(locale, { maximumFractionDigits: milliseconds.median < 100 ? 1 : 0 });
  return [
    ["Reports reviewed", reviews.toLocaleString(locale)],
    ["Total cost", dollars.toLocaleString(locale, { style: "currency", currency: "USD" })],
    ["Median time per tool call", `${median} ms`],
    ["Numbers recomputed", recomputed.toLocaleString(locale)],
  ];
}

/**
 * The line over the form, as [the number, what it counts]: the reviews made in the week before today (the relay's
 * `week`). One review is "1 review".
 */
export const weekSaid = (week, locale) => [week.toLocaleString(locale), `${week === 1 ? "review" : "reviews"} made in the past week`];

/** The first day the counts hold, in words, as the page writes every date: the day, the month, the year. */
export const dayOf = (since) => day(new Date(`${since}T00:00:00`));
