// What the reviewer has done so far (web/second-opinion/counts.js): the rows of each Pareto chart and of the histogram of
// the calls' times, what a row is called,
// where a tool's code is, and the four numbers over the charts.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { REPOSITORY, ROWS_MOST, codeOf, dayOf, endingName, histogram, pareto, toolName, totals, weekSaid } from "../../../web/second-opinion/counts.js";
import { STATES } from "../../../web/second-opinion/steps.js";

describe("the rows of a Pareto chart", () => {
  const ranked = [["evaluate_design", 6], ["analyze_experiment", 3], ["generate_design", 1]];

  test("each row has its count, its bar against the longest, and the running total of all", () => {
    assert.deepEqual(pareto(ranked), [
      { name: "evaluate_design", count: 6, rest: 0, part: 1, running: 60 },
      { name: "analyze_experiment", count: 3, rest: 0, part: 0.5, running: 90 },
      { name: "generate_design", count: 1, rest: 0, part: 1 / 6, running: 100 },
    ]);
  });

  test("as many rows as the most are shown whole", () => {
    const rows = pareto(Array.from({ length: ROWS_MOST }, (_, n) => [`tool_${n}`, ROWS_MOST - n]));
    assert.equal(rows.length, ROWS_MOST);
    assert.ok(rows.every((row) => row.rest === 0));
  });

  test("past the most, the rest are added up in one last row, and the running total still ends at all", () => {
    const rows = pareto([["a", 5], ["b", 4], ["c", 3], ["d", 2], ["e", 1]], 3);
    assert.deepEqual(rows.map((row) => [row.name, row.count, row.rest, row.running]), [["a", 5, 0, 33], ["b", 4, 0, 60], [null, 6, 3, 100]]);
    assert.deepEqual(rows.map((row) => row.part), [5 / 6, 4 / 6, 1], "the longest bar may be the rest");
  });

  test("no call makes no row", () => {
    assert.deepEqual(pareto([]), []);
  });
});

describe("what a row is called", () => {
  test("a tool by its name, the rest by how many they are, and a name that is no tool as that", () => {
    assert.equal(toolName({ name: "evaluate_design", rest: 0 }), "evaluate_design");
    assert.equal(toolName({ name: null, rest: 7 }), "7 other tools");
    assert.equal(toolName({ name: "?", rest: 0 }), "Not a tool");
  });

  test("an ending by the word the table of calls uses for it", () => {
    for (const outcome of ["ok", "refused", "invalid", "crashed"]) assert.equal(endingName({ name: outcome, rest: 0 }), STATES[outcome]);
    assert.equal(endingName({ name: "?", rest: 0 }), "Not known");
    assert.equal(endingName({ name: null, rest: 2 }), "2 other endings");
  });
});

describe("where a tool's code is", () => {
  const code = { commit: "0123abc", tools: { evaluate_design: "src/process_improve/experiments/_tools/evaluate_design.py#L171" } };

  test("its file and line, at the commit the page was built from", () => {
    assert.equal(codeOf(code, "evaluate_design"), `${REPOSITORY}/blob/0123abc/src/process_improve/experiments/_tools/evaluate_design.py#L171`);
  });

  test("on the main branch when the build could not name its commit", () => {
    assert.ok(codeOf({ ...code, commit: null }, "evaluate_design").startsWith(`${REPOSITORY}/blob/main/src/`));
  });

  test("nothing for a name with no code, or before the build's list is read", () => {
    assert.equal(codeOf(code, "?"), null);
    assert.equal(codeOf(null, "evaluate_design"), null);
  });
});

describe("the rows of the histogram of the calls' times", () => {
  const milliseconds = { median: 135, edges: [10, 100, 1000], calls: [1, 6, 0, 3] };

  test("a row for each bin, the shortest time first, named for its borders, an empty bin too", () => {
    assert.deepEqual(histogram(milliseconds, "en-US"), [
      { name: "Under 10", count: 1, rest: 0, part: 1 / 6, running: 10 },
      { name: "10 to 100", count: 6, rest: 0, part: 1, running: 70 },
      { name: "100 to 1,000", count: 0, rest: 0, part: 0, running: 70 },
      { name: "1,000 or more", count: 3, rest: 0, part: 0.5, running: 100 },
    ]);
  });
});

describe("the four numbers over the charts", () => {
  const counts = { reviews: 1200, dollars: 512.4, recomputed: 43210, since: "2026-10-17", milliseconds: { median: 1234.5 } };
  const third = (median) => totals({ ...counts, milliseconds: { median } }, "en-US")[2];

  test("the reports, their cost in dollars, the median time of a tool call, and the numbers computed again", () => {
    assert.deepEqual(totals(counts, "en-US"), [["Reports reviewed", "1,200"], ["Total cost", "$512.40"], ["Median time per tool call", "1,235 ms"], ["Numbers recomputed", "43,210"]]);
  });

  test("a short median keeps one decimal, and a long one none", () => {
    assert.deepEqual([third(3.44), third(99.94), third(135), third(135.5)], [3.4, 99.9, 135, 136].map((ms) => ["Median time per tool call", `${ms} ms`]));
  });

  test("the last day counted, in words: the day, the month, the year, whatever the reader's language", () => {
    assert.equal(dayOf(counts.since), "17 October 2026");
    assert.equal(dayOf("2026-01-02"), "2 January 2026");
  });
});

describe("the line of the reviews made in the past week", () => {
  test("the number, and what it counts: one review is not called reviews", () => {
    assert.deepEqual(weekSaid(1234, "en-US"), ["1,234", "reviews made in the past week"]);
    assert.deepEqual(weekSaid(2, "en-US"), ["2", "reviews made in the past week"]);
    assert.deepEqual(weekSaid(1, "en-US"), ["1", "review made in the past week"]);
  });
});
