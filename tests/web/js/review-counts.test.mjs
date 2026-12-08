// What the reviewer has done so far (web/review/counts.js): the rows of each Pareto chart, what a row is called,
// where a tool's code is, and the sentence over the charts.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { REPOSITORY, ROWS_MOST, codeOf, endingName, pareto, summary, toolName } from "../../../web/review/counts.js";
import { STATES } from "../../../web/review/steps.js";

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

describe("the sentence over the charts", () => {
  test("how many reports, through which day, how many passed, and how many calls", () => {
    const counts = { reviews: 1200, passed: 1100, through: "2026-10-17", tools: [["evaluate_design", 9000], ["analyze_experiment", 500]] };
    assert.equal(summary(counts, "en-GB"), "1,200 reports reviewed through 17 October 2026. 1,100 of them ended with a review that passed its checker. The reviewer made 9,500 calls of the tools.");
  });
});
