// A reader's own table of runs on the review page (web/second-opinion/table.js): what a column can be, the table the rules
// review, and what the form says of it. The table is read, and reviewed, by Python in the worker; these are the
// parts of the form that touch no document.

import assert from "node:assert/strict";
import { test } from "node:test";

import { shaped } from "../../../web/second-opinion/own.js";
import { ROLES, WORKBOOK, asText, confirmed, missing, named, sample, shapeOf, summary, titled, unmade } from "../../../web/second-opinion/table.js";

const read = {
  columns: [
    { name: "Run", units: "", role: "ignore", kind: "number", settings: 4 },
    { name: "Temperature", units: "°C", role: "factor", kind: "number", settings: 2 },
    { name: "Strength", units: "", role: "response", kind: "number", settings: 4 },
  ],
  rows: [
    [1, 140, 16.3],
    [2, 160, 19.6],
    [3, 140, null],
    [4, 160, 19.4],
  ],
  sheets: [],
  sheet: null,
};

test("a column is a factor, a result, the block, the run order, or not used", () => {
  assert.deepEqual(Object.keys(ROLES), ["factor", "response", "block", "order", "ignore"]);
  assert.ok(Object.values(ROLES).every((words) => words && !/response/i.test(words)), "in a reader's words");
});

test("a file's name gives the review its title, and its ending says how it is read", () => {
  assert.equal(titled("Seal strength.xlsx"), "Seal strength");
  assert.equal(titled("runs.2026.csv"), "runs.2026");
  assert.equal(titled("runs"), "runs");
  assert.ok(WORKBOOK.test("Runs.XLSX"));
  assert.ok(!WORKBOOK.test("runs.csv") && !WORKBOOK.test("runs.xlsx.txt"));
});

test("a column is known by its name, its units and its first different values", () => {
  assert.deepEqual(read.columns.map(named), ["Run", "Temperature (°C)", "Strength"]);
  assert.equal(sample(read.rows, 1), "140, 160");
  assert.equal(sample(read.rows, 2), "16.3, 19.6, 19.4", "an empty cell is no value");
  assert.equal(sample(read.rows, 0, 3), "1, 2, 3, …", "more than it shows end in an ellipsis");
  assert.equal(sample([], 0), "");
});

test("what was read is said in a line, with the sheet when a workbook holds several", () => {
  assert.equal(summary(read), "4 rows and 3 columns were read. Check what each column is, below.");
  const several = summary({ ...read, sheets: ["Runs", "Notes"], sheet: "Runs" });
  assert.equal(several, '4 rows and 3 columns were read, from the sheet "Runs", one of 2. Check what each column is, below.');
  assert.equal(summary({ ...read, sheets: ["Runs"], sheet: "Runs" }), summary(read), "a workbook's only sheet needs no name");
});

test("a table needs a factor, one block at most, and one run order at most", () => {
  assert.equal(missing(["ignore", "factor", "response"]), "");
  assert.equal(missing(["ignore", "factor", "factor", "block"]), "", "a plan has no result");
  assert.equal(missing(["ignore", "response", "response"]), "Name one column or more as a factor.");
  assert.equal(missing(["block", "factor", "block"]), "Only one column can be the block.");
  assert.equal(missing(["order", "factor", "order"]), "Only one column can be the run order.");
  assert.equal(missing(["order", "factor", "block", "response"]), "");
});

test("the table the rules review holds each column with the role the reader chose", () => {
  const table = confirmed(read, ["ignore", "factor", "response"], true, "Seal strength");
  assert.deepEqual(table.columns, [
    { name: "Run", units: "", role: "ignore" },
    { name: "Temperature", units: "°C", role: "factor" },
    { name: "Strength", units: "", role: "response" },
  ]);
  assert.equal(table.rows, read.rows);
  assert.deepEqual([table.title, table.in_run_order], ["Seal strength", true]);
  const other = confirmed(read, ["block", "nonsense"], undefined);
  assert.deepEqual(other.columns.map(({ role }) => role), ["block", "ignore", "ignore"], "a role the form does not offer is not used");
  assert.deepEqual([other.title, other.in_run_order], ["", false]);
});

test("the calls still to make are the plan's that no record holds", () => {
  const plan = [{ id: "T1" }, { id: "T2" }, { id: "T3" }];
  assert.deepEqual(unmade(plan, []), plan);
  assert.deepEqual(unmade(plan, [{ id: "T1" }, { id: "T2" }]), [{ id: "T3" }]);
  assert.deepEqual(unmade(plan, plan), [], "which ends the review's calculations");
});

test("the table is drawn as a table, and a report after it as its paragraphs", () => {
  const table = confirmed(read, ["ignore", "factor", "response"], false);
  const text = asText(table);
  assert.equal(text, "Run\tTemperature\tStrength\n1\t140\t16.3\n2\t160\t19.6\n3\t140\t\n4\t160\t19.4");
  assert.equal(shapeOf(text, 4), "ccccc");
  const quoted = `${text}\n\nThe effect of temperature is 3.3.\n\nIt is large.`;
  const shape = shapeOf(quoted, 4);
  assert.equal(shape, "ccccc p p");
  const blocks = shaped(quoted, shape);
  assert.deepEqual(blocks.map(({ kind }) => kind), ["c", "p", "p"]);
  assert.equal(blocks[0].lines.length, 5, "its headings and its four rows, one block");
});
