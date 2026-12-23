// web/import.js: a table of the reader's own, and what stops it from being a study.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { ROLES, checkWords, holdsWords, importProblems, isWorkbook, openedWords, readWords, takesRange } from "../../../web/import.js";
import { MAX_RESPONSES } from "../../../web/logic.js";

const temp = { heading: "Temp (degC)", name: "Temp", units: "degC", kind: "number", settings: 2, low: 150, high: 200, role: "factor" };
const catalyst = { heading: "Catalyst", name: "Catalyst", units: "", kind: "text", settings: 2, levels: ["A", "B"], role: "factor" };
const yieldOf = { heading: "Yield (%)", name: "Yield", units: "%", kind: "number", settings: 16, low: 51, high: 68, role: "response" };

describe("a table of the reader's own", () => {
  test("a column is a factor, a response, the block, one of the runs' plots, the run order, or left out", () => {
    const roles = ["factor", "response", "block", "whole_plot", "sub_plot", "plot_row", "plot_column", "order", "ignore"];
    assert.deepEqual(ROLES.map(([value]) => value), roles, "as bootstrap.TABLE_ROLES");
  });

  test("what a column holds is said in a few words", () => {
    assert.equal(holdsWords(temp), "numbers, 150 to 200, at 2 settings");
    assert.equal(holdsWords({ ...temp, low: 5, high: 5, settings: 1 }), "numbers, 5, at 1 setting");
    assert.equal(holdsWords(catalyst), "labels: A, B");
    assert.equal(holdsWords({ ...catalyst, settings: 12 }), "labels: A, B, ...");
    assert.equal(holdsWords({ kind: "empty" }), "empty");
  });

  test("a table read says its size, and the DOE program that exported it with the columns left out", () => {
    const columns = [temp, catalyst, yieldOf];
    assert.equal(readWords({ n_rows: 16, columns }), "Read 16 runs in 3 columns. Check what each column is, then open the study.");
    assert.equal(
      readWords({ n_rows: 6, columns, exported_from: "Minitab", set_aside: ["StdOrder", "PtType", "CenterPt"] }),
      "Read 6 runs in 3 columns exported from Minitab; its own StdOrder, PtType, and CenterPt columns are left out. Check what each column is, then open the study.",
    );
    assert.equal(
      readWords({ n_rows: 6, columns, exported_from: "JMP", set_aside: ["Pattern"] }),
      "Read 6 runs in 3 columns exported from JMP; its own Pattern column is left out. Check what each column is, then open the study.",
    );
  });

  test("a column left out that may be the run order is named, until a column is the run order", () => {
    const run = { heading: "Run", name: "Run", units: "", kind: "number", settings: 16, role: "ignore", order_left_out: "If this is the order..." };
    assert.equal(checkWords(run, [run, temp, yieldOf]), "If this is the order...");
    assert.equal(checkWords({ ...run, order_left_out: null }, [run, temp, yieldOf]), "", "the rows are in its order");
    assert.equal(checkWords(run, [run, { ...run, role: "order" }, temp, yieldOf]), "", "another column is the order");
    assert.equal(checkWords({ ...run, role: "factor" }, [run, temp, yieldOf]), "", "the reader has said what it is");
    assert.deepEqual(importProblems([{ ...run, role: "order" }, { ...run, heading: "Trial", role: "order" }, temp, yieldOf]), [
      "Choose one column at most as the run order.",
    ]);
    assert.deepEqual(importProblems([{ ...run, name: "", role: "order" }, temp, yieldOf]), [], "and it needs no name");
  });

  test("a column in use whose cells can be read two ways says how they were read", () => {
    const read_as = "Read with a decimal comma: 1,050 as 1.05.";
    assert.equal(checkWords({ ...yieldOf, read_as }, [temp, yieldOf]), read_as);
    assert.equal(checkWords({ ...yieldOf, read_as, role: "ignore" }, [temp, yieldOf]), "", "nothing of it is used");
    assert.equal(checkWords({ ...yieldOf, read_as: null }, [temp, yieldOf]), "");
  });

  test("only a numeric factor takes a range", () => {
    assert.ok(takesRange(temp));
    assert.ok(!takesRange(catalyst));
    assert.ok(!takesRange(yieldOf));
  });

  test("a workbook is told from text by its name", () => {
    assert.ok(isWorkbook("Trials.XLSX"));
    assert.ok(!isWorkbook("trials.csv"));
  });

  test("a table with a factor and a response, each named, has nothing to mend", () => {
    assert.deepEqual(importProblems([temp, catalyst, yieldOf]), []);
  });

  test("a study needs a factor and a response", () => {
    assert.deepEqual(importProblems([{ ...temp, role: "ignore" }, yieldOf]), ["Choose at least one column as a factor."]);
    assert.deepEqual(importProblems([temp, { ...yieldOf, role: "ignore" }]), ["Choose at least one column as a response."]);
  });

  test("each column of the study has a name a model can hold, and its own", () => {
    assert.match(importProblems([{ ...temp, name: "Temp C" }, yieldOf])[0], /^Temp C: a name is letters, digits and _/);
    assert.deepEqual(importProblems([{ ...temp, name: "" }, yieldOf]), ["Temp (degC) needs a name."]);
    assert.deepEqual(importProblems([{ ...temp, name: "Yield" }, yieldOf]), ["Yield: two columns of the study cannot share a name."]);
    assert.deepEqual(importProblems([{ ...temp, role: "ignore", name: "" }, catalyst, yieldOf]), [], "a column left out needs none");
  });

  test("a response is a number, and a factor's low is below its high", () => {
    assert.deepEqual(importProblems([temp, { ...catalyst, role: "response" }]), ["Catalyst holds labels, and a response is a number."]);
    assert.deepEqual(importProblems([{ ...temp, low: 200, high: 150 }, yieldOf]), ["Temp: the low value must be below the high value."]);
    assert.deepEqual(importProblems([{ ...temp, low: null }, yieldOf]), ["Temp: the low value must be below the high value."]);
    assert.deepEqual(importProblems([temp, { ...yieldOf, kind: "empty" }]), [], "a design not yet run has no results");
  });

  test("two settings that no number tells apart are named, with what to do", () => {
    const lot = { ...temp, heading: "Lot", name: "Lot", low: 12345678901234568, high: 12345678901234568, digits: { 0: "12345678901234567" } };
    assert.deepEqual(importProblems([lot, yieldOf]), [
      "Lot: 12345678901234567 and its other numbers read as the same number. To keep each, put a letter before it, such as L12345678901234567, and read the table again.",
    ]);
    assert.deepEqual(importProblems([{ ...lot, settings: 1 }, yieldOf]), ["Lot: the low value must be below the high value."]);
  });

  test("one column at most is the block, and one the whole plot; neither needs a name", () => {
    const block = { heading: "Block", name: "", kind: "text", settings: 3, role: "block" };
    const plot = { heading: "Batch", name: "", kind: "text", settings: 9, role: "whole_plot" };
    assert.deepEqual(importProblems([temp, block, plot, yieldOf]), []);
    assert.deepEqual(importProblems([temp, block, { ...block, heading: "Day" }, plot, { ...plot, heading: "Lot" }, yieldOf]), [
      "Choose one column at most as the block.",
      "Choose one column at most as the whole plot.",
    ]);
    const row = { heading: "Lot", name: "", kind: "number", settings: 16, role: "plot_row" };
    const rows = [row, { ...row, heading: "Batch" }, { ...row, heading: "Oven", role: "plot_column" }];
    assert.deepEqual(importProblems([temp, ...rows, yieldOf]), ["Choose one column at most as the plot row."]);
  });

  test("the plots are whole plots, sub-plots in them, or plot rows crossed with plot columns", () => {
    const plot = (role, heading) => ({ heading, name: "", kind: "number", settings: 16, role });
    const mixed = "Choose the whole plot alone, the whole plot and the sub-plot, or the plot row and the plot column.";
    const whole = plot("whole_plot", "Batch");
    for (const fine of [[whole], [whole, plot("sub_plot", "Tray")], [plot("plot_row", "Lot"), plot("plot_column", "Oven")]]) {
      assert.deepEqual(importProblems([temp, ...fine, yieldOf]), []);
    }
    for (const wrong of [[plot("plot_row", "Lot")], [plot("sub_plot", "Tray")], [whole, plot("plot_column", "Oven")]]) {
      assert.deepEqual(importProblems([temp, ...wrong, yieldOf]), [mixed]);
    }
  });

  test("a study measures a few responses at most", () => {
    const many = Array.from({ length: MAX_RESPONSES + 1 }, (_, i) => ({ ...yieldOf, heading: `y${i}`, name: `y${i}` }));
    assert.deepEqual(importProblems([temp, ...many]), [`A study measures at most ${MAX_RESPONSES} responses; ${MAX_RESPONSES + 1} are chosen.`]);
  });

  test("the page says what it opened, and what it left out", () => {
    assert.equal(openedWords(16, 0), "Opened your table as a study of 16 runs, taken as they are. It is saved in this browser, under Your studies.");
    assert.match(openedWords(15, 1), /1 run with no setting for some factor was left out\./);
    assert.match(openedWords(14, 2), /2 runs with no setting for some factor were left out\./);
  });
});
