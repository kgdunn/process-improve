// The review page's table of tool calls (web/second-opinion/steps.js): which rows it holds, the state of each, and the
// words and numbers a row shows.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { ENDINGS, KINDS, SETTINGS_MOST, STATES, WHY_MOST, clock, day, elapsed, ended, planned, pretty, progress, reason, recorded, settings, started, tokens } from "../../../web/second-opinion/steps.js";

const ABOUT = { evaluate_design: "Scores a design", analyze_experiment: "Fits a model" };
const CALLS = [
  { id: "T1", tool: "evaluate_design", input: { design_matrix: [{ A: -1 }, { A: 1 }], model: "interactions", metric: ["vif", "power"] } },
  { id: "T2", tool: "analyze_experiment", input: { response_column: "y", analysis_type: ["anova"] } },
];
const AT = new Date(2026, 11, 8, 9, 5, 7);

describe("the rows of the table", () => {
  test("calls known before the first runs all wait, numbered in order", () => {
    const rows = planned(CALLS, ABOUT);
    assert.deepEqual(rows.map((row) => [row.step, row.id, row.tool, row.about, row.state]), [
      [1, "T1", "evaluate_design", "Scores a design", "waiting"],
      [2, "T2", "analyze_experiment", "Fits a model", "waiting"],
    ]);
    assert.ok(rows.every((row) => row.started === null && row.ms === null));
  });

  test("a call that starts turns its own row to running, and leaves the others", () => {
    const rows = started(planned(CALLS, ABOUT), CALLS[0], ABOUT, AT);
    assert.deepEqual(rows.map((row) => row.state), ["running", "waiting"]);
    assert.equal(rows[0].started, AT);
    assert.equal(rows.length, 2, "no row is added for a call that was planned");
  });

  test("a call that was not known adds its row as it starts", () => {
    let rows = started([], CALLS[0], ABOUT, AT);
    assert.deepEqual(rows.map((row) => [row.step, row.id, row.state]), [[1, "T1", "running"]]);
    rows = ended(rows, { id: "T1", outcome: "ok", seconds: 0.0424 });
    rows = started(rows, CALLS[1], ABOUT, AT);
    assert.deepEqual(rows.map((row) => [row.step, row.id, row.state]), [[1, "T1", "ok"], [2, "T2", "running"]]);
  });

  test("a call of a reader's own review says why it is made, on one line that a row has room for", () => {
    const why = "To see whether 8 runs\n  can find an effect of 2 N.";
    const [row] = started([], { ...CALLS[0], why }, ABOUT, AT);
    assert.equal(row.why, "To see whether 8 runs can find an effect of 2 N.");
    assert.equal(ended([row], { id: "T1", outcome: "ok", seconds: 0.04 })[0].why, row.why, "it stays when the call ends");
    assert.deepEqual(planned(CALLS, ABOUT).map((each) => each.why), ["", ""], "a stored call has none");
    for (const none of [undefined, null, 7, { why: "x" }, "", "   "]) assert.equal(reason(none), "");
    const long = reason("word ".repeat(100));
    assert.ok(long.length <= WHY_MOST && long.endsWith("…"), "a long one is cut, and says so");
  });

  test("a call that ends takes the trace's outcome and Python's time, in whole milliseconds", () => {
    const rows = ended(started(planned(CALLS, ABOUT), CALLS[0], ABOUT, AT), { id: "T1", outcome: "refused", seconds: 0.0786 });
    assert.deepEqual([rows[0].state, rows[0].ms], ["refused", 79]);
    assert.equal(rows[0].started, AT, "when it started stays");
  });

  test("an outcome the table has no word for is a failure, not a blank", () => {
    assert.equal(ended(planned(CALLS, ABOUT), { id: "T1", outcome: "exploded", seconds: 0 })[0].state, "crashed");
  });

  test("a tool with no line still gets a row", () => {
    assert.equal(planned([{ id: "T1", tool: "new_tool", input: {} }], ABOUT)[0].about, "");
  });

  test("calls made before show what the record of each holds: when it started, its time and how it ended", () => {
    const made = [
      { ...CALLS[0], started: "2026-12-08T07:01:40+00:00", seconds: 0.038, outcome: "ok", output: {} },
      { ...CALLS[1], started: "2026-12-08T07:01:42+00:00", seconds: 0.0731, outcome: "refused", output: {} },
    ];
    const rows = recorded(made, ABOUT);
    assert.deepEqual(rows.map((row) => [row.step, row.id, row.state, row.ms]), [[1, "T1", "ok", 38], [2, "T2", "refused", 73]]);
    assert.deepEqual(rows.map((row) => row.started.toISOString()), ["2026-12-08T07:01:40.000Z", "2026-12-08T07:01:42.000Z"]);
    assert.equal(rows[0].about, "Scores a design");
    assert.deepEqual(recorded([], ABOUT), []);
  });

  test("each state has a word, and each ending that is not Done says what it means", () => {
    assert.deepEqual(Object.keys(STATES), ["waiting", "running", "ok", "refused", "invalid", "crashed", "stopped"]);
    assert.deepEqual(Object.keys(ENDINGS), ["refused", "invalid", "crashed"]);
  });
});

describe("a tool that is called again", () => {
  const RUNS = [{ A: -1, y: 3 }, { A: 1, y: 5 }];
  const first = { id: "T1", tool: "analyze_experiment", input: { data: RUNS, response_column: "y", model: "y ~ A", analysis_type: ["effects"] } };
  const said = (input) => planned([first, { id: "T2", tool: "analyze_experiment", input }], ABOUT)[1];

  test("says how its call differs from the one before, and not the tool's line a second time", () => {
    const row = said({ data: RUNS, response_column: "y", analysis_type: ["anova", "residual_diagnostics"] });
    assert.equal(row.about, "As step 1, with other settings");
    assert.equal(row.settings, "analysis_type: anova, residual_diagnostics · without model", "what it changed, and what it left out");
  });

  test("says so when only its data changed, or its data and its settings", () => {
    const fewer = said({ ...first.input, data: RUNS.slice(1) });
    assert.deepEqual([fewer.about, fewer.settings], ["As step 1, on other data", ""]);
    assert.equal(said({ ...first.input, data: [], model: "y ~ 1" }).about, "As step 1, on other data and with other settings");
  });

  test("a model's long formula is a setting, shown by its start", () => {
    const row = said({ ...first.input, model: `y ~ ${Array.from({ length: 12 }, (_, i) => `factor_${i}`).join(" + ")}` });
    assert.equal(row.about, "As step 1, with other settings");
    assert.equal(row.settings, "model: y ~ factor_0 + factor_1 + factor_2 + fa…");
  });

  test("a call that changed nothing says it is the same call", () => {
    assert.deepEqual([said(first.input).about, said(first.input).settings], ["The same call as step 1", ""]);
  });

  test("is told apart from the tool's last call, as its row is added, and another tool's row is not in the way", () => {
    let rows = started([], first, ABOUT, AT);
    rows = started(rows, { ...CALLS[0], id: "T2" }, ABOUT, AT);
    rows = started(rows, { id: "T3", tool: "analyze_experiment", input: { ...first.input, model: "y ~ 1" } }, ABOUT, AT);
    rows = started(rows, { id: "T4", tool: "analyze_experiment", input: { ...first.input, model: "y ~ 1" } }, ABOUT, AT);
    assert.deepEqual(rows.map((row) => row.about), ["Fits a model", "Scores a design", "As step 1, with other settings", "The same call as step 3"]);
    assert.equal(rows[2].settings, "model: y ~ 1");
  });
});

describe("a call's settings", () => {
  test("short values and short lists of words are shown; a table of runs is not", () => {
    assert.equal(settings(CALLS[0].input), "model: interactions · metric: vif, power");
  });

  test("numbers and switches are shown, nested values are not", () => {
    assert.equal(settings({ sigma: 0.4, coded: true, limits: { low: 1 }, rows: [[1, 2]] }), "sigma: 0.4 · coded: true");
  });

  test("a call with none shows none", () => {
    assert.equal(settings({ design_matrix: [{ A: 1 }] }), "");
    assert.equal(settings(), "");
  });

  test("a long line is cut, with a mark that it was", () => {
    const line = settings(Object.fromEntries(Array.from({ length: 12 }, (_, i) => [`setting_${i}`, "a value of some length"])));
    assert.equal(line.length, SETTINGS_MOST);
    assert.ok(line.endsWith("…"));
  });
});

describe("the clock", () => {
  test("how long a wait has lasted, as a stopwatch shows it", () => {
    assert.deepEqual([0, 7_400, 59_999, 60_000, 125_000, 3_600_000].map(elapsed), ["0:00", "0:07", "0:59", "1:00", "2:05", "60:00"]);
  });

  test("the time a call started, to the second, with each part in two digits", () => {
    assert.equal(clock(AT), "09:05:07");
    assert.equal(clock(new Date(2026, 0, 1, 23, 59, 0)), "23:59:00");
  });
});

describe("what the page says of a report and of a day", () => {
  test("each state a review gives a report has its words", () => {
    assert.deepEqual(Object.keys(KINDS), ["plan_only", "data_no_analysis", "analysis_done"]);
    assert.ok(Object.values(KINDS).every((words) => /^[A-Z][^.]+$/.test(words)), "the start of a sentence, with no full stop");
  });

  test("a day is written out, the same for every reader", () => {
    assert.equal(day(AT), "8 December 2026");
  });
});

describe("the line under the table", () => {
  const first = started(planned(CALLS, ABOUT), CALLS[0], ABOUT, AT);

  test("before a call runs it says how many there are, when that is known", () => {
    assert.equal(progress(planned(CALLS, ABOUT), { known: true }), "2 steps to run.");
    assert.equal(progress(planned(CALLS.slice(0, 1), ABOUT), { known: true }), "1 step to run.");
    assert.equal(progress([], { known: false }), "Waiting for the first step.");
  });

  test("while a call runs it names the step, of how many only when that is known", () => {
    assert.equal(progress(first, { known: true }), "Step 1 of 2: evaluate_design is running.");
    assert.equal(progress(started([], CALLS[0], ABOUT, AT), { known: false }), "Step 1: evaluate_design is running.");
  });

  test("between two calls it does not say the work is done", () => {
    const between = ended(first, { id: "T1", outcome: "ok", seconds: 0.04 });
    assert.equal(progress(between, { known: true }), "2 steps to run.");
  });

  test("once all have ended it adds up their time, and says how each one that is not Done ended", () => {
    let rows = ended(first, { id: "T1", outcome: "ok", seconds: 0.04 });
    rows = ended(started(rows, CALLS[1], ABOUT, AT), { id: "T2", outcome: "crashed", seconds: 0.1 });
    assert.equal(
      progress(rows, { known: true }),
      "2 steps ran on this device in 140 ms. Step 2 failed: the tool stopped on a fault of its own.",
    );
  });

  test("a review its reader stopped waits for no step", () => {
    const stopped = first.map((each) => (each.state === "running" ? { ...each, state: "stopped" } : each));
    assert.equal(progress(stopped, { known: false, quit: true }), "Step 1: evaluate_design was stopped.");
    assert.equal(progress([], { known: false, quit: true }), "No step ran.");
    assert.equal(progress([], { known: false, made: true }), "No tool was run: the review needed no calculation.");
    assert.equal(progress([], { known: false, quit: true, made: true }), "No step ran.", "a stop is said first");
    const rows = ended(started([], CALLS[0], ABOUT, AT), { id: "T1", outcome: "ok", seconds: 0.04 });
    assert.equal(progress(rows, { known: false, quit: true }), "1 step ran on this device in 40 ms.");
  });

  test("calls that were made before say when, and not that they ran here", () => {
    const rows = ended(started([], CALLS[0], ABOUT, AT), { id: "T1", outcome: "ok", seconds: 0.04 });
    assert.equal(progress(rows, { known: true, recorded: AT }), "1 step ran on 8 December 2026, when the review was made, in 40 ms.");
  });
});

describe("a call's input or output, laid out to be read", () => {
  const INPUT = { design_matrix: [{ A: -1, B: 1, y: 45.2 }, { A: 1, B: 1, y: 51 }], model: "y ~ A*B", metric: Array(9).fill("degrees_of_freedom"), alpha: 0.05, center: null, robust: true };

  test("what fits stays on one line, so a run is a line, and what does not is set in under its key", () => {
    assert.equal(pretty({ A: -1, B: 1 }), '{"A": -1, "B": 1}');
    const lines = pretty(INPUT).split("\n");
    assert.deepEqual(lines.slice(0, 5), ["{", '  "design_matrix": [{"A": -1, "B": 1, "y": 45.2}, {"A": 1, "B": 1, "y": 51}],', '  "model": "y ~ A*B",', '  "metric": [', '    "degrees_of_freedom",']);
    assert.deepEqual(lines.slice(-5), ["  ],", '  "alpha": 0.05,', '  "center": null,', '  "robust": true', "}"]);
    assert.ok(pretty({ matrix: Array(12).fill(Array(12).fill(0.5)) }).split("\n").length === 16, "a matrix is a line for each of its rows");
  });

  test("it is still the same JSON, whatever it holds", () => {
    const odd = { 'a "quoted" key': "a \"quoted\" text: with 12, true and null\nand a second line", nested: [[], {}, [[1e-7, -2.5e+21]]], "": 0 };
    for (const value of [INPUT, odd, [], {}, 3, null, [INPUT, odd]]) assert.deepEqual(JSON.parse(pretty(value)), value);
    for (const width of [1, 20, 200]) assert.deepEqual(JSON.parse(pretty(INPUT, width)), INPUT);
  });

  test("a text that is the whole of it is shown as it is", () => {
    assert.equal(pretty("The tool refused:\nno column named y"), "The tool refused:\nno column named y");
  });

  test("its pieces are the text, whole, each named for its color", () => {
    const text = pretty({ model: "y ~ A:B", "a key: with a colon": [1, -2.5e-3, true, null], note: 'she said "12" and null' });
    const pieces = tokens(text);
    assert.equal(pieces.map(([, piece]) => piece).join(""), text);
    const named = (kind) => pieces.filter(([each]) => each === kind).map(([, piece]) => piece);
    assert.deepEqual(named("key"), ['"model"', '"a key: with a colon"', '"note"']);
    assert.deepEqual(named("string"), ['"y ~ A:B"', '"she said \\"12\\" and null"'], "a number or a word inside a text is text");
    assert.deepEqual(named("number"), ["1", "-0.0025"]);
    assert.deepEqual(named("word"), ["true", "null"]);
  });
});
