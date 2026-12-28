// web/python.js: the code each "Show Python code" panel writes, as text. That the code runs and
// reproduces the page is checked by tests/web/page/test_python_panels.py.

import assert from "node:assert/strict";
import { afterEach, describe, test } from "node:test";

import { analyseCode, balanceCode, bestCode, compareCode, cumulative, designCode, figureCode, notebook, ownFigureCode, resultsCode, whatIfCode } from "../../../web/python.js";
import { setColourMap } from "../../../web/charts.js";
import { DEFAULT_SIGNIFICANCE, setSignificance } from "../../../web/numbers.js";

const FACTORS = [
  { name: "T", low: 150, high: 200, units: "degC" },
  { name: "P", low: 1, high: 3, units: "" },
];

describe("the design", () => {
  test("its factors, units only where given, and its options in the order the page holds them", () => {
    const code = designCode({ design_type: "ccd", factors: FACTORS, options: { random_state: 42, alpha: "rotatable" } });
    assert.match(code, /Factor\(name="T", low=150, high=200, units="degC"\),/);
    assert.match(code, /Factor\(name="P", low=1, high=3\),/);
    assert.match(code, /generate_design\(factors, design_type="ccd", random_state=42, alpha="rotatable"\)/);
  });

  test("the limits on the settings, one to a line, which the design keeps to; a limit's note stays on the page", () => {
    const constraints = [{ expression: "T + 25 * P <= 250", type: "linear", note: "the product chars" }, { expression: "T * F <= 3600", type: "nonlinear" }];
    const code = designCode({ design_type: "d_optimal", factors: FACTORS, options: { random_state: 1 }, constraints });
    assert.match(code, /constraints = \[ {2}# the settings that can be run, in the factors' own units\n {4}"T \+ 25 \* P <= 250",\n {4}"T \* F <= 3600",\n\]/);
    assert.match(code, /generate_design\(factors, design_type="d_optimal", constraints=constraints, random_state=1\)/);
    assert.doesNotMatch(code, /product chars/);
    assert.doesNotMatch(designCode({ design_type: "ccd", factors: FACTORS, options: {} }), /constraints/);
  });

  test("Python's True, False and None, and no option left undefined", () => {
    const code = designCode({ design_type: "d_optimal", factors: FACTORS, options: { a: true, b: false, c: null, d: undefined } });
    assert.match(code, /a=True, b=False\)/);
  });

  test("a string is written as typed, even when it holds the words true, false or null", () => {
    const factors = [{ name: "S", low: "true", high: "null or false", units: "" }];
    const code = designCode({ design_type: "full_factorial", factors, options: { note: 'said "null"' } });
    assert.match(code, /levels=\["true", "null or false"\]/);
    assert.match(code, /note="said \\"null\\""\)/);
  });

  test("a Taguchi array at three levels gives each numeric factor its low, center and high values as its levels", () => {
    const factors = [...FACTORS, { name: "S", low: "A", high: "B", units: "" }];
    const code = designCode({ design_type: "taguchi", factors, options: { random_state: 42, n_levels: 3 } });
    assert.match(code, /factors = \[ {2}# each numeric factor at its low, center and high values\n/);
    assert.match(code, /Factor\(name="T", low=150, high=200, levels=\[150, 175, 200\], units="degC"\),/);
    assert.match(code, /Factor\(name="S", type="categorical", levels=\["A", "B"\]\),/);
    assert.match(code, /generate_design\(factors, design_type="taguchi", random_state=42\)/, "n_levels is the page's, not the library's");
    const two = designCode({ design_type: "taguchi", factors: FACTORS, options: { random_state: 42 } });
    assert.doesNotMatch(two, /levels=/);
  });

  test("lists and dicts written item by item, as Python writes them", () => {
    const options = { a: [1, 2.5, null, true], b: { x: [false], y: "null", z: undefined }, c: [[]] };
    const code = designCode({ design_type: "d_optimal", factors: FACTORS, options });
    assert.match(code, /a=\[1, 2\.5, None, True\], b=\{"x": \[False\], "y": "null"\}, c=\[\[\]\]\)/);
  });
});

describe("the results", () => {
  const design = {
    spec: { factors: [FACTORS[0], { name: "S", low: "A", high: "B", units: "" }], response: "Yield", options: { n_blocks: 2 } },
    columns: ["Std order", "Run order", "T", "S", "Block", "Yield"],
    rows: [
      [2, 1, 200, "A", 1, null],
      [1, 2, 150, "B", 2, null],
    ],
  };

  test("the run sheet as the page lists it, its settings coded as the page codes them", () => {
    const code = resultsCode(design, [61.5, null]);
    assert.match(code, /"T": \[200, 150\],\n {8}"S": \["A", "B"\],\n {8}"Block": \[1, 2\],\n {8}"Yield": \[61\.5, None\],/);
    assert.match(code, /"T": \(runs\["T"\] - 175\) \/ 25,/);
    assert.match(code, /"S": runs\["S"\]\.map\(\{"A": -1\.0, "B": 1\.0\}\),/);
    assert.match(code, /"Block": runs\["Block"\],/);
    assert.match(code, /y = runs\["Yield"\]$/);
  });

  test("a simulation names its process, noise and seed, and rounds as the page does", () => {
    const simulation = { truth: [{ term: "T", coefficient: 4 }, { term: "I(T ** 2)", coefficient: -2.25 }], sigma: 0.5, seed: 3 };
    const code = resultsCode(design, [1, 2], simulation);
    assert.doesNotMatch(code, /"Yield":/, "the results come from the process");
    assert.match(code, /"I\(T \*\* 2\)": -2.25,/);
    assert.match(code, /sigma=0.5,/);
    assert.match(code, /runs\["Yield"\] = process\.simulate\(X, random_state=3\)\.round\(3\) .*\ny = runs\["Yield"\]$/);
  });

  test("the response is named in the reader's words and units beside y", () => {
    const described = { ...design, spec: { ...design.spec, response_info: { label: "Yield of the reactor", units: "%" } } };
    assert.match(resultsCode(described, [61.5, null]), /y = runs\["Yield"\]  # Yield of the reactor, in %$/);
    const simulated = resultsCode(described, [1, 2], { truth: [{ term: "T", coefficient: 4 }], sigma: 1, seed: 3 });
    assert.match(simulated, /# Yield of the reactor, in %, simulated from a known process\nruns\["Yield"\] = process\.simulate/);
    const unitless = { ...design, spec: { ...design.spec, response_info: { label: "Hardness" } } };
    assert.match(resultsCode(unitless, [1, 2]), /y = runs\["Yield"\]  # Hardness$/);
  });

  test("a center at zero, a negative one, and a half-range of one, written plainly", () => {
    const factors = [
      { name: "A", low: -1, high: 1 },
      { name: "B", low: -10, high: -6 },
    ];
    const plain = { spec: { factors, options: {} }, columns: ["A", "B"], rows: [[-1, -10]] };
    const code = resultsCode(plain, [1]);
    assert.match(code, /"A": runs\["A"\],/);
    assert.match(code, /"B": \(runs\["B"\] \+ 8\) \/ 2,/);
  });

  test("a long run sheet wraps its columns", () => {
    const rows = Array.from({ length: 40 }, (_, i) => [150 + i]);
    const long = { spec: { factors: [FACTORS[0]], options: {} }, columns: ["T"], rows };
    const lines = resultsCode(long, rows.map(() => 1)).split("\n");
    assert.ok(lines.every((line) => line.length <= 100));
  });
});

describe("the code of one figure", () => {
  const surface = { plot_type: "contour", factors_to_plot: ["T", "P"], hold_values: { F: 0.6 } };

  test("asks the library for what the page asked it for, from the fit and its residuals", () => {
    const code = figureCode("Fitted response surface", surface, "quadratic", true, { response: "Yield" });
    assert.match(code, /^import plotly\.graph_objects as go\nfrom process_improve\.experiments import analyze_experiment, visualize_doe\n/);
    assert.match(code, /# The figure "Fitted response surface", as the library draws it/);
    assert.match(code, /X, y, model="quadratic", analysis_type=\["coefficients", "residual_diagnostics"\], coding="actual",/);
    assert.match(code, /^drawn\.pop\("factor_coding", None\) {2}# X is in coded units/m, "the axes are the page's coded units");
    assert.match(code, /visualize_doe\(\n {4}plot_type="contour",\n {4}factors_to_plot=\["T", "P"\],\n {4}hold_values=\{"F": 0\.6\},\n/);
    assert.match(code, /design_data=X\.assign\(\*\*\{"Yield": y\}\)\.to_dict\("records"\),\n {4}response_column="Yield",/);
    assert.match(code, /figure = go\.Figure\(chart\["plotly"\]\)\nfigure\.show\(\)$/);
  });

  test("a figure of the residuals asks for no factors", () => {
    const code = figureCode("Residuals against fitted values", { plot_type: "residuals_vs_fitted" }, "T + P", true, { response: "y" });
    assert.doesNotMatch(code, /factor_coding/, "no factor is drawn");
    assert.match(code, /visualize_doe\(\n {4}plot_type="residuals_vs_fitted",\n {4}analysis_results=drawn,/);
  });

  test("the half-normal plot is drawn from the effects and Lenth's margins", () => {
    const code = figureCode("Half-normal plot of the effects", { plot_type: "half_normal" }, "A + B", true, { response: "y" });
    assert.match(code, /X, y, model="A \+ B", analysis_type=\["effects", "lenth_method"\],\n\)/);
    assert.doesNotMatch(code, /coding=/);
  });

  test("leaves out the runs still to do, and fits on the scale the page fits on", () => {
    const spec = { response: "Yield", analysis_transforms: { Yield: "log" } };
    const code = figureCode("Each factor's effect on the prediction", { plot_type: "perturbation" }, "T + P", false, spec);
    assert.match(code, /X\[done\], np\.log\(y\[done\]\), model="T \+ P"/);
    assert.match(code, /design_data=X\[done\]\.assign\(\*\*\{"Yield": np\.log\(y\[done\]\)\}\)\.to_dict\("records"\)/);
  });

  test("shades the settings a study's limits rule out, as the page does, from step 1's limits (#1242)", () => {
    const limited = { response: "y", constraints: [{ expression: "T + P <= 1" }] };
    const shaded = figureCode("Fitted response surface", { ...surface, region_given: {} }, "T + P", true, limited);
    assert.match(shaded, /^from process_improve\.experiments import DesignRegion, analyze_experiment, visualize_doe$/m);
    assert.match(shaded, /^ {4}region=DesignRegion\(factors, constraints\),/m);
    assert.doesNotMatch(shaded, /region_given/, "the levels are the region's, not an argument of the plot");
    const atLevel = figureCode("Fitted response surface", { ...surface, region_given: { RM: "A" } }, "T + P", true, limited);
    assert.match(atLevel, /region=DesignRegion\(factors, constraints\)\.given\(\*\*\{"RM": "A"\}\),/);
    assert.doesNotMatch(figureCode("Fitted response surface", surface, "T + P", true, limited), /DesignRegion/, "a surface the page draws unshaded");
  });

  test("numbers each residual by its run's place in the run order, as the page does (#1242)", () => {
    const code = figureCode("Residuals in the order the runs were made", { plot_type: "residuals_vs_order", run_order: [3, 1, 4] }, "T + P", false);
    assert.match(code, /^run_order = \[3, 1, 4\]$/m);
    assert.match(code, /design_data=X\[done\]\.assign\(\*\*\{"y": y\[done\]\}, RunOrder=run_order\)/);
    assert.doesNotMatch(code, /run_order=\[/, "no argument of the plot");
    assert.match(code, /^# Each run's number in the order the runs were made, as the run sheet lists it\.$/m);
    const imported = { design_type: "given", response: "y", options: { order_unknown: true } };
    const unknown = figureCode("Residuals in the order of the table", { plot_type: "residuals_vs_order", run_order: [1, 2, 3] }, "T + P", false, imported);
    assert.match(unknown, /^# Each run's number in the order of the table, as the run sheet lists it\.$/m);
    assert.doesNotMatch(unknown, /order the runs were made/);
  });

  test("follows the analysis's code as one script, each import once", () => {
    const script = cumulative(analyseCode("T + P"), figureCode("A figure", { plot_type: "perturbation" }, "T + P"));
    assert.equal(script.match(/^from process_improve\.experiments import .*$/gm).length, 1);
    assert.match(script, /^import plotly\.graph_objects as go\nfrom process_improve\.experiments import analyze_experiment, visualize_doe\n\nanalysis = /);
  });
});

describe("the analysis and the comparison", () => {
  test("the analysis fits the model the page fitted, to the runs with a result", () => {
    assert.match(analyseCode("quadratic"), /analyze_experiment\(\n {4}X, y, model="quadratic"/);
    const partial = analyseCode("Block + T + S", false);
    assert.match(partial, /done = y\.notna\(\)/);
    assert.match(partial, /X\[done\], y\[done\], model="Block \+ T \+ S"/);
    assert.doesNotMatch(partial, /evaluate_design/, "no VIFs unless the page shows them");
  });

  test("a pass and fail result or a count is fitted by the generalized linear model Learn fits", () => {
    const spec = (info) => ({ design_type: "full_factorial", factors: FACTORS, response: "Passed", response_info: info });
    const twenty = analyseCode("T + P", true, spec({ label: "Passed", kind: "pass_fail", trials: 20 }));
    assert.match(twenty, /X, y, model="T \+ P", analysis_type="glm",\n {4}family="binomial", trials=20, {2}# y is how many of the 20 units/);
    assert.match(twenty, /coding="actual"/);
    assert.match(twenty, /\nglm = analysis\["glm"\]\n/);
    assert.doesNotMatch(twenty, /lack_of_fit|anova/, "a least-squares fit's tables are not the model's");
    assert.match(analyseCode("T", true, spec({ kind: "pass_fail", trials: 1 })), /family="binomial", {2}# y is 1 for a pass, 0 for a fail/);
    const counted = analyseCode("T", false, spec({ kind: "count" }));
    assert.match(counted, /X\[done\], y\[done\], model="T", analysis_type="glm",\n {4}family="poisson",/);
    assert.match(counted, /fitted mean count/);
  });

  test("the VIFs the page shows, from the same runs and terms the analysis fitted", () => {
    const code = analyseCode("main_effects", true, null, "A + B + C");
    assert.match(code, /^from process_improve\.experiments import analyze_experiment, evaluate_design$/m);
    assert.match(code, /\nvif = evaluate_design\(X, model="A \+ B \+ C", metric="vif"\)\["vif"\]\nprint\(vif\)$/);
    const partial = analyseCode("Block + T + S", false, null, "Block + T + S");
    assert.match(partial, /evaluate_design\(X\[done\], model="Block \+ T \+ S", metric="vif"\)/);
  });

  test("the notebook's analysis cell is the analysis panel's, its VIFs with it", () => {
    const design = { spec: { design_type: "full_factorial", factors: FACTORS, options: {} }, columns: ["T", "P"], rows: [[150, 1]] };
    const campaign = { title: "A study", design, responses: [1], sources: ["entered"], simulation: null, url: "https://example.org/" };
    const cell = (book) => book.cells.at(-1).source.join("");
    assert.equal(cell(notebook({ ...campaign, model: "T + P", vifModel: "T + P" })), analyseCode("T + P", true, null, "T + P"));
    assert.equal(cell(notebook({ ...campaign, model: "T + P" })), analyseCode("T + P", true));
  });

  test("the notebook draws each figure in a cell of its own, after the analysis the figure is of", () => {
    const design = { spec: { design_type: "full_factorial", factors: FACTORS, options: {} }, columns: ["T", "P"], rows: [[150, 1]] };
    const campaign = { title: "A study", design, responses: [1], sources: ["entered"], simulation: null, url: "https://example.org/", model: "T + P" };
    const codes = [{ title: "Coefficients", code: "figure = 1" }, { title: "Résidus", code: "figure = 2" }];
    const { cells } = notebook({ ...campaign, figures: { response: "y", codes } });
    const last = cells.slice(-4);
    assert.deepEqual(last.map((cell) => cell.cell_type), ["markdown", "code", "markdown", "code"]);
    assert.deepEqual(last.map((cell) => cell.source.join("")), ["### Coefficients", "figure = 1", "### Résidus", "figure = 2"]);
    assert.deepEqual(last.map((cell) => cell.id), ["figure-step-1", "figure-1", "figure-step-2", "figure-2"], "ASCII, as nbformat asks");
    assert.equal(notebook({ ...campaign, figures: { response: "another", codes } }).cells.length, cells.length - 4);
    assert.equal(notebook({ ...campaign, figures: null }).cells.length, cells.length - 4);
  });

  test("a figure the page draws itself has Plotly's code, and none when the page could not have drawn it", () => {
    const spec = { response: "y", response_info: { label: "Yield", units: "%" }, factors: FACTORS };
    const code = ownFigureCode("coefficients", "Coefficients", spec);
    assert.match(code, /^import plotly\.graph_objects as go\n\n# The figure "Coefficients": /);
    assert.match(code, /xaxis_title="Coefficient: Yield \[%\]", yaxis_title="Term"\)\nfigure\.show\(\)$/);
    assert.match(ownFigureCode("coefficients", "Coefficients", { ...spec, analysis_transforms: { y: "log" } }), /on the scale the model is fitted on/);
    for (const key of ["true_contour", "true_ternary", "cox", "contour", "no such figure"]) assert.equal(ownFigureCode(key, "A figure", spec), null, key);
    const cox = { reference: { A: 0.5, B: 0.5 }, traces: [{ component: "A", change: [-0.5, 0, 0.5] }, { component: "B", change: [-0.2, 0.1] }] };
    const traces = ownFigureCode("cox", "Traces", spec, { cox });
    assert.match(traces, /^spans = \{"A": \[-0\.5, 0\.5\], "B": \[-0\.2, 0\.1\]\}/m);
    assert.match(traces, /^ {4}change = np\.linspace\(start, stop, 41\)$/m);
    assert.match(ownFigureCode("cox", "Traces", spec, { cox: { ...cox, through: "best" } }), /np\.unique\(np\.append\(np\.linspace\(start, stop, 41\), 0\.0\)\)/);
  });

  test("the steps as one script: their imports first, merged, then each step in turn", () => {
    const code = cumulative(
      "import pandas as pd\nfrom m import b\n\nx = 1",
      "from m import a, b\nimport numpy as np\n\ny = 2",
    );
    assert.equal(code, "import numpy as np\nimport pandas as pd\nfrom m import a, b\n\nx = 1\n\ny = 2");
  });

  test("a categorical factor's levels in the design", () => {
    const code = designCode({ design_type: "full_factorial", factors: [{ name: "S", low: "A", high: "B" }], options: {} });
    assert.match(code, /Factor\(name="S", type="categorical", levels=\["A", "B"\]\),/);
  });

  test("the confirmation runs are left out of the runs the model is fitted to, and the code says so", () => {
    const sheet = {
      spec: { factors: FACTORS, response: "y", options: {} },
      columns: ["Std order", "Run order", "T", "P", "y", "Confirmation run"],
      rows: [
        [1, 1, 150, 1, null, null],
        [2, 2, 200, 3, null, null],
        [null, 3, 200, 1, null, "yes"],
      ],
    };
    const code = resultsCode(sheet, [10, 20, 30]);
    assert.match(code, /"T": \[150, 200\],/);
    assert.match(code, /"y": \[10, 20\],/);
    assert.match(code, /# The confirmation runs are left out: they test the model, so they do not enter its fit\./);
    assert.doesNotMatch(resultsCode({ ...sheet, rows: sheet.rows.slice(0, 2) }, [10, 20]), /confirmation/);
  });

  test("the comparison generates each design with its own options", () => {
    const designs = [
      { label: "Full factorial", design_type: "full_factorial", options: { n_center_points: 3 } },
      { label: "D-optimal", design_type: "d_optimal" },
    ];
    const code = compareCode(FACTORS, designs, "main_quadratic");
    assert.match(code, /"Full factorial": generate_design\(factors, design_type="full_factorial", n_center_points=3\),/);
    assert.match(code, /"D-optimal": generate_design\(factors, design_type="d_optimal"\),/);
    assert.match(code, /compare_designs\(designs, model="main_quadratic"\)/);
    assert.doesNotMatch(code, /three_levels/, "the factors at three levels only when a design takes them");
  });

  test("a Taguchi array at three levels is made from the factors at their low, center and high values", () => {
    const designs = [
      { label: "Full factorial", design_type: "full_factorial", options: { n_center_points: 3 } },
      { label: "Taguchi", design_type: "taguchi", options: { random_state: 42, n_levels: 3 } },
    ];
    const code = compareCode(FACTORS, designs, "main_quadratic");
    assert.match(code, /three_levels = \[ {2}# each numeric factor at its low, center and high values\n/);
    assert.match(code, /Factor\(name="P", low=1, high=3, levels=\[1, 2, 3\]\),/);
    assert.match(code, /"Full factorial": generate_design\(factors, design_type="full_factorial", n_center_points=3\),/);
    assert.match(code, /"Taguchi": generate_design\(three_levels, design_type="taguchi", random_state=42\),/);
  });
});

describe("the best settings", () => {
  const spec = { factors: [...FACTORS, { name: "S", low: "A", high: "B" }], response: "Yield", options: {} };
  const goal = { response: "Yield", goal: "maximize", low: 35.925, high: 87.975 };
  const best = { coded: { T: 1, P: -1, S: 1 }, search: { held: {}, goal } };

  test("the optimizer on step 3's model, with the goal's limits as the page set them", () => {
    const code = bestCode({ ...best, spec: undefined }, { ...spec, factors: FACTORS }, "quadratic");
    assert.match(code, /^import pandas as pd\nfrom process_improve\.experiments import analyze_experiment, optimize_responses\n/);
    assert.match(code, /goal = \{"response": "Yield", "goal": "maximize", "low": 35\.925, "high": 87\.975\}/);
    assert.match(code, /"coefficients": analysis\["coefficients"\],/);
    assert.match(code, /"factor_names": \["T", "P"\],/);
    assert.match(code, /factor_ranges=\{"T": \{"low": 150, "high": 200\}, "P": \{"low": 1, "high": 3\}\},/);
    assert.match(code, /print\(best\["predicted_responses"\]\["Yield"\]\)/);
    assert.match(code, /analyze_experiment\(X, y, model="quadratic", analysis_type="prediction", new_points=at\)/);
    assert.doesNotMatch(code, /math|held_at|DesignRegion/);
  });

  test("a categorical factor held at the level the page found best, as the page holds it", () => {
    const code = bestCode({ ...best, search: { held: { S: 1 }, goal } }, spec, "interactions", false);
    assert.match(code, /^import math\n/);
    assert.match(code, /# The page tried each level and found S at B best: the model is held there\./);
    assert.match(code, /def held_at\(coefficients, held\):/);
    assert.match(code, /coefficients = held_at\(analysis\["coefficients"\], \{"S": 1\}\)/);
    assert.match(code, /"coefficients": coefficients,/);
    assert.match(code, /at = pd\.DataFrame\(\[\{\*\*best\["optimal_coded"\], \*\*\{"S": 1\}\}\]\)/);
    assert.match(code, /analyze_experiment\(X\[done\], y\[done\]/, "the runs still to do left out, as in step 3");
  });

  test("the blocks held at the average block", () => {
    const code = bestCode({ ...best, search: { held: { Block1: 0 }, goal } }, { ...spec, factors: FACTORS }, "Block + T");
    assert.match(code, /# The blocks are held at the average block, as the equation is\./);
  });

  test("inside the limits on the settings", () => {
    const limited = { ...spec, factors: FACTORS, constraints: [{ expression: "T + 25 * P <= 215" }] };
    const code = bestCode(best, limited, "quadratic");
    assert.match(code, /from process_improve\.experiments import DesignRegion, analyze_experiment, optimize_responses/);
    assert.match(code, /region=DesignRegion\(factors, constraints\),/);
  });

  test("every factor in the model categorical: the prediction at the levels the page compared", () => {
    const code = bestCode({ coded: { S: 1 }, search: { held: { S: 1 }, goal: null } }, { ...spec, factors: [spec.factors[2]] }, "main_effects");
    assert.doesNotMatch(code, /optimize_responses/);
    assert.match(code, /at = pd\.DataFrame\(\[\{"S": 1\}\]\)/);
  });
});

describe("a mixture", () => {
  const spec = {
    design_type: "simplex_lattice",
    factors: [
      { name: "A", low: 0, high: 1, units: "" },
      { name: "B", low: 0.1, high: 0.9, units: "%" },
      { name: "C", low: 0, high: 1, units: "" },
    ],
    response: "y",
    options: { random_state: 42, model_type: "scheffe_quadratic" },
  };

  test("its components, each a proportion, and the library's mixture design for its model", () => {
    const code = designCode(spec);
    assert.match(code, /Factor\(name="A", type="mixture", low=0, high=1\),/);
    assert.match(code, /Factor\(name="B", type="mixture", low=0.1, high=0.9, units="%"\),/);
    assert.match(code, /generate_design\(factors, design_type="mixture", random_state=42, model_type="scheffe_quadratic"\)/);
  });

  test("its proportions are fitted as they are, not coded", () => {
    const design = { spec, columns: ["Std order", "Run order", "A", "B", "C", "y"], rows: [[1, 1, 0.5, 0.5, 0, null]] };
    const code = resultsCode(design, [31.5]);
    assert.match(code, /# The proportions, as the Scheffé model is fitted: a mixture's components are not coded\./);
    assert.match(code, / {8}"A": runs\["A"\],/);
    assert.doesNotMatch(code, /- 0.5/);
  });

  test("its best blend, searched over the region of blends step 1's components make", () => {
    const goal = { response: "y", goal: "maximize", low: -300, high: 300 };
    const code = bestCode({ coded: { A: 0.5, B: 0.5, C: 0 }, search: { held: {}, goal } }, spec, "scheffe_quadratic");
    assert.match(code, /^import pandas as pd\nfrom process_improve\.experiments import DesignRegion, analyze_experiment, optimize_responses\n/);
    assert.match(code, /goal = \{"response": "y", "goal": "maximize", "low": -300, "high": 300\}/);
    assert.match(code, /"factor_names": \["A", "B", "C"\],/);
    assert.match(code, /region=DesignRegion\(factors\), {2}# the blends: each component between its bounds/);
    assert.doesNotMatch(code, /factor_ranges/, "a component's bounds are the region's, not a range to code from");
    assert.match(code, /analysis_type="prediction", coding="actual", new_points=at/);
  });

  test("its balance, over the same region of blends", () => {
    const goals = [
      { response: "Hardness", goal: "maximize", low: 47, high: 55, weight: 1, importance: 3, shape: "even" },
      { response: "Cost", goal: "minimize", low: 46, high: 53, weight: 1, importance: 3, shape: "even" },
    ];
    const formulas = { Hardness: "scheffe_quadratic", Cost: "scheffe_linear" };
    const code = balanceCode({ search: { held: {}, goals, formulas } }, spec);
    assert.match(code, /^from process_improve\.experiments import DesignRegion, analyze_experiment, optimize_responses\n/);
    assert.match(code, /# Each response with a goal, fitted with its own Scheffé model to the runs that have its result\./);
    assert.match(code, /for name, model in \{"Hardness": "scheffe_quadratic", "Cost": "scheffe_linear"\}\.items\(\):/);
    assert.match(code, /region=DesignRegion\(factors\), {2}# the blends/);
    assert.doesNotMatch(code, /factor_ranges|held_at|"shape"|never 0/);
    assert.match(code, /print\(balanced\["optimal_coded"\]\) {2}# the balanced blend/);
  });

  test("a goal on the smooth curve is written by the library's name for it, without a weight", () => {
    const goals = [
      { response: "Hardness", goal: "maximize", low: 47, high: 55, importance: 3, shape: "smooth" },
      { response: "Cost", goal: "minimize", low: 46, high: 53, weight: 2, importance: 3, shape: "more" },
    ];
    const formulas = { Hardness: "scheffe_quadratic", Cost: "scheffe_linear" };
    const code = balanceCode({ search: { held: {}, goals, formulas } }, spec);
    assert.match(code, /\{"response": "Hardness", "goal": "maximize", "low": 47, "high": 55, "importance": 3, "shape": "smooth"\},/);
    assert.match(code, /\{"response": "Cost", "goal": "minimize", "low": 46, "high": 53, "weight": 2, "importance": 3\},/);
    assert.match(code, /# A goal of shape "smooth" is on a curve with no cut-off: 0\.37 at the end of its range to stay clear of/);
  });
});

describe("a study judged at a level of its own", () => {
  afterEach(() => setSignificance(DEFAULT_SIGNIFICANCE));
  const surface = { plot_type: "contour", factors_to_plot: ["T", "P"] };

  test("at 0.05 the code names no level, as the library's own is 0.05", () => {
    const code = cumulative(analyseCode("T + P"), figureCode("Fitted response surface", surface, "T + P", true, { response: "y" }));
    assert.doesNotMatch(code, /significance_level|confidence_level/);
  });

  test("at another level each call of the library is given it, under the name that function has for it", () => {
    setSignificance(0.01);
    assert.match(analyseCode("quadratic"), /coding="actual",.*\n {4}significance_level=0\.01,\n\)/);
    const figure = figureCode("Fitted response surface", surface, "T + P", true, { response: "y" });
    assert.match(figure, /drawn = analyze_experiment\(\n.*\n {4}significance_level=0\.01,\n\)/);
    assert.match(figure, /\n {4}confidence_level=0\.99,\n\)/);
    assert.match(compareCode(FACTORS, [{ label: "A", design_type: "ccd", options: {} }], "quadratic"), /compare_designs\(designs, model="quadratic", significance_level=0\.01\)/);
    setSignificance(0.1);
    assert.match(analyseCode("quadratic"), /\n {4}significance_level=0\.1,\n\)/);
    assert.match(figureCode("Fitted response surface", surface, "T + P", true, { response: "y" }), /confidence_level=0\.9,/);
  });
});

describe("a study's color map", () => {
  afterEach(() => setColourMap(undefined));
  const blend = { response: "y", factors: ["A", "B", "C"].map((name) => ({ name, low: 0, high: 1 })) };
  const scale = () => ownFigureCode("ternary", "The blends", blend).match(/"colorscale": (colorscale\([^)]*\))/)[1];

  test("batlow as it comes is the library's own, so the code names no map", () => {
    assert.equal(scale(), "colorscale()");
  });

  test("another map is named, and a flipped map is drawn from its other end", () => {
    setColourMap("lajolla");
    assert.equal(scale(), 'colorscale("lajolla")');
    setColourMap("lajolla", true);
    assert.equal(scale(), 'colorscale("lajolla", dark_page=True)');
    setColourMap("batlow", true);
    assert.equal(scale(), "colorscale(dark_page=True)");
  });

  test("a surface the library draws in batlow is redrawn in the study's map, as the page draws it", () => {
    const surface = { plot_type: "contour", factors_to_plot: ["T", "P"] };
    const recoloured = /^ {8}trace\.colorscale = colorscale\("devon"\)$/m;
    assert.doesNotMatch(figureCode("Fitted", surface, "T + P", true, { response: "y" }), /colorscale/, "batlow as it comes");
    setColourMap("devon");
    const code = figureCode("Fitted", surface, "T + P", true, { response: "y" });
    assert.match(code, /^from process_improve\.visualization\.colors import colorscale$/m);
    assert.match(code, /^batlow = \[tuple\(stop\) for stop in colorscale\(\)\]\nfor trace in figure\.data:\n/m);
    assert.match(code, /^ {4}if "colorscale" in trace and list\(trace\.colorscale or \[\]\) == batlow:\n {8}trace\.colorscale = colorscale\("devon"\)\nfigure\.show\(\)$/m);
    assert.match(figureCode("A surface", { plot_type: "surface_3d" }, "T + P", true, { response: "y" }), recoloured);
    assert.doesNotMatch(figureCode("Residuals", { plot_type: "residuals_vs_fitted" }, "T + P"), /colorscale/, "no surface");
  });
});

describe("the settings of What if, in the comment above their columns", () => {
  test("to four figures, or to a hundredth of a narrow range far from zero", () => {
    const factors = [{ name: "Q", low: 1000, high: 1005, units: "kPa" }, { name: "P", low: 1, high: 3, units: "" }, { name: "Z", low: -1, high: 1, units: "" }];
    const code = whatIfCode({ factors, response: "y" }, { y: "Q + P" }, { Q: 0, P: 0.1, Z: 0 }, { Q: 1002.5, P: 2.12345, Z: 0 });
    assert.match(code, /^# The settings, Q = 1002\.5 kPa, P = 2\.123, Z = 0, in coded units as the columns of X\.$/m);
  });
});
