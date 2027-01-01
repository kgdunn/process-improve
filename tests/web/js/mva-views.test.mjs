// web/mva/views.js and web/mva/link.js: the linked figures, and how the reader's lasso reaches the store.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { bindView, idsOf, modeOf } from "../../../web/mva/link.js";
import { Selection } from "../../../web/mva/selection.js";
import {
  CATEGORY_COLOURS,
  FADED,
  MARKER,
  SIGN_COLOURS,
  WEBGL_ABOVE,
  barFigure,
  chooseLabels,
  closedSentence,
  columnsSentence,
  columnsTitle,
  componentTitle,
  componentsFigure,
  componentsSentence,
  contributionItems,
  encodingKind,
  explanationSentence,
  explanationTable,
  extent,
  fewerComponents,
  fittedFrom,
  goneSentence,
  labelPositions,
  largestShift,
  loadingFigure,
  markerSizes,
  percents,
  plain,
  pointStyles,
  projectSentence,
  chartNote,
  sameModel,
  scatterFigure,
  scoreFigure,
  sequenceFigure,
  speLimits,
  t2Ellipses,
  t2Limits,
  viridis,
} from "../../../web/mva/views.js";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

/** A score plot's points: a cloud, and three far away. */
const cloud = () => {
  const points = [];
  for (let i = 0; i < 30; i += 1)
    points.push({ id: String(i), x: Math.cos(i) * 0.5, y: Math.sin(2 * i) * 0.5, label: `B${i}` });
  points.push(
    { id: "52", x: 4, y: 3, label: "B52" },
    { id: "53", x: 4.5, y: 3.2, label: "B53" },
    { id: "54", x: 5, y: 3.5, label: "B54" },
  );
  return points;
};

const state = (overrides = {}) => ({ selected: new Set(), hovered: null, excluded: new Set(), sets: [], ...overrides });

describe("encodings", () => {
  test("an axis title carries the percent of variance in square brackets", () => {
    assert.equal(componentTitle("t", 1, 0.2771), "t1 [27.7%]");
    assert.equal(componentTitle("p", 2, Number.NaN), "p2");
  });

  test("numbers encode on a scale, anything else as categories", () => {
    assert.equal(encodingKind([1, 2.5, null]), "number");
    assert.equal(encodingKind([1, "A"]), "category");
    assert.equal(encodingKind([null, ""]), "category");
  });

  test("marker area, not diameter, is in proportion to the value", () => {
    const [small, middle, large] = markerSizes([0, 5, 10]);
    assert.equal(small, MARKER.min);
    assert.equal(large, MARKER.max);
    const area = (d) => d * d;
    assert.ok(Math.abs(area(middle) - (area(small) + area(large)) / 2) < 1e-9);
    assert.deepEqual(markerSizes([3, 3]), [
      Math.sqrt((MARKER.min ** 2 + MARKER.max ** 2) / 2),
      Math.sqrt((MARKER.min ** 2 + MARKER.max ** 2) / 2),
    ]);
  });

  test("sizes and colors take 200,000 values, more than a call takes as arguments", () => {
    const values = Array.from({ length: 200_000 }, (_, i) => i - 1000);
    assert.deepEqual(extent(values), [-1000, 198_999]);
    const sizes = markerSizes(values);
    assert.deepEqual([sizes[0], sizes.at(-1)], [MARKER.min, MARKER.max]);
    const points = values.map((colour, i) => ({ id: String(i), x: i, y: 0, colour }));
    const styles = pointStyles(points, state(), { colour: "number" });
    assert.deepEqual([styles[0].colour, styles.at(-1).colour], [viridis(0), viridis(1)]);
  });

  test("the color scale runs from dark to light", () => {
    assert.equal(viridis(0), "rgb(68, 1, 84)");
    assert.equal(viridis(1), "rgb(253, 231, 37)");
    assert.equal(viridis(2), viridis(1), "clamped");
  });

  test("text bound for Plotly is escaped, because Plotly reads a label as HTML", () => {
    assert.equal(plain('<img src=x onerror="alert(1)">'), "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;");
  });
});

describe("the look of each point follows the store", () => {
  const points = cloud();
  test("an excluded point is hollow, a selected one outlined, and the rest faded while one is selected", () => {
    const styles = pointStyles(points, state({ selected: new Set(["1"]), excluded: new Set(["52"]) }), {
      colour: null,
    });
    const at = (id) => styles[points.findIndex((p) => p.id === id)];
    assert.equal(at("52").symbol, "circle-open");
    assert.equal(at("1").outlineWidth, 2);
    assert.equal(at("1").opacity, 1);
    assert.equal(at("2").opacity, FADED);
  });

  test("the hovered point is drawn larger in every view", () => {
    const styles = pointStyles(points, state({ hovered: "3" }), { colour: null });
    assert.equal(styles[3].size, MARKER.size * 1.6);
  });

  test("a row in a saved set takes the set's color, unless the points encode color themselves", () => {
    const sets = [{ name: "Upset", rows: new Set(["52"]), colour: "#E69F00" }];
    assert.equal(pointStyles(points, state({ sets }), { colour: null })[30].colour, "#E69F00");
    const coloured = points.map((p, i) => ({ ...p, colour: i % 2 ? "A" : "B" }));
    assert.equal(
      pointStyles(coloured, state({ sets }), { colour: "category" })[30].colour,
      CATEGORY_COLOURS[0],
      "B comes first",
    );
  });
});

describe("labels", () => {
  test("the selection and the extremes carry labels, up to the limit", () => {
    const chosen = chooseLabels(cloud(), state({ selected: new Set(["4"]) }), { limit: 4 });
    assert.deepEqual([...chosen].sort(), ["4", "52", "53", "54"]);
    assert.equal(chooseLabels(cloud(), state(), { labels: "none" }).size, 0);
    assert.equal(chooseLabels(cloud(), state(), { labels: "all" }).size, 33);
  });

  test("a label goes on the side away from its neighbors", () => {
    const points = [
      { id: "a", x: 0, y: 0 },
      { id: "left", x: -1, y: 0 },
      { id: "left2", x: -1.2, y: 0.1 },
    ];
    assert.equal(labelPositions(points, new Set(["a"]))[0], "middle right");
    const above = [
      { id: "a", x: 0, y: 0 },
      { id: "b", x: 0, y: 1 },
    ];
    assert.equal(labelPositions(above, new Set(["a"]))[0], "bottom center");
  });
});

describe("the scatter", () => {
  test("fitted and excluded points are two traces, each point carrying its id for the lasso", () => {
    const figure = scatterFigure(cloud(), state({ excluded: new Set(["52", "53", "54"]) }), {
      xTitle: "t1 [27.7%]",
    });
    const [fitted, excluded] = figure.data;
    assert.equal(fitted.name, "Fitted");
    assert.equal(excluded.name, "Excluded, projected");
    assert.deepEqual(excluded.customdata, ["52", "53", "54"]);
    assert.ok(excluded.marker.symbol.every((s) => s.endsWith("-open")));
    assert.equal(figure.layout.xaxis.title.text, "t1 [27.7%]");
    assert.equal(figure.layout.dragmode, "lasso");
    assert.equal(fitted.selectedpoints, null);
  });

  test("with nothing excluded there is one trace and no legend for it", () => {
    const figure = scatterFigure(cloud(), state());
    assert.equal(figure.data.length, 1);
    assert.equal(figure.data[0].showlegend, false);
  });

  test("color categories get legend keys, the ellipse a dashed line, and an annotation an arrow", () => {
    const points = cloud().map((p, i) => ({ ...p, colour: i < 30 ? "Normal" : "Upset" }));
    const ellipses = [{ x: [1, 0, -1, 0, 1], y: [0, 1, 0, -1, 0], name: "T² limit" }];
    const figure = scatterFigure(points, state(), {
      colourTitle: "Regime",
      ellipses,
      annotations: [{ id: "54", text: "Batch 54" }],
    });
    const keys = figure.data.filter((t) => t.legendgroup === "colour");
    assert.deepEqual(
      keys.map((k) => k.name),
      ["Normal", "Upset"],
    );
    assert.equal(keys[0].legendgrouptitle.text, "Regime");
    assert.equal(figure.data.at(-1).line.dash, "dash");
    assert.equal(figure.layout.annotations[0].x, 5);
    assert.equal(figure.layout.annotations[0].showarrow, true);
  });

  test("many points are drawn with WebGL", () => {
    const many = Array.from({ length: WEBGL_ABOVE + 1 }, (_, i) => ({ id: String(i), x: i, y: i }));
    assert.equal(scatterFigure(many, state()).data[0].type, "scattergl");
  });

  test("a hostile label reaches Plotly escaped", () => {
    const points = [{ id: "1", x: 0, y: 0, label: "<b onmouseover=x>" }];
    const figure = scatterFigure(points, state(), { labels: "all" });
    assert.equal(figure.data[0].text[0], "&lt;b onmouseover=x&gt;");
  });
});

describe("bars and sequences", () => {
  test("bars take their sign's color and can be sorted by size", () => {
    const items = [
      { id: "Tin", value: 0.2 },
      { id: "z2", value: -1.3 },
      { id: "Tmax2", value: 0.7 },
    ];
    const figure = barFigure(items, state({ selected: new Set(["z2"]) }), {
      sort: true,
      limits: [{ value: 1, label: "VIP = 1" }],
    });
    const [bars] = figure.data;
    assert.deepEqual(bars.customdata, ["z2", "Tmax2", "Tin"]);
    assert.deepEqual(bars.marker.color, [SIGN_COLOURS.negative, SIGN_COLOURS.positive, SIGN_COLOURS.positive]);
    assert.deepEqual(bars.marker.opacity, [1, FADED, FADED]);
    assert.equal(figure.layout.shapes[0].y0, 1);
  });

  test("a sequence marks the group's rows and draws excluded rows hollow", () => {
    const series = [{ name: "z2", ids: ["1", "2", "3", "4"], y: [0.58, 0.57, 0.61, 0.62] }];
    const figure = sequenceFigure(series, state({ excluded: new Set(["4"]) }), { group: new Set(["3", "4"]) });
    const [line, marks] = figure.data;
    assert.deepEqual(line.x, [1, 2, 3, 4]);
    assert.equal(line.marker.symbol[3], "circle-open");
    assert.deepEqual(marks.customdata, ["3", "4"]);
    assert.deepEqual(marks.marker.symbol, ["circle", "circle-open"], "a marked row that is excluded stays hollow");
  });
});

describe("how many components", () => {
  const cv = {
    components: [1, 2, 3],
    r2: [0.4, 0.7, 0.8],
    q2: [0.3, 0.5, 0.45],
    q2se: [0.05, 0.04, 0.06],
    recommended: 2,
    rule: "the lowest prediction error",
    heldOut: "cells",
    folds: 5,
    block: "X",
  };

  test("R² and Q² stand side by side, Q² with its standard error, the count in use outlined", () => {
    const figure = componentsFigure(cv, { current: 3 });
    const [r2, q2] = figure.data;
    assert.deepEqual([r2.name, q2.name], ["R²X, fitted rows", "Q²X, held out"]);
    assert.deepEqual(q2.error_y.array, cv.q2se);
    assert.deepEqual(q2.marker.line.width, [0, 0, 2]);
    assert.equal(figure.layout.xaxis.dtick, 1);
    assert.equal(figure.layout.annotations[0].x, 2);
    assert.equal(figure.layout.annotations[0].y, 0.7);
  });

  test("a cross-validation of a model since changed is drawn faded", () => {
    const figure = componentsFigure({ ...cv, block: "Y" }, { stale: true });
    assert.equal(figure.data[1].name, "Q²Y, held out");
    assert.ok(figure.data.every((trace) => trace.marker.opacity === FADED));
  });

  test("a recommendation outside the counts draws no arrow", () => {
    assert.deepEqual(componentsFigure({ ...cv, recommended: 9 }).layout.annotations, []);
  });

  test("the sentence names the recommendation, its rule, the count in use and what was held out", () => {
    assert.equal(
      componentsSentence(cv, 3),
      "Recommended: 2 components, by the lowest prediction error. With 3: Q²X 0.45 ± 0.06, R²X 0.80. Q²X is R²X " +
        "measured on single cells held out of the fitted rows, each predicted from the rest of its row by a model " +
        "that never saw them (5 fits per count).",
    );
    assert.match(componentsSentence({ ...cv, recommended: 1, heldOut: "rows" }), /^Recommended: 1 component, .*rows/);
    assert.match(componentsSentence({ ...cv, q2: [0.3, 0.5, null] }, 3), /With 3: Q²X not available ± 0.06/);
    assert.doesNotMatch(componentsSentence(cv, 7), /With/);
  });
});

describe("each kind of row has its own limit", () => {
  const curve = (r) => ({ x: [r, 0, -r], y: [0, r, 0] });
  const fit = (excluded) => ({
    excluded,
    rowIds: ["1", "2", "3"],
    variables: ["a", "b"],
    r2x: [0.6, 0.3],
    scores: [
      [1, -2, 1],
      [0.5, 0, -0.5],
    ],
    loadings: [
      [0.8, -0.6],
      [0.6, 0.8],
    ],
    limits: {
      0.95: { T2: 6.92, "T2 new rows": 10.84, SPE: 1.5, "SPE new rows": 1.84 },
      0.99: { T2: 9.2, "T2 new rows": 17.37, SPE: 2.1, "SPE new rows": 2.63 },
    },
    ellipse: curve(1),
    "ellipse new rows": excluded.length ? curve(2) : {},
  });

  test("with every row fitted the SPE and T² charts and the score plot are as they were", () => {
    const all = fit([]);
    assert.deepEqual(t2Limits(all), [
      { value: 6.92, label: "95%" },
      { value: 9.2, label: "99%" },
    ]);
    assert.deepEqual(speLimits(all), [
      { value: 1.5, label: "95%" },
      { value: 2.1, label: "99%" },
    ]);
    assert.deepEqual(t2Ellipses(all), [{ ...curve(1), name: "T² limit, 95%" }]);
    assert.deepEqual(
      ["scores", "spe", "t2"].map((chart) => chartNote(all, chart)),
      ["", "", ""],
    );
  });

  test("with rows excluded each kind of row gets the reply's number for it, on a line of its own", () => {
    const some = fit(["3"]);
    const { shapes, annotations } = sequenceFigure([{ name: "T²", ids: ["1", "3"], y: [1, 2] }], state(), {
      limits: t2Limits(some),
    }).layout;
    assert.deepEqual(
      shapes.map((line, k) => [line.y0, line.line.dash, annotations[k].text, annotations[k].xanchor]),
      [
        [6.92, "dash", "95%, fitted rows", "right"],
        [9.2, "dash", "99%, fitted rows", "right"],
        [10.84, "dot", "95%, excluded rows (hollow)", "left"],
        [17.37, "dot", "99%, excluded rows (hollow)", "left"],
      ],
    );
    const [fitted, left] = scatterFigure(cloud(), state(), { ellipses: t2Ellipses(some) }).data.slice(-2);
    assert.deepEqual([fitted.name, fitted.x, fitted.line.dash], ["T² limit, 95%, fitted rows", [1, 0, -1], "dash"]);
    assert.deepEqual([left.name, left.x, left.line.dash], ["T² limit, 95%, excluded rows (hollow)", [2, 0, -2], "dot"]);
    const note = chartNote(some, "t2");
    assert.match(note, /Filled points .* dashed lines, 6\.92 \(95%\) and 9\.2 \(99%\)\./);
    assert.match(note, /Hollow points .* dotted lines, 10\.8 \(95%\) and 17\.4 \(99%\)\./);
    assert.deepEqual(speLimits(some), [
      { value: 1.5, label: "95%, fitted rows" },
      { value: 2.1, label: "99%, fitted rows" },
      { value: 1.84, label: "95%, excluded rows (hollow)", dash: "dot", side: "left" },
      { value: 2.63, label: "99%, excluded rows (hollow)", dash: "dot", side: "left" },
    ]);
    const spe = chartNote(some, "spe");
    assert.match(spe, /Filled points .* dashed lines, 1\.5 \(95%\) and 2\.1 \(99%\)\./);
    assert.match(spe, /Hollow points .* dotted lines, 1\.84 \(95%\) and 2\.63 \(99%\)\./);
  });

  test("a model of one component draws t1 against the rows' order and p1 as bars, and makes no t2 up", () => {
    const two = fit(["3"]);
    const one = { ...two, scores: two.scores.slice(0, 1), loadings: two.loadings.slice(0, 1), ellipse: {}, r2x: [0.6] };
    const excluded = new Set(["3"]);
    const figure = scoreFigure(one, state({ excluded }));
    const drawn = figure.data.map((t) => [t.name, t.customdata, t.x, t.y]);
    assert.deepEqual(drawn, [
      ["Fitted", ["1", "2"], [1, 2], [1, -2]],
      ["Excluded, projected", ["3"], [3], [1]],
    ]);
    assert.equal(figure.layout.xaxis.title.text, "Order of the rows in the table");
    assert.equal(figure.layout.yaxis.title.text, "t1 [60.0%]");
    assert.deepEqual(
      figure.layout.shapes.map((line) => line.yref),
      ["y"],
      "a line at t1 = 0, and none at row 0",
    );
    const [bars] = loadingFigure(one, state()).data;
    assert.deepEqual([bars.type, bars.customdata, bars.y], ["bar", ["a", "b"], [0.8, -0.6]]);
    assert.match(chartNote(one, "scores"), /^The model has one component, .* Filled points .* Hollow points/);

    const plane = scoreFigure(two, state({ excluded }));
    assert.deepEqual([plane.data[1].x, plane.data[1].y], [[1], [-0.5]]);
    assert.equal(plane.layout.xaxis.title.text, "t1 [60.0%]");
    assert.equal(plane.layout.yaxis.title.text, "t2 [30.0%]");
    assert.equal(plane.layout.shapes.length, 2);
    assert.deepEqual(loadingFigure(two, state()).data[0].y, [0.6, 0.8]);
  });

  test("a limit that is not defined draws no line, and an ellipse not drawn goes unmentioned", () => {
    const gone = { SPE: null, "SPE new rows": null };
    const none = { ...fit(["3"]), ellipse: {}, limits: { 0.95: gone, 0.99: gone } };
    assert.deepEqual(speLimits(none), []);
    assert.deepEqual(t2Ellipses(none), []);
    assert.equal(chartNote(none, "spe"), "");
    assert.doesNotMatch(chartNote(none, "scores"), /ellipse/);
  });
});

describe("why a group of rows differs, in words", () => {
  /** An explanation of rows 4 and 5 by one variable; `valve` is its values in rows 1 to 5, 1 to 3 the reference. */
  const reply = (valve, sds, overrides = {}) => {
    const mean = (values) => {
      const known = values.filter((v) => v !== null);
      return known.length ? known.reduce((a, b) => a + b, 0) / known.length : null;
    };
    const [rest, group] = [mean(valve.slice(0, 3)), mean(valve.slice(3))];
    return {
      variables: ["valve"],
      top: ["valve"],
      component: "PC2",
      contributions: { PC2: [-1.5] },
      scoreDifference: { PC1: 0.25, PC2: -1.5 },
      reference: ["1", "2", "3"],
      evidence: { rowIds: ["1", "2", "3", "4", "5"], series: [{ name: "valve", values: valve }] },
      summary: {
        "group mean": [group],
        "reference mean": [rest],
        difference: [group === null || rest === null ? null : group - rest],
        "difference in reference SDs": [sds],
      },
      ...overrides,
    };
  };
  const last = (r) => explanationSentence(r, 2).split("contributes most: ")[1];

  test("the sentence names the component it is about, and gives the difference in standard deviations", () => {
    assert.equal(
      explanationSentence(reply([1, 2, 3, 0, 0], -2), 2),
      "The 2 selected rows sit 0.25 higher on t1 and 1.50 lower on t2 than the other 3 fitted rows, on average. " +
        "The shift is largest on t2, so the bars, the table and the charts below are about t2. " +
        "valve contributes most: its average is 2.0 standard deviations below the rest's.",
    );
    const one = reply([1, 2, 3, 0, 0], -2, { component: "PC1", scoreDifference: { PC1: 0.25 } });
    assert.match(explanationSentence(one, 1), /^The 1 selected row sits 0\.25 higher on t1 than .* average\. valve/);
    assert.deepEqual(contributionItems(reply([1, 2, 3, 0, 0], -2)), [{ id: "valve", value: -1.5 }]);
    assert.equal(largestShift({ PC1: null, PC2: -0.1 }), "PC2");
    assert.equal(largestShift({ PC1: -2, PC2: 1 }), "PC1");
  });

  test("a variable that does not change in the other rows is not said to differ by 0.0", () => {
    const shut = reply([0, 0, 0, 1, 1], null);
    assert.equal(
      last(shut),
      "its average is 1 above the rest's, in its own units. That difference in standard deviations is not defined, " +
        "because valve does not change in the other rows.",
    );
    assert.deepEqual(explanationTable(shut), [
      ["Variable", "Group mean", "Rest mean", "Difference", "Difference, in SDs of the rest"],
      ["valve", "1.000", "0.000", "1.000", "not defined: no change in the rest"],
    ]);
  });

  test("so are a rest of one value and an average of nothing", () => {
    const single = reply([null, 3, null, 1, 1], null);
    assert.match(last(single), /^its average is 2 below .* because the other rows have one value of valve\.$/);
    assert.equal(explanationTable(single)[1][4], "not defined: too few values in the rest");
    const empty = reply([1, 2, 3, null, null], null);
    assert.match(last(empty), /^its average is not defined, because the selected rows have no value of it\.$/);
    assert.deepEqual(explanationTable(empty)[1], ["valve", "not defined", "2.000", "not defined", "not defined"]);
    assert.match(last(reply([null, null, null, 1, 1], null)), /because the other rows have no value of it\.$/);
    assert.match(explanationSentence(reply([1, 2, 3, 0, 0], -2, { scoreDifference: { PC1: null } }), 2), /not defined on t1/);
  });

  test("the fractions of X explained are not 0.0% when there is no variance to explain", () => {
    assert.equal(percents([0.648, 0.33]), "64.8 + 33.0%");
    assert.match(percents([null, null]), /^not defined/);
  });
});

describe("which model the page shows", () => {
  const fit = (kind, y, leftOut) => ({ variables: ["a", "b"], variant: { kind, y_columns: y }, leftOut });

  test("the columns of X, of Y and those left out are counted and named", () => {
    assert.equal(columnsTitle(fit("PCA", [], [])), "The model uses 2 of 2 columns of numbers as X");
    assert.equal(columnsSentence(fit("PCA", [], [])), "X: a, b.");
    assert.equal(columnsTitle(fit("PLS", ["y"], ["c"])), "The model uses 2 of 4 columns of numbers as X and 1 as Y");
    assert.equal(columnsSentence(fit("PLS", ["y"], ["c"])), "X: a, b. Y: y. Left out of the model: c.");
    assert.equal(columnsSentence(fit("PCA", ["y"], [])), "X: a, b. Chosen as Y, which PCA does not use: y.");
  });

  test("a model with fewer components than asked for says so", () => {
    const asked = (n) => ({ scores: [[1], [2]], variables: ["a", "b"], variant: { n_components: n } });
    assert.equal(fewerComponents(asked(2)), "");
    assert.equal(
      fewerComponents(asked(9)),
      "The model has 2 components, not the 9 asked for: a model has no more components than X has columns, and X has 2.",
    );
  });

  test("what is gone from the page is counted, with the reason, and nothing gone is nothing said", () => {
    const gone = { excluded: 3, sets: [{ name: "upset", whole: true, rows: 3 }] };
    assert.equal(
      goneSentence(gone, [], false),
      'Not kept from the table before: 3 excluded rows, the set "upset". The row ids of this table may name other rows.',
    );
    const others = [
      { name: "Q", rows: 1 },
      { name: "R", rows: 0 },
    ];
    assert.match(goneSentence(gone, others, false), /the set "upset", 1 excluded row of the model "Q"\. The/);
    const part = { excluded: 1, sets: [{ name: "upset", whole: false, rows: 2 }] };
    assert.equal(
      goneSentence(part, [], true),
      'Not kept from the table before: 1 excluded row, 2 rows of the set "upset". ' +
        "Opening the project replaced what was there.",
    );
    assert.equal(
      goneSentence(gone, [], "replaced"),
      `The project's own exclusions and sets replaced those of the table before: 3 excluded rows, the set "upset".`,
    );
    assert.equal(goneSentence({ excluded: 0, sets: [] }, [{ name: "R", rows: 0 }], true), "");
  });

  test("a model is another one when its kind, components, columns or fitted values are, and only then", () => {
    const table = (a, ids = ["1", "2", "3"]) => ({
      rowIds: ids,
      columns: [
        { id: "a", values: a },
        { id: "y", values: [7, null, 9] },
      ],
    });
    const model = { kind: "PLS", n_components: 1, x_columns: ["a"], y_columns: ["y"], excluded: ["3"] };
    const opened = fittedFrom(model, table([1, 2, 3]));
    assert.deepEqual(opened.values, [
      [1, 2],
      [7, null],
    ]);
    const same = (changes, values) => sameModel(fittedFrom({ ...model, ...changes }, table(values)), opened);
    assert.ok(same({}, [1, 2, 99]), "a value of an excluded row is not fitted");
    assert.ok(same({ n_components: 9 }, [1, 2, 3]), "one column gives one component");
    assert.ok(!same({}, [1, 2.5, 3]), "a step can change values under the same names");
    assert.ok(!same({ excluded: [] }, [1, 2, 3]));
    assert.ok(!same({ kind: "PCA" }, [1, 2, 3]));
    const two = { ...model, x_columns: ["a", "y"], y_columns: ["y"] };
    const of = (n) => fittedFrom({ ...two, n_components: n }, table([1, 2, 3]));
    assert.ok(!sameModel(of(1), of(2)));
    assert.ok(sameModel(of(2), of(9)));
  });

  test("a file opened by itself says which models are not saved any more", () => {
    assert.equal(
      closedSentence([{ name: "Q" }]),
      'The project was closed: "Save project" does not write its other model, "Q", any more.',
    );
    assert.match(closedSentence([{ name: "Q" }, { name: "R" }]), /other models, "Q", "R", any/);
  });

  test("a project's note says what opened, in the past, and whether the page still shows it", () => {
    const one = { name: "M", kind: "PLS", n_components: 1, x_columns: ["a", "b"], y_columns: ["y"] };
    assert.equal(projectSentence([one], false), "");
    assert.equal(projectSentence([one], true), "", "a project of one model opened as stored needs no words");
    const overlap = { ...one, x_columns: ["a", "y"] };
    assert.match(projectSentence([overlap], false), /stored with y both as X and as Y\. .* opened without y in X.*ones\.$/);
    assert.match(projectSentence([overlap], true), /The model on the page has been changed since\.$/);
    const two = [one, { ...one, name: "N", n_components: 2 }];
    assert.equal(
      projectSentence(two, true),
      'The project held 2 models and opened with the first, "M" (PLS, 1 component). The model on the page has been ' +
        'changed since. "Save project" also writes the others, "N" (PLS, 2 components), and says what it could not ' +
        "keep of them.",
    );
    assert.doesNotMatch(projectSentence(two, false), /changed since/);
  });
});

describe("cross-validation that supports no component", () => {
  const none = {
    components: [1, 2],
    r2: [0.3, 0.5],
    q2: [-0.2, -0.4],
    q2se: [0.05, 0.04],
    recommended: 1,
    rule: "the lowest prediction error",
    heldOut: "rows",
    folds: 50,
    block: "Y",
    note: "Cross-validation supports no component: no Q2 is above 0.",
  };

  test("its note takes the place of the recommendation, in the sentence and on the chart", () => {
    const sentence = componentsSentence(none, 2);
    assert.match(sentence, /^Cross-validation supports no component: no Q2 is above 0\. With 2: Q²Y -0\.40/);
    assert.doesNotMatch(sentence, /Recommended/);
    assert.deepEqual(componentsFigure(none).layout.annotations, []);
    assert.equal(componentsFigure({ ...none, note: null }).layout.annotations.length, 1);
  });
});

describe("binding a view to the store", () => {
  /** A stand-in for Plotly and a <div>: it records what is drawn and lets a test fire Plotly's events. */
  const standIn = () => {
    const handlers = {};
    const div = { on: (name, fn) => (handlers[name] = fn) };
    const drawn = [];
    const Plotly = {
      newPlot: (_div, data) => drawn.push(["newPlot", data]),
      react: (_div, data) => drawn.push(["react", data]),
      purge: () => drawn.push(["purge"]),
    };
    const keys = {
      listeners: {},
      addEventListener(name, fn) {
        this.listeners[name] = fn;
      },
      removeEventListener(name) {
        delete this.listeners[name];
      },
    };
    return { div, handlers, drawn, Plotly, keys, schedule: (fn) => fn() };
  };

  test("a lasso selects in the store, and every view bound to the store redraws once", async () => {
    const store = new Selection();
    const a = standIn();
    const b = standIn();
    const build = (s) => scatterFigure(cloud(), s);
    const first = bindView(a.div, store, "rows", build, a);
    const second = bindView(b.div, store, "rows", build, b);
    await Promise.all([first.ready, second.ready]);
    a.handlers.plotly_selected({ points: [{ customdata: "52" }, { customdata: "53" }] });
    await tick();
    assert.deepEqual([...store.selected("rows")], ["52", "53"]);
    assert.deepEqual(
      b.drawn.map(([kind]) => kind),
      ["newPlot", "react"],
    );
    const redrawn = b.drawn[1][1][0];
    assert.equal(redrawn.marker.opacity[0], FADED, "the other view fades what is not selected");
  });

  test("Shift adds and Alt removes, from the keys held while the lasso is drawn", async () => {
    const store = new Selection();
    const v = standIn();
    await bindView(v.div, store, "rows", (s) => scatterFigure(cloud(), s), v).ready;
    v.handlers.plotly_selected({ points: [{ customdata: "1" }] });
    v.keys.listeners.keydown({ shiftKey: true });
    v.handlers.plotly_selected({ points: [{ customdata: "2" }] });
    v.keys.listeners.keyup({ shiftKey: false, altKey: true });
    v.handlers.plotly_selected({ points: [{ customdata: "1" }] });
    assert.deepEqual([...store.selected("rows")], ["2"]);
  });

  test("a click picks one point, Ctrl-click toggles it, a double-click clears, and hover is echoed", async () => {
    const store = new Selection();
    const v = standIn();
    await bindView(v.div, store, "cols", (s) => barFigure([{ id: "Tin", value: 1 }], s), v).ready;
    v.handlers.plotly_click({ points: [{ customdata: "Tin" }], event: {} });
    assert.ok(store.has("cols", "Tin"));
    v.handlers.plotly_click({ points: [{ customdata: "Tin" }], event: { ctrlKey: true } });
    assert.equal(store.selected("cols").size, 0);
    v.handlers.plotly_click({ points: [{ customdata: "Tin" }], event: {} });
    v.handlers.plotly_doubleclick();
    assert.equal(store.selected("cols").size, 0);
    v.handlers.plotly_hover({ points: [{ customdata: "Tin" }] });
    assert.equal(store.hovered("cols"), "Tin");
    v.handlers.plotly_unhover();
    assert.equal(store.hovered("cols"), null);
  });

  test("a view on columns does not redraw for a change of rows, and a destroyed view never again", async () => {
    const store = new Selection();
    const v = standIn();
    const view = bindView(v.div, store, "cols", (s) => barFigure([{ id: "Tin", value: 1 }], s), v);
    await view.ready;
    store.select("rows", ["1"]);
    await tick();
    assert.equal(v.drawn.length, 1);
    view.destroy();
    store.select("cols", ["Tin"]);
    await tick();
    assert.deepEqual(
      v.drawn.map(([kind]) => kind),
      ["newPlot", "purge"],
    );
    assert.deepEqual(Object.keys(v.keys.listeners), []);
  });

  test("the helpers read Plotly's events", () => {
    assert.deepEqual(idsOf({ points: [{ customdata: 1 }, { customdata: null }] }), ["1"]);
    assert.deepEqual(idsOf(undefined), []);
    assert.equal(modeOf({ metaKey: true }), "toggle");
    assert.equal(modeOf(null), "replace");
  });
});
