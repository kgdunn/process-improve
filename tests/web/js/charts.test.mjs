// web/charts.js: the figures the page draws, built without a browser.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";

import {
  BALANCED,
  BALANCED_BLEND,
  BEST_BLEND,
  FOUND_BLEND,
  IN_WINDOWS,
  RUNS_MADE,
  SUREST_BLEND,
  BEST_MARKER,
  LIGHT,
  DARK as DARK_THEME,
  GREYED,
  MOVES,
  RESPONSE_DASHES,
  SHADED,
  boundaryDrawn,
  blendOverlayFigure,
  boundaryName,
  chanceName,
  contourDefaults,
  REPORT_WIDTH,
  reportShape,
  lineNames,
  NAME_LINES,
  targetName,
  windowName,
  overlayFigure,
  withAlpha,
  PALE,
  SIGN_COLOURS,
  TRUE_MARKER,
  SURFACE,
  COLOUR_MAPS,
  DIVERGING_COLOUR_MAPS,
  divergingRamp,
  DEFAULT_COLOUR_MAP,
  colourMap,
  colourMapFlipped,
  rampOf,
  setColourMap,
  isDark,
  lightness,
  rampFor,
  coefficientFigure,
  correlationFigure,
  coxFigure,
  CURVE_LINES,
  curveFigure,
  mapFigure,
  MAP_MARKS,
  campaignRunsFigure,
  campaignMapFigure,
  CAMPAIGN_MARKS,
  plotPoint,
  fdsFigure,
  markBest,
  niceStep,
  markedRun,
  onRunMarked,
  pageData,
  pageLayout,
  pressRun,
  restOnRun,
  runRings,
  RUN_RING,
  paretoFigure,
  effectsFigure,
  pictureLines,
  pictureReach,
  pictureWords,
  trendWords,
  prettyTerm,
  sensitivityFigure,
  sensitivityHeight,
  shareContourScale,
  ternaryFigure,
  wrapped,
  ternaryRange,
  termRowsHeight,
  startingEye,
} from "../../../web/charts.js";
import { CORRELATION_CAPTION, correlationMap } from "../../../web/catalog-logic.js";
import { termSpan } from "../../../web/numbers.js";

const COLOURS = { fg: "#111", muted: "#666", line: "#ddd", accent: "#06c" };

describe("a chart's image in a report (#1242)", () => {
  test("a figure that fills its room is as wide as the report, at its height on the page", () => {
    assert.deepEqual(reportShape({ xaxis: {}, yaxis: {} }, 340), { width: REPORT_WIDTH, height: 340 });
  });

  test("a surface with equal axes is as wide as its square plot and its color bar", () => {
    const { width, height } = reportShape({ xaxis: {}, yaxis: { scaleanchor: "x" } }, 340, 64);
    assert.equal(height, 340);
    assert.equal(width - 56 - 16 - 64, 340 - 12 - 52, "the plot as wide as it is tall");
    assert.ok(width < REPORT_WIDTH);
  });

  test("a figure in three dimensions is about as wide as it is tall", () => {
    assert.deepEqual(reportShape({ scene: {} }, 420, 64), { width: 484, height: 420 });
  });
});

describe("a chart's lines named where they end (#1242)", () => {
  const line = (name, y, color) => ({ type: "scatter", mode: "lines", name, x: [-1, 0, 1], y, line: { color } });
  const asked = { meta: NAME_LINES };

  test("each line named just above its right end, in its color, with a halo in the page's color", () => {
    const data = [line("T", [1, 2, 3], "#2563EB"), line("P", [5, 4, 9], "#DC2626")];
    const notes = lineNames(data, asked, 300, 600, LIGHT);
    assert.deepEqual(notes.map((n) => [n.text, n.x, n.y, n.font.color]), [["T", 1, 3, "#2563EB"], ["P", 1, 9, "#DC2626"]]);
    assert.ok(notes.every((n) => n.xanchor === "right" && n.yanchor === "bottom" && !n.showarrow));
    assert.ok(notes.every((n) => n.font.shadow.split(", ").every((part) => part.endsWith(` 1px ${LIGHT.panel}`))));
  });

  test("two names that would sit on one another are moved apart by a line of text", () => {
    const notes = lineNames([line("A", [0, 5], "#000"), line("B", [10, 5.01], "#111")], asked, 100, 600);
    const at = notes.map((n) => n.y * (100 / 10) + n.yshift);
    assert.ok(Math.abs(at[1] - at[0]) >= 14);
  });

  test("only for a figure that asks, with four lines or fewer, in a room wide enough for their names", () => {
    const four = ["A", "B", "C", "D"].map((name, i) => line(name, [i, i + 1], "#000"));
    assert.equal(lineNames(four, asked, 300, 365).length, 4, "a card two to a row on a desk");
    assert.deepEqual(lineNames([...four, line("E", [0, 9], "#000")], asked, 300, 600), [], "five crowd one another");
    assert.deepEqual(lineNames(four, {}, 300, 600), [], "a figure that does not ask");
    const long = [line("Temperature = 150", [0, 1], "#000")];
    assert.deepEqual(lineNames(long, asked, 300, 365), [], "a name that would cover a third of the plot");
    assert.equal(lineNames(long, asked, 300, 720).length, 1, "in a report's image");
    const band = { ...line("", [0, 1], "#000"), meta: "interval", showlegend: false };
    assert.equal(lineNames([band, ...four.slice(0, 2)], asked, 300, 600).length, 2, "a band is no line to name");
  });
});

describe("terms as the page writes them", () => {
  test("squares and products", () => {
    assert.equal(prettyTerm("I(T ** 2)"), "T²");
    assert.equal(prettyTerm("T:P"), "T·P");
    assert.equal(prettyTerm("I(Temp ** 2) + T:P:F"), "Temp² + T·P·F");
  });

  test("a sentence's own colons are left alone", () => {
    assert.equal(prettyTerm("Note: T is aliased"), "Note: T is aliased");
  });
});

describe("the coefficient chart", () => {
  const coefficients = [
    { term: "Intercept", label: "Intercept", coefficient: 62, ci_low: 61, ci_high: 63, true_value: 62 },
    { term: "T", label: "T", coefficient: 4.1, ci_low: 3.5, ci_high: 4.6, true_value: 4 },
    { term: "T:P", label: "T·P", coefficient: 1.4, ci_low: null, ci_high: null, true_value: 1.5 },
  ];

  test("each term but the intercept, with its interval", () => {
    const [estimates] = coefficientFigure(coefficients, false, COLOURS).data;
    assert.deepEqual(estimates.y, ["T", "T·P"]);
    assert.deepEqual(estimates.x, [4.1, 1.4]);
    assert.deepEqual(estimates.error_x.array.map((v) => +v.toFixed(9)), [0.5, 0]);
    assert.deepEqual(estimates.error_x.arrayminus.map((v) => +v.toFixed(9)), [0.6, 0]);
  });

  test("the legend says what the line across each dot is: its 95% interval", () => {
    const names = (figure) => figure.data.map((trace) => trace.name);
    assert.deepEqual(names(coefficientFigure(coefficients, false, COLOURS)), ["Estimate", "95% interval"]);
    const key = coefficientFigure(coefficients, false, COLOURS).data[1];
    assert.deepEqual([key.mode, key.x, key.line.color], ["lines", [null], COLOURS.accent], "a key, not data");
    const saturated = coefficients.map((c) => ({ ...c, ci_low: null, ci_high: null }));
    assert.deepEqual(names(coefficientFigure(saturated, false, COLOURS)), ["Estimate"], "no interval, no key");
  });

  test("the true values beside the estimates, only when the results were simulated", () => {
    const { data } = coefficientFigure(coefficients, true, COLOURS);
    const [truth, estimates] = data;
    assert.equal(truth.name, "True value", "drawn first, so an estimate on its true value shows inside the diamond");
    assert.equal(estimates.name, "Estimate");
    assert.deepEqual(truth.x, [4, 1.5]);
    assert.deepEqual(data.map((trace) => trace.legendrank), [3, 1, 2], "the legend still lists the estimate first");
    assert.equal(truth.marker, TRUE_MARKER);
  });

  test("a row for every term, whatever their number, each with its label", () => {
    assert.equal(coefficientFigure(coefficients, false, COLOURS).height, 240);
    const many = Array.from({ length: 20 }, (_, i) => ({ term: `X${i}`, label: `X${i}`, coefficient: i }));
    assert.equal(coefficientFigure(many, false, COLOURS).height, termRowsHeight(20));
    assert.equal(termRowsHeight(20), 28 * 20 + 130);
    const { yaxis } = coefficientFigure(many, false, COLOURS).layout;
    assert.equal(yaxis.dtick, 1, "every term labeled, none skipped for want of room");
  });

  test("the legend sits above the plot, clear of the axis title below it", () => {
    const layout = pageLayout(coefficientFigure(coefficients, true, COLOURS).layout, 300, COLOURS);
    assert.equal(layout.legend.yanchor, "bottom");
    assert.ok(layout.legend.y > 1);
  });
});

describe("the effects in the response's own units", () => {
  const coefficients = [
    { term: "Intercept", label: "Intercept", coefficient: 62, ci_low: 61, ci_high: 63, true_value: 62 },
    { term: "T", label: "T", coefficient: 1.5, ci_low: 1.0, ci_high: 2.0, true_value: 2 },
    { term: "P", label: "P", coefficient: -0.5, ci_low: -1.0, ci_high: 0, true_value: -0.25 },
    { term: "T:P", label: "T·P", coefficient: 0.25, ci_low: -0.25, ci_high: 0.75, true_value: 0 },
    { term: "I(T ** 2)", label: "T²", coefficient: -4, ci_low: -4.5, ci_high: -3.5, true_value: -3 },
  ];
  const words = { label: "Yield", units: "%" };

  test("a factor's effect is twice its coefficient, a square's is its coefficient", () => {
    assert.deepEqual(["T", "T:P", "I(T ** 2)", "I(Flow rate ** 2)"].map(termSpan), [2, 2, 1, 1]);
  });

  test("each term's move of the response over the ranges, the largest at the top, by its sign", () => {
    const { data, layout } = effectsFigure(coefficients, words, COLOURS);
    assert.deepEqual(layout.yaxis.categoryarray, ["T²", "T", "P", "T·P"], "by size: 4, 3, 1 and 0.5");
    const [rises, falls, key] = data;
    assert.deepEqual([rises.name, rises.y, rises.x], ["Raises it", ["T", "T·P"], [3, 0.5]]);
    assert.deepEqual([falls.name, falls.y, falls.x], ["Lowers it", ["T²", "P"], [-4, -1]]);
    assert.deepEqual(rises.error_x.array, [1, 1], "the interval's reach, over the same span");
    assert.deepEqual(falls.error_x.array, [0.5, 1]);
    assert.equal(key.name, "95% interval");
    assert.equal(layout.xaxis.title.text, "Change in Yield [%] over the range");
    assert.deepEqual(layout.shapes, [], "no band without a change worth finding");
  });

  test("the change worth finding is a band about zero, which the effects are read against", () => {
    const { data, layout } = effectsFigure(coefficients, { ...words, change: 2 }, COLOURS);
    const [band] = layout.shapes;
    assert.deepEqual([band.type, band.x0, band.x1, band.yref, band.layer], ["rect", -2, 2, "paper", "below"]);
    assert.equal(data.at(-1).name, "Smaller than the change worth finding");
    assert.deepEqual(effectsFigure(coefficients, { ...words, change: 0 }, COLOURS).layout.shapes, [], "none for a change of 0");
  });

  test("each effect's verdict against the change worth finding is said where the pointer rests on its bar", () => {
    const verdicts = { T: "matters", P: "cannot_tell", "T:P": "too_small" }; // T² has none, as a block would
    const judged = coefficients.map((c) => ({ ...c, verdict: verdicts[c.term] ?? null }));
    const [rises, falls] = effectsFigure(judged, { ...words, change: 2 }, COLOURS).data;
    assert.deepEqual(rises.customdata, [", matters", ", too small to matter"]);
    assert.deepEqual(falls.customdata, ["", ", cannot tell yet"]);
    assert.equal(rises.hovertemplate, "%{y}: %{x:.4g}%{customdata}<extra></extra>");
    const [unjudged] = effectsFigure(coefficients, { ...words, change: 2 }, COLOURS).data;
    assert.deepEqual([unjudged.customdata, unjudged.hovertemplate], [undefined, "%{y}: %{x:.4g}<extra></extra>"]);
  });

  test("simulated results mark each true effect, and a fit of every run draws no interval", () => {
    const truth = effectsFigure(coefficients, { ...words, simulated: true }, COLOURS).data.at(-1);
    assert.deepEqual([truth.name, truth.x], ["True effect", [-3, 4, -0.5, 0]]);
    const saturated = coefficients.map((c) => ({ ...c, ci_low: null, ci_high: null }));
    const { data } = effectsFigure(saturated, words, COLOURS);
    assert.ok(data.every((trace) => trace.name !== "95% interval"));
    assert.equal(data[0].error_x.visible, false);
  });
});

describe("a finding's word-sized pictures, drawn from its terms' coefficients", () => {
  const coefficients = [
    { term: "Intercept", coefficient: 60 },
    { term: "T", coefficient: 4 },
    { term: "P", coefficient: -2 },
    { term: "F", coefficient: 1 },
    { term: "T:P", coefficient: 3 },
    { term: "I(F ** 2)", coefficient: -3 },
  ];
  const ends = (line) => [line[0], line.at(-1)];

  test("a slope for each factor's own effect, from its low end to its high end", () => {
    const pictures = pictureLines({ picture: "slope", terms: ["T", "P"] }, coefficients);
    assert.deepEqual(pictures, [[[[-1, -4], [1, 4]]], [[[-1, 2], [1, -2]]]]); // prettier-ignore
    assert.deepEqual(pictures.map(([line]) => trendWords(line)), ["rises", "falls"]);
    assert.equal(pictureWords({ picture: "slope", terms: ["T"] }, pictures[0]), "A line that rises.");
  });

  test("a curve for a square, with the factor's own effect: here the response peaks inside the range", () => {
    const [[curve]] = pictureLines({ picture: "curve", terms: ["I(F ** 2)"] }, coefficients);
    assert.deepEqual(ends(curve), [[-1, -4], [1, -2]], "1 x F - 3 x F squared, from the center"); // prettier-ignore
    assert.equal(curve.length, 9);
    assert.deepEqual(curve[4], [0, 0], "through the center");
    assert.equal(pictureWords({ picture: "curve", terms: ["I(F ** 2)"] }, [curve]), "A curve that peaks inside the range.");
    const [[valley]] = pictureLines({ picture: "curve", terms: ["I(F ** 2)"] }, [{ term: "I(F ** 2)", coefficient: 2 }]);
    assert.equal(trendWords(valley), "dips inside the range", "a square alone, with no effect of the factor's own");
    const [[bent]] = pictureLines({ picture: "curve", terms: ["I(F ** 2)"] }, [{ term: "F", coefficient: 5 }, { term: "I(F ** 2)", coefficient: -1 }]); // prettier-ignore
    assert.equal(trendWords(bent), "rises", "a bend whose turn lies outside the range");
  });

  test("two lines for a pair: the first factor's effect at the second's low end, then at its high end", () => {
    const finding = { picture: "pair", terms: ["T:P"] };
    const [lines] = pictureLines(finding, coefficients);
    assert.deepEqual(lines, [[[-1, -1], [1, 1]], [[-1, -7], [1, 7]]], "T's slope is 4 - 3 where P = -1, and 4 + 3 where P = 1"); // prettier-ignore
    assert.equal(pictureWords(finding, lines), "Two lines: the response rises at both ends of P, faster at its high end.");
    const [slowing] = pictureLines(finding, [{ term: "T", coefficient: -4 }, { term: "T:P", coefficient: 3 }]);
    assert.equal(pictureWords(finding, slowing), "Two lines: the response falls at both ends of P, faster at its low end.");
    const [crossed] = pictureLines(finding, [{ term: "T:P", coefficient: 3 }]);
    assert.equal(pictureWords(finding, crossed), "Two lines: at the low end of P the response falls, at its high end it rises.");
  });

  test("a level line for terms not told from the noise, and no picture for a finding about the whole fit", () => {
    const [[flat]] = pictureLines({ picture: "flat", terms: ["T:F", "P:F"] }, coefficients);
    assert.deepEqual(flat, [[-1, 0], [1, 0]]); // prettier-ignore
    assert.equal(pictureWords({ picture: "flat", terms: ["T:F"] }, [flat]), "A level line: no change is told from the noise.");
    assert.deepEqual(pictureLines({ picture: null, terms: [] }, coefficients), []);
    assert.deepEqual(pictureLines({ kind: "of-an-earlier-page" }, coefficients), []);
  });

  test("every picture of a list is drawn to the furthest any of them reaches from the center", () => {
    const pictures = [{ picture: "slope", terms: ["T", "F"] }, { picture: "pair", terms: ["T:P"] }, { picture: null, terms: [] }].map((finding) => pictureLines(finding, coefficients)); // prettier-ignore
    assert.equal(pictureReach(pictures), 7);
    assert.equal(pictureReach([]), 0);
    assert.equal(pictureReach([pictureLines({ picture: "flat", terms: ["T"] }, coefficients)]), 0);
  });
});

describe("the book's Pareto plot of the coefficients", () => {
  const coefficients = [
    { term: "Intercept", label: "Intercept", coefficient: 62, ci_low: 61, ci_high: 63, true_value: 62 },
    { term: "T", label: "T", coefficient: 1.5, ci_low: 1.0, ci_high: 2.0, true_value: 2 },
    { term: "P", label: "P", coefficient: -4, ci_low: -4.5, ci_high: -3.5, true_value: -3 },
    { term: "T:P", label: "T·P", coefficient: 0.25, ci_low: -0.25, ci_high: 0.75, true_value: 0 },
  ];

  test("sizes sorted, the largest at the top, orange for positive and blue for negative", () => {
    const { data, layout } = paretoFigure(coefficients, false, null, COLOURS);
    assert.deepEqual(layout.yaxis.categoryarray, ["P", "T", "T·P"]);
    assert.equal(layout.yaxis.autorange, "reversed");
    const [positive, negative] = data;
    assert.deepEqual([positive.name, positive.y, positive.x], ["Positive", ["T", "T·P"], [1.5, 0.25]]);
    assert.deepEqual([negative.name, negative.y, negative.x], ["Negative", ["P"], [4]]);
    assert.equal(positive.marker.color, SIGN_COLOURS.positive);
    assert.equal(negative.marker.color, SIGN_COLOURS.negative);
    assert.deepEqual(SIGN_COLOURS, { positive: "#E69F00", negative: "#0072B2" }, "the book's Okabe-Ito pair");
  });

  test("each bar carries its 95% interval when there are degrees of freedom for one", () => {
    const [positive, negative, key] = paretoFigure(coefficients, false, null, COLOURS).data;
    assert.deepEqual(positive.error_x.array, [0.5, 0.5]);
    assert.deepEqual(negative.error_x.array, [0.5]);
    assert.deepEqual([key.name, key.line.color], ["95% interval", COLOURS.fg], "the legend names the line");
    assert.equal(paretoFigure(coefficients, false, null, COLOURS).layout.shapes.length, 0);
  });

  test("with none, Lenth's margins are drawn on the coefficients' scale: half the effects'", () => {
    const saturated = coefficients.map((c) => ({ ...c, ci_low: null, ci_high: null }));
    const { data, layout } = paretoFigure(saturated, false, { PSE: 1, ME: 3, SME: 6 }, COLOURS);
    assert.equal(data[0].error_x.visible, false);
    assert.deepEqual(layout.shapes.map((s) => [s.x0, s.line.dash]), [[1.5, "dash"], [3, "dot"]]);
    assert.deepEqual(layout.annotations.map((a) => a.text), ["ME", "SME"]);
    const keys = data.filter((trace) => trace.mode === "lines").map((trace) => [trace.name, trace.line.dash]);
    assert.deepEqual(keys, [
      ["Margin of error (ME)", "dash"],
      ["Simultaneous margin of error (SME)", "dot"],
    ]);
  });

  test("the true sizes beside the bars, only when the results were simulated", () => {
    assert.ok(paretoFigure(coefficients, false, null, COLOURS).data.every((trace) => trace.name !== "True size"));
    const truth = paretoFigure(coefficients, true, null, COLOURS).data.at(-1);
    assert.equal(truth.name, "True size");
    assert.deepEqual([truth.marker.color, truth.marker.line.color], ["#ffffff", "#1a1a1a"], "white face, dark edge");
    assert.deepEqual(truth.x, [3, 2, 0]);
  });
});

describe("the response surfaces", () => {
  test("one color scale and one set of levels for both", () => {
    const fitted = { data: [{ z: [[0, 1], [2, 3]] }] };
    const truth = { data: [{ z: [[-1, 1], [2, 4.5]] }] };
    shareContourScale(fitted, truth);
    for (const figure of [fitted, truth]) {
      assert.equal(figure.data[0].zmin, -1);
      assert.equal(figure.data[0].zmax, 4.5);
      assert.equal(figure.data[0].contours.size, 0.5);
      assert.equal(figure.data[0].contours.start, -1);
    }
  });

  test("round steps between contour levels", () => {
    assert.deepEqual([0.37, 1, 1.2, 3, 7, 0].map(niceStep), [0.5, 1, 2, 5, 10, 1]);
  });
});

describe("the comparison's charts", () => {
  test("an FDS curve for each design", () => {
    const fds = { "BBD [n=15]": { fraction: [0, 1], variance: [0.2, 0.9] }, "CCD [n=17]": { fraction: [0, 1], variance: [0.3, 0.6] } };
    const figure = fdsFigure(fds);
    assert.deepEqual(figure.data.map((t) => t.name), ["BBD [n=15]", "CCD [n=17]"]);
    assert.deepEqual(figure.data[1].y, [0.3, 0.6]);
  });

  test("a design the reader hides is not drawn, and every other curve keeps its color", () => {
    const curve = { fraction: [0, 1], variance: [0.2, 0.9] };
    const fds = { "BBD [n=15]": curve, "CCD [n=17]": curve, "DSD [n=11]": curve };
    const all = fdsFigure(fds);
    const some = fdsFigure(fds, { hidden: new Set(["BBD [n=15]"]) });
    assert.deepEqual(some.data.map((t) => t.visible), [false, true, true]);
    assert.deepEqual(some.data.map((t) => t.line.color), all.data.map((t) => t.line.color));
    assert.equal(new Set(all.data.map((t) => t.line.color)).size, 3, "a color each");
  });

  test("with limits on the settings, the curves run over the settings you can run, not the cube", () => {
    const fds = { "D-optimal [n=14]": { fraction: [0, 1], variance: [0.2, 0.5] } };
    assert.equal(fdsFigure(fds).layout.xaxis.title.text, "Fraction of the cube");
    const limited = fdsFigure(fds, { region: true });
    assert.equal(limited.layout.xaxis.title.text, "Fraction of the settings you can run");
    assert.match(limited.data[0].hovertemplate, /of the settings you can run</);
  });

  test("a correlation map with lines between the main effects, the squares and the interactions", () => {
    const terms = ["A", "B", "I(A ** 2)", "I(B ** 2)", "A:B"];
    const matrix = terms.map(() => terms.map(() => 0.5));
    const figure = correlationFigure(terms, matrix, 2, COLOURS);
    assert.deepEqual(figure.data[0].x, ["A", "B", "A²", "B²", "A·B"]);
    assert.equal(figure.layout.shapes.length, 4, "two lines at each of the two block edges");
  });
});

describe("the best settings", () => {
  const SENSITIVITY = [
    { name: "F", step: 0.5, down: -0.018, up: -0.018, down_runnable: true, up_runnable: true, in_model: true, units: "L/min" },
    { name: "T", step: 2.5, down: -0.247, up: 0.247, down_runnable: true, up_runnable: false, in_model: true, units: "degC" },
    { name: "P", step: 0.1, down: 0.164, up: -0.167, down_runnable: false, up_runnable: true, in_model: true, units: "bar" },
    { name: "Q", step: 1, down: 0, up: 0, down_runnable: true, up_runnable: true, in_model: false, units: "" },
  ];
  const WORDS = { label: "Yield", units: "%" };
  const colours = { ...COLOURS, warn: "#a35f00" };

  test("a bar each way for each factor in the model, the one that moves the prediction most at the top", () => {
    const figure = sensitivityFigure(SENSITIVITY, WORDS, colours);
    const [down, up] = figure.data;
    assert.deepEqual([down.name, up.name], [MOVES.down, MOVES.up]);
    assert.deepEqual(down.y, ["T", "P", "F"], "Q is not in the model");
    assert.deepEqual(down.x, [-0.247, 0.164, -0.018]);
    assert.deepEqual(up.x, [0.247, -0.167, -0.018]);
    assert.deepEqual([down.marker.color, up.marker.color], [colours.warn, colours.accent]);
    assert.equal(figure.layout.barmode, "group");
    assert.deepEqual(figure.layout.yaxis.categoryarray, ["T", "P", "F"]);
    assert.equal(figure.layout.yaxis.autorange, "reversed", "the first factor at the top");
    assert.equal(figure.layout.xaxis.title.text, "Change in Yield [%]");
    assert.equal(figure.height, sensitivityHeight(3));
  });

  test("a move outside the ranges or limits is pale, and the legend says what pale is", () => {
    const figure = sensitivityFigure(SENSITIVITY, WORDS, colours);
    const [down, up, key] = figure.data;
    assert.deepEqual(down.marker.opacity, [1, 0.3, 1]);
    assert.deepEqual(up.marker.opacity, [0.3, 1, 1]);
    assert.match(up.customdata[0], /raised 2.5 degC, outside your ranges or limits/);
    assert.equal(key.name, PALE);
    assert.deepEqual([key.type, key.x], ["scatter", [null]], "a key, which takes no place among the bars");
    const inside = sensitivityFigure([SENSITIVITY[0]], WORDS, colours);
    assert.equal(inside.data.length, 2, "nothing pale, no key");
  });

  test("the star at the best settings, on the surface's coded axes, drawn whole at its edge", () => {
    const figure = { data: [{ type: "contour", z: [[1]] }], layout: {} };
    const marked = markBest(figure, { T: 1, P: -1, F: 0.6 }, ["T", "P"], "Best settings: T = 200 degC, P = 1 bar");
    const star = marked.data.at(-1);
    assert.deepEqual([star.x, star.y], [[1], [-1]]);
    assert.deepEqual(star.marker, BEST_MARKER);
    assert.equal(star.marker.symbol, "star");
    assert.equal(star.cliponaxis, false);
    assert.equal(star.name, "Best settings");
    assert.notEqual(star.showlegend, false, "the legend names it beside the runs, in a saved picture too");
    assert.equal(star.hovertemplate, "Best settings: T = 200 degC, P = 1 bar<extra></extra>");
  });
});

describe("a card's layout", () => {
  test("the page's colors, its own height, no title, and no fixed width", () => {
    const layout = pageLayout({ title: "x", width: 900, xaxis: { scaleanchor: "y" } }, 300, COLOURS);
    assert.equal(layout.height, 300);
    assert.equal(layout.font.color, COLOURS.fg);
    assert.equal(layout.title, undefined);
    assert.equal(layout.width, undefined);
    assert.equal(layout.xaxis.constrain, "domain", "equal axes keep their range and shrink the plot");
  });

  test("every axis of a chart of panels takes the page's colors, not the first two alone", () => {
    const layout = pageLayout({ xaxis: {}, yaxis: {}, xaxis2: { type: "category" }, yaxis3: { matches: "y" } }, 300, COLOURS);
    for (const key of ["xaxis", "yaxis", "xaxis2", "yaxis3"]) assert.equal(layout[key].linecolor, COLOURS.line, key);
    assert.deepEqual([layout.xaxis2.type, layout.yaxis3.matches], ["category", "y"], "what the library set is kept");
  });

  test("no box around the legend, which the library's figures draw in black", () => {
    assert.equal(pageLayout({}, 300, COLOURS).legend.borderwidth, 0);
    assert.equal(pageLayout({ legend: { y: 1.02 } }, 300, COLOURS).legend.borderwidth, 0);
  });

  test("what the pointer rests on is named in the page's colors, on a light page or a dark one", () => {
    const dark = { ...COLOURS, fg: "#e8e8e6", panel: "#1c1e21", line: "#3a3d42" };
    const { hoverlabel } = pageLayout({}, 300, dark);
    assert.deepEqual(hoverlabel, { bgcolor: "#1c1e21", bordercolor: "#3a3d42", font: { color: "#e8e8e6", size: 12 } });
    assert.equal(pageLayout({}, 300, LIGHT).hoverlabel.bgcolor, "#ffffff");
  });

  test("an axis title is wrapped to the room its axis has, once the room is known", () => {
    const long = "Expected, were the residuals normally distributed";
    const figure = { xaxis: { title: { text: long } }, yaxis: { title: { text: "Residual [%]" } } };
    assert.equal(pageLayout(figure, 340, COLOURS).xaxis.title.text, long, "no room is known for a chart not yet shown");
    const narrow = pageLayout(figure, 340, COLOURS, { width: 340 });
    assert.equal(narrow.xaxis.title.text, "Expected, were the residuals<br>normally distributed");
    assert.equal(narrow.yaxis.title.text, "Residual [%]", "a title that fits is left on its line");
    assert.equal(pageLayout(figure, 340, COLOURS, { width: 900 }).xaxis.title.text, long);
    const beside = pageLayout(figure, 340, COLOURS, { width: 404, bar: 64 }).xaxis.title.text;
    assert.equal(beside, narrow.xaxis.title.text, "a color bar takes its width from the axis");
  });

  test("a title with markup of its own is left as it is written", () => {
    const marked = "Prediction variance / <i>s</i><sup>2</sup>, relative to one run's";
    assert.equal(pageLayout({ xaxis: { title: { text: marked } } }, 300, COLOURS, { width: 200 }).xaxis.title.text, marked);
  });

  test("in a window of its own a figure's axes fill the shape the reader gives it", () => {
    const equal = { xaxis: {}, yaxis: { scaleanchor: "x", scaleratio: 1 } };
    const free = pageLayout(equal, 300, COLOURS, { width: 800, free: true });
    assert.equal(free.yaxis.scaleanchor, undefined);
    assert.equal(free.yaxis.scaleratio, undefined);
    assert.equal(free.yaxis.constrain, undefined);
    assert.equal(equal.yaxis.scaleanchor, "x", "the figure it was drawn from is left as it was");
  });

  describe("where a figure in three dimensions is first seen from", () => {
    const grid = Array.from({ length: 11 }, (_, i) => 150 + 5 * i);
    const other = Array.from({ length: 11 }, (_, i) => 1 + 0.2 * i);
    const surface = (height) => [{ type: "surface", x: grid, y: other, z: other.map((y) => grid.map((x) => height(x, y))) }];
    const corners = [0, 1].flatMap((x) => [0, 1].flatMap((y) => [0, 1].map((z) => [x, y, z])));
    const cube = [
      { type: "scatter3d", mode: "lines", x: [0, 1], y: [0, 0], z: [0, 0] },
      { type: "scatter3d", mode: "markers+text", x: corners.map((c) => c[0]), y: corners.map((c) => c[1]), z: corners.map((c) => c[2]) },
    ];
    const turn = (eye) => Math.round((((Math.atan2(eye.y, eye.x) * 180) / Math.PI + 360) % 360) * 10) / 10;

    test("a surface is seen from its low side, so that it rises away from the reader", () => {
      assert.ok(startingEye(surface((x) => x)).x < 0, "it rises with x: the eye stands at low x");
      assert.ok(startingEye(surface((x) => -x)).x > 0, "it falls with x: the eye stands at high x");
      const both = startingEye(surface((x, y) => x + 30 * y));
      assert.ok(both.x < 0 && both.y < 0, "it rises with both: from the low corner");
      const one = startingEye(surface((x, y) => x - 30 * y));
      assert.ok(one.x < 0 && one.y > 0);
    });

    test("the more of the surface a view faces, the better: the side it rises least from loses", () => {
      // Three times as steep along y as along x, in shares of each range: the eye stands nearer the y axis.
      assert.equal(turn(startingEye(surface((x, y) => (x - 150) / 50 + (3 * (y - 1)) / 2))), 245);
      // Nine times as steep along x: the eye stands nearer the x axis, where far more of it faces the reader.
      assert.equal(turn(startingEye(surface((x, y) => (9 * (x - 150)) / 50 + (y - 1) / 2))), 205);
    });

    test("a surface starts as its flat plot reads where that view shows nearly as much as the best", () => {
      // From 245 and 295 degrees the first factor runs left to right and the second front to back.
      const peak = surface((x, y) => -(((x - 175) / 25) ** 2) - (y - 2) ** 2);
      assert.equal(turn(startingEye(peak)), 245, "a peak in the middle looks the same from every side");
      assert.equal(turn(startingEye(surface(() => 60))), 245, "as a flat surface does");
      // Three times as steep along x as along y: 205 degrees shows the most, and 245 shows 81% of that.
      assert.equal(turn(startingEye(surface((x, y) => (3 * (x - 150)) / 50 + (y - 1) / 2))), 245);
      // Falling with x and rising with y: of the two, the one on its low side.
      assert.equal(turn(startingEye(surface((x, y) => -(x - 150) / 50 + (3 * (y - 1)) / 2))), 295);
    });

    test("a surface that rises toward the reader in that view hides itself, and keeps the view that shows the most", () => {
      // The worked example's shape: up with the first factor, down with the second. Its low side is at 115 to 155.
      const tilted = surface((x, y) => (x - 150) / 50 - (y - 1) / 2);
      assert.ok([115, 155].includes(turn(startingEye(tilted))));
      assert.equal(turn(startingEye(surface((x, y) => -(y - 1)))), 65, "down with the second factor alone");
    });

    test("a cube's corners are seen 20 degrees off its diagonal, where they are furthest apart", () => {
      assert.equal(turn(startingEye(cube)), 25, "the first of the views that show the same");
    });

    test("no view looks down an axis or a diagonal, and every one stands as far out and as high", () => {
      const views = [surface((x) => x), surface((x, y) => -x - y), surface(() => 60), cube, []].map((data) => startingEye(data));
      for (const eye of views) {
        assert.ok([25, 65, 115, 155, 205, 245, 295, 335].includes(turn(eye)), `turned ${turn(eye)} degrees`);
        assert.ok(Math.abs(Math.hypot(eye.x, eye.y) - 2.33) < 1e-9);
        assert.equal(eye.z, 1.1);
      }
      assert.equal(turn(startingEye([])), 25, "a figure with nothing to choose by");
      assert.equal(turn(startingEye(surface(() => 60))), 245, "a flat surface faces every view alike: as its flat plot reads");
    });

    test("the layout takes the eye it is given, and a figure's own camera before it", () => {
      const scene = { scene: { xaxis: {} } };
      const eye = startingEye(surface((x) => x));
      assert.deepEqual(pageLayout(scene, 420, COLOURS, { eye }).scene.camera.eye, eye);
      assert.deepEqual(pageLayout(scene, 420, COLOURS).scene.camera.eye, startingEye());
    });
  });

  test("a figure in three dimensions is seen whole: from further back in a narrow room", () => {
    const scene = { scene: { xaxis: { title: { text: "T" } } } };
    const eye = (room) => pageLayout(scene, 420, COLOURS, room).scene.camera.eye;
    assert.deepEqual(eye({ width: 800 }), eye({}), "a room wider than it is tall, as one not yet known");
    // A cube seen from a corner is 0.9 times as wide as tall, and its axes' numbers and titles hang 50px out at each side.
    assert.deepEqual(eye({ width: 0.9 * 420 + 100 }), eye({}));
    const narrow = eye({ width: 520, bar: 64 });
    const back = (0.9 * 420) / (520 - 64 - 100);
    assert.ok(Math.abs(narrow.x / eye({}).x - back) < 1e-12);
    assert.ok(Math.abs(narrow.z / eye({}).z - back) < 1e-12, "back along the line it looks down");
    const phone = eye({ width: 300 });
    assert.ok(Math.abs(phone.x / eye({}).x - (0.9 * 420) / (300 - 80)) < 1e-12, "a narrow room's smaller letters hang 40px out");
    const turned = { scene: { camera: { eye: { x: 2, y: 0, z: 0 } } } };
    assert.deepEqual(pageLayout(turned, 420, COLOURS, { width: 300 }).scene.camera.eye, { x: 2, y: 0, z: 0 }, "a figure's own camera is kept");
    assert.deepEqual(pageLayout(scene, 420, COLOURS).margin, { l: 0, r: 0, t: 0, b: 0 });
  });

  test("a scene's axes keep their words in view: long titles on two lines, and the scene lifted over those under it", () => {
    const named = (text) => ({ title: { text } });
    const scene = { scene: { xaxis: named("Temperature [degC]"), yaxis: named("Flow [L/min]"), zaxis: named("Yield [%]") } };
    const wide = pageLayout(scene, 420, COLOURS, { width: 600 }).scene;
    assert.equal(wide.xaxis.title.text, "Temperature<br>[degC]", "the units under a long name");
    assert.equal(wide.yaxis.title.text, "Flow [L/min]", "a short title on one line");
    assert.deepEqual(wide.camera.center, { x: 0, y: 0, z: -0.16 }, "the camera looks under the middle, which lifts the scene");
    assert.equal(wide.zaxis.nticks, undefined);
    assert.equal(wide.xaxis.tickfont, undefined, "the figure's own letters where there is room");
  });

  test("in a narrow room a scene has smaller letters, and fewer numbers up its side", () => {
    const named = (text) => ({ title: { text } });
    const scene = { scene: { xaxis: named("Temperature [degC]"), yaxis: named("Flow [L/min]"), zaxis: named("Yield [%]") } };
    const narrow = pageLayout(scene, 340, COLOURS, { width: 300 }).scene;
    for (const axis of [narrow.xaxis, narrow.yaxis, narrow.zaxis]) {
      assert.deepEqual([axis.tickfont.size, axis.title.font.size], [11, 12]);
    }
    assert.deepEqual([narrow.zaxis.nticks, narrow.xaxis.nticks], [5, undefined], "the upright axis alone has fewer numbers");
    assert.equal(narrow.xaxis.title.text, "Temperature<br>[degC]");
    const beside = pageLayout(scene, 340, COLOURS, { width: 440, bar: 64 }).scene;
    assert.equal(beside.xaxis.tickfont.size, 11, "a color bar takes its width from the room");
  });
});

describe("one run, marked wherever it is drawn", () => {
  const runs = { type: "scatter", mode: "markers", meta: "runs", customdata: [3, 1, 2, 1], x: [10, 20, 30, 40], y: [0.1, 0.2, 0.3, 0.4] };
  const levels = { type: "scatter", meta: "runs", customdata: [[2, "Low"], [5, "High"]], x: [0, 1], y: [7, 9], xaxis: "x2" };
  const heard = [];
  onRunMarked((run) => heard.push(run));

  test("a ring around each point that is the run's, a fixed size on the screen, in the color given", () => {
    const rings = runRings([runs, { type: "scatter", customdata: [1], x: [5], y: [5] }], 1, COLOURS.warn);
    assert.deepEqual(rings.map((ring) => [ring.xanchor, ring.yanchor]), [[20, 0.2], [40, 0.4]], "not of a trace that draws no runs");
    const [ring] = rings;
    assert.deepEqual([ring.type, ring.name, ring.xsizemode, ring.ysizemode], ["circle", RUN_RING, "pixel", "pixel"]);
    assert.deepEqual([ring.x0, ring.x1, ring.y0, ring.y1], [-9, 9, -9, 9]);
    assert.deepEqual(ring.line, { color: COLOURS.warn, width: 3 });
    assert.equal(ring.fillcolor, undefined, "a ring, which leaves its point to be seen");
  });

  test("no ring for no run, or on a chart without the run; a point may hold its run with other words", () => {
    assert.deepEqual(runRings([runs], null, COLOURS.warn), []);
    assert.deepEqual(runRings([runs], 9, COLOURS.warn), []);
    const [ring] = runRings([levels], 5, COLOURS.warn);
    assert.deepEqual([ring.xanchor, ring.yanchor, ring.xref, ring.yref], [1, 9, "x2", "y"], "on the trace's own axes");
  });

  test("the traces of the runs are drawn as they are: a mark leaves them, and the pointer on them, alone", () => {
    const [drawn] = pageData([runs]);
    assert.equal(drawn, runs);
  });

  test("the run the pointer rests on is marked, and let go when it moves off", () => {
    assert.equal(markedRun(), null);
    restOnRun(1);
    assert.equal(markedRun(), 1);
    restOnRun(2);
    restOnRun(null);
    assert.equal(markedRun(), null);
    assert.deepEqual(heard, [1, 2, null], "the app hears each change, to mark the run's rows");
  });

  test("a chart the pointer has left does not let go of the run it rests on in another", () => {
    heard.length = 0;
    const [surface, residuals] = [{}, {}];
    restOnRun(4, surface);
    restOnRun(7, residuals); // the pointer is on the next chart before the first says it has left
    restOnRun(null, surface);
    assert.equal(markedRun(), 7, "the first chart's leaving comes late, and is not the pointer's");
    restOnRun(null, residuals);
    assert.equal(markedRun(), null);
    restOnRun(2); // a table's row
    restOnRun(null, residuals);
    assert.equal(markedRun(), 2, "nor does it let go of a row's run");
    restOnRun(null);
    assert.deepEqual(heard, [4, 7, null, 2, null]);
  });

  test("a press keeps a run marked while the pointer rests elsewhere, until it is pressed again", () => {
    heard.length = 0;
    pressRun(3);
    restOnRun(1);
    restOnRun(null);
    assert.equal(markedRun(), 3);
    pressRun(2);
    assert.equal(markedRun(), 2, "a press on another run marks that one");
    pressRun(2);
    assert.equal(markedRun(), null);
    restOnRun(1);
    assert.equal(markedRun(), 1, "and the pointer marks again");
    pressRun(1);
    pressRun(null);
    assert.equal(markedRun(), null, "Escape lets go of a run a press marked");
    assert.deepEqual(heard, [3, 2, null, 1, null], "the app hears a change once");
  });
});

describe("an axis title wrapped to its room", () => {
  test("broken at its spaces, into as few lines as fit", () => {
    assert.equal(wrapped("Yield [%]", 300), "Yield [%]");
    assert.equal(wrapped("one two three four", 70, 10), "one two<br>three four", "12 letters to a line");
    assert.equal(wrapped("Predicted Conversion of the limiting reagent (mol %)", 200).split("<br>").length, 3);
  });

  test("a word longer than the room is left whole, and the narrowest room still holds eight letters", () => {
    assert.equal(wrapped("Supercalifragilistic yield", 50, 10), "Supercalifragilistic<br>yield");
    assert.equal(wrapped("a b c d e f", 1, 10), "a b c d<br>e f");
  });
});

describe("a figure's traces, as the page draws them", () => {
  test("a color bar is narrow, with its title along its side", () => {
    const contour = { type: "contour", z: [[1]], colorbar: { title: { text: "Yield [%]" } } };
    const [drawn] = pageData([contour]);
    assert.deepEqual(drawn.colorbar, { thickness: 12, outlinewidth: 0, title: { side: "right", text: "Yield [%]" } });
    assert.deepEqual(contour.colorbar, { title: { text: "Yield [%]" } }, "the figure it was drawn from is left as it was");
    assert.equal(pageData([{ type: "surface", z: [[1]] }])[0].colorbar.title.side, "right", "one with no title yet");
    assert.equal(pageData([{ type: "heatmap", colorbar: { thickness: 20 } }])[0].colorbar.thickness, 20, "a figure's own width is kept");
  });

  test("a trace with no color bar is drawn as it is", () => {
    const hidden = { type: "heatmap", z: [[1]], showscale: false };
    const line = { type: "scatter", x: [1], y: [1] };
    const [first, second] = pageData([hidden, line]);
    assert.equal(first, hidden);
    assert.equal(second, line);
  });
});

describe("a surface's colors, on a light page and on a dark one", () => {
  const DARK = { ...LIGHT, fg: "#e8e8e6", panel: "#1c1e21" };
  // The contrast of two colors as WCAG measures it, from each one's luminance: 1 for the same color, 21 at most.
  const linear = (part) => (part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4);
  const luminance = (hex) => [0.2126, 0.7152, 0.0722].reduce((sum, w, i) => sum + w * linear(parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16) / 255), 0);
  const contrast = (a, b) => (Math.max(luminance(a), luminance(b)) + 0.05) / (Math.min(luminance(a), luminance(b)) + 0.05);
  const bands = { type: "contour", z: [[1]], colorscale: SURFACE.map(([at, hex]) => [at, hex]), contours: { showlabels: true } };

  test("a page is dark when its text is the light part of it", () => {
    assert.equal(lightness("#000000"), 0);
    assert.equal(lightness("#ffffff"), 1);
    assert.equal(lightness("#fff"), 1, "a color of three digits");
    assert.equal(isDark(LIGHT), false);
    assert.equal(isDark(DARK), true);
    assert.equal(isDark(COLOURS), false);
  });

  test("each map runs one way all along, and low fades into the page: light on a light page, dark on a dark one", () => {
    const steps = (ramp) => ramp.map(([, hex]) => lightness(hex));
    for (const name of Object.keys(COLOUR_MAPS)) {
      const [light, dark] = [rampOf(name), rampOf(name, true)];
      assert.ok(steps(light).every((one, i, all) => i === 0 || one < all[i - 1]), `${name}: darker as the value rises, on a light page`);
      assert.ok(steps(dark).every((one, i, all) => i === 0 || one > all[i - 1]), `${name}: lighter as it rises, on a dark page`);
      assert.deepEqual(dark.map(([at]) => at), [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]);
      assert.deepEqual(light.map(([, hex]) => hex), dark.map(([, hex]) => hex).reverse(), "one map, read from its other end");
      assert.ok(contrast(dark.at(-1)[1], DARK.panel) > 7, `${name}: high stands out on a dark page`);
      assert.ok(contrast(light.at(-1)[1], LIGHT.panel) > 7, `${name}: and on a light one`);
      assert.notEqual(COLOUR_MAPS[name].at(-1).toLowerCase(), "#ffffff", `${name}: no end is the page itself`);
    }
    assert.deepEqual(SURFACE, rampOf(DEFAULT_COLOUR_MAP), "the library's ramp is the default map on a light page");
    assert.deepEqual(rampFor(LIGHT), SURFACE);
    assert.deepEqual(rampFor(DARK), rampOf(DEFAULT_COLOUR_MAP, true));
  });

  test("the charts are drawn in the map that is chosen, and in the default for a name the page lacks", () => {
    try {
      setColourMap("lajolla");
      assert.equal(colourMap(), "lajolla");
      assert.deepEqual(rampFor(DARK), rampOf("lajolla", true));
      assert.deepEqual(pageData([bands], LIGHT)[0].colorscale, rampOf("lajolla"), "a figure from Python follows it");
      setColourMap("lajolla", true);
      assert.equal(colourMapFlipped(), true);
      assert.deepEqual(rampFor(LIGHT), rampOf("lajolla", true), "flipped, a low value is the map's dark end on a light page");
      assert.deepEqual(rampFor(DARK), rampOf("lajolla"), "and its light end on a dark one");
      setColourMap("lajolla", "yes");
      assert.equal(colourMapFlipped(), false, "only true flips it");
      for (const not of ["plasma", undefined, null, "constructor"]) {
        setColourMap(not);
        assert.equal(colourMap(), DEFAULT_COLOUR_MAP, String(not));
      }
    } finally {
      setColourMap(DEFAULT_COLOUR_MAP);
    }
  });

  test("a figure from Python in the library's ramp is drawn in the page's ramp, dark for low on a dark page", () => {
    const DEEP = rampOf(DEFAULT_COLOUR_MAP, true);
    assert.deepEqual(pageData([bands], LIGHT)[0].colorscale, bands.colorscale);
    assert.deepEqual(pageData([bands], DARK)[0].colorscale, DEEP);
    assert.deepEqual(pageData([{ ...bands, type: "surface" }], DARK)[0].colorscale, DEEP);
    const other = [[0, "#DC2626"], [1, "#059669"]];
    assert.equal(pageData([{ ...bands, colorscale: other }], DARK)[0].colorscale, other, "a ramp with a meaning of its own");
    assert.equal(pageData([{ ...bands, colorscale: "Blues" }], DARK)[0].colorscale, "Blues");
    assert.deepEqual(pageData([bands])[0].colorscale, bands.colorscale, "a report's figure is the light page's");
  });

  test("the numbers on a contour's lines are in the page's ink, with a halo in the page's color", () => {
    for (const colours of [LIGHT, DARK]) {
      const [labels, ...others] = pageLayout({}, 300, colours).template.data.contour;
      assert.deepEqual(others, []);
      assert.deepEqual(labels, contourDefaults(colours));
      assert.equal(labels.line.color, colours.panel, "the lines between the bands in the page's color (#1242)");
      const { color, shadow } = labels.contours.labelfont;
      assert.equal(color, colours.fg);
      assert.equal(shadow.split(", ").length, 4, "a shadow to each corner");
      assert.ok(shadow.split(", ").every((part) => part.endsWith(` 1px ${colours.panel}`)));
      assert.ok(contrast(colours.fg, colours.panel) > 7, "the ink reads on its halo, whatever band is under it");
    }
  });

  test("the font is a default of the figure: what else the figure's template sets is kept", () => {
    const own = { layout: { colorway: ["#0072B2"] }, data: { scatter: [{ mode: "lines" }] } };
    const { template } = pageLayout({ template: own }, 300, DARK);
    assert.deepEqual(template.layout, own.layout);
    assert.deepEqual(template.data.scatter, own.data.scatter);
    assert.deepEqual(template.data.contour, [contourDefaults(DARK)]);
    assert.deepEqual(own.data, { scatter: [{ mode: "lines" }] }, "the figure it was drawn from is left as it was");
  });

  test("a trace's own contours are left as they are: Plotly keeps the levels it chose there", () => {
    const drawn = pageData([bands], DARK)[0];
    assert.equal(drawn.contours, bands.contours, "the same object, which a figure drawn again brings back");
    assert.deepEqual(bands.contours, { showlabels: true });
    const lines = { type: "contour", z: [[1]], showscale: false, contours: { showlabels: true, coloring: "lines" } };
    assert.equal(pageData([lines], DARK)[0], lines);
  });

  test("the page's own surface and its correlation map take the dark page's ramp", () => {
    const ternary = {
      components: ["A", "B", "C"],
      grid: { a: [1, 0, 0], b: [0, 1, 0], c: [0, 0, 1], fitted: [30, 25, 20], true: null },
      runs: { a: [1], b: [0], c: [0], y: [30.2] },
    };
    const DEEP = rampOf(DEFAULT_COLOUR_MAP, true);
    assert.deepEqual(ternaryFigure(ternary, { response: "Hardness" }, DARK).data[0].marker.colorscale, DEEP);
    // A correlation has a sign, so its map runs from -1 to +1 in a map of two colors, whatever map the study chose.
    const drawn = (colours) => correlationFigure(["A", "B"], [[1, -0.4], [-0.4, 1]], 2, colours).data[0];
    assert.deepEqual([drawn(LIGHT).zmin, drawn(LIGHT).zmax], [-1, 1]);
    assert.deepEqual(drawn(LIGHT).colorscale, divergingRamp());
    assert.deepEqual(drawn(DARK).colorscale, divergingRamp(true));
    const zero = (ramp) => ramp[4];
    assert.equal(zero(divergingRamp())[0], 0.5, "zero is the middle of the map");
    assert.ok(lightness(zero(divergingRamp())[1]) > 0.85, "no correlation is near white on a light page");
    assert.ok(lightness(zero(divergingRamp(true))[1]) < 0.1, "and near black on a dark one");
    assert.match(drawn(LIGHT).hovertemplate, / r = %\{z:\.2f\}/, "the pointer reads the correlation with its sign");
    assert.deepEqual(Object.keys(DIVERGING_COLOUR_MAPS), ["vik", "berlin"]);
    // The catalog's caption over the map names the colors and the ends that are drawn.
    const hue = (hex) => (parseInt(hex.slice(1, 3), 16) > parseInt(hex.slice(5, 7), 16) ? "red" : "blue");
    const { colorscale, zmin, zmax } = drawn(LIGHT);
    assert.deepEqual([colorscale[1], colorscale.at(-2)].map(([, hex]) => hue(hex)), ["blue", "red"]);
    assert.ok(CORRELATION_CAPTION.includes(`from ${zmin} to +${zmax}: blue for two terms that move opposite ways, red for two that move together`));
    assert.match(CORRELATION_CAPTION, /the color of the page at 0/);
    assert.doesNotMatch(CORRELATION_CAPTION, /absolute|\|r\||white|dark/);
    // A pair that moves opposite ways, by hand: B is A with its sign turned.
    assert.equal(correlationMap([[-1, 1], [1, -1], [-1, 1], [1, -1]], ["A", "B"]).matrix[0][1], -1);
  });
});

describe("a mixture's overlay of the acceptable ranges", () => {
  const PAGE = { fg: "#1d1d1f", muted: "#5f6368", line: "#dcd8ce", accent: "#2c5f7c", warn: "#a35f00", ok: "#1e7b3a", error: "#b3261e" };
  const OVERLAY = {
    kind: "ternary",
    components: ["A", "B", "C"],
    a: [1, 0.5, 0, 0],
    b: [0, 0.5, 1, 0],
    c: [0, 0, 0, 1],
    responses: [
      { name: "Hardness", z: [30, 31, 25, 20], levels: [26], lines: [{ a: [0.6, 0.5, null], b: [0.4, 0.3, null], c: [0, 0.2, null] }] },
      { name: "Cost", z: [20, 18, 10, 15], levels: [30], lines: [{ a: [], b: [], c: [] }] },
    ],
    acceptable: [1, 1, 0, 0],
    at: [0.6, 0.35, 0.05],
  };
  const RESPONSES = [
    { name: "Hardness", label: "Hardness", units: "HV", goal: "maximize", low: 26, high: 31 },
    { name: "Cost", label: "Cost", units: "$/kg", goal: "minimize", low: 10, high: 30 },
  ];

  test("shaded at the blends where every response is acceptable, a line at each boundary, a star at the balanced blend", () => {
    const { data, layout } = blendOverlayFigure(OVERLAY, RESPONSES, PAGE);
    const [shade, hardness, cost] = data;
    assert.equal(shade.type, "scatterternary");
    assert.equal(shade.name, SHADED);
    assert.deepEqual([shade.a, shade.b, shade.c], [[1, 0.5], [0, 0.5], [0, 0]], "the acceptable blends only");
    assert.deepEqual([hardness.mode, hardness.a], ["lines", [0.6, 0.5, null]], "segments kept apart by a gap");
    assert.equal(hardness.name, "Hardness: 26 HV and above");
    assert.equal(hardness.showlegend, true);
    assert.equal(cost.showlegend, false, "a boundary the blends do not reach has no key");
    assert.notEqual(hardness.line.dash, cost.line.dash, "each line reads without its color");
    const star = data.at(-1);
    assert.equal(star.name, BALANCED_BLEND);
    assert.deepEqual([star.a, star.b, star.c], [[0.6], [0.35], [0.05]]);
    assert.equal(star.marker, BEST_MARKER);
    assert.deepEqual([layout.ternary.aaxis.title.text, layout.ternary.baxis.title.text, layout.ternary.caxis.title.text], ["A", "B", "C"]);
    assert.ok(layout.legend.y > 1.05, "the legend is clear of the name of the component at the top corner");
  });

  test("a target's triangle has each response's line at its target, the runs and the blend found, and no shading", () => {
    const hardness = { ...OVERLAY.responses[0], levels: [28] };
    const target = { ...OVERLAY, responses: [hardness], acceptable: null, runs: [[1, 0, 0], [0.5, 0.5, 0]] };
    const asked = [{ name: "Hardness", label: "Hardness", units: "HV", target: 28 }];
    const { data } = blendOverlayFigure(target, asked, PAGE, { star: FOUND_BLEND, named: targetName });
    assert.deepEqual(data.map((trace) => trace.name), ["Hardness at 28 HV", RUNS_MADE, FOUND_BLEND], "nothing is shaded");
    const [, runs] = data;
    assert.deepEqual([runs.a, runs.b, runs.c], [[1, 0.5], [0, 0.5], [0, 0]], "each blend the runs were made at");
    assert.ok(data.every((trace) => trace.type === "scatterternary"));
  });

  test("a specification's triangle shades the blends that meet it, draws each chance reached, and stars the surest", () => {
    const line = (chance, a) => ({ chance, a, b: a.map((v) => (v === null ? null : 1 - v)), c: a.map((v) => (v === null ? null : 0)) });
    const chances = [line(0.5, [0.7, 0.4, null]), line(0.9, [])];
    const windowed = [{ name: "Hardness", label: "Hardness", units: "HV", low: 26, high: null }];
    const judged = { ...OVERLAY, responses: [OVERLAY.responses[0]], chances, runs: [[1, 0, 0]] };
    const options = { shaded: IN_WINDOWS, star: SUREST_BLEND, named: windowName };
    const { data } = blendOverlayFigure(judged, windowed, PAGE, options);
    assert.deepEqual(data.map((trace) => trace.name), [IN_WINDOWS, "Hardness: 26 HV and above", chanceName(0.5), RUNS_MADE, SUREST_BLEND]);
    const even = data[2];
    assert.deepEqual([even.mode, even.a, even.line.dash], ["lines", [0.7, 0.4, null], "solid"], "the surest line drawn is solid");
    const both = blendOverlayFigure({ ...judged, chances: [chances[0], line(0.9, [0.6, 0.5, null])] }, windowed, PAGE, options).data;
    assert.deepEqual(both.slice(2, 4).map((trace) => [trace.name, trace.line.dash]), [[chanceName(0.5), "dot"], [chanceName(0.9), "solid"]]);
    const unknown = blendOverlayFigure({ ...judged, chances: null, at: null }, windowed, PAGE, options).data;
    assert.deepEqual(unknown.map((trace) => trace.name), [IN_WINDOWS, "Hardness: 26 HV and above", RUNS_MADE], "no chance: no line, and no star");
  });
});

describe("the overlay of the acceptable ranges", () => {
  const PAGE = { fg: "#1d1d1f", muted: "#5f6368", line: "#dcd8ce", accent: "#2c5f7c", warn: "#a35f00", ok: "#1e7b3a", error: "#b3261e" };
  const grid = [-1, 0, 1];
  const OVERLAY = {
    x: "T",
    y: "P",
    grid,
    ticks: { T: { tickvals: [-1, 0, 1], ticktext: ["150", "175", "200"] }, P: { tickvals: [-1, 0, 1], ticktext: ["1", "2", "3"] } },
    responses: [
      { name: "Yield", z: [[50, 55, 60], [52, 57, 62], [54, 59, 64]], levels: [55] },
      { name: "Purity", z: [[97, 98, 99], [97, 98, 99], [97, 98, 99]], levels: [97.5, 99.5] },
    ],
    acceptable: [[0, 1, 1], [0, 1, 1], [0, 1, 1]],
    runnable: null,
    at: [0.25, -0.5],
    held: [],
  };
  const RESPONSES = [
    { name: "Yield", label: "Yield", units: "%", goal: "maximize", low: 55, high: 64 },
    { name: "Purity", label: "Purity", units: "%", goal: "target", target: 98.5, low: 97.5, high: 99.5 },
  ];
  const AXES = { T: "T [degC]", P: "P [bar]" };

  test("a color of the page's with an opacity, for a shading the lines show through", () => {
    assert.equal(withAlpha("#2c5f7c", 0.2), "rgba(44, 95, 124, 0.2)");
    assert.equal(withAlpha("#06c", 0.5), "rgba(0, 102, 204, 0.5)");
    assert.equal(withAlpha("rebeccapurple", 0.5), "rebeccapurple", "a color that is no hex code is kept");
  });

  test("each response's boundary is named by the results it accepts", () => {
    assert.equal(boundaryName(RESPONSES[0]), "Yield: 55% and above");
    assert.equal(boundaryName({ label: "Cost", units: "$/kg", goal: "minimize", low: 10, high: 12.5 }), "Cost: 12.5 $/kg and below");
    assert.equal(boundaryName(RESPONSES[1]), "Purity: 97.5 to 99.5%");
  });

  test("shaded where every response is acceptable, a line at each boundary, and a star at the balanced settings", () => {
    const figure = overlayFigure(OVERLAY, RESPONSES, AXES, PAGE);
    const [shade, yieldLine, purityLine] = figure.data;
    assert.equal(shade.contours.type, "constraint");
    assert.equal(shade.contours.operation, "<", "Plotly fills the side a constraint rules out: here, the 1s");
    // The mask, with a border of 0 beyond the axes, so a region acceptable to the edge is still shaded.
    assert.deepEqual(shade.z, [[0, 0, 0, 0, 0], ...OVERLAY.acceptable.map((row) => [0, ...row, 0]), [0, 0, 0, 0, 0]]);
    assert.deepEqual(shade.x, [-2, -1, 0, 1, 2]);
    assert.equal(shade.fillcolor, "rgba(44, 95, 124, 0.22)");
    // A yield to maximize: its low end, the one level drawn, the next beyond every value the yield takes here.
    assert.deepEqual([yieldLine.contours.start, yieldLine.contours.end, yieldLine.contours.size], [55, 70, 15]);
    assert.deepEqual([purityLine.contours.start, purityLine.contours.end, purityLine.contours.size], [97.5, 99.5, 2], "a target: both ends");
    assert.equal(yieldLine.contours.coloring, "none");
    assert.ok(yieldLine.contours.showlabels, "each boundary carries its value");
    assert.deepEqual([yieldLine.line.color, yieldLine.line.dash], [PAGE.accent, RESPONSE_DASHES[0]]);
    assert.deepEqual([purityLine.line.color, purityLine.line.dash], [PAGE.warn, RESPONSE_DASHES[1]], "a color and a dash each");
    const star = figure.data.at(-1);
    assert.equal(star.name, BALANCED);
    assert.deepEqual([star.x[0], star.y[0]], OVERLAY.at);
    assert.deepEqual(star.marker, BEST_MARKER);
    const legend = figure.data.filter((t) => t.showlegend !== false).map((t) => t.name);
    assert.deepEqual(legend, [SHADED, "Yield: 55% and above", "Purity: 97.5 to 99.5%", BALANCED]);
  });

  test("its axes are the two factors in their own units, square, ticked at their settings", () => {
    const { layout } = overlayFigure(OVERLAY, RESPONSES, AXES, PAGE);
    assert.equal(layout.xaxis.title.text, "T [degC]");
    assert.deepEqual(layout.xaxis.ticktext, ["150", "175", "200"]);
    assert.deepEqual(layout.yaxis.range, [-1, 1]);
    assert.equal(layout.yaxis.scaleanchor, "x");
  });

  test("with limits on the settings, what cannot be run is gray, and the legend says so", () => {
    const limited = { ...OVERLAY, runnable: [[1, 1, 0], [1, 1, 0], [1, 1, 1]] };
    const figure = overlayFigure(limited, RESPONSES, AXES, PAGE);
    const grey = figure.data[1];
    assert.equal(grey.contours.operation, "<");
    assert.deepEqual(grey.z.slice(1, -1).map((row) => row.slice(1, -1)), [[0, 0, 1], [0, 0, 1], [0, 0, 0]], "1 where the setting cannot be run");
    assert.ok(grey.z[0].every((v) => v === 0), "a border of 0s, so gray to the edge still has an edge");
    assert.ok(figure.data.some((t) => t.name === GREYED && t.showlegend !== false));
  });

  test("a boundary that misses the settings drawn has no key in the legend", () => {
    const missed = { name: "Yield", z: OVERLAY.responses[0].z, levels: [40] };
    assert.equal(boundaryDrawn(OVERLAY.responses[0]), true);
    assert.equal(boundaryDrawn(OVERLAY.responses[1]), true, "a target with one end inside the values drawn");
    assert.equal(boundaryDrawn(missed), false);
    const figure = overlayFigure({ ...OVERLAY, responses: [missed, OVERLAY.responses[1]] }, RESPONSES, AXES, PAGE);
    const legend = figure.data.filter((t) => t.showlegend !== false).map((t) => t.name);
    assert.deepEqual(legend, [SHADED, "Purity: 97.5 to 99.5%", BALANCED]);
  });

  test("five responses take five colors and five dashes", () => {
    const five = Array.from({ length: 5 }, (_, i) => ({ name: `R${i}`, z: OVERLAY.responses[0].z, levels: [55] }));
    const words = five.map((r) => ({ name: r.name, label: r.name, units: "", goal: "maximize", low: 55, high: 60 }));
    const lines = overlayFigure({ ...OVERLAY, responses: five }, words, AXES, PAGE).data.filter((t) => t.type === "contour" && t.contours.coloring === "none");
    assert.equal(new Set(lines.map((t) => t.line.color)).size, 5);
    assert.equal(new Set(lines.map((t) => t.line.dash)).size, 5);
  });
});

describe("a mixture's pictures", () => {
  const ternary = {
    components: ["Water", "Oil", "Wax"],
    grid: { a: [1, 0, 0, 0.5], b: [0, 1, 0, 0.5], c: [0, 0, 1, 0], fitted: [30, 25, 20, 31], true: [30, 25, 20, 33] },
    runs: { a: [1, 0.5], b: [0, 0.5], c: [0, 0], y: [30.2, 31.4] },
  };

  test("a triangle of blends, colored by the response on one scale for the fitted and the true surface", () => {
    assert.deepEqual(ternaryRange(ternary), [20, 33]);
    assert.deepEqual(ternaryRange({ ...ternary, grid: { ...ternary.grid, true: null } }), [20, 31]);
    // Drawn at settings of process variables, the scale is the one Python gives: the same at every setting.
    assert.deepEqual(ternaryRange({ ...ternary, range: [12, 40] }), [12, 40]);
    // And the picture names those settings itself, so a saved picture and a report keep them.
    assert.equal(ternaryFigure(ternary, { response: "Hardness" }, COLOURS).layout.annotations, undefined);
    const [note] = ternaryFigure(ternary, { response: "Hardness", process: "Thickness = 80 um" }, COLOURS).layout.annotations;
    assert.deepEqual([note.text, note.xref, note.x, note.y, note.showarrow], ["Thickness = 80 um", "paper", 0, 1, false]);
    const { data, layout } = ternaryFigure(ternary, { response: "Hardness", units: "HV" }, COLOURS);
    const [surface, runs] = data;
    assert.equal(surface.type, "scatterternary");
    assert.deepEqual(surface.marker.color, ternary.grid.fitted);
    assert.deepEqual([surface.marker.cmin, surface.marker.cmax], [20, 33]);
    assert.deepEqual(surface.marker.colorscale, SURFACE);
    assert.equal(surface.marker.colorbar.title.text, "Hardness [HV]");
    assert.deepEqual(runs.customdata, ternary.runs.y);
    assert.equal(runs.marker.color, "#ffffff", "a white face, which reads on every blue");
    assert.deepEqual([layout.ternary.aaxis.title.text, layout.ternary.baxis.title.text, layout.ternary.caxis.title.text], ternary.components);
    const truth = ternaryFigure(ternary, { response: "Hardness", values: "true", range: [0, 40] }, COLOURS).data[0];
    assert.deepEqual(truth.marker.color, ternary.grid.true);
    assert.deepEqual([truth.marker.cmin, truth.marker.cmax], [0, 40]);
  });

  test("the best blend starred on the triangle", () => {
    assert.equal(ternaryFigure(ternary, { response: "Hardness" }, COLOURS).data.length, 2, "no star without a best blend");
    const best = { Water: 0.938, Oil: 0.062, Wax: 0 };
    const star = ternaryFigure(ternary, { response: "Hardness", best }, COLOURS).data.at(-1);
    assert.equal(star.name, BEST_BLEND);
    assert.deepEqual([star.a, star.b, star.c], [[0.938], [0.062], [0]]);
    assert.equal(star.marker, BEST_MARKER);
  });

  test("a line per component along its Cox direction, the true process dotted in the same color", () => {
    const traces = ["A", "B", "C", "D"].map((component, i) => ({ component, change: [-0.25, 0, 0.75], fitted: [1, 2, 3 + i], true: null }));
    const plain = coxFigure({ components: ["A", "B", "C", "D"], traces }, { response: "y" }, COLOURS);
    assert.deepEqual(plain.data.map((t) => t.name), ["A", "B", "C", "D"]);
    assert.equal(plain.layout.yaxis.title.text, "Fitted y");
    const simulated = traces.map((t) => ({ ...t, true: [1, 2, 3] }));
    const { data } = coxFigure({ components: ["A", "B", "C", "D"], traces: simulated }, { response: "y", units: "%" }, COLOURS);
    assert.equal(data.length, 9, "each component's two lines, and a key for the dotted ones");
    assert.equal(data[1].line.dash, "dot");
    assert.equal(data[1].line.color, data[0].line.color);
    assert.equal(data.at(-1).name, "True process");
  });

  test("drawn through the best blend, the lines cross at the star", () => {
    const traces = ["A", "B", "C", "D"].map((component) => ({ component, change: [-0.25, 0, 0.75], fitted: [1, 2, 1.5], true: null }));
    // Of a mixture with process variables, the axis names the settings of the process the lines are drawn at.
    const set = coxFigure({ components: ["A", "B", "C", "D"], traces }, { response: "y", process: "Speed = 300 rpm" }, COLOURS);
    assert.equal(set.layout.xaxis.title.text, "Change in the component's proportion from the reference blend, at Speed = 300 rpm");
    const through = coxFigure({ components: ["A", "B", "C", "D"], traces, through: "best" }, { response: "y", best: 2 }, COLOURS);
    const star = through.data.at(-1);
    assert.equal(star.name, BEST_BLEND);
    assert.deepEqual([star.x, star.y], [[0], [2]]);
    assert.equal(through.layout.xaxis.title.text, "Change in the component's proportion from the best blend");
    const plain = coxFigure({ components: ["A", "B", "C", "D"], traces }, { response: "y" }, COLOURS);
    assert.equal(plain.layout.xaxis.title.text, "Change in the component's proportion from the reference blend");
    assert.ok(!plain.data.some((t) => t.name === BEST_BLEND));
  });

  test("a mixture's coefficients are in the response's units, not coded ones", () => {
    const coefficients = [{ term: "A", label: "A", coefficient: 30, ci_low: 29, ci_high: 31 }];
    assert.equal(coefficientFigure(coefficients, false, COLOURS, { mixture: true }).layout.xaxis.title.text, "Coefficient");
    assert.equal(coefficientFigure(coefficients, false, COLOURS).layout.xaxis.title.text, "Coefficient, coded units");
  });
});

test("a report's charts take the light theme's colors, as style.css gives them", () => {
  const css = readFileSync(new URL("../../../web/style.css", import.meta.url), "utf8");
  const start = css.indexOf(":root {");
  const light = css.slice(start, css.indexOf("}", start));
  for (const [name, colour] of Object.entries(LIGHT)) assert.match(light, new RegExp(`--${name}: ${colour};`), name);
});

test("a figure saved on a dark background takes the dark theme's colors, as style.css gives them", () => {
  const css = readFileSync(new URL("../../../web/style.css", import.meta.url), "utf8");
  const start = css.indexOf(':root[data-theme="dark"] {');
  const dark = css.slice(start, css.indexOf("}", start));
  for (const [name, colour] of Object.entries(DARK_THEME)) assert.match(dark, new RegExp(`--${name}: ${colour};`), name);
  assert.ok(isDark(DARK_THEME));
});

describe("a campaign's two charts: every run in order, and every run where it was made", () => {
  const colours = { ...COLOURS, panel: "#fff" };
  const words = { label: "Yield", units: "%", goal: "maximize" };
  // Three rounds: two runs, one run, three runs, each with its place over T and P.
  const runs = [
    { round: 1, run: 0, value: 60, at: [150, 1] },
    { round: 1, run: 2, value: 64, at: [200, 3] },
    { round: 2, run: 0, value: 63, at: [175, 2] },
    { round: 3, run: 0, value: 66, at: [225, 2] },
    { round: 3, run: 1, value: 65, at: [250, 1] },
    { round: 3, run: 2, value: 69, at: [250, 3] },
  ];
  const best = [60, 64, 64, 66, 66, 69];

  test("every run in the order they were made, a mark each, colored by its round", () => {
    const { data, layout } = campaignRunsFigure(runs, best, words, colours);
    const rounds = data.filter((trace) => trace.mode === "markers");
    assert.deepEqual(rounds.map((trace) => trace.name), ["Round 1", "Round 2", "Round 3"]); // prettier-ignore
    assert.deepEqual(rounds.map((trace) => trace.x), [[1, 2], [3], [4, 5, 6]], "counted through the campaign"); // prettier-ignore
    assert.deepEqual(rounds.map((trace) => trace.y), [[60, 64], [63], [66, 65, 69]]); // prettier-ignore
    assert.deepEqual(rounds[0].customdata, [1, 3], "each mark knows its run of its own round");
    assert.equal(new Set(rounds.map((trace) => trace.marker.color)).size, 3, "a color a round");
    assert.equal(rounds[0].hovertemplate, "Round 1, run %{customdata}<br>Yield: %{y:.4g} %<extra></extra>");
    assert.deepEqual([layout.xaxis.range, layout.yaxis.title.text], [[0.5, 6.5], "Yield [%]"]);
    assert.equal(campaignRunsFigure(runs.slice(0, 2), best.slice(0, 2), words, colours).data.filter((trace) => trace.mode === "markers").length, 1, "one round is one color");
  });

  test("with a round whose order is not known, the runs are round by round and have no best so far", () => {
    assert.equal(campaignRunsFigure(runs, best, words, colours).layout.xaxis.title.text, "Runs, in the order they were made");
    const { data, layout } = campaignRunsFigure(runs, best, { ...words, unordered: true }, colours);
    assert.equal(layout.xaxis.title.text, "Runs, round by round");
    assert.deepEqual(data.map((trace) => trace.name), ["Round 1", "Round 2", "Round 3"]); // prettier-ignore
  });

  test("the best result so far is a stepped line, and a target a level one", () => {
    const { data } = campaignRunsFigure(runs, best, words, colours);
    const line = data.find((trace) => trace.name === CAMPAIGN_MARKS.best);
    assert.deepEqual([line.x, line.y, line.line.shape], [[1, 2, 3, 4, 5, 6], best, "hv"]);
    assert.ok(!data.some((trace) => trace.name === CAMPAIGN_MARKS.target), "no target to draw when the goal is the highest");
    const none = campaignRunsFigure(runs, runs.map(() => null), { ...words, goal: "" }, colours).data; // prettier-ignore
    assert.ok(!none.some((trace) => trace.name === CAMPAIGN_MARKS.best), "a goal that names no best draws no line of it");
    const aimed = campaignRunsFigure(runs, best, { ...words, goal: "target", target: "65" }, colours).data;
    const target = aimed.find((trace) => trace.name === CAMPAIGN_MARKS.target);
    assert.deepEqual([target.x, target.y, target.line.dash], [[0.5, 6.5], [65, 65], "dash"]);
    assert.ok(!campaignRunsFigure(runs, best, { ...words, goal: "target", target: "" }, colours).data.some((trace) => trace.name === CAMPAIGN_MARKS.target), "a target not typed is no line"); // prettier-ignore
  });

  const surface = (x, y, level) => ({ x, y, z: y.map((_, j) => x.map((_, i) => level + i + j)) });
  const axes = [{ name: "T", units: "degC" }, { name: "P", units: "bar" }]; // prettier-ignore
  const drawn = (count) =>
    [
      { round: 1, x: [150, 200], y: [1, 3], surface: surface([150, 175, 200], [1, 2, 3], 60) },
      { round: 2, x: [175], y: [2], surface: surface([175, 200, 225], [1.5, 2, 2.5], 63) },
      { round: 3, x: [225, 250, 250], y: [2, 1, 3], surface: null }, // its results are not all in: runs, and no model yet
      { round: 4, x: [240], y: [2], surface: surface([230, 250, 270], [1, 2, 3], 66) },
    ].slice(0, count);

  for (const count of [1, 2, 4]) {
    test(`the map of ${count} round${count === 1 ? "" : "s"}: each model inside its own ranges, and every run`, () => {
      const rounds = drawn(count);
      const { data, layout } = campaignMapFigure(rounds, { label: "Yield", units: "%", axes }, colours);
      const surfaces = data.filter((trace) => trace.type === "contour");
      const modelled = rounds.filter((one) => one.surface);
      assert.equal(surfaces.length, modelled.length, "a model for each round that has one");
      for (const [i, one] of modelled.entries()) {
        // A round's model is drawn over that round's own ranges and nowhere else: the trace holds no other point.
        assert.deepEqual([surfaces[i].x, surfaces[i].y, surfaces[i].z], [one.surface.x, one.surface.y, one.surface.z]);
        assert.equal(surfaces[i].meta.round, one.round);
        const box = layout.shapes[i];
        assert.deepEqual([box.x0, box.x1, box.y0, box.y1], [one.surface.x[0], one.surface.x.at(-1), one.surface.y[0], one.surface.y.at(-1)]);
      }
      assert.equal(new Set(surfaces.map((trace) => `${trace.zmin}:${trace.zmax}`)).size, 1, "one scale of color for every round");
      assert.equal(surfaces.filter((trace) => trace.showscale).length, 1, "and one key to it");
      const marks = data.filter((trace) => trace.type === "scatter");
      assert.deepEqual(marks.map((trace) => trace.name), rounds.map((one) => `Round ${one.round}`)); // prettier-ignore
      assert.deepEqual(marks.map((trace) => [trace.x, trace.y]), rounds.map((one) => [one.x, one.y])); // prettier-ignore
      assert.deepEqual([layout.xaxis.title.text, layout.yaxis.title.text], ["T [degC]", "P [bar]"]);
      assert.equal(layout.xaxis.range, undefined, "the axes reach as far as the rounds do");
    });
  }
});

describe("the what-if map: a response over two factors, where the dials are", () => {
  const surface = { x: [150, 175, 200], y: [1, 2, 3], z: [[60, 62, 64], [61, 63, 65], [59, 60, 61]], beyond: [[1, 0, 0], [0, 0, 0], [0, 0, 1]] }; // prettier-ignore
  const axes = [{ name: "T", units: "degC" }, { name: "P", units: "bar" }]; // prettier-ignore
  const colours = { ...COLOURS, panel: "#fff" };
  const words = { label: "Yield", units: "%", axes, at: [180, 1.5], best: [200, 1] };

  test("the surface with its lines labeled, over the two factors' ranges, and no drag of Plotly's own", () => {
    const { data, layout } = mapFigure(surface, words, colours);
    const [contour] = data;
    assert.deepEqual([contour.type, contour.x, contour.y, contour.z], ["contour", surface.x, surface.y, surface.z]);
    assert.equal(contour.contours.showlabels, true);
    assert.equal(contour.hovertemplate, "Yield: %{z:.4g} %<extra></extra>");
    assert.deepEqual([layout.xaxis.title.text, layout.xaxis.range, layout.xaxis.fixedrange], ["T [degC]", [150, 200], true]);
    assert.deepEqual([layout.yaxis.title.text, layout.yaxis.range, layout.yaxis.fixedrange], ["P [bar]", [1, 3], true]);
    assert.equal(layout.dragmode, false, "the page takes the drag");
  });

  test("it fades where the settings lie beyond the runs, and says so in its legend", () => {
    const { data } = mapFigure(surface, words, colours);
    const veil = data.find((trace) => trace.meta === "beyond");
    assert.deepEqual([veil.type, veil.z, veil.hoverinfo], ["heatmap", surface.beyond, "skip"]);
    assert.equal(veil.colorscale[0][1], "rgba(0,0,0,0)", "clear within the runs");
    assert.ok(data.some((trace) => trace.name === MAP_MARKS.beyond));
    const within = mapFigure({ ...surface, beyond: surface.beyond.map((row) => row.map(() => 0)) }, words, colours).data;
    assert.ok(!within.some((trace) => trace.meta === "beyond" || trace.name === MAP_MARKS.beyond), "nothing to fade, and no key for it");
  });

  test("a mark where the dials are, drawn last, and a star at the best settings when they are known", () => {
    const { data } = mapFigure(surface, words, colours);
    const set = data.at(-1);
    assert.deepEqual([set.name, set.x, set.y], [MAP_MARKS.set, [180], [1.5]]);
    const best = data.find((trace) => trace.name === MAP_MARKS.best);
    assert.deepEqual([best.x, best.y, best.marker.symbol], [[200], [1], "star"]);
    assert.ok(!mapFigure(surface, { ...words, best: null }, colours).data.some((trace) => trace.name === MAP_MARKS.best));
  });

  test("a pointer on the chart is read in the chart's own numbers, held to the axes", () => {
    const drawnAt = (left, top) => ({
      getBoundingClientRect: () => ({ left, top }),
      _fullLayout: { xaxis: { range: [150, 200], _offset: 50, _length: 200 }, yaxis: { range: [1, 3], _offset: 10, _length: 100 } },
    });
    assert.deepEqual(plotPoint(drawnAt(0, 0), 150, 60), [175, 2], "the middle of each axis");
    assert.deepEqual(plotPoint(drawnAt(20, 30), 70, 40), [150, 3], "the top left corner: the low end of x, the high end of y");
    assert.deepEqual(plotPoint(drawnAt(0, 0), 900, 900), [200, 1], "past the plot, held at the ends");
    assert.equal(plotPoint({ getBoundingClientRect: () => ({ left: 0, top: 0 }) }, 10, 10), null, "a chart not drawn yet");
  });
});

describe("the curve predicted at the what-if settings", () => {
  const predicted = { curve: [0, 1, 1.4], pointwise: [[0, 0.9, 1.2], [0, 1.1, 1.6]], simultaneous: [[0, 0.8, 1.1], [0, 1.2, 1.7]] };
  const words = { label: "Colour", units: "AU", along: "Time", alongUnits: "min" };

  test("shades the band at each point, dashes the band over the whole curve, and names its axes with their units", () => {
    const { data, layout } = curveFigure([0, 5, 10], predicted, words, null, COLOURS);
    assert.deepEqual(data.map((trace) => trace.name), [
      CURVE_LINES.pointwise,
      CURVE_LINES.pointwise,
      CURVE_LINES.simultaneous,
      CURVE_LINES.simultaneous,
      CURVE_LINES.curve,
    ]);
    assert.equal(data[1].fill, "tonexty", "the band fills down to its lower edge");
    assert.deepEqual([data[2].line.dash, data[3].line.dash], ["dash", "dash"]);
    assert.deepEqual(data[4].y, predicted.curve);
    assert.equal(data.filter((trace) => trace.showlegend !== false).length, 3, "one legend entry a line");
    assert.equal(layout.xaxis.title.text, "Time [min]");
    assert.equal(layout.yaxis.title.text, "Colour [AU]");
  });

  test("dots a target the reader gave, at its own points, with a gap where it has no value", () => {
    const target = { points: [0, 5, 10], values: [0, null, 1.5] };
    const { data } = curveFigure([0, 5, 10], predicted, {}, target, COLOURS);
    const dotted = data.at(-1);
    assert.equal(dotted.name, CURVE_LINES.target);
    assert.deepEqual(dotted.y, target.values);
    assert.equal(dotted.connectgaps, false);
  });
});

describe("the chart of what one response costs another", async () => {
  const { TRADE_MARKS, tradeOffFigure } = await import("../../../web/charts.js");
  const PAGE = { fg: "#1d1d1f", muted: "#5f6368", line: "#dcd8ce", accent: "#2c5f7c", warn: "#a35f00", ok: "#1e7b3a", error: "#b3261e" };
  const purity = { name: "Purity", label: "Purity", units: "%", goal: "target", target: 63 };
  const cost = { name: "Cost", label: "Cost", units: "$/kg", goal: "minimize" };
  const tried = [61, 65, 63, 62, 64].map((across, at) => ({ at, across, up: 20 + at, far: 0, words: `setting ${at}` }));

  test("the line of the best trade-off is joined from left to right, whatever order its settings are best in", () => {
    // Nearest the target first, as the best settings are found: 63, then 62 and 64 on either side, then 61 and 65.
    const view = { across: purity, up: cost, tried, front: [2, 3, 4, 0, 1], balanced: { across: 63, up: 22 } };
    const line = tradeOffFigure(view, PAGE).data.find((trace) => trace.name === TRADE_MARKS.front);
    assert.deepEqual(line.x, [61, 62, 63, 64, 65]);
    assert.deepEqual(line.y, [20, 23, 22, 24, 21], "each point with its own value of the other response");
  });
});
