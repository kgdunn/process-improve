// The decimal mark the page writes its numbers with and the study's significance level (web/numbers.js), and what
// follows them across the page's modules.
import assert from "node:assert/strict";
import { afterEach, describe, test } from "node:test";

import { blendOverlayCaption, blendUnclearSaid, dWords, fractionWords, num, numPlain, targetFraction, unclearSaid, windowCaption, withUnit } from "../../../web/best.js";
import { CURVE_LINES, levelAverage } from "../../../web/charts.js";
import { holdsWords } from "../../../web/import.js";
import { CHARTS, changeWords, correlationWords, factorWords, findingWords, fmt, heldWords, levelValue, percent, pval, questionSentence, severalSentence } from "../../../web/logic.js";
import { briefHtml, resultWords, runSheetHtml } from "../../../web/report.js";
import { leverageWords, runLossLine } from "../../../web/catalog-logic.js";
import { percent as matching } from "../../../web/reproduced-logic.js";
import {
  DECIMAL_MARKS,
  DEFAULT_SIGNIFICANCE,
  SIGNIFICANCE_LEVELS,
  confidencePercent,
  decimalMark,
  hundredths,
  marked,
  markedEquation,
  percentWords,
  pointed,
  setDecimalMark,
  setSignificance,
  significance,
} from "../../../web/numbers.js";

describe("the decimal mark", () => {
  afterEach(() => setDecimalMark("period"));

  test("is a period until a comma is chosen, and a period again for any other name", () => {
    assert.deepEqual(Object.keys(DECIMAL_MARKS), ["period", "comma"], "the period first: it is the default");
    assert.equal(decimalMark(), "period");
    assert.equal(marked("18.04"), "18.04");
    setDecimalMark("comma");
    assert.equal(decimalMark(), "comma");
    assert.equal(marked("18.04"), "18,04");
    assert.equal(marked("200"), "200", "a whole number has no mark");
    assert.equal(marked("< 0.0001"), "< 0,0001");
    for (const other of ["period", undefined, null, "dot", ","]) {
      setDecimalMark(other);
      assert.equal(decimalMark(), "period", String(other));
    }
  });

  test("is in every number the page writes, and never in a number a box of type number takes", () => {
    setDecimalMark("comma");
    assert.equal(fmt(1.5), "1,500");
    assert.equal(pval(0.01234), "0,0123");
    assert.equal(pval(0.00001), "< 0,0001");
    assert.equal(num(18.04), "18,04");
    assert.equal(withUnit(68.25, "%"), "68,25%");
    assert.equal(withUnit(18.04, "L/min"), "18,04 L/min");
    assert.equal(numPlain(18.04), "18.04");
  });

  test("is in every number of a text, and in no point that is not a decimal point", () => {
    const texts = {
      "61.2 to 68.4%": "61,2 to 68,4%",
      "-0.5, +1.25 and ×2.5": "-0,5, +1,25 and ×2,5",
      "(0.031)": "(0,031)",
      "1.235e-7": "1,235e-7",
      "0.5 mm.": "0,5 mm.",
      "x1.x2": "x1.x2",
      "Yield_v1.2": "Yield_v1.2",
      "Python 3.13.0": "Python 3.13.0",
      "e.g. 3 runs. 5 more": "e.g. 3 runs. 5 more",
      "T.1 and .5": "T.1 and .5",
    };
    for (const text of Object.keys(texts)) assert.equal(marked(text), text);
    setDecimalMark("comma");
    for (const [text, shown] of Object.entries(texts)) assert.equal(marked(text), shown);
    assert.equal(markedEquation("y = 1.5 + 2.25·v1.2 - 0.5·x1.x2"), "y = 1,5 + 2,25·v1.2 - 0,5·x1.x2", "a factor's name is the reader's");
  });

  test("is in the ranges, targets and results of the brief, the import and the report", () => {
    const factor = { name: "P", low: 0.5, high: 1.5, units: "bar" };
    const spec = { factors: [factor], response: "y", response_info: { label: "Yield", goal: "target", target: 62.5 } };
    const design = { columns: ["P", "y"], rows: [[0.5, null]] };
    const written = () =>
      [
        factorWords(factor),
        questionSentence([{ label: "Yield", goal: "target", target: 62.5 }], [factor]),
        changeWords({ noise: 0.5, smallest_change: 1.5 }),
        correlationWords({ pairs: [], n_pairs: 0, listed_from: 0.3 }).join(" "),
        ...findingWords([{ kind: "imprecise", precision: 3.27 }], { label: "Yield" }),
        holdsWords({ kind: "number", low: 0.5, high: 1.5, settings: 2 }),
        briefHtml(spec),
        runSheetHtml(design, { y: [61.2] }, { y: ["entered"] }),
        resultWords({ y: [61.2] }, { y: ["simulated"] }, { label: "a process", sigma: 0.8, seed: 7 }, 1),
      ].join("\n");
    const points = written();
    assert.equal(points.match(/\d\.\d/g).length, 14, points);
    setDecimalMark("comma");
    assert.equal(written(), points.replace(/(\d)\.(\d)/g, "$1,$2"));
  });

  test("is read in a number that is typed, while a label with a comma stays a label", () => {
    assert.equal(levelValue("1.5"), 1.5);
    assert.equal(levelValue("1,5"), "1,5", "with the period, 1,5 is a label, as it always was");
    setDecimalMark("comma");
    assert.equal(levelValue("1,5"), 1.5);
    assert.equal(levelValue(" -0,25 "), -0.25);
    assert.equal(levelValue("1.5"), 1.5, "a period is still read");
    assert.equal(levelValue("A,B"), "A,B");
    assert.equal(pointed("1,5"), "1.5");
    assert.equal(pointed("1,5,6"), "1,5,6", "not one number");
    assert.equal(pointed("old"), "old");
  });

  test("is in each number of an equation Python wrote, and not in the response's own name", () => {
    const equation = "Yield v1.2 = 61.95 + 3.95·Temperature - 0.005·Flow²";
    assert.equal(markedEquation(equation), equation);
    setDecimalMark("comma");
    assert.equal(markedEquation(equation), "Yield v1.2 = 61,95 + 3,95·Temperature - 0,005·Flow²");
    assert.equal(markedEquation("no equation"), "no equation");
  });
});

describe("a number that is not 0 or 1, all or none, is never written as if it were", () => {
  afterEach(() => (setDecimalMark("period"), setSignificance(DEFAULT_SIGNIFICANCE)));

  /** The numbers a text holds, read back from it. */
  const read = (text) => (text.match(/\d+(\.\d+)?/g) ?? []).map(Number);
  /** Fractions close to none, to all and between, down to a millionth of either end. */
  const near = [1e-6, 1e-4, 0.0004, 0.0049, 0.004999, 0.005, 0.03, 0.0995];
  const fractions = [...near, 0.5, 0.96, ...near.map((x) => 1 - x)];

  test("a fraction as a percentage, wherever the page writes one", () => {
    const wholly = { survives_run_loss: true };
    const writers = [percentWords, percent, fractionWords, (x) => matching(x * 1e6, 1e6)];
    for (const x of fractions) {
      for (const write of writers) {
        const text = write(x);
        const [value] = read(text);
        assert.ok(value > 0 && value < 100, `${x} is written "${text}"`);
        // The number is within half a unit of the last figure written, or the bound holds.
        if (text.startsWith("less than")) assert.ok(100 * x < value, text);
        else if (text.startsWith("more than")) assert.ok(100 * x > value, text);
        else assert.ok(Math.abs(100 * x - value) <= (text.includes(".") ? 0.05 : 0.5) + 1e-9, text);
      }
      assert.doesNotMatch(runLossLine({ ...wholly, worst_d_ratio: x }, "main_effects"), / (0|100)% /);
    }
    for (const write of writers) assert.deepEqual([0, 1].map(write), ["0%", "100%"], "none and all are said as they are");
    assert.equal(percent(null), "", "a power there is none of");
    const found = { reached: true, tried: 20000, near: 0.02, responses: [{}] };
    assert.match(targetFraction({ ...found, fraction: 0.997 }), /^More than 99% of the 20,000/);
    assert.match(targetFraction({ ...found, fraction: 1 }), /^About 100% of/);
  });

  test("a desirability, a leverage or a correlation, to two decimals", () => {
    assert.deepEqual([0, 0.004, 0.0049, 0.005, 0.6, 0.994, 0.996, 0.99996, 1].map(dWords),
      ["0.00", "0.004", "0.005", "0.01", "0.60", "0.99", "0.996", "more than 0.9999", "1.00"]);
    for (const x of fractions) {
      const [value] = read(hundredths(x));
      assert.ok(value > 0 && value < 1, `${x} is written "${hundredths(x)}"`);
    }
    assert.deepEqual([1 - 1e-12, 1e-12].map(hundredths), ["1.00", "0.00"], "round-off is no difference");
    // A run of leverage 1 cannot be lost; one of 0.997 can.
    assert.match(leverageWords([0.997, 0.2]).text, /with leverage 0\.997; the least is 0\.20\.$/);
  });

  test("a p-value is never written as the level it is judged against", () => {
    for (const level of SIGNIFICANCE_LEVELS) {
      setSignificance(level);
      for (const apart of [1e-3, 4e-5, 4e-6, 1e-7, 2e-9]) {
        for (const p of [level - apart, level + apart]) {
          const [value] = read(pval(p));
          assert.equal(value < level, p < level, `${p} is written ${pval(p)} at ${level}`);
          assert.notEqual(value, level);
          assert.ok(Math.abs(value - p) <= 5e-5 + 1e-12);
        }
      }
    }
    setSignificance(0.05);
    assert.deepEqual([0.04996, 0.05004, 0.05, 0.0499].map(pval), ["0.04996", "0.05004", "0.0500", "0.0499"]);
    assert.equal(pval(0.01004), "0.0100", "another level is no line here");
    assert.deepEqual([0.99997, 1].map(pval), ["0.99997", "1.0000"]);
    setDecimalMark("comma");
    assert.deepEqual([pval(0.04996), dWords(0.004)], ["0,04996", "0,004"]);
  });
});

describe("the significance level", () => {
  afterEach(() => setSignificance(DEFAULT_SIGNIFICANCE));

  test("is 0.05 until the study sets one of the three the page offers, and 0.05 again for any other", () => {
    assert.deepEqual(SIGNIFICANCE_LEVELS, [0.01, 0.05, 0.1]);
    assert.equal(significance(), 0.05);
    for (const level of SIGNIFICANCE_LEVELS) {
      setSignificance(level);
      assert.equal(significance(), level);
    }
    for (const other of [0.02, "0.01", undefined, null, true]) {
      setSignificance(other);
      assert.equal(significance(), DEFAULT_SIGNIFICANCE);
    }
  });

  test("names the confidence of every interval: one minus the level, as a whole percent", () => {
    const named = SIGNIFICANCE_LEVELS.map((level) => (setSignificance(level), confidencePercent()));
    assert.deepEqual(named, ["99%", "95%", "90%"]);
  });

  test("a p-value between two levels is a finding at the one and not at the other", () => {
    const comparison = { levels: [1, 2, 3], several: { test: { p_value: 0.03 } } };
    assert.match(severalSentence(comparison, { response: "Yield" }), /differ by more than the noise/);
    setSignificance(0.01);
    assert.match(severalSentence(comparison, { response: "Yield" }), /do not show/);
  });

  test("the page's words name the interval at the study's level, and the caution its level", () => {
    setSignificance(0.01);
    assert.equal(levelAverage(), "Average, with its 99% interval");
    assert.equal(CURVE_LINES.pointwise, "99% band at each point");
    assert.equal(CURVE_LINES.simultaneous, "99% band over the whole curve");
    assert.match(CHARTS.levels.caption, /average with its 99% interval/);
    assert.match(unclearSaid(), /every p-value is 0\.01 or above/);
    assert.match(blendUnclearSaid(), /every p-value is 0\.01 or above/);
    setDecimalMark("comma");
    assert.match(unclearSaid(), /every p-value is 0,01 or above/);
    setDecimalMark("period");
  });
});

describe("the triangle of three of four components or more", () => {
  afterEach(() => setDecimalMark("period"));

  test("its caption names the components held and their fractions, short and in the reader's mark", () => {
    assert.equal(heldWords({ Wax: 0.25 }), "Wax held at 0.25");
    assert.equal(heldWords({ Wax: 0.2, Salt: 0.0333333 }), "Wax at 0.2 and Salt at 0.0333 held");
    assert.equal(heldWords({ A: 0.1, B: 0.2, C: 0.3 }), "A at 0.1, B at 0.2 and C at 0.3 held");
    setDecimalMark("comma");
    assert.match(CHARTS.ternary.caption(null, { blendHeld: { Wax: 0.25 } }), /with Wax held at 0,25; the other three share the rest/);
    assert.match(CHARTS.ternary.caption(null, {}), /the white dots are the runs\.$/, "of three components, as before");
    // Of a mixture with process variables: the runs are those made at the settings chosen under the triangle.
    const process = CHARTS.ternary.caption(null, { process: true, starred: true });
    assert.match(process, /the white dots are the runs made at the process settings it names, and the star the best blend\. The colors keep their meaning when you change a setting\.$/);
  });

  test("the overlays over such a triangle name what is held, and draw no runs", () => {
    const overlay = { kind: "ternary", components: ["A", "B", "C"], held: { D: 0.3 }, at: [0.2, 0.3, 0.2], runs: [], chances: [], responses: [] };
    assert.match(blendOverlayCaption(overlay), /^Each point is a blend with D held at 0\.3; the other three share the rest/);
    const said = windowCaption(overlay);
    assert.match(said, /^Each point is a blend with D held at 0\.3;/);
    assert.match(said, /surest to meet them\.$/, "no dots on it");
    const three = { kind: "ternary", components: ["A", "B", "C"], at: null, runs: [[0.2, 0.3, 0.5]], chances: [], responses: [] };
    assert.match(windowCaption(three), /^Each corner is a pure component.* The dots are your runs\.$/, "of three, as before");
  });
});
