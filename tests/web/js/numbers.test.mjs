// The decimal mark the page writes its numbers with and the study's significance level (web/numbers.js), and what
// follows them across the page's modules.
import assert from "node:assert/strict";
import { afterEach, describe, test } from "node:test";

import { blendOverlayCaption, blendUnclearSaid, num, numPlain, unclearSaid, windowCaption, withUnit } from "../../../web/best.js";
import { CURVE_LINES, levelAverage } from "../../../web/charts.js";
import { CHARTS, fmt, heldWords, levelValue, pval, severalSentence } from "../../../web/logic.js";
import {
  DECIMAL_MARKS,
  DEFAULT_SIGNIFICANCE,
  SIGNIFICANCE_LEVELS,
  confidencePercent,
  decimalMark,
  marked,
  markedEquation,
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

  test("its caption names the components held and their shares, short and in the reader's mark", () => {
    assert.equal(heldWords({ Wax: 0.25 }), "Wax held at 0.25");
    assert.equal(heldWords({ Wax: 0.2, Salt: 0.0333333 }), "Wax at 0.2 and Salt at 0.0333 held");
    assert.equal(heldWords({ A: 0.1, B: 0.2, C: 0.3 }), "A at 0.1, B at 0.2 and C at 0.3 held");
    setDecimalMark("comma");
    assert.match(CHARTS.ternary.caption(null, { blendHeld: { Wax: 0.25 } }), /with Wax held at 0,25; the other three share the rest/);
    assert.match(CHARTS.ternary.caption(null, {}), /the white dots are the runs\.$/, "of three components, as before");
    // Of a mixture with process variables: the runs are those made at the settings chosen under the triangle.
    const process = CHARTS.ternary.caption(null, { process: true, starred: true });
    assert.match(process, /the white dots are the runs made at the process settings below, and the star the best blend\. The colors keep their meaning when you change a setting\.$/);
    assert.match(CHARTS.cox.caption(null, { process: true }), /the lines cross at the reference blend\. The process is as set below\.$/);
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
