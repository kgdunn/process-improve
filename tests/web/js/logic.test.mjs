// web/logic.js: what the page counts, decides, formats and sorts, apart from the page.
// The rules it shares with web/bootstrap.py are held to Python by tests/web/page/test_parity.py.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  AXIAL_DISTANCE,
  boxWithin,
  keptBox,
  TRANSFORM_WORDS,
  boxCoxSentence,
  bySignificance,
  categoricalFactor,
  correlationWords,
  isSeveral,
  levelsOf,
  alsoRuledOut,
  cornersWords,
  cutWords,
  filterCorners,
  settingLabel,
  insertAt,
  levelLimit,
  limitEffect,
  limitsSummary,
  positional,
  renameLimit,
  fractionText,
  withBounds,
  CAPTIONS,
  chartTitle,
  orderUnknown,
  MORE_CHARTS,
  chartHeight,
  simplerWords,
  termsKey,
  PICKED_WORDS,
  findingWords,
  findingNumbers,
  alsoWords,
  csvOf,
  runSheetCsv,
  asideOf,
  asideWords,
  fittedResults,
  toggleAside,
  TITLES,
  CATEGORICAL,
  MODES,
  NUMERIC,
  axialDistance,
  candidateTerms,
  mainEffectsBrought,
  broughtWords,
  combinations,
  compareCells,
  comparedRow,
  rowDecimals,
  defaultResolution,
  escape,
  factorType,
  failedLimitWords,
  inBlocks,
  oneSuggestedWords,
  ranksSentence,
  testedWays,
  ownRunWords,
  repeatedWords,
  fitStatistics,
  fittedFormula,
  fmt,
  GOALS,
  OPTIMAL_MODEL,
  SCREEN_FROM,
  SPACE_FILLING_RUNS,
  defaultBudget,
  aimTerms,
  analysisModel,
  candidateRows,
  comparisonOrder,
  changeWords,
  defaultAim,
  describeResponse,
  trialsProblem,
  holds,
  nameProblem,
  planVerdict,
  percent,
  percentCell,
  pickCandidate,
  pickSentence,
  pastedCells,
  pastedCurves,
  curvesSaid,
  curveSaid,
  pastedTarget,
  pastedNumber,
  placePasted,
  readResult,
  resultUnits,
  shownResult,
  leftOutSentences,
  standouts,
  responseProblems,
  chancesWords,
  runBadge,
  isBlank,
  isCategorical,
  isLabel,
  levelKind,
  levelProblem,
  levelValue,
  listNames,
  nCoefficients,
  nTerms,
  namedModelTerms,
  needsCentre,
  nextMode,
  numberOrNull,
  powerScale,
  pval,
  renameTerms,
  renaming,
  responseName,
  responseTitle,
  factorWords,
  ladderStepOf,
  ladderSteps,
  offPlanWords,
  questionLine,
  questionSentence,
  shownTheme,
  showsVif,
  sortNumber,
  termLabel,
  VIF_HIGH,
  withUnits,
  FULL,
  RESOLUTIONS,
  TRADE_OFF,
  TRADE_OFF_FACTORS,
  TRADE_OFF_RUNS,
  cellBand,
  cellDesign,
  cellResolution,
  cellText,
  fractionRuns,
  tradeOffCell,
  MAX_RESPONSES,
  anyResult,
  completeRuns,
  joinResults,
  partialRuns,
  partialSentence,
  responseColumns,
  responseLabelProblems,
  responsesOf,
  responsesTitle,
  splitResults,
  storedResponses,
  withResponses,
  MIXTURES,
  boundedComponents,
  BLEND_PROCESS,
  blendProcessTerms,
  componentProblem,
  withProcess,
  isMixture,
  recipeDesign,
  mixtureProblem,
  proportionValue,
  modelKey,
  modelTermsWords,
  printedAgrees,
  printedLike,
  printedValue,
  termPart,
  INTERACTION_MODELS,
  MAX_FACTORS,
  MAX_INTERACTION_FACTORS,
  PROBE_FACTORS,
  cornersBeyond,
  highestResolution,
  interactionOf,
  screeningSentence,
  screensOnly,
  stageParts,
  FACTS,
  FACT_CHARS,
  FACT_WORDS,
  factFor,
  tradeOffBeyond,
  MAX_OPTIMAL_TERMS,
  SLOW_SEARCH,
  paceAfter,
  searchSeconds,
  waitWords,
  REPOSITORY,
  dayWords,
  momentWords,
  shortCommit,
  versionText,
  codedLevel,
  spacePoints,
  TOUR,
  WHY,
  SEVERAL_LEVEL_DESIGNS,
} from "../../../web/logic.js";
import { num, withUnit } from "../../../web/best.js";
import { GLOSSARY } from "../../../web/glossary.js";
import { DEFAULT_SIGNIFICANCE, percentWords, setDecimalMark, setSignificance } from "../../../web/numbers.js";

describe("the version of the app", () => {
  const commit = "88ccccbbe212e09c53d9f69b3ee7193262cc165a";

  test("is dated in words", () => {
    assert.equal(dayWords("2026-11-13"), "13 November 2026");
    assert.equal(dayWords("2026-01-05"), "5 January 2026");
    for (const not of [null, undefined, "", "2026-13-01", "2026-11-00", "13 November 2026", "2026-11-13T10:00:00Z"]) {
      assert.equal(dayWords(not), null, String(not));
    }
  });

  test("is dated to the minute in the reader's own time zone, on a 24-hour clock", () => {
    // Moments written from this machine's own clock, so the test holds in any time zone.
    assert.equal(momentWords(new Date(2026, 10, 18, 7, 5, 59).toISOString()), "18 November 2026, 07:05");
    assert.equal(momentWords(new Date(2026, 0, 5, 23, 40).toISOString()), "5 January 2026, 23:40");
    // Every month, day first in any browser's language: the date is the one written by hand from its parts.
    const months = "January February March April May June July August September October November December".split(" ");
    const own = Date.prototype.toLocaleDateString;
    for (const locale of ["en-US", "de-DE", "en-GB"]) {
      Date.prototype.toLocaleDateString = function (asked, options) {
        return own.call(this, asked ?? locale, options);
      };
      try {
        for (const [month, name] of months.entries()) {
          assert.equal(momentWords(new Date(2026, month, 9, 19, 5).toISOString()), `9 ${name} 2026, 19:05`, locale);
        }
      } finally {
        Date.prototype.toLocaleDateString = own;
      }
    }
    for (const not of [null, undefined, "", "soon", 1763000000000]) assert.equal(momentWords(not), null, String(not));
  });

  test("goes with a report as the whole commit and its day, within the 64 characters the relay takes", () => {
    assert.equal(versionText(commit, "2026-11-13"), `${commit}, 13 November 2026`);
    assert.equal(versionText(commit, null), commit, "a build that could not tell the day names the commit alone");
    assert.equal(versionText(null, "2026-11-13"), null, "and a preview that was not built names nothing");
    assert.ok(versionText(commit, "2026-09-30").length <= 64, "the longest month");
  });

  test("is shown by the commit's first seven characters, which lead to it on GitHub", () => {
    assert.equal(shortCommit(commit), "88ccccb");
    assert.equal(REPOSITORY, "https://github.com/kgdunn/process-improve");
  });
});

describe("the design's settings", () => {
  test("a model's coefficients, intercept included", () => {
    assert.equal(nTerms(3, "main_effects"), 4);
    assert.equal(nTerms(3, "interactions"), 7);
    assert.equal(nTerms(3, "quadratic"), 10);
  });

  test("a categorical factor has no square, and one of several levels is a column per level but one", () => {
    const numeric = (name) => ({ name, low: 0, high: 1, units: "" });
    const material = [categoricalFactor("RM", ["A", "B"]), numeric("conc"), numeric("temp")];
    assert.equal(nCoefficients(material, "quadratic"), 9, "no square of RM");
    assert.equal(nCoefficients(material, "interactions"), 7);
    const catalyst = [categoricalFactor("Catalyst", ["A", "B", "C"]), numeric("T"), numeric("P")];
    assert.equal(nCoefficients(catalyst, "main_effects"), 5, "two columns for Catalyst");
    assert.equal(nCoefficients(catalyst, "interactions"), 10, "and two in each of its interactions");
    assert.equal(nCoefficients(catalyst, "quadratic"), 12);
    assert.equal(nCoefficients([numeric("A"), numeric("B"), numeric("C")], "quadratic"), nTerms(3, "quadratic"));
  });

  test("an optimal design's model is as large as the largest the page fits: the quadratic in 12 factors", () => {
    assert.equal(MAX_OPTIMAL_TERMS, nTerms(MAX_INTERACTION_FACTORS, "quadratic"));
    assert.ok(nTerms(40, "main_effects") <= MAX_OPTIMAL_TERMS, "the main effects of the most factors a study has");
    assert.ok(nTerms(13, "interactions") > MAX_OPTIMAL_TERMS, "and no model with every interaction past 12 factors");
  });

  test("a search takes as long as its model's coefficients times its factors, and a design not searched for no time", () => {
    assert.equal(searchSeconds("box_behnken", 6, "quadratic"), 0);
    assert.equal(searchSeconds("i_optimal", 6, "quadratic"), 0.07 * 28 * 6);
    assert.ok(searchSeconds("d_optimal", 6, "quadratic") < SLOW_SEARCH, "a D-optimal design of six factors is made at once");
    assert.ok(searchSeconds("i_optimal", 6, "quadratic") >= SLOW_SEARCH, "and an I-optimal one is the reader's to start");
    assert.equal(searchSeconds("d_optimal", 6, "quadratic", 3), 3 * searchSeconds("d_optimal", 6, "quadratic"));
    assert.ok(searchSeconds("i_optimal", 5, "main_effects") < SLOW_SEARCH);
  });

  test("learns the device's pace from a comparison, at least 1 and at most MAX_PACE (#1298)", () => {
    assert.equal(paceAfter(1, null), 1, "a comparison that timed no search leaves it");
    assert.equal(paceAfter(2.5, null), 2.5);
    assert.equal(paceAfter(1, 3.2), 3.2, "a slower device scales the waits up");
    assert.equal(paceAfter(3.2, 0.4), 1, "a faster one keeps the rates, the most a search took");
    assert.equal(paceAfter(1, 1e6), 100);
  });

  test("a wait is said as roughly as it is known", () => {
    const said = [5, 14, 15, 44, 45, 74, 75, 105].map(waitWords);
    assert.deepEqual(said, [
      "about 10 seconds",
      "about 10 seconds",
      "about 20 seconds",
      "about 40 seconds",
      "about a minute",
      "about a minute",
      "about 1.5 minutes",
      "about 2 minutes",
    ]);
  });

  test("a fraction opens at resolution IV, or III when three factors allow no more", () => {
    assert.deepEqual([3, 4, 5, 11].map(defaultResolution), [3, 4, 4, 4]);
  });

  test("the designs that keep a center run", () => {
    assert.ok(needsCentre("box_behnken", "face_centered", 3));
    assert.ok(needsCentre("dsd", "face_centered", 3));
    assert.ok(needsCentre("ccd", "rotatable", 3));
    assert.ok(!needsCentre("ccd", "face_centered", 3));
    assert.ok(!needsCentre("full_factorial", "rotatable", 3));
  });

  test("a CCD whose typed axial distance is the corners' own keeps a center run", () => {
    assert.ok(needsCentre("ccd", Math.SQRT2, 2));
    assert.ok(needsCentre("ccd", 2, 4));
    assert.ok(!needsCentre("ccd", 1.4, 2), "near the corners' distance is not on their sphere");
    assert.ok(!needsCentre("ccd", 2, 3));
  });

  test("the axial distance the form sends", () => {
    assert.equal(axialDistance("rotatable", "1.4"), "rotatable", "a named choice ignores the box");
    assert.equal(axialDistance(AXIAL_DISTANCE, " 1.4 "), 1.4);
    assert.equal(axialDistance(AXIAL_DISTANCE, ""), null, "a blank box is null, which Python refuses in words");
  });
});

describe("the trade-off grid of a fraction", () => {
  const fraction = (resolution) => ({ design_type: "fractional_factorial", resolution });
  const full = { design_type: "full_factorial" };

  test("holds a cell for every run count and number of factors", () => {
    assert.equal(TRADE_OFF.length, TRADE_OFF_RUNS.length);
    for (const row of TRADE_OFF) assert.equal(row.length, TRADE_OFF_FACTORS.length);
    assert.equal(tradeOffCell(8, 5), 3);
    assert.equal(tradeOffCell(32, 5), FULL);
    assert.equal(tradeOffCell(4, 4), null, "four factors do not fit in four runs");
    assert.equal(tradeOffCell(16, 3), null, "below the full factorial the runs only repeat it");
    assert.equal(tradeOffCell(16, 12), null, "no column past the page's eleven factors");
    assert.equal(tradeOffCell(12, 5), null, "no row for a run count that is not a power of two");
  });

  test("a cell shows Full or its resolution in roman numerals, colored in three bands", () => {
    assert.deepEqual([FULL, 8, 5, 4, 3, null].map(cellText), ["Full", "VIII", "V", "IV", "III", ""]);
    assert.deepEqual([FULL, 8, 5, 4, 3, null].map(cellBand), ["high", "high", "high", "iv", "iii", null]);
  });

  test("the page's fraction at a resolution has the fewest runs that reach it", () => {
    assert.deepEqual([3, 4, 5].map((r) => fractionRuns(5, r)), [8, 16, 16], "IV in five factors is the 16-run V");
    assert.deepEqual([3, 4, 5].map((r) => fractionRuns(7, r)), [8, 16, 64]);
    assert.deepEqual([3, 4].map((r) => fractionRuns(4, r)), [8, 8], "the half fraction, of resolution IV");
    assert.equal(fractionRuns(2, 3), null, "no column for two factors");
  });

  test("a cell of resolution III, IV or V sets that resolution", () => {
    assert.deepEqual(cellDesign(4, 3), fraction(3));
    assert.deepEqual(cellDesign(8, 5), fraction(3));
    assert.deepEqual(cellDesign(16, 5), fraction(5));
    assert.deepEqual(cellDesign(16, 6), fraction(4));
    assert.deepEqual(cellDesign(128, 10), fraction(5));
  });

  test("a fraction cell asks for its own resolution, or V above it", () => {
    assert.deepEqual([3, 4, 5, 6, 8].map(cellResolution), [3, 4, 5, 5, 5]);
  });

  test("a cell of a higher resolution sets V when V gives exactly its runs", () => {
    assert.deepEqual(cellDesign(32, 6), fraction(5), "the 32-run VI in six factors");
    assert.deepEqual(cellDesign(64, 7), fraction(5), "the 64-run VII in seven factors");
    assert.deepEqual(cellDesign(128, 9), fraction(5), "the 128-run VI in nine factors");
    assert.equal(cellDesign(128, 8), null, "V in eight factors takes 64 runs, so the 128-run VIII is not offered");
  });

  test("a cell whose runs the page makes at a lower run count is not offered", () => {
    assert.equal(cellDesign(32, 7), null, "IV in seven factors takes 16 runs");
    assert.equal(cellDesign(32, 8), null);
    assert.equal(cellDesign(64, 9), null);
  });

  test("a Full cell switches to the full factorial", () => {
    for (const k of [3, 4, 5, 6, 7]) assert.deepEqual(cellDesign(2 ** k, k), full, `${k} factors`);
  });

  test("a blank cell sets nothing", () => {
    assert.equal(cellDesign(4, 5), null);
    assert.equal(cellDesign(64, 3), null);
  });

  test("every resolution the page offers marks a cell a reader can pick", () => {
    for (const k of TRADE_OFF_FACTORS) {
      for (const r of RESOLUTIONS.filter((r) => r <= k)) {
        const runs = fractionRuns(k, r);
        const picked = cellDesign(runs, k);
        assert.equal(picked.design_type, "fractional_factorial", `${k} factors, resolution ${r}`);
        assert.equal(fractionRuns(k, picked.resolution), runs, `${k} factors, resolution ${r}`);
      }
    }
  });
});

describe("a study of more factors than the page models the interactions of", () => {
  const factors = (k) => Array.from({ length: k }, (_, i) => ({ name: `X${i + 1}`, low: 0, high: 1, units: "" }));

  test("past 12 factors, of the 40 a study can have, a study keeps to its main effects", () => {
    assert.equal(MAX_FACTORS, 40);
    assert.equal(MAX_INTERACTION_FACTORS, 12);
    assert.deepEqual([12, 13, 24, 40].map(screensOnly), [false, true, true, true]);
    assert.deepEqual(INTERACTION_MODELS, ["interactions", "quadratic"]);
  });

  test("a fraction stops at resolution IV past 12 factors, and at V before, as it can", () => {
    assert.deepEqual([3, 4, 5, 12, 13, 24, 40].map(highestResolution), [3, 4, 5, 5, 4, 4, 4]);
  });

  test("the brief and Learn each say why, with the interactions the factors have", () => {
    assert.equal(screeningSentence(12, "brief"), "");
    assert.equal(
      screeningSentence(13, "brief"),
      "Past 12 factors, a study finds which factors matter, and a fraction is made at resolution III or IV: 13 factors have 78 two-factor interactions, more than a screening design has runs.",
    );
    assert.equal(
      screeningSentence(40, "learn"),
      "Past 12 factors, [Learn] fits the main effects, or the terms you choose: 40 factors have 780 two-factor interactions, more than a screening design has runs.",
    );
  });

  test("a sentence is cut at the stages it names, and at nothing that only looks like one", () => {
    assert.deepEqual(stageParts("No results yet: enter them in [Run], or practice."), [
      "No results yet: enter them in ",
      { stage: "run", name: "Run" },
      ", or practice.",
    ]);
    const stages = (text) => stageParts(text).flatMap((part) => (typeof part === "string" ? [] : [part.stage]));
    assert.deepEqual(stages("[Design], [Run], [Learn] and [Next]."), ["plan", "run", "learn", "next"]);
    assert.deepEqual(stageParts("[Learn] fits it"), [{ stage: "learn", name: "Learn" }, " fits it"]);
    // A run's number, a column's name, a unit in brackets and a word in another case are no stage.
    for (const plain of ["Run 3 is the best of them so far.", "matched by the Run order column", "Yield [%], [run] and [Runs]"]) {
      assert.deepEqual(stageParts(plain), [plain]);
    }
    for (const nothing of ["", null, undefined]) assert.deepEqual(stageParts(nothing), []);
  });

  for (const k of [13, 24, 40]) {
    test(`the terms to tick in ${k} factors are the main effects, the squares and the interactions named`, () => {
      const named = [["X1"], ["X2", "X5"], ["X3", "X3"], ["X1", "X2", "X4"], ["X1", "Z"]];
      const groups = Object.groupBy(candidateTerms(factors(k), named), (t) => t.group);
      assert.deepEqual(Object.keys(groups), ["Main effects", "Interactions you name", "Squares"]);
      assert.equal(groups["Main effects"].length, k);
      assert.equal(groups.Squares.length, k);
      assert.deepEqual(
        groups["Interactions you name"].map((t) => t.label),
        ["X2·X5", "X1·X2·X4"],
        "a main effect and a square are listed in their own groups, and a factor the design lacks nowhere",
      );
    });
  }

  test("12 factors list every interaction of two and three, as before", () => {
    const groups = Object.groupBy(candidateTerms(factors(12)), (t) => t.group);
    assert.equal(groups["Two-factor interactions"].length, 66);
    assert.equal(groups["Three-factor interactions"].length, 220);
  });

  test("an interaction is named with its factors in the design's order, and not with itself", () => {
    const names = factors(13).map((f) => f.name);
    assert.deepEqual(interactionOf("X9", "X2", names), ["X2", "X9"]);
    assert.equal(interactionOf("X4", "X4", names), null);
  });

  test("the trade-off grid says where its columns stop", () => {
    assert.equal(tradeOffBeyond(11), "");
    assert.equal(tradeOffBeyond(24), "The grid shows fractions in 3 to 11 factors; the page finds the fraction in your 24 when it makes the design.");
  });

  test("the table of corners says where it stops", () => {
    assert.equal(PROBE_FACTORS, 8);
    assert.equal(cornersBeyond(8), "");
    assert.equal(cornersBeyond(9), "The table of corners to mark lists up to 8 numeric factors: your 9 have 512 corners, too many to mark one by one.");
    assert.match(cornersBeyond(40), /your 40 have 1,099,511,627,776 corners/);
  });
});

describe("a blank box", () => {
  test("is sent as null, never as zero", () => {
    assert.equal(numberOrNull(""), null);
    assert.equal(numberOrNull("  "), null);
    assert.equal(numberOrNull("1.5"), 1.5);
    assert.ok(Number.isNaN(numberOrNull("abc")), "Python refuses it, with a message");
  });
});

describe("the response, as the reader names it", () => {
  test("a name in words becomes a column every spreadsheet and Python read alike", () => {
    assert.equal(responseName("Yield"), "Yield");
    assert.equal(responseName("Tensile strength (MPa)"), "Tensile_strength_MPa");
    assert.equal(responseName("  Purity, % "), "Purity");
    assert.equal(responseName("Viscosité"), "Viscosite", "an accent is dropped, the letter kept");
  });

  test("nothing left is y, and a leading digit is prefixed", () => {
    assert.deepEqual(["", "  ", "%", null, undefined].map((label) => responseName(label)), Array(5).fill("y"));
    assert.equal(responseName("2nd pass yield"), "y_2nd_pass_yield");
    assert.equal(responseName("yield"), "yield", "the run sheet's column, never a variable of the code");
  });

  test("a name a factor or the blocks already take is numbered", () => {
    assert.equal(responseName("T", ["T", "P"]), "T_2");
    assert.equal(responseName("T", ["T", "T_2"]), "T_3");
    assert.equal(responseName("Block"), "Block_2");
  });

  test("a long name is cut to forty characters, never ending in _", () => {
    const name = responseName(`${"a".repeat(39)} b`);
    assert.equal(name, "a".repeat(39));
    assert.ok(responseName("x".repeat(80)).length <= 40);
  });

  test("a quantity with its units, or the name alone", () => {
    assert.equal(withUnits("T", "degC"), "T [degC]");
    assert.equal(withUnits("T", ""), "T");
  });

  test("the study's title names the response, its units and its goal", () => {
    assert.equal(responseTitle({ label: "Yield", units: "%", goal: "maximize" }), "Yield [%], maximize");
    assert.equal(responseTitle({ label: "Cost", goal: "minimize" }), "Cost, minimize");
    assert.equal(responseTitle({ label: "Purity", units: "%", goal: "target", target: 99.5 }), "Purity [%], target 99.5");
    assert.equal(responseTitle({ label: "Purity", goal: "target" }), "Purity, on target");
    assert.equal(responseTitle({ label: "Hardness", goal: "learn" }), "Hardness");
    assert.equal(responseTitle(undefined, "Yield_pct"), "Yield_pct", "a design made before the page asked");
    assert.equal(responseTitle({}, ""), "y");
  });

  test("each goal has its words", () => {
    assert.deepEqual(Object.keys(GOALS), ["maximize", "minimize", "target", "learn"]);
  });

  test("power is for the smallest change worth finding: half of it, over the noise", () => {
    assert.deepEqual(powerScale({ noise: 1.5, smallest_change: 6 }), { change: 6, coefficient: 2 });
    assert.equal(powerScale({ noise: 1.5 }), null);
    assert.equal(powerScale({ noise: 0, smallest_change: 2 }), null);
    assert.equal(powerScale(undefined), null);
  });
});

describe("words and numbers", () => {
  test("names are joined as a sentence joins them", () => {
    assert.deepEqual([[], ["A"], ["A", "B"], ["A", "B", "C"]].map(listNames), ["", "A", "A and B", "A, B and C"]);
  });

  test("numbers to four significant figures, and nothing for a value the fit could not give", () => {
    assert.deepEqual([null, undefined, 1.23456, 0, 1234567].map(fmt), ["", "", "1.235", "0.000", "1.235e+6"]);
  });

  test("p-values to four decimals, the smallest as a bound", () => {
    assert.deepEqual([null, 0.00001, 0.5, 0.012345].map(pval), ["", "< 0.0001", "0.5000", "0.0123"]);
  });

  test("the fit's statistics, a line each, and why a predicted R² is missing", () => {
    const all = { r_squared: 0.9, r_squared_adj: 0.85, r_squared_pred: 0.7, df_residual: 5 };
    assert.deepEqual(fitStatistics(all, 15), [
      "15 completed runs",
      "R² = 0.9000",
      "Adjusted R² = 0.8500",
      "Predicted R² = 0.7000",
      "Residual degrees of freedom = 5",
    ]);
    assert.equal(fitStatistics(all, 13, [14, 15])[1], "Still to run: 14, 15");
    assert.deepEqual(fitStatistics(all, 12, [14], [3, 9]).slice(1, 3), ["Still to run: 14", "Failed: 3, 9"]);
    assert.match(fitStatistics({ ...all, r_squared_pred: null }, 15)[3], /^Predicted R² cannot be computed/);
    const alike = fitStatistics({ r_squared: null, r_squared_adj: null, r_squared_pred: null, df_residual: 4 }, 11);
    assert.deepEqual(alike.slice(1), ["R² cannot be computed: the results do not vary", "Residual degrees of freedom = 4"]);
    const saturated = fitStatistics({ r_squared: 1, df_residual: 0 }, 4);
    assert.deepEqual([saturated[1], saturated.at(-1)], ["R² = 1.000", "Residual degrees of freedom = 0"]);
  });

  test("the runs that failed, and the limit they suggest or why there is none", () => {
    const proposed = { runs: [4, 5], expression: "A + B <= 1", removed: 0.125, constraints: [] };
    assert.equal(
      failedLimitWords(proposed),
      "Runs 4 and 5 failed. The limit A + B <= 1 rules out their settings and keeps every run that gave a result. " +
        "It rules out 12% of your ranges.",
    );
    assert.equal(failedLimitWords({ runs: [7], problem: "No straight limit." }), "Run 7 failed. No straight limit.");
  });

  test("why fewer runs are suggested than were asked for, one run or several", () => {
    assert.equal(
      repeatedWords(6, 2),
      "6 runs of the 8 asked for would each be the same as a run above once rounded as a plant sets them, so 2 runs " +
        "are suggested: the model put runs closer together than a plant sets them apart. Make these, then ask again " +
        "with their results.",
    );
    assert.match(repeatedWords(1, 1), /^One run of the 2 asked for would be the same as a run above once rounded as a plant sets it, so 1 run is suggested: /);
  });

  test("text placed in HTML is escaped", () => {
    assert.equal(escape('<b a="1">&</b>'), "&lt;b a=&quot;1&quot;&gt;&amp;&lt;/b&gt;");
    assert.equal(escape(12), "12");
  });

  test("a run set aside from a response's fit has no result for it, and keeps it for the others", () => {
    const results = { y: [1, 2, 3], cost: [4, 5, 6] };
    assert.deepEqual(fittedResults(results, { y: [1] }), { y: [1, null, 3], cost: [4, 5, 6] });
    assert.deepEqual(fittedResults(results), results);
    assert.deepEqual(results.y, [1, 2, 3], "the run sheet keeps its result");
  });

  test("a run is set aside and put back, and one with no result is only still to do", () => {
    let aside = toggleAside({}, "y", 2);
    aside = toggleAside(aside, "y", 0);
    assert.deepEqual(aside, { y: [0, 2] });
    assert.deepEqual(toggleAside(aside, "y", 2), { y: [0] });
    assert.deepEqual(asideOf(aside, { y: [1, 2, null] }, "y"), [0], "run 3 has no result to set aside");
    assert.deepEqual(asideOf(aside, { y: [1, 2, 3] }, "cost"), []);
  });

  test("the runs set aside are said by their run order", () => {
    assert.equal(asideWords([]), "");
    assert.equal(asideWords([5]), "Run 5 is set aside: the model is fitted without it.");
    assert.ok(asideWords([3, 5]).startsWith("Runs 3 and 5 are set aside: the model is fitted without them. "));
    assert.ok(asideWords([3, 5]).endsWith("set a run aside for a reason you know of, not for its residual alone."), "said from the second run");
    assert.ok(!asideWords([5]).includes("afresh"), "one run set aside needs no such word");
  });

  test("a table is written as CSV, its text quoted where it must be and never run as a formula", () => {
    const text = csvOf(["Run", "Supplier", "note", "y"], [[1, "A, old", 'said "hot"', 61.5], [2, "=SUM(A1)", "-low", null]]);
    assert.equal(text, 'Run,Supplier,note,y\r\n1,"A, old","said ""hot""",61.5\r\n2,\'=SUM(A1),\'-low,\r\n');
    assert.equal(csvOf(["T"], [[-1.5]]), "T\r\n-1.5\r\n", "a negative number stays a number");
  });

  test("the run sheet's CSV holds each result the page has, and a blank for a run still to do", () => {
    const design = { columns: ["Run order", "T", "y", "cost"], rows: [[1, 150, null, null], [2, 200, null, null]] };
    assert.equal(runSheetCsv(design, { y: [61.5, null], cost: [3, 4] }), "Run order,T,y,cost\r\n1,150,61.5,3\r\n2,200,,4\r\n");
  });

  test("each finding of Python's is said in a sentence about the response", () => {
    const leads = { kind: "leads", factor: "T", categorical: false, low: 150, high: 200, factor_units: "degC", up: true, change: 7.9 };
    const found = [
      leads,
      { kind: "worth", than: "more", worth: 2 },
      { kind: "also", factors: [{ name: "P", up: false }, { name: "F", up: true }] },
      { kind: "depends", factor: "T", on: "P" },
      { kind: "curves", factor: "F" },
      { kind: "fit", explained: 0.9869, unseen: 0.8217 },
    ];
    assert.deepEqual(findingWords(found, { label: "Yield", units: "%" }), [
      "T matters most: raising T from 150 to 200 degC raises Yield by 7.9 %, on average.",
      "That is more than the 2 % you said is worth finding.",
      "Also real: P (lowers it), F (raises it).",
      "The effect of T depends on P: interpret the two together, not one at a time.",
      "Yield curves over F: its best setting may lie inside the range, not at an end.",
      "The model explains 99% of the variation in Yield, and about 82% in runs it has not seen.",
    ]);
    const say = (finding, response = { label: "y", units: "" }) => findingWords([finding], response)[0];
    const { change, ...direction } = leads;
    assert.equal(say({ ...direction, ratio: 1.1437, up: false }), "T matters most: raising T from 150 to 200 degC divides y by 1.14, on average.");
    assert.equal(say(direction), "T matters most: raising T from 150 to 200 degC raises y, on average.", "on a scale with no one amount");
    assert.equal(
      say({ kind: "leads", factor: "Supplier", categorical: true, low: "old", high: "new", factor_units: "", up: false, change: 1234.5 }),
      "Supplier matters most: changing Supplier from old to new lowers y by 1230, on average.",
    );
    assert.equal(say({ kind: "leads_unsteadily", factor: "P" }), "P matters most, though y does not rise or fall steadily with it: see how below.");
    assert.equal(say({ kind: "worth", than: "less", worth: 0.25 }, { label: "y", units: "g/L" }), "That is less than the 0.25 g/L you said is worth finding.");
    assert.equal(say({ kind: "worth", than: "same", worth: 2 }), "That is the same as the 2 you said is worth finding.");
    assert.equal(say({ kind: "none" }), "No factor's effect on y stands out from the noise.");
    const quiet = { kind: "no_sign", terms: ["D", "T:E", "I(E ** 2)"], names: ["D", "T·E", "E²"] };
    assert.equal(say(quiet), "At the 5% level, these runs do not tell from the noise: D, T·E, E². That does not show that they do nothing.");
    try {
      setSignificance(0.01);
      assert.equal(say({ ...quiet, names: ["F"] }), "At the 1% level, these runs do not tell from the noise: F. That does not show that it does nothing.");
    } finally {
      setSignificance(DEFAULT_SIGNIFICANCE);
    }
    const verdict = (kind, names, worth = 2) => say({ kind: "verdict", verdict: kind, worth, names }, { label: "Yield", units: "%" });
    assert.equal(verdict("matters", ["T", "P"]), "Matters, against the 2 % change worth finding: T, P.");
    assert.equal(verdict("too_small", ["T²"], 0.25), "Too small to matter, against the 0.25 % change worth finding: T².");
    assert.equal(verdict("cannot_tell", ["T·P"]), "Cannot tell yet, against the 2 % change worth finding: T·P. More runs would settle it.");
    assert.match(verdict("cannot_tell", ["T·P", "F²"]), /: T·P, F². More runs would settle them\.$/);
    assert.equal(say({ kind: "tangled", factors: ["T", "P"] }), "T and P moved together with other factors in these runs, so the runs cannot judge any of them alone.");
    assert.equal(say({ kind: "tangled", factors: ["T"] }), "T moved together with other factors in these runs, so the runs cannot judge it alone.");
    assert.equal(say({ kind: "fit", explained: 0.9961, unseen: null }), "The model explains more than 99% of the variation in y.");
    assert.equal(say({ kind: "fit", explained: 1, unseen: 0 }), "The model explains 100% of the variation in y, and about 0% in runs it has not seen.");
    assert.match(say({ kind: "saturated", lenth: true }), /the effects are judged by Lenth's method\.$/);
    assert.match(say({ kind: "saturated", lenth: false }), /no effect can be tested\.$/);
    assert.match(say({ kind: "exact", alike: false }), /^The model fits every result for .* exactly, so these runs leave no noise to judge by/);
    assert.match(say({ kind: "exact", alike: false, tested: true }), /only the tests that count orders and ranks stand\.$/);
    assert.match(say({ kind: "exact", alike: true }), /^Every result for .* is the same, so these runs leave no noise to judge by/);
    assert.match(say({ kind: "fit", explained: null, unseen: null }), /^There is no variation in .* for the model to explain\.$/);
    assert.equal(say({ kind: "lack_of_fit" }), "The repeated runs agree more closely than the model fits them: a term may be missing.");
    assert.equal(
      say({ kind: "imprecise", precision: 2.3456 }),
      "The model's predictions of y change over these runs by only 2.3 times their uncertainty: too little to trust the shape of the surface, or a best setting taken from it.",
    );
    // Cut to a tenth, not rounded: 3.97 is below the threshold of 4, and must not read as 4.
    assert.match(say({ kind: "imprecise", precision: 3.97 }), /by only 3\.9 times their uncertainty/);
    assert.equal(say({ kind: "unusual", runs: [5] }), "Run 5's result is far from what the model expects: check before trusting the fit.");
    assert.equal(say({ kind: "unusual", runs: [3, 5] }), "The results of runs 3, 5 are far from what the model expects: check before trusting the fit.");
    // A pass and fail result or a count: the model's mean at the factor's low and high, the others at their middle.
    const mean = { kind: "leads_mean", factor: "T", categorical: false, low: 150, high: 200, factor_units: "degC", up: true };
    assert.equal(
      say({ ...mean, chance: true, from: 0.5861, to: 0.8861 }, { label: "Passed", units: "" }),
      "T matters most: raising T from 150 to 200 degC raises the chance that a unit passes from 59% to 89%, with the other factors at their middle.",
    );
    assert.equal(
      say({ ...mean, chance: false, up: false, from: 4.1234, to: 1.6 }, { label: "Defects", units: "" }),
      "T matters most: raising T from 150 to 200 degC lowers Defects from 4.12 to 1.6 a run, with the other factors at their middle.",
    );
    // Chances that round alike are told to as many decimals as part them, and one near 0 or 1 is not said as 0% or 100%.
    assert.match(say({ ...mean, chance: true, from: 0.986, to: 0.994 }, { label: "Passed", units: "" }), / from 98\.6% to 99\.4%, /);
    assert.deepEqual(chancesWords(0.9951, 0.9992), ["99.5%", "99.9%"]);
    assert.deepEqual(chancesWords(0.001, 0.004), ["0.1%", "0.4%"]);
    assert.deepEqual(chancesWords(0, 1), ["0%", "100%"]);
    assert.equal(
      say({ kind: "leads_through", factor: "T", through: ["T·P"] }, { label: "Defects", units: "" }),
      "T matters most, through T·P: Defects does not rise or fall steadily with T alone.",
    );
    assert.match(say({ kind: "overdispersed", chance: true }), /^The runs vary more than the model expects of units that pass or fail independently: a term may be missing/);
    assert.match(say({ kind: "overdispersed", chance: false }), /expects of a count of independent events: /);
    assert.deepEqual(findingWords([{ kind: "of-a-later-page" }, { kind: "none" }], { label: "y", units: "" }), ["No factor's effect on y stands out from the noise."]);
    assert.deepEqual(findingWords(undefined, { label: "y", units: "" }), []);
  });

  test("the numbers behind a finding are those of its terms in the table of coefficients", () => {
    const coefficients = [
      { term: "T", label: "T", coefficient: 3.95, std_error: 0.5, ci_low: 2.61, ci_high: 5.29, p_value: 0.0021 },
      { term: "T:P", label: "T·P", coefficient: -1.5, std_error: 0.5, ci_low: -2.8, ci_high: -0.2, p_value: 0.00001 },
      { term: "F", label: "F", coefficient: 1, std_error: null, ci_low: null, ci_high: null, p_value: null },
    ];
    const numbers = (terms) => findingNumbers({ terms }, coefficients, (v) => v.toFixed(2), pval);
    assert.equal(numbers(["T"]), "T: coefficient 3.95 (95% interval 2.61 to 5.29), p = 0.0021");
    assert.equal(numbers(["T:P", "F"]), "T·P: coefficient -1.50 (95% interval -2.80 to -0.20), p < 0.0001; F: coefficient 1.00", "a fit of every run tests nothing");
    assert.equal(numbers([]), "", "a finding about the whole fit has none");
    assert.equal(numbers(["of-another-fit"]), "");
    assert.equal(findingNumbers({ kind: "of-an-earlier-page" }, coefficients, String, pval), "");
    // A verdict reads the effect in the response's units, as the Effects view draws it: a square's is its coefficient.
    const effects = [...coefficients, { term: "I(T ** 2)", label: "T²", coefficient: -0.5, std_error: 0.2, ci_low: -1, ci_high: 0, p_value: 0.04 }];
    assert.equal(
      findingNumbers({ kind: "verdict", terms: ["T", "I(T ** 2)"] }, effects, (v) => v.toFixed(2), pval),
      "T: effect 7.90 (95% interval 5.22 to 10.58); T²: effect -0.50 (95% interval -1.00 to 0.00)",
    );
  });

  test("one of the other real factors is said as the finding that lists them says it", () => {
    assert.equal(alsoWords({ name: "P", up: false }), "P (lowers it)");
    const said = findingWords([{ kind: "also", factors: [{ name: "P", up: false }, { name: "F", up: true }] }], { label: "y", units: "" })[0];
    assert.equal(said, `Also real: ${alsoWords({ name: "P", up: false })}, ${alsoWords({ name: "F", up: true })}.`);
  });

  test("the search for a simpler model is said in a sentence", () => {
    const fmt = (v) => v.toFixed(2);
    const found = { kept: ["T", "P", "T·P"], dropped: ["F"], added: [], changed: true, adjusted_r_squared: 0.9777 };
    assert.equal(
      simplerWords(found, fmt),
      "The results support T, P and T·P, without F. Adjusted R² would be 0.98. Terms picked from the results look surer " +
        "afterwards than they are: confirm them with new runs.",
    );
    assert.match(simplerWords({ ...found, added: ["F²"] }, fmt), /without F, and with F²\. /);
    assert.equal(simplerWords({ ...found, dropped: [], changed: false }, fmt), "The results support every term of the model as it is.");
    assert.match(simplerWords({ ...found, kept: [] }, fmt), /^No term of the model stands out from the noise/);
  });

  test("terms picked from the results are known again by what they are, whatever order they were ticked in", () => {
    const picked = termsKey([["T"], ["P"], ["T", "P"], ["F", "F"]]);
    assert.equal(termsKey([["F", "F"], ["P", "T"], ["P"], ["T"]]), picked);
    assert.notEqual(termsKey([["T"], ["P"], ["T", "P"]]), picked, "a term fewer is the reader's own choice");
    assert.notEqual(termsKey([["T"], ["P"], ["T", "F"], ["F", "F"]]), picked);
    assert.match(PICKED_WORDS, /^The terms of this model were picked from these same results/);
  });

  test("the surface's caption says which two factors, and leaves their names to the axes and the boxes", () => {
    assert.match(CAPTIONS.contour(["T", "P"]), /^Drawn over the two factors with the largest main effects, with the others/);
    assert.match(CAPTIONS.contour(["F", "T"], { chosen: true }), /^Drawn over the two factors you chose, with the others/);
    assert.doesNotMatch(CAPTIONS.contour(["T", "P"]), /T and P/);
    assert.equal(CAPTIONS.surface_3d, "The same surface, as a shape to turn: drag it.");
    const imported = { design_type: "given", options: { order_unknown: true } };
    assert.equal(chartTitle("residuals_order", { options: {} }), "Residuals in the order the runs were made");
    assert.equal(chartTitle("residuals_order", undefined), "Residuals in the order the runs were made");
    assert.equal(chartTitle("residuals_order", imported), "Residuals in the order of the table");
    assert.equal(chartTitle("residuals", imported), TITLES.residuals, "no other chart names the order");
    assert.match(CAPTIONS.residuals_order([]), /^A drift or a step says something changed while the runs were made/);
    assert.match(CAPTIONS.residuals_order([], { unordered: true }), /^The order the runs of the table were made in is not known: .* need not be one in time\.$/);
    assert.ok(!orderUnknown({ design_type: "given", options: { order_unknown: "false" } }), "only true says so");
    assert.ok(!orderUnknown({ design_type: "full_factorial", options: { order_unknown: true } }), "a design the page made has its order");
    const both = [{ name: "T" }, { name: "P" }];
    assert.equal(CAPTIONS.contour(["T", "P"], { factors: both }), "Drawn over both factors.", "none to hold");
    assert.deepEqual([chartHeight("contour"), chartHeight("cube")], [340, 420]);
    assert.deepEqual([chartHeight("cube", 1200), chartHeight("cube", 360), chartHeight("contour", 1200)], [540, 420, 340], "a scene on a row of its own, on a desk");
    for (const key of MORE_CHARTS) {
      assert.ok(TITLES[key], `${key} has a heading`);
      const caption = typeof CAPTIONS[key] === "function" ? CAPTIONS[key](["T", "P"]) : CAPTIONS[key];
      assert.match(caption, /\.$/, `${key} has a caption`);
    }
    assert.match(CAPTIONS.interaction(["T", "P"]), /the effect of P depends on T/);
    assert.match(CAPTIONS.perturbation([], { banded: true }), /inside its range\. The band around a line is how well the model knows it/);
    assert.match(CAPTIONS.perturbation([]), /inside its range\.$/, "a fit with no error left draws no band, and says nothing of one");
    assert.match(CAPTIONS.main_effects([], { middle: true }), /A factor marked \* .* need not be its own\.$/);
    assert.match(CAPTIONS.main_effects([]), /behind the averages\.$/, "no factor starred: nothing said of the star");
  });

  test("a mixture's captions say what the star marks once the best blend is found", () => {
    assert.match(CAPTIONS.ternary([]), /the white dots are the runs\.$/);
    assert.match(CAPTIONS.ternary([], { starred: true }), /the white dots are the runs, and the star the best blend\.$/);
    assert.match(CAPTIONS.cox([]), /the lines cross at the reference blend\.$/);
    assert.match(CAPTIONS.cox([], { starred: true }), /^Each line changes one component's fraction of the best blend .* which the star marks\.$/);
  });

  test("with limits, the caption says what is gray, and where the others are held when the center cannot be run", () => {
    const factors = [{ name: "F", units: "L/min" }];
    assert.equal(
      CAPTIONS.contour(["T", "P"], { shaded: true, held: [], factors }),
      "Drawn over the two factors with the largest main effects, with the others at their center; gray: " +
        "settings outside your limits.",
    );
    assert.equal(
      CAPTIONS.contour(["T", "P"], { shaded: true, held: [{ name: "F", value: 16.666666667 }], factors }),
      "Drawn over the two factors with the largest main effects, with F at 16.67 L/min, since the center " +
        "of the ranges cannot be run; gray: settings outside your limits.",
    );
  });
});

describe("a row of the detailed comparison", () => {
  const texts = (values, direction = "lower", ranked) => comparedRow(values, direction, ranked).map((c) => c.text);
  const goods = (values, direction = "lower", ranked) =>
    comparedRow(values, direction, ranked).map((c) => (c.good === null ? null : Math.round(c.good * 1000) / 1000));

  test("prints whole numbers whole, as a count or an eigenvalue that happens to be whole", () => {
    assert.deepEqual(texts([9, 11, 15]), ["9", "11", "15"]);
    assert.deepEqual(texts([4.000000000001, 6, 5]), ["4", "6", "5"], "a float's last bit does not make it fractional");
  });

  test("gives the row's largest value two significant figures, with one number of decimals for the row", () => {
    assert.deepEqual(texts([0.2143, 0.25, 0.1414]), ["0.21", "0.25", "0.14"]);
    assert.deepEqual(texts([4.82, 4, 7.343]), ["4.8", "4.0", "7.3"]);
    assert.deepEqual(texts([48.2, 52.9]), ["48", "53"]);
    assert.equal(rowDecimals([0.8312, 2.04]), 1, "the smaller values take the largest's decimals");
  });

  test("takes a decimal more while two values more than 1% apart would print alike, two at most", () => {
    assert.equal(rowDecimals([0.2998, 0.2953, 0.071]), 3, "both print 0.30, and differ by 1.5%");
    assert.deepEqual(texts([0.2998, 0.2953, 0.071]), ["0.300", "0.295", "0.071"]);
    assert.equal(rowDecimals([0.2143, 0.2141]), 2, "0.1% apart: alike is right");
    assert.equal(rowDecimals([1, 1.011, 1.5]), 2);
    assert.equal(rowDecimals([0.0102, 0.01, 5]), 3, "two decimals more at most, though 0.010 and 0.010 are 2% apart");
  });

  test("scores each value from 0, the row's worst, to 1, its best, in the direction the measure prefers", () => {
    assert.deepEqual(goods([0.2, 0.3, 0.4], "lower"), [1, 0.5, 0]);
    assert.deepEqual(goods([0.2, 0.3, 0.4], "higher"), [0, 0.5, 1]);
    assert.deepEqual(goods([0.2143, 0.2141, 0.3], "lower"), [1, 1, 0], "values printed alike score alike");
  });

  test("a value that is not 0 or 1 is not printed as 0.00 or 1.00", () => {
    // The powers of five designs at a large change: the design list says "more than 99%" for 0.996.
    assert.deepEqual(texts([0.996, 0.71], "higher"), ["0.996", "0.71"]);
    assert.deepEqual(texts([0.004, 0.5], "higher"), ["0.004", "0.50"]);
    assert.deepEqual(texts([0.99997, 0.5], "higher"), ["more than 0.9999", "0.50"]);
    assert.deepEqual(texts([1, 0, 0.47], "higher"), ["1.0", "0.0", "0.5"], "what is 0 or 1 is written so");
    assert.deepEqual(texts([0.96, 1, 0.47], "higher"), ["0.96", "1.00", "0.47"], "values 1% apart get a decimal first");
    assert.deepEqual(goods([0.996, 0.71], "higher"), [1, 0], "and the score is the printed number's, as before");
  });

  test("leaves unscored a missing value, a row with no direction, and a row where every design prints the same", () => {
    assert.deepEqual(comparedRow([0.2, null], "lower"), [{ text: "0.20", good: null }, { text: "", good: null }]);
    assert.deepEqual(goods([9, 11, 15], ""), [null, null, null]);
    assert.deepEqual(goods([0.5, 0.5], "higher"), [null, null]);
    assert.deepEqual(goods([null, null], "higher"), [null, null]);
  });

  test("scores only the designs ranked, and only they set the best and the worst", () => {
    const values = [0.071, 0.606, 0.354, 1];
    const ranked = [true, true, true, false];
    assert.deepEqual(texts(values, "lower", ranked), ["0.07", "0.61", "0.35", "1.00"], "the decimals of the ranked");
    assert.deepEqual(goods(values, "lower", ranked), [1, 0, 0.481, null], "(0.61 - 0.35) / (0.61 - 0.07)");
  });
});

describe("the glossary's definitions of the model and the runs", () => {
  test("a categorical factor of three levels or more: every design that takes one is named", () => {
    const named = { full_factorial: "full factorial", taguchi: "Taguchi", d_optimal: "D-,", i_optimal: "I-", a_optimal: "A-optimal" };
    const more = GLOSSARY.categorical.split(";")[1];
    for (const design of SEVERAL_LEVEL_DESIGNS) assert.ok(more.includes(named[design]), design);
  });

  test("an interval's multiplier is Student's t, about 2 only with many runs to spare", () => {
    // On two degrees of freedom the chance beyond t has a closed form, t / sqrt(2 + t²) being the chance within.
    const two = Math.sqrt((2 * 0.95 ** 2) / (1 - 0.95 ** 2));
    assert.ok(GLOSSARY.interval.includes(`${two.toFixed(1)} with two`), String(two));
    // On five, the chance within t is (2/pi)(a + sin a cos a (1 + (2/3) cos² a)), a the arctangent of t / sqrt(5).
    const within = (t) => {
      const a = Math.atan(t / Math.sqrt(5));
      return (2 / Math.PI) * (a + Math.sin(a) * Math.cos(a) * (1 + (2 / 3) * Math.cos(a) ** 2));
    };
    assert.ok(within(2.55) < 0.95 && within(2.65) > 0.95);
    assert.match(GLOSSARY.interval, /2\.6 with five/);
  });

  test("aliased terms: the estimate is one plus or minus the other, by the runs of two half fractions", () => {
    const corners = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
    for (const sign of [1, -1]) {
      const runs = corners.map(([a, b]) => ({ ab: a * b, c: sign * a * b })); // C = AB, and C = -AB
      const y = runs.map(({ ab, c }) => 5 * c + 2 * ab);
      const estimate = y.reduce((sum, v, i) => sum + v * runs[i].c, 0) / 4;
      assert.equal(estimate, 5 + sign * 2);
    }
    assert.match(GLOSSARY.aliasing, /one plus or minus the other/);
    assert.match(GLOSSARY["model-terms"], /their sum or their difference/);
  });

  test("the quadratic model is the full second-order one, and a whole plot is set by the hardest factors to change", () => {
    assert.match(GLOSSARY.quadratic, /the full second-order model/);
    assert.doesNotMatch(GLOSSARY.quadratic, /simplest/, "squares alone place a maximum too, without the interactions");
    assert.match(GLOSSARY["whole-plot"], /very hard to change where a design has both/);
    assert.match(GLOSSARY["sub-plot"], /those that are very hard to change keep the whole plot's setting/);
  });
});

describe("sorting a table", () => {
  test("blank cells are blank, zero is not", () => {
    assert.deepEqual([null, undefined, "", 0, "0"].map(isBlank), [true, true, true, false, false]);
  });

  test("numbers sort as numbers, including text that leads with one", () => {
    assert.equal(sortNumber("< 0.0001"), 0.0001);
    assert.equal(sortNumber("4.623 to 5.300"), 4.623);
    assert.deepEqual([10, 9, "< 0.0001", 2.5].sort(compareCells), ["< 0.0001", 2.5, 9, 10]);
  });

  test("numbers sort as numbers in either decimal mark", () => {
    const numbers = [0.72, 0.031, 0.25, 0.0004, 0.9, -3.5, 3.9, 12.25, 3.1, 0.00001, 1234567, 0.0001];
    const inOrder = [...numbers].sort((a, b) => a - b); // the numbers themselves, which no text went into
    for (const mark of ["period", "comma"]) {
      setDecimalMark(mark);
      for (const write of [fmt, num, (x) => withUnit(x, "L/min"), (x) => `${fmt(x)} to ${fmt(x + 1)}`, (x) => `×${num(x)}`]) {
        const sorted = [...numbers].map(write).sort(compareCells);
        assert.deepEqual(sorted, inOrder.map(write), `${mark}: ${sorted.join("; ")}`);
      }
      const probable = numbers.filter((x) => x > 0 && x < 1);
      const chances = [1, 0.996, 0.5, 0.004, 0, 0.01, 0.99];
      const up = (values) => [...values].sort((a, b) => a - b);
      assert.deepEqual(probable.map(pval).sort(compareCells), up(probable).map(pval), "the bound before the number it bounds");
      assert.deepEqual(chances.map(percentWords).sort(compareCells), up(chances).map(percentWords));
    }
    setDecimalMark("period");
  });

  test("text sorts alphabetically, numbers within it in order", () => {
    assert.deepEqual(["x10", "x9", "a"].sort(compareCells), ["a", "x9", "x10"]);
  });
});

describe("the terms a reader ticks", () => {
  test("pairs and triples of factors, in order", () => {
    assert.deepEqual(combinations(["A", "B", "C"], 2), [["A", "B"], ["A", "C"], ["B", "C"]]);
    assert.deepEqual(combinations(["A", "B", "C"], 3), [["A", "B", "C"]]);
    assert.deepEqual(combinations(["A", "B"], 3), []);
  });

  const three = ["T", "P", "F"].map((name) => ({ name, low: -1, high: 1 }));

  test("every term three factors allow, grouped, three-factor interactions included", () => {
    const terms = candidateTerms(three);
    assert.equal(terms.length, 3 + 3 + 1 + 3);
    assert.deepEqual(
      terms.filter((t) => t.group === "Three-factor interactions").map((t) => t.label),
      ["T·P·F"],
    );
    assert.deepEqual(terms.find((t) => t.group === "Squares"), { term: ["T", "T"], label: "T²", group: "Squares" });
  });

  test("terms the design cannot tell apart are one term, written with what it is aliased with", () => {
    const four = ["A", "B", "C", "D"].map((name) => ({ name, low: -1, high: 1 }));
    const aliases = [["A·B", "C·D"], ["A·C", "B·D"], ["A·D", "B·C"]]; // a half fraction of four factors
    const pairs = (terms) => terms.filter((t) => t.group === "Two-factor interactions");
    assert.deepEqual(pairs(candidateTerms(four, [], aliases)).map((t) => t.label), ["A·B = C·D", "A·C = B·D", "A·D = B·C"]);
    assert.deepEqual(pairs(candidateTerms(four, [], aliases)).map((t) => t.term), [["A", "B"], ["A", "C"], ["A", "D"]], "the term fitted is the first"); // prettier-ignore
    // A model that holds the other of two aliased terms keeps it in reach, apart from the first.
    assert.deepEqual(pairs(candidateTerms(four, [["C", "D"]], aliases)).map((t) => t.label), ["A·B", "A·C = B·D", "A·D = B·C", "C·D"]);
    // A main effect aliased with an interaction, as in a design of resolution III.
    const labels = candidateTerms(three, [], [["T", "P·F"]]).map((t) => t.label);
    assert.ok(labels.includes("T = P·F") && !labels.includes("P·F"));
    assert.deepEqual(candidateTerms(four), candidateTerms(four, [], []), "a design with no aliases lists every term");
  });

  test("a term put into a model brings the main effects it is made of, when they are out", () => {
    assert.deepEqual(mainEffectsBrought([["T"]], ["T", "P"]), [["P"]]);
    assert.deepEqual(mainEffectsBrought([], ["T", "P", "F"]), [["T"], ["P"], ["F"]]);
    assert.deepEqual(mainEffectsBrought([["P"], ["T", "P"]], ["T", "T"]), [["T"]], "a square brings its one factor, once");
    assert.deepEqual(mainEffectsBrought([["T"], ["P"]], ["T", "P"]), [], "with both in, nothing");
    assert.deepEqual(mainEffectsBrought([], ["T"]), [], "a main effect brings none");
    assert.equal(broughtWords(["T", "P"], [["T"], ["P"]]), "T·P brought T and P with it.");
    assert.equal(broughtWords(["F", "F"], [["F"]]), "F² brought F with it.");
  });

  test("a term written as the page shows it", () => {
    assert.deepEqual([["A"], ["A", "B"], ["A", "B", "C"], ["A", "A"]].map(termLabel), ["A", "A·B", "A·B·C", "A²"]);
  });

  test("a named model's terms, where the list starts", () => {
    assert.equal(namedModelTerms("main_effects", three).length, nTerms(3, "main_effects") - 1);
    assert.equal(namedModelTerms("interactions", three).length, nTerms(3, "interactions") - 1);
    assert.equal(namedModelTerms("quadratic", three).length, nTerms(3, "quadratic") - 1);
  });

  test("a categorical factor has no square to tick, nor one in the quadratic model", () => {
    const factors = [three[0], { name: "S", low: "A", high: "B" }];
    assert.deepEqual(candidateTerms(factors).filter((t) => t.group === "Squares").map((t) => t.label), ["T²"]);
    assert.deepEqual(namedModelTerms("quadratic", factors).at(-1), ["T", "T"]);
  });
});

describe("the coefficients table's VIF column", () => {
  const row = (term, vif, block = false) => ({ term, vif, block });

  test("shown only when a term's VIF is above VIF_HIGH, as the analysis's note says", () => {
    const orthogonal = [row("Intercept", null), row("A", 1), row("B", 1)];
    assert.equal(showsVif(orthogonal), false, "no column of ones");
    assert.equal(showsVif([row("Intercept", null), row("A", VIF_HIGH), row("B", 1)]), false, "above it, not at it");
    assert.equal(showsVif([row("Intercept", null), row("A", 10.8), row("B", 11)]), true);
    assert.equal(showsVif([row("Intercept", null), row("Block1", 9, true), row("A", 1)]), false, "a block's own does not count");
    assert.equal(showsVif([row("Intercept", undefined), row("A", null)]), false, "a fit with no VIFs");
  });

  test("the terms fitted, as the formula that gives their VIFs: the blocks first, as the fit has them", () => {
    const fitted = [row("Intercept", null), row("Block1", 1.5, true), row("Block2", 1.5, true), row("A", 1), row("A:B", 1)];
    assert.equal(fittedFormula(fitted), "Block + A + A:B");
    assert.equal(fittedFormula([row("Intercept", null), row("A", 1), row("I(A ** 2)", 1)]), "A + I(A ** 2)");
  });
});

describe("a factor's levels", () => {
  test("a label is text that is no number", () => {
    assert.deepEqual(["A", " old ", "Supplier 2"].map(isLabel), [true, true, true]);
    assert.deepEqual(["150", "-1.5", "1e3", "", " ", "inf", "-Infinity", "NaN", null].map(isLabel), Array(9).fill(false));
  });

  test("a level is sent as a label, a number, or null for a blank box", () => {
    assert.deepEqual([" old ", "150", "", "1e3"].map(levelValue), ["old", 150, null, 1000]);
  });

  test("a factor is categorical when both its levels are labels", () => {
    assert.ok(isCategorical({ low: "A", high: "B" }));
    assert.ok(!isCategorical({ low: "A", high: 3 }));
    assert.ok(!isCategorical({ low: 1, high: 3 }));
  });

  test("each box holds a number, a label, or nothing", () => {
    assert.deepEqual(["150", " -1.5 ", "old", "inf", "", "  ", null].map(levelKind), [
      "number",
      "number",
      "label",
      "number",
      "blank",
      "blank",
      "blank",
    ]);
  });

  test("two labels make a factor categorical and two numbers numeric, whatever type it had", () => {
    assert.equal(factorType("old", "new", NUMERIC), CATEGORICAL);
    assert.equal(factorType("150", "200", CATEGORICAL), NUMERIC);
  });

  test("a factor half typed in keeps the type the reader chose", () => {
    for (const [low, high] of [["old", ""], ["", "200"], ["old", "200"], ["", ""]]) {
      assert.equal(factorType(low, high, CATEGORICAL), CATEGORICAL, `${low}, ${high}`);
      assert.equal(factorType(low, high, NUMERIC), NUMERIC, `${low}, ${high}`);
    }
  });

  test("a numeric factor needs two numbers, the low below the high", () => {
    assert.equal(levelProblem({ name: "T", low: "150", high: "200" }, NUMERIC), "");
    assert.equal(
      levelProblem({ name: "T", low: "150", high: "" }, NUMERIC),
      "T: give a number for both the low and the high value, or make it categorical to give it labels.",
    );
    assert.match(levelProblem({ name: "T", low: "old", high: "200" }, NUMERIC), /or make it categorical/);
    assert.equal(levelProblem({ name: "T", low: "200", high: "150" }, NUMERIC), "T: the low value must be below the high value.");
    assert.equal(levelProblem({ name: "T", low: "5", high: "5" }, NUMERIC), "T: the low value must be below the high value.");
  });

  test("a categorical factor needs 2 to 8 levels, any text, none blank and no two alike", () => {
    assert.equal(levelProblem({ name: "Supplier", low: "A", high: "B" }, CATEGORICAL), "");
    assert.equal(levelProblem({ name: "Lot", levels: ["1", "2", "3"] }, CATEGORICAL), "", "a label may read as a number");
    assert.equal(levelProblem({ name: "Supplier", low: "A", high: " " }, CATEGORICAL), "Supplier: a level is blank; give each level a label.");
    assert.equal(levelProblem({ name: "Supplier", levels: ["A"] }, CATEGORICAL), "Supplier: give it two levels or more, such as A and B.");
    assert.equal(
      levelProblem({ name: "Supplier", levels: [..."ABCDEFGHJ"] }, CATEGORICAL),
      "Supplier: give it at most 8 levels; it has 9.",
    );
    assert.equal(levelProblem({ name: "Supplier", low: "A", high: " A " }, CATEGORICAL), "Supplier: A is listed twice.");
    assert.equal(levelProblem({ name: "Lot", levels: ["1", "1.0"] }, CATEGORICAL), "Lot: 1 and 1.0 read as the same number.");
    assert.match(levelProblem({ name: "Lot", levels: ["A", "x".repeat(65)] }, CATEGORICAL), /longer than 64 characters/);
  });

  test("a factor's type says it is categorical, and its list gives its levels in their order", () => {
    const lots = { name: "Lot", type: "categorical", levels: ["3", "1", "2"] };
    assert.ok(isCategorical(lots), "labels that read as numbers, but its type says so");
    assert.deepEqual(levelsOf(lots), ["3", "1", "2"]);
    assert.deepEqual(levelsOf({ name: "S", low: "old", high: "new" }), ["old", "new"]);
    assert.ok(isSeveral(lots));
    assert.ok(!isSeveral({ name: "S", low: "old", high: "new" }));
    assert.deepEqual(categoricalFactor("S", ["1", "2"]), { name: "S", type: "categorical", levels: ["1", "2"], low: "1", high: "2", units: "" });
    assert.deepEqual(categoricalFactor("Lot", ["1", "2", "3"]), { name: "Lot", type: "categorical", levels: ["1", "2", "3"], units: "" });
  });

  test("an aim's model counts a column per level but one of each categorical factor", () => {
    const factors = [{ name: "Lot", type: "categorical", levels: ["1", "2", "3"] }, { name: "T", low: 1, high: 2 }];
    assert.equal(aimTerms(factors, "main_effects"), 1 + 2 + 1);
    assert.equal(aimTerms(factors, "interactions"), 1 + 2 + 1 + 2);
    assert.equal(aimTerms(factors, "main_quadratic"), 1 + 2 + 1 + 1, "T's square, and no square of a lot");
  });

  test("a factor without a name is still named in the sentence", () => {
    assert.match(levelProblem({ name: " ", low: "A", high: "" }, CATEGORICAL), /^A factor without a name: /);
  });
});

describe("the color mode", () => {
  test("the switch offers the system's mode, light and dark, as the book's does", () => {
    assert.deepEqual(MODES, ["auto", "light", "dark"]);
  });

  test("from the system's mode the first press shows the other theme, so it always changes the page", () => {
    assert.equal(nextMode("auto", false), "dark");
    assert.equal(nextMode("auto", true), "light");
    assert.equal(shownTheme(nextMode("auto", false), false), "dark");
    assert.equal(shownTheme(nextMode("auto", true), true), "light");
  });

  test("three presses come back to the system's mode", () => {
    for (const dark of [false, true]) {
      const seen = [MODES[0]];
      for (let i = 0; i < 3; i += 1) seen.push(nextMode(seen.at(-1), dark));
      assert.equal(seen.at(-1), "auto");
      assert.deepEqual(new Set(seen.slice(0, 3)), new Set(MODES));
    }
  });

  test("a mode the page does not know starts the cycle again", () => {
    assert.equal(nextMode("sepia", false), "auto");
  });
});

describe("a factor's name", () => {
  test("is a variable name, as Python reads one", () => {
    for (const name of ["T", "Temp_2", "_x", "Température", "pH"]) assert.equal(nameProblem(name), "", name);
    assert.match(nameProblem("a b"), /^a b: a name is letters, digits and _/);
    assert.match(nameProblem("2x"), /^2x: /);
    assert.match(nameProblem("x-y"), /^x-y: /);
  });

  test("comes with a name that keeps the rules, when it breaks them", () => {
    assert.match(nameProblem("Water %"), /such as Water_pct\.$/);
    assert.match(nameProblem("Temp (°C)"), /such as Temp_deg_C\.$/);
    assert.match(nameProblem("2nd stage"), /such as x2nd_stage\.$/);
  });

  test("is not a Python keyword, which a model cannot name", () => {
    assert.equal(nameProblem("lambda"), "lambda: Python keeps this word for itself, so a model cannot name it; try lambda_.");
    for (const name of ["match", "case", "type"]) assert.equal(nameProblem(name), "", `${name} is only a soft keyword`);
  });

  test("is given, and is no other factor's", () => {
    assert.equal(nameProblem("  ", [], 3), "Factor 3 needs a name.");
    assert.equal(nameProblem("T", ["T", "P"]), "T: two factors cannot share a name.");
  });

  test("is not a column the run sheet has besides its factors, when it is renamed on one", () => {
    const taken = ["Yield", "Block"];
    assert.equal(nameProblem("Yield", [], 1, taken), "Yield: the run sheet has a Yield column already.");
    assert.equal(nameProblem("Block", [], 1, taken), "Block: the run sheet has a Block column already.");
    assert.equal(nameProblem("Block"), "", "without a run sheet to rename, Python takes it");
  });
});

describe("renaming the factors of a run sheet", () => {
  const made = [
    { name: "T", low: 150, high: 200, units: "degC" },
    { name: "Supplier", low: "old", high: "new", units: "" },
  ];

  test("maps each old name to its new one when only names and units change", () => {
    const after = [{ ...made[0], name: "Temperature", units: "K" }, made[1]];
    assert.deepEqual(renaming(made, after), { T: "Temperature", Supplier: "Supplier" });
    assert.deepEqual(renaming(made, [{ ...made[0], units: "K" }, made[1]]), { T: "T", Supplier: "Supplier" });
    const swapped = [{ ...made[0], name: "Supplier" }, { ...made[1], name: "T" }];
    assert.deepEqual(renaming(made, swapped), { T: "Supplier", Supplier: "T" });
  });

  test("is no rename when the factors' number or a level changes, or nothing does", () => {
    assert.equal(renaming(made, made.map((f) => ({ ...f }))), null);
    assert.equal(renaming(made, [{ ...made[0], name: "Temp", high: 210 }, made[1]]), null);
    assert.equal(renaming(made, [made[0], { ...made[1], name: "Vendor", high: "newer" }]), null);
    assert.equal(renaming(made, [{ ...made[0], low: "150", high: "200" }, made[1]]), null, "a label is not a number");
    assert.equal(renaming(made, [made[0]]), null);
  });

  test("renames the factors of chosen terms: main effects, interactions and squares", () => {
    const terms = [["T"], ["T", "P"], ["T", "T"], ["F"]];
    assert.deepEqual(renameTerms(terms, { T: "Temp", P: "Pres" }), [["Temp"], ["Temp", "Pres"], ["Temp", "Temp"], ["F"]]);
  });
});

describe("the response's description", () => {
  const fields = (more) => ({ label: "", units: "", goal: "learn", target: "", typical: "", noise: "", smallest_change: "", ...more });

  test("keeps the words trimmed and the numbers that are numbers", () => {
    assert.deepEqual(describeResponse(fields({ label: " Yield ", units: "%", typical: "62", noise: "1", smallest_change: "2" })), {
      label: "Yield",
      units: "%",
      goal: "learn",
      typical: 62,
      noise: 1,
      smallest_change: 2,
    });
  });

  test("leaves out an empty box, a target without its goal, and a noise or change that is not above 0", () => {
    assert.deepEqual(describeResponse(fields({ target: "5", noise: "0", smallest_change: "-1" })), { goal: "learn" });
    assert.deepEqual(describeResponse(fields({ goal: "target", target: "99.5" })), { goal: "target", target: 99.5 });
    assert.deepEqual(describeResponse(fields({ goal: "soar" })), { goal: "learn" });
  });

  test("says what a number still needs, as bootstrap.py refuses it", () => {
    assert.deepEqual(responseProblems(fields({ noise: "0", smallest_change: "-2" })), [
      "The run-to-run noise must be a number above 0.",
      "The smallest change worth finding must be a number above 0.",
    ]);
    assert.deepEqual(responseProblems(fields({ noise: "", smallest_change: "3" })), []);
    assert.deepEqual(responseProblems(fields({ kind: "count", noise: "0" })), [], "a count is not asked its noise, so its box is hidden");
  });

  test("a pass and fail response keeps its number tested in each run, 1 when blank, and no units or noise", () => {
    const passFail = (trials) => describeResponse(fields({ label: "Passed", units: "%", kind: "pass_fail", trials, noise: "1" }));
    assert.deepEqual(passFail(""), { label: "Passed", goal: "learn", kind: "pass_fail", trials: 1 });
    assert.equal(passFail(" 20 ").trials, 20);
    assert.equal(passFail("2.5").trials, undefined, "a number that is not whole is not kept");
  });

  test("a count keeps its units and drops what sizes a measured amount", () => {
    assert.deepEqual(describeResponse(fields({ units: "defects", kind: "count", typical: "4", noise: "1", trials: "20" })), {
      units: "defects",
      goal: "learn",
      kind: "count",
    });
    assert.equal(describeResponse(fields({ kind: "rate" })).kind, undefined, "a kind the page does not know is a measured amount");
  });

  test("says when the number tested in each run is not a whole number from 1 to 100,000", () => {
    const why = "Passed: the number tested in each run must be a whole number from 1 to 100,000.";
    for (const trials of ["2.5", "0", "100001", "many"]) assert.equal(trialsProblem(fields({ label: "Passed", kind: "pass_fail", trials })), why, trials);
    assert.equal(trialsProblem(fields({ kind: "pass_fail", trials: "0" })), why.replace("Passed", "A pass and fail response"));
    for (const trials of ["", "1", "100000"]) assert.equal(trialsProblem(fields({ kind: "pass_fail", trials })), "", trials);
    assert.equal(trialsProblem(fields({ kind: "count", trials: "0" })), "", "only a pass and fail response tests a number of units");
  });
});

describe("what a study aims to learn", () => {
  const numeric = ["T", "P", "F"].map((name) => ({ name, low: -1, high: 1 }));

  test("starts from each factor's curvature, and from screening for many factors or for one", () => {
    assert.equal(defaultAim(3), "main_quadratic");
    assert.equal(defaultAim(SCREEN_FROM), "main_effects");
    assert.equal(defaultAim(1), "main_effects", "one factor's two levels are compared");
  });

  test("an aim's model has its coefficients, and no square of a categorical factor", () => {
    assert.deepEqual(["main_effects", "interactions", "main_quadratic", "quadratic"].map((aim) => aimTerms(numeric, aim)), [4, 7, 7, 10]);
    assert.equal(aimTerms([...numeric.slice(0, 2), { name: "S", low: "A", high: "B" }], "main_quadratic"), 6);
  });

  test("an optimal design is built for the smallest model it takes that holds the aim", () => {
    assert.equal(OPTIMAL_MODEL.main_quadratic, "quadratic");
    for (const [aim, model] of Object.entries(OPTIMAL_MODEL)) assert.ok(holds(model, aim), aim);
  });

  test("a model holds another when it has every kind of term the other has", () => {
    assert.ok(holds("quadratic", "main_quadratic"));
    assert.ok(holds("interactions", "main_effects"));
    assert.ok(!holds("interactions", "main_quadratic"));
    assert.ok(!holds("main_effects", "interactions"));
  });

  test("a run sheet is analyzed for the aim when its design can fit it, and holds less", () => {
    assert.equal(analysisModel("quadratic", "main_quadratic", true, numeric), "", "the design's own holds it");
    assert.deepEqual(analysisModel("main_effects", "main_quadratic", true, numeric), {
      terms: [["T"], ["P"], ["F"], ["T", "T"], ["P", "P"], ["F", "F"]],
    });
    assert.equal(analysisModel("main_effects", "interactions", true, numeric), "interactions");
    assert.equal(analysisModel("main_effects", "main_quadratic", false, numeric), "", "a design that cannot fit it");
    assert.equal(analysisModel("main_effects", undefined, true, numeric), "", "a study made before aims");
  });
});

describe("the designs that can learn the brief", () => {
  const value = (runs, fits, df, main, quadratic = null) => ({
    runs,
    fits,
    residual_df: df,
    power_main: main,
    power_interaction: null,
    power_quadratic: quadratic,
  });
  const result = {
    designs: ["Full factorial [n=11]", "DSD [n=11]", "Box-Behnken [n=15]", "D-optimal [n=8]"],
    values: {
      "Full factorial [n=11]": value(11, false, 6, null),
      "DSD [n=11]": value(11, true, 4, 0.46, 0.23),
      "Box-Behnken [n=15]": value(15, true, 8, 0.7, 0.39),
      "D-optimal [n=8]": value(8, true, 1, 0.3, 0.1),
    },
  };
  const made = [
    { design_type: "full_factorial", label: "Full factorial" },
    { design_type: "dsd", label: "DSD" },
    { design_type: "box_behnken", label: "Box-Behnken" },
    { design_type: "d_optimal", label: "D-optimal" },
  ];

  test("the detailed comparison puts the designs that cannot fit the model at its right, each group as scored", () => {
    assert.deepEqual(comparisonOrder(result), [1, 2, 3, 0], "the full factorial cannot fit, and goes last");
    const none = { designs: ["A", "B"], values: { A: value(4, false, 0, null), B: value(4, false, 0, null) } };
    assert.deepEqual(comparisonOrder(none), [0, 1], "with none that fits, the order is kept");
  });

  test("the designs the reader hides go to the far right, after those that cannot fit, in the same order", () => {
    const [full, dsd, boxBehnken] = result.designs;
    assert.deepEqual(comparisonOrder(result, new Set([boxBehnken])), [1, 3, 0, 2]);
    assert.deepEqual(comparisonOrder(result, new Set([full, dsd])), [2, 3, 1, 0], "fitting first, as shown");
    assert.deepEqual(comparisonOrder(result, new Set(result.designs)), comparisonOrder(result), "all hidden: as before");
  });

  test("are listed by their runs, those that fit first, with their spare runs and power", () => {
    const rows = candidateRows(result, made);
    assert.deepEqual(rows.map((r) => r.design_type), ["d_optimal", "dsd", "box_behnken", "full_factorial"]);
    assert.deepEqual(rows[1], {
      design_type: "dsd",
      label: "DSD",
      runs: 11,
      fits: true,
      spare: 4,
      power: { main: 0.46, interaction: null, quadratic: 0.23 },
      order: 1,
    });
    assert.equal(rows[3].spare, null, "no spare runs for a design that cannot fit the model");
  });

  test("the one picked has the fewest runs that leave three to estimate the noise", () => {
    assert.equal(pickCandidate(candidateRows(result, made)), "dsd");
    const tight = { ...result, values: { ...result.values, "DSD [n=11]": value(11, true, 2, 0.4), "Box-Behnken [n=15]": value(15, true, 2, 0.5) } };
    assert.equal(pickCandidate(candidateRows(tight, made)), "d_optimal", "else the fewest runs that fit");
    assert.equal(pickCandidate([]), null);
  });

  test("power reads as a percentage, for the change in the reader's units", () => {
    assert.deepEqual([0.4626, 1, null].map(percent), ["46%", "100%", ""]);
    // A cell of the table of designs is too narrow for the words of a power that is not quite all or none.
    assert.deepEqual([0.996, 0.004].map(percent), ["more than 99%", "less than 1%"]);
    assert.deepEqual([0.4626, 1, 0, null, 0.996, 0.004].map(percentCell), ["46%", "100%", "0%", "", "> 99%", "< 1%"]);
    assert.equal(changeWords({ units: "%", noise: 1, smallest_change: 2 }), "a change of 2 %");
    assert.equal(changeWords({ noise: 1 }), "a change of two noise standard deviations");
  });

  test("the pick says why: the fewest runs that fit and leave three for the noise", () => {
    const rows = candidateRows(result, made);
    assert.equal(
      pickSentence(rows, "dsd"),
      "Picked for you: DSD, the fewest runs with 3 or more spare.",
    );
    const tight = { ...result, values: { ...result.values, "DSD [n=11]": value(11, true, 2, 0.4), "Box-Behnken [n=15]": value(15, true, 2, 0.5) } };
    assert.equal(
      pickSentence(candidateRows(tight, made), "d_optimal"),
      "Picked for you: D-optimal, the fewest runs, as none here has 3 spare.",
    );
    assert.equal(pickSentence(rows, "d_optimal"), "", "a design the rule would not pick has no reason to give");
    assert.equal(pickSentence(rows, "full_factorial"), "", "nor one that cannot fit");
    assert.equal(pickSentence([], null), "");
  });

  describe("what each design does best of those that fit", () => {
    const measures = [
      { key: "a", direction: "lower" },
      { key: "d", direction: "higher" },
      { key: "max_r", direction: "lower" },
      { key: "power_main", direction: "higher" },
      { key: "power_quadratic", direction: "higher" },
    ];
    const scored = (runs, fits, extra) => ({ ...value(runs, fits, 4, null), ...extra });
    const compared = {
      measures,
      designs: ["Full factorial [n=11]", "DSD [n=11]", "Box-Behnken [n=15]", "D-optimal [n=8]"],
      values: {
        "Full factorial [n=11]": scored(11, false, { a: 0.01, d: 9, power_main: 1 }),
        "DSD [n=11]": scored(11, true, { a: 0.2, d: 0.5, max_r: 0.5, power_main: 0.46, power_quadratic: 0.23 }),
        "Box-Behnken [n=15]": scored(15, true, { a: 0.1, d: 0.6, max_r: 0.0, power_main: 0.7, power_quadratic: 0.39 }),
        "D-optimal [n=8]": scored(8, true, { a: 0.3, d: 0.604, max_r: 0.0, power_main: 0.3, power_quadratic: 0.1 }),
      },
    };
    const words = (out) => Object.fromEntries(Object.entries(out).map(([type, best]) => [type, best.map((b) => b.words)]));

    test("names the measures it leads, lower or higher as each measure reads, ties within 1% shared", () => {
      assert.deepEqual(words(standouts(compared, made)), {
        dsd: [],
        box_behnken: [
          "precise coefficients",
          "joint precision",
          "least correlated terms",
          "power for main effects",
          "power for curvature",
        ],
        d_optimal: ["fewest runs", "joint precision", "least correlated terms"],
      });
    });

    test("a design that cannot fit stands out on nothing, nor does it set the best", () => {
      assert.equal(standouts(compared, made).full_factorial, undefined);
    });

    test("a measure every design shares, or one only a design knows, is not a lead", () => {
      const even = { ...compared, values: { ...compared.values } };
      for (const key of ["DSD [n=11]", "Box-Behnken [n=15]", "D-optimal [n=8]"]) {
        even.values[key] = { ...even.values[key], max_r: 0.25 };
      }
      even.values["DSD [n=11]"] = { ...even.values["DSD [n=11]"], power_interaction: 0.9 };
      const leads = Object.values(words(standouts(even, made))).flat();
      assert.ok(!leads.includes("least correlated terms"));
      assert.ok(!leads.includes("power for interactions"));
    });

    test("with one design that fits, none stands out", () => {
      const alone = { ...compared, values: { ...compared.values, "DSD [n=11]": value(11, false, 4, null) } };
      alone.values["Box-Behnken [n=15]"] = value(15, false, 8, null);
      assert.deepEqual(standouts(alone, made), { d_optimal: [] });
    });
  });

  test("the designs left out say why: the factor count they take, or numeric factors", () => {
    const leftOut = [
      { design_type: "box_behnken", label: "Box-Behnken", reason: "factors", low: 3, high: 7 },
      { design_type: "dsd", label: "DSD", reason: "factors", low: 3, high: 12 },
      { design_type: "taguchi", label: "Taguchi", reason: "factors", low: 4, high: 12 },
      { design_type: "ccd", label: "Central composite", reason: "categorical" },
      { design_type: "d_optimal", label: "D-optimal", reason: "limits" },
    ];
    assert.deepEqual(leftOutSentences(leftOut, 2, ["Catalyst"]), [
      "Box-Behnken and DSD are not listed: they take 3 factors or more, and the brief has 2.",
      "Taguchi is not listed: it takes 4 factors or more, and the brief has 2.",
      "Central composite is not listed: it needs numeric factors, and Catalyst is categorical.",
    ]);
    assert.deepEqual(leftOutSentences(leftOut.slice(0, 1), 9), [
      "Box-Behnken is not listed: it takes at most 7 factors, and the brief has 9.",
    ]);
    assert.deepEqual(leftOutSentences(leftOut.slice(3), 2, ["Catalyst", "Mill"]), [
      "Central composite is not listed: it needs numeric factors, and Catalyst and Mill are categorical.",
    ]);
    assert.deepEqual(leftOutSentences(leftOut.slice(3), 2), [], "no sentence on numeric factors for a brief without");
    assert.deepEqual(leftOutSentences([], 4), []);
  });

  test("the two-level designs left out for a factor of three levels or more say how many it has", () => {
    const leftOut = [
      { design_type: "fractional_factorial", label: "Fractional factorial (2-level)", reason: "levels" },
      { design_type: "plackett_burman", label: "Plackett-Burman", reason: "levels" },
    ];
    const catalyst = categoricalFactor("Catalyst", ["A", "B", "C"]);
    assert.deepEqual(leftOutSentences(leftOut, 2, ["Catalyst"], [catalyst]), [
      "Fractional factorial (2-level) and Plackett-Burman are not listed: they take factors of two levels, and Catalyst has 3.",
    ]);
    assert.deepEqual(leftOutSentences(leftOut.slice(1), 2, ["Catalyst", "Lot"], [catalyst, categoricalFactor("Lot", ["1", "2", "3", "4"])]), [
      "Plackett-Burman is not listed: it takes factors of two levels, and Catalyst has 3 and Lot has 4.",
    ]);
  });

  test("a design that takes a number of runs opens on its own: ten a factor, or the model's coefficients and spare", () => {
    const numeric = (n) => Array.from({ length: n }, (_, i) => ({ name: `X${i + 1}`, low: 0, high: 1, units: "" }));
    assert.equal(defaultBudget("maximin_lhs", numeric(3), "interactions"), 3 * SPACE_FILLING_RUNS, "a space-filling design has no model");
    assert.equal(defaultBudget("d_optimal", numeric(3), "interactions"), 7 + 4);
    assert.equal(defaultBudget("i_optimal", numeric(4), "quadratic"), 15 + 4);
    assert.equal(defaultBudget("d_optimal", [categoricalFactor("RM", ["A", "B"]), ...numeric(2)], "quadratic"), 9 + 4);
  });

  test("the Run tab counts the runs, then the results in", () => {
    assert.equal(runBadge([]), "");
    assert.equal(runBadge([null, null]), "2 runs");
    assert.equal(runBadge([1, null, 3]), "2 of 3");
  });
});

describe("limits on the settings", () => {
  const names = ["T", "P", "F"];

  test("a limit's key names each factor by its place, so a rename leaves it and an edit changes it", () => {
    const typed = "T + 25*P <= 250";
    assert.equal(positional(typed, names), "#0+25*#1<=250");
    const renamed = renameLimit(typed, { T: "Temp" });
    assert.equal(positional(renamed, ["Temp", "P", "F"]), positional(typed, names));
    assert.notEqual(positional("T + 25*P <= 240", names), positional(typed, names));
    assert.notEqual(positional(typed, ["P", "T", "F"]), positional(typed, names), "the factors' order is part of it");
  });

  test("the key reads spaces and the signs a phone types as the canonical text does", () => {
    assert.equal(positional("T+25·P ≤ 250", names), positional("T + 25 * P <= 250", names));
    assert.equal(positional("T^2 − P ≥ 1", names), positional("T ** 2 - P >= 1", names));
  });

  test("a function's name, a number's exponent and a longer name are not taken for a factor", () => {
    assert.equal(positional("sqrt(T) + 1e5*F + T1 <= 3", ["T", "F", "T1", "e5"]), "sqrt(#0)+1e5*#1+#2<=3");
    assert.equal(positional("log(F) <= 2", ["log", "F"]), "log(#1)<=2");
  });

  test("renaming swaps two names at once, and keeps the spacing and the functions as typed", () => {
    assert.equal(renameLimit("T + 25*P <= sqrt(T)", { T: "P", P: "T" }), "P + 25*T <= sqrt(P)");
    assert.equal(renameLimit("Tank_T  <=  T", { T: "Temp" }), "Tank_T  <=  Temp");
    assert.equal(renameLimit("exp(exp) <= 3", { exp: "E" }), "exp(E) <= 3", "a factor may share a function's name");
  });

  test("a bound box rebuilds the limit from its left side", () => {
    assert.equal(withBounds("T + 25 * P", null, 240), "T + 25 * P <= 240");
    assert.equal(withBounds("-T + 20 * P", -140, null), "-T + 20 * P >= -140");
    assert.equal(withBounds("3 * T + 5 * P", 400, 600), "400 <= 3 * T + 5 * P <= 600");
  });

  test("a name tapped in is set apart from a name or number beside it, and the caret goes after it", () => {
    assert.deepEqual(insertAt("T+", 2, 2, "P"), { text: "T+P", caret: 3 });
    assert.deepEqual(insertAt("T", 1, 1, "<="), { text: "T <=", caret: 4 });
    assert.deepEqual(insertAt("T + P <= 3", 4, 5, "F"), { text: "T + F <= 3", caret: 5 });
    assert.deepEqual(insertAt("", 0, 0, "T"), { text: "T", caret: 1 });
  });

  test("a share is never shown as 0% or 100% when it is not", () => {
    assert.deepEqual([0, 0.0004, 0.004, 0.126953125, 0.997, 0.9995, 1].map(fractionText), [
      "none",
      "less than 0.1%",
      "0.4%",
      "13%",
      "99.7%",
      "more than 99.9%",
      "100%",
    ]);
  });

  test("a share and what it leaves sum to 100%, an exact half included", () => {
    assert.deepEqual([0.125, 0.875, 0.375, 0.625].map(fractionText), ["12%", "88%", "38%", "62%"]);
    for (let k = 1; k < 2000; k += 1) {
      const [share, left] = [k / 2000, 1 - k / 2000].map(fractionText);
      const sum = [share, left].map((text) => Number(text.replace("%", ""))).reduce((a, b) => a + b);
      if (!share.includes("than")) assert.equal(Math.round(sum * 10) / 10, 100, `${share} and ${left}`);
    }
  });

  const probes = { center: 8 };

  test("what a limit rules out: its fraction of the ranges, and the corners", () => {
    assert.equal(
      limitEffect({ removed: 0.127, removes: [6, 7], redundant: null }, probes),
      "Rules out 13% of your ranges: 2 of the 8 corners.",
    );
    assert.equal(
      limitEffect({ removed: 0.68, removes: [2, 3, 8], redundant: null }, probes),
      "Rules out 68% of your ranges: 2 of the 8 corners, and their center.",
    );
    assert.equal(limitEffect({ removed: 0.04, removes: [], redundant: null }, probes), "Rules out 4% of your ranges: none of the 8 corners.");
    assert.equal(limitEffect({ removed: 0.1, removes: null, redundant: null }, null), "Rules out 10% of your ranges.");
  });

  test("a limit that rules out nothing says so, and one that cannot be read says nothing here", () => {
    assert.equal(limitEffect({ removed: 0, removes: [], redundant: "alone" }, probes), "Rules out nothing within your ranges.");
    assert.equal(limitEffect({ removed: 0.05, removes: [7], redundant: "others" }, probes), "Rules out nothing the other limits do not.");
    assert.equal(limitEffect({ expression: "T +", problem: "The limit 'T +' cannot be read." }, probes), "");
  });
  test("a mixture's limit is told over the blends its bounds allow", () => {
    assert.equal(limitEffect({ removed: 0.64, removes: null, redundant: null }, null, true), "Rules out 64% of the blends your bounds allow.");
    assert.equal(limitEffect({ removed: 0, removes: null, redundant: "alone" }, null, true), "Rules out no blend your bounds allow.");
  });

  test("a limit that rules out corners never rules out none, however thin a part the sample sees", () => {
    // T * F <= 3990 cuts about 0.003% off the corners where T and F are high: too little for the fixed sample.
    assert.equal(
      limitEffect({ removed: 0, removes: [5, 7], redundant: null }, probes),
      "Rules out less than 0.1% of your ranges: 2 of the 8 corners.",
    );
  });

  const factors = [
    { name: "T", low: 150, high: 200, units: "degC" },
    { name: "P", low: 1, high: 3, units: "bar" },
  ];
  const reply = (change) => ({
    constraints: [{ expression: "T + 25 * P <= 215" }],
    kept: 0.31689453125,
    empty: false,
    center_allowed: true,
    bounds: [],
    refusal: null,
    ...change,
  });

  test("what all the limits leave: the share, the center, and each range narrowed, in its units", () => {
    const said = limitsSummary(
      reply({
        center_allowed: false,
        bounds: [
          { name: "T", low: null, high: 190 },
          { name: "P", low: 1.25, high: 2.6 },
        ],
      }),
      factors,
    ).map((s) => s.text);
    const blends = limitsSummary(reply({ mixture: true, bounds: [{ name: "T", low: null, high: 0.4 }] }), [{ name: "T" }]);
    assert.deepEqual(
      blends.map((s) => s.text),
      ["The limits leave 32% of the blends your bounds allow to make.", "So T never goes above 0.4."],
    );
    assert.deepEqual(said, [
      "The limits leave 32% of your ranges to run.",
      "The center of the ranges cannot be run.",
      "So T never goes above 190 degC.",
      "So P stays between 1.25 and 2.6 bar.",
    ]);
    const below = limitsSummary(reply({ bounds: [{ name: "T", low: 155.55555, high: null }] }), factors);
    assert.equal(below.at(-1).text, "So T never goes below 155.6 degC.");
  });

  test("a limit for one level is written as Python reads it, and said in words", () => {
    assert.equal(levelLimit("RM", "A", "conc", "most", 1.5), "not (RM == 'A' and conc > 1.5)");
    assert.equal(levelLimit("RM", "B", "conc", "least", 2), "not (RM == 'B' and conc < 2)");
    assert.equal(levelLimit("Lot", "it's", "T", "most", 3), "not (Lot == 'it\\'s' and T > 3)", "a quote in a label is escaped");
    const held = { when: { RM: "A" }, at_levels: "conc <= 1.5", holds: "conc <= 1.5", removed: 0.25, removes: [1, 2], redundant: null };
    assert.equal(limitEffect(held, { center: 4 }), "When RM is A: conc <= 1.5. Rules out 25% of your ranges: 2 of the 4 corners.");
    const elsewhere = { ...held, holds: null, removed: 0, removes: [] };
    assert.equal(limitEffect(elsewhere, { center: 4 }), "When RM is A: conc <= 1.5. It rules out nothing at the levels shown.");
    const never = { when: { RM: "A", Line: "2" }, at_levels: null, holds: null, removed: 0 };
    assert.equal(limitEffect(never, null), "Never run when RM is A and Line is 2.");
  });

  test("a refusal comes first, as an error, and nothing left says only that", () => {
    const refusal = "A limit on T alone narrows its range: set its low and high to the settings you can run.";
    assert.deepEqual(limitsSummary(reply({ refusal }), factors)[0], { text: refusal, error: true });
    const problem = "The limit 'Z <= 3' names Z, which is not one of your factors: T and P.";
    const own = reply({ constraints: [{ expression: "Z <= 3", problem }, { expression: "T <= 190" }], refusal: problem });
    assert.deepEqual(limitsSummary(own, factors)[0], { text: "The limits leave 32% of your ranges to run.", error: false }, "said under the limit, not twice");
    const empty = limitsSummary(reply({ empty: true, kept: 0, refusal: "No setting in your ranges meets every limit." }), factors);
    assert.deepEqual(empty, [{ text: "No setting in your ranges meets every limit.", error: true }]);
    assert.deepEqual(limitsSummary(reply({ constraints: [] }), factors), []);
  });

  test("what the limits leave is never all while one rules something out, nor none while a setting can be run", () => {
    const leave = (change) => limitsSummary(reply(change), factors)[0].text;
    const sliver = [{ expression: "T * F <= 3990", redundant: null }];
    assert.equal(leave({ constraints: sliver, kept: 1 }), "The limits leave more than 99.9% of your ranges to run.");
    const nothing = [{ expression: "T <= 200", redundant: "alone" }];
    assert.equal(leave({ constraints: nothing, kept: 1 }), "The limits leave 100% of your ranges to run.");
    assert.equal(leave({ kept: 0 }), "The limits leave less than 0.1% of your ranges to run.");
  });
});

describe("the table of corners", () => {
  const factors = [
    { name: "T", low: 150, high: 200, units: "degC" },
    { name: "P", low: 1, high: 3, units: "bar" },
    { name: "F", low: 10, high: 20, units: "" },
  ];
  const columns = ["T", "P", "F"];
  const rows = [
    [150, 1, 10],
    [150, 1, 20],
    [150, 3, 10],
    [150, 3, 20],
    [200, 1, 10],
    [200, 1, 20],
    [200, 3, 10],
    [200, 3, 20],
  ];

  test("a setting is named factor by factor, in its units, as a screen reader says it", () => {
    assert.equal(settingLabel([200, 3, 20], columns, factors), "T 200 degC, P 3 bar, F 20");
    assert.equal(settingLabel([175, 2.0000001, 15], columns, factors), "T 175 degC, P 2 bar, F 15");
  });

  test("the filters leave the corners at the ends asked for", () => {
    assert.deepEqual(filterCorners(rows, columns, factors, { T: "high" }), [4, 5, 6, 7]);
    assert.deepEqual(filterCorners(rows, columns, factors, { T: "high", F: "low" }), [4, 6]);
    assert.deepEqual(filterCorners(rows, columns, factors, {}), [0, 1, 2, 3, 4, 5, 6, 7]);
  });

  test("a cut is asked from the corner's end of the factor", () => {
    assert.equal(cutWords({ name: "T", at: 200, cut: 175 }, factors[0]), "can go up to");
    assert.equal(cutWords({ name: "T", at: 150, cut: 175 }, factors[0]), "must be at least");
  });

  test("a proposal flags the corners it rules out that were not marked, unless a limit rules them out already", () => {
    const ruledOutBy = [[], [], [], [], [], [], [], [0], []];
    assert.deepEqual(alsoRuledOut({ removes: [5, 6, 7] }, [6], ruledOutBy), [5]);
    assert.deepEqual(alsoRuledOut({ problem: "no cut" }, [6], ruledOutBy), []);
  });

  test("corners are named one by one, or by the face of the ranges they make up", () => {
    const probes = { columns, rows: [...rows, [175, 2, 15]], center: 8 };
    const words = (marked) => cornersWords(marked, probes, factors);
    assert.equal(words([7]), "the corner T 200 degC, P 3 bar, F 20");
    assert.equal(words([6, 7]), "the 2 corners where T is 200 degC and P is 3 bar");
    assert.equal(words([4, 5, 6, 7, 8]), "the 4 corners where T is 200 degC, and the center of the ranges");
    assert.equal(words([0, 1, 2, 3, 4, 5, 6, 7]), "every corner");
    assert.equal(words([8]), "the center of the ranges");
    assert.equal(
      words([3, 6, 7]),
      "the 3 corners (T 150 degC, P 3 bar, F 20; T 200 degC, P 3 bar, F 10; T 200 degC, P 3 bar, F 20)",
      "three corners that are not a face are named one by one",
    );
    assert.equal(words([0, 3, 5, 6]), "the 4 corners (T 150 degC, P 1 bar, F 10; T 150 degC, P 3 bar, F 20; and 2 more)");
    assert.equal(words([0, 7]), "the 2 corners (T 150 degC, P 1 bar, F 10; T 200 degC, P 3 bar, F 20)");
  });
});

describe("several responses", () => {
  const YIELD = { name: "Yield", label: "Yield", units: "%", goal: "maximize", typical: 62 };
  const COST = { name: "Cost", label: "Cost", units: "$/kg", goal: "minimize" };
  const PURITY = { name: "Purity", label: "Purity", units: "%", goal: "target", target: 99 };

  test("a study made before measures the one response it names, described as it was", () => {
    const old = { response: "Yield", response_info: { label: "Yield", units: "%" } };
    assert.deepEqual(responsesOf(old), [{ name: "Yield", label: "Yield", units: "%" }]);
    assert.deepEqual(responsesOf({ response: "y" }), [{ name: "y" }]);
    assert.deepEqual(responsesOf({ response: "Yield", responses: [YIELD, COST] }), [YIELD, COST]);
  });

  test("one response is stored as before, several as a list beside the first", () => {
    const { name: _, ...info } = YIELD;
    assert.deepEqual(storedResponses([YIELD]), { response: "Yield", response_info: info });
    assert.deepEqual(storedResponses([{ name: "y" }]), { response: "y" }, "no description, none kept");
    assert.deepEqual(storedResponses([YIELD, COST]), { response: "Yield", response_info: info, responses: [YIELD, COST] });
  });

  test("a specification takes new responses, and loses the list when one is left", () => {
    const spec = { design_type: "ccd", response: "Yield", response_info: { label: "Yield" }, responses: [YIELD, COST], model: "quadratic" };
    const one = withResponses(spec, [{ name: "Yield", label: "Yield", units: "%" }]);
    assert.deepEqual(one, { design_type: "ccd", model: "quadratic", response: "Yield", response_info: { label: "Yield", units: "%" } });
    assert.deepEqual(withResponses(one, [YIELD, COST, PURITY]).responses, [YIELD, COST, PURITY]);
  });

  test("the most responses a study measures", () => {
    assert.equal(MAX_RESPONSES, 5);
  });

  test("a run is complete when every response has its result", () => {
    const results = { Yield: [60, null, 61, 62], Cost: [9, 8, null, 7] };
    assert.deepEqual(completeRuns(results, ["Yield", "Cost"]), [true, false, false, true]);
    assert.deepEqual(completeRuns(results, ["Yield"]), [true, false, true, true]);
    assert.deepEqual(partialRuns(results, ["Yield", "Cost"]), [1, 2], "runs with some of their results");
    assert.deepEqual(partialRuns({ Yield: [null, 1], Cost: [null, 2] }, ["Yield", "Cost"]), [], "a run with none is to do");
    assert.equal(anyResult({ Yield: [null], Cost: [null] }), false);
    assert.equal(anyResult({ Yield: [null], Cost: [0] }), true, "a result of 0 is a result");
  });

  test("the results go to Python as a study of one response sends them, the others beside", () => {
    const results = { Yield: [60, 61], Cost: [9, null] };
    assert.deepEqual(splitResults(["Yield"], results), { responses: [60, 61] });
    assert.deepEqual(splitResults(["Yield", "Cost"], results), { responses: [60, 61], more_responses: { Cost: [9, null] } });
    const marks = { Yield: ["entered", "simulated"], Cost: ["entered", null] };
    assert.deepEqual(splitResults(["Yield", "Cost"], marks, "sources"), {
      sources: ["entered", "simulated"],
      more_sources: { Cost: ["entered", null] },
    });
    assert.deepEqual(joinResults(["Yield", "Cost"], [60, 61], { Cost: [9, null] }), results);
    assert.deepEqual(joinResults(["Yield", "Cost"], [60, 61]), { Yield: [60, 61], Cost: [null, null] }, "no results yet");
  });

  test("a study's title names its responses", () => {
    assert.equal(responsesTitle([YIELD]), "Yield [%], maximize");
    assert.equal(responsesTitle([YIELD, COST, PURITY]), "Yield, Cost and Purity");
    assert.equal(responsesTitle([YIELD, { name: "Cost_2" }]), "Yield and Cost_2", "a response not described, by its column");
  });

  test("two responses cannot share a name, whatever its case", () => {
    assert.deepEqual(responseLabelProblems(["Yield", "Cost", "Purity"]), []);
    assert.deepEqual(responseLabelProblems(["Yield", "", "  "]), [], "blank rows are no responses yet");
    assert.deepEqual(responseLabelProblems(["Yield", "Cost", "cost"]), ["cost: two responses cannot share a name."]);
    assert.deepEqual(responseLabelProblems(["Cost", "Cost", "Cost"]), ["Cost: two responses cannot share a name."], "said once");
  });

  test("each response's column is named from its words, unlike the factors and the responses before it", () => {
    assert.deepEqual(responseColumns(["Yield", "Cost [$/kg]", "Purity"], ["T", "P"]), ["Yield", "Cost_kg", "Purity"]);
    assert.deepEqual(responseColumns(["Yield", "yield", "Yield"], ["T"]), ["Yield", "yield", "Yield_2"]);
    assert.deepEqual(responseColumns(["", ""], ["T"]), ["y", "y_2"]);
    assert.deepEqual(responseColumns(["T", "Block"], ["T"]), ["T_2", "Block_2"]);
  });

  test("a response on the run sheet keeps its column, which no new one takes", () => {
    const kept = ["Yield", undefined, "Cost"];
    assert.deepEqual(responseColumns(["Yield of A", "Cost", "Costs"], ["T"], kept), ["Yield", "Cost_2", "Cost"]);
  });

  test("Learn says how a run with some of its results is fitted", () => {
    assert.equal(
      partialSentence([3], "Cost", 14),
      "Run 3 has some of its results, not all. Each response is fitted to the runs that have its result: Cost to 14.",
    );
    assert.equal(
      partialSentence([3, 7, 9], "Yield", 12),
      "Runs 3, 7 and 9 have some of their results, not all. Each response is fitted to the runs that have its result: Yield to 12.",
    );
  });
});

describe("a mixture's components", () => {
  test("the mixture designs, and no other, read the factors as a blend's components", () => {
    assert.deepEqual(MIXTURES.filter(isMixture), MIXTURES);
    assert.equal(isMixture("box_behnken"), false);
    assert.equal(isMixture(undefined), false);
  });

  test("a recipe starts with the mixture design that fits what is typed", () => {
    // Nothing typed, or bounds left blank: every blend is allowed, which the lattice covers.
    assert.equal(recipeDesign([]), "simplex_lattice");
    assert.equal(recipeDesign([[null, null], [null, null], [0, 1]]), "simplex_lattice");
    // A bound on a part: the corners of the blends the bounds allow.
    assert.equal(recipeDesign([[0.2, 0.6], [null, null], [null, 0.4]]), "extreme_vertices");
    // Limits on the blends cut the simplex, and only the design that keeps to them is offered with limits.
    assert.equal(recipeDesign([[null, null], [null, null], [0, 1]], true), "extreme_vertices");
    assert.equal(recipeDesign([[0.2, 0.6], [0.2, 0.6], [40, 80]], true), "mixture_process");
    // A range that is no proportion is a setting of the process, such as a temperature.
    assert.equal(recipeDesign([[0.2, 0.6], [0.2, 0.6], [40, 80]]), "mixture_process");
    assert.equal(recipeDesign([[null, null], [-1, null]]), "mixture_process");
    assert.ok([[], [[0.2, 0.6]], [[40, 80]]].every((typed) => isMixture(recipeDesign(typed))));
  });

  test("a blank bound is 0 for the lower proportion and 1 for the upper; anything else is read as a level", () => {
    assert.equal(proportionValue("", 0), 0);
    assert.equal(proportionValue("  ", 1), 1);
    assert.equal(proportionValue("0.25", 0), 0.25);
    assert.equal(proportionValue("most", 1), "most");
  });

  test("each component's bounds are proportions, the lower below the upper", () => {
    assert.equal(componentProblem({ name: "A", low: "", high: "" }), "");
    assert.equal(componentProblem({ name: "A", low: "0.1", high: "0.6" }), "");
    assert.match(componentProblem({ name: "A", low: "", high: "most" }), /^A: enter its lower and upper proportions as numbers/);
    assert.match(componentProblem({ name: "T", low: "150", high: "200" }), /^T runs from 150 to 200, which is no proportion/);
    // A process variable has a design of its own: a mixture names it, and that design's rows have a switch for it.
    const named = componentProblem({ name: "T", low: "150", high: "200" }, { design: "Mixture with process variables (optimal)" });
    assert.match(named, /lies between 0 and 1, so 20% is entered as 0\.2\. For a process variable, such as a temperature, choose the design 'Mixture with process variables \(optimal\)' and mark T as one\.$/);
    const marked = componentProblem({ name: "T", low: "150", high: "200" }, { process: true });
    assert.match(marked, /lies between 0 and 1, so 20% is entered as 0\.2\. If T is no part of the blend, mark it as a process variable\.$/);
    assert.equal(componentProblem({ name: "A", low: "0.6", high: "0.4" }), "A: its lower proportion must be below its upper proportion.");
    assert.match(componentProblem({ name: "", low: "inf", high: "" }), /^A component without a name:/);
  });

  test("a mixture with process variables has two components or more and a process variable or more", () => {
    const label = "Mixture with process variables (optimal)";
    const components = ["A", "B", "C"].map((name) => ({ name, low: 0, high: 1 }));
    const thickness = { name: "Thickness", low: 40, high: 80, process: true };
    assert.equal(withProcess(BLEND_PROCESS), true);
    assert.equal(withProcess("extreme_vertices"), false);
    assert.equal(mixtureProblem([...components, thickness], BLEND_PROCESS, label), "", "bounds or none: an optimal design takes both");
    assert.equal(mixtureProblem([{ ...components[0], low: 0.2 }, ...components.slice(1), thickness], BLEND_PROCESS, label), "");
    assert.equal(
      mixtureProblem(components, BLEND_PROCESS, label),
      `The ${label} design takes 2 components or more and 1 process variable or more, 8 factors at most; you have 3 components and 0 process variables.`,
    );
    assert.match(mixtureProblem([components[0], thickness], BLEND_PROCESS, label), /you have 1 component and 1 process variable\.$/);
    // The sums are of the components alone: a process variable's range is no part of the blend.
    const tight = components.map((c) => ({ ...c, low: 0.4 }));
    assert.match(mixtureProblem([...tight, thickness], BLEND_PROCESS, label), /^The lower proportions sum to 1\.2,/);
  });

  test("the model of a mixture with process variables has the blending terms, each crossed with or added to", () => {
    assert.equal(blendProcessTerms(3, 1, "scheffe_quadratic", "crossed"), 12);
    assert.equal(blendProcessTerms(3, 1, "scheffe_quadratic", "added"), 7);
    assert.equal(blendProcessTerms(3, 2, "scheffe_linear", "crossed"), 9);
    assert.equal(blendProcessTerms(2, 1, "scheffe_linear", "added"), 3);
  });

  test("together, the bounds leave more than one blend, and suit the design type", () => {
    const blank = ["A", "B", "C"].map((name) => ({ name, low: 0, high: 1 }));
    const bounded = [{ ...blank[0], low: 0.2 }, blank[1], { ...blank[2], high: 0.5 }];
    assert.deepEqual(boundedComponents(bounded), ["A", "C"]);
    assert.equal(mixtureProblem(blank, "simplex_lattice", "Simplex lattice (mixture)"), "");
    assert.equal(mixtureProblem(bounded, "extreme_vertices", "Extreme vertices"), "");
    assert.match(mixtureProblem(bounded, "simplex_lattice", "Simplex lattice (mixture)"), /A and C have bounds: choose extreme vertices/);
    assert.match(mixtureProblem(blank, "extreme_vertices", "Extreme vertices"), /^Extreme vertices are for a mixture with bounds/);
    assert.equal(mixtureProblem(blank, "extreme_vertices", "Extreme vertices", 6, true), "", "a limit stands in for a bound");
    const heavy = blank.map((f) => ({ ...f, low: 0.4 }));
    assert.match(mixtureProblem(heavy, "extreme_vertices", ""), /^The lower proportions sum to 1.2, and must sum to less than 1/);
    const light = blank.map((f) => ({ ...f, high: 1 / 3 }));
    assert.match(mixtureProblem(light, "extreme_vertices", ""), /^The upper proportions sum to 1, and must sum to more than 1/);
  });
});

describe("results pasted from a spreadsheet", () => {
  // Five runs, listed as made but sorted on the sheet by their Std order: row 0 is run 3, row 1 run 1, and so on.
  const sheet = {
    runs: [3, 1, 5, 2, 4],
    order: [1, 3, 0, 4, 2],
    names: ["y", "cost"],
    labels: { y: "Yield", cost: "Cost" },
  };
  const paste = (text, at = { index: 1, name: "y" }) => placePasted(pastedCells(text), sheet, at);
  const of = (placed) => placed.values.map(({ index, name, value }) => `${name}[${index}]=${value}`);

  test("a block is a line a row and a tab between cells, as a spreadsheet copies it", () => {
    assert.deepEqual(pastedCells("1\t2\r\n3\t 4 \n\n"), [["1", "2"], ["3", "4"]]);
  });

  test("a cell reads as a number however a spreadsheet writes it, a blank as none", () => {
    assert.deepEqual(["2.5", "2,5", " 1 234,5 ", "\u22121.5", "1e3", "", "n/a", "1,234.5", "1,2,3"].map(pastedNumber), [
      2.5, 2.5, 1234.5, -1.5, 1000, null, undefined, undefined, undefined,
    ]);
  });

  test("a column goes in place, down the sheet as it is shown, from the box pasted into", () => {
    const placed = paste("61.2\n62,5\n63");
    assert.deepEqual(of(placed), ["y[1]=61.2", "y[3]=62.5", "y[0]=63"]);
    assert.equal(placed.said, "Pasted 3 results of Yield, down the run sheet from run 1.");
  });

  test("two columns go across the responses from the one pasted into, and a blank cell leaves a result as it is", () => {
    assert.deepEqual(of(paste("61\t9\n\t8")), ["y[1]=61", "cost[1]=9", "cost[3]=8"]);
  });

  test("a first column of run numbers matches each line to its run, whatever the order", () => {
    const placed = paste("5\t70\n2\t71");
    assert.deepEqual(of(placed), ["y[2]=70", "y[3]=71"]);
    assert.equal(placed.said, "Pasted 2 results of Yield, matched to the runs by the run numbers in the first column.");
  });

  test("headings name the columns: Run order matches the runs, a response's name or column its results", () => {
    const placed = paste("Std order\tRun order\tT\tCost [$/kg]\tYield [%]\n1\t4\t150\t9.5\t60\n2\t1\t200\t8.5\t65");
    assert.deepEqual(of(placed), ["cost[4]=9.5", "y[4]=60", "cost[1]=8.5", "y[1]=65"]);
    assert.equal(placed.said, "Pasted 4 results of Yield and Cost, matched to the runs by the Run order column.");
    assert.deepEqual(of(paste("y\n50\n51", { index: 0, name: "cost" })), ["y[0]=50", "y[4]=51"], "no Run order: in place");
  });

  test("a block that does not fit is refused whole, saying where", () => {
    assert.equal(
      paste("1\n2\n3\n4\n5\n6").problem,
      "You pasted 6 lines, and the run sheet shows 5 runs from the one pasted into down. Nothing was pasted.",
    );
    assert.equal(
      paste("61\t2\t3").problem,
      "You pasted 3 columns of results, and the run sheet has 2 from Yield on. Nothing was pasted.",
    );
    assert.equal(
      paste("1\t60\t9\t2").problem,
      "You pasted 3 columns of results, and the run sheet has 2 from Yield on. Nothing was pasted.",
      "after a first column of run numbers",
    );
    assert.equal(paste("Run\tYield\n9\t60").problem, "Line 2 of what you pasted is for run 9, which the run sheet does not have. Nothing was pasted.");
    assert.equal(paste("Run\tYield\n2\t60\n2\t61").problem, "Line 3 of what you pasted is for run 2 again. Nothing was pasted.");
    assert.equal(paste("60\nabout 61").problem, 'Line 2 of what you pasted holds "about 61", which is not a number. Nothing was pasted.');
    assert.equal(
      paste("Temperature\tPressure\n1\t2").problem,
      "No heading of what you pasted names a response of the run sheet: Yield and Cost. Nothing was pasted.",
    );
  });

  test("run numbers that are not all on the sheet read as results instead", () => {
    assert.deepEqual(of(paste("7\t1\n8\t2")), ["y[1]=7", "cost[1]=1", "y[3]=8", "cost[3]=2"]);
  });

  test("a block of blanks pastes nothing, and says so", () => {
    assert.deepEqual(paste("\t\n\t"), { values: [], said: "Nothing to paste: every cell was blank." });
    assert.deepEqual(paste(""), { values: [], said: "Nothing to paste: every cell was blank." });
  });
});

describe("a result of each kind, typed or pasted", () => {
  const single = { kind: "pass_fail", trials: 1 };
  const twenty = { kind: "pass_fail", trials: 20 };
  const count = { kind: "count", units: "defects" };
  const read = (info) => (text) => {
    const { value, problem } = readResult(text, info);
    return problem ?? value;
  };

  test("a pass and fail result of one unit is pass or fail, or 1 or 0, in any case", () => {
    assert.deepEqual([" Pass ", "FAIL", "1", "0", "", "2", "yes", "1 of 1"].map(read(single)), [
      1, 0, 1, 0, null, "takes pass or fail, or 1 or 0", "takes pass or fail, or 1 or 0", 1,
    ]);
    assert.equal(readResult("pass", {}).problem, "takes a number", "a measured amount takes no words");
  });

  test("a pass and fail result of many units is how many passed, alone or out of the number tested", () => {
    const why = "takes how many of the 20 units tested passed, from 0 to 20";
    assert.deepEqual(["18", "18 of 20", "18/20", "0", "20", "21", "18 of 25", "17.5", "pass", "-1"].map(read(twenty)), [
      18, 18, 18, 0, 20, why, why, why, why, why,
    ]);
    // Commas mark thousands, as the column's heading writes the number tested ("of 100,000"): never a decimal point.
    assert.deepEqual(["99,000", "99,000 of 100,000", "100,000/100,000"].map(read({ kind: "pass_fail", trials: 100000 })), [99000, 99000, 100000]);
  });

  test("a count is a whole number of 0 or more, however a spreadsheet writes it", () => {
    const why = "takes a whole number of 0 or more";
    assert.deepEqual(["4", "1 234", "12,000", "0", "2,5", "-3", "3 of 4", "fail"].map(read(count)), [4, 1234, 12000, 0, why, why, why, why]);
  });

  test("the run sheet shows a result of one unit as pass or fail, and says what a column counts", () => {
    assert.deepEqual([1, 0, null].map((v) => shownResult(v, single)), ["pass", "fail", ""]);
    assert.deepEqual([18, 0].map((v) => shownResult(v, twenty)), ["18", "0"]);
    assert.equal(shownResult(2.5, single), "2.5", "a result that does not fit is shown as it is, to be put right");
    assert.deepEqual([single, twenty, { ...twenty, trials: 1500 }, count, {}].map(resultUnits), ["pass or fail", "of 20", "of 1,500", "defects", ""]);
  });

  test("a paste reads each column as its response's kind, and refuses a cell that does not fit, naming it", () => {
    const sheet = { runs: [1, 2, 3], order: [0, 1, 2], names: ["ok", "n"], labels: { ok: "Passed", n: "Defects" }, infos: { ok: single, n: count } };
    const placed = placePasted(pastedCells("pass\t3\nfail\t0\nPASS\t"), sheet, { index: 0, name: "ok" });
    assert.deepEqual(placed.values.map(({ index, name, value }) => `${name}[${index}]=${value}`), ["ok[0]=1", "n[0]=3", "ok[1]=0", "n[1]=0", "ok[2]=1"]);
    assert.equal(
      placePasted(pastedCells("pass\t2.5"), sheet, { index: 0, name: "ok" }).problem,
      'Line 1 of what you pasted holds "2.5": Defects takes a whole number of 0 or more. Nothing was pasted.',
    );
    const headed = placePasted(pastedCells("Run order\tPassed\n2\tfail"), sheet, { index: 0, name: "ok" });
    assert.deepEqual(headed.values, [{ index: 1, name: "ok", value: 0 }], "a heading row is still read as headings");
  });
});

describe("the numbers a catalog study's source prints", () => {
  const result = {
    summary: { r_squared: 0.9861, df_residual: 4 },
    anova: [
      { source: "A", df: 1, sum_sq: 253.125, F: 61.7 },
      { source: "B:A", df: 1, sum_sq: 21.125, F: 5.15 },
      { source: "Block", df: 1, sum_sq: 2, F: 0.49 },
    ],
    coefficients: [
      { label: "Intercept", coefficient: 74.375, std_error: 0.7, p_value: 0.001, ci_low: 72.4, ci_high: 76.3 },
      { label: "A", coefficient: 5.625, std_error: 0.7, t_value: 8.0, p_value: 0.0013, ci_low: 3.68, ci_high: 7.57 },
      { label: "A·B", coefficient: 1.625, std_error: 0.7, t_value: 2.3, p_value: 0.08, ci_low: -0.3, ci_high: 3.6 },
      { label: "A²", coefficient: -2.5, std_error: 0.9, p_value: 0.05, ci_low: -5, ci_high: 0 },
      { label: "diet[A]", coefficient: 1.5, std_error: 0.4, p_value: 0.01, ci_low: 0.4, ci_high: 2.6 },
      { label: "diet[B]", coefficient: -0.5, std_error: 0.4, p_value: 0.3, ci_low: -1.6, ci_high: 0.6 },
    ],
    comparison: {
      levels: [{ level: "A", mean: 61 }, { level: "B", mean: 66 }],
      several: {
        control: "A",
        pairs: [{ from: "A", to: "B", estimate: 5, ci_low: 1, ci_high: 9, p_value: 0.02 }],
        versus: [{ level: "B", estimate: 5, ci_low: 2, ci_high: 8, p_value: 0.01 }],
      },
    },
  };
  const coefficient = (rows, field, sign = 1, times = 1) => ({ table: "coefficients", rows, field, sign, times });

  test("a part of a term is keyed as the build keys it", () => {
    assert.deepEqual(["A²", "I(A ** 2)", "C(diet, Sum)", "B", "températ²"].map(termPart), ["A^2", "A^2", "diet", "B", "températ^2"]);
  });

  test("an effect is twice its coefficient, and a factor coded high to low turns its sign and its interval over", () => {
    assert.equal(printedValue(result, coefficient([[["A"], 1]], "coefficient", 1, 2), 8), 11.25);
    assert.equal(printedValue(result, coefficient([[["A"], 1]], "coefficient", -1, 2), 8), -11.25);
    assert.equal(printedValue(result, coefficient([[["A"], 1]], "ci_high", -1), 8), -7.57, "the source's low end: the page's high, turned");
    assert.equal(printedValue(result, coefficient([[["A"], 1]], "std_error"), 8), 0.7);
    assert.equal(printedValue(result, coefficient([[["B", "A"], 1]], "t_value"), 8), 2.3, "B·A is the page's A·B");
    assert.equal(printedValue(result, coefficient([[["A^2"], 1]], "coefficient"), 8), -2.5);
  });

  test("the last level of a factor is minus the sum of the others, and a two-level factor's low level is minus its high", () => {
    const last = coefficient([[["diet[A]"], -1], [["diet[B]"], -1]], "coefficient");
    assert.equal(printedValue(result, last, 8), -1);
    assert.equal(printedValue(result, { ...last, field: "std_error" }, 8), null, "a sum has no row of its own");
    assert.equal(printedValue(result, coefficient([[["A"], -1]], "ci_low"), 8), -7.57, "the low level's low end: the high's high, turned");
    assert.equal(printedValue(result, coefficient([[["C"], 1]], "coefficient"), 8), null, "no such row");
  });

  test("an ANOVA row is found whatever the order of its parts, and the fit, the total and the blocks are read too", () => {
    assert.equal(printedValue(result, { table: "anova", source: ["A", "B"], field: "sum_sq" }, 8), 21.125);
    assert.equal(printedValue(result, { table: "anova", source: ["Block"], field: "F" }, 8), 0.49);
    assert.equal(printedValue(result, { table: "summary", field: "r_squared" }, 8), 0.9861);
    assert.equal(printedValue(result, { table: "total_df" }, 8), 7);
    assert.equal(printedValue(result, { table: "summary", field: "f_statistic" }, 8), null);
  });

  test("a pair of levels compared is read from Tukey's or Dunnett's, in the order the source subtracts them", () => {
    const pair = { table: "comparison", method: "tukey", head: "pairs", a: "A", b: "B", key: "difference" };
    assert.equal(printedValue(result, pair, 8), -5);
    assert.equal(printedValue(result, { ...pair, a: "B", b: "A", key: "ci_low" }, 8), 1);
    assert.equal(printedValue(result, { ...pair, method: "dunnett", a: "B", b: "A", key: "half_width" }, 8), 3);
    assert.equal(printedValue(result, { ...pair, method: "dunnett", a: "A", b: "B" }, 8), null, "B is not the control");
    assert.equal(printedValue(result, { table: "comparison", method: "tukey", head: "by_level", a: "B", b: "", key: "mean" }, 8), 66);
  });

  test("a number agrees to within the printed rounding, or beyond a printed bound", () => {
    assert.equal(printedAgrees(-205.19375, { target: -205.2, bound: null, allowed: 0.05 }), true);
    assert.equal(printedAgrees(-205.3, { target: -205.2, bound: null, allowed: 0.05 }), false);
    assert.equal(printedAgrees(0.00002, { target: 0.0001, bound: "<", allowed: 0.00005 }), true);
    assert.equal(printedAgrees(0.2, { target: 0.0001, bound: "<", allowed: 0.00005 }), false);
  });

  test("the page's number is written as the printed one, a digit more", () => {
    assert.equal(printedLike(-205.19375, "-205.2"), "-205.19");
    assert.equal(printedLike(11.25, "11.25"), "11.250");
    assert.equal(printedLike(125432100, "1.25E+08"), "1.254e+8");
    assert.equal(printedLike(0.0000213, "<0.0001"), "0.0000213");
  });

  test("a model is one key whatever the order of its terms, and reads as the page labels it", () => {
    assert.equal(modelKey([["B"], ["A"], ["B", "A"]]), modelKey([["A"], ["A", "B"], ["B"]]));
    assert.notEqual(modelKey([["A"], ["B"]]), modelKey([["A"], ["B"], ["A", "B"]]));
    assert.equal(modelTermsWords([["A"], ["B"], ["A", "B"], ["A", "A"]]), "A + B + A·B + A²");
  });
});

describe("what Box-Cox makes of the response", () => {
  const hint = (lambda, ci, suggests, current = null) => ({ lambda, ci, suggests, current });

  test("it points to the transform its interval holds, with a button that fits it", () => {
    assert.deepEqual(boxCoxSentence(hint(0.13, [-0.04, 0.31], "log"), "Yield"), {
      words: "Box-Cox's λ is 0.13 (95% interval -0.04 to 0.31): it points to the log of Yield.",
      apply: "log",
      button: "Analyze its log",
    });
  });

  test("it says nothing when it agrees with the transform fitted, or when the results need none", () => {
    assert.equal(boxCoxSentence(hint(0.1, [-0.2, 0.4], "log", "log"), "Yield"), null);
    assert.equal(boxCoxSentence(hint(0.9, [0.6, 1.3], null), "Yield"), null);
    assert.equal(boxCoxSentence(null, "Yield"), null);
  });

  test("a transformed response whose results need none is offered the results as measured", () => {
    const said = boxCoxSentence(hint(0.9, [0.6, 1.3], null, "sqrt"), "Yield");
    assert.equal(said.apply, "");
    assert.equal(said.button, "Analyze Yield as measured");
  });

  test("a power the page does not offer is said, with nothing to press", () => {
    const said = boxCoxSentence(hint(2.4, [1.8, 3.1], null), "Yield");
    assert.equal(said.apply, null);
    assert.match(said.words, /a power of Yield this page does not offer/);
  });

  test("each transform has its words", () => {
    assert.deepEqual(Object.keys(TRANSFORM_WORDS), ["log", "sqrt", "inverse"]);
  });
});

describe("a plan beside a field's experiments", () => {
  // Twelve experiments: two small, eight of 16 runs, two large; all with 3 factors but two with 6.
  const points = [[3, 8, "full", 2], [3, 16, "full", 6], [6, 16, "screening", 2], [3, 64, "surface", 2]];

  test("compares a design's runs once it has one", () => {
    assert.equal(planVerdict(points, { factors: 3, runs: 128 }), "Your plan is larger than most here.");
    assert.equal(planVerdict(points, { factors: 3, runs: 4 }), "Your plan is smaller than most here.");
    assert.equal(planVerdict(points, { factors: 3, runs: 16 }), "Your plan is a typical size here.");
  });

  test("compares the factors alone before a design is made", () => {
    assert.equal(planVerdict(points, { factors: 8, runs: null }), "You have more factors than most experiments here.");
    assert.equal(planVerdict(points, { factors: 1, runs: null }), "You have fewer factors than most experiments here.");
    assert.equal(planVerdict(points, { factors: 3, runs: null }), "Experiments here often have as many factors as yours.");
  });

  test("says nothing without a plan or a field", () => {
    assert.equal(planVerdict(points, null), "");
    assert.equal(planVerdict([], { factors: 3, runs: 8 }), "");
  });
});

describe("curves pasted from a spreadsheet", () => {
  const runs = [3, 1, 4, 2]; // the run sheet's run numbers, in its order
  const tab = (...rows) => rows.map((row) => row.join("\t")).join("\n");

  test("read a first row of points, then a row per run in the run sheet's order", () => {
    const pasted = pastedCurves(tab([0, 5, 10], [0, 1.2, 1.5], [0, "", "1,1"]), runs, 1000);
    assert.deepEqual(pasted.points, [0, 5, 10]);
    assert.deepEqual(pasted.curves, [[0, 1.2, 1.5], [0, null, 1.1], null, null], "a blank is a point missed; runs after wait");
  });

  test("send each row to its run by its run order, as the workbook's Curves sheet has it, leaving its other headings out", () => {
    const pasted = pastedCurves(tab(["Std order", "Run order", 0, 5, 10], [2, 4, 0, 2, 3], [1, 1, 0, 1, 2], [4, 2, "", "", ""]), runs, 1000);
    assert.deepEqual(pasted.curves, [null, [0, 1, 2], [0, 2, 3], null]);
  });

  test("that cannot be curves say why", () => {
    const problem = (text, most = 1000) => pastedCurves(text, runs, most).problem;
    assert.match(problem("0\t5\t10"), /then a row for each run/);
    assert.match(problem(tab([0, 10, 5], [1, 2, 3])), /3 or more points along the curve, each after the one before/);
    assert.match(problem(tab([0, 5, 10, 15], [1, 2, 3, 4]), 3), /at 3 points at most; this one has 4/);
    assert.match(problem(tab([0, 5, 10], ...Array(5).fill([1, 2, 3]))), /5 rows of curves for 4 runs/);
    assert.match(problem(tab(["Run", 0, 5, 10], [9, 1, 2, 3])), /Row 2 is for run 9, which the run sheet does not have/);
    assert.match(problem(tab(["Run", 0, 5, 10], [1, 1, 2, 3], [1, 1, 2, 3])), /Run 1 has two rows of curves/);
    assert.match(problem(tab([0, 5, 10], [1, "high", 3])), /Row 2 holds text where a number goes/);
  });

  test("are counted in a sentence, with what the points along them are", () => {
    const curve = { label: "Colour", argument: { label: "Time", values: [0, 5, 10] } };
    assert.equal(curvesSaid(curve, [[0, 1, 2], null, [0, 2, 3], null]), "Curves for 2 of 4 runs, each read at 3 points along Time.");
    assert.equal(curvesSaid({ argument: { values: [1, 2, 3] } }, [null]), "Curves for 0 of 1 runs, each read at 3 points.");
  });

  test("a target is pasted as they are, at the points they are read at", () => {
    assert.deepEqual(pastedTarget(tab([0, 5, 10], [0, "", 1.5]), [0, 5, 10], 1000), { values: [0, null, 1.5] });
    assert.match(pastedTarget(tab([0, 5, 9], [0, 1, 1.5]), [0, 5, 10], 1000).problem, /not the ones the runs' curves are read at/);
    assert.match(pastedTarget(tab([0, 5, 10], ["", "", ""]), [0, 5, 10], 1000).problem, /then the row of values you want/);
    assert.match(pastedTarget(tab([0, 5, 10], [0, 1, 2], [0, 1, 2]), [0, 5, 10], 1000).problem, /2 rows of curves for 1 runs/);
  });

  test("the curve chart's caption says how many shapes the model follows, from how many runs", () => {
    const fit = (kept) => ({ runs: 15, components: kept.map((k) => ({ kept: k })) });
    assert.match(curveSaid(fit([true, false])), /^From 15 runs' curves, the model follows one shape in how they differ\./);
    assert.match(curveSaid(fit([true, true, false])), /follows 2 shapes/);
  });
});

describe("what the correlation map of a study's runs says", () => {
  const found = (pairs, count = pairs.length) => ({ pairs, n_pairs: count, listed_from: 0.3, together_from: 0.7, inseparable_from: 0.95 });
  const shown = (term) => term.replace(":", "·");

  test("runs with no pair to list say how far a pair would have to move to be listed, and claim no more", () => {
    assert.deepEqual(correlationWords(found([])), [
      "Over these runs no term of the model moves with another, or with a term the model leaves out, as far as |r| = 0.3.",
    ]);
  });

  test("a term that every run holds at one value is said first", () => {
    const one = correlationWords({ ...found([]), constant: ["B"] }, shown);
    assert.equal(one[0], "B does not change over these runs, so they say nothing of its effect.");
    assert.equal(one.length, 2);
    const [two] = correlationWords({ ...found([{ a: "C", b: "D", r: 1, both: true }]), constant: ["B", "A:B"] }, shown);
    assert.equal(two, "B and A·B do not change over these runs, so they say nothing of their effects.");
  });

  test("a term aliased with one the model leaves out takes its effect", () => {
    const [said] = correlationWords(found([{ a: "A", b: "B:C", r: 1, both: false }]), shown);
    assert.equal(said, "A is aliased with B·C, which the model leaves out (|r| = 1): an effect of B·C shows as A's.");
    const [nearly] = correlationWords(found([{ a: "A", b: "B:C", r: 0.96, both: false }]), shown);
    assert.equal(nearly, "A is nearly aliased with B·C, which the model leaves out (|r| = 0.96): almost all of an effect of B·C shows as A's.");
    const [almost] = correlationWords(found([{ a: "A", b: "B:C", r: 0.99997, both: false }]), shown);
    assert.match(almost, /\(\|r\| more than 0\.9999\)/, "words take no equals sign");
  });

  test("a term of the model that moves with the blocks is said as a pair of the model's own", () => {
    const blocks = (r) => correlationWords(found([{ a: "T:P", b: "Block", r, both: true, blocks: true }]), shown)[0];
    assert.equal(blocks(1), "T·P and the blocks cannot be told apart over these runs (|r| = 1): the model can hold one of them, not both.");
    assert.equal(blocks(0.5), "T·P and the blocks move together a little over these runs (|r| = 0.50), so each is known a little less precisely than it would be alone.");
  });

  test("a term partly aliased has its estimate shifted, and the size is given to two decimals", () => {
    const [said] = correlationWords(found([{ a: "A", b: "B:C", r: 1 / 3, both: false }]), shown);
    assert.equal(said, "A is partly aliased with B·C, which the model leaves out (|r| = 0.33): an effect of B·C shifts the estimate of A.");
  });

  test("two terms of the model that move together are each known less precisely, or cannot both be held", () => {
    const [partly] = correlationWords(found([{ a: "T", b: "P", r: 0.82, both: true }]));
    assert.equal(partly, "T and P move together over these runs (|r| = 0.82), so each is known less precisely than it would be alone.");
    const [nearly] = correlationWords(found([{ a: "T", b: "P", r: 0.97, both: true }]));
    assert.equal(nearly, "T and P can hardly be told apart over these runs (|r| = 0.97): with both in the model, neither is known precisely.");
    const [whole] = correlationWords(found([{ a: "T", b: "P", r: 0.9999, both: true }]));
    assert.equal(whole, "T and P cannot be told apart over these runs (|r| = 0.9999): the model can hold one of them, not both.", "one column to the runs, and only then");
    const [little] = correlationWords(found([{ a: "T²", b: "P²", r: 0.3, both: true }]));
    assert.equal(little, "T² and P² move together a little over these runs (|r| = 0.30), so each is known a little less precisely than it would be alone.");
  });

  test("the three largest pairs are said, and the rest are counted", () => {
    const pairs = ["B:C", "B:D", "C:D", "C:E"].map((b) => ({ a: "A", b, r: 0.33, both: false }));
    const said = correlationWords(found(pairs, 495));
    assert.equal(said.length, 4);
    assert.equal(said.at(-1), "492 more pairs move together as far; the table lists the largest.");
    assert.equal(correlationWords(found(pairs, 4)).at(-1), "1 more pair moves together as far; the table lists the largest.");
  });
});

describe("the order of a fit's coefficients in their table", () => {
  const row = (label, coefficient, std_error, p_value) => ({ term: label, label, coefficient, std_error, p_value });
  const labels = (rows) => bySignificance(rows).map((c) => c.label);

  test("is by p-value, the smallest first, whatever order the model has them in, and the intercept last", () => {
    const rows = [row("Intercept", 60, 0.5, 1e-9), row("T", 0.2, 0.3, 0.52), row("P", -3.4, 0.3, 0.0002), row("T·P", 1.5, 0.4, 0.016)];
    assert.deepEqual(labels(rows), ["P", "T·P", "T", "Intercept"], "last, though the most significant of all");
    assert.deepEqual(rows.map((c) => c.label), ["Intercept", "T", "P", "T·P"], "the rows given are left as they were");
  });

  test("puts the intercept last when no coefficient has a p-value", () => {
    const saturated = [row("Intercept", 60, null, null), row("T", 4, null, null)];
    assert.deepEqual(labels(saturated), ["T", "Intercept"]);
  });

  test("of p-values too small to tell apart, is by the size of the estimate against its standard error", () => {
    const rows = [row("A", 3, 0.1, 0), row("B", -9, 0.1, 0), row("C", 6, 0.1, 0)];
    assert.deepEqual(labels(rows), ["B", "C", "A"]);
  });

  test("puts a coefficient with no p-value after the rest, and leaves such rows in the model's order", () => {
    const saturated = [row("A", 60, null, null), row("T", 4, null, null), row("P", -3, null, null)];
    assert.deepEqual(labels(saturated), ["A", "T", "P"]);
    assert.deepEqual(labels([row("T", 4, null, undefined), row("P", -3, 0.3, 0.01), row("F", 2, null, null)]), ["P", "T", "F"]);
  });

  test("leaves rows with one p-value and no standard error to speak of in the order given", () => {
    assert.deepEqual(labels([row("A", 1, 0, 0.5), row("B", 2, 0, 0.5)]), ["A", "B"]);
  });
});

describe("the question in one line", () => {
  const T = { name: "T", low: 150, high: 200, units: "degC" };
  const P = { name: "P", low: 1, high: 3, units: "" };

  test("a factor is its name and its range, with its units; a categorical one lists its levels", () => {
    assert.equal(factorWords(T), "T 150 to 200 degC");
    assert.equal(factorWords(P), "P 1 to 3");
    assert.equal(factorWords(categoricalFactor("Supplier", ["A", "B", "C"])), "Supplier: A, B or C");
    assert.equal(factorWords(categoricalFactor("Catalyst", ["old", "new"])), "Catalyst: old or new");
  });

  test("a factor with a setting still to come is its name alone", () => {
    assert.equal(factorWords({ name: "T", low: 150, high: null, units: "degC" }), "T");
    assert.equal(factorWords(categoricalFactor("Supplier", ["A"])), "Supplier");
  });

  test("the line says what is measured, what is changed and what is to be learned", () => {
    assert.equal(
      questionLine("Yield [%], maximize", [T, P], "Which factors matter"),
      "Yield [%], maximize · T 150 to 200 degC and P 1 to 3 · to learn which factors matter",
    );
  });

  test("a part not given yet is left out, and a blank question says so", () => {
    assert.equal(questionLine("", [T]), "T 150 to 200 degC");
    assert.equal(questionLine("Yield", []), "Yield");
    assert.equal(questionLine("", []), "Nothing is asked yet");
  });

  test("six factors are named and the rest counted", () => {
    const many = Array.from({ length: 9 }, (_, i) => ({ name: `x${i + 1}`, low: 0, high: 1, units: "" }));
    const line = questionLine("Yield", many);
    assert.ok(line.includes("x6 0 to 1 and 3 more"), line);
    assert.ok(!line.includes("x7"), line);
  });
});

describe("the ladder: designs as steps that each add runs", () => {
  const runs = (k) => ladderSteps(k).map((step) => [step.key, step.runs, step.added]);

  test("three factors: half the corners, every corner, center points, axial points", () => {
    assert.deepEqual(runs(3), [["half", 4, 4], ["corners", 8, 4], ["center", 11, 3], ["axial", 17, 6]]);
    assert.deepEqual(runs(5), [["half", 16, 16], ["corners", 32, 16], ["center", 35, 3], ["axial", 45, 10]]);
  });

  test("two factors have no half; outside two to five factors there is no ladder", () => {
    assert.deepEqual(runs(2), [["corners", 4, 4], ["center", 7, 3], ["axial", 11, 4]]);
    for (const k of [0, 1, 6, 12, 2.5]) assert.deepEqual(ladderSteps(k), [], String(k));
  });

  test("each step names the design, the settings and the aim the form takes", () => {
    const [half, corners, center, axial] = ladderSteps(4);
    assert.deepEqual([half.design_type, half.options.resolution, half.aim], ["fractional_factorial", 4, "main_effects"]);
    assert.deepEqual([corners.design_type, corners.options.n_center_points, corners.aim], ["full_factorial", 0, "interactions"]);
    assert.deepEqual([center.design_type, center.options.n_center_points], ["full_factorial", 3]);
    assert.deepEqual([axial.design_type, axial.options.alpha, axial.aim], ["ccd", "face_centered", "quadratic"]);
  });

  test("the step a plan stands on is told by its design and settings", () => {
    const steps = ladderSteps(3);
    const on = (design_type, n_center_points, resolution = 4) => ladderStepOf(steps, { design_type, n_center_points, resolution });
    assert.equal(on("fractional_factorial", 0, 3), "half");
    assert.equal(on("fractional_factorial", 0, 4), null, "another fraction is no step");
    assert.equal(on("full_factorial", 0), "corners");
    assert.equal(on("full_factorial", 3), "center");
    assert.equal(on("full_factorial", 5), null);
    assert.equal(on("ccd", 3), "axial");
    assert.equal(on("box_behnken", 3), null);
  });
});

describe("the runs made at settings that differ from the plan", () => {
  test("one run, and several, each say what the fit does", () => {
    assert.ok(offPlanWords([3]).startsWith("Run 3 was made at settings that differ from the plan. The model is fitted on the settings really made"));
    assert.ok(offPlanWords([3, 7, 9]).startsWith("Runs 3, 7 and 9 were made at settings that differ from the plan."));
  });
});

describe("the question read back as one sentence", () => {
  const [T, P] = [{ name: "T" }, { name: "P" }];
  const said = (responses, factors = [T, P], how = {}) => questionSentence(responses, factors, how);

  test("a goal to reach asks for the settings that reach it", () => {
    assert.equal(said([{ label: "Yield", goal: "maximize" }]), "Find the settings of T and P that give the highest Yield.");
    assert.equal(said([{ label: "Cost", goal: "minimize" }], [T]), "Find the settings of T that give the lowest Cost.");
    assert.equal(
      said([{ label: "pH", goal: "target", target: 7, units: "" }, { label: "Yield", goal: "maximize" }]),
      "Find the settings of T and P that give pH on its target of 7 and the highest Yield.",
    );
    assert.equal(said([{ label: "Size", goal: "target", target: 80, units: "nm" }]), "Find the settings of T and P that give Size on its target of 80 nm.");
    assert.equal(said([{ label: "Size", goal: "target" }]), "Find the settings of T and P that give Size on its target.");
  });

  test("with no goal the study is to learn, and a response with none is left out of what is wanted", () => {
    assert.equal(said([{ label: "Yield", goal: "learn" }]), "Learn how T and P change Yield.");
    assert.equal(
      said([{ label: "Yield", goal: "maximize" }, { label: "Colour", goal: "learn" }]),
      "Find the settings of T and P that give the highest Yield.",
    );
  });

  test("a mixture is a blend", () => {
    assert.equal(said([{ label: "Taste", goal: "maximize" }], [T, P], { blend: true }), "Find the blend of T and P that gives the highest Taste.");
  });

  test("six factors are named and the rest counted; nothing is said without a response and a factor", () => {
    const many = Array.from({ length: 8 }, (_, i) => ({ name: `x${i + 1}` }));
    assert.ok(said([{ label: "Yield", goal: "maximize" }], many).includes("x5, x6 and 2 more that give"));
    assert.equal(said([{ label: "", goal: "maximize" }]), "");
    assert.equal(said([{ label: "Yield", goal: "maximize" }], []), "");
  });
});

describe("runs as points of the space their factors span", () => {
  const T = { name: "T", low: 150, high: 200 };
  const P = { name: "P", low: 1, high: 3 };

  test("a factor's value is coded from the low end of its range to the high", () => {
    assert.equal(codedLevel(150, T), -1);
    assert.equal(codedLevel(175, T), 0);
    assert.equal(codedLevel(200, T), 1);
    assert.equal(codedLevel(225, T), 2, "a setting past the range is past the corner");
    assert.equal(codedLevel("2", P), 0, "a number typed as text is still a number");
  });

  test("each setting the runs took is one point, however often they took it", () => {
    const runs = [{ T: 150, P: 1 }, { T: 200, P: 3 }, { T: 150, P: 1 }, { T: 175, P: 2 }];
    assert.deepEqual(spacePoints(runs, [T, P]), [[-1, -1], [1, 1], [0, 0]]);
  });

  test("a run with no number for a factor is left out", () => {
    assert.deepEqual(spacePoints([{ T: 150 }, { T: 200, P: NaN }, { T: 200, P: 3 }], [T, P]), [[1, 1]]);
  });
});

describe("a box the reader moves over the page", () => {
  const room = { left: 0, top: 50, width: 1000, height: 700 };
  const least = { width: 260, height: 240 };

  test("a box inside its room is left as it is, to whole pixels", () => {
    assert.deepEqual(boxWithin({ left: 100.4, top: 80, width: 400, height: 300.6 }, room, least), { left: 100, top: 80, width: 400, height: 301 });
  });

  test("a box moved past an edge is held at it, whole", () => {
    assert.deepEqual(boxWithin({ left: 900, top: 700, width: 400, height: 300 }, room, least), { left: 600, top: 450, width: 400, height: 300 });
    assert.deepEqual(boxWithin({ left: -40, top: 0, width: 400, height: 300 }, room, least), { left: 0, top: 50, width: 400, height: 300 });
  });

  test("a box is no smaller than it can be read at, and no larger than its room", () => {
    assert.deepEqual(boxWithin({ left: 10, top: 60, width: 50, height: 50 }, room, least), { left: 10, top: 60, width: 260, height: 240 });
    assert.deepEqual(boxWithin({ left: 10, top: 60, width: 5000, height: 5000 }, room, least), { left: 0, top: 50, width: 1000, height: 700 });
  });

  test("a room smaller than the least takes the box at the room's size", () => {
    const small = { left: 0, top: 50, width: 200, height: 180 };
    assert.deepEqual(boxWithin({ left: 30, top: 90, width: 400, height: 300 }, small, least), { left: 0, top: 50, width: 200, height: 180 });
  });

  test("a box is read back as it was kept, and anything else is no box", () => {
    const box = { left: 12, top: 60, width: 400, height: 300 };
    assert.deepEqual(keptBox(JSON.stringify({ ...box, floating: true })), { ...box, floating: true });
    assert.deepEqual(keptBox(JSON.stringify(box)), { ...box, floating: false }, "put back in its place, its box kept");
    for (const text of [null, "", "open", "{}", '{"left":1,"top":2,"width":0,"height":3}', '{"left":"a","top":2,"width":3,"height":4}']) {
      assert.equal(keptBox(text), null, String(text));
    }
  });
});

describe("the walkthrough of the worked example", () => {
  test("it has a note for each stage, in the stages' order", () => {
    assert.deepEqual(
      TOUR.map((step) => [step.phase, step.stage]),
      [["plan", "Design"], ["run", "Run"], ["learn", "Learn"], ["next", "Next"]],
    );
  });

  test("each note says why the stage is there, then what to look at, in whole sentences", () => {
    for (const { stage, why, look } of TOUR) {
      assert.match(why, /^[A-Z].*\.$/, `${stage}: why`);
      assert.match(look, /^Look at .*\.$/, `${stage}: what to look at`);
      assert.ok(why.split(" ").length <= 60, `${stage}: a note is short`);
      assert.ok(![why, look].some((text) => text.includes("\u2014")), `${stage}: no dash for a pause`);
    }
  });

  test("the first note says what the example is about, and the last why the search goes on", () => {
    assert.match(TOUR[0].why, /highest yield.*temperature, pressure and flow/);
    assert.match(TOUR[0].why, /one at a time/);
    assert.match(TOUR.at(-1).why, /edge of the ranges/);
  });
});

describe('"Why this step?", on a study of the reader\'s own', () => {
  test("it has a note for each stage the walkthrough has", () => {
    assert.deepEqual(Object.keys(WHY), TOUR.map((step) => step.phase));
  });

  test("each note says why the stage is there, then what to do, in whole sentences", () => {
    for (const [stage, { why, how }] of Object.entries(WHY)) {
      for (const text of [why, how]) {
        assert.match(text, /^[A-Z].*\.$/, `${stage}: ${text}`);
        assert.ok(!text.includes("\u2014"), `${stage}: no dash for a pause`);
      }
      assert.ok(why.split(" ").length <= 60, `${stage}: a note is short`);
    }
  });

  test("no note speaks of the worked example: each holds for any study", () => {
    for (const [stage, { why, how }] of Object.entries(WHY)) {
      assert.doesNotMatch(`${why} ${how}`, /reactor|yield|temperature|pressure|flow|15 runs|simulated/i, stage);
    }
  });

  test("the first note says why the runs are planned, as the walkthrough's does", () => {
    assert.match(WHY.plan.why, /one factor at a time takes more runs/);
    assert.match(TOUR[0].why, /one at a time takes more runs/);
  });
});

describe("a fact to read while Python starts", () => {
  test("is one short sentence that opens with what the reader can do", () => {
    assert.equal(FACTS.length, 25);
    assert.equal(new Set(FACTS).size, FACTS.length, "none is there twice");
    for (const fact of FACTS) {
      const words = fact.split(/\s+/);
      assert.ok(words.length <= FACT_WORDS, `${words.length} words, more than a glance takes in: ${fact}`);
      const shown = fact.replace(/[[\]]/g, "").length;
      assert.ok(shown <= FACT_CHARS, `${shown} characters, more than the room the page keeps: ${fact}`);
      assert.match(fact, /^[A-Z][a-z]+,? .*[a-z\]]\.$/, `a verb first, and a period last: ${fact}`);
      assert.doesNotMatch(fact, /\u2014|\bshares?\b|\bthe Python\b/, fact);
    }
  });

  test("names a stage in brackets, so the page gives it its dot and makes it the way there", () => {
    const stages = (fact) => stageParts(fact).flatMap((part) => (typeof part === "string" ? [] : [part.name]));
    assert.deepEqual(FACTS.flatMap(stages), ["Next", "Learn"]);
    // Learn and Next are stages wherever a fact says them; Design and Run are also what a reader does.
    for (const fact of FACTS) assert.doesNotMatch(fact.replaceAll(/\[\w+\]/g, ""), /\b(Learn|Next)\b/, fact);
  });

  test("is the next one at each visit, and the first again after the last", () => {
    for (const none of [null, undefined, "", "0", 0, "abc", -1, 1.5, NaN]) assert.equal(factFor(none), FACTS[0], String(none));
    assert.equal(factFor("1"), FACTS[1], "as the browser keeps the count: in text");
    assert.equal(factFor(24), FACTS[24]);
    assert.equal(factFor(25), FACTS[0]);
    assert.deepEqual(
      Array.from({ length: 50 }, (_, seen) => factFor(seen)),
      [...FACTS, ...FACTS],
    );
  });
});

describe("one run added to a study", () => {
  const blocked = { options: { n_blocks: 2 } };

  test("is fitted with the rest, unless the study is run in blocks", () => {
    assert.match(ownRunWords({ options: {} }), /the model is fitted on it with the rest\.$/);
    assert.match(ownRunWords(blocked), /the run is a block of its own: it changes no effect .* but it moves every prediction/);
    assert.doesNotMatch(ownRunWords(blocked), /with the rest/);
    assert.deepEqual([inBlocks({}), inBlocks(blocked)], [false, true]);
  });

  test("when suggested for a study run in blocks says what more runs would tell", () => {
    assert.match(oneSuggestedWords(blocked, 1), /ask for two or more\.$/);
    assert.equal(oneSuggestedWords(blocked, 2), null);
    assert.equal(oneSuggestedWords({ options: {} }, 1), null);
  });
});

describe("levels whose runs agree exactly", () => {
  test("keep the tests of orders and ranks, counted in the heading", () => {
    assert.deepEqual([1, 2, 4].map(testedWays), ["tested one way", "tested two ways", "tested four ways"]);
  });

  test("three levels say what the Kruskal-Wallis test finds, where it was made", () => {
    const several = (p) => ({ test: null, checks: [{ test: "kruskal_wallis", p_value: p }] });
    assert.match(ranksSentence(several(0.02)), /ranks the results, finds that the levels differ\.$/);
    assert.match(ranksSentence(several(0.2)), /does not show that the levels differ\.$/);
    assert.equal(ranksSentence({ test: null, checks: [] }), null);
  });
});
