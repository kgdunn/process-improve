// web/campaign.js: a campaign packed into a link and unpacked, checked as text anyone could write.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  AIMS,
  GOAL_SHAPES,
  BOOK_PARAM,
  BRIEF_FORMAT,
  BRIEF_KEY,
  CAMPAIGN_VERSION,
  CURVE_FORMAT,
  CURVE_POINTS_HELD,
  FACTORS_HELD,
  FEW_FACTORS,
  KINDS_FORMAT,
  LEVELS_FORMAT,
  MANY_FACTORS_FORMAT,
  ONE_FACTOR_FORMAT,
  PROCEDURE_FORMAT,
  SMOOTH_FORMAT,
  PROCEDURE_HELD,
  SCENARIOS_HELD,
  TRIALS_HELD,
  REF_PARAM,
  SHOW_PARAM,
  WHAT_IF_FORMAT,
  BOOK_TAB,
  inBook,
  tabOf,
  toBase64Url,
  bookName,
  campaignSoFar,
  pathVerdict,
  campaignDone,
  campaignTitle,
  checkBookExample,
  checkBrief,
  checkCampaign,
  checkConstraints,
  designKey,
  indexedName,
  mergeResults,
  packCampaign,
  partName,
  priceWords,
  progress,
  sameCampaign,
  shareable,
  studyFormat,
  timeAgo,
  unpackBrief,
  unpackCampaign,
} from "../../../web/campaign.js";

/** A campaign as the page holds one: a 2^2 factorial in two numeric factors and a supplier, partly run. */
function campaign() {
  const factors = [
    { name: "T", low: 150, high: 200, units: "degC" },
    { name: "Supplier", low: "A", high: "B", units: "" },
  ];
  const columns = ["Std order", "Run order", "T", "Supplier", "y"];
  const rows = [
    [3, 1, 150, "B", null],
    [1, 2, 150, "A", null],
    [4, 3, 200, "B", null],
    [2, 4, 200, "A", null],
  ];
  return {
    v: 1, // a study of two factors keeps the first format
    title: "Full factorial (2-level) in T and Supplier",
    design: {
      spec: {
        version: 1,
        design_type: "full_factorial",
        factors,
        response: "y",
        model: "interactions",
        options: { random_state: 42, n_center_points: 0 },
      },
      columns,
      rows,
      model: "interactions",
      n_runs: 4,
      facts: { center_runs: 0, notes: ["No main effect or two-factor interaction is fully aliased with another."] },
      outside_range: [],
    },
    responses: [12.5, 9.75, null, 14],
    sources: ["entered", "entered", null, "entered"],
    simulation: null,
    simulate: { scenario: "reactor", sigma: 1, seed: 3 },
    model: { terms: [["T"], ["Supplier"], ["T", "Supplier"]] },
  };
}

async function packed(data) {
  return packCampaign(data);
}

describe("a link carries a campaign", () => {
  test("what is packed comes back as it was, checked", async () => {
    const original = campaign();
    const back = await unpackCampaign(await packed(original));
    assert.deepEqual(back.design.rows, original.design.rows);
    assert.deepEqual(back.responses, original.responses);
    assert.deepEqual(back.model, original.model);
    assert.deepEqual(back.design.spec.factors, original.design.spec.factors);
    assert.equal(back.title, original.title);
  });

  test("the link is URL-safe text, and short for a small design", async () => {
    const text = await packed(campaign());
    assert.match(text, /^[A-Za-z0-9_-]+$/);
    assert.ok(text.length < 1000, `${text.length} characters`);
  });

  test("a link without its results carries only the design", async () => {
    const back = await unpackCampaign(await packed(shareable(campaign(), false)));
    assert.deepEqual(back.responses, [null, null, null, null]);
    assert.deepEqual(back.sources, [null, null, null, null]);
    assert.equal(back.simulation, null);
    assert.deepEqual(back.design.rows, campaign().design.rows);
  });

  test("a link with its results carries them, and no bookkeeping of the browser it came from", async () => {
    const shared = shareable({ ...campaign(), id: "local", created: 1, updated: 2 }, true);
    assert.deepEqual(Object.keys(shared).sort(), ["design", "model", "responses", "simulate", "simulation", "sources", "title", "v"]);
    assert.deepEqual((await unpackCampaign(await packed(shared))).responses, campaign().responses);
  });
});

describe("a link that is not one of the page's is refused, saying why", () => {
  const refused = async (text, why) => {
    await assert.rejects(unpackCampaign(text), (err) => {
      assert.match(err.message, /^This design could not be opened: /);
      assert.match(err.message, why);
      return true;
    });
  };

  test("text a link cannot hold", () => refused("abc$%^", /cut or changed/));
  test("a link cut short", async () => refused((await packed(campaign())).slice(0, 40), /cut or changed/));
  test("text that unpacks to something other than JSON", async () => {
    // A raw deflate of text that is not JSON: a link someone made by hand.
    const raw = new Blob(["{not json"]).stream().pipeThrough(new CompressionStream("deflate-raw"));
    const bytes = new Uint8Array(await new Response(raw).arrayBuffer());
    const text = btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    await refused(text, /cut or changed/);
  });

  test("a link that unpacks to far more than any design", async () => {
    const huge = { ...campaign(), title: "x".repeat(3 * 2 ** 20) };
    await refused(await packed(huge), /unpacks to more than a design/);
  });

  test("a later format, or none", async () => {
    await refused(await packed({ ...campaign(), v: CAMPAIGN_VERSION + 1 }), new RegExp(`format ${CAMPAIGN_VERSION + 1}`));
    await refused(await packed({ ...campaign(), v: 0 }), /format 0/);
    await refused(await packed({ ...campaign(), v: "1" }), /format "1"/);
  });

  test("results that are not one number per run", async () => {
    await refused(await packed({ ...campaign(), responses: [1, 2, 3] }), /one number, or a blank, per run/);
    await refused(await packed({ ...campaign(), responses: ['"><img src=x onerror=alert(1)>', 2, 3, 4] }), /per run/);
  });

  test("a run that does not fill the run sheet's columns", async () => {
    const data = campaign();
    data.design.rows[0] = [3, 1, 150];
    await refused(await packed(data), /does not fill the run sheet's columns/);
  });

  test("a run sheet without the factors' columns", async () => {
    const data = campaign();
    data.design.columns = ["Std order", "Run order", "T", "Vendor", "y"];
    await refused(await packed(data), /no column "Supplier"/);
  });

  test("a model with a term the design lacks", async () => {
    await refused(await packed({ ...campaign(), model: { terms: [["T"], ["Pressure"]] } }), /names a factor the design lacks/);
  });

  test("a model that is not one of the page's", async () => {
    await refused(await packed({ ...campaign(), model: "y ~ T + __import__('os')" }), /model .* is unknown/);
  });

  test("a factor whose level is neither a number nor a label", async () => {
    const data = campaign();
    data.design.spec.factors[0].low = { valueOf: 1 };
    await refused(await packed(data), /low level is neither a number nor a label/);
  });
});

describe("a campaign read back keeps only what the page uses", () => {
  test("keys the page does not know are dropped", () => {
    const data = JSON.parse(JSON.stringify(campaign()));
    data.extra = "dropped";
    data.design.unexpected = true;
    const back = checkCampaign(data);
    assert.equal(back.extra, undefined);
    assert.equal(back.design.unexpected, undefined);
  });

  test("no key of a link reaches a prototype", () => {
    // JSON.parse makes "__proto__" an own key, as a hostile link would hold it: here, the first key.
    const top = JSON.parse(`{"__proto__":{"polluted":"yes"},${JSON.stringify(campaign()).slice(1)}`);
    assert.equal(checkCampaign(top).polluted, undefined);
    const inOptions = JSON.parse(JSON.stringify(campaign()).replace('"options":{', '"options":{"__proto__":{"polluted":"yes"},'));
    assert.throws(() => checkCampaign(inOptions), /setting __proto__ is not a value/);
    assert.equal({}.polluted, undefined);
  });

  test("a study from the catalog keeps its source; a study from elsewhere has none", () => {
    const source = { cite: "Montgomery, D. C. (2013)", where: "pp. 379-380", url: "https://example.org/doe", catalog: "montgomery-problem-8-29", printed: 12 };
    assert.deepEqual(checkCampaign({ ...campaign(), source }).source, source);
    assert.deepEqual(checkCampaign({ ...campaign(), source: { cite: "A book" } }).source, { cite: "A book", where: "", url: "", catalog: "", printed: 0 });
    assert.equal("source" in checkCampaign(campaign()), false);
  });

  test("a source the page would link to or fetch from elsewhere is refused", () => {
    const refusedSource = (source, why) => assert.throws(() => checkCampaign({ ...campaign(), source: { cite: "A book", ...source } }), why);
    refusedSource({ url: "javascript:alert(1)" }, /address is not a web address/);
    refusedSource({ catalog: "../index" }, /id in the catalog is not one the catalog gives/);
    refusedSource({ printed: -1 }, /count of its printed numbers is not a count/);
    refusedSource({ cite: 7 }, /citation is not text/);
  });

  test("results without their sources are taken as entered", () => {
    const data = campaign();
    delete data.sources;
    assert.deepEqual(checkCampaign(data).sources, ["entered", "entered", null, "entered"]);
  });

  test("the reader's description of the response is kept, each part checked", () => {
    const data = campaign();
    const info = { label: "Purity", units: "%", goal: "target", target: 99.5, typical: 97, noise: 0.4, smallest_change: 1.2 };
    data.design.spec.response_info = { ...info, colour: "red" };
    data.design.spec.aim = "main_quadratic";
    const back = checkCampaign(data).design.spec;
    assert.deepEqual(back.response_info, info, "a part the page does not know is dropped");
    assert.equal(back.aim, "main_quadratic");
  });

  test("a design saved before the page asked for a description opens as it was", () => {
    const back = checkCampaign(campaign()).design.spec;
    assert.equal(back.response_info, undefined);
    assert.equal(back.aim, undefined);
  });

  test("a goal or aim this page does not know is dropped for a later page to add", () => {
    const data = campaign();
    data.design.spec.response_info = { label: "Purity", goal: "soar" };
    data.design.spec.aim = "cubic";
    const back = checkCampaign(data).design.spec;
    assert.deepEqual(back.response_info, { label: "Purity" });
    assert.equal(back.aim, undefined);
  });

  test("a description of the wrong kind is refused", () => {
    for (const [info, why] of [
      ["Purity", /description is not one/],
      [{ label: 3 }, /response's name is not text/],
      [{ units: "x".repeat(33) }, /response's units is not text/],
      [{ noise: 0 }, /response's noise is not a number/],
      [{ smallest_change: -1 }, /smallest change is not a number/],
      [{ typical: "62" }, /typical is not a number/],
    ]) {
      const data = campaign();
      data.design.spec.response_info = info;
      assert.throws(() => checkCampaign(data), why, JSON.stringify(info));
    }
  });

  test("a pass and fail response or a count keeps its kind, and raises the study's format", () => {
    const data = campaign();
    data.design.spec.response_info = { label: "Passed", goal: "maximize", kind: "pass_fail", trials: TRIALS_HELD };
    const back = checkCampaign(data).design.spec;
    assert.deepEqual(back.response_info, data.design.spec.response_info);
    assert.equal(studyFormat(back), KINDS_FORMAT);
    assert.equal(studyFormat({ ...back, response_info: undefined, responses: [{ name: "y" }, { name: "Defects", kind: "count" }] }), KINDS_FORMAT);
    assert.equal(studyFormat(campaign().design.spec), 1, "a measured amount keeps the study's format");
  });

  test("a kind this page does not know, or a number tested that is not one, is refused", () => {
    for (const [info, why] of [
      [{ kind: "rate" }, /kind is not one this page knows/],
      [{ trials: 20 }, /number tested in each run is not one/],
      [{ kind: "count", trials: 20 }, /number tested in each run is not one/],
      [{ kind: "pass_fail", trials: 2.5 }, /number tested in each run is not one/],
      [{ kind: "pass_fail", trials: 0 }, /number tested in each run is not one/],
      [{ kind: "pass_fail", trials: TRIALS_HELD + 1 }, /number tested in each run is not one/],
    ]) {
      const data = campaign();
      data.design.spec.response_info = info;
      assert.throws(() => checkCampaign(data), why, JSON.stringify(info));
    }
  });

  test("the aims are the comparison's models", () => {
    assert.deepEqual(AIMS, ["main_effects", "interactions", "main_quadratic", "quadratic"]);
  });

  test("a simulation keeps the true process the analysis compares with", () => {
    const simulation = {
      scenario: "reactor",
      label: "Reactor yield",
      sigma: 1,
      seed: 3,
      equation: "y = 50 + 4 T",
      inactive: ["Supplier"],
      truth: [{ term: "T", coefficient: 4 }],
      responses: [1, 2, 3, 4],
    };
    const back = checkCampaign({ ...campaign(), simulation });
    assert.deepEqual(back.simulation.truth, simulation.truth);
    assert.equal(back.simulation.responses, undefined, "the results are kept once, as the campaign's");
  });
});

describe("the limits on a study's settings", () => {
  const limits = [
    { expression: "T + 25 * P <= 250", type: "linear", note: "the product chars" },
    { expression: "T * F <= 3600", type: "nonlinear" },
  ];

  test("a study's limits are kept with its design, each with its type and note", () => {
    const data = campaign();
    data.design.spec.constraints = limits;
    assert.deepEqual(checkCampaign(data).design.spec.constraints, limits);
  });

  test("a study without limits, or with none, keeps no list of them", () => {
    assert.equal(checkCampaign(campaign()).design.spec.constraints, undefined);
    const data = campaign();
    data.design.spec.constraints = [];
    assert.equal(checkCampaign(data).design.spec.constraints, undefined);
  });

  test("only the shape is checked here: Python reads each limit when it is used", () => {
    assert.deepEqual(checkConstraints([{ expression: "Z + import <= 3", type: "curved", colour: "red", note: "" }]), [
      { expression: "Z + import <= 3" },
    ]);
  });

  test("a list that is not one of limits is refused, saying which limit is wrong", () => {
    for (const [value, why] of [
      ["T <= 190", /limits on the settings is not a list/],
      [Array.from({ length: 9 }, () => ({ expression: "T <= 190" })), /limits on the settings is too long/],
      [["T <= 190"], /limit 1 is not a limit/],
      [[{ expression: 190 }], /limit 1 is not text/],
      [[{ expression: "T".repeat(501) }], /limit 1 is not text/],
      [[{ expression: "T <= 190\nP <= 2" }], /limit 1 is not one line of text/],
      [[{ expression: "T <= 190" }, { expression: "P <= 2", note: "x".repeat(81) }], /limit 2's note is not text/],
      [[{ expression: "T <= 190", note: "a\tb" }], /limit 1's note is not one line of text/],
    ]) {
      assert.throws(() => checkConstraints(value), why, JSON.stringify(value).slice(0, 60));
    }
  });
});

describe("the words for a saved design", () => {
  test("its title names the design and its factors", () => {
    assert.equal(campaignTitle("Box-Behnken", ["T", "P", "F"]), "Box-Behnken in T, P and F");
    assert.equal(campaignTitle("Full factorial (2-level)", ["T"]), "Full factorial (2-level) in T");
  });

  test("after the response it is about, when the reader described one", () => {
    assert.equal(campaignTitle("Box-Behnken", ["T", "P", "F"], "Yield [%], maximize"), "Yield [%], maximize: Box-Behnken in T, P and F");
  });

  test("when it was saved", () => {
    const now = new Date(2026, 9, 12, 9, 30).getTime();
    const minutes = (m) => now - m * 60_000;
    assert.equal(timeAgo(now - 20_000, now), "just now");
    assert.equal(timeAgo(minutes(1), now), "1 minute ago");
    assert.equal(timeAgo(minutes(45), now), "45 minutes ago");
    assert.equal(timeAgo(minutes(180), now), "3 hours ago");
    assert.equal(timeAgo(new Date(2026, 9, 11, 8).getTime(), now), "yesterday");
    assert.equal(timeAgo(new Date(2026, 9, 8, 8).getTime(), now), "4 days ago");
    assert.equal(timeAgo(new Date(2026, 8, 3, 8).getTime(), now), "3 Sep 2026");
  });

  test("how far it has got", () => {
    assert.equal(progress([null, null]), "2 runs, no results yet");
    assert.equal(progress([1, null, 3]), "3 runs, 2 results in");
    assert.equal(progress([1, 2]), "2 runs, all results in");
  });
});

describe("results that come back by link", () => {
  test("the same design is recognized whatever its results, and another is not", () => {
    const here = campaign();
    const back = { ...campaign(), responses: [1, 2, 3, 4] };
    assert.equal(designKey(here.design), designKey(back.design));
    const other = campaign();
    other.design.rows[0] = [3, 1, 175, "B", null];
    assert.notEqual(designKey(here.design), designKey(other.design));
  });

  test("a description of the response renamed since does not make it another design", () => {
    const here = campaign();
    const renamed = campaign();
    renamed.design.spec.response_info = { label: "Yield of the reactor", units: "%" };
    renamed.design.spec.aim = "interactions";
    assert.equal(designKey(here.design), designKey(renamed.design));
  });

  test("a factor renamed since does not make it another design, and a changed level does", () => {
    const here = campaign();
    const renamed = campaign();
    renamed.design.spec.factors[0] = { name: "Temperature", low: 150, high: 200, units: "K" };
    renamed.design.columns = ["Std order", "Run order", "Temperature", "Supplier", "y"];
    assert.equal(designKey(here.design), designKey(renamed.design));
    const moved = campaign();
    moved.design.spec.factors[0] = { ...moved.design.spec.factors[0], high: 210 };
    assert.notEqual(designKey(here.design), designKey(moved.design));
  });

  test("a run without a result here takes the link's, and one with a result keeps it", () => {
    const here = { responses: [12.5, null, null, 14], sources: ["entered", null, null, "entered"] };
    const incoming = { responses: [12.5, 9.5, null, 15], sources: ["entered", "entered", null, "entered"] };
    assert.deepEqual(mergeResults(here, incoming), {
      responses: [12.5, 9.5, null, 14],
      sources: ["entered", "entered", null, "entered"],
      added: 1,
      kept: 1,
    });
  });
});

describe("one of the book's examples, named in a link", () => {
  /** An example as the build writes book/<name>.json. */
  const example = () => ({
    name: "two-factor-supplier",
    title: "Temperature and supplier",
    book: "https://learnche.org/pid/design-analysis-experiments",
    note: "",
    campaign: campaign(),
  });

  const refusedBy = (fn, why) => {
    assert.throws(fn, (err) => {
      assert.match(err.message, /^This design could not be opened: /);
      assert.match(err.message, why);
      return true;
    });
  };

  test("the link names it in its query, ?book=, in words a person can read", () => {
    assert.equal(BOOK_PARAM, "book");
    assert.equal(bookName("pollutant"), "pollutant");
    assert.equal(bookName("two-level-2x2-conversion"), "two-level-2x2-conversion");
  });

  test("a name that is not one the book could print is refused before anything is fetched", () => {
    for (const text of ["", "Pollutant", "../demo", "a--b", "-a", "a b", "a/b", "a%2Fb", "x".repeat(65)]) {
      refusedBy(() => bookName(text), /not the name of an example in the book/);
    }
  });

  test("a link names a part of the page to open at, ?show=, by the part's own name, and no other name is taken", () => {
    assert.equal(SHOW_PARAM, "show");
    assert.equal(REF_PARAM, "ref"); // where a link was posted: the usage report's word, which the page only drops
    assert.equal(partName("best"), "best");
    assert.equal(partName("what-if"), "what-if");
    assert.equal(partName("py-analyse"), "py-analyse");
    for (const text of [null, undefined, "", "Best", "a b", "#best", "best>", "a--b", "x".repeat(41), 7]) assert.equal(partName(text), null);
  });

  test("a link into the book opens in the book's one tab and keeps the tie that finds it again; any other opens a new tab", () => {
    assert.equal(BOOK_TAB, "pid-book");
    for (const href of ["https://learnche.org/pid", "https://learnche.org/pid/", "https://learnche.org/pid/design-analysis-experiments/omars-designs#doe-omars", "https://learnche.org/pid?x=1"]) {
      assert.ok(inBook(href), href);
      assert.deepEqual(tabOf(href), { target: "pid-book", rel: "opener" });
    }
    for (const href of ["https://learnche.org/", "https://learnche.org/pidgin", "https://learnche.org.example/pid", "http://learnche.org/pid", "https://example.org/?to=https://learnche.org/pid", "", null, undefined]) {
      assert.ok(!inBook(href), String(href));
      assert.deepEqual(tabOf(href), { target: "_blank", rel: "noopener" });
    }
  });

  test("only a name the index lists is fetched, as the index gives it", () => {
    const index = { examples: [{ name: "pollutant", title: "Pollutant" }, { name: "web-sales" }] };
    assert.equal(indexedName(index, "web-sales"), "web-sales");
    refusedBy(() => indexedName(index, "no-such-example"), /the book has no example named "no-such-example"/);
    refusedBy(() => indexedName({}, "pollutant"), /no example named/);
    refusedBy(() => indexedName({ examples: [{ name: "../demo" }] }, "../demo"), /no example named/);
  });

  test("the example's campaign is checked as a link's is, and its page in the book kept", () => {
    const checked = checkBookExample(example(), "two-factor-supplier");
    assert.equal(checked.title, "Temperature and supplier");
    assert.equal(checked.book, "https://learnche.org/pid/design-analysis-experiments");
    assert.deepEqual(checked.campaign, checkCampaign(campaign()));
  });

  test("a file that is not the example the link names is refused", () => {
    refusedBy(() => checkBookExample(example(), "another"), /could not be read/);
    refusedBy(() => checkBookExample([], "two-factor-supplier"), /could not be read/);
    refusedBy(() => checkBookExample({ ...example(), book: "javascript:alert(1)" }, "two-factor-supplier"), /not a web address/);
    const later = { ...campaign(), v: CAMPAIGN_VERSION + 1 };
    refusedBy(() => checkBookExample({ ...example(), campaign: later }, "two-factor-supplier"), /could not be opened: it was saved in format/);
  });

  test("a copy saved here is the book's only while its results and model are as the book has them", () => {
    const book = checkCampaign(campaign());
    assert.ok(sameCampaign(checkCampaign(campaign()), book));
    assert.ok(!sameCampaign({ ...book, responses: [12.5, 9.75, 1, 14] }, book), "a result typed in");
    assert.ok(!sameCampaign({ ...book, model: "main_effects" }, book), "another model chosen");
    assert.ok(!sameCampaign({ ...book, title: "Renamed" }, book));
  });
});

describe("a campaign of several responses", () => {
  const COST = { name: "Cost", label: "Cost", units: "$/kg", goal: "minimize" };
  const PURITY = { name: "Purity", label: "Purity", units: "%", goal: "target", target: 99 };

  /** The 2^2 factorial measuring a yield, a cost and a purity: the first response is the study's own, y. */
  function three() {
    const c = campaign();
    c.design.spec.response_info = { label: "Yield", units: "%", goal: "maximize" };
    c.design.spec.responses = [{ name: "y", label: "Yield", units: "%", goal: "maximize" }, COST, PURITY];
    c.design.columns = [...c.design.columns, "Cost", "Purity"];
    c.design.rows = c.design.rows.map((row) => [...row, null, null]);
    c.more_responses = { Cost: [9, null, 8.5, 7], Purity: [98.9, 99.1, null, null] };
    c.more_sources = { Cost: ["entered", null, "entered", "entered"], Purity: ["entered", "entered", null, null] };
    c.more_models = { Cost: "interactions", Purity: { terms: [["T"]] } };
    return c;
  }

  test("terms picked from the results stay marked so in a study and in its link, and nothing else rides along", async () => {
    const c = three();
    c.model = { terms: [["T"], ["T", "Supplier"]], picked: true };
    c.more_models.Purity = { terms: [["T"]], picked: "yes", note: "not a mark this page knows" };
    const back = await unpackCampaign(await packCampaign(c));
    assert.deepEqual(back.model, { terms: [["T"], ["T", "Supplier"]], picked: true });
    assert.deepEqual(back.more_models.Purity, { terms: [["T"]] });
    assert.equal(back.v, checkCampaign(three()).v, "the study's format is the one it had: an earlier page reads the terms");
  });

  test("a link carries every response's results and model, checked", async () => {
    const back = await unpackCampaign(await packCampaign(three()));
    assert.deepEqual(back.design.spec.responses, three().design.spec.responses);
    assert.deepEqual(back.responses, campaign().responses, "the first response's results, where they always were");
    assert.deepEqual(back.more_responses, three().more_responses);
    assert.deepEqual(back.more_sources, three().more_sources);
    assert.deepEqual(back.more_models, three().more_models);
  });

  test("a campaign of one response reads back as before, with nothing about other responses", () => {
    const back = checkCampaign(campaign());
    assert.deepEqual(Object.keys(back), ["v", "title", "design", "responses", "sources", "simulation", "simulate", "model"]);
    assert.equal(back.design.spec.responses, undefined);
  });

  test("a later response without results yet has none, and is analyzed as designed", () => {
    const c = three();
    delete c.more_responses;
    delete c.more_sources;
    delete c.more_models;
    const back = checkCampaign(c);
    assert.deepEqual(back.more_responses, { Cost: [null, null, null, null], Purity: [null, null, null, null] });
    assert.deepEqual(back.more_models, { Cost: "", Purity: "" });
  });

  test("the list describes the first response, as response_info does", () => {
    const c = three();
    c.design.spec.response_info = { label: "Something else" };
    assert.deepEqual(checkCampaign(c).design.spec.response_info, { label: "Yield", units: "%", goal: "maximize" });
  });

  test("a link without its results keeps each response's model, and no result", async () => {
    const shared = shareable(three(), false);
    assert.equal(shared.more_responses, undefined);
    assert.deepEqual(shared.more_models, three().more_models);
    const back = await unpackCampaign(await packCampaign(shared));
    assert.deepEqual(back.more_responses.Cost, [null, null, null, null]);
  });

  test("a campaign whose responses do not hold together is refused, saying why", () => {
    const refused = (change, why) => {
      const c = three();
      change(c);
      assert.throws(() => checkCampaign(c), (err) => err.message.startsWith("This design could not be opened: ") && why.test(err.message));
    };
    refused((c) => (c.design.spec.responses = [COST, PURITY]), /its responses do not start with its response/);
    refused((c) => (c.design.spec.responses = [c.design.spec.responses[0], COST, COST]), /two of its responses share a name/);
    refused((c) => (c.design.spec.responses = [1, 2]), /response 1 is not a response/);
    refused((c) => (c.design.spec.responses = Array(6).fill(COST)), /the responses is too long/);
    refused((c) => (c.design.columns = c.design.columns.filter((name) => name !== "Purity")), /a run does not fill|no column "Purity"/);
    refused((c) => (c.more_responses = { Colour: [1, 2, 3, 4] }), /its results name a response it does not measure/);
    refused((c) => (c.more_responses.Cost = [1, 2]), /its results are not one number, or a blank, per run/);
    refused((c) => (c.more_sources.Cost = ["typed", null, null, null]), /sources are not one per run/);
    refused((c) => (c.simulation = { truth: [], sigma: 1, seed: 1, more: { Colour: { truth: [], sigma: 1, seed: 2 } } }), /simulation names a response/);
  });

  test("a study keeps each response's transform, drops one of a response it no longer measures, refuses one it does not know", () => {
    const c = three();
    c.design.spec.analysis_transforms = { Cost: "log", Gone: "sqrt" };
    assert.deepEqual(checkCampaign(c).design.spec.analysis_transforms, { Cost: "log" });
    c.design.spec.analysis_transforms = { Gone: "sqrt" };
    assert.equal(checkCampaign(c).design.spec.analysis_transforms, undefined);
    c.design.spec.analysis_transforms = { Cost: "exp" };
    assert.throws(() => checkCampaign(c), /the transform "exp" is unknown/);
  });

  test("each response's simulated process travels with its noise and seed", () => {
    const c = three();
    const process = (seed) => ({ truth: [{ term: "Intercept", coefficient: 50 }], sigma: 1, seed, equation: "y = 50", inactive: ["T"] });
    c.simulation = { scenario: "reactor", label: "Reactor yield", ...process(1), more: { Cost: process(1001) } };
    const back = checkCampaign(c);
    assert.equal(back.simulation.more.Cost.seed, 1001);
    assert.deepEqual(back.simulation.more.Cost.inactive, ["T"]);
  });

  test("a run is done when every response has its result", () => {
    assert.deepEqual(campaignDone(checkCampaign(three())), [true, false, false, false]);
    assert.deepEqual(campaignDone(checkCampaign(campaign())), [true, true, false, true], "one response: its results");
    assert.equal(progress(campaignDone(checkCampaign(three())).map((done) => (done ? true : null))), "4 runs, 1 results in");
  });

  test("the same design is recognized whatever its results, and a study of one response keys as before", () => {
    const here = three();
    const back = three();
    back.more_responses = { Cost: [1, 2, 3, 4], Purity: [1, 2, 3, 4] };
    assert.equal(designKey(here.design), designKey(back.design));
    assert.notEqual(designKey(here.design), designKey(campaign().design), "another response is another study");
    assert.equal(
      designKey(campaign().design),
      JSON.stringify([
        "full_factorial",
        [
          [150, 200],
          ["A", "B"],
        ],
        "y",
        ["Std order", "Run order", 0, 1, "y"],
        campaign().design.rows.map((row) => row.slice(0, 4)),
      ]),
    );
  });

  test("results that come back by link fill each response's runs without a result here", () => {
    const here = checkCampaign(three());
    const incoming = checkCampaign(three());
    incoming.responses = [12.5, 9.75, 11, 14];
    incoming.sources = ["entered", "entered", "entered", "entered"];
    incoming.more_responses = { Cost: [9, 7.5, 8.5, 6], Purity: [98.9, 99.1, 99.2, null] };
    incoming.more_sources = { Cost: ["entered", "entered", "entered", "entered"], Purity: ["entered", "entered", "entered", null] };
    const merged = mergeResults(here, incoming);
    assert.deepEqual(merged.responses, [12.5, 9.75, 11, 14]);
    assert.deepEqual(merged.more_responses, { Cost: [9, 7.5, 8.5, 7], Purity: [98.9, 99.1, 99.2, null] });
    assert.equal(merged.added, 3, "one yield, one cost, one purity");
    assert.equal(merged.kept, 1, "the last run's cost here differs from the link's, and stays");
  });

  test("the book's example is the same campaign only with the same results for every response", () => {
    const a = checkCampaign(three());
    const b = checkCampaign(three());
    assert.ok(sameCampaign(a, b));
    b.more_responses.Cost[1] = 1;
    assert.ok(!sameCampaign(a, b));
  });

  test("what the reader set of each goal in the balance travels with the campaign, checked", async () => {
    const c = three();
    c.goals = { y: { low: 60, importance: 5 }, Cost: { high: 8.75, shape: "more" } };
    const back = await unpackCampaign(await packCampaign(c));
    assert.deepEqual(back.goals, c.goals);
    const smooth = { ...three(), goals: { Cost: { shape: "smooth" } } };
    assert.deepEqual(checkCampaign(smooth).goals, smooth.goals, "the smooth curve is a shape a study keeps");
    assert.equal(checkCampaign(smooth).v, SMOOTH_FORMAT, "in a format of its own: an earlier page does not know the shape");
    assert.ok(CAMPAIGN_VERSION >= SMOOTH_FORMAT, "the page reads it");
    assert.equal(studyFormat(three().design.spec, { goals: smooth.goals }), SMOOTH_FORMAT);
    assert.equal(studyFormat(three().design.spec, { goals: c.goals }), 1, "a goal of another shape keeps the study's format");
    assert.ok(back.v < SMOOTH_FORMAT, "and so does the study read back");
    assert.deepEqual(shareable(c, false).goals, c.goals, "a link without results keeps them too");
    assert.equal(checkCampaign(three()).goals, undefined, "none set: none kept");
    assert.deepEqual(GOAL_SHAPES, ["less", "even", "more", "much_more", "smooth"]);
    const refused = (goals, why) => {
      const d = three();
      d.goals = goals;
      assert.throws(() => checkCampaign(d), (err) => why.test(err.message));
    };
    refused({ Colour: { low: 1 } }, /its goals name a response it does not measure/);
    refused({ Cost: 3 }, /the goal of Cost is not one/);
    refused({ Cost: { high: "8" } }, /the acceptable range of Cost is not a number/);
    refused({ Cost: { importance: 6 } }, /the importance of Cost is not 1 to 5/);
    refused({ Cost: { shape: "steep" } }, /the shape of Cost's desirability is unknown/);
  });
});

describe("each study is saved in the lowest format that holds it", () => {
  /** The fixture's study with one factor: the supplier alone, at its two levels. */
  function oneFactor() {
    const data = campaign();
    const spec = { ...data.design.spec, factors: data.design.spec.factors.slice(1), model: "main_effects" };
    const columns = ["Std order", "Run order", "Supplier", "y"];
    const rows = data.design.rows.map(([std, run, , supplier, y]) => [std, run, supplier, y]);
    return { ...data, v: ONE_FACTOR_FORMAT, model: "", design: { ...data.design, spec, columns, rows, model: "main_effects" } };
  }

  /** The fixture's study with the supplier one of three: A, B or C. */
  function threeSuppliers() {
    const data = campaign();
    const supplier = { name: "Supplier", type: "categorical", levels: ["A", "B", "C"], units: "" };
    const spec = { ...data.design.spec, factors: [data.design.spec.factors[0], supplier] };
    return { ...data, v: LEVELS_FORMAT, design: { ...data.design, spec } };
  }

  test("a study of one factor is format 2, which a page of format 1 refuses in a sentence", () => {
    assert.equal(ONE_FACTOR_FORMAT, 2);
    assert.equal(studyFormat(oneFactor().design.spec), ONE_FACTOR_FORMAT);
    assert.equal(checkCampaign(oneFactor()).v, ONE_FACTOR_FORMAT);
  });

  test("a study of more factors keeps format 1, so a page of format 1 still opens it", () => {
    assert.equal(studyFormat(campaign().design.spec), 1);
    assert.equal(checkCampaign(campaign()).v, 1);
    assert.equal(checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION }).v, 1, "read at any format the page knows");
  });

  test("a study of one factor saved before this format still opens, and is saved in its own", () => {
    assert.equal(checkCampaign({ ...oneFactor(), v: 1 }).v, ONE_FACTOR_FORMAT);
  });

  test("a factor that lists its levels is format 3, kept with its type and levels", () => {
    const checked = checkCampaign(threeSuppliers());
    assert.equal(checked.v, LEVELS_FORMAT);
    assert.deepEqual(checked.design.spec.factors[1], { name: "Supplier", type: "categorical", levels: ["A", "B", "C"], units: "" });
    const lots = { name: "Supplier", type: "categorical", levels: ["1", "2"], units: "" };
    const data = threeSuppliers();
    data.design.spec.factors[1] = lots;
    const two = checkCampaign(data);
    assert.deepEqual(two.design.spec.factors[1], { ...lots, low: "1", high: "2" }, "two levels are its low and high too");
    assert.equal(two.v, LEVELS_FORMAT, "labels that read as numbers need the format that keeps them labels");
  });

  test("a factor's levels are two to eight labels, each once, or the study is refused", () => {
    const withLevels = (levels, type = "categorical") => {
      const data = threeSuppliers();
      const factors = [data.design.spec.factors[0], { ...data.design.spec.factors[1], type, levels }];
      return { ...data, design: { ...data.design, spec: { ...data.design.spec, factors } } };
    };
    assert.throws(() => checkCampaign(withLevels(["A"])), /factor 2's levels are not two or more labels, each once/);
    assert.throws(() => checkCampaign(withLevels(["A", "B", "A"])), /each once/);
    assert.throws(() => checkCampaign(withLevels("ABC")), /factor 2's levels is not a list/);
    assert.throws(() => checkCampaign(withLevels([..."ABCDEFGHI"])), /factor 2's levels is too long/);
    assert.throws(() => checkCampaign(withLevels(["A", 2])), /a level of factor 2 is not text/);
    assert.throws(() => checkCampaign(withLevels(["A", "B"], "ordinal")), /factor 2's type is unknown/);
  });

  test("two studies differ when their levels do, though the run sheets read alike", () => {
    const other = threeSuppliers();
    other.design.spec.factors[1] = { ...other.design.spec.factors[1], levels: ["A", "B", "D"] };
    assert.notEqual(designKey(threeSuppliers().design), designKey(other.design));
  });
});

/**
 * A screening study of k numeric factors X1 to Xk in eight runs, with every response a study can measure, in two
 * blocks, a confirmation run, and results simulated from a process in the first three factors: the run sheet holds
 * every kind of column it can.
 */
function screening(k) {
  const names = Array.from({ length: k }, (_, i) => `X${i + 1}`);
  const responses = ["y", "y2", "y3", "y4", "y5"];
  const columns = ["Std order", "Run order", "Block", ...names, ...responses, "Confirmation run"];
  const rows = Array.from({ length: 8 }, (_, run) => [
    run + 1,
    run + 1,
    1 + (run % 2),
    ...names.map((_, j) => ((run >> j % 3) & 1 ? 1 : -1) * (j % 2 ? -1 : 1)),
    ...responses.map(() => null),
    null,
  ]);
  const simulation = {
    scenario: "main_effects",
    label: "Main effects only",
    sigma: 1,
    seed: 3,
    equation: "y = 50 + 3·X1 - 2·X2 + 1.5·X3",
    inactive: names.slice(3),
    truth: [
      { term: "Intercept", coefficient: 50 },
      { term: "X1", coefficient: 3 },
      { term: "X2", coefficient: -2 },
      { term: "X3", coefficient: 1.5 },
    ],
  };
  return {
    v: MANY_FACTORS_FORMAT,
    title: `Plackett-Burman screening in ${k} factors`,
    design: {
      spec: {
        version: 1,
        design_type: "plackett_burman",
        factors: names.map((name) => ({ name, low: 0, high: 10, units: "u" })),
        response: "y",
        responses: responses.map((name) => ({ name })),
        model: "main_effects",
        options: { random_state: 7, n_blocks: 2 },
      },
      columns,
      rows,
      model: "main_effects",
      n_runs: 8,
      facts: { center_runs: 0, notes: [] },
      outside_range: [...names],
    },
    responses: [50, 52, 48, 51, 49, 53, 47, 50],
    sources: Array(8).fill("simulated"),
    simulation,
    simulate: { scenario: "main_effects", sigma: 1, seed: 3 },
    model: { terms: [...names.map((n) => [n]), ["X1", "X2"]] },
  };
}

describe("a study of more factors than an earlier page reads", () => {
  for (const k of [13, 24, 40]) {
    test(`a screening study of ${k} factors opens whole, in the format that holds it`, async () => {
      const checked = checkCampaign(screening(k));
      assert.equal(checked.v, MANY_FACTORS_FORMAT);
      assert.equal(checked.design.spec.factors.length, k);
      assert.deepEqual(checked.simulation.inactive, screening(k).simulation.inactive, "every factor the process leaves out");
      assert.deepEqual(checked.design.outside_range, screening(k).design.outside_range);
      assert.deepEqual(checked.model, screening(k).model, "the main effects, and the interaction the reader named");
      const back = await unpackCampaign(await packCampaign(shareable(checked, true)));
      assert.deepEqual(back, checked, "a link carries it as it is");
    });
  }

  test("format 4 is later than any an earlier page reads, so that page refuses the study by its format", () => {
    assert.equal(MANY_FACTORS_FORMAT, LEVELS_FORMAT + 1);
    assert.ok(CAMPAIGN_VERSION >= MANY_FACTORS_FORMAT, "this page reads it");
    assert.equal(FEW_FACTORS, 12, "the factor list an earlier page holds");
    for (const k of [13, 24, 40]) assert.equal(studyFormat(screening(k).design.spec), MANY_FACTORS_FORMAT);
    const levels = screening(13).design.spec;
    levels.factors[0] = { name: "X1", type: "categorical", levels: ["A", "B", "C"], units: "" };
    assert.equal(studyFormat(levels), MANY_FACTORS_FORMAT, "with a factor that lists its levels too");
  });

  test("a study of 12 factors keeps the format it had, so an earlier page still opens it", () => {
    const data = screening(13);
    const spec = { ...data.design.spec, factors: data.design.spec.factors.slice(0, FEW_FACTORS) };
    assert.equal(studyFormat(spec), 1);
  });

  test("a study of more factors than a study holds is refused", () => {
    assert.equal(FACTORS_HELD, 40);
    const data = screening(40);
    data.design.spec.factors.push({ name: "X41", low: 0, high: 10, units: "u" });
    assert.throws(() => checkCampaign(data), /the factor list is too long/);
  });
});

describe("settings kept from the what-if panel", () => {
  /** The study, with two sets of settings kept under their names. */
  const withKept = () => ({
    ...campaign(),
    what_if: [
      { name: "Cooler, more pressure", settings: { T: 175, Supplier: "B" } },
      { name: "Hot", settings: { T: 200, Supplier: "A" } },
    ],
  });

  test("are kept with the study, in the format that holds them, and only then", () => {
    const checked = checkCampaign(withKept());
    assert.deepEqual(checked.what_if, withKept().what_if);
    assert.equal(checked.v, WHAT_IF_FORMAT);
    assert.equal(WHAT_IF_FORMAT, MANY_FACTORS_FORMAT + 1, "later than any an earlier page reads");
    assert.equal(studyFormat(campaign().design.spec, withKept()), WHAT_IF_FORMAT);
    assert.equal(checkCampaign({ ...campaign(), what_if: [] }).v, 1, "none kept: the format the study had");
    assert.equal(checkCampaign({ ...campaign(), what_if: [] }).what_if, undefined);
    assert.equal(checkCampaign({ ...campaign(), what_if: null }).what_if, undefined);
  });

  test("go out and back through a link, with its results or without", async () => {
    const checked = checkCampaign(withKept());
    for (const withResults of [true, false]) {
      const carried = shareable(checked, withResults);
      assert.deepEqual(carried.what_if, withKept().what_if, "they are settings: what they predict comes from the results");
      const back = await unpackCampaign(await packCampaign(carried));
      assert.deepEqual(back.what_if, withKept().what_if);
      assert.equal(back.v, WHAT_IF_FORMAT);
    }
    assert.equal(shareable(checkCampaign(campaign()), true).what_if, undefined);
  });

  test("are checked for their shape: a setting the factors no longer have still opens, to be judged where it is listed", () => {
    const edited = withKept();
    edited.what_if[0].settings = { T: 260, Supplier: "C", Gone: 1 };
    assert.deepEqual(checkCampaign(edited).what_if[0].settings, { T: 260, Supplier: "C", Gone: 1 });
  });

  test("that are not settings are refused, saying why", () => {
    const refused = (whatIf, why) => assert.throws(() => checkCampaign({ ...campaign(), what_if: whatIf }), why);
    refused({ name: "Hot" }, /the kept settings is not a list/);
    refused([{ name: "Hot" }], /kept settings 1 are not a name and settings/);
    refused([{ name: "", settings: { T: 175 } }], /the name of kept settings 1 is not one line/);
    refused([{ name: "Two\nlines", settings: { T: 175 } }], /not one line of text/);
    refused([{ name: "x".repeat(SCENARIOS_HELD.name + 1), settings: {} }], /the name of kept settings 1 is not text/);
    refused([{ name: "Hot", settings: { T: [1] } }], /the setting of T is neither a number nor a label/);
    refused([{ name: "Hot", settings: { T: Infinity } }], /the setting of T is neither a number nor a label/);
    refused(
      [
        { name: "Hot", settings: { T: 200 } },
        { name: "Hot", settings: { T: 150 } },
      ],
      /two of its kept settings share a name/,
    );
    const many = Array.from({ length: SCENARIOS_HELD.count + 1 }, (_, i) => ({ name: `Settings ${i + 1}`, settings: { T: 175 } }));
    refused(many, /the kept settings is too long/);
    assert.equal(checkCampaign({ ...campaign(), what_if: many.slice(1) }).what_if.length, SCENARIOS_HELD.count);
  });
});

describe("a curve each run gives", () => {
  const curve = { label: "Colour", units: "AU", argument: { label: "Time", units: "min", values: [0, 5, 10] } };
  /** The study, measuring a curve on each run: two runs read, one with a point missed, two still to do. */
  const withCurves = () => {
    const data = campaign();
    data.design.spec.curve = structuredClone(curve);
    return { ...data, curves: [[0, 1.2, 1.5], [0, null, 1.1], null, null] };
  };

  test("is kept with the study, in the format that holds it, and only a study that measures one has it", () => {
    const checked = checkCampaign(withCurves());
    assert.deepEqual(checked.design.spec.curve, curve);
    assert.deepEqual(checked.curves, withCurves().curves);
    assert.equal(checked.v, CURVE_FORMAT);
    assert.equal(CURVE_FORMAT, WHAT_IF_FORMAT + 1, "later than any an earlier page reads");
    assert.ok(CAMPAIGN_VERSION >= CURVE_FORMAT, "the page reads it");
    assert.equal(checkCampaign(campaign()).curves, undefined);
    const unread = withCurves();
    delete unread.curves;
    assert.deepEqual(checkCampaign(unread).curves, [null, null, null, null], "described, but no run read yet");
  });

  test("goes out through a link with the results, and comes back into the same study", () => {
    const checked = checkCampaign(withCurves());
    assert.deepEqual(shareable(checked, true).curves, checked.curves);
    assert.equal(shareable(checked, false).curves, undefined, "a curve is a result");
    assert.ok(!sameCampaign(checked, { ...checked, curves: [null, null, null, null] }));
    const here = { ...checked, curves: [[0, 1, 1.4], null, null, null] };
    const merged = mergeResults(here, checked);
    assert.deepEqual(merged.curves, [[0, 1, 1.4], [0, null, 1.1], null, null], "a run read here keeps its curve");
    assert.equal(merged.added, 1);
    assert.equal(merged.kept, 1);
  });

  test("that is not a curve is refused, saying why", () => {
    const refused = (change, why) => {
      const data = withCurves();
      change(data);
      assert.throws(() => checkCampaign(data), why);
    };
    refused((d) => (d.design.spec.curve = { label: "Colour" }), /its curve is not one/);
    refused((d) => (d.design.spec.curve.argument.values = [0, 10, 5]), /each above the one before/);
    refused((d) => (d.design.spec.curve.argument.values = [0, 1]), /3 or more numbers/);
    const many = Array.from({ length: CURVE_POINTS_HELD + 1 }, (_, i) => i);
    refused((d) => (d.design.spec.curve.argument.values = many), /the points along its curve is too long/);
    refused((d) => (d.curves = [[0, 1, 2]]), /its curves are not one per run/);
    refused((d) => (d.curves[0] = [0, "high", 2]), /not one number, or a blank, per point/);
    refused((d) => (d.curves[0] = [0, 1]), /not one number, or a blank, per point/);
  });
});

describe("a design that sets a factor once for a group of runs", () => {
  const split = () => {
    const made = campaign();
    made.design.spec.options = { ...made.design.spec.options, hard_to_change: [made.design.spec.factors[0].name] };
    return made;
  };

  test("the study keeps the factors that are hard to change, in a format of its own", async () => {
    const { WHOLE_PLOT_FORMAT } = await import("../../../web/campaign.js");
    const read = checkCampaign({ ...split(), v: WHOLE_PLOT_FORMAT });
    assert.deepEqual(read.design.spec.options.hard_to_change, [split().design.spec.factors[0].name]);
    assert.equal(read.v, WHOLE_PLOT_FORMAT);
    assert.ok(CAMPAIGN_VERSION >= WHOLE_PLOT_FORMAT, "the page reads it");
  });

  test("a list that is not of names is refused", () => {
    const bad = (value) => {
      const made = split();
      made.design.spec.options.hard_to_change = value;
      return () => checkCampaign({ ...made, v: CAMPAIGN_VERSION });
    };
    assert.throws(bad("T"), /the factors that are hard to change/);
    assert.throws(bad([1]), /a factor that is hard to change/);
  });

  test("a design with two kinds of plot keeps the factors that are very hard to change, in a format of its own", async () => {
    const { TWO_PLOTS_FORMAT } = await import("../../../web/campaign.js");
    const made = split();
    const [first, second] = made.design.spec.factors.map((f) => f.name);
    made.design.spec.options = { ...made.design.spec.options, very_hard_to_change: [first], hard_to_change: [second], crossed: true };
    const read = checkCampaign({ ...made, v: TWO_PLOTS_FORMAT });
    assert.deepEqual(read.design.spec.options, made.design.spec.options);
    assert.equal(read.v, TWO_PLOTS_FORMAT, "an earlier page would not read the second column of plots");
    assert.ok(CAMPAIGN_VERSION >= TWO_PLOTS_FORMAT, "the page reads it");
    made.design.spec.options.very_hard_to_change = [2];
    assert.throws(() => checkCampaign({ ...made, v: CAMPAIGN_VERSION }), /a factor that is very hard to change/);
    made.design.spec.options = { ...made.design.spec.options, very_hard_to_change: [first], crossed: "false" };
    assert.throws(() => checkCampaign({ ...made, v: CAMPAIGN_VERSION }), /setting crossed is not true or false/);
  });
});

describe("a study's settings", () => {
  test("a study keeps its settings, in a format of its own, and a study with none keeps its earlier format", async () => {
    const { SETTINGS_FORMAT } = await import("../../../web/campaign.js");
    const read = checkCampaign({ ...campaign(), v: SETTINGS_FORMAT, settings: { colour_map: "lajolla" } });
    assert.deepEqual(read.settings, { colour_map: "lajolla" });
    assert.equal(read.v, SETTINGS_FORMAT);
    assert.ok(CAMPAIGN_VERSION >= SETTINGS_FORMAT, "the page reads it");
    for (const none of [undefined, null, {}]) {
      const plain = checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, settings: none });
      assert.equal(plain.settings, undefined);
      assert.equal(plain.v, 1);
    }
  });

  test("a setting this page does not know is kept as it came, so a later page's study opens and is saved whole", () => {
    const later = { colour_map: "a map of a later page", decimal_comma: true, digits_shown: 4 };
    assert.deepEqual(checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, settings: later }).settings, later);
  });

  test("settings that are not short values under plain names are refused", () => {
    const with_ = (settings) => () => checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, settings });
    assert.throws(with_(["lajolla"]), /its settings are not settings/);
    assert.throws(with_({ "Colour Map": "lajolla" }), /has no name the page reads/);
    assert.throws(with_({ __proto__x: 1 }), /has no name the page reads/);
    assert.throws(with_({ colour_map: { name: "lajolla" } }), /its setting colour_map is not a value/);
    assert.throws(with_({ colour_map: "x".repeat(65) }), /its setting colour_map is not a value/);
    assert.throws(with_(Object.fromEntries(Array.from({ length: 33 }, (_, i) => [`s${"a".repeat(i + 1)}`, 1]))), /too many/);
  });

  test("a study judged at a level of its own is saved in a later format, which a page from before the setting refuses", async () => {
    const { SETTINGS_FORMAT, SIGNIFICANCE_FORMAT } = await import("../../../web/campaign.js");
    const strict = checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, settings: { colour_map: "lajolla", significance_level: 0.01 } });
    assert.equal(strict.settings.significance_level, 0.01);
    assert.equal(strict.v, SIGNIFICANCE_FORMAT);
    assert.ok(SIGNIFICANCE_FORMAT > SETTINGS_FORMAT, "the page of format 12 reads formats 1 to 12, so it refuses this one");
    assert.ok(CAMPAIGN_VERSION >= SIGNIFICANCE_FORMAT, "the page reads it");
  });

  test("a level this page does not offer is refused, and never judged at another", () => {
    for (const level of [0.02, 0.5, "0.01", true]) {
      const read = () => checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, settings: { significance_level: level } });
      assert.throws(read, /a significance level this page does not offer/);
    }
  });
});

describe("a factor's possible range", () => {
  const ranged = (possible) => {
    const made = campaign();
    made.design.spec.possible = possible;
    return made;
  };
  const numeric = () => campaign().design.spec.factors.find((f) => typeof f.low === "number").name;

  test("a study keeps each factor's possible range, in a format of its own", async () => {
    const { POSSIBLE_FORMAT } = await import("../../../web/campaign.js");
    const possible = { [numeric()]: [0, null] };
    assert.equal(studyFormat(ranged(possible).design.spec, {}), POSSIBLE_FORMAT);
    const read = checkCampaign({ ...ranged(possible), v: POSSIBLE_FORMAT });
    assert.deepEqual(read.design.spec.possible, possible);
    assert.ok(CAMPAIGN_VERSION >= POSSIBLE_FORMAT, "the page reads it");
    const blank = checkCampaign({ ...ranged({ [numeric()]: [null, null] }), v: POSSIBLE_FORMAT });
    assert.equal(blank.design.spec.possible, undefined, "a range of two blanks is none");
  });

  test("a possible range of no numeric factor, or not of two numbers or blanks, is refused", () => {
    for (const possible of [{ Z: [0, 1] }, { [numeric()]: [0] }, { [numeric()]: ["a", 1] }, [0, 1]]) {
      const read = () => checkCampaign({ ...ranged(possible), v: CAMPAIGN_VERSION });
      assert.throws(read, /possible range/, JSON.stringify(possible));
    }
  });
});

describe("a study's trade-off chart", () => {
  test("a study keeps what its trade-off chart shows, in a format of its own", async () => {
    const { TRADE_FORMAT } = await import("../../../web/campaign.js");
    const trade = { across: "y", up: "y", colour: "(D)", limits: { y: [null, 21.5] }, levels: { Supplier: "B" }, chosen: { T: 160, Supplier: "B" } };
    const read = checkCampaign({ ...campaign(), v: TRADE_FORMAT, trade });
    assert.deepEqual(read.trade, trade);
    assert.equal(read.v, TRADE_FORMAT);
    assert.ok(CAMPAIGN_VERSION >= TRADE_FORMAT, "the page reads it");
    assert.equal(checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION }).trade, undefined, "a study with none keeps its format");
  });

  test("a trade-off chart that is not one of the study's is refused", () => {
    const read = (trade) => () => checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, trade });
    assert.throws(read("y"), /its trade-off chart is not described/);
    assert.throws(read({ across: "Not measured" }), /across axis is no response it measures/);
    assert.throws(read({ colour: "Not measured" }), /colored by no response it measures/);
    assert.throws(read({ limits: { y: [1] } }), /the trade-off limit of y is not its two ends/);
    assert.throws(read({ levels: { T: "A" } }), /drawn at no level of T/);
    assert.throws(read({ levels: { Supplier: "C" } }), /drawn at no level of Supplier/);
    assert.throws(read({ chosen: { T: "hot" } }), /choice sets "T" to no value it takes/);
    assert.throws(read({ chosen: { Nothing: 1 } }), /choice sets "Nothing" to no value it takes/);
  });
});

describe("a run made at settings that differ from the plan", () => {
  const off = () => ({ ...campaign(), planned: { 1: { T: 150 } } });

  test("the study keeps the planned setting, in a format of its own", async () => {
    const { PLANNED_FORMAT } = await import("../../../web/campaign.js");
    const read = checkCampaign({ ...off(), v: PLANNED_FORMAT });
    assert.deepEqual(read.planned, { 1: { T: 150 } });
    assert.equal(read.v, PLANNED_FORMAT);
    assert.ok(CAMPAIGN_VERSION >= PLANNED_FORMAT, "the page reads it");
    assert.equal(checkCampaign(campaign()).planned, undefined, "a study on its plan holds none, in its earlier format");
  });

  test("a planned setting of a run or a factor the study lacks is refused", () => {
    const with_ = (planned) => () => checkCampaign({ ...campaign(), v: CAMPAIGN_VERSION, planned });
    assert.throws(with_({ 4: { T: 150 } }), /a run the run sheet does not have/);
    assert.throws(with_({ 1: { Supplier: 150 } }), /a factor that takes no number/);
    assert.throws(with_({ 1: { T: "150" } }), /not a number/);
    assert.throws(with_([150]), /not listed by run/);
  });
});

describe("a move's price, and the campaign's runs so far", () => {
  test("a move's runs are stated beside the runs the study has already", () => {
    assert.equal(priceWords(8, 15), "8 more runs: 23 in this study");
    assert.equal(priceWords(1, 15), "1 more run: 16 in this study");
  });

  test("a new study's runs are its own, and nothing is added up", () => {
    assert.equal(priceWords(15), "15 runs");
    assert.equal(priceWords(1), "1 run");
  });

  test("the campaign counts every run of every round this browser keeps", () => {
    const round = (number, runs) => ({ round: number, record: { design: { rows: Array(runs).fill([]) } } });
    assert.equal(campaignSoFar([round(1, 15), round(2, 11)]), "26 runs so far in this campaign, over 2 rounds.");
    // Two studies built on the same round are one round, and both are counted.
    assert.equal(campaignSoFar([round(1, 15), round(2, 11), round(2, 8)]), "34 runs so far in this campaign, over 2 rounds.");
  });

  test("a round that is not in this browser is not counted, and the words say so", () => {
    const rounds = [{ round: 1 }, { round: 2, record: { design: { rows: Array(11).fill([]) } } }];
    assert.equal(
      campaignSoFar(rounds),
      "At least 11 runs so far in this campaign, over 2 rounds. A round that is not in this browser is not counted.",
    );
  });
});

describe("the runs along a path of steepest ascent", () => {
  const up = { goal: "maximize" };
  test("no run made: the first is next", () => {
    assert.deepEqual(pathVerdict([null, null, null, null], up), { best: null, worse: null, next: 0 });
    assert.deepEqual(pathVerdict([], up), { best: null, worse: null, next: null });
  });
  test("each run better than the one before: the last made is the best, and the next is made", () => {
    assert.deepEqual(pathVerdict([70, 75, null, null], up), { best: 1, worse: null, next: 2 });
    assert.deepEqual(pathVerdict([70, 75, 78, 80], up), { best: 3, worse: null, next: null });
  });
  test("the path stops at the first run that does worse than the run before it", () => {
    assert.deepEqual(pathVerdict([70, 75, 60, null], up), { best: 1, worse: 2, next: null });
    assert.deepEqual(pathVerdict([70, 75, 60, 99], up), { best: 1, worse: 2, next: null }, "a run made after it does not restart the path");
    assert.deepEqual(pathVerdict([70, 60], up), { best: 0, worse: 1, next: null });
  });
  test("a run left out stops the reading there: the runs are made in order", () => {
    assert.deepEqual(pathVerdict([70, null, 90, null], up), { best: 0, worse: null, next: 1 });
  });
  test("the goal decides what better is", () => {
    assert.deepEqual(pathVerdict([9, 7, 8], { goal: "minimize" }), { best: 1, worse: 2, next: null });
    assert.deepEqual(pathVerdict([40, 48, 53], { goal: "target", target: 50 }), { best: 1, worse: 2, next: null });
    assert.deepEqual(pathVerdict([40, 48], { goal: "learn" }), { best: null, worse: null, next: 0 }, "a goal that names no best");
  });
});

describe("how each run is made", () => {
  const told = (procedure) => ({ ...campaign(), procedure });
  const steps = "Heat to the set temperature.\nHold for 10 minutes, then take the sample.";

  test("is kept in a format of its own, which a page from before it refuses", () => {
    const kept = checkCampaign(told(steps));
    assert.equal(kept.procedure, steps, "as typed, its lines too");
    assert.equal(kept.v, PROCEDURE_FORMAT);
    assert.ok(CAMPAIGN_VERSION >= PROCEDURE_FORMAT, "the page reads it");
    assert.equal(studyFormat(campaign().design.spec, { procedure: steps }), PROCEDURE_FORMAT);
  });

  test("is optional: a study with none is saved as it was before", () => {
    for (const none of [undefined, null, ""]) {
      const kept = checkCampaign(told(none));
      assert.equal("procedure" in kept, false);
      assert.equal(kept.v, 1);
    }
  });

  test("is text of at most PROCEDURE_HELD characters", () => {
    assert.equal(checkCampaign(told("x".repeat(PROCEDURE_HELD))).procedure.length, PROCEDURE_HELD);
    assert.throws(() => checkCampaign(told("x".repeat(PROCEDURE_HELD + 1))), /its procedure is not text/);
    assert.throws(() => checkCampaign(told(["step 1"])), /its procedure is not text/);
  });

  test("goes with a shared study, with its results or without", () => {
    const kept = checkCampaign(told(steps));
    assert.equal(shareable(kept, false).procedure, steps);
    assert.equal(shareable(kept, true).procedure, steps);
    assert.equal("procedure" in shareable(checkCampaign(campaign()), true), false);
  });
});

describe("a brief in a link: what a study measures and changes, for the reader to check", () => {
  const brief = () => ({
    brief: BRIEF_FORMAT,
    factors: [
      { name: "Temperature", low: 120, high: 150, units: "degC" },
      { name: "Catalyst", type: "categorical", levels: ["A", "B", "C"] },
    ],
    responses: [
      { name: "Yield of product", units: "%", goal: "maximize" },
      { name: "Cost", goal: "target", target: 12.5 },
    ],
    constraints: ["Temperature <= 140"],
    aim: "interactions",
  });
  const refused = (data, why) =>
    assert.throws(
      () => checkBrief(data),
      (err) => err.message.startsWith("This design could not be opened: ") && why.test(err.message),
    );

  test("its key is not a study's", () => assert.equal(BRIEF_KEY, "#b="));

  test("it comes back as the page keeps a brief: the first response apart, each limit as its text", () => {
    assert.deepEqual(checkBrief(brief()), {
      response: { label: "Yield of product", units: "%", goal: "maximize", target: "", typical: "", noise: "", smallest_change: "" },
      responses: [{ label: "Cost", units: "", goal: "target", target: "12.5" }],
      factors: [
        { name: "Temperature", low: 120, high: 150, units: "degC" },
        { name: "Catalyst", type: "categorical", levels: ["A", "B", "C"], units: "" },
      ],
      aim: "interactions",
      limits: [{ expression: "Temperature <= 140" }],
      design: null,
      builds_on: [],
    });
  });

  test("the limits and the aim are its own to leave out", () => {
    const { constraints, aim, ...plain } = brief();
    const read = checkBrief(plain);
    assert.deepEqual([read.limits, read.aim], [[], null]);
    assert.equal(checkBrief({ ...plain, responses: [{ name: "y" }] }).response.goal, "learn");
  });

  test("packed as a study's link is, it unpacks to the same brief", async () => {
    const bytes = new Blob([JSON.stringify(brief())]).stream().pipeThrough(new CompressionStream("deflate-raw"));
    const text = toBase64Url(new Uint8Array(await new Response(bytes).arrayBuffer()));
    assert.deepEqual(await unpackBrief(text), checkBrief(brief()));
    await assert.rejects(unpackBrief(text.slice(0, 30)), /cut or changed/);
  });

  test("a study's link is no brief, and a brief of a later format is not guessed at", () => {
    refused(campaign(), /the link holds no study/);
    refused({ ...brief(), brief: "1" }, /the link holds no study/);
    refused({ ...brief(), brief: BRIEF_FORMAT + 1 }, /a later format \(2\) than this page reads \(1\)/);
  });

  test("a part the page cannot read refuses the whole brief", () => {
    refused({ ...brief(), factors: [] }, /names no factor, or no response/);
    refused({ ...brief(), responses: [] }, /names no factor, or no response/);
    refused({ ...brief(), factors: "T" }, /the list of factors is not a list/);
    refused({ ...brief(), factors: Array.from({ length: FACTORS_HELD + 1 }, (_, i) => ({ name: `x${i}`, low: 0, high: 1 })) }, /the list of factors is too long/);
    refused({ ...brief(), factors: [{ name: "T", low: 1 }] }, /factor 1's high level/);
    refused({ ...brief(), factors: [{ name: "C", type: "mixture", low: 0, high: 1 }] }, /factor 1's type is unknown/);
    refused({ ...brief(), responses: [{ units: "%" }] }, /response 1's name is not text/);
    refused({ ...brief(), responses: [{ name: "y", goal: "best" }] }, /response 1's goal/);
    refused({ ...brief(), responses: [{ name: "y", goal: "target" }] }, /needs a target/);
    refused({ ...brief(), responses: [{ name: "y", goal: "maximize", target: 3 }] }, /needs a target/);
    refused({ ...brief(), constraints: ["T <= 1\nP >= 2"] }, /limit 1 is not one line of text/);
    refused({ ...brief(), constraints: Array(9).fill("Temperature <= 140") }, /the limits on the settings is too long/);
    refused({ ...brief(), aim: "everything" }, /not an aim this page knows/);
  });

  test("every aim the page offers is one a brief can have", () => {
    for (const aim of AIMS) assert.equal(checkBrief({ ...brief(), aim }).aim, aim);
  });
});
