// A reader's own report on the review page (web/second-opinion/own.js): what it asks of the relay, how it carries a review
// to its end, and the study its link opens.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { describe, test } from "node:test";

import { LINK_KEY, unpackCampaign } from "../../../web/campaign.js";
import { AGAIN, ANSWER_MS, MAX_FILE, PARTS, QUIT, RECORD_MOST, RELAY, SITE, STILL, STILL_MOST, TURN_MS, ask, cells, converse, door, kept, linkTo, lost, patiently, present, same, sentence, shaped, studyOf, unanswered, unheard, writing } from "../../../web/second-opinion/own.js";

/** An answer of the relay's, as fetch gives one. */
const answer = (body, status = 200) => ({ status, json: async () => body });

/** A refusal as `ask` throws one: the relay's own words, or with `heard` false what came back in its place. */
const refused = (status, words = "refused", heard = true) => Object.assign(new Error(words), { status, heard });

describe("a step of the relay", () => {
  test("the page asks whether reports are taken with a plain request", async () => {
    const sent = [];
    const reply = await ask("", undefined, async (...request) => (sent.push(request), answer({ ok: true, open: true })));
    const [[address, { signal, ...options }]] = sent;
    assert.deepEqual([address, options], [RELAY, { cache: "no-store" }]);
    assert.ok(signal instanceof AbortSignal, "a request that is never answered is given up");
    assert.deepEqual(reply, { ok: true, open: true });
  });

  test("a step that takes something is posted as JSON, to the step's own address", async () => {
    const sent = [];
    await ask("code", { email: "reader@example.com" }, async (...request) => (sent.push(request), answer({ ok: true, minutes: 10 })));
    const [[address, { signal, ...options }]] = sent;
    assert.ok(signal instanceof AbortSignal);
    assert.equal(address, `${RELAY}/code`);
    assert.deepEqual(options, { method: "POST", headers: { "Content-Type": "application/json" }, body: '{"email":"reader@example.com"}' });
  });

  test("a refusal is thrown in the relay's own words, with its status", async () => {
    await assert.rejects(
      ask("start", {}, async () => answer({ ok: false, error: "that is not the code" }, 403)),
      (err) => err.message === "that is not the code" && err.status === 403 && err.heard === true,
    );
  });

  test("an answer that is not the relay's says which status came back", async () => {
    const page = { status: 502, json: async () => Promise.reject(new SyntaxError("not JSON")) };
    await assert.rejects(ask("turn", {}, async () => page), (err) => err.message === "the review service did not answer (HTTP 502)" && err.status === 502 && err.heard === false);
  });

  test("an answer that was cut off on its way is not heard, whatever its status", async () => {
    const cut = { status: 200, json: async () => Promise.reject(new TypeError("terminated")) };
    await assert.rejects(ask("turn", {}, async () => cut), (err) => err.status === 200 && err.heard === false && lost(err) && unheard(err));
  });

  test("a request that failed on its way says so in the page's words, with no status", async () => {
    const failing = async () => Promise.reject(new TypeError("Failed to fetch"));
    await assert.rejects(ask("turn", {}, failing), (err) => err.message === "the review service could not be reached" && err.status === undefined && lost(err) && unheard(err));
  });

  test("a request that is never answered is given up: a turn after the model's time, any other step sooner", async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const waits = [];
    t.mock.method(AbortSignal, "timeout", (ms) => {
      waits.push(ms);
      const given = new AbortController();
      setTimeout(() => given.abort(new DOMException("timed out", "TimeoutError")), ms);
      return given.signal;
    });
    const never = (_, { signal }) => new Promise((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
    const [turn, start] = [ask("turn", {}, never), ask("start", {}, never)];
    const ends = Promise.allSettled([turn, start]);
    t.mock.timers.tick(TURN_MS);
    for (const { reason } of await ends) assert.ok(reason.message === "the review service did not answer in time" && lost(reason) && unheard(reason));
    assert.deepEqual(waits, [TURN_MS, ANSWER_MS]);
    assert.ok(TURN_MS > 300_000, "the relay gives the model 300 seconds (MODEL_SECONDS)");
  });
});

describe("a request the relay answers the same when it is given twice", () => {
  const START = { ok: true, session: "s1", calls: [] };

  test("a start that got no answer of the relay's is sent again, and one the relay refused is not", async () => {
    const waited = [];
    const replies = [new TypeError("Failed to fetch"), refused(524, "no answer", false), START];
    const send = async () => {
      const reply = replies.shift();
      if (reply instanceof Error) throw reply;
      return reply;
    };
    assert.equal(await patiently(send, { again: unheard, pause: async (ms) => waited.push(ms) }), START);
    assert.deepEqual(waited, AGAIN.slice(0, 2));

    const closed = refused(503, "takes no more reports now");
    await assert.rejects(patiently(async () => Promise.reject(closed), { again: unheard, pause: assert.fail }), /no more reports/);
  });
});

describe("whether the form is open", () => {
  test("it stays off when no relay answers, or the relay has no budget", () => {
    assert.equal(door(null), "closed");
    assert.equal(door({ ok: true, open: false, set_up: false }), "closed");
  });

  test("it opens when the relay takes reports, and says so when it has no room", () => {
    assert.equal(door({ set_up: true, open: true, trial: false }), "open");
    assert.equal(door({ set_up: true, open: false, trial: false }), "full");
  });

  test("during a trial it opens only at the address that names the trial", () => {
    const trial = { set_up: true, open: true, trial: true };
    assert.equal(door(trial, ""), "closed");
    assert.equal(door(trial, "?other=1"), "closed");
    assert.equal(door(trial, "?trial"), "open");
    assert.equal(door({ ...trial, open: false }, "?trial"), "full");
  });
});

describe("a review, from the relay's first answer to its end", () => {
  const calls = (...ids) => ({ ok: true, calls: ids.map((id) => ({ id, name: "call", input: { tool: id } })) });
  const END = { ok: true, done: "passed", said: "the review passed its check" };

  test("each call is answered here, and a turn gives the relay every answer under its call", async () => {
    const turns = [];
    const replies = [calls("c"), END];
    const end = await converse({ session: "s1", ...calls("a", "b") }, async (asked) => `answer to ${asked.id}`, { turn: async (body) => (turns.push(body), replies.shift()) });
    assert.deepEqual(turns, [
      { session: "s1", results: { a: "answer to a", b: "answer to b" } },
      { session: "s1", results: { c: "answer to c" } },
    ]);
    assert.equal(end, END);
  });

  test("the first turn holds no result, and each turn is saved before it is given", async () => {
    const [turns, saved] = [[], []];
    const replies = [calls("a"), END];
    const turn = async (body) => {
      assert.equal(saved.at(-1), body, "a page loaded again while the relay answers has this turn to give again");
      turns.push(body);
      return replies.shift();
    };
    const end = await converse({ session: "s1", calls: [] }, async () => "x", { turn, saved: (body) => saved.push(body) });
    assert.deepEqual(turns, [
      { session: "s1", results: {} },
      { session: "s1", results: { a: "x" } },
    ]);
    assert.equal(end, END);
  });

  test("a page that was loaded again gives its last turn again, and goes on from the answer", async () => {
    const [turns, saved, answered] = [[], [], []];
    const replies = [calls("c"), END];
    const body = { session: "s1", results: { a: "kept", b: "kept" } };
    const answer = async (asked) => (answered.push(asked.id), "afresh");
    const end = await converse({ session: "s1" }, answer, { turn: async (given) => (turns.push(given), replies.shift()), saved: (given) => saved.push(given), body });
    assert.deepEqual(turns, [body, { session: "s1", results: { c: "afresh" } }]);
    assert.deepEqual(answered, ["c"], "the calls of the turn that was kept are not made again");
    assert.deepEqual(saved, [turns[1]], "the turn that was kept is not saved again");
    assert.equal(end, END);
  });

  test("a page loaded again after the review ended is told how it ended", async () => {
    const body = { session: "s1", results: { a: "kept" } };
    assert.equal(await converse({ session: "s1" }, assert.fail, { turn: async () => END, body }), END);
  });

  test("a review that ended at its start asks nothing", async () => {
    const first = { session: "s1", done: "stopped", said: "the reviewer stopped" };
    assert.equal(await converse(first, assert.fail, { turn: assert.fail }), first);
  });

  // 502 and 503 are the relay's; 524 is a proxy that stopped waiting, and 200 an answer that was cut off on its
  // way: neither is heard; no status is a request that failed on its way
  for (const [status, heard] of [[502, true], [503, true], [524, false], [200, false], [undefined, false]]) {
    test(`a turn that got ${status ? `HTTP ${status}${heard ? "" : ", not the relay's"}` : "no answer at all"} is given again as it was, after a wait`, async () => {
      const [turns, waited, told] = [[], [], []];
      const gone = () => (status ? refused(status, "refused", heard) : new TypeError("Failed to fetch"));
      const replies = [gone(), gone(), END];
      const turn = async (body) => {
        turns.push(body);
        const reply = replies.shift();
        if (reply instanceof Error) throw reply;
        return reply;
      };
      let answered = 0;
      const end = await converse({ session: "s1", ...calls("a") }, async () => `answer ${++answered}`, { turn, pause: async (ms) => waited.push(ms), waiting: (ms) => told.push(ms) });
      assert.equal(end, END);
      assert.equal(answered, 1, "the call ran once");
      assert.deepEqual(turns, Array(3).fill({ session: "s1", results: { a: "answer 1" } }));
      assert.deepEqual(waited, AGAIN.slice(0, 2));
      assert.deepEqual(told, waited);
    });
  }

  test("after the last wait, the refusal ends the review", async () => {
    const waited = [];
    let turns = 0;
    const turn = async () => {
      turns += 1;
      throw refused(502, "the language model did not answer");
    };
    await assert.rejects(converse({ session: "s1", ...calls("a") }, async () => "x", { turn, pause: async (ms) => waited.push(ms) }), /did not answer/);
    assert.deepEqual(waited, AGAIN);
    assert.equal(turns, AGAIN.length + 1);
  });

  test("while the model still answers a turn, the page asks again and uses up no wait", async () => {
    const [waited, told] = [[], []];
    const replies = [refused(524), refused(409), refused(409), refused(502), refused(409), END];
    const turn = async () => {
      const reply = replies.shift();
      if (reply instanceof Error) throw reply;
      return reply;
    };
    const end = await converse({ session: "s1", ...calls("a") }, async () => "x", { turn, pause: async (ms) => waited.push(ms), waiting: (ms) => told.push(ms) });
    assert.equal(end, END);
    assert.deepEqual(waited, [AGAIN[0], STILL, STILL, AGAIN[1], STILL]);
    assert.deepEqual(told, AGAIN.slice(0, 2), "the reader is told of an answer that was lost, not of one in the making");
  });

  test("a model that never ends its answer ends the review", async () => {
    let turns = 0;
    const turn = async () => {
      turns += 1;
      throw refused(409, "the model is still answering");
    };
    await assert.rejects(converse({ session: "s1", ...calls("a") }, async () => "x", { turn, pause: async () => {} }), /still answering/);
    assert.equal(turns, STILL_MOST + 1);
  });

  test("any other refusal ends it at once", async () => {
    let turns = 0;
    const turn = async () => {
      turns += 1;
      throw refused(404, "no such review");
    };
    await assert.rejects(converse({ session: "s1", ...calls("a") }, async () => "x", { turn, pause: assert.fail }), /no such review/);
    assert.equal(turns, 1);
  });

  test("a call this page could not make is an answer the relay takes", () => {
    assert.deepEqual(unanswered("Python did not start"), {
      output: "The call could not be made in the reader's browser: Python did not start",
      error: true,
      outcome: "crashed",
      seconds: 0,
      refused_parts: 0,
      passed: false,
      record: null,
    });
  });
});

describe("a request that waited while the page was put away", () => {
  const dropped = () => new Error("the review service could not be reached");
  /** A page that `hidden` says was hidden once for each true it holds, and what `present` was told of it. */
  const page = (hidden) => {
    const told = [];
    const left = () => hidden.shift() ?? false;
    return { told, left, back: async () => told.push("back"), said: () => told.push("said") };
  };

  test("an answer that came is given, and nobody is told", async () => {
    const { told, ...options } = page([false]);
    assert.equal(await present(async () => "the answer", options), "the answer");
    assert.deepEqual(told, []);
  });

  test("it is sent again once the page is back, each time, and that uses up no wait", async () => {
    // before each request `left` forgets what was: then it says whether the page was hidden while the request waited
    const { told, ...options } = page([false, true, false, true, false, true, false, true, false, true, false]);
    let sent = 0;
    const send = async () => {
      if (++sent <= 5) throw dropped();
      return "the answer";
    };
    const waited = [];
    assert.equal(await patiently(() => present(send, options), { pause: async (ms) => waited.push(ms) }), "the answer");
    assert.equal(sent, 6, "more often than a lost answer is asked for again");
    assert.deepEqual(waited, [], "no wait is used up, and the reader is told of no failure");
    assert.deepEqual(told, Array(5).fill(["back", "said"]).flat(), "each time it waits for the page, then says so");
  });

  test("a request that failed with the page on the screen is thrown, for the page to wait and ask again", async () => {
    const { told, ...options } = page([false, false]);
    await assert.rejects(present(async () => { throw dropped(); }, options), /could not be reached/);
    assert.deepEqual(told, []);
  });

  test("an answer of the relay's is thrown whatever the page did meanwhile", async () => {
    const { told, ...options } = page([false, true]);
    await assert.rejects(present(async () => { throw refused(409, "the model is still answering"); }, options), /still answering/);
    assert.deepEqual(told, []);
  });
});

describe("a request whose answer is at the relay and never comes", () => {
  /** A connection that died in silence: the request ends only when its signal does, as `fetch` ends one. */
  const never = (_, { signal }) => new Promise((_resolve, reject) => {
    if (signal.aborted) reject(signal.reason);
    signal.addEventListener("abort", () => reject(signal.reason));
  });

  test("the relay names the turn it answered by its results, in any order", () => {
    assert.ok(same([], []), "the first turn holds no result");
    assert.ok(same(["a", "b"], ["b", "a"]));
    for (const answered of [null, undefined, [], ["a"], ["a", "b", "c"], ["a", "c"]]) assert.equal(same(["a", "b"], answered), false);
    assert.equal(same([], null), false, "before any turn is answered, and from a relay that does not say");
  });

  test("the page gives the request up, and what is thrown says so", async () => {
    const drop = new AbortController();
    const asked = ask("turn", {}, never, drop.signal);
    drop.abort();
    await assert.rejects(asked, (err) => err.message === "the review service could not be reached" && err.dropped === true && unheard(err));
    const gone = new AbortController();
    gone.abort();
    await assert.rejects(ask("turn", {}, never, gone.signal), (err) => err.dropped === true, "one given up before it was sent");
  });

  test("a request that failed by itself was not given up by the page", async () => {
    const failing = async () => { throw new TypeError("Failed to fetch"); };
    await assert.rejects(ask("turn", {}, failing, new AbortController().signal), (err) => err.dropped === false);
    await assert.rejects(ask("turn", {}, failing), (err) => err.dropped === false);
  });

  test("it is then sent again at once, with the page on the screen, and that uses up no wait", async () => {
    const told = [];
    const options = { left: () => false, back: async () => told.push("back") };
    let sent = 0;
    const send = async () => {
      if (++sent === 1) throw Object.assign(new Error("the review service could not be reached"), { dropped: true });
      return "the answer";
    };
    const waited = [];
    assert.equal(await patiently(() => present(send, options), { pause: async (ms) => waited.push(ms) }), "the answer");
    assert.deepEqual([sent, waited, told], [2, [], ["back"]]);
  });

  test("a reader's own stop has a status that no answer of the relay's has", () => {
    assert.equal(QUIT, 499);
  });
});

describe("what the status says while the model writes", () => {
  const heard = (more) => ({ writing: "check", characters: 5120, tool: "", part: "", reached: 0, parts: 10, ...more });

  test("nothing, while the model is not asked or has written nothing", () => {
    assert.equal(writing(null), null);
    assert.equal(writing(undefined), null);
    assert.equal(writing(heard({ writing: "", characters: 0 })), null);
    assert.equal(writing(heard({ writing: "a word the page does not know" })), null);
  });

  test("the review, by the part it has reached", () => {
    assert.deepEqual(writing(heard({}), "en-GB"), { words: "The reviewer skill is writing the review...", count: "5,120 characters written" });
    const reached = writing(heard({ part: "claims", reached: 7 }), "en-GB");
    assert.equal(reached.words, "The reviewer skill is writing the review, part 7 of 10: the report's numbers, computed again...");
    assert.equal(writing(heard({ part: "a part with no words here", reached: 3 })).words, "The reviewer skill is writing the review, part 3 of 10...");
  });

  test("a review that its checker refused, by the part that is corrected", () => {
    const corrected = (more) => writing(heard({ writing: "revise", ...more })).words;
    assert.equal(corrected({}), "The reviewer skill is correcting the review...");
    assert.equal(corrected({ part: "claims", reached: 1 }), "The reviewer skill is correcting the review: the report's numbers, computed again...");
  });

  test("a calculation, or a tool's inputs, by the tool once the relay names it", () => {
    assert.equal(writing(heard({ writing: "call" })).words, "The reviewer skill is writing the input of its next calculation...");
    assert.equal(writing(heard({ writing: "call", tool: "fit_model" })).words, "The reviewer skill is writing the input of fit_model, its next calculation...");
    assert.equal(writing(heard({ writing: "spec" })).words, "The reviewer skill is looking up how a tool is called...");
    assert.equal(writing(heard({ writing: "spec", tool: "fit_model" })).words, "The reviewer skill is looking up how fit_model is called...");
  });

  test("its own words and thoughts are its next step, and no count stands beside nothing written", () => {
    for (const kind of ["text", "thinking"]) assert.deepEqual(writing(heard({ writing: kind, characters: 0 })), { words: "The reviewer skill is working out its next step...", count: "" });
  });

  test("each part of a review has its words", async () => {
    const schema = await readFile(new URL("../../../src/process_improve/review/schema.py", import.meta.url), "utf8");
    const fields = schema.slice(schema.indexOf("class Review(Part):")).split("\n\n\n")[0].matchAll(/^ {4}([a-z_]+): /gm);
    assert.deepEqual(Object.keys(PARTS), Array.from(fields, ([, name]) => name), "the parts of a review, in its structure's order");
  });
});

describe("a call's line of the trace, sent to be kept with a case", () => {
  const line = { id: "T1", tool: "evaluate_design", outcome: "ok", seconds: 0.1, input: { runs: 8 } };

  test("a line goes as it is", () => {
    const record = { ...line, output: { resolution: 4 } };
    assert.equal(kept(record), record);
  });

  test("a line longer than the most goes without what the tool gave, and says how long that was", () => {
    const output = { rows: "x".repeat(RECORD_MOST) };
    const sent = kept({ ...line, output });
    assert.deepEqual(sent, { ...line, output: null, output_characters: JSON.stringify(output).length });
    assert.ok(JSON.stringify(sent).length < 200, "the input stays, to run the call again");
  });

  test("the most is what the relay takes, with room for how Python writes the same JSON", async () => {
    const relay = await readFile(new URL("../../../deploy/factorial/review_relay.py", import.meta.url), "utf8");
    const takes = Number(/^RECORD_CHARACTERS = ([0-9_]+)$/m.exec(relay)[1].replaceAll("_", ""));
    assert.ok(RECORD_MOST * 1.25 <= takes);
  });
});

describe("what the page says", () => {
  test("the relay's words become a sentence", () => {
    assert.equal(sentence("that is not the code"), "That is not the code.");
    assert.equal(sentence("Try again tomorrow."), "Try again tomorrow.");
    assert.equal(sentence("  is it open? "), "Is it open?");
    assert.equal(sentence(""), "");
    assert.equal(sentence(undefined), "");
  });

  test("a report's largest file is 10 MB", () => {
    assert.equal(MAX_FILE, 10 * 1024 * 1024);
  });
});

describe("the study a review's link opens", () => {
  /** What bootstrap.py's api_study gives: the design the app's Python made of the review's runs, and the results. */
  const made = () => ({
    title: "Yield of a reactor",
    said: "4 runs",
    responses: [12.5, 9.75, null, 14],
    design: {
      spec: {
        version: 1,
        design_type: "full_factorial",
        factors: [
          { name: "T", low: 150, high: 200, units: "degC" },
          { name: "Supplier", low: "A", high: "B", units: "" },
        ],
        response: "y",
        model: "interactions",
        options: { random_state: 42, n_center_points: 0 },
      },
      columns: ["Std order", "Run order", "T", "Supplier", "y"],
      rows: [
        [3, 1, 150, "B", null],
        [1, 2, 150, "A", null],
        [4, 3, 200, "B", null],
        [2, 4, 200, "A", null],
      ],
      model: "interactions",
      n_runs: 4,
      facts: { center_runs: 0, notes: [] },
      outside_range: [],
      figure: { data: [] }, // what the app's Python also answers, and a study does not keep
    },
  });

  test("it holds the design's kept parts, each result, and where each came from", () => {
    const study = studyOf(made());
    assert.deepEqual(Object.keys(study), ["v", "title", "design", "responses", "sources", "model"]);
    assert.deepEqual(Object.keys(study.design), ["spec", "columns", "rows", "model", "n_runs", "facts", "outside_range"]);
    assert.equal(study.v, 1);
    assert.deepEqual(study.responses, [12.5, 9.75, null, 14]);
    assert.deepEqual(study.sources, ["entered", "entered", null, "entered"]);
    assert.equal(study.model, "");
  });

  test("a long title is cut to what a study takes", () => {
    assert.equal(studyOf({ ...made(), title: "x".repeat(500) }).title.length, 200);
  });

  test("its link opens in Factorial, and unpacks to the same study", async () => {
    const study = studyOf(made());
    const link = await linkTo(study);
    assert.ok(link.startsWith(`${SITE}${LINK_KEY}`));
    const back = await unpackCampaign(link.slice(`${SITE}${LINK_KEY}`.length));
    assert.deepEqual(back.design.rows, study.design.rows);
    assert.deepEqual(back.responses, study.responses);
    assert.equal(back.title, "Yield of a reactor");
  });

  test("a study the app would refuse gets no link", async () => {
    const study = studyOf(made());
    study.responses = [1, 2];
    await assert.rejects(linkTo(study));
  });
});

describe("a report read from a file, in the blocks the page draws", () => {
  test("lines of one kind that follow each other make one list, one table or one page", () => {
    const text = ["Seal strength", "It was measured.", "", "The runs", "Eight runs", "Two factors", "Run | N", "1 | 21.4", "End."].join("\n");
    assert.deepEqual(shaped(text, "1p 2iirrp"), [
      { kind: "1", lines: ["Seal strength"] },
      { kind: "p", lines: ["It was measured."] },
      { kind: "2", lines: ["The runs"] },
      { kind: "i", lines: ["Eight runs", "Two factors"] },
      { kind: "r", lines: ["Run | N", "1 | 21.4"] },
      { kind: "p", lines: ["End."] },
    ]);
  });

  test("a blank line ends a block, and a paragraph or a heading is never joined to the one before", () => {
    assert.deepEqual(shaped("a\nb\n\nc\nd", "ii ii").map(({ lines }) => lines), [["a", "b"], ["c", "d"]]);
    assert.deepEqual(shaped("a\nb\nc\nd", "pp11").map(({ lines }) => lines), [["a"], ["b"], ["c"], ["d"]]);
  });

  test("the pages of a PDF and the sheets of a workbook, each under its mark", () => {
    assert.deepEqual(shaped("[page 1]\nRun  N\n1  21.4\n[page 2]\nEnd", "mssms"), [
      { kind: "m", lines: ["[page 1]"] },
      { kind: "s", lines: ["Run  N", "1  21.4"] },
      { kind: "m", lines: ["[page 2]"] },
      { kind: "s", lines: ["End"] },
    ]);
    assert.deepEqual(shaped("[sheet Runs]\nRun\tN\n1\t21.4", "mcc")[1], { kind: "c", lines: ["Run\tN", "1\t21.4"] });
  });

  test("a row of a Word table keeps a cell that is empty, at its start, at its end or between two others", () => {
    assert.deepEqual(cells("Run | Strength"), ["Run", "Strength"]);
    assert.deepEqual(cells("| 150 | 21.4"), ["", "150", "21.4"], "the line lost the space before its first bar");
    assert.deepEqual(cells("150 | 21.4 |"), ["150", "21.4", ""], "and the one after its last");
    assert.deepEqual(cells("150 |  | 21.4"), ["150", "", "21.4"]);
    assert.deepEqual(cells("|  |"), ["", "", ""], "a row of empty cells");
    assert.deepEqual(cells("a|b"), ["a|b"], "a bar in a cell's own words is no bar between cells");
  });

  test("a line the shape says nothing of is a paragraph", () => {
    assert.deepEqual(shaped("a\nb", "1"), [{ kind: "1", lines: ["a"] }, { kind: "p", lines: ["b"] }]);
    assert.deepEqual(shaped("a", ""), [{ kind: "p", lines: ["a"] }]);
  });
});
