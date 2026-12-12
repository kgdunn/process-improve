// web/locker.js: a locker's keys from its secret, a study padded and sealed, the locker's answers, and results merged.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { checkCampaign, designKey } from "../../../web/campaign.js";
import {
  PADDED,
  LOCKER_KEY,
  NO_LOCKER,
  LOCKER_PATH,
  LockerError,
  mergeLocker,
  newSecret,
  openStudy,
  pad,
  readLocker,
  removeLocker,
  resultsOf,
  lockerOf,
  sealStudy,
  secretOf,
  seal,
  unpad,
  unseal,
  writeLocker,
} from "../../../web/locker.js";

/** Bytes 0 to 31 as a locker's secret, and what the locker derives from it: tests/deploy/test_encrypted_study_locker.py holds the same. */
const SECRET = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
const TOKEN = "8glzShbpU-7NFa22xV5KQvoUGpN2GasFOk1dhjXpuIo";
const LOCKER = "okYwqhChw712sSZNAKte0g";
/** The sizes the locker takes (encrypted_study_locker.py BLOB_SIZES): the nonce, the padded study, the tag. */
const BLOB_SIZES = PADDED.map((size) => 12 + size + 16);

/** A study as the page holds one: a 2^2 factorial in a temperature and a supplier, partly run. */
function study() {
  return checkCampaign({
    v: 1,
    title: "Full factorial (2-level) in T and Supplier",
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
    },
    responses: [12.5, 9.75, null, 14],
    sources: ["entered", "entered", null, "entered"],
    simulation: null,
    model: { terms: [["T"], ["Supplier"], ["T", "Supplier"]] },
  });
}

describe("a locker's secret", () => {
  test("gives the write token and the locker's id the locker derives", async () => {
    const locker = await lockerOf(SECRET);
    assert.equal(locker.token, TOKEN);
    assert.equal(locker.id, LOCKER);
    assert.equal(locker.secret, SECRET);
  });

  test("gives a key the page cannot read back out", async () => {
    const { key } = await lockerOf(SECRET);
    assert.equal(key.extractable, false);
    assert.deepEqual(key.usages.toSorted(), ["decrypt", "encrypt"]);
    await assert.rejects(crypto.subtle.exportKey("raw", key));
  });

  test("is new each time, and each gives a locker of its own", async () => {
    const [a, b] = [newSecret(), newSecret()];
    assert.match(a, /^[A-Za-z0-9_-]{43}$/);
    assert.notEqual(a, b);
    assert.notEqual((await lockerOf(a)).id, (await lockerOf(b)).id);
  });

  test("is read from a locker's link, and a link cut short is refused", () => {
    assert.equal(secretOf(`${LOCKER_KEY}${SECRET}`), SECRET);
    assert.equal(secretOf("#c=abc"), null, "a study's link is not a locker's");
    assert.equal(secretOf(""), null);
    assert.throws(() => secretOf(`${LOCKER_KEY}${SECRET.slice(0, 40)}`), /the link has been cut or changed/);
    assert.throws(() => secretOf(`${LOCKER_KEY}${SECRET}!`), LockerError);
  });
});

describe("a study, padded and sealed", () => {
  test("is padded to the smallest size it fits, and comes back as it was", () => {
    for (const [n, size] of [[0, 4096], [4092, 4096], [4093, 16384], [65532, 65536]]) {
      const bytes = Uint8Array.from({ length: n }, (_, i) => i % 251);
      const padded = pad(bytes);
      assert.equal(padded.length, size, `${n} bytes`);
      assert.deepEqual(unpad(padded), bytes);
    }
  });

  test("too large for a locker is refused, saying so", () => {
    assert.throws(() => pad(new Uint8Array(65533)), (err) => err.status === 413 && /too large for a locker/.test(err.message));
  });

  test("a block that is not a padded study is refused", () => {
    assert.throws(() => unpad(new Uint8Array(100)), /not a study/);
    const lying = new Uint8Array(4096);
    new DataView(lying.buffer).setUint32(0, 5000);
    assert.throws(() => unpad(lying), /not a study/);
  });

  test("is sealed to one of the sizes the locker takes, never the same bytes twice", async () => {
    const locker = await lockerOf(SECRET);
    const [a, b] = [await sealStudy(locker, study()), await sealStudy(locker, study())];
    assert.ok(BLOB_SIZES.includes(a.length), `${a.length} bytes`);
    assert.equal(a.length, BLOB_SIZES[0], "a study of a few runs fits the smallest");
    assert.notDeepEqual(a, b, "a fresh nonce each time");
  });

  test("opens with the locker's key, and comes back checked", async () => {
    const locker = await lockerOf(SECRET);
    const back = await openStudy(locker, await sealStudy(locker, study()));
    assert.deepEqual(back.responses, [12.5, 9.75, null, 14]);
    assert.equal(designKey(back.design), designKey(study().design));
  });

  test("does not open with another locker's key, nor once a byte is changed", async () => {
    const locker = await lockerOf(SECRET);
    const blob = await seal(locker.key, pad(new Uint8Array([1, 2, 3])));
    await assert.rejects(unseal((await lockerOf(newSecret())).key, blob), /not sealed with this link's key/);
    for (const at of [0, 20, blob.length - 1]) {
      const changed = blob.slice();
      changed[at] ^= 1;
      await assert.rejects(unseal(locker.key, changed), LockerError, `byte ${at}`);
    }
  });
});

describe("the locker, as the page asks it", () => {
  /** A stand-in for fetch that answers each call with ``answers``' next, and keeps what it was asked. */
  function answering(...answers) {
    const asked = [];
    const ask = async (url, init) => {
      asked.push({ url, ...init });
      const next = answers.shift();
      if (next instanceof Error) throw next;
      return new Response(next.body ?? null, { status: next.status, headers: next.headers ?? {} });
    };
    return { ask, asked };
  }

  test("a read names the locker by its id, and the version it has", async () => {
    const locker = await lockerOf(SECRET);
    const { ask, asked } = answering({ status: 200, body: new Uint8Array([7, 8]), headers: { ETag: '"v1"' } }, { status: 304 });
    assert.deepEqual(await readLocker(locker, null, ask), { blob: new Uint8Array([7, 8]), version: "v1" });
    assert.deepEqual(await readLocker(locker, "v1", ask), { same: true });
    assert.equal(asked[0].url, LOCKER_PATH);
    assert.deepEqual(asked[0].headers, { Authorization: `Locker ${LOCKER}` }, "the id, never the token");
    assert.equal(asked[1].headers["If-None-Match"], '"v1"');
    assert.equal(asked[0].cache, "no-store");
  });

  test("a locker that is gone says so", async () => {
    const { ask } = answering({ status: 404 });
    assert.deepEqual(await readLocker(await lockerOf(SECRET), null, ask), { gone: true });
  });

  test("a write carries the token and the version it replaces, or makes the locker", async () => {
    const locker = await lockerOf(SECRET);
    const { ask, asked } = answering({ status: 201, headers: { ETag: '"v1"' } }, { status: 200, headers: { ETag: '"v2"' } }, { status: 412 });
    const blob = new Uint8Array(BLOB_SIZES[0]);
    assert.deepEqual(await writeLocker(locker, blob, null, ask), { version: "v1" });
    assert.deepEqual(await writeLocker(locker, blob, "v1", ask), { version: "v2" });
    assert.deepEqual(await writeLocker(locker, blob, "v1", ask), { moved: true }, "someone wrote first");
    assert.equal(asked[0].method, "PUT");
    assert.equal(asked[0].headers.Authorization, `Locker ${TOKEN}`);
    assert.equal(asked[0].headers["If-None-Match"], "*");
    assert.equal(asked[1].headers["If-Match"], '"v1"');
    assert.equal(asked[1].headers["Content-Type"], "application/octet-stream");
    assert.equal(asked[1].body, blob);
  });

  test("a refusal or no answer is a LockerError with a sentence for the page", async () => {
    const locker = await lockerOf(SECRET);
    const { ask } = answering({ status: 429 }, new TypeError("Failed to fetch"), { status: 502 }, { status: 413 });
    await assert.rejects(readLocker(locker, null, ask), (err) => err.status === 429 && /tries again later/.test(err.message));
    await assert.rejects(readLocker(locker, null, ask), (err) => err.status === 0 && /could not be reached/.test(err.message));
    await assert.rejects(writeLocker(locker, new Uint8Array(1), "v", ask), (err) => err.status === 502 && /kept here/.test(err.message));
    await assert.rejects(writeLocker(locker, new Uint8Array(1), "v", ask), /too large for a locker/);
  });

  test("a server without the locker, as a copy of the app served elsewhere, says so", async () => {
    const locker = await lockerOf(SECRET);
    for (const status of [404, 405, 501]) {
      const { ask } = answering({ status });
      await assert.rejects(writeLocker(locker, new Uint8Array(1), null, ask), (err) => err.message === NO_LOCKER, `${status}`);
    }
  });

  test("a locker is removed with its token, and one already gone is no error", async () => {
    const locker = await lockerOf(SECRET);
    const { ask, asked } = answering({ status: 204 }, { status: 404 }, { status: 403 });
    await removeLocker(locker, ask);
    await removeLocker(locker, ask);
    await assert.rejects(removeLocker(locker, ask), LockerError);
    assert.deepEqual([asked[0].method, asked[0].headers.Authorization], ["DELETE", `Locker ${TOKEN}`]);
  });
});

describe("results merged three ways", () => {
  const results = (responses, sources = responses.map((v) => (v === null ? null : "entered"))) => ({ responses, sources });

  test("a result changed in the locker alone is taken, with where it came from", () => {
    const base = results([1, 2, null]);
    const there = results([1, 2.5, 3], ["entered", "entered", "simulated"]);
    const merged = mergeLocker(results([1, 2, null]), base, there, "y");
    assert.deepEqual(merged.results, there);
    assert.deepEqual(merged.took, [{ name: "y", run: 1 }, { name: "y", run: 2 }]);
    assert.deepEqual([merged.replaced, merged.ahead], [[], false]);
  });

  test("a result changed here alone is kept, and the locker is behind", () => {
    const base = results([1, 2, 3]);
    const merged = mergeLocker(results([1, 2.2, null]), base, results([1, 2, 3]));
    assert.deepEqual(merged.results.responses, [1, 2.2, null], "a correction, and a result cleared");
    assert.deepEqual([merged.took, merged.ahead], [[], true]);
  });

  test("a result corrected in another browser reaches this one", () => {
    // What the link-return merge (campaign.js mergeResults) cannot do: there, a result here is always kept.
    const merged = mergeLocker(results([5.1]), results([5.1]), results([5.2]));
    assert.deepEqual(merged.results.responses, [5.2]);
  });

  test("a result changed on both sides takes the locker's, and says which it replaced", () => {
    const merged = mergeLocker(results([1, 7, null]), results([1, 2, 3]), results([1, 8, 9]), "y");
    assert.deepEqual(merged.results.responses, [1, 8, 9]);
    assert.deepEqual(merged.replaced, [{ name: "y", run: 1, mine: 7, theirs: 8 }]);
    assert.deepEqual(merged.took, [{ name: "y", run: 2 }], "a result cleared here and changed there is taken");
    assert.equal(merged.ahead, false);
  });

  test("a value is never lost to a blank", () => {
    const merged = mergeLocker(results([7]), results([2]), results([null]));
    assert.deepEqual([merged.results.responses, merged.ahead], [[7], true]);
  });

  test("a browser that never saw the locker keeps its own results where the locker has none", () => {
    const merged = mergeLocker(results([1, null, 3]), null, results([null, 2, 4]));
    assert.deepEqual(merged.results.responses, [1, 2, 4]);
    assert.deepEqual(merged.replaced, [{ name: "", run: 2, mine: 3, theirs: 4 }]);
    assert.equal(merged.ahead, true);
  });

  test("every response, and each run's curve, is merged", () => {
    const here = { ...results([1, 2]), more_responses: { Cost: [5, null] }, more_sources: { Cost: ["entered", null] }, curves: [[1, 2], null] };
    const base = { ...results([1, 2]), more_responses: { Cost: [5, null] }, curves: [[1, 2], null] };
    const there = { ...results([1, 2]), more_responses: { Cost: [5, 6] }, more_sources: { Cost: ["entered", "entered"] }, curves: [[1, 2], [3, 4]] };
    const merged = mergeLocker(here, base, there, "y");
    assert.deepEqual(merged.results.more_responses, { Cost: [5, 6] });
    assert.deepEqual(merged.results.more_sources, { Cost: ["entered", "entered"] });
    assert.deepEqual(merged.results.curves, [[1, 2], [3, 4]]);
    assert.deepEqual(merged.took, [{ name: "Cost", run: 1 }]);
    assert.deepEqual(merged.curves, { took: [1], replaced: [] }, "a curve is said apart from the results");
  });

  test("a response named curve is a result, and each run's curve is said apart from it", () => {
    const here = { ...results([1, 2]), more_responses: { curve: [5, 6] }, curves: [[1], [2]] };
    const base = { ...results([1, 2]), more_responses: { curve: [5, null] }, curves: [[1], null] };
    const there = { ...results([1, 2]), more_responses: { curve: [7, null] }, curves: [[3], [4]] };
    const merged = mergeLocker(here, base, there, "y");
    assert.deepEqual(merged.took, [{ name: "curve", run: 0 }]);
    assert.deepEqual(merged.replaced, []);
    assert.deepEqual(merged.curves, { took: [0], replaced: [1] });
    assert.deepEqual([merged.results.more_responses.curve, merged.results.curves], [[7, 6], [[3], [4]]]);
  });

  test("resultsOf takes a study's results and leaves its design", () => {
    const kept = resultsOf(study());
    assert.deepEqual(Object.keys(kept), ["responses", "sources"]);
    kept.responses[0] = 99;
    assert.equal(study().responses[0], 12.5, "a copy");
    assert.equal(resultsOf({ ...study(), procedure: "Mix, then bake." }).procedure, "Mix, then bake.", "and its procedure");
  });

  describe("the procedure, merged as one result is", () => {
    const withProcedure = (procedure) => ({ ...results([1]), ...(procedure === null ? {} : { procedure }) });
    const cases = [
      // [here, base, there, merged, came, ahead]
      ["written in the locker alone is taken", null, null, "Bake.", "Bake.", true, false],
      ["changed in the locker alone is taken", "Bake.", "Bake.", "Bake at 180.", "Bake at 180.", true, false],
      ["cleared in the locker alone is cleared", "Bake.", "Bake.", null, null, true, false],
      ["changed here alone is kept, and the locker is behind", "Bake at 180.", "Bake.", "Bake.", "Bake at 180.", false, true],
      ["cleared here alone is cleared", null, "Bake.", "Bake.", null, false, true],
      ["changed on both sides takes the locker's", "Fry.", "Bake.", "Steam.", "Steam.", true, false],
      ["is never lost to none", "Fry.", "Bake.", null, "Fry.", false, true],
      ["kept where a browser that never saw the locker has one and the locker none", "Fry.", undefined, null, "Fry.", false, true],
    ];
    for (const [what, here, base, there, kept, came, ahead] of cases) {
      test(`a procedure ${what}`, () => {
        const merged = mergeLocker(withProcedure(here), base === undefined ? null : withProcedure(base), withProcedure(there), "y");
        assert.equal(merged.results.procedure ?? null, kept);
        assert.equal(merged.procedure, came);
        assert.deepEqual([merged.took, merged.replaced, merged.ahead], [[], [], ahead], "no result came, and none was replaced");
      });
    }

    test("a response named procedure is merged as a result, and is not the procedure", () => {
      const named = (values, procedure) => ({ ...results([1]), more_responses: { procedure: values }, procedure });
      const merged = mergeLocker(named([null], "Bake."), named([null], "Bake."), named([4], "Bake."), "y");
      assert.deepEqual(merged.took, [{ name: "procedure", run: 0 }]);
      assert.deepEqual([merged.results.more_responses.procedure, merged.procedure], [[4], false]);
    });
  });

  test("browsers that edit at once, and keep in step in turn, come to hold the same results and procedure", () => {
    // Three browsers each keep a base (the locker as they last saw it) and write as the page does: read, merge, and
    // write if ahead, the write refused when someone wrote first. Random edits, then rounds with none.
    let seed = 7;
    const random = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
    const runs = 6;
    let locker = { results: results(Array(runs).fill(null)), version: 0 };
    const browsers = [0, 1, 2].map(() => ({ here: results(Array(runs).fill(null)), base: null, version: -1 }));
    const sync = (b) => {
      const merged = mergeLocker(b.here, b.base, locker.results);
      assert.equal(merged.procedure, (b.here.procedure ?? null) !== (merged.results.procedure ?? null));
      b.here = merged.results;
      b.base = locker.results;
      b.version = locker.version;
      if (merged.ahead) {
        locker = { results: structuredClone(b.here), version: locker.version + 1 };
        b.base = locker.results;
        b.version = locker.version;
      }
    };
    for (let step = 0; step < 300; step += 1) {
      const b = browsers[Math.floor(random() * 3)];
      if (random() < 0.1) {
        // A procedure written, changed or cleared: one text, kept in step with the results.
        const words = ["Bake.", "Fry.", "Steam.", null][Math.floor(random() * 4)];
        if (words === null) delete b.here.procedure;
        else b.here.procedure = words;
      } else if (random() < 0.6) {
        const run = Math.floor(random() * runs);
        b.here.responses[run] = random() < 0.2 ? null : Math.round(random() * 100);
        b.here.sources[run] = b.here.responses[run] === null ? null : "entered";
      } else {
        sync(b);
      }
    }
    for (let round = 0; round < 3; round += 1) browsers.forEach(sync);
    for (const b of browsers) assert.deepEqual(b.here, locker.results);
  });
});
