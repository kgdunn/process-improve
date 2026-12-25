// web/mva/selection.js: the store every linked view of the multivariate app reads and writes.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { SET_COLOURS, Selection, combine, goneFrom, idOf, idsComeFrom, readingOf, sameRowsIn } from "../../../web/mva/selection.js";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("selecting", () => {
  test("ids are held as text, whatever the table's index holds", () => {
    const store = new Selection();
    store.select("rows", [52, "53"]);
    assert.deepEqual([...store.selected("rows")], ["52", "53"]);
    assert.ok(store.has("rows", 52));
    assert.equal(idOf(7), "7");
  });

  test("replace, add, remove and toggle combine a pick with the selection", () => {
    const store = new Selection();
    store.select("rows", ["a", "b"]);
    store.select("rows", ["c"], "add");
    assert.deepEqual([...store.selected("rows")].sort(), ["a", "b", "c"]);
    store.select("rows", ["a"], "remove");
    store.select("rows", ["b", "d"], "toggle");
    assert.deepEqual([...store.selected("rows")].sort(), ["c", "d"]);
    store.select("rows", ["x"]);
    assert.deepEqual([...store.selected("rows")], ["x"]);
  });

  test("rows and columns are selected apart", () => {
    const store = new Selection();
    store.select("rows", ["1"]);
    store.select("cols", ["Tin"]);
    store.clear("rows");
    assert.equal(store.selected("rows").size, 0);
    assert.deepEqual([...store.selected("cols")], ["Tin"]);
  });

  test("a selection handed out is a copy the caller cannot change the store through", () => {
    const store = new Selection();
    store.select("rows", ["1"]);
    store.selected("rows").add("2");
    assert.deepEqual([...store.selected("rows")], ["1"]);
  });

  test("an unknown dimension or mode is refused", () => {
    const store = new Selection();
    assert.throws(() => store.select("cells", ["1"]), /Unknown dimension/);
    assert.throws(() => store.select("rows", ["1"], "xor"), /Unknown mode/);
  });
});

describe("telling the views", () => {
  test("changes made together arrive together: a lasso of 5,000 points is one call", async () => {
    const store = new Selection();
    const calls = [];
    store.subscribe((changes) => calls.push([...changes].sort()));
    store.select(
      "rows",
      Array.from({ length: 5000 }, (_, i) => i),
    );
    store.hover("cols", "Tin");
    store.exclude(["3"]);
    await tick();
    assert.deepEqual(calls, [["excluded", "hover", "rows"]]);
  });

  test("a change that changes nothing tells no one", async () => {
    const store = new Selection();
    store.select("rows", ["1"]);
    await tick();
    let calls = 0;
    store.subscribe(() => (calls += 1));
    store.select("rows", ["1"]);
    store.hover("rows", null);
    store.include(["9"]);
    await tick();
    assert.equal(calls, 0);
  });

  test("a view that unsubscribes hears nothing more", async () => {
    const store = new Selection();
    let calls = 0;
    const stop = store.subscribe(() => (calls += 1));
    stop();
    store.select("rows", ["1"]);
    await tick();
    assert.equal(calls, 0);
  });
});

describe("excluding", () => {
  test("excluded rows are kept apart from the selection", () => {
    const store = new Selection();
    store.select("rows", ["52", "53"]);
    store.exclude(store.selected("rows"));
    assert.ok(store.isExcluded(52));
    store.include(["52"]);
    assert.deepEqual([...store.excluded()], ["53"]);
    assert.equal(store.selected("rows").size, 2, "excluding does not deselect");
  });
});

describe("saved sets", () => {
  test("a lasso saved under a name keeps its rows and takes the next color", () => {
    const store = new Selection();
    store.select("rows", ["1", "2"]);
    store.saveSet("Upset");
    store.saveSet("Start-up", ["10"]);
    const sets = store.sets();
    assert.deepEqual(
      sets.map((s) => [s.name, [...s.rows], s.colour]),
      [
        ["Upset", ["1", "2"], SET_COLOURS[0]],
        ["Start-up", ["10"], SET_COLOURS[1]],
      ],
    );
  });

  test("two sets combine by union, intersection, difference and symmetric difference", () => {
    const a = new Set(["1", "2", "3"]);
    const b = new Set(["3", "4"]);
    assert.deepEqual([...combine(a, "union", b)], ["1", "2", "3", "4"]);
    assert.deepEqual([...combine(a, "intersection", b)], ["3"]);
    assert.deepEqual([...combine(a, "difference", b)], ["1", "2"]);
    assert.deepEqual([...combine(a, "symmetric", b)], ["1", "2", "4"]);
    assert.throws(() => combine(a, "xor", b), /Unknown set operation/);
  });

  test("a set, or two sets combined, can be selected again", () => {
    const store = new Selection();
    store.saveSet("A", ["1", "2", "3"]);
    store.saveSet("B", ["3", "4"]);
    store.selectSet("A", { operation: "difference", other: "B" });
    assert.deepEqual([...store.selected("rows")], ["1", "2"]);
  });

  test("a set is shown with its rows in the table and a count of the others, which it keeps", () => {
    const store = new Selection();
    store.saveSet("A", ["1", "2", "3"]);
    store.saveSet("B", ["1"]);
    const shown = (ids) => store.setsIn(ids).map((s) => [s.name, [...s.rows], s.gone]);
    assert.deepEqual(shown(["2", "3", "4"]), [
      ["A", ["2", "3"], 1],
      ["B", [], 1],
    ]);
    assert.deepEqual(shown(["1", "2", "3", "4"]), [
      ["A", ["1", "2", "3"], 0],
      ["B", ["1"], 0],
    ]);
  });

  test("renaming keeps a set's rows, color and place; a clash or an empty name is refused", () => {
    const store = new Selection();
    store.saveSet("A", ["1"]);
    store.saveSet("B", ["2"]);
    store.renameSet("A", "Upset");
    assert.deepEqual(
      store.sets().map((s) => s.name),
      ["Upset", "B"],
    );
    assert.equal(store.sets()[0].colour, SET_COLOURS[0]);
    assert.throws(() => store.renameSet("Upset", "B"), /exists already/);
    assert.throws(() => store.renameSet("B", "  "), /needs a name/);
    assert.throws(() => store.setRows("C"), /no saved set/);
  });
});

describe("the project file", () => {
  test("the sets and the excluded rows round-trip through JSON", () => {
    const store = new Selection();
    store.saveSet("Upset", [52, 53]);
    store.saveSet("Mine", ["B7"], "#123456");
    store.exclude([54]);
    const again = Selection.fromJSON(JSON.parse(JSON.stringify(store)));
    assert.deepEqual(again.toJSON(), store.toJSON());
  });

  test("what a file holds is read as data: a bad color or a non-list is ignored", () => {
    const store = Selection.fromJSON({
      selections: { A: ["1"], B: "not a list" },
      colours: { A: "red; background: url(x)" },
      excluded: "nope",
    });
    assert.deepEqual(
      store.sets().map((s) => [s.name, s.colour]),
      [["A", SET_COLOURS[0]]],
    );
    assert.equal(store.excluded().size, 0);
  });
});

test("a snapshot is frozen and only rows carry exclusions and sets", () => {
  const store = new Selection();
  store.exclude(["1"]);
  store.saveSet("A", ["2"]);
  const rows = store.snapshot("rows");
  const cols = store.snapshot("cols");
  assert.ok(Object.isFrozen(rows));
  assert.equal(rows.excluded.size, 1);
  assert.equal(cols.excluded.size, 0);
  assert.equal(cols.sets.length, 0);
});

test("forgetting leaves the store as a new one, colors included, and tells the views once", async () => {
  const store = new Selection();
  store.select("rows", ["0", "1"]);
  store.select("cols", ["a"]);
  store.hover("rows", "3");
  store.exclude(["0", "1", "2"]);
  store.saveSet("bad", ["0", "1"]);
  await tick();
  const calls = [];
  store.subscribe((changes) => calls.push([...changes].sort()));
  store.forget();
  assert.deepEqual(store.toJSON(), new Selection().toJSON());
  assert.deepEqual(store.snapshot("rows"), new Selection().snapshot("rows"));
  assert.equal(store.selected("cols").size, 0);
  await tick();
  assert.deepEqual(calls, [["cols", "excluded", "hover", "rows", "sets"]]);
  store.saveSet("first of the next file", ["0"]);
  assert.equal(store.sets()[0].colour, SET_COLOURS[0]);
});

describe("whether the ids still name the same rows", () => {
  const recipe = (options, steps = [], source = {}) => ({
    source: { name: "a.csv", format: "csv", sha256: "ab", options, ...source },
    steps,
  });
  const index = { kind: "set_index", column: "batch" };
  const filter = { kind: "filter_rows", expression: "a > 0" };

  test("they do after a step that drops, filters or adds, and for the same bytes read alike under another name", () => {
    const from = idsComeFrom(recipe({ index_col: 0, sep: ";" }));
    assert.equal(idsComeFrom(recipe({ sep: ";", index_col: 0 }, [filter], { name: "b.csv" })), from);
    assert.equal(idsComeFrom(recipe({}, [index, filter])), idsComeFrom(recipe({}, [index])));
  });

  test("they may not after another reading of the file, or a step that sets the ids coming or going", () => {
    const from = idsComeFrom(recipe({}));
    for (const other of [
      recipe({ index_col: 0 }),
      recipe({ skiprows: 1 }),
      recipe({}, [index]),
      recipe({}, [], { sha256: "cd" }),
      recipe({}, [], { format: "excel" }),
    ])
      assert.notEqual(idsComeFrom(other), from);
    assert.equal(readingOf(recipe({}, [index])), readingOf(recipe({})), "a step does not change the reading");
    const renumbered = { kind: "add_column", name: "batch", expression: "a + 1" };
    assert.notEqual(idsComeFrom(recipe({}, [renumbered, index])), idsComeFrom(recipe({}, [index])));
  });
});

test("what is gone is what was held and is not there now, row by row and set by set", () => {
  const store = new Selection();
  store.exclude(["1", "2", "3"]);
  store.saveSet("A", ["1", "2"]);
  store.saveSet("B", ["4"]);
  const held = { excluded: store.excluded(), sets: store.sets() };
  assert.deepEqual(goneFrom(held, store, true), { excluded: 0, sets: [] });
  const next = new Selection();
  next.exclude(["2", "3", "9"]);
  next.saveSet("A", ["2", "9"]);
  assert.deepEqual(goneFrom(held, next, true), {
    excluded: 1,
    sets: [
      { name: "A", whole: false, rows: 1 },
      { name: "B", whole: true, rows: 1 },
    ],
  });
  const elsewhere = goneFrom(held, next, false);
  assert.equal(elsewhere.excluded, 3, "an id that comes from elsewhere is not known to be the same row");
  assert.deepEqual(
    elsewhere.sets.map((s) => s.whole),
    [true, true],
  );
});

test("rows named by a column's values are found again once it is a column", () => {
  const index = { kind: "set_index", column: "batch" };
  const filter = { kind: "filter_rows", expression: "a > 0" };
  const renumbered = { kind: "transform", column: "batch", function: "square" };
  const table = (steps, values, numeric = true) => ({
    recipe: { steps },
    rowIds: values.map((_, i) => String(i)),
    columns: [{ id: "batch", numeric, values }],
  });
  const undone = table([filter], [7, 37, 47.5]);
  assert.deepEqual(sameRowsIn(["37.0", "47.5", "99", null], { steps: [filter, index] }, undone), ["1", "2", null, null]);
  const text = table([], ["07", "7"], false);
  assert.deepEqual(sameRowsIn(["7", "07"], { steps: [index] }, text), ["1", "0"], "text ids are compared as text");
  const undoneToo = table([renumbered], [7, 37]);
  assert.deepEqual(sameRowsIn(["37"], { steps: [renumbered, index] }, undoneToo), ["1"]);
  assert.deepEqual(sameRowsIn(["37"], { steps: [renumbered, index] }, table([], [7, 37])), [null], "37 was another row");
  assert.deepEqual(sameRowsIn(["37"], { steps: [index] }, { ...undone, columns: [] }), [null]);
});
