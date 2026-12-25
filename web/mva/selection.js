// The selection store: which rows and columns the reader has picked, hovered, excluded or saved under a name.
// One store serves a page, and every view subscribes to it. Rows and columns are named by their ids, as text,
// never by position, so a selection keeps its meaning through a sort, a filter, a dropped row or a refit.
// Nothing here touches the document, so tests/web/mva runs it under Node.

/** The two things a reader can select: observations (rows) and variables (columns). */
export const DIMENSIONS = ["rows", "cols"];

/** How a new pick combines with what is already selected. */
export const MODES = ["replace", "add", "remove", "toggle"];

/** The set operations a reader can combine two saved sets with. */
export const OPERATIONS = ["union", "intersection", "difference", "symmetric"];

/** Colors given to saved sets in turn: the Okabe-Ito palette, which reads apart with every color vision. */
export const SET_COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#D55E00", "#F0E442"];

/** A row or column id as the store holds it: text, whatever the table's index holds. */
export const idOf = (value) => String(value);

/** Combine two sets of ids by one of OPERATIONS, into a new set. */
export function combine(a, operation, b) {
  switch (operation) {
    case "union":
      return new Set([...a, ...b]);
    case "intersection":
      return new Set([...a].filter((id) => b.has(id)));
    case "difference":
      return new Set([...a].filter((id) => !b.has(id)));
    case "symmetric":
      return new Set([...[...a].filter((id) => !b.has(id)), ...[...b].filter((id) => !a.has(id))]);
    default:
      throw new Error(`Unknown set operation ${JSON.stringify(operation)}; choose from ${OPERATIONS.join(", ")}.`);
  }
}

/** How a recipe reads its file: the same bytes read in another way can give the rows other ids, or be other rows. */
export const readingOf = ({ source }) =>
  JSON.stringify([source.sha256, source.format, Object.entries(source.options ?? {}).sort()]);

/**
 * What the row ids of a recipe's table come from, as text: the reading of its file and, when a step makes a column
 * the row ids, the steps up to the last such one. Two tables with the same text give the same id to the same row
 * (dropping or filtering rows changes no id); with another text, an id can name another row.
 */
export function idsComeFrom(recipe) {
  const last = recipe.steps.map((step) => step.kind).lastIndexOf("set_index");
  return JSON.stringify([readingOf(recipe), recipe.steps.slice(0, last + 1)]);
}

/** The steps that change no value of the columns they leave. */
const KEEPS_VALUES = ["drop_columns", "keep_columns", "drop_rows", "filter_rows", "set_index"];

/**
 * The ids a table ({ recipe, rowIds, columns }) gives to rows named by `ids` under the recipe `before`, whose ids came
 * from a column: that column is one of the table's again, so it says which row had each id. null for a row it does not
 * tell, because a step changed the column's values, or the column or the row is not there.
 */
export function sameRowsIn(ids, before, { recipe, rowIds, columns }) {
  const last = before.steps.map((step) => step.kind).lastIndexOf("set_index");
  const first = before.steps.slice(0, Math.max(0, last));
  const told =
    JSON.stringify(first) === JSON.stringify(recipe.steps) ||
    [...first, ...recipe.steps].every((step) => KEEPS_VALUES.includes(step.kind));
  const column = told && last >= 0 ? columns.find((c) => c.id === before.steps[last].column) : undefined;
  // An id is text, "37.0" for a column of numbers whose value is 37 here.
  const key = column?.numeric ? Number : String;
  const now = new Map(column?.values.map((value, i) => [key(value), rowIds[i]]));
  return [...ids].map((id) => (id === null ? null : (now.get(key(id)) ?? null)));
}

/**
 * What a store held ({ excluded, sets }, as excluded() and sets() gave them) and does not hold any more: the count of
 * excluded rows, and each set with the count of its rows, `whole` when the set itself is gone. An id is the same row
 * only where `sameIds` says so; elsewhere nothing held before is known to be there.
 */
export function goneFrom(held, store, sameIds) {
  const now = new Map(store.sets().map(({ name, rows }) => [name, rows]));
  const missing = (rows, there) => (sameIds ? [...rows].filter((id) => !there.has(id)).length : rows.size);
  return {
    excluded: missing(held.excluded, store.excluded()),
    sets: held.sets
      .map(({ name, rows }) => {
        const whole = !sameIds || !now.has(name);
        return { name, whole, rows: whole ? rows.size : missing(rows, now.get(name)) };
      })
      .filter(({ whole, rows }) => whole || rows),
  };
}

const checkDimension = (dim) => {
  if (!DIMENSIONS.includes(dim)) throw new Error(`Unknown dimension ${JSON.stringify(dim)}: use "rows" or "cols".`);
};

export class Selection {
  #picked = { rows: new Set(), cols: new Set() };
  #hovered = { rows: null, cols: null };
  #excluded = new Set();
  #sets = new Map(); // name -> { rows: Set, color }
  #listeners = new Set();
  #changed = new Set();
  #scheduled = false;

  /**
   * Call `listener(changes)` after every change, with the set of what changed: "rows", "cols", "hover",
   * "excluded", "sets". Changes made in one task arrive together, so a lasso of 5,000 points is one call.
   * Returns the function that stops the calls.
   */
  subscribe(listener) {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  #notify(part) {
    this.#changed.add(part);
    if (this.#scheduled) return;
    this.#scheduled = true;
    queueMicrotask(() => {
      const changes = this.#changed;
      this.#changed = new Set();
      this.#scheduled = false;
      for (const listener of this.#listeners) listener(changes);
    });
  }

  /** The ids selected on a dimension, as a new set the caller may keep. */
  selected(dim) {
    checkDimension(dim);
    return new Set(this.#picked[dim]);
  }

  /** Whether an id is selected on a dimension. */
  has(dim, id) {
    checkDimension(dim);
    return this.#picked[dim].has(idOf(id));
  }

  /** Select ids on a dimension: replace the selection, add to it, remove from it, or toggle each id. */
  select(dim, ids, mode = "replace") {
    checkDimension(dim);
    if (!MODES.includes(mode))
      throw new Error(`Unknown mode ${JSON.stringify(mode)}; choose from ${MODES.join(", ")}.`);
    const picked = this.#picked[dim];
    const before = new Set(picked);
    if (mode === "replace") picked.clear();
    for (const id of Array.from(ids, idOf)) {
      if (mode === "remove" || (mode === "toggle" && picked.has(id))) picked.delete(id);
      else picked.add(id);
    }
    if (picked.size !== before.size || [...picked].some((id) => !before.has(id))) this.#notify(dim);
  }

  /** Clear the selection on a dimension, or on both. */
  clear(dim = null) {
    for (const d of dim ? [dim] : DIMENSIONS) this.select(d, [], "replace");
  }

  /** Echo the id under the pointer in one view to every other view; null when the pointer leaves. */
  hover(dim, id) {
    checkDimension(dim);
    const value = id === null || id === undefined ? null : idOf(id);
    if (this.#hovered[dim] === value) return;
    this.#hovered[dim] = value;
    this.#notify("hover");
  }

  /** The id hovered on a dimension, or null. */
  hovered(dim) {
    checkDimension(dim);
    return this.#hovered[dim];
  }

  /** Exclude rows from the model: they stay on every plot, hollow, projected through the model. */
  exclude(ids) {
    const before = this.#excluded.size;
    for (const id of Array.from(ids, idOf)) this.#excluded.add(id);
    if (this.#excluded.size !== before) this.#notify("excluded");
  }

  /** Put excluded rows back into the model. */
  include(ids) {
    const before = this.#excluded.size;
    for (const id of Array.from(ids, idOf)) this.#excluded.delete(id);
    if (this.#excluded.size !== before) this.#notify("excluded");
  }

  /** The excluded rows, as a new set. */
  excluded() {
    return new Set(this.#excluded);
  }

  /** Whether a row is excluded. */
  isExcluded(id) {
    return this.#excluded.has(idOf(id));
  }

  /** Save rows under a name (by default the rows selected now), with the next color unless one is given. */
  saveSet(name, ids = this.#picked.rows, colour = null) {
    const label = String(name).trim();
    if (!label) throw new Error("A saved set needs a name.");
    const previous = this.#sets.get(label);
    const next = colour ?? previous?.colour ?? SET_COLOURS[this.#sets.size % SET_COLOURS.length];
    this.#sets.set(label, { rows: new Set(Array.from(ids, idOf)), colour: next });
    this.#notify("sets");
  }

  /** Remove a saved set. */
  deleteSet(name) {
    if (this.#sets.delete(String(name))) this.#notify("sets");
  }

  /** Rename a saved set, keeping its rows, its color and its place. */
  renameSet(name, newName) {
    const old = String(name);
    const label = String(newName).trim();
    if (!this.#sets.has(old)) throw new Error(`There is no saved set ${JSON.stringify(old)}.`);
    if (!label) throw new Error("A saved set needs a name.");
    if (label !== old && this.#sets.has(label)) throw new Error(`A set named ${JSON.stringify(label)} exists already.`);
    this.#sets = new Map([...this.#sets].map(([key, value]) => [key === old ? label : key, value]));
    this.#notify("sets");
  }

  /** The saved sets, in the order they were saved: [{ name, rows, color }], each rows a new set. */
  sets() {
    return [...this.#sets].map(([name, { rows, colour }]) => ({ name, rows: new Set(rows), colour }));
  }

  /**
   * The saved sets as a table of these row ids shows them: [{ name, rows, gone, color }], `rows` the set's rows in
   * the table and `gone` how many a recipe step took out of it. The set keeps those, so undoing the step brings
   * them back.
   */
  setsIn(rowIds) {
    const ids = new Set(rowIds);
    return this.sets().map(({ name, rows, colour }) => {
      const here = combine(rows, "intersection", ids);
      return { name, rows: here, gone: rows.size - here.size, colour };
    });
  }

  /** The rows of a saved set, as a new set. */
  setRows(name) {
    const found = this.#sets.get(String(name));
    if (!found) throw new Error(`There is no saved set ${JSON.stringify(String(name))}.`);
    return new Set(found.rows);
  }

  /** Select the rows of a saved set, or of two sets combined by one of OPERATIONS. */
  selectSet(name, { operation = null, other = null, mode = "replace" } = {}) {
    const rows = operation ? combine(this.setRows(name), operation, this.setRows(other)) : this.setRows(name);
    this.select("rows", rows, mode);
  }

  /**
   * Forget everything held about the rows and columns: the selection, the hover, the exclusions and the saved
   * sets. Where the ids come from elsewhere (idsComeFrom) they can name other rows, so nothing said of these stays.
   */
  forget() {
    this.clear();
    for (const dim of DIMENSIONS) this.hover(dim, null);
    this.include(this.#excluded);
    for (const name of [...this.#sets.keys()]) this.deleteSet(name);
  }

  /** What a project file keeps of the store: the saved sets, by name, and the excluded rows. */
  toJSON() {
    return {
      selections: Object.fromEntries([...this.#sets].map(([name, { rows }]) => [name, [...rows]])),
      colours: Object.fromEntries([...this.#sets].map(([name, { colour }]) => [name, colour])),
      excluded: [...this.#excluded],
    };
  }

  /** A store holding what toJSON wrote; anything else in `data` is ignored. */
  static fromJSON(data) {
    const store = new Selection();
    const selections = data?.selections && typeof data.selections === "object" ? data.selections : {};
    for (const [name, rows] of Object.entries(selections)) {
      if (Array.isArray(rows)) store.#sets.set(name, { rows: new Set(rows.map(idOf)), colour: null });
    }
    let k = 0;
    for (const [name, entry] of store.#sets) {
      const given = data?.colours?.[name];
      entry.colour =
        typeof given === "string" && /^#[0-9a-fA-F]{6}$/.test(given) ? given : SET_COLOURS[k % SET_COLOURS.length];
      k += 1;
    }
    if (Array.isArray(data?.excluded)) for (const id of data.excluded) store.#excluded.add(idOf(id));
    return store;
  }

  /** The state a figure is built from: frozen copies, so a view cannot change the store by accident. */
  snapshot(dim) {
    checkDimension(dim);
    return Object.freeze({
      selected: new Set(this.#picked[dim]),
      hovered: this.#hovered[dim],
      excluded: dim === "rows" ? new Set(this.#excluded) : new Set(),
      sets: dim === "rows" ? this.sets() : [],
    });
  }
}
