// A reader's own table of runs on the review page, apart from the document: what a column can be, the table the
// rules review, and what the form says of it. Fixed rules review a table (process_improve.review.rules): no
// language model reads anything, no address is asked for, and nothing leaves the device. This module touches no
// document, so it is tested under Node.js.

/**
 * Where Factorial leaves a study's run sheet for this page, in the browser's storage: {title, text}, the text as
 * CSV. "Get a second opinion", beside the run sheet, writes it and opens this page at "#runs"; the page takes it
 * out once, and reads it as a table that was pasted.
 */
export const HANDED = "second-opinion-runs";

/** What a column can be to the rules, with the words the form shows for each. */
export const ROLES = { factor: "A factor", response: "A result", block: "The block", ignore: "Not used" };

/** A workbook is given to Python as its bytes; any other file of a table is given as its text. */
export const WORKBOOK = /\.xlsx$/i;

/** A file's name without its ending: the title of the review of the table it holds. */
export const titled = (name) => name.replace(/\.[^.]+$/, "").trim();

/** A column's name as the form shows it, with its units. */
export const named = ({ name, units }) => (units ? `${name} (${units})` : name);

/** The first few different values of a column, for the reader to know it by: "150, 170, 190, …". */
export function sample(rows, at, most = 4) {
  const values = [...new Set(rows.map((row) => row[at]).filter((value) => value !== null && value !== ""))];
  return values.slice(0, most).join(", ") + (values.length > most ? ", …" : "");
}

/** What was read, in a line: the rows, the columns, and the sheet when the workbook holds more than one. */
export function summary({ rows, columns, sheets = [], sheet = null }) {
  const read = `${rows.length} rows and ${columns.length} columns were read`;
  const from = sheets.length > 1 ? `, from the sheet "${sheet}", one of ${sheets.length}` : "";
  return `${read}${from}. Check what each column is, below.`;
}

/** What stops a table from being reviewed, as a step to take; "" when nothing does. */
export function missing(roles) {
  if (!roles.includes("factor")) return "Name one column or more as a factor.";
  if (roles.filter((role) => role === "block").length > 1) return "Only one column can be the block.";
  return "";
}

/** The table the rules review: each column as it was read, with the role the reader chose for it. */
export function confirmed(read, roles, ordered, title = "") {
  const columns = read.columns.map(({ name, units }, at) => ({ name, units, role: roles[at] in ROLES ? roles[at] : "ignore" }));
  return { title, columns, rows: read.rows, in_run_order: Boolean(ordered) };
}

/** The calls of the rules' plan that are not made yet. */
export const unmade = (calls, made) => calls.filter((each) => !made.some((done) => done.id === each.id));

/** The table as text, a line for each row and a tab between its cells: what is on show while the calculations run. */
export const asText = ({ columns, rows }) => [columns.map(({ name }) => name), ...rows].map((row) => row.map((cell) => cell ?? "").join("\t")).join("\n");

/**
 * What each line of the text a review by rule quotes is, for the page to draw it by (own.js's `shaped`): the table
 * comes first, a line for its headings and one for each of its `rows`, and is drawn as a table; the lines of a
 * report after it are paragraphs, and a blank line is none.
 */
export const shapeOf = (text, rows) => text.split("\n").map((line, at) => (at <= rows ? "c" : line.trim() ? "p" : " ")).join("");
