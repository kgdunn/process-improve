// The review page's Python: Pyodide in a web worker, so the page shows each tool call while it runs.
//
// It starts Python as web/worker.js does for the designed-experiments page, with the code they share
// (../python-boot.js): the Pyodide release and the packages ../runtime.json names, then the process-improve wheel.
// A review fits models from its first call, so the packages a model is fitted with are here at the start. The
// reviewer's own Python is in the wheel (process_improve.review); bootstrap.py, beside this file, holds the api_*
// entry points, which are all the page calls.
//
// Three things come later, since a reader who opens an example needs none of them. What a report is read with
// (openpyxl for a workbook, pypdf for a PDF) and what a tool draws a chart with (plotly) are installed when a call
// first lacks them. The designed-experiments page's own Python is loaded when the first review asks for the study
// its link opens, or when a reader's table of runs is read, which that Python does for both pages.

import { answer, loadGlue, onDemand, oneLine, provider, startPython } from "../python-boot.js";

const say = (status, state = "busy") => self.postMessage({ status, state });
const here = new URL(".", self.location.href);
const site = new URL("..", self.location.href);

async function boot() {
  const { pyodide, runtime, manifest } = await startPython(site, say, { fitting: true });
  // Under a name of its own: the designed-experiments page's Python is a bootstrap.py too.
  const glue = await loadGlue(pyodide, "second_opinion", { source: new URL("bootstrap.py", here).href });
  say("Finding the package's tools...");
  glue.api_tools("{}"); // fills the registry here, so that "Ready" means the page's first question is answered at once
  const version = pyodide.runPython("from importlib.metadata import version; version('process-improve')");
  say(`Ready: process-improve ${version}, running in this browser`, "ok");
  const { openpyxl, plotly } = onDemand(runtime, manifest);
  const later = { pypdf: { what: "pypdf", purpose: "PDF files", pins: runtime.reading }, openpyxl, plotly };
  return { pyodide, manifest, glue, provide: provider(pyodide, glue, later, say) };
}

const ready = boot().catch((err) => {
  const reason = `Could not start Python: ${oneLine(err)}`;
  say(reason, "error");
  throw new Error(reason);
});
ready.catch(() => {});

/**
 * Hand the review's Python the designed-experiments page's own, which makes a study of a review's runs and reads a
 * reader's table: the build's archive of it, or the file as a plain preview of web/ serves it. It is loaded once; a
 * load that failed is tried again by the next call that asks.
 */
let designs = null;
function withDesigns({ pyodide, manifest, glue }) {
  designs ??= (async () => {
    const archive = manifest.glue && new URL(`wheels/${manifest.glue}`, site).href;
    glue.designs_from(await loadGlue(pyodide, "bootstrap", { archive, source: new URL("bootstrap.py", site).href }));
  })().catch((err) => {
    designs = null;
    throw err;
  });
  return designs;
}

const ENTRY_POINT = /^api_[a-z_]+$/;

/** The entry points that ask the designed-experiments page's own Python: it makes a study, and it reads a table. */
const WITH_DESIGNS = new Set(["api_study", "api_table"]);

self.onmessage = async ({ data: { id, fn, payload } }) => {
  try {
    const refused = new Error(`${JSON.stringify(fn)} is not one of the page's entry points.`);
    if (!ENTRY_POINT.test(fn)) throw refused;
    const python = await ready;
    const entry = python.glue[fn];
    if (typeof entry !== "function") throw refused;
    if (WITH_DESIGNS.has(fn)) await withDesigns(python);
    self.postMessage({ id, reply: await answer(entry, payload ?? "{}", python.provide) });
  } catch (err) {
    // `failed` tells the page that Python itself did not answer: a refusal of bootstrap.py's has none.
    self.postMessage({ id, reply: JSON.stringify({ ok: false, error: oneLine(err), failed: true }) });
  }
};
