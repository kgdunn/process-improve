// The review page's Python: Pyodide in a web worker, so the page shows each tool call while it runs.
//
// It starts Python as web/worker.js does for the designed-experiments page, with the code they share
// (../python-boot.js): the Pyodide release and the packages ../runtime.json names, then the process-improve wheel.
// A review fits models from its first call, so the packages a model is fitted with are here at the start. Then the
// reviewer's own Python: the doe-reviewer skill's scripts, which the build packs into reviewer.zip beside this file
// (scripts/build_web_app.py), and bootstrap.py, whose api_* entry points are all the page calls.
//
// shortcut: web/ served as it is has no reviewer.zip, so this page needs the build; drop the archive when the
// reviewer's Python moves into the package.

import { loadGlue, oneLine, startPython } from "../python-boot.js";

const say = (status, state = "busy") => self.postMessage({ status, state });

/** Where the skill's files are unpacked: its scripts go on Python's path, and its stylesheet stays beside them. */
const REVIEWER = "/reviewer";

async function boot() {
  const { pyodide } = await startPython(new URL("..", self.location.href), say, { fitting: true });
  say("Loading the reviewer's checks...");
  const packed = await fetch(new URL("reviewer.zip", self.location.href), { cache: "no-store" });
  if (!packed.ok) throw new Error(`reviewer.zip could not be read (HTTP ${packed.status})`);
  pyodide.unpackArchive(await packed.arrayBuffer(), "zip", { extractDir: REVIEWER });
  pyodide.runPython(`import sys; sys.path.insert(0, "${REVIEWER}/scripts")`);
  const glue = await loadGlue(pyodide, "bootstrap", { source: new URL("bootstrap.py", self.location.href).href });
  say("Finding the package's tools...");
  glue.api_tools("{}"); // fills the registry here, so that "Ready" means the page's first question is answered at once
  const version = pyodide.runPython("from importlib.metadata import version; version('process-improve')");
  say(`Ready: process-improve ${version}, running in this browser`, "ok");
  return glue;
}

const ready = boot().catch((err) => {
  const reason = `Could not start Python: ${oneLine(err)}`;
  say(reason, "error");
  throw new Error(reason);
});
ready.catch(() => {});

const ENTRY_POINT = /^api_[a-z_]+$/;

self.onmessage = async ({ data: { id, fn, payload } }) => {
  try {
    const refused = new Error(`${JSON.stringify(fn)} is not one of the page's entry points.`);
    if (!ENTRY_POINT.test(fn)) throw refused;
    const entry = (await ready)[fn];
    if (typeof entry !== "function") throw refused;
    self.postMessage({ id, reply: entry(payload ?? "{}") });
  } catch (err) {
    self.postMessage({ id, reply: JSON.stringify({ ok: false, error: oneLine(err) }) });
  }
};
