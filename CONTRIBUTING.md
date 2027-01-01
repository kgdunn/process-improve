# Contributing to process-improve

Bug reports, feature requests, and pull requests are welcome. This guide
covers how to set up a development environment and the conventions the
project follows.

By participating in this project you agree to abide by its
[Code of Conduct](CODE_OF_CONDUCT.md). To report a security vulnerability,
follow the [security policy](SECURITY.md) instead of opening a public issue.

## Development setup

Clone the repository and install it in editable mode with
[uv](https://docs.astral.sh/uv/), as CI does:

```bash
git clone https://github.com/kgdunn/process-improve.git
cd process-improve
uv sync --dev --all-extras
```

`--dev` installs the `dev` dependency group in `pyproject.toml`: the test
runner, linter, formatter, type checker, and the documentation toolchain.
`--all-extras` installs the optional runtime dependencies (`plotly`, `numba`,
`ruptures`, ...) that the gated public-API surfaces need. Install both: without
the extras a large part of the suite fails on `ImportError` rather than
skipping, because those tests exercise the extras. Use uv rather than pip: the
group holds `pyoptex`, which resolves beside the extras only through the
`[tool.uv]` overrides, and pip does not apply them.

`uv sync` also installs the `concept-graph` group: `relate-db`, the graph
database behind `experiments.knowledge.ConceptGraph`. It is a group of its own,
and not an extra, because it has no wheel for free-threaded Python: `[all]`
would not install there, and the free-threaded CI job leaves the group out
(`UV_NO_GROUP`). The tests that need it skip without it.

## Running tests

The full suite:

```bash
pytest
```

`addopts` in `pytest.ini` runs it in parallel, fails on a marker that is not registered, and
measures coverage with its gate. Do not clear it with `-o "addopts="`, which switches all three
off; `--no-cov` drops the coverage alone, for a run of part of the suite.

A focused subset, for example the multivariate tests:

```bash
pytest tests/test_multivariate.py -v --no-cov
```

Only the tests your branch can affect, judged from a static import graph of
`src/`, `tests/`, `web/` and `scripts/` (see `tests/_selection.py`):

```bash
pytest --no-cov --affected-since=origin/main
```

It counts committed, staged, unstaged and untracked changes since the merge
base. A test reaches a changed file through `import` statements, module names
and Python file names in string literals, and Python snippets held in strings;
a changed data file or document affects the code that names it. A change to
`pyproject.toml`, `pytest.ini` or `.coveragerc`, or a deleted file, runs
everything. The analysis is static and cannot see every import-time side
effect, so CI uses it only where a full run backs it up: on a pull request, the
`test` and `test-free-threaded` rows run the affected tests, and the `coverage`
job runs the whole suite. A pull request that changes only files under `web/`,
`tests/web/`, `docs/` or `changelog.d/` cannot change what the library does on
another Python or platform: its affected tests run once, in the ubuntu rows of
the newest Python, and the other `test` rows, `test-free-threaded` and
`coverage` skip their steps (`.github/actions/reaches-library`). A push to
`main` and the nightly run test everything on every row. Each job is split into duration-balanced shards: two for each
`test` and `test-free-threaded` row, four for the `coverage` job. The 3.12 `test` row
runs with `PYTHONOPTIMIZE=1`, to catch validation that an `assert` would lose
(the flag of `python -O -m pytest` would not reach the parallel workers):

```bash
pytest --shard=2/4                     # the second of four shards
pytest --no-cov --store-durations      # refresh tests/.test_durations.json
```

The shards of a job together are exactly the full suite. A stale durations file
only unbalances them. The `coverage-report` job warns when it is stale, and
uploads a fresh one, measured by the coverage shards, as the `test-durations`
artifact: refreshing the file is a download of that artifact from a recent run
on `main`.

Tests use real datasets (LDPE, SIMCA) alongside synthetic data; please keep
the real-dataset tests in place when adding new ones. New methods should have
tests for both basic functionality and edge cases.

### Test tiers

Tests are categorized via pytest markers so contributors can skip the ones
that are slow or network-dependent during local iteration. The full suite
runs in CI; the markers exist so a contributor doesn't pay for
multi-second or network-bound tests on every save.

| Marker | Meaning | Example | When to add |
|--------|---------|---------|-------------|
| (none) / `unit` | Fast in-process unit test. The implicit default; no decorator needed. | `test_int_returns_a_generator` | Default. |
| `integration` | Crosses module boundaries or exercises an external library's surface (statsmodels, plotly). | `test_campaign_output_feeds_the_alignment_tooling` | Add when the test wires several modules together. |
| `slow` | Multi-second wall-clock time, even on a fast laptop. | `test_permutation_null_flags_drivers_over_noise` | Add when the test takes >= 2 s. |
| `dataset` | Loads a bundled or remote real-world dataset (network or large file). | `test_oildoe_loads` | Add when the test depends on a real-data fixture, especially remote ones. |

`tests/test_readme_guards.py` checks that each example exists and carries its marker.

Common opt-in / opt-out invocations:

```bash
# Skip network-dependent dataset tests (useful when offline):
pytest -m "not dataset" --no-cov

# Skip slow tests during local iteration:
pytest -m "not slow" --no-cov

# Run only the network-dependent dataset tests:
pytest -m dataset --no-cov

# CI runs the full suite (no marker filter).
```

The markers are registered in `pytest.ini`, and `addopts` includes
`--strict-markers`, so a typo'd marker name is a collection error rather
than a silent warning. Tag a test by adding the decorator above the
function (or above the `class` to tag the whole class):

```python
import pytest


@pytest.mark.dataset
def test_loads_real_data(): ...
```

### Shared test helpers

Two helpers turn a claim about numbers into a test of three lines. Use them before writing a case by hand.

- `tests/_rates.py`: `assert_rate(event, stated)` draws many cases with a fixed seed and fails when the
  rate at which `event` happens is not the stated one. A limit that claims 95%, a test at the 5% level and
  an interval's coverage are each checked this way; one favourable case cannot show any of them.
- `tests/_invariance.py`: `assert_unchanged(compute, original, changed)` fails when a result depends on
  something it must not. `shuffle_rows`, `scale_column` and `shift_column` make the changed data: rows in
  another order, a column in other units, a response from another zero.

`tests/test_tool_row_order.py` applies the row-order check to each `@tool_spec` tool whose sample input
in `tests/test_tool_reproducibility.py` has its rows in a top-level list. A tool that fails it is fixed,
or entered in one of that file's tables with its reason.

In the library, compare with `_linalg.is_negligible(values, relative_to)` and not with an absolute
threshold (`np.allclose(values, 0)`, `abs(value) < 1e-8`): an absolute threshold gives another answer
when the data change units.

### Mutation testing

Coverage says a line ran; mutation testing says a test would notice if that line were wrong.
[mutmut](https://github.com/boxed/mutmut) changes one operator, constant or argument at a time in
the modules listed under `[tool.mutmut]` in `pyproject.toml`, reruns the tests that reach the
change, and reports each change no test fails as "survived". The nightly
`.github/workflows/mutation.yml` fails on any survivor and shows its diff in the run summary.
It runs the modules in parallel jobs, one per group of modules, each naming its mutants by
pattern (a mutant is called `<module>.x_<function>__mutmut_<n>`, or
`<module>.xǁ<class>ǁ<method>__mutmut_<n>` for a method). A module added to `[tool.mutmut]`
needs every function matched by exactly one group, which `tests/test_tooling_versions.py`
checks; a large module can be split between groups by function, as `_pls.py` is.

```bash
rm -rf mutants                                        # start fresh after editing the source
uv run --with mutmut==3.8.1 mutmut run --max-children 4
uv run --with mutmut==3.8.1 mutmut results            # the survivors
uv run --with mutmut==3.8.1 mutmut show <mutant>      # one survivor's diff
uv run --with mutmut==3.8.1 mutmut run --max-children 4 "process_improve.multivariate._pca.*"  # one module's mutants
```

A survivor is either an assertion to add, checked against a value derived independently of the
code, or an equivalent change that no test can see (`float("INF")` for `float("inf")`). Mark an
equivalent change on its line with `# pragma: no mutate - <why>`, so a reviewer can judge the
reason. Start each new module from a fresh `mutants/` directory: a rerun after editing the source
can report a mutant as killed when it was not.

A mutant whose tests run past mutmut's time limit (3 times the summed time of every test that
reaches it, `timeout_multiplier` in `pyproject.toml`, or twice that in CPU time) counts as caught, as
in mutmut's own score: the change made the code loop or slow down, and the tests saw it. Whether a
mutant times out depends on the machine, so one that timed out on CI may fail its tests locally
instead; either way it is caught.

A test that draws random numbers or folds passes a seed or a `random_state` to each draw, so a
mutant is killed on every run or on none. `tests/test_seeded_randomness.py` fails on a generator, a
shuffling splitter or an integer `cv` written in a test without one. It cannot see a package function
that shuffles folds by default, such as `PLS.select_n_components(X, Y)`: pass its `random_state` too.

### The README is tested

The README is the first code a new user runs, so CI checks it like code:

- `tests/test_readme.py` runs every Python block of `README.md` and
  `SKLEARN_COMPATIBILITY.md` in order, and compares each `print(...)  # output`
  comment with what the line prints. When a change moves a number, update the
  comment in the same pull request.
- `tests/test_readme_guards.py` checks the rest of the page, offline: every call
  quoted in the text or a table names a real function, method and keyword; every
  link into the repository or the documentation resolves; and the installation
  lines match `pyproject.toml`, so a new extra has to be documented.
- `tools/check_readme_links.py` requests every link to another site, and checks
  that the openmv.net data files still match the bundled copies behind the
  README's numbers. It also requests the links out of factori.al's page for
  learning (`web/map/index.html`): the book's chapter, the course, and the
  course's videos, which it asks YouTube for through oEmbed.
  `.github/workflows/readme-links.yml` runs it weekly and on pull requests that
  touch one of these pages, and opens an issue when a weekly run fails.

### The browser app is tested

The no-install app in `web/` runs the package in the reader's browser, through
`web/bootstrap.py`. Its tests are in `tests/web/` and run with the rest of the suite:

- `tests/web/api/` drives `bootstrap.py` through its JSON entry points, as the page
  does: a module per entry point, plus `test_errors.py` (every refusal the page can
  show), `test_envelope.py` (the shape of every reply) and `test_contract.py` (every
  key, and its type, that `app.js`, `charts.js` and `python.js` read from a reply).
- `tests/web/page/` checks the page without a browser: each control and rule the HTML
  and JavaScript repeat from `bootstrap.py`, the build in `scripts/build_web_app.py`,
  and the code the "Show the Python" panels write. The tests that run the page's
  JavaScript need Node.js, and skip without it.
- `tests/web/js/` unit-tests the page's JavaScript with Node.js's own test runner
  (`node --test`, Node.js 22.7 or later): `web/logic.js`, which holds what the page
  counts, decides, formats and sorts apart from the document, and the figures
  `web/charts.js` builds.

`pytest tests/web --no-cov` runs them, and `--affected-since` selects all of them when any
file of the app changes. `web/bootstrap.py` counts towards coverage, so the patch gate
applies to it.

CI's `web-app-webkit` job runs the browser tests of the forms, the run sheet, the layout and
the review page again in WebKit, Safari's engine, and `CI passed` needs it: a fault only Safari shows (a press
it sends nowhere when the page changes under it) is then caught before it ships. To run a
test there yourself, install it once with
`uv run --with playwright==1.64.1 playwright install --with-deps webkit` and set
`PI_BROWSER=webkit`. A test that opens a tab, writes to the clipboard or draws a finger's
gesture stays out of that job's list: Playwright's WebKit refuses the first two and emulates
the third differently. Where a file holds one such test, the job leaves that test out by name
(`--deselect`), as it does for the review page's. A new test file of a form or of the layout joins the list in
`.github/workflows/run-tests.yml` once it passes there.

Three slower tiers run only when asked for, since they need a browser, Pyodide, or both.
CI's `web-app` job runs all three, in three duration-balanced parts (`--shard`). On a pull
request it runs only the tests the change can reach (`--affected-since`), and a part with
none skips its setup; a change to the changelog, a tool, the Sphinx docs or a test outside
`tests/web` reaches none. Each part prints the seconds each browser-test file took, for
`tests/.test_durations.json`, which the coverage shards' refresh leaves alone:

- `tests/web/e2e` (`--e2e`): the page in Chromium, through Playwright, with its Python
  answered natively by `bootstrap.py` in the test process. It needs neither Pyodide nor
  the network, and each test gets a fresh page; a console error fails the test.
- `tests/web/live` (`--live`): the built app in Chromium, with Pyodide in its worker. Its
  `smoke` tests also run in `docs.yml` against the build, so an app that does not
  work is not deployed; again once factori.al serves it (`tools/wait_for_web_app.py` waits
  for the published manifest to name the commit); and weekly against the published app, in
  `web-app-live.yml`, which also reports a pin in `web/runtime.json` that is no longer the
  latest release (`tools/check_web_runtime.py`). When npm has a newer Pyodide, that workflow
  runs the wasm and live tiers on it and says in its summary whether moving the pin is safe.
- `tests/web/wasm` (`--wasm`): the app's Python under Pyodide in Node.js, asked what
  native Python is asked; the answers must agree. Node.js runs Pyodide's npm package with
  the folder of the release the page loads beside it (`distribution` in `web/runtime.json`),
  which `tests/web/_pyodide.py` fetches and checks against that folder's lock file.

To run them locally:

```bash
uv run --with playwright==1.64.1 playwright install chromium     # once, for --e2e and --live
npm install --prefix ~/.cache/process-improve/node --no-save \
  pyodide@$(jq -r .pyodide web/runtime.json)                      # once, for --wasm
uv run --with playwright==1.64.1 pytest tests/web --e2e --live --wasm --no-cov
```

`--live` and `--wasm` build the app into `~/.cache/process-improve/web-app`, unless
`--web-app` names a build directory or a URL (the published app, for instance). Behind a
proxy, set `HTTPS_PROXY`: Chromium is pointed at it. `--e2e-headed` shows the browser, and
`--e2e-artifacts DIR` keeps a trace and screenshots of each failing browser test.

When you change the app, the tests move with it:

- A new entry point, or a new key the page reads from a reply: a test in
  `tests/web/api/`, and the key in `READS` in `test_contract.py`.
- A new refusal (a `raise ValueError(...)` in `bootstrap.py`): a case in `REFUSALS` in
  `test_errors.py`. The suite fails, naming the message, until there is one.
- A choice the page repeats from `bootstrap.py`, so the form is right before Python
  loads: a test in `tests/web/page/test_parity.py`.
- A helper that needs no document (a rule, a format, a sentence): in `web/logic.js`, with a
  test in `tests/web/js/logic.test.mjs`.
- A new control, step or message on the page: a test in `tests/web/e2e`, which drives the
  page as a reader would. `window.__pi` (`tests/web/harness.js`) records each call to
  Python, and can hold a reply back or give one, for races and error paths. The page shows
  one phase at a time (Design, Run or Learn): a test shows the phase that holds what it types
  into or clicks first, with `reveal` in `tests/web/e2e/_page.py`, as a reader presses its tab.
- A new word in `web/glossary.js`: its term of the concept map in `CONTEXT` there, which its
  definition's "See it in context" opens, or its name in `NO_CONTEXT` in
  `tests/web/page/test_concept_map.py` when the map has no term for it and none near.
- A new package the page loads into Pyodide: in `web/runtime.json` only, which
  `web/python-boot.js`, the wasm tier and CI read. One from PyPI is pinned (`name==version`)
  to the version the wasm tier installs; `tests/web/page/test_runtime.py` checks both.
  A package that only some calls need stays out of start-up: the name it is imported by
  goes in `ON_DEMAND` in `bootstrap.py`, and `onDemand` in `web/python-boot.js` says what to
  install when a call first lacks it (`tests/web/api/test_on_demand.py`). A call that stops
  on the missing import is answered with `needs`, wherever the import is; the worker installs
  the package and makes the call again.
- A new file in `web/`: in `APP_FILES` in `scripts/build_web_app.py` if the page loads
  it, and in `APP_SOURCES` in `tests/web/_support.py` either way.
- A change to what a study a reader kept shows when it opens again, from a link or a study
  file: the same change in `tests/web/e2e/golden/studies.json`, which holds links made on
  factori.al and what each showed. `test_golden_studies.py` fails until it agrees, so the
  change is seen in review. Never re-make the links: they stand for the ones readers keep.
  A new format a link or a file can be saved in keeps every older one opening.
- A new example the book links to (`https://factori.al/?book=<name>`): an entry in
  `web/book-examples.json`, and a case in `tests/web/api/test_book_examples.py` holding
  the numbers the book prints for it; the suite fails until there is one. Its name is
  printed in the book, so keep it once published: the book checks every name it uses
  against `book/index.json` on factori.al.

The app is described from one document, [`web/FEATURES.md`](web/FEATURES.md): what it does
today, grouped by kind. A change a reader of the app would notice (a design, a chart, a
calculation, a control, a file it reads or writes, a limit: added, changed or taken away)
changes that document in the same pull request, and nothing planned goes in it.
`tests/web/page/test_features.py` fails while a design, a chart, a process to practice on, a
limit or a count the document states is not the app's. The rest is prose, which a reviewer
reads against the change. The app shows the document as a page, `web/features.html`, from the
line `<!-- features.html shows what follows -->` on, so below that line it is written for a
reader of the app: no path into the repository, and only the Markdown `web/features.js`
reads (headings, paragraphs, lists, tables, bold, italic, code and links).

That page shows a picture of each chart, from `web/chart-pictures/`, named by the chart's key
in `CHARTS` (`web/logic.js`). `tests/web/e2e/test_chart_pictures.py` draws them from the app
itself. Draw them again after a change to how a chart looks, and commit the files:

```bash
PI_WRITE_CHART_PICTURES=1 uv run --with playwright==1.64.1 pytest tests/web/e2e/test_chart_pictures.py --e2e --no-cov
```

A new chart adds its key to one of the studies in that file, the line of its picture under
its point in the document, and its file to `APP_FILES` (`scripts/build_web_app.py`) and
`APP_SOURCES` (`tests/web/_support.py`). `tests/web/page/test_features.py` fails until each
is there.

The page starts Python in a worker (`web/python-boot.js`), and four choices keep that
start short. Pyodide's packages come from the release's `pyc` folder, compiled to bytecode
already. The build compiles the app's own Python the same way, the wheel and `bootstrap.py`,
for the Python `web/runtime.json` names: uv fetches that interpreter, and a build that
cannot get it still works, starts more slowly, and fails the smoke tests, so it is not
deployed. openpyxl and plotly are installed when a call first needs them, from the exact
files the build resolved for them (`on_demand` in its manifest: PyPI is asked once, as the
build runs), so the page asks no package index and every visit installs the same files.
statsmodels and scikit-learn, which a model is fitted with, are left out of the start too
(`fitting` in `web/runtime.json`): the page is ready once a design can be made, the worker
fetches the two in the background as soon as it is, and a fit that comes sooner waits for
that same install. So no step of designing may import either one. A step that did would not
fail on the page, it would wait, and only a test sees that:
`tests/web/api/test_browser_safe.py` runs a visit that ends with a run sheet with both
refused. A change to any of the four is measured, not assumed: time the start in a browser
before and after. And it is run under the wasm and live tiers before it is pushed: only
real Pyodide shows which packages a package brings with it (patsy needs `packaging`, which
the release lists under statsmodels), and that a package's files are in place before it
can be imported, which is why the page's Python refuses one the worker has not finished
installing (`_NotYet` in `web/bootstrap.py`).

A copy of the built app is kept in the reader's browser, so it opens without a network.
`web/offline.js` makes the copy from the build's own lists of files, drops what earlier
builds left in it, and says in the footer what it holds by reading the copy, never a note of
what was once copied. A service worker, `web/sw.js`, serves it. The worker holds no list of
files and reads none: a file whose address names its version is served from the copy, and the
app's own files come from the network whenever it answers. A page asked for with no network
that the copy does not hold is answered by the worker with a few words and the way back to the
app; a page small enough to keep unasked is named to the copy instead (`linked` in
`web/offline.js`). A new address the page loads from needs its rule there, which
`tests/web/page/test_offline.py` checks for the ones it knows.
Both files run under Node.js against a stand-in for the browser (`offline.test.mjs` and
`sw.test.mjs` in `tests/web/js`), visit after visit; the live tier opens the built app without
a network (`tests/web/live/test_offline.py`). The stand-in does what a browser does, which is
not always what the specification says: Chromium makes a cache when one is only looked up by
its name, and the stand-in did not until a removed copy came back that way. When the live
tier finds what the stand-in let pass, the stand-in is changed first, so that the test fails
under Node.js before the code is fixed. The other browser tests run without the worker: a
request it answers passes by Playwright's routes.

The app is served at https://factori.al/. On each push to `main`, `docs.yml` sends the
build the smoke tests passed to factori.al's server over SSH (`deploy-factorial`) and runs
the smoke tests against it once it is served. GitHub Pages keeps a copy at `/app`, for older
links and releases of the package, with a signpost in each page (`scripts/move_pages_copy.py`):
a browser with no study saved there goes on to factori.al, one with studies is told how to
take them along (#1237). [`deploy/factorial/README.md`](deploy/factorial/README.md)
covers the server: its one-time setup, what it logs, and how to roll back.
- A new design type or simulated process: in `ALL_DESIGNS` or `ALL_SCENARIOS` in
  `tests/web/_support.py` (a mixture design in `ALL_MIXTURES`), so the tests that run over every one
  include it.

### Writing for the browser app

The page is read on a phone first, so each screen carries one idea that a reader takes in at a glance.

- **One or two numbers per screen,** and only those that answer the reader's question. "Experiments
  here usually have about 3 factors and a dozen runs" is a whole screen's worth.
- **Counts become words:** most, usually, a few, about a dozen. Write "Most are full factorials",
  not "81 of 126 are full factorials".
- **Spread and fraction become a picture:** a dot chart, a bar, a sketch of a design's runs, with a
  legend in words.
- **Exact numbers go behind a "Show the numbers" link,** and on the page a reader opens to check
  them, such as a case's printed values next to Factorial's.
- **Use the names the reader knows:** a book, a field, an example. Do not use the catalog's own
  terms (tier, cause, check).
- **Claim no more than the data hold.** Where a difference has no known cause, say so.
- **Red says something failed; ochre says what to do next.** A setting the page waits for the reader to
  change (a design type that does not take the factors, a value not typed yet) is a step to take: give the
  line the class `todo`, or the status line the state `"todo"`, which says it in ochre beside the ochre
  diamond, and give its box `aria-invalid`, which has an ochre edge. Keep red (the class `error`) for what
  went wrong: an analysis that could not run, Python that could not start, a report that did not go.
  The rows of the review page's calculations are shaded the same way, and green once done: there ochre
  says a calculation is running.
  `tests/web/page/test_red_is_for_failures.py` counts each line that sets red, so a new one fails until its
  author has chosen.

## Linting and formatting

```bash
ruff check .                # lint
ruff format .               # format
ruff format --check .       # what CI runs: fails instead of rewriting
mypy src/process_improve    # type check
```

The line length is 120 characters.

Ruff covers linting, formatting, and import sorting; do not add black, flake8,
or isort configuration.

The lint job runs `ruff check .` **and** `ruff format --check .` as two
independent gates, so a clean `ruff check .` says nothing about formatting. Run
both before pushing, or install the pre-commit hooks, which run the same pair.
Keep the `ruff-pre-commit` `rev` in `.pre-commit-config.yaml` in step with the
`ruff` pin in `pyproject.toml`; if they diverge, code formatted locally can
still be rejected by CI. `tests/test_tooling_versions.py` enforces this for ruff
and mypy, so an update of either hook fails until its pin moves with it.

[pre-commit.ci](https://pre-commit.ci) runs the same hooks on every pull request
and pushes the fixes it can make, so a contributor without the hooks installed
still lands formatted code. Its quarterly autoupdate PRs bump the hook
revisions; when one moves ruff or mypy past its pin, finish that PR by moving
the pin in `pyproject.toml` too.

## Code style

- **Docstrings:** NumPy style throughout (Parameters, Returns, Examples,
  See Also, References), with type annotations in both signatures and
  docstrings.
- **Fitted attributes:** follow the sklearn convention of a trailing
  underscore (`scores_`, `loadings_`, `spe_`, ...).
- **Scaling:** prefer `MCUVScaler` (mean-center, unit-variance) for preparing
  data before fitting models.
- **Prose:** do not use em-dashes in code, comments, docstrings, or commit
  messages; use a hyphen, a semicolon, or split the sentence.
- **Text encoding:** pass `encoding="utf-8"` to every `open`, `read_text`,
  `write_text` and text-mode `subprocess.run`; for a Python child process, which
  writes in the locale's encoding, pass `encoding="locale"`. Windows defaults to
  cp1252 otherwise (#994). CI runs the tests with `PYTHONWARNDEFAULTENCODING=1`,
  and `tests/conftest.py` fails the run on such a call in the repository's own
  code; run `PYTHONWARNDEFAULTENCODING=1 pytest` to see them locally.

### Complexity budget

The four complexity rules (`C901` too-complex, `PLR0912` too-many-branches,
`PLR0913` too-many-arguments, `PLR0915` too-many-statements) are silenced
in-line at many sites. They are a real signal: the functions carrying them are
the ones no single reader can hold in their head, and they are where the bugs
turn up (#307).

The count is a **ratchet**, not a style preference:

```bash
python tools/complexity_budget.py        # counts, budget, and what to split next
```

The script asks ruff with `--ignore-noqa`, so it counts functions that genuinely
breach a threshold rather than `# noqa` comments, and it ranks them by how far
past the threshold they are. `tests/test_complexity_ratchet.py` turns that into
a CI gate, in both directions:

- A count **above** its budget fails: the change made the code worse in exactly
  the way #307 is about. Split the function, or make the case in #307 for
  raising the budget.
- A count **below** its budget also fails, with the one-line fix in the message:
  lower `BUDGET` in `tools/complexity_budget.py`. That is what stops a refactor
  being silently spent by the next change.

**Target: 91 breaches, half of the 185 of June 2026.** It was set for v2.0, which
shipped above it, and has no new date. The script prints today's count. Since
June, `max-args` went from 5 to 7, so part of the fall since then is a wider
limit and not a split function. The top entry of the report is a good one to
split next.

A new `# noqa` for one of these four rules needs a trailing comment saying why
the refactor is deferred, the same as any other deliberate suppression.

### API consistency

Functions and estimators that do the same job must present the same API.
Concretely, across a family of siblings (`PCA` / `PLS` / `TPLS` / `MBPLS` /
`MBPCA`, or `robust_regression` / `multiple_linear_regression`):

- **The same key or attribute name means the same quantity everywhere.** If
  one function returns `t_value`, every sibling that can compute it returns
  `t_value`, holding the same statistic. Reusing a name for a different
  quantity is worse than not providing it at all.
- **A key that is documented must be populated.** Do not document a return
  value the code never assigns; either compute it or remove it from the
  docstring. Where a value is genuinely undefined (a degenerate fit, for
  example), return `NaN` and say so in the docstring.
- **Sibling methods return the same shape of thing.** A method that returns a
  `DataFrame` on one estimator should not return a `Series` on its sibling.
- **A convention chosen once applies everywhere.** Degrees of freedom,
  permutation-test corrections, centered versus uncentered moments, and similar
  choices should not vary between neighboring functions. If two conventions
  are genuinely both needed, name the difference in both docstrings.

When a fix makes one member of a family better, check the others in the same
change; a divergence introduced quietly is expensive to find later.

For the multivariate family, `tests/test_family_contract.py` makes this rule
a test (#1149). Its registry, `FAMILY`, says how to fit each estimator. The
tests compare the members' public methods, attributes and parameters, give
every member the same bad inputs (`CASES`), and call each public callable that
takes a `random_state` with each type it accepts. A PR that changes one
estimator's public surface updates that file in the same change:

- a new estimator goes in `FAMILY`, or in `OUT_OF_SCOPE` with the reason;
- a method or attribute that only some members have goes in `EXEMPT` with the
  reason, or in `KNOWN_GAPS` with the issue (`EXEMPT_PARAMETERS` and
  `SIGNATURE_GAPS` for a parameter);
- a guard added to one estimator adds its input to `CASES`, so the other
  members are checked in the same change (`EDGE_EXEMPT` and `EDGE_GAPS` for a
  member that answers otherwise);
- a fix removes the gap's entry: a gap that is fixed but still listed fails.

### Naming conventions

- **`pi_` prefix on attributes** stands for **"process-improve"** and marks
  library-managed metadata on `Expt` (and related) objects: `pi_title`,
  `pi_source`, `pi_units`, `pi_range`, `pi_lo`, `pi_hi`, `pi_center`,
  `pi_name`, `pi_region`. The prefix exists to keep these reserved names from colliding
  with column names from a user-supplied DataFrame. Treat `pi_*` attributes
  as part of the public API surface; new metadata fields should use the
  same prefix.
- **`Expt`** is the canonical (and only) name for the experiment container
  class, an abbreviation of "Experiment". It is a `pd.DataFrame` subclass
  carrying the `pi_*` metadata above. The abbreviation predates the rest of
  the package's spell-out-everything convention; it is retained for backwards
  compatibility.
- **Name arguments and result keys for what they are, not by a letter or a
  source's label.** Sources label the same thing differently: Box and Draper's
  "B canonical form" is the surface centered on the stationary point, while
  earlier notes here used "B" for the ridge form, and the key `b_canonical`
  held neither. So the forms are `canonical_axes` and `ridge_form`, and each
  docstring gives the source's label with its citation. A retired name is not
  reused for something else: a caller still reading it would get other
  numbers with no error.
- **Units of measurement follow a name in square brackets**, `Temperature [degC]`,
  never round brackets. This holds for an axis title, a column heading, a
  study's title and the Python the browser app shows. The app writes it in one
  place on each side, `withUnits` in `web/numbers.js` and `_with_units` in
  `web/bootstrap.py`, and `tests/web/page/test_parity.py` fails if a file of
  the app writes units in round brackets itself. What a reader types or pastes
  with round brackets, `Yield (%)`, is still read.

## Adding a public name to the experiments package

`process_improve.experiments` imports each public name from its module when the name is
first asked for (PEP 562), not when the package is imported, and `process_improve` does the
same for the five names it offers. Making a design then loads neither statsmodels nor
scikit-learn, which only a fit needs, and the browser app is ready before either is
fetched. A new public name goes in three places in `experiments/__init__.py`: the import
under `TYPE_CHECKING`, for a type checker; `_WHERE`, which is what runs; and `__all__`.
`tests/test_lazy_imports.py` fails until the three agree, and fails if making a design
starts to load either package. A module that a design needs imports neither at its top:
what both it and the fitting code share lives in a module of its own, as the formula
checks do in `experiments/_formula.py`.

The two packages still look as they did when they imported everything themselves, and
`process_improve/_lazy.py` is what keeps that: a module is an attribute of its package
without an import of its own (`experiments.models.lm`), and a name is imported under one
lock, so several threads may ask a package at once. The lock does not cover an `import`
statement that runs in another thread at that moment, which `_lazy.py` says where it is
made. It asks one thing of the library: no module takes a name from either package at its
top (`from process_improve.experiments import Factor`). It imports from the module that
holds the name (`from process_improve.experiments.factor import Factor`), as every module
does now, or inside the function that needs it. A module that asked the package would wait
for the lock while holding its own import lock, which the thread ahead of it may need; the
same test file fails on one that does.

A module of the package that needs an optional extra (`mcp_server`) is listed by `dir()`
like any other, and is no attribute where the extra is missing: `help()` and
`inspect.getmembers()` ask for every name listed, and take no other answer than
`AttributeError`. The error names what is missing, and `from process_improve import
mcp_server` raises the module's own `ImportError`.

## Adding new methods to PCA / PLS

1. Add the method to the class. The implementation is split across focused
   submodules: PCA is in `src/process_improve/multivariate/_pca.py` and PLS in
   `_pls.py`, with shared plotting in `plots.py`, limits in `_limits.py` and
   diagnostics in `_diagnostics.py`. `methods.py` is only a re-export shim that
   keeps every public name importable from one stable path, so adding a method
   there has no effect.
2. Use a NumPy-style docstring with Parameters, Returns, and Examples
   sections.
3. Add tests in `tests/test_multivariate.py`, or in the more specific
   `tests/test_multivariate_*.py` file, using both real datasets and
   synthetic data.
4. If the method belongs on both PCA and PLS, implement it on both with the
   same API signature.
5. Verify with `pytest tests/test_multivariate.py -v --no-cov`.

<a id="adding-a-case-to-the-reference-catalogue"></a>

## Adding a case to the reference catalog

A case is an experiment or a design in one of the source files of
`src/process_improve/datasets/experiments/reference_catalogue/`. It holds the
source's runs as printed and every number the source prints for them, each with
where it is printed (a page and a short quotation) and a `check` that says how
to recompute it.

**Every number that is not recomputed, and every recomputed number that does not
agree with its source, records its cause.** Put a `"cause"` key in the same
check, right after the reason:

- A check without a `kind` gives the reason in `manual` and a cause from
  `reference_catalogue.UNCHECKED_CAUSES`:
  - `library_gap`: the library has no function for it yet. The page
    *Reproduced from the books* lists these as what the library lacks, so the
    reason names the missing method in a clause that starts "the library has
    no ...".
  - `check_gap`: the library computes it, but no check kind reads it yet.
  - `data_not_printed`: the source does not print the data it is worked from.
  - `not_a_result`: there is nothing to recompute: a statement in words, an
    input or a choice, a reading off a plot, a unit conversion, or arithmetic
    on numbers that are checked.
- A check whose number does not agree gives the reason in `disagreement` and a
  cause from `reference_catalogue.DISAGREEMENT_CAUSES`:
  - `source_error`: the source misprints the number or works it out wrongly,
    and the library's value follows from the source's own data. The reason
    shows how.
  - `incorrect_option`: a quiz option that the answer key marks incorrect
    (`where.answer_key` is `"incorrect"`). Use it then, and only then.
  - `source_rounding`: the source works from values it has already rounded,
    or it is one unit off in its last digit.
  - `method`: the source uses another convention, definition, model or
    software.
  - `library`: a bug or a limitation of the library.
  - `unexplained`: the cause is not known yet.

A check whose number does not agree also records the library's own value, in
`found` on the line after the `disagreement`: written to the digits the source
prints (to three figures where it is 0 at those digits and is not 0), a matrix as
lists, a check of words as its text. The test holds the
library to it, so a change that moves one of these numbers fails as it does for
a number that agrees. `uv run python scripts/catalogue_found.py <source>` works
it out and writes it.

`source_error` and `incorrect_option` do not count against the case on the
page: the library's value is the right one. So when two causes fit, choose
the one that does not clear the library (`unexplained` or `method` before
`source_error`).

A number that agrees has no `cause`. The pages of factori.al show each number that
differs, and each `library_gap`, by what it is in plain words: `web/quantities.json`
names each `what` ("a sum of squares" for `anova_sum_sq`). A `what` new to those
numbers needs a name there. `tests/test_reference_catalogue.py` fails on a case
that breaks these rules. Run it before you push:

```bash
uv run pytest tests/test_reference_catalogue.py --no-cov -k "cause or incorrect_option or plain_name"
```

**A new or changed case changes the index that a search reads.** Write it again with
`uv run python scripts/catalog_index.py` (about 20 seconds), and commit
`reference_catalogue/index.jsonl` with the case. The same holds for a change to a generated design, or to
how a design is described: `tests/test_design_catalog.py` fails until it is done.

**What the library warns of on a case's data is recorded too.** `tests/reference_catalogue_warnings.txt` has a line for
each case whose fits warn, or cannot do every analysis. The slow tier's `tests/test_reference_catalogue_warnings.py`
prints the lines to add or remove; look at a new one as you would at a number that moved.

**The validation pages count these numbers.** A case or a cause that changes a count changes it in
`docs/validation.rst` and `web/validation.html` too, written by hand:
`uv run pytest tests/test_docs_validation.py tests/web/page/test_validation.py tests/web/page/test_welcome.py --no-cov`
fails with today's number until each page has it.

**A response measured as a curve** (a time course, a profile or a spectrum per run) is one
response, named for the whole curve, with a `curve` key. Its points are columns of the run table,
one row per run as for every other response. `curve.columns` lists them in order along the curve,
and `curve.argument` says where each is read: its `name` and `units`, and either `values` (the
points every run shares) or `columns` (the run table's columns that hold each run's own times, so
runs may be sampled at different times or a different number of times, with `null` for a point a
run lacks). A check that names no `response` is about the first response that is not a curve.
For example, the color-development case of the book:

```json
{"name": "colour", "units": "absorbance", "description": "...",
 "curve": {"columns": ["t0", "t1", "t2"], "argument": {"name": "time point", "units": "", "values": [0, 1, 2]}}}
```

## Submitting changes

- Open a pull request against `main` with a clear description of the change
  and why it is needed.
- CI runs no job on a draft pull request. Open it as a draft while you work, and
  mark it ready for review when it is finished: that runs every check once.
- Do not bump the version. Add your changelog entry as a fragment,
  `changelog.d/<yyyy-mm-dd>-<slug>.<type>.md` (see [`changelog.d/README.md`](changelog.d/README.md)),
  and leave `CHANGELOG.md`, `pyproject.toml` and `CITATION.cff` alone; the
  version is set at release time (see "Versioning policy" below).
- Bugs and feature requests can also be filed on the
  [issue tracker](https://github.com/kgdunn/process-improve/issues).

## Versioning policy

The package uses three-part semantic versioning: `MAJOR.MINOR.PATCH`.

- **PATCH** (`1.22.8 -> 1.22.9`): bug fixes, CI / workflow changes,
  documentation updates, dependency bumps, small refactors. Public
  signatures are unchanged. Behavior changes are only allowed when
  fixing a documented bug.
- **MINOR** (`1.22.9 -> 1.23.0`): new features, new modules,
  significant API additions, or meaningful behavioral changes.
  Backwards-compatible by default; deprecations follow the schedule
  in [`docs/development/deprecation_policy.rst`](docs/development/deprecation_policy.rst).
- **MAJOR** (`1.x.x -> 2.0.0`): incompatible removals. Anything
  previously deprecated under the policy can be removed here.

Reset rules:

- Bumping MINOR resets PATCH to 0 (`1.22.9 -> 1.23.0`).
- Bumping MAJOR resets MINOR and PATCH to 0 (`1.23.4 -> 2.0.0`).

### When the version is bumped

**Not in your pull request.** A pull request adds its entry as a fragment in
`changelog.d/` and leaves `CHANGELOG.md`, `pyproject.toml` and
`CITATION.cff` alone. The version is set once, at release time, from
everything that accumulated in the fragments and under `[Unreleased]`.

This is deliberate. Every pull request bumping the same line of
`pyproject.toml`, the same line of `CITATION.cff`, and inserting at the
same anchor in `CHANGELOG.md` makes every open pull request conflict with
every other one, on three lines that have nothing to do with the work.
The conflicts are not telling you anything, and resolving them costs a
rebase per merge. A fragment is a file of its own, so two pull requests'
entries never meet until the release files them.

### Choosing the level at release

The headings under `[Unreleased]` decide it, so the level is read off the
changelog rather than argued about. A fragment's type is the heading it is
filed under, so `changelog.d/2026-10-18-glm.added.md` counts as `### Added`:

| Highest heading present under `[Unreleased]` | Level |
|---|---|
| `### Removed` | MAJOR |
| `### Added` or `### Deprecated` | MINOR |
| anything else (`Changed`, `Fixed`, `Security`, `Documentation`) | PATCH |

`### Deprecated` sits at MINOR to match
[`docs/development/deprecation_policy.rst`](docs/development/deprecation_policy.rst),
which announces a deprecation in an `X.Y.0` release. Announcing one breaks
nothing, but it does add a warning the caller did not get before, and the
message has to name the version that announced it, so it needs a version of
its own to name. The removal it schedules is the MAJOR, and lands later
under `### Removed`.

This makes the level a consequence of how each entry was filed, which is
the decision the author already made when writing it. If an entry is
filed under the wrong heading the level comes out wrong, so file it where
it belongs; that is easier to review in a pull request than a version
number is.

### Cutting a release

1. Run `python tools/changelog.py build`. It files every fragment in
   `changelog.d/` under its heading in `## [Unreleased]` and deletes it.
2. Read the headings under `[Unreleased]` and pick the level from the
   table above.
3. If the app at https://factori.al/ looks different since the last release, make the README's
   `docs/_static/readme/app-demo.gif` again, as `tools/branding/README.md` says, and commit it.
4. In one commit, with the result of step 1: set `pyproject.toml` `version`,
   set `CITATION.cff` `version` to the identical value and `date-released`
   to today, rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`, open a
   fresh empty `## [Unreleased]` above it, and add the compare link to the
   footer.
5. Once that commit is on main, tag it and push the tag with `tools/tag_release.sh X.Y.Z`. The
   script finds the commit of main that first carried the version, checks `pyproject.toml`,
   `CITATION.cff` and `CHANGELOG.md` on it, checks that the tag is new, then tags that commit and
   pushes the tag. Each check prints its result, and the script stops at the first that fails.
   `DRY_RUN=1 tools/tag_release.sh X.Y.Z` runs the checks only.
   It works on the clone it is in and reads `origin/main` only, so the clone may be on any branch and
   needs no `git pull`. The clone's copy of the script must be main's: after `git fetch origin main`,
   `git diff --exit-code --stat origin/main -- tools/tag_release.sh` prints nothing when it is. When it
   differs, put the clone on main first (`git switch main && git pull --ff-only`).

`publish.yml` refuses to ship if the tag does not equal
`v<pyproject version>`, or if `CHANGELOG.md` has no `## [X.Y.Z]` heading,
so a release that skips step 2 fails loudly rather than shipping a wrong
version.

If a step after the upload to PyPI fails, re-run the failed job. The upload skips the files PyPI
already has, and the release step makes or updates the GitHub release.

### What counts as a breaking change

A change is breaking if any of these are true:

- A documented public name (function, class, attribute, kwarg) is
  removed, renamed, or moved.
- A public function's signature changes in a way that fails
  existing valid call sites (a positional becomes keyword-only,
  a required kwarg is added without a default, a kwarg default
  changes meaning).
- A `Bunch` return type loses or renames a field.
- A `@tool_spec` tool is renamed, has a schema field removed, or
  changes the meaning of an existing field.
- A documented behavior (e.g. "PCA returns sign-flipped loadings
  by the Wold convention") is silently changed.

A change is **not** breaking if:

- A new optional kwarg is added with a default that preserves the
  previous behavior.
- A new public function or attribute is added.
- A `Bunch` return type gains a field.
- A documented bug is fixed.
- Internal (`_`-prefixed) code is refactored without affecting any
  public surface.

Breaking changes always require a deprecation cycle; see the
linked policy below.

## Performance-regression policy

Public-API algorithms (PCA fit, PLS fit/predict, ``analyze_experiment``,
``evaluate_design``, batch alignment) are expected not to regress in
wall-clock time. The rule of thumb:

- A PR that knowingly slows a hot path by more than ~10% must say
  so in the PR description and justify the trade-off (correctness
  fix, security guard, deprecation prep).
- The tests in `tests/perf/` are **not** wall-clock benchmarks. They
  assert deterministic cost-shape properties of the ENG-18 lazy-frame
  design (the public DataFrame views are built once and cached,
  pickling excludes the cache, `transform` / `predict` never touch the
  frame views) and of `check_random_state` (generator pass-through by
  identity). They fail on a real structural regression, such as losing
  a cache or re-routing a hot path through a DataFrame conversion, but
  a plain slowdown does not trip them.
- Wall-clock regression gating is the perf-baseline CI job, which is
  still **planned**
  ([ENG-15](https://github.com/kgdunn/process-improve/issues/297)).
  Until that job lands, the maintainer eyeballs perf on the hot
  paths during review.
- Internal refactors (private modules, internal classes) carry no
  perf SLA.

If a perf regression is unavoidable, the CHANGELOG entry says so
under "Changed".

## Policies referenced from this guide

These four documents pin the project's contributor-facing policies.
They are short, opinionated, and review feedback will reference
them directly:

- [Error-handling style](docs/development/error_handling.rst)
  ([ENG-11](https://github.com/kgdunn/process-improve/issues/293)) -- when to
  raise, when to assert, when to warn, when to use a dedicated
  exception class.
- [Reproducibility contract](docs/development/reproducibility.rst)
  ([ENG-08](https://github.com/kgdunn/process-improve/issues/290)) --
  ``random_state`` handling for every public function that
  touches an RNG.
- [Deprecation policy](docs/development/deprecation_policy.rst)
  ([ENG-22](https://github.com/kgdunn/process-improve/issues/304)) --
  the schedule for retiring public API, including the
  ``DeprecationWarning`` message format.
- This guide, the "Versioning policy" and "Performance-regression
  policy" sections above
  ([ENG-28](https://github.com/kgdunn/process-improve/issues/310)).
