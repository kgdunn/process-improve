# Multivariate browser app: building blocks

The building blocks of a multivariate analysis app (PCA, PLS) that runs in the browser
on Pyodide, next to the designed-experiments app in `web/`. It replaces the server
version of ScorePilot: the same ideas, no server, the data never leaves the machine.
Plain JavaScript modules, Plotly for the charts, and the computation in
`process_improve` itself.

`scripts/build_web_app.py` publishes it at `mva/` inside the app, beside the
designed-experiments page: the two share the app's wheel, `wheels/manifest.json` and
`runtime.json`. Moving the other pieces both pages share (the worker's start-up, the
Plotly loader) into one place comes later.

## The layers

| Layer | Where | Runs in | Tested by |
|---|---|---|---|
| Dataset recipe, model variant, group explanation, project file | `src/process_improve/workbench/` | Python, natively or in Pyodide | `tests/workbench/` |
| Glue: JSON in, JSON out, one `api_*` function per action | `web/mva/bootstrap.py` | the Pyodide worker | `tests/web/mva/` |
| Selection store | `web/mva/selection.js` | the page | Node (`tests/web/mva/*.test.mjs`) |
| Linked Plotly views | `web/mva/views.js` (figures), `web/mva/link.js` (events) | the page | Node for the figures, Chromium for the events |
| Data table | `web/mva/table.js` | the page | Node for the layout, Chromium for the drawing |

The rule that keeps this testable: everything that decides *what* to draw is a pure
function of plain data, and runs under Node. Only `link.js` and the drawing half of
`table.js` touch the document.

## Identity: rows and columns

Every observation has a `rowId` (its index label, as text) and every variable a
`colId` (its column name). Plots, the table and the Python glue speak only in these
ids, never in positions, so a row keeps its identity through a sort, a filter, a
dropped neighbor or a refit.

## 1. The dataset recipe (`process_improve.workbench.Recipe`)

The recipe is the source of truth. It is a list of typed steps over a source table:

| Step | What it does | Python it writes |
|---|---|---|
| `DropColumns` | removes columns | `df = df.drop(columns=[...])` |
| `KeepColumns` | keeps only these columns, in this order | `df = df[[...]]` |
| `RenameColumns` | renames | `df = df.rename(columns={...})` |
| `DropRows` | removes rows by id, with the reason | `df = df.drop(index=[...])  # reason` |
| `FilterRows` | keeps the rows where an expression is true | `df = df[(df["T"] > 200)]` |
| `AddColumn` | a new column from an expression | `df["dT"] = df["Tout"] - df["Tin"]` |
| `Transform` | log, log10, sqrt, logit, power, ... of a column, in place or as a new one | `df["x"] = np.log(df["x"])` |
| `SetIndex` | makes a column the row ids | `df = df.set_index("Batch")` |

- `recipe.apply(df)` runs the steps.
- `recipe.to_python()` writes a script that does the same with pandas and numpy only.
- `recipe.to_dict()` / `Recipe.from_dict()` round-trip through JSON. Undo and redo are
  a list operation.
- A test runs the generated script and checks that it rebuilds the same table **bit for
  bit**, for every step type and for random sequences of steps.

Expressions (`AddColumn`, `FilterRows`) are a small, safe language: numbers, column
names, `+ - * / **`, comparisons, `and`, `or`, `not` (also `&`, `|`, `~`) between conditions, and `log`, `log10`, `exp`, `sqrt`,
`abs`. A name with spaces is written in back-ticks, as pandas does: `` `Real coffee` * 2 ``.
An expression is parsed, never evaluated as Python, so a recipe from a file is data.

**Drop is not exclude.** Dropping a row is a recipe step: the row is gone. Excluding a
row is a choice of the model variant (below): the row stays, the model is fitted
without it, and it is still projected and drawn.

## 2. The model variant (`process_improve.workbench.Variant`)

A variant is a model over a recipe's table: kind (PCA or PLS), number of components,
X and Y columns, scaling, and the excluded rows (ids). `variant.fit(table)` returns the
fitted model, plus every row's scores, Hotelling's T² and SPE, **the excluded rows
included**, projected through the model they were not used to fit, each flagged.
`variant.to_python()` writes the model code that follows the recipe's code.

## 3. How many components? (`Variant.cross_validate`)

On request only, since it fits the model many times over: the "Cross-validate" button scores
every number of components on values the model was not fitted to, with the library's own
selectors and their defaults. PCA holds out single cells (`PCA.select_n_components`,
element-wise k-fold); PLS holds out whole rows (`PLS.select_n_components`, shuffled k-fold
repeated ten times, the one-standard-error rule). Only the fitted rows take part.

- The chart puts R² (the fitted rows) beside Q² (held out) per number of components, Q² with
  one standard error, the recommendation marked and the count in use outlined. Clicking a bar
  uses that number.
- When no number of components has a Q² above 0, the page says that cross-validation supports
  no component, in place of a recommendation, and marks no bar as recommended.
- For PLS, Y goes in units of its standard deviation, so the prediction error pools the targets
  with the weights the model gives them. In their own units Mn and Mw, in the tens of
  thousands, would decide the count alone.
- The answer does not depend on the model's number of components, so it is computed once per
  model. Any other change (a row excluded, a recipe step, a different Y) marks it stale; it
  runs again only when asked.
- It writes its code after the model's: `cv = PCA.select_n_components(X.loc[included], random_state=0)`.

Measured under Pyodide on LDPE: 0.6 s for PCA on 14 columns, 6.6 s for PLS (14 X, 5 Y).

## 4. Why is this group different? (`Fit.explain_group`)

Lasso a group of points on a score plot. `explain_group(group, reference=None)` returns, for each
component asked for:

- the per-variable contributions to the difference between the group's average score
  and the rest's (`group_contributions` with `reference`), ranked by size;
- the raw data of the top variables, in run order, with the group marked, so each bar
  has its evidence beside it.

The page is about one component throughout: the one of the two on the score plot on which the group sits
furthest from the rest, which the sentence names. The variables are ranked by their contribution to that
component, so the longest bar, the variable said to contribute most, the table and the raw data agree.
A variable that does not change in the other rows (a valve that opened in the group only) has no
standard deviation there: the page says that the difference in standard deviations is not defined, and
why, and gives the difference in the variable's own units.

## 5. The project file (`.mvproj`, `save_project` / `load_project`)

One zip file:

| Member | Holds |
|---|---|
| `manifest.json` | format version, library version, the recipe, the variants, the saved selections |
| `source/<file name>` | the source file's own bytes, exactly as read; the recipe holds its SHA-256 |
| `recipe.py` | the recipe as a script: unzip, and it runs next to its source file |
| `fits/<k>/<array>.npy` | variant `k`'s fitted arrays: scores, loadings, T², SPE |

- Nothing executes on load: JSON checked field by field, and `numpy.load(allow_pickle=False)`.
  `recipe.py` is written for the reader and never read back.
- The data is the source file itself, so nothing is re-encoded and no dependency is
  added (Parquet would need pyarrow, a large download in the browser).
- The page shows the project's first variant, on the X and Y columns it stores, and lists them under
  "The model uses ... columns". A numeric column the variant does not name stays out of the model until
  the reader puts it back. A note names the variant that opened and the others, and says when the model on
  the page is no longer the one that opened: when its kind, its number of components, its columns or their
  values in the fitted rows differ (`fittedFrom`). It is written again at each fit. "Save project" writes the
  others again; one that the table can no longer be fitted to (its column was dropped) is left out, and the
  page says so. A plain file ends the project, even the project's own: the others are not written any more.
- A saved set can name rows that a recipe step has dropped. The page keeps them in the set, so undoing the
  step brings them back, and its button counts them. It keeps the excluded rows in the same way. The file
  holds the rows still in the table, since it names rows of its own table, and the page says how many each
  set, and each model of the project, was saved without. Exclusions dropped because the row ids changed are
  compared with those in the file, row by row (`sameRowsIn`), so a row the reader excluded again is not counted.
- Opening a project refits each variant from the source and the recipe, and compares
  the result with the stored arrays. A difference is reported, with what changed (the
  library version or the data), instead of silently trusted.

## 6. The selection store (`web/mva/selection.js`)

One store per page. It holds the selected rows and columns, the hovered row and column,
the excluded rows, and **named sets** (a saved lasso) with set algebra: union,
intersection, difference. Every view subscribes. Changes are batched, so a lasso of
5,000 points causes one redraw. The store saves to and loads from the project file.

**What belongs to a table goes with it.** Row ids are often 0, 1, 2, ..., so another table's rows can
carry the same ids. `showTable` in `app.js` is the one way a table reaches the page. The exclusions and
the saved sets stay only while the ids name the same rows, which `idsComeFrom` in `selection.js` decides:
the same file (its SHA-256), of the same format, read with the same options, with the same steps up to
the last one that makes a column the row ids. Dropping or filtering rows changes no id: an excluded row
that a step drops is out of the model with the rest, and undoing the step brings it back, still excluded,
as it brings back the rows of a set. The same bytes
read with the first column as ids and without it are two tables here. When the ids come from elsewhere,
the exclusions, the sets and the charts go.

A sentence above the table counts what was on the page before and is not there after, whatever brought the
table (`goneFrom`). Where the ids come from the same place, rows are compared by their ids, and nothing
gone is nothing said. Where they do not, the page cannot tell whether two ids name one row, so it counts
all that was held: a table without exclusions or sets of its own has lost them, and a project with its own
is said to have replaced them, which is true even when they name the same rows.

When the file is another one, or read in another way, or a project is opened, the model's settings, the
explanation and the cross-validation go too, and the page starts again. The text typed into the recipe's
boxes stays, since the reader has not used it yet.

`refit` is the one way a model reaches the page: a change of model removes "Why these rows are
different", which was computed from the model before, and marks the cross-validation as old. When the new
model cannot be fitted, the summary says that the charts still show the one before.

## 7. Linked views (`web/mva/views.js`, `web/mva/link.js`)

`views.js` builds Plotly figures from points and the store's state, and never touches
the document:

- **Encodings:** color by a number (a color scale) or a category (a color-blind
  safe palette), marker size by a number (area-proportional), symbol by a category.
- **State:** selected points full strength with an outline; the rest faded while a
  selection exists; **excluded points hollow**, still projected and drawn; the hovered
  point enlarged in every view.
- **Labels** on the selection and the extremes only, each placed on the side away from
  its neighbors, so a label never sits on another point.
- **Limits follow the kind of row** (URS STA-4). With rows excluded, the T² chart draws the limits of the
  fitted rows (dashed) and those of the excluded rows (dotted, the higher ones), and the score plot an
  ellipse for each. A sentence under each chart says which points go with which line, and describes the
  chart to a screen reader. SPE has one pair of limits, computed from the fitted rows, and its sentence
  says so.
- **Annotations:** the T² ellipses, origin lines, control limits, and arrows the text
  can point at.
- Score plots carry the percent of variance per component on their axes.
- A model of one component has no second score: its t1 is drawn against the order of the rows, its loadings as
  bars, and a sentence under the plot says so.
- A model has no more components than X has columns. Asked for more, the page fits what there is, and a sentence
  beside the box says how many the model has.

`link.js` binds a figure to a `<div>`: Plotly's lasso, box, click, double-click and
hover events write to the store, and a store change redraws with `Plotly.react` on the
next animation frame.

## 8. The data table (`web/mva/table.js`)

A canvas-drawn grid that renders only the visible cells, so 100,000 rows or 1,000
columns scroll smoothly. Each column header carries a histogram, a run-order sparkline,
a strip of its missing values and its quality flags. Clicking or dragging over rows
selects them in every plot; clicking a header selects the variable, which the loading
plot shows. Excluded rows show struck through, dropped ones do not show.

## Where it stands

| Building block | Status |
|---|---|
| Recipe engine, code generation, bit-for-bit test | done: `process_improve.workbench.Recipe` |
| Variant fit with projected excluded rows; group explanation | done: `Variant`, `Fit.explain_group` |
| Cross-validation on request, R² beside Q² | done: `Variant.cross_validate`, `CrossValidation` |
| Project file with refit-and-verify | done: `Project` |
| Selection store, figure builders, event binder | done: `selection.js`, `views.js`, `link.js` |
| Canvas table with header sparklines and an ARIA grid | done: `table.js` |
| Glue and a demo page wiring both leaps | done: `bootstrap.py`, `worker.js`, `index.html`, `app.js` |

Measured under Pyodide on the LDPE data: open 36 ms, fit 40 ms, explain a group 19 ms,
save 30 ms, open a project (refit and verify) 27 ms.

Later: the latent-space what-if with `PLS.invert`, a refit that animates from the old
model to the new, table cells colored by their SPE contribution, branching variants
and their comparison, a Python console on the same session.

## Running the demo page

Build the app, which builds the wheel of this checkout with it, and serve it:

```bash
uv run python scripts/build_web_app.py --serve   # then open http://localhost:8000/mva/
```

Every pull request's build is kept for a week as the artifact `web-app-pr-<number>` of its
Docs run: download it, unzip it, `python -m http.server -d <the folder>`, and open `/mva/`.

The tests:

```bash
uv run pytest tests/workbench tests/web/mva tests/web/js --no-cov
uv run --with playwright==1.64.1 pytest tests/web/e2e/test_mva_page.py --e2e --no-cov
uv run --with playwright==1.64.1 pytest tests/web/live/test_mva_live.py --live --no-cov  # Pyodide
```
