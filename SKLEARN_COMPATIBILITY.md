# scikit-learn compatibility

This document tracks the state of `process_improve`'s interop with
scikit-learn as of v2.9.0. It is a living document: refresh the audit
numbers and re-read the "What doesn't work yet" section before each
release that touches the multivariate package.

## TL;DR

- **Cross-validation:** complete. Repeated K-fold, 1-SE rule, in-fold
  scaling, ekf for PCA, randomization test, stability selection, nested
  CV. Closed in PRs #376 → #390 across issues #377, #378, #379, #380,
  #381, #382, #383.
- **Pipeline / `cross_val_score` / `GridSearchCV` / `clone`:** the
  blocking PLS contract issue is fixed (PR #390): `PLS.predict(X)` returns
  the predicted Y as a `pd.DataFrame`, satisfying `RegressorMixin`; the
  rich diagnostic view moved to `PLS.diagnose(X)`. `MCUVScaler.fit` now
  accepts the `y` kwarg that Pipeline threads through, and `PLS.fit`
  accepts a 1-D Y.
- **Everything else:** see the `check_estimator` baseline below. The three
  estimators pass 69% to 96% of the checks scikit-learn runs on them.

## What works today

### Cross-validation

| Capability | Estimator | Reference |
|---|---|---|
| Repeated K-fold + 1-SE rule + in-fold scaling | `PLS.select_n_components` | #376 |
| Element-wise k-fold (ekf) CV (Bro 2008) | `PCA.select_n_components` | #384 closes #377 |
| ekf + repeated K-fold + in-fold scaling | `PCA.select_n_components` | #385 closes #382 |
| Minka MLE + Horn parallel analysis + consensus mode | `PCA.minka_mle`, `PCA.parallel_analysis`, `return_consensus=True` | #386 closes #378 |
| Van der Voet randomization test | `PLS.select_n_components(selection_rule="randomization")` | #387 closes #379 |
| Stability-selection signal across CV repeats | `PLS.select_n_components` `selection_distribution` / `selection_is_stable` | #388 closes #380 |
| Nested CV for honest RMSEP | `PLS.nested_cv` | #389 closes #381 |

### sklearn Pipeline composition

The following compositions are verified by tests in
`tests/test_multivariate.py` (search for `test_pipeline_*`) and `tests/test_sklearn_compat.py`:

| Pattern | Status | Reference |
|---|---|---|
| `Pipeline([MCUVScaler(), PCA(n_components=k)]).fit_transform(X)` | ✅ | #390 |
| `Pipeline([MCUVScaler(), PLS(n_components=k)]).fit(X, y).predict(X)` | ✅ | #390 |
| `cross_val_score(pipe, X, y, cv=RepeatedKFold(...))` | ✅ | #390 |
| `GridSearchCV(pipe, {"pls__n_components": [...]}).fit(X, y)` | ✅ | #390 |
| `clone(pipe).fit(X, y)` | ✅ | #390 |
| `make_column_transformer((MCUVScaler(), numeric), (OneHotEncoder(sparse_output=False), categorical))` | ✅ | #399, example below |
| `TransformedTargetRegressor(regressor=pipe, transformer=MCUVScaler())` | ✅ | #397 |
| `HalvingGridSearchCV(pipe, ...)`, `HalvingRandomSearchCV(pipe, ...)` | ✅ | #398 |

#### Mixing scaled numeric and one-hot columns

`MCUVScaler` composes with `ColumnTransformer`, so only the columns that need centering and
scaling get it while categorical columns are encoded alongside. `tests/test_readme.py` runs
this example and checks its output:

```python
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from process_improve.multivariate import PLS, MCUVScaler

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(30, 3)), columns=["temp", "pressure", "flow"])
X["batch_type"] = rng.choice(["A", "B", "C"], size=30)
y = 2 * X["temp"] - X["flow"] + rng.normal(scale=0.1, size=30)

ct = make_column_transformer(
    (MCUVScaler(), ["temp", "pressure", "flow"]),
    (OneHotEncoder(sparse_output=False), ["batch_type"]),
).set_output(transform="pandas")
pipe = Pipeline([("ct", ct), ("pls", PLS(n_components=3))]).fit(X, y)
print(list(pipe.named_steps["pls"].x_loadings_.index))  # ['mcuvscaler__temp', 'mcuvscaler__pressure', 'mcuvscaler__flow', 'onehotencoder__batch_type_A', 'onehotencoder__batch_type_B', 'onehotencoder__batch_type_C']
```

Two arguments there are doing real work:

- **`OneHotEncoder(sparse_output=False)`.** The encoder's default output is a sparse matrix.
  NIPALS centers and scales every column, which destroys sparsity, so `PLS` and `PCA` reject
  sparse input rather than silently densifying it, and pandas output cannot hold a sparse
  block either: scikit-learn raises `ValueError` when `set_output(transform="pandas")` meets a
  sparse encoder.
- **`set_output(transform="pandas")`.** Without it the transformer hands over a bare ndarray,
  so a loading can only be labeled `0`, `1`, `2`; with it, `get_feature_names_out` reaches
  `x_loadings_.index` and a loading reads as "the one-hot column for `batch_type == B`". The
  numbers are identical either way.

### API conventions

- `MCUVScaler.fit(X, y=None)` and `.transform(X, y=None)` accept and
  ignore `y` — needed for Pipeline.
- `PLS.fit(X, Y)` accepts 1-D `Y` (the shape sklearn pipelines pass for
  single-target regression); promoted to `(N, 1)` internally.
- `PLS.predict(X)` returns a `pd.DataFrame` (sklearn-compatible).
- `PLS.diagnose(X)` returns the rich `Bunch(scores, cumulative_hotellings_t2, spe,
  y_hat)` that `predict()` used to return before 1.35.0.
- `PLS.fit`, `PLS.score` and `PLS.cross_validate` accept `sample_weight`;
  `PLS.select_n_components` and `PLS.nested_cv` do not.
- `MBPLS.predict(X)` returns a `pd.DataFrame`. `PCA`, `MBPCA` and `TPLS` have
  no `predict`; `diagnose(X)` returns their `Bunch`.
- `MCUVScaler`, `PCA`, `PLS`, `MBPLS` and `MBPCA` set `feature_names_in_`; `TPLS` does not.

## What doesn't work yet

### `check_estimator` baseline (v2.9.0)

Run `python tools/check_estimator_audit.py` to refresh (the log output is
not committed; `*.log` is gitignored). As of v2.9.0, with scikit-learn 1.10.0:

| Estimator | Passing | Total | Pass % | What fails or is skipped |
|---|---|---|---|---|
| `MCUVScaler` | 44 | 46 | 96% | `transform` returns a DataFrame; array API input (skipped) |
| `PCA(n_components=2)` | 40 | 46 | 87% | `transform` returns a DataFrame (2 checks); `n_iter_`; `transform` changes `__dict__`; the message for empty data; array API input (skipped) |
| `PLS(n_components=2)` | 45 | 65 | 69% | the argument is `Y`, not `y`; `transform` and `predict` return a DataFrame; `n_iter_`; `score()` validation; sample weights that are all zero or not an array; the messages for empty data and for no `y`; `check_regressors_train`; a check on `__init__`; array API input (skipped) |

`get_feature_names_out` itself doesn't close audit failures (it's purely
additive ecosystem support), but it unblocks
`pipe.set_output(transform="pandas")`, `pipe.get_feature_names_out()`,
SHAP / eli5 introspection, and similar tooling that keys off output
column names. The two transformer failures
(`check_transformer_data_not_an_array`,
`check_transformer_preserve_dtypes`) require `transform()` to return an
ndarray by default - that's a breaking change to the package's
DataFrame-everywhere idiom and is left for a future major-version
refactor; the scaffolding (`get_feature_names_out`) is in place so the
switch lands cleanly when chosen.

`TPLS` / `MBPLS` / `MBPCA` are not in this audit: they take
`dict[str, DataFrame]` for X, which is outside `check_estimator`'s
fixture scope.

### Outstanding unscoped finding

The audit script prints 27 of 35 for PLS, not the 45 of 65 above. Its callback reads the
first line of each failure's message, and `check_regressors_train` fails with an empty one:
the `<setup>` `IndexError: list index out of range` it reports ends the audit there.

## Refreshing the audit

```bash
python tools/check_estimator_audit.py | tee tools/check_estimator_audit_main.log
```

The output is grouped by reason so identical failures across multiple
checks are bucketed together. Compare against the previous log to see
which checks moved from FAIL to PASS. Keep the log local: `*.log` files
are gitignored and must not be committed.
