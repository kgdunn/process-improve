- **A recipe step that gives no number for some rows says so, in the workbench and in `mva_fit`.** A `log10` of a column
  with 12 negative values in 20 left 12 missing cells, which the model then estimated, without a word. `Recipe.apply`
  now warns with the step, the column and the rows, and the report of `mva_fit` counts them under `values_lost`.
- **Infinity and a division by zero in a recipe step are errors that name the step.** `1 / 0` came out of `mva_fit` as
  an unhandled `ZeroDivisionError`, and a division by a column that holds a 0 as scikit-learn's "Input X contains
  infinity". Both are now `{"error": ...}` with the step, and for a column its name and the number of rows.
  `mva_predict` does the same for new rows.
