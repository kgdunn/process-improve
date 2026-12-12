- **Cross-validation folds: a NumPy integer, PLS-DA's permutation test, and a splitter as PLS-DA's `inner_cv`.**
  - A `cv` given as a NumPy integer, such as `np.int64(5)`, is a number of shuffled folds in `PLS`, `MBPLS`, `PCA`
    and `PLSDA`, as the same Python integer is. scikit-learn read it as unshuffled folds in the row order, and
    `PCA.select_n_components` used 5 folds whatever the number.
  - `PLSDA.permutation_test` with an integer `cv` takes each class's rows into the folds in a shuffled order, seeded
    by `random_state`, as PLS-DA's other cross-validation does. The folds followed the rows' order, so data sorted by
    time or batch was scored on folds unlike their training rows. Its p-values for a given `random_state` change.
  - `PLSDA.nested_cv` takes a splitter as `inner_cv`, and gives it each row's class. A stratified splitter refused
    the class-indicator matrix as a multilabel target.
