- **Cross-validation folds: a NumPy integer, PLS-DA's permutation test, and a splitter as PLS-DA's `inner_cv`.**
  - A `cv` given as a NumPy integer, such as `np.int64(5)`, is a number of shuffled folds in `PLS`, `MBPLS`, `PCA`
    and `PLSDA`, as the same Python integer is. scikit-learn read it as unshuffled folds in the row order,
    `MBPLS.select_n_components` and `nested_cv`'s `outer_cv` refused it with an `AttributeError`, and
    `PCA.select_n_components` used 5 folds whatever the number.
  - `PCA.select_n_components` refuses a `cv` below 2 for `cv_scheme` `"ekf"`, `"ckf"` and `"ek"`, as `PLS` does. One
    fold held out every element, and `"ekf"` then gave a Q2 of 0 for every count and chose one component.
  - `PLSDA.permutation_test` with an integer `cv` takes each class's rows into the folds in a shuffled order, seeded
    by `random_state`, as PLS-DA's other cross-validation shuffles them. The folds followed the rows' order, so data
    sorted by time or batch was scored on folds unlike their training rows. Its p-values for a given `random_state`
    change.
  - `PLSDA.permutation_test` reads splits given as a generator once. The observed accuracy used them up, so every
    null draw scored 0 and the p-value was the smallest possible. Its accuracies are over the rows the splitter
    tests: a splitter that tests a row twice, or not at all, gave an accuracy over 1 or under the true one.
  - `PLSDA.nested_cv` takes a splitter as `inner_cv`, and gives it each row's class. A stratified splitter refused
    the class-indicator matrix as a multilabel target.
