- A formula with a power of numbers, such as `I(A + 9 ** 9 ** 9)`, was worked out in Python's unbounded
  integers and did not end; `analyze_experiment`, `evaluate_design` and `lm` now refuse a power whose base is
  not a column. A formula too long or too deeply nested for patsy's parser raised a `RecursionError` or an
  `AssertionError`; it is now refused with an `UnsafeFormulaError` that says so.
- `evaluate_design`: blocks in a model without an intercept, such as a Scheffe mixture model, take one column
  fewer than the blocks, as the components already sum to 1. Before, adding `Block` to a mixture model made it
  rank deficient, or, with a mixture region, left a component out. A transform not defined at a run
  (`I(A ** 0.5)` at A = -1) dropped the run without a word; it is now refused. A response named `Block` or
  `RunOrder` (`"Block ~ A + B"`) is no longer read as a term of the model, and the note of `defining_relation`
  names a label factor that is not at two levels, where it said "more than two levels" of a factor of one.
