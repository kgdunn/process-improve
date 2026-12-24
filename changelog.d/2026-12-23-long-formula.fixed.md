- **A formula that is too long or too deep to read is refused with the reason, in every tool.** Python's parser and
  patsy's evaluator recurse, so `A**A**...` or a sum of some 500 terms written out raised a `MemoryError` or a
  `RecursionError` from `analyze_experiment`, `variance_components`, `multistratum_anova` and others. There are now two
  refusals:
  - The text is past a limit: `settings.max_formula_terms`, 199 parentheses open at once, or 1,000 levels (one for each
    term of a sum or operator in a row). The message gives the number and the limit, the same wherever it is called.
  - The call is too deep: a sum of n terms needs about `2 n + 40` frames of Python's recursion limit, and the message
    gives the frames used, needed and free. A sum of 99 terms, the most the default setting allows, is read from a
    caller 700 frames deep. A text that needs more frames than the whole limit is told that no call is shallow enough.

  Where `max_formula_terms` is raised, write every pair of 40 factors as `(x1 + ... + x40)**2`, which fits; its 820
  terms written out need more stack than Python gives.
