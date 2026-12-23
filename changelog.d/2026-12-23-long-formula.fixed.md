- **A formula that is too long to read is refused, in every tool.** Python's parser and patsy's evaluator recurse, so
  `A**A**...` or a sum of some 500 terms written out raised a `MemoryError` or a `RecursionError` from
  `analyze_experiment`, `variance_components`, `multistratum_anova` and others. Each now gives an error with the
  length of the text. Models are not limited further: every two-factor interaction of 40 factors, written
  `(x1 + ... + x40)**2`, still fits where `settings.max_formula_terms` allows its 820 terms.
