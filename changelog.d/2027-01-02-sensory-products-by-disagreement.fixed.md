- **Products are tested against how much the panelists disagree on them.** With repeated scores, `factorial_anova`,
  `tukey_hsd` and `compare_products` took each repeat for one more panelist, and called identical products different far
  more often than they state: 46% of the time at 5%, for 10 panelists who disagree and score 5 products 3 times. Each
  effect is now tested against its own interaction with the panelists, as `mixed_assessor_model` does and as a
  repeated-measures analysis of variance does, and holds its level. Most p-values of a panel with repeats, or with two
  factors, are higher than before; with one factor and one score for each panelist and product they are the same. The
  table has a new column, `error`, which names the row that each test is made against, and a row for each of those
  interactions. `Residual` is then the repeats alone. Where the scores leave an effect no such interaction of its own,
  as in a Latin square, all the disagreements are pooled for it (#1983).
- **A missing score no longer lets one disagreement pass for a difference.** With two factors, each row and each mean is
  adjusted for the panelists' disagreement on the other factor, and so Type III sums of squares of a panel with missing
  scores differ from before (#1983).
- **`dunnett_vs_control` removes the differences between the panelists.** It compared plain means on an error that held
  them, so it could miss a difference that `tukey_hsd` finds, and disagree with it in sign. Both now compare the same
  means on the same error. It has the arguments of `tukey_hsd`, `block` (`"panelist_id"` by default; `None` gives the
  former test) and `averaged_over` (#1983).
- **The comparisons of one factor no longer hold the effect of another.** In `compare_products` without `within`, the
  effect of the other factors stayed in the error of Tukey's test, and a panelist who missed one condition moved a
  product. The new argument `averaged_over` names those factors, and each of their levels counts once (#1983).
- **The confidence intervals of `compare_products` and `product_means` are over the panelists.** Each score counted as
  one observation, so the intervals of a panel with repeats were too narrow. In `compare_products` the `mean` counts each
  panelist once too, and is the center of its interval (#1983).
- **A product is not marked down because a high scorer missed it.** `aggregate_to_product` and `product_means`, and with
  them the product map and the relations to the descriptors, took plain means. Each panelist now counts once in every
  mean. Nothing changes for a complete panel (#1983).
- **One word among the scores no longer stops `compare_products`.** The attribute is left out with a warning that names
  it, and the others keep their tables. When no attribute can be compared, the tables are empty. `tukey_hsd` and `dunnett_vs_control` also say why they leave out an
  attribute with too few scores (#1983).
- **An interaction with an empty combination is tested on the degrees of freedom that are left.** `factorial_anova` gave
  no test, and its `note` now says how many are left (#1983).
