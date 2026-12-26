- **`maxdiff_analysis` says when its pooled scores rank the items as the average respondent does.** The docstring
  promised that the order of the items is kept when respondents differ in taste. It is kept only when they differ
  about equally on every item: an item that some love and others reject is flattened more, and can rank below an
  item with a lower average score. The docstring says so, and names the counts per respondent that show such an
  item. No score changes (#1991).
