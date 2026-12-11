- `analyze_omars` searches a model size exhaustively only while the subsets of it and of every smaller size number
  at most 200,000; before, each size was checked on its own. With 18 or more candidate terms the beam search can
  take over at a smaller size (after size 7 with 20 candidates, after size 4 with 31), and it no longer returns to
  an exhaustive search at a larger size. Such an analysis can choose other terms: an 8-factor definitive screening
  design analysed with `quadratic_heredity="strong"` has 31 candidates and searches size 5 by the beam. With 17
  candidates or fewer nothing changes. `details["subset_search"]` no longer says "exhaustive" for a search that
  used the beam at some sizes (#1819).
