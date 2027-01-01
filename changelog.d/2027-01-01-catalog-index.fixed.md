- **`search_design_catalog` answers through the subprocess wrapper.** The first search of a process built the whole
  design catalog, 10 to 90 seconds, and behind a server every call is a first one, so the tool passed the limit of 10
  seconds on every call. The index that a search reads is now a file of the package (1.5 MB, 170 KB in the wheel),
  and a first search takes about half a second, in a notebook too. The results are the same. A test holds the
  index to the catalog, and `scripts/catalog_index.py` writes it again after a change to a design. The copy of the
  package in the browser app leaves the file out, as it does the catalog's sources (#1681).
- **`run_loss` gives a `worst_d_ratio` of 0 where the loss of one run leaves the model with no estimate.** It was the
  root of a rounding error, and so up to 0.28 for a model of many terms, and another number with another release of
  numpy. In the design catalog, 11 designs had such a number (#1681).
