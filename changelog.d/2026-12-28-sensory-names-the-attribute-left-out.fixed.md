- **`tukey_hsd` and `dunnett_vs_control` name an attribute they leave out.** An attribute whose fit failed, such as
  one with a word among its scores, was missing from the table without a word. A `UserWarning` now gives its name
  and the error; `compare_products` gives the same warning. The rows of the other attributes do not change (#1977).
