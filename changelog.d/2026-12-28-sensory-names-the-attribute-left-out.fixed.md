- **`tukey_hsd` and `dunnett_vs_control` name an attribute they leave out.** An attribute whose fit failed, such as
  one with a word among its scores, was missing from the table without a word, or stopped `dunnett_vs_control` when
  the word was among the control's scores. A `UserWarning` now gives its name and the error. The rows of the other
  attributes do not change (#1977).
