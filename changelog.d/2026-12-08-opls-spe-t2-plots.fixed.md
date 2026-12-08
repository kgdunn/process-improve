- **`OPLS.spe_plot` and `OPLS.t2_plot` draw (#1149).** Both raised `TypeError` on any arguments:
  they read the label of a column of `spe_` or `hotellings_t2_` as the component count, and OPLS
  names its columns `t_predictive`, `t_orthogonal_1`, and so on. The count now picks the column that
  carries it, or, where the model names its columns, the one in its place. A count an adaptive model
  does not keep, and a negative count past the first component, are refused with a `ValueError` that
  names the counts, not a `KeyError` or an `IndexError`.
  Every column of OPLS's `spe_` holds the full model's SPE, so its `spe_plot` takes the full count only
  and refuses a smaller one by name. A count that is not an integer (`True`, `1.0`) raises a `TypeError`
  in both plots.
