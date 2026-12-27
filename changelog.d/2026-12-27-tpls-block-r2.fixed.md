- **The R² that `TPLS` reports for a block is the fraction explained of the block's sum of squares.** It was the mean
  of the R² of a group's columns, and then the mean over the groups, so a group of 9 materials counted as much as one
  of 162. On the bundled example, `display_results()` printed 10.0% for the F block after three components, which
  explain 5.4% of it; with `skip_f_matrix_preprocessing=True` it printed 9.0%, where they explain 12.4%. The VIP of
  the D and F blocks (`vip()`, `feature_importance`) weights the components by this R², so it moves too: in the
  example by up to 18% for a material, and by less than 0.5% for a property. The scores, the predictions and the R² of
  each column in `r2_frac` do not change.
