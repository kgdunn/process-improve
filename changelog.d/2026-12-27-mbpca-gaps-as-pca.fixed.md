- **`MBPCA` with missing cells is the PCA of the weighted blocks side by side, as it is on complete data.** Each block
  was scored alone, so a row seen in one column of a block counted there as much as a full row, and the fit could
  settle far away, or not at all: with a quarter of the cells of an 80-row, three-block example missing, the first
  component had not converged after 500 passes; it now takes 25. The super score is one regression over all the cells a
  row has, in `fit`, `transform`, `diagnose` and `score_contributions`. **The numbers of a model with missing cells
  change**, and so do the scores of a new row with missing cells: on the LDPE data with 10% of the cells removed, by up
  to 0.54 standard deviations of a super score. Complete data give the numbers they gave.
