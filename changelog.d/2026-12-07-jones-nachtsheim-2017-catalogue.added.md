- **The reference catalog holds Jones and Nachtsheim (2017) and Errore, Jones, Li and Nachtsheim (2017).**
  The timing study of the 2017 paper (Table 2: six factors and two fake factors in 17 runs) is a case:
  `analyze_omars` finds the eight effects the paper finds active. Its supplementary material prints each
  stage of the analysis (Figure S3). Least squares on the printed runs, with each stage's model as the
  figure states it, gives every number of stage 1, stage 2 and the combined model. `analyze_omars` itself
  gives stage 1's error (RMSE 2.0208 on 4 degrees of freedom), but tests the four main effects on the 2
  degrees of freedom before pooling, so its p-values differ from the figure's: the four are recorded as a
  difference of method. It reports no stage-2 error to check. Three coefficients of the paper's prediction
  equation (B, E and AC) are misprints: Figure S3 prints them as the runs give them. Errore et al., a
  simulation study, adds the run sizes and the properties of definitive screening designs it states.
  The catalog now has 24 sources.
