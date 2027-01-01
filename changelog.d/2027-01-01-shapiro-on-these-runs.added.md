- **`shapiro_wilk` in the residual diagnostics has `p_value_by_simulation`.** The published p-value of Shapiro and Wilk
  is for independent values, and the residuals of a small design are not: with the interactions of a 2^3 and three
  center runs it is below 0.05 in 8 of 10 responses of normal noise. The new one is the fraction of responses of normal
  noise, on the same runs and with the same model, whose statistic is as far from normal, and holds its level on
  every design. It is `None` where the statistic cannot vary. `p_value` is unchanged (#1974).
