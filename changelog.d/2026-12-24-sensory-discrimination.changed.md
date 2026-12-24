- **A panelist's `discrimination` averages 0 without product information, in every layout.** `panel_scorecard` gave
  eta-squared, which is exactly 1.0 for everybody on a panel without replicates, and averages 0.45 for pure noise on
  6 products with 2 replicates. The column now holds the adjusted figure: the same fraction, of the variance between
  products, corrected for the degrees of freedom, so every value is lower and noise averages 0. Without replicates it is
  NaN, with the reason in `notes`. The level below which a low outlier is flagged goes from 0.5 to 0.25 to suit it.
