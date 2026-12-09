- `fmax_cdf(c, k, df)` and `fmax_value(p, k, df)` in `process_improve.univariate` give the
  distribution function and the percentage points of Hartley's F_max, the largest of `k`
  independent variances on `df` degrees of freedom each over the smallest. For two variances
  they agree with the two-sided F test to 1e-12 for up to a million degrees of freedom; at one
  degree of freedom with Box and Draper's (2007) closed form for Table 6A.1 (85.91% at G = 3,
  where the table prints 85.7). `z_value_cdf(z)` is the standard normal distribution function,
  the inverse of `z_value`. (#789)
