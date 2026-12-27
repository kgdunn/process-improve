- **`mixed_assessor_model_reml` says what the p-values of its random terms are.** They are those of the software it
  reproduces: the likelihood ratio referred to a chi-square on 1 degree of freedom, which is about twice too large
  for a variance tested at zero. On 2,000 simulated panels in which the panelists agree, the product-by-panelist
  term had p <= 0.10 in 4.9%; half the p-value did in 9.1%. The default `alpha_random` of 0.1 is therefore a test at
  about 0.05. No number changes (#1983).
