- **A factor that decides a pass or fail outcome is no longer reported at p = 0.999.** When every unit passes at one
  setting and fails at the other, or one label of a factor has only failures, or counts of 0, the coefficient has no
  finite estimate, and `analyze_experiment(analysis_type="glm")` gave a Wald test of the value at which its search
  stopped. In 12 runs that factor A decides, A had a coefficient of 22.6, a standard error of 22,939 and a p-value of
  0.9992. The call now warns, `separation` names the terms and the coefficients concerned, and their `std_error`,
  `z_value`, `p_value` and intervals are `None`.
