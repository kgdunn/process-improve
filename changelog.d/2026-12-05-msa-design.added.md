- **`msa_design`: lay out a gauge repeatability and reproducibility study, and see its precision before
  running it.** Parts are measured by operators (or instruments, or days), crossed, or nested for a
  destructive test (`{"operator": 3, "part(operator)": 5}`), each `n_replicates` times; the runs come in
  rounds, each operator measuring their parts in a fresh random order (AIAG), or fully randomized. The
  result gives each variance component's degrees of freedom and whether it is the parts', reproducibility
  or repeatability. With planning values of the components, it also gives the 5%, 50% and 95% points of
  each estimate and of %GRR over 20,000 simulated studies, and how often an estimate is zero: ten parts
  and three operators measuring twice, at a true %GRR of 25.6%, give estimates from 17% to 42%. The
  studies draw each mean square as a scaled chi-squared, which is exact for a balanced random model
  ([#1556](https://github.com/kgdunn/process-improve/issues/1556)).
