- A design whose mixture components are grouped into major components (a crossed mixture-of-mixtures
  model) now takes `fixed_runs` and `candidates`, as other mixture designs do: the blends already
  made are kept and counted in the budget, and the other runs are chosen from the candidates that
  meet the constraints ([#1564](https://github.com/kgdunn/process-improve/issues/1564)). Without a
  budget, a mixture design beside runs already made now leaves room for the coefficients those runs
  do not estimate, instead of refusing a default budget at or below their number.
