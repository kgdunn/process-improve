- `optimal_measure` no longer drops a support point whose prediction variance rounds a hair below the
  Harman-Pronzato bound near the optimum. On some orderings of the candidates it returned too few support
  points, or raised `LinAlgError: Singular matrix`.
