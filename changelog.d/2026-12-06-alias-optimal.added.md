- **Alias-optimal designs.** `generate_design(..., design_type="alias_optimal", alias_terms=...,
  min_d_efficiency=0.9)` gives the design whose left-out terms bias the model's estimates least,
  among the designs that keep at least that fraction of the D-optimal design's efficiency (Jones and
  Nachtsheim, 2011). It minimizes `tr(A'A)` for the alias matrix `A`. For six factors in twelve runs
  with a main-effects model, no interaction then biases a main effect, at 91.8% of the efficiency of
  the D-optimal (Plackett-Burman) design, where each interaction biases four main effects by a
  third of its size. `metadata["alias_sum_of_squares"]` and
  `metadata["d_efficiency_relative_to_d_optimal"]` record the result, and `candidates`,
  `constraints` and categorical factors are honored. Not yet with blocks, `fixed_runs`,
  `hard_to_change` or mixture components (#1560).
