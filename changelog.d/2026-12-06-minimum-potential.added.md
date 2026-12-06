- **Minimum potential designs.** `generate_design(..., design_type="minimum_potential")` is the
  space-filling design of least potential energy: the runs repel each other like charges, and the
  sum over the pairs of runs of `1 / distance^2` is made as small as it can be (Audze and Eglais,
  1977). Every pair counts, not only the closest one as in `"maximin"`. It works on the box, in a
  constrained region and for mixture blends; `metadata["potential_energy"]` reports the energy, and
  `potential_energy` in `process_improve.experiments.designs_space_filling` computes it for any
  design. The `generate_design` tool takes the new type (#1562).
