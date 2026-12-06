- **Mixture-of-mixtures designs.** A mixture component can name the major component it is part
  of, `Factor(name="butter", type="mixture", group="fat")`, for a formulation whose major
  components (a fat phase, a sugar phase) are blends themselves. With each group held to a fixed
  total by a constraint, `generate_design(..., model_type="scheffe_quadratic * scheffe_linear")`
  builds the design for the crossed model: one Scheffe model per group, and every term of one
  multiplied by every term of the others. The runs are chosen from every combination of the
  groups' candidate blends, D-optimal by default and by the criterion of any optimal
  `design_type`; with one run per term the design is the product of the groups' simplex lattices.
  `metadata["formula"]`, `metadata["component_groups"]` and `metadata["group_totals"]` describe
  it, `evaluate_design` uses the crossed model, and `analyze_experiment` takes the formula. A
  component's value stays its fraction of the whole formulation. The crossed model is refused
  when a group's total varies, where a Scheffe model in all the components fits; the reduced
  models for totals that vary are not built yet. The `generate_design` tool takes `group` on a
  factor (#1564).
