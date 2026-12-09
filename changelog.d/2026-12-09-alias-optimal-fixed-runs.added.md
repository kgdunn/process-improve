- `generate_design(..., design_type="alias_optimal", fixed_runs=...)` keeps runs already made, as the design's first
  rows, and chooses the others to alias the left-out terms least. The D-efficiency floor is a fraction of the D-optimal
  design that holds the same fixed runs. Before, `fixed_runs` was refused for this design type.
