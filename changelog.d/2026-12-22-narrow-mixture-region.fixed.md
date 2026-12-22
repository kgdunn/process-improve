- **A narrow mixture region gets its design, and the best one.** A component that moves over 1% of the blend or
  less (a trace additive), bounds that leave the blend a few thousandths of room, or two constraints a sliver
  apart make the columns of a Scheffé model nearly dependent, and the exchange behind the optimal designs took
  the small eigenvalues of `X'X` for none. Two things went wrong:
  - `generate_design(..., design_type="mixture")` refused a quadratic model in such a region ("too few distinct
    blends"): four components, one of them between 0 and 0.01, got no design.
  - A mixture-process design returned a design far from the best, with a `log_det_information` that was not its
    own. Three components, one of them between 0 and 0.01, a process factor and 16 runs for the `interactions`
    model: -62.6 was reported for a design whose value is -94.8, and the best design's is -40.2.

  The exchange now searches such candidates in a basis of its own, in which the model's rows are orthogonal.
  The model spans the same space in either basis, so the best design and its criterion value are the same, for
  D-, A-, I- and G-optimality; a design in a region that is not narrow is the one it was before. E- and
  K-optimal designs and designs in blocks keep the model's own basis, as before.
- **A region narrower still loses the columns it cannot estimate, and is not refused.** Bounds that leave the
  blend a few parts in 100,000 of room give a design for the terms the region can estimate, with the warning
  and the `metadata["inestimable_columns"]` that a flat region gets.
- **`recommend_strategy`: a plan for a narrow or a flat mixture region (#1945).** Every stage of the plan for a
  narrow region builds; before, `generate_design` refused its optimization stage. In a region that constraints
  make flat (`A + B <= 0.5` with `A + B >= 0.5`) the screening stage no longer promises each component's effect
  with a standard error, which such a region cannot give: it names the column the model loses, says to leave out
  a component that is held fixed, and points to a mixture-of-mixtures design for components whose total is
  fixed.
