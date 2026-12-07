- **`analyze_omars` analyses a design that leaves no degrees of freedom for error.** A definitive
  screening design with no fake factor and one center run (the default for an even number of
  factors: 13 runs for six) used to return `success=False`. Its main effects are now judged by their
  size, as Jones and Nachtsheim (2017, Section 3.2) do, and against the second-order space; the main
  effects found inactive are the error estimate for the second-order terms. `initial_error_df` is 0
  and `details` holds each test. Three things differ from the paper, each with its numbers in the
  module's documentation:
  - A test that no main effect is active comes first. The paper's rule finds about half of the main
    effects in pure noise; pure noise now gives a main effect in 5% of analyses at `alpha_main=0.05`.
  - The test that every main effect is active is referred to analyses of pure noise on the design.
    The paper's F distribution rejects in 34% to 77% of the analyses where one main effect is not
    active, at a level of 5%.
  - Each main effect is also tested against the second-order space, with Holm's correction. The
    paper's rule cannot tell main effects of one size from noise.

  A design with error degrees of freedom still gives each main effect a t-test that second-order
  effects do not weaken, so `generate_design` keeps its warning, with new wording.
  `second_order_p_values="simulated"` is not available for a design without them.
