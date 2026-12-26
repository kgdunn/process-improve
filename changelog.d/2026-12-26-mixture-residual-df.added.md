- **A mixture design says what its runs leave to test the model with.** The metadata of `generate_design` for a design
  of mixture components alone has `pi_n_terms`, the terms of its Scheffé model that the region can estimate, and
  `pi_df_residual`, the runs less those terms. The default designs of the simplex leave 1, or 0 for the special and
  the full cubic models of three components; the docstring says how to add check blends.
