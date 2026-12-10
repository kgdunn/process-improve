- `optimize_responses(method="canonical_analysis", restrictions=[...])` reduces a fitted second-order
  surface to canonical form subject to linear equality restrictions on the settings, such as a mixture's
  `"x1 + x2 + x3 == 1"` (Box and Draper 2007, Chapter 20). The eigenvalues and eigenvectors are those of
  `T B T'`, in the directions `T` that keep the restrictions; `restricted_form` gives `T`, the
  restrictions' point nearest the design center and the response there, the slope along each row of `T`
  and the stationary point in `v = T x`. Each canonical axis gives its equation in the factors (for the
  mixture restriction its coefficients sum to zero) and where it meets each factor's zero, the edges of
  a mixture. A Scheffé mixture model takes `canonical_analysis` when the restrictions hold the
  components' total, and the stationary point is found on the restrictions; a mixture `region` still
  decides `inside_design_space`. Restrictions on a blend must hold a positive total, and a total of 1
  with a mixture region, for `ridge_analysis` too. It reproduces Box and Draper's Sections 20.5 and
  20.6, and the reference catalogue now checks the rows of `T` of Chapter 19 and Appendix 19A against
  `restriction_basis`. The `optimize_responses` tool takes `restrictions` too.
