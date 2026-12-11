- `optimize_responses(method="ridge_analysis", restrictions=[...])` traces the ridge under linear equality
  restrictions on the settings, such as a mixture's `"x1 + x2 + x3 + x4 == 0.9"` or a component held at
  `"x3 == 0.08"` (Box and Draper 2007, Chapter 19). The ridge runs about the focus, moved onto the
  restrictions with a warning when it is off them, in the directions that keep them; it reproduces Box and
  Draper's Tables 19.2 and 19.4. A Scheffé mixture model now takes `ridge_analysis` when the restrictions
  hold the components' total. The result adds `basis`, the directions the ridge moves in.
- `restriction_basis(rows)` returns that orthonormal basis: for the mixture restriction alone, the
  normalized orthogonal polynomials of Box and Draper's Appendix 19A.
