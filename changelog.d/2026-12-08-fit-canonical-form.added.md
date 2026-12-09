- `fit_canonical_form` fits the canonical form of a ridge to the runs directly by least squares, as Box and Draper
  (2007, Sections 11.3 and 11.4) do: one or more curved axes, a stationary or a rising ridge, and a `Block` column
  as a fixed effect. It returns y_S, the curvatures, each axis's direction and centre, the slope of a rising ridge,
  and the approximate analysis of variance of Tables 11.3 and 11.6, with the remainder of the second-order fit
  tested against its residual (#971 K4).
