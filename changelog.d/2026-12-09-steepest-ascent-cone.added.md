- `steepest_ascent_cone(model, factors=None, goal="maximize", significance_level=0.05, directions=None)`: the
  confidence cone for the direction of steepest ascent (or descent) of a first-order fit (Box and Draper 2007,
  Section 6.4). It gives the cone's half-angle, the fraction of all directions it holds, and, for directions you
  give, whether each is in the cone with its F test. Slopes that are correlated, from a design that is not
  orthogonal, are tested by their covariance. The reference catalogue now recomputes Box and Draper's cone and
  NIST's (5.5.3.1.1) instead of listing them as numbers the library cannot compute.
  ([#789](https://github.com/kgdunn/process-improve/issues/789))
