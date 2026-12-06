- **Uniform points of a flat or thin region.** `DesignRegion.sample` was not uniform on a region that two
  limits make flat (`A + B >= 0.3` with `A + B <= 0.3`, an equality written as two limits), or thinner than
  about 1% of its length: the points stayed near the middle of the region. On four components with `A + B`
  held at 0.3 the mean of `A**2` was 0.024, where the uniform distribution has 0.030; on a box with
  `T + U` held at a value, coded `T` had a variance of 0.07 for 0.33. Every average over such a region was
  off with it: the average and largest prediction variance of `evaluate_design` and `compare_designs`, and
  the criteria of the optimal designs that average over the region. The points are now uniform, checked
  against closed forms for flat regions, slabs and wedges down to `1e-10` of the region. A region that is
  not thin gives the same points as before when they come by rejection, and points of another random
  stream, with the same distribution, when it needs the chains (#1661).
