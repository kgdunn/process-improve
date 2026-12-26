- **A mixture component held at one value is treated alike by the three mixture design types.** For the region
  `0.2 <= x1 <= 0.2`, `design_type="mixture"` built a design whose `inestimable_columns` named the last component,
  `x4`, which varies; it now names `x1` and its products, and the runs of the design are the same.
  `"extreme_vertices"` and `"mixture_screening"` refused the region with "use a smaller model", though there is
  none; they now build the design of the other components and report the same `inestimable_columns`. A total held
  at one value, such as `x1 + x2 = 0.5`, is built by all three too. `Factor(type="mixture", low=0.2, high=0.2)`
  says to remove the component and give the others as fractions of the 0.8 it leaves.
