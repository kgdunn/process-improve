- **A mixture component's effect along Piepel's direction.** `analyze_experiment(..., analysis_type="effects",
  effect_direction="piepel")` reads each component's effect on the line where the other components keep the
  proportions of what each holds above its lower bound: Cox's direction in the L-pseudocomponents (Piepel 1982).
  Under lower bounds that line covers the component's whole range, between the screening design's own blends,
  where Cox's line in the proportions leaves the region part of the way. The default stays `"cox"`, so no number
  changes; the two are the same with no lower bounds. The `analyze_experiment` tool takes `effect_direction` too
  (#1563).
