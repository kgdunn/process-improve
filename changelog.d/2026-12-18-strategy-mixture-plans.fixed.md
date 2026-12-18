- **`recommend_strategy` no longer plans for mixture components that no design can be built for.** Component
  bounds that no blend meets (lower bounds that sum past 1, upper bounds that sum below 1) or that leave one
  blend only are refused with the reason, and so is a constraint that leaves no blend or that `generate_design`
  refuses for a mixture; before, the plan's first stage was one that `generate_design` refused. For mixture
  components the plan also changes in these ways (#1945):
  - Four or more components in a region that upper bounds or constraints cut are screened with
    `design_type="mixture_screening"`, where the plan gave 6 or `q + 1` blends for the linear model. A region
    that a `min_when_used` puts in pieces keeps those blends.
  - A budget that the screening design does not fit now tries a design between the two sizes before it gives
    the linear blends: on the full simplex the vertices and the centroid, each run twice (six components and a
    budget of 20 runs plan 14 + 3 runs, where 7 + 3 left ten runs unspent); in a cut region a screening design
    of `q + 4` runs. The linear blends keep the plan's constraints, which they dropped before.
  - A plan with a `min_when_used` can shrink its optimization stage to a budget.
  - The screening stage names the analysis that gives each component's effect with its standard error
    (`analyze_experiment(..., analysis_type="effects")`). Its transition rules, the assumptions, the risks and
    the alternatives no longer speak of center points, a composite design, a full factorial, a definitive
    screening design, resolution or dropped factors.
