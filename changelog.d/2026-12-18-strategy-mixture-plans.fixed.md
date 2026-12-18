- **`recommend_strategy` no longer plans for mixture components whose bounds no blend meets.** Lower bounds
  that sum past 1, upper bounds that sum below 1, and bounds that leave one blend only are refused with the
  reason; before, the plan's first stage was one that `generate_design` refused. For mixture components the plan
  also changes in these ways (#1945):
  - Four or more components in a region that upper bounds or constraints cut are screened with
    `design_type="mixture_screening"` (vertices and their centroid), where the plan gave 6 or `q + 1` blends for
    the linear model. A region that a `min_when_used` puts in pieces keeps those blends.
  - A budget that the screening design does not fit now gives twice the linear blends before it gives them
    once: six components and a budget of 20 runs plan 14 + 3 runs, where 7 + 3 left ten runs unspent. The
    smaller design keeps the plan's constraints, which it dropped before.
  - The screening stage names the analysis that gives each component's effect with its standard error
    (`analyze_experiment(..., analysis_type="effects")`). Its transition rules, the assumptions and the
    alternatives no longer speak of center points, a composite design, a full factorial or dropped factors.
