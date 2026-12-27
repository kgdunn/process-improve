- **The effects of mixture components stay inside a region cut by limits on several components.** In
  `analyze_experiment(..., analysis_type="effects")` only the range of each single component limited the line a
  component moves along, so with `A + B <= 0.6` and `A - B <= 0.2` the effect of A was read up to A = 0.4, a blend
  that breaks the second limit; it is now read up to 0.352, where the line leaves the region. The runs of a design
  from `generate_design` carry the region, as `pi_region` of its `Expt`. For other runs `effects_note` says that
  only the single ranges limit the spans. A component whose line leaves the region at once has the effect 0 with no
  standard error, and the note names it. Runs whose blends were written over since keep the region of their design:
  where their centroid is outside it, the effects are those of runs with no region, and the note says so.
  `visualize_doe(plot_type="cox_trace")` keeps to its `region` in the same way.
