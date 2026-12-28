- **`BatchMonitor(spe_judged_rows="new")`: SPE limits for new batches.** The SPE limits are fitted to the residuals of
  the batches that the model was fitted to, which are smaller than those of a new batch. With 30 simulated batches of 60
  cells and two components, new batches in control lie beyond the 95% limits at 23% of their samples, and at 8% beside
  the new limits, which are built as `spe_limit(judged_rows="new")` is. The default stays the limits of the reference
  batches.
