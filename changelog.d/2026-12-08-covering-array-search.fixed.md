- The search for an allowed run no longer goes back through every factor when a level is impossible
  only through another factor: it took minutes at 16 factors, and takes seconds. A search that tries
  more than 20,000 levels stops with an error, and the reduction of the run count stops after
  300,000 moves in all, so a large array can keep a few more runs (#1553).
- A level comes back as it was given: a factor with levels `[1, 2.5]` gives `1`, not `1.0`, and
  `True` in a run made no longer matches the level `1` (#1553).
