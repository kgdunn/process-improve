- **`g_efficiency` over `region="spherical"` finds the largest prediction variance.** The largest variance over the ball
  is on its surface, and of the surface only the cube's corners were looked at, so the maximum came out up to 16% too
  small (eight factors) and the G-efficiency too large: 16.51 for a six-factor Box-Behnken design of 51 runs, which is
  16.07. `max_search="optimize"`, which had no effect there, now climbs inside the ball and finds that value. The
  default also looks at `n_samples` points of the surface and comes within about 1% up to seven factors and 4% at
  eight; use `max_search="optimize"` for the maximum. The maximum of the `fds` metric is the default's. With a
  `DesignRegion`, where the search does not climb, a note now says so. The average over the region and every number
  over the cube are as they were.
