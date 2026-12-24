- **`g_efficiency` over `region="spherical"` finds the largest prediction variance.** The largest variance over the ball
  is on its surface, and of the surface only the cube's corners were looked at, so the maximum came out up to 2.7% too
  small and the G-efficiency that much too large: 16.51 for a six-factor Box-Behnken design of 51 runs, which is 16.07.
  `max_search="optimize"`, which had no effect there, now climbs inside the ball and finds that value. The default
  also looks at `n_samples` points of the surface and comes within 1% of the maximum in the designs tried; the maximum
  of the `fds` metric follows it. With a `DesignRegion`, where the search does not climb, a note now says so. The
  average over the region and every number over the cube are as they were.
