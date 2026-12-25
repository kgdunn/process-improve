- **`smooth_trajectories(method="savgol")` no longer smooths across a gap.** The filter ran on the observed samples as
  if the missing ones had not been there, so the samples on the two sides of a gap were fitted together. The straight
  line `100 + 3t` with samples 15 to 29 missing came back wrong by up to 17.8 at the ten samples beside the gap; it now
  comes back unchanged. Each run of observed samples is filtered on its own, and a `UserWarning` names the columns with
  a run shorter than `window`, which gets a shorter window, or none when it is too short for the polynomial. LOWESS is
  unchanged (#1984).
