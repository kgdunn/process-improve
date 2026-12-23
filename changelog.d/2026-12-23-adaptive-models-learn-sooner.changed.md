- **`AdaptivePCA` and `AdaptivePLS` of the default settings adapt within about 50 rows.** `forgetting_factor` now sets
  their memory whatever the number of training rows, so the loadings, the predictions and `distance_` of a
  model that was fitted to many rows move sooner than before; `forgetting_factor=0` still freezes them. A short
  memory costs a little on a process that does not change: with 500 training rows, the prediction error of
  `AdaptivePLS` is about 1% larger than before. Divide `forgetting_factor` by `N - 1` for the speed it had (#1971).
- **The adaptive models now absorb a sustained fault that they kept flagging before.** This is the
  price of limits that keep their level on a process that does not change: fewer false alarms on an unchanged process, and less detection of a
  sustained fault. A sustained fault within the wider limits is learned as the new normal, and so is a
  slow drift. In a simulated process of 8
  columns, a step of 6 noise standard deviations in one column is flagged in 92% of its first 20
  observations and then in 27% of the next 80, where it was 100% before (with 35% of an unchanged
  process flagged too, against 10% now). A step of 8 is flagged in 95% of observations 21 to 100, and
  none of the first 300 of a step of 20 is learned from. To keep a sustained fault flagged, act on the first alarms, or run a model that
  does not adapt beside it; `updated`, `center_shift_` and `distance_` show what was learned (#1971).
