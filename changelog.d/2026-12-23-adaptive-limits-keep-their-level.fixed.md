- **The limits of `AdaptivePCA` and `AdaptivePLS` keep their level on a process that does not
  change.** The models learned only from the observations within their own limits, so the center,
  the spread and the rolling SPE limit were each estimated from data with the tail cut off, and
  every limit was lower than the one before. With the default settings, 300 training rows and 8
  columns, 33% to 38% of the later observations of an unchanged process were beyond the 95% SPE
  limit; now 5% to 6% are. More are with `adaptive_spe_limit=False`, and with an `AdaptivePLS` that has
  a component the response does not determine (8% when the response follows one of two factors). An observation is now learned from up to limits at the level
  `1 - (1 - conf_level) / 50` (99.9% for the default 95%), so an `update()` can return `in_control=False` together with `updated=True`.
- **The adaptive models now absorb a sustained fault that they kept flagging before.** This is the
  price of the entry above: fewer false alarms on an unchanged process, and less detection of a
  sustained fault. A sustained fault within the wider limits is learned as the new normal, and so is a
  slow drift. In a simulated process of 8
  columns, a step of 6 noise standard deviations in one column is flagged in 92% of its first 20
  observations and then in 27% of the next 80, where it was 100% before (with 35% of an unchanged
  process flagged too, against 10% now). A step of 8 is flagged in 95% of observations 21 to 100, and
  none of the first 300 of a step of 20 is learned from. To keep a sustained fault flagged, act on the first alarms, or run a model that
  does not adapt beside it; `updated`, `center_shift_` and `distance_` show what was learned (#1971).
