- **The correlation map lists the model's terms first.** Before, it drew every main effect, square and two-factor
  interaction in three fixed blocks, whatever the model. A term that does not vary in the design (a square of a
  two-level design) now has no row instead of a blank one, and is named under `constant_terms` in the metadata. The
  metadata key `max_abs_r_second_order` is gone: `compare_designs` reports the same number as its "max |r|". A
  categorical factor of three or more levels is now drawn, as its contrasts, where it raised `ValueError`; a factor
  whose name a model formula cannot take, such as one with a space, now raises `ValueError` (#1579).
