- **The review by rule no longer finds fault with sound experiments for being small.** Its lines for the run order, for
  a run out of line and for the residuals were fixed numbers, and most sound tables of 8 to 16 runs crossed one. Each
  is now the chance that a sound table of these runs and this model looks as bad (#1974):
  - *Randomization.* The order made is compared with random orders of the same runs, by the largest correlation of a
    factor with the order and by whether the runs are listed in standard order. Of random orders, at most 1 in 20 is a
    concern and 1 in 100 a problem; it was 53% of those of a 2^3 and 97% of a 2^(7-4). Four runs in standard order are
    "cannot tell": one random order in three is listed so.
  - *A run out of line.* The largest externally studentized residual is judged by its t distribution, for all the runs
    at once: a finding at 5%, a concern at 10%. 94% of sound 2^4 tables were flagged. Cook's distance is still quoted
    and no longer sets the grade. A faulty run of a nearly saturated design is found less often, and then the
    answer is "cannot tell" and not "ok" when the model leaves fewer than 5 degrees of freedom.
  - *Residuals.* Normality is judged by the new `p_value_by_simulation`, and the tests share the 5%. An unreplicated
    2^3 was always called "not close to normal".
- **A review by rule judges the effects of a saturated two-level design by Lenth's method.** It said that no effect can
  be tested. The check is now a concern, and names the effects that stand out (#1974).
- **The script that reproduces a review leaves out a call whose input was refused.** It stopped there with an error
  before it checked any number (#1974).
- **A review shows a number of more than six figures in full,** 101325.5 and not 101326, where the reader compares the
  table with the document (#1974).
