- **The plots of a design's quality take runs in the factors' own units.** `fds_plot` read a setting of 200 degrees as
  200 coded units and drew the prediction variance far outside the runs: a median near 90,000 for a plane with its
  interaction over a 3 by 3 factorial of 190 to 210 and 45 to 55, whose median is 2.06. `power_curve` and
  `correlation_map` read the runs the same way. The three now code them by the ranges in `analysis_results` or the
  `region`, as the plots of a fitted model do, and warn when nothing gives those ranges and the runs reach past 3
  coded units (#1982).
