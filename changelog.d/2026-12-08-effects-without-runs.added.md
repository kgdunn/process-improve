- `lenth(effects)`, `normal_plot_line(values)` and `aberrant_run(effects, active)` in
  `process_improve.experiments` judge the effects of an unreplicated two-level factorial
  from the estimates alone, when the runs behind them are not printed. `lenth` gives
  Lenth's pseudo standard error, margins of error and active effects, each effect's place
  on a normal plot, and the t-ratios with the p-values `analyze_experiment` reports.
  `normal_plot_line` fits the line a normal plot is read by: its slope estimates the
  standard deviation. `aberrant_run` scores each run by how well the signs of the inlying
  effects follow its row of signs, and estimates the error of the run that stands out
  (Box and Draper, 2007, Appendix 4B). They reproduce Box and Draper's Exercises 4.2, 4.3
  and 4.17, Table 4B.1 and Table 4B.3. (#803)
