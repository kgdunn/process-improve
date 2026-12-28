- **The titles of `spe_plot` and `t2_plot` name the level of the limit drawn.** The default title said "with the 95.0%
  confidence limit" at every `conf_level`, also with the line drawn at 99%, and with no line drawn. It now gives the
  level and the rows that the limit judges ("with the 99% confidence limit for fitted rows"), and no limit when
  `show_limit` is `False`. The labels of the line and of the ellipse of `score_plot` keep every digit of the level: a
  limit at 99.99% was labeled "100% limit".
