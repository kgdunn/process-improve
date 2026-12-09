- `covering_array` and `combination_coverage` take a disallowed combination as a rule as well as a mapping:
  `disallowed=["browser == 'safari' and system != 'mac'"]` disallows every combination of the levels of the factors
  the rule names where it holds, each cut to the fewest factors it needs. A rule compares factors with their levels
  (`==`, `!=`, `<`, `<=`, `>`, `>=`, and `+`, `-`, `*`, `/` on numeric levels), joins the comparisons with `and`,
  `or` and `not`, and is read without being run as Python. A level a rule compares a factor with must be one of the
  factor's levels, a factor with levels True and False stands alone (`not flag`), and a factor whose name is not a
  plain word goes in back-ticks. The `covering_array` and `combination_coverage` tools take rules too; the
  `covering_array` tool takes at most 100 disallowed combinations, a rule counting as those it holds for (#1553).
