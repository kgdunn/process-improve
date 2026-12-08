- `covering_array` and `combination_coverage` take a disallowed combination as a rule as well as a mapping:
  `disallowed=["browser == 'safari' and system != 'mac'"]` disallows every combination of the levels of the factors
  the rule names where it holds, each cut to the fewest factors it needs. A rule compares factors with levels
  (`==`, `!=`, `<`, `<=`, `>`, `>=`, and arithmetic on numeric levels), joins the comparisons with `and`, `or` and
  `not`, and is read without being run as Python. The `covering_array` and `combination_coverage` tools take rules
  too (#1553).
