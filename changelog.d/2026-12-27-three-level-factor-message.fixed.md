- **The optimizer says why it refuses a categorical factor of three levels or more.** `optimize_responses` answered
  "Cannot evaluate the model term(s) ['supplier[S.a]', 'supplier[S.b]']: a term must be the intercept, a factor, ...".
  It now says that these are contrasts between the levels of `supplier`, which has no settings in between, and to fit
  the runs of each level on their own and compare their best settings (#1980).
