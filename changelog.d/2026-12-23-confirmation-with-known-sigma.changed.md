- **With a known `sigma`, a confirmation run's verdict is read from the normal distribution, as its interval is.**
  `analyze_experiment(analysis_type="confirmation_test", sigma=...)` compared the mean of the runs with an interval
  from the t distribution on the residual degrees of freedom. For three runs of a 2^3 fitted with main effects that
  interval was wider than the one for a single run, 2.53 against 2.40, where it is 1.79: a true model failed to
  confirm in 0.6% of cases and not the stated 5%, and a wrong one passed too often. `confirmed` can therefore now be
  `False` where it was `True`. A saturated model with a `sigma` now has a verdict. Without a `sigma` or an `error` it
  has no interval, and `within_PI` and `all_within_PI` are now `None` there, as `confirmed` is, where they were `False`.
