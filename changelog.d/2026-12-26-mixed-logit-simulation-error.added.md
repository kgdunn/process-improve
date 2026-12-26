- **`choice_mixed_logit` says how well it knows its log-likelihood.** The likelihood is simulated, so another
  `random_state` gives another value: ten seeds spread over 1.6 units on one study at the default 500 draws, and
  nothing said so. The result has a new key, `log_likelihood_std_error`, from ten fresh sets of draws at the fitted
  estimates. Two fits that differ by less than a few of these are not told apart by their log-likelihoods, nor by an
  information criterion made from them. No other number changes; a fit takes about a third longer (#1991).
