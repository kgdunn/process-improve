- `optimal_measure` no longer drops a support point of the optimum when rounding leaves that point's prediction
  variance a hair below the number of terms. The measure then lacked that point, and its fractions were not the
  optimum (the Python 3.11 test row with the lowest dependencies showed it).
