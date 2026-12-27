- **The robust `confidence_interval` holds the median as often as it says in a small sample.** The interval, the default
  of the function and of the agent tool, was too short: at 95% it held the median of 5 normal values 87.2% of the time
  and of 10 values 92.3%. It now does so 94.8% and 95.4% of the time, so it is wider: 1.78 times at 5 values, 1.20 times
  at 10, 1.08 times at 20 and 1.03 times at 50. The interval of the mean (`style="regular"`) is unchanged (#1972).
