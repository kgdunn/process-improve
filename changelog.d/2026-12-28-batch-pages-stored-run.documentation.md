- **The policy comparison and the decision-point sweep of the batch-control page come with their run.** The new script
  `scripts/batch_control_comparison.py` makes them and stores the results, the page links to the files, and a test holds
  each number to them (#1985).
- **The batch-simulator page shows the call that gives its sensitivity table.** The table is of 200 noise replicates;
  the code block ran the default of 100, which gives 0.27% in the first row where the table has 0.25%. The block now
  asks for 200, and a test holds the table to its printed digits (#1985).
