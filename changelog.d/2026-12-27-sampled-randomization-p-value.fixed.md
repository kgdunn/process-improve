- **A sampled `randomization_test` never gives a p-value of 0.** With too many arrangements to count, the p-value was the
  fraction of those drawn, which is 0 when none is as extreme as the observed one. It now counts the observed one too,
  (b + 1) / (m + 1): 0.0005 in place of 0 for 2,000 drawn. With every arrangement counted, nothing changes. In the app,
  a p-value of a study of more than 200,000 arrangements can read 0.0001 higher (#1972).
