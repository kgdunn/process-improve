- **`validate_descriptive` warns when one panelist has several scores for the same session, product, attribute and
  replicate.** 48 rows with 6 of them entered again with other scores passed without a word, and the later steps read
  the extra rows as replicates. `warnings` now gives the number of such combinations, how many of them disagree, and an
  example. The usual cause is a replicate column that was not mapped (#1983).
