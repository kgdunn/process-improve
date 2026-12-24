- **The multivariate page starts again when another file or a project is opened.** Rows 0, 1 and 2 excluded from
  one file stayed excluded when a second file with the same row ids was opened: a table of 25 rows was fitted on 22,
  and the first file's saved sets, Y columns and "Why these rows are different" stayed too. Another file now starts
  with none of them, and a project shows only its own exclusions and sets. The same file opened again, and a recipe
  step, keep what the reader chose. A change of the model removes the explanation computed from the model before it
  (#1976).
