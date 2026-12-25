- **The multivariate page starts again when another file or a project is opened.** Rows 0, 1 and 2 excluded from
  one file stayed excluded when a second file with the same row ids was opened: a table of 25 rows was fitted on 22,
  and the first file's saved sets, Y columns and "Why these rows are different" stayed too. Another file now starts
  with none of them, and a project shows only its own exclusions and sets. A change of the model removes the
  explanation computed from the model before it (#1976).
- **An exclusion on the multivariate page never moves to another row.** The page kept exclusions and saved sets by
  row id for the same file, but the ids also depend on how it is read and on a step that makes a column the row
  ids. A project that numbered the LDPE rows from 0 excluded batches 52 to 54; the example opened after it
  excluded batches 51 to 53. They are now kept only while the ids name the same rows: the same file, read in the
  same way, under the same such step. Otherwise they are dropped, and a sentence above the table says how many. An
  excluded row that a step dropped now comes back excluded when the step is undone; it came back in the model
  (#1976).
