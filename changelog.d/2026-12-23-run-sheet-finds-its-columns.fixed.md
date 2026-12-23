- **`read_run_sheet` gives each factor its own column.** With factors named `T` and `t`, `t` got the settings of `T`,
  without a word. A column is now found by its exact name first, and in another case only when a single column is left
  that it could be; two such columns are refused. A CSV file whose rows end in one comma more than its header was read
  one column to the left, so `T` had the settings of the next factor; it is read as written, and a value beyond the
  last column is refused, with its row. For a file separated by
  semicolons or tabs, or with lines above its header, the error names the line that holds the header and says how to
  save the file. Messages write a NumPy value as a plain one (#1970).
