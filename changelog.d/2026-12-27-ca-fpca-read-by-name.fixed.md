- **`CA`, `MCA` and `FPCA` read new data by its labels, not by position.** `CA.transform` of the fitted table with its
  columns in reverse order placed rows up to 1.02 from their own coordinates, with no error, and `FPCA.transform` of
  curves on a grid shifted by 0.5 gave the scores of the fitted grid. `CA.transform` now matches the columns by name,
  `CA.transform_columns` and `MCA.transform_columns` the rows, and `FPCA.transform` the columns, as names or as the
  points of the grid; labels that are not the fitted ones are refused by name. Arrays are
  read by position as before, and so are frames numbered from 0 where the fit was not.
