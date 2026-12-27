- **`MCUVScaler.inverse_transform` reads a DataFrame by its column names.** Columns in another order were unscaled by
  position and given the fitted names: with columns c, b, a in place of a, b, c, a row of 5.13, 48.68, 564.04 came back
  as 5.70, 48.68, 526.82. They are now matched by name, and other names are refused. One row given as a 1-D array, or
  one column, for a scaler of several columns was spread over all of them, giving a table of K rows; it is refused with
  the shape it has and the columns it needs. A 1-D array is still the one column of a scaler fitted to one.
