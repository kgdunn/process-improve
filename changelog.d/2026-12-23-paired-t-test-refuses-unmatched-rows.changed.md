- **`ttest_paired_from_df` raises a `ValueError` where it returned a number for rows that it cannot pair.** The rows of
  two groups are matched by their order, so these are now refused (#1972):
  - Two groups with different numbers of rows, those with a missing value included. Before, only the values present
    were counted, so a row left out of one group and a missing value in the other passed.
  - A row with a value and no group label. Before, it was left out.
  - Rows with neither a label nor a value among the rows of two groups or more. Such rows after the data, between the
    groups or among the rows of one group only are passed over, as before.

  To keep such data, give each row its group label and leave a missing value in its row, or remove both rows of the pair.
