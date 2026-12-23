- **`read_run_sheet` reads a label as it is written.** From a CSV file or a workbook, the labels "None", "NA", "null",
  "nan" and "N/A" were read as empty cells: for a factor "Coat" with the levels "None" and "Wax", each run at "None"
  was left out without a word, with its result, or the sheet was refused when another factor had a setting. Labels
  such as "01" and "1e3" were read as numbers and refused, and so were the labels 1 and 2 with a blank row at the end
  of the sheet. Each now comes back as it was written. An empty cell alone is a missing setting, and a row that holds
  a result but no setting is still left out, now with a warning. The `read_run_sheet` tool reads in the same way
  (#1970).
