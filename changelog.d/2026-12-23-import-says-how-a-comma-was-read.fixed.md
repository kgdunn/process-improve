- **factori.al: an imported table says how it read a number such as "1,050".** In a table split by tabs, semicolons or
  bars, every comma was read as a decimal mark, so a result pasted as "1,050" beside "980.5" became 1.05 without a word.
  The table now has one decimal mark, the one its other numbers show: beside "980.5" the cell is 1050, and beside
  "950,25" it is 1.05. When no number shows the mark, the cell is still read as 1.05, and the import and the study's
  notes name the cells read so and say what to do if that is wrong (#1970).
