- **`read_run_sheet` says when the units it read are a guess.** A sheet does not hold its units, so `units="auto"`
  works them out from the settings. A coded sheet of a central composite design with axial runs beyond -1 and +1 was
  read as actual, with a warning that blamed the runs, and one whose ranges all include -1 to +1 was read as actual
  with none. The rule is unchanged. The result now carries `attrs["units_guessed"]`, the tool's reply
  `units_guessed`, and the warning names `units="coded"`, which reads both sheets as the design they came from (#1970).
