- The `evaluate_design` tool takes a formula as its `model`, as the library function does, so a blocked
  design can be judged with its blocks in the model (`"A + B + C + Block"`), as its note advised. A formula
  is held to the server's caps on its length and on the terms it expands to. The note on blocks left out of
  the model now writes out the formula that includes them, and the tool's description says how a `Block`
  and a `RunOrder` column are read and what a null `sigma` means for `power` (#1679).
