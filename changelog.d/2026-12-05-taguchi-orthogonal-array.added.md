- `generate_design(..., design_type="taguchi", orthogonal_array="L8")` uses the array it names, in place of
  the smallest that holds the factors: a stored name such as `"L8(2^7)"`, or the part before the bracket
  (`"L16"` takes whichever of its two arrays holds the factors). Three noise factors in an `"L8"` outer array
  are the full 2^3, crossed with an L9 inner array in 72 runs as Byrne and Taguchi lay it out; before, the
  outer array was always the L4. An unknown name, an array without a column for every factor, or the argument
  with another design type raises `ValueError`. The `generate_design` tool takes it too (#1569).
