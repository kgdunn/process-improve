- `generate_design(..., n_blocks=...)` and `augment_design(..., "add_blocks")` warn when the blocks cost a design
  the model it estimates unblocked. A Doehlert design of two factors with one center run holds the quadratic model
  in its 7 runs, but not with 3 blocks as well: it was blocked for the model of interactions without a word. The
  warning names both models and says to use fewer blocks or more runs.
