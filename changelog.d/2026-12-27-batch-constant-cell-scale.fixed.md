- **A cell that is equal in every training batch no longer brings units into the SPE of `BatchPCA` and `BatchPLS`.**
  Such a cell, one tag at one sample, had a scale of 1.0, so a new batch that differed there gave an SPE of 6.3 with
  the tag in one unit and 250 with it in a unit a thousand times smaller. It now takes the scale of its tag (6.8 in
  either unit). The fit, its scores and its limits are unchanged; `scale_` shows the new value for those cells. A tag
  that holds one value in all the data has nothing to be scaled by, and a warning names it (#1984).
