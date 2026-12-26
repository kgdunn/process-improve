- **A composite design that its axial distance does not make rotatable says so.** `alpha="rotatable"`, and the center
  runs by `"uniform_precision"` or `"orthogonal"`, hold for a full cube or a fraction of resolution V or more. On a
  smaller cube the design now warns and has `metadata["rotatable"] = False`: seven factors on a Plackett-Burman cube
  have a prediction variance more than 25 times as large in one direction as in another at the distance of the
  axial runs.
