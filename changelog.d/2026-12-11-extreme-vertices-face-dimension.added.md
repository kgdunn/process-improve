- `generate_design(..., design_type="extreme_vertices", face_dimension=d)` builds the
  extreme-vertices design of Piepel (1988): the vertices of the constrained mixture region and the
  centroid of every face of dimension 1 to `d`, from 0 (the vertices alone) to `q - 1` (which adds
  the overall centroid). Commercial software calls `d + 1` the design's degree. The default stays
  McLean and Anderson's vertices, facet centroids and centroid. The `generate_design` tool takes
  `face_dimension` too (#973).
