- factori.al: limits on the settings take as many factors as a study, 40, in place of 14. Checking the limits and
  drawing their picture took up to 6 s here, at 16 factors (the most whose corners the region lists one by one) with
  two limits through corners of the box. The table of corners to mark still lists up to 8 numeric factors.
- `DesignRegion` lists the vertices of a region cut by straight limits in many factors over ten times faster (15
  factors with two limits: 5.1 s to 0.4 s; with three limits through corners of the box: 37 s to 1.9 s). The edges
  between vertices on exactly as many boundaries as there are factors are matched by sorting their sets of
  boundaries, not tested pair by pair; two vertices on more boundaries are joined when the boundaries they share
  have rank one less than the number of factors, and the search for a third vertex on them decides only where
  rounding leaves that rank unclear. A cut that must leave more vertices than are listed stops at once.
