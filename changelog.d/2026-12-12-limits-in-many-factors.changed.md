- factori.al: limits on the settings take as many factors as a study, 40, in place of 14. Checking the limits and
  drawing their picture takes about a second at most, at 16 factors, the most whose corners the region lists one by
  one. The table of corners to mark still lists up to 8 numeric factors.
- `DesignRegion` lists the vertices of a region cut by straight limits in many factors over ten times faster (15
  factors with two limits: 5.1 s to 0.4 s): the edges between vertices on exactly as many boundaries as there are
  factors are matched by sorting their sets of boundaries, not tested pair by pair.
