- **A panelist's `agreement` measures the products, not the levels of the attributes.** `panel_scorecard` correlated the
  raw means over every product and attribute, and attributes that sit at different levels correlate whatever the
  panelist does with the products: with attributes at 7, 2, 4.5 and 1, a panelist who scored every difference in
  reverse got 0.61 and one who guessed 0.93. Each attribute is now centred first (they get -0.95 and -0.01), so both are
  flagged, and `drop_panelists="auto"` drops them. A panelist who missed a product no longer moves the consensus on it.
  An agreement below 0 flags a panelist only when the panel has a consensus, a median agreement of 0.5 or more. Two
  products in one attribute give NaN, where they gave +1 or -1.
