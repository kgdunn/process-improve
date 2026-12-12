- A constrained mixture region narrower than 1e-9 is one blend. Its vertices were kept apart if they differed by
  more than 1e-10, while a constraint counts as active within 1e-9, so `A + B <= 3e-10` gave three vertices with
  no edges and an extreme-vertices design of blends equal to 9 decimals. Vertices, candidate blends and design
  runs within 1e-9 of an earlier one, in every component, are now dropped, and such a region is refused as one
  blend (#973).
