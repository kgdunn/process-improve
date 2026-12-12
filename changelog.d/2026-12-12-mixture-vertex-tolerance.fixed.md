- A constrained mixture region whose vertices all lie within 1e-9 of one blend, in every component, is one blend.
  Its vertices were kept apart if they differed by more than 1e-10, while a constraint counts as active within
  1e-9, so `A + B <= 3e-10` gave three vertices with no edges and an extreme-vertices design of blends equal to 9
  decimals. A vertex, or a candidate blend between vertices, within 1e-9 of an earlier one in every component is
  now dropped. `design_type="mixture"` now refuses a region of one blend too, as the extreme-vertices and
  screening designs do, where it gave runs that were all that blend (#973).
