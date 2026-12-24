- **A ridge analysis gives the same settings whatever the units of the response.** Where the slopes at the center of
  the spheres are zero to rounding, as at a fitted stationary point given as `focus`, a response of 1e6 or more could
  give a point off its sphere or a call that never returned. For a surface centered on the design with a response of
  about 7e6, the point reported at radius 1.0 lay at 0.978; at 7e7 the call did not return. The point is now on its
  sphere at every scale tried, from 1e-6 to 1e9 (#1980).
