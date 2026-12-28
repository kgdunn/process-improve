- **`optimal_inversion` calls an answer proven by the tolerance its search stops at.** `proven_optimal` was True for a
  `kkt_residual` up to 1e-3, a thousand times the 1e-6 at which the search takes a point for the optimum. The two are
  now one tolerance; the other proof, by a linear program over the limits' tangent planes, is as before. In 300
  simulated inversions every answer kept its `proven_optimal`.
