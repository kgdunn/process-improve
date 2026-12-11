- **A fraction's generators may name a factor that another generator derives (#788).** Box and Draper write
  E = CD with C = AB; `generate_design(..., design_type="fractional_factorial", generators=["C=AB", "E=CD"])`
  now builds that fraction instead of raising `ValueError`. Each derived factor's own generator takes its place
  (E = CD = C·D = AB·D = ABD), the signs multiply, and the design reports its generators in the base factors
  (`["C=AB", "E=ABD"]`). Generators that derive factors from one another in a cycle, or whose right-hand side
  cancels out in the base factors, are refused with a message that says which.
