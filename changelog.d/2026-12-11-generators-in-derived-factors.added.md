- **A fraction's generators may name a factor that another generator derives (#788).** Box and Draper write
  E = CD with C = AB; `generate_design(..., design_type="fractional_factorial", generators=["C=AB", "E=CD"])`
  now builds that fraction instead of raising `ValueError`. Each derived factor's own generator takes its place
  (E = CD = C·D = AB·D = ABD), the signs multiply, and the design reports that generator in the base factors
  (`["C=AB", "E=ABD"]`); a generator written in the base factors is reported as before. A set of generators is
  refused, with a message that names the generators, when they derive factors from one another in a cycle, or
  when a right-hand side, written in the base factors, cancels out, is one factor, or is another generator's.
