- **`find_elbow_point` finds an elbow near an end of the data.** Its windows at the two ends are of one size, so for an
  elbow in the outer part of the range most of them reached past it, and the answer was drawn to the middle: on 101
  points from 0 to 10, a bend at 1 was found at 2.0 and one at 9 at 8.0. Each side is now fitted by itself when the
  windows' answer is outside the middle third, which gives 1.0 and 9.0. An answer inside the middle third is as before.
  The `find_elbow` tool and `f_elbow` follow (#1972).
