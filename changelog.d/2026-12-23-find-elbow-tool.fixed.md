- **`find_elbow` (the tool) returns the elbow's own coordinates for points in any order.** The index into the sorted
  points was read in the lists as given, so for an elbow at x = 10 the same points in descending order gave x = 21;
  so did a missing pair before the elbow. `elbow_index` is now the position in the lists as given.
  Points at one x are taken in the order of their y, in `find_elbow_point` too, so their order in the input no longer
  moves the elbow. A curve with no
  elbow gives an error that says so.
- **`find_elbow` (the tool) asks for the 11 points it needs.** Its schema took 6, and its own example of 8 points
  failed inside the function.
