- **The ternary plot marks the blends beyond each component's range in the runs.** Without a `region` it draws the
  fitted response over the whole triangle, and reported as highest a blend with 40% of a component of which no run
  had more than 10%, with no word on it. Blends outside the range that each component takes in the runs are now
  marked in gray ("Beyond the runs"), and the metadata says whether the lowest and the highest are among them
  (`beyond_the_runs`) and what fraction of the blends is (`beyond_the_runs_fraction`). The surface drawn is the same
  (#1982).
