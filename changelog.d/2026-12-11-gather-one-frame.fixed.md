- A design of a hundred factors or more no longer prints pandas' `PerformanceWarning` that the frame is
  highly fragmented (#1819). `gather`, which builds every design's frame, now makes the frame in one step
  instead of inserting the columns one at a time. The columns of one type are then held together, so under
  pandas 3 `design[columns].to_numpy()` can return a read-only view: pass `copy=True` to change the array
  in place.
