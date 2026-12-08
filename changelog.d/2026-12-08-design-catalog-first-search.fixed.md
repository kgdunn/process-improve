- **The first search of the design catalogue.** The first `search_design_catalog` call in a process took
  about 80 seconds, nearly all of it spent sorting the catalogue's designs into classes of the same design,
  so under `safe_execute_tool_call`, where each call is a first call, the tool timed out every time. It now
  takes about 9 seconds: the search for a relabelling compares the runs as sorted integer codes, two
  designs whose sums over five or more columns differ are told apart without a search, and the
  fingerprint and the projectivity are computed for many sets of columns at once. The classes, and every
  measure, are the same as before (#1681).
