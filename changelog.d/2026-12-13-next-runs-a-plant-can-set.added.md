- `suggest_next_runs(..., setting_step={...})` takes how finely the plant sets each numeric factor: the smallest
  change it can make, in the factor's own units. No two runs of a batch are then one setting to the plant: each
  differs from the others by a step or more in some factor, and with `noise=False` from the runs made too. A batch
  believed at its predictions otherwise packs its runs close together. The `suggest_next_runs` tool takes it too.
  The default, None, keeps every result as before.
