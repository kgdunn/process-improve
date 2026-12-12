- `suggest_next_runs` with `noise=False` no longer proposes a run already made or already in the
  batch, whose output a computer experiment would only give again. The batch stops short of
  `n_runs` instead, as once every combination of categorical levels is made or proposed, and a
  study with nothing left to propose raises `ValueError`.
  ([#1374](https://github.com/kgdunn/process-improve/issues/1374))
