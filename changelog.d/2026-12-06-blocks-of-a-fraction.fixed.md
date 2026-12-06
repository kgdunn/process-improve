- **A fraction that splits into blocks is no longer refused.** With many factors, the search for the words
  to confound with blocks scores a part of the words only, and it refused a design when that part held no
  set that leaves the main effects clear: nine factors in 32 runs with `generators=["F=ABC", "G=ABD",
  "H=ACE", "J=ADE"]` and `n_blocks=16`, which splits into sixteen pairs of mirror-image runs, got "Every way
  of splitting this 32-run design into 16 blocks confounds a main effect with blocks". The search now
  falls back on an exact one, and refuses only a design that has no such split (#1593).
