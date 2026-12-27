- **`mva_predict` returns the T² and SPE limits at the level `mva_fit` was given, and states it.** It returned the 95%
  limits whatever the level: for three components of the LDPE data judged at 99%, a T² limit of 7.46 where `mva_fit` had
  printed 10.47. The session now keeps each model's `conf_level`; a session saved without one is read at 0.95.
