- **The case studies no longer draw these conclusions from data that do not carry them.**
  The control chart page described flagged readings and tighter robust limits: no chart flags a reading of that series,
  and the robust limits are the wider ones. The FMC page ranked the trajectories above the initial conditions, and
  recommended the combined model for prediction, on fitted percentages. It also read a contribution near zero as
  agreement: the peak temperature differs between the two groups of batches it compares. The SBR page said that the SPE
  chart is late on batch 37: it alarms first, after 15 samples, before the T² chart at 23. The DuPont page judged four
  batches by a model they helped to fit; it now projects them onto a model fitted without them. The cheddar page said
  that dropping acetic acid would change the other two coefficients: they move by about 1%.
- **Two PCA case studies explain a flagged sample by the statistic that flagged it.** Food texture shows the SPE
  contributions and tablet spectra the T² contributions, where both showed the contributions to the first score. The
  tablet page also says how many tablets a 95% limit flags by chance: about 23 of 460.
- **Facts and numbers corrected in the case studies.** The Kamyr data have 301 rows and 22 columns; components 1 and 2,
  not 2 and 3, describe the pressure block of the LDPE pages; fracture is an angle and hardness a force in the food
  texture data; acetic acid and H2S are log concentrations in the cheddar data, here and in the README. The numbers of
  the SBR and FMC pages that had drifted from their scripts are the scripts' own again.
- **The numbers these corrections quote are checked**, in the notebooks when the documentation is built and in the test
  suite for the batch pages.
- **Examples.** The note on R² says that R² is the square of the correlation, not its square root, and two batch
  scripts plot against the time column under its new name.
