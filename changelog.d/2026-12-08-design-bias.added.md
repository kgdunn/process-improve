- `region_moments` and `design_moments` give the moment matrices of the unit sphere, the cube
  [-1, 1]^k and a design; `integrated_bias` gives the integrated variance, the integrated squared bias
  and their sum for a polynomial fitted when the truth is of higher degree, and whether the design
  meets the all-bias condition; `lack_of_fit_detectability` gives the part of each omitted term that a
  lack-of-fit test sees, and the expected lack-of-fit mean square (#972 V1, V4, V6). All four import
  from `process_improve.experiments`.
