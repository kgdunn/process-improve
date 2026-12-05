- A Plackett-Burman design for `k` factors now takes the `k` columns of its Hadamard matrix that alias the
  main effects least with two-factor interactions, then the interactions least with each other (least A3,
  then A4, A5 and A6 of the generalized word-length pattern), not the first `k`. Four factors in 8 runs are
  now a resolution IV fraction. The default design also changes for every multiple of 4 factors from 12 up
  (three columns left out) and for 233 to 235 factors (240 runs); the other defaults are as before. Every
  set of columns is tried when there are few enough, otherwise an exchange search improves several starts. The
  metadata records the `columns` taken and the `column_search` (#1586).
