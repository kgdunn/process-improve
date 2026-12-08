- **Choice experiments: interactions between attributes, and a "none of these" alternative.**
  `choice_design`, `choice_d_error` and `choice_analysis` take `interactions`, pairs of attributes
  whose part-worths depend on each other (the products of their coded columns, named
  `"brand[a]:pack[small]"`), and `opt_out=True`, which offers "none of these" in every set, with a
  part-worth `"opt_out"` of its own. `choice_d_error(..., interactions=[("A", "B")])` gives the
  published D-error of 0.306 of Zwerina, Huber and Kuhfeld's design with one interaction. In the
  answers, a task with no profile picked is a pick of none; `part_worths` reports each pair of levels
  of an interaction and the constant of none. An attribute in an interaction has no willingness to
  pay, and a price may not be in one. With `opt_out`, a set may show one profile. Forbidden
  combinations that leave no profiles to determine every part-worth, an interaction among them, are
  refused before the search ([#1649](https://github.com/kgdunn/process-improve/issues/1649)).
