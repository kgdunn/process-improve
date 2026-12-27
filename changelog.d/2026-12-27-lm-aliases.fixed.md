- **`lm` shows the aliases of a factor of labels.** `get_aliases` and the printed summary gave `cat[T.lo]` alone for a
  factor whose column is that of `A` with its sign turned; they now give `cat[T.lo] - A`. Each label has its own
  aliases.
- **`lm` with an `alias_threshold` below 1 drops a term only for one that is kept.** With correlations of 0.775 (A and
  D, D and E) and 0.5 (A and E) at a threshold of 0.7, E was left out together with D although A does not stand for it.
  Nothing changes at the default threshold.
