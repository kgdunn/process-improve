- `design_type="maxpro"`, `"maximin"` and `"maximum_entropy"` are faster for large designs (#1819). In two or
  more factors the runs are the same as before. Five factors in 500 runs take 55 s in place of 20 minutes
  (`maxpro`), 18 s in place of 263 s (`maximin`) and 164 s in place of 540 s (`maximum_entropy`). `maxpro`
  judges a swap by the terms of the two runs swapped, not by the whole criterion; `maximin` keeps each
  sample point's distances to its two nearest runs; `maximum_entropy` updates its weights in place. In one
  factor, `maxpro` no longer takes a swap that only reorders the runs, which rounding sometimes took
  before: a few one-factor designs hold the same runs in another order, or differ in the sixth decimal.
