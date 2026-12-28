- **An I-optimal design reports its exact average prediction variance.** `metadata["trace_criterion"]` was the average
  over the 20,000 points the search draws, so it moved with the seed, by up to 0.7%: seeds 1, 2 and 3 gave one design
  of three factors in 12 runs and reported 0.5059, 0.5071 and 0.5095. It is now 0.5062 for each, the value
  `evaluate_design(..., integration="exact")` gives. The same holds for blocks, straight constraints, mixtures and
  mixture-process designs. `metadata["integration"]` says how it was worked: `"exact"`, `"sample"` where the region has
  a curved limit, a rule on a level or a factor that can be left out, or `"candidates"`. The designs are unchanged.
