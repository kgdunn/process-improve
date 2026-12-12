- **An optimal design is now the same on every processor for the same `random_state`.** Where two starts,
  two candidates for a run or two swaps were equally good, which one the search kept depended on the last bits
  of a sum, and so on the processor's linear-algebra kernel. The search now treats values within a relative
  1e-9 as a tie: of two starts or two swaps that tie it keeps the first, and of two candidates for a run that
  tie it draws one with a generator seeded by the start, so that replicates do not pile up on the first
  candidate. On 45 designs of each criterion under four kernels, D-, A-, I-, E- and K-optimal designs now agree
  on every kernel; before, up to 31 D-, A- or I-optimal designs, 17 E-optimal and 4 K-optimal ones differed.
  Some designs change for the same `random_state`, each to a design with the same criterion value. G-optimal
  designs still differ in one case of nine. (#1169)
