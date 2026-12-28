- `TPLS.vip` no longer says that its default gives the values reported by Garcia-Munoz (2014), which no test held it
  to. It now says what it computes: the VIP formula on the raw loadings, `S` of the D-block and `P` of the F-block. The
  scores, loadings, R2 and VIP of the bundled example are tested against the open-source package pyphi, with its
  property blocks scaled as `TPLS` scales them: as shipped, pyphi divides a property block by the square root of its
  number of properties only, and its R2 of the first component is 0.1976 where `TPLS` gives 0.1993 (#1985).
