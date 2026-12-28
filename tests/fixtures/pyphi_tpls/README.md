# The T-shaped PLS of pyphi on its own example data

Reference values for `process_improve.multivariate.methods.TPLS`, from another implementation: `pyphi.calc.tpls`
of the open-source package [pyphi](https://github.com/salvadorgarciamunoz/pyphi) (MIT license), by the author of
the method. `test_tpls_agrees_with_pyphi` in `tests/test_multivariate.py` reads them.

| File | Role |
| --- | --- |
| `prepare_fixture.py` | Fits three components with pyphi and writes `reference.json`. Not run in CI. |
| `reference.json` | The version, and the scores, loadings, super weights, R2 per block and VIP of two fits. |

## Running it

pyphi is not a dependency of this repository. Its name on PyPI is `pyphi-mvda`; the PyPI package called `pyphi` is
something else. From the repository root:

```bash
uv venv /tmp/pyphi-env
uv pip install -p /tmp/pyphi-env/bin/python pyphi-mvda==6.0.9
/tmp/pyphi-env/bin/python tests/fixtures/pyphi_tpls/prepare_fixture.py
```

## The two fits

- `as_shipped`: pyphi unchanged. It divides each autoscaled property block by the square root of its number of
  properties.
- `property_blocks_also_by_lots`: the same code, with each property block also divided by the square root of its
  number of lots, which is how `TPLS` scales it. This is the only step in which the two differ.

pyphi gives no VIP of the usual form for this model. The script works the VIP out from pyphi's loadings and R2, with
the formula in `TPLS`; on the formula block those loadings do not have length 1.
