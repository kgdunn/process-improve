"""Check a stated error rate by simulation.

A limit that claims 95% is right when, on data that meet its assumptions, 5% of the points it judges
fall outside it; a test at the 5% level is right when it rejects a true hypothesis one time in twenty.
One favourable case cannot show either, and a count over many draws can. ``assert_rate`` is that
count, with the Monte Carlo error worked out, so a test of a rate is three lines.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import binomtest


def assert_rate(
    event: Callable[[np.random.Generator], bool],
    stated: float,
    *,
    draws: int = 2000,
    seed: int = 0,
    alpha: float = 1e-3,
) -> float:
    """Call *event* ``draws`` times and fail when the rate at which it is true is not the *stated* one.

    Parameters
    ----------
    event : Callable[[numpy.random.Generator], bool]
        Draws one case from the generator it is given and says whether the thing counted happened:
        a point beyond its limit, a hypothesis rejected, an interval that misses the true value.
        Count one thing per draw. Several points judged by one estimated limit are not independent,
        and the count's error would then be larger than the one worked out here.
    stated : float
        The rate the code under test claims, between 0 and 1.
    draws : int, default 2000
        The number of cases. The rate is known to about ``sqrt(stated * (1 - stated) / draws)``.
    seed : int, default 0
        Seeds the generator, so the count is the same in every run and the test cannot fail by chance.
    alpha : float, default 1e-3
        How far the count may be from its expected value: the test fails when a binomial count of
        ``draws`` trials at the stated rate is that far off with a probability below *alpha*.
        At the defaults a stated rate of 0.05 is told from a true 0.08 nearly every time, and from a
        true 0.065 about four times in ten: raise *draws* to see a smaller difference.

    Returns
    -------
    float
        The rate observed, for a message or a closer assertion.
    """
    rng = np.random.default_rng(seed)
    count = sum(bool(event(rng)) for _ in range(draws))
    p_value = binomtest(count, draws, stated).pvalue
    # Raised, not asserted: this module is not a test module, so pytest does not rewrite its asserts, and
    # ``python -O`` (the 3.12 rows of CI run with PYTHONOPTIMIZE=1) would strip one and pass every rate.
    if not p_value > alpha:
        raise AssertionError(
            f"the event happened in {count} of {draws} draws, a rate of {count / draws:.4f}; the stated rate is "
            f"{stated:.4f} (binomial p = {p_value:.1e})"
        )
    return count / draws
