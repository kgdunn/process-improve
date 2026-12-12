r"""Accelerated life test plans: the stress levels to test at, and how many units at each.

Units are tested at a higher stress than they meet in use, so that enough of them fail before the
test stops, and a model of life against stress carries the result back to the use conditions.
:func:`accelerated_life_test_plan` chooses the test levels and the number of units at each;
:func:`evaluate_life_test_plan` gives the same figures for a plan of the caller's own.

**The model.** The natural logarithm of a unit's life is :math:`\mu(s) + \sigma \varepsilon`. The
error :math:`\varepsilon` has the smallest-extreme-value distribution for a Weibull life and the
standard normal distribution for a lognormal life. The location is linear in a function :math:`g`
of each stress:

.. math::

    \mu(s) = \mu_{use} - \sum_j b_j \, (g_j(s_j) - g_j(use_j))

A positive :math:`b_j` shortens life as the stress rises. The test stops at the censoring time
:math:`t_c`, the same for every unit, and a unit that has not failed by then is recorded as
surviving it (Type I censoring).

**The information of one unit.** Write :math:`z = (\ln t - \mu) / \sigma`,
:math:`\zeta = (\ln t_c - \mu) / \sigma`, :math:`\phi` for the density of :math:`\varepsilon`,
:math:`S` for its survival function and :math:`\psi = \phi' / \phi`. A unit that fails
contributes :math:`\ln \phi(z) - \ln \sigma` to the log-likelihood, and one that survives
contributes :math:`\ln S(\zeta)`. The expected products of the derivatives with respect to
:math:`\mu` and :math:`\sigma` are :math:`1 / \sigma^2` times

.. math::

    f_{11} &= \int_{-\infty}^{\zeta} \psi^2 \phi \, dz + h^2 S \\
    f_{12} &= \int_{-\infty}^{\zeta} \psi (1 + z \psi) \phi \, dz + \zeta h^2 S \\
    f_{22} &= \int_{-\infty}^{\zeta} (1 + z \psi)^2 \phi \, dz + \zeta^2 h^2 S

with :math:`h = \phi / S` at :math:`\zeta`. With :math:`x` the derivative of :math:`\mu` with
respect to the coefficients, the information of the unit about the coefficients and
:math:`\sigma` is

.. math::

    F(s) = \frac{1}{\sigma^2}
    \begin{pmatrix} f_{11} \, x x^\top & f_{12} \, x \\ f_{12} \, x^\top & f_{22} \end{pmatrix}

The three integrals are computed once for each distribution, by Gauss-Legendre quadrature on
panels 0.01 wide, and interpolated between the panels' ends with the integrand as the slope.

**The criteria.** The logarithm of the quantile of life at the use conditions is
:math:`\mu_{use} + z_p \sigma`, so its large-sample variance is :math:`c^\top M^{-1} c` with
:math:`M` the information of all the units and :math:`c = (1, 0, \ldots, 0, z_p)`.
``"quantile_variance"`` minimises the mean of that variance over the planning values;
``"d_optimal"`` maximises the mean of :math:`\ln \det M`.

**A plan that estimates every coefficient.** The smallest variance of the quantile can belong to a
plan with fewer settings than the model has coefficients, most often with two stresses or more.
Such a plan cannot be analysed with the model. The search therefore adds a small multiple
(:math:`10^{-4}`) of the D-criterion to the logarithm of the variance. Where several plans have
the smallest variance, that picks the one that estimates the coefficients best, and elsewhere it
changes the plan by an amount of that order.

**How good the plan is.** Both criteria are convex in the fraction of the units at each setting.
For any fractions :math:`w`, with :math:`\varphi(s)` the mean of
:math:`c^\top M^{-1} F(s) M^{-1} c` and :math:`V` the mean variance, no plan has a variance
below :math:`V^2 / \max_s \varphi(s)`; with :math:`d(s)` the mean of the trace of
:math:`M^{-1} F(s)` and :math:`p` coefficients, no plan has a mean :math:`\ln \det M` per unit
more than :math:`p \ln(\max_s d(s) / p)` above that of :math:`w` (Atwood 1969). The functions
report the plan's efficiency against the tighter of two such limits: from the best fractions the
search found, and from the plan's own.

The variance limit holds for any direction :math:`u` in place of :math:`M^{-1} c`: no plan has a
variance below :math:`(u^\top c)^2 / \max_s u^\top F(s) u` (Elfving 1952). :math:`M^{-1} c` is the
best direction only at the plan of least variance, which the search's small D term and its local
optima keep it from. The limit is also taken at the direction that is best over the candidate
settings, solved again with the settings where its gain is largest added (a cutting-plane step).
With one set of planning values that brings it close to the least variance. With a prior, one
direction serves every set of planning values, the best for the mean of their information; the
prior's own dual takes one for each set, so a wide prior's limit can stay loose. With one set of
planning values the largest gain of a direction is on an edge of the test region, and with a prior
the climbs from the lattice alone missed its top, so the climbs also start from the best points of
the edges.

References
----------
Atwood, C. L. (1969), "Optimal and efficient designs of experiments", *The Annals of Mathematical
Statistics* 40(5), 1570-1602.
Elfving, G. (1952), "Optimum allocation in linear regression theory", *The Annals of Mathematical
Statistics* 23(2), 255-262.
Meeker, W. Q. and Escobar, L. A. (1998), *Statistical Methods for Reliability Data*, Wiley.
Nelson, W. (1990), *Accelerated Testing: Statistical Models, Test Plans, and Data Analyses*,
Wiley.
"""

from __future__ import annotations

import functools
import itertools
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtri

from process_improve._linalg import one_blas_thread
from process_improve.experiments.designs_nonlinear import _is_number, _parameter_values

#: The Boltzmann constant in electronvolts per kelvin: 1.380649e-23 J/K over 1.602176634e-19 J/eV, both exact.
BOLTZMANN_EV = 8.617333262e-5

#: Each relationship of life to a stress: the function of the stress that log life is linear in, and its inverse.
RELATIONSHIPS: dict[str, tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]] = {
    "arrhenius": (
        lambda celsius: -1.0 / (BOLTZMANN_EV * (celsius + 273.15)),
        lambda value: -1.0 / (BOLTZMANN_EV * value) - 273.15,
    ),
    "inverse_power": (np.log, np.exp),
    "linear": (lambda stress: stress, lambda value: value),
}


@dataclass(frozen=True)
class _Standard:
    """The distribution of the standardised logarithm of life."""

    log_density: Callable[[np.ndarray], np.ndarray]
    #: The derivative of the log-density.
    score: Callable[[np.ndarray], np.ndarray]
    log_survival: Callable[[np.ndarray], np.ndarray]
    quantile: Callable[[float], float]


#: The distribution of life, by the distribution of the standardised logarithm of life.
LIFE_DISTRIBUTIONS: dict[str, _Standard] = {
    "weibull": _Standard(
        log_density=lambda z: z - np.exp(z),
        score=lambda z: 1.0 - np.exp(z),
        log_survival=lambda z: -np.exp(z),
        quantile=lambda p: math.log(-math.log1p(-p)),
    ),
    "lognormal": _Standard(
        log_density=lambda z: -0.5 * z * z - 0.5 * math.log(2.0 * math.pi),
        score=lambda z: -z,
        log_survival=lambda z: log_ndtr(-z),
        quantile=lambda p: float(ndtri(p)),
    ),
}

CRITERIA = ("quantile_variance", "d_optimal")

#: The standardised censoring times the integrals are tabulated between. Below the lowest, a unit fails with a
#: probability under 1e-16 and tells nothing; above the highest, every unit fails.
_LOWEST = -37.0
_HIGHEST = 8.0
#: The width of a quadrature panel, and the number of Gauss-Legendre nodes in it.
_PANEL = 0.01
_NODES = 8
#: The number of candidate levels of each stress, by the number of stresses; more stresses take the last.
_LEVELS = (401, 21, 9, 5)
#: The most stresses a plan takes.
_MAX_STRESSES = 4
#: The weight of the D-criterion in the search for the smallest variance of the quantile.
_ESTIMABLE = 1e-4
#: A setting is added while its gain is more than this above the optimum's; one holding a smaller fraction goes.
_CERTIFIED = 1e-7
_DROPPED = 1e-9
_MAX_ADDITIONS = 200
#: Settings within this fraction of every stress's range are one setting.
_SAME_SETTING = 1e-3
#: A move of one unit, or a change of the settings, must lower the loss by this much.
_GAIN = 1e-10
#: The most units the rounding moves. In a flat valley of the loss, a plan of 100,000 units moved one unit at a
#: time for 3,400 moves, which lowered the loss by 1.5e-6 in all.
_MAX_MOVES = 20
#: The gain is climbed from this many of the best candidate settings.
_N_PEAKS = 4
#: The gain is also climbed from the best of this many points along each edge of the test region (see ``_edge_tops``).
_EDGE_POINTS = 101
#: Elfving's direction is solved this many times, each over the settings before and the tops its gain reached.
_ELFVING_ROUNDS = 3
#: The most times the region's setting of largest gain joins the polished plan (see ``_refined``).
_MAX_REFINEMENTS = 10
#: A round of ``_refined`` starts only when the region's largest gain passes the plan's own by this much. Rounds
#: below it lowered the loss by at most 7e-6 and took up to 1.3 s; every round that mattered passed it by 1.2e-2.
_WORTH_A_ROUND = 1e-3
#: What a plan that cannot estimate every coefficient scores in the search, in place of infinity.
_SINGULAR = 1e8
#: The largest condition number of a scaled information matrix whose coefficients all count as estimable.
_MAX_CONDITION = 1e12
#: The standard normal quantile of the 95% two-sided confidence interval.
_Z_95 = float(ndtri(0.975))
_LARGEST_LOG = math.log(sys.float_info.max)  # beyond it, exp() overflows


def accelerated_life_test_plan(
    stresses: Mapping[str, Mapping[str, Any]],
    planning_values: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame,
    n_units: int,
    censoring_time: float,
    distribution: str = "weibull",
    criterion: str = "quantile_variance",
    quantile: float = 0.1,
) -> dict[str, Any]:
    r"""Choose the stress levels of an accelerated life test and the number of units at each.

    Parameters
    ----------
    stresses : mapping
        Each stress by name, as a mapping with four keys:

        - ``"relationship"``: ``"arrhenius"`` for a temperature in degrees Celsius, where life
          is proportional to :math:`\exp(E_a / (k T))` with :math:`T` in kelvin;
          ``"inverse_power"`` for a positive stress such as a voltage, where life is
          proportional to the stress to a negative power; ``"linear"`` where the logarithm of
          life falls in a straight line with the stress.
        - ``"use"``: the stress in use.
        - ``"low"`` and ``"high"``: the lowest and the highest level the test may use.
    planning_values : mapping or pandas.DataFrame
        What is expected of the units, by name. Each is a number, or a prior as
        :func:`~process_improve.experiments.nonlinear_design` takes it; a DataFrame with one
        column per name and one row per set of values is a prior too.

        - ``"life_at_use"``: the time by which 63.2% of the units fail at the use conditions
          for a Weibull life (its characteristic life), or 50% for a lognormal life (its
          median), in the units of ``censoring_time``.
        - ``"sigma"``: the scale of the logarithm of life. For a Weibull life it is 1 over the
          shape; for a lognormal life it is the standard deviation of the logarithm.
        - One entry per stress, by its name: the activation energy in electronvolts for
          ``"arrhenius"``; the power for ``"inverse_power"``; the fall in the natural logarithm
          of life per unit of stress for ``"linear"``.
    n_units : int
        The number of units to test.
    censoring_time : float
        The time the test stops. A unit that has not failed by then counts as a survivor.
    distribution : {"weibull", "lognormal"}, default "weibull"
        The distribution of life at one setting.
    criterion : {"quantile_variance", "d_optimal"}, default "quantile_variance"
        ``"quantile_variance"`` gives the smallest large-sample variance of the logarithm of
        the ``quantile`` of life at the use conditions. ``"d_optimal"`` gives the largest
        determinant of the information matrix, for the best joint estimate of all the
        coefficients. With a prior, each is its mean over the prior.
    quantile : float, default 0.1
        The fraction of the units that have failed by the life to estimate: 0.1 is the life
        that 90% of the units reach.

    Returns
    -------
    dict
        The keys of :func:`evaluate_life_test_plan`, and:

        ``"efficiency_lower_bound"``
            A lower bound on the plan's efficiency for the ``criterion``, against a plan that
            may place any fraction of the units at a setting. For ``"quantile_variance"`` the
            efficiency is the smallest variance over the plan's; for ``"d_optimal"`` it is the
            D-efficiency. A value of 1 says that no plan is better.

    Raises
    ------
    ValueError
        When an argument is not one of those above, or when too few units fail by the censoring
        time to estimate every coefficient.

    See Also
    --------
    evaluate_life_test_plan : The same figures for a plan of the caller's own.

    Notes
    -----
    The plan with the smallest variance often has few expected failures at its lowest level,
    and it cannot show that the relationship is wrong. Compare it with a plan that adds a
    middle level, using :func:`evaluate_life_test_plan`.

    Examples
    --------
    >>> from process_improve.experiments import accelerated_life_test_plan
    >>> result = accelerated_life_test_plan(
    ...     {"temperature": {"relationship": "arrhenius", "use": 50, "low": 60, "high": 120}},
    ...     {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7},
    ...     n_units=100,
    ...     censoring_time=5000,
    ... )
    >>> result["plan"].round(2)
       temperature  n_units  failure_probability  expected_failures
    0        95.57       70                 0.27              18.77
    1       120.00       30                 0.99              29.76
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {', '.join(map(repr, CRITERIA))}. Got {criterion!r}.")
    test = _life_test(stresses, planning_values, (censoring_time, distribution, quantile), ranges=True)
    if not _whole(n_units) or n_units < test.n_coefficients:
        raise ValueError(
            f"n_units must be a whole number of at least {test.n_coefficients}, the number of coefficients of the "
            f"model. Got {n_units!r}."
        )
    # The search does thousands of products of small matrices: BLAS threads waiting for each cost more than they
    # save, and under load a search of three stresses took five times as long.
    with one_blas_thread():
        polished = _best_fractions(test, criterion)
        refined = _refined(test, *polished, criterion)
        limit = _limit(test, *refined, criterion)
        # The rounding is a local search: from the refined fractions it can end at a worse plan than from the others.
        plans = [polished] if refined[0] is polished[0] else [polished, refined]
        coded, counts = min(
            (_whole_units(test, *plan, int(n_units), criterion) for plan in plans),
            key=lambda whole: -_plan_value(test, whole[0], whole[1] / n_units, criterion)[0],
        )
        order = np.lexsort(coded.T[::-1])
        coded, counts = coded[order], counts[order]
        summary = _summary(test, test.settings(coded), counts)
        precision = _estimable(test, test.settings(coded), counts)
        if criterion == "d_optimal":
            limit = min(limit, _limit(test, coded, counts / n_units, criterion))
            efficiency = math.exp((precision.log_determinant - limit) / test.n_coefficients)
        else:
            limit = max(limit, _limit(test, coded, counts / n_units, criterion))
            efficiency = limit / precision.variance
    return {**summary, "efficiency_lower_bound": float(min(efficiency, 1.0))}


def evaluate_life_test_plan(
    plan: pd.DataFrame,
    stresses: Mapping[str, Mapping[str, Any]],
    planning_values: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame,
    censoring_time: float,
    distribution: str = "weibull",
    quantile: float = 0.1,
) -> dict[str, Any]:
    """Give the expected failures and the precision of a life test plan.

    Parameters
    ----------
    plan : pandas.DataFrame
        One row per setting: a column for each stress, by its name, and ``"n_units"``, the
        number of units tested there.
    stresses : mapping
        Each stress by name, as a mapping with ``"relationship"`` and ``"use"``, as for
        :func:`accelerated_life_test_plan`. ``"low"`` and ``"high"`` are not needed.
    planning_values : mapping or pandas.DataFrame
        As for :func:`accelerated_life_test_plan`.
    censoring_time : float
        The time the test stops.
    distribution : {"weibull", "lognormal"}, default "weibull"
        The distribution of life at one setting.
    quantile : float, default 0.1
        The fraction of the units that have failed by the life to estimate.

    Returns
    -------
    dict
        ``"plan"``
            The settings, with ``"n_units"``, ``"failure_probability"`` (the probability that
            a unit there fails by the censoring time) and ``"expected_failures"``. With a
            prior, the last two are means over it.
        ``"quantile_standard_error"``
            The large-sample standard error of the natural logarithm of the quantile of life
            at the use conditions. With a prior, the square root of the mean variance.
        ``"precision_factor"``
            ``exp(1.96 * quantile_standard_error)``: the 95% confidence interval for the
            quantile runs from the estimate divided by this factor to the estimate multiplied
            by it.
        ``"log_determinant"``
            The natural logarithm of the determinant of the information matrix of all the
            units, for the logarithm of ``life_at_use``, each stress's coefficient and
            ``sigma``. With a prior, its mean.

    Raises
    ------
    ValueError
        When an argument is not one of those above, when the plan cannot estimate every
        coefficient of the model, or when it expects fewer failures than the model has
        coefficients.

    See Also
    --------
    accelerated_life_test_plan : The plan with the best precision.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import evaluate_life_test_plan
    >>> plan = pd.DataFrame({"temperature": [80, 100, 120], "n_units": [50, 30, 20]})
    >>> result = evaluate_life_test_plan(
    ...     plan,
    ...     {"temperature": {"relationship": "arrhenius", "use": 50}},
    ...     {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7},
    ...     censoring_time=5000,
    ... )
    >>> round(result["precision_factor"], 2)
    2.85
    """
    test = _life_test(stresses, planning_values, (censoring_time, distribution, quantile), ranges=False)
    columns = [*test.stresses, "n_units"]
    if not isinstance(plan, pd.DataFrame) or sorted(map(str, plan.columns)) != sorted(columns) or plan.empty:
        raise ValueError(f"plan must be a DataFrame with at least one row and the columns {', '.join(columns)}.")
    counts = plan["n_units"].to_numpy()
    if not all(_whole(count) for count in counts):
        raise ValueError("Every n_units of the plan must be a whole number of at least 1.")
    settings = np.column_stack(
        [
            _transformed(name, relationship, plan[name])
            for name, relationship in zip(test.stresses, test.relationships, strict=True)
        ]
    )
    summary = _summary(test, settings, counts.astype(float))
    # The caller's own levels, not their values after a trip through the relationship and back.
    summary["plan"][test.stresses] = plan[test.stresses].to_numpy(dtype=float)
    return summary


@dataclass(frozen=True)
class _LifeTest:
    """A life test: the stresses, the planning values and the censoring time."""

    stresses: list[str]
    relationships: list[str]
    #: The function of each stress at the use conditions, and at the ends of the test region.
    use: np.ndarray
    low: np.ndarray
    high: np.ndarray
    #: One row per set of planning values: the log of the life at use, each stress's coefficient, and sigma.
    values: np.ndarray
    log_censoring_time: float
    distribution: str
    quantile: float

    @property
    def n_coefficients(self) -> int:
        return len(self.stresses) + 2

    @property
    def contrast(self) -> np.ndarray:
        """Return the coefficients of the log-quantile at the use conditions, in the model's coefficients."""
        contrast = np.zeros(self.n_coefficients)
        contrast[0] = 1.0
        contrast[-1] = LIFE_DISTRIBUTIONS[self.distribution].quantile(self.quantile)
        return contrast

    def settings(self, coded: np.ndarray) -> np.ndarray:
        """Return the function of each stress at settings given as fractions of the test region."""
        return self.low + coded * (self.high - self.low)

    def censoring(self, settings: np.ndarray) -> np.ndarray:
        """Return the standardised censoring time at each setting, for each set of planning values."""
        location = self.values[:, 0] - (settings - self.use) @ self.values[:, 1:-1].T
        return (self.log_censoring_time - location) / self.values[:, -1]

    def units(self, settings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the two factors of one unit's information at each setting.

        The information is ``rows' @ elements @ rows``: ``rows`` (settings, 2, coefficients) holds the
        derivatives of the location and of sigma, and ``elements`` (settings, values, 2, 2) the information
        about the location and sigma.
        """
        rows = np.zeros((len(settings), 2, self.n_coefficients))
        rows[:, 0, 0] = 1.0
        rows[:, 0, 1:-1] = -(settings - self.use)
        rows[:, 1, -1] = 1.0
        f = _elements(self.censoring(settings), self.distribution) / self.values[:, -1, None] ** 2
        return rows, f[..., [[0, 1], [1, 2]]]


@dataclass(frozen=True)
class _Precision:
    """What a plan's information matrix gives, per unit, over the planning values."""

    inverse: np.ndarray
    #: The inverse times the quantile's coefficients.
    solved: np.ndarray
    #: The means over the planning values.
    log_determinant: float
    variance: float

    def loss(self, criterion: str) -> float:
        """Return what the search lowers."""
        d_loss = -self.log_determinant / self.inverse.shape[-1]
        return d_loss if criterion == "d_optimal" else math.log(self.variance) + _ESTIMABLE * d_loss

    def gain_weights(self, criterion: str, estimable: float = _ESTIMABLE) -> tuple[np.ndarray, float]:
        """Return the matrices whose trace with a unit's information is its gain, and the plan's own gain.

        The gain of a setting is minus the derivative of the loss with respect to the fraction of the units
        there. The fractions are the best when no setting has a gain above the plan's own.
        """
        d_weights = self.inverse / self.inverse.shape[-1]
        if criterion == "d_optimal":
            return d_weights, 1.0
        quantile_weights = np.einsum("qi,qj->qij", self.solved, self.solved) / self.variance
        return quantile_weights + estimable * d_weights, 1.0 + estimable


def _whole(value: object) -> bool:
    return _is_number(value) and float(value) % 1 == 0 and float(value) >= 1  # type: ignore[arg-type]


def _transformed(name: str, relationship: str, values: object) -> np.ndarray:
    """Return the function of a stress that log life is linear in, refusing a value it is not defined for."""
    stress = np.asarray(values, dtype=float)
    lowest = {"arrhenius": -273.15, "inverse_power": 0.0}.get(relationship, -math.inf)
    bad = np.atleast_1d(stress)[~(np.isfinite(np.atleast_1d(stress)) & (np.atleast_1d(stress) > lowest))]
    if bad.size:
        needs = {"arrhenius": "a temperature above -273.15 degrees Celsius", "inverse_power": "a positive number"}
        raise ValueError(
            f"Every value of {name!r} must be {needs.get(relationship, 'a finite number')} for the "
            f"{relationship!r} relationship. Got {bad[:5].tolist()}."  # the first few, not a column of thousands
        )
    return RELATIONSHIPS[relationship][0](stress)


def _life_test(
    stresses: Mapping[str, Mapping[str, Any]],
    planning_values: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame,
    test: tuple[float, str, float],
    *,
    ranges: bool,
) -> _LifeTest:
    """Check the arguments the two functions share, and return the life test they describe."""
    censoring_time, distribution, quantile = test
    if distribution not in LIFE_DISTRIBUTIONS:
        raise ValueError(
            f"distribution must be one of {', '.join(map(repr, LIFE_DISTRIBUTIONS))}. Got {distribution!r}."
        )
    if not _is_number(censoring_time) or censoring_time <= 0:
        raise ValueError(f"censoring_time must be a positive number. Got {censoring_time!r}.")
    if not _is_number(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be a number between 0 and 1. Got {quantile!r}.")
    names, relationships, at = _stresses(stresses, ("use", "low", "high") if ranges else ("use",), ranges=ranges)
    return _LifeTest(
        stresses=names,
        relationships=relationships,
        use=at[:, 0],
        low=at[:, 1] if ranges else at[:, 0],
        high=at[:, 2] if ranges else at[:, 0],
        values=_planning_values(planning_values, names),
        log_censoring_time=math.log(censoring_time),
        distribution=distribution,
        quantile=float(quantile),
    )


def _stresses(
    stresses: Mapping[str, Mapping[str, Any]], keys: tuple[str, ...], *, ranges: bool = False
) -> tuple[list[str], list[str], np.ndarray]:
    """Check the stresses, and return their names, their relationships and the function of each at ``keys``."""
    if not isinstance(stresses, Mapping) or not 1 <= len(stresses) <= _MAX_STRESSES:
        raise ValueError(f"stresses is a mapping of 1 to {_MAX_STRESSES} stresses, each by its name.")
    reserved = {
        "life_at_use",
        "log_life_at_use",
        "sigma",
        "n_units",
        "failure_probability",
        "expected_failures",
    } & set(stresses)
    if reserved:
        raise ValueError(f"A stress cannot be named {min(reserved)!r}. Give it another name.")
    names = [str(name) for name in stresses]
    relationships, levels = [], []
    for name, stress in stresses.items():
        if not isinstance(stress, Mapping) or stress.get("relationship") not in RELATIONSHIPS:
            raise ValueError(
                f"The stress {name!r} needs a 'relationship', one of {', '.join(map(repr, RELATIONSHIPS))}. "
                f"Got {stress!r}."
            )
        if not all(_is_number(stress.get(key)) for key in keys):
            raise ValueError(f"The stress {name!r} needs a number for each of {', '.join(keys)}. Got {dict(stress)!r}.")
        if ranges and not stress["low"] < stress["high"]:
            raise ValueError(f"The stress {name!r} needs 'low' below 'high'. Got {dict(stress)!r}.")
        relationships.append(stress["relationship"])
        levels.append(_transformed(str(name), stress["relationship"], [stress[key] for key in keys]))
    return names, relationships, np.array(levels)


def _planning_values(
    planning_values: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame, stresses: list[str]
) -> np.ndarray:
    """Return one row per set of planning values: the log of the life at use, the coefficients, and sigma."""
    wanted = ["life_at_use", *stresses, "sigma"]
    given = [str(name) for name in (planning_values.columns if isinstance(planning_values, pd.DataFrame) else [])]
    if isinstance(planning_values, Mapping):
        given = [str(name) for name in planning_values]
    if sorted(given) != sorted(wanted):
        raise ValueError(
            f"planning_values needs exactly these names: {', '.join(wanted)}. Got {', '.join(given) or 'none'}."
        )
    names, values = _parameter_values(planning_values)
    values = values[:, [names.index(name) for name in wanted]]
    for name, column in (("life_at_use", values[:, 0]), ("sigma", values[:, -1])):
        if (column <= 0).any():
            raise ValueError(
                f"life_at_use and sigma must be positive for every set of planning values; {name} goes down to "
                f"{column.min():.3g}. A normal prior can give a value below 0, and a uniform one does when its low is "
                "not above 0."
            )
    values[:, 0] = np.log(values[:, 0])
    return values


def _score_products(z: np.ndarray, standard: _Standard) -> np.ndarray:
    """Return the density times the three products of the derivatives of a failure's log-likelihood."""
    location = standard.score(z)
    scale = 1.0 + z * location
    return np.exp(standard.log_density(z))[..., None] * np.stack(
        [location * location, location * scale, scale * scale], axis=-1
    )


@functools.cache
def _failure_integrals(distribution: str) -> CubicHermiteSpline:
    """Tabulate the integrals of :func:`_score_products` from far below up to each standardised time."""
    standard = LIFE_DISTRIBUTIONS[distribution]
    edges = np.linspace(_LOWEST, _HIGHEST, round((_HIGHEST - _LOWEST) / _PANEL) + 1)
    nodes, weights = np.polynomial.legendre.leggauss(_NODES)
    inside = edges[:-1, None] + 0.5 * _PANEL * (nodes + 1.0)
    panels = 0.5 * _PANEL * np.einsum("enk,n->ek", _score_products(inside, standard), weights)
    return CubicHermiteSpline(
        edges, np.vstack([np.zeros(3), np.cumsum(panels, axis=0)]), _score_products(edges, standard)
    )


def _elements(censoring: np.ndarray, distribution: str) -> np.ndarray:
    """Return ``f11``, ``f12`` and ``f22`` of one unit, on the last axis, at each standardised censoring time."""
    standard = LIFE_DISTRIBUTIONS[distribution]
    zeta = np.clip(censoring, _LOWEST, _HIGHEST)
    survivor = np.exp(2.0 * standard.log_density(zeta) - standard.log_survival(zeta))
    return _failure_integrals(distribution)(zeta) + survivor[..., None] * np.stack(
        [np.ones_like(zeta), zeta, zeta * zeta], axis=-1
    )


def _element_slopes(censoring: np.ndarray, distribution: str) -> np.ndarray:
    """Return the derivative of :func:`_elements` in the standardised censoring time; 0 outside the table."""
    standard = LIFE_DISTRIBUTIONS[distribution]
    zeta = np.clip(censoring, _LOWEST, _HIGHEST)
    survivor = np.exp(2.0 * standard.log_density(zeta) - standard.log_survival(zeta))
    hazard = np.exp(standard.log_density(zeta) - standard.log_survival(zeta))
    powers = np.stack([np.ones_like(zeta), zeta, zeta * zeta], axis=-1)
    slopes = (
        _failure_integrals(distribution)(zeta, 1)
        + (survivor * (2.0 * standard.score(zeta) + hazard))[..., None] * powers
        + survivor[..., None] * np.stack([np.zeros_like(zeta), np.ones_like(zeta), 2.0 * zeta], axis=-1)
    )
    return np.where(((censoring > _LOWEST) & (censoring < _HIGHEST))[..., None], slopes, 0.0)


def _information(units: tuple[np.ndarray, np.ndarray], fractions: np.ndarray) -> np.ndarray:
    """Return the information of the fractions of the units, one matrix for each set of planning values."""
    rows, elements = units
    return np.einsum("nap,nqab,nbr->qpr", rows, fractions[:, None, None, None] * elements, rows)


def _precision(test: _LifeTest, settings: np.ndarray, fractions: np.ndarray) -> _Precision | None:
    """Return the precision of the fractions of the units at the settings, or None if a coefficient is lost."""
    return _precision_of(_information(test.units(settings), fractions), test)


def _precision_of(information: np.ndarray, test: _LifeTest) -> _Precision | None:
    scale = np.sqrt(np.einsum("qii->qi", information))
    both = scale[:, :, None] * scale[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = information / both
    if not np.isfinite(scaled).all() or np.linalg.cond(scaled).max() > _MAX_CONDITION:
        return None
    # The coefficients differ in size by orders of magnitude, so the matrix is inverted with a unit diagonal.
    inverse = np.linalg.inv(scaled) / both
    solved = inverse @ test.contrast
    return _Precision(
        inverse=inverse,
        solved=solved,
        log_determinant=float((np.linalg.slogdet(scaled)[1] + 2.0 * np.log(scale).sum(axis=1)).mean()),
        variance=float((solved @ test.contrast).mean()),
    )


def _gains(units: tuple[np.ndarray, np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Return the gain of a unit at each setting: the mean trace of ``weights`` with its information."""
    rows, elements = units
    # The sum over the planning values first, as one matrix product: einsum's own search for the best order of
    # the sums costs 20 times the product at one setting.
    combined = np.tensordot(elements, weights, axes=(1, 0))
    return np.einsum("nap,nabpr,nbr->n", rows, combined, rows) / elements.shape[1]


def _gain_slopes(
    test: _LifeTest, settings: np.ndarray, units: tuple[np.ndarray, np.ndarray], weights: np.ndarray
) -> np.ndarray:
    """Return the derivative of the gain of a unit at each setting (:func:`_gains`) in each coded stress.

    A stress moves the gain through the row of the location, which holds minus the stress, and through the
    standardised censoring time, which moves by the stress's coefficient over sigma.
    """
    rows, elements = units
    sigma = test.values[:, -1]
    slopes = (_element_slopes(test.censoring(settings), test.distribution) / sigma[:, None] ** 2)[..., [[0, 1], [1, 2]]]
    weighted = np.einsum("qpr,nbr->nqbp", weights, rows)
    by_rows = -2.0 * np.einsum("nqb,nqbj->nj", elements[:, :, 0, :], weighted[..., 1:-1])
    by_time = np.einsum("nap,nqbp,nqab,qj->nj", rows, weighted, slopes, test.values[:, 1:-1] / sigma[:, None])
    return (by_rows + by_time) / elements.shape[1] * (test.high - test.low)


def _plan_value(
    test: _LifeTest, coded: np.ndarray, fractions: np.ndarray, criterion: str
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return minus the loss of a plan, and its derivatives in the coded settings and in the fractions."""
    settings = test.settings(coded)
    units = test.units(settings)
    precision = _precision_of(_information(units, fractions), test)
    if precision is None:
        return -math.inf, np.zeros_like(coded), np.zeros_like(fractions)
    weights = precision.gain_weights(criterion)[0]
    gains = _gains(units, weights)
    return -precision.loss(criterion), fractions[:, None] * _gain_slopes(test, settings, units, weights), gains


def _climbed(function: Callable[[np.ndarray], tuple[float, np.ndarray]], start: np.ndarray) -> tuple[float, np.ndarray]:
    """Raise ``function``, which also gives its derivative, from ``start`` inside the unit cube; return its top."""
    begun = function(start)[0]
    if not math.isfinite(begun):
        return -math.inf, start

    def lowered(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, slope = function(flat.reshape(start.shape))
        # A plan that loses a coefficient counts as a very poor one, so that the line search steps back from it.
        # So does one whose information is so poorly conditioned that its slopes overflow.
        if value > -_SINGULAR and np.isfinite(slope).all():
            return -value, -slope.ravel()
        return _SINGULAR, np.zeros(start.size)

    result = minimize(
        lowered,
        start.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * start.size,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500},
    )
    if -float(result.fun) <= begun:  # a climb that found nothing better keeps its start
        return begun, start
    return -float(result.fun), result.x.reshape(start.shape)


def _candidates(n_stresses: int) -> np.ndarray:
    """Return the settings the fractions are first chosen over, as fractions of the test region."""
    axis = np.linspace(0.0, 1.0, _LEVELS[min(n_stresses, len(_LEVELS)) - 1])
    return np.array(list(itertools.product(axis, repeat=n_stresses)))


def _loss_and_slope(
    fractions: np.ndarray, test: _LifeTest, units: tuple[np.ndarray, np.ndarray], criterion: str
) -> tuple[float, np.ndarray]:
    """Return the loss of the fractions of the units at a few settings, and its derivative in each fraction."""
    rows, elements = units
    information = np.einsum("nap,nqab,nbr->qpr", rows, fractions[:, None, None, None] * elements, rows)
    precision = _precision_of(information, test) if (fractions >= 0).all() else None
    if precision is None:
        # A plan that loses a coefficient counts as a very poor one, so that the search steps back from it.
        return _SINGULAR, np.zeros_like(fractions)
    return precision.loss(criterion), -_gains(units, precision.gain_weights(criterion)[0])


def _reweighted(test: _LifeTest, units: tuple[np.ndarray, np.ndarray], start: np.ndarray, criterion: str) -> np.ndarray:
    """Return the best fractions of the units at a few settings, which is a small convex problem."""
    result = minimize(
        _loss_and_slope,
        start,
        args=(test, units, criterion),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(start),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": np.ones_like}],
        # SLSQP stops only once the fractions add up to 1 within ftol, and the rounding of a sum of 27 fractions
        # can pass 1e-15: so a tighter ftol ran most searches of three stresses to maxiter.
        options={"ftol": 1e-12, "maxiter": 500},
    )
    fractions = np.clip(result.x, 0.0, None) / np.clip(result.x, 0.0, None).sum()
    improved = (
        _loss_and_slope(fractions, test, units, criterion)[0] <= _loss_and_slope(start, test, units, criterion)[0]
    )
    return fractions if improved else start


def _best_fractions(test: _LifeTest, criterion: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the settings, as fractions of the test region, and the fractions of the units that are best.

    The fractions are chosen over a lattice of candidate settings: a candidate joins while its gain is above
    the plan's own, and the fractions are chosen again. The settings then move off the lattice.
    """
    candidates = _candidates(len(test.stresses))
    rows, elements = test.units(test.settings(candidates))
    support = np.flatnonzero(np.isin(candidates, (0.0, 0.5, 1.0)).all(axis=1))
    fractions = np.full(len(support), 1.0 / len(support))
    if _precision(test, test.settings(candidates[support]), fractions) is None:
        raise ValueError(
            "The test region cannot estimate every coefficient of the model with these planning values: too few "
            "units fail by the censoring time over most of it. Raise a stress's 'high', lengthen censoring_time, "
            "or check the planning values."
        )
    for _ in range(_MAX_ADDITIONS):
        fractions = _reweighted(test, (rows[support], elements[support]), fractions, criterion)
        # The candidates are further apart than _SAME_SETTING, so none is joined: some are only left out.
        kept = np.sort(_joined(test, candidates[support], fractions)[0])
        support, fractions = support[kept], fractions[kept] / fractions[kept].sum()
        weights, own = _estimable(test, test.settings(candidates[support]), fractions).gain_weights(criterion)
        gains = _gains((rows, elements), weights)
        best = int(np.argmax(gains))
        if gains[best] <= own + _CERTIFIED or best in support:
            break
        new = 1.0 / (len(support) + 1)
        support, fractions = np.append(support, best), np.append(fractions * (1.0 - new), new)
    return _polished(test, candidates[support], fractions, criterion)


def _refined(
    test: _LifeTest, coded: np.ndarray, fractions: np.ndarray, criterion: str
) -> tuple[np.ndarray, np.ndarray]:
    """Add the region's setting of largest gain to the plan and polish it again, while that lowers the loss.

    The polish climbs to the nearest top: for planning values one part in 1e12 apart, it stopped at plans whose
    variance differed by 20% (#1554). A setting whose gain is above the plan's own lowers the loss when it joins,
    as on the lattice, but here it is the best over the whole region. It can be a setting the plan already has,
    which the polish left almost no units: the fractions chosen again give it its due.
    """
    value = _plan_value(test, coded, fractions, criterion)[0]
    for _ in range(_MAX_REFINEMENTS):
        weights, own = _estimable(test, test.settings(coded), fractions).gain_weights(criterion)
        largest, tops = _largest_gain(test, weights, coded, _N_PEAKS)
        if largest <= own + _WORTH_A_ROUND:
            break
        # The largest gain is a climb's top: each climb starts at a setting and keeps it when it finds no better.
        top = tops[np.argmax(_gains(test.units(test.settings(tops)), weights))]
        new = 1.0 / (len(fractions) + 1)
        trial = np.vstack([coded, top]), np.append(fractions * (1.0 - new), new)
        trial = trial[0], _reweighted(test, test.units(test.settings(trial[0])), trial[1], criterion)
        trial = _polished(test, *trial, criterion)
        trial_value = _plan_value(test, *trial, criterion)[0]
        if not trial_value > value + _GAIN:
            break
        (coded, fractions), value = trial, trial_value
    return coded, fractions


def _polished(
    test: _LifeTest, coded: np.ndarray, fractions: np.ndarray, criterion: str
) -> tuple[np.ndarray, np.ndarray]:
    """Move the settings and the fractions together to a lower loss, and join the settings that meet."""

    def negative_loss(flat: np.ndarray) -> tuple[float, np.ndarray]:
        at, weights = flat[: coded.size].reshape(coded.shape), flat[coded.size :]
        total = weights.sum()
        if not total > 0:
            return -math.inf, np.zeros_like(flat)
        value, by_setting, gains = _plan_value(test, at, weights / total, criterion)
        # The fractions are the weights over their total, so a weight moves every fraction.
        return value, np.concatenate([by_setting.ravel(), (gains - gains @ weights / total) / total])

    flat = _climbed(negative_loss, np.concatenate([coded.ravel(), fractions / fractions.max()]))[1]
    at = flat[: coded.size].reshape(coded.shape)
    kept, fractions, at = _joined(test, at, flat[coded.size :] / flat[coded.size :].sum())
    return at[kept], fractions


def _joined(test: _LifeTest, coded: np.ndarray, fractions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the settings to keep, by index, their fractions, and the settings, joining those that are the same.

    A setting that holds no units is left out. A setting that the model needs to estimate every coefficient is
    kept apart: when the criterion hardly depends on a coefficient, the search can leave the one setting that
    estimates it almost no units, or move it next to another setting. A setting left out is kept apart before one
    that was joined, and a joined one farther from the setting it joined first. A joined setting kept apart moves,
    in the stress where it differs most from that setting, to the far end of the stress's range: next to it, the
    coefficient is estimable in name only.
    """
    coded = coded.copy()
    apart: set[int] = set()
    while True:
        kept: list[int] = []
        totals: list[float] = []
        lost: dict[int, float] = {}  # joined or left out, and how far from the setting it joined
        for index in map(int, np.argsort(-fractions)):
            gaps = [float(np.abs(coded[index] - coded[other]).max()) for other in kept]
            near = [j for j, gap in enumerate(gaps) if gap < _SAME_SETTING]
            if near and index not in apart:
                totals[near[0]] += fractions[index]
                lost[index] = gaps[near[0]]
            elif fractions[index] > _DROPPED or index in apart:
                kept.append(index)
                totals.append(float(fractions[index]))
            else:
                lost[index] = math.inf
        joined = np.array(totals) / sum(totals)
        if not lost or _precision(test, test.settings(coded[kept]), joined) is not None:
            return np.array(kept), joined, coded
        index = max(lost, key=lost.__getitem__)
        if math.isfinite(lost[index]):
            partner = min(kept, key=lambda other: np.abs(coded[index] - coded[other]).max())
            stress = int(np.argmax(np.abs(coded[index] - coded[partner])))
            coded[index, stress] = 1.0 if coded[partner, stress] < 0.5 else 0.0
        apart.add(index)


def _estimable(test: _LifeTest, settings: np.ndarray, counts: np.ndarray) -> _Precision:
    """Return the precision of a plan, per unit, refusing one that cannot estimate every coefficient."""
    precision = _precision(test, settings, counts / counts.sum())
    if precision is None:
        raise ValueError(
            f"The plan cannot estimate every coefficient of the model. It needs at least {len(test.stresses) + 1} "
            "settings that do not lie on one line or plane, with failures expected at them:\n"
            f"{_plan(test, settings, counts).to_string()}"
        )
    return precision


def _limit(test: _LifeTest, coded: np.ndarray, fractions: np.ndarray, criterion: str) -> float:
    """Return a limit that no plan passes, from the gain of the best setting for these fractions.

    For ``"quantile_variance"`` it is a lower limit on the mean variance of one unit's worth of information;
    for ``"d_optimal"`` it is an upper limit on the mean log-determinant per unit.
    """
    precision = _estimable(test, test.settings(coded), fractions)
    weights, _ = precision.gain_weights(criterion, estimable=0.0)
    largest, peaks = _largest_gain(test, weights, coded, _N_PEAKS)
    largest = max(largest, 1.0)
    if criterion == "d_optimal":
        # Atwood's limit: the plan's matrices scaled by the largest gain (the logarithm is below largest - 1).
        return precision.log_determinant + test.n_coefficients * math.log(largest)
    limit = precision.variance / largest
    # The direction is best over the settings it is solved on; the region's tops its gain reaches are added to them,
    # so that each round's direction is nearer the one best over the whole region (a cutting-plane step).
    settings = np.vstack([_candidates(len(test.stresses)), peaks])
    # shortcut: a prior takes one direction for all its sets of planning values, where its dual takes one for each
    # (a variable for each coefficient of each set); upgrade when a wide prior's limit is found loose.
    start = precision.solved.mean(axis=0) / precision.variance
    for _ in range(_ELFVING_ROUNDS):
        direction = _elfving_direction(test, settings, start)
        if direction is None:
            break
        weights = np.broadcast_to(np.outer(direction, direction), (len(test.values), len(direction), len(direction)))
        largest, tops = _largest_gain(test, weights, np.vstack([peaks, coded]), _N_PEAKS)
        limit = max(limit, float(direction @ test.contrast) ** 2 / largest)
        settings, start = np.vstack([settings, tops]), direction
    return limit


def _elfving_direction(test: _LifeTest, coded: np.ndarray, start: np.ndarray) -> np.ndarray | None:
    """Return the direction ``u`` with ``u'c = 1`` whose largest gain ``u'F(s)u`` over the settings is least.

    It is Elfving's dual of the plan of least variance over these settings, solved as the smallest ``t`` with
    ``u'F(s)u <= t`` at each. With a prior, ``F(s)`` is the mean over the planning values: one direction for
    them all is a special case of the prior's dual, which takes one for each set. The coefficients differ in size
    by orders of magnitude, so ``u`` is solved for in units scaled by the information's diagonal. ``None`` when
    the solver gives no direction.
    """
    rows, elements = test.units(test.settings(coded))
    information = np.einsum("nap,nab,nbr->npr", rows, elements.mean(axis=1), rows)
    scale = np.sqrt(np.einsum("npp->p", information))
    scaled = information / scale[:, None] / scale[None, :]
    contrast = test.contrast / scale

    def gains(flat: np.ndarray) -> np.ndarray:
        return np.einsum("p,npr,r->n", flat[:-1], scaled, flat[:-1])

    start = start * scale
    result = minimize(
        lambda flat: flat[-1],
        np.append(start, gains(np.append(start, 0.0)).max()),
        jac=lambda _: np.append(np.zeros(len(contrast)), 1.0),
        constraints=[
            {
                "type": "ineq",
                "fun": lambda flat: flat[-1] - gains(flat),
                "jac": lambda flat: np.column_stack(
                    [-2.0 * np.einsum("npr,r->np", scaled, flat[:-1]), np.ones(len(scaled))]
                ),
            },
            {"type": "eq", "fun": lambda flat: [contrast @ flat[:-1] - 1.0], "jac": lambda _: [[*contrast, 0.0]]},
        ],
        method="SLSQP",
        options={"maxiter": 200, "ftol": 1e-12},
    )
    direction = result.x[:-1] / scale
    # Any direction gives a limit, so one the solver stopped short with still serves; a lost one does not.
    return direction if np.isfinite(direction).all() and direction @ test.contrast != 0 else None


def _largest_gain(test: _LifeTest, weights: np.ndarray, starts: np.ndarray, n_peaks: int) -> tuple[float, np.ndarray]:
    """Return the largest gain of a unit over the test region, and the tops the climbs reached.

    The gain is climbed from *starts*, from the *n_peaks* candidate settings with the largest gain, and from the
    *n_peaks* edges' best points (:func:`_edge_tops`). The top is on an edge with one set of planning values and a
    weight of rank one; with a prior the climbs from the lattice alone missed it by up to 3.4% (#1554).
    """

    def gain(at: np.ndarray) -> tuple[float, np.ndarray]:
        settings = test.settings(np.atleast_2d(at))
        units = test.units(settings)
        return float(_gains(units, weights)[0]), _gain_slopes(test, settings, units, weights)[0]

    candidates = _candidates(len(test.stresses))
    on_lattice = _gains(test.units(test.settings(candidates)), weights)
    starts = np.vstack([starts, _edge_tops(test, weights)[:n_peaks]])
    climbs = [_climbed(gain, start) for start in np.vstack([candidates[np.argsort(on_lattice)[-n_peaks:]], starts])]
    return max(float(on_lattice.max()), *(top for top, _ in climbs)), np.array([at for _, at in climbs])


def _edge_tops(test: _LifeTest, weights: np.ndarray) -> np.ndarray:
    """Return the setting of the largest gain on each edge of the region, of ``_EDGE_POINTS`` on it, largest first.

    With one set of planning values and a weight ``u u'``, a unit's gain depends on its setting only through
    ``u'x(s)`` and the standardised censoring time, both linear in the setting, and is convex in the first at a
    fixed second. Its top over the region is then on an edge. In a region of equal stresses the gain has two peaks
    on each edge, and the climbs from the lattice missed the top by up to 2.5% (#1554).
    """
    n_stresses = len(test.stresses)
    along = np.linspace(0.0, 1.0, _EDGE_POINTS)
    edges = []
    for free in range(n_stresses):
        for corner in itertools.product((0.0, 1.0), repeat=n_stresses - 1):
            edge = np.repeat(np.insert(np.array(corner), free, 0.0)[None], _EDGE_POINTS, axis=0)
            edge[:, free] = along
            edges.append(edge)
    points = np.vstack(edges)
    gains = _gains(test.units(test.settings(points)), weights).reshape(len(edges), _EDGE_POINTS)
    tops = points.reshape(len(edges), _EDGE_POINTS, n_stresses)[np.arange(len(edges)), gains.argmax(axis=1)]
    return tops[np.argsort(-gains.max(axis=1), kind="stable")]


def _whole_units(
    test: _LifeTest, coded: np.ndarray, fractions: np.ndarray, n_units: int, criterion: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the settings and the whole number of units at each, from the best fractions.

    Each setting starts with one unit and the rest are divided by largest remainders. Then one unit at a time
    moves between two settings, and the settings move, while that lowers the loss, for at most ``_MAX_MOVES``
    moves. Settings that have moved to the same place are joined.
    """
    order = np.argsort(-fractions)[:n_units]
    coded, fractions = coded[order], fractions[order] / fractions[order].sum()
    spare = n_units - len(coded)
    counts = 1 + np.floor(fractions * spare).astype(int)
    counts[np.argsort(counts - 1 - fractions * spare)[: n_units - counts.sum()]] += 1

    def negative_loss(at: np.ndarray, units: np.ndarray) -> tuple[float, np.ndarray]:
        value, by_setting, _ = _plan_value(test, at, units / n_units, criterion)
        return value, by_setting

    def loss(at: np.ndarray, units: np.ndarray) -> float:
        return -negative_loss(at, units)[0]

    for _ in range(_MAX_MOVES):
        coded = _climbed(functools.partial(negative_loss, units=counts.copy()), coded)[1]
        moves: list[tuple[float, int, int]] = []
        for giver, taker in itertools.permutations(range(len(counts)), 2):
            if counts[giver]:
                trial = counts.copy()
                trial[giver] -= 1
                trial[taker] += 1
                moves.append((loss(coded, trial), giver, taker))
        after, giver, taker = min(moves, default=(math.inf, 0, 0))
        if not after < loss(coded, counts) - _GAIN:
            break
        counts[giver] -= 1
        counts[taker] += 1
    kept, fractions, coded = _joined(test, coded, counts / n_units)
    return coded[kept], np.rint(fractions * n_units).astype(int)


def _plan(test: _LifeTest, settings: np.ndarray, counts: np.ndarray) -> pd.DataFrame:
    """Return the plan in the stresses' own units, with the expected failures at each setting."""
    standard = LIFE_DISTRIBUTIONS[test.distribution]
    # A censoring time far past the life overflows the Weibull's exp(z) to inf, which gives a failure
    # probability of exactly 1: the right value, so the overflow is not a warning to pass on. Subtracted from
    # 0.0, a probability that underflows is 0 and not -0.0.
    with np.errstate(over="ignore"):
        failing = (0.0 - np.expm1(standard.log_survival(test.censoring(settings)))).mean(axis=1)
    plan = pd.DataFrame(
        {
            name: RELATIONSHIPS[relationship][1](settings[:, index])
            for index, (name, relationship) in enumerate(zip(test.stresses, test.relationships, strict=True))
        }
    )
    plan["n_units"] = counts.astype(int)
    plan["failure_probability"] = failing
    plan["expected_failures"] = failing * counts
    return plan


def _summary(test: _LifeTest, settings: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    """Return the plan and its precision."""
    n_units = float(counts.sum())
    precision = _estimable(test, settings, counts)
    plan = _plan(test, settings, counts)
    if plan["expected_failures"].sum() < test.n_coefficients:
        raise ValueError(
            f"The plan expects {plan['expected_failures'].sum():.3g} failures by the censoring time, fewer than "
            f"the {test.n_coefficients} coefficients of the model. Test more units, raise the stress or lengthen "
            f"censoring_time:\n{plan.to_string()}"
        )
    standard_error = math.sqrt(precision.variance / n_units)
    if _Z_95 * standard_error > _LARGEST_LOG:
        raise ValueError(
            "The plan cannot estimate the life in use: the 95% interval of its quantile spans more than the largest "
            "number a float holds. Test over a wider range of stress, or nearer use."
        )
    return {
        "plan": plan,
        "quantile_standard_error": standard_error,
        "precision_factor": math.exp(_Z_95 * standard_error),
        "log_determinant": precision.log_determinant + test.n_coefficients * math.log(n_units),
    }
