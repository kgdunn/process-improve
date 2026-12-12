# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Optimal designs for a model that is nonlinear in its parameters.

For a model such as a rate law, a dose-response curve or a logistic model for a pass/fail
response, how much a run tells about the parameters depends on the parameters themselves. The
runs that are best for one set of parameter values are poor for another, so a design needs a
statement of what is known about the parameters before the first run.

:func:`nonlinear_design` takes that statement as a prior for each parameter and chooses the runs
that maximise the *expected log-determinant* of the information matrix, the Bayesian D-criterion
of Chaloner and Verdinelli (1995). A prior that is one number per parameter gives the locally
D-optimal design for those values. Once runs are made, :func:`fit_nonlinear` fits the model to
them, and its estimates with their uncertainty are the prior for the runs that are added.

**The information of one run.** With mean :math:`\mu(x, \theta)` and variance function
:math:`v(\mu)`, a run at :math:`x` adds

.. math::

    \frac{1}{v(\mu)} \frac{\partial \mu}{\partial \theta} \frac{\partial \mu}{\partial \theta}^{\mathsf T}

to the information matrix: :math:`v = 1` for a normal response with constant variance (the
variance multiplies every design's determinant alike, so it does not change the design),
:math:`v = \mu (1 - \mu)` for a binomial response and :math:`v = \mu` for a Poisson response.
The derivatives are complex-step derivatives, exact to rounding; a model that does not take
complex numbers gets central differences.

**How good the design is.** The criterion is concave in the fraction of the runs placed at each
point, so the general equivalence theorem bounds how far any design is from the best one. With
:math:`d(x) = \mathrm{E}_\theta[g^{\mathsf T} M(\theta)^{-1} g]`, where :math:`g` is the
derivative divided by :math:`\sqrt{v}` and :math:`M` the information of all the runs, no
:math:`n` runs have an expected log-determinant more than :math:`n (\max_x d(x) - \bar d)` above
that of the chosen runs, with :math:`\bar d` the mean of :math:`d` over them. The same holds
from any other division of the runs over any settings, and the function takes the smallest of
three such limits: from the runs as they are, from fractions re-weighted towards the best ones on
the same settings, and from fractions spread over those settings, the region's corners and a random
sample of it, which a wide prior needs. It reports the result as a D-efficiency.

References
----------
Atkinson, A. C., Donev, A. N. and Tobias, R. D. (2007), *Optimum Experimental Designs, with SAS*,
Oxford University Press.
Bates, D. M. and Watts, D. G. (1988), *Nonlinear Regression Analysis and Its Applications*, Wiley.
Chaloner, K. and Verdinelli, I. (1995), "Bayesian experimental design: a review", *Statistical
Science* 10(3), 273-304.
"""

from __future__ import annotations

import ast
import contextlib
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri, xlogy
from scipy.stats import qmc

from process_improve._random import check_random_state
from process_improve.experiments._expression_text import MAX_EXPRESSION_LENGTH
from process_improve.experiments.designs_constrained import (
    _FUNCTIONS,
    _compile,
    _shown,
    factor_lookup,
    parse_constraint,
)
from process_improve.experiments.factor import Constraint, Factor, FactorType, as_constraints

#: The variance of each response as a function of its mean.
RESPONSES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "normal": np.ones_like,
    "binomial": lambda mean: mean * (1.0 - mean),
    "poisson": lambda mean: mean,
}

#: The quantile function of each prior, as a function of its two numbers and a probability.
DISTRIBUTIONS: dict[str, tuple[tuple[str, str], Callable[[float, float, np.ndarray], np.ndarray]]] = {
    "normal": (("mean", "sd"), lambda mean, sd, u: mean + sd * ndtri(u)),
    "lognormal": (("median", "sd_log"), lambda median, sd_log, u: median * np.exp(sd_log * ndtri(u))),
    "uniform": (("low", "high"), lambda low, high, u: low + (high - low) * u),
}

#: The variance of each prior, as a function of its two numbers: the prior's own information is its inverse.
VARIANCES: dict[str, Callable[[float, float], float]] = {
    "normal": lambda _mean, sd: sd**2,
    "lognormal": lambda median, sd_log: median**2 * np.exp(sd_log**2) * np.expm1(sd_log**2),
    "uniform": lambda low, high: (high - low) ** 2 / 12.0,
}

#: The prior is integrated over ``2 ** _QUADRATURE_POWER`` parameter values, each with the same weight.
_QUADRATURE_POWER = 8
#: The number of random designs the search starts from, and the number of parameter values they are climbed on.
_N_STARTS = 8
_COARSE = 32
#: A line search evaluates this many values, then the same number between the best one's neighbours.
_GRID = 17
_ROUNDS = 2
#: The exchange stops when a pass over the runs raises the criterion by less than this.
_COARSE_GAIN = 1e-6
#: Runs within this fraction of each factor's range are one support point, if moving them as one loses less
#: than ``_GAIN`` of the criterion.
_SAME_SETTING = 1e-3
_GAIN = 1e-9
#: The largest ``d(x)`` is searched from the best ``_N_PEAKS`` of this many random settings.
_BOUND_SAMPLE = 2048
_N_PEAKS = 4
#: The number of multiplicative steps that move the runs' fractions towards the best ones on the same settings.
_REWEIGHTS = 200
#: Fractions spread over the runs' settings and this many of the random settings are moved this many steps towards
#: the best ones: a wide prior can need more settings than the runs have, and the limit from them is then far tighter.
_SPREAD_SETTINGS = 256
_SPREAD_STEPS = 300
#: How close, in the criterion, the spread fractions' limit over their own settings must come to stop the steps.
_SPREAD_CLOSE = 1e-3
#: What a singular design scores in the joint search, in place of minus infinity.
_SINGULAR = 1e8
#: The ridge, relative to the information's mean diagonal, that ranks the moves of an exchange from singular runs.
_RIDGE = 1e-9
#: The steps of the two derivatives, as fractions of a parameter's largest value in the prior: the cube root of
#: the machine precision for a central difference, and a step too small to round for the complex-step derivative.
_STEP = float(np.finfo(float).eps) ** (1.0 / 3.0)
_TINY = 1e-20
#: The two derivatives are compared at ``2 ** _PROBE_POWER`` settings spread over the region.
_PROBE_POWER = 4
#: The largest condition number of a scaled information matrix whose parameters all count as estimable.
_MAX_CONDITION = 1e12
#: The fit stops when the relative offset of Bates and Watts (1988), the step's predicted fall in the deviance over
#: the parameters and the deviance per degree of freedom, square rooted, is below this.
_OFFSET = 1e-6
_MAX_ITERATIONS = 1000
#: Marquardt's damping of a step: where it starts, and where no step lowers the deviance by more than rounding.
_DAMPING = 1e-3
_MOST_DAMPING = 1e16
#: Once the fit has stopped, this many more steps show whether a mean is still heading for the edge of what the
#: response allows, and so whether the estimates run off to infinity.
_PROBE_STEPS = 10
#: A fitted probability or count mean this near its limit is at it, to rounding (10 times the machine precision).
_EDGE = 10 * float(np.finfo(float).eps)
#: A setting keeps to a constraint where it is over the limit by no more than this, in units of the largest size the
#: constraint takes over the factors' ranges: the rounding of a polished setting that sits on the limit. In the
#: constraint's own units, the same region in pascals or in bar gave different designs.
_ON_LIMIT = 1e-9
#: Random settings inside the constraints are drawn from this many settings over the ranges at a time, at most
#: ``_DRAW_ROUNDS`` times: a region that keeps too few of them for the search's starts is refused as too small.
_DRAWS = 4096
_DRAW_ROUNDS = 10
#: The settings over the ranges at which each constraint's largest size is read, besides the corners of up to
#: ``_MOST_CORNERS`` factors.
_SIZE_POINTS = 1024
_MOST_CORNERS = 10

_Mean = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class _Problem:
    """What the search needs: the region, the parameter values of the prior, and the model."""

    factors: list[str]
    low: np.ndarray
    high: np.ndarray
    parameters: list[str]
    values: np.ndarray  # one row per parameter value of the prior, each with the same weight
    mean: _Mean
    response: str
    complex_step: bool = False
    scale: np.ndarray | None = None  # the size of each parameter for its derivative's step; else its largest value
    limits: tuple[Callable[[Mapping[str, np.ndarray]], Any], ...] = ()  # each kept where it is at most 0
    sizes: np.ndarray | None = None  # each limit's largest size over the ranges, the unit its slack is read in
    levels: tuple[tuple[Any, ...] | None, ...] = ()  # each categorical factor's levels, set at its level's index

    def __post_init__(self) -> None:
        if not self.levels:  # every factor is continuous
            object.__setattr__(self, "levels", (None,) * len(self.factors))

    @property
    def continuous(self) -> np.ndarray:
        """Say which factors are continuous: a categorical factor is at one of its levels, never between them."""
        return np.array([labels is None for labels in self.levels], dtype=bool)

    def at_levels(self, coded: np.ndarray, *, drawn: bool = False) -> np.ndarray:
        """Return ``coded`` with each categorical factor at its nearest level, each level at one exact coded value.

        With ``drawn``, ``coded`` is uniform between 0 and 1, and each level comes out as often as any other.
        """
        coded = np.array(coded, dtype=float)
        for j, labels in enumerate(self.levels):
            if labels is not None:
                n = len(labels)
                index = np.floor(coded[..., j] * n) if drawn else np.rint(coded[..., j] * (n - 1))
                coded[..., j] = np.linspace(0.0, 1.0, n)[np.clip(index, 0, n - 1).astype(int)]
        return coded

    def frame(self, coded: np.ndarray) -> pd.DataFrame:
        """Return the settings, coded, in the factors' own units, with each categorical factor's level by name."""
        settings = self.low + coded * (self.high - self.low)
        return pd.DataFrame(
            {
                name: settings[:, j] if labels is None else _labels(labels, settings[:, j])
                for j, (name, labels) in enumerate(zip(self.factors, self.levels, strict=True))
            }
        )

    def limited(self, limits: Sequence[Callable[[Mapping[str, np.ndarray]], Any]]) -> _Problem:
        """Return the problem with ``limits``, each read in units of the largest size it takes over the ranges."""
        k = len(self.factors)
        points = qmc.Sobol(k, scramble=False).random(_SIZE_POINTS)  # its first point is the low corner
        if k <= _MOST_CORNERS:
            points = np.vstack([points, list(itertools.product((0.0, 1.0), repeat=k))])
        raw = replace(self, limits=tuple(limits), sizes=None).slack(points)
        largest = np.max(np.where(np.isfinite(raw), np.abs(raw), 0.0), axis=0, initial=0.0)
        return replace(self, limits=tuple(limits), sizes=np.where(largest > 0, largest, 1.0))

    def slack(self, coded: np.ndarray) -> np.ndarray:
        """Return how far inside each constraint each setting is, one column per constraint; below 0 is outside.

        ``coded`` holds one setting per row, each factor from 0 at its low to 1 at its high. A constraint that is
        not defined at a setting (a square root of a negative number) gives NaN there.
        """
        settings = self.low + np.atleast_2d(coded) * (self.high - self.low)
        env = {name: settings[:, j] for j, name in enumerate(self.factors)}
        with np.errstate(all="ignore"):
            columns = [np.broadcast_to(-np.asarray(limit(env), dtype=float), len(settings)) for limit in self.limits]
        slack = np.column_stack(columns) if columns else np.zeros((len(settings), 0))
        return slack if self.sizes is None else slack / self.sizes

    def inside(self, coded: np.ndarray) -> np.ndarray:
        """Say which settings, coded, keep to every constraint."""
        return (self.slack(coded) >= -_ON_LIMIT).all(axis=1)  # NaN compares False: outside

    def gradients(self, coded: np.ndarray) -> np.ndarray:
        """Return, per setting and parameter value, the mean's derivatives over the square root of the variance.

        ``coded`` holds one setting per row, each factor from 0 at its low to 1 at its high. The outer product of
        one row of the result is the information that one run at that setting adds.
        """
        settings = self.low + coded * (self.high - self.low)
        mean = self.mean(settings, self.values)
        self._check_means(settings, mean)
        slopes = self.slopes(settings)
        if not np.isfinite(slopes).all():
            raise ValueError(self._at(settings, ~np.isfinite(slopes).all(axis=2), "has no finite derivative"))
        return slopes / np.sqrt(RESPONSES[self.response](mean))[:, :, None]

    def slopes(self, settings: np.ndarray) -> np.ndarray:
        """Return the derivative of the mean with respect to each parameter, per setting and parameter value.

        The complex-step derivative, the imaginary part of the mean at a parameter moved by a tiny imaginary
        amount, has no subtraction and so no rounding error. Central differences serve a model that does not
        take complex numbers.
        """
        size = np.abs(self.values).max(axis=0) if self.scale is None else self.scale.copy()
        size[size == 0.0] = 1.0
        slopes = np.empty((len(settings), len(self.values), len(self.parameters)))
        for j in range(len(self.parameters)):
            if self.complex_step:
                moved = self.values.astype(complex)
                moved[:, j] += 1j * _TINY * size[j]
                slopes[:, :, j] = self.mean(settings, moved).imag / (_TINY * size[j])
            else:
                shift = np.zeros_like(self.values)
                shift[:, j] = _STEP * size[j]
                up, down = self.mean(settings, self.values + shift), self.mean(settings, self.values - shift)
                slopes[:, :, j] = (up - down) / (2.0 * _STEP * size[j])
        return slopes

    def _check_means(self, settings: np.ndarray, mean: np.ndarray) -> None:
        bad, needs = _invalid_means(self.response, mean)
        if bad.any():
            row, column = np.argwhere(bad)[0]
            raise ValueError(self._at(settings, bad, f"gives a mean of {mean[row, column]:g}", needs))

    def _at(self, settings: np.ndarray, bad: np.ndarray, problem: str, needs: str = "") -> str:
        row, column = np.argwhere(bad)[0]
        where = ", ".join(
            f"{name}={value:g}" if labels is None else f"{name}={_labels(labels, value)!r}"
            for name, value, labels in zip(self.factors, settings[row], self.levels, strict=True)
        )
        values = ", ".join(
            f"{name}={value:g}" for name, value in zip(self.parameters, self.values[column], strict=True)
        )
        return (
            f"The model {problem} at {where} with the parameters {values}.{needs} Change the factors' ranges, the "
            "priors or the model so that it is defined over the whole region and prior."
        )


def _labels(levels: tuple[Any, ...], index: Any) -> Any:  # noqa: ANN401 - a level is whatever the factor holds
    """Return the level at each index, which is a categorical factor's setting: numbers as numbers, so arithmetic
    on them works in a callable model, and any other labels as objects.
    """
    numbers = all(isinstance(level, int | float) and not isinstance(level, bool) for level in levels)
    return (np.asarray(levels) if numbers else np.asarray(levels, dtype=object))[np.rint(index).astype(int)]


def _level_index(levels: tuple[Any, ...], value: Any) -> int | None:  # noqa: ANN401 - a level is whatever it holds
    """Return the index of the level that ``value`` is, or None: ``True`` is not the level ``1``, nor a gap any."""
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return None
    for i, level in enumerate(levels):
        if isinstance(level, bool | np.bool_) == isinstance(value, bool | np.bool_) and level == value:
            return i
    return None


def _invalid_means(response: str, mean: np.ndarray) -> tuple[np.ndarray, str]:
    """Mark the means that the response cannot have, and say what it needs."""
    bad = ~np.isfinite(mean)
    needs = ""
    if response == "binomial":
        bad |= (mean <= 0.0) | (mean >= 1.0)
        needs = " A binomial response needs a probability between 0 and 1."
    elif response == "poisson":
        bad |= mean <= 0.0
        needs = " A Poisson response needs a mean above 0."
    return bad, needs


def nonlinear_design(  # noqa: PLR0913 - _pca_ekf_press gave up an argument for `constraints` (#1555)
    model: str | Callable[..., Any],
    factors: Sequence[Factor],
    parameter_priors: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame,
    n_runs: int,
    response: str = "normal",
    fixed_runs: pd.DataFrame | None = None,
    random_state: int | np.random.Generator | None = None,
    constraints: Sequence[Constraint | dict | str] | None = None,
    prior_information: bool = False,
    sigma: float | None = None,
) -> dict[str, Any]:
    r"""Choose the runs that tell the most about the parameters of a nonlinear model.

    The runs maximise the expected log-determinant of the information matrix over the prior for
    the parameters: the Bayesian D-criterion. One number per parameter gives the locally D-optimal
    design for those values.

    Parameters
    ----------
    model : str or callable
        The mean of the response. A string is an expression in the factors' and parameters' names,
        such as ``"v_max * substrate / (k_m + substrate)"``, with numbers, ``+ - * / **`` and the
        functions ``abs``, ``sqrt``, ``exp``, ``log`` and ``log10``. A categorical factor appears in
        a comparison with one of its levels, ``catalyst == 'A'``, which is 1 at that level and 0 at
        the others. A callable is called with one keyword argument per factor and per parameter,
        each a numpy array (a categorical factor's holds its levels), and returns the mean as an
        array that broadcasts against them; it must use numpy's functions. For a binomial
        response the mean is the probability of a success; for a Poisson response it is the
        expected count. A constant that is known goes in the model as a number.
    factors : sequence of Factor
        The continuous factors, each with its ``low`` and ``high``, and the categorical factors, each
        with its ``levels``. The runs lie between the lows and highs, at the levels, and inside
        ``constraints``.
    parameter_priors : mapping or pandas.DataFrame
        What is known about each parameter the runs are to estimate, by name:

        - a number: the best guess of the value, taken as exact;
        - ``{"distribution": "normal", "mean": ..., "sd": ...}``;
        - ``{"distribution": "lognormal", "median": ..., "sd_log": ...}``, for a parameter that is
          positive, where ``sd_log`` is the standard deviation of its natural logarithm;
        - ``{"distribution": "uniform", "low": ..., "high": ...}``.

        The priors are independent of each other. A ``DataFrame`` gives the prior as a table of
        parameter values instead, one column per parameter and one row per value, each row with
        the same weight: draws from a prior whose parameters are correlated, or from the
        approximate posterior distribution of a fit.
    n_runs : int
        The number of runs to choose. With ``fixed_runs``, the two together number at least the
        parameters.
    response : {"normal", "binomial", "poisson"}
        The distribution of the response. ``"normal"`` has the same variance at every run.
    fixed_runs : pandas.DataFrame, optional
        Runs that are made already, with one column per factor, a categorical factor's holding its
        levels; other columns are not read. The
        design adds ``n_runs`` to them, and the criterion is that of all the runs together. To
        augment a design, fit the model to its runs with :func:`fit_nonlinear`, and pass its
        ``parameter_values`` as ``parameter_priors`` and the runs as ``fixed_runs``.
    random_state : int, numpy.random.Generator or None
        Seeds the designs the search starts from, and the run order.
    constraints : sequence of Constraint, dict or str, optional
        Inequalities between the factors, in their own units, as for
        :func:`~process_improve.experiments.generate_design`: ``"temperature + 20 * time <= 400"``,
        or a chained ``"300 <= temperature + 20 * time <= 400"``. They take the continuous factors'
        names, and the numbers and functions of ``model``. The chosen runs keep to every one, to within ``1e-9`` of the
        largest size the constraint takes over the factors' ranges; ``fixed_runs`` need not. Where a
        constraint is not defined (a square root of a negative number), it counts as broken. The
        model must still be defined over the whole of the factors' ranges.
    prior_information : bool
        Whether the criterion adds the prior's own information to that of the runs, as a normal
        prior of the same covariance would give: the inverse of each prior's variance, or of the
        covariance of a ``DataFrame`` of parameter values. It matters when the prior tells about
        as much as the runs, and then fewer runs than parameters can be asked for. Every
        parameter's prior must vary. Leave it off when the prior is a fit of ``fixed_runs``
        (:func:`fit_nonlinear`'s ``parameter_values``): the fit's covariance holds those runs'
        information already, which would then count twice.
    sigma : float, optional
        The standard deviation of a normal response, which weighs the prior's information against
        the runs'. Needed with ``prior_information`` for a normal response, and refused otherwise.

    Returns
    -------
    dict
        ``design``
            The ``n_runs`` chosen runs, one column per factor, in a random order; a categorical
            factor's column holds its levels.
        ``support_points``
            The distinct settings of ``design``, with the number of runs at each in ``n_runs``.
        ``expected_log_determinant``
            The criterion: the mean, over the prior, of the log-determinant of the information
            matrix of ``fixed_runs`` and ``design`` together, and of the prior with
            ``prior_information``. For a normal response it is in units of the response's variance.
        ``d_efficiency_lower_bound``
            A lower bound on the D-efficiency of ``design`` against the best choice of the
            ``n_runs``: ``exp(-gap / p)``, with ``p`` the number of parameters and ``gap`` the
            most that the expected log-determinant could still rise. It compares with a design
            that may place any fraction of the runs at a point, so a design of a few runs can be
            the best there is and still be below 1. With fewer runs than parameters, which
            ``prior_information`` allows, that comparison can split one run between settings, and
            the bound can be near 0 for the best design.
        ``parameters``
            The names of the parameters.

    Raises
    ------
    TypeError
        If ``constraints`` is a single string rather than a sequence of them, or
        ``prior_information`` is not True or False.
    ValueError
        For a model or a constraint that cannot be read, a name used twice, a factor that is
        neither continuous nor categorical, a categorical factor that the model uses other than in
        a comparison with one of its levels, a level in ``fixed_runs`` that its factor does not
        have, a prior that is not one of the forms above, a mean that is not finite (or not
        a valid probability or count) somewhere in the region, constraints that leave too little
        of the factors' ranges to place runs in, too few runs, or parameters that the runs cannot
        tell apart. With ``prior_information``: a parameter whose prior is one value, a table of
        parameter values that lie on one line or plane, or no ``sigma`` for a normal response.
        ``sigma`` without ``prior_information``, or for a response that is not normal.

    Notes
    -----
    A distribution is integrated over 256 parameter values with equal weights, at the points of a
    Sobol sequence passed through the prior's quantile function. Pass a ``DataFrame`` of parameter
    values to use an integration rule of your own.

    The search is a coordinate exchange from several random designs. It finds a local optimum;
    ``d_efficiency_lower_bound`` says how far from the best design that can be.

    Examples
    --------
    The Michaelis-Menten model has its locally D-optimal runs at the highest concentration and at
    ``k_m * high / (2 * k_m + high)``:

    >>> from process_improve.experiments import Factor, nonlinear_design
    >>> result = nonlinear_design(
    ...     "v_max * substrate / (k_m + substrate)",
    ...     [Factor(name="substrate", low=0, high=10)],
    ...     {"v_max": 2.0, "k_m": 1.5},
    ...     n_runs=4,
    ...     random_state=0,
    ... )
    >>> result["support_points"].round(3)
       substrate  n_runs
    0      1.154       2
    1     10.000       2
    >>> round(result["d_efficiency_lower_bound"], 3)
    1.0
    """
    parameters, values = _parameter_values(parameter_priors)
    problem = _problem(model, factors, parameters, values, response)
    names, low, high = problem.factors, problem.low, problem.high
    continuous = {name for name, labels in zip(names, problem.levels, strict=True) if labels is None}
    limits = [g for c in as_constraints(constraints) or [] for g in parse_constraint(c.expression, continuous)]
    problem = problem.limited(limits) if limits else problem
    fixed = _fixed_settings(fixed_runs, problem)
    prior = _prior_information(prior_information, parameter_priors, parameters, values, response, sigma)
    # The prior's information has full rank, so fewer runs than parameters can be asked for.
    n_runs = _check_n_runs(n_runs, len(fixed), 0 if prior is not None else len(parameters))
    rng = check_random_state(random_state)

    ranges = high - low
    fixed_coded = (fixed - low) / ranges
    fixed_information = (
        _information(problem.gradients(fixed_coded))
        if len(fixed)
        else np.zeros((len(values), len(parameters), len(parameters)))
    )
    if prior is not None:  # constant over the region, so it enters the search as the fixed runs' information does
        fixed_information = fixed_information + prior
    coded = _search(problem, n_runs, fixed_information, rng)
    gradients = problem.gradients(coded)
    information = fixed_information + _information(gradients)
    _check_estimable(information, parameters)

    support, counts = np.unique(coded, axis=0, return_counts=True)
    return {
        "design": problem.frame(rng.permutation(coded)),
        "support_points": problem.frame(support).assign(n_runs=counts),
        "expected_log_determinant": float(_expected_log_determinant(information)),
        "d_efficiency_lower_bound": _efficiency_bound(problem, coded, fixed_information, rng),
        "parameters": parameters,
    }


def fit_nonlinear(
    model: str | Callable[..., Any],
    factors: Sequence[Factor],
    runs: pd.DataFrame,
    response_column: str,
    start: Mapping[str, float],
    response: str = "normal",
) -> dict[str, Any]:
    r"""Fit a nonlinear model to the runs by maximum likelihood, ready to add runs with :func:`nonlinear_design`.

    The fit is Fisher scoring with Marquardt's damping: Gauss-Newton for a normal response, and
    iteratively reweighted least squares for a binomial or Poisson one, with the model's mean in place
    of a link. It stops when the step left is 1e-6 of the estimates' standard errors (the relative
    offset of Bates and Watts).

    Parameters
    ----------
    model : str or callable
        The mean of the response, written as for :func:`nonlinear_design`.
    factors : sequence of Factor
        The continuous and categorical factors, as for :func:`nonlinear_design`.
    runs : pandas.DataFrame
        The runs that are made: one column per factor and the response in ``response_column``.
    response_column : str
        The column of ``runs`` that holds the response: a measurement for a normal response, the
        fraction of successes (0 or 1 for one trial) for a binomial response, and a count for a
        Poisson response. Each run is one trial, as in :func:`nonlinear_design`.
    start : mapping of str to float
        The value of each parameter that the fit starts from, by name: the best guess before the
        runs, such as the prior that chose them.
    response : {"normal", "binomial", "poisson"}
        The distribution of the response.

    Returns
    -------
    dict
        ``estimates``
            The maximum likelihood estimates, a ``Series`` by parameter.
        ``standard_errors``
            Their standard errors, from the inverse of the information matrix at the estimates,
            times the residual variance for a normal response.
        ``covariance``
            The approximate covariance matrix of the estimates, a ``DataFrame``.
        ``fitted``
            The model's mean at each run, a ``Series`` on the index of ``runs``.
        ``deviance``
            The residual sum of squares for a normal response; for a binomial or Poisson response,
            twice the log-likelihood of a perfect fit less that of the model.
        ``residual_sd``
            The residual standard deviation, the deviance over the runs less the parameters, square
            rooted; ``None`` for a binomial or Poisson response, whose variance follows the mean.
        ``parameter_values``
            256 sets of parameter values, one row each, spread evenly over the approximate normal
            distribution of the estimates: pass it to :func:`nonlinear_design` as
            ``parameter_priors``, with ``runs`` as ``fixed_runs``, to add runs.

    Raises
    ------
    ValueError
        For an input that :func:`nonlinear_design` refuses, a response that is missing, not
        finite or outside what the response allows, too few runs (a normal response needs one more
        run than parameters, to estimate its variance), a start that gives a mean the response
        cannot have, runs that cannot tell the parameters apart, a fit that does not converge, or
        estimates that run off to infinity, where the fitted mean keeps moving towards the edge of
        what the response can have (a probability of 0 or 1, or a count mean of 0).
    TypeError
        If ``runs`` is not a ``DataFrame``.

    References
    ----------
    Bates, D. M. and Watts, D. G. (1988), *Nonlinear Regression Analysis and Its Applications*,
    Wiley.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import Factor, fit_nonlinear
    >>> runs = pd.DataFrame({"substrate": [1.0, 1.0, 10.0, 10.0, 2.5], "rate": [0.65, 0.62, 1.78, 1.82, 1.11]})
    >>> fit = fit_nonlinear(
    ...     "v_max * substrate / (k_m + substrate)",
    ...     [Factor(name="substrate", low=0, high=10)],
    ...     runs,
    ...     "rate",
    ...     start={"v_max": 2.0, "k_m": 1.5},
    ... )
    >>> fit["estimates"].round(3)
    v_max    2.263
    k_m      2.577
    dtype: float64
    """
    if not isinstance(start, Mapping) or not start or not all(map(_is_number, start.values())):
        raise ValueError(
            "start is a mapping from each parameter's name to a finite number: the value the fit starts from."
        )
    if not isinstance(runs, pd.DataFrame):
        raise TypeError("runs is a DataFrame of the runs that are made, with a column per factor and the response.")
    parameters = [str(name) for name in start]
    problem = _problem(model, factors, parameters, np.array([[float(v) for v in start.values()]]), response)
    settings = _fixed_settings(runs, problem, "runs")
    observed = _observed(runs, response_column, response, len(parameters))
    estimates, deviance = _scored(problem, settings, observed)
    fitted = problem.mean(settings, estimates[None, :])[:, 0]
    if response != "normal" and _runs_off(problem, settings, observed, estimates, deviance):
        edge = int(_margin(response, fitted).argmin())
        raise ValueError(
            f"The fit takes the mean at run {runs.index[edge]!r} to {fitted[edge]:g}, towards the edge of what a "
            f"{response} response can have, and does not settle: the estimates run off to infinity, or to where "
            "the model gives a mean the response cannot have. The factors may separate the successes from the "
            "failures, or the counts may be 0 where the model can make the mean 0. Add runs where the response "
            "changes, or fit a model with fewer parameters."
        )
    information = _scoring(problem, settings, observed, estimates)[0]
    _check_estimable(information[None], parameters)

    normal = response == "normal"
    variance = deviance / (len(observed) - len(parameters)) if normal else 1.0
    inverse = np.linalg.inv(information)
    covariance = variance * inverse
    # The Sobol points through the normal quantile function, then the Cholesky factor of the covariance: the
    # values keep the correlation between the estimates. The factor of the inverse stays defined for an exact fit.
    spread = math.sqrt(variance) * ndtri(_midpoints(len(parameters))) @ np.linalg.cholesky(inverse).T
    return {
        "estimates": pd.Series(estimates, index=parameters),
        "standard_errors": pd.Series(np.sqrt(np.diag(covariance)), index=parameters),
        "covariance": pd.DataFrame(covariance, index=parameters, columns=parameters),
        "fitted": pd.Series(fitted, index=runs.index, name=response_column),
        "deviance": deviance,
        "residual_sd": math.sqrt(variance) if normal else None,
        "parameter_values": pd.DataFrame(estimates + spread, columns=parameters),
    }


# ---------------------------------------------------------------------------
# 1. The inputs
# ---------------------------------------------------------------------------


def _problem(
    model: str | Callable[..., Any],
    factors: Sequence[Factor],
    parameters: list[str],
    values: np.ndarray,
    response: str,
) -> _Problem:
    """Check the inputs that a design and a fit have in common, and return the problem they make."""
    if response not in RESPONSES:
        raise ValueError(f"response must be one of {', '.join(map(repr, RESPONSES))}; got {response!r}.")
    names, low, high, levels = _region(factors)
    clash = sorted(set(names) & set(parameters))
    if clash:
        raise ValueError(f"{', '.join(map(_shown, clash))} names both a factor and a parameter. Rename one of them.")
    mean = _mean(model, names, parameters, levels)
    return _with_exact_slopes(_Problem(names, low, high, parameters, values, mean, response, levels=levels))


def _region(factors: Sequence[Factor]) -> tuple[list[str], np.ndarray, np.ndarray, tuple[tuple[Any, ...] | None, ...]]:
    """Return the factors' names, their low and high settings, and each categorical factor's levels.

    A categorical factor is set at the index of its level, from 0 to one less than the number of levels.
    """
    if not factors:
        raise ValueError("Give at least one factor.")
    for factor in factors:
        if factor.type not in {FactorType.continuous, FactorType.categorical} or (
            factor.type == FactorType.continuous and factor.levels is not None
        ):
            raise ValueError(
                f"Factor {factor.name!r} is neither a continuous factor with a low and a high nor a categorical "
                "factor with its levels; a nonlinear design varies those two kinds only."
            )
        if factor.min_when_used is not None:
            raise ValueError(
                f"Factor {factor.name!r} has a min_when_used, which a nonlinear design does not take: it places runs "
                "anywhere between a factor's low and high."
            )
    names = [factor.name for factor in factors]
    if len(set(names)) != len(names):
        raise ValueError(f"Two factors have the same name: {names}.")
    if "n_runs" in names:
        raise ValueError("No factor may be named 'n_runs', the support points' column of the runs at each.")
    levels = tuple(
        tuple(v.item() if isinstance(v, np.generic) else v for v in f.levels)  # type: ignore[union-attr]
        if f.type == FactorType.categorical
        else None
        for f in factors
    )
    low = [0.0 if labels is not None else f.low for f, labels in zip(factors, levels, strict=True)]
    high = [len(labels) - 1.0 if labels is not None else f.high for f, labels in zip(factors, levels, strict=True)]
    return names, np.array(low, dtype=float), np.array(high, dtype=float), levels


def _parameter_values(priors: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Return the parameters' names and the table of values that stands for their prior."""
    if isinstance(priors, pd.DataFrame):
        values = priors.to_numpy(dtype=float)
        names = [str(name) for name in priors.columns]
        if values.size == 0 or not np.isfinite(values).all() or len(set(names)) != len(names):
            raise ValueError(
                "A table of parameter values needs at least one row, a different name on each column, and finite "
                "numbers only."
            )
        return names, values
    if not isinstance(priors, Mapping) or not priors:
        raise ValueError("parameter_priors is a mapping from each parameter's name to its prior, or a DataFrame.")
    spread = [name for name, prior in priors.items() if not _is_number(prior)]
    n_values = 2**_QUADRATURE_POWER if spread else 1
    probabilities = _midpoints(len(spread)) if spread else None
    columns = []
    for name, prior in priors.items():
        if _is_number(prior):
            columns.append(np.full(n_values, float(prior)))  # type: ignore[arg-type]
        else:
            column = _quantiles(str(name), prior, probabilities[:, spread.index(name)])  # type: ignore[index]
            if not np.isfinite(column).all():  # a spread wider than a float holds
                raise ValueError(f"The prior of {name} gives values too large to compute with: narrow it.")
            columns.append(column)
    return [str(name) for name in priors], np.column_stack(columns)


def _midpoints(dimension: int) -> np.ndarray:
    """Return ``2 ** _QUADRATURE_POWER`` Sobol points in ``dimension`` dimensions, moved to the middle of their cells.

    No probability is 0 or 1, and each dimension alone is integrated by the midpoint rule.
    """
    return qmc.Sobol(dimension, scramble=False).random_base2(_QUADRATURE_POWER) + 0.5 / 2**_QUADRATURE_POWER


def _is_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _quantiles(name: str, prior: object, probabilities: np.ndarray) -> np.ndarray:
    """Return the values of one parameter's prior at the given probabilities."""
    forms = "; ".join(
        f"{{'distribution': {kind!r}, {first!r}: ..., {second!r}: ...}}"
        for kind, ((first, second), _) in DISTRIBUTIONS.items()
    )
    refusal = f"The prior of {name!r} must be a finite number or one of: {forms}. Got {prior!r}."
    if not isinstance(prior, Mapping) or prior.get("distribution") not in DISTRIBUTIONS:
        raise ValueError(refusal)
    keys, quantile = DISTRIBUTIONS[prior["distribution"]]
    if set(prior) != {"distribution", *keys} or not all(_is_number(prior[key]) for key in keys):
        raise ValueError(refusal)
    first, second = (float(prior[key]) for key in keys)
    if prior["distribution"] == "uniform":
        valid = first < second
    else:
        valid = second > 0.0 and (prior["distribution"] == "normal" or first > 0.0)
    if not valid:
        raise ValueError(
            f"The prior of {name!r} needs a positive spread (and, for a lognormal prior, a positive median; for a "
            f"uniform prior, low below high). Got {dict(prior)!r}."
        )
    return quantile(first, second, probabilities)


def _mean(
    model: str | Callable[..., Any],
    factors: list[str],
    parameters: list[str],
    levels: tuple[tuple[Any, ...] | None, ...],
) -> _Mean:
    """Return the model as a function of settings (one row each) and parameter values (one row each).

    A callable gets each categorical factor's levels by name; an expression gets ``1`` where its comparison of a
    categorical factor with a level holds and ``0`` where it does not.
    """
    if not isinstance(model, str) and not callable(model):
        raise TypeError("model is an expression in the factors and parameters, as a string, or a callable.")
    indicators: dict[str, tuple[int, int]] = {}
    if isinstance(model, str):
        evaluate = _parsed(model, factors, parameters, levels, indicators)
    else:
        evaluate = lambda env: model(**env)  # noqa: E731 - the one-line twin of the compiled expression

    def mean(settings: np.ndarray, values: np.ndarray) -> np.ndarray:
        env = {
            name: settings[:, [j]] if labels is None else _labels(labels, settings[:, [j]])
            for j, (name, labels) in enumerate(zip(factors, levels, strict=True))
        }
        env.update({key: (np.rint(settings[:, [j]]) == k).astype(float) for key, (j, k) in indicators.items()})
        env.update({name: values[None, :, j] for j, name in enumerate(parameters)})
        with np.errstate(all="ignore"):
            result = np.asarray(evaluate(env), dtype=values.dtype)
        try:
            return np.broadcast_to(result, (len(settings), len(values))).copy()
        except ValueError:
            raise ValueError(
                f"The model returned an array of shape {result.shape} for factor arrays of shape "
                f"{(len(settings), 1)} and parameter arrays of shape {(1, len(values))}; it must broadcast "
                "against both."
            ) from None

    return mean


def _with_exact_slopes(problem: _Problem) -> _Problem:
    """Use the complex-step derivative when the model takes complex numbers and it agrees with central differences.

    A model with ``abs``, or a callable that compares or branches on its arguments, can return a derivative of
    zero or raise for a complex parameter; it then keeps the central differences.
    """
    k = len(problem.factors)
    probe = problem.at_levels(
        qmc.Sobol(k, scramble=False).random_base2(_PROBE_POWER) + 0.5 / 2**_PROBE_POWER, drawn=True
    )
    settings = problem.low + probe * (problem.high - problem.low)
    central = problem.slopes(settings)
    if not np.isfinite(central).all():
        return problem  # the model is not defined over the region, which the first design's derivatives report
    exact = replace(problem, complex_step=True)
    try:
        agree = np.allclose(exact.slopes(settings), central, rtol=1e-4, atol=1e-6 * np.abs(central).max())
    except (TypeError, ValueError, ArithmeticError):
        return problem
    return exact if agree else problem


class _Levels(ast.NodeTransformer):
    """Replace each ``factor == level`` of a categorical factor by a name that is 1 where it holds, else 0."""

    def __init__(self, lookup: Mapping[str, str], factors: list[str], levels: tuple[tuple[Any, ...] | None, ...]):
        self.lookup, self.factors = lookup, factors
        self.categorical = {name: labels for name, labels in zip(factors, levels, strict=True) if labels is not None}
        self.indicators: dict[str, tuple[int, int]] = {}  # the name of each comparison, its factor and level index

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        sides = [node.left, *node.comparators]
        names = [self.lookup.get(side.id, "") if isinstance(side, ast.Name) else "" for side in sides]
        name = next((n for n in names if n in self.categorical), "")
        if not name:
            return self.generic_visit(node)  # not a categorical factor's comparison, which the compiler refuses
        labels = self.categorical[name]
        level = _literal(sides[1] if names[0] == name else sides[0])
        if len(node.ops) != 1 or not isinstance(node.ops[0], ast.Eq) or level is _NO_LEVEL:
            raise ValueError(
                f"The model compares the categorical factor {_shown(name)} as {ast.unparse(node)!r}: write it as "
                f"{name} == {labels[0]!r}, which is 1 at that level and 0 at the others."
            )
        index = _level_index(labels, level)
        if index is None:
            raise ValueError(
                f"The model compares {_shown(name)} with {level!r}, which is not one of its levels: "
                f"{', '.join(map(repr, labels))}."
            )
        key = f"{name} == {labels[index]!r}"
        self.indicators[key] = (self.factors.index(name), index)
        return ast.copy_location(ast.Name(id=key, ctx=ast.Load()), node)


#: Stands for a part of an expression that is not a constant, and for a column that names no unknown level.
_NO_LEVEL = object()


def _literal(node: ast.AST) -> Any:  # noqa: ANN401 - a level is whatever the factor holds
    """Return the constant that ``node`` writes, a signed number included, or ``_NO_LEVEL``."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return _NO_LEVEL


def _parsed(
    model: str,
    factors: list[str],
    parameters: list[str],
    levels: tuple[tuple[Any, ...] | None, ...],
    indicators: dict[str, tuple[int, int]],
) -> Callable[[Mapping[str, np.ndarray]], Any]:
    """Compile a model expression, with the arithmetic and the functions a constraint may use.

    Each comparison of a categorical factor with one of its levels is put in ``indicators``, by the name that
    stands for it in the compiled expression, with the factor's column and the level's index.
    """
    if len(model) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"The model is longer than {MAX_EXPRESSION_LENGTH} characters; give it as a callable.")
    try:
        tree = ast.parse(model, mode="eval").body
    except SyntaxError as err:
        raise ValueError(f"The model {model!r} is not a valid expression: {err.msg}.") from err
    lookup = factor_lookup([*factors, *parameters])
    levelled = _Levels(lookup, factors, levels)
    tree = levelled.visit(tree)
    indicators.update(levelled.indicators)
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} - set(_FUNCTIONS) - set(indicators)
    unknown = sorted(used - set(lookup))
    if unknown:
        raise ValueError(
            f"The model uses {', '.join(map(_shown, unknown))}, which is not a factor ({', '.join(factors)}), a "
            f"parameter ({', '.join(parameters)}) or one of the functions {', '.join(_FUNCTIONS)}."
        )
    bare = sorted(lookup[parsed] for parsed in used if lookup[parsed] in levelled.categorical)
    if bare:
        raise ValueError(
            f"The model uses the categorical factor {_shown(bare[0])} as a number. Compare it with a level, as in "
            f"{bare[0]} == {levelled.categorical[bare[0]][0]!r}, which is 1 at that level and 0 at the others."
        )
    compared = {factors[j] for j, _ in indicators.values()}
    unused = sorted(name for parsed, name in lookup.items() if parsed not in used and name not in compared)
    if unused:
        raise ValueError(
            f"The model does not use {', '.join(map(_shown, unused))}. Leave out a factor the model does not "
            "depend on, and a parameter it does not have."
        )
    return _compile(tree, {**lookup, **{key: key for key in indicators}}, "the model")


def _fixed_settings(fixed_runs: pd.DataFrame | None, problem: _Problem, label: str = "fixed_runs") -> np.ndarray:
    """Return the settings of the runs that are made already, one row each: a categorical factor at its index."""
    factors = problem.factors
    if fixed_runs is None:
        return np.zeros((0, len(factors)))
    missing = [name for name in factors if name not in fixed_runs.columns]
    if missing:
        raise ValueError(f"{label} has no column for {', '.join(map(repr, missing))}.")
    columns = []
    for name, labels in zip(factors, problem.levels, strict=True):
        column = fixed_runs[name]
        if labels is not None:
            index = [_level_index(labels, value) for value in column]
            unknown = next((value for value, i in zip(column, index, strict=True) if i is None), _NO_LEVEL)
            if unknown is not _NO_LEVEL:
                raise ValueError(
                    f"{label} sets {name!r} to {unknown!r}, which is not one of its levels: "
                    f"{', '.join(map(repr, labels))}."
                )
            column = pd.Series(index, dtype=float)
        columns.append(column.to_numpy(dtype=float))
    settings = np.column_stack(columns) if columns else np.zeros((len(fixed_runs), 0))
    if not np.isfinite(settings).all():
        raise ValueError(f"{label} holds a setting that is missing or not finite.")
    return settings


def _observed(runs: pd.DataFrame, column: str, response: str, n_parameters: int) -> np.ndarray:
    """Return the response at each run, checked against what the response allows."""
    if column not in runs.columns:
        raise ValueError(f"runs has no column {column!r} for the response.")
    try:
        observed = runs[column].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"The response {column!r} holds values that are not numbers.") from None
    valid = np.isfinite(observed)
    needs = "finite numbers"
    if response == "binomial":
        valid &= (observed >= 0.0) & (observed <= 1.0)
        needs = "fractions of successes, from 0 to 1"
    elif response == "poisson":
        valid &= observed >= 0.0
        needs = "counts of 0 or more"
    if not valid.all():
        raise ValueError(f"The response {column!r} holds {observed[~valid][0]:g}; a {response} response needs {needs}.")
    least = n_parameters + (response == "normal")
    if len(observed) < least:
        raise ValueError(
            f"{len(observed)} runs cannot fit {n_parameters} parameters to a {response} response; give at least "
            f"{least}."
        )
    return observed


def _deviance(problem: _Problem, settings: np.ndarray, observed: np.ndarray, values: np.ndarray) -> float:
    """Return the deviance of the model at one set of parameter values; infinity where a mean is not valid."""
    mean = problem.mean(settings, values[None, :])[:, 0]
    if _invalid_means(problem.response, mean)[0].any():
        return math.inf
    if problem.response == "normal":
        return float(((observed - mean) ** 2).sum())
    if problem.response == "binomial":
        failures = 1.0 - observed
        terms = xlogy(observed, observed / mean) + xlogy(failures, failures / (1.0 - mean))
    else:
        terms = xlogy(observed, observed / mean) - (observed - mean)
    return float(2.0 * terms.sum())


def _scored(problem: _Problem, settings: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the estimates and the deviance, by Fisher scoring with Marquardt's damping.

    It stops when the relative offset of Bates and Watts (1988) is below ``_OFFSET``, or when no step lowers the
    deviance by more than rounding. The undamped step solves the information matrix against the score, and its
    predicted fall in the deviance, over the parameters and the deviance per degree of freedom, is the offset
    squared.
    """
    values = problem.values[0]
    deviance = _deviance(problem, settings, observed, values)
    if not math.isfinite(deviance):
        raise ValueError(
            "The model gives a mean that is not finite, or not one the response can have, at a run with the start "
            "values. Change start."
        )
    per_dof = len(values) / max(len(observed) - len(values), 1)
    damping = _DAMPING
    for _ in range(_MAX_ITERATIONS):
        information, score = scoring = _scoring(problem, settings, observed, values)
        if score @ np.linalg.lstsq(information, score, rcond=None)[0] <= _OFFSET**2 * per_dof * deviance:
            return values, deviance
        taken = _step(problem, settings, observed, values, deviance, damping, scoring)
        if taken is None:
            return values, deviance
        values, deviance, damping = taken
    raise ValueError(f"The fit did not converge in {_MAX_ITERATIONS} steps. Start nearer the estimates.")


def _scoring(
    problem: _Problem, settings: np.ndarray, observed: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the information matrix and the score at one set of parameter values.

    A central difference steps each parameter by a fraction of the larger of its value and its start, so that an
    estimate near 0 is not differenced over a step too small to survive rounding.
    """
    at = replace(problem, values=values[None, :], scale=np.maximum(np.abs(values), np.abs(problem.values[0])))
    mean = at.mean(settings, at.values)[:, 0]
    slopes = at.slopes(settings)[:, 0, :]
    variance = RESPONSES[problem.response](mean)
    return slopes.T @ (slopes / variance[:, None]), slopes.T @ ((observed - mean) / variance)


def _step(
    problem: _Problem,
    settings: np.ndarray,
    observed: np.ndarray,
    values: np.ndarray,
    deviance: float,
    damping: float,
    scoring: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, float, float] | None:
    """Take one step that lowers the deviance: the new values, deviance and damping, or ``None`` if none does.

    ``scoring`` is the information matrix and the score at ``values``. The information matrix's diagonal is
    raised by ``damping`` times itself, ten times more until the step lowers the deviance; after a step that does,
    the damping falls tenfold. Far from the estimates the steps are short and follow the score; near them they are
    Fisher scoring's own.
    """
    information, score = scoring
    while damping <= _MOST_DAMPING:
        step = np.linalg.lstsq(information + damping * np.diag(np.diag(information)), score, rcond=None)[0]
        moved = _deviance(problem, settings, observed, values + step)
        if moved < deviance:
            return values + step, moved, damping / 10.0
        damping = 10.0 * max(damping, _DAMPING)
    return None


def _margin(response: str, mean: np.ndarray) -> np.ndarray:
    """Return how far each mean is from the edge of what the response can have."""
    return np.minimum(mean, 1.0 - mean) if response == "binomial" else mean


def _runs_off(
    problem: _Problem, settings: np.ndarray, observed: np.ndarray, values: np.ndarray, deviance: float
) -> bool:
    """Say whether the estimates run off to infinity: a mean at the edge, or one that more steps take closer to it.

    At a finite estimate the steps after the fit stops change nothing; when the estimates have no finite value they
    move the nearest mean on towards its limit, by a constant factor a step.
    """
    nearest = _margin(problem.response, problem.mean(settings, values[None, :])[:, 0]).min()
    damping = 0.0  # undamped first: along the direction that runs off, the information is all but singular
    for _ in range(_PROBE_STEPS):
        taken = _step(
            problem, settings, observed, values, deviance, damping, _scoring(problem, settings, observed, values)
        )
        if taken is None:
            break
        values, deviance, damping = taken
    after = _margin(problem.response, problem.mean(settings, values[None, :])[:, 0]).min()
    return bool(nearest < _EDGE or after < nearest / 10.0)


def _prior_information(
    wanted: object,
    priors: Mapping[str, float | Mapping[str, Any]] | pd.DataFrame,
    parameters: list[str],
    values: np.ndarray,
    response: str,
    sigma: float | None,
) -> np.ndarray | None:
    """Return the prior's own information, or None when it is not ``wanted``.

    For independent priors it is the inverse of each one's variance, not of its quadrature values', which fall short
    of a lognormal prior's long tail. For a table of values it is the inverse of their covariance. The runs'
    information of a normal response is that of a variance of 1, so the prior's is scaled to match by
    ``sigma ** 2``: the criterion then differs from that of the information in the response's own units by a
    constant, which leaves the best runs as they are.
    """
    if sigma is not None and response != "normal":
        raise ValueError(f"sigma is for a normal response: a {response} response's variance follows its mean.")
    if not isinstance(wanted, bool | np.bool_):
        raise TypeError(f"prior_information is True or False; got {wanted!r}.")
    if not wanted:
        if sigma is not None:
            raise ValueError(
                "sigma weighs the prior's information against the runs': give it with prior_information=True."
            )
        return None
    if sigma is None and response == "normal":
        raise ValueError(
            "prior_information needs sigma, the standard deviation of the normal response, to weigh the prior's "
            "information against the runs'."
        )
    if sigma is not None and not (_is_number(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a finite number above 0; got {sigma!r}.")
    if isinstance(priors, pd.DataFrame):
        covariance = np.atleast_2d(np.cov(values, rowvar=False, bias=True))
    else:
        covariance = np.diag([_variance(prior) for prior in priors.values()])
    exact = [name for name, variance in zip(parameters, np.diag(covariance), strict=True) if not variance > 0]
    if exact:
        raise ValueError(
            f"prior_information needs a prior that varies for every parameter; {exact[0]!r} is taken as one value."
        )
    sign, _ = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("prior_information needs parameter values that are not all on one line or plane.")
    precision = (
        np.diag(1.0 / np.diag(covariance)) if not isinstance(priors, pd.DataFrame) else np.linalg.inv(covariance)
    )
    return float(sigma or 1.0) ** 2 * precision


def _variance(prior: float | Mapping[str, Any]) -> float:
    """Return the variance of one parameter's prior: 0 for one value, infinite for a lognormal too wide for a float."""
    if not isinstance(prior, Mapping):
        return 0.0
    keys = DISTRIBUTIONS[prior["distribution"]][0]
    with np.errstate(over="ignore"):
        return float(VARIANCES[prior["distribution"]](*(float(prior[key]) for key in keys)))


def _check_n_runs(n_runs: int, n_fixed: int, n_parameters: int) -> int:
    if isinstance(n_runs, bool) or not isinstance(n_runs, int | np.integer) or n_runs < 1:
        raise ValueError(f"n_runs must be a whole number of at least 1; got {n_runs!r}.")
    if n_runs + n_fixed < n_parameters:
        raise ValueError(
            f"{n_runs + n_fixed} runs cannot estimate {n_parameters} parameters; ask for at least "
            f"{n_parameters - n_fixed} runs."
        )
    return int(n_runs)


# ---------------------------------------------------------------------------
# 2. The criterion and the search
# ---------------------------------------------------------------------------


def _information(gradients: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Return the information matrix of the runs, one per parameter value; ``weights`` counts the runs at each row."""
    if weights is None:
        return np.einsum("nqi,nqj->qij", gradients, gradients)
    return np.einsum("n,nqi,nqj->qij", weights, gradients, gradients)


def _expected_log_determinant(information: np.ndarray) -> np.ndarray:
    """Return the mean log-determinant over the parameter values; minus infinity when a matrix is singular."""
    sign, logdet = np.linalg.slogdet(information)
    return np.where(sign > 0, logdet, -np.inf).mean(axis=-1)


def _exchange(problem: _Problem, coded: np.ndarray, fixed_information: np.ndarray) -> np.ndarray:
    """Climb the criterion from ``coded`` by a coordinate exchange; return the settings reached.

    Each factor of each run is moved in turn to the best of a grid over its whole range, so a run can cross from
    one support point to another, which a search that only follows the slope cannot do.
    """
    gradients = problem.gradients(coded)
    information = fixed_information + _information(gradients)
    p = information.shape[-1]
    # While the runs are singular, as a start that misses levels a model gives parameters to can be, a move is
    # judged by the criterion with a small ridge, below every finite value, which rises with the rank.
    ridge = _RIDGE * max(float(np.einsum("qii->", information)) / information.size * p, _TINY) * np.eye(p)

    def judged(info: np.ndarray, current: float) -> np.ndarray:
        values = _expected_log_determinant(info)
        if current >= -_SINGULAR:
            return values
        return np.where(np.isfinite(values), values, _expected_log_determinant(info + ridge) - 2 * _SINGULAR)

    value = float(judged(information, -math.inf))
    while True:  # it ends: the criterion is bounded over the region, and each further pass raises it by a set amount
        before = value
        for i, j in itertools.product(range(coded.shape[0]), range(coded.shape[1])):
            rest = information - _information(gradients[[i]])
            levels = problem.levels[j]
            grid = np.linspace(0.0, 1.0, _GRID if levels is None else len(levels))
            for _ in range(_ROUNDS if levels is None else 1):  # a categorical factor is tried at every level at once
                trial = np.tile(coded[i], (len(grid), 1))
                trial[:, j] = grid
                rows = problem.gradients(trial)
                values = judged(rest[None] + rows[:, :, :, None] * rows[:, :, None, :], value)
                values[~problem.inside(trial)] = -np.inf  # the run stays where it is if no setting keeps to them
                best = int(np.argmax(values))
                if values[best] > value:
                    value, coded[i, j], gradients[i] = float(values[best]), grid[best], rows[best]
                grid = np.linspace(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)], _GRID)
            information = rest + _information(gradients[[i]])
        if not value > before + _COARSE_GAIN:
            return coded


def _climbed(
    function: Callable[[np.ndarray], float], start: np.ndarray, problem: _Problem | None = None
) -> tuple[float, np.ndarray]:
    """Raise ``function`` from ``start`` inside the unit cube, all coordinates together; return the value and place.

    With ``problem``, the settings, one row each in ``start`` (or one setting), keep to its constraints, and each
    categorical factor stays at its level; a start outside the constraints scores minus infinity, as does a
    singular one.
    """
    if not math.isfinite(function(start)) or (problem is not None and not problem.inside(start).all()):
        return -math.inf, start
    free = np.broadcast_to(problem.continuous, start.shape) if problem is not None else np.ones(start.shape, bool)
    if not free.any():
        return function(start), start

    def placed(flat: np.ndarray) -> np.ndarray:
        place = start.copy()
        place[free] = flat
        return place

    kept = {}
    if problem is not None and problem.limits:
        # A setting the climb tries can be outside the constraints; the model is defined over the whole cube. Where
        # a constraint is not defined, it counts as broken by its whole size, as a NaN would stop SLSQP at once.
        kept = {
            "method": "SLSQP",
            "constraints": [
                {
                    "type": "ineq",
                    "fun": lambda flat: np.nan_to_num(problem.slack(placed(flat)).ravel(), nan=-1.0),
                }
            ],
            "options": {"ftol": 1e-15, "maxiter": 500},
        }
    result = minimize(
        # A singular design counts as a very poor one, so that the line search steps back from it.
        lambda flat: -max(function(placed(flat)), -_SINGULAR),
        start[free],
        jac="3-point",
        bounds=[(0.0, 1.0)] * int(free.sum()),
        **({"method": "L-BFGS-B", "options": {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500}} | kept),
    )
    place = placed(np.clip(result.x, 0.0, 1.0))
    value = function(place)
    if (problem is not None and not problem.inside(place).all()) or not value >= function(start):
        return function(start), start  # the climb left the constraints, or found nothing better
    return value, place


def _random_inside(problem: _Problem, n: int, rng: np.random.Generator, least: int | None = None) -> np.ndarray:
    """Return ``n`` settings, coded, drawn at random over the part of the factors' ranges the constraints keep.

    Where the constraints keep so little that ``n`` are not found, those found are returned, if they are at least
    ``least`` (``n`` by default).
    """
    if not problem.limits:
        return problem.at_levels(rng.random((n, len(problem.factors))), drawn=True)
    found = np.empty((0, len(problem.factors)))
    for _ in range(_DRAW_ROUNDS):
        draws = problem.at_levels(rng.random((_DRAWS, len(problem.factors))), drawn=True)
        found = np.vstack([found, draws[problem.inside(draws)]])
        if len(found) >= n:
            return found[:n]
    if len(found) >= (n if least is None else least):
        return found
    raise ValueError(
        f"The constraints keep {len(found)} of {_DRAWS * _DRAW_ROUNDS:,} random settings over the factors' ranges, "
        f"too few to place runs in: widen the constraints, or narrow the ranges to the region they leave."
    )


def _balanced(problem: _Problem, coded: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Set each categorical factor of the runs to its levels in turn, shuffled, so the runs hold as many as they can.

    A model can give each level a parameter, and runs drawn at random often miss a level; the constraints do not
    name a categorical factor, so the runs keep to them.
    """
    for j, levels in enumerate(problem.levels):
        if levels is not None:
            index = rng.permutation(np.resize(rng.permutation(len(levels)), len(coded)))
            coded[:, j] = np.linspace(0.0, 1.0, len(levels))[index]
    return coded


def _search(problem: _Problem, n_runs: int, fixed_information: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return the coded settings of the best ``n_runs`` runs found."""

    def value_of(weights: np.ndarray) -> Callable[[np.ndarray], float]:
        return lambda coded: float(
            _expected_log_determinant(fixed_information + _information(problem.gradients(coded), weights))
        )

    # shortcut: the starts are climbed on the first _COARSE parameter values only, so a start can be ranked
    # wrongly when the prior is wide; upgrade to the whole prior if a design's efficiency bound is poor.
    coarse = replace(problem, values=problem.values[:_COARSE])
    one_each = np.ones(n_runs)
    starts = [
        _exchange(coarse, _balanced(problem, _random_inside(problem, n_runs, rng), rng), fixed_information[:_COARSE])
        for _ in range(_N_STARTS)
    ]
    value, coded = _climbed(value_of(one_each), max(starts, key=value_of(one_each)), problem)
    # Runs that ended at one place become one support point, which is then moved as a whole.
    support, counts = _merged(coded, problem.continuous)
    support = problem.at_levels(support)  # a mean of one level's coded value can be off it by a rounding
    merged_value, support = _climbed(value_of(counts.astype(float)), support, problem)
    return np.repeat(support, counts, axis=0) if merged_value >= value - _GAIN else coded


def _merged(coded: np.ndarray, continuous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct settings and the number of runs at each.

    Runs within ``_SAME_SETTING`` in each continuous factor, and at the same level of each categorical one, are one
    setting.
    """
    near = np.where(continuous, _SAME_SETTING, 0.0)
    group = np.full(len(coded), -1)
    for i in range(len(coded)):
        if group[i] < 0:
            group[(group < 0) & (np.abs(coded - coded[i]) <= near).all(axis=1)] = i
    first, counts = np.unique(group, return_counts=True)
    return np.array([coded[group == i].mean(axis=0) for i in first]), counts


def _check_estimable(information: np.ndarray, parameters: list[str]) -> None:
    """Refuse a design whose information matrix is singular for some parameter value."""
    scale = np.sqrt(np.einsum("qii->qi", information))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = information / (scale[:, :, None] * scale[:, None, :])
    if not np.isfinite(scaled).all() or np.linalg.cond(scaled).max() > _MAX_CONDITION:
        raise ValueError(
            f"The runs cannot tell the parameters {', '.join(parameters)} apart anywhere in this region: the "
            "information matrix is singular. Two parameters may enter the model only as a product or a sum, or a "
            "parameter may not change the mean over the factors' ranges."
        )


def _efficiency_bound(
    problem: _Problem, coded: np.ndarray, fixed_information: np.ndarray, rng: np.random.Generator
) -> float:
    """Bound the D-efficiency of the chosen runs from below, by the general equivalence theorem.

    The criterion is concave in the fraction of the runs placed at each setting. So for any such fractions
    ``w``, with ``d(x)`` the mean over the prior of ``g' M^-1 g``, no ``n`` runs can have a criterion above
    that of ``w`` plus ``n * (max d - sum of w * d over its settings)``. The limit is computed for the chosen
    runs' own fractions, for fractions re-weighted towards the best ones on the same settings, which is the
    tighter of the two when the runs cannot be divided evenly, and for fractions spread over the same settings,
    the region's corners and a random sample of it, which can be far tighter when the best design needs more
    settings than the runs have: with a wide prior, the first two can overstate how far the runs are from the
    best many times over. A singular measure gives no limit, so only finite limits count.
    """
    support, counts = np.unique(coded, axis=0, return_counts=True)
    rows = problem.gradients(support)
    sample = _random_inside(problem, _BOUND_SAMPLE, rng, least=_N_PEAKS)
    sample_rows = problem.gradients(sample)
    n_runs, n_values = len(coded), len(problem.values)

    def variances(rows: np.ndarray, weights: np.ndarray) -> tuple[float, Callable[[np.ndarray], np.ndarray]]:
        information = fixed_information + n_runs * _information(rows, weights)
        inverse = np.linalg.inv(information)

        def variance(of: np.ndarray) -> np.ndarray:
            return np.einsum("nqi,qij,nqj->n", of, inverse, of) / n_values

        return float(_expected_log_determinant(information)), variance

    def limit(rows: np.ndarray, weights: np.ndarray) -> float:
        value, variance = variances(rows, weights)
        # The largest d(x): climb from the best of a dense sample, which finds a peak between the runs or at an edge.
        starts = sample[np.argsort(variance(sample_rows))[-_N_PEAKS:]]
        peaks = [
            _climbed(lambda at: float(variance(problem.gradients(np.atleast_2d(at)))[0]), x, problem)[0] for x in starts
        ]
        at_rows = variance(rows)
        return value + n_runs * (max(*peaks, float(at_rows.max())) - float(weights @ at_rows))

    own = counts / n_runs
    weights = own.copy()
    for _ in range(_REWEIGHTS):
        at_support = variances(rows, weights)[1](rows)
        weights = weights * at_support / (weights @ at_support)
    spread_rows = np.concatenate([rows, _corner_rows(problem), sample_rows[:_SPREAD_SETTINGS]])
    # shortcut: the fractions of a table prior of more than 2**_QUADRATURE_POWER values are found on evenly spaced
    # rows of it; any fractions give a valid limit, taken over the whole prior. Use every row if such a bound is poor.
    every = math.ceil(n_values / 2**_QUADRATURE_POWER)
    spread = _spread_fractions(spread_rows[:, ::every], fixed_information[::every], n_runs)
    # A singular measure gives a limit of minus infinity, which says nothing: only finite limits bound the runs.
    limits = [limit(rows, own), limit(rows, weights), limit(spread_rows, spread)]
    gap = min((x for x in limits if math.isfinite(x)), default=math.inf) - variances(rows, own)[0]
    return float(math.exp(-max(gap, 0.0) / len(problem.parameters)))


def _corner_rows(problem: _Problem) -> np.ndarray:
    """Return the derivatives at the corners of the region that keep to the constraints, for few enough factors.

    The best settings of a wide prior are often corners, which a random sample of the region misses. A corner where
    the model is not defined is left out, as no run can go there.
    """
    sides = [(0.0, 1.0) if labels is None else np.linspace(0.0, 1.0, len(labels)) for labels in problem.levels]
    if math.prod(map(len, sides)) > 2**_MOST_CORNERS:
        return np.empty((0, len(problem.values), len(problem.parameters)))
    corners = np.array(list(itertools.product(*sides)))
    corners = corners[problem.inside(corners)]
    try:
        return problem.gradients(corners)
    except ValueError:
        defined = []
        for corner in corners:
            with contextlib.suppress(ValueError):
                defined.append(problem.gradients(corner[None]))
        return np.concatenate(defined) if defined else np.empty((0, len(problem.values), len(problem.parameters)))


def _spread_fractions(rows: np.ndarray, fixed_information: np.ndarray, n_runs: int) -> np.ndarray:
    """Return fractions over the settings of ``rows`` that raise the criterion, from equal ones.

    Each step multiplies a setting's fraction by its ``d`` over the fractions' mean ``d``: the multiplicative
    algorithm, which raises the criterion and keeps every fraction above 0. It stops once the limit from the
    fractions over these settings is within ``_SPREAD_CLOSE`` of their criterion: more steps gain no more than that.
    """
    by_value = np.ascontiguousarray(rows.transpose(1, 2, 0))  # one matrix of the settings' derivatives per value
    n_values = len(by_value)
    weights = np.full(len(rows), 1.0 / len(rows))
    for _ in range(_SPREAD_STEPS):
        information = fixed_information + n_runs * (by_value * weights) @ by_value.transpose(0, 2, 1)
        at_settings = (np.linalg.inv(information) @ by_value * by_value).sum(axis=(0, 1)) / n_values
        mean = weights @ at_settings
        if n_runs * (at_settings.max() - mean) < _SPREAD_CLOSE:
            break
        weights = weights * at_settings / mean
    return weights
