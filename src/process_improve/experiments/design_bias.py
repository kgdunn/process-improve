# (c) Kevin Dunn, 2010-2026. MIT License.
r"""The bias of a fitted polynomial when the true function is of higher degree, and the moments that set it.

A design fitted with the polynomial of degree :math:`d_1` in its :math:`p_1` terms :math:`x_1`,
when the truth also has the terms :math:`x_2` up to degree :math:`d_2`, gives the fitted values a
bias as well as a variance. Averaged over a region :math:`R` of interest with uniform weight, and
scaled by :math:`N/\sigma^2` (Box and Draper 2007, chapter 13 and Appendix 13B):

- the integrated variance :math:`V = \mathrm{tr}(\mu_{11} M_{11}^{-1})`;
- the integrated squared bias
  :math:`B = \alpha_2^\top (A^\top \mu_{11} A - \mu_{12}^\top A - A^\top \mu_{12} + \mu_{22})\,\alpha_2`,
  with :math:`\alpha_2 = N^{1/2}\beta_2/\sigma` the omitted coefficients and
  :math:`A = M_{11}^{-1} M_{12}` the design's alias matrix;
- and their sum :math:`M = V + B`, the integrated mean squared error.

Here :math:`M_{ij} = X_i^\top X_j / N` are the *design moments* and :math:`\mu_{ij}` the *region
moments*, the averages of the same products of terms over :math:`R`. :math:`B` is smallest, for
every :math:`\beta_2`, when :math:`A = \mu_{11}^{-1}\mu_{12}`: the *all-bias* condition, which a
design meets when its moments up to order :math:`d_1 + d_2` equal the region's.

The lack-of-fit test of the fitted model sees the omitted terms through what the fitted terms
leave of them, :math:`X_{2.1} = X_2 - X_1 A`: its mean square has expectation
:math:`\sigma^2 + \beta_2^\top X_{2.1}^\top X_{2.1}\beta_2 / f`, with :math:`f` its degrees of
freedom (section 13.7). A combination of :math:`\beta_2` that :math:`X_{2.1}^\top X_{2.1}` sends
to 0 cannot be detected.

The regions are the unit sphere (with its inside) and the cube :math:`[-1, 1]^k`, in coded units.
The unit sphere is Box and Draper's region of interest, of radius 1, and lies inside the cube. The
``region="spherical"`` of :func:`~process_improve.experiments.evaluate.evaluate_design` is another ball, of
radius :math:`\sqrt{k}`, through the cube's corners: averages over the two are not comparable.
The average of :math:`\prod_i x_i^{e_i}` over the cube is :math:`\prod_i 1/(e_i + 1)`, and over the
sphere :math:`\prod_i (e_i - 1)!! / \prod_{j=1}^{|e|/2} (k + 2j)`, when every :math:`e_i` is even;
it is 0 otherwise.

Examples
--------
The second- and fourth-order moments of the unit sphere in three factors, 1/5, 3/35 and 1/35
(Box and Draper 2007, Example 13.2):

>>> moments = region_moments(["A", "B", "C"], degree=2)
>>> pairs = [("A", "A"), ("I(A ** 2)", "I(A ** 2)"), ("I(A ** 2)", "I(B ** 2)")]
>>> [round(35 * float(moments.loc[pair]), 6) for pair in pairs]
[7.0, 3.0, 1.0]

References
----------
Box, G.E.P. and Draper, N.R. (2007) *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
edition, Wiley, chapter 13 and Appendix 13B.
"""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from process_improve._warnings import user_stacklevel
from process_improve.experiments.designs_utils import RESERVED_COLUMN_NAMES
from process_improve.experiments.evaluate import _CODED_LIMIT_FLOOR
from process_improve.experiments.factor import DesignResult
from process_improve.experiments.variance_dispersion import _monomials, _sphere_moments

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

#: The regions whose moments are known exactly.
REGIONS = ("spherical", "cuboidal")
#: What :func:`integrated_bias` calls each region in its result.
_REGION_WORDS = {
    "spherical": "the ball of radius 1 about the center, in coded units",
    "cuboidal": "the cube from -1 to 1 on each factor, in coded units",
}
#: Most entries of the exponent table a moment matrix is built from: its terms squared times the factors.
_MAX_EXPONENTS = 20_000_000
#: Decimals a setting is rounded to before distinct design points are counted, as ``evaluate_design`` does.
_POINT_DECIMALS = 10
#: A residual column's entries below this fraction of its omitted term's largest value are rounding.
_ROUNDING = 1e-12


def _exponents(n_factors: int, low: int, high: int) -> np.ndarray:
    """Return the exponents of every monomial of degree ``low`` to ``high``, a row each.

    Within a degree, pure powers come first, then products of two factors, and so on, as Box and
    Draper order the terms (x1^2, x2^2, x1 x2).
    """
    rows = []
    for degree in range(low, high + 1):
        combos = sorted(itertools.combinations_with_replacement(range(n_factors), degree), key=lambda c: len(set(c)))
        rows += [np.bincount(np.array(combo, dtype=int), minlength=n_factors) for combo in combos]
    return np.array(rows, dtype=int).reshape(-1, n_factors)


def _labels(exponents: np.ndarray, names: Sequence[str]) -> list[str]:
    """Name each monomial as a model formula names it: ``Intercept``, ``A``, ``A:B``, ``I(A ** 2)``."""
    labels = []
    for row in exponents:
        parts = [
            name if power == 1 else f"I({name} ** {power})" for name, power in zip(names, row, strict=True) if power
        ]
        labels.append(":".join(parts) or "Intercept")
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise ValueError(f"The factors' names {list(names)} give terms of one name, {repeated}; rename the factors.")
    return labels


def _region_averages(exponents: np.ndarray, region: str) -> np.ndarray:
    """Return the average of each monomial over the unit sphere with its inside, or the cube [-1, 1]^k."""
    if region == "cuboidal":
        return np.where(np.any(exponents % 2, axis=1), 0.0, np.prod(1.0 / (exponents + 1.0), axis=1))
    k = exponents.shape[1]  # over the ball, the surface's average times E[r^|e|] = k / (k + |e|)
    return _sphere_moments(exponents) * k / (k + exponents.sum(axis=1))


def _check_degrees(n_factors: int, degree: int, true_degree: int | None = None) -> None:
    """Refuse degrees that are not whole numbers in order, or that give too many terms."""
    given = [degree] if true_degree is None else [degree, true_degree]
    if not all(isinstance(d, numbers.Integral) and not isinstance(d, bool) and d >= 0 for d in given):
        raise ValueError(f"A degree must be a whole number of at least 0; got {given}.")
    if true_degree is not None and true_degree <= degree:
        raise ValueError(f"true_degree must be above degree, {degree}; got {true_degree}.")
    highest = max(given)
    n_terms = math.comb(n_factors + highest, highest)
    if n_terms**2 * n_factors > _MAX_EXPONENTS:
        raise ValueError(
            f"A polynomial of degree {highest} in {n_factors} factors has {n_terms} terms: too many for its moment "
            f"matrix here ({n_terms}^2 products of {n_factors} exponents, more than {_MAX_EXPONENTS:,})."
        )


def region_moments(factors: int | Sequence[str], degree: int, region: str = "spherical") -> pd.DataFrame:
    """Return the moment matrix of a region: the average of each product of two polynomial terms.

    The terms are the monomials of degree 0 to ``degree`` in the factors, so the matrix holds the
    region's moments up to order ``2 * degree``; the weight is uniform over the region.

    Parameters
    ----------
    factors : int or sequence of str
        The factors' names, or their number for ``x1``, ``x2``, ...
    degree : int
        The highest degree of a term.
    region : {"spherical", "cuboidal"}, default "spherical"
        The unit sphere with its inside, or the cube from -1 to 1 on each factor, in coded units.
        The sphere has radius 1; the spherical region of :func:`evaluate_design` has radius
        ``sqrt(k)`` for ``k`` factors.

    Returns
    -------
    pandas.DataFrame
        The moment matrix, its rows and columns named by the terms as a model formula names them.

    Raises
    ------
    ValueError
        If the region is unknown, the factors are not distinct names, the degree is not a whole
        number of at least 0, or the polynomial has too many terms to compute its moments here.

    Examples
    --------
    The cube's second, fourth and mixed fourth moments, 1/3, 1/5 and 1/9 (Box and Draper 2007,
    Appendix 7H):

    >>> moments = region_moments(2, degree=2, region="cuboidal")
    >>> pairs = [("x1", "x1"), ("I(x1 ** 2)", "I(x1 ** 2)"), ("I(x1 ** 2)", "I(x2 ** 2)")]
    >>> [round(float(moments.loc[pair]), 6) for pair in pairs]
    [0.333333, 0.2, 0.111111]
    """
    names = _factor_names(factors)
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}; got {region!r}.")
    _check_degrees(len(names), degree)
    exponents = _exponents(len(names), 0, degree)
    labels = _labels(exponents, names)
    return pd.DataFrame(_moment_matrix(exponents, region), index=labels, columns=labels)


def _moment_matrix(exponents: np.ndarray, region: str) -> np.ndarray:
    """Return the region's average of each product of two monomials, a row at a time to keep memory small."""
    return np.array([_region_averages(row + exponents, region) for row in exponents])


def _factor_names(factors: int | Sequence[str]) -> list[str]:
    """Return the factors' names, refusing a count below 1 or names that repeat."""
    if isinstance(factors, numbers.Integral) and not isinstance(factors, (bool, np.bool_)):
        if factors < 1:
            raise ValueError(f"Give at least one factor; got {factors}.")
        return [f"x{i}" for i in range(1, int(factors) + 1)]
    names: list = []
    if not isinstance(factors, (str, bool, np.bool_, numbers.Number)):
        try:
            names = list(cast("Iterable[Any]", factors))
        except TypeError:
            names = []
    if not names or len(set(names)) != len(names) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"factors must be a number, or distinct names; got {factors!r}.")
    return names


def _runs(design: pd.DataFrame | DesignResult, factors: Sequence[str] | None) -> tuple[np.ndarray, list[str]]:
    """Return the coded settings of the design's factors, refusing what is not a finite number."""
    if isinstance(design, DesignResult):  # its coded settings, and its factors
        design, factors = pd.DataFrame(design.design), list(design.factor_names) if factors is None else factors
    if isinstance(factors, str):
        raise TypeError(f"factors must be a list of column names, not the string {factors!r}.")
    names = [c for c in design.columns if c not in RESERVED_COLUMN_NAMES] if factors is None else list(factors)
    if not all(isinstance(name, str) for name in names):
        raise ValueError(f"The factors must be columns named by strings; got {names}.")
    missing = [name for name in names if name not in design.columns]
    if missing or not names:
        raise ValueError(f"The design has no column {missing[0]!r}." if missing else "The design has no factors.")
    flags = [name for name in names if pd.api.types.is_bool_dtype(design[name])]
    if flags:
        raise ValueError(f"The factors {flags} hold True and False; give their coded settings as numbers.")
    try:
        x = design[names].to_numpy(dtype=float)
    except (TypeError, ValueError):
        x = np.full((1, 1), np.nan)
    if not np.isfinite(x).all() or len(x) == 0:
        raise ValueError(f"The factors {names} must hold finite numbers in every run, as coded settings do.")
    return x, _factor_names(names)


def design_moments(
    design: pd.DataFrame | DesignResult, degree: int, factors: Sequence[str] | None = None
) -> pd.DataFrame:
    r"""Return the moment matrix of a design, :math:`X^\top X / N`, for the polynomial of a degree.

    Parameters
    ----------
    design : pandas.DataFrame or DesignResult
        The runs, in coded units; a ``DesignResult`` gives its coded settings.
    degree : int
        The highest degree of a term.
    factors : sequence of str or None, default None
        The factor columns; every column but ``RunOrder``, ``Block`` and ``WholePlot`` when ``None``.

    Returns
    -------
    pandas.DataFrame
        The moment matrix, with the rows and columns of :func:`region_moments`.

    Raises
    ------
    ValueError
        If a factor is missing or holds a value that is not a finite number, the degree is not a
        whole number of at least 0, or the polynomial has too many terms to compute its moments.
    TypeError
        If ``factors`` is one string.

    Examples
    --------
    A two-level factorial at :math:`\pm 0.2^{1/2}` has the second moments of the unit sphere in
    three factors (Box and Draper 2007, Example 13.1):

    >>> import itertools
    >>> runs = pd.DataFrame(list(itertools.product([-0.2**0.5, 0.2**0.5], repeat=3)), columns=["A", "B", "C"])
    >>> round(float(design_moments(runs, degree=1).loc["A", "A"]), 6)
    0.2
    """
    x, names = _runs(design, factors)
    _check_degrees(len(names), degree)
    exponents = _exponents(len(names), 0, degree)
    labels = _labels(exponents, names)
    model = _monomials(x, exponents)
    return pd.DataFrame(model.T @ model / len(x), index=labels, columns=labels)


def _split_models(
    design: pd.DataFrame | DesignResult, degree: int, true_degree: int, factors: Sequence[str] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Return the runs, the exponents of the fitted and omitted terms, and their labels."""
    x, names = _runs(design, factors)
    _check_degrees(len(names), degree, true_degree)
    fitted = _exponents(len(names), 0, degree)
    omitted = _exponents(len(names), degree + 1, true_degree)
    x1 = _monomials(x, fitted)
    if np.linalg.matrix_rank(x1) < x1.shape[1]:
        raise ValueError(
            f"The design's {len(x)} runs cannot fit the polynomial of degree {degree} in {names}, "
            f"its {x1.shape[1]} terms: X'X is singular."
        )
    return x, fitted, omitted, names, _labels(fitted, names), _labels(omitted, names)


def _omitted_coefficients(coefficients: Mapping[str, float] | None, labels: list[str]) -> np.ndarray | None:
    """Return the coefficients of the omitted terms in their order, 0 for one not given."""
    if coefficients is None:
        return None
    unknown = [term for term in coefficients if term not in labels]
    if unknown:
        raise ValueError(f"coefficients names {unknown}, not an omitted term; the omitted terms are {labels}.")
    values = np.array([coefficients.get(term, 0.0) for term in labels], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("coefficients must be finite numbers.")
    return values


def integrated_bias(
    design: pd.DataFrame | DesignResult,
    degree: int = 1,
    true_degree: int = 2,
    region: str = "spherical",
    *,
    factors: Sequence[str] | None = None,
    coefficients: Mapping[str, float] | None = None,
    sigma: float = 1.0,
) -> dict[str, Any]:
    r"""Return the integrated variance and squared bias of a fitted polynomial, and the all-bias condition.

    The design is fitted with the polynomial of degree ``degree``; the truth also has the terms of
    degree ``degree + 1`` to ``true_degree``. The averages are over the ``region`` with uniform
    weight, scaled by :math:`N/\sigma^2` (see the module notes).

    Parameters
    ----------
    design : pandas.DataFrame or DesignResult
        The runs, in coded units; a ``DesignResult`` gives its coded settings.
    degree : int, default 1
        The degree of the fitted polynomial.
    true_degree : int, default 2
        The degree of the true polynomial, above ``degree``.
    region : {"spherical", "cuboidal"}, default "spherical"
        The region the averages are taken over, as in :func:`region_moments`: the sphere has radius
        1, not the ``sqrt(k)`` of :func:`evaluate_design`'s spherical region.
    factors : sequence of str or None, default None
        The factor columns; every column but ``RunOrder``, ``Block`` and ``WholePlot`` when ``None``.
    coefficients : mapping of str to float or None, default None
        The true coefficients :math:`\beta_2` of the omitted terms, named as ``omitted_terms``
        names them, 0 for a term left out. With them the result also has the squared bias.
    sigma : float, default 1.0
        The standard deviation of a run's error, in the response's units.

    Returns
    -------
    dict
        - ``variance``: :math:`V`, the integrated variance.
        - ``region``: the region the averages are over, in words, with its size in coded units.
        - ``fitted_terms`` and ``omitted_terms``: the terms of :math:`x_1` and :math:`x_2`.
        - ``alias_matrix``: :math:`A = M_{11}^{-1} M_{12}`, the design's, a DataFrame.
        - ``region_alias_matrix``: :math:`\mu_{11}^{-1}\mu_{12}`, the alias matrix an all-bias design has.
        - ``all_bias``: whether the two are equal (to 1e-9), so that :math:`B` is the smallest any
          design gives.
        - ``all_bias_distance``: the largest difference between their entries, for a design whose
          settings are rounded (a design printed to six digits is about 1e-6 from all-bias).
        - ``bias_matrix``: :math:`A^\top \mu_{11} A - \mu_{12}^\top A - A^\top \mu_{12} + \mu_{22}`, so
          that :math:`B = \alpha_2^\top` ``bias_matrix`` :math:`\alpha_2`.
        - With ``coefficients``: ``squared_bias``, :math:`B`, and ``mean_squared_error``, :math:`M = V + B`.

    Raises
    ------
    ValueError
        If the degrees are not whole numbers with ``true_degree`` above ``degree``, the design
        cannot fit the fitted polynomial, the region is unknown, a coefficient names a term that is
        not omitted, or ``sigma`` is not positive.
    TypeError
        If ``factors`` is one string.

    Warns
    -----
    UserWarning
        When a setting lies far outside the coded region, as settings in actual units do.

    Examples
    --------
    Exercise 13.1: the six runs :math:`\pm a, \pm b, 0, 0` with :math:`a^2 + b^2 = 1` and
    :math:`a^4 + b^4 = 0.6` meet the all-bias condition for a straight line over [-1, 1] when the
    truth is cubic:

    >>> a = ((1 - 0.2**0.5) / 2) ** 0.5
    >>> runs = pd.DataFrame({"x": [-a, -(1 - a**2) ** 0.5, 0, 0, (1 - a**2) ** 0.5, a]})
    >>> found = integrated_bias(runs, degree=1, true_degree=3, region="cuboidal")
    >>> found["all_bias"], found["omitted_terms"], round(found["variance"], 4)
    (True, ['I(x ** 2)', 'I(x ** 3)'], 2.0)
    """
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}; got {region!r}.")
    if not (isinstance(sigma, numbers.Real) and not isinstance(sigma, bool) and np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number; got {sigma!r}.")
    x, fitted, omitted, names, fitted_labels, omitted_labels = _split_models(design, degree, true_degree, factors)
    if np.abs(x).max() > max(_CODED_LIMIT_FLOOR, 2 ** (len(names) / 4), np.sqrt(len(names))):
        warnings.warn(
            f"integrated_bias expects settings in coded units, where the region is, but a setting reaches "
            f"|x| = {np.abs(x).max():g}. Pass the DesignResult, or code the columns first.",
            category=UserWarning,
            stacklevel=user_stacklevel(),
        )
    beta = _omitted_coefficients(coefficients, omitted_labels)
    x1, x2 = _monomials(x, fitted), _monomials(x, omitted)
    n_runs = len(x)
    m11, m12 = x1.T @ x1 / n_runs, x1.T @ x2 / n_runs
    mu = _moment_matrix(np.vstack([fitted, omitted]), region)
    p1 = len(fitted)
    mu11, mu12, mu22 = mu[:p1, :p1], mu[:p1, p1:], mu[p1:, p1:]
    alias = np.linalg.solve(m11, m12)
    region_alias = np.linalg.solve(mu11, mu12)
    bias = alias.T @ mu11 @ alias - mu12.T @ alias - alias.T @ mu12 + mu22
    found: dict[str, Any] = {
        "variance": float(np.trace(np.linalg.solve(m11, mu11))),
        "region": _REGION_WORDS[region],
        "fitted_terms": fitted_labels,
        "omitted_terms": omitted_labels,
        "alias_matrix": pd.DataFrame(alias, index=fitted_labels, columns=omitted_labels),
        "region_alias_matrix": pd.DataFrame(region_alias, index=fitted_labels, columns=omitted_labels),
        "all_bias": bool(np.allclose(alias, region_alias, rtol=1e-9, atol=1e-9)),
        "all_bias_distance": float(np.abs(alias - region_alias).max(initial=0.0)),
        "bias_matrix": pd.DataFrame((bias + bias.T) / 2, index=omitted_labels, columns=omitted_labels),
    }
    if beta is not None:
        scaled = np.sqrt(n_runs) * beta / sigma  # Box and Draper's alpha_2
        found["squared_bias"] = float(scaled @ found["bias_matrix"].to_numpy() @ scaled)
        found["mean_squared_error"] = found["variance"] + found["squared_bias"]
    return found


def all_bias_levels(n_runs: int, degree: int = 1, true_degree: int = 2) -> list[float]:
    r"""Return the levels of a design in one factor that meets the all-bias condition over [-1, 1].

    A design meets the condition when its moments up to order :math:`d_1 + d_2` equal the region's
    (module docstring). Runs in pairs :math:`\pm a_j` about the center give every odd moment 0, which
    leaves one equation for each even order :math:`2m` up to :math:`d_1 + d_2`:
    :math:`\sum_j a_j^{2m} = (N/2)/(2m + 1)`, the line's average of :math:`x^{2m}` being
    :math:`1/(2m + 1)`. With as many pairs as equations, :math:`e = \lfloor (d_1 + d_2)/2 \rfloor`,
    and the other :math:`N - 2e` runs at the center, the equations fix the :math:`a_j^2` as the
    roots of one polynomial (Newton's identities). More pairs leave a family of designs; Box and
    Draper's answer to Exercise 13.1 puts the extra pair at the center too (Box and Draper 2007,
    section 13.6 and Appendix 13B).

    Such a design exists for :math:`e` of 0 or 1 with any :math:`N`; for :math:`e = 2` with :math:`N`
    of 4 to 7; for :math:`e = 3` with 6 to 8; for :math:`e = 4` with 9 or 10; and for no :math:`e` of
    5 or more that was tried (to 30, exactly). With two or more pairs :math:`N` is at most
    :math:`3.6e`: the :math:`a_j^2` have mean :math:`c/3` and mean square :math:`c/5`, with
    :math:`c = N/(2e)`, and a variance of at least 0 needs :math:`c \le 9/5`. Repeating an all-bias
    design gives a larger one, as copies keep its moments.

    Parameters
    ----------
    n_runs : int
        :math:`N`, the runs, at least :math:`2e`.
    degree : int, default 1
        :math:`d_1`, the degree of the polynomial fitted.
    true_degree : int, default 2
        :math:`d_2`, the degree of the true polynomial, above ``degree``.

    Returns
    -------
    list[float]
        The :math:`N` levels in coded units, in increasing order. With one pair and more than 6 runs
        the pair lies beyond 1, at :math:`\pm\sqrt{N/6}`: two of eight runs at :math:`\pm 1.155` for a
        straight line against a quadratic, the other six at the center.

    Raises
    ------
    ValueError
        If the degrees are not whole numbers with ``true_degree`` above ``degree``, ``n_runs`` is
        below :math:`2e` or 1, or no such design has ``n_runs`` runs: the roots are not real and
        positive.

    Examples
    --------
    Exercise 13.1: six runs for a straight line over [-1, 1] when the truth is cubic. The answer's
    :math:`a = 0.5257` and :math:`b = 0.8507`, with two runs at the center:

    >>> levels = all_bias_levels(6, degree=1, true_degree=3)
    >>> [round(level, 4) for level in levels]
    [-0.8507, -0.5257, 0.0, 0.0, 0.5257, 0.8507]
    >>> integrated_bias(pd.DataFrame({"x": levels}), degree=1, true_degree=3)["all_bias"]
    True
    """
    if true_degree is None:  # _check_degrees reads None as no true polynomial
        raise ValueError(f"true_degree must be a whole number above degree, {degree}; got None.")
    _check_degrees(1, degree, true_degree)
    n_pairs = (degree + true_degree) // 2
    fewest = max(1, 2 * n_pairs)
    if not (isinstance(n_runs, numbers.Integral) and not isinstance(n_runs, bool) and n_runs >= fewest):
        raise ValueError(
            f"An all-bias design for degree {degree} against {true_degree} puts {2 * n_pairs} runs in pairs about "
            f"the center, so it needs a whole number of runs of at least {fewest}; got {n_runs!r}."
        )
    n_center = int(n_runs) - 2 * n_pairs
    if n_pairs >= 2 and 5 * n_runs > 18 * n_pairs:  # in whole numbers, so a huge n_runs does not overflow a float
        raise ValueError(
            f"No design of {n_runs} runs, {n_pairs} pairs about the center and {n_center} at it, has the line's "
            f"moments up to order {degree + true_degree}: with {n_pairs} pairs it has at most {18 * n_pairs // 5} "
            "runs. Repeating an all-bias design of fewer runs keeps its moments."
        )
    power_sums = [n_runs / 2 / (2 * m + 1) for m in range(1, n_pairs + 1)]
    elementary = [1.0]  # of the squared distances, from their power sums (Newton's identities)
    for m in range(1, n_pairs + 1):
        elementary.append(sum((-1) ** (i - 1) * elementary[m - i] * power_sums[i - 1] for i in range(1, m + 1)) / m)
    coefficients = [(-1) ** m * value for m, value in enumerate(elementary)]
    # with many pairs the identities overflow a float; that is refused as a root that is not positive
    squares = np.roots(coefficients) if np.isfinite(coefficients).all() else np.full(1, np.nan)
    if not (np.allclose(squares.imag, 0.0, atol=1e-9) and np.all(squares.real > 0)):
        raise ValueError(
            f"No design of {n_runs} runs, {n_pairs} pairs about the center and {n_center} at it, has the line's "
            f"moments up to order {degree + true_degree}: the squared distances would not be real and positive."
        )
    distances = sorted(float(np.sqrt(value)) for value in squares.real)
    return [-d for d in reversed(distances)] + [0.0] * n_center + distances


def lack_of_fit_detectability(
    design: pd.DataFrame | DesignResult,
    degree: int = 1,
    true_degree: int = 2,
    *,
    factors: Sequence[str] | None = None,
    coefficients: Mapping[str, float] | None = None,
    sigma: float = 1.0,
) -> dict[str, Any]:
    r"""Return what a lack-of-fit test of a fitted polynomial can see of the omitted terms.

    The fitted terms :math:`X_1` take up part of each omitted term; the test sees the rest,
    :math:`X_{2.1} = X_2 - X_1 (X_1^\top X_1)^{-1} X_1^\top X_2`, and the lack-of-fit mean square
    has expectation :math:`\sigma^2 + \beta_2^\top X_{2.1}^\top X_{2.1} \beta_2 / f` (Box and Draper
    2007, section 13.7).

    Parameters
    ----------
    design : pandas.DataFrame or DesignResult
        The runs, in coded units; a ``DesignResult`` gives its coded settings.
    degree : int, default 1
        The degree of the fitted polynomial.
    true_degree : int, default 2
        The degree of the true polynomial, above ``degree``.
    factors : sequence of str or None, default None
        The factor columns; every column but ``RunOrder``, ``Block`` and ``WholePlot`` when ``None``.
    coefficients : mapping of str to float or None, default None
        The true coefficients :math:`\beta_2` of the omitted terms, 0 for a term left out. With
        them the result also has the expected lack-of-fit mean square.
    sigma : float, default 1.0
        The standard deviation of a run's error.

    Returns
    -------
    dict
        - ``residual_columns``: :math:`X_{2.1}`, a DataFrame, a column per omitted term.
        - ``noncentrality_matrix``: :math:`X_{2.1}^\top X_{2.1}`, so that the test's noncentrality
          is :math:`\beta_2^\top X_{2.1}^\top X_{2.1}\beta_2/\sigma^2`.
        - ``lack_of_fit_df``: :math:`f`, the distinct design points less the fitted terms; 0 when
          the design has no lack-of-fit test.
        - With ``coefficients``: ``expected_lack_of_fit_mean_square``, None when ``f`` is 0.

    Raises
    ------
    ValueError
        As :func:`integrated_bias`.
    TypeError
        If ``factors`` is one string.

    Examples
    --------
    The :math:`2^2` factorial sees :math:`\beta_{12}` and none of the pure quadratics (Box and
    Draper 2007, Table 13.3, design A):

    >>> runs = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1]})
    >>> found = lack_of_fit_detectability(runs, coefficients={"A:B": 1.0})
    >>> found["noncentrality_matrix"].to_numpy().tolist(), found["expected_lack_of_fit_mean_square"]
    ([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], 5.0)
    """
    if not (isinstance(sigma, numbers.Real) and not isinstance(sigma, bool) and np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number; got {sigma!r}.")
    x, fitted, omitted, _, _, omitted_labels = _split_models(design, degree, true_degree, factors)
    beta = _omitted_coefficients(coefficients, omitted_labels)
    x1, x2 = _monomials(x, fitted), _monomials(x, omitted)
    residual = x2 - x1 @ np.linalg.lstsq(x1, x2, rcond=None)[0]
    residual[np.abs(residual) < _ROUNDING * np.abs(x2).max(axis=0)] = 0.0  # rounding, where the fit is exact
    noncentrality = residual.T @ residual
    df = len(np.unique(np.round(x, _POINT_DECIMALS) + 0.0, axis=0)) - len(fitted)
    found: dict[str, Any] = {
        "residual_columns": pd.DataFrame(residual, index=design.index, columns=omitted_labels),
        "noncentrality_matrix": pd.DataFrame(noncentrality, index=omitted_labels, columns=omitted_labels),
        "lack_of_fit_df": df,
    }
    if beta is not None:
        found["expected_lack_of_fit_mean_square"] = (
            float(sigma**2 + beta @ noncentrality @ beta / df) if df > 0 else None
        )
    return found
