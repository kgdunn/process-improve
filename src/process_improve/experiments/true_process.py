# (c) Kevin Dunn, 2010-2026. MIT License.

"""A known process, for simulating the results of a designed experiment.

Before running a design on the plant, it can be run on a process whose true model is
known: simulate the responses, analyze them as if they were real, and compare what
the analysis finds with the truth. That shows what a design can and cannot recover,
such as an interaction aliased with a main effect, or a quadratic too small to detect
at the noise level, before any experiment is spent.

Also see
--------
process_improve.experiments.compare.compare_designs : the same question asked of the design alone.
"""

from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.special import expit

from process_improve._random import check_random_state
from process_improve.experiments.designs_utils import RESERVED_COLUMN_NAMES
from process_improve.experiments.factor import DesignResult
from process_improve.experiments.optimization import _extract_b_and_B

if TYPE_CHECKING:
    from collections.abc import Mapping

#: A column a term multiplies: a factor (``A``), or one level of a factor of three or more labels (``M[S.x]``).
_COLUMN = r"\w+(?:\[S\.[^\]]+\])?"

#: A square, written ``I(A ** 2)`` as the analysis names it, or ``A**2`` or ``A^2``.
_SQUARE = re.compile(rf"I\(\s*({_COLUMN})\s*\*\*\s*2\s*\)|({_COLUMN})\s*(?:\*\*|\^)\s*2")

_TERM_HELP = (
    "a term is 'Intercept', a factor such as 'A', a level of a factor of three or more labels such as "
    "'M[S.x]', a product of two of these such as 'A:B', 'A*B' or 'A:M[S.x]', or a square such as "
    "'I(A ** 2)', 'A**2' or 'A^2'"
)

#: The response distributions a process can have, each with the link from its mean to the model.
_LINKS = {"normal": "identity", "binomial": "logit", "poisson": "log"}

#: numpy draws a Poisson count only for a mean below about 9.2e18 (the int64 range): a log mean of 43.
_LARGEST_LOG_MEAN = 43.0


def _factor(column: str) -> str:
    """Return the factor a term's column belongs to: ``M`` for ``M[S.x]``."""
    return column.split("[", maxsplit=1)[0]


def _factor_name(name: str, term: str) -> str:
    """Return a column used in a term, refusing a factor name that is not an identifier."""
    factor = _factor(name) if re.fullmatch(_COLUMN, name) else name
    if not factor.isidentifier() or factor == "Intercept":
        raise ValueError(f"Cannot read the term {term!r}: {name!r} is not a factor name; {_TERM_HELP}.")
    return name


def _canonical(term: str) -> tuple[str, tuple[str, ...]]:
    """Write a term as ``analyze_experiment`` names it, with the factors it multiplies.

    Raises
    ------
    ValueError
        If the term is not the intercept, a factor, a product of two factors or a square.
    """
    text = str(term).strip()
    if text == "Intercept":
        return text, ()
    square = _SQUARE.fullmatch(text)
    parts = [square.group(1) or square.group(2)] * 2 if square else [p.strip() for p in re.split(r"[:*]", text)]
    if len(parts) == 1:
        return _factor_name(parts[0], text), (parts[0],)
    if len(parts) != 2:
        raise ValueError(f"Cannot use the term {text!r}: only second-order models are simulated; {_TERM_HELP}.")
    first, second = (_factor_name(part, text) for part in parts)
    if "[" in first + second and _factor(first) == _factor(second):
        raise ValueError(
            f"Cannot use the term {text!r}: it multiplies two columns of the factor {_factor(first)!r}, and a model "
            f"has no such term for a factor of labels; {_TERM_HELP}."
        )
    if first == second:
        return f"I({first} ** 2)", (first, first)
    return f"{first}:{second}", (first, second)


def _canonical_coefficients(coefficients: Mapping[str, float]) -> dict[str, float]:
    """Normalize the terms' spellings, refusing a term given twice or a value that is not a number."""
    canonical: dict[str, float] = {}
    seen: dict[tuple[str, ...], str] = {}
    for term, value in coefficients.items():
        name, factors = _canonical(term)
        key = tuple(sorted(factors))
        if key in seen:
            raise ValueError(f"The terms {seen[key]!r} and {term!r} are the same term; give it once.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"The coefficient of {term!r} must be a finite number, not {value!r}.")
        seen[key] = str(term)
        canonical[name] = number
    return canonical


def _coded_frame(design: DesignResult | pd.DataFrame) -> pd.DataFrame:
    """Return a design's factor columns in coded units."""
    if isinstance(design, DesignResult):
        return design.design[list(design.factor_names)]
    if isinstance(design, pd.DataFrame):
        return design[[c for c in design.columns if c not in RESERVED_COLUMN_NAMES]]
    raise TypeError(
        "Pass the design as a DesignResult or a DataFrame of coded factor columns, so the terms can find "
        "their factors by name."
    )


def _is_numeric(column: pd.Series) -> bool:
    """Say whether the analysis treats a column as numbers: booleans and strings are labels.

    The same test as ``analysis._is_numeric``, kept here so that a run sheet, which simulates
    responses, does not import the fitting stack.
    """
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def _label_columns(column: pd.Series) -> dict[str, np.ndarray]:
    """Code a factor of labels as ``analyze_experiment`` codes it.

    Two labels are one column: -1 at the first in sorted order, +1 at the second. Three or more
    are effects coded: a column ``M[S.x]`` for each level but the last, +1 at that level, -1 at
    the last and 0 elsewhere. The levels are a pandas Categorical's categories, in their order,
    else the labels the runs show, sorted.
    """
    name = str(column.name)
    if column.isna().any():
        raise ValueError(f"The factor {name!r} has runs without a level.")
    categorical = isinstance(column.dtype, pd.CategoricalDtype)
    levels = list(column.cat.categories) if categorical else sorted(column.unique(), key=str)
    if len(levels) < 2:
        raise ValueError(
            f"The factor {name!r} shows the one level {levels}, so it cannot be coded; give the column a pandas "
            "Categorical dtype with all its levels."
        )
    if len(levels) == 2:
        return {name: np.where(column == sorted(levels, key=str)[1], 1.0, -1.0)}
    last = (column == levels[-1]).to_numpy(dtype=float)
    return {f"{name}[S.{level}]": (column == level).to_numpy(dtype=float) - last for level in levels[:-1]}


def _check_distribution(distribution: str, sigma: float | None, trials: int) -> float | None:
    """Return the noise level of a normal process (None otherwise), refusing settings that do not fit."""
    if distribution not in _LINKS:
        raise ValueError(f"distribution must be one of {list(_LINKS)}, not {distribution!r}.")
    if isinstance(trials, bool) or not isinstance(trials, numbers.Integral) or trials < 1:
        raise ValueError(f"trials must be a whole number of at least 1, not {trials!r}.")
    if distribution != "binomial" and trials != 1:
        raise ValueError(f"trials is the number of trials of a binomial response; a {distribution} one has none.")
    if distribution != "normal":
        if sigma is not None:
            raise ValueError(f"A {distribution} response's spread follows from its mean; leave sigma unset.")
        return None
    number = float("nan") if sigma is None else float(sigma)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"sigma must be a positive number, not {sigma!r}.")
    return number


@dataclass(frozen=True, eq=False)
class TrueProcess:
    r"""A process with a known second-order model in coded units, and a normal, binomial or Poisson response.

    The model at coded settings :math:`\mathbf{x}` is

    .. math::

        \eta = b_0 + \sum_i b_i x_i + \sum_{i<j} b_{ij} x_i x_j + \sum_i b_{ii} x_i^2,

    with the coefficients named as :func:`analyze_experiment` reports them, so the
    analysis of simulated runs can be set beside the truth term by term. A factor
    of the design that no term names is inert: it has no effect on the response.

    The response is :math:`\eta` plus normal noise of standard deviation :math:`\sigma`
    (``distribution="normal"``); a count of successes out of ``trials``, with success
    probability :math:`1 / (1 + e^{-\eta})` (``"binomial"``, the logit link); or a count
    with mean :math:`e^{\eta}` (``"poisson"``, the log link). The last two are what
    ``analyze_experiment(..., analysis_type="glm", family=...)`` fits.

    A factor of labels is coded as the analysis codes it. Two labels are one column,
    -1 at the first in sorted order and +1 at the second, and its terms use the factor's
    name (``"S"``, ``"A:S"``). Three or more labels are effects coded: the factor has a
    column ``"M[S.x]"`` for each level but the last, +1 at that level, -1 at the last level
    and 0 elsewhere, so the last level's effect is minus the sum of the others. Its levels
    are a pandas Categorical's categories, in their order, else the labels the runs show,
    sorted.

    Parameters
    ----------
    coefficients : mapping of str to float
        The terms and their coefficients. A term is ``"Intercept"``, a factor
        (``"A"``), a level of a factor of three or more labels (``"M[S.x]"``), a
        product of two of these (``"A:B"``, ``"A*B"`` or ``"A:M[S.x]"``) or a square
        (``"I(A ** 2)"``, ``"A**2"`` or ``"A^2"``); each is stored under the name
        ``analyze_experiment`` uses. Terms of third order and above are refused, as
        are a term given twice under two spellings and a product of two columns of
        one factor of labels. For a binomial or Poisson response the coefficients are
        on the link's scale: log odds, or the log of the mean count.
    sigma : float or None, default None
        The standard deviation of the run-to-run noise, in the response's units. A
        normal response needs it; a binomial or Poisson one has none.
    distribution : {"normal", "binomial", "poisson"}, default "normal"
        The distribution of the response at given settings.
    trials : int, default 1
        The number of trials behind each binomial response; 1 gives a 0/1 response.

    Attributes
    ----------
    coefficients : Mapping[str, float]
        The terms under their canonical names, read-only.
    sigma : float or None
        The noise standard deviation of a normal response; None otherwise.
    distribution : str
        The response's distribution.
    trials : int
        The number of trials behind each binomial response.

    Raises
    ------
    ValueError
        If a term cannot be read, a coefficient is not a finite number, ``distribution``
        is not one of the three, a normal response has no positive finite ``sigma``,
        another one has a ``sigma``, or ``trials`` is not a whole number of at least 1
        or is given for a response that is not binomial.

    Examples
    --------
    >>> import pandas as pd
    >>> process = TrueProcess({"Intercept": 62, "A": 4, "B*A": 1.5, "C^2": -2.25}, sigma=0.5)
    >>> dict(process.coefficients)
    {'Intercept': 62.0, 'A': 4.0, 'B:A': 1.5, 'I(C ** 2)': -2.25}
    >>> runs = pd.DataFrame({"A": [-1, 1, 0], "B": [1, 1, 0], "C": [0, 1, -1]})
    >>> process.mean(runs).tolist()
    [56.5, 65.25, 59.75]

    A count of defects with a catalyst of three types: the log of the mean count is
    1.5 + 0.4 A, raised by 0.3 with catalyst ``"x"`` and lowered by 0.5 with ``"y"``,
    so catalyst ``"z"`` raises it by 0.2.

    >>> defects = TrueProcess({"Intercept": 1.5, "A": 0.4, "M[S.x]": 0.3, "M[S.y]": -0.5}, distribution="poisson")
    >>> runs = pd.DataFrame({"A": [0, 0, 0, 1], "M": ["x", "y", "z", "z"]})
    >>> defects.mean(runs).round(2).tolist()
    [6.05, 2.72, 5.47, 8.17]
    """

    coefficients: Mapping[str, float]
    sigma: float | None = None
    distribution: str = "normal"
    trials: int = 1  # shortcut: one number of trials for every run; accept one per run when a design needs it

    def __post_init__(self) -> None:
        """Normalize the terms and freeze them; check the response's distribution and its settings."""
        object.__setattr__(self, "coefficients", MappingProxyType(_canonical_coefficients(self.coefficients)))
        object.__setattr__(self, "sigma", _check_distribution(self.distribution, self.sigma, self.trials))
        object.__setattr__(self, "trials", int(self.trials))

    @property
    def factors(self) -> tuple[str, ...]:
        """Return the factors the terms use, in the order they first appear."""
        names: dict[str, None] = {}
        for term in self.coefficients:
            for column in _canonical(term)[1]:
                names[_factor(column)] = None
        return tuple(names)

    def _linear_predictor(self, design: DesignResult | pd.DataFrame) -> np.ndarray:
        """Return the model's value at each run: the mean of a normal response, else its link."""
        frame = _coded_frame(design)
        names = [str(c) for c in frame.columns]
        missing = [f for f in self.factors if f not in names]
        if missing:
            raise ValueError(f"The process uses the factor(s) {missing}, which the design does not have: {names}.")
        columns: dict[str, np.ndarray] = {}
        for name in self.factors:
            column = frame[name]
            columns.update({name: column.to_numpy(dtype=float)} if _is_numeric(column) else _label_columns(column))
        unknown = [term for term in self.coefficients if not set(_canonical(term)[1]) <= columns.keys()]
        if unknown:
            raise ValueError(
                f"The term(s) {unknown} use a column the runs do not give; they give {list(columns)}. A factor of two "
                "labels is one column, named as the factor; one of three or more labels has a column 'M[S.x]' for "
                "each level but the last."
            )
        terms = [{"term": term, "coefficient": value} for term, value in self.coefficients.items()]
        intercept, linear, quadratic = _extract_b_and_B(terms, list(columns))
        x = pd.DataFrame(columns, index=frame.index).to_numpy(dtype=float)
        return intercept + x @ linear + np.einsum("ij,jk,ik->i", x, quadratic, x)

    def mean(self, design: DesignResult | pd.DataFrame) -> np.ndarray:
        """Return the noise-free response at each run of a design: its expected value.

        Parameters
        ----------
        design : DesignResult or pandas.DataFrame
            The runs in coded units: a :class:`DesignResult` (its coded ``design``) or
            a DataFrame with a column per factor; ``RunOrder`` and ``Block`` are
            ignored. A factor of labels keeps its labels.

        Returns
        -------
        numpy.ndarray
            One value per run: the mean response, the expected number of successes
            out of ``trials``, or the mean count.

        Raises
        ------
        ValueError
            If a term uses a factor the design does not have, or a column its coding
            does not give (see the class description); a factor of labels shows one
            level or a missing one; or a Poisson mean is too large to draw (its log
            above 43).
        TypeError
            If the design is not a DesignResult or a DataFrame.
        """
        eta = self._linear_predictor(design)
        if self.distribution == "binomial":
            return self.trials * expit(eta)
        if self.distribution == "poisson":
            if np.max(eta, initial=-np.inf) > _LARGEST_LOG_MEAN:
                raise ValueError(
                    f"The log of the mean count reaches {np.max(eta):.4g} at a run, above the {_LARGEST_LOG_MEAN:g} "
                    "for which a count can be drawn; a Poisson process's coefficients are on the log scale."
                )
            return np.exp(eta)
        return eta

    def simulate(
        self,
        design: DesignResult | pd.DataFrame,
        *,
        random_state: int | np.random.Generator | None = None,
    ) -> pd.Series:
        """Return simulated responses: a draw from the response's distribution at each run.

        Parameters
        ----------
        design : DesignResult or pandas.DataFrame
            The runs in coded units, as for :meth:`mean`.
        random_state : int, numpy.random.Generator or None
            Seed or generator for the draws; the same integer gives the same responses.
            ``None`` draws fresh responses on every call.

        Returns
        -------
        pandas.Series
            One response per run, named ``"y"``, on the design's index: the mean plus
            normal noise, a count of successes out of ``trials``, or a count.
        """
        frame = _coded_frame(design)
        mean = self.mean(design)
        rng = check_random_state(random_state)
        if self.sigma is not None:  # a normal response
            values = mean + rng.normal(0.0, self.sigma, len(frame))
        elif self.distribution == "binomial":
            values = rng.binomial(self.trials, mean / self.trials).astype(float)
        else:
            values = rng.poisson(mean).astype(float)
        return pd.Series(values, index=frame.index, name="y")
