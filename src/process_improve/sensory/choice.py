# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Discrete choice experiments: the design of the choice sets, and the conditional logit fit.

A respondent sees a set of product profiles and picks one. Under the conditional (multinomial)
logit model (McFadden, 1974), profile :math:`j` of a set, with coded attributes :math:`x_j`, is
picked with probability :math:`p_j \propto \exp(x_j^\top \beta)`, and one answer to that set adds

.. math::

    M(\beta) = \sum_j p_j x_j x_j^\top - \Big(\sum_j p_j x_j\Big) \Big(\sum_j p_j x_j\Big)^\top

to the information on the part-worths :math:`\beta`. The D-error of a design is
:math:`\det(\sum_{\text{sets}} M)^{-1/K}` for :math:`K` part-worths (Huber and Zwerina, 1996): the
:math:`K`-th root of the determinant of the covariance matrix an efficient estimate would have from
one answer to each set. It is the geometric mean of the part-worths' variances when the estimates
are uncorrelated. Otherwise it is less than that mean, so its square root is less than a typical
standard error; the part-worths of one attribute's levels are nearly always correlated.
The information depends on :math:`\beta`, so a design is made for the part-worths expected: for
one guess (a *local* design; *utility-neutral* when the guess is zero), or on average over a prior
distribution on them, the Bayesian D-error (Sandor and Wedel, 2001).

An attribute given as categorical has one part-worth per level, adding to zero (effects coding);
one given as continuous has one part-worth per unit. An interaction of two attributes adds the
products of their coded columns. With an opt-out, each set also offers "none of these": an
alternative with no attributes (every coded column zero) and a part-worth of its own.

References
----------
Huber, J. and Zwerina, K. (1996), The importance of utility balance in efficient choice designs,
*Journal of Marketing Research* 33(3), 307-317.

Kessels, R., Goos, P. and Vandebroek, M. (2006), A comparison of criteria to design efficient
choice experiments, *Journal of Marketing Research* 43(3), 409-419.

McFadden, D. (1974), Conditional logit analysis of qualitative choice behavior, in *Frontiers in
Econometrics* (ed. P. Zarembka), Academic Press, 105-142.

Sandor, Z. and Wedel, M. (2001), Designing conjoint choice experiments using managers' prior
beliefs, *Journal of Marketing Research* 38(4), 430-444.

Zwerina, K., Huber, J. and Kuhfeld, W. F. (1996), A general method for constructing efficient
choice designs, working paper, Fuqua School of Business, Duke University.
"""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import qmc

from process_improve._linalg import is_negligible
from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.experiments.factor import Factor, FactorType
from process_improve.sensory._conditional_logit import NoFiniteEstimateError, fit_conditional_logit, is_determined
from process_improve.sensory.maxdiff import _check_columns, _clusters, _task_numbers
from process_improve.univariate.metrics import _check_probability

#: Random starts of the search: for one guess of the part-worths, and for a prior distribution on them.
_STARTS_LOCAL, _STARTS_BAYES = 100, 10
#: Points of the prior the search averages over, and the fresh points the D-error returned is averaged over.
_DRAWS, _CHECK_DRAWS = 128, 4096
#: An exchange must lower the D-error by more than this fraction to be made.
_GAIN = 1e-9
#: A Bayesian D-error is flagged when its standard error over the sample is above this fraction of it.
_UNSTEADY = 0.05
#: Tries at drawing a profile that is allowed and not yet in its set.
_TRIES = 1000
#: The most profiles whose rank is checked when combinations are forbidden.
_MOST_PROFILES = 100_000

_Attributes = Sequence[Factor | Mapping[str, Any]]
_Rules = list[tuple[np.ndarray, np.ndarray]]
#: The part-worth of "none of these", and its label in ``part_worths``.
_OPT_OUT = "opt_out"


class _Model(NamedTuple):
    """The attributes, the part-worths' names, the interacting pairs and whether each set offers "none of these".

    For each attribute: its name, levels, whether it is continuous and each level's coded row. The pairs of
    attributes that interact are given by their numbers.
    """

    names: list[str]
    levels: list[list[Any]]
    continuous: list[bool]
    codes: list[np.ndarray]
    parameters: list[str]
    pairs: list[tuple[int, int]]
    opt_out: bool


# --------------------------------------------------------------------------- the design
def choice_design(  # noqa: PLR0913
    attributes: _Attributes,
    n_choice_sets: int,
    profiles_per_set: int,
    prior_mean: pd.Series | Sequence[float] | None = None,
    prior_covariance: pd.DataFrame | np.ndarray | None = None,
    forbidden: Sequence[Mapping[str, Any]] = (),
    interactions: Sequence[Sequence[str]] = (),
    opt_out: bool = False,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    """Make the choice sets of a discrete choice experiment, with a low D-error for the part-worths expected.

    The search is a coordinate exchange. From sets drawn at random, one attribute of one profile at
    a time is set to the level that gives the lowest D-error, until no change lowers it; the best
    of several starts is returned. The result is a good design, not a proven optimum. On the
    design of Zwerina, Huber and Kuhfeld (1996), three attributes of three levels in nine sets of
    three, whose least D-error is known, one start in 400 finds the least and 97 in 100 are within
    4% of it; the best of the 100 starts used is within 1% of it.

    With ``prior_covariance`` the D-error is averaged over the prior distribution of the
    part-worths, normal with that mean and covariance: the search uses a fixed quasi-random sample
    of it, and the D-error returned is from a fresh, larger sample, since the search fits its own.

    Parameters
    ----------
    attributes : sequence of Factor or dict
        The attributes of a profile, as :class:`~process_improve.experiments.factor.Factor` or the
        dicts that make one. A categorical attribute has a part-worth per level, named
        ``"name[level]"`` for every level but the last (the part-worths of an attribute add to
        zero). A continuous attribute, such as a price, has one part-worth per unit, named
        ``"name"``, and takes its ``levels``, or ``low`` and ``high`` when it has none.
    n_choice_sets : int
        The choice sets one respondent sees.
    profiles_per_set : int
        The profiles in each set, 2 or more, or 1 or more with ``opt_out``.
    prior_mean : pandas.Series or sequence of float, optional
        The part-worths expected, by name or in the order above. Zero when not given: every
        profile is then taken as equally likely to be picked.
    prior_covariance : pandas.DataFrame or numpy.ndarray, optional
        The covariance of the prior distribution on the part-worths. When not given the design is
        made for ``prior_mean`` alone.
    forbidden : sequence of dict, optional
        Combinations no profile may have: each dict names one level for each of one or more
        attributes, and a profile with all of them is left out.
    interactions : sequence of pairs of str, optional
        Pairs of attributes whose part-worths depend on each other, such as ``[("brand",
        "price")]``. A pair adds a part-worth for each product of a part-worth of one with a
        part-worth of the other, named in the order of ``attributes``, ``"brand[a]:price"``. A
        categorical attribute's own part-worths are then its part-worths at zero of a continuous
        attribute it is paired with: at a price of zero, far from the prices shown. Give the
        continuous attribute's levels from an origin of interest, such as the prices less the
        lowest, to make them the part-worths there.
    opt_out : bool, default False
        Each set also offers "none of these", which has the part-worth ``"opt_out"``: its
        utility over a profile at the average of each categorical attribute's levels and at zero
        of each continuous attribute. A set of ``J`` profiles then carries ``J`` contrasts, not
        ``J - 1``, and a common level of a continuous attribute, such as a price, matters.
    random_state : int, numpy.random.Generator or None
        Seed or generator for the search and for the samples of the prior.

    Returns
    -------
    dict[str, Any]
        ``sets``, a DataFrame with ``set`` and ``profile``, numbered from 1, and a column per
        attribute; ``d_error``, the D-error at ``prior_mean``, or its average over the prior;
        ``probabilities``, each profile's chance of being picked at ``prior_mean``, in the order of
        ``sets``; with ``opt_out``, ``opt_out_probabilities``, the chance of "none of these" in each
        set; ``prior_mean``, by part-worth; ``parameters``, the part-worths' names; and
        ``n_choice_sets`` and ``profiles_per_set``.

    Raises
    ------
    TypeError
        If a size is not a whole number, ``interactions`` is not a list of pairs, or ``opt_out`` is not
        True or False.
    ValueError
        If the attributes, the sizes, the prior, the interactions or the forbidden combinations
        cannot be used, the forbidden combinations leave no profiles that determine every
        part-worth, the sets are too few for the part-worths, or the part-worths expected are so
        far from zero that a choice is certain to the precision of the arithmetic.

    Warns
    -----
    RuntimeWarning
        If the average over a wide prior rests on a few points far from its mean: the ``d_error``
        is then uncertain, and so is the design made for it.

    See Also
    --------
    choice_d_error : The D-error of any design, for any part-worths.
    choice_analysis : Fit the answers. Its ``coefficients`` and ``covariance`` are the prior of the next design.

    Examples
    --------
    Three attributes of three levels in nine sets of three, every profile equally likely. The
    least D-error such a design can have is 27 ** -0.5 = 0.1925.

    >>> attributes = [{"name": name, "type": "categorical", "levels": [1, 2, 3]} for name in "ABC"]
    >>> design = choice_design(attributes, n_choice_sets=9, profiles_per_set=3, random_state=1)
    >>> design["sets"].shape
    (27, 5)
    >>> bool(0.1924 < design["d_error"] < 0.2)
    True
    """
    rng = check_random_state(random_state)
    model = _model(attributes, interactions, opt_out)
    n_sets, per_set = _check_sizes(n_choice_sets, profiles_per_set, model)
    mean, covariance = _prior(model, prior_mean, prior_covariance)
    rules = _rules(model, forbidden)
    _check_allowed_profiles(model, rules)
    betas = _draws(mean, covariance, _DRAWS, rng)
    starts = range(_STARTS_LOCAL if covariance is None else _STARTS_BAYES)
    found = [_exchange(model, _start(model, (n_sets, per_set), rules, rng), betas, rules) for _ in starts]
    by_value = sorted(found, key=lambda pair: pair[1])  # the least D-error first
    design = next((d for d, _ in by_value if _determines(list(_coded(d, model)))), None)
    if design is None:
        raise ValueError(
            f"No design found in {n_sets} sets of {per_set} determines all {len(model.parameters)} part-worths: "
            "use more sets, or forbid fewer combinations."
        )
    x = _coded(design, model)
    value = _d_error_of(list(x), betas if covariance is None else _draws(mean, covariance, _CHECK_DRAWS, rng))
    sets = pd.DataFrame(
        {
            "set": np.repeat(np.arange(1, n_sets + 1), per_set),
            "profile": np.tile(np.arange(1, per_set + 1), n_sets),
            **{name: np.array(own, dtype=object)[design[..., a].ravel()] for a, (name, own) in _named(model)},
        }
    ).infer_objects()
    chance = _probabilities(x, mean[None])[0]  # sets by alternatives, "none of these" last
    result = {
        "sets": sets,
        "d_error": value,
        "probabilities": pd.Series(chance[:, :per_set].ravel(), index=sets.index, name="probability"),
        "prior_mean": pd.Series(mean, index=model.parameters, name="prior_mean"),
        "parameters": list(model.parameters),
        "n_choice_sets": n_sets,
        "profiles_per_set": per_set,
    }
    if opt_out:
        result["opt_out_probabilities"] = pd.Series(
            chance[:, per_set], index=pd.RangeIndex(1, n_sets + 1, name="set"), name="probability"
        )
    return result


def choice_d_error(  # noqa: PLR0913
    sets: pd.DataFrame,
    attributes: _Attributes,
    prior_mean: pd.Series | Sequence[float] | None = None,
    prior_covariance: pd.DataFrame | np.ndarray | None = None,
    task: str | Sequence[str] = "set",
    interactions: Sequence[Sequence[str]] = (),
    opt_out: bool = False,
    random_state: int | np.random.Generator | None = None,
) -> float:
    """Return the D-error of a choice design, for the part-worths expected.

    Parameters
    ----------
    sets : pandas.DataFrame
        One row per profile shown, with a column per attribute, as :func:`choice_design` returns.
    attributes : sequence of Factor or dict
        The attributes, as for :func:`choice_design`.
    prior_mean, prior_covariance : optional
        The part-worths expected and the covariance of their prior, as for :func:`choice_design`.
        With a covariance the D-error is the average over a quasi-random sample of the prior.
    task : str or sequence of str, default "set"
        The column or columns that name the choice set.
    interactions : sequence of pairs of str, optional
        The pairs of attributes that interact, as for :func:`choice_design`.
    opt_out : bool, default False
        Whether each set offers "none of these", as for :func:`choice_design`.
    random_state : int, numpy.random.Generator or None
        Seed or generator for the sample of the prior.

    Returns
    -------
    float
        The D-error, infinite when the sets do not determine every part-worth.

    Raises
    ------
    TypeError
        If ``interactions`` is not a list of pairs, or ``opt_out`` is not True or False.
    ValueError
        If the attributes, the prior or the interactions cannot be used, or the part-worths
        expected are so far from zero that a choice is certain to the precision of the arithmetic.

    Warns
    -----
    RuntimeWarning
        If the average over a wide prior rests on a few points far from its mean, so that the
        value is uncertain.

    Examples
    --------
    One attribute with two levels and a price, in two sets of two:

    >>> import pandas as pd
    >>> sets = pd.DataFrame({
    ...     "set": [1, 1, 2, 2], "size": ["small", "large", "small", "large"], "price": [2.0, 3.0, 3.0, 2.0],
    ... })
    >>> attributes = [
    ...     {"name": "size", "type": "categorical", "levels": ["small", "large"]},
    ...     {"name": "price", "low": 2.0, "high": 3.0},
    ... ]
    >>> round(choice_d_error(sets, attributes), 4)
    1.0
    """
    model = _model(attributes, interactions, opt_out)
    mean, covariance = _prior(model, prior_mean, prior_covariance)
    x, groups, _ = _rows(sets, model, task)
    shown = [_with_opt_out(x[rows], model) for rows in groups]
    if not _determines(shown):
        return np.inf
    return _d_error_of(shown, _draws(mean, covariance, _CHECK_DRAWS, check_random_state(random_state)))


def _model(attributes: _Attributes, interactions: Sequence[Sequence[str]] = (), opt_out: bool = False) -> _Model:
    """Return the attributes' names, levels, coded rows and part-worth names, the interactions and opt-out, checked."""
    if isinstance(attributes, (str, Mapping)) or len(attributes) == 0:
        raise ValueError("attributes must be a sequence of one or more Factor objects, or the dicts that make them.")
    factors = [a if isinstance(a, Factor) else Factor(**a) for a in attributes]
    names = [factor.name for factor in factors]
    pairs = _checked_pairs(names, interactions, opt_out)
    levels: list[list[Any]] = []
    codes, own_parameters = [], []
    for factor in factors:
        if factor.type == FactorType.categorical:
            own = list(factor.levels or [])
            codes.append(np.vstack([np.eye(len(own) - 1), -np.ones(len(own) - 1)]))  # the last is minus the others
            own_parameters.append([f"{factor.name}[{level}]" for level in own[:-1]])
        elif factor.type == FactorType.continuous:
            own = np.asarray(factor.levels or [factor.low, factor.high], dtype=float).tolist()
            if len(set(own)) < max(2, len(own)) or not np.all(np.isfinite(own)):
                raise ValueError(f"Attribute {factor.name!r} needs two or more different finite levels; got {own}.")
            codes.append(np.array(own)[:, None])
            own_parameters.append([factor.name])
        else:
            raise ValueError(f"Attribute {factor.name!r} must be categorical or continuous, not a mixture component.")
        levels.append(own)
    parameters = [name for own in own_parameters for name in own]
    parameters += [f"{p}:{q}" for a, b in pairs for p in own_parameters[a] for q in own_parameters[b]]
    parameters += [_OPT_OUT] * bool(opt_out)
    if len(set(parameters)) < len(parameters):
        raise ValueError(f"The part-worths' names must differ; rename the attributes. They are {parameters}.")
    continuous = [factor.type == FactorType.continuous for factor in factors]
    return _Model(names, levels, continuous, codes, parameters, pairs, bool(opt_out))


def _checked_pairs(names: list[str], interactions: Sequence[Sequence[str]], opt_out: bool) -> list[tuple[int, int]]:
    """Return the interactions as pairs of attribute numbers, once the names and ``opt_out`` are checked."""
    if not isinstance(opt_out, (bool, np.bool_)):
        raise TypeError(f"opt_out must be True or False, not {opt_out!r}.")
    if len(set(names)) < len(names):
        raise ValueError(f"The attributes' names must differ; got {names}.")
    if opt_out and _OPT_OUT in names:
        raise ValueError(f'An attribute named {_OPT_OUT!r} would be taken for "none of these": rename it.')
    pairs = _pairs(names, interactions)
    if pairs and any(":" in name for name in names):
        raise ValueError(
            f"With interactions, no attribute's name may hold ':', which joins a pair's names; got {names}."
        )
    return pairs


def _pairs(names: list[str], interactions: Sequence[Sequence[str]]) -> list[tuple[int, int]]:
    """Return each interaction as the numbers of its two attributes, in the attributes' order, checked."""
    if isinstance(interactions, (str, Mapping)):
        raise TypeError(
            f'interactions must be a list of pairs of attributes, such as [("a", "b")]; got {interactions!r}.'
        )
    pairs: list[tuple[int, int]] = []
    for pair in interactions:
        if isinstance(pair, str) or len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(names):
            raise ValueError(
                f"Each interaction must be a pair of two different attributes of {names}, in a list such as "
                f'[("a", "b")]; got {pair!r}.'
            )
        found = tuple(sorted(names.index(name) for name in pair))
        if found in pairs:
            raise ValueError(f"The interaction {tuple(pair)!r} is given twice.")
        pairs.append((found[0], found[1]))
    return pairs


def _named(model: _Model) -> list[tuple[int, tuple[str, list[Any]]]]:
    """Return each attribute's number with its name and levels."""
    return list(enumerate(zip(model.names, model.levels, strict=True)))


def _check_sizes(n_choice_sets: int, profiles_per_set: int, model: _Model) -> tuple[int, int]:
    """Return the two sizes as integers, or refuse them."""
    for name, value in (("n_choice_sets", n_choice_sets), ("profiles_per_set", profiles_per_set)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{name} must be a whole number, not {value!r}.")
    n_sets, per_set = int(n_choice_sets), int(profiles_per_set)
    if per_set < 2 - model.opt_out:  # beside "none of these", one profile is a choice
        raise ValueError(f"profiles_per_set must be at least 2, or 1 with opt_out, not {per_set}.")
    n_parameters, contrasts = len(model.parameters), per_set - 1 + model.opt_out  # an answer to J alternatives: J - 1
    if n_sets * contrasts < n_parameters:
        raise ValueError(
            f"{n_sets} sets of {per_set} profiles cannot determine {n_parameters} part-worths: at least "
            f"{-(-n_parameters // contrasts)} sets are needed."
        )
    return n_sets, per_set


def _prior(
    model: _Model, prior_mean: pd.Series | Sequence[float] | None, prior_covariance: pd.DataFrame | np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the prior's mean and covariance in the order of the part-worths, checked."""
    names = model.parameters
    mean = np.zeros(len(names)) if prior_mean is None else _labelled(prior_mean, names, "prior_mean")
    if prior_covariance is None:
        return mean, None
    covariance = _labelled(prior_covariance, names, "prior_covariance")
    tolerance = 1e-10 * max(1.0, float(np.abs(covariance).max()))
    if not np.allclose(covariance, covariance.T, atol=tolerance) or np.linalg.eigvalsh(covariance).min() < -tolerance:
        raise ValueError("prior_covariance must be a covariance matrix: symmetric, with no negative eigenvalue.")
    return mean, (covariance + covariance.T) / 2


def _labelled(
    values: pd.Series | pd.DataFrame | np.ndarray | Sequence[float], names: list[str], what: str
) -> np.ndarray:
    """Return a vector or a square matrix over the part-worths as an array in their order, checked."""
    ndim = 2 if what == "prior_covariance" else 1
    if isinstance(values, (pd.Series, pd.DataFrame)):
        for labels in values.axes:
            if set(labels) != set(names):
                raise ValueError(f"{what} must be labelled by the part-worths {names}; got {list(labels)}.")
        values = values.loc[names] if isinstance(values, pd.Series) else values.loc[names, names]
    array = np.asarray(values, dtype=float)
    if array.shape != (len(names),) * ndim or not np.all(np.isfinite(array)):
        raise ValueError(f"{what} must hold a finite number for each of the {len(names)} part-worths {names}.")
    return array


def _draws(mean: np.ndarray, covariance: np.ndarray | None, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return the points the D-error is averaged over: the mean alone, or a scrambled Sobol sample of the prior."""
    if covariance is None:
        return mean[None]
    return qmc.MultivariateNormalQMC(mean=mean, cov=covariance, rng=rng).random(n)


def _rules(model: _Model, forbidden: Sequence[Mapping[str, Any]]) -> _Rules:
    """Return each forbidden combination as the numbers of its attributes and of their levels."""
    if isinstance(forbidden, Mapping):
        forbidden = [forbidden]
    rules = []
    for combination in forbidden:
        if not isinstance(combination, Mapping) or not combination:
            raise ValueError(f"Each forbidden combination must be a dict of attribute to level; got {combination!r}.")
        which, at = [], []
        for name, level in combination.items():
            if name not in model.names:
                raise ValueError(f"A forbidden combination names {name!r}; the attributes are {model.names}.")
            own = model.levels[model.names.index(name)]
            if level not in own:
                raise ValueError(f"A forbidden combination gives {name!r} the level {level!r}; its levels are {own}.")
            which.append(model.names.index(name))
            at.append(own.index(level))
        rules.append((np.array(which), np.array(at)))
    return rules


def _is_allowed(profiles: np.ndarray, rules: _Rules) -> np.ndarray:
    """Return which profiles, rows of level numbers, have no forbidden combination."""
    allowed = np.ones(len(profiles), dtype=bool)
    for which, at in rules:
        allowed &= ~(profiles[:, which] == at).all(axis=1)
    return allowed


def _check_allowed_profiles(model: _Model, rules: _Rules) -> None:
    """Refuse forbidden combinations that leave no profiles to determine every part-worth, however many sets.

    The answers determine the part-worths when the differences between the profiles allowed (and, with
    "none of these", the profiles themselves) span them; no search can do better than all the profiles.
    """
    sizes = [len(own) for own in model.levels]
    if not rules or math.prod(sizes) > _MOST_PROFILES:  # shortcut: too many to list; the search refuses them later
        return
    profiles = np.array(list(itertools.product(*map(range, sizes))))
    rows = _coded(profiles[_is_allowed(profiles, rules)][None], model)[0]
    _, values, right = np.linalg.svd(rows - (0 if model.opt_out else rows[:1]))
    lost = right[(values > 1e-9 * values[0]).sum() :]
    if len(lost):
        named = [name for name, column in zip(model.parameters, lost.T, strict=True) if np.abs(column).max() > 1e-9]
        raise ValueError(
            f"The forbidden combinations leave no profiles that tell the part-worths {named} apart, however "
            "many sets are shown: forbid fewer combinations, or drop an interaction of those attributes."
        )


def _start(model: _Model, shape: tuple[int, int], rules: _Rules, rng: np.random.Generator) -> np.ndarray:
    """Return sets drawn at random: each profile allowed, and no profile twice in a set."""
    n_sets, per_set = shape
    sizes = [len(own) for own in model.levels]
    design = np.empty((n_sets, per_set, len(sizes)), dtype=int)
    for s, j in itertools.product(range(n_sets), range(per_set)):
        for _ in range(_TRIES):
            profile = rng.integers(0, sizes)
            if _is_allowed(profile[None], rules)[0] and not (design[s, :j] == profile).all(axis=1).any():
                break
        else:
            raise ValueError(
                f"Could not draw {per_set} different allowed profiles for a set: too few profiles are allowed."
            )
        design[s, j] = profile
    return design


def _coded(design: np.ndarray, model: _Model) -> np.ndarray:
    """Return the model's rows for sets of profiles given as level numbers, the attribute on the last axis."""
    return _with_opt_out(_with_products([code[design[..., a]] for a, code in enumerate(model.codes)], model), model)


def _with_products(columns: list[np.ndarray], model: _Model) -> np.ndarray:
    """Return each attribute's coded columns and, after them, the products of those of each interacting pair."""
    products = [(columns[a][..., :, None] * columns[b][..., None, :]) for a, b in model.pairs]
    return np.concatenate(columns + [p.reshape(*p.shape[:-2], -1) for p in products], axis=-1)


def _with_opt_out(x: np.ndarray, model: _Model) -> np.ndarray:
    """Return the rows of sets (the second-last axis), with the row of "none of these" last when there is one."""
    if not model.opt_out:
        return x
    none = np.zeros((*x.shape[:-2], 1, x.shape[-1] + 1))
    none[..., -1] = 1.0
    return np.concatenate([np.concatenate([x, np.zeros((*x.shape[:-1], 1))], axis=-1), none], axis=-2)


def _probabilities(x: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Return each profile's chance of being picked from its set (the last two axes of ``x``), for each point."""
    utility = np.einsum("...jk,rk->r...j", x - x[..., :1, :], betas)  # from the set's first profile, as in _information
    weight = np.exp(utility - utility.max(axis=-1, keepdims=True))
    return weight / weight.sum(axis=-1, keepdims=True)


def _information(x: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Return the information of one answer to each set, for each point of ``betas`` (the first axis)."""
    # only differences within a set matter: taken from its first profile, a large common level costs few digits
    x = x - x[..., :1, :]
    p = _probabilities(x, betas)
    mean = np.einsum("r...j,...jk->r...k", p, x)
    return np.einsum("r...j,...jk,...jl->r...kl", p, x, x) - mean[..., :, None] * mean[..., None, :]


def _d_errors(information: np.ndarray) -> np.ndarray:
    """Return the D-error at each point (the first axis): infinite where a matrix is singular."""
    sign, log_determinant = np.linalg.slogdet(information)
    with np.errstate(over="ignore"):
        return np.where(sign > 0, np.exp(-log_determinant / information.shape[-1]), np.inf)


def _d_error(information: np.ndarray) -> np.ndarray:
    """Return the D-error averaged over the points (the first axis)."""
    return _d_errors(information).mean(axis=0)


def _determines(sets: list[np.ndarray]) -> bool:
    """Return whether sets, given as their coded rows, determine every part-worth."""
    return is_determined(np.vstack([rows[1:] - rows[0] for rows in sets]))


def _d_error_of(sets: list[np.ndarray], betas: np.ndarray) -> float:
    """Return the D-error of sets that determine every part-worth, set by set so that many points fit in memory.

    Two things can make the average over a prior untrustworthy, and neither passes in silence.
    Where the part-worths make a choice certain to the precision of the arithmetic, the
    information is lost to rounding: refused. And the D-error grows so fast with the part-worths
    that a few far points of a wide prior can give most of the average: a warning, with the
    standard error of the average over the sample.
    """
    total = np.zeros((len(betas), betas.shape[1], betas.shape[1]))
    for rows in sets:
        total += _information(rows, betas)
    each = _d_errors(total)
    if not np.isfinite(each).all():
        raise ValueError(
            "At part-worths this far from zero some choices are certain, to the precision of the arithmetic, and "
            "the D-error cannot be computed: give a prior_mean or a prior_covariance nearer zero."
        )
    value = float(each.mean())
    error = float(each.std(ddof=1)) / math.sqrt(len(each)) if len(each) > 1 else 0.0
    if error > _UNSTEADY * value:
        warnings.warn(
            f"The D-error averaged over the prior is uncertain: a few part-worths far from the prior mean give most "
            f"of it, and its standard error over the {len(each)} points sampled is {error / value:.0%} of it. A "
            f"prior_covariance nearer zero gives a steadier average.",
            category=RuntimeWarning,
            stacklevel=user_stacklevel(),
        )
    return value


def _exchange(model: _Model, design: np.ndarray, betas: np.ndarray, rules: _Rules) -> tuple[np.ndarray, float]:
    """Lower the D-error of ``design`` one coordinate at a time until no change of one level helps."""
    n_sets, per_set, n_attributes = design.shape
    information = _information(_coded(design, model), betas)  # points by sets
    total = information.sum(axis=1)
    value = float(_d_error(total))
    improved = True
    while improved:
        improved = False
        for s, j, a in itertools.product(range(n_sets), range(per_set), range(n_attributes)):
            trial = np.repeat(design[s][None], len(model.levels[a]), axis=0)  # the set, once per level
            trial[:, j, a] = np.arange(len(trial))
            twice = (trial[:, j][:, None] == np.delete(design[s], j, axis=0)[None]).all(axis=2).any(axis=1)
            new = _information(_coded(trial, model), betas)  # points by levels
            values = _d_error(total[:, None] - information[:, s][:, None] + new)
            values[twice | ~_is_allowed(trial[:, j], rules)] = np.inf
            level = int(values.argmin())
            if values[level] < value * (1 - _GAIN):
                improved = True
                total = total - information[:, s] + new[:, level]
                design[s], information[:, s], value = trial[level], new[:, level], float(values[level])
    return design, value


# --------------------------------------------------------------------------- the analysis
def choice_analysis(  # noqa: PLR0913
    data: pd.DataFrame,
    attributes: _Attributes,
    choice: str = "choice",
    task: str | Sequence[str] = ("respondent", "set"),
    respondent: str | None = "respondent",
    price: str | None = None,
    conflevel: float = 0.95,
    interactions: Sequence[Sequence[str]] = (),
    opt_out: bool = False,
) -> dict[str, Any]:
    r"""Fit the conditional logit model to the answers of a choice experiment.

    The part-worths are estimated by maximum likelihood, as one set of part-worths for all
    respondents. Respondents differ, and the standard errors must allow one respondent's answers
    to be alike: they are clustered on the respondent by default, as in
    :func:`~process_improve.sensory.maxdiff.maxdiff_analysis`.

    With a ``price``, the willingness to pay for a level is minus its part-worth, less that of the
    attribute's first level, over the part-worth of a unit of price: the rise in price that leaves
    a respondent as likely to pick the profile as before the change of level. Its interval is
    Fieller's, the prices for which the data do not refuse that ratio. When the part-worth of
    price cannot be told from zero at the confidence level, those prices are not a finite
    interval (they are every price, or every price outside a finite interval), and the limits are
    given as minus and plus infinity. An attribute in an interaction has no willingness to pay: the
    worth of its levels depends on the other attribute's level.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per profile shown to a respondent, with a column per attribute. "None of these" has
        no row: with ``opt_out``, a task with no profile picked is a pick of it.
    attributes : sequence of Factor or dict
        The attributes, as for :func:`choice_design`. A continuous attribute may take any value.
    choice : str, default "choice"
        The column marking the profile picked: 1 or True on that row, 0 or False on the others.
    task : str or sequence of str
        The column or columns that together name one showing of a set to one respondent.
    respondent : str or None, default "respondent"
        The column naming the respondent, on which the standard errors are clustered, with
        intervals from Student's t on the respondents less one degrees of freedom. ``None`` gives
        the model's own standard errors, with intervals from the normal distribution.
    price : str, optional
        The continuous attribute that is the price, for the willingness to pay.
    conflevel : float, default 0.95
        The confidence level of the intervals.
    interactions : sequence of pairs of str, optional
        The pairs of attributes that interact, as for :func:`choice_design`; ``price`` may not be in one.
        A categorical attribute's part-worths are then its worth at zero of a continuous attribute it
        is paired with.
    opt_out : bool, default False
        Each task also offered "none of these": a task with no profile picked is a pick of none.

    Returns
    -------
    dict[str, Any]
        ``part_worths``, a DataFrame by attribute and level with the ``part_worth``, its
        ``std_error``, and ``ci_low`` and ``ci_high`` (a continuous attribute has the one level
        ``"per unit"``; an interaction of attributes ``a`` and ``b`` has the attribute ``"a:b"`` and a
        level per pair of levels, ``"level of a:level of b"``; with ``opt_out``, ``("opt_out",
        "none of these")``); ``coefficients`` and ``covariance``, the part-worths the model estimates
        and their covariance, which :func:`choice_design` takes as ``prior_mean`` and
        ``prior_covariance``; ``willingness_to_pay``, a DataFrame by attribute and level with the
        ``estimate``, ``ci_low`` and ``ci_high``, or ``None`` with no ``price``; ``n_tasks``;
        ``log_likelihood``; and ``log_likelihood_null``, with every part-worth zero.

    Raises
    ------
    TypeError
        If ``interactions`` is not a list of pairs, or ``opt_out`` is not True or False.
    ValueError
        If a column is missing, a level is not one of its attribute's, a task does not have two or
        more profiles with one picked (one or more with at most one picked, with ``opt_out``), the
        interactions cannot be used, ``price`` is not a continuous attribute, is in an interaction
        or leaves no attribute outside one, or there are too few respondents to cluster on: the
        clustered standard errors need more respondents than part-worths.
    numpy.linalg.LinAlgError
        If the answers do not determine every part-worth, as when a level is never shown or an
        attribute never differs within a set. The message names the attribute, and the level.
    NoFiniteEstimateError
        If the part-worths have no finite estimate: some weighting of the attributes puts the
        profile picked first in every set, or "none of these" is picked in every task or in none.

    Examples
    --------
    Twenty respondents choose between two brands; 15 pick the first. The part-worths of the two
    brands add to zero and differ by the log of the odds, log(15 / 5).

    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     "respondent": [r for r in range(20) for _ in range(2)],
    ...     "set": 1,
    ...     "brand": ["ours", "theirs"] * 20,
    ...     "choice": [1, 0] * 15 + [0, 1] * 5,
    ... })
    >>> found = choice_analysis(data, [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}])
    >>> found["part_worths"]["part_worth"].round(4).to_dict()
    {('brand', 'ours'): 0.5493, ('brand', 'theirs'): -0.5493}
    """
    _check_probability("conflevel", conflevel)
    model = _model(attributes, interactions, opt_out)
    if price is not None and not (price in model.names and model.continuous[model.names.index(price)]):
        raise ValueError(f"price must be one of the continuous attributes, not {price!r}.")
    if price is not None and any(model.names.index(price) in pair for pair in model.pairs):
        raise ValueError(
            f"{price!r} is in an interaction, so the worth of a unit of it is not one number: no willingness to pay."
        )
    if price is not None and len(model.names) == 1:
        raise ValueError(f"{price!r} is the only attribute: there is no other whose levels a price can be put on.")
    if price is not None and len({a for pair in model.pairs for a in pair}) == len(model.names) - 1:
        raise ValueError(f"Every attribute but {price!r} is in an interaction, so none has a willingness to pay.")
    x, groups, tasks = _rows(data, model, task)
    alternatives, chosen = _alternatives(x, groups, _picked(data, choice, groups, task, model.opt_out), model)
    clusters, quantile = _clusters(data, respondent, tasks, np.arange(len(groups)), conflevel, len(model.parameters))
    starts = np.r_[0, np.cumsum([len(rows) for rows in alternatives])[:-1]]
    fit = _fitted(model, np.vstack(alternatives), starts, np.concatenate(chosen), clusters)
    beta, covariance = np.asarray(fit["coefficients"]), np.asarray(fit["covariance"])
    contrasts, index = _contrasts(model)
    worth, std_error = contrasts @ beta, np.sqrt(np.einsum("ik,kl,il->i", contrasts, covariance, contrasts))
    return {
        "part_worths": pd.DataFrame(
            {
                "part_worth": worth,
                "std_error": std_error,
                "ci_low": worth - quantile * std_error,
                "ci_high": worth + quantile * std_error,
            },
            index=index,
        ),
        "coefficients": pd.Series(beta, index=model.parameters, name="coefficient"),
        "covariance": pd.DataFrame(covariance, index=model.parameters, columns=model.parameters),
        "willingness_to_pay": None if price is None else _willingness(model, price, (beta, covariance), quantile),
        "n_tasks": len(groups),
        "log_likelihood": float(fit["log_likelihood"]),
        "log_likelihood_null": -float(sum(math.log(len(rows)) for rows in alternatives)),
    }


def _rows(
    data: pd.DataFrame, model: _Model, task: str | Sequence[str]
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Return the model's row for each row of ``data``, the rows of each task, and each row's task number."""
    by = [task] if isinstance(task, str) else list(task)
    _check_columns(data, [*model.names, *by])
    columns = []
    for name, own, continuous, code in zip(model.names, model.levels, model.continuous, model.codes, strict=True):
        if continuous:  # the value itself, whether or not it is one of the design's levels
            values = pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"The continuous attribute {name!r} must be a finite number on every row.")
            columns.append(values[:, None])
            continue
        at = pd.Index(own).get_indexer(data[name])
        if (at < 0).any():
            unknown = sorted(set(data[name][at < 0].astype(str)))
            raise ValueError(f"Attribute {name!r} has values that are not among its levels {own}: {unknown}.")
        columns.append(code[at])
    tasks = _task_numbers(data, by)
    groups = np.split(np.argsort(tasks, kind="stable"), np.cumsum(np.bincount(tasks))[:-1])
    return _with_products(columns, model), groups, tasks


def _picked(
    data: pd.DataFrame, choice: str, groups: list[np.ndarray], task: str | Sequence[str], opt_out: bool
) -> np.ndarray:
    """Return True on each row picked, refusing a task without two or more profiles and one pick.

    With "none of these" one profile is a choice, and a task with none picked is a pick of it.
    """
    _check_columns(data, [choice])
    picked = pd.to_numeric(data[choice], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isin(picked, (0.0, 1.0))):
        raise ValueError(f"Each value of {choice!r} must be 0 or 1 (or False or True).")
    least, most = (1, "at most one") if opt_out else (2, "one")
    wrong = [rows for rows in groups if len(rows) < least or picked[rows].sum() > 1 or picked[rows].sum() < 1 - opt_out]
    if wrong:
        by = [task] if isinstance(task, str) else list(task)
        shown = "one or more profiles" if opt_out else "two or more profiles"
        raise ValueError(
            f"{len(wrong)} of the {len(groups)} tasks do not show {shown} with {most} picked; the first "
            f"is {data.iloc[wrong[0][0]][by].to_dict()}."
        )
    return picked == 1


def _alternatives(
    x: np.ndarray, groups: list[np.ndarray], picked: np.ndarray, model: _Model
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return each task's rows, with that of "none of these" last when there is one, and which was picked."""
    alternatives = [_with_opt_out(x[rows], model) for rows in groups]
    chosen = [np.append(picked[rows], not picked[rows].any()) if model.opt_out else picked[rows] for rows in groups]
    return alternatives, chosen


def _fitted(
    model: _Model, x: np.ndarray, starts: np.ndarray, picked: np.ndarray, clusters: np.ndarray | None = None
) -> dict[str, np.ndarray | float]:
    """Return the conditional logit fit of the model's rows; a refusal says which of its attributes is the cause."""
    try:
        return fit_conditional_logit(x, starts, picked, clusters)
    except NoFiniteEstimateError as error:
        raise NoFiniteEstimateError(
            "The part-worths have no finite estimate: some weighting of the attributes puts the profile picked "
            'first in every task (a level picked every time it was shown does this, as does "none of these" '
            "picked in every task or in none)."
        ) from error
    except np.linalg.LinAlgError as error:
        differences = x - np.repeat(x[starts], np.diff(np.append(starts, len(x))), axis=0)
        if is_determined(differences):  # the arithmetic failed, not the data
            raise
        raise np.linalg.LinAlgError(f"{error} {_undetermined(model, x, differences)}") from error


def _undetermined(model: _Model, x: np.ndarray, differences: np.ndarray) -> str:
    """Return which attributes' part-worths the rows ``x`` do not determine, why, and what to do.

    ``differences`` are the rows less the first of their task. An attribute can be the cause by itself;
    when none is, the differences leave some direction free that holds several of them.
    """
    reasons = []
    first = 0
    for name, levels, continuous, code in zip(model.names, model.levels, model.continuous, model.codes, strict=True):
        own = slice(first, first + code.shape[1])
        first = own.stop
        unseen = [
            level
            for level, row in zip(levels, code, strict=True)
            if not (continuous or (x[:, own] == row).all(axis=1).any())
        ]
        if len(unseen) == len(levels) - 1:
            shown = next(level for level in levels if level not in unseen)
            reasons.append(
                f"Attribute {name!r} is shown at one level only, {shown!r}, and never at {unseen}: leave it out of the "
                "attributes."
            )
        elif unseen:
            reasons.append(f"The levels {unseen} of attribute {name!r} are never shown: leave them out of its levels.")
        elif not differences[:, own].any():
            reasons.append(f"Attribute {name!r} never differs within a task: leave it out of the attributes.")
        elif not is_determined(differences[:, own]):
            reasons.append(
                f"The levels {levels} of attribute {name!r} fall into groups, and no task shows levels of two "
                "groups: fit each group's tasks by themselves."
            )
    if reasons:
        return " ".join(reasons)
    scale = np.abs(differences).max(axis=0)
    scale[scale == 0] = 1.0  # an interaction whose products never differ
    _, values, right = np.linalg.svd(np.linalg.qr(differences / scale, mode="r"))
    size = np.abs(right[(~is_negligible(values, values)).sum() :]).max(axis=0)
    contrasts, index = _contrasts(model)
    owner = index.get_level_values("attribute")[np.abs(contrasts).argmax(axis=0)]
    together = list(dict.fromkeys(owner[~is_negligible(size, size)]))
    joined = {f"{model.names[a]}:{model.names[b]}" for a, b in model.pairs}
    order = " An interaction is left out before an attribute it joins." if joined.intersection(together) else ""
    return (
        f"The part-worths of {together} cannot be told apart, as some of their levels change only together "
        f"within the tasks: leave one of them out.{order}"
    )


def _contrasts(model: _Model) -> tuple[np.ndarray, pd.MultiIndex]:
    """Return the rows that turn the model's part-worths into one per level of every attribute, and their labels.

    An interaction has one per pair of levels (a continuous attribute's one level is ``"per unit"``), and
    "none of these" one of its own.
    """
    parts = [
        np.ones((1, 1)) if continuous else code for continuous, code in zip(model.continuous, model.codes, strict=True)
    ]
    own = [
        ["per unit"] if continuous else levels
        for continuous, levels in zip(model.continuous, model.levels, strict=True)
    ]
    blocks = [(name, part, own[a]) for a, (name, part) in enumerate(zip(model.names, parts, strict=True))]
    for a, b in model.pairs:
        product = np.einsum("ik,jl->ijkl", parts[a], parts[b]).reshape(len(parts[a]) * len(parts[b]), -1)
        levels = (
            [f"{p}:{q}" for p in own[a] for q in own[b]]
            if not (model.continuous[a] and model.continuous[b])
            else ["per unit"]
        )
        blocks.append((f"{model.names[a]}:{model.names[b]}", product, levels))
    if model.opt_out:
        blocks.append((_OPT_OUT, np.ones((1, 1)), ["none of these"]))
    rows: list[np.ndarray] = []
    labels: list[tuple[str, Any]] = []
    start = 0
    for name, part, levels in blocks:
        wide = np.zeros((len(part), len(model.parameters)))
        wide[:, start : start + part.shape[1]] = part
        rows.append(wide)
        labels += [(name, level) for level in levels]
        start += part.shape[1]
    return np.vstack(rows), pd.MultiIndex.from_tuples(labels, names=["attribute", "level"])


def _willingness(model: _Model, price: str, estimate: tuple[np.ndarray, np.ndarray], quantile: float) -> pd.DataFrame:
    """Return the willingness to pay for each level over its attribute's first, with Fieller's interval.

    The ratio is -a / b for a change of part-worth a and the part-worth b of a unit of price. Fieller's
    interval holds the ratios w with (a + w b)^2 <= q^2 var(a + w b): the roots of a quadratic in w. When b is
    not distinct from zero that set is not a finite interval, and the limits are given as infinite.
    """
    beta, covariance = estimate
    contrasts, index = _contrasts(model)
    of = index.get_level_values("attribute")
    rows: list[np.ndarray] = []
    labels: list[tuple[str, Any]] = []
    paired = {model.names[a] for pair in model.pairs for a in pair}
    for name, own, continuous in zip(model.names, model.levels, model.continuous, strict=True):
        block = contrasts[of == name]
        if name != price and name not in paired:
            rows += [block[0]] if continuous else list(block[1:] - block[0])
            labels += [(name, "per unit")] if continuous else [(name, level) for level in own[1:]]
    at = model.parameters.index(price)
    change = np.array(rows).reshape(-1, len(beta))
    a, b = change @ beta, beta[at]
    var_a = np.einsum("ik,kl,il->i", change, covariance, change)
    cov_ab, var_b = change @ covariance[:, at], covariance[at, at]
    # (a + w b)^2 - q^2 (var_a + 2 w cov_ab + w^2 var_b) <= 0
    square, linear, constant = b**2 - quantile**2 * var_b, a * b - quantile**2 * cov_ab, a**2 - quantile**2 * var_a
    root = np.sqrt(np.maximum(linear**2 - square * constant, 0.0))
    finite = square > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        low = np.where(finite, (-linear - root) / square, -np.inf)
        high = np.where(finite, (-linear + root) / square, np.inf)
    return pd.DataFrame(
        {"estimate": -a / b, "ci_low": low, "ci_high": high},
        index=pd.MultiIndex.from_tuples(labels, names=["attribute", "level"]),
    )
