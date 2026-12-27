# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Generalized linear models: a response that is a count, a proportion or a positive skewed amount.

Least squares assumes the response varies by the same amount about every fitted value. A count of
defects (Poisson), a number of successes out of a number of trials (binomial), or a time to
failure that spreads in proportion to its size (gamma) does not. A generalized linear model fits

.. math::

    g(\mu_i) = x_i^\top \beta, \qquad \operatorname{Var}(y_i) = \phi \, V(\mu_i),

with a link :math:`g` that keeps the fitted mean :math:`\mu` in range and a variance function
:math:`V` of the family. The coefficients are found by maximum likelihood (iteratively reweighted
least squares), and every test and interval is a Wald one: a coefficient's ``z_value`` is its
estimate over its standard error, and the interval for a mean is worked on the scale of the linear
predictor and carried through the inverse link, so it stays in range and is not symmetric about the
fitted mean. With the dispersion fixed they read the normal distribution. With the dispersion
estimated by Pearson's statistic or the deviance they read the t distribution on the residual degrees
of freedom, as R's ``summary`` of a ``glm`` does: exact for a gaussian response with the identity link,
which is least squares. On the normal distribution, a factor with no effect had p < 0.05 in 12% of
eight-run designs with four residual degrees of freedom (#1969).

Two conventions differ between packages, and both are offered:

- The dispersion :math:`\phi` is 1 for the binomial and Poisson families. For the others it is
  estimated: by Pearson's statistic over the residual degrees of freedom (R's ``glm``, the
  default), by the deviance over them, or by maximum likelihood (as some commercial software does,
  with the normal distribution for its tests, which is kept with it: right for many runs only).
- The covariance of the coefficients is the inverse of the expected information (R, the default)
  or of the observed information (as some commercial software uses). They are the same for the canonical link of each
  family (logit, log, inverse), and differ otherwise, as for the gamma family with a log link.

A model can *separate* the results: some combination of its terms puts every success on one side of a
line and every failure on the other, or a whole cell of a factor holds only failures, or counts of 0.
The likelihood then rises for ever along that combination, so the coefficients in it have no finite
estimate (Albert and Anderson, 1984), and a Wald test of one, at whatever value the search stopped,
divides by a standard error that grows faster than the coefficient (Hauck and Donner, 1977): the
factor that decides the outcome came out at p = 0.999 (#1969). Neither the size of such an effect nor a
p-value for it can be estimated from the runs. That the results separate is itself no evidence of an
effect: with few runs for the model's terms, a response that no factor affects often separates too. Of
the 254 outcomes of a 2^3 with one unit in each run that are not all alike, 40% separate completely
under the main effects alone.

A search can also stop short of the maximum, or end where the likelihood has none inside the range of the
mean: a chance of 1 under the log link, say. The numbers it leaves are no estimates (a factor with no effect
came out at p = 0.0), so such a fit raises :class:`NotConvergedError` in place of a result.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import ModelDesc, build_design_matrices, dmatrices, dmatrix
from scipy import linalg, optimize, stats
from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper

from process_improve._linalg import is_negligible

from ._shared import fits_exactly
from .diagnostics import _orthonormal, _run_labels
from .prediction import refuse_lost_points
from .split_plot import sum_coding_env

#: The families offered, each with its canonical link (the default).
FAMILIES: dict[str, tuple[type, str]] = {
    "binomial": (sm.families.Binomial, "logit"),
    "poisson": (sm.families.Poisson, "log"),
    "gamma": (sm.families.Gamma, "inverse"),
    "gaussian": (sm.families.Gaussian, "identity"),
    "inverse_gaussian": (sm.families.InverseGaussian, "inverse_squared"),
}

#: The links offered, by name.
LINKS: dict[str, type] = {
    "logit": sm.families.links.Logit,
    "probit": sm.families.links.Probit,
    "cloglog": sm.families.links.CLogLog,
    "log": sm.families.links.Log,
    "identity": sm.families.links.Identity,
    "inverse": sm.families.links.InversePower,
    "inverse_squared": sm.families.links.InverseSquared,
    "sqrt": sm.families.links.Sqrt,
}

DISPERSIONS = ("pearson", "deviance", "ml")
INFORMATIONS = ("expected", "observed")
_FIXED_DISPERSION = ("binomial", "poisson")
#: For each family and link under which the mean reaches an end of its range only as the linear predictor runs to
#: infinity, those ends: 0 as it falls and 1 as it rises. A result at such an end can be separated from the others.
_OPEN_ENDS: dict[tuple[str, str], tuple[int, ...]] = {
    ("binomial", "logit"): (0, 1),
    ("binomial", "probit"): (0, 1),
    ("binomial", "cloglog"): (0, 1),
    ("binomial", "log"): (0,),
    ("poisson", "log"): (0,),
}
#: The other ends: those the link reaches at a finite linear predictor. An estimate there is not where the
#: likelihood is level, so its standard errors and Wald tests mean nothing.
_REACHED_ENDS: dict[tuple[str, str], tuple[int, ...]] = {
    ("binomial", "log"): (1,),
    ("binomial", "identity"): (0, 1),
    ("poisson", "identity"): (0,),
}
#: A mean this close to such an end, as a fraction of the range (of the largest mean, for a count), is at it: the
#: search creeps up to an end, and a few fits stop on the way. Of 3,000 fits to random results, those at an end were
#: within 6e-5 of it, and no other within 0.002.
_AT_AN_END = 1e-4
#: The most steps of the search: a slow one, as under the identity link, takes a few hundred.
_MOST_STEPS = 1000
#: The next step of a search that has settled moves the coefficients by less than this, in squared standard errors.
#: Settled fits are below 1e-7, and those that ran away or went round in a circle above 1e-3.
_SETTLED = 1e-6
#: Pearson's statistic of counts at or below this is rounding. It has no unit, and is about the residual degrees of
#: freedom for a model that fits, whatever the number of trials: a chi-squared on one is below 1e-10 in 1 draw of
#: 100,000. An exact fit leaves the squares of the rounding of each mean, 1e-19 at 1e12 trials, and of the last step of
#: the search, below 1e-16. The deviance cannot be judged so: its terms are as large as the counts and cancel, which
#: leaves 1e-3 of an exact fit at 1e12 trials.
_ZERO_PEARSON = 1e-10
#: At most this many distinct runs are each their own Hosmer-Lemeshow group; more are put in ten.
_HL_GROUPS = 10
#: Ten groups are referred to chi-squared on 8 degrees of freedom when the statistic's average is at least this
#: fraction of 8. For 12 to 400 different runs of two factors it was 0.93 to 1.05 of it, with 3.5% to 5.8% of true
#: models rejected at 5%; for the 16 runs of a 2^4 it was 0.76 with the main effects and 0.33 with the interactions,
#: with 1.3% and 0.1%.
_HL_AVERAGE = 0.9


class NotConvergedError(RuntimeError, ValueError):
    """The search for a generalized linear model's estimates ended at no maximum of the likelihood.

    Also a ``ValueError``, as the way out is another link or a smaller model, both the caller's to choose.
    """


def check_glm_options(family: str | None, link: str | None, dispersion: str | float | None, information: str) -> None:
    """Raise ``ValueError`` for a family, link, dispersion or information the GLM fit does not offer."""
    if family is None:
        raise ValueError(f"analysis_type='glm' needs a family: one of {', '.join(map(repr, FAMILIES))}.")
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {', '.join(map(repr, FAMILIES))}; got {family!r}.")
    if link is not None and link not in LINKS:
        raise ValueError(f"link must be one of {', '.join(map(repr, LINKS))}; got {link!r}.")
    if isinstance(dispersion, str) and dispersion not in DISPERSIONS:
        raise ValueError(f"dispersion must be a positive number or one of {', '.join(map(repr, DISPERSIONS))}.")
    if not isinstance(dispersion, str) and dispersion is not None and not dispersion > 0:
        raise ValueError(f"A dispersion given as a number must be positive; got {dispersion!r}.")
    if information not in INFORMATIONS:
        raise ValueError(f"information must be one of {', '.join(map(repr, INFORMATIONS))}; got {information!r}.")
    if dispersion == "ml" and family in _FIXED_DISPERSION:  # its likelihood has no finite maximum in it
        raise ValueError(
            f"The {family} family's likelihood has no dispersion to maximize, so dispersion='ml' has no estimate: "
            "use 'pearson' or 'deviance' for an over-dispersed count, or leave it out to fix it at 1."
        )


def _trials(df: pd.DataFrame, trials: str | float | Sequence[float] | None) -> np.ndarray | None:
    """Return the number of trials of each run: a column of the data, one number for every run, or one per run."""
    if trials is None:
        return None
    if isinstance(trials, str):
        found = df[trials].to_numpy(dtype=float)  # a missing count already dropped its run
    else:
        found = np.broadcast_to(np.asarray(trials, dtype=float), (len(df),)).copy()
    if np.any(found <= 0):  # a column too (#1001): a zero reached statsmodels, which divided by it
        raise ValueError("Every run's number of trials must be positive.")
    return found


def _check_response(family: str, y: np.ndarray, trials: np.ndarray | None, labels: pd.Index) -> None:
    """Refuse a response outside the range of its family, naming the runs, and a Poisson one with no count above 0.

    The likelihood has no value there, and the search went on all the same: counts of successes given without
    their trials had a coefficient of 8e14 and a log-likelihood of minus infinity. A chance between 0 and 1
    without ``trials`` is let through, as a fraction of a number of units not told, and so is a count that is not
    a whole number. When every count is 0 the mean, 0, is where the family's likelihood ends.
    """
    name, rule, way_out = family.replace("_", " "), "", ""
    outside = np.zeros(len(y), dtype=bool)
    if family == "binomial":
        outside = (y < 0) | (y > (1.0 if trials is None else trials))
        rule = "is 0 or 1 in each run without trials" if trials is None else "is from 0 to the run's number of trials"
        way_out = " For a number of successes, give the number tested in each run as trials." if trials is None else ""
    elif family == "poisson":
        outside, rule = y < 0, "is a count, 0 or more"
    elif family in ("gamma", "inverse_gaussian"):
        outside, rule = y <= 0, "is above 0"
        way_out = " For amounts that can be 0 or negative, use family='gaussian'."
    if outside.any():
        found = ", ".join(f"{value:g}" for value in y[outside][:5])
        raise ValueError(
            f"{'An' if name.startswith('i') else 'A'} {name} response {rule}; in {int(outside.sum())} of the runs it "
            f"is another, such as {found} "
            f"(labelled {_run_labels(labels[outside])[0][:5]}).{way_out}"
        )
    if family == "poisson" and not np.any(y):
        raise ValueError(
            "Every count is 0, so a Poisson model has no rate to estimate and no effect to test: add runs, or observe "
            "each for longer, until some counts are above 0."
        )


def _find_maximum(model: sm.GLM, dispersion: str | float | None) -> GLMResultsWrapper:
    """Fit a model by its search for the maximum of the likelihood, which may stop anywhere: see the check after it.

    A dispersion given as a number is given to the search, whose stopping rule reads it. With one to
    estimate and no residual degrees of freedom to do it from, the search stops after one step.
    """
    known = float(dispersion) if isinstance(dispersion, (int, float)) else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # what statsmodels says of the search is found from the fit itself
        try:
            return model.fit(maxiter=_MOST_STEPS, scale=known)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise NotConvergedError(
                "The search for the model's estimates failed: on its way it reached means outside the range of the "
                "family, where the likelihood has no value. Use the family's canonical link or the log link, or fit "
                "a model with fewer terms."
            ) from error


def _refuse_an_end(mu: np.ndarray, results: np.ndarray, exog: pd.DataFrame, family: str, link: str) -> None:
    """Raise when the fit puts a run's mean at an end of the family's range that the link reaches.

    ``results`` holds each run's response, as a fraction of its trials for a binomial one. A mean goes to an end only
    where every run of its setting is there too: at the end, the likelihood of any other result is zero. A small mean
    of runs with other results, 35 defects in a million, is an estimate like any other.
    """
    labels = exog.index
    size = 1.0 if family == "binomial" else float(mu.max())
    settings = exog.groupby(list(exog.columns), sort=False).ngroup().to_numpy()
    for end in _REACHED_ENDS.get((family, link), ()):
        at = (mu <= _AT_AN_END * size) if end == 0 else (mu >= 1 - _AT_AN_END)
        at &= ~np.isin(settings, settings[results != end])
        if at.any():
            what = f"a chance of {end}" if family == "binomial" else "a mean count of 0"
            canonical = FAMILIES[family][1]
            raise NotConvergedError(
                f"With link={link!r} the model takes the runs labelled {_run_labels(labels[at])[0][:5]} "
                f"to {what}, the end of its range, where the likelihood is cut off and not at a maximum: the "
                f"coefficients have no standard errors, tests or intervals there. Use link={canonical!r}, which never "
                "reaches it, or fit a model with fewer terms."
            )


def _refuse_unsettled(model: sm.GLM, params: np.ndarray, scale: float, *, separated: bool) -> None:
    """Raise unless the next step of the search is too small to matter beside the standard errors.

    What the search says of itself is no guide: its rule is that the deviance has stopped changing, which it
    also does once every mean has run off to 0 or 1, and in some fits it never does although nothing moves.
    Where the results are ``separated`` the search has no end: what is finite in it settles with the other runs.
    """
    if separated:
        return
    score = model.score(params, scale=scale)
    try:
        step = float(score @ np.linalg.solve(-model.hessian(params, scale=scale, observed=False), score))
    except np.linalg.LinAlgError:
        step = float("inf")
    if not step <= _SETTLED:
        raise NotConvergedError(
            "The search for the model's estimates did not settle: it stopped where a further step would still move "
            f"the coefficients by {np.sqrt(step):.2g} standard errors, so none of them is an estimate. Use another "
            "link, the family's canonical one or the log link, or fit a model with fewer terms."
        )


def _ml_dispersion(family: sm.families.Family, y: np.ndarray, mu: np.ndarray, weights: np.ndarray) -> float:
    """Return the dispersion that maximizes the likelihood at the fitted means."""

    def negative(log_phi: float) -> float:
        return -float(family.loglike(y, mu, var_weights=weights, scale=np.exp(log_phi)))

    start = np.log(max(float(np.mean(weights * (y - mu) ** 2 / family.variance(mu))), 1e-12))
    found = optimize.minimize_scalar(negative, bounds=(start - 10, start + 10), method="bounded")
    return float(np.exp(found.x))


def _bernoulli_log_likelihood(successes: np.ndarray, trials: np.ndarray, p: np.ndarray) -> float:
    """Return the log-likelihood of the individual trials, which leaves out the binomial coefficients."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(successes > 0, successes * np.log(p), 0.0) + np.where(
            trials - successes > 0, (trials - successes) * np.log1p(-p), 0.0
        )
    return float(terms.sum())


def _hosmer_lemeshow(
    counts: tuple[np.ndarray, np.ndarray],
    p: np.ndarray,
    exog: np.ndarray,
    link: sm.families.links.Link,
    *,
    separated: bool,
) -> dict:
    """Return Hosmer and Lemeshow's test: observed against expected successes in groups of similar fitted risk.

    ``counts`` holds the successes and the trials of each run, and ``p`` its fitted chance. With no more
    than ten distinct runs (settings), each is its own group: the statistic is Pearson's on the settings, a
    chi-squared on the settings less the terms of the model. With more, the runs are sorted by fitted
    probability and cut into ten groups of about equal numbers of trials, and the statistic is referred to
    chi-squared on the groups less two degrees of freedom, which Hosmer and Lemeshow found by simulation for
    models of many different runs. In a designed experiment the terms can take up more than that, so the
    average the statistic has when the model is true is worked out (:func:`_average_of_groups`), and there is
    no p-value where it is not near the groups less two. Nor is there one for ``separated`` results, whose
    separated runs are fitted exactly and add nothing to the statistic.
    """
    successes, trials = counts
    codes = pd.factorize(pd.Series([tuple(row) for row in exog]))[0]
    settings = int(codes.max()) + 1
    if settings <= _HL_GROUPS:
        groups = codes
    else:
        order = np.argsort(p, kind="stable")
        cumulative = np.cumsum(trials[order]) / trials.sum()
        groups = np.empty(len(p), dtype=int)
        groups[order] = np.minimum((cumulative * _HL_GROUPS - 1e-9).astype(int), _HL_GROUPS - 1)
    statistic = 0.0
    labels = np.unique(groups)
    for g in labels:
        at = groups == g
        n, observed, expected = trials[at].sum(), successes[at].sum(), (trials[at] * p[at]).sum()
        # A group fitted at a chance of 0 or 1 to rounding adds nothing, and has no spread to divide by.
        if not is_negligible(observed - expected, n, rtol=1e-12):
            statistic += (observed - expected) ** 2 / (expected * (1 - expected / n))
    note = None
    if settings <= _HL_GROUPS:
        df = settings - exog.shape[1]
        if df <= 0:
            note = (
                f"The model has as many terms as there are settings ({settings}), so it fits the fraction of each "
                "exactly and nothing is left to test its fit by."
            )
    else:
        df = len(labels) - 2
        average = _average_of_groups(trials, p, exog, link, groups)
        if average < _HL_AVERAGE * df:
            note = (
                f"The chi-squared distribution on {df} degrees of freedom does not hold for this statistic here: when "
                f"the model is true it averages about {average:.1f}, as the terms of the model take up much of what "
                "the groups could show, so a lack of fit would seldom be found. Read the pearson test, whose "
                "degrees of freedom count the terms, if each run has several trials."
            )
    if separated:
        note = (
            "The results separate, so some runs are fitted exactly whatever the model lacks: the statistic is too "
            "small for its degrees of freedom, and does not say how well the model fits."
        )
    p_value = None if note else float(stats.chi2.sf(statistic, df))
    return {"statistic": float(statistic), "df": df, "p_value": p_value} | ({"note": note} if note else {})


def _average_of_groups(
    trials: np.ndarray, p: np.ndarray, exog: np.ndarray, link: sm.families.links.Link, groups: np.ndarray
) -> float:
    """Return the average of Hosmer and Lemeshow's statistic on these groups when the model is true.

    Each run's residual over its standard deviation is, to first order, the noise less its projection on the
    model's columns, weighted as the last step of the search weights them. A group's residual sums its runs'.
    """
    spread = np.sqrt(trials * p * (1 - p))
    known = spread > 0  # a run fitted at a chance of 0 or 1 has no noise
    slope = trials[known] / link.deriv(p[known]) / spread[known]
    basis = _orthonormal(slope[:, None] * exog[known])
    average = 0.0
    for g in np.unique(groups[known]):
        at = groups[known] == g
        row = np.where(at, spread[known], 0.0)
        expected, n = (trials[known] * p[known])[at].sum(), trials[known][at].sum()
        average += (row @ row - np.sum((basis.T @ row) ** 2)) / (expected * (1 - expected / n))
    return float(average)


#: A run moves towards its bound when a direction of coefficients within -1 and 1 moves it by more than this, ten
#: times the violation of a constraint that the linear program allows.
_MOVED = 1e-6


def _separation(exog: np.ndarray, sides: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the coefficients with no finite estimate, and the runs whose mean the likelihood takes to a bound.

    ``sides`` is each run's bound: -1 for a result at 0, 1 for one at 1, and 0 for any other. The estimate does
    not exist when the linear predictor can move by some ``exog @ d`` that is 0 at every other run and never
    away from the bound of a run at one (Albert and Anderson, 1984, for the binomial family; the same holds for
    a count with a log link). Linear programs find the runs that can move. This is a property of the runs and
    not of where the search stopped, so a steep fit whose means are near 0 or 1 is not taken for one.
    statsmodels' own warning covers only the case in which every run is at a bound.

    The runs left over settle what they can: a coefficient is finite when every direction that leaves them alone
    leaves it alone too.
    """
    separated = np.zeros(len(exog), dtype=bool)
    scaled = exog / np.abs(exog).max(axis=0)
    basis = _orthonormal(scaled)
    moves = sides[:, None] * (basis @ _null_space(basis[sides == 0]))
    size = np.linalg.norm(moves, axis=1)
    can_move = np.flatnonzero(~is_negligible(size, 1.0))  # a row of the basis has a length of 1 at most
    moves = moves[can_move] / size[can_move, None]
    moved = np.zeros(len(moves), dtype=bool)
    while not moved.all():
        # The direction that moves the runs not yet moved the furthest in all, and no run away from its bound.
        found = optimize.linprog(-moves[~moved].sum(axis=0), A_ub=-moves, b_ub=np.zeros(len(moves)), bounds=(-1, 1))
        gained = ~moved & (moves @ found.x > _MOVED)
        if not gained.any():
            break
        moved |= gained  # the directions add up, so each run moved by one of them is moved by their sum
    separated[can_move[moved]] = True
    if not separated.any():
        return np.zeros(exog.shape[1], dtype=bool), separated
    diverging = ~is_negligible(np.linalg.norm(_null_space(scaled[~separated]), axis=1), 1.0)
    return diverging, separated


def _null_space(rows: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis of the directions in which each of ``rows`` is 0: every direction, without a row."""
    return linalg.null_space(rows) if rows.size else np.eye(rows.shape[1])


def _design(formula: str, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Return the response, the model matrix and the runs of ``df`` in it: patsy leaves out a run without a value."""
    response, exog = dmatrices(formula, df.reset_index(drop=True), eval_env=sum_coding_env(), return_type="dataframe")
    fitted = df.iloc[exog.index]
    exog.index = fitted.index  # by position until here, as a row label can stand for more than one run
    return response.iloc[:, 0].to_numpy(dtype=float), exog, fitted


def _without_term(exog: pd.DataFrame, runs: pd.DataFrame, name: str) -> np.ndarray:
    """Return the matrix of the model without a term, as the formula without it gives.

    That is not the matrix without the term's columns: patsy codes ``L:M`` with a column more for each label of M
    when ``L`` is not in the model, so ``M + L:M`` spans what ``L*M`` does.
    """
    left = [term for term in exog.design_info.terms if term.name() != name]
    return np.asarray(dmatrix(ModelDesc([], left), runs, eval_env=sum_coding_env()), dtype=float)


def _separation_result(
    exog: pd.DataFrame,
    as_given: tuple[pd.DataFrame, pd.DataFrame],
    mean_seen: np.ndarray,
    ends: tuple[int, ...],
    family: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """Return the ``separation`` entry of the result, if there is one, and the coefficients with no finite estimate.

    ``terms_without_finite_estimate`` are the terms with a coefficient that has none, and
    ``terms_whose_removal_ends_it`` those without which, in the formula, every estimate is finite. There may be
    none of the second: when either of two terms would separate the results, they still separate without the one
    or the other. The terms are taken from the formula as the caller gave it: ``as_given`` is its model matrix and
    its runs, which ``exog`` can code in another way. ``mean_seen`` is each run's result as a mean, and ``ends``
    those of :data:`_OPEN_ENDS`.
    """
    sides = np.where((mean_seen == 0) & (0 in ends), -1, np.where((mean_seen == 1) & (1 in ends), 1, 0))
    matrix = exog.to_numpy(dtype=float)
    diverging, separated = _separation(matrix, sides)
    if not diverging.any():
        return {}, diverging
    places = exog.design_info.term_name_slices.items()
    held = [name for name, place in places if name != "Intercept" and diverging[place].any()]
    terms = [name for name in as_given[0].design_info.term_names if name != "Intercept"]
    ending = [name for name in terms if not _separation(_without_term(*as_given, name), sides)[0].any()]
    found = {
        "terms_without_finite_estimate": held,
        "terms_whose_removal_ends_it": ending,
        "runs": _run_labels(exog.index[separated])[0],
    }
    return {
        "separation": found
        | {
            "note": _separation_note(
                found,
                family,
                n_runs=len(sides),
                alike=np.ptp(sides) == 0,
                intercept=bool(diverging[exog.columns == "Intercept"].any()),
            )
        }
    }, diverging


def _separation_note(separation: dict[str, Any], family: str, *, n_runs: int, alike: bool, intercept: bool) -> str:
    """Say which terms have no finite estimate, and what separates the results.

    ``n_runs`` is the number of runs in the fit, ``alike`` that every one has the same result, and
    ``intercept`` that the intercept has no finite estimate, which the list of terms does not say.
    """
    outcome = "a chance of exactly 0 or 1" if family == "binomial" else "a mean of exactly 0"
    remedy = (
        "replicate the runs, or test more units in each and give the passes out of trials"
        if family == "binomial"
        else "replicate the runs, or observe each for longer, so that fewer counts are 0"
    )
    held, ending = separation["terms_without_finite_estimate"], separation["terms_whose_removal_ends_it"]
    if alike:
        cause = "Every result is the same."
    elif ending:
        cause = f"The results do not separate without {' or without '.join(ending)}."
    else:
        cause = "No single term is what separates the results: with any one term left out, they still separate."
    rest = ""
    if len(separation["runs"]) == n_runs:
        also = ", the intercept's included" if intercept else ""
        rest = f"No other run is left to settle a coefficient, so none has an estimate{also}. "
    elif intercept:
        rest = "The intercept rests on those runs too, and has no estimate either. "
    return (
        f"The results separate: the model takes {len(separation['runs'])} run(s) to {outcome}, so these terms have no "
        f"finite estimate: {', '.join(held) or 'the intercept'}. {cause} Neither the size of "
        "their effects nor a p-value can be estimated from these runs, and their coefficients, standard errors, Wald "
        f"tests and intervals are None. {rest}That the results separate is not evidence of an effect: with few runs "
        "for the terms of the model, a response that no factor affects often separates "
        f"too. For an answer, {remedy}, or fit a model with fewer terms."
    )


@dataclass(frozen=True)
class GlmSpec:
    """The generalized linear model to fit: its family, link, and how its trials, dispersion and covariance are found.

    :func:`run_glm` documents each field under its *spec* parameter.
    """

    family: str
    link: str | None = None
    trials: str | float | Sequence[float] | None = None
    dispersion: str | float | None = None
    information: str = "expected"


def run_glm(
    df: pd.DataFrame,
    formula: str,
    spec: GlmSpec | str,
    alpha: float = 0.05,
    new_points: pd.DataFrame | None = None,
    as_given: tuple[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Fit a generalized linear model and report its coefficients, fit and fitted means with their intervals.

    Parameters
    ----------
    df : DataFrame
        The runs: the factors, the response and, for a binomial count, the trials.
    formula : str
        A patsy formula, ``"y ~ A + B + A:B"``.
    spec : GlmSpec or str
        The model: a :class:`GlmSpec`, or the family's name alone for its canonical link and
        the defaults below.

        - ``family``: ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"gaussian"`` or ``"inverse_gaussian"``.
        - ``link``: the link function; ``None`` uses the family's canonical link (``"logit"``, ``"log"``,
          ``"inverse"``, ``"identity"``, ``"inverse_squared"``).
        - ``trials``: for the binomial family, the number of trials of each run, whose response is
          then the number of successes: a column of *df*, one number for every run, or one per run.
          ``None`` takes the response as 0 or 1 (one trial per run), or a fraction between them.
        - ``dispersion``: ``"pearson"``, ``"deviance"``, ``"ml"`` or a number; ``None`` fixes it at 1
          for the binomial and Poisson families and estimates it by Pearson's statistic for the
          others. A number fixes it there.
        - ``information``: ``"expected"`` or ``"observed"``, the information matrix the covariance
          of the coefficients inverts.
    alpha : float
        One less the confidence level of the intervals.
    new_points : DataFrame or None
        Settings at which to predict the mean as well, with its interval.
    as_given : tuple of (str, DataFrame), or None
        The formula and the runs as the caller gave them, where *formula* and *df* code them in another
        way: a term is taken out of that formula to see whether the results still separate.

    Returns
    -------
    dict[str, Any]
        ``family``, ``link``, ``dispersion`` and ``dispersion_method``, ``information``;
        ``reference_distribution``, what the tests and intervals read: ``"normal"`` with the dispersion fixed,
        or the t with its degrees of freedom where Pearson's statistic or the deviance estimates it. With
        ``"ml"`` it is the normal, and ``dispersion_note`` says how far that is from the level stated;
        ``coefficients``, each with its ``std_error``, Wald ``z_value`` and ``p_value``, ``ci_low`` and
        ``ci_high`` (None where there is no finite estimate), and, under a log or logit link, the
        ``exp_coefficient`` with its interval (a rate ratio or an odds ratio per unit of the term);
        ``log_likelihood``, ``deviance``, ``null_deviance``, ``pearson_chi2``, ``df_residual``, ``aic``;
        ``goodness_of_fit``, with the
        ``pearson`` and ``deviance`` tests and, for the binomial family, ``hosmer_lemeshow``; and
        ``fitted``, the mean of each run with its interval, and ``predictions`` at *new_points*.
        For the binomial family with trials, ``log_likelihood_trials`` is the log-likelihood of the
        individual trials (without the binomial coefficients), which some commercial software prints.
        The ``pearson`` and ``deviance`` tests need a known dispersion: 1 for a count, or the number
        given, which divides the statistic. For a family whose dispersion is estimated their
        ``p_value`` is None and ``goodness_of_fit_note`` says why. The chi-squared distribution is an
        approximation for large counts: with one trial per run the two tests say nothing of the fit.
        ``hosmer_lemeshow`` puts each setting in a group of its own where there are ten or fewer, on the
        settings less the terms as its degrees of freedom, and else makes ten groups, on eight. Where the
        chi-squared distribution does not hold for the statistic its ``p_value`` is None and its ``note``
        says why.

        When the terms of a binomial or Poisson model separate
        the results (see the module's text) there is also ``separation``: the
        ``terms_without_finite_estimate``, whose coefficients are None, with their standard errors, Wald tests
        and intervals; the ``terms_whose_removal_ends_it``, of which there may be none; the ``runs`` (row labels)
        whose mean goes to 0 or 1; and a ``note``. A dispersion to estimate, ``"pearson"`` or
        ``"deviance"``, is then None, as is every standard error, Wald test and interval, and
        ``dispersion_note`` says why.

    Raises
    ------
    ValueError
        If an option is not offered, a term is aliased with those before it, or the model fits every run exactly
        and its dispersion is to be estimated; or if a response is outside the family's range: below 0 or above
        the trials (above 1 without them) for the binomial family, below 0 for the Poisson, and 0 or below for
        the gamma and the inverse gaussian.
    NotConvergedError
        If the search for the estimates did not settle at a maximum of the likelihood, or took a mean to an end of
        the family's range that the link reaches, as a chance of 1 under the log link. A ``ValueError`` too.
    """
    spec = GlmSpec(spec) if isinstance(spec, str) else spec
    family, link, trials, dispersion, information = (
        spec.family,
        spec.link,
        spec.trials,
        spec.dispersion,
        spec.information,
    )
    family_class, canonical = FAMILIES[family]
    link_name = link or canonical
    glm_family = family_class(LINKS[link_name]())
    y, exog, runs = _design(formula, df)
    given = (exog, runs) if as_given is None else _design(*as_given)[1:]
    n = _trials(df, trials)
    _check_response(family, y, n, exog.index)
    weights = np.ones(len(y)) if n is None else n
    endog = y if n is None else np.column_stack([y, n - y])
    model = sm.GLM(endog, exog, family=glm_family)
    _refuse_aliased_terms(exog)
    fitted = _find_maximum(model, dispersion)
    mu = np.asarray(fitted.mu, dtype=float)
    proportion = y if n is None else y / n
    _refuse_an_end(mu, proportion, exog, family, link_name)
    pearson = float(np.sum(weights * (proportion - mu) ** 2 / glm_family.variance(mu)))
    open_ends = _OPEN_ENDS.get((family, link_name), ())
    separation, diverging = _separation_result(exog, given, proportion, open_ends, family)
    phi, method = _dispersion(
        dispersion,
        family,
        {"pearson": pearson, "deviance": float(fitted.deviance)},
        float(fitted.df_resid),
        lambda: _ml_dispersion(glm_family, proportion, mu, weights),
        exact=pearson <= _ZERO_PEARSON if family in _FIXED_DISPERSION else fits_exactly(proportion - mu, proportion),
        separated=bool(separation),
    )
    reference, reference_text = _reference(method, float(fitted.df_resid))
    critical = float(reference.ppf(1 - alpha / 2))
    scale = 1.0 if phi is None else phi  # without one, nothing that rests on it is reported
    params = fitted.params.to_numpy(dtype=float)
    _refuse_unsettled(model, params, scale, separated=bool(separation))
    cov = np.linalg.inv(-model.hessian(params, scale=scale, observed=information == "observed"))

    def means(matrix: np.ndarray) -> list[dict[str, float | None]]:
        eta = matrix @ params
        half = critical * np.sqrt(np.einsum("ij,jk,ik->i", matrix, cov, matrix))
        inverse = glm_family.link.inverse
        with np.errstate(over="ignore"):  # a run whose mean goes to 0 or 1 has the whole range as its interval
            middle = inverse(eta)
            ends = np.sort(np.column_stack([inverse(eta - half), inverse(eta + half)]), axis=1)
        return [
            {"predicted": float(m)}
            | (dict.fromkeys(("ci_low", "ci_high")) if phi is None else {"ci_low": float(lo), "ci_high": float(hi)})
            for m, (lo, hi) in zip(middle, ends, strict=True)
        ]

    # No weights: the family has held the trials since the fit, and its log density counts them (#1969).
    # A count is tested against its family's dispersion of 1 even when the standard errors use an estimate.
    known = phi if method == "fixed" else 1.0 if family in _FIXED_DISPERSION else None
    log_likelihood = float(glm_family.loglike(proportion, mu, scale=scale))
    result: dict[str, Any] = {
        "family": family,
        "link": link_name,
        "dispersion": phi,
        "dispersion_method": method,
        "information": information,
        "reference_distribution": reference_text,
        "coefficients": _coefficients(
            list(exog.columns),
            params,
            cov,
            (reference, critical),
            link_name in ("log", "logit"),
            diverging,
            tested=phi is not None,
        ),
        "log_likelihood": log_likelihood,
        "deviance": float(fitted.deviance),
        "null_deviance": float(fitted.null_deviance),
        "pearson_chi2": pearson,
        "df_residual": float(fitted.df_resid),
        "aic": float(-2 * log_likelihood + 2 * (len(params) + (method != "fixed"))),
        "goodness_of_fit": _chi_squared_tests(pearson, float(fitted.deviance), float(fitted.df_resid), known),
        "fitted": means(exog.to_numpy(dtype=float)),
    }
    if known is None:
        result["goodness_of_fit_note"] = (
            f"The dispersion of the {family} family is estimated from these runs, so the Pearson and deviance "
            "statistics measure the size of the error and not the fit of the model: they have no p-value. Give a "
            "dispersion known from elsewhere, dispersion=<value>, to test the fit."
        )
    if family == "binomial":
        result["goodness_of_fit"]["hosmer_lemeshow"] = _hosmer_lemeshow(
            (proportion * weights, weights),
            mu,
            exog.to_numpy(dtype=float),
            glm_family.link,
            separated=bool(separation),
        )
        if n is not None:
            result["log_likelihood_trials"] = _bernoulli_log_likelihood(y, n, mu)
    note = (
        _NO_DISPERSION if phi is None else _likelihood_note(len(y), float(fitted.df_resid)) if method == "ml" else None
    )
    result |= separation | ({"dispersion_note": note} if note else {})
    if new_points is not None:
        rows = build_design_matrices([exog.design_info], new_points, return_type="dataframe")[0]
        refuse_lost_points(rows.index, new_points)
        result["predictions"] = means(rows.to_numpy(dtype=float))
    return result


#: Why a separated fit has no estimate of its dispersion, and what then has no number.
_NO_DISPERSION = (
    "The dispersion is not estimated where the results separate. The runs that separate are fitted exactly and say "
    "nothing of it, and the tests and intervals take the dispersion as known, which an estimate from the few runs that "
    "are left is not. So no coefficient has a standard error, Wald test or interval, and no mean an interval (None). "
    "Leave dispersion out to fix it at 1, replicate the runs, or fit a model with fewer terms."
)


def _dispersion(
    dispersion: str | float | None,
    family: str,
    statistics: dict[str, float],
    df_resid: float,
    maximum_likelihood: Callable[[], float],
    *,
    exact: bool,
    separated: bool,
) -> tuple[float | None, str]:
    """Return the dispersion and how it was found: fixed, or estimated by Pearson, the deviance or likelihood.

    ``statistics`` holds Pearson's and the deviance, each divided by ``df_resid``. A model that fits every run
    ``exact``-ly, as one with as many estimable terms as runs does, leaves each estimate zero (the likelihood's
    too, which grows without bound as the dispersion falls), and every standard error with it: it is refused.
    Where the results are ``separated`` the dispersion is None (see :data:`_NO_DISPERSION`): with a label's cell
    all 0 and one degree of freedom left in the other runs, a null factor's test at 5% rejected in 28% of draws.
    """
    if isinstance(dispersion, (int, float)) and not isinstance(dispersion, bool):
        return float(dispersion), "fixed"
    if dispersion is None and family in _FIXED_DISPERSION:
        return 1.0, "fixed"
    method = dispersion if isinstance(dispersion, str) else "pearson"
    if separated:
        return None, method
    if exact or df_resid <= 0:
        saturated = " (it has as many estimable terms as runs)" if df_resid <= 0 else ""
        raise ValueError(
            f"The model fits every run exactly{saturated}, so the dispersion of the {family} family cannot be "
            f"estimated by {method!r}: remove a term, add runs, or fix the dispersion at a number with "
            "dispersion=<value>."
        )
    return (statistics[method] / df_resid if method in statistics else maximum_likelihood()), method


def _reference(method: str, df_resid: float) -> tuple[Any, str]:
    """Return the distribution the Wald statistics are referred to, and its name for the result.

    The normal's for a ``method`` that takes the dispersion as known, and the t's on the residual degrees of
    freedom for one that estimates it from these runs. ``"ml"`` is there to reproduce the software that prints
    it, which refers its tests to the normal.
    """
    if method in ("fixed", "ml") or df_resid <= 0:
        return stats.norm, "normal"
    return stats.t(df_resid), f"t on {df_resid:g} degrees of freedom"


def _likelihood_note(n_runs: int, df_resid: float) -> str:
    """Say how far the tests are from the level they state when the dispersion is the maximum-likelihood one.

    In a gaussian model with the identity link the statistic is t on the residual degrees of freedom times the
    root of the runs over them, so its rate is exact there.
    """
    rate = 2 * stats.t.sf(stats.norm.isf(0.025) * np.sqrt(df_resid / n_runs), df_resid)
    return (
        "The maximum-likelihood dispersion is too small in a small design, and its tests and intervals read the normal "
        "distribution, as the software that prints it does: they hold their level for many runs only. With "
        f"{n_runs} runs and {df_resid:g} residual degrees of freedom, a term with no effect has a p-value below 0.05 "
        f"in about {100 * rate:.0f}% of experiments with a gaussian response. Use dispersion='pearson' for tests on "
        "the t distribution."
    )


def _refuse_aliased_terms(exog: pd.DataFrame) -> None:
    """Raise ``ValueError`` naming each term these runs cannot tell apart from the terms before it.

    The fit itself goes through (statsmodels uses a pseudo-inverse), but the information matrix is
    singular, so the coefficients have no standard errors.
    """
    matrix = exog.to_numpy(dtype=float)
    if np.linalg.matrix_rank(matrix) == matrix.shape[1]:
        return
    kept: list[int] = []
    aliased = []
    for j, term in enumerate(exog.columns):
        if np.linalg.matrix_rank(matrix[:, [*kept, j]]) > len(kept):
            kept.append(j)
        else:
            aliased.append(str(term))
    raise ValueError(
        f"These runs cannot tell the terms {aliased} apart from the terms before them in the model, so their "
        "coefficients cannot be estimated: remove them from the model, or add runs that separate them."
    )


def _coefficients(
    terms: Sequence[str],
    params: np.ndarray,
    cov: np.ndarray,
    reference: tuple[Any, float],
    exponentiate: bool,
    diverging: np.ndarray,
    *,
    tested: bool,
) -> list[dict[str, Any]]:
    """Return each coefficient with its Wald test and interval, and, under a log or logit link, their exponentials.

    A coefficient with no finite estimate, ``diverging``, has None for all of them and for itself: what the search
    gives is where it stopped. Without ``tested``, all but the coefficients and their exponentials are None.
    ``reference`` is the distribution the Wald statistic is referred to, and its two-sided critical value.
    """
    distribution, critical = reference
    rows = []
    for term, b, s, no_estimate in zip(terms, params, np.sqrt(np.diag(cov)), diverging, strict=True):
        row: dict[str, Any] = {
            "term": term,
            "coefficient": float(b),
            "std_error": float(s),
            "z_value": float(b / s),
            "p_value": float(2 * distribution.sf(abs(b / s))),
            "ci_low": float(b - critical * s),
            "ci_high": float(b + critical * s),
        }
        if exponentiate:  # an odds ratio (logit) or a rate ratio (log) per unit of the term
            with np.errstate(over="ignore"):  # of a coefficient with no finite estimate
                row |= {
                    "exp_coefficient": float(np.exp(b)),
                    "exp_ci_low": float(np.exp(b - critical * s)),
                    "exp_ci_high": float(np.exp(b + critical * s)),
                }
        if no_estimate or not tested:
            kept = {"term"} if no_estimate else {"term", "coefficient", "exp_coefficient"}
            row |= dict.fromkeys(row.keys() - kept)
        rows.append(row)
    return rows


def _chi_squared_tests(
    pearson: float, deviance: float, df_resid: float, dispersion: float | None
) -> dict[str, dict[str, float | None]]:
    """Return Pearson's and the deviance goodness-of-fit tests, each on the residual degrees of freedom.

    Each statistic is distributed as the dispersion times a chi-squared, so it is divided by a known
    dispersion. With ``dispersion`` None, for one estimated from these runs, there is no p-value.
    """
    return {
        name: {
            "statistic": value if dispersion is None else value / dispersion,
            "df": df_resid,
            "p_value": None if dispersion is None else float(stats.chi2.sf(value / dispersion, df_resid)),
        }
        for name, value in (("pearson", pearson), ("deviance", deviance))
    }
