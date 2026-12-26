# (c) Kevin Dunn, 2010-2026. MIT License.
r"""The next runs of a study from a model of every run so far: expected improvement on a Gaussian process.

After each round the question is which runs come next. Where the response is close to a quadratic
over the region, the polynomial route (:func:`~process_improve.experiments.recommend_next_step`) answers
it with fewer runs and with tests. Where it is not, the usual method (Jones, Schonlau and Welch,
1998) fits a Gaussian process to the runs and proposes the setting where the expected improvement
over the best result so far is largest:

.. math::

    \operatorname{EI}(x) = (b - \hat y(x))\,\Phi(z) + s(x)\,\phi(z), \qquad z = \frac{b - \hat y(x)}{s(x)},

for a minimum sought, with :math:`\hat y` the prediction, :math:`s` its standard error and :math:`b`
the best so far. A setting is proposed because it looks good (a low :math:`\hat y`), or because
little is known there (a large :math:`s`). For a target :math:`t` the improvement is in the distance
from it, :math:`d` being the smallest so far: :math:`\operatorname{E}[\max(d - |Y - t|, 0)]` for
:math:`Y` normal with that mean and standard error, worked exactly over the band from :math:`t - d`
to :math:`t + d`. With a noise term, the best so far is the best predicted
mean at the runs made, not the best single result, which may be a lucky one.

The settings come from the region, :class:`~process_improve.experiments.region.DesignRegion`, so a
proposed run keeps every limit on the settings with no code of its own for them. A categorical factor
enters the model with one parameter, the correlation of two runs that differ in its level only, and a
blend's components as numbers; the region draws the levels and keeps a blend's proportions summing to 1. A batch of runs
to make before any result is read follows the "kriging believer" rule (Ginsbourger, Le Riche and
Carraro, 2010): each run chosen is taken to give its prediction, and the next is chosen with it
among the runs; the model's parameters are not estimated again inside the batch.

Other responses held inside limits (``response_limits``) each get a Gaussian process of their own. A run is
then judged by its expected improvement times the probability that every limited response falls inside its
limits (Schonlau, Welch and Jones, 1998; Gardner and others, 2014), and the best so far is the best run that
meets the limits. Until a run meets them there is nothing to improve on, and the next run is where meeting
them is most likely.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import log_ndtr

from process_improve._linalg import is_negligible
from process_improve._random import check_random_state
from process_improve.experiments.factor import FactorType
from process_improve.experiments.gaussian_process import GaussianProcessFit, fit_gaussian_process
from process_improve.experiments.region import DesignRegion

if TYPE_CHECKING:
    from collections.abc import Sequence

    from process_improve.experiments.factor import Factor

#: What a study can aim for: a target takes its value as ``target``.
GOALS = ("maximize", "minimize", "target")

#: The most runs one call proposes, and the settings it draws from the region to choose each among.
MAX_RUNS = 50
N_CANDIDATES = 4000

#: Rounds of the local search around the best setting drawn, the settings each draws, and the first round's
#: half-width in coded units; each round halves it.
_POLISH_ROUNDS = 4
_POLISH_DRAWS = 400
_POLISH_WIDTH = 0.2


@dataclass(frozen=True)
class SuggestedRuns:
    """The runs :func:`suggest_next_runs` proposes, and what they were chosen from.

    Attributes
    ----------
    runs : pandas.DataFrame
        One row per run, in the order to make them, fewer than ``n_runs`` when, without a noise
        term, the search finds no setting not already run or proposed (as once every combination
        of categorical levels is): each factor in its own units, the
        ``predicted`` output there, its ``std_error`` and the ``expected_improvement``. With
        ``response_limits``, also each limited response's prediction, under its own name, and
        ``within_limits``, the probability that the mean of every one falls inside its limits,
        each taken as independent and normal with its model's prediction and standard error; the
        expected improvement is then already multiplied by it.
    best : float
        The best so far that each run is to improve on: for a target, the output closest to it.
        With ``response_limits``, the best among the runs that meet them (by their predicted means,
        with a noise term). NaN while none does: the improvement ratio is then NaN, and so is the
        expected improvement of each run chosen before one is believed to meet them, each of
        which goes where meeting them is most likely.
    improvement_ratio : float
        The first run's expected improvement as a fraction of the range of the outputs, the largest
        less the smallest, over every run so far; for a target, as a fraction of the best's distance
        from it (of the range when the best is on it). Neither changes when a constant is added to the
        output or its units change. Below 1% little is left to gain, and confirmation runs at the best
        setting are the next step. Jones, Schonlau and Welch take their 1% of the best output, which
        needs an output whose zero has a meaning: a temperature in degrees Celsius has none.
    fit : GaussianProcessFit
        The model of every run so far.
    """

    runs: pd.DataFrame
    best: float
    improvement_ratio: float
    fit: GaussianProcessFit = field(repr=False)


def suggest_next_runs(  # noqa: PLR0913 - the study, its goal, where to look and how many runs
    factors: list[Factor],
    runs: pd.DataFrame,
    response: str,
    *,
    goal: str = "maximize",
    target: float | None = None,
    region: DesignRegion | None = None,
    n_runs: int = 1,
    noise: bool = True,
    response_limits: Mapping[str, Sequence[float | None]] | None = None,
    setting_step: Mapping[str, float] | None = None,
    random_state: int | np.random.Generator | None = 42,
) -> SuggestedRuns:
    """Propose the next runs: where the expected improvement over the best result so far is largest.

    Parameters
    ----------
    factors : list[Factor]
        The study's factors: numeric ones with their ranges, categorical ones with their levels, and
        mixture components (a blend's proportions, which sum to 1), as for ``generate_design``.
    runs : pandas.DataFrame
        Every run so far: a column per factor, in its own units, and the ``response``.
    response : str
        The output's column.
    goal : str
        ``"maximize"``, ``"minimize"`` or ``"target"``.
    target : float or None
        The value to reach, for ``goal="target"`` only.
    region : DesignRegion or None
        Where a run may be made: the factors' box with any limits on the settings. The box
        of the factors by default.
    n_runs : int
        How many runs to propose, 1 to :data:`MAX_RUNS`, to be made before any result is read.
    noise : bool
        Fit the model with a noise term, as a physical experiment's runs need; False for a
        computer experiment, which gives the same output at the same inputs, so a setting already
        run or proposed is not proposed again: the batch stops short of ``n_runs`` once the search
        finds no other.
    response_limits : mapping or None
        Other responses to hold inside limits while ``response`` improves, each a column of
        ``runs`` mapped to its ``(low, high)``; None for no limit on that side. For example
        ``{"purity": (98.0, None)}``.
    setting_step : mapping or None
        How finely the plant sets a numeric factor: its name mapped to the smallest change the plant
        can make in it, in its own units, such as ``{"T": 5.0}``. Two runs whose every numeric factor
        differs by less than its step, at the same categorical levels, are one setting to the plant,
        so no two runs of the batch are (nor, with ``noise=False``, a run and one already made). The
        batch stops short of ``n_runs`` once the search finds no other setting. None, the default,
        tells every two settings apart.
    random_state : int, numpy.random.Generator or None
        Seeds the draws and the model's fit.

    Returns
    -------
    SuggestedRuns
        The runs, the best so far, the improvement ratio and the model.

    Raises
    ------
    ValueError
        If no factor is given, a factor takes the name of an output column (``predicted``,
        ``std_error``, ``expected_improvement`` or ``within_limits``), the goal is not one of
        :data:`GOALS` or a target goal has no finite ``target`` (or another goal has one), a factor
        or the response is not a column of ``runs``, ``n_runs`` is out of range, ``response_limits`` is not
        a mapping, names the response, a factor, an output column or no column of ``runs``, names a
        column with a missing value or one value throughout, or gives a limit that is not a pair of
        numbers with the low below the high, or ``setting_step`` names no numeric factor or gives a
        step that is not a positive number up to the factor's range, or ``noise=False`` and every
        setting the search finds
        is one already run (as once every combination of categorical levels is), or a model cannot be fitted (see
        :func:`fit_gaussian_process`), or the region cannot be sampled (a blend whose components can be left
        out).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from process_improve.experiments import Factor, suggest_next_runs
    >>> factors = [Factor(name="x", low=0, high=1)]
    >>> runs = pd.DataFrame({"x": [0.0, 0.3, 0.6, 1.0]}).assign(y=lambda d: np.sin(3 * d["x"]))
    >>> found = suggest_next_runs(factors, runs, "y", noise=False)
    >>> 0.3 < found.runs["x"].iloc[0] < 0.7  # the maximum of sin(3x) is at 0.52
    True
    """
    bounds = _check(factors, runs, response, goal, n_runs, target, response_limits)
    steps = _steps(factors, setting_step)
    names = [f.name for f in factors]
    rng = check_random_state(random_state)
    seed = int(rng.integers(2**31))
    region = region or DesignRegion(factors)
    runs = runs.assign(**{f.name: _labelled(runs[f.name], f) for f in factors if f.type == FactorType.categorical})
    fit = fit_gaussian_process(runs[[*names, response]], response, names, noise=noise, random_state=seed)
    limits = _Limits(
        {
            name: fit_gaussian_process(runs[[*names, name]], name, names, noise=noise, random_state=seed)
            for name in bounds
        },
        bounds,
    )
    aim = _Aim(goal, target)
    made = runs[names]
    at_runs = (fit.predict(made)["predicted"] if noise else runs[response]).to_numpy(dtype=float)
    # With a noise term a run meets the limits by its predicted means, as the best so far is its predicted mean.
    meets = limits.met(made, None if noise else runs)
    least: float | None = None
    best = scale = float("nan")
    if meets.any():
        best = float(at_runs[meets][int(np.argmin(aim.loss(at_runs[meets])))])
        least = float(aim.loss(np.array([best]))[0])
        # The range, not the size of the best: a constant added to the response then changes nothing (#1988).
        scale = float(np.ptp(runs[response].to_numpy(dtype=float)))
        if goal == "target" and not is_negligible(least, scale):
            scale = least
    chosen, model = [], fit
    # Without a noise term a run where one was made or proposed gives its output again: no setting of these is run.
    # With steps, no two runs of the batch are one setting to the plant.
    taken = None if noise and not setting_step else _Taken(factors, steps)
    if not noise and taken is not None:
        taken.add(made)
    for _ in range(n_runs):
        score = _Score(model, limits, least, aim)
        setting, best_score = _best_setting(score, factors, region, rng, taken)
        if taken is not None:
            if taken.among(setting)[0]:
                break  # the search found no setting that is not
            taken.add(setting)
        predicted = model.predict(setting)
        log_inside, outputs = limits.log_probability(setting)
        chosen.append(
            setting.assign(
                **predicted[["predicted", "std_error"]],
                expected_improvement=score.reported(best_score),
                **({**outputs, "within_limits": np.exp(log_inside)} if bounds else {}),
            )
        )
        # The kriging believer: the run is taken to give its prediction, which joins the runs and may be the new
        # best, and the next run is chosen with it; so no two runs of a batch go to one place.
        if limits.met(setting, pd.DataFrame(outputs)).all():
            loss = float(aim.loss(predicted["predicted"].to_numpy(dtype=float))[0])
            least = loss if least is None else min(least, loss)
        model, limits = model.with_runs(setting, predicted["predicted"].to_numpy()), limits.with_runs(setting)
    if not chosen:
        raise ValueError(
            "With noise=False every setting the search found is one already run (or within a setting_step of one), "
            "whose output is known: no run is left to propose, as when every combination of the categorical "
            "factors' levels has been run."
        )
    proposed = pd.concat(chosen, ignore_index=True)
    # NaN while no run meets the limits: there is no best to scale by, nor an improvement on it.
    ratio = float(proposed["expected_improvement"].iloc[0] / scale)
    return SuggestedRuns(proposed, best, ratio, fit)


def _range(factor: Factor) -> float:
    """Return a numeric factor's range, 1 where it has none (a blend's component bounded by the others)."""
    low = 0.0 if factor.low is None else float(factor.low)
    return ((1.0 if factor.high is None else float(factor.high)) - low) or 1.0


def _steps(factors: list[Factor], setting_step: Mapping[str, float] | None) -> dict[str, float]:
    """Return each numeric factor's step, 1e-9 of its range where none is given; refuse a step that cannot be one."""
    numeric = {f.name: f for f in factors if f.type != FactorType.categorical}
    if setting_step is not None and not isinstance(setting_step, Mapping):
        msg = (
            f"setting_step maps a numeric factor to the smallest change the plant can make in it. Got {setting_step!r}."
        )
        raise ValueError(msg)
    given = dict(setting_step or {})
    for name, step in given.items():
        if name not in numeric:
            msg = f"setting_step[{name!r}]: {name!r} is not a numeric factor, so it has no step."
            raise ValueError(msg)
        if not (_finite(step) and 0 < step <= _range(numeric[name])):
            msg = f"setting_step[{name!r}] = {step!r}: give a positive number up to the factor's range."
            raise ValueError(msg)
    return {name: float(given.get(name, 1e-9 * _range(f))) for name, f in numeric.items()}


class _Taken:
    """The settings already run or proposed, and whether a point is one of them to the plant.

    A point is one of them when its categorical levels are theirs and each numeric factor is less than its step
    from theirs: by default 1e-9 of its range, so only the same setting is.
    """

    def __init__(self, factors: list[Factor], steps: dict[str, float]) -> None:
        self.numeric, self.step = list(steps), np.array(list(steps.values()))
        self.labels = [f.name for f in factors if f.type == FactorType.categorical]
        self.numbers = np.empty((0, len(self.numeric)))
        self.levels = np.empty((0, len(self.labels)), dtype=str)

    def _split(self, points: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return points[self.numeric].to_numpy(dtype=float), points[self.labels].astype(str).to_numpy()

    def add(self, points: pd.DataFrame) -> None:
        """Count these settings as run or proposed."""
        numbers, levels = self._split(points)
        self.numbers, self.levels = np.vstack([self.numbers, numbers]), np.vstack([self.levels, levels])

    def among(self, points: pd.DataFrame) -> np.ndarray:
        """Return, for each point, whether it is one of the settings run or proposed."""
        numbers, levels = self._split(points)
        found = np.zeros(len(points), dtype=bool)
        # A setting taken at a time, and a factor at a time on the points still near it, which are soon few: every
        # point against every setting at once needs points x taken x factors numbers, hundreds of MB at the tool's
        # 200 runs and 50 factors.
        for taken, labels in zip(self.numbers, self.levels, strict=True):
            near = np.arange(len(points))
            for j, step in enumerate(self.step):
                near = near[np.abs(numbers[near, j] - taken[j]) < step]
            found[near[(levels[near] == labels).all(axis=1)]] = True
        return found


def _labelled(column: pd.Series, factor: Factor) -> pd.Categorical:
    """Return a categorical factor's column as its own levels, each run's matched as text: 1 is the level "1".

    The category type tells the model that levels written as numbers have no order, and the region draws the levels
    as the factor holds them, so a run's level must be the same object for the model to know it.
    """
    by_text = {str(level): level for level in factor.levels or ()}
    unknown = sorted({str(value) for value in column.dropna() if str(value) not in by_text})
    if unknown:
        msg = f"The runs hold {unknown} for {factor.name!r}, which are not among its levels {list(by_text)}."
        raise ValueError(msg)
    return pd.Categorical([by_text.get(str(value)) if pd.notna(value) else None for value in column])


def _check(
    factors: list[Factor],
    runs: pd.DataFrame,
    response: str,
    goal: str,
    n_runs: int,
    target: float | None,
    response_limits: Mapping[str, Sequence[float | None]] | None,
) -> dict[str, tuple[float, float]]:
    """Refuse what :func:`suggest_next_runs` cannot work with, each in a sentence; return the response limits.

    A missing side of a limit is returned as an infinite one.
    """
    if not factors:
        msg = "suggest_next_runs takes one or more factors."
        raise ValueError(msg)
    if goal not in GOALS:
        msg = f"goal={goal!r} is not one of {list(GOALS)}."
        raise ValueError(msg)
    if (goal == "target") != (target is not None) or (target is not None and not np.isfinite(target)):
        msg = f"goal={goal!r} with target={target!r}: give a finite target with goal='target', and none otherwise."
        raise ValueError(msg)
    taken = [f.name for f in factors if f.name in _OUTPUTS]
    if taken:
        msg = f"A factor may not be named {taken[0]!r}: the proposed runs give that column to the model's output."
        raise ValueError(msg)
    missing = [name for name in [*(f.name for f in factors), response] if name not in runs.columns]
    if missing:
        msg = f"The runs have no column {missing[0]!r}: give each factor's settings and the response."
        raise ValueError(msg)
    if not (isinstance(n_runs, int) and 1 <= n_runs <= MAX_RUNS):
        msg = f"n_runs={n_runs!r}: propose 1 to {MAX_RUNS} runs."
        raise ValueError(msg)
    if response_limits is not None and not isinstance(response_limits, Mapping):
        msg = f"response_limits maps each limited response to its (low, high). Got {response_limits!r}."
        raise ValueError(msg)
    return {name: _limit(name, pair, runs, response, factors) for name, pair in (response_limits or {}).items()}


#: The columns of the proposed runs, which a limited response's prediction must not take the name of.
_OUTPUTS = ("predicted", "std_error", "expected_improvement", "within_limits")


def _limit(name: str, pair: object, runs: pd.DataFrame, response: str, factors: list[Factor]) -> tuple[float, float]:
    """Return one response's limits as (low, high), a missing side infinite; refuse them in a sentence."""
    taken = name == response or name in _OUTPUTS or name in {f.name for f in factors}
    if not isinstance(name, str) or taken or name not in runs.columns:
        msg = (
            f"response_limits names {name!r}: name another response, a column of the runs, not the response "
            f"improved, a factor or one of {list(_OUTPUTS)}."
        )
        raise ValueError(msg)
    values = pd.to_numeric(runs[name], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.ptp(values) == 0:
        msg = f"response_limits[{name!r}]: its column needs a number at every run, and must vary, to be modelled."
        raise ValueError(msg)
    sides = tuple(pair) if isinstance(pair, tuple | list) else ()
    finite = [_finite(side) for side in sides if side is not None]
    if len(sides) != 2 or not finite or not all(finite) or (None not in sides and not sides[0] < sides[1]):
        msg = (
            f"response_limits[{name!r}] = {pair!r}: give (low, high), finite numbers with low below high, "
            "None for no limit on that side."
        )
        raise ValueError(msg)
    low, high = sides
    return (-np.inf if low is None else float(low)), (np.inf if high is None else float(high))


def _finite(value: object) -> bool:
    """Say whether a value is a finite real number, and not a boolean."""
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _log_inside(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Return log P(low <= Z <= high) for a standard normal Z, accurate far into either tail.

    Above the mean the interval is reflected below it, so that the difference is of two small numbers
    rather than of two numbers close to 1, which rounds to 0 some 8 standard errors out.
    """
    upper = low > 0
    near, far = np.where(upper, -high, low), np.where(upper, -low, high)
    log_far = log_ndtr(far)
    with np.errstate(divide="ignore", invalid="ignore"):
        return log_far + np.log1p(-np.exp(log_ndtr(near) - log_far))


@dataclass(frozen=True)
class _Limits:
    """The responses held inside limits: a Gaussian process of each, and its (low, high)."""

    fits: dict[str, GaussianProcessFit]
    bounds: dict[str, tuple[float, float]]

    def log_probability(self, points: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return the log of the probability that every limited mean is inside its limits at each point, and each.

        The means are taken as independent, each normal with its model's prediction and standard error.
        """
        log_inside, predicted = np.zeros(len(points)), {}
        for name, fit in self.fits.items():
            found = fit.predict(points)
            mean, spread = found["predicted"].to_numpy(), found["std_error"].to_numpy()
            low, high = self.bounds[name]
            with np.errstate(divide="ignore", invalid="ignore"):
                chance = _log_inside((low - mean) / spread, (high - mean) / spread)
            log_inside += np.where(spread > 0, chance, np.where((low <= mean) & (mean <= high), 0.0, -np.inf))
            predicted[name] = mean
        return log_inside, predicted

    def met(self, points: pd.DataFrame, outputs: pd.DataFrame | None) -> np.ndarray:
        """Say which points have every limited response inside its limits: its ``outputs``, else its prediction."""
        meets = np.ones(len(points), dtype=bool)
        for name, fit in self.fits.items():
            at = fit.predict(points)["predicted"] if outputs is None else outputs[name]
            low, high = self.bounds[name]
            meets &= ((low <= at) & (at <= high)).to_numpy()
        return meets

    def with_runs(self, points: pd.DataFrame) -> _Limits:
        """Return the models with a run at each point, taken to give its prediction (the kriging believer)."""
        grown = {
            name: fit.with_runs(points, fit.predict(points)["predicted"].to_numpy()) for name, fit in self.fits.items()
        }
        return _Limits(grown, self.bounds)


@dataclass(frozen=True)
class _Score:
    """What a setting is judged by: its expected improvement times the chance it meets the limits.

    While no run meets them, ``least`` is None and the chance alone judges it. With limits the score is a
    logarithm, so that settings far from meeting them are still ranked rather than all tied at 0.
    """

    fit: GaussianProcessFit
    limits: _Limits
    least: float | None
    aim: _Aim

    def __call__(self, points: pd.DataFrame) -> np.ndarray:
        """Return each point's score."""
        log_inside = self.limits.log_probability(points)[0]
        if self.least is None:
            return log_inside
        found = self.fit.predict(points)
        gain = self.aim.improvement(found["predicted"].to_numpy(), found["std_error"].to_numpy(), self.least)
        if not self.limits.fits:
            return gain
        with np.errstate(divide="ignore"):
            return np.log(gain) + log_inside

    def reported(self, score: float) -> float:
        """Return a score as the expected improvement a run reports: NaN while no run meets the limits."""
        if self.least is None:
            return float("nan")
        return score if not self.limits.fits else math.exp(score)


@dataclass(frozen=True)
class _Aim:
    """What a run is judged by: its loss, the smaller the better, and the expected improvement in it."""

    goal: str
    target: float | None = None

    def loss(self, outputs: np.ndarray) -> np.ndarray:
        """Return each output's loss: itself for a minimum, its negative for a maximum, its distance from a target."""
        if self.goal == "target":
            return np.abs(outputs - self._at)
        return outputs if self.goal == "minimize" else -outputs

    @property
    def _at(self) -> float:
        """The target, which _check has made sure a target goal has."""
        return 0.0 if self.target is None else self.target

    def improvement(self, mean: np.ndarray, spread: np.ndarray, least: float) -> np.ndarray:
        """Return the expected amount by which an output, normal with ``mean`` and ``spread``, lowers ``least``."""
        cdf, pdf = stats.norm.cdf, stats.norm.pdf
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.goal != "target":
                z = (least - self.loss(mean)) / spread
                gain = (least - self.loss(mean)) * cdf(z) + spread * pdf(z)
            else:
                # E[max(least - |Y - t|, 0)]: the band from t - least to t + least, each half a linear integral
                t = self._at
                low, aim, high = (((at - mean) / spread) for at in (t - least, t, t + least))
                gain = (mean - t + least) * (cdf(aim) - cdf(low)) + spread * (pdf(low) - pdf(aim))
                gain += (t + least - mean) * (cdf(high) - cdf(aim)) - spread * (pdf(aim) - pdf(high))
        return np.where(spread > 0, np.clip(np.nan_to_num(gain), 0.0, None), 0.0)


def _actual(points: pd.DataFrame, factors: list[Factor]) -> pd.DataFrame:
    """Return settings in design units in the factors' own: a numeric factor from coded units; a blend's proportions
    and a categorical factor's levels as they are.
    """
    return pd.DataFrame(
        {
            f.name: f.low + (points[f.name] + 1.0) / 2.0 * (f.high - f.low)  # type: ignore[operator]
            if f.type == FactorType.continuous
            else points[f.name]
            for f in factors
        }
    )


def _best_setting(
    score: _Score, factors: list[Factor], region: DesignRegion, rng: np.random.Generator, taken: _Taken | None
) -> tuple[pd.DataFrame, float]:
    """Return the setting of largest score, as one row in the factors' units, and that score.

    Settings are drawn from the region, and the best is then searched around: each round draws settings in a
    box about it, half as wide as the round before, and keeps those the region allows. The categorical levels
    stay as drawn, and a step along a blend's components sums to 0, so the blend still sums to 1. A setting among
    ``taken`` scores -inf, so it is returned only when every setting drawn is one.
    """

    def scored(points: pd.DataFrame) -> np.ndarray:
        gains = score(points)
        if taken is not None:
            gains = np.where(taken.among(points), -np.inf, gains)
        return gains

    drawn = region.sample_frame(N_CANDIDATES, rng)
    gains = scored(_actual(drawn, factors))
    best = int(np.argmax(gains))
    at, gain = drawn[region.names].to_numpy(dtype=float)[best], float(gains[best])
    levels = drawn.drop(columns=region.names).iloc[[best]].reset_index(drop=True)
    held = region if region.rules is None else region.given(**{n: levels.loc[0, n] for n in region.rules.factors})
    low, high = np.array(region.bounds, dtype=float).reshape(-1, 2).T
    blend = np.isin(region.names, region.mixture_names)

    def frame(settings: np.ndarray) -> pd.DataFrame:
        """Return numeric settings in design units, with the levels drawn, in the factors' own units."""
        return _actual(pd.DataFrame(settings, columns=region.names).join(levels, how="cross"), factors)

    width = _POLISH_WIDTH
    for _ in range(_POLISH_ROUNDS):
        step = rng.uniform(-width, width, (_POLISH_DRAWS, len(at))) * (high - low) / 2.0
        if blend.any():
            step[:, blend] -= step[:, blend].mean(axis=1, keepdims=True)
        near = np.where(blend, at + step, np.clip(at + step, low, high))
        near = near[held.feasible(near)]
        if len(near):
            gains = scored(frame(near))
            if gains.max() > gain:
                at, gain = near[int(np.argmax(gains))], float(gains.max())
        width /= 2.0
    return frame(at[None, :]), gain
