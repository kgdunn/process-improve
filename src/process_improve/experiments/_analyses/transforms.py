# (c) Kevin Dunn, 2010-2026. MIT License.
"""Response transforms for :func:`analyze_experiment`: validation, application, and re-use.

The model is fitted on the transformed response, so everything computed from it
(predictions, intervals, a confirmation run's comparison) is on the transformed
scale. :func:`to_model_scale` puts a new raw observation on that same scale, using the
exact transform the fit used, Box-Cox ``lambda`` included.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .box_cox import box_cox_profile, box_cox_transform

#: The transforms ``analyze_experiment`` accepts by name.
TRANSFORMS = ("log", "log10", "sqrt", "inverse", "box_cox")

#: The transforms given with a chosen parameter, as a tuple: the name, then its parameters.
CHOSEN = ("('power', p)", "('box_cox', lambda)", "('box_cox', lambda, shift)", "('angular', n)")


def validate_transform(transform: str | Sequence[Any] | None) -> dict[str, Any] | None:
    """Check a transform and return what it is: ``{"transform": name}`` and its chosen parameters, or None.

    A name is one of :data:`TRANSFORMS`; a tuple is one of :data:`CHOSEN`. ``"box_cox"`` alone has no
    ``box_cox_lambda`` yet: it is chosen from the fit (:func:`transform_response`).
    """
    if transform is None:
        return None
    if isinstance(transform, str):
        if transform not in TRANSFORMS:
            raise ValueError(
                f"Unknown transform {transform!r}; use one of {', '.join(TRANSFORMS)}, a tuple "
                f"{', '.join(CHOSEN)}, or None."
            )
        return {"transform": transform}
    form = tuple(transform) if isinstance(transform, (tuple, list)) else ()
    name, values = (form[0], form[1:]) if form else (None, ())
    if not all(_is_finite_number(v) for v in values):
        name = None  # a parameter that is not a finite number
    if name == "power" and len(values) == 1 and values[0] != 0:
        return {"transform": "power", "power_exponent": float(values[0])}
    if name == "box_cox" and len(values) in (1, 2):
        return {"transform": "box_cox", "box_cox_lambda": float(values[0])} | (
            {"box_cox_shift": float(values[1])} if len(values) == 2 else {}
        )
    if name == "angular" and len(values) == 1 and float(values[0]).is_integer() and values[0] >= 1:
        return {"transform": "angular", "angular_trials": int(values[0])}
    raise ValueError(
        f"Unknown transform {transform!r}; a transform with a chosen parameter is one of {', '.join(CHOSEN)}: "
        "a power p other than 0 (for 0, use 'log'), any lambda and shift, and n, the trials of each count, "
        "a whole number of at least 1."
    )


def _is_finite_number(value: object) -> bool:
    """Return whether ``value`` is a real number, not a bool, that a float holds and that is finite."""
    try:
        return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an int past a float's range, as JSON can give
        return False


def _check_domain(values: np.ndarray, info: dict[str, Any], what: str) -> None:
    """Raise when ``values`` fall outside the domain of the transform ``info`` describes."""
    transform = info["transform"]
    shift = info.get("box_cox_shift", 0.0)
    if transform == "box_cox" and shift and np.any(values + shift <= 0):
        raise ValueError(
            f"transform=('box_cox', lambda, {shift:g}) needs every {what} plus the shift to be positive; "
            f"it has values <= {-shift:g}. Choose a larger shift, or a different transform."
        )
    power = info.get("power_exponent", 1.0)
    if transform == "power" and np.any(values <= 0 if power < 0 else values < 0):
        raise ValueError(
            f"transform=('power', {power:g}) needs every {what} to be "
            f"{'positive' if power < 0 else 'non-negative'}; it has values {'<= 0' if power < 0 else 'below 0'}. "
            "Shift the response, or pick a different transform."
        )
    trials = info.get("angular_trials")
    if transform == "angular" and np.any((values < 0) | (values > trials) | (values != np.round(values))):
        raise ValueError(
            f"transform=('angular', {trials}) is for counts out of {trials}: every {what} must be a whole number "
            f"from 0 to {trials}, and it has values that are not. For fractions, multiply them by {trials} first."
        )
    if transform in ("log", "log10", "box_cox") and not shift and np.any(values <= 0):
        raise ValueError(
            f"transform={transform!r} needs every {what} to be positive; it has values <= 0. "
            "Shift the response, or pick a different transform."
        )
    if transform == "sqrt" and np.any(values < 0):
        raise ValueError(
            f"transform='sqrt' needs every {what} to be non-negative; it has negative values. "
            "Shift the response, or pick a different transform."
        )
    if transform == "inverse" and np.any(values == 0):
        # SEC-26 (#275): a zero would give inf, then a LinAlgError downstream.
        raise ValueError(
            f"transform='inverse' is undefined when the {what} contains zero. Remove the zero "
            "observations or pick a different transform."
        )


def transform_response(
    y: np.ndarray,
    transform: str | Sequence[Any] | None,
    exog: Callable[[], np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Transform the response, and describe the transform so it can be re-applied.

    Parameters
    ----------
    y : numpy.ndarray
        The raw response.
    transform : str, tuple or None
        One of :data:`TRANSFORMS`, one of :data:`CHOSEN`, or ``None``.
    exog : Callable[[], numpy.ndarray]
        Returns the model matrix; called only for ``"box_cox"``, whose ``lambda`` is chosen
        by the profile likelihood of that model.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, Any]]
        The transformed response, and ``{"transform": name}`` plus the transform's parameters:
        ``"box_cox_lambda"`` (chosen or given) and ``"box_cox_shift"`` (when given), ``"power_exponent"``,
        or ``"angular_trials"``.

    Raises
    ------
    ValueError
        When the transform is unknown, the response is outside its domain, or the transform's parameter takes
        the response past what double precision holds: a value or a sum of squares that overflows, or runs
        that differ made all the same.
    """
    info = validate_transform(transform)
    y = np.asarray(y, dtype=float)
    if info is None:
        return y, {"transform": None}
    _check_domain(y, info, "response")
    if info["transform"] == "box_cox" and "box_cox_lambda" not in info:
        lmbda, _ = box_cox_profile(y, exog())
        info["box_cox_lambda"] = lmbda
    found = to_model_scale(y, info)
    with np.errstate(over="ignore"):
        squares = float(np.sum(np.square(found)))
    if not np.isfinite(squares) or (found.size and np.ptp(found) == 0 < np.ptp(y)):
        raise ValueError(
            f"transform={transform!r} takes the response past what double precision holds: its values or their "
            "sums of squares overflow, or the runs come out all the same. Choose a parameter nearer 1, or nearer "
            "0 for a Box-Cox lambda, or change the response's units."
        )
    return found, info


def to_model_scale(values: np.ndarray, info: dict[str, Any], what: str = "response") -> np.ndarray:
    """Apply the transform described by ``info`` (from :func:`transform_response`) to raw ``values``."""
    values = np.asarray(values, dtype=float)
    transform = info.get("transform")
    if transform is None:
        return values
    _check_domain(values, info, what)
    return _FORWARD[transform](values, info)


def _angular(counts: np.ndarray, trials: int) -> np.ndarray:
    """Return the angle whose squared sine is the fraction ``counts / trials``, in degrees, with Bartlett's ends.

    A count of 0 is taken as 1/4 and a count of ``trials`` as ``trials - 1/4``, so the ends are not stuck at 0 and
    90 degrees whatever the number of trials (8.30 and 81.70 for 12 trials).
    """
    taken = np.where(counts == 0, 0.25, np.where(counts == trials, trials - 0.25, counts))
    return np.degrees(np.arcsin(np.sqrt(taken / trials)))


def to_original_scale(values: ArrayLike, info: dict[str, Any]) -> np.ndarray:
    """Undo the transform described by ``info``: the inverse of :func:`to_model_scale`.

    A prediction put back this way is the response's median, not its mean, when the errors are
    symmetric on the model's scale: a monotone transform keeps the median and not the mean. A value
    below the transform's range, such as an interval's end below 0 for ``"sqrt"``, is the edge of the
    response's range (0, or ``inf`` for a negative power); ``"inverse"`` gives ``inf`` at 0. The angular
    transform's ends come back as Bartlett's values: a count of 0 as 1/4, and one of ``n`` as ``n - 1/4``.
    """
    values = np.asarray(values, dtype=float)
    transform = info.get("transform")
    if transform is None:
        return values
    with np.errstate(divide="ignore"):
        if transform == "power":  # beyond the power's range is the edge of the response's: 0, or inf for p < 0
            return np.power(np.maximum(values, 0.0), 1.0 / info["power_exponent"])
        if transform == "angular":  # an angle past 0 or 90 degrees is the edge of the counts
            return info["angular_trials"] * np.square(np.sin(np.radians(np.clip(values, 0.0, 90.0))))
        if transform != "box_cox":
            return _INVERSES[transform](values)
        lmbda = float(info["box_cox_lambda"])
        found = np.exp(values) if lmbda == 0.0 else np.power(np.maximum(lmbda * values + 1.0, 0.0), 1.0 / lmbda)
        return found - info.get("box_cox_shift", 0.0)


#: Each transform, from the response's scale to the model's, given its description, for :func:`to_model_scale`.
_FORWARD: dict[str, Callable[[np.ndarray, dict[str, Any]], np.ndarray]] = {
    "log": lambda v, _: np.log(v),
    "log10": lambda v, _: np.log10(v),  # the common log, whose sums of squares are the natural log's over ln(10)^2
    "sqrt": lambda v, _: np.sqrt(v),
    "inverse": lambda v, _: 1.0 / v,
    "power": lambda v, info: np.power(v, info["power_exponent"]),
    "angular": lambda v, info: _angular(v, info["angular_trials"]),
    "box_cox": lambda v, info: box_cox_transform(v + info.get("box_cox_shift", 0.0), float(info["box_cox_lambda"])),
}

#: The inverse of each fixed transform, for :func:`to_original_scale`.
_INVERSES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "log": np.exp,
    "log10": lambda v: np.power(10.0, v),
    "sqrt": lambda v: np.square(np.maximum(v, 0.0)),
    "inverse": lambda v: 1.0 / v,
}


#: Each chosen parameter, as a label names it, and the key that holds it.
_PARAMETERS = (
    ("p", "power_exponent"),
    ("lambda", "box_cox_lambda"),
    ("shift", "box_cox_shift"),
    ("n", "angular_trials"),
)


def transform_label(info: dict[str, Any], name: str) -> str:
    """Name the response on the model's scale, with the transform's parameters: ``power(y, p=0.5)``, or ``y``."""
    transform = info.get("transform")
    if not transform or transform == "none":
        return name
    given = [f"{label}={info[key]:.4g}" for label, key in _PARAMETERS if info.get(key) is not None]
    return f"{transform}({', '.join([name, *given])})"
