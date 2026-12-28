# (c) Kevin Dunn, 2010-2026. MIT License.
"""The fitted model behind the plots: its prediction at any setting, as the fit itself gives it.

A plot has the result of an analysis, not the fit. The result holds the formula, the scale of the
coefficients (``coding`` and ``factor_coding``) and the levels of each factor of labels
(``factor_levels``), so the design matrix can be built again: a setting becomes a row of the frame the
model was fitted to, with the same stored values, and patsy expands it. No level is recognized by the name
a contrast gives it. :func:`settled` is the one place where what a user writes becomes a stored value.
"""

from __future__ import annotations

import itertools
import math
import numbers
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from patsy import DesignInfo, NAAction, build_design_matrices, incr_dbuilder

from process_improve.experiments.visualization.plots.registry import _merged

if TYPE_CHECKING:
    from process_improve.experiments.visualization.plots.registry import BasePlot

#: A power of a factor as a model term: ``I(A ** 2)`` or ``np.power(A, 2)``.
_POWER_TERM = re.compile(r"I\(\w+\s*\*\*\s*\d+\)|(?:np\.)?power\(\w+\s*,\s*\d+\)")


class Labels(NamedTuple):
    """A factor whose settings are levels and not a range: its levels, and the two coded as -1 and +1, if any."""

    levels: list[Any]
    ends: tuple[Any, Any] | None

    @property
    def known(self) -> list[Any]:
        """The levels a setting can be at: the two that are coded, or every level."""
        return list(self.ends or self.levels)

    def find(self, value: Any) -> Any:  # noqa: ANN401
        """Return the level that ``value`` is, or None: text is matched as text, and a number as a number."""
        return next((level for level in self.known if _is_same(level, value)), None)


def _is_label(value: Any) -> bool:  # noqa: ANN401
    """Report whether a setting is a label by its type: anything but a number."""
    return isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Real)


def _is_same(level: Any, value: Any) -> bool:  # noqa: ANN401
    """Report whether a value is a level. ``"1"``, ``1`` and ``True`` are three values, and so are "01" and "1"."""
    if _is_label(level) != _is_label(value) or isinstance(level, str) != isinstance(value, str):
        return False
    return bool(level == value)


def labels_of(plot: BasePlot) -> dict[str, Labels]:
    """Return each factor of labels of the plot's analysis, and its blocks.

    The analysis names the levels, in their order (``factor_levels``). A result without them, such as one
    written by hand, has two labels from ``factor_coding``, or those the runs in ``design_data`` show.
    """
    coding = _merged(plot, "factor_coding")
    levels = {name: list(given) for name, given in _merged(plot, "factor_levels").items()}
    for name, how in coding.items():
        if name not in levels and _is_label(how["low"]):
            levels[name] = [how["low"], how["high"]]
    for name in dict.fromkeys(name for row in plot.design_data for name in row):
        shown = {row[name] for row in plot.design_data if name in row and not _is_missing(row[name])}
        if name not in levels and name != plot.response_column and shown and all(map(_is_label, shown)):
            levels[name] = sorted(shown, key=str)
    return {
        name: Labels(given, (coding[name]["low"], coding[name]["high"]) if name in coding else None)
        for name, given in levels.items()
    }


def _is_missing(value: Any) -> bool:  # noqa: ANN401
    """Report whether a setting is not given."""
    return value is None or value is pd.NaT or value is pd.NA or (isinstance(value, float) and math.isnan(value))


def settled(labels: dict[str, Labels], factor: str, value: Any) -> Any:  # noqa: ANN401
    """Return a setting as a user writes it as the plots use it: a coded number, or a level of three or more.

    Either of two labels is -1 or +1, as the fit codes them; a number that is not a label is a coded setting.
    None is a factor that is not held: it is at its center, or averaged over its levels.

    Raises
    ------
    ValueError
        If the value is not a level of a factor of labels, or is a label of a factor that has none.
    """
    if _is_missing(value):
        return None
    known = labels.get(factor)
    if known is None:
        if not _is_label(value):
            return float(value)
        raise ValueError(f"The factor {factor!r} is held at {value!r}; hold it at a number, in coded units.")
    level = known.find(value)
    if level is not None:
        return level if known.ends is None else -1.0 if _is_same(known.ends[0], level) else 1.0
    if known.ends is not None and not _is_label(value):
        return float(value)
    names = [level.item() if isinstance(level, np.generic) else level for level in known.known]
    between = "" if known.ends is None else ", or at a number from -1 to 1"
    raise ValueError(f"The factor {factor!r} is held at {value!r}; hold it at one of {names}{between}.")


def refuse_no_estimate(coefficients: list[dict[str, Any]]) -> None:
    """Refuse a model with a term whose coefficient is None, as a term that separates pass and fail results has."""
    without = [str(entry["term"]) for entry in coefficients if entry["coefficient"] is None]
    if without:
        raise ValueError(
            f"The model has no estimate of {', '.join(without)}, so it has no value to draw: the coefficient is None. "
            "In a generalized linear model whose results separate, the note under 'separation' says why, and what "
            "would give an estimate."
        )


class FittedModel:
    """A fitted model at any settings: the one evaluation behind every plot that draws a model.

    Its design matrix is built from the formula of the analysis, as the fit's own ``predict`` builds it. A
    model without a formula, such as a list of coefficients or an optimizer's response, is evaluated by
    ``optimization._matrix_over``, which refuses by name a term that is not a product of whole powers.

    A setting is coded: a number, -1 or +1 for either of two labels, or a level of a factor of three or
    more. A factor that is not set is at its center: 0 for a number, and the average over the levels of a
    factor of labels, or over the blocks. The settings are coded whatever scale the coefficients are on: those of a
    fit in actual units (``coding="actual"``) are evaluated at the settings' own values, through the fit's
    ``factor_coding``. A factor that is not in it was on the coded scale when it was fitted.

    Parameters
    ----------
    plot : BasePlot
        The plot, for the coding and the levels in its ``analysis_results``.
    response : dict or None
        One response of several, with its ``coefficients``. None takes ``plot.analysis_results``.

    Raises
    ------
    ValueError
        If the model is of a blend: its components sum to 1, so a plot over the coded box of the
        factors would hold a component at 0 and draw negative proportions. Or if a term has no estimate.
    """

    def __init__(self, plot: BasePlot, response: dict[str, Any] | None = None) -> None:
        results = plot.analysis_results
        self.response = results if response is None else response
        self.coefficients = list(self.response.get("coefficients") or [])
        refuse_no_estimate(self.coefficients)
        self.values = np.array([float(entry["coefficient"]) for entry in self.coefficients])
        self.summary = self.response.get("model_summary") or {}
        self.terms = [str(entry["term"]) for entry in self.coefficients]
        from process_improve.experiments.optimization import (  # noqa: PLC0415
            fit_says_blend,
            refuse_constant_total,
        )

        said = {
            key: self.response.get(key, results.get(key))
            for key in ("mixture_components", "constant_total", "model_summary")
        }
        refuse_constant_total(said)
        _refuse_blend(self.terms, fit_says_blend(said))
        self.labels = labels_of(plot)
        self.in_actual_units = self.response.get("coding", results.get("coding")) == "actual"
        self.coding = _merged(plot, "factor_coding") | (self.response.get("factor_coding") or {})
        # A number whose values the formula takes as categories, C(Time): its levels, in its own units.
        self.steps = {
            name: [
                value if self.in_actual_units or name not in self.coding else (value - center) / half for value in given
            ]
            for name, given in (self.response.get("numeric_levels") or {}).items()
            for center, half in [self._span(name)]
        }
        self.blocks: list[str] = []
        self.names = self._names()
        self._levels_from_runs(plot)
        self.design = self._design_info() if "~" in self.summary.get("formula", "") else None
        if self.design is None:
            self._read_terms()

    # ------------------------------------------------------------------
    # What the model is made of
    # ------------------------------------------------------------------

    def _names(self) -> list[str]:
        """Return the columns the formula names, in order: every name in it that is not a function's or a module's."""
        rhs = re.sub(r"'[^']*'|\"[^\"]*\"", "", self.summary.get("formula", "").partition("~")[2])
        found = dict.fromkeys(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\b(?!\s*[(.=])", rhs))
        contrasts = {"Treatment", "Sum", "Poly", "Helmert", "Diff"} - set(self.response.get("factor_names") or [])
        return [name for name in found if name not in contrasts]

    def _levels_from_runs(self, plot: BasePlot) -> None:
        """Take the levels that a result saved before it named them lacks, from the runs it was fitted to.

        They are those of a number the formula takes as a category, and of the blocks. The names of the
        design's columns are compared with the terms, so runs that lack a level do not pass for the fit's.
        """
        from process_improve.experiments._formula import block_levels  # noqa: PLC0415
        from process_improve.experiments.designs_utils import BLOCK_COL  # noqa: PLC0415
        from process_improve.experiments.visualization.plots.surfaces import _own_runs  # noqa: PLC0415

        self._find_blocks()
        self.as_categories = set(re.findall(r"\bC\(\s*([A-Za-z_]\w*)", self.summary.get("formula", "")))
        wanted = self.as_categories | ({BLOCK_COL} if self.blocks else set())
        wanted -= self.labels.keys() | self.steps.keys()
        runs = pd.DataFrame(_own_runs(plot)) if wanted else pd.DataFrame()
        for name in wanted:
            levels = block_levels(runs[name].dropna()) if name in runs else []
            levels = [level.item() if isinstance(level, np.generic) else level for level in levels]
            if name == BLOCK_COL and levels and len(self.blocks) in (0, len(levels) - 1):
                self.labels[name] = Labels(levels, None)
            elif name != BLOCK_COL and levels:
                center, half = self._span(name)
                own = self.in_actual_units or name not in self.coding
                self.steps[name] = [level if own else (level - center) / half for level in levels]

    def _read_terms(self) -> None:
        """Take the names from the terms themselves, for a model without a formula that gives them.

        Raises
        ------
        ValueError
            If a term is a contrast between levels, which its name alone does not say how to evaluate.
        """
        from process_improve.experiments.optimization import _monomials  # noqa: PLC0415

        if contrasts := [term for term in self.terms if "[" in term]:
            raise ValueError(
                f"Cannot evaluate the model term(s) {contrasts}: they are contrasts between a factor's levels, and "
                "the result does not give the levels with the formula. A result saved before analyze_experiment named "
                "them ('factor_levels', 'numeric_levels') lacks them: pass the runs it was fitted to as design_data, "
                "or run the analysis again."
            )
        parts = dict.fromkeys(part for term in self.terms for product, _ in _monomials(term) for part in product)
        self.names = [part for part in parts if not re.search(r"[()\[\]]", part)]
        # A factor that is a term as it stands was a number in the fit, whatever the runs call its levels.
        self.labels = {n: at for n, at in self.labels.items() if n not in self.names or at.ends is not None}
        self._find_blocks()

    def _find_blocks(self) -> None:
        """Find the contrast columns of the blocks among the names: ``Block1`` to ``Block{b-1}``."""
        from process_improve.experiments.visualization.plots.design_quality import _BLOCK_CONTRAST  # noqa: PLC0415

        factors = self.response.get("factor_names") or []
        self.blocks = sorted(
            (name for name in self.names if _BLOCK_CONTRAST.fullmatch(name) and name not in factors),
            key=lambda name: int(re.sub(r"\D", "", name)),
        )

    def _design_info(self) -> DesignInfo | None:
        """Build the design of the coefficients from the formula, or None when its columns are not the terms.

        The levels of each category come from the analysis, so no run is needed. The formula is refused
        when it is not a safe one: patsy evaluates it, and it can come from a tool's caller.
        """
        from process_improve.experiments._analyses.split_plot import (  # noqa: PLC0415
            _readable,
            sum_coded,
            sum_coding_env,
        )
        from process_improve.experiments._formula import (  # noqa: PLC0415
            real_names,
            stand_ins_for,
            validate_formula_is_safe,
            with_stand_ins,
        )
        from process_improve.experiments.analysis import _NAMED_MODELS  # noqa: PLC0415

        formula = f"y ~{self.summary['formula'].partition('~')[2]}"
        self.stand_ins = stand_ins_for(formula, self.names)
        formula = with_stand_ins(formula, self.stand_ins)
        columns = ["y", *(self.stand_ins.get(name, name) for name in self.names)]
        validate_formula_is_safe(formula, columns, allow_transforms=True, allow_numpy=True)
        several = [name for name in self.names if name in self.labels and self.labels[name].ends is None]
        if several and self.summary.get("model") in _NAMED_MODELS and not self.in_actual_units:
            formula = sum_coded(formula, [self.stand_ins.get(name, name) for name in several])
        every = {name: self._levels(name) for name in self.names}
        if any(len(every[name]) < 2 for name in self.as_categories):
            return None  # nothing says between which levels its contrasts are
        longest = max((len(levels) for levels in every.values()), default=1)
        sample = {name: levels or [1.0] for name, levels in every.items()}
        frame = self._frame(sample, longest)
        design = incr_dbuilder(formula.partition("~")[2], lambda: iter([frame]), eval_env=sum_coding_env())
        if [real_names(_readable(name), self.stand_ins) for name in design.column_names] != self.terms:
            return None
        codes = [factor.code for factor, info in design.factor_infos.items() if info.type == "categorical"]
        self.categories = {
            name for name in self.names for code in codes if _names_column(code, self.stand_ins.get(name, name))
        }
        return design

    @property
    def factors(self) -> list[str]:
        """The factors the model names, with ``Block`` for its block contrasts."""
        from process_improve.experiments.designs_utils import BLOCK_COL  # noqa: PLC0415

        own = [name for name in self.names if name not in self.blocks]
        return [*own, BLOCK_COL] if self.blocks else own

    def sweepable(self, names: Sequence[str]) -> list[str]:
        """Return the factors with a coded range to draw along: all but those of three levels or more."""
        return [name for name in names if not self._has_levels_alone(name)]

    def _has_levels_alone(self, name: str) -> bool:
        """Report whether a factor is only ever at one of its levels, with no coded range between two."""
        return (name in self.labels and self.labels[name].ends is None) or len(self.steps.get(name, [])) > 2

    # ------------------------------------------------------------------
    # A setting as the fit stores it
    # ------------------------------------------------------------------

    def _span(self, name: str) -> tuple[float, float]:
        """Return the middle and the half-width of a numeric factor's range: 0 and 1 for one already coded."""
        how = self.coding.get(name)
        if how is None or name in self.labels:
            return 0.0, 1.0
        return (float(how["high"]) + float(how["low"])) / 2, (float(how["high"]) - float(how["low"])) / 2

    def _stored(self, name: str, coded: Any) -> Any:  # noqa: ANN401
        """Return coded settings of a number on the scale of the coefficients."""
        center, half = self._span(name)
        return center + half * coded if self.in_actual_units else coded

    def _levels(self, name: str) -> list[Any]:
        """Return the values a factor of levels is stored at in the frame the coefficients are of, or []."""
        if name in self.steps:
            return self.steps[name]
        if name not in self.labels:
            return []
        known = self.labels[name]
        return known.levels if known.ends is None or self.in_actual_units else [-1.0, 1.0]

    def _frame(self, columns: dict[str, Any], n_rows: int) -> pd.DataFrame:
        """Return a frame of stored values, with every level a factor of labels has as a category of its column.

        The numbers a formula takes as categories keep their type: a contrast is named by its level, 2 or 2.0.
        A column is one value for every row, or a value for each.
        """
        frame: dict[str, Any] = {}
        for name, values in columns.items():
            as_labels = name in self.labels and (self.labels[name].ends is None or self.in_actual_units)
            if as_labels:
                levels = self.labels[name].levels
                place = {v: i for i, level in enumerate(levels) for v in dict.fromkeys(values) if _is_same(level, v)}
                codes = np.resize([place[value] for value in values], n_rows)
                frame[self.stand_ins.get(name, name)] = pd.Categorical.from_codes(codes, categories=pd.Index(levels))
            else:
                frame[self.stand_ins.get(name, name)] = np.resize(
                    np.asarray(values, dtype=None if name in self.steps else float), n_rows
                )
        return pd.DataFrame(frame, index=range(n_rows))

    def _fractions(self, name: str, settings: list[Any]) -> tuple[list[Any], np.ndarray]:
        """Return a category's stored levels, and how much of each a setting is: a row a setting, a column a level.

        A setting between two levels is a part of each, as a coded column is between -1 and +1; one that
        is not set is an equal part of every level.
        """
        levels, known = self._levels(name), self.labels.get(name)
        parts = np.zeros((len(settings), len(levels)))
        if known is not None and known.ends is None:
            for row, value in zip(parts, settings, strict=True):
                row[:] = 1 / len(levels) if value is None else [_is_same(level, value) for level in levels]
            return levels, parts
        if known is not None and self.in_actual_units:  # the two labels coded, of however many categories
            levels, at = list(known.ends or ()), np.array([-1.0, 1.0])
            parts = parts[:, :2]
        elif known is not None:
            at = np.array([-1.0, 1.0])
        else:  # a number, at one of its values
            at = np.array(levels)
        numeric = known is None
        for row, value in zip(parts, settings, strict=True):
            if value is None:
                row[:] = 1 / len(levels)
                continue
            place = self._stored(name, value) if numeric else value
            near = np.isclose(at, place, rtol=1e-9, atol=1e-9 * float(np.abs(at).max() or 1.0))
            if near.any():
                row[np.flatnonzero(near)[0]] = 1.0
            elif len(at) == 2:
                row[1] = (place - at[0]) / (at[1] - at[0])
                row[0] = 1 - row[1]
            else:
                center, half = self._span(name)
                own = [float(f"{level if self.in_actual_units else center + half * level:.6g}") for level in levels]
                raise ValueError(
                    f"The model takes {name!r} at the {len(levels)} values {own} and no others, so it cannot be "
                    f"drawn at the coded setting {float(value):.4g}. Hold it at one of them, in coded units, and draw "
                    "the plot over other factors."
                )
        return levels, parts

    def settings(
        self, held: dict[str, Any] | pd.DataFrame, coded: dict[str, Any] | None = None, n_rows: int = 1
    ) -> dict[str, list[Any]]:
        """Return each factor's setting at each point, as :func:`settled` gives it: a list for each factor.

        Parameters
        ----------
        held : dict or DataFrame
            The settings as a user writes them: one for each factor held, or a frame with a row a point.
        coded : dict or None
            The factors a plot moves itself, each with its coded settings: one, or one for each point.
        n_rows : int
            The number of points.

        Raises
        ------
        ValueError
            If a setting is not one the factor has, or ``coded`` moves a factor of three labels or more.
        """
        coded = coded or {}
        found: dict[str, list[Any]] = {}
        for name in self.factors:
            if name in coded:
                if name in self.labels and self.labels[name].ends is None:
                    raise ValueError(
                        f"The factor {name!r} has the labels {self.labels[name].known} and no coded range to draw "
                        "along. Hold it at one of them, and draw the plot over other factors."
                    )
                found[name] = np.broadcast_to(np.asarray(coded[name], dtype=float), n_rows).tolist()
            elif isinstance(held, pd.DataFrame) and name in held:
                found[name] = [settled(self.labels, name, value) for value in held[name].tolist()]
            else:
                value = held.get(name) if isinstance(held, dict) else None
                if self.blocks and name not in self.names and value is not None and name not in self.labels:
                    raise ValueError(f"The analysis does not name its blocks, so {name!r} cannot be held at {value!r}.")
                found[name] = [settled(self.labels, name, value)] * n_rows
        return found

    def held(self, held: dict[str, Any], drawn: Sequence[str]) -> dict[str, Any]:
        """Return where a plot of some factors holds each other one: a coded number, a label, or ``"average"``.

        A factor of labels that is not held is averaged over its levels, as the blocks are; a number is at its center.
        """
        found: dict[str, Any] = {}
        for name, (at,) in self.settings({k: v for k, v in held.items() if k not in drawn}).items():
            known = self.labels.get(name)
            if name in drawn:
                continue
            if at is None:
                average = known is not None or name in self.steps or name not in self.names
                found[name] = "average" if average else 0.0
            else:
                found[name] = known.ends[int(at > 0)] if known and known.ends and at in (-1.0, 1.0) else at
        return found

    # ------------------------------------------------------------------
    # The model's columns and its prediction
    # ------------------------------------------------------------------

    def matrix(self, settings: dict[str, list[Any]], n_rows: int = 1) -> np.ndarray:
        """Return the model matrix at some settings, a column for each term.

        Raises
        ------
        ValueError
            If the model has no formula, and a term that is not a product of whole powers of the factors.
        """
        from process_improve.experiments.analysis import _block_contrasts  # noqa: PLC0415
        from process_improve.experiments.designs_utils import BLOCK_COL  # noqa: PLC0415
        from process_improve.experiments.optimization import _matrix_over  # noqa: PLC0415

        numbers_at: dict[str, np.ndarray] = {}
        if self.blocks:
            known = self.labels.get(BLOCK_COL)
            at = pd.Series(settings[BLOCK_COL], dtype=object)
            contrasts = _block_contrasts(at, known.levels, self.blocks) if known else dict.fromkeys(self.blocks, 0.0)
            numbers_at = {name: np.broadcast_to(np.asarray(v, dtype=float), n_rows) for name, v in contrasts.items()}
        categories = [] if self.design is None else [name for name in self.names if name in self.categories]
        for name in self.names:
            if name not in self.blocks and name not in categories:
                coded = np.array([0.0 if value is None else value for value in settings[name]], dtype=float)
                numbers_at[name] = coded if name in self.labels else self._stored(name, coded)
        if self.design is None:
            model = {"coefficients": self.coefficients, "factor_names": list(numbers_at)}
            return _matrix_over(model, pd.DataFrame(numbers_at, index=range(n_rows)), "y")[0]

        # A category that is at one level at every point is a column of the frame. One between its levels, or averaged
        # over them, is spread: the matrix is then a weighted sum over its levels.
        spread: dict[str, tuple[list[Any], np.ndarray]] = {}
        columns: dict[str, Any] = dict(numbers_at)
        for name in categories:
            levels, parts = self._fractions(name, settings[name])
            if np.isin(parts, (0.0, 1.0)).all():
                columns[name] = [levels[i] for i in parts.argmax(axis=1)]
            else:
                spread[name] = (levels, parts)
                columns[name] = levels[:1]
        # A term's columns depend on the factors in it alone, so it is summed over the levels of those, and not over
        # every combination of all the levels: seven factors of three have 21 levels, and 2187 combinations.
        matrix = np.zeros((n_rows, len(self.terms)))
        for names, (design, where) in self._by_factors(self.design, tuple(spread)).items():
            combinations = list(itertools.product(*(range(len(spread[name][0])) for name in names)))
            at_levels = {name: np.repeat(np.array(combinations)[:, k], n_rows).tolist() for k, name in enumerate(names)}
            frame = self._frame(
                columns | {name: [spread[name][0][i] for i in at] for name, at in at_levels.items()},
                len(combinations) * n_rows,
            )
            with np.errstate(all="ignore"):  # a log of a setting below 0 is NaN, which is not drawn
                (built,) = build_design_matrices([design], frame, NA_action=NAAction(NA_types=[]))
            weights = np.ones((len(combinations), n_rows))
            for k, name in enumerate(names):
                weights *= spread[name][1].T[[at[k] for at in combinations]]
            by_level = np.asarray(built, dtype=float).reshape(len(combinations), n_rows, -1)
            summed = np.einsum("cn,cnk->nk", weights, by_level)
            # A sum contrast averaged over its levels is 0, or the rounding of its parts where the processor fuses a
            # multiply and an add (arm64): 1e-17, which the check of the model's order then read as a term of its own.
            parts = np.einsum("cn,cnk->nk", np.abs(weights), np.abs(by_level))
            rounding = 4 * len(combinations) * np.finfo(float).eps
            matrix[:, where] = np.where(np.abs(summed) <= rounding * parts, 0.0, summed)
        return matrix

    def _by_factors(
        self, design: DesignInfo, spread: tuple[str, ...]
    ) -> dict[tuple[str, ...], tuple[DesignInfo, list[int]]]:
        """Return the design split by the spread factors in each term: for each set, its terms' design and columns."""
        groups: dict[tuple[str, ...], list[Any]] = {}
        for term in design.terms:
            codes = " ".join(factor.code for factor in term.factors)
            names = tuple(name for name in spread if _names_column(codes, self.stand_ins.get(name, name)))
            groups.setdefault(names, []).append(term)
        return {
            names: (
                design.subset(terms),
                [i for term in terms for i in range(*design.term_slices[term].indices(len(self.terms)))],
            )
            for names, terms in groups.items()
        }

    def predict(self, held: dict[str, Any], coded: dict[str, Any] | None = None, n_rows: int = 1) -> np.ndarray:
        """Return the model's prediction at some points (see :meth:`settings`): 0 for a response without a model."""
        if not self.coefficients:
            return np.zeros(n_rows)
        return self.matrix(self.settings(held, coded, n_rows), n_rows) @ self.values

    def at(self, held: dict[str, Any], coded: dict[str, Any] | None = None) -> float:
        """Return the model's prediction at one point."""
        return float(self.predict(held, coded)[0])

    # ------------------------------------------------------------------
    # Its shape in the coded settings of some factors
    # ------------------------------------------------------------------

    def _terms_at(self, factors: Sequence[str], held: dict[str, Any], points: np.ndarray) -> np.ndarray:
        """Return the model matrix at some points in the coded settings of some factors, a row a point."""
        coded = {name: points[:, j] for j, name in enumerate(factors)}
        return self.matrix(self.settings(held, coded, len(points)), len(points))

    def slopes_at_center(self, factors: Sequence[str], held: dict[str, Any]) -> dict[str, float]:
        """Return the model's slope along each of some factors at their center, the others held, per coded unit."""
        slopes = {}
        for j, name in enumerate(factors):
            steps = np.zeros((6, len(factors)))
            steps[:, j] = [1, -1, 0.5, -0.5, 0.25, -0.25]
            y = self._terms_at(factors, held, steps) @ self.values
            whole, half, quarter = (y[0] - y[1]) / 2, y[2] - y[3], 2 * (y[4] - y[5])
            slopes[name] = float((64 * quarter - 20 * half + whole) / 45)  # exact for a polynomial of order six
        return slopes

    def second_order(self, factors: Sequence[str], held: dict[str, Any]) -> tuple[float, np.ndarray, np.ndarray]:
        """Return ``b0``, ``b`` and ``B`` of ``b0 + b'x + x'Bx`` in some factors' coded settings, the others held.

        Raises
        ------
        ValueError
            If the model has a term beyond second order in those factors.
        """
        k = len(factors)
        unit = np.eye(k)
        pairs = list(itertools.combinations(range(k), 2))
        beyond = np.array([[1.7, -1.3, 0.6][(i + j) % 3] + 0.1 * j for i in range(3) for j in range(k)]).reshape(3, k)
        points = np.vstack([np.zeros((1, k)), unit, -unit, *(unit[[i]] + unit[[j]] for i, j in pairs), beyond])
        columns = self._terms_at(factors, held, points)
        center, up, down = columns[0], columns[1 : k + 1], columns[k + 1 : 2 * k + 1]
        both = columns[2 * k + 1 : 2 * k + 1 + len(pairs)]
        # Each term's own b and B, from its values: a term they do not reproduce elsewhere is of a higher order.
        linear, square = (up - down) / 2, (up + down) / 2 - center
        cross = np.array([both[p] - up[i] - up[j] + center for p, (i, j) in enumerate(pairs)]).reshape(-1, len(center))
        products = np.array([[x[i] * x[j] for i, j in pairs] for x in beyond]).reshape(3, len(pairs))
        rebuilt = center + beyond @ linear + beyond**2 @ square + products @ cross
        off = np.abs(rebuilt - columns[-3:]).max(axis=0)
        if too_high := [
            t for t, d, c in zip(self.terms, off, columns.T, strict=True) if not d <= 1e-8 * np.abs(c).max()
        ]:
            raise ValueError(
                f"This plot needs a second-order model, with linear, two-factor interaction and squared terms only; "
                f"the model also has {too_high}."
            )
        b_mat = np.diag(square @ self.values)
        for (i, j), value in zip(pairs, cross @ self.values, strict=True):
            b_mat[i, j] = b_mat[j, i] = value / 2
        return float(center @ self.values), linear @ self.values, b_mat


def held_words(held: dict[str, Any]) -> str:
    """Write where the factors not drawn are held, for the end of a plot's title: ``, C held at 0, D averaged``."""
    return "".join(
        f", {name} averaged" if at == "average" else f", {name} held at {at if _is_label(at) else f'{at:.4g}'}"
        for name, at in held.items()
    )


def _names_column(code: str, name: str) -> bool:
    """Report whether the code of a formula's factor names a column, outside the quotes of a contrast's level."""
    unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", "", code)
    return re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", unquoted) is not None


def _refuse_blend(terms: list[str], says: bool | None) -> None:
    """Refuse a model of a blend: by what its fit *says*, or by its form.

    Only a fit that says nothing is read by its form, that of a Scheffe model: cross-products, no intercept and no
    power. A model of process factors has it too when it is fitted without an intercept.
    """
    crossed = any(":" in term for term in terms)
    powered = any(_POWER_TERM.search(term) for term in terms)
    if says is None:
        says = crossed and not powered and "Intercept" not in terms
    if says:
        msg = (
            "The model is a Scheffe model of a blend, or another fit to blends: its components sum to 1. "
            "This plot draws a model over the coded box of its factors, from -1 to +1 each, where a component "
            "would be held at 0 and drawn at negative proportions. A blend is drawn on a ternary plot "
            "(plot_type='ternary') or along its Cox directions (plot_type='cox_trace'); optimize_responses finds "
            "its stationary blend (method='stationary_point') and its best blend (method='desirability' with the "
            "mixture region)."
        )
        raise ValueError(msg)
