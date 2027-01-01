"""Design-quality plots: FDS (fraction of design space), power curve and correlation map; and the runs themselves.

These plots assess the quality of an experimental design *before*
running experiments.  They help practitioners evaluate whether the
design provides adequate coverage and statistical power, and which of its
terms it finds hard to tell apart.

Both are computed by :func:`~process_improve.experiments.evaluate_design`'s
machinery for an explicit model (see :func:`design_model`), over every factor
column of the design (``RunOrder``, ``Block``, the columns that label plots, and those
``random_effects`` names are not factors).
"""

from __future__ import annotations

import contextlib
import math
import re
from typing import Any, cast

import numpy as np
import pandas as pd
from patsy import ModelDesc

from process_improve.experiments._formula import one_line, real_names
from process_improve.experiments.analysis import _bookkeeping_columns
from process_improve.experiments.designs_utils import BLOCK_COL
from process_improve.experiments.evaluate import (
    _build_context,
    _coefficient_power,
    _EvalContext,
    _EvalRequest,
    _is_intercept_col,
    _random_effect_groups,
    _stand_in_factors,
    evaluate_design,
    untested_note,
)
from process_improve.experiments.visualization.plots.registry import (
    BasePlot,
    RandomEffectsOption,
    _factor_range,
    _ranged_factors,
    _runs_in_own_units,
    _warn_of_uncoded_runs,
    register_plot,
)
from process_improve.visualization.colors import DOE_PALETTE, FACTOR_COLORS, diverging_colorscale
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import AnnotationType, MarkType

#: A block contrast as ``analyze_experiment`` names it in a fitted formula: ``Block1`` to ``Block{b-1}``, with
#: underscores after it while a column of the design has that name already.
_BLOCK_CONTRAST = re.compile(rf"{BLOCK_COL}\d+_*")


# ---------------------------------------------------------------------------
# Shared helpers: the design, its model, and the model's information matrix
# ---------------------------------------------------------------------------


def design_frame(plot: BasePlot) -> tuple[pd.DataFrame, list[str]]:
    """Return the factor columns of ``plot.design_data`` and their names.

    Every column except the response, the columns a generated design adds and the columns
    ``random_effects`` names is a factor, whatever ``factors_to_plot`` says: a design-quality
    statistic belongs to the whole design. The added columns are ``RunOrder``, ``Block`` and
    ``WholePlot``, and the pair of a design with two kinds of plot, ``WholePlot`` and ``SubPlot`` or
    ``Row`` and ``Column``, as the analysis reads them.
    """
    df = pd.DataFrame(plot.design_data)
    not_factors = {plot.response_column, *_bookkeeping_columns(df), *(getattr(plot, "random_effects", None) or {})}
    factors = [c for c in df.columns if c not in not_factors]
    return df[factors], factors


def coded_frame(plot: BasePlot, df: pd.DataFrame) -> pd.DataFrame:
    """Return the factor columns of a design in coded units, in which the region and an effect's size are defined.

    Runs in the factors' own units are coded by the ranges that ``analysis_results`` or the ``region`` gives, as the
    plots of a fitted model code them; without those ranges, runs far outside -1 to +1 warn. A column of numbers
    that the model takes as categories, ``C(M)``, has no coded units and is left as it is.
    """
    model = f"{plot.model or ''} {plot.analysis_results.get('model_summary', {}).get('formula', '')}"
    labels = set(re.findall(r"\bC\(\s*([A-Za-z_]\w*)", model))
    numeric = [str(name) for name in df if pd.api.types.is_numeric_dtype(df[name]) and str(name) not in labels]
    ranged = [name for name in _ranged_factors(plot) if name in numeric] if _runs_in_own_units(plot) else []
    spans = {name: span for name in ranged if (span := _factor_range(plot, name)) is not None}
    coded = df.assign(
        **{name: (df[name] - (low + high) / 2) / ((high - low) / 2) for name, (low, high) in spans.items()}
    )
    _warn_of_uncoded_runs(cast("list[dict[str, Any]]", coded.to_dict("records")), numeric)
    return coded


def design_groups(plot: BasePlot) -> dict[str, tuple[np.ndarray, float]] | None:
    """Return each random effect's group labels and variance ratio, or None; raise for a column the design lacks."""
    random_effects = getattr(plot, "random_effects", None)
    if random_effects and plot.response_column in random_effects:
        msg = f"random_effects names the response {plot.response_column!r}; name a column of groups of runs."
        raise ValueError(msg)
    return _random_effect_groups(pd.DataFrame(plot.design_data), [], random_effects)[2]


def design_model(plot: BasePlot, df: pd.DataFrame, factors: list[str]) -> str:
    """Name the model a design-quality plot is drawn for.

    The caller's ``model``; else the right-hand side of the fitted formula in
    ``analysis_results``; else the richest of ``"quadratic"``, ``"interactions"`` and
    ``"main_effects"`` that the design can estimate (``"quadratic"`` only when every
    quantitative factor has at least three distinct settings). The plot reports the
    model in its metadata.

    A blocked fit's formula holds its block contrasts (``Block1``, ...), which are columns of
    the fit and not of the design. They are left out: the plot is drawn for the factors' terms,
    as :func:`~process_improve.experiments.evaluate_design` scores a design whose model
    leaves its blocks out.
    """
    if plot.model:
        return one_line(plot.model)
    formula = plot.analysis_results.get("model_summary", {}).get("formula", "")
    if "~" in formula:
        rhs = formula.split("~", 1)[1].strip()
        return _without_block_contrasts(rhs, factors) if _BLOCK_CONTRAST.search(rhs) else rhs
    numeric = [f for f in factors if pd.api.types.is_numeric_dtype(df[f])]
    ladder = ["interactions", "main_effects"]
    if numeric and all(df[f].nunique() >= 3 for f in numeric):
        ladder.insert(0, "quadratic")
    for model in ladder[:-1]:
        with contextlib.suppress(ValueError):
            design_context(df, factors, model)
            return model
    return ladder[-1]


def _without_block_contrasts(rhs: str, factors: list[str]) -> str:
    """Write a fitted model's right-hand side without its block contrasts, keeping what it says of the intercept.

    A factor may itself be named as a contrast is (``Block1``): it stays, and the contrast, which the fit then
    named ``Block1_``, goes.
    """
    terms = ModelDesc.from_formula(rhs).rhs_termlist
    names = [term.name() for term in terms if term.factors]
    kept = [name for name in names if name in factors or not _BLOCK_CONTRAST.fullmatch(name)]
    return " + ".join(kept if any(not term.factors for term in terms) else ["0", *kept])


def design_context(
    df: pd.DataFrame,
    factors: list[str],
    model: str,
    random_effects: dict[str, tuple[np.ndarray, float]] | None = None,
) -> _EvalContext:
    """Build the model matrix and ``(X'X)^-1`` for *model*; raise when it is not estimable.

    With *random_effects* (from :func:`design_groups`) the inverse is that of ``X' V^-1 X``, as
    :func:`~process_improve.experiments.evaluate_design` takes it.

    A factor named ``I`` or ``C`` hides patsy's own ``I()`` and ``C()`` in a formula, the fitted one of
    ``analysis_results`` among them. The matrix is built with such a factor under a stand-in name, as
    :func:`~process_improve.experiments.evaluate_design` builds it. The context's ``factor_names`` are then the
    names its ``design_info`` takes, in the order of *factors*, and :func:`term_names` reads its columns back.
    """
    fit_df, fit_factors, fit_model, _, _ = _stand_in_factors(df, factors, model, "", [])
    ctx = _build_context(
        _EvalRequest(
            design_df=fit_df,
            factor_names=fit_factors,
            model=fit_model,
            generators=None,
            defining_relation=None,
            resolution=None,
            effect_size=None,
            alpha=0.05,
            sigma=None,
            random_effects=random_effects,
        )
    )
    if ctx.is_singular:
        raise ValueError(
            f"The design cannot estimate the model {model!r}: X'X is singular. Pass model= with fewer terms "
            "(for example 'main_effects' or 'interactions'), or add runs."
        )
    return ctx


def term_names(ctx: _EvalContext, factors: list[str]) -> list[str]:
    """Name the columns of a :func:`design_context` by the factors' own names, undoing any stand-in."""
    stand_ins = {name: used for name, used in zip(factors, ctx.factor_names, strict=True) if name != used}
    return real_names(ctx.column_names, stand_ins)


# ---------------------------------------------------------------------------
# FDS (Fraction of Design Space) plot
# ---------------------------------------------------------------------------


@register_plot("fds_plot")
class FDSPlot(RandomEffectsOption, BasePlot):
    """Fraction of Design Space (FDS) plot.

    Shows the cumulative distribution of scaled prediction variance
    (SPV) across the design space.  The x-axis is the fraction of the
    space (0 to 1), and the y-axis is the SPV value at that fraction.
    A good design has low SPV across most of the design space.

    The curve is ``evaluate_design(..., metric="fds")`` for the plot's model
    (see :func:`design_model`) over the cuboidal region.

    Parameters
    ----------
    random_state : int, numpy.random.Generator or None
        Seed for the region sampler (default 42, as in ``evaluate_design``).
    n_samples : int
        Number of points sampled uniformly over the region (default 20,000).
    **kwargs
        The :class:`BasePlot` arguments, and ``random_effects`` (see :class:`RandomEffectsOption`).

    Data sources
    ------------
    Requires ``design_data`` with factor columns, in coded units or in the factors' own with the
    ranges that code them (see :func:`coded_frame`).
    """

    def __init__(
        self,
        *,
        random_state: int | np.random.Generator | None = 42,
        n_samples: int = 20_000,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(**kwargs)
        self.random_state = random_state
        self.n_samples = n_samples

    def to_spec(self) -> ChartSpec:
        """Build an FDS ChartSpec.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If the design cannot estimate the model, or ``random_effects`` names the response, a column the
            design lacks, a ratio that is not a finite number of at least 0, or runs with no group label.
        """
        if not self.design_data:
            return ChartSpec(title="FDS Plot - no design data")

        df, factors = design_frame(self)
        if not factors:
            return ChartSpec(title="FDS Plot - no factor columns")
        model = design_model(self, df, factors)
        df = coded_frame(self, df)
        design_context(df, factors, model)  # raises when the model is not estimable
        groups = list(design_groups(self) or {})
        fds = evaluate_design(
            df.join(pd.DataFrame(self.design_data)[groups]),
            model=model,
            metric="fds",
            n_samples=self.n_samples,
            fds_resolution=101,
            random_state=self.random_state,
            random_effects=self.random_effects,
        )["fds"]
        curve = fds["curve"]
        plot_data = [
            {"fraction": float(f), "spv": float(v)}
            for f, v in zip(curve["fraction"], curve["scaled_prediction_variance"], strict=True)
        ]
        median_spv = float(fds["quantiles"]["0.5"]) * len(df)

        fds_layer = LayerSpec(
            mark=MarkType.line,
            data=plot_data,
            x=Encoding(field="fraction", title="Fraction of Design Space"),
            y=Encoding(field="spv", title="Scaled Prediction Variance"),
            name="FDS",
            color=DOE_PALETTE["primary"],
            style={"width": 2},
        )

        # Reference lines at common thresholds
        annotations = [
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=median_spv,
                label=f"Median SPV = {median_spv:.2f}",
                style={"color": DOE_PALETTE["zero_line"], "dash": "dash", "width": 1},
            ),
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="x",
                value=0.5,
                label="50%",
                style={"color": DOE_PALETTE["grid"], "dash": "dot", "width": 1},
            ),
        ]

        panel = PanelSpec(
            layers=[fds_layer],
            annotations=annotations,
            title="Fraction of Design Space Plot",
            x_title="Fraction of Design Space",
            y_title="Scaled Prediction Variance (n·Var/σ²)",
        )

        return ChartSpec(
            panels=[panel],
            title="Fraction of Design Space (FDS) Plot",
            plot_type="fds_plot",
            metadata={
                "n_points": len(df),
                "n_factors": len(factors),
                "model": model,
                "median_spv": median_spv,
                "max_spv": float(fds["scaled_max_prediction_variance"]),
                "random_effects": self.random_effects,
            },
        )


# ---------------------------------------------------------------------------
# Power curve plot
# ---------------------------------------------------------------------------


@register_plot("power_curve")
class PowerCurvePlot(RandomEffectsOption, BasePlot):
    """Statistical power curve for a designed experiment.

    Shows the probability of detecting an effect of a given size as
    a function of the signal-to-noise ratio (Δ/σ), where Δ is the
    high-minus-low effect, twice the coefficient in -1 / +1 coding.  The
    power of each term's t-test uses that term's own variance in
    ``(X'X)^-1`` for the plot's model (see :func:`design_model`), as
    ``evaluate_design(..., metric="power")`` does; terms with the same
    variance share a line. With ``random_effects`` the variances are those of
    ``(X' V^-1 X)^-1`` and each test has its own degrees of freedom, as
    ``evaluate_design(..., random_effects=...)`` and ``compare_designs`` take them for
    a split-plot design, and sigma is the run-to-run standard deviation. A term that the
    model leaves no error for has no line, and the metadata's ``note`` names it.

    Data sources
    ------------
    Requires ``design_data`` with factor columns (in coded units, or in the factors'
    own with the ranges that code them; see :func:`coded_frame`), or ``analysis_results``
    whose ``model_summary`` gives ``n_obs`` and ``n_terms``; the latter
    assumes an orthogonal two-level design (every coefficient variance
    ``sigma^2 / N``).

    Parameters
    ----------
    sigma_known : bool
        Whether the analysis will be given sigma from past records, as
        ``evaluate_design(..., sigma_known=True)`` takes it: each test then reads the
        normal, not the t, and needs no residual degrees of freedom, so a saturated
        design has a curve too. Default False.
    **kwargs
        The options of :class:`BasePlot`, and ``random_effects`` (see :class:`RandomEffectsOption`).

    Raises
    ------
    TypeError
        If ``sigma_known`` is not a bool.
    """  # noqa: RUF002

    def __init__(self, *, sigma_known: bool = False, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        if not isinstance(sigma_known, bool | np.bool_):
            raise TypeError(f"sigma_known must be True or False; got sigma_known={sigma_known!r}.")
        self.sigma_known = bool(sigma_known)

    def to_spec(self) -> ChartSpec:
        """Build a power curve ChartSpec.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If the model is not estimable, or leaves no residual degrees of freedom and sigma is not known, or
            ``random_effects`` is given without ``design_data``, or names the response, a column the design
            lacks, a ratio that is not a finite number of at least 0, or runs with no group label.
        """
        alpha = round(1.0 - self.confidence_level, 10)
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"confidence_level must lie strictly between 0 and 1; got {self.confidence_level!r}.")
        design_info = self._get_design_info()
        if design_info is None:
            return ChartSpec(title="Power Curve - no design information")

        n_runs = design_info["n_runs"]
        n_terms = design_info["n_terms"]
        df2 = n_runs - n_terms
        if df2 < 0 or (df2 == 0 and not self.sigma_known):  # fewer runs than terms cannot be fitted at all
            raise ValueError(
                f"The model has {n_terms} terms for {n_runs} runs, which leaves no residual degrees of freedom to "
                "test an effect against; use a model with fewer terms or a design with more runs, or sigma_known=True "
                "when the analysis will be given sigma from past records."
            )
        error_df = math.inf if self.sigma_known else df2  # the test reads the normal when sigma is known

        sn_ratios = np.linspace(0.0, 4.0, 101)
        layers: list[LayerSpec] = []
        colours = [DOE_PALETTE["primary"], DOE_PALETTE["secondary"], DOE_PALETTE["cumulative"], DOE_PALETTE["negative"]]
        for k, (terms, c_jj, own_df) in enumerate(design_info["groups"]):
            read = error_df if self.sigma_known or own_df is None else own_df
            power = np.atleast_1d(_coefficient_power(sn_ratios / 2.0, c_jj, read, alpha))
            layers.append(
                LayerSpec(
                    mark=MarkType.line,
                    data=[{"sn_ratio": float(sn), "power": float(p)} for sn, p in zip(sn_ratios, power, strict=True)],
                    x=Encoding(field="sn_ratio", title="Signal-to-Noise Ratio (Δ/σ)"),  # noqa: RUF001
                    y=Encoding(field="power", title="Power"),
                    name=", ".join(terms),
                    color=colours[k % len(colours)],
                    style={"width": 2},
                )
            )

        own_error = any(ratio > 0 for ratio in (self.random_effects or {}).values())
        error = "sigma known" if self.sigma_known else "own error df" if own_error else f"residual df={df2}"

        # Reference lines
        annotations = [
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=0.8,
                label="Power = 0.80",
                style={"color": DOE_PALETTE["positive"], "dash": "dash", "width": 1},
            ),
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=alpha,
                label=f"α = {alpha:g}",  # noqa: RUF001
                style={"color": DOE_PALETTE["negative"], "dash": "dot", "width": 1},
            ),
        ]

        panel = PanelSpec(
            layers=layers,
            annotations=annotations,
            title=f"Power Curve (n={n_runs}, {error})",
            x_title="Signal-to-Noise Ratio (Δ/σ)",  # noqa: RUF001
            y_title="Power (1 − β)",  # noqa: RUF001
        )

        return ChartSpec(
            panels=[panel],
            title="Power Curve",
            plot_type="power_curve",
            metadata={
                "n_runs": n_runs,
                "n_terms": n_terms,
                "residual_df": df2,
                "sigma_known": self.sigma_known,
                "alpha": alpha,
                "model": design_info["model"],
                "random_effects": self.random_effects,
                **({"note": untested_note(untested)} if (untested := design_info.get("untested")) else {}),
            },
        )

    def _get_design_info(self) -> dict[str, Any] | None:
        """Return the run and term counts, the model, and the terms grouped by their tests.

        A group is the terms of one coefficient variance, that variance, and the degrees of freedom of their error
        where the runs share random effects (None where it is the residual's). ``untested`` names the terms that
        the model leaves no error for.
        """
        if self.design_data:
            df, factors = design_frame(self)
            if not factors:
                return None
            model = design_model(self, df, factors)
            df = coded_frame(self, df)
            ctx = design_context(df, factors, model, design_groups(self))
            assert ctx.XtX_inv is not None  # design_context raises when singular
            # Terms are grouped by their variance and degrees of freedom, to 10 and 6 decimals; the power uses the
            # group's first unrounded ones.
            own = ctx.shared_runs is not None and not self.sigma_known
            groups: dict[tuple[float, float], tuple[list[str], float, float | None]] = {}
            untested = []
            for j, name in enumerate(term_names(ctx, factors)):
                if _is_intercept_col(name):
                    continue
                c_jj, df_j = float(ctx.XtX_inv[j, j]), float(ctx.test_df([j])[0]) if own else None
                if df_j == 0:
                    untested.append(name)
                else:
                    groups.setdefault((round(c_jj, 10), round(df_j or 0, 6)), ([], c_jj, df_j))[0].append(name)
            return {
                "n_runs": ctx.N,
                "n_terms": ctx.p,
                "model": model,
                "groups": list(groups.values()),
                "untested": untested,
            }

        if self.random_effects:
            raise ValueError("random_effects needs design_data: the groups are columns of the design.")
        if self.analysis_results:
            summary = self.analysis_results.get("model_summary", {})
            n_runs = summary.get("n_obs", 0)
            n_terms = summary.get("n_terms", summary.get("n_params", 0))
            if n_runs > 0 and n_terms > 0:
                # Without the design, assume an orthogonal two-level design: c_jj = 1 / N.
                return {
                    "n_runs": n_runs,
                    "n_terms": n_terms,
                    "model": summary.get("formula"),
                    "groups": [(["every term (orthogonal design assumed)"], 1.0 / n_runs, None)],
                }

        return None


# ---------------------------------------------------------------------------
# Correlation map
# ---------------------------------------------------------------------------


def _pretty_term(term: str) -> str:
    """Write a model term as a label: ``I(A ** 2)`` as ``A²`` and ``A:B`` as ``A·B``."""
    return re.sub(r"I\((.+?) \*\* 2\)", r"\1²", term).replace(":", "·")


@register_plot("correlation_map")
class CorrelationMapPlot(BasePlot):
    """Correlation, from -1 to +1, between the terms of a design's model and the second-order terms outside it.

    One row and one column per term: the model's terms, then, past a line, the two-factor
    interactions and the squares the model leaves out. These are the columns of
    ``evaluate_design(..., metric="column_correlation", alias_terms="quadratic")``, and the
    chart's metadata holds its result. The model is ``model``, else the fitted formula in
    ``analysis_results``, else the richest the design can estimate (see
    :func:`design_model`).

    The colors run from blue at -1, through near white at 0, to red at +1: a strongly
    colored cell off the diagonal is a pair of terms the design finds hard to tell apart,
    and its color says whether the two move the same way or opposite ways. A strongly
    colored cell between a term of the model and one outside it is partial aliasing: an
    effect outside the model that is real biases the estimate of the model's term.

    A term that does not vary over the runs, such as each square of a two-level design,
    has no correlation and no row; the metadata names it under ``constant_terms``. A
    categorical factor is coded as :func:`~process_improve.experiments.evaluate_design`
    codes it: one column for each of its levels but one.

    Data sources
    ------------
    Requires ``design_data`` with factor columns, in coded units or in the factors' own with the
    ranges that code them (see :func:`coded_frame`); pass
    ``response_column`` if the rows also hold the response.
    """

    def to_spec(self) -> ChartSpec:
        """Build a correlation-map ChartSpec.

        Returns
        -------
        ChartSpec
        """
        if not self.design_data:
            return ChartSpec(title="Correlation Map - no design data")
        df, factors = design_frame(self)
        if not factors:
            return ChartSpec(title="Correlation Map - no factor columns")

        model = design_model(self, df, factors)
        df = coded_frame(self, df)
        found = evaluate_design(df, model=model, metric="column_correlation", alias_terms="quadratic")
        found = found["column_correlation"]
        drawn = [i for i, term in enumerate(found["terms"]) if term not in found["constant_terms"]]
        terms = [found["terms"][i] for i in drawn]
        labels = [_pretty_term(term) for term in terms]
        matrix = [[found["matrix"][i][j] for j in drawn] for i in drawn]
        n, in_model = len(terms), sum(term in found["model_terms"] for term in terms)

        # Categories run up the y axis, so the terms are listed bottom-up to read top-down, as a matrix does.
        layer = LayerSpec(
            mark=MarkType.heatmap,
            data=[],
            name="r",
            style={
                "x_grid": labels,
                "y_grid": labels[::-1],
                "z_matrix": matrix[::-1],
                "zmin": -1.0,
                "zmax": 1.0,
                "colorscale": diverging_colorscale(),
            },
        )
        line = {"color": DOE_PALETTE["neutral"], "dash": "solid", "width": 1.5}
        annotations = [
            Annotation(annotation_type=AnnotationType.reference_line, axis=axis, value=value, label="", style=line)
            for axis, value in (("x", in_model - 0.5), ("y", n - in_model - 0.5))
            if 0 < in_model < n
        ]
        size = max(520, 240 + 20 * n)  # room for each term's name, and a cell each can be read in
        panel = PanelSpec(
            layers=[layer],
            annotations=annotations,
            title="Correlation Map",
            width=size + 60,
            height=size,
            backend_hints={"label_every_category": "xy"},
        )
        outside = " and the terms outside it" if in_model < n else ""
        return ChartSpec(
            panels=[panel],
            title=f"Correlation Map: r between the model's terms{outside}",
            plot_type="correlation_map",
            metadata={"n_points": len(df), "n_factors": len(factors), "model": model, **found},
        )


# ---------------------------------------------------------------------------
# The runs themselves
# ---------------------------------------------------------------------------

#: The symbol of each group's runs, in turn: a second cue beside the color.
_GROUP_SYMBOLS = ("circle", "diamond", "square", "triangle-up", "cross", "x")

#: How far apart the markers of two groups at one place are drawn, as a fraction of half the axis's range:
#: about a marker's width in a panel of three across a figure of the default size.
_DODGE = 0.12

#: The column that holds each run's group while the plot is built.
_GROUP = "_group"


@register_plot("design_points")
class DesignPointsPlot(BasePlot):
    """The runs of a design over each pair of its factors: where they are, how many, and of which group.

    A design in k factors is a set of points in k dimensions. This plot is its projection
    onto each pair of factors, a panel for each pair. A marker is one place of a panel; the
    number of runs there is in its tooltip and, when more than one, written in it.

    The runs are colored by group, from the first of these that applies:

    - ``color_by`` names a column of ``design_data``, such as ``"Block"``;
    - ``analysis_results`` is the result of
      :func:`~process_improve.experiments.augment_design`: its original runs and the runs
      it added, and ``design_data`` is not needed;
    - the design has a ``Block`` column of more than one block;
    - one group of all the runs.

    Where runs of several groups are at one place of a panel, their markers are side by side.

    Parameters
    ----------
    color_by : str or None
        The column of the design whose values group the runs.

    Notes
    -----
    The factors are ``factors_to_plot``, or else every numeric column except the response,
    the grouping column, ``RunOrder``, ``Block`` and the columns that label plots
    (``WholePlot`` and ``SubPlot``, or ``Row`` and ``Column``). A categorical factor is
    not drawn. The metadata's ``projections`` gives, for each pair, the number of distinct
    places and the fewest and the most runs at one: the two are equal when the projection
    is balanced, as every pair of a two-level fractional factorial is.
    """

    def __init__(self, *, color_by: str | None = None, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        self.color_by = color_by

    def to_spec(self) -> ChartSpec:
        """Build the ChartSpec: a panel of the runs for each pair of factors.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If ``color_by`` is not a column of the design, or ``factors_to_plot`` names
            a column that is not numeric.
        """
        runs = pd.DataFrame(self.analysis_results.get("augmented_design") or self.design_data)
        if runs.empty:
            return ChartSpec(title="Design Points - no design data")
        grouped_by, groups = self._groups(runs)
        factors = self._factors(runs)
        if len(factors) < 2:
            return ChartSpec(title="Design Points - need at least 2 numeric factors")

        names = list(dict.fromkeys(groups))
        runs = runs.assign(**{_GROUP: pd.Categorical(groups, categories=names)})
        pairs = [(a, b) for i, a in enumerate(factors) for b in factors[i + 1 :]]
        panels: list[PanelSpec] = []
        projections: list[dict[str, Any]] = []
        for pair in pairs:
            panel, projection = self._panel(runs, pair, names, in_legend=not panels)
            panels.append(panel)
            projections.append(projection)

        return ChartSpec(
            panels=panels,
            title=f"Design points: {len(runs)} runs over {len(factors)} factors",
            plot_type="design_points",
            layout="grid" if len(panels) > 1 else "single",
            columns=min(3, len(panels)),
            metadata={
                "factors": factors,
                "n_runs": len(runs),
                "grouped_by": grouped_by,
                "groups": {name: int((runs[_GROUP] == name).sum()) for name in names},
                "projections": projections,
            },
        )

    def _groups(self, runs: pd.DataFrame) -> tuple[str | None, list[str]]:
        """Return what groups the runs (a column, ``"augmentation"`` or None) and the name of each run's group."""
        if self.color_by is not None:
            if self.color_by not in runs.columns:
                raise ValueError(
                    f"color_by names {self.color_by!r}, which is not a column of the design; "
                    f"its columns are {', '.join(map(repr, runs.columns))}."
                )
            return self.color_by, [f"{self.color_by} {value}" for value in runs[self.color_by]]
        if "augmented_design" in self.analysis_results:
            # ``augment_design`` puts the runs it adds after the runs it was given.
            n_before = int(self.analysis_results.get("n_runs_before", len(runs)))
            return "augmentation", ["Original runs"] * n_before + ["Added runs"] * (len(runs) - n_before)
        if BLOCK_COL in runs.columns and len(set(runs[BLOCK_COL])) > 1:
            return BLOCK_COL, [f"{BLOCK_COL} {value}" for value in runs[BLOCK_COL]]
        return None, ["Runs"] * len(runs)

    def _factors(self, runs: pd.DataFrame) -> list[str]:
        """Return the numeric factors to draw: those asked for, or every numeric column that is a factor."""
        if self.factors_to_plot:
            for name in self.factors_to_plot:
                if name not in runs.columns or not pd.api.types.is_numeric_dtype(runs[name]):
                    raise ValueError(f"factors_to_plot names {name!r}, which is not a numeric column of the design.")
            return list(dict.fromkeys(self.factors_to_plot))
        left_out = {self.response_column, self.color_by, *_bookkeeping_columns(runs)}
        return [c for c in runs.columns if c not in left_out and pd.api.types.is_numeric_dtype(runs[c])]

    def _panel(
        self, runs: pd.DataFrame, pair: tuple[str, str], names: list[str], *, in_legend: bool
    ) -> tuple[PanelSpec, dict[str, Any]]:
        """Return the panel of one pair of factors, and what its projection holds."""
        a, b = pair
        titles = [self.factor_labels.get(name) or name for name in pair]
        places = runs.groupby([a, b, _GROUP], observed=True).size().rename("n_runs").reset_index()
        # The markers of several groups at one place are side by side, in the legend's order.
        at_place = places.groupby([a, b])[_GROUP]
        slot = at_place.cumcount() - (at_place.transform("size") - 1) / 2
        half_range = (runs[a].max() - runs[a].min()) / 2 or 1.0
        places["x"] = places[a] + slot * _DODGE * half_range

        def point(row: Any) -> dict[str, Any]:  # noqa: ANN401
            where = f"{titles[0]}: {row[a]:g}<br>{titles[1]}: {row[b]:g}"
            return {
                "x": float(row["x"]),
                "y": float(row[b]),
                "n_runs": int(row["n_runs"]),
                "text": str(row["n_runs"]),
                "hover": f"{where}<br>{row[_GROUP]}<br>runs: {row['n_runs']}",
            }

        x, y = Encoding(field="x", title=titles[0]), Encoding(field="y", title=titles[1])
        layers = []
        for position, name in enumerate(names):
            # A white face, so that the number of runs reads on it, and an edge in the group's color.
            style = {
                "size": 14,
                "symbol": _GROUP_SYMBOLS[position % len(_GROUP_SYMBOLS)],
                "hover_field": "hover",
                "edge_color": FACTOR_COLORS[position % len(FACTOR_COLORS)],
                "edge_width": 2.5,
                # One legend entry for a group, which shows and hides it in every panel.
                "show_legend": in_legend,
                "legend_group": name,
            }
            data = [point(row) for _, row in places[places[_GROUP] == name].iterrows()]
            layers.append(
                LayerSpec(mark=MarkType.scatter, data=data, x=x, y=y, name=name, color="#ffffff", style=style)
            )
        repeated = [point(row) for _, row in places[places["n_runs"] > 1].iterrows()]
        if repeated:
            style = {"position": "middle center", "size": 9, "show_legend": False}
            layers.append(LayerSpec(mark=MarkType.text, data=repeated, x=x, y=y, name="Number of runs", style=style))

        at_one_place = runs.groupby([a, b]).size()
        projection = {
            "factors": [a, b],
            "n_places": len(at_one_place),
            "fewest_runs_at_a_place": int(at_one_place.min()),
            "most_runs_at_a_place": int(at_one_place.max()),
        }
        panel = PanelSpec(layers=layers, title=f"{titles[0]} x {titles[1]}", x_title=titles[0], y_title=titles[1])
        return panel, projection
