"""(c) Kevin Dunn. MIT License.

Panel-anomaly scorecard for descriptive panel data.

Before any product conclusion is drawn, each panelist is scored on five axes:

* **discrimination** - does the panelist separate the products (the fraction of
  the variance of the panelist's scores that is between products, adjusted for
  degrees of freedom and averaged over the attributes: near 0 for a panelist who
  cannot tell the products apart, 1 for one who repeats every score exactly). It
  needs products scored more than once;
* **repeatability** - does the panelist give a product the same score again (the
  standard deviation of the scores that the panelist repeated, within products and
  attributes, in the units of the scale: 0 for one who repeats every score exactly,
  lower is better). Beside it, discrimination also depends on how far apart the
  panelist puts the products, so a noisy panelist who spreads them widely and a
  precise one who does not can have the same discrimination. It needs products scored more than once;
* **agreement** - does the panelist rank the products like the rest of the
  panel (correlation of the panelist's product means with those of the other
  panelists, over all the attributes, each attribute centred on its own mean;
  near 0 for a panelist with no product information, higher is better);
* **scale use** - a location shift and a spread ratio relative to the panel, of
  all the panelist's scores together. Both pool the attributes, so the levels at
  which the attributes sit are part of the spread, and a panelist who did not
  score an attribute that sits high or low is shifted by that alone. The scaling
  coefficients of :func:`~process_improve.sensory.mixed_assessor_model` measure,
  per attribute, how much of the scale a panelist uses to separate the products;
* **drift** - correlation of the panelist's mean score with the order of the
  sessions (only with three or more sessions: two always lie on a line).

Panelists that discriminate poorly or disagree with the panel are flagged so the
caller can keep or drop them before relating the attributes to the product.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
import pandas as pd

from process_improve._linalg import is_negligible
from process_improve.univariate.metrics import detect_outliers_esd

#: A correlation at or below this with the panel is treated as disagreement
#: regardless of the panel size, provided that the panel has a consensus to disagree
#: with: a median agreement of ``_AGREEMENT_SUSPECT`` or more. Without that, as when the
#: products do not differ, half of any panel falls below 0 by chance.
_AGREEMENT_FLOOR = 0.0

#: A panelist is only flagged when it is both a relative outlier (ESD) and below
#: one of these absolute levels, so a tight, healthy cluster is not flagged just
#: because one member sits at its low edge.
#: The agreement level was checked on 2,000 simulated panelists for each layout of 6 products
#: and 1, 2 or 4 replicates. Below it fall 97% of the panelists with no product information with 3
#: attributes, and 99.8% or more with 8 or 20; of those whose products differ by as much as their
#: replicates (a standard deviation each), 12%, 1% and none with 3 attributes, and 3% or fewer with
#: 8 or 20. One attribute separates the two badly: 84% of the first kind, and 23%, 11% and 4%.
_AGREEMENT_SUSPECT = 0.5

#: The discrimination level comes from 2,000 simulated panelists for each layout of 6
#: products. Below it fall, of the panelists with no product information, 97% with 2
#: replicates and 8 attributes, and all with 4 replicates and 8 or more; of those whose
#: products differ by as much as their replicates (a standard deviation each), 9% and 1%,
#: and none of those whose products differ by twice that. Few scores separate the two badly:
#: with 3 attributes and 2 replicates the figures are 88% and 20%.
_DISCRIMINATION_SUSPECT = 0.25

#: Minimum number of panelists before the Extreme Studentized Deviate test is
#: used to flag low-tail outliers; below this the floor rules apply alone.
_MIN_PANELISTS_FOR_ESD = 4

#: Two session means always lie on a straight line, so their correlation with the
#: session order is +1 or -1 whatever the scores.
_MIN_SESSIONS_FOR_DRIFT = 3

#: What each column needs, for the note on a value that is missing.
_NEEDS = {
    "agreement": "three products or more that others scored too, or two in several attributes, and scores that vary",
    "discrimination": "an attribute in which the panelist scored a product more than once, and scores that vary",
    "repeatability": "a product that the panelist scored more than once in an attribute",
    "drift": "three sessions or more, session labels that give an order, and session means that vary",
}


@dataclass
class PanelScorecard:
    """Outcome of :func:`panel_scorecard`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per panelist, indexed by ``panelist_id``, with the columns
        ``discrimination``, ``agreement``, ``scale_shift``, ``scale_spread``,
        ``drift`` and ``repeatability`` (pooled over the attributes). ``scale_shift``
        is the mean of all the panelist's scores less the mean of all the panel's, and ``scale_spread`` the standard
        deviation of all the panelist's scores divided by that of all the
        panel's, over every attribute together. A ``scale_spread`` near 1 does
        not show that the panelist uses the scale like the panel.
    flagged : list of str
        Panelist ids flagged as anomalous.
    reasons : dict
        Maps each flagged panelist id to the list of reasons it was flagged.
    notes : dict
        Maps each column that is NaN for some panelist to a sentence that names
        the panelists and says what the column needs. Under ``agreement`` it also
        says when the panel has no consensus on the products to disagree with.
    repeatability : pandas.DataFrame
        The standard deviation of each panelist's repeated scores in each attribute: one
        row per panelist and one column per attribute, NaN where nothing was repeated. It is the
        root of the error mean square of the panelist's own one-way analysis of variance.
    """

    table: pd.DataFrame
    flagged: list[str]
    reasons: dict[str, list[str]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    repeatability: pd.DataFrame = field(default_factory=pd.DataFrame)


def _repeats(panel: pd.DataFrame) -> pd.DataFrame:
    """Return the sum of squares of each panelist's scores about their product means, and its degrees of freedom.

    One row per panelist and attribute; the degrees of freedom are 0 where no product was scored twice.
    """
    cells = panel.dropna(subset=["score"]).groupby(["panelist_id", "attribute", "product"], observed=True)["score"]
    each = pd.DataFrame({"squares": cells.var(ddof=0) * cells.size(), "df": cells.size() - 1})
    return each.groupby(["panelist_id", "attribute"], observed=True).sum()


def _spread(repeats: pd.DataFrame) -> pd.Series:
    """Return the standard deviation that each sum of squares gives, NaN on no degrees of freedom."""
    return np.sqrt(repeats["squares"] / repeats["df"].where(repeats["df"] > 0))


def _adjusted_eta_squared(scores: pd.Series, groups: pd.Series) -> float:
    """Return the fraction of the variance of ``scores`` that is between ``groups``, adjusted for degrees of freedom.

    Eta-squared itself is 1 when every group has one score, and averages (J - 1) / (J K - 1) for J
    groups of K scores that do not differ. This is ``1 - MS_within / MS_total``, the adjusted
    R-squared of the one-way model: it averages 0 for groups that do not differ, in any layout,
    and can fall below 0. It is NaN when no group has two scores.
    """
    valid = scores.notna() & groups.notna()
    scores = scores[valid]
    groups = groups[valid]
    n_groups = groups.nunique()
    if n_groups < 2 or scores.size <= n_groups or is_negligible(np.ptp(scores), scores):
        return float("nan")
    ss_within = float(((scores - scores.groupby(groups, observed=True).transform("mean")) ** 2).sum())
    ms_total = float(scores.var(ddof=1))
    return 1.0 - ss_within / (scores.size - n_groups) / ms_total


def _consensus(cells: np.ndarray) -> np.ndarray:
    """Return the least-squares product effects of a product-by-panelist table of means, NaN where nobody scored.

    The model is product plus panelist, so on a complete table these are the product means less their
    average. The plain mean of a product that a high scorer missed would be too low. The effects are
    all NaN when the products were scored by separate groups of panelists, which nothing connects.
    """
    cells = cells[:, ~np.isnan(cells).all(axis=0)]
    scored = ~np.isnan(cells)
    products = scored.any(axis=1)
    effects = np.full(len(cells), np.nan)
    if not products.any():
        return effects
    deviations = np.where(scored, cells - np.nanmean(cells, axis=0), 0.0)[products]
    weights = scored[products].astype(float)
    # The normal equations of the products once the panelists are eliminated; their constant is free.
    information = np.diag(weights.sum(axis=1)) - (weights / weights.sum(axis=0)) @ weights.T
    solution, _, rank, _ = np.linalg.lstsq(information, deviations.sum(axis=1), rcond=1e-10)
    if rank == len(information) - 1:
        effects[products] = solution
    return effects


def _agreement(panelist: int, tables: list[np.ndarray]) -> float:
    """Correlate a panelist's product means with the consensus of the others, over all the attributes.

    ``tables`` holds the product-by-panelist means of each attribute, and ``panelist`` is a column.
    Each attribute is centred first. The attributes sit at different levels of the scale, which
    every panelist reproduces, so a correlation over the raw means is high for a panelist who
    guesses. Pooling lets the attributes with real product variation dominate. The consensus
    leaves the panelist out: a mean that includes its own scores correlates with them by
    construction, most of all on a small panel.
    """
    parts = [np.empty((0, 2))]
    largest = 0.0
    degrees_of_freedom = 0
    for cells in tables:
        pair = np.column_stack([cells[:, panelist], _consensus(np.delete(cells, panelist, axis=1))])
        pair = pair[~np.isnan(pair).any(axis=1)]
        if len(pair) == 0:
            continue
        largest = max(largest, float(np.nanmax(np.abs(cells))))
        parts.append(pair - pair.mean(axis=0))
        degrees_of_freedom += len(pair) - 1
    own, consensus = np.vstack(parts).T
    # On one degree of freedom, two products in one attribute, the correlation is +1 or -1 whatever the scores.
    if degrees_of_freedom < 2 or is_negligible(own, largest).all() or is_negligible(consensus, largest).all():
        return float("nan")
    return float(own @ consensus / np.sqrt((own @ own) * (consensus @ consensus)))


def _session_order(sessions: pd.Series) -> dict[object, int] | None:
    """Return the position in time of each session label, or None when the labels do not give one.

    Numbers, dates and ordered categories have an order of their own. Text has one when every label is a
    whole number, when the labels differ in one whole number only, so that "S2" comes before "S10", or when
    they are dates with the year first. Text is never read as a decimal alone: "28.1" and "3.2" may be days
    and months. Labels such as "1.9" and "1.10" can be decimals or numbered parts, and the text does not say
    which: they have an order when both readings give the same one, or when they cannot all be decimals
    because two of them would be one number ("1.1" and "1.10").
    """
    labels = sessions.dropna().unique()
    if isinstance(sessions.dtype, pd.CategoricalDtype) and sessions.cat.ordered:
        return {label: i for i, label in enumerate(sessions.cat.categories)}
    if pd.api.types.is_numeric_dtype(sessions) or pd.api.types.is_datetime64_any_dtype(sessions):
        return {label: i for i, label in enumerate(sorted(labels))}
    if all(isinstance(label, Real) or re.fullmatch(r"\s*[+-]?\d+\s*", str(label)) for label in labels):
        values = [label if isinstance(label, Real) else int(label) for label in labels]
        return {label: sorted(set(values)).index(value) for label, value in zip(labels, values, strict=True)}
    return _order_of_text(labels)


def _order_of_text(labels: np.ndarray) -> dict[object, int] | None:
    """Return the order of text labels that differ in one whole number only, or None (see :func:`_session_order`)."""
    parts = [re.split(r"(\d+)", str(label)) for label in labels]
    # A leading sign would be left out of the number, and turn the order round.
    if len({tuple(part[::2]) for part in parts}) > 1 or parts[0][0].strip() in ("-", "+"):
        return None
    keys = [tuple(int(number) for number in part[1::2]) for part in parts]
    varying = sum(len(set(column)) > 1 for column in zip(*keys, strict=True))
    year_first = all(len(part) > 1 and len(part[1]) == 4 for part in parts)
    if varying != 1 and not year_first:
        return None
    order = {label: sorted(set(keys)).index(key) for label, key in zip(labels, keys, strict=True)}
    if all(re.fullmatch(r"\s*\d+[.,]\d+\s*", str(label)) for label in labels):
        decimals = [float(str(label).replace(",", ".")) for label in labels]
        as_decimals = {label: sorted(set(decimals)).index(value) for label, value in zip(labels, decimals, strict=True)}
        # "0.5" before "0.25" as parts and after it as decimals: no order, unless decimals would make two labels one.
        if len(set(decimals)) == len(labels) and as_decimals != order:
            return None
    return order


def _drift(panelist: pd.DataFrame, order: dict[object, int] | None) -> float:
    """Correlate the mean score of each session with the position of the session."""
    by_session = panelist.groupby("session", observed=True)["score"].mean().dropna()
    if order is None or by_session.size < _MIN_SESSIONS_FOR_DRIFT:
        return float("nan")
    if is_negligible(np.ptp(by_session), by_session):
        return float("nan")
    return float(np.corrcoef(by_session, [order[session] for session in by_session.index])[0, 1])


def _low_tail_outliers(values: pd.Series) -> set[str]:
    """Return the index labels of low-side outliers in ``values``."""
    clean = values.dropna()
    if clean.size < _MIN_PANELISTS_FOR_ESD:
        return set()
    arr = clean.to_numpy(dtype=float)
    indices, _ = detect_outliers_esd(
        arr,
        algorithm="esd",
        max_outliers_detected=max(1, clean.size // 4),
        alpha=0.05,
        robust_variant=True,
    )
    median = float(np.median(arr))
    return {str(clean.index[i]) for i in indices if arr[i] < median}


def panel_scorecard(panel: pd.DataFrame) -> PanelScorecard:
    """Score each panelist and flag anomalies.

    Parameters
    ----------
    panel : pandas.DataFrame
        Validated ``descriptive_long`` panel data (the ``normalized_df`` of a
        :class:`~process_improve.sensory.validation.ValidationResult`).

    Returns
    -------
    PanelScorecard
        See the class docstring.

    Notes
    -----
    ``drift`` needs the order of the sessions. Numbers, dates and an ordered
    categorical ``session`` column give one. Text gives one when every label is a
    whole number, when the labels differ in one whole number only ("S1" to "S12", or
    "1.1" to "1.12", where "1.10" follows "1.9"), or when they are dates with the
    year first ("2026-12-24"). For other labels, such as "24/12/2026", "28.1" and
    "3.2", or "morning", ``drift`` is NaN: pass dates, or an ordered categorical. It
    is NaN too for labels that give one order as decimals and another as numbered
    parts, such as "0.25", "0.5" and "0.75": pass numbers. A
    date written as one number with the day first, such as "28012026", cannot be told
    from a number and is taken in the order of the numbers. On three sessions the
    drift of a steady panelist is beyond 0.9 in size about 30% of the time, as any
    correlation of three points is.

    Examples
    --------
    >>> card = panel_scorecard(validated.normalized_df)
    >>> card.flagged
    ['P7']
    """
    # Replicate-averaged score per (panelist, product, attribute).
    panelists = list(panel["panelist_id"].unique())
    wide = panel.pivot_table(
        index="product", columns=["attribute", "panelist_id"], values="score", aggfunc="mean", observed=True
    )
    tables = [
        wide.reindex(columns=pd.MultiIndex.from_product([[attribute], panelists])).to_numpy(dtype=float)
        for attribute in wide.columns.unique("attribute")
    ]

    grand_mean = panel["score"].mean()
    grand_sd = panel["score"].std()
    session_order = _session_order(panel["session"])

    records: dict[str, dict[str, float]] = {}
    for position, pid in enumerate(panelists):
        pan_panel = panel[panel["panelist_id"] == pid]

        # Discrimination: mean over the attributes (an attribute with no real
        # product effect simply contributes a low value to everyone, which does
        # not bias flagging).
        etas = [
            _adjusted_eta_squared(grp["score"], grp["product"])
            for _attr, grp in pan_panel.groupby("attribute", observed=True)
        ]
        pan_scores = pan_panel["score"]
        records[str(pid)] = {
            "discrimination": float(pd.Series(etas, dtype=float).mean()),
            "agreement": _agreement(position, tables),
            "scale_shift": float(pan_scores.mean() - grand_mean),
            "scale_spread": float(pan_scores.std() / grand_sd) if grand_sd and grand_sd > 0 else float("nan"),
            "drift": _drift(pan_panel, session_order),
        }

    table = pd.DataFrame.from_dict(records, orient="index")
    table.index.name = "panelist_id"
    repeats = _repeats(panel)
    repeatability = _spread(repeats).unstack("attribute")  # noqa: PD010 - one value for each pair, and NaN kept
    repeatability.index = repeatability.index.astype(str)
    repeatability.columns.name = None
    pooled = _spread(repeats.groupby(level="panelist_id", observed=True).sum())
    table["repeatability"] = pooled.rename(index=str).reindex(table.index)
    notes = {}
    for column, needs in _NEEDS.items():
        missing = list(table.index[table[column].isna()])
        if missing:
            who = "every panelist" if len(missing) == len(table) else ", ".join(missing)
            notes[column] = f"{column} is not computed for {who}: it needs {needs}."
    median_agreement = table["agreement"].median()
    has_consensus = bool(median_agreement >= _AGREEMENT_SUSPECT)
    if median_agreement < _AGREEMENT_SUSPECT:
        notes["agreement"] = (
            f"{notes.get('agreement', '')} The panel has no consensus on the products (its median agreement is "
            f"{median_agreement:.2f}), so an agreement below 0 is not by itself a reason to flag a panelist."
        ).strip()

    # --- Flagging ------------------------------------------------------
    # Flag only the two axes that threaten product validity: a panelist who
    # disagrees with the panel, or who does not separate the products. Scale
    # use, drift and repeatability are reported in the table as diagnostics, not
    # auto-flagged: naturally variable scale use should not by itself drop a
    # panelist, and discrimination falls when the repeats scatter.
    reasons: dict[str, list[str]] = {}
    low_agree = _low_tail_outliers(table["agreement"])
    low_discrim = _low_tail_outliers(table["discrimination"])

    for pid in table.index:
        why: list[str] = []
        agreement = table.loc[pid, "agreement"]
        discrimination = table.loc[pid, "discrimination"]
        if (pid in low_agree and agreement < _AGREEMENT_SUSPECT) or (has_consensus and agreement <= _AGREEMENT_FLOOR):
            why.append("low agreement with the panel")
        if pid in low_discrim and discrimination < _DISCRIMINATION_SUSPECT:
            why.append("low discrimination between products")
        if why:
            reasons[str(pid)] = why

    return PanelScorecard(
        table=table,
        flagged=sorted(reasons),
        reasons=reasons,
        notes=notes,
        repeatability=repeatability.reindex(table.index),
    )


def apply_correction(panel: pd.DataFrame, drop: list[str]) -> pd.DataFrame:
    """Return ``panel`` with the listed panelists removed.

    Parameters
    ----------
    panel : pandas.DataFrame
        Validated ``descriptive_long`` panel data.
    drop : list of str
        Panelist ids to remove.

    Returns
    -------
    pandas.DataFrame
        The panel without the dropped panelists.
    """
    if not drop:
        return panel
    return panel[~panel["panelist_id"].isin(drop)].reset_index(drop=True)
