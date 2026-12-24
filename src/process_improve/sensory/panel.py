"""(c) Kevin Dunn, 2010-2026. MIT License.

Panel-anomaly scorecard for descriptive panel data.

Before any product conclusion is drawn, each panelist is scored on four axes:

* **discrimination** - does the panelist separate the products (the fraction of
  the variance of the panelist's scores that is between products, adjusted for
  degrees of freedom and averaged over the attributes: near 0 for a panelist who
  cannot tell the products apart, 1 for one who repeats every score exactly). It
  needs products scored more than once;
* **agreement** - does the panelist rank the products like the rest of the
  panel (correlation of the panelist's product-by-attribute means with those
  of the other panelists, the panelist left out; higher is better);
* **scale use** - a location shift and a spread ratio relative to the panel;
* **drift** - correlation of the panelist's mean score with the order of the
  sessions (only with three or more sessions: two always lie on a line).

Panelists that discriminate poorly, disagree with the panel, or use the scale
atypically are flagged so the caller can keep or drop them before relating the
attributes to the product.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from process_improve._linalg import is_negligible
from process_improve.univariate.metrics import detect_outliers_esd

#: A correlation at or below this with the panel is treated as disagreement
#: regardless of the panel size (anti-correlation is unambiguous).
_AGREEMENT_FLOOR = 0.0

#: A panelist is only flagged when it is both a relative outlier (ESD) and below
#: one of these absolute levels, so a tight, healthy cluster is not flagged just
#: because one member sits at its low edge.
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
    "discrimination": "an attribute in which the panelist scored a product more than once, and scores that vary",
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
        and ``drift``.
    flagged : list of str
        Panelist ids flagged as anomalous.
    reasons : dict
        Maps each flagged panelist id to the list of reasons it was flagged.
    notes : dict
        Maps each column that is NaN for some panelist to a sentence that names
        the panelists and says what the column needs.
    """

    table: pd.DataFrame
    flagged: list[str]
    reasons: dict[str, list[str]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)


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


def _session_order(sessions: pd.Series) -> dict[object, int] | None:
    """Return the position in time of each session label, or None when the labels do not give one.

    Numbers, dates and ordered categories have an order of their own. Text is read as numbers, so that
    "S2" comes before "S10", when the labels differ in one number only or are dates with the year first.
    """
    labels = sessions.dropna().unique()
    if isinstance(sessions.dtype, pd.CategoricalDtype) and sessions.cat.ordered:
        return {label: i for i, label in enumerate(sessions.cat.categories)}
    if pd.api.types.is_numeric_dtype(sessions) or pd.api.types.is_datetime64_any_dtype(sessions):
        return {label: i for i, label in enumerate(sorted(labels))}
    numbers = pd.to_numeric(pd.Series(labels, dtype=object), errors="coerce")
    if numbers.notna().all():
        return dict(zip(labels, numbers.rank(method="dense").astype(int), strict=True))
    parts = [re.split(r"(\d+)", str(label)) for label in labels]
    if len({tuple(part[::2]) for part in parts}) > 1:
        return None
    keys = [tuple(int(number) for number in part[1::2]) for part in parts]
    varying = sum(len(set(column)) > 1 for column in zip(*keys, strict=True))
    year_first = all(len(part) > 1 and len(part[1]) == 4 for part in parts)
    if varying != 1 and not year_first:
        return None
    return {label: sorted(set(keys)).index(key) for label, key in zip(labels, keys, strict=True)}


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
    categorical ``session`` column give one. Text gives one when the labels differ
    in one number only ("S1" to "S12"), which is read as a number, or are dates with
    the year first ("2026-12-24"). For other labels, such as "24/12/2026" or
    "morning", ``drift`` is NaN: pass dates, or an ordered categorical.

    Examples
    --------
    >>> card = panel_scorecard(validated.normalized_df)
    >>> card.flagged
    ['P7']
    """
    # Replicate-averaged score per (panelist, product, attribute).
    cell = panel.groupby(["panelist_id", "product", "attribute"], observed=True)["score"].mean().reset_index()

    grand_mean = panel["score"].mean()
    grand_sd = panel["score"].std()
    panelists = list(panel["panelist_id"].unique())
    session_order = _session_order(panel["session"])

    records: dict[str, dict[str, float]] = {}
    for pid in panelists:
        pan_panel = panel[panel["panelist_id"] == pid]
        pan_cell = cell[cell["panelist_id"] == pid]

        # Discrimination: mean over the attributes (an attribute with no real
        # product effect simply contributes a low value to everyone, which does
        # not bias flagging).
        etas = [
            _adjusted_eta_squared(grp["score"], grp["product"])
            for _attr, grp in pan_panel.groupby("attribute", observed=True)
        ]
        # Agreement: a single correlation of the panelist's product-by-attribute
        # cell means with the panel consensus over the whole space. Stacking the
        # attributes lets those with real product variation dominate and avoids
        # the meaningless per-attribute correlations a near-flat attribute would
        # otherwise contribute. The consensus leaves the panelist out: a mean that
        # includes its own scores correlates with them by construction, which
        # raised every agreement, most of all on a small panel.
        others = cell[cell["panelist_id"] != pid]
        consensus = others.groupby(["product", "attribute"], observed=True)["score"].mean()
        own_vec = pan_cell.set_index(["product", "attribute"])["score"]
        pair = pd.concat([own_vec, consensus], axis=1, join="inner").dropna()
        if pair.shape[0] >= 2 and pair.iloc[:, 0].std() > 0 and pair.iloc[:, 1].std() > 0:
            agreement = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
        else:
            agreement = float("nan")

        pan_scores = pan_panel["score"]
        records[str(pid)] = {
            "discrimination": float(pd.Series(etas, dtype=float).mean()),
            "agreement": agreement,
            "scale_shift": float(pan_scores.mean() - grand_mean),
            "scale_spread": float(pan_scores.std() / grand_sd) if grand_sd and grand_sd > 0 else float("nan"),
            "drift": _drift(pan_panel, session_order),
        }

    table = pd.DataFrame.from_dict(records, orient="index")
    table.index.name = "panelist_id"
    notes = {}
    for column, needs in _NEEDS.items():
        missing = list(table.index[table[column].isna()])
        if missing:
            who = "every panelist" if len(missing) == len(table) else ", ".join(missing)
            notes[column] = f"{column} is not computed for {who}: it needs {needs}."

    # --- Flagging ------------------------------------------------------
    # Flag only the two axes that threaten product validity: a panelist who
    # disagrees with the panel, or who does not separate the products. Scale
    # use and drift are reported in the table as diagnostics, not auto-flagged,
    # because naturally variable scale use should not by itself drop a panelist.
    reasons: dict[str, list[str]] = {}
    low_agree = _low_tail_outliers(table["agreement"])
    low_discrim = _low_tail_outliers(table["discrimination"])

    for pid in table.index:
        why: list[str] = []
        agreement = table.loc[pid, "agreement"]
        discrimination = table.loc[pid, "discrimination"]
        if (pid in low_agree and agreement < _AGREEMENT_SUSPECT) or agreement <= _AGREEMENT_FLOOR:
            why.append("low agreement with the panel")
        if pid in low_discrim and discrimination < _DISCRIMINATION_SUSPECT:
            why.append("low discrimination between products")
        if why:
            reasons[str(pid)] = why

    return PanelScorecard(table=table, flagged=sorted(reasons), reasons=reasons, notes=notes)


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
