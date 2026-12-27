"""(c) Kevin Dunn, 2010-2026. MIT License.

Preconditions for panel analysis: can this attribute be modeled at all?

Every model in this subpackage assumes the attribute behaves like an intensity
that assessors read off a linear scale, and that what separates assessors is how
much of that scale they use. Two things break the assumption, and both of them
break it quietly:

* **The attribute is pinned against a bound.** In a region where everyone
  records the same value, no scaling difference is expressible, so the Mixed
  Assessor Model has nothing to estimate and reports the residue as
  disagreement. :func:`boundary_occupancy` measures how much of an attribute
  lives against the floor or the ceiling; :func:`detection_rate` gives the
  response that is appropriate instead, a probability of detection rather than
  an intensity.
* **Assessors differ in how noisy they are, not in how they scale.**
  :func:`assessor_variance_equality` tests that directly. Großmann et al.
  (2023) show that the Mixed Assessor Model reads unequal assessor variance as
  a scaling effect, which shifts its F-test so that real disagreement is
  understated. A small p-value here means the model's scaling coefficients are
  measuring partly that, and the F-test should be read with the finding in mind.

All three take long-format panel data with ``panelist_id``, ``product``,
``attribute`` and ``score`` columns; the canonical ``descriptive_long`` schema
from :func:`~process_improve.sensory.validate_descriptive` satisfies that.

References
----------
Großmann, J. L., Westerhuis, J. A., Næs, T. and Smilde, A. K. (2023). Critical
evaluation of assessor difference correction approaches in sensory analysis.
Food Quality and Preference, 106, 104792,
doi:10.1016/j.foodqual.2022.104792.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import f_oneway

from process_improve._linalg import is_negligible
from process_improve._warnings import user_stacklevel
from process_improve.multivariate._common import SpecificationWarning

#: Columns every function in this module reads.
_REQUIRED_COLUMNS: tuple[str, ...] = ("panelist_id", "product", "attribute", "score")

#: The test compares the variation between assessors with the variation within one,
#: which takes the spreads of two products or more from each.
_MIN_CELLS_PER_ASSESSOR = 2


def _require_panel(panel: pd.DataFrame, caller: str) -> None:
    """Validate that ``panel`` carries the required columns and at least one row.

    An empty panel is reachable whenever an upstream filter removes every
    attribute, and every function here would otherwise return a frame with no
    columns at all, turning the problem into a ``KeyError`` several calls away
    from its cause.
    """
    missing = [column for column in _REQUIRED_COLUMNS if column not in panel.columns]
    if missing:
        raise ValueError(
            f"{caller} needs the long-format panel columns {list(_REQUIRED_COLUMNS)}; "
            f"missing {missing}. Got columns {list(panel.columns)}."
        )
    if len(panel) == 0:
        raise ValueError(
            f"{caller} was given a panel with no rows, so there is nothing to analyze. "
            "This usually means an upstream filter (an attribute list, a panelist "
            "exclusion, a product subset) removed everything; check that filter rather "
            "than this call."
        )


def _band_edges(lo: float, hi: float, band: float) -> tuple[float, float]:
    """Return the upper edge of the floor band and the lower edge of the ceiling band."""
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError(f"lo must be finite and strictly below hi; got lo={lo!r}, hi={hi!r}.")
    if not (0.0 <= band < 0.5):
        raise ValueError(f"band must be a fraction of the scale in [0, 0.5); got {band!r}.")
    width = (hi - lo) * band
    return lo + width, hi - width


def _warn_of_scores_off_the_scale(scores: pd.Series, lo: float, hi: float, caller: str) -> None:
    """Warn when scores lie outside the scale from ``lo`` to ``hi``, which is then not the panel's."""
    n_outside = int(((scores < lo) | (scores > hi)).sum())
    if n_outside:
        warnings.warn(
            f"{caller}: {n_outside} of {scores.count()} scores lie outside the scale from lo={lo:g} to hi={hi:g} (they "
            f"run from {scores.min():g} to {scores.max():g}), so its ends are probably not those of the panel's scale. "
            "Pass the panel's own ends as lo= and hi=.",
            category=SpecificationWarning,
            stacklevel=user_stacklevel(),
        )


def boundary_occupancy(
    panel: pd.DataFrame,
    lo: float = 0.0,
    hi: float = 10.0,
    band: float = 0.10,
) -> pd.DataFrame:
    """Measure how much of each attribute sits against the ends of the scale.

    An attribute pinned against a scale bound violates the Mixed Assessor
    Model's premise that assessors compress or expand a linear scale: no scaling
    difference is expressible in a region where everyone records the same value.
    Use this before modeling to decide whether an attribute can be treated as
    an intensity at all, and :func:`detection_rate` when it cannot.

    Floor, ceiling and exact-zero occupancy are reported separately because they
    are different questions. In particular, a panel whose convention is to
    record "not perceived" as a small positive number rather than an exact zero
    will look floor-pinned when it is not, and the ``exact_zero`` column is what
    distinguishes the two.

    The ends of the scale are not read from the scores: they are taken to be 0 and
    10 unless you pass others. Scores outside them give a warning. Scores on another
    scale that happen to lie between 0 and 10, such as a 1 to 5 scale, cannot be
    noticed. Name the arguments: :func:`detection_rate` takes them in another order.

    Parameters
    ----------
    panel : pandas.DataFrame
        Long-format panel data with ``panelist_id``, ``product``, ``attribute``
        and ``score`` columns.
    lo : float, default 0.0
        Lower bound of the panel's rating scale.
    hi : float, default 10.0
        Upper bound of the panel's rating scale.
    band : float, default 0.10
        Width of the floor and ceiling bands, as a fraction of the scale range.
        The default counts a score as "at the floor" when it is within the
        bottom 10% of the scale. Must lie in ``[0, 0.5)``.

    Returns
    -------
    pandas.DataFrame
        One row per attribute, sorted by attribute, with columns:

        ``attribute``
            The attribute name.
        ``n``
            Number of non-missing scores.
        ``at_floor``, ``at_ceiling``
            Counts of scores inside the floor and ceiling bands.
        ``exact_zero``
            Count of scores exactly equal to ``lo``.
        ``frac_floor``, ``frac_ceiling``, ``frac_exact_zero``
            The same three as fractions of ``n``, which is what a keep/drop
            decision is actually made on.

    Raises
    ------
    ValueError
        If a required column is missing, the panel has no rows, or the scale
        bounds and ``band`` are not a usable combination.

    Warns
    -----
    SpecificationWarning
        If scores lie outside the scale from ``lo`` to ``hi``.

    Examples
    --------
    >>> occupancy = boundary_occupancy(validated.normalized_df, lo=0, hi=15)
    >>> occupancy.query("frac_floor > 0.5")  # candidates for detection_rate instead
    """
    _require_panel(panel, "boundary_occupancy")
    floor_edge, ceiling_edge = _band_edges(lo, hi, band)
    _warn_of_scores_off_the_scale(pd.to_numeric(panel["score"], errors="coerce"), lo, hi, "boundary_occupancy")

    rows: list[dict[str, object]] = []
    for attribute, group in panel.groupby("attribute", observed=True, sort=True):
        scores = pd.to_numeric(group["score"], errors="coerce").dropna().to_numpy()
        n = int(scores.size)
        at_floor = int(np.sum(scores <= floor_edge))
        at_ceiling = int(np.sum(scores >= ceiling_edge))
        exact_zero = int(np.sum(scores == lo))
        denominator = float(n) if n else np.nan
        rows.append(
            {
                "attribute": str(attribute),
                "n": n,
                "at_floor": at_floor,
                "at_ceiling": at_ceiling,
                "exact_zero": exact_zero,
                "frac_floor": at_floor / denominator,
                "frac_ceiling": at_ceiling / denominator,
                "frac_exact_zero": exact_zero / denominator,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "attribute",
            "n",
            "at_floor",
            "at_ceiling",
            "exact_zero",
            "frac_floor",
            "frac_ceiling",
            "frac_exact_zero",
        ],
    )


def detection_rate(
    panel: pd.DataFrame,
    lo: float = 0.0,
    band: float = 0.10,
    hi: float = 10.0,
) -> pd.DataFrame:
    """Report, per product and attribute, the fraction of assessments that detected it.

    This is the appropriate response for an attribute that
    :func:`boundary_occupancy` shows is pinned against the floor: the question
    "how intense is it" has no answer when most assessors record nothing, but
    "how often is it perceived at all" does.

    .. warning::

       A detection rate is **not comparable with an intensity score**. It is a
       probability on ``[0, 1]``, it does not share the attribute's units, and
       it must not be dropped into the same table, correlation matrix or PLS
       block as intensity-scored attributes without saying what it is. Two
       attributes with the same mean intensity can have very different detection
       rates, and vice versa.

    The ends of the scale are not read from the scores: they are taken to be 0 and
    10 unless you pass others. Scores outside them give a warning; scores on another
    scale that happen to lie between 0 and 10 cannot be noticed. Name the arguments:
    :func:`boundary_occupancy` takes them in another order.

    Parameters
    ----------
    panel : pandas.DataFrame
        Long-format panel data with ``panelist_id``, ``product``, ``attribute``
        and ``score`` columns.
    lo : float, default 0.0
        Lower bound of the panel's rating scale.
    band : float, default 0.10
        Width of the floor band, as a fraction of the scale range. A score
        strictly above ``lo + band * (hi - lo)`` counts as detected.
    hi : float, default 10.0
        Upper bound of the panel's rating scale.

    Returns
    -------
    pandas.DataFrame
        Products (rows) by attributes (columns) of detection probabilities. A
        product-attribute pair that nobody assessed is ``NaN`` rather than 0:
        "never detected" and "never asked" are different answers.

    Raises
    ------
    ValueError
        If a required column is missing, the panel has no rows, or the scale
        bounds and ``band`` are not a usable combination.

    Warns
    -----
    SpecificationWarning
        If scores lie outside the scale from ``lo`` to ``hi``.

    Examples
    --------
    >>> rates = detection_rate(validated.normalized_df, lo=0, hi=15)
    >>> rates["burnt"].sort_values(ascending=False)
    """
    _require_panel(panel, "detection_rate")
    floor_edge, _ceiling_edge = _band_edges(lo, hi, band)

    scores = pd.to_numeric(panel["score"], errors="coerce")
    _warn_of_scores_off_the_scale(scores, lo, hi, "detection_rate")
    detected = (scores > floor_edge).where(scores.notna())
    working = pd.DataFrame(
        {
            "product": panel["product"].astype(str),
            "attribute": panel["attribute"].astype(str),
            "detected": detected.astype(float),
        }
    )
    table = working.pivot_table(
        index="product",
        columns="attribute",
        values="detected",
        aggfunc="mean",
        observed=True,
        dropna=False,
    )
    table.index.name = "product"
    table.columns.name = "attribute"
    return table


def _compare_replicate_spreads(group: pd.DataFrame) -> tuple[float, float, float, str]:
    """Compare the assessors' replicate spreads in one attribute: the statistic, p-value, spread ratio and note.

    Each product that an assessor repeated gives one standard deviation, divided by its expected
    value for normal noise of unit size at that number of replicates, and a one-way analysis of
    variance compares them between the assessors. This is Levene's test with the spread of each
    cell in the place of the absolute deviations: the two deviations of a pair of replicates are
    equal, and counting both would double the degrees of freedom.
    """
    cells = group.groupby(["panelist_id", "product"], observed=True)["score"].agg(["count", "var"]).reset_index()
    cells = cells[cells["count"] >= 2]
    repeated = cells.groupby("panelist_id")["count"].transform("size")
    cells = cells[repeated >= _MIN_CELLS_PER_ASSESSOR]
    if cells["panelist_id"].nunique() < 2:
        note = (
            f"Needs at least two assessors who each scored {_MIN_CELLS_PER_ASSESSOR} or more products more than once: "
            "without replicates, noise cannot be told from scale use and disagreement."
        )
        return np.nan, np.nan, np.nan, note

    df = cells["count"] - 1
    expected = np.sqrt(2 / df) * np.exp(gammaln((df + 1) / 2) - gammaln(df / 2))
    spreads = np.sqrt(cells["var"]) / expected
    pooled = np.sqrt((cells["var"] * df).groupby(cells["panelist_id"]).sum() / df.groupby(cells["panelist_id"]).sum())
    smallest = float(pooled.min())
    ratio = float(pooled.max() / smallest) if smallest > 0 else float("inf")
    if is_negligible(np.ptp(spreads), group["score"]):
        # Every spread is the same, so the F ratio is 0 / 0; the honest answer is "no evidence of inequality".
        return 0.0, 1.0, ratio, ""
    with warnings.catch_warnings():
        # Spreads that are constant within every assessor and differ between them: F is infinite, which is right.
        warnings.simplefilter("ignore")
        result = f_oneway(*[values.to_numpy() for _, values in spreads.groupby(cells["panelist_id"])])
    return float(result.statistic), float(result.pvalue), ratio, ""


def assessor_variance_equality(panel: pd.DataFrame) -> pd.DataFrame:
    """Test whether assessors are equally variable, per attribute.

    The Mixed Assessor Model splits the assessor-by-product interaction into a
    scaling part and a disagreement part, and reads the scaling part as "this
    assessor uses a wider or narrower range of the scale". Großmann et al.
    (2023) show that an assessor who is simply *noisier* than the others loads
    onto that same scaling term, which shifts the MAM F-test so that real
    disagreement is understated. This function tests the precondition directly,
    so a caller can tell which of the two they are looking at.

    Method: take the standard deviation of the replicates that each assessor gave
    each product, and compare these spreads between the assessors with an F test,
    as Levene's test does with absolute deviations. The assessor's level and
    scaling and the product are the same for all the replicates of a cell, so none
    of them enters, except where scores sit at an end of the scale: read
    :func:`boundary_occupancy` first. A spread about the product mean of the panel would hold them:
    an assessor who stretches the scale is further from that mean without being
    noisier.

    A small ``p_equal_variance`` means the assessors genuinely differ in noise,
    and the MAM scaling coefficients for that attribute are measuring partly
    that rather than scale use alone.

    Parameters
    ----------
    panel : pandas.DataFrame
        Long-format panel data with ``panelist_id``, ``product``, ``attribute``
        and ``score`` columns. Rows with the same panelist, product and attribute
        are replicates. Without replicates the noise of an assessor cannot be
        told from scale use and disagreement, and the result is NaN.

    Returns
    -------
    pandas.DataFrame
        One row per attribute, sorted by attribute, with columns:

        ``attribute``
            The attribute name.
        ``levene_stat``
            The F statistic of the comparison. ``NaN`` when fewer than two
            assessors scored two or more products more than once; ``note`` says so.
        ``p_equal_variance``
            The p-value for the null "all assessors have the same replicate
            spread". Small means they do not.
        ``spread_ratio_max_min``
            The largest assessor's replicate standard deviation, pooled over the
            products, divided by the smallest: an effect size to read alongside
            the p-value. ``inf`` where some assessor repeated every score exactly.
        ``n_assessors``
            Number of assessors who scored the attribute.
        ``note``
            Why the test could not be computed; empty when it was.

    Raises
    ------
    ValueError
        If a required column is missing or the panel has no rows.

    Examples
    --------
    >>> equality = assessor_variance_equality(validated.normalized_df)
    >>> equality.query("p_equal_variance < 0.05")["attribute"].tolist()
    """
    _require_panel(panel, "assessor_variance_equality")

    working = pd.DataFrame(
        {
            "panelist_id": panel["panelist_id"].astype(str),
            "product": panel["product"].astype(str),
            "attribute": panel["attribute"].astype(str),
            "score": pd.to_numeric(panel["score"], errors="coerce"),
        }
    ).dropna(subset=["score"])

    rows: list[dict[str, object]] = []
    for attribute, group in working.groupby("attribute", observed=True, sort=True):
        stat, p_value, ratio, note = _compare_replicate_spreads(group)
        rows.append(
            {
                "attribute": str(attribute),
                "levene_stat": stat,
                "p_equal_variance": p_value,
                "spread_ratio_max_min": ratio,
                "n_assessors": int(group["panelist_id"].nunique()),
                "note": note,
            }
        )

    return pd.DataFrame(
        rows,
        columns=["attribute", "levene_stat", "p_equal_variance", "spread_ratio_max_min", "n_assessors", "note"],
    )
