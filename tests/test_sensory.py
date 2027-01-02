"""Tests for the descriptive panel-data pipeline in ``process_improve.sensory``.

Only the observational relate mode is implemented for now; the designed (DoE)
mode is a stub and is covered by the not-implemented tests below.
"""

from __future__ import annotations

import itertools
import json
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve import sensory
from process_improve.recipes import get_recipe
from process_improve.sensory import (
    DESCRIPTIVE_LONG_COLUMNS,
    align_scores,
    analyze_descriptive,
    mixed_assessor_model,
    panel_scorecard,
    validate_descriptive,
)
from process_improve.sensory import analysis as sensory_analysis
from process_improve.sensory.analysis import (
    _attach_fdr,
    _collinear_clusters,
    _fit_pls_safe,
    _jackknife_correlation,
    _permuted_columns,
    find_predictive_descriptors,
    permutation_column_null,
    product_means,
    relate_designed,
    relate_observational,
)
from process_improve.sensory.ingest import _compare_maps, reshape_to_long
from process_improve.sensory.panel import (
    _AGREEMENT_SUSPECT,
    _DISCRIMINATION_SUSPECT,
    _adjusted_eta_squared,
    _low_tail_outliers,
)
from process_improve.sensory.tools import get_sensory_tool_specs
from process_improve.sensory.validation import is_validated
from process_improve.univariate.metrics import benjamini_hochberg

PRODUCTS = list("UVWXYZT")
# Attribute A is built to vary across products with this pattern, so an
# observational descriptor that tracks it should be recoverable.
ATTR_A_DRIVER = [-1, -1, 0, 0, 1, 1, 0]


def _obs(*, seed: int = 3, drop_last: bool = False) -> pd.DataFrame:
    """Observational descriptors: ``sodium`` tracks attribute A; ``fat`` is noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "product": PRODUCTS,
            "sodium": [0.2, 0.3, 0.5, 0.55, 0.9, 1.0, 0.5],
            "fat": rng.normal(3, 1, len(PRODUCTS)),
        }
    )
    return df.iloc[:-1] if drop_last else df


def _panel(*, anomalous: str | None = "P8", seed: int = 0) -> pd.DataFrame:
    """Build a panel where attribute A varies by product and B is noise.

    The panelist named by ``anomalous`` (if any) scores at random, so it
    neither agrees with the panel nor discriminates between products.
    """
    rng = np.random.default_rng(seed)
    truth = dict(zip(PRODUCTS, ATTR_A_DRIVER, strict=True))
    rows = []
    for pid in [f"P{i}" for i in range(1, 9)]:
        bias = rng.normal(0, 0.3)
        is_anom = pid == anomalous
        for prod in PRODUCTS:
            for attr in ("A", "B"):
                for rep in (1, 2):
                    if is_anom:
                        score = rng.normal(5, 1)
                    else:
                        base = 5 + (2 * truth[prod] if attr == "A" else 0)
                        score = base + bias + rng.normal(0, 0.4)
                    rows.append(
                        {
                            "panelist_id": pid,
                            "session": 1,
                            "product": prod,
                            "attribute": attr,
                            "replicate": rep,
                            "score": score,
                        }
                    )
    return pd.DataFrame(rows)


# Products for the high-leverage case study. ``Q5`` is both a response outlier on
# attribute C and the sole product carrying the ``spike`` descriptor.
LEVERAGE_PRODUCTS = [f"Q{i}" for i in range(12)]
_SPIKE_INDEX = 5


def _leverage_case(seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel + covariates isolating a genuine driver from a single-support spike.

    ``genuine`` varies smoothly across all products and drives attribute A.
    ``spike`` is zero on every product except one (``Q5``); attribute C is flat
    except at that same product, where it is a large outlier. The spike-vs-C
    correlation is therefore created entirely by one high-leverage product: strong
    in-sample, but it collapses the moment that product is removed. An
    influence-robust relate must keep genuine-on-A and demote spike-on-C.
    """
    rng = np.random.default_rng(seed)
    n = len(LEVERAGE_PRODUCTS)
    genuine = np.linspace(0.2, 1.0, n)
    spike = np.zeros(n)
    spike[_SPIKE_INDEX] = 1.0
    cov = pd.DataFrame(
        {
            "product": LEVERAGE_PRODUCTS,
            "genuine": genuine,
            "spike": spike,
            "noise": rng.normal(0.0, 1.0, n),
        }
    )
    a_mean = 4.0 * genuine
    c_mean = np.zeros(n)
    c_mean[_SPIKE_INDEX] = 5.0  # one product is a large outlier on attribute C
    rows = []
    for pid in [f"J{i}" for i in range(6)]:
        bias = rng.normal(0.0, 0.2)
        for j, prod in enumerate(LEVERAGE_PRODUCTS):
            for rep in (1, 2):
                rows.append(
                    {
                        "panelist_id": pid,
                        "session": 1,
                        "product": prod,
                        "attribute": "A",
                        "replicate": rep,
                        "score": 5.0 + a_mean[j] + bias + rng.normal(0, 0.15),
                    }
                )
                rows.append(
                    {
                        "panelist_id": pid,
                        "session": 1,
                        "product": prod,
                        "attribute": "C",
                        "replicate": rep,
                        "score": 5.0 + c_mean[j] + bias + rng.normal(0, 0.15),
                    }
                )
    return pd.DataFrame(rows), cov


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_observational_happy_path():
    result = validate_descriptive(_panel(), _obs(), mode="observational", score_min=0, score_max=10)
    assert result.ok
    assert result.errors == []
    assert result.content_hash is not None
    assert result.stats["n_products"] == len(PRODUCTS)
    assert set(DESCRIPTIVE_LONG_COLUMNS).issubset(result.normalized_df.columns)


def test_validate_designed_not_implemented():
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        validate_descriptive(_panel(), _obs(), mode="designed")


def test_validate_missing_column_is_error():
    panel = _panel().drop(columns=["score"])
    result = validate_descriptive(panel, _obs(), mode="observational")
    assert not result.ok
    assert any("missing required columns" in e for e in result.errors)
    assert result.normalized_df is None


def test_validate_missing_product_in_covariates_drops_and_warns():
    # A panel product with no covariate row cannot be related (the relate looks
    # covariates up by product), so it is dropped with a warning and the relate
    # proceeds on the matched intersection, rather than blocking.
    result = validate_descriptive(_panel(), _obs(drop_last=True), mode="observational")
    assert result.ok
    assert result.errors == []
    assert any("no row in the covariate table" in w and "dropped" in w for w in result.warnings)
    # The unmatched product is gone from the normalized panel.
    assert PRODUCTS[-1] not in set(result.normalized_df["product"])
    assert result.stats["n_products"] == len(PRODUCTS) - 1


def test_validate_no_products_match_is_error():
    # When nothing lines up at all, that is a genuine blocking error.
    obs = _obs()
    obs["product"] = [f"other-{p}" for p in obs["product"]]
    result = validate_descriptive(_panel(), obs, mode="observational")
    assert not result.ok
    assert any("No panel product has a matching row" in e for e in result.errors)


def test_validate_capitalised_product_column_still_aligns():
    # A covariate table whose identifier column is not exactly lowercase
    # "product" (e.g. "Product") must still align, not fall back to the index.
    obs = _obs().rename(columns={"product": "Product"})
    result = validate_descriptive(_panel(), obs, mode="observational")
    assert result.ok, result.errors
    assert result.covariates.index.name == "product"
    assert set(result.covariates.index) == set(PRODUCTS)


def test_validate_duplicate_covariate_rows_collapse_with_warning():
    obs = _obs()
    dup = pd.concat([obs, obs.iloc[[0]].assign(sodium=obs.iloc[0]["sodium"] + 0.4)], ignore_index=True)
    result = validate_descriptive(_panel(), dup, mode="observational")
    assert result.ok, result.errors
    assert any("duplicate rows" in w for w in result.warnings)
    # Index is unique after collapsing; the duplicated product keeps one (mean) row.
    assert result.covariates.index.is_unique
    assert result.covariates.loc[PRODUCTS[0], "sodium"] == pytest.approx(obs.iloc[0]["sodium"] + 0.2)


def test_validate_out_of_range_score_warns():
    panel = _panel()
    panel.loc[0, "score"] = 99.0
    result = validate_descriptive(panel, _obs(), mode="observational", score_min=0, score_max=10)
    assert result.ok
    assert any("outside the expected range" in w for w in result.warnings)


def test_validate_unbalanced_panel_warns_but_does_not_block():
    # Punch random holes across the grid to exceed the 20% missing-cell
    # threshold. Because the relate aggregates to product means, imbalance is
    # surfaced as a warning and does not block the analysis.
    panel = _panel().sample(frac=0.7, random_state=0).reset_index(drop=True)
    result = validate_descriptive(panel, _obs(), mode="observational")
    assert result.ok
    assert not any("unbalanced" in e for e in result.errors)
    assert any("unbalanced" in w for w in result.warnings)


def test_validate_bad_mode_raises():
    with pytest.raises(ValueError, match="mode must be"):
        validate_descriptive(_panel(), _obs(), mode="nonsense")


def _with_unparseable_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = _panel().astype({"score": object})
    panel.loc[[0, 1], "score"] = "n/a"
    return panel, _obs()


def _with_two_panelists_skipping_two_products() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove 16 of the 224 grid cells (7.1%): between the 5% warning and 20% error thresholds."""
    panel = _panel()
    skipped = panel["panelist_id"].isin(["P1", "P2"]) & panel["product"].isin(PRODUCTS[:2])
    return panel[~skipped].reset_index(drop=True), _obs()


def _with_a_missing_descriptor() -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = _obs()
    obs.loc[0, "fat"] = np.nan
    return _panel(), obs


@pytest.mark.parametrize(
    ("make_inputs", "warning"),
    [
        pytest.param(
            _with_unparseable_scores,
            "2 score value(s) could not be parsed as numeric and became missing.",
            id="unparseable-scores",
        ),
        pytest.param(
            _with_two_panelists_skipping_two_products,
            "Panel is unbalanced: 7.1% of the full grid is missing (warning threshold 5%).",
            id="moderately-unbalanced",
        ),
        pytest.param(
            _with_a_missing_descriptor,
            "Covariate table has 1 missing descriptor value(s).",
            id="missing-descriptor",
        ),
    ],
)
def test_validate_warns_without_blocking(make_inputs, warning):
    """Problems the relate can live with are reported as warnings, and validation still succeeds."""
    panel, obs = make_inputs()
    result = validate_descriptive(panel, obs, mode="observational")
    assert result.ok, result.errors
    assert warning in result.warnings


def test_validate_covariates_indexed_by_product():
    """Without a product column the index is the product label, stripped of stray spaces."""
    obs = _obs().set_index("product")
    obs.index = [f" {label} " for label in obs.index]
    result = validate_descriptive(_panel(), obs, mode="observational")
    assert result.ok, result.errors
    assert result.covariates.index.name == "product"
    assert set(result.covariates.index) == set(PRODUCTS)


def test_a_validated_result_is_recognised_by_its_hash():
    result = validate_descriptive(_panel(), _obs(), mode="observational")
    assert is_validated(result.content_hash)
    assert not is_validated("0" * 64)


def test_content_hash_is_stable():
    a = validate_descriptive(_panel(), _obs(), mode="observational")
    b = validate_descriptive(_panel(), _obs(), mode="observational")
    assert a.content_hash == b.content_hash


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR
# ---------------------------------------------------------------------------


def test_bh_matches_statsmodels():
    pytest.importorskip("statsmodels")
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.001, 0.01, 0.03, 0.2, 0.5, 0.9])
    expected = multipletests(p, alpha=0.05, method="fdr_bh")[1]
    got = benjamini_hochberg(p, alpha=0.05).p_adjusted
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_bh_q_values_are_monotone_in_rank():
    p = np.array([0.04, 0.001, 0.20, 0.01])
    q = benjamini_hochberg(p).p_adjusted
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-12)


def test_bh_empty_input():
    out = benjamini_hochberg([])
    assert out.p_adjusted.size == 0


# ---------------------------------------------------------------------------
# Panel scorecard
# ---------------------------------------------------------------------------


def test_scorecard_flags_planted_anomaly():
    card = panel_scorecard(_panel(anomalous="P8"))
    assert "P8" in card.flagged
    assert "P8" in card.reasons


def test_scorecard_clean_panel_has_no_flags():
    card = panel_scorecard(_panel(anomalous=None))
    assert card.flagged == []


@pytest.mark.parametrize(
    ("scores", "products"),
    [
        pytest.param([5.0], ["X"], id="one-score"),
        pytest.param([5.0, 6.0], ["X", "X"], id="one-product"),
        pytest.param([5.0, np.nan], ["X", "Y"], id="one-score-once-missing-is-dropped"),
        pytest.param([5.1, 5.1, 5.1, 5.1], ["X", "X", "Y", "Y"], id="no-variation"),
        pytest.param([5.0, 6.0, 9.0], ["X", "Y", "Z"], id="no-replicate"),
    ],
)
def test_discrimination_is_undefined_without_replicates_two_products_and_some_spread(scores, products):
    """Without these there is nothing to measure the products against, so it is NaN, not 0 or 1."""
    assert np.isnan(_adjusted_eta_squared(pd.Series(scores), pd.Series(products)))


def test_discrimination_of_perfectly_separated_products_is_one():
    assert _adjusted_eta_squared(pd.Series([1.0, 1.0, 3.0, 3.0]), pd.Series(list("XXYY"))) == pytest.approx(1.0)


def test_discrimination_is_the_adjusted_r_squared_of_the_one_way_model():
    """Unequal replicates included: statsmodels' adjusted R-squared, and the mean of it over the attributes."""
    smf = pytest.importorskip("statsmodels.formula.api")
    panel = _panel(anomalous="P8").drop(index=[0, 5, 9, 220])
    table = panel_scorecard(panel).table
    for pid, scores in panel.groupby("panelist_id"):
        fits = [smf.ols("score ~ C(product)", data=one).fit().rsquared_adj for _, one in scores.groupby("attribute")]
        assert table.loc[pid, "discrimination"] == pytest.approx(np.mean(fits), abs=1e-12)


def _random_panel(rng, *, replicates: int, attributes: int, informed: float, panelists: int = 8) -> pd.DataFrame:
    """Return a panel on 6 products, attributes at unlike levels, the noise 1 and the products' spread ``informed``.

    Only the panelists after the first four have the product information.
    """
    level = np.linspace(1.0, 9.0, attributes)
    truth = rng.normal(0.0, 1.0, (6, attributes))
    grid = pd.MultiIndex.from_product(
        [range(panelists), range(6), range(attributes), range(replicates)],
        names=["panelist_id", "product", "attribute", "replicate"],
    ).to_frame(index=False)
    pid, product, attribute = (grid[name].to_numpy() for name in ("panelist_id", "product", "attribute"))
    signal = np.where(pid >= 4, informed * truth[product, attribute], 0.0)
    grid["score"] = level[attribute] + signal + rng.normal(0.0, 1.0, len(grid))
    return grid.astype({"panelist_id": str, "product": str, "attribute": str}).assign(session=1)


@pytest.mark.slow
@pytest.mark.parametrize("replicates", [1, 2, 4])
@pytest.mark.parametrize("attributes", [3, 8, 20])
def test_the_scorecard_separates_guessers_from_informed_panelists_in_every_layout(replicates, attributes):
    """Panelists who cannot tell the products apart average 0 on both axes; those who can lie above the suspect level.

    Eta-squared averaged 0.45 with two replicates for the first kind, and the agreement on the raw means above 0.8.
    """
    rng = np.random.default_rng(attributes)
    tables = [
        panel_scorecard(_random_panel(rng, replicates=replicates, attributes=attributes, informed=2.0)).table
        for _ in range(16)
    ]
    # A level is passed by one guesser in four at most on three attributes, where there is little to go by.
    allowed = 0.25 if attributes == 3 else 0.1
    levels = {"agreement": _AGREEMENT_SUSPECT, "discrimination": _DISCRIMINATION_SUSPECT}
    for column in ("agreement", "discrimination") if replicates > 1 else ("agreement",):
        guessers = np.array([table[column].iloc[:4] for table in tables]).ravel()
        informed = np.array([table[column].iloc[4:] for table in tables]).ravel()
        assert abs(guessers.mean()) < 4 * guessers.std() / np.sqrt(guessers.size)
        assert np.mean(guessers > levels[column]) < allowed
        assert np.mean(informed > levels[column]) > 0.95


def test_discrimination_is_not_computed_without_replicates():
    """One score for each product gave every panelist a perfect 1.0, noise included."""
    rng = np.random.default_rng(0)
    card = panel_scorecard(_random_panel(rng, replicates=1, attributes=3, informed=0.0))
    assert card.table["discrimination"].isna().all()
    assert card.notes["discrimination"].startswith("discrimination is not computed for every panelist: it needs")


def _two_panelist_panel() -> pd.DataFrame:
    """Return two panelists scoring three products on two attributes, with different rankings."""
    scores = {"P1": [2.0, 5.0, 8.0, 3.0, 4.0, 9.0], "P2": [3.0, 7.0, 6.0, 6.0, 2.0, 8.0]}
    cells = [(product, attribute) for attribute in ("sweet", "sour") for product in ("X", "Y", "Z")]
    rows = [
        {"panelist_id": pid, "product": product, "attribute": attribute, "session": 1, "replicate": 1, "score": score}
        for pid, values in scores.items()
        for (product, attribute), score in zip(cells, values, strict=True)
    ]
    return pd.DataFrame(rows)


def test_scorecard_agreement_leaves_the_panelist_out_of_the_consensus():
    """With two panelists the consensus for each is the other one, so both agree by one correlation (#513).

    It is the correlation of their means once each attribute is centred.
    """
    panel = _two_panelist_panel()
    own = panel.pivot_table(index=["product", "attribute"], columns="panelist_id", values="score")
    own = own - own.groupby("attribute").transform("mean")
    expected = own["P1"].corr(own["P2"])

    table = panel_scorecard(panel).table
    assert table.loc["P1", "agreement"] == pytest.approx(expected)
    assert table.loc["P2", "agreement"] == pytest.approx(expected)
    assert expected == pytest.approx(0.6665, abs=1e-4)


def test_agreement_of_a_reversed_and_a_guessing_panelist_on_attributes_at_unlike_levels():
    """P0 scores every product effect in reverse and P1 guesses: on the raw means they agreed by 0.61 and 0.93."""
    rng = np.random.default_rng(3)
    truth = rng.normal(0.0, 1.0, (6, 4))
    sign = {0: -1.0, 1: 0.0}
    rows = [
        {
            "panelist_id": f"P{pid}",
            "session": 1,
            "product": product,
            "attribute": attribute,
            "replicate": replicate,
            "score": [7.0, 2.0, 4.5, 1.0][attribute]
            + sign.get(pid, 1.0) * truth[product, attribute]
            + rng.normal(0.0, 0.5),
        }
        for pid in range(9)
        for product in range(6)
        for attribute in range(4)
        for replicate in (1, 2)
    ]
    card = panel_scorecard(pd.DataFrame(rows))
    assert card.table.loc["P0", "agreement"] < -0.8
    assert abs(card.table.loc["P1", "agreement"]) < 0.5
    assert card.flagged == ["P0", "P1"]
    assert (card.table["agreement"].iloc[2:] > 0.8).all()


def test_agreement_is_not_moved_by_a_panelist_who_missed_a_product():
    """Every panelist ranks the products alike without noise, so each agrees by 1, whoever is missing where."""
    level = {"P1": 0.0, "P2": 1.0, "P3": 2.0, "P4": 9.0}
    rows = [
        {"panelist_id": pid, "session": 1, "product": product, "attribute": "a", "replicate": 1, "score": start + step}
        for pid, start in level.items()
        for product, step in {"X": 0.0, "Y": 1.0, "Z": 3.0}.items()
        if (pid, product) != ("P4", "Z")
    ]
    table = panel_scorecard(pd.DataFrame(rows)).table
    np.testing.assert_allclose(table["agreement"].drop("P4"), 1.0, atol=1e-9)
    assert np.isnan(table.loc["P4", "agreement"])  # two products in one attribute always lie on a line


def test_agreement_on_an_unbalanced_panel_is_with_the_fitted_product_effects():
    """The consensus is the product effects of ``score ~ product + panelist`` on the other panelists' scores."""
    smf = pytest.importorskip("statsmodels.formula.api")
    panel = _panel(anomalous=None)
    panel = panel[panel["attribute"] == "A"]
    panel = panel[~((panel["panelist_id"] == "P2") & panel["product"].isin(["U", "V"]))]
    panel = panel[~((panel["panelist_id"] == "P5") & (panel["product"] == "Z"))]
    cells = panel.groupby(["panelist_id", "product"], as_index=False)["score"].mean()
    table = panel_scorecard(panel).table
    for pid, own in cells.groupby("panelist_id"):
        fit = smf.ols("score ~ C(product) + C(panelist_id)", data=cells[cells["panelist_id"] != pid]).fit()
        effects = [fit.params.get(f"C(product)[T.{product}]", 0.0) for product in own["product"]]
        assert table.loc[pid, "agreement"] == pytest.approx(np.corrcoef(own["score"], effects)[0, 1], abs=1e-9)


def test_agreement_has_no_consensus_from_panelists_who_scored_separate_products():
    """P1 and P2 scored other products than P3 and P4, so no mean over the panel compares the products."""
    rng = np.random.default_rng(0)
    rows = [
        {"panelist_id": pid, "session": 1, "product": product, "attribute": "a", "replicate": 1, "score": rng.normal()}
        for pid, products in {"P1": "XYZ", "P2": "XYZ", "P3": "UVW", "P4": "UVW", "P5": "XYZUVW"}.items()
        for product in products
    ]
    rows.append({**rows[0], "attribute": "b"})
    agreement = panel_scorecard(pd.DataFrame(rows)).table["agreement"]
    assert np.isnan(agreement["P5"])
    assert agreement.drop("P5").notna().all()


def test_a_panel_without_a_consensus_is_not_flagged_for_an_agreement_below_zero():
    """The products do not differ, so half the panelists agree by less than 0, which says nothing of them."""
    rng = np.random.default_rng(5)
    cards = [panel_scorecard(_random_panel(rng, replicates=1, attributes=4, informed=0.0)) for _ in range(20)]
    below = np.mean([card.table["agreement"] < 0 for card in cards])
    flagged = np.mean([len(card.flagged) / len(card.table) for card in cards])
    assert below > 0.4
    assert flagged < 0.15  # a panelist far below the others is still an outlier
    assert all("no consensus on the products" in card.notes["agreement"] for card in cards)


def test_scorecard_a_panel_of_one_has_no_agreement():
    """Nobody is left to agree with: NaN, where the panelist's own mean gave it 1.0 (#513)."""
    panel = _two_panelist_panel()
    alone = panel[panel["panelist_id"] == "P1"]
    assert np.isnan(panel_scorecard(alone).table.loc["P1", "agreement"])


def test_relative_outliers_need_four_panelists():
    """The ESD outlier test runs only from four panelists up: the same low value is ignored below that."""
    agreement = pd.Series([0.1, 0.9, 0.95, 0.92], index=["P1", "P2", "P3", "P4"])
    assert _low_tail_outliers(agreement) == {"P1"}
    assert _low_tail_outliers(agreement.iloc[:3]) == set()


def _three_session_panel() -> pd.DataFrame:
    """Return three panelists over three sessions: P1 drifts up a point per session, P2 is steady, P3 never varies."""
    rows = []
    for pid in ("P1", "P2", "P3"):
        for session in (1, 2, 3):
            for product, level in {"X": 2.0, "Y": 5.0, "Z": 8.0}.items():
                for attribute in ("sweet", "sour"):
                    score = {"P1": level + session, "P2": level, "P3": 5.0}[pid]
                    rows.append(
                        {
                            "panelist_id": pid,
                            "product": product,
                            "attribute": attribute,
                            "session": session,
                            "replicate": 1,
                            "score": score,
                        }
                    )
    return pd.DataFrame(rows)


def test_scorecard_drift_needs_sessions_with_different_means():
    """Drift correlates session order with the session means; a panelist whose means do not move has none."""
    card = panel_scorecard(_three_session_panel())
    table = card.table
    assert table.loc["P1", "drift"] == pytest.approx(1.0)
    assert np.isnan(table.loc["P2", "drift"])
    assert card.notes["drift"].startswith("drift is not computed for P2, P3: it needs three sessions")
    assert table.loc["P2", "agreement"] == pytest.approx(1.0)


def test_scale_shift_and_spread_are_of_all_the_scores_together():
    """So the levels of the attributes enter: half the scale barely shows, and an attribute left out looks like a shift.

    P0 separates the products half as much as the others do, on attributes that sit at 2 and 8.
    """
    products = {"a": -1.0, "b": 0.0, "c": 1.0}
    panel = pd.DataFrame(
        {"panelist_id": pid, "session": 1, "product": product, "attribute": attribute, "replicate": 1}
        | {"score": level + slope * effect}
        for pid, slope in (("P0", 0.5), ("P1", 1.0), ("P2", 1.0))
        for attribute, level in (("low", 2.0), ("high", 8.0))
        for product, effect in products.items()
    )
    table = panel_scorecard(panel).table
    scores = {pid: rows["score"].to_numpy() for pid, rows in panel.groupby("panelist_id")}
    everything = panel["score"].to_numpy()
    for pid, own in scores.items():
        assert table.loc[pid, "scale_shift"] == pytest.approx(own.mean() - everything.mean(), abs=1e-12)
        assert table.loc[pid, "scale_spread"] == pytest.approx(own.std(ddof=1) / everything.std(ddof=1))
    assert table.loc["P0", "scale_spread"] > 0.95
    beta = mixed_assessor_model(panel).scaling.groupby("panelist_id")["beta"].mean()
    assert beta["P0"] == pytest.approx(0.5 / (2.5 / 3))

    without_high = panel[~((panel["panelist_id"] == "P1") & (panel["attribute"] == "high"))]
    shift = panel_scorecard(without_high).table["scale_shift"]
    assert shift["P1"] == pytest.approx(2.0 - (3 * 2 + 2 * 8) / 5)


def test_repeatability_is_the_error_of_each_panelist_s_own_analysis_of_variance():
    """The root of its error mean square, in each attribute and pooled; nothing showed a noisy panelist."""
    rng = np.random.default_rng(3)
    noise = {"P0": 0.2, "P1": 0.2, "P2": 1.5, "P3": 0.2, "P4": 0.2}
    grid = pd.MultiIndex.from_product([noise, range(6), ["sweet", "sour"], range(3)])
    panel = grid.to_frame(index=False, name=["panelist_id", "product", "attribute", "replicate"]).assign(session=1)
    panel["score"] = 2.0 * panel["product"] + panel["panelist_id"].map(noise) * rng.normal(size=len(panel))
    panel = panel.drop(index=[0, 7])  # two scores missed: the products then have unequal numbers of repeats
    card = panel_scorecard(panel)
    for (pid, attribute), own in panel.groupby(["panelist_id", "attribute"]):
        groups = [each["score"].to_numpy() for _, each in own.groupby("product")]
        squares = sum(float(np.sum((group - group.mean()) ** 2)) for group in groups)
        assert card.repeatability.loc[pid, attribute] == pytest.approx(np.sqrt(squares / (len(own) - 6)))
    own = panel[panel["panelist_id"] == "P2"]
    squares = (own["score"] - own.groupby(["attribute", "product"])["score"].transform("mean")) ** 2
    assert card.table.loc["P2", "repeatability"] == pytest.approx(np.sqrt(squares.sum() / (len(own) - 12)))
    assert card.table["repeatability"].idxmax() == "P2"


def test_repeatability_needs_a_product_scored_twice():
    card = panel_scorecard(_random_panel(np.random.default_rng(1), replicates=1, attributes=3, informed=1.0))
    assert card.table["repeatability"].isna().all()
    assert card.repeatability.isna().all(axis=None)
    assert card.notes["repeatability"].endswith(
        "it needs a product that the panelist scored more than once in an attribute."
    )


def _high_scorer_missed_a_product() -> pd.DataFrame:
    """Return 6 panelists and 3 products that do not differ; P5 scores 6 higher, and missed product B."""
    rng = np.random.default_rng(2)
    rows = [
        {
            "panelist_id": f"P{who}",
            "product": product,
            "attribute": "sweet",
            "replicate": k,
            "session": 1,
            "score": score,
        }
        for who in range(6)
        for product in "ABC"
        for k, score in enumerate(3.0 + 6.0 * (who == 5) + rng.normal(0, 0.1, 2))
        if not (who == 5 and product == "B")
    ]
    return pd.DataFrame(rows)


def test_a_product_is_not_marked_down_because_a_high_scorer_missed_it():
    """Its plain mean is 1 lower than the others, and the product map and every relation read that as a difference."""
    panel = _high_scorer_missed_a_product()
    plain = panel.groupby("product")["score"].mean()
    assert plain["A"] - plain["B"] > 0.9
    table = sensory_analysis.aggregate_to_product(panel)["sweet"]
    np.testing.assert_allclose(table, 4.0, atol=0.15)
    means = product_means(panel).set_index("product")
    np.testing.assert_allclose(means["mean"], table, rtol=1e-12)
    own = panel[panel["product"] == "A"].groupby("panelist_id")["score"].mean()
    half = stats.t.ppf(0.975, 5) * own.std(ddof=1) / np.sqrt(6)
    assert means.loc["A", "ci_high"] - means.loc["A", "mean"] == pytest.approx(half)


def test_products_scored_by_separate_groups_keep_their_plain_means_with_a_warning():
    panel = _high_scorer_missed_a_product()
    panel = panel[(panel["panelist_id"] < "P3") == (panel["product"] == "A")]
    with pytest.warns(
        UserWarning, match=r"Separate groups of panelists scored the products in the attribute\(s\) \['sweet'\]"
    ):
        table = sensory_analysis.aggregate_to_product(panel)["sweet"]
    np.testing.assert_allclose(table, panel.groupby("product")["score"].mean())


def test_scorecard_a_panelist_who_never_varies_has_no_agreement_or_discrimination():
    """With zero spread there is no correlation with the panel and no product effect to measure."""
    flat = panel_scorecard(_three_session_panel()).table.loc["P3"]
    assert np.isnan(flat["agreement"])
    assert np.isnan(flat["discrimination"])
    assert flat["scale_spread"] == 0.0


def _drifting_panel(labels) -> pd.DataFrame:
    """Return two panelists over the sessions named: P1 rises 0.3 a session, with noise, and P2 does not."""
    rng = np.random.default_rng(12)
    rows = [
        {"panelist_id": pid, "session": label, "product": product, "attribute": "sweet", "replicate": 1, "score": score}
        for i, label in enumerate(labels)
        for product, level in {"X": 2.0, "Y": 5.0, "Z": 8.0}.items()
        for pid, score in (("P1", level + 0.3 * i + rng.normal(0, 0.1)), ("P2", level + rng.normal(0, 0.1)))
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=1)


DAYS = pd.date_range("2026-12-24", periods=12)


@pytest.mark.parametrize(
    "labels",
    [
        pytest.param([f"S{i}" for i in range(1, 13)], id="text-with-a-number"),
        pytest.param([str(i) for i in range(1, 13)], id="numbers-as-text"),
        pytest.param([f"{i:+d}" for i in range(-5, 7)], id="signed-numbers-as-text"),
        pytest.param([f"1.{i}" for i in range(1, 13)], id="point-one-to-point-twelve"),
        pytest.param([f"{i}.5" for i in range(1, 13)], id="whole-part-varies"),
        pytest.param([f"0.{i}" for i in range(1, 10)] + ["0.95", "0.96", "0.97"], id="decimals-and-parts-agree"),
        pytest.param([f"2026 week {i}" for i in range(1, 13)], id="one-number-varies"),
        pytest.param(list(DAYS), id="dates"),
        pytest.param([f"{day:%Y-%m-%d}" for day in DAYS], id="year-first-text"),
    ],
)
def test_drift_follows_the_sessions_in_time(labels):
    """The labels sorted as text, S1, S10, S11, S12, S2, gave a steady rise a drift near 0."""
    numbered = panel_scorecard(_drifting_panel(range(1, 13))).table["drift"]
    assert numbered["P1"] > 0.99
    np.testing.assert_allclose(panel_scorecard(_drifting_panel(labels)).table["drift"], numbered, atol=1e-12)


def test_drift_takes_numbers_in_a_text_column_at_their_value():
    """A column of dtype object that holds numbers and not text keeps their order, decimals included."""
    panel = _drifting_panel([0.5, 1.0, 1.5])
    expected = panel_scorecard(panel).table["drift"]
    panel["session"] = panel["session"].astype(object)
    np.testing.assert_allclose(panel_scorecard(panel).table["drift"], expected, atol=1e-12)


def test_drift_takes_the_order_of_an_ordered_categorical():
    names = ["morning", "noon", "evening"]
    panel = _drifting_panel(names)
    panel["session"] = pd.Categorical(panel["session"], categories=names, ordered=True)
    expected = panel_scorecard(_drifting_panel([1, 2, 3])).table["drift"]
    np.testing.assert_allclose(panel_scorecard(panel).table["drift"], expected, atol=1e-12)


@pytest.mark.parametrize(
    "labels",
    [
        pytest.param([1, 2], id="two-sessions"),
        pytest.param(["morning", "noon", "evening"], id="words"),
        pytest.param(["week 1", "week 2", "extra 3"], id="unlike-text"),
        pytest.param([f"{day:%d/%m/%Y}" for day in DAYS], id="day-first-text"),
        pytest.param(["28.1", "31.1", "3.2", "6.2", "9.2", "12.2"], id="day.month"),
        pytest.param(["0.5", "1.0", "1.5"], id="decimals-as-text"),
        pytest.param(["-3.5", "-2.5", "-1.5"], id="negative-decimals-as-text"),
        pytest.param(["0.25", "0.5", "0.75"], id="decimals-or-parts"),
        pytest.param(["0,25", "0,5", "0,75"], id="decimal-commas-or-parts"),
        pytest.param(["1.8", "1.9", "1.11"], id="parts-or-decimals"),
    ],
)
def test_drift_is_not_computed_without_three_sessions_in_a_known_order(labels):
    """Two sessions gave every panelist +1 or -1, and words were taken in alphabetical order."""
    card = panel_scorecard(_drifting_panel(labels))
    assert card.table["drift"].isna().all()
    assert card.notes["drift"].startswith("drift is not computed for every panelist")


def _product_table() -> pd.DataFrame:
    """Return the means of 12 products that differ in ``bitter`` and hardly at all in two attributes scored higher."""
    rng = np.random.default_rng(8)
    levels = {"sweet": (8.0, 0.05), "sour": (5.0, 0.05), "bitter": (1.5, 0.7)}
    return pd.DataFrame(
        {name: rng.normal(level, spread, 12) for name, (level, spread) in levels.items()},
        index=[f"T{i}" for i in range(12)],
    )


def test_product_map_shows_differences_between_products():
    """The map is the singular value decomposition of the centred means, and its main axis is ``bitter``.

    On the means as they stood, component 1 was the attributes' average levels: 0.84 on ``sweet``, 0.15 on ``bitter``.
    """
    table = _product_table()
    left, singular, right = np.linalg.svd((table - table.mean()).to_numpy(), full_matrices=False)
    result = sensory_analysis._pca_map(table)

    sign = np.sign(np.sum(right[:2].T * result["loadings"].to_numpy(), axis=0))
    np.testing.assert_allclose(result["loadings"].to_numpy(), right[:2].T * sign, atol=1e-6)
    np.testing.assert_allclose(result["scores"].to_numpy(), left[:, :2] * singular[:2] * sign, atol=1e-6)
    np.testing.assert_allclose(result["explained_variance"], (singular**2 / np.sum(singular**2))[:2], atol=1e-8)
    assert abs(result["loadings"].loc["bitter"].iloc[0]) > 0.99


def test_product_map_does_not_depend_on_the_level_of_an_attribute():
    """A large constant added to an attribute moves every product alike, so the map stays."""
    table = _product_table()
    raised = sensory_analysis._pca_map(table.assign(sweet=table["sweet"] + 50.0, bitter=table["bitter"] - 20.0))
    plain = sensory_analysis._pca_map(table)
    np.testing.assert_allclose(raised["scores"], plain["scores"], atol=1e-6)
    np.testing.assert_allclose(raised["loadings"], plain["loadings"], atol=1e-6)


def test_dropping_panelist_changes_means():
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    kept = analyze_descriptive(validated, drop_panelists=None, find_predictive=False)
    dropped = analyze_descriptive(validated, drop_panelists="auto", find_predictive=False)
    assert "P8" in dropped.dropped
    assert kept.product_means.shape == dropped.product_means.shape
    merged = kept.product_means.merge(dropped.product_means, on=["product", "attribute"], suffixes=("_keep", "_drop"))
    assert not np.allclose(merged["mean_keep"], merged["mean_drop"])


def test_analyze_descriptive_refuses_a_confidence_level_outside_0_1_before_the_analysis():
    """The level is checked first, not after the panel check and the relate step have run (#1132)."""
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    with pytest.raises(ValueError, match=r"^conf_level must lie in \(0, 1\); got 95\.$"):
        analyze_descriptive(validated, conf_level=95, find_predictive=False)


# ---------------------------------------------------------------------------
# Relate: designed (stub)
# ---------------------------------------------------------------------------


def test_several_scores_for_one_replicate_are_named():
    """Six rows entered again with other scores, and one pasted twice, as from an unmapped replicate column."""
    panel = _panel()
    assert not [w for w in validate_descriptive(panel, _obs(), mode="observational").warnings if "one score" in w]
    again = panel.iloc[:6].assign(score=lambda rows: rows["score"] + 3)
    unscored = panel.iloc[[10]].assign(score=np.nan)
    result = validate_descriptive(
        pd.concat([panel, again, panel.iloc[[7]], unscored], ignore_index=True), _obs(), mode="observational"
    )
    assert result.ok
    (message,) = [w for w in result.warnings if "one score" in w]
    assert message.startswith(
        "7 combination(s) of panelist_id, session, product, attribute, replicate have more than one score, and in 6 of"
    )
    assert "panelist_id 'P1', session '1', product 'U', attribute 'A', replicate '1'" in message


def test_the_same_replicate_number_in_two_sessions_is_no_repeat():
    panel = _panel()
    two_sessions = panel.assign(session=panel["replicate"], replicate=1)
    result = validate_descriptive(two_sessions, _obs(), mode="observational")
    assert not [w for w in result.warnings if "one score" in w]


def test_relate_designed_is_stub():
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        relate_designed(pd.DataFrame(), pd.DataFrame())


# ---------------------------------------------------------------------------
# Relate: observational
# ---------------------------------------------------------------------------


def test_the_mam_is_of_the_panel_before_correction_and_the_product_means_after_it():
    """The result holds both, and the tool's description says which is which."""
    panel = _panel()
    validated = validate_descriptive(panel, _obs(), mode="observational")
    result = analyze_descriptive(validated, drop_panelists=["P8"], find_predictive=False)
    pd.testing.assert_frame_equal(result.mam.ftests, mixed_assessor_model(panel).ftests)
    kept = panel[panel["panelist_id"] != "P8"].groupby(["product", "attribute"])["score"].mean()
    means = result.product_means.set_index(["product", "attribute"])["mean"]
    np.testing.assert_allclose(means, kept.loc[means.index], rtol=1e-12)
    spec = next(tool for tool in get_sensory_tool_specs() if tool["name"] == "sensory_analyze_descriptive")
    assert "'mam' and 'flagged' are of the panel as given" in spec["description"]


def test_relate_observational_finds_descriptor():
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    result = analyze_descriptive(validated, find_predictive=False)
    assoc = pd.DataFrame(result.relate["associations"])
    a_sodium = assoc[(assoc["attribute"] == "A") & (assoc["descriptor"] == "sodium")].iloc[0]
    a_fat = assoc[(assoc["attribute"] == "A") & (assoc["descriptor"] == "fat")].iloc[0]
    assert a_sodium["significant"]
    assert abs(a_sodium["r"]) > abs(a_fat["r"])
    assert {"descriptor", "vip"}.issubset(pd.DataFrame(result.relate["vip"]).columns)


def test_relate_observational_q_values_monotone():
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    result = analyze_descriptive(validated, find_predictive=False)
    assoc = pd.DataFrame(result.relate["associations"]).sort_values("p_value")
    assert np.all(np.diff(assoc["q_value"].to_numpy()) >= -1e-12)


def test_collinear_clusters_groups_correlated_descriptors():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(20)
    block = pd.DataFrame({"a": base, "b": base + 0.001 * rng.standard_normal(20), "c": rng.standard_normal(20)})
    clusters = _collinear_clusters(block, threshold=0.95)
    assert clusters["a"] == clusters["b"]  # near-identical columns group together
    assert clusters["c"] != clusters["a"]  # an independent column is its own cluster


def test_predictive_descriptor_gate_and_clusters():
    products = [f"P{i}" for i in range(9)]
    rng = np.random.default_rng(3)
    u = np.linspace(0.0, 1.0, 9) + rng.normal(0, 0.02, 9)
    agg = pd.DataFrame({"A": 2.0 * u + rng.normal(0, 0.05, 9), "B": rng.normal(0, 1, 9)}, index=products)
    cov = pd.DataFrame({"d1": u, "d2": u + 0.005 * rng.normal(0, 1, 9), "d3": rng.normal(0, 1, 9)}, index=products)
    disc = find_predictive_descriptors(agg, cov, n_components=1, n_permutations=49, random_state=0)

    # The collinear pair shares a cluster; the noise descriptor does not.
    assert disc["clusters"]["d1"] == disc["clusters"]["d2"] != disc["clusters"]["d3"]

    gate = pd.DataFrame(disc["per_attribute"]).set_index("attribute")
    assert bool(gate.loc["A", "predictable"])  # A is driven by d1/d2
    assert not bool(gate.loc["B", "predictable"])  # B is noise, not predictable

    desc = pd.DataFrame(disc["descriptors"])
    assert set(desc.columns) >= {"selectivity_ratio", "p_value", "p_value_fwer", "is_predictive"}
    # Nothing is flagged for the unpredictable attribute, and the noise
    # descriptor is never flagged.
    assert not desc[desc["attribute"] == "B"]["is_predictive"].any()
    assert not desc[desc["descriptor"] == "d3"]["is_predictive"].any()


def test_jackknife_correlation_edge_cases():
    """The jackknife helper's degenerate branches behave sensibly."""
    rng = np.random.default_rng(0)

    # Too few observations: the jackknife is undefined, so not robust.
    se, robust, n = _jackknife_correlation(np.arange(3.0), np.arange(3.0) + 1.0, 0.05)
    assert n == 3
    assert not robust
    assert np.isnan(se)

    # A smooth relationship supported across all points is robust.
    x = np.linspace(0.0, 1.0, 12)
    y = 2.0 * x + rng.normal(0, 0.05, 12)
    se, robust, n = _jackknife_correlation(x, y, 0.05)
    assert robust
    assert se > 0.0

    # A single-support spike collapses when its one point is removed: not robust.
    xs = np.zeros(12)
    xs[5] = 1.0
    ys = rng.normal(0, 1, 12)
    ys[5] += 5.0
    _, robust, _ = _jackknife_correlation(xs, ys, 0.05)
    assert not robust

    # A perfectly stable correlation (zero jackknife spread) is robust when non-zero.
    z = np.linspace(0.0, 1.0, 8)
    se, robust, _ = _jackknife_correlation(z, z, 0.05)
    assert se == 0.0
    assert robust


def test_jackknife_delete_two_demotes_two_support_spike():
    """Leave-one-out keeps a two-point spike; delete-two removes it, genuine survives."""
    rng = np.random.default_rng(0)
    n = 15
    # A predictor non-zero on exactly two products, both extreme on the response.
    xs = np.zeros(n)
    xs[13] = xs[14] = 1.0
    ys = rng.normal(0, 1, n)
    ys[13] += 6.0
    ys[14] += 6.0
    _, robust_d1, _ = _jackknife_correlation(xs, ys, 0.05, max_deletions=1)
    _, robust_d2, _ = _jackknife_correlation(xs, ys, 0.05, max_deletions=2)
    assert robust_d1  # leave-one-out is blind to a two-point effect
    assert not robust_d2  # removing both supporting points collapses it

    # A genuine broad driver survives both.
    xg = np.linspace(0.0, 1.0, n)
    yg = 2.0 * xg + rng.normal(0, 0.2, n)
    _, g1, _ = _jackknife_correlation(xg, yg, 0.05, max_deletions=1)
    _, g2, _ = _jackknife_correlation(xg, yg, 0.05, max_deletions=2)
    assert g1
    assert g2

    with pytest.raises(ValueError, match="max_deletions must be at least 1"):
        _jackknife_correlation(xg, yg, 0.05, max_deletions=0)


def test_jackknife_breakdown_demotes_via_nonsignificance_and_sign_flip():
    """Delete-two demotes through the non-significance and sign-flip paths, not only support removal."""
    # Moderate continuous correlation (no zeros, so no deletion makes a constant column):
    # robust to any single deletion, but removing the two most influential points drops
    # the remaining correlation below significance while keeping its sign.
    x = np.array([-1.1, -0.81, -0.78, -0.75, -0.73, -0.45, -0.25, 0.13, 0.27, 0.48, 0.84, 0.86])
    y = np.array([-1.69, -0.9, -2.43, -2.68, -0.21, -3.6, -0.55, 0.85, -1.41, -1.42, -0.45, 1.96])
    _, a1, _ = _jackknife_correlation(x, y, 0.05, max_deletions=1)
    _, a2, _ = _jackknife_correlation(x, y, 0.05, max_deletions=2)
    assert a1
    assert not a2

    # Two extreme points create a positive correlation; removing them leaves a negative
    # trend, so the effect reverses direction under a two-point deletion.
    xb = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21.0])
    yb = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 30, 31.0])
    _, b1, _ = _jackknife_correlation(xb, yb, 0.05, max_deletions=1)
    _, b2, _ = _jackknife_correlation(xb, yb, 0.05, max_deletions=2)
    assert b1
    assert not b2


@pytest.mark.slow
def test_relate_influence_deletions_two_demotes_two_support_spike():
    """`influence_deletions=2` demotes a two-product spike the default gate keeps."""
    n = len(LEVERAGE_PRODUCTS)
    rng = np.random.default_rng(3)
    genuine = np.linspace(0.2, 1.0, n)
    two_spike = np.zeros(n)
    two_spike[_SPIKE_INDEX] = two_spike[_SPIKE_INDEX + 1] = 1.0

    a_mean = 4.0 * genuine
    # Attribute C is flat except at the two products that carry the spike.
    c_mean = np.zeros(n)
    c_mean[_SPIKE_INDEX] = c_mean[_SPIKE_INDEX + 1] = 5.0
    rows = []
    for pid in [f"J{i}" for i in range(6)]:
        bias = rng.normal(0.0, 0.2)
        for j, prod in enumerate(LEVERAGE_PRODUCTS):
            for rep in (1, 2):
                rows.append(
                    {
                        "panelist_id": pid,
                        "session": 1,
                        "product": prod,
                        "attribute": "A",
                        "replicate": rep,
                        "score": 5.0 + a_mean[j] + bias + rng.normal(0, 0.15),
                    }
                )
                rows.append(
                    {
                        "panelist_id": pid,
                        "session": 1,
                        "product": prod,
                        "attribute": "C",
                        "replicate": rep,
                        "score": 5.0 + c_mean[j] + bias + rng.normal(0, 0.15),
                    }
                )
    panel = pd.DataFrame(rows)
    cov = pd.DataFrame({"product": LEVERAGE_PRODUCTS, "genuine": genuine, "two_spike": two_spike})
    validated = validate_descriptive(panel, cov, mode="observational")

    def spike_robust(deletions: int) -> bool:
        result = analyze_descriptive(validated, find_predictive=False, influence_deletions=deletions)
        assoc = pd.DataFrame(result.relate["associations"])
        row = assoc[(assoc["attribute"] == "C") & (assoc["descriptor"] == "two_spike")].iloc[0]
        return bool(row["influence_robust"])

    assert spike_robust(1)  # default leave-one-out keeps the two-support spike
    assert not spike_robust(2)  # delete-two demotes it


def test_relate_marginal_demotes_single_support_spike():
    """A single high-leverage observation must not create a significant association.

    The ``spike`` descriptor is non-zero on exactly one product, which is also a
    large outlier on attribute C, so its in-sample Pearson correlation is strong and
    would pass a bare FDR gate. The leave-one-out jackknife demotes it (removing that
    one product collapses the correlation), while the genuine multi-product driver on
    attribute A survives.
    """
    panel, cov = _leverage_case()
    validated = validate_descriptive(panel, cov, mode="observational")
    result = analyze_descriptive(validated, find_predictive=False)
    assoc = pd.DataFrame(result.relate["associations"])

    # New influence-robustness fields are surfaced per association.
    assert {"jackknife_se", "influence_robust", "n_supporting"}.issubset(assoc.columns)

    spike_c = assoc[(assoc["attribute"] == "C") & (assoc["descriptor"] == "spike")].iloc[0]
    genuine_a = assoc[(assoc["attribute"] == "A") & (assoc["descriptor"] == "genuine")].iloc[0]

    # The spike correlates strongly in-sample yet rests on one product: not robust,
    # so not significant, even though its raw p-value is tiny.
    assert abs(spike_c["r"]) > 0.8
    assert spike_c["p_value"] < 0.05
    assert not spike_c["influence_robust"]
    assert not spike_c["significant"]

    # The genuine driver is supported across all products: robust and significant.
    assert genuine_a["influence_robust"]
    assert genuine_a["significant"]


def test_predictive_search_demotes_single_support_spike():
    """The predictive-descriptor search must also demote a single-support spike."""
    n = len(LEVERAGE_PRODUCTS)
    rng = np.random.default_rng(2)
    genuine = np.linspace(0.0, 1.0, n)
    spike = np.zeros(n)
    spike[_SPIKE_INDEX] = 1.0
    agg = pd.DataFrame(
        {
            "A": 4.0 * genuine + rng.normal(0, 0.1, n),
            "C": np.where(np.arange(n) == _SPIKE_INDEX, 5.0, 0.0) + rng.normal(0, 0.1, n),
        },
        index=LEVERAGE_PRODUCTS,
    )
    cov = pd.DataFrame({"genuine": genuine, "spike": spike, "noise": rng.normal(0, 1, n)}, index=LEVERAGE_PRODUCTS)
    disc = find_predictive_descriptors(agg, cov, n_components=1, n_permutations=99, random_state=0)
    desc = pd.DataFrame(disc["descriptors"])

    assert "jackknife_significant" in desc.columns
    # The spike's predictive weight rests on one product, so its jackknife interval
    # spans zero and it is never confirmed.
    spike_rows = desc[desc["descriptor"] == "spike"]
    assert not spike_rows["jackknife_significant"].any()
    assert not spike_rows["is_predictive"].any()
    # The genuine driver stays jackknife-stable on the attribute it drives, so the
    # jackknife gate demotes the single-support spike without over-pruning a real
    # driver's predictive coefficient.
    genuine_a = desc[(desc["descriptor"] == "genuine") & (desc["attribute"] == "A")].iloc[0]
    assert genuine_a["jackknife_significant"]


def test_predictive_search_small_sample_skips_jackknife_gate():
    """With too few products the LOO gate is skipped, so nothing is confirmed.

    Below the cross-validation floor the per-coefficient jackknife cannot be run, so
    ``jackknife_significant`` defaults to ``False`` and no descriptor is confirmed.
    """
    products = [f"P{i}" for i in range(4)]
    rng = np.random.default_rng(0)
    u = np.linspace(0.0, 1.0, 4)
    agg = pd.DataFrame({"A": 2.0 * u + rng.normal(0, 0.05, 4)}, index=products)
    cov = pd.DataFrame({"d1": u, "d2": rng.normal(0, 1, 4)}, index=products)

    disc = find_predictive_descriptors(agg, cov, n_components=1, n_permutations=19, random_state=0)
    desc = pd.DataFrame(disc["descriptors"])
    assert not desc["jackknife_significant"].any()
    assert not desc["is_predictive"].any()


def _null_case(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Product-mean table + covariates with two genuine drivers and six noise columns."""
    rng = np.random.default_rng(seed)
    n = 20
    products = [f"P{i}" for i in range(n)]
    driver1 = np.linspace(0.0, 1.0, n) + rng.normal(0, 0.03, n)
    driver2 = rng.normal(0, 1, n)
    cov = pd.DataFrame(
        {"driver1": driver1, "driver2": driver2, **{f"noise{j}": rng.normal(0, 1, n) for j in range(6)}},
        index=products,
    )
    cov.index.name = "product"
    agg = pd.DataFrame(
        {"A": 3.0 * driver1 + rng.normal(0, 0.2, n), "B": 2.0 * driver2 + rng.normal(0, 0.2, n)},
        index=products,
    )
    return agg, cov


def test_find_predictive_draws_nothing_for_its_cross_validation_and_scales_in_each_fold():
    """Q-squared is that of leaving out one product at a time, each fold with its own mean and scale, for any seed."""
    agg, cov = _null_case()
    y, x = agg["A"].to_numpy(), cov.to_numpy()
    press = 0.0
    for i in range(len(y)):
        kept = np.arange(len(y)) != i
        center, scale = x[kept].mean(axis=0), x[kept].std(axis=0, ddof=1)
        block, response = (x[kept] - center) / scale, y[kept] - y[kept].mean()
        weights = block.T @ response
        weights /= np.linalg.norm(weights)
        scores = block @ weights
        predicted = y[kept].mean() + (x[i] - center) / scale @ weights * (response @ scores) / (scores @ scores)
        press += (y[i] - predicted) ** 2
    q_squared = 1 - press / np.sum((y - y.mean()) ** 2)
    for seed in (0, 1):
        found = find_predictive_descriptors(agg, cov, n_components=1, n_permutations=1, random_state=seed)
        assert found["per_attribute"][0]["q2_cv"] == pytest.approx(q_squared, rel=1e-6)


@pytest.mark.slow
def test_permutation_null_flags_drivers_over_noise():
    """Genuine drivers clear the permuted-column null; noise columns fall below them."""
    agg, cov = _null_case()
    result = permutation_column_null(agg, cov, n_iter=12, min_knockoffs=7, random_state=0)
    assert result["ok"]
    assert result["n_descriptors"] == 8
    assert result["n_knockoffs"] == 7
    by_name = {r["descriptor"]: r for r in result["descriptors"]}

    for driver in ("driver1", "driver2"):
        assert by_name[driver]["vip_exceeds_null"]
        assert by_name[driver]["cv_beta_exceeds_null"]

    # Every noise column scores below both drivers on VIP (robust to platform jitter near
    # the threshold), and no noise column clears the beta null.
    min_driver_vip = min(by_name["driver1"]["vip"], by_name["driver2"]["vip"])
    for j in range(6):
        noise = by_name[f"noise{j}"]
        assert noise["vip"] < min_driver_vip
        assert not noise["cv_beta_exceeds_null"]


@pytest.mark.slow
def test_permutation_null_ignore_drops_columns():
    """`ignore` removes named descriptors from the fit and the output."""
    agg, cov = _null_case()
    result = permutation_column_null(agg, cov, ignore=["noise0", "noise1"], n_iter=5, random_state=0)
    names = [r["descriptor"] for r in result["descriptors"]]
    assert result["n_descriptors"] == 6
    assert result["ignored"] == ["noise0", "noise1"]
    assert "noise0" not in names
    assert "noise1" not in names


def test_permuted_columns_keep_the_values_of_a_descriptor_and_not_its_correlations():
    """So they are no knockoffs: a proxy follows its driver at 0.99, and no shuffled copy follows either."""
    rng = np.random.default_rng(0)
    driver = rng.normal(size=400)
    block = pd.DataFrame({"driver": driver, "proxy": driver + 0.1 * rng.normal(size=400)})
    assert block.corr().loc["driver", "proxy"] > 0.99
    permuted = _permuted_columns(block, 20, rng)
    sources = [np.sort(block[name]) for name in block]
    for name in permuted:
        values = np.sort(permuted[name])
        assert any(np.array_equal(values, source) for source in sources)
        # Four standard errors of the correlation of 400 unrelated pairs.
        assert abs(np.corrcoef(permuted[name], driver)[0, 1]) < 4 / np.sqrt(400)


def test_permutation_null_unknown_ignore_name_raises():
    """A descriptor name that is not in the block fails loudly rather than silently."""
    agg, cov = _null_case()
    with pytest.raises(ValueError, match="not in the covariate block"):
        permutation_column_null(agg, cov, ignore=["not_a_real_column"], n_iter=2)


@pytest.mark.slow
def test_permutation_null_is_deterministic():
    """The same seed gives identical thresholds and flags."""
    agg, cov = _null_case()
    first = permutation_column_null(agg, cov, n_iter=5, random_state=1)
    second = permutation_column_null(agg, cov, n_iter=5, random_state=1)
    assert first["descriptors"] == second["descriptors"]


def test_permutation_null_validates_parameters():
    """Out-of-range fraction / quantile / counts are rejected."""
    agg, cov = _null_case()
    with pytest.raises(ValueError, match="fraction must be positive"):
        permutation_column_null(agg, cov, fraction=0.0, n_iter=2)
    with pytest.raises(ValueError, match="quantile must be in"):
        permutation_column_null(agg, cov, quantile=1.5, n_iter=2)
    with pytest.raises(ValueError, match="at least 1"):
        permutation_column_null(agg, cov, min_knockoffs=0, n_iter=2)


@pytest.mark.slow
def test_permutation_null_max_knockoffs_caps_the_count():
    """`max_knockoffs` bounds the number of permuted columns even when the fraction is larger."""
    agg, cov = _null_case()
    result = permutation_column_null(agg, cov, fraction=0.9, max_knockoffs=3, n_iter=3, random_state=0)
    assert result["n_knockoffs"] == 3


def test_permutation_null_too_few_descriptors_returns_not_ok():
    """Fewer than two descriptors after ignoring cannot form a null."""
    agg, cov = _null_case()
    keep_two = cov[["driver1", "driver2"]]
    result = permutation_column_null(agg, keep_two, ignore=["driver2"], n_iter=2)
    assert not result["ok"]
    assert "at least 2 descriptors" in result["reason"]


def test_permutation_null_degenerate_block_returns_not_ok():
    """A no-variance descriptor block degrades gracefully instead of crashing."""
    products = [f"P{i}" for i in range(8)]
    cov = pd.DataFrame({"c1": np.ones(8), "c2": np.full(8, 2.0), "c3": np.full(8, 3.0)}, index=products)
    agg = pd.DataFrame({"A": np.arange(8.0)}, index=products)
    result = permutation_column_null(agg, cov, n_iter=3, min_knockoffs=2, random_state=0)
    assert not result["ok"]
    assert "singular" in result["reason"]


def test_relate_observational_requires_numeric_descriptors():
    obs = pd.DataFrame({"product": PRODUCTS, "grade": list("AABBCCA")})
    result = validate_descriptive(_panel(), obs, mode="observational")
    assert not result.ok
    assert any("must be numeric" in e for e in result.errors)


def test_analyze_refuses_unvalidated():
    bad = validate_descriptive(_panel().drop(columns=["score"]), _obs(), mode="observational")
    with pytest.raises(ValueError, match="requires a validated dataset"):
        analyze_descriptive(bad)


def test_analyze_drops_the_panelists_it_is_given():
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    result = analyze_descriptive(validated, drop_panelists=["P8", "P3"], find_predictive=False)
    assert result.dropped == ["P8", "P3"]


def test_analyze_a_designed_result_reaches_the_designed_relate():
    """A hand-built designed-mode result is routed to the designed relate, which is not implemented yet."""
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    designed = sensory.ValidationResult(
        ok=True, mode="designed", normalized_df=validated.normalized_df, covariates=validated.covariates
    )
    with pytest.raises(NotImplementedError, match=r"^Designed \(DoE/OMARS\) relate is not implemented yet"):
        analyze_descriptive(designed, find_predictive=False)


def test_relate_skips_a_descriptor_with_no_spread():
    """A constant descriptor cannot correlate with anything, so it gets no association row."""
    validated = validate_descriptive(_panel(), _obs(), mode="observational")
    agg = sensory_analysis.aggregate_to_product(validated.normalized_df)
    out = relate_observational(agg, validated.covariates.assign(flat=1.0), find_predictive=False)
    assert {row["descriptor"] for row in out["associations"]} == {"sodium", "fat"}


def test_product_mean_from_one_score_has_no_interval():
    means = product_means(_panel().iloc[[0]])
    assert means[["mean", "ci_low", "ci_high"]].iloc[0].isna().tolist() == [False, True, True]


def test_attach_fdr_to_no_records_is_a_no_op():
    assert _attach_fdr([], alpha=0.05) == []


class _SingularPLS:
    """A PLS stand-in whose fit fails like a near-collinear block does, above ``max_ok`` components."""

    max_ok = 0

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components

    def fit(self, *_data: pd.DataFrame) -> _SingularPLS:
        if self.n_components > self.max_ok:
            raise np.linalg.LinAlgError("singular deflation")
        return self


@pytest.mark.parametrize(
    ("max_ok", "expected_components"),
    [pytest.param(1, 1, id="steps-down-to-one-component"), pytest.param(0, 0, id="gives-up-below-one")],
)
def test_fit_pls_safe_steps_the_components_down(monkeypatch, max_ok, expected_components):
    """A singular fit is retried with one fewer component; when even one fails there is no model."""
    monkeypatch.setattr(_SingularPLS, "max_ok", max_ok)
    monkeypatch.setattr(sensory_analysis, "PLS", _SingularPLS)
    model, used = _fit_pls_safe(pd.DataFrame({"x": [1.0, 2.0]}), pd.DataFrame({"y": [1.0, 2.0]}), 3)
    assert used == expected_components
    assert (model is None) == (expected_components == 0)


def test_fit_pls_safe_gives_no_model_for_an_attribute_no_descriptor_explains():
    """An attribute uncorrelated with every descriptor has no component; PLS refuses it, and there is no model (#1144).

    In a 2^3 design the interaction ab is orthogonal to a, b and c. PLS raised a LinAlgError there,
    which this caught; it now raises NotEnoughVarianceError, which it catches too.
    """
    x = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=["a", "b", "c"])
    assert _fit_pls_safe(x, (x["a"] * x["b"]).to_frame("y"), 2) == (None, 0)


def _predictive_case() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Twelve products whose attribute A is driven by descriptor d1; d2 is noise."""
    rng = np.random.default_rng(0)
    n = 12
    lat = rng.normal(size=n)
    index = [f"p{i}" for i in range(n)]
    agg = pd.DataFrame({"A": 3 * lat + rng.normal(scale=0.3, size=n)}, index=index)
    cov = pd.DataFrame({"d1": lat + rng.normal(scale=0.2, size=n), "d2": rng.normal(size=n)}, index=index)
    return agg, cov


def test_find_predictive_with_no_fittable_model_flags_nothing(monkeypatch):
    """When no PLS can be fitted, every descriptor gets a zero selectivity ratio and a p-value of one."""
    monkeypatch.setattr(sensory_analysis, "PLS", _SingularPLS)
    disc = find_predictive_descriptors(*_predictive_case(), n_components=1, n_permutations=9)
    (gate,) = disc["per_attribute"]
    assert gate["n_components_cv"] == 0
    assert not gate["predictable"]
    desc = pd.DataFrame(disc["descriptors"])
    assert (desc["selectivity_ratio"] == 0.0).all()
    assert (desc[["p_value", "p_value_fwer"]] == 1.0).all(axis=None)
    assert not desc["is_predictive"].any()


def test_find_predictive_gives_a_lone_descriptor_an_infinite_ratio_that_no_permutation_beats():
    """A lone descriptor is its own TP score, so it has no residual: its ratio is inf, in every permutation too.

    Every permuted ratio ties the observed one, so both p-values are one, as they were when the ratio was 0.
    """
    agg, cov = _predictive_case()
    disc = find_predictive_descriptors(agg, cov[["d1"]], n_components=1, n_permutations=9)
    assert disc["per_attribute"][0]["predictable"]
    (record,) = disc["descriptors"]
    assert record["selectivity_ratio"] == np.inf
    assert record["p_value"] == record["p_value_fwer"] == 1.0


def test_find_predictive_ranks_descriptors_with_a_missing_value():
    """One missing descriptor value made every selectivity ratio 0, with no warning (#1114); the driver now leads."""
    agg, cov = _predictive_case()
    cov.iloc[4, 1] = np.nan
    disc = find_predictive_descriptors(agg, cov, n_components=1, n_permutations=9)
    driver, noise = pd.DataFrame(disc["descriptors"])["selectivity_ratio"]
    assert driver > 1.0 > noise > 0.0


def test_find_predictive_ignores_permutations_it_cannot_fit(monkeypatch):
    """A permuted response whose fit fails adds nothing to the null; with none left, every p-value is one."""
    real_fit = sensory_analysis._fit_pls_safe
    calls: list[int] = []

    def only_the_first_fit(x, y, n_components):
        calls.append(n_components)
        return real_fit(x, y, n_components) if len(calls) == 1 else (None, 0)

    monkeypatch.setattr(sensory_analysis, "_fit_pls_safe", only_the_first_fit)
    disc = find_predictive_descriptors(*_predictive_case(), n_components=1, n_permutations=9)
    assert disc["per_attribute"][0]["predictable"]
    assert len(calls) == 1 + 9
    desc = pd.DataFrame(disc["descriptors"])
    assert (desc[["p_value", "p_value_fwer"]] == 1.0).all(axis=None)


# ---------------------------------------------------------------------------
# Mixed Assessor Model: scaling and alignment
# ---------------------------------------------------------------------------


def _scaling_panel(*, seed: int = 0, n_products: int = 8):
    """Panel where P0 compresses (beta<1), P1 expands (beta>1), P2 rates high."""
    rng = np.random.default_rng(seed)
    products = [f"prod{i}" for i in range(n_products)]
    effect = dict(zip(products, rng.normal(0, 2, n_products), strict=True))
    betas = {"P0": 0.4, "P1": 1.6}
    offsets = {"P2": 2.0}
    rows = []
    for pid in [f"P{i}" for i in range(8)]:
        slope = betas.get(pid, 1.0)
        off = offsets.get(pid, 0.0)
        for prod in products:
            for rep in (1, 2):
                rows.append(  # noqa: PERF401
                    {
                        "panelist_id": pid,
                        "session": 1,
                        "product": prod,
                        "attribute": "A",
                        "replicate": rep,
                        "score": 5 + off + slope * (2 * effect[prod]) + rng.normal(0, 0.25),
                    }
                )
    return pd.DataFrame(rows)


def test_mam_recovers_scaling_coefficients():
    mam = mixed_assessor_model(_scaling_panel())
    beta = mam.scaling.set_index("panelist_id")["beta"]
    assert beta["P0"] < 0.7  # compressor
    assert beta["P1"] > 1.3  # expander
    others = beta.drop(["P0", "P1"])
    assert (others.abs().sub(1).abs() < 0.3).all()  # the rest use the scale like the panel
    offset = mam.scaling.set_index("panelist_id")["offset"]
    assert offset["P2"] == max(offset)  # the high rater has the largest offset


def test_mam_ftest_more_powerful_than_classical():
    mam = mixed_assessor_model(_scaling_panel())
    row = mam.ftests.iloc[0]
    # Removing scaling heterogeneity shrinks the error term, so the MAM product
    # F-statistic exceeds the classical one.
    assert row["f_product_mam"] > row["f_product_classical"]


def test_align_harmonizes_all_panelists():
    panel = _scaling_panel()
    aligned = align_scores(panel, method="both")
    beta_after = mixed_assessor_model(aligned).scaling.set_index("panelist_id")["beta"]
    # After alignment everyone uses the scale like the panel (beta ~ 1).
    assert (beta_after.sub(1).abs() < 0.2).all()


def test_align_is_approximately_idempotent():
    # A second alignment barely moves the scores: the first pass already brought
    # every panelist's scaling to ~1, so re-aligning applies only a tiny residual.
    panel = _scaling_panel()
    once = align_scores(panel, method="both")
    twice = align_scores(once, method="both")
    merged = once.merge(
        twice, on=["panelist_id", "product", "attribute", "replicate", "session"], suffixes=("_1", "_2")
    )
    assert np.allclose(merged["score_1"], merged["score_2"], atol=0.05)


def test_align_invalid_method_raises():
    with pytest.raises(ValueError, match="method must be"):
        align_scores(_scaling_panel(), method="nonsense")


def test_align_location_recentres_without_rescaling():
    """The location lever moves every panelist to the grand mean and leaves the compressor compressed."""
    scaling = mixed_assessor_model(align_scores(_scaling_panel(), method="location")).scaling
    scaling = scaling.set_index("panelist_id")
    assert scaling["offset"].abs().max() < 1e-9
    assert scaling.loc["P0", "beta"] < 0.7


def test_align_divides_the_noise_of_a_panelist_by_its_scaling_coefficient():
    """The replicates of a panelist who uses 0.4 of the scale scatter 2.5 times as much after the alignment."""
    products, replicates = np.array([-3.0, -1.0, 1.0, 3.0]), np.array([-0.1, 0.1])
    # Slopes of 0.4, 1.0 and 1.6 average 1, so the panel's product means are the products themselves.
    panel = pd.DataFrame(
        {"panelist_id": f"P{slope}", "product": f"p{j}", "attribute": "A", "score": 5 + slope * product + noise}
        for slope in (0.4, 1.0, 1.6)
        for j, product in enumerate(products)
        for noise in replicates
    )

    def scatter(scores: pd.DataFrame) -> pd.Series:
        return scores.groupby(["panelist_id", "product"])["score"].std().groupby("panelist_id").mean()

    ratio = scatter(align_scores(panel)) / scatter(panel)
    np.testing.assert_allclose(ratio[["P0.4", "P1.0", "P1.6"]], [2.5, 1.0, 0.625], rtol=1e-9)


def test_align_scale_rescales_without_recentring():
    """The scale lever brings every slope to about one and leaves the high rater high."""
    scaling = mixed_assessor_model(align_scores(_scaling_panel(), method="scale")).scaling
    scaling = scaling.set_index("panelist_id")
    assert (scaling["beta"].sub(1).abs() < 0.2).all()
    assert scaling["offset"].idxmax() == "P2"


def test_align_with_the_repeated_median_slope_also_harmonises():
    """``robust=True`` estimates each slope by repeated medians; the aligned panel still has slopes near one."""
    aligned = align_scores(_scaling_panel(), method="both", robust=True)
    beta_after = mixed_assessor_model(aligned).scaling.set_index("panelist_id")["beta"]
    assert (beta_after.sub(1).abs() < 0.2).all()


def _cell_panel(scores: dict[str, list[float]]) -> pd.DataFrame:
    """Return a one-attribute panel from each panelist's list of product scores."""
    rows = [
        {"panelist_id": pid, "session": 1, "product": f"prod{j}", "attribute": "A", "replicate": 1, "score": score}
        for pid, row in scores.items()
        for j, score in enumerate(row)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("scores", "classical_defined"),
    [
        pytest.param({"P1": [4.0, 4.0, 4.0], "P2": [6.0, 6.0, 6.0]}, False, id="no-product-effect"),
        pytest.param({"P1": [3.0, 5.0], "P2": [4.0, 7.0], "P3": [2.0, 6.5]}, True, id="two-products"),
    ],
)
def test_mam_f_test_is_undefined_without_disagreement_to_test_against(scores, classical_defined):
    """With no product effect there is nothing to scale against, and with two products no disagreement df."""
    mam = mixed_assessor_model(_cell_panel(scores))
    ftest = mam.ftests.iloc[0]
    assert np.isnan(ftest["f_product_mam"])
    assert np.isnan(ftest["p_product_mam"])
    assert np.isfinite(ftest["f_product_classical"]) == classical_defined
    if not classical_defined:
        assert (mam.scaling["beta"] == 1.0).all()
    # The row says why each NaN F-test is NaN, and names only the tests that are (#1099).
    assert "MAM F-test" in ftest["note"]
    assert ("classical F-test" in ftest["note"]) != classical_defined


@pytest.mark.parametrize(
    ("scores", "reason"),
    [
        pytest.param({"P1": [3.0], "P2": [4.0]}, "only one product", id="one-product"),
        pytest.param({"P1": [3.0, 5.0, 4.0]}, "interaction has no degrees of freedom", id="one-panelist"),
    ],
)
def test_mam_note_says_why_a_degenerate_panel_has_no_f_test(scores, reason):
    """A panel too small for an F-test gets NaN F-tests and a note naming the reason, not a blank (#1099)."""
    ftest = mixed_assessor_model(_cell_panel(scores)).ftests.iloc[0]
    assert np.isnan(ftest["f_product_classical"])
    assert reason in ftest["note"]


def test_mam_f_tests_are_nan_with_a_warning_when_a_cell_is_missing():
    """The closed-form sums of squares need every cell: NaN F-tests and a pointer to the REML fit (#513)."""
    panel = _scaling_panel()
    complete = mixed_assessor_model(panel).ftests.iloc[0]
    assert np.isfinite(complete["f_product_mam"])
    assert complete["note"] == ""

    one_missing = panel[~((panel["panelist_id"] == "P3") & (panel["product"] == "prod2"))]
    with pytest.warns(RuntimeWarning, match=r"\['A'\].*mixed_assessor_model_reml") as caught:
        mam = mixed_assessor_model(one_missing)
    ftest = mam.ftests.iloc[0]
    for column in ("f_product_mam", "p_product_mam", "f_product_classical", "p_product_classical"):
        assert np.isnan(ftest[column]), column
    assert np.isfinite(mam.scaling["beta"]).all()
    # The warning and the row both name the panelist and the product of the missing cell (#1099).
    cell = "panelist 'P3' did not score product(s) ['prod2']"
    assert cell in str(caught[0].message)
    assert cell in ftest["note"]
    assert "mixed_assessor_model_reml" in ftest["note"]


def test_mam_warning_names_the_missing_cells_of_each_attribute():
    """Attributes with the same missing cells are named together; a complete attribute keeps its F-tests."""
    panel = _scaling_panel()
    panel = pd.concat([panel, panel.assign(attribute="B"), panel.assign(attribute="C")], ignore_index=True)
    gone = ((panel["panelist_id"] == "P3") & (panel["product"] == "prod2") & panel["attribute"].isin(["A", "B"])) | (
        (panel["panelist_id"] == "P5") & panel["product"].isin(["prod0", "prod1"]) & (panel["attribute"] == "C")
    )
    with pytest.warns(RuntimeWarning) as caught:
        mam = mixed_assessor_model(panel[~gone])
    message = str(caught[0].message)
    assert "in attribute(s) ['A', 'B'], panelist 'P3' did not score product(s) ['prod2']" in message
    assert "in attribute(s) ['C'], panelist 'P5' did not score product(s) ['prod0', 'prod1']" in message
    notes = mam.ftests.set_index("attribute")["note"]
    assert "'P5'" in notes["C"]
    assert "'P5'" not in notes["A"]


def test_analyze_correction_align_changes_means_and_reports_mam():
    panel = _scaling_panel()
    obs = pd.DataFrame({"product": sorted(panel["product"].unique()), "d": range(panel["product"].nunique())})
    validated = validate_descriptive(panel, obs, mode="observational")
    none = analyze_descriptive(validated, correction="none", find_predictive=False)
    aligned = analyze_descriptive(validated, correction="align", find_predictive=False)
    assert aligned.correction == "align"
    assert not aligned.mam.scaling.empty
    merged = none.product_means.merge(aligned.product_means, on=["product", "attribute"], suffixes=("_none", "_align"))
    assert not np.allclose(merged["mean_none"], merged["mean_align"])


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------


def test_tool_panel_check_returns_scorecard_and_mam():
    import json

    from process_improve.tool_spec import execute_tool_call

    panel = _scaling_panel().to_dict(orient="records")
    out = execute_tool_call("sensory_panel_check", {"panel": panel, "align": True})
    json.dumps(out)  # must be JSON-serializable for the front end
    assert out["ok"]
    beta = {r["panelist_id"]: r["beta"] for r in out["mam"]["scaling"]}
    assert beta["P0"] < 0.7  # compressor recovered through the tool
    assert beta["P1"] > 1.3  # expander
    assert "aligned_panel" in out
    assert {"scorecard", "ftests"}.issubset({*out, *out["mam"]})


def test_tool_panel_check_says_which_cell_is_missing():
    """The tool's F-test row and its library warning name the missing cell; a direct call warns the same (#1099)."""
    from process_improve.sensory.tools import _PanelCheckInput, sensory_panel_check
    from process_improve.tool_spec import execute_tool_call

    panel = _scaling_panel()
    panel = panel[~((panel["panelist_id"] == "P3") & (panel["product"] == "prod2"))].to_dict(orient="records")
    out = execute_tool_call("sensory_panel_check", {"panel": panel})
    json.dumps(out)
    cell = "panelist 'P3' did not score product(s) ['prod2']"
    ftest = out["mam"]["ftests"][0]
    assert ftest["f_product_mam"] is None
    assert cell in ftest["note"]
    messages = [w["message"] for w in out["library_warnings"]]
    assert any(cell in m for m in messages)

    with pytest.warns(RuntimeWarning) as caught:
        direct = sensory_panel_check(_PanelCheckInput(panel=panel))
    assert [str(w.message) for w in caught] == messages
    assert direct["mam"]["ftests"][0]["note"] == ftest["note"]


def test_tool_panel_check_missing_columns():
    from process_improve.tool_spec import execute_tool_call

    out = execute_tool_call("sensory_panel_check", {"panel": [{"panelist_id": "P1", "score": 5}]})
    assert not out["ok"]
    assert any("missing required columns" in e for e in out["errors"])


def test_tool_panel_check_without_alignment_returns_no_aligned_panel():
    from process_improve.tool_spec import execute_tool_call

    out = execute_tool_call("sensory_panel_check", {"panel": _scaling_panel().to_dict(orient="records")})
    assert out["ok"]
    assert "aligned_panel" not in out


def test_tool_validate_descriptive_dispatch():
    """The validate tool returns the validation summary, with the same hash as the function."""
    from process_improve.tool_spec import execute_tool_call

    payload = {
        "panel": _panel().to_dict(orient="records"),
        "covariates": _obs().to_dict(orient="records"),
        "mode": "observational",
        "score_min": 0,
        "score_max": 10,
    }
    out = execute_tool_call("sensory_validate_descriptive", payload)
    assert out["ok"]
    assert out["mode"] == "observational"
    assert out["errors"] == []
    assert out["stats"]["n_products"] == len(PRODUCTS)
    assert out["content_hash"] == validate_descriptive(_panel(), _obs(), mode="observational").content_hash


def test_tool_analyze_stops_at_validation_errors():
    """Data that fails validation is reported as {ok: false, errors} before any analysis runs."""
    from process_improve.tool_spec import execute_tool_call

    payload = {
        "panel": _panel().drop(columns=["score"]).to_dict(orient="records"),
        "covariates": _obs().to_dict(orient="records"),
        "mode": "observational",
    }
    out = execute_tool_call("sensory_analyze_descriptive", payload)
    assert out["ok"] is False
    assert any("missing required columns" in e for e in out["errors"])
    assert set(out) == {"ok", "errors", "warnings"}


def test_tool_analyze_reports_an_infinite_selectivity_ratio_as_null():
    """JSON has no infinity, so the tool layer reports a descriptor with no residual as null, as it does NaN."""
    from process_improve.tool_spec import execute_tool_call

    payload = {
        "panel": _panel().to_dict(orient="records"),
        "covariates": _obs()[["product", "sodium"]].to_dict(orient="records"),
        "mode": "observational",
        "n_permutations": 9,
    }
    out = execute_tool_call("sensory_analyze_descriptive", payload)
    records = out["relate"]["predictive_descriptors"]["descriptors"]
    assert records
    assert all(record["selectivity_ratio"] is None for record in records)
    json.dumps(out, allow_nan=False)


def test_get_sensory_tool_specs_lists_every_sensory_tool():
    from process_improve.sensory.tools import get_sensory_tool_specs

    names = [spec["name"] for spec in get_sensory_tool_specs()]
    assert sorted(names) == [
        "sensory_analyze_descriptive",
        "sensory_panel_check",
        "sensory_reshape_to_long",
        "sensory_validate_descriptive",
    ]


def _wide_panel(*, seed: int = 0):
    """Wide-by-attribute table: rows = assessor x sample x rep, one column per attribute."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in ["P1", "P2", "P3"]:
        for prod in ["A", "B", "C"]:
            for rep in (1, 2):
                rows.append(  # noqa: PERF401
                    {
                        "Assessor": pid,
                        "Sample": prod,
                        "Rep": rep,
                        "Salty": rng.normal(5, 1),
                        "Bitter": rng.normal(3, 1),
                    }
                )
    return pd.DataFrame(rows)


def test_reshape_wide_to_long_roundtrip():
    wide = _wide_panel()
    long_df, checks = reshape_to_long(
        wide,
        layout="wide_by_attribute",
        mapping={"panelist_id": "Assessor", "product": "Sample", "replicate": "Rep"},
    )
    assert checks["ok"]
    assert list(long_df.columns) == list(DESCRIPTIVE_LONG_COLUMNS)
    assert long_df.shape[0] == 3 * 3 * 2 * 2  # panelists x products x reps x attributes
    # Grand mean preserved and rows in canonical sample-major order.
    assert checks["grand_mean_before"] == pytest.approx(checks["grand_mean_after"])
    canonical = long_df.sort_values(
        ["product", "attribute", "panelist_id", "session", "replicate"], kind="stable"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(long_df, canonical)


def test_reshape_wide_by_product_roundtrip():
    # One panelist x product matrix per attribute, stacked with an attribute label column.
    rng = np.random.default_rng(1)
    rows = []
    for attr in ("Salty", "Bitter"):
        for pid in ("P1", "P2", "P3"):
            for rep in (1, 2):
                rows.append(  # noqa: PERF401
                    {"Assessor": pid, "Attribute": attr, "Rep": rep, "A": rng.normal(5, 1), "B": rng.normal(4, 1)}
                )
    matrices = pd.DataFrame(rows)
    long_df, checks = reshape_to_long(
        matrices,
        layout="wide_by_product",
        mapping={"panelist_id": "Assessor", "attribute": "Attribute", "replicate": "Rep"},
    )
    assert checks["ok"]
    assert list(long_df.columns) == list(DESCRIPTIVE_LONG_COLUMNS)
    assert long_df.shape[0] == 2 * 3 * 2 * 2  # attributes x panelists x reps x products
    assert set(long_df["product"]) == {"A", "B"}
    assert set(long_df["attribute"]) == {"Salty", "Bitter"}
    assert checks["grand_mean_before"] == pytest.approx(checks["grand_mean_after"])


def test_reshape_defaults_session_and_replicate():
    wide = _wide_panel().drop(columns=["Rep"])
    long_df, _ = reshape_to_long(
        wide, layout="wide_by_attribute", mapping={"panelist_id": "Assessor", "product": "Sample"}
    )
    assert (long_df["session"] == 1).all()
    assert (long_df["replicate"] == 1).all()


def test_reshape_long_passthrough_is_canonical():
    panel = _panel(anomalous=None).rename(
        columns={"panelist_id": "who", "product": "sample", "attribute": "attr", "score": "value"}
    )
    long_df, checks = reshape_to_long(
        panel,
        layout="long",
        mapping={
            "panelist_id": "who",
            "product": "sample",
            "attribute": "attr",
            "score": "value",
            "session": "session",
            "replicate": "replicate",
        },
    )
    assert checks["ok"]
    assert set(long_df["attribute"]) == {"A", "B"}


def test_reshape_means_only_is_refused():
    with pytest.raises(ValueError, match="panelist"):
        reshape_to_long(
            pd.DataFrame({"Sample": ["A", "B"], "Salty": [5.0, 6.0]}),
            layout="wide_by_attribute",
            mapping={"product": "Sample", "attributes": ["Salty"]},
        )


@pytest.mark.parametrize(
    ("layout", "mapping", "message"),
    [
        pytest.param(
            "wide",
            {"panelist_id": "Assessor"},
            "layout must be 'long', 'wide_by_attribute', or 'wide_by_product', got 'wide'.",
            id="unknown-layout",
        ),
        pytest.param(
            "wide_by_attribute",
            {"panelist_id": "Who", "product": "Sample"},
            "mapping['panelist_id'] = 'Who' is not a column in the data.",
            id="panelist-column-absent",
        ),
        pytest.param(
            "long",
            {"panelist_id": "Assessor", "product": "Sample", "attribute": "Salty", "score": "value"},
            "mapping['score'] = 'value' is not a column in the data (required for long layout).",
            id="long-score-column-absent",
        ),
        pytest.param(
            "wide_by_product",
            {"panelist_id": "Assessor"},
            "mapping['attribute'] = None is required for wide_by_product layout.",
            id="wide-by-product-without-attribute",
        ),
        pytest.param(
            "wide_by_attribute",
            {"panelist_id": "Assessor", "product": "Sample", "attributes": []},
            "No attribute columns found for wide_by_attribute layout.",
            id="no-value-columns",
        ),
    ],
)
def test_reshape_rejects_a_mapping_it_cannot_follow(layout, mapping, message):
    """Each mapping error names the role and the column, before any reshaping is attempted."""
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        reshape_to_long(_wide_panel(), layout=layout, mapping=mapping)


def test_reshape_wide_keeps_a_mapped_session_column():
    """A session column named in the mapping is carried into the long table instead of the default of 1."""
    wide = _wide_panel().assign(Day=lambda frame: frame["Rep"] + 10)
    mapping = {"panelist_id": "Assessor", "product": "Sample", "replicate": "Rep", "session": "Day"}
    long_df, checks = reshape_to_long(wide, layout="wide_by_attribute", mapping=mapping)
    assert checks["ok"]
    assert sorted(long_df["session"].unique()) == [11, 12]


def test_reshape_missing_attribute_column_raises():
    with pytest.raises(ValueError, match="not in the data"):
        reshape_to_long(
            _wide_panel(),
            layout="wide_by_attribute",
            mapping={"panelist_id": "Assessor", "product": "Sample", "attributes": ["Salty", "Sweetness"]},
        )


# String hashes change with the interpreter's hash seed, which is what made the round-trip
# comparison pass or fail at random. Small integers hash to themselves, so a set of these two
# labels always iterates _FIRST then _SECOND, and both orders of a lost label are testable.
_FIRST, _SECOND = 0, 1


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        pytest.param({_FIRST: 5.0, _SECOND: 4.0}, {_SECOND: 4.0}, np.inf, id="lost-label-comes-first"),
        pytest.param({_FIRST: 5.0, _SECOND: 4.0}, {_FIRST: 5.0}, np.inf, id="lost-label-comes-last"),
        pytest.param({_SECOND: 4.0}, {_FIRST: 5.0, _SECOND: 4.0}, np.inf, id="invented-label-comes-first"),
        pytest.param({_FIRST: 5.0}, {_FIRST: 5.0, _SECOND: 4.0}, np.inf, id="invented-label-comes-last"),
        pytest.param({_FIRST: 5.0}, {_FIRST: np.nan}, np.inf, id="every-score-of-a-label-lost"),
        pytest.param({_FIRST: np.nan, _SECOND: 4.0}, {_FIRST: np.nan, _SECOND: 4.0}, 0.0, id="unscored-comes-first"),
        pytest.param({_FIRST: 5.0, _SECOND: np.nan}, {_FIRST: 5.0, _SECOND: np.nan}, 0.0, id="unscored-comes-last"),
        pytest.param({_FIRST: 5.0, _SECOND: 4.0}, {_FIRST: 5.5, _SECOND: 4.0}, 0.5, id="one-mean-changed"),
    ],
)
def test_round_trip_comparison_does_not_depend_on_label_order(before, after, expected):
    """A lost or invented label always fails the check; a label with no scores on either side never does."""
    assert _compare_maps(before, after) == expected


def test_the_round_trip_check_passes_swapped_columns():
    """Products read as attributes keep every score, so the check passes; only the labels show the mistake."""
    panel = _panel()
    mapping = {"panelist_id": "panelist_id", "product": "attribute", "attribute": "product", "score": "score"}
    long_df, checks = reshape_to_long(panel, layout="long", mapping=mapping)
    assert checks["ok"]
    assert set(long_df["product"]) == {"A", "B"}
    assert set(long_df["attribute"]) == set(PRODUCTS)
    # The texts an agent reads say so, and send it to the labels.
    spec = next(tool for tool in get_sensory_tool_specs() if tool["name"] == "sensory_reshape_to_long")
    assert "cannot tell whether the mapping is right" in spec["description"]
    assert "swapped roles" in get_recipe("sensory_intake").stages[1].directive


def _by_product_matrices() -> pd.DataFrame:
    """Wide-by-product table: one panelist x product matrix per attribute, stacked."""
    rng = np.random.default_rng(1)
    rows = [
        {"Assessor": pid, "Attribute": attr, "Rep": rep, "A": rng.normal(5, 1), "B": rng.normal(4, 1)}
        for attr in ("Salty", "Bitter")
        for pid in ("P1", "P2", "P3")
        for rep in (1, 2)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("layout", "column", "role"),
    [
        ("wide_by_attribute", "Assessor", "panelist id"),
        ("wide_by_attribute", "Sample", "product"),
        ("wide_by_product", "Attribute", "attribute"),
        ("long", "panelist_id", "panelist id"),
        ("long", "product", "product"),
    ],
)
def test_reshape_refuses_a_row_without_a_label(layout: str, column: str, role: str) -> None:
    """A row with no panelist, product or attribute label is refused, under pandas 2 and 3 alike.

    pandas 2 turned the missing label into the text 'nan', which the round-trip check caught
    for a panelist only; pandas 3 keeps it missing, and grouping hides it from the check.
    """
    if layout == "wide_by_attribute":
        data, mapping = _wide_panel(), {"panelist_id": "Assessor", "product": "Sample", "replicate": "Rep"}
    elif layout == "wide_by_product":
        data = _by_product_matrices()
        mapping = {"panelist_id": "Assessor", "attribute": "Attribute", "replicate": "Rep"}
    else:
        data = _panel(anomalous=None)
        mapping = {"panelist_id": "panelist_id", "product": "product", "attribute": "attribute", "score": "score"}
    data.loc[2, column] = np.nan
    with pytest.raises(ValueError, match=re.escape(f"1 row(s) have no {role} in column '{column}' (index [2])")):
        reshape_to_long(data, layout=layout, mapping=mapping)


def _with_stray_spaces(case: str) -> tuple[pd.DataFrame, str, dict]:
    """Return a panel whose labels carry stray spaces, with the layout and mapping that reshape it."""
    wide_mapping = {"panelist_id": "Assessor", "product": "Sample", "replicate": "Rep"}
    if case == "attribute-header":
        return _wide_panel().rename(columns={"Salty": "Salty "}), "wide_by_attribute", wide_mapping
    if case == "panelist-id":
        return _wide_panel().replace({"Assessor": {"P1": " P1"}}), "wide_by_attribute", wide_mapping
    long_panel = _panel(anomalous=None).replace({"attribute": {"A": "A "}})
    mapping = {name: name for name in ("panelist_id", "product", "attribute", "score", "session", "replicate")}
    return long_panel, "long", mapping


@pytest.mark.parametrize(
    ("case", "column", "label"),
    [
        ("attribute-header", "attribute", "Salty"),
        ("panelist-id", "panelist_id", "P1"),
        ("long-attribute-label", "attribute", "A"),
    ],
)
def test_reshape_strips_stray_spaces_from_labels(case, column, label):
    """Labels are written without surrounding spaces, and the round-trip check compares them that way too."""
    data, layout, mapping = _with_stray_spaces(case)
    long_df, checks = reshape_to_long(data, layout=layout, mapping=mapping)
    assert checks["ok"]
    assert label in set(long_df[column])
    assert not long_df[column].str.contains(" ").any()


@pytest.mark.parametrize("second_salty", [1.0, 5.0], ids=["equal-means", "different-means"])
def test_reshape_refuses_panelists_alike_but_for_spaces(second_salty):
    """'P1' and 'P1 ' are two labels: stripping merged them, silently when their means agree (#1003)."""
    data = pd.DataFrame(
        {
            "Assessor": ["P1", "P1 ", "P2", "P2"],
            "Sample": ["A", "B", "A", "B"],
            "Salty": [1.0, second_salty, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match=r"panelist labels 'P1' and 'P1 ' differ only in surrounding whitespace"):
        reshape_to_long(data, layout="wide_by_attribute", mapping={"panelist_id": "Assessor", "product": "Sample"})


@pytest.mark.parametrize(
    ("layout", "data", "message"),
    [
        (
            "wide_by_attribute",
            pd.DataFrame({"Assessor": ["P1", "P2"], "Sample": ["A", "A"], "Salty": [1.0, 2.0], "Salty ": [3.0, 4.0]}),
            "attribute labels 'Salty' and 'Salty '",
        ),
        (
            "long",
            pd.DataFrame(
                {"panelist_id": ["P1"] * 2, "product": ["A", " A"], "attribute": ["Salty"] * 2, "score": [1.0, 2.0]}
            ),
            "product labels 'A' and ' A'",
        ),
    ],
    ids=["attribute-headers", "long-products"],
)
def test_reshape_refuses_products_and_attributes_alike_but_for_spaces(layout, data, message):
    """A product or an attribute label is refused alike, in a header as in a long table's column."""
    mapping = {"panelist_id": "Assessor", "product": "Sample"} if layout == "wide_by_attribute" else {}
    mapping = mapping or {name: name for name in ("panelist_id", "product", "attribute", "score")}
    with pytest.raises(ValueError, match=re.escape(message)):
        reshape_to_long(data, layout=layout, mapping=mapping)


def test_validate_hash_is_order_independent():
    wide = _wide_panel()
    long_df, _ = reshape_to_long(
        wide, layout="wide_by_attribute", mapping={"panelist_id": "Assessor", "product": "Sample", "replicate": "Rep"}
    )
    cov = pd.DataFrame({"product": ["A", "B", "C"], "d": [1.0, 2.0, 3.0]})
    h1 = validate_descriptive(long_df, cov, mode="observational").content_hash
    shuffled = long_df.sample(frac=1, random_state=3).reset_index(drop=True)
    h2 = validate_descriptive(shuffled, cov, mode="observational").content_hash
    assert h1 == h2


def test_tool_reshape_to_long_dispatch():
    from process_improve.tool_spec import execute_tool_call

    wide = _wide_panel().to_dict(orient="records")
    out = execute_tool_call(
        "sensory_reshape_to_long",
        {
            "data": wide,
            "layout": "wide_by_attribute",
            "panelist_id": "Assessor",
            "product": "Sample",
            "replicate": "Rep",
        },
    )
    assert out["ok"]
    assert out["checks"]["ok"]
    assert len(out["long"]) == 36
    bad = execute_tool_call(
        "sensory_reshape_to_long",
        {"data": wide, "layout": "wide_by_attribute", "panelist_id": "Assessor", "product": "Missing"},
    )
    assert not bad["ok"]


def test_tool_analyze_exposes_correction_and_mam():
    from process_improve.tool_spec import execute_tool_call

    panel = _scaling_panel()
    products = sorted(panel["product"].unique())
    payload = {
        "panel": panel.to_dict(orient="records"),
        "covariates": [{"product": p, "d": i} for i, p in enumerate(products)],
        "mode": "observational",
        "correction": "align",
        "find_predictive": False,
    }
    out = execute_tool_call("sensory_analyze_descriptive", payload)
    assert out["ok"]
    assert out["correction"] == "align"
    ftest = out["mam"]["ftests"][0]
    assert ftest["f_product_mam"] > ftest["f_product_classical"]


def test_discriminate_observational_is_removed():
    """2.0.0 removed the alias; find_predictive_descriptors is the only name."""
    assert "discriminate_observational" not in sensory.__all__
    with pytest.raises(AttributeError):
        _ = sensory.discriminate_observational


def test_removed_descriptor_fields_are_absent():
    """2.0.0 removed q_value and discriminator_significant; p_value_fwer and is_predictive remain."""
    agg, cov = _predictive_case()
    record = find_predictive_descriptors(agg, cov, n_components=1, n_permutations=19, random_state=0)["descriptors"][0]
    assert {"p_value_fwer", "is_predictive"} <= set(record)
    assert {"q_value", "discriminator_significant"}.isdisjoint(record)


def test_discriminator_keyword_is_removed():
    """2.0.0 removed the discriminator= keyword and the relate["discriminator"] key."""
    agg, cov = _predictive_case()
    removed = {"discriminator": True}  # through a dict: static analysis rightly flags the bare keyword
    with pytest.raises(TypeError, match="discriminator"):
        relate_observational(agg, cov, n_components=1, **removed)
    result = relate_observational(agg, cov, n_components=1, n_permutations=19)
    assert "predictive_descriptors" in result
    assert "discriminator" not in result


def test_tool_rejects_the_removed_discriminator_field():
    """The tool schema forbids unknown keys, so the old field name now fails validation."""
    from process_improve.tool_safety import ToolInputInvalidError
    from process_improve.tool_spec import execute_tool_call

    payload = {
        "panel": _panel().to_dict(orient="records"),
        "covariates": _obs().to_dict(orient="records"),
        "mode": "observational",
        "discriminator": False,
    }
    with pytest.raises(ToolInputInvalidError, match="extra_forbidden"):
        execute_tool_call("sensory_analyze_descriptive", payload)


def test_permutation_column_null_is_still_exported():
    """It was proposed for deletion and deliberately kept: block-level screening.

    All three stated reasons for removing it failed on review - it answers a
    block-level question the per-attribute function does not, its knockoff band
    is not the VIP-exceedance count the library warns against, and a calibration
    experiment measured it conservative rather than anti-conservative.
    """
    from process_improve.sensory import permutation_column_null

    assert callable(permutation_column_null)
    assert "permutation_column_null" in sensory.__all__


def test_a_product_or_an_attribute_without_a_score_has_no_mean_and_stops_nothing():
    """Its mean is NaN in ``product_means``, and it is left out of the table of means; both raised a KeyError."""
    who, product, attribute = np.indices((4, 3, 2)).reshape(3, -1)
    panel = pd.DataFrame({"panelist_id": who, "product": product, "attribute": np.array(["A", "B"])[attribute]})
    panel["score"] = np.random.default_rng(1).normal(5, 1, 24)
    for lost in (panel["product"] == 2, panel["attribute"] == "B"):
        holed = panel.assign(score=panel["score"].mask(lost))
        found = sensory.product_means(holed)
        gone = (found["product"] == "2") if lost.sum() == 8 else (found["attribute"] == "B")
        assert found.loc[gone, "mean"].isna().all()
        assert found.loc[~gone, "mean"].notna().all()
        assert sensory.aggregate_to_product(holed).notna().all().all()
