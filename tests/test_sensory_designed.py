"""Tests for the designed-mode comparison module (:mod:`process_improve.sensory.designed`).

A single synthetic randomized-complete-block scenario drives most tests: seven
panelists score five formulations (one named ``Control``) at three aging
conditions (``REF``, ``RT``, ``HB``) on two attributes. On attribute ``A`` the
formulation ``T4`` is planted well above the four others (which are identical),
aging lowers every score, and a formulation-by-condition interaction is planted
so that ``T2`` collapses only under ``HB``. Attribute ``B`` carries no
formulation signal (a negative control). Panelist offsets make the block matter.
Because the truth is known, the ANOVA F-tests, Tukey groupings,
Dunnett-vs-control flags and letter display can each be checked against it.
"""

from __future__ import annotations

from functools import cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.stats import studentized_range
from statsmodels.api import OLS
from statsmodels.formula.api import ols
from statsmodels.stats.anova import AnovaRM, anova_lm

from process_improve.sensory import (
    ComparisonResult,
    aggregate_to_product,
    compare_products,
    dunnett_vs_control,
    factorial_anova,
    mixed_assessor_model,
    tukey_hsd,
)
from process_improve.sensory.designed import _compact_letter_display, adjusted_means
from tests._rates import assert_rate

PANELISTS = [f"P{i}" for i in range(7)]
FORMULATIONS = ["Control", "T1", "T2", "T3", "T4"]
CONDITIONS = ["REF", "RT", "HB"]
_FORM_EFFECT = {"Control": 0.0, "T1": 0.0, "T2": 0.0, "T3": 0.0, "T4": 3.0}
_COND_EFFECT = {"REF": 0.0, "RT": -0.5, "HB": -1.0}
_NOISE_SD = 0.35


def make_rcbd_panel(seed: int = 0) -> pd.DataFrame:
    """Return a descriptive-long panel with the planted effects described above."""
    rng = np.random.default_rng(seed)
    panelist_offset = {pid: rng.normal(0.0, 0.5) for pid in PANELISTS}
    rows: list[dict[str, object]] = []
    for pid in PANELISTS:
        for form in FORMULATIONS:
            for cond in CONDITIONS:
                interaction = -2.0 if (form == "T2" and cond == "HB") else 0.0
                mean_a = 5.0 + _FORM_EFFECT[form] + _COND_EFFECT[cond] + interaction + panelist_offset[pid]
                mean_b = 5.0 + _COND_EFFECT[cond] + panelist_offset[pid]  # no formulation signal
                for attribute, center in (("A", mean_a), ("B", mean_b)):
                    rows.append(
                        {
                            "panelist_id": pid,
                            "product": f"{form}-{cond}",
                            "formulation": form,
                            "condition": cond,
                            "attribute": attribute,
                            "replicate": 1,
                            "score": center + rng.normal(0.0, _NOISE_SD),
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_rcbd_panel(seed=0)


def test_factorial_anova_detects_planted_effects(panel: pd.DataFrame) -> None:
    table = factorial_anova(panel, factors=["formulation", "condition"])
    attr_a = table[table["attribute"] == "A"].set_index("source")
    # Every planted term is strongly significant on attribute A.
    assert attr_a.loc["formulation", "p_value"] < 1e-6
    assert attr_a.loc["condition", "p_value"] < 1e-3
    assert attr_a.loc["formulation:condition", "p_value"] < 1e-3
    assert attr_a.loc["panelist_id", "p_value"] < 1e-3
    # Degrees of freedom: 5 formulations, 3 conditions, 7 panelists.
    assert attr_a.loc["formulation", "df"] == pytest.approx(4.0)
    assert attr_a.loc["condition", "df"] == pytest.approx(2.0)
    assert attr_a.loc["formulation:condition", "df"] == pytest.approx(8.0)


def test_factorial_anova_null_attribute_has_no_formulation_effect(panel: pd.DataFrame) -> None:
    table = factorial_anova(panel, factors=["formulation", "condition"])
    attr_b = table[table["attribute"] == "B"].set_index("source")
    # Attribute B carries no formulation signal, so its effect should not be significant.
    assert attr_b.loc["formulation", "p_value"] > 0.05
    assert attr_b.loc["formulation:condition", "p_value"] > 0.05
    # Aging is still present on B.
    assert attr_b.loc["condition", "p_value"] < 1e-3


def _crossover_panel(seed: int = 4, conditions: tuple[str, str] = ("cold", "warm")) -> pd.DataFrame:
    """Return a balanced 3 x 2 panel whose condition effect changes sign between formulations, with no main effect."""
    rng = np.random.default_rng(seed)
    sign = {"F1": 1.0, "F2": -1.0, "F3": 0.0}
    return pd.DataFrame(
        {
            "panelist_id": pid,
            "formulation": form,
            "condition": cond,
            "attribute": "A",
            "score": 5.0 + sign[form] * (1 if cond == conditions[0] else -1) + rng.normal(0.0, 0.5),
        }
        for pid in PANELISTS
        for form in sign
        for cond in conditions
    )


def _level_sum_of_squares(panel: pd.DataFrame, factor: str) -> float:
    """Sum over the levels of n (level mean - grand mean)^2: a main effect on balanced data, by hand."""
    levels = panel.groupby(factor)["score"].agg(["size", "mean"])
    return float((levels["size"] * (levels["mean"] - panel["score"].mean()) ** 2).sum())


@pytest.mark.parametrize("interactions", [True, False])
def test_main_effect_rows_are_the_hand_sums_of_squares(interactions: bool) -> None:
    """On balanced data a main effect is the spread of its level means, with the interaction in the model or not.

    The rows tested each factor at the first level of the other: 18.06 against 0.25 for the condition here.
    """
    panel = _crossover_panel()
    table = factorial_anova(panel, factors=["formulation", "condition"], interactions=interactions).set_index("source")
    for factor in ("formulation", "condition", "panelist_id"):
        assert table.loc[factor, "sum_sq"] == pytest.approx(_level_sum_of_squares(panel, factor), rel=1e-9)
    assert table.loc["condition", "p_value"] > 0.05


def test_main_effects_do_not_depend_on_which_level_sorts_first() -> None:
    first = factorial_anova(_crossover_panel(), factors=["formulation", "condition"])
    renamed = factorial_anova(_crossover_panel(conditions=("warm", "cold")), factors=["formulation", "condition"])
    np.testing.assert_allclose(renamed["sum_sq"], first["sum_sq"], rtol=1e-9)


def _squares(panel: pd.DataFrame, model: str) -> tuple[float, int]:
    """Return the residual sum of squares and degrees of freedom of a model, from statsmodels."""
    fit = ols(f"score ~ {model}", data=panel).fit()
    return float(fit.ssr), int(fit.df_resid)


def test_unbalanced_anova_matches_statsmodels_with_sum_to_zero_contrasts() -> None:
    """Each row is the comparison of two fits, both with the disagreement of the panelists on the other terms."""
    panel = _crossover_panel().drop(index=[0, 7, 8, 20, 33])
    panel["Sum"] = 1.0
    table = factorial_anova(panel, factors=["formulation", "condition"]).set_index("source")
    crossed = "C(formulation, Sum) * C(condition, Sum) + C(panelist_id, Sum)"
    reference = anova_lm(ols(f"score ~ {crossed}", data=panel.drop(columns="Sum")).fit(), typ=3)
    assert table.loc["panelist_id", "sum_sq"] == pytest.approx(reference.loc["C(panelist_id, Sum)", "sum_sq"])

    model = "C(formulation) * C(condition) + C(panelist_id)"
    formulation, condition = "C(panelist_id):C(formulation)", "C(panelist_id):C(condition)"
    both = _squares(panel, f"{model} + {formulation} + {condition}")
    for term, beside in (("formulation", condition), ("condition", formulation)):
        without = _squares(panel, f"{model} + {beside}")
        error = (without[0] - both[0]) / (without[1] - both[1])
        assert table.loc[term, "error"] == f"{term}:panelist_id"
        assert table.loc[f"{term}:panelist_id", ["sum_sq", "df"]].tolist() == pytest.approx(
            [without[0] - both[0], without[1] - both[1]]
        )
        assert table.loc[term, "F"] == pytest.approx(table.loc[term, "mean_sq"] / error)
        # With the coefficients of the term held at zero, its interaction with the other factor stays in the model.
        fit = ols(f"score ~ {crossed} + {beside}", data=panel.drop(columns="Sum")).fit()
        names = [name for name in fit.params.index if name.startswith(f"C({term}, Sum)") and ":" not in name]
        exog = pd.DataFrame(fit.model.exog, columns=fit.model.exog_names)
        fewer = OLS(fit.model.endog, exog.drop(columns=names)).fit()
        assert table.loc[term, ["sum_sq", "df"]].tolist() == pytest.approx([fewer.ssr - fit.ssr, len(names)])
    additive = _squares(panel, f"C(formulation) + C(condition) + C(panelist_id) + {formulation} + {condition}")
    assert table.loc["formulation:condition", "sum_sq"] == pytest.approx(additive[0] - both[0])
    assert table.loc["formulation:condition", "error"] == "Residual"
    assert table.loc["Residual", ["sum_sq", "df"]].tolist() == pytest.approx(both)


def _disagreeing_panel(
    rng: np.random.Generator,
    *,
    panelists: int = 10,
    products: int = 5,
    conditions: int = 1,
    repeats: int = 2,
    disagreement: float = 0.7,
) -> pd.DataFrame:
    """Return a panel of products that do not differ, on which the panelists disagree; each score is repeated."""
    shape = (panelists, products, conditions, repeats)
    who, product, condition, _ = np.indices(shape).reshape(4, -1)
    scores = (
        rng.normal(5, 1, panelists)[:, None, None, None]
        + rng.normal(0, disagreement, (panelists, products, 1, 1))
        + rng.normal(0, 0.4, (panelists, 1, conditions, 1))
        + rng.normal(0, 0.5, shape)
    )
    return pd.DataFrame(
        {
            "panelist_id": who,
            "product": product,
            "condition": condition,
            "attribute": "A",
            "session": 1,
            "score": scores.ravel(),
        }
    )


def test_each_term_is_tested_as_in_a_repeated_measures_analysis() -> None:
    """Against the panelists' disagreement on that term: the numbers are those of statsmodels' AnovaRM."""
    panel = _disagreeing_panel(np.random.default_rng(1), conditions=3)
    table = factorial_anova(panel, factors=["product", "condition"]).set_index("source")
    means = panel.groupby(["panelist_id", "product", "condition"], as_index=False)["score"].mean()
    reference = AnovaRM(means, "score", "panelist_id", within=["product", "condition"]).fit().anova_table
    for term in ("product", "condition", "product:condition"):
        row = table.loc[term]
        assert [row["F"], row["p_value"], row["df"], table.loc[row["error"], "df"]] == pytest.approx(
            reference.loc[term, ["F Value", "Pr > F", "Num DF", "Den DF"]].tolist()
        )
    within = panel.groupby(["panelist_id", "product", "condition"])["score"].var(ddof=1).mean()
    assert table.loc["Residual", "mean_sq"] == pytest.approx(within), "the repeats, which test nothing"


def test_the_product_test_is_the_classical_one_of_the_mixed_assessor_model() -> None:
    """Two functions of the package gave p = 0.002 and p = 0.124 for the same question on the same scores."""
    panel = _disagreeing_panel(np.random.default_rng(3))
    row = factorial_anova(panel, factors=["product"]).set_index("source").loc["product"]
    classical = mixed_assessor_model(panel).ftests.iloc[0]
    assert [row["F"], row["p_value"]] == pytest.approx(
        [classical["f_product_classical"], classical["p_product_classical"]]
    )


@pytest.mark.slow
@pytest.mark.parametrize("design", [{"repeats": 3}, {"repeats": 1, "conditions": 3}])
def test_products_that_do_not_differ_are_called_different_once_in_20(design: dict) -> None:
    """Repeated scores passed for more panelists: with three of each, 1 panel in 3 or more had a false difference."""
    factors = ["product", "condition"] if "conditions" in design else ["product"]

    def called(rng: np.random.Generator) -> bool:
        table = factorial_anova(_disagreeing_panel(rng, **design), factors=factors).set_index("source")
        return bool(table.loc["product", "p_value"] < 0.05)

    assert_rate(called, 0.05, draws=600)


@pytest.mark.parametrize("repeats", [1, 3])
def test_two_products_are_compared_as_by_a_paired_t_test_of_the_panelists_means(repeats: int) -> None:
    """Tukey's test, Dunnett's and the F test are then all that one test, from scipy."""
    panel = _disagreeing_panel(np.random.default_rng(5), products=2, repeats=repeats)
    own = panel.pivot_table(index="panelist_id", columns="product", values="score")
    paired = stats.ttest_rel(own[1], own[0])
    result = compare_products(panel, factors=["product"], control=0)
    assert result.anova.set_index("source").loc["product", ["F", "p_value"]].tolist() == pytest.approx(
        [paired.statistic**2, paired.pvalue]
    )
    assert result.tukey["p_value"].item() == pytest.approx(paired.pvalue, rel=1e-6)
    assert result.dunnett[["statistic", "p_value"]].iloc[0].tolist() == pytest.approx([paired.statistic, paired.pvalue])


def test_a_combination_nobody_scored_leaves_the_effects_it_touches_untested() -> None:
    """The main effects have no one value then. The interaction keeps one of its two degrees of freedom."""
    panel = _crossover_panel()
    panel = panel[~((panel["formulation"] == "F3") & (panel["condition"] == "warm"))]
    table = factorial_anova(panel, factors=["formulation", "condition"]).set_index("source")
    untested = ["formulation", "condition"]
    assert table.loc[untested, ["df", "sum_sq", "mean_sq", "F", "p_value"]].isna().all(axis=None)
    assert table.loc[untested, "note"].str.contains("has no score").all()
    interaction = table.loc["formulation:condition"]
    assert interaction["note"].startswith("Tested on 1 of its 2 degrees of freedom")
    additive, crossed = (_squares(panel, f"C(formulation) {sign} C(condition) + C(panelist_id)") for sign in ("+", "*"))
    assert interaction["sum_sq"] == pytest.approx(additive[0] - crossed[0])
    assert 0 < interaction["p_value"] < 1e-3
    assert np.isfinite(table.loc[["panelist_id", "Residual"], "sum_sq"]).all()
    additive = factorial_anova(panel, factors=["formulation", "condition"], interactions=False).set_index("source")
    assert np.isfinite(additive.loc[["formulation", "condition", "panelist_id"], "p_value"]).all()


def test_factorial_anova_missing_column_raises(panel: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="missing required column"):
        factorial_anova(panel, factors=["not_a_column"])


def test_tukey_only_high_formulation_separates_at_ref(panel: pd.DataFrame) -> None:
    ref = panel[panel["condition"] == "REF"]
    tukey = tukey_hsd(ref, factor="formulation")
    attr_a = tukey[tukey["attribute"] == "A"]

    def rejected(a: str, b: str) -> bool:
        row = attr_a[
            ((attr_a["group1"] == a) & (attr_a["group2"] == b)) | ((attr_a["group1"] == b) & (attr_a["group2"] == a))
        ]
        return bool(row["reject"].iloc[0])

    # T4 separates from all four others; none of the low four separate from each other.
    for other in ["Control", "T1", "T2", "T3"]:
        assert rejected("T4", other)
    for a, b in [("Control", "T1"), ("Control", "T2"), ("T1", "T3"), ("T2", "T3")]:
        assert not rejected(a, b)


def test_tukey_matches_scipy_on_balanced_oneway() -> None:
    """Without a block, the studentized-range math must match scipy.stats.tukey_hsd."""
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    groups = {g: rng.normal(loc, 1.0, 8) for g, loc in zip("WXYZ", [0.0, 0.5, 2.0, 2.2], strict=True)}
    rows = [
        {"panelist_id": f"P{i}", "attribute": "A", "score": val, "grp": g, "replicate": 1}
        for g, arr in groups.items()
        for i, val in enumerate(arr)
    ]
    long = pd.DataFrame(rows)
    ours = tukey_hsd(long, factor="grp", block=None).set_index(["group1", "group2"])
    reference = scipy_stats.tukey_hsd(*groups.values())
    labels = list(groups.keys())
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if i < j:
                key = (a, b) if (a, b) in ours.index else (b, a)
                assert ours.loc[key, "p_value"] == pytest.approx(reference.pvalue[i, j], abs=1e-6)


def _panel_with_missing_high_scorers(rng: np.random.Generator) -> pd.DataFrame:
    """Return 12 panelists and three products that do not differ; the four highest scorers did not score B."""
    level = np.sort(rng.normal(5.0, 1.5, 12))
    return pd.DataFrame(
        {"panelist_id": f"P{i:02d}", "product": product, "attribute": "A", "score": level[i] + rng.normal(0.0, 0.3)}
        for i in range(12)
        for product in "ABC"
        if not (product == "B" and i >= 8)
    )


def _least_squares_means(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean of each product over all the panelists, and their covariance, from a dummy-coded fit."""
    products, panelists = sorted(panel["product"].unique()), sorted(panel["panelist_id"].unique())
    exog = np.array(
        [
            [1.0, *(row.product == p for p in products[1:]), *(row.panelist_id == q for q in panelists[1:])]
            for row in panel.itertuples()
        ],
        dtype=float,
    )
    coefficients, rss, rank, _ = np.linalg.lstsq(exog, panel["score"].to_numpy(), rcond=None)
    # One row per product: the average, over the panelists, of what the model predicts for that product.
    contrast = np.array(
        [[1.0, *(p == q for q in products[1:]), *[1 / len(panelists)] * (len(panelists) - 1)] for p in products],
        dtype=float,
    )
    variance = rss[0] / (len(panel) - rank)
    return contrast @ coefficients, variance * contrast @ np.linalg.inv(exog.T @ exog) @ contrast.T


def test_products_are_compared_on_means_adjusted_for_the_panelists() -> None:
    """Panelists who missed a product do not move it: the means and errors are those of a direct fit."""
    panel = _panel_with_missing_high_scorers(np.random.default_rng(2))
    means, covariance = _least_squares_means(panel)
    result = compare_products(panel, factors=["product"])
    np.testing.assert_allclose(result.means["adjusted_mean"], means, rtol=1e-9)
    pairs = [(0, 1), (0, 2), (1, 2)]
    np.testing.assert_allclose(result.tukey["meandiff"], [means[i] - means[j] for i, j in pairs], atol=1e-9)
    variances = [covariance[i, i] + covariance[j, j] - 2 * covariance[i, j] for i, j in pairs]
    np.testing.assert_allclose(result.tukey["se"], np.sqrt(np.divide(variances, 2)), rtol=1e-9)
    # The plain mean of B is far below the others, because the highest scorers did not score it.
    plain = result.means.set_index("product")["mean"]
    assert plain["A"] - plain["B"] > 0.5
    assert not result.tukey["reject"].any()
    assert set(result.letters["letters"]) == {"a"}


@pytest.mark.slow
def test_identical_products_are_separated_at_the_stated_rate_when_panelists_missed_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Some pair was called different in every such panel when the plain means were compared; 5% is stated.

    Every panel has the same size, so the studentized range's 5% point is worked out once (scipy takes 0.1 s for it).
    """
    n_levels, df_err = 3, 18  # 32 scores, less 12 panelists and 2 differences between products
    critical = float(studentized_range.ppf(0.95, n_levels, df_err))

    def tail(q_stat: float, *shape: float) -> float:
        assert shape == (n_levels, df_err)
        return 0.0 if q_stat > critical else 1.0

    stand_in = SimpleNamespace(ppf=lambda *_: critical, sf=tail)
    monkeypatch.setattr("process_improve.sensory.designed.studentized_range", stand_in)
    assert_rate(
        lambda rng: bool(tukey_hsd(_panel_with_missing_high_scorers(rng), factor="product")["reject"].any()),
        0.05,
        draws=1500,
    )


def test_levels_are_ordered_by_their_adjusted_means() -> None:
    """B is best for each panelist who scored it, and its plain mean is lowest."""
    panel = _panel_with_missing_high_scorers(np.random.default_rng(2))
    panel.loc[panel["product"] == "B", "score"] += 0.6
    result = compare_products(panel, factors=["product"])
    assert result.means.set_index("product")["mean"].idxmin() == "B"
    assert result.letters["product"].iloc[0] == "B"


def test_products_scored_by_separate_panelists_are_not_compared() -> None:
    """A and B went to one half of the panel, C and D to the other: only A-B and C-D can be told from the panelists."""
    rng = np.random.default_rng(6)
    panel = pd.DataFrame(
        {"panelist_id": f"P{i}", "product": product, "attribute": "A", "score": i + rng.normal(0.0, 0.3)}
        for i in range(8)
        for product in ("AB" if i < 4 else "CD")
    )
    result = compare_products(panel, factors=["product"])
    tukey = result.tukey.set_index(["group1", "group2"])
    apart = [("A", "C"), ("A", "D"), ("B", "C"), ("B", "D")]
    assert tukey.loc[apart, ["meandiff", "se", "q_stat", "p_value", "ci_low", "ci_high"]].isna().all(axis=None)
    assert not tukey["reject"].any()
    own = panel.pivot_table(index="panelist_id", columns="product", values="score")
    assert tukey.loc[("A", "B"), "meandiff"] == pytest.approx((own["A"] - own["B"]).mean())
    assert result.means["adjusted_mean"].isna().all()


def test_dunnett_flags_only_the_true_treatment(panel: pd.DataFrame) -> None:
    ref = panel[panel["condition"] == "REF"]
    dunnett = dunnett_vs_control(ref, factor="formulation", control="Control")
    attr_a = dunnett[dunnett["attribute"] == "A"].set_index("level")
    assert bool(attr_a.loc["T4", "reject"])
    assert attr_a.loc["T4", "meandiff"] > 2.0
    for other in ["T1", "T2", "T3"]:
        assert not bool(attr_a.loc[other, "reject"])


@pytest.mark.slow
def test_dunnett_p_values_are_the_same_in_every_call(panel: pd.DataFrame) -> None:
    """SciPy integrates the multivariate t by a randomized rule, which was not seeded: p moved from call to call."""
    options = {"factors": ["formulation", "condition"], "within": "condition", "control": "Control"}
    first, second = (compare_products(panel, **options).dunnett for _ in range(2))
    pd.testing.assert_frame_equal(first, second)

    ref = panel[panel["condition"] == "REF"]
    seeded = [
        dunnett_vs_control(ref, factor="formulation", control="Control", random_state=seed)["p_value"]
        for seed in (0, 0, np.random.default_rng(0), 1)
    ]
    assert seeded[0].tolist() == seeded[1].tolist() == seeded[2].tolist() != seeded[3].tolist()
    assert first.loc[first["condition"] == "REF", "p_value"].tolist() == seeded[0].tolist()
    np.testing.assert_allclose(seeded[0], seeded[3], atol=2e-3)


def test_dunnett_p_values_are_those_of_the_multivariate_t() -> None:
    """Each p-value is the chance that the largest of the comparisons is as large, by integration."""
    rng = np.random.default_rng(4)
    levels = np.repeat(["Control", "T1", "T2", "T3"], 8)
    scores = rng.normal(0, 1, 32) + np.repeat([0.0, 0.4, 0.9, 1.3], 8)
    panel = pd.DataFrame({"formulation": levels, "attribute": "A", "score": scores})
    table = scores.reshape(4, 8)
    df = 4 * 7
    pooled = np.sqrt(table.var(axis=1, ddof=1).mean() * 2 / 8)
    statistics = (table[1:].mean(axis=1) - table[0].mean()) / pooled

    # Given the control mean and the estimated standard deviation, the three comparisons are independent.
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    spread = np.linspace(1e-6, 3, 2001)[:, None]
    density = stats.chi.pdf(spread[:, 0] * np.sqrt(df), df) * np.sqrt(df)

    def tail(statistic: float) -> float:
        reach = np.sqrt(2) * abs(statistic) * spread
        within = (stats.norm.cdf(nodes + reach) - stats.norm.cdf(nodes - reach)) ** 3
        return 1 - float(integrate.simpson(within @ weights / np.sqrt(2 * np.pi) * density, x=spread[:, 0]))

    dunnett = dunnett_vs_control(panel, factor="formulation", control="Control", block=None)
    np.testing.assert_allclose(dunnett["statistic"], statistics, rtol=1e-9)
    np.testing.assert_allclose(dunnett["p_value"], [tail(value) for value in statistics], atol=1e-3)


def test_the_post_hoc_tests_have_the_error_of_the_primary_factor() -> None:
    """The effect of a second factor was in that error, which was over 10 times as large here."""
    rng = np.random.default_rng(3)
    grid = np.indices((8, 3, 2)).reshape(3, -1)
    panel = pd.DataFrame({"panelist_id": grid[0], "formulation": grid[1], "condition": grid[2], "attribute": "A"})
    panel["score"] = 3.0 * panel["condition"] + rng.normal(0, 0.3, len(panel))
    result = compare_products(panel, factors=["formulation", "condition"], control=0)
    table = panel["score"].to_numpy().reshape(8, 3, 2).mean(axis=2)  # each panelist's mean of each formulation
    left = table - table.mean(axis=1, keepdims=True) - table.mean(axis=0) + table.mean()
    error = float(np.sum(left**2)) / (7 * 2)
    assert 8 * result.tukey["se"].iloc[0] ** 2 == pytest.approx(error)
    assert result.anova.set_index("source").loc["formulation:panelist_id", "mean_sq"] == pytest.approx(2 * error)
    differences = result.dunnett["meandiff"] / result.dunnett["statistic"]
    np.testing.assert_allclose(differences, np.sqrt(2 * error / 8), rtol=1e-9)


def test_a_condition_that_a_panelist_missed_does_not_move_a_formulation() -> None:
    """P0 scored F0 cold only, and warm is 3 lower for everyone: F0 is no better for it."""
    rng = np.random.default_rng(8)
    grid = np.indices((6, 3, 2)).reshape(3, -1)
    panel = pd.DataFrame({"panelist_id": grid[0], "formulation": grid[1], "condition": grid[2], "attribute": "A"})
    panel["score"] = panel["panelist_id"] - 3.0 * panel["condition"] + rng.normal(0, 0.01, len(panel))
    missed = panel[~((panel["panelist_id"] == 0) & (panel["formulation"] == 0) & (panel["condition"] == 1))]
    whole, holed = (compare_products(each, factors=["formulation", "condition"]) for each in (panel, missed))
    np.testing.assert_allclose(holed.means["adjusted_mean"], whole.means["adjusted_mean"], atol=0.02)
    assert not holed.tukey["reject"].any()
    as_they_stand = tukey_hsd(missed, factor="formulation").set_index(["group1", "group2"])
    assert as_they_stand.loc[("0", "1"), "meandiff"] > 0.2, "unless the condition is named"
    empty = panel[~((panel["formulation"] == 0) & (panel["condition"] == 1))]
    additive = compare_products(empty, factors=["formulation", "condition"])
    np.testing.assert_allclose(additive.means["adjusted_mean"], whole.means["adjusted_mean"], atol=0.02)


def test_compare_products_simple_effects_capture_interaction(panel: pd.DataFrame) -> None:
    result = compare_products(panel, factors=["formulation", "condition"], within="condition", control="Control")
    assert isinstance(result, ComparisonResult)
    assert set(result.letters["condition"]) == set(CONDITIONS)

    def letter(condition: str, formulation: str) -> str:
        row = result.letters.query("attribute == 'A' and condition == @condition and formulation == @formulation")
        return str(row["letters"].iloc[0])

    # Under HB, T2 collapses to its own group, distinct from the Control cluster.
    assert letter("HB", "T4") != letter("HB", "Control")
    assert letter("HB", "T2") != letter("HB", "Control")
    # Under REF, T2 sits with the Control cluster (no collapse there).
    assert letter("REF", "T2") == letter("REF", "Control")


def test_compare_products_refuses_a_confidence_level_outside_0_1(panel: pd.DataFrame) -> None:
    """The level is checked before the ANOVA, under the name the caller used (#1132)."""
    with pytest.raises(ValueError, match=r"^conf_level must lie in \(0, 1\); got -0\.5\.$"):
        compare_products(panel, factors=["formulation", "condition"], conf_level=-0.5)


def test_compare_products_without_control_has_empty_dunnett(panel: pd.DataFrame) -> None:
    result = compare_products(panel, factors=["formulation", "condition"], within="condition")
    assert result.dunnett.empty
    assert not result.tukey.empty
    assert not result.means.empty


def test_unbalanced_panel_is_handled(panel: pd.DataFrame) -> None:
    # Drop a whole panelist-by-formulation cell and a scatter of individual scores.
    unbalanced = panel[~((panel["panelist_id"] == "P0") & (panel["formulation"] == "T3"))].copy()
    rng = np.random.default_rng(11)
    drop_idx = rng.choice(unbalanced.index, size=15, replace=False)
    unbalanced = unbalanced.drop(index=drop_idx)

    table = factorial_anova(unbalanced, factors=["formulation", "condition"])
    assert not table.empty
    # Type III still recovers the dominant formulation effect on A despite the imbalance.
    attr_a = table[table["attribute"] == "A"].set_index("source")
    assert attr_a.loc["formulation", "p_value"] < 1e-4

    result = compare_products(unbalanced, factors=["formulation", "condition"], within="condition", control="Control")
    assert not result.tukey.empty
    assert not result.letters.empty


def test_compact_letter_display_handles_non_interval_pattern() -> None:
    # A can equal B and C, but B and C differ: A must carry both letters.
    levels = ["A", "B", "C"]  # ordered by mean
    sig = {frozenset(("B", "C"))}
    mapping = _compact_letter_display(levels, sig)
    assert mapping["B"] != mapping["C"]
    # A shares a letter with B and a letter with C.
    assert set(mapping["A"]) & set(mapping["B"])
    assert set(mapping["A"]) & set(mapping["C"])


def test_compact_letter_display_all_same_when_nothing_significant() -> None:
    mapping = _compact_letter_display(["A", "B", "C"], set())
    assert mapping["A"] == mapping["B"] == mapping["C"] == "a"


def _degenerate_panel() -> pd.DataFrame:
    """Return a small panel with one well-posed attribute and several that defeat a test.

    ``A`` is scored on every formulation by every panelist and ``NoControl`` on all but
    the control. ``Unscored`` has no scores at all, ``OneLevel`` is scored on a single
    formulation, and ``OneControl`` has one control score and no residual degrees of freedom.
    """
    rng = np.random.default_rng(5)
    rows: list[dict[str, object]] = []
    for pid in ("P1", "P2", "P3"):
        for form in ("Control", "T1", "T2"):
            rows.append({"panelist_id": pid, "formulation": form, "attribute": "A", "score": 5 + rng.normal()})
            rows.append({"panelist_id": pid, "formulation": form, "attribute": "Unscored", "score": np.nan})
            if form == "T1":
                rows.append({"panelist_id": pid, "formulation": form, "attribute": "OneLevel", "score": 4.0})
            if form != "Control":
                score = 3 + rng.normal()
                rows.append({"panelist_id": pid, "formulation": form, "attribute": "NoControl", "score": score})
    rows += [
        {"panelist_id": "P1", "formulation": "Control", "attribute": "OneControl", "score": 5.0},
        {"panelist_id": "P1", "formulation": "T1", "attribute": "OneControl", "score": 6.0},
        {"panelist_id": "P2", "formulation": "T1", "attribute": "OneControl", "score": 6.5},
    ]
    return pd.DataFrame(rows)


def test_an_attribute_that_cannot_be_fitted_gets_a_failure_row() -> None:
    """An attribute with no scores is reported as '(model failed)' with a note, and the sweep goes on."""
    table = factorial_anova(_degenerate_panel(), factors=["formulation"])
    failed = table[table["attribute"] == "Unscored"]
    assert list(failed["source"]) == ["(model failed)"]
    assert failed[["df", "sum_sq", "mean_sq", "F", "p_value"]].isna().all(axis=None)
    assert failed["note"].iloc[0] != ""
    assert {"formulation", "panelist_id", "Residual"} <= set(table.loc[table["attribute"] == "A", "source"])


def test_tukey_skips_the_attributes_it_cannot_test() -> None:
    """One level, no scores, or no residual degrees of freedom: nothing to compare, and a warning that says so."""
    with pytest.warns(UserWarning, match="tukey_hsd leaves out the attribute") as caught:
        tukey = tukey_hsd(_degenerate_panel(), factor="formulation")
    assert sorted(tukey["attribute"].unique()) == ["A", "NoControl"]
    said = [str(each.message).removeprefix("tukey_hsd leaves out the attribute ") for each in caught]
    assert said == [
        "'OneControl': its scores leave no error to compare the levels against.",
        "'OneLevel': it has scores for 1 level(s) of 'formulation', and 2 are needed.",
        "'Unscored': it has scores for 0 level(s) of 'formulation', and 2 are needed.",
    ]


def test_dunnett_skips_attributes_without_a_usable_control() -> None:
    """No control level, or a single control score, leaves nothing to test against."""
    with pytest.warns(UserWarning, match="'NoControl': it has no score for the control 'Control'"):
        dunnett = dunnett_vs_control(_degenerate_panel(), factor="formulation", control="Control")
    assert sorted(dunnett["attribute"].unique()) == ["A"]
    assert sorted(dunnett["level"]) == ["T1", "T2"]


@pytest.mark.parametrize(
    ("helper", "run"),
    [
        pytest.param("adjusted_means", lambda p: tukey_hsd(p, factor="formulation"), id="tukey"),
        pytest.param(
            "adjusted_means",
            lambda p: dunnett_vs_control(p, factor="formulation", control="Control"),
            id="dunnett",
        ),
    ],
)
def test_a_failing_post_hoc_fit_skips_the_attribute(monkeypatch: pytest.MonkeyPatch, helper: str, run) -> None:
    """A numerical failure inside a post-hoc test drops that attribute, with a warning, and does not stop the table."""
    from process_improve.sensory import designed

    def fail(*args: object, **kwargs: object) -> None:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(designed, helper, fail)
    with pytest.warns(UserWarning, match=r"leaves out the attribute 'A': its fit failed \(LinAlgError: singular\)"):
        table = run(_degenerate_panel())
    assert table.empty


def test_an_attribute_that_cannot_be_read_is_named_and_the_others_keep_their_numbers(panel: pd.DataFrame) -> None:
    """One attribute with a word among its scores was missing from the Tukey table without a word."""
    alone = tukey_hsd(panel[panel["attribute"] == "A"], factor="formulation")
    spoiled = panel.astype({"score": object})
    spoiled.loc[spoiled.index[spoiled["attribute"] == "B"][0], "score"] = "absent"
    with pytest.warns(
        UserWarning, match=r"tukey_hsd leaves out the attribute 'B': its fit failed \(ValueError: "
    ) as caught:
        table = tukey_hsd(spoiled, factor="formulation")
    assert len(caught) == 1
    pd.testing.assert_frame_equal(table, alone)


@pytest.mark.parametrize("level", ["control", "treated"])
def test_a_word_in_any_group_leaves_dunnett_the_other_attributes(level: str) -> None:
    """A word among the control's scores stopped the whole table: the control's mean was taken outside the guard."""
    rng = np.random.default_rng(3)
    rows = [(a, p, score) for a in "AB" for p in ("control", "treated") for score in rng.normal(5.0, 1.0, 6)]
    clean = pd.DataFrame(rows, columns=["attribute", "product", "score"])
    clean["panelist_id"] = clean.groupby(["attribute", "product"]).cumcount()
    spoiled = clean.astype({"score": object})
    spoiled.loc[spoiled.index[(spoiled["attribute"] == "B") & (spoiled["product"] == level)][0], "score"] = "absent"
    with pytest.warns(UserWarning, match="dunnett_vs_control leaves out the attribute 'B'"):
        table = dunnett_vs_control(spoiled, factor="product", control="control")
    pd.testing.assert_frame_equal(
        table, dunnett_vs_control(clean[clean["attribute"] == "A"], factor="product", control="control")
    )


def test_a_word_among_the_scores_leaves_the_whole_comparison_the_other_attributes(panel: pd.DataFrame) -> None:
    """It stopped with "could not convert string to float", and gave no table for any attribute."""
    options = {"factors": ["formulation", "condition"], "within": "condition", "control": "Control"}
    alone = compare_products(panel[panel["attribute"] == "A"], **options)
    spoiled = panel.astype({"score": object})
    spoiled.loc[spoiled.index[spoiled["attribute"] == "B"][0], "score"] = "absent"
    with pytest.warns(UserWarning, match="leaves out the attribute 'B'"):
        result = compare_products(spoiled, **options)
    for name in ("tukey", "dunnett"):
        in_ref = [getattr(each, name).query("condition == 'REF'").reset_index(drop=True) for each in (result, alone)]
        pd.testing.assert_frame_equal(*in_ref)
    failed = result.anova[result.anova["attribute"] == "B"]
    assert failed["source"].tolist() == ["(model failed)"]
    means = result.means.query("attribute == 'B' and condition == 'REF'")
    assert means["mean"].isna().sum() == 1, "the formulation with the word in it"


def test_the_interval_of_a_mean_counts_each_panelist_once() -> None:
    """Three scores of one panelist were three observations, and the interval too narrow by about their square root."""
    panel = _disagreeing_panel(np.random.default_rng(9), repeats=3)
    means = compare_products(panel, factors=["product"]).means
    for product, row in zip(range(5), means.itertuples(), strict=True):
        each = panel[panel["product"] == product].groupby("panelist_id")["score"].mean()
        reference = stats.ttest_1samp(each, 0).confidence_interval(0.95)
        assert [row.ci_low, row.ci_high] == pytest.approx([reference.low, reference.high])


def test_a_level_that_no_panelist_connects_to_the_control_is_not_compared_with_it() -> None:
    rng = np.random.default_rng(6)
    panel = pd.DataFrame(
        {"panelist_id": f"P{i}", "product": product, "attribute": "A", "score": i + rng.normal(0.0, 0.3)}
        for i in range(8)
        for product in ("ABE" if i < 4 else "CD")
    )
    dunnett = dunnett_vs_control(panel, factor="product", control="A").set_index("level")
    assert dunnett.loc[["C", "D"], ["meandiff", "statistic", "p_value"]].isna().all(axis=None)
    assert dunnett.loc[["B", "E"], "p_value"].between(0, 1).all()
    assert not dunnett["reject"].loc[["C", "D"]].any()


def test_a_panel_without_the_block_column_says_so() -> None:
    panel = pd.DataFrame({"product": list("aabb"), "attribute": "A", "score": [1.0, 2.0, 3.0, 5.0]})
    for run in (tukey_hsd, lambda p, factor: dunnett_vs_control(p, factor=factor, control="a")):
        with pytest.raises(KeyError, match=r"missing required column\(s\): \['panelist_id'\]"):
            run(panel, factor="product")


def test_scores_that_repeat_every_difference_leave_no_error() -> None:
    """Each panelist puts the products the same distance apart: nothing to test against, and no infinite F."""
    grid = np.indices((4, 3)).reshape(2, -1)
    panel = pd.DataFrame(
        {"panelist_id": grid[0], "product": grid[1], "attribute": "A", "score": 2.0 * grid[1] + grid[0]}
    )
    panel["score"] += 0.1
    row = factorial_anova(panel, factors=["product"]).set_index("source").loc["product"]
    assert row["sum_sq"] == pytest.approx(32.0)
    assert np.isnan([row["F"], row["p_value"]]).all()
    assert row["note"] == "Not tested: Residual leaves no error to test against."
    with pytest.warns(UserWarning, match="'A': its scores leave no error"):
        assert tukey_hsd(panel, factor="product").empty


def test_a_mean_from_one_score_has_no_interval() -> None:
    """A single score gives a mean but no confidence interval."""
    means = compare_products(_degenerate_panel(), factors=["formulation"], control="Control").means
    cell = means[(means["attribute"] == "OneControl") & (means["formulation"] == "Control")].iloc[0]
    assert cell["mean"] == 5.0
    assert cell["n"] == 1
    assert np.isnan(cell["ci_low"])
    assert np.isnan(cell["ci_high"])


# --------------------------------------------------------------------------- panels with holes, and other designs
def test_a_missing_score_does_not_turn_one_disagreement_into_a_difference() -> None:
    """One score of 32 lost: the disagreement on the condition passed for a product difference, at p = 0.0018."""
    rng = np.random.default_rng(5)
    who, product, condition = np.indices((8, 2, 2)).reshape(3, -1)
    score = 5 + rng.normal(0, 1, 8)[who] + rng.normal(0, 1.5, (8, 2))[who, condition] + rng.normal(0, 0.05, 32)
    panel = pd.DataFrame({"panelist_id": who, "product": product, "cond": condition, "attribute": "A", "score": score})
    factors = ["product", "cond"]
    whole, holed = (factorial_anova(one, factors=factors).set_index("source") for one in (panel, panel.drop(index=3)))
    assert (whole.loc[["product", "product:cond"], "p_value"] > 0.05).all()
    assert (holed.loc[["product", "product:cond"], "p_value"] > 0.05).all()
    means = adjusted_means(panel.drop(index=3), "product", "panelist_id", ["cond"]).means
    assert abs(means[0] - means[1]) < 0.06  # the noise is 0.05, and the disagreement 1.5


@pytest.mark.slow
@pytest.mark.parametrize("tested", ["product", "cond", "product:cond", "tukey"])
def test_the_tests_of_two_factors_hold_their_level_with_scores_missing(tested: str) -> None:
    """With a tenth of the scores lost, a fifth to half of the panels called products different that were the same."""
    who, product, condition = np.indices((10, 4, 3)).reshape(3, -1)

    @cache
    def critical(df: int) -> float:
        return float(studentized_range.ppf(0.95, 4, df))

    def called_different(rng: np.random.Generator) -> bool:
        score = rng.normal(0, 1, 10)[who] + rng.normal(0, 1.5, (10, 3))[who, condition] + rng.normal(0, 0.5, 120)
        panel = pd.DataFrame({"panelist_id": who, "product": product, "cond": condition, "attribute": "A"})
        panel = panel.assign(score=score).drop(index=rng.choice(120, 12, replace=False))
        if tested == "tukey":  # as in tukey_hsd, which takes a p-value for each pair and is slow
            found = adjusted_means(panel, "product", "panelist_id", ["cond"])
            apart = np.subtract.outer(found.means.to_numpy(), found.means.to_numpy())
            variances = np.diag(found.covariance)
            errors = np.sqrt((np.add.outer(variances, variances) - 2 * found.covariance) / 2) + np.eye(4)
            return bool((np.abs(apart) / errors).max() > critical(found.error.df))
        table = factorial_anova(panel, factors=["product", "cond"]).set_index("source")
        return bool(table.loc[tested, "p_value"] < 0.05)

    assert_rate(called_different, 0.05, draws=400)


def test_products_scored_by_separate_panelists_are_still_tested_on_the_condition() -> None:
    """Products between panelists, a condition within: their interaction is tested on that of condition and panelist."""
    rng = np.random.default_rng(7)
    who, condition = np.indices((12, 3)).reshape(2, -1)
    panel = pd.DataFrame({"panelist_id": who, "product": who % 2, "cond": condition, "attribute": "A"})
    panel["score"] = rng.normal(0, 1, 12)[who] + condition * panel["product"] + rng.normal(0, 0.5, 36)
    table = factorial_anova(panel, factors=["product", "cond"]).set_index("source")
    wide = panel.pivot_table(index="panelist_id", columns="cond", values="score")
    contrasts = wide.to_numpy() @ np.array([[1, -1, 0], [1, 1, -2]]).T / np.sqrt([2, 6])
    group = wide.index.to_numpy() % 2
    means = np.array([contrasts[group == one].mean(axis=0) for one in (0, 1)])
    between, inside = 3 * np.sum((means[0] - means[1]) ** 2), np.sum((contrasts - means[group]) ** 2)
    assert table.loc["product:cond", "error"] == "cond:panelist_id"
    assert table.loc["product:cond", "F"] == pytest.approx((between / 2) / (inside / 20))
    assert "Not testable" in table.loc["product", "note"]


@pytest.mark.parametrize("interactions", [True, False])
def test_a_latin_square_is_tested_on_all_the_disagreement_there_is(interactions: bool) -> None:
    """Each panelist scores each product once, in an order of their own: nothing is left for one term alone."""
    rng = np.random.default_rng(8)
    who, product = np.indices((9, 3)).reshape(2, -1)
    panel = pd.DataFrame({"panelist_id": who, "product": product, "order": (who + product) % 3, "attribute": "A"})
    panel["score"] = rng.normal(0, 1, 9)[who] + product + rng.normal(0, 0.5, 27)
    table = factorial_anova(panel, factors=["product", "order"], interactions=interactions).set_index("source")
    fixed = "C(product) * C(order)" if interactions else "C(product) + C(order)"
    fit = ols(f"score ~ {fixed} + C(panelist_id)", data=panel).fit()
    assert table.loc["product", "error"] == "(pooled):panelist_id"
    assert table.loc["(pooled):panelist_id", ["sum_sq", "df"]].tolist() == pytest.approx([fit.ssr, fit.df_resid])
    assert table.loc["product", "p_value"] < 0.001
    found = compare_products(panel, factors=["product", "order"], control=0, interactions=interactions)
    assert found.tukey["reject"].any()
    assert found.dunnett["reject"].any()
    if not interactions:
        assert table.loc["panelist_id", "error"] == "(pooled):panelist_id"


def test_categories_with_an_order_of_their_own_keep_their_means() -> None:
    """The means of Low, Mid and High were given to High, Low and Mid, and so were the comparisons."""
    who, level = np.indices((6, 3)).reshape(2, -1)
    names = ["Low", "Mid", "High"]
    noise = np.random.default_rng(9).normal(0, 0.1, 18)
    panel = pd.DataFrame({"panelist_id": who, "product": np.array(names)[level], "attribute": "A"})
    panel["score"] = level * 2.0 + noise
    plain = compare_products(panel, factors=["product"], control="Low")
    ordered = panel.assign(product=pd.Categorical(panel["product"], categories=["None", *names], ordered=True))
    found = compare_products(ordered, factors=["product"], control="Low")
    for name in ("tukey", "dunnett", "anova"):
        pd.testing.assert_frame_equal(getattr(found, name), getattr(plain, name))
    means = found.means.set_index("product")
    np.testing.assert_allclose(means["adjusted_mean"], means["mean"])
    assert means.loc["High", "mean"] == pytest.approx(4, abs=0.2)
    assert aggregate_to_product(ordered).loc["High", "A"] == pytest.approx(means.loc["High", "mean"])


def test_a_comparison_with_nothing_to_compare_has_empty_tables_and_typed_numbers() -> None:
    """A constant score in one stratum, and then in all: the first made the numbers objects, the second a KeyError."""
    who, product, condition = np.indices((5, 3, 2)).reshape(3, -1)
    panel = pd.DataFrame({"panelist_id": who, "product": product, "cond": condition, "attribute": "A"})
    panel["score"] = np.where(condition == 0, np.random.default_rng(10).normal(5, 1, 30), 5.0)
    with pytest.warns(UserWarning, match="leave no error"):
        found = compare_products(panel, factors=["product"], within="cond", control=0)
    assert found.tukey["p_value"].dtype == float
    assert found.tukey["cond"].unique().tolist() == ["0"]
    with pytest.warns(UserWarning, match="leave no error"):
        nothing = compare_products(panel.assign(score=5.0), factors=["product"], control=0)
    assert (len(nothing.tukey), len(nothing.dunnett)) == (0, 0)
    assert list(nothing.tukey.columns) == list(found.tukey.columns.str.replace("cond", "stratum"))


def test_the_block_named_among_the_factors_is_a_factor() -> None:
    """A model of fixed panelists, as the formula reads it: every test on the repeats."""
    panel = _disagreeing_panel(np.random.default_rng(11), panelists=4, products=3).rename(columns={"product": "drink"})
    both = factorial_anova(panel, factors=["drink", "panelist_id"])
    pd.testing.assert_frame_equal(both, factorial_anova(panel, factors=["drink", "panelist_id"], block=None))
    assert set(both["error"]) == {"Residual", ""}


def test_the_interval_of_a_mean_is_about_the_mean_of_the_panelists() -> None:
    """A panelist who repeated a score five times counts once, in the mean and in its interval."""
    each = {"J0": [4.0], "J1": [5.0], "J2": [9.0] * 5}
    rows = [(who, product, score) for who, scores in each.items() for product in "xy" for score in scores]
    panel = pd.DataFrame(rows, columns=["panelist_id", "product", "score"]).assign(attribute="A")
    panel.loc[panel["product"] == "y", "score"] += np.arange(len(rows) // 2) % 2
    means = compare_products(panel, factors=["product"]).means.set_index("product")
    expected = stats.t.interval(0.95, 2, loc=6.0, scale=stats.sem([4.0, 5.0, 9.0]))
    assert means.loc["x", ["mean", "ci_low", "ci_high"]].tolist() == pytest.approx([6.0, *expected])
