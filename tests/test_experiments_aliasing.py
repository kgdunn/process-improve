"""Aliased terms in the model summary, the effects, Lenth's method and the Pareto chart (#16).

The design used throughout is the 2^(4-1) half fraction with D = ABC, whose
two-factor interactions are aliased in pairs: the A:B column *is* the C:D column,
likewise A:C with B:D and A:D with B:C. The response has a main effect of A and an
A:B interaction of known size, so every output can be checked against the truth.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import OLSResults, RegressionResultsWrapper

from process_improve.experiments._analyses.aliasing import alias_chains, estimable_effects
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.models import Model, lm, summary
from process_improve.experiments.structures import Expt, c, gather
from process_improve.experiments.visualization.plots.significance import ParetoPlot

A = np.array([-1, 1, -1, 1, -1, 1, -1, 1.0])
B = np.array([-1, -1, 1, 1, -1, -1, 1, 1.0])
C = np.array([-1, -1, -1, -1, 1, 1, 1, 1.0])
#: Effects (twice the coded coefficients) of the response's two real terms.
TRUE_A, TRUE_AB = 10.0, 6.0


def _half_fraction(generator_sign: float = 1.0) -> pd.DataFrame:
    """Return the half fraction with D = +ABC (or -ABC), and y = 10 + 5 A + 3 AB + small noise."""
    noise = np.random.default_rng(0).normal(scale=0.1, size=8)
    y = 10 + TRUE_A / 2 * A + TRUE_AB / 2 * A * B + noise
    return pd.DataFrame({"A": A, "B": B, "C": C, "D": generator_sign * A * B * C, "y": y})


def _analyse(frame: pd.DataFrame, model: str = "interactions", analyses: tuple = ("effects", "lenth_method")) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the rank-deficiency warning is the point of these designs
        return analyze_experiment(frame, response_column="y", model=model, analysis_type=list(analyses))


class TestTheSummary:
    """The ``lm`` path: the aliasing pattern must list every term's aliases, interactions included."""

    @pytest.fixture
    def model(self) -> object:
        frame = _half_fraction()
        expt = gather(**{name: c(*frame[name]) for name in "ABCD"}, y=c(*frame["y"]), title="half fraction")
        return lm("y ~ A*B*C*D", expt)

    def test_interactions_show_their_aliases(self, model: object) -> None:
        aliases = model.get_aliases(3, drop_intercept=False)  # type: ignore[attr-defined]
        assert "A:B + C:D" in aliases
        assert "A:C + B:D" in aliases
        assert "B:C + A:D" in aliases

    def test_the_printed_summary_carries_them(self, model: object) -> None:
        text = str(summary(model, show=False, aliasing_up_to_level=2))
        assert "A:B + C:D" in text

    def test_looking_up_aliases_does_not_change_the_model(self, model: object) -> None:
        """The alias map is a defaultdict; indexing it with a missing key used to add that key."""
        before = dict(model.aliasing)  # type: ignore[attr-defined]
        model.get_aliases(3, drop_intercept=False)  # type: ignore[attr-defined]
        assert dict(model.aliasing) == before  # type: ignore[attr-defined]

    def test_an_anti_alias_carries_a_minus_sign(self) -> None:
        """With D = -ABC every alias pair has opposite signs, and the summary says so."""
        model = lm("y ~ A*B*C*D", _half_fraction(generator_sign=-1.0))
        aliases = model.get_aliases(3, drop_intercept=False)
        assert "A:B - C:D" in aliases
        assert "A - B:C:D" in aliases
        assert all(" - " in alias for alias in aliases if not alias.startswith("Intercept"))

    def test_without_aliasing_the_summary_has_no_alias_section(self) -> None:
        """A full factorial has nothing aliased, so no 'Aliasing pattern' block is appended."""
        expt = gather(A=c(*A), B=c(*B), y=c(*_half_fraction()["y"]), title="two factors")
        text = str(summary(lm("y ~ A + B", expt), show=False))
        assert "OLS Regression Results: two factors" in text
        assert "Aliasing pattern" not in text

    def test_the_summary_is_printed_by_default(self, model: object, capsys: pytest.CaptureFixture[str]) -> None:
        """``show`` defaults to True: the returned summary is also what reaches the screen."""
        returned = summary(model)
        printed = capsys.readouterr().out
        assert printed.strip() == str(returned).strip()
        assert "Aliasing pattern" in printed


class TestTheEffects:
    """The ``analyze_experiment`` path, which feeds the Pareto chart."""

    def test_each_alias_chain_is_one_effect_of_its_full_size(self) -> None:
        """The pseudo-inverse fit gives A:B and C:D half the chain's effect each; report the chain."""
        results = _analyse(_half_fraction())
        effects = results["effects"]
        assert set(effects) == {"A", "B", "C", "D", "A:B + C:D", "A:C + B:D", "A:D + B:C"}
        assert effects["A:B + C:D"] == pytest.approx(TRUE_AB, abs=0.1)
        assert effects["A"] == pytest.approx(TRUE_A, abs=0.1)
        assert results["alias_chains"]["A:B + C:D"] == ["A:B", "C:D"]

    def test_an_anti_alias_is_named_with_its_sign(self) -> None:
        """With D = -ABC the C:D column is minus the A:B column, and the chain is A:B - C:D."""
        effects = _analyse(_half_fraction(generator_sign=-1.0))["effects"]
        assert effects["A:B - C:D"] == pytest.approx(TRUE_AB, abs=0.1)

    def test_a_term_aliased_with_the_mean_has_no_effect(self) -> None:
        """In the 2^(3-1) with C = AB, A:B:C is the constant column: it is the intercept."""
        frame = pd.DataFrame({"A": A[:4], "B": B[:4], "C": A[:4] * B[:4], "y": [41, 27, 35, 20.0]})
        results = _analyse(frame, model="A*B*C", analyses=("effects",))
        assert results["confounded_with_mean"] == ["A:B:C"]
        assert set(results["effects"]) == {"A + B:C", "B + A:C", "C + A:B"}
        assert results["effects"]["A + B:C"] == pytest.approx(-14.5)

    def test_without_aliasing_nothing_changes(self) -> None:
        """A replicated full factorial: effects and errors are exactly twice the fitted ones, and no new keys."""
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({"A": np.tile(A, 2), "B": np.tile(B, 2), "C": np.tile(C, 2)})
        frame["y"] = 3 + 2 * frame["A"] - frame["B"] * frame["C"] + rng.normal(scale=0.2, size=16)
        results = _analyse(frame, analyses=("effects",))
        fit = smf.ols("y ~ (A + B + C)**2", data=frame).fit()
        expected = (2 * fit.params.drop("Intercept")).to_dict()
        assert results["effects"] == pytest.approx(expected)
        assert results["effect_std_errors"] == pytest.approx((2 * fit.bse.drop("Intercept")).to_dict())
        assert "alias_chains" not in results
        assert "confounded_with_mean" not in results

    def test_a_chains_standard_error_is_that_of_the_estimable_sum(self) -> None:
        """Replicate the half fraction so there is error to estimate; the chain's error is its column's."""
        frame = pd.concat([_half_fraction(), _half_fraction()], ignore_index=True)
        frame["y"] += np.random.default_rng(2).normal(scale=0.3, size=len(frame))
        results = _analyse(frame, analyses=("effects",))
        reduced = smf.ols("y ~ A + B + C + D + A:B + A:C + A:D", data=frame).fit()
        assert results["effects"]["A:B + C:D"] == pytest.approx(2 * reduced.params["A:B"])
        assert results["effect_std_errors"]["A:B + C:D"] == pytest.approx(2 * reduced.bse["A:B"])


class TestLenthAndPareto:
    def test_lenth_sees_each_chain_once(self) -> None:
        lenth = _analyse(_half_fraction())["lenth_method"]
        terms = [item["term"] for item in lenth["effects"]]
        assert len(terms) == 7
        assert "A:B + C:D" in terms

    def test_lenth_flags_the_real_chain(self) -> None:
        lenth = _analyse(_half_fraction())["lenth_method"]
        active = {item["term"] for item in lenth["effects"] if item["active_ME"]}
        assert active == {"A", "A:B + C:D"}

    def test_the_pareto_chart_draws_one_full_bar_per_chain(self) -> None:
        spec = ParetoPlot(analysis_results=_analyse(_half_fraction())).to_spec()
        bars = spec.panels[0].layers[0].data  # the positive effects: a row for each term, empty for a negative one
        assert [bar["name"] for bar in bars][:2] == ["A", "A·B + C·D"]
        assert len(bars) == 7
        assert bars[1]["abs_effect"] == pytest.approx(TRUE_AB, abs=0.1)


class TestAliasChains:
    def test_every_column_lands_in_exactly_one_chain(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols("y ~ (A + B + C + D)**2", data=_half_fraction()).fit()
        chains = alias_chains(fit)
        members = [term for chain in chains for term, _ in chain]
        assert sorted(members) == sorted(fit.model.exog_names)

    def test_the_shortest_term_leads_its_chain(self) -> None:
        """A 2^(3-1) with C = AB: the main effect leads, not the interaction aliased with it."""
        frame = pd.DataFrame({"A": A[:4], "B": B[:4], "C": A[:4] * B[:4], "y": [41, 27, 35, 20.0]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols("y ~ A*B*C", data=frame).fit()
        leaders = [chain[0][0] for chain in alias_chains(fit)]
        assert leaders == ["Intercept", "A", "B", "C"]

    def test_the_chain_sum_does_not_depend_on_how_the_fit_split_it(self) -> None:
        """Only the sum is estimable: moving weight between aliased terms leaves it unchanged."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols("y ~ (A + B + C + D)**2", data=_half_fraction()).fit()
        before = estimable_effects(fit).coefficients["A:B + C:D"]
        # fit.params is a new Series on every access, a copy under pandas 3, so writing
        # into it would change nothing: build the shifted fit instead, and check it moved.
        moved = fit.params.copy()
        moved["A:B"] += 1.0
        moved["C:D"] -= 1.0
        shifted = RegressionResultsWrapper(OLSResults(fit.model, moved.to_numpy(), fit.normalized_cov_params))
        assert shifted.params["A:B"] == pytest.approx(fit.params["A:B"] + 1.0)
        assert estimable_effects(shifted).coefficients["A:B + C:D"] == pytest.approx(before)


class TestLmAliasDetection:
    """``lm`` drops only exactly aliased columns, and maps every column to its own term."""

    def test_a_square_in_actual_units_is_correlated_but_not_aliased(self) -> None:
        from process_improve.experiments.structures import Expt

        temperature = np.array([300, 300, 305, 305, 310, 310.0])
        data = Expt(pd.DataFrame({"T": temperature, "y": [10.0, 10.2, 14.1, 13.9, 10.1, 9.9]}))
        model = lm("y ~ T + I(T**2)", data)
        assert "I(T ** 2)" in model._OLS.params.index
        assert model._OLS.rsquared == pytest.approx(0.997, abs=1e-3)
        assert not model.aliasing

    def test_exact_aliases_are_still_found(self) -> None:
        data = pd.DataFrame({"A": A, "B": B, "C": C, "D": A * B * C})
        data["y"] = np.arange(8.0)
        model = lm("y ~ A*B*C*D", data)
        assert "A:B + C:D" in model.get_aliases()

    def test_a_three_level_categorical_factor(self) -> None:
        data = pd.DataFrame([(a, m) for a in (-1.0, 1.0) for m in "abc"] * 2, columns=["A", "M"])
        data["y"] = np.arange(len(data), dtype=float)
        model = lm("y ~ A + M", data)
        assert list(model._OLS.params.index) == ["Intercept", "M[T.b]", "M[T.c]", "A"]
        assert model._OLS.params["M[T.c]"] == pytest.approx(2.0)

    def test_untitled_data_and_no_alias_threshold(self) -> None:
        from process_improve.experiments.structures import Expt

        data = Expt(pd.DataFrame({"A": A[:4], "y": [1.0, 2, 3, 4]}))
        assert lm("y ~ A", data)._OLS.params["A"] == pytest.approx(0.5)
        both = pd.DataFrame({"A": A, "B": A, "y": np.arange(8.0)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kept = lm("y ~ A + B", both, alias_threshold=None)
        assert list(kept._OLS.params.index) == ["Intercept", "A", "B"]

    def test_an_alias_in_actual_units_keeps_its_sign(self) -> None:
        """With A at 10 and 20, ``E = 30 - A`` is a negative alias; the raw dot product (+1600) said positive (#513)."""
        actual = 15 + 5 * A
        data = pd.DataFrame({"A": actual, "B": B, "E": 30 - actual, "y": np.arange(8.0)})
        model = lm("y ~ A + B + E", data)
        assert model.aliasing[("A",)] == [["-", "E"]]
        assert list(model._OLS.params.index) == ["Intercept", "A", "B"]

    def test_zero_one_coding_is_signed_not_a_crash(self) -> None:
        """With 0/1 columns, ``E = 1 - A`` has a zero dot product with A; it used to raise IndexError."""
        data = pd.DataFrame({"A": (A + 1) / 2, "B": (B + 1) / 2, "E": (1 - A) / 2, "y": np.arange(8.0)})
        assert lm("y ~ A + B + E", data).aliasing[("A",)] == [["-", "E"]]

    def test_a_threshold_of_one_means_exact_aliases(self) -> None:
        """``alias_threshold=1.0`` used to make every column an alias of the intercept, then raise."""
        data = pd.DataFrame({"A": A, "B": B, "C": C, "D": A * B * C, "y": np.arange(8.0)})
        exact = lm("y ~ A*B*C*D", data, alias_threshold=1.0)
        assert exact.get_aliases() == lm("y ~ A*B*C*D", data).get_aliases()

    def test_a_negative_generator_aliases_the_intercept_negatively(self) -> None:
        """With D = -ABC the word ABCD is -1 throughout: I = -ABCD."""
        data = pd.DataFrame({"A": A, "B": B, "C": C, "D": -A * B * C, "y": np.arange(8.0)})
        model = lm("y ~ A*B*C*D", data)
        assert model.aliasing[("Intercept",)] == [["-", "A", "B", "C", "D"]]
        assert "A - B:C:D" in model.get_aliases(3)

    def test_a_looser_threshold_aliases_highly_correlated_columns(self) -> None:
        """A threshold below one also catches columns that are correlated but not identical."""
        noisy = A + np.array([0, 0, 0, 0, 0, 0, 0.2, -0.2])
        data = pd.DataFrame({"A": A, "N": noisy, "y": np.arange(8.0)})
        assert np.corrcoef(A, noisy)[0, 1] > 0.99
        assert not lm("y ~ A + N", data).aliasing
        assert lm("y ~ A + N", data, alias_threshold=0.99).aliasing[("A",)] == [["+", "N"]]

    @pytest.mark.parametrize(
        ("formula", "term", "least_squares"),
        [
            pytest.param("y ~ 1", "Intercept", lambda f: f["y"].mean(), id="intercept-only-is-the-mean"),
            pytest.param("y ~ 0 + A", "A", lambda f: (f["A"] * f["y"]).mean(), id="one-factor-no-intercept"),
        ],
    )
    def test_a_one_column_model_fits(self, formula: str, term: str, least_squares: Callable) -> None:
        """A model with one column has nothing to alias: it fits, and reports no aliases."""
        frame = _half_fraction()
        model = lm(formula, gather(A=c(*frame["A"]), y=c(*frame["y"])))
        assert model.get_parameters(drop_intercept=False)[term] == pytest.approx(least_squares(frame))
        assert not model.aliasing
        assert "Aliasing pattern" not in str(summary(model, show=False))

    def test_a_model_without_an_intercept_keeps_every_coefficient(self) -> None:
        """Dropping the intercept from a model that has none is a no-op, not an error."""
        params = lm("y ~ 0 + A + B", _half_fraction()).get_parameters()
        assert list(params.index) == ["A", "B"]
        assert params["A"] == pytest.approx(TRUE_A / 2, abs=0.1)


class TestTheModelObject:
    """The ``Model`` wrapper's title, built by ``lm`` or by hand."""

    def test_a_fitted_model_takes_its_title_from_the_data(self) -> None:
        expt = gather(A=c(*A), y=c(*_half_fraction()["y"]), title="Feed rate trial")
        model = lm("y ~ A", expt)
        assert model.get_title() == "Feed rate trial"
        assert model.name == "Feed rate trial"

    def test_a_model_fitted_on_a_plain_dataframe_has_an_empty_title(self) -> None:
        """``lm`` accepts a plain DataFrame, which has no ``pi_title``; the title and summary must still work."""
        model = lm("y ~ A", _half_fraction())
        assert model.get_title() == ""
        text = str(summary(model, show=False))
        assert text.splitlines()[0].strip() == "OLS Regression Results"
        assert "Residual std error" in text

    def test_a_model_built_by_hand_has_an_empty_title_until_it_has_data(self) -> None:
        """``Model`` starts with ``data=None``; once data is attached, the summary uses its title."""
        fit = smf.ols("y ~ A", data=_half_fraction()).fit()
        model = Model(OLS_instance=fit, model_spec="y ~ A")
        assert model.data is None
        assert model.get_title() == ""
        model.data = gather(A=c(*A), y=c(*_half_fraction()["y"]), title="Feed rate trial")
        assert model.get_title() == "Feed rate trial"
        assert "OLS Regression Results: Feed rate trial" in str(model.summary())


def test_two_columns_of_one_factor_with_the_same_alias_name_it_once() -> None:
    """Labels that no run has give columns of zeros, each an alias of the intercept: the factor lists it once."""
    runs = pd.DataFrame({"A": [-1, 1, -1, 1, -1, 1], "y": [1.0, 3.1, 0.9, 2.8, 1.2, 3.0]})
    runs["G"] = pd.Categorical(["a"] * 6, categories=["a", "b", "c"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lm("y ~ A + G", Expt(runs))
    assert model.aliasing[("G",)] == [["+", "G"], ["+", "Intercept"]]
    assert model.aliasing[("Intercept",)] == [["+", "G"]]
    assert model.get_parameters(drop_intercept=False).index.tolist() == ["Intercept", "A"]
