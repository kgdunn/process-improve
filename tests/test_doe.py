import itertools
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments.designs_factorial import full_factorial
from process_improve.experiments.models import lm, predict, summary
from process_improve.experiments.optimal import optimization_function, point_exchange
from process_improve.experiments.structures import c, create_names, expand_grid, gather, supplement

# ---- Fixtures ----


@pytest.fixture
def structure_data():
    """Provide basic factor data for structure tests."""
    return {
        "A": [-1, +1, -1, +1, 0, +1],
        "B": [-1, -1, +1, +1, 0, 0],
        "C": [4, 5, 6, 4, 6],
        "D": [0, 1, "green"],
        "y": [52, 74, 62, 80, 50, 65],
    }


@pytest.fixture
def half_fraction_model():
    """Provide a half-fraction model for model tests."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    C = A * B
    y = c(41, 27, 35, 20, name="Stability", units="days")
    expt = gather(A=A, B=B, C=C, y=y, title="Half-fraction, using C = A*B")
    return lm("y ~ A*B*C", expt)


@pytest.fixture
def api_dataframe():
    """Load the test_doe1.csv dataset for API usage tests."""
    folder = pathlib.Path(__file__).parents[1] / "src" / "process_improve" / "datasets" / "experiments"
    return pd.read_csv(folder / "test_doe1.csv").set_index("Run order")


# ---- Structure tests ----


def test_create_names() -> None:
    """Create factor names."""
    assert create_names(5) == ["A", "B", "C", "D", "E"]

    assert create_names(3, letters=False) == ["X1", "X2", "X3"]

    assert create_names(3, letters=False, prefix="Q", start_at=9, padded=True) == ["Q09", "Q10", "Q11"]


@pytest.mark.parametrize("bad", [0, -1, -10])
def test_full_factorial_rejects_non_positive_nfactors(bad: int) -> None:
    """``full_factorial(0)`` (or any non-positive count) must raise a clear
    ``ValueError`` rather than falling through into a low-level
    ``ZeroDivisionError`` from numpy (SEC-18 / #267 regression guard).

    The MCP tool wrapper now narrows its ``except`` to a documented set
    that excludes ``ZeroDivisionError``, so an unvalidated bad
    ``n_factors`` would otherwise escape as an uncaught exception and
    be redacted by ``mcp_server._serialise_tool_error``. Validating at
    ``full_factorial``'s entry keeps the actionable message intact.
    """
    with pytest.raises(ValueError, match="nfactors must be >= 1"):
        full_factorial(bad)


@pytest.mark.parametrize(("nfactors", "names"), [(3, ["A", "B"]), (2, ["A", "B", "C"]), (2, ["A", "A"])])
def test_full_factorial_rejects_names_that_do_not_match_nfactors(nfactors: int, names: list[str]) -> None:
    """The names must be nfactors distinct names; a mismatch used to change the design size silently."""
    with pytest.raises(ValueError, match="distinct names"):
        full_factorial(nfactors, names=names)


def test_full_factorial_one_factor_still_works() -> None:
    """``full_factorial(1)`` is the boundary case and must still produce a
    two-row, one-column design.
    """
    cols = full_factorial(1)
    assert len(cols) == 1
    assert list(cols[0].values) == [-1, +1]

    assert create_names(4, letters=False, prefix="Z", start_at=99, padded=True) == [
        "Z099",
        "Z100",
        "Z101",
        "Z102",
    ]


def test_create_factors(structure_data) -> None:
    """Test creating factors with various options."""
    A1 = c(*(structure_data["A"]))
    A2 = c(*(structure_data["A"]), index=["lo", "hi", "lo", "hi", "cp", "hi"])
    B = c(*(structure_data["B"]), name="B")
    C1 = c(*(structure_data["C"]), range=(4, 6))
    C2 = c(*(structure_data["C"]), center=5, range=(4, 6))
    C3 = c(*(structure_data["C"]), lo=4, hi=6)
    C4 = c(*(structure_data["C"]), lo=4, hi=6, name="C4")
    C5 = c([4, 5, 6, 4, 6], lo=4, hi=6, name="C5")
    C6 = c(*(structure_data["C"]), lo=5, hi=6, name="C6")
    y = c(*(structure_data["y"]), name="conversion", units="%")

    assert isinstance(A1, pd.Series)
    assert A1.shape == (6,)
    assert hasattr(A1, "pi_index")
    assert hasattr(A1, "name")

    assert A1.name == "Unnamed [coded]"
    assert hasattr(A1, "pi_lo")
    assert A1.pi_lo == -1
    assert hasattr(A1, "pi_hi")
    assert A1.pi_hi == +1
    assert hasattr(A1, "pi_range")
    assert A1.pi_range[0] == -1
    assert A1.pi_range[1] == +1
    assert hasattr(A1, "pi_center")
    assert A1.pi_center == 0

    assert isinstance(A2.index, pd.Index)
    assert hasattr(A2, "pi_index")
    assert A2.name == "Unnamed [coded]"

    with pytest.raises(IndexError):
        c(*(structure_data["A"]), index=["lo", "hi", "lo", "hi", "cp"])

    assert B.shape == (6,)
    assert B.name == "B [coded]"

    assert C1.pi_range == (4, 6)
    assert C2.pi_center == 5
    assert C2.pi_range == (4, 6)
    assert C3.pi_lo == 4
    assert C3.pi_hi == 6
    assert C4.pi_lo == 4
    assert C4.pi_hi == 6
    assert C5.pi_hi == 6
    assert C5.name == "C5"

    # User says the low is 5, but the minimum is actually different
    assert C6.pi_lo == 5
    assert C6.pi_range == (5, 6)

    # "green" is an entry too (#513: it used to be dropped silently), so D is categorical.
    D = c(*(structure_data["D"]))
    assert list(D.values) == [0, 1, "green"]
    assert D.pi_numeric is False

    assert len(y) == 6
    assert y.name == "conversion [%]"


def test_column_math(structure_data) -> None:
    """Test column multiplication."""
    A = c(*(structure_data["A"]))
    B = c(*(structure_data["B"]), name="B")
    C1 = A * B
    C2 = B * A

    assert np.all(C1.values == [+1, -1, -1, +1, 0, 0])
    assert np.all(C1.index == A.index)
    assert np.all(C2.values == [+1, -1, -1, +1, 0, 0])
    assert np.all(C2.index == A.index)


def test_gather(structure_data) -> None:
    """Test gathering factors into an experiment."""
    A = c(*(structure_data["A"]))
    B = c(*(structure_data["B"]))
    y = c(*(structure_data["y"]), name="conversion")

    expt = gather(A=A, B=B, y=y)
    assert expt.shape == (6, 3)

    expt = gather(A=A, B=B, y=y, title="Testing expt name")

    # Eventually this method must go to the "DF" class; currently in the
    # model class; not really appropriate there.
    assert expt.get_title() == "Testing expt name"


def test_gather_multicolumn_dataframe_input() -> None:
    """A multi-column DataFrame input is gathered into prefixed columns."""
    y = c(10.0, 11.0, 12.0, name="y")
    block = pd.DataFrame({"lo": [1, 0, 1], "hi": [0, 1, 0]})
    expt = gather(cat=block, y=y)
    assert expt.shape == (3, 3)
    assert {"cat_lo", "cat_hi", "y"} == set(expt.columns)


def test_gather_single_column_dataframe_keeps_key() -> None:
    """A single-column DataFrame keeps the kwarg name as its column name."""
    y = c(1.0, 2.0, 3.0, name="y")
    block = pd.DataFrame({"whatever": [4.0, 5.0, 6.0]})
    expt = gather(x=block, y=y)
    assert "x" in expt.columns
    assert list(expt["x"]) == [4.0, 5.0, 6.0]


def test_gather_rejects_mismatched_lengths() -> None:
    """Inputs with different numbers of rows cannot be merged."""
    a = pd.Series([1, 2, 3])
    b = pd.Series([4, 5, 6, 7])
    with pytest.raises(ValueError, match="same length"):
        gather(A=a, B=b)


def test_gather_of_many_columns_is_one_frame_that_takes_a_column_without_a_warning() -> None:
    """A hundred and fifty columns are gathered into one frame, not one block each that pandas warns of."""
    expt = gather(**{f"x{i}": [float(i), -1.0] for i in range(150)})
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        expt.insert(0, "RunOrder", [1, 2])
    assert list(expt.columns[:3]) == ["RunOrder", "x0", "x1"]
    assert expt["x149"].tolist() == [149.0, -1.0]


def test_gather_of_nothing_is_an_empty_frame() -> None:
    """With no columns there is nothing to make a frame from: the frame is empty, with its metadata."""
    expt = gather(title="empty")
    assert expt.shape == (0, 0)
    assert expt.pi_title == "empty"
    assert expt.pi_source["anything"] == ""


def test_forg_supports_arbitrary_precision() -> None:
    """forg() formats with any precision instead of raising for prec not in {3, 4}."""
    from process_improve.experiments.models import forg

    assert forg(123.456, 3).strip() == "123.456"
    assert forg(123.4567, 4).strip() == "123.4567"
    # prec=2 previously raised NotImplementedError
    assert forg(1.23456, 2).strip() == "1.23"
    # The g-format branch handles very large and very small magnitudes.
    assert "e+" in forg(5e6, 3).strip().lower()
    assert "e-" in forg(1e-6, 3).strip().lower()


# ---- Model tests ----


def test_half_fraction(half_fraction_model) -> None:
    """Testing attributes for the half-fraction model."""
    assert half_fraction_model.nobs == 4
    assert half_fraction_model.df_resid == 0
    beta = half_fraction_model.get_parameters(drop_intercept=False)

    assert beta["A"] == pytest.approx(-7.25)
    assert beta["B"] == pytest.approx(-3.25)
    assert beta["C"] == pytest.approx(-0.25)
    assert beta["Intercept"] == pytest.approx(30.75)
    assert half_fraction_model.get_aliases() == ["A + B:C", "B + A:C", "C + A:B"]

    for resid in half_fraction_model.residuals:
        assert resid == pytest.approx(0.0)


# ---- API usage tests ----


@pytest.mark.skip(reason="Figure out StringArray in pandas")
def test_case_1(api_dataframe) -> None:
    """Test case 1 with real-world data."""
    df1 = api_dataframe
    index = df1.index
    C = c(
        df1["C"],
        lo=df1["C"].min(),
        hi=df1["C"].max(),
        index=index,
        name="C",
    )
    M = c(df1["M"], levels=df1["M"].unique(), name="M")
    V = c(df1["V"], lo=df1["V"].min(), hi=df1["V"].max(), name="V")
    B = c(df1["B"], name="B")
    assert B.pi_levels["B"] == ["Ard", "Eme"]

    y = df1["y"]

    expt = gather(C=C, M=M, V=V, B=B, y=y)
    assert np.all(C.index == M.index)

    _ = lm("np.log10(y) ~ C*M*B*V", expt)


def test_aliasing() -> None:
    """Test aliasing detection in models."""
    d4 = c(24, 48, 36, 36, 60, units="hours", lo=24, high=48)
    y4 = c(31, 65, 52, 54, 69)
    expt4 = gather(d=d4, y=y4, title="RW units")
    model4 = lm("y ~ d + I(np.power(d, 2))", data=expt4)
    assert len(model4.aliasing) == 0

    model5 = lm("y ~ d + I(np.power(d, 2))", data=expt4, alias_threshold=0.99)
    assert len(model5.aliasing) == 2


def test_realworld_coded() -> None:
    """Test conversion between real-world and coded units."""
    c1 = c(2.5, 3, 2.5, 3, center=2.75, range=[2.5, 3], name="cement")
    c1_coded = c1.to_coded()
    assert c1_coded.to_list() == [-1.0, 1.0, -1.0, 1.0]

    c2 = c(
        [-1.0, -1.0, +1.0, +1.0],
        center=2.75,
        range=[2.5, 3],
        name="cement",
        coded=True,
    )
    c2_rw = c2.to_realworld()
    assert c2_rw.to_list() == [2.5, 2.5, 3.0, 3.0]


# ---- Model tests (improving experiments/models.py coverage) ----


def test_model_summary_output() -> None:
    """Model.summary() should return a summary object with tables."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y, title="Summary test")
    model = lm("y ~ A + B", expt)
    smry = model.summary(print_to_screen=False)
    assert smry is not None
    assert len(smry.tables) >= 2


def test_model_summary_leaves_out_the_time_of_the_call() -> None:
    """Two summaries of one fit are the same text: statsmodels' Date and Time cells are left out (#952)."""
    expt = gather(A=c(-1, +1, -1, +1), B=c(-1, -1, +1, +1), y=c(52, 74, 62, 80, name="yield"))
    text = str(lm("y ~ A + B", expt).summary())
    assert "Date:" not in text
    assert "Time:" not in text
    # The cells beside and below them are kept.
    for label in ("Prob (F-statistic):", "Log-Likelihood:", "No. Observations:", "Residual std error", "BIC:"):
        assert label in text


def test_model_summary_with_name() -> None:
    """Model.summary() with a model name should include it in the title."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y, title="Named model")
    model = lm("y ~ A + B", expt, name="CustomName")
    smry = model.summary(print_to_screen=False)
    # The summary title should contain the custom name
    assert "CustomName" in str(smry)


def test_model_get_parameters() -> None:
    """get_parameters should return coefficients, optionally without intercept."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y)
    model = lm("y ~ A + B", expt)

    params_no_intercept = model.get_parameters(drop_intercept=True)
    assert "Intercept" not in params_no_intercept.index

    params_with_intercept = model.get_parameters(drop_intercept=False)
    assert "Intercept" in params_with_intercept.index
    # For y = [52, 74, 62, 80], A = [-1,1,-1,1], B = [-1,-1,1,1]:
    # intercept = mean = 67, A effect = (74+80-52-62)/4 = 10, B effect = (62+80-52-74)/4 = 4
    assert params_with_intercept["A"] == pytest.approx(10.0, abs=1e-6)
    assert params_with_intercept["B"] == pytest.approx(4.0, abs=1e-6)


def test_model_get_factor_names() -> None:
    """get_factor_names should return factors at the requested interaction level."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y)
    model = lm("y ~ A*B", expt)

    level1 = model.get_factor_names(level=1)
    assert "A" in level1
    assert "B" in level1

    level2 = model.get_factor_names(level=2)
    assert len(level2) == 1  # A:B interaction


def test_model_get_response_name() -> None:
    """get_response_name should return the response variable name."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y)
    model = lm("y ~ A + B", expt)
    assert model.get_response_name() == "y"


def test_model_str() -> None:
    """str(model) should return the formula description."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y)
    model = lm("y ~ A + B", expt)
    desc = str(model)
    assert "A" in desc
    assert "B" in desc


def test_predict_function() -> None:
    """predict() should make predictions from the model."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y)
    model = lm("y ~ A + B", expt)

    pred = predict(model, A=[0], B=[0])
    assert pred[0] == pytest.approx(67.0, abs=1e-6)

    pred_hi = predict(model, A=[1], B=[1])
    assert pred_hi[0] == pytest.approx(81.0, abs=1e-6)


def test_summary_function_with_aliasing() -> None:
    """The standalone summary() function should include aliasing info."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    C = A * B
    y = c(41, 27, 35, 20, name="Stability", units="days")
    expt = gather(A=A, B=B, C=C, y=y, title="Half-fraction")
    model = lm("y ~ A*B*C", expt)

    smry = summary(model, show=False, aliasing_up_to_level=2)
    smry_str = str(smry)
    assert "Aliasing pattern" in smry_str


def test_model_get_aliases_websafe() -> None:
    """get_aliases with websafe=True should return HTML-formatted strings."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    C = A * B
    y = c(41, 27, 35, 20, name="Stability")
    expt = gather(A=A, B=B, C=C, y=y)
    model = lm("y ~ A*B*C", expt)

    aliases = model.get_aliases(websafe=True)
    for alias_str in aliases:
        assert "<span" in alias_str


def test_model_get_aliases_empty() -> None:
    """get_aliases should return empty list when there is no aliasing."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    y = c(52, 74, 62, 80, name="yield")
    expt = gather(A=A, B=B, y=y)
    model = lm("y ~ A + B", expt)
    assert model.get_aliases() == []


# ---- Structure tests (improving experiments/structures.py coverage) ----


def test_expand_grid_basic() -> None:
    """expand_grid should create all combinations of factor levels."""
    A = c(-1, +1)
    B = c(-1, +1)
    result = expand_grid(A=A, B=B)
    assert len(result) == 2  # 2 columns
    assert len(result[0]) == 4  # 2^2 = 4 rows


def test_expand_grid_three_factors() -> None:
    """expand_grid with 3 factors should produce 2^3 = 8 rows."""
    A = c(-1, +1)
    B = c(-1, +1)
    C_factor = c(-1, +1)
    result = expand_grid(A=A, B=B, C=C_factor)
    assert len(result) == 3
    assert len(result[0]) == 8


def test_supplement_function() -> None:
    """Supplement should carry over kwargs to a new Column from existing values."""
    A = c(-1, +1, -1, +1)
    A_supp = supplement(A, name="Feed rate", units="g/min", lo=-1, hi=1)
    assert A_supp.pi_name == "Feed rate"
    assert A_supp.pi_units == "g/min"
    assert len(A_supp) == 4


def test_full_factorial_default_names() -> None:
    """full_factorial should create a 2^k design with default factor names."""
    result = full_factorial(3)
    assert len(result) == 3  # 3 factors
    assert len(result[0]) == 8  # 2^3 = 8 runs


def test_full_factorial_custom_names() -> None:
    """full_factorial with custom names should use provided names."""
    result = full_factorial(2, names=["Temp", "Pressure"])
    assert len(result) == 2
    assert result[0].pi_name == "Temp"
    assert result[1].pi_name == "Pressure"
    assert len(result[0]) == 4  # 2^2 = 4 runs


def test_column_division() -> None:
    """Column division should work element-wise."""
    A = c(2.0, 4.0, 6.0)
    B = c(1.0, 2.0, 3.0)
    result = A / B
    assert np.allclose(result.values, [2.0, 2.0, 2.0])


def test_column_addition() -> None:
    """Column addition should work element-wise."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    result = A + B
    assert np.allclose(result.values, [-2, 0, 0, 2])


def test_column_to_coded_already_coded() -> None:
    """to_coded on already-coded column should return the same values."""
    A = c(-1, +1, 0, name="A")
    coded = A.to_coded()
    assert np.allclose(coded.values, A.values)


def test_column_to_realworld_not_coded() -> None:
    """to_realworld on a real-world column should return the same values."""
    A = c(100, 200, 150, lo=100, hi=200, name="Temp", units="C")
    rw = A.to_realworld()
    assert np.allclose(rw.values, A.values)


def test_column_with_units_name() -> None:
    """Column with units should format name correctly."""
    A = c(100, 200, lo=100, hi=200, name="Temp", units="C")
    assert "C" in A.name
    assert "Temp" in A.name


def test_column_categorical_with_levels() -> None:
    """Column with explicit levels should store them."""
    D = c(0, 1, 0, 1, levels=(0, 1))
    assert hasattr(D, "pi_levels")


def test_column_categorical_levels_missing_value_raises() -> None:
    """c() must error if a value is not in the explicit levels list."""
    with pytest.raises(ValueError, match="not in levels"):
        c("A", "B", "C", levels=["A", "B"])


def test_column_categorical_levels_all_present_ok() -> None:
    """c() should accept input when every value is covered by levels."""
    D = c("A", "B", "A", levels=["A", "B", "C"])
    assert hasattr(D, "pi_levels")
    assert D.pi_levels[D.pi_name] == ["A", "B", "C"]


def test_column_categorical_levels_list_arg_validated() -> None:
    """A list arg whose elements are not in levels should raise."""
    with pytest.raises(ValueError, match="not in levels"):
        c(["A", "B", "C"], levels=["A", "B"])


def test_column_categorical_levels_skips_nan() -> None:
    """NaN entries should be ignored by the levels-membership check."""
    D = c(0, 1, float("nan"), levels=(0, 1))
    assert hasattr(D, "pi_levels")


def test_gather_drops_missing_values() -> None:
    """Gather should drop rows with any NaN values."""
    A = c(-1, +1, -1, +1, float("nan"))
    B = c(-1, -1, +1, +1, 0)
    expt = gather(A=A, B=B)
    assert expt.shape[0] == 4  # NaN row dropped


def test_expt_repr() -> None:
    """Expt repr should include title and dimensions."""
    A = c(-1, +1, -1, +1)
    B = c(-1, -1, +1, +1)
    expt = gather(A=A, B=B, title="My experiment")
    r = repr(expt)
    assert "My experiment" in r
    assert "4 experiments" in r


# ---- Optimal design tests (experiments/optimal.py) ----


def test_optimization_function_basic() -> None:
    """optimization_function should return the negative log determinant of X'X."""
    X = pd.DataFrame([[-1, -1], [1, -1], [-1, 1], [1, 1]])
    result = optimization_function(X)
    assert np.isfinite(result)


def test_optimization_function_singular() -> None:
    """optimization_function should return inf for singular designs."""
    X = pd.DataFrame([[1, 1], [1, 1], [1, 1]])
    result = optimization_function(X)
    assert result == float(np.inf)


def test_point_exchange_simple() -> None:
    """point_exchange should select a near-optimal subset of candidate points."""
    # Create a full factorial as the candidate set
    rng = np.random.default_rng(42)
    candidates = pd.DataFrame(rng.choice([-1, 0, 1], size=(20, 2)), columns=["A", "B"])
    candidates = pd.concat([candidates, pd.DataFrame([[-1, -1], [1, -1], [-1, 1], [1, 1]], columns=["A", "B"])])
    design, d_opt = point_exchange(candidates, number_points=4)
    assert design.shape[0] == 4
    assert design.shape[1] == 2
    assert np.isfinite(d_opt)


def test_point_exchange_always_returns_requested_run_count() -> None:
    """point_exchange returns exactly number_points rows for every shuffle (deflake).

    The exchange loop grows the design only when an addition improves the
    criterion, and a candidate consumed by a replacement is never considered
    for addition, so before the greedy completion step an unlucky shuffle
    ended below number_points on roughly 1 to 2% of unseeded runs (the
    intermittent `assert 3 >= 4` in the D-optimal dispatch test).
    """
    # The 3^3 grid, first column changing fastest (the row order the seeds below were found with).
    grid = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)))[:, ::-1]
    candidates = pd.DataFrame(grid, columns=["A", "B", "C"])
    # Seeds 122, 146, 199, 319, and 338 all ended with 3 rows before the greedy
    # completion step was added, so they exercise the completion path directly;
    # the leading range guards the ordinary no-shortfall path.
    for random_state in [*range(10), 122, 146, 199, 319, 338]:
        design, d_opt = point_exchange(candidates, number_points=4, random_state=random_state)
        assert design.shape[0] == 4
        assert np.isfinite(d_opt)


@pytest.mark.parametrize("dtype", [int, float])
def test_lm_fits_a_numpy_call_on_integer_columns_in_floats(dtype: type) -> None:
    """``np.reciprocal`` keeps an integer's type, so integer x once fitted 1/2 as 0 (#801)."""
    x = np.array([1, 2, 4, 1, 2, 4], dtype=dtype)
    data = pd.DataFrame({"x": x, "y": 3.0 + 10.0 / x})
    model = lm("y ~ np.reciprocal(x)", data)
    assert model.get_parameters().loc["np.reciprocal(x)"] == pytest.approx(10.0)
    assert np.asarray(predict(model, x=np.array([2, 4]))) == pytest.approx([8.0, 5.5])
    assert np.asarray(predict(model, x=[2, 4])) == pytest.approx([8.0, 5.5])
    assert np.asarray(predict(model, x=2)) == pytest.approx([8.0])
    assert data["x"].dtype == dtype, "the caller's frame keeps its integer column"


def test_lm_reads_a_column_as_a_float_only_inside_a_numpy_call() -> None:
    """A level named like the column, or a numpy call inside ``C()``, does not keep the column an integer."""
    data = pd.DataFrame({"g": ["x", "w"] * 4, "x": [1, 2, 4, 1, 2, 4, 1, 2]})
    data["y"] = 3.0 + 10.0 / data["x"] + (data["g"] == "w")
    model = lm('y ~ C(g, Treatment(reference="x")) + np.reciprocal(x)', data)
    assert model.get_parameters().loc["np.reciprocal(x)"] == pytest.approx(10.0)
    levels = lm("y ~ C(np.reciprocal(x))", data).get_parameters().index
    assert len(levels) == 2, "1, 1/2 and 1/4 are three levels, not the two of 1 // x"


def test_predict_casts_a_column_fitted_under_a_stand_in_name() -> None:
    """A column named ``Sum``, which ``C(g, Sum)`` calls, is fitted as ``Sum_``: predict casts it all the same."""
    data = pd.DataFrame({"g": list("abababab"), "Sum": [1, 2, 4, 1, 2, 4, 1, 2]})
    data["y"] = 3.0 + 10.0 / data["Sum"]
    model = lm("y ~ C(g, Sum) + np.reciprocal(Sum)", data)
    as_int, as_float = (np.asarray(predict(model, g=["a"], Sum=[value])) for value in (2, 2.0))
    assert as_int == pytest.approx(as_float)


# ---- The aliases of a factor of labels, and a threshold below one (EX5-16) ----
def test_the_alias_of_a_factor_of_labels_is_shown() -> None:
    """The summary printed "cat[T.lo]" alone, though A is the same column with its sign turned."""
    runs = pd.DataFrame({"A": [-1.0, 1.0] * 4, "cat": ["lo", "hi"] * 4, "B": [-1.0, -1.0, 1.0, 1.0] * 2})
    runs["y"] = [1.0, 3.0, 2.0, 4.0, 1.0, 3.5, 2.0, 4.0]
    model = lm("y ~ cat + A + B", runs)
    assert model.get_aliases(drop_intercept=False) == ["Intercept", "cat[T.lo] - A", "B"]
    assert "cat[T.lo] - A" in str(summary(model, show=False))


def test_each_label_shows_its_own_alias_and_not_that_of_another() -> None:
    """Three labels: X is 1 at "c" alone, so it is the column of "c" and not that of "b"."""
    runs = pd.DataFrame({"L": list("abcabcabc")})
    runs["X"] = (runs["L"] == "c") * 1.0
    runs["y"] = np.arange(9.0) ** 1.5
    model = lm("y ~ L + X", runs)
    assert model.get_aliases() == ["L[T.b]", "L[T.c] + X"]
    assert dict(model.aliasing) == {("L",): [["+", "X"]], ("X",): [["+", "L"]]}


def test_a_label_with_a_colon_in_its_name_keeps_its_alias() -> None:
    runs = pd.DataFrame({"mix": ["1:1", "2:1"] * 4, "A": [1.0, -1.0] * 4, "y": np.arange(8.0) ** 1.5})
    assert lm("y ~ mix + A", runs).get_aliases() == ["mix[T.2:1] - A"]


def test_with_a_lower_threshold_only_an_alias_of_a_column_that_is_kept_is_dropped() -> None:
    """Correlations of 0.775 (A, D), 0.775 (D, E) and 0.5 (A, E): E went with D, though it is no alias of A."""
    wanted = np.array([[1.0, 0.775, 0.5], [0.775, 1.0, 0.775], [0.5, 0.775, 1.0]])
    noise = np.random.default_rng(0).normal(size=(12, 3))
    white = np.linalg.qr(noise - noise.mean(axis=0))[0]
    runs = pd.DataFrame(white @ np.linalg.cholesky(wanted).T, columns=["A", "D", "E"])
    np.testing.assert_allclose(np.corrcoef(runs.T), wanted, atol=1e-12)
    runs["y"] = 1 + 2 * runs["A"] + 3 * runs["E"]
    model = lm("y ~ A + D + E", runs, alias_threshold=0.7)
    assert model.get_aliases() == ["A + D", "E + D"]
    assert model.get_parameters().to_dict() == pytest.approx({"A": 2.0, "E": 3.0})
    assert lm("y ~ A + D + E", runs).get_aliases() == []


def test_without_a_threshold_nothing_is_dropped_and_no_alias_is_shown() -> None:
    runs = pd.DataFrame({"A": [-1.0, 1.0] * 4, "cat": ["lo", "hi"] * 4, "y": np.arange(8.0) ** 1.5})
    model = lm("y ~ cat + A", runs, alias_threshold=None)
    assert model.get_aliases() == []
    assert list(model.get_parameters().index) == ["cat[T.lo]", "A"]
