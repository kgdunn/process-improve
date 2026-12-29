"""Input validation for :class:`TPLS`: what a fit accepts, and how it refuses the rest.

Every test here uses a 20-blend, 4-material synthetic set that fits in milliseconds, so
the guards are pinned without loading the pyphi example data.
"""

from __future__ import annotations

import copy
import itertools
import re
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from process_improve.multivariate.methods import (
    MBPLS,
    PLS,
    TPLS,
    DataFrameDict,
    InversionRules,
    MCUVScaler,
    NotEnoughVarianceError,
    SpecificationWarning,
    epsqrt,
    make_tpls_scorer,
)


def _synthetic(seed: int = 0) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, pd.DataFrame]]]:
    """Return a D matrix and its F, Z and Y blocks: 20 blends of 4 materials, one group "G"."""
    rng = np.random.default_rng(seed)
    n_blends, n_materials = 20, 4
    index = [f"blend{i}" for i in range(n_blends)]
    materials = [f"mat{j}" for j in range(n_materials)]
    d_matrix = {"G": pd.DataFrame(rng.normal(size=(n_materials, 3)), index=materials, columns=list("pqr"))}
    blocks = {
        "F": {"G": pd.DataFrame(rng.random((n_blends, n_materials)), index=index, columns=materials)},
        "Z": {"Z1": pd.DataFrame(rng.normal(size=(n_blends, 2)), index=index, columns=["z1", "z2"])},
        "Y": {"Y1": pd.DataFrame({"y": rng.normal(size=n_blends)}, index=index)},
    }
    return d_matrix, blocks


def _with_first_column_renamed(block: str, group: str) -> DataFrameDict:
    """Return the synthetic blocks, with the first column of one group renamed to "renamed"."""
    _, blocks = _synthetic()
    frame = blocks[block][group]
    blocks[block][group] = frame.rename(columns={frame.columns[0]: "renamed"})
    return DataFrameDict(blocks)


def _fit(model: TPLS, data: object) -> object:
    return model.fit(data)


def _diagnose(model: TPLS, data: object) -> object:
    return model.diagnose(data)


def _score(model: TPLS, data: object) -> object:
    return make_tpls_scorer()(model, data)


def _score_given_y(model: TPLS, data: object, y: object) -> object:
    # The scorer is built inside the test, so the mutation run counts the test as one that reaches it.
    return make_tpls_scorer()(model, data, y)


@pytest.mark.parametrize(
    ("d_matrix", "message"),
    [
        (None, r"^d_matrix must be a dict of DataFrames; got NoneType\.$"),
        ({"G": np.eye(2)}, r"^d_matrix must contain pandas DataFrames as values\.$"),
    ],
    ids=["d-matrix-not-a-dict", "d-matrix-holds-an-array"],
)
def test_fit_refuses_an_invalid_d_matrix(d_matrix: object, message: str) -> None:
    """``fit`` checks ``d_matrix``, which the constructor stores unchecked, as sklearn requires (#1071).

    The range checks on ``n_components``, ``max_iter`` and ``tol`` are tested across the family in
    ``test_sklearn_compat.py``.
    """
    model = TPLS(n_components=2, d_matrix=d_matrix)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=message):
        _fit(model, DataFrameDict(_synthetic()[1]))


@pytest.mark.parametrize(
    ("action", "data", "error", "message"),
    [
        (_fit, _synthetic()[1], TypeError, r"^X must be a DataFrameDict; got dict\.$"),
        (_diagnose, _synthetic()[1], TypeError, r"^X must be a DataFrameDict; got dict\.$"),
        (
            _fit,
            DataFrameDict({**_synthetic()[1], "F": {**_synthetic()[1]["F"], "H": _synthetic()[1]["F"]["G"]}}),
            ValueError,
            r"^The keys in F must match the keys in D\.$",
        ),
        (
            _fit,
            DataFrameDict({**_synthetic()[1], "Y": {**_synthetic()[1]["Y"], "Y2": _synthetic(1)[1]["Y"]["Y1"]}}),
            ValueError,
            r"^TPLS fits one Y block; got \['Y1', 'Y2'\]\.$",
        ),
        (
            _fit,
            DataFrameDict({**_synthetic()[1], "Y": {}}),
            ValueError,
            r"^TPLS fits one Y block; got \[\]\.$",
        ),
        (
            _diagnose,
            _with_first_column_renamed("F", "G"),
            ValueError,
            r"^Columns in block F, group \[G\] must match training data column names for each material\.$",
        ),
        (
            _diagnose,
            _with_first_column_renamed("Z", "Z1"),
            ValueError,
            r"^Column names in block Z, group \[Z1\] must match training data column names\.$",
        ),
        (
            _score,
            DataFrameDict({**_synthetic()[1], "Y": {}}),
            ValueError,
            r'^X\["Y"\] must contain at least one block to score a TPLS model\.$',
        ),
    ],
    ids=[
        "fit-a-plain-dict",
        "diagnose-a-plain-dict",
        "fit-an-F-group-that-D-lacks",
        "fit-two-Y-blocks",
        "fit-no-Y-block",
        "diagnose-a-renamed-F-column",
        "diagnose-a-renamed-Z-column",
        "score-without-a-Y-block",
    ],
)
def test_malformed_data_is_refused(
    action: Callable[[TPLS, object], object], data: object, error: type[Exception], message: str
) -> None:
    """Each entry point names what is wrong with the data it was handed."""
    d_matrix, blocks = _synthetic()
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    with pytest.raises(error, match=message):
        action(model, data)


@pytest.mark.parametrize(
    ("f_materials", "d_materials", "message"),
    [
        (
            ["mat0", "matZ", "mat2", "matX"],
            ["mat0", "mat1", "mat2", "mat3"],
            (
                """F["G"] has materials that d_matrix["G"] does not have: ['matZ', 'matX']. """
                "Each column of F is paired with the row of d_matrix of the same name."
            ),
        ),
        (
            ["mat1", "mat0"],
            ["mat3", "mat1", "mat0", "mat2"],
            (
                """d_matrix["G"] has materials that F["G"] has no column for: ['mat3', 'mat2']. """
                "Give a material that no blend uses a column of zeros in F."
            ),
        ),
        (
            ["mat0", "mat1", "mat2"],
            ["mat0", "mat1", "mat2", "mat1"],
            """d_matrix["G"] names a material more than once: ['mat1'].""",
        ),
    ],
    ids=["materials-of-f-that-d-lacks", "materials-of-d-that-f-lacks", "a-material-d-names-twice"],
)
def test_materials_of_f_and_d_that_do_not_pair_by_name_are_refused(
    f_materials: list[str], d_materials: list[str], message: str
) -> None:
    """#1197: each column of F is paired with the row of D of the same name, and a material with no pair is named.

    They were paired by position, so a material of F that D lacks was fitted with another material's
    properties, and a material of D that F lacks failed on mismatched shapes. The materials are named
    in the order F or D gives them.
    """
    d_matrix, blocks = _synthetic()
    d_matrix["G"].index = d_materials
    blocks["F"]["G"] = blocks["F"]["G"].iloc[:, : len(f_materials)].set_axis(f_materials, axis=1)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))


def test_a_material_of_d_no_blend_uses_fits_with_a_column_of_zeros_in_f() -> None:
    """#1197: a material of D that no training blend uses still fits, with a column of zeros in F, in any order.

    Its F column has no variation, so the fit leaves it out of F with a warning that names it.
    """
    d_matrix, blocks = _synthetic()
    d_matrix["G"].loc["unused"] = [0.1, 0.2, 0.3]
    blocks["F"]["G"]["unused"] = 0.0
    shuffled = copy.deepcopy(blocks)
    shuffled["F"]["G"] = shuffled["F"]["G"][["unused", "mat3", "mat1", "mat0", "mat2"]]
    with pytest.warns(UserWarning, match=r"unused"):
        model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    with pytest.warns(UserWarning, match=r"unused"):
        other = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(shuffled))

    np.testing.assert_allclose(other.t_scores_super, model.t_scores_super, atol=1e-10)
    np.testing.assert_allclose(other.diagnose(DataFrameDict(shuffled)).t_scores_super, model.t_scores_super, atol=1e-10)


def test_skipping_f_preprocessing_uses_the_f_block_as_given() -> None:
    """A pre-scaled F with ``skip_f_matrix_preprocessing`` fits and diagnoses like raw F without it."""
    d_matrix, blocks = _synthetic()
    prescaled = copy.deepcopy(blocks)
    prescaled["F"]["G"] = MCUVScaler().fit_transform(blocks["F"]["G"])

    internal = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    as_given = TPLS(n_components=2, d_matrix=d_matrix, skip_f_matrix_preprocessing=True)
    as_given.fit(DataFrameDict(copy.deepcopy(prescaled)))

    np.testing.assert_allclose(as_given.t_scores_super, internal.t_scores_super, rtol=1e-10)
    np.testing.assert_allclose(
        as_given.diagnose(DataFrameDict(prescaled)).t_scores_super,
        internal.diagnose(DataFrameDict(blocks)).t_scores_super,
        rtol=1e-10,
    )


@pytest.mark.parametrize("skip_f", [False, True], ids=["F-scaled", "F-as-is"])
def test_int64_columns_fit_like_the_same_values_as_float64(skip_f: bool) -> None:
    """int64 columns in every block are accepted, and fit exactly as their float64 copies do.

    The dtype check promised "float64 or int64" but tested for ``np.dtypes.IntDType``,
    which is the C ``int`` (int32), so every int64 column was refused. Accepting them
    also needs float working copies: with ``skip_f_matrix_preprocessing`` an all-integer
    F group reached the in-place deflation as an integer array.
    """
    d_matrix, blocks = _synthetic()
    rng = np.random.default_rng(1)
    d_matrix["G"]["grade"] = rng.integers(1, 4, size=4)
    f_group = blocks["F"]["G"]
    blocks["F"]["G"] = pd.DataFrame(
        rng.integers(0, 5, size=f_group.shape), index=f_group.index, columns=f_group.columns
    )
    blocks["Z"]["Z1"]["setting"] = rng.integers(0, 5, size=20)
    blocks["Y"]["Y1"]["rating"] = rng.integers(1, 10, size=20)
    assert set(blocks["F"]["G"].dtypes) == {np.dtype("int64")}

    as_float_d = {key: frame.astype(float) for key, frame in d_matrix.items()}
    as_float = {block: {key: frame.astype(float) for key, frame in groups.items()} for block, groups in blocks.items()}

    with_ints = TPLS(2, d_matrix, skip_f_matrix_preprocessing=skip_f).fit(DataFrameDict(copy.deepcopy(blocks)))
    with_floats = TPLS(2, as_float_d, skip_f_matrix_preprocessing=skip_f).fit(DataFrameDict(as_float))

    np.testing.assert_allclose(with_ints.t_scores_super, with_floats.t_scores_super, rtol=1e-12)
    np.testing.assert_allclose(
        with_ints.diagnose(DataFrameDict(blocks)).hat["Y1"],
        with_floats.diagnose(DataFrameDict(as_float)).hat["Y1"],
        rtol=1e-12,
    )


def test_a_text_column_is_still_refused_by_name() -> None:
    """Only float64 and int64 are numbers TPLS can use: a text column is named in the error."""
    d_matrix, blocks = _synthetic()
    blocks["Z"]["Z1"]["operator"] = ["A", "B"] * 10
    with pytest.raises(ValueError, match=r"must be of type float64 or int64\. Bad columns: \['operator'\]"):
        TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))


def test_a_non_string_group_name_fits_when_d_and_f_use_the_same_one() -> None:
    """A group name is a label, so an integer one works as long as D and F agree on it.

    The key check compared ``str(key)`` from D against F while the per-group check and
    the fit itself used the raw key, so no non-string group name could ever fit: matching
    integer keys failed the first check, and a string "1" in F against an integer 1 in D
    failed the second with a message saying F had no group '1'.
    """
    d_matrix, blocks = _synthetic()
    numbered_d = {1: d_matrix["G"]}
    numbered = {**blocks, "F": {1: blocks["F"]["G"]}}

    model = TPLS(n_components=2, d_matrix=numbered_d).fit(DataFrameDict(numbered))
    reference = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    np.testing.assert_allclose(model.t_scores_super, reference.t_scores_super, rtol=1e-12)
    np.testing.assert_allclose(model.diagnose(DataFrameDict(numbered)).hat["Y1"], reference.hat["Y1"], rtol=1e-10)

    # The string "1" is a different label from the integer 1, and is refused as one.
    mismatched = {**blocks, "F": {"1": blocks["F"]["G"]}}
    with pytest.raises(ValueError, match=r"^The keys in F must match the keys in D\.$"):
        TPLS(n_components=2, d_matrix=numbered_d).fit(DataFrameDict(mismatched))


def test_a_row_with_no_y_value_is_predicted_from_its_materials() -> None:
    """#709: a material not yet tested for anything fitted to 500 iterations and turned every value NaN.

    Each product is one material (F is the identity), and M7 has no Y value at all. Its row
    now carries no Y information (u = 0), so the fit converges, and M7 is predicted from its
    D row through F, as a row with only some Y values missing already was.
    """
    rng = np.random.default_rng(0)
    materials = [f"M{i}" for i in range(8)]
    d = pd.DataFrame(rng.normal(size=(8, 5)), index=materials, columns=[f"p{j}" for j in range(5)])
    f = pd.DataFrame(np.eye(8), index=materials, columns=materials)
    y = pd.DataFrame(rng.normal(size=(8, 2)), index=materials, columns=["y1", "y2"])
    y.loc["M7"] = np.nan
    model = TPLS(n_components=1, d_matrix={"G": d}).fit(DataFrameDict({"F": {"G": f}, "Z": {}, "Y": {"Q": y}}))
    assert model.fitting_statistics["iterations"][0] < model.max_iter
    assert np.isfinite(model.hat["Q"].to_numpy()).all()


def test_a_row_with_no_y_value_shapes_no_weight() -> None:
    """#709: the first component's weights and scores are those of the fit without the row.

    F is passed as given and there is no Z block, so the extra row changes no scaling; Y's
    center and scale are worked over the observed values only. The row still has a score.
    """
    d_matrix, blocks = _synthetic()
    blocks["Z"] = {}
    blocks["F"]["G"] = MCUVScaler().fit_transform(blocks["F"]["G"])
    gap = copy.deepcopy(blocks)
    gap["Y"]["Y1"].loc["blend19", "y"] = np.nan
    fewer = {name: {key: frame.drop(index="blend19") for key, frame in block.items()} for name, block in blocks.items()}

    with_gap = TPLS(n_components=1, d_matrix=d_matrix, skip_f_matrix_preprocessing=True).fit(DataFrameDict(gap))
    without = TPLS(n_components=1, d_matrix=d_matrix, skip_f_matrix_preprocessing=True).fit(DataFrameDict(fewer))

    np.testing.assert_allclose(with_gap.r_loadings_f["G"], without.r_loadings_f["G"], atol=1e-12)
    np.testing.assert_allclose(with_gap.s_loadings_d["G"], without.s_loadings_d["G"], atol=1e-12)
    np.testing.assert_allclose(with_gap.w_loadings_super, without.w_loadings_super, atol=1e-12)
    shared = without.t_scores_super.index
    np.testing.assert_allclose(with_gap.t_scores_super.loc[shared], without.t_scores_super, atol=1e-12)
    assert np.isfinite(with_gap.t_scores_super.loc["blend19"]).all()


def _without(blocks: dict, row: str) -> dict:
    """Return the blocks with one row dropped from every group."""
    return {name: {key: frame.drop(index=row) for key, frame in block.items()} for name, block in blocks.items()}


def test_a_blend_with_nothing_observed_in_f_scores_zero_and_leaves_the_rest_alone() -> None:
    """#513: a row with no F value gets a zero score, as PCA and PLS give an all-missing row.

    Its regression had an empty denominator, which gave NaN, and the NaN spread to every
    score, so the fit was refused (#709). Now the row has no weight, and the other rows'
    scores and the weights are those of the fit without it. Its Y is the mean of the
    other rows', so the only change to Y's preprocessing is its scale, which no score depends on.
    """
    d_matrix, blocks = _synthetic()
    blocks["Z"] = {}
    fewer = _without(blocks, "blend3")
    gap = copy.deepcopy(blocks)
    gap["F"]["G"].loc["blend3"] = np.nan
    gap["Y"]["Y1"].loc["blend3", "y"] = fewer["Y"]["Y1"]["y"].mean()

    with_gap = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(gap))
    without = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(fewer))

    np.testing.assert_array_equal(with_gap.t_scores_super.loc["blend3"], [0.0, 0.0])
    shared = without.t_scores_super.index
    np.testing.assert_allclose(with_gap.t_scores_super.loc[shared], without.t_scores_super, atol=1e-10)
    np.testing.assert_allclose(with_gap.r_loadings_f["G"], without.r_loadings_f["G"], atol=1e-10)
    np.testing.assert_allclose(with_gap.w_loadings_super, without.w_loadings_super, atol=1e-10)


def test_a_material_with_nothing_observed_in_d_has_a_zero_loading_and_no_weight() -> None:
    """#513: a material not yet tested for anything gets a zero loading in every component.

    It used to make every score NaN, and the fit was refused (#709). Its F column now has
    no part in any score, so every prediction is that of the fit without the material.
    Leaving it out also changes D's block scale, which moves the scores by one factor
    and the Y loadings by its inverse, so the predictions are what can be compared.
    """
    d_matrix, blocks = _synthetic()
    blocks["Z"] = {}
    untested = {"G": d_matrix["G"].copy()}
    untested["G"].loc["mat2"] = np.nan
    fewer_d = {"G": d_matrix["G"].drop(index="mat2")}
    fewer = copy.deepcopy(blocks)
    fewer["F"]["G"] = fewer["F"]["G"].drop(columns="mat2")

    with_it = TPLS(n_components=2, d_matrix=untested).fit(DataFrameDict(copy.deepcopy(blocks)))
    without = TPLS(n_components=2, d_matrix=fewer_d).fit(DataFrameDict(fewer))

    np.testing.assert_array_equal(with_it.r_loadings_f["G"].loc["mat2"], [0.0, 0.0])
    np.testing.assert_allclose(with_it.hat["Y1"], without.hat["Y1"], atol=1e-10)


def test_a_blend_with_nothing_observed_in_z_fits_and_diagnoses_alike() -> None:
    """#513: a row with no Z value has a zero Z score, in the fit and in diagnose alike.

    The fit used to be refused with a message that named no row (#709). Now it converges,
    and diagnose, which already gave such a row a zero Z score, reproduces every fitted score.
    """
    d_matrix, blocks = _synthetic()
    blocks["Z"]["Z1"].loc["blend3"] = np.nan
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    assert max(model.fitting_statistics["iterations"]) < model.max_iter
    np.testing.assert_allclose(model.diagnose(DataFrameDict(blocks)).t_scores_super, model.t_scores_super, atol=1e-10)


def test_a_constant_y_is_refused_as_mbpls_refuses_it() -> None:
    """A Y block with no variation leaves nothing to explain: refused before the iteration, in the family's words.

    It was refused with a ``ValueError`` from inside the iteration, where MBPLS and PLS raise
    ``NotEnoughVarianceError`` (#1144). The error comes alone, as MBPLS's does: no warning names
    the constant column first.
    """
    d_matrix, blocks = _synthetic()
    blocks["Y"]["Y1"]["y"] = 3.0
    message = (
        r'^There is no variance in Y\["Y1"\]: every response is constant or has no observed value, so there is '
        r"nothing for F, D and Z to explain\.$"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotEnoughVarianceError, match=message):
            TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))
        # Code written for the ValueError TPLS raised before still catches the refusal.
        with pytest.raises(ValueError, match=message):
            TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    flat = {"x": pd.concat([blocks["Z"]["Z1"], blocks["F"]["G"]], axis=1)}
    with pytest.raises(NotEnoughVarianceError, match=r"^There is no variance in Y: every response is constant"):
        MBPLS(n_components=1).fit(flat, blocks["Y"]["Y1"])


#: The refusal of a TPLS whose blends have no F score, whatever Z holds (#1144).
NO_F_SCORE = (
    r"^There is no variance in F and D: no group has a column of F and a column of D that vary, so the blends have "
    r"no F score to explain Y by\. A TPLS model needs one, even when Z varies\.$"
)


@pytest.mark.parametrize("z_varies", [False, True], ids=["Z-constant", "Z-varies"])
@pytest.mark.parametrize("skip_f", [False, True], ids=["F-scaled", "F-as-is"])
@pytest.mark.parametrize("constant", ["F", "D"])
def test_f_and_d_with_no_variation_are_refused_as_mbpls_refuses_them(
    constant: str, skip_f: bool, z_varies: bool
) -> None:
    """No group of F with a D that vary leaves the blends no F score: refused before the iteration (#1144).

    A Z that varies does not change that: the rule for every estimator of the family, that an X
    in which nothing varies is refused, applies to F and D, which every TPLS model is built on.
    The error comes alone, as in MBPLS, with no warning naming the columns first.
    """
    d_matrix, blocks = _synthetic()
    if constant == "F":
        blocks["F"]["G"] = blocks["F"]["G"] * 0.0 + 0.25
    else:
        d_matrix = {"G": d_matrix["G"] * 0.0 + 1.0}
    if not z_varies:
        blocks["Z"]["Z1"] = blocks["Z"]["Z1"] * 0.0 + 1.0
    model = TPLS(n_components=1, d_matrix=d_matrix, skip_f_matrix_preprocessing=skip_f)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotEnoughVarianceError, match=NO_F_SCORE):
            model.fit(DataFrameDict(blocks))


def test_a_group_of_f_that_does_not_covary_with_y_is_refused_as_not_enough_variance() -> None:
    """A group whose F varies, but is orthogonal to Y, gives the iteration no direction (#709): refused, as variance.

    Its ``F'u`` is rounding noise against ``||F|| ||u||``, so D cannot be regressed on it, and the
    scores are not finite. That was a ``ValueError``; it is the family's ``NotEnoughVarianceError``.
    """
    d_matrix, blocks = _synthetic()
    signs = np.tile([1.0, -1.0, 1.0, -1.0], 5)
    blocks["Y"]["Y1"]["y"] = signs
    d_matrix["H"] = d_matrix["G"].rename(index=lambda name: f"{name}h")
    # Each column centers to a multiple of a pattern orthogonal to the response's
    pattern = np.tile([1.0, 1.0, -1.0, -1.0], 5)[:, np.newaxis]
    blocks["F"]["H"] = pd.DataFrame(
        0.5 + pattern * [0.1, 0.2, 0.3, 0.4], index=blocks["F"]["G"].index, columns=d_matrix["H"].index
    )
    message = (
        r"^TPLS cannot fit component 1: its scores are not finite, because a block has no variation for "
        r"the iteration to follow\. Check that each group of F covaries with the first Y block, or fit fewer "
        r"components\.$"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotEnoughVarianceError, match=message):
            TPLS(n_components=1, d_matrix=d_matrix).fit(DataFrameDict(blocks))


def test_a_constant_f_column_fits_as_an_unobserved_one() -> None:
    """#513: a column excluded for having no variance is absent from the fit, not a column of zeros.

    Scaling turns a constant column into NaN, which is then zeroed, but the presence maps
    were taken from the raw blocks, so its cells still counted in every row's denominator
    and shrank every score. A material used at a fixed fraction in every blend now fits as
    the same material left unobserved does, in fit and in diagnose.
    """
    d_matrix, blocks = _synthetic()
    constant, unobserved = copy.deepcopy(blocks), copy.deepcopy(blocks)
    constant["F"]["G"]["mat3"] = 0.25
    unobserved["F"]["G"]["mat3"] = np.nan

    with pytest.warns(UserWarning, match=r"Block F\[\"G\"\] has columns with no variance.*'mat3'"):
        fixed = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(constant)))
    with pytest.warns(UserWarning, match=r"Block F\[\"G\"\] has columns with no observed values.*'mat3'"):
        absent = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(unobserved))

    np.testing.assert_allclose(fixed.t_scores_super, absent.t_scores_super, atol=1e-12)
    np.testing.assert_allclose(fixed.hat["Y1"], absent.hat["Y1"], atol=1e-12)
    np.testing.assert_allclose(fixed.diagnose(DataFrameDict(constant)).t_scores_super, fixed.t_scores_super, atol=1e-10)


@pytest.mark.parametrize(
    ("block", "group", "column"),
    [("D", "G", "r"), ("F", "G", "mat3"), ("Z", "Z1", "z2"), ("Y", "Y1", "y_unlogged")],
)
def test_an_all_nan_column_is_named_in_a_warning_as_a_constant_one_is(block: str, group: str, column: str) -> None:
    """#982: a column with no observed value is excluded from the fit with a warning that names it.

    A constant column got that warning (#513); an all-NaN column, which carries no more
    information, used to be left out without a word.
    """
    d_matrix, blocks = _synthetic()
    frame = d_matrix[group] if block == "D" else blocks[block][group]
    frame[column] = np.nan
    pattern = rf"Block {block}\[\"{group}\"\] has columns with no observed values.*'{column}'"
    with pytest.warns(UserWarning, match=pattern):
        TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))


def test_a_column_with_one_observed_value_is_named_as_having_no_variance() -> None:
    """#982: a single observed value has a NaN standard deviation, which was also excluded silently."""
    d_matrix, blocks = _synthetic()
    blocks["Z"]["Z1"]["z2"] = np.nan
    blocks["Z"]["Z1"].loc["blend0", "z2"] = 1.0
    with pytest.warns(UserWarning, match=r"Block Z\[\"Z1\"\] has columns with no variance.*'z2'"):
        TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))


def test_diagnose_scores_a_row_with_a_missing_z_cell_as_the_fit_does() -> None:
    """#513: diagnose corrects a Z score for its missing cells, as the fit does.

    The fit divides each row's Z score by the squared weights of the cells it has. diagnose
    computed that same denominator and never divided by it, so the scores of the training
    rows, diagnosed again, differed in exactly the rows with a missing Z cell.
    """
    d_matrix, blocks = _synthetic()
    blocks["Z"]["Z1"].loc["blend3", "z1"] = np.nan
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    np.testing.assert_allclose(model.diagnose(DataFrameDict(blocks)).t_scores_super, model.t_scores_super, atol=1e-10)


@pytest.mark.parametrize("n_components", [1, 3])
def test_a_fitted_model_works_from_its_fitted_components_whatever_n_components_says(n_components: int) -> None:
    """``set_params(n_components=...)`` without a refit leaves a fitted TPLS as it was (#1028).

    scikit-learn's convention: what a fitted model does depends on its fitted attributes only.
    diagnose, the summary, the T² limit and the ellipse read the constructor's ``n_components``
    instead, so on a two-component fit 3 indexed past the fitted loadings, and 1 failed in
    diagnose and moved the T² limit and the ellipse to a one-component model's.
    """
    d_matrix, blocks = _synthetic()
    data = DataFrameDict(blocks)
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(data)
    result, summary = model.diagnose(data), model.display_results()
    limit, ellipse = model.hotellings_t2_limit(0.99), model.ellipse_coordinates(1, 2)

    model.set_params(n_components=n_components)
    assert model.n_components_ == 2
    again = model.diagnose(data)
    pd.testing.assert_frame_equal(again.t_scores_super, result.t_scores_super)
    pd.testing.assert_frame_equal(again.cumulative_hotellings_t2, result.cumulative_hotellings_t2)
    pd.testing.assert_frame_equal(again.hat["Y1"], result.hat["Y1"])
    for block, group in (("F", "G"), ("Z", "Z1")):
        pd.testing.assert_frame_equal(again.spe[block][group], result.spe[block][group])
    assert model.display_results() == summary
    assert model.hotellings_t2_limit(0.99) == limit
    for coordinates, expected in zip(model.ellipse_coordinates(1, 2), ellipse, strict=True):
        np.testing.assert_array_equal(coordinates, expected)


def test_a_fitted_model_keeps_the_settings_it_was_fitted_with() -> None:
    """``set_params`` without a refit changes neither the summary nor diagnose (#1028).

    display_results read the constructor's ``max_iter`` after fit, both to flag a component
    that ran out of iterations and to print the setting, and diagnose and the summary read
    ``skip_f_matrix_preprocessing``: a model fitted with ``max_iter=1`` lost its flags once
    ``max_iter`` was raised, and diagnose stopped scaling F once the skip was switched on.
    """
    d_matrix, blocks = _synthetic()
    data = DataFrameDict(blocks)
    capped = TPLS(n_components=2, d_matrix=d_matrix, max_iter=1).fit(data)
    summary = capped.display_results()
    assert summary.count("** (max iter reached)") == 2
    assert "\nmax_iter: 1\nskip_f_matrix_preprocessing: False\n" in summary
    result = capped.diagnose(data)

    capped.set_params(max_iter=500, skip_f_matrix_preprocessing=True)
    assert capped.display_results() == summary
    again = capped.diagnose(data)
    pd.testing.assert_frame_equal(again.t_scores_super, result.t_scores_super)
    pd.testing.assert_frame_equal(again.hat["Y1"], result.hat["Y1"])
    pd.testing.assert_frame_equal(again.spe["F"]["G"], result.spe["F"]["G"])


def test_the_defaults_are_those_of_the_other_iterative_estimators() -> None:
    """max_iter is 500 and tol epsqrt, as on PCA, PLS, MBPCA and MBPLS; F is centered and scaled by default."""
    d_matrix, _ = _synthetic()
    assert TPLS(2, d_matrix).get_params() == {
        "n_components": 2,
        "d_matrix": d_matrix,
        "max_iter": 500,
        "skip_f_matrix_preprocessing": False,
        "tol": epsqrt,
    }


def test_a_model_never_fitted_says_so() -> None:
    """Every method that needs a fit raises NotFittedError before one, as PCA's and PLS's do.

    ``__init__`` set attributes that end in an underscore, so scikit-learn's check_is_fitted
    passed on a model never fitted, and diagnose failed later with an AttributeError. It now
    sets none (#1127).
    """
    d_matrix, blocks = _synthetic()
    model = TPLS(n_components=2, d_matrix=d_matrix)
    assert not hasattr(model, "is_fitted_")
    data = DataFrameDict(blocks)
    for call in (model.diagnose, model.score, lambda x: make_tpls_scorer()(model, x), lambda _: model.vip()):
        with pytest.raises(NotFittedError):
            call(data)
    with pytest.raises(NotFittedError):
        _ = model.d_block_scaling_
    with pytest.raises(RuntimeError, match=r"^The model is not fitted yet\. Please call `fit` first\.$"):
        model.display_results()


def test_a_fit_that_fails_leaves_the_model_unfitted() -> None:
    """A refit that fails part way does not leave the previous fit standing with some of its parts replaced."""
    d_matrix, blocks = _synthetic()
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    blocks["Y"]["Y1"]["y"] = 3.0
    with pytest.raises(NotEnoughVarianceError, match="no variance"):
        model.fit(DataFrameDict(blocks))
    for call in (model.diagnose, model.score, lambda _: model.vip(), lambda _: model.d_block_scaling_):
        with pytest.raises(NotFittedError):
            call(DataFrameDict(blocks))


def test_an_infinite_value_is_refused() -> None:
    """A missing value is allowed in any block, an infinite one in none."""
    d_matrix, blocks = _synthetic()
    blocks["Z"]["Z1"].iloc[2, 0] = np.inf
    with pytest.raises(ValueError, match="Input contains infinity"):
        TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))


def test_a_column_is_left_out_only_when_its_values_are_all_equal() -> None:
    """Each column is centered on its mean and scaled by its sd (ddof=1); one of equal values is left out.

    [-epsqrt, 0, epsqrt] has a mean of exactly 0 and an sd of exactly epsqrt (2**-26), and
    [5, 5, 5 + 1e-9] one of 1e-9 / sqrt(3): both vary, so both stay, in any units. Their sds
    were below the floor of epsqrt the rule used to be, which left out 'c', and 'kept' would
    have gone in units half as large. [0.1, 0.1, 0.1] has an sd of rounding noise, not 0, and
    one observed value is no spread either: both are left out. A block of one row has no column
    that varies, as a column with one observed value has none: every scale is NaN (#1144). It was
    1, so a group of D with one material centered to 0 and stopped the fit. The fit names the
    columns, once it has not refused the data, so learning the scale does not warn.
    """
    model = TPLS(n_components=1, d_matrix=_synthetic()[0])
    block = pd.DataFrame(
        {
            "kept": [-epsqrt, 0.0, epsqrt],
            "a": [2.0, 2.0, 2.0],
            "b": [1.0, 4.0, 7.0],
            "c": [5.0, 5.0, 5.0 + 1e-9],
            "d": [0.1, 0.1, 0.1],
            "e": [np.nan, 3.0, np.nan],
        },
        index=["r0", "r1", "r2"],
    )
    assert block["d"].std() > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        centre, scale = model._learn_center_and_scaling_parameters(block, 'Z["Z1"]')
    pd.testing.assert_series_equal(centre, block.mean())
    pd.testing.assert_series_equal(
        scale,
        pd.Series([epsqrt, np.nan, 3.0, np.std([5.0, 5.0, 5.0 + 1e-9], ddof=1), np.nan, np.nan], index=block.columns),
    )

    one_row = block.iloc[[1]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        centre, scale = model._learn_center_and_scaling_parameters(one_row, "Y")
    pd.testing.assert_series_equal(centre, one_row.iloc[0].rename(None))
    pd.testing.assert_series_equal(scale, pd.Series(np.nan, index=block.columns))

    two_rows = block.iloc[[0, 2]][["kept", "a", "b"]]
    _, scale = model._learn_center_and_scaling_parameters(two_rows, "Y")
    pd.testing.assert_series_equal(
        scale, pd.Series([np.sqrt(2) * epsqrt, np.nan, np.sqrt(18.0)], index=["kept", "a", "b"])
    )


def test_a_column_in_small_units_fits_as_it_does_in_large_ones() -> None:
    """Scaled to unit variance, the column is the same in any units (#1029).

    A Z column 1e9 times smaller has an sd near 1e-9, below the floor of epsqrt that marked a
    column as having no variance: it was left out with a warning, and the scores moved by 4.
    """
    d_matrix, blocks = _synthetic()
    small = copy.deepcopy(blocks)
    small["Z"]["Z1"]["z1"] *= 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(small))
    reference = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    np.testing.assert_allclose(model.t_scores_super, reference.t_scores_super, rtol=1e-9, atol=1e-9)


def test_a_column_with_nothing_observed_is_named_on_its_own() -> None:
    """A column with no observed value gets its own warning, and only that one; it is left out (#982).

    A column with one observed value has no sd (NaN), so it has no variance: the fit names it once
    it has not refused the data. In a block of one row no column varies, so every scale is NaN.
    """
    model = TPLS(n_components=1, d_matrix=_synthetic()[0])
    block = pd.DataFrame(
        {"never": [np.nan] * 3, "b": [1.0, 4.0, 7.0], "once": [np.nan, 3.0, np.nan], "a": [2.0, 2.0, 2.0]},
        index=["r0", "r1", "r2"],
    )
    never = (
        "has columns with no observed values, which carry no information and are excluded from the model: "
        "'never'. Drop them, or check the data for a sensor that was never logged."
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        centre, scale = model._learn_center_and_scaling_parameters(block, 'F["G"]')
    assert [(w.category, str(w.message)) for w in caught] == [(UserWarning, f'Block F["G"] {never}')]
    pd.testing.assert_series_equal(centre, pd.Series([np.nan, 4.0, 3.0, 2.0], index=block.columns))
    pd.testing.assert_series_equal(scale, pd.Series([np.nan, 3.0, np.nan, np.nan], index=block.columns))

    one_row = block.iloc[[1]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        centre, scale = model._learn_center_and_scaling_parameters(one_row, "Y")
    assert [str(w.message) for w in caught] == [f"Block Y {never}"]
    pd.testing.assert_series_equal(centre, one_row.iloc[0].rename(None))
    pd.testing.assert_series_equal(scale, pd.Series(np.nan, index=block.columns))


@pytest.mark.parametrize(
    ("action", "where"),
    [
        (lambda model, data, y: model.fit(data, y), "TPLS.fit"),
        (lambda model, data, y: model.score(data, y), "TPLS.score"),
        (_score_given_y, "A TPLS scorer"),
    ],
    ids=["fit", "score", "scorer"],
)
def test_a_separate_y_is_refused_in_full(action: Callable, where: str) -> None:
    """The response travels in X["Y"]; a separate y is refused, and the message says what to do instead."""
    d_matrix, blocks = _synthetic()
    data = DataFrameDict(blocks)
    model = TPLS(n_components=1, d_matrix=d_matrix).fit(data)
    message = (
        f'{where} does not take a separate `y`: a T-shaped model carries its response inside X["Y"]. Put the '
        'response in the "Y" block of the DataFrameDict and leave `y` as None. For cross-validation with a named '
        "metric, pass scoring=make_tpls_scorer('r2') rather than scoring='r2'."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        action(model, data, blocks["Y"]["Y1"])


def test_more_components_than_d_can_give_are_cut_to_its_rank_with_a_warning() -> None:
    """Every component's weights on the materials come through D, so a D of three properties gives three (#1149).

    A fourth component was fitted to what was left of D, which was rounding error, and its super
    scores were near 1e15. The count is cut, with the warning PCA and PLS give for more components
    than the data can give, and the model is the one fitted with three.
    """
    d_matrix, blocks = _synthetic()  # four materials, of three properties
    message = (
        r"^The requested number of components is more than can be computed from data\. The maximum number of "
        r"components is the minimum of either the number of rows \(20\) or the largest rank a group of D can have, "
        r"the fewer of its materials and its properties \(3\)\.$"
    )
    with pytest.warns(SpecificationWarning, match=message):
        model = TPLS(n_components=5, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    assert (model.n_components, model.n_components_) == (5, 3)
    three = TPLS(n_components=3, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    pd.testing.assert_frame_equal(model.t_scores_super, three.t_scores_super)


def test_a_y_fitted_exactly_is_refused_at_the_next_component_as_pls_refuses_it() -> None:
    """In the words of PLS and MBPLS, judged against Y's size before the first component (#1128, #1149).

    D's two properties are orthogonal, and so are the columns of F, a 2^4 design, so one component
    fits ``y = F p`` exactly. A second was refused only because its scores were not finite, in words
    that sent the caller to look at the groups of F.
    """
    runs = np.array(list(itertools.product([-1.0, 1.0], repeat=4)))
    materials = [f"m{j}" for j in range(6)]
    f_block = pd.DataFrame(
        np.column_stack(
            [runs[:, 0], runs[:, 1], runs[:, 2], *(runs[:, i] * runs[:, j] for i, j in ((0, 1), (0, 2), (1, 2)))]
        ),
        columns=materials,
    )
    d_matrix = {"G": pd.DataFrame({"p": [1.0, -1, 1, -1, 1, -1], "q": [1.0, 1, -1, -1, 0, 0]}, index=materials)}
    y = pd.DataFrame({"y": f_block.to_numpy() @ d_matrix["G"]["p"].to_numpy() + 3.0})
    data = DataFrameDict({"F": {"G": f_block}, "Y": {"Y1": y}})
    one = TPLS(n_components=1, d_matrix=d_matrix).fit(data)
    np.testing.assert_allclose(one.hat["Y1"].to_numpy(), y.to_numpy(), atol=1e-12)
    message = (
        r"^There is no variance left in the data array for Y: cannot compute any more components beyond "
        r"component 1\.$"
    )
    with pytest.raises(NotEnoughVarianceError, match=message):
        TPLS(n_components=2, d_matrix=d_matrix).fit(data)
    with pytest.raises(NotEnoughVarianceError, match=message):
        PLS(n_components=2).fit(f_block, y)


def test_one_blend_is_refused_as_too_few_rows_as_across_the_family() -> None:
    """One blend is refused as PCA and PLS refuse one row (#1149).

    Its Y column centered to 0, and it was refused as a Y with no variance, which sent the caller to
    look at the response rather than at the number of blends.
    """
    d_matrix, blocks = _synthetic()
    one = {name: {key: frame.iloc[:1] for key, frame in block.items()} for name, block in blocks.items()}
    message = r"^Found array with 1 sample\(s\) \(shape=\(1, 1\)\) while a minimum of 2 is required by TPLS\.$"
    with pytest.raises(ValueError, match=message):
        TPLS(n_components=1, d_matrix=d_matrix).fit(DataFrameDict(one))
    # A D of one material is a block of materials, not of blends, and is not counted as rows
    d_one = {"G": d_matrix["G"].iloc[:1]}
    f_one = {**blocks, "F": {"G": blocks["F"]["G"].iloc[:, :1]}}
    with pytest.raises(NotEnoughVarianceError, match=r"^There is no variance in F and D"):
        TPLS(n_components=1, d_matrix=d_one).fit(DataFrameDict(f_one))


def test_an_unknown_metric_and_an_empty_y_are_refused_in_full() -> None:
    """make_tpls_scorer names the metrics it knows; score names what it needs."""
    message = (
        "Unknown metric 'accuracy' for make_tpls_scorer. Choose one of ['neg_mean_absolute_error', "
        "'neg_mean_squared_error', 'neg_root_mean_squared_error', 'r2'], or pass a callable metric(y_true, y_pred)."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        make_tpls_scorer("accuracy")
    d_matrix, blocks = _synthetic()
    model = TPLS(n_components=1, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    message = "y_actual is empty: X['Y'] must contain at least one block to compute a score."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        model.score(DataFrameDict({**blocks, "Y": {}}))


def _with_a_second_z_group() -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, pd.DataFrame]]]:
    """Return the synthetic blocks with a second Z group, "Z2", of three conditions."""
    d_matrix, blocks = _synthetic()
    index = blocks["F"]["G"].index
    values = np.random.default_rng(5).normal(size=(len(index), 3))
    blocks["Z"]["Z2"] = pd.DataFrame(values, index=index, columns=["a", "b", "c"])
    return d_matrix, blocks


def test_several_z_groups_fit_and_diagnose_alike() -> None:
    """#981: each Z group is its own block in the super-level, in the fit and in diagnose alike.

    The fit gives each Z group its own weights and its own block score, so the super weights
    have one row per Z group, then one for F. They were labeled for a single Z group, so a
    second one raised a shape error, and diagnose pooled every Z group into one score.
    """
    d_matrix, blocks = _with_a_second_z_group()
    blocks["Z"]["Z2"].loc["blend4", "a"] = np.nan
    blocks["Z"]["Z2"].loc["blend7"] = np.nan
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))

    assert model.w_loadings_super.index.to_list() == ['Z["Z1"]', 'Z["Z2"]', "F"]
    result = model.diagnose(DataFrameDict(blocks))
    np.testing.assert_allclose(result.t_scores_super, model.t_scores_super, atol=1e-10)
    np.testing.assert_allclose(result.hat["Y1"], model.hat["Y1"], atol=1e-10)


def test_the_order_of_the_z_groups_does_not_change_the_fit() -> None:
    """#981: the Z groups enter the super-level as a set, so listing them in another order changes nothing."""
    d_matrix, blocks = _with_a_second_z_group()
    swapped = copy.deepcopy(blocks)
    swapped["Z"] = {"Z2": swapped["Z"]["Z2"], "Z1": swapped["Z"]["Z1"]}
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(blocks))
    other = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(swapped))

    np.testing.assert_allclose(other.t_scores_super, model.t_scores_super, atol=1e-10)
    np.testing.assert_allclose(other.hat["Y1"], model.hat["Y1"], atol=1e-10)
    np.testing.assert_allclose(other.w_loadings_super.loc[model.w_loadings_super.index], model.w_loadings_super)


def test_the_fitted_frames_keep_the_names_of_the_axes_they_label() -> None:
    """#1083: each frame keeps the name of the axis its labels came from, such as a D index named "material".

    The labels were kept as lists, which carry no name, so every loading, VIP, SPE and prediction frame
    built from them came back with an unnamed axis. The ``*_names`` attributes stay lists.
    """
    d_matrix, blocks = _synthetic()
    d_matrix["G"] = d_matrix["G"].rename_axis(index="material", columns="property")
    blocks["Z"]["Z1"] = blocks["Z"]["Z1"].rename_axis(columns="condition")
    blocks["Y"]["Y1"] = blocks["Y"]["Y1"].rename_axis(columns="quality")
    model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    result = model.diagnose(DataFrameDict(blocks))
    deflated = model.vip(method="deflated")

    labels = {
        "material": [
            model.r_loadings_f["G"].index,
            model.p_loadings_f["G"].index,
            model.spe["D"]["G"].index,
            model.feature_importance["F"]["G"].index,
            deflated["F"]["G"].index,
            result.residuals["F"]["G"].columns,
        ],
        "property": [
            model.s_loadings_d["G"].index,
            model.v_loadings_d["G"].index,
            model.feature_importance["D"]["G"].index,
            deflated["D"]["G"].index,
        ],
        "condition": [
            model.w_loadings_z["Z1"].index,
            model.p_loadings_z["Z1"].index,
            result.residuals["Z"]["Z1"].columns,
        ],
        "quality": [
            model.q_loadings_y["Y1"].index,
            model.hat_["Y1"].columns,
            model.hat["Y1"].columns,
            result.hat["Y1"].columns,
        ],
    }
    for name, axes in labels.items():
        assert [axis.name for axis in axes] == [name] * len(axes), name
    assert model.material_names["G"] == ["mat0", "mat1", "mat2", "mat3"]
    assert model.property_names["G"] == ["p", "q", "r"]


# ---------------------------------------------------------------------------------------------------------------------
# diagnose says when a row has a value in a column that the fit left out (#2051)
# ---------------------------------------------------------------------------------------------------------------------
_NOT_SEEN = (
    "Rows differ from the training data in columns that the fit left out, because they had no variance or no observed "
    "value: {found}. The model does not see those values: the scores, the predictions and the SPE of those rows are "
    "computed without them. To use them, fit the model to data in which those columns vary."
)


def _with_materials_no_blend_uses(*unused: str) -> tuple[TPLS, dict]:
    """Fit the synthetic blends with materials no blend uses, each a column of zeros; return the model and blocks."""
    d_matrix, blocks = _synthetic()
    for name in unused:
        d_matrix["G"].loc[name] = [0.1, 0.2, 0.3]
        blocks["F"]["G"][name] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the fit names the columns it leaves out: tested above
        model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    return model, blocks


def _told(model: TPLS, blocks: dict) -> tuple[object, list[str]]:
    """Diagnose the rows; return the result and the text of every warning, each of which is a SpecificationWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.diagnose(DataFrameDict(blocks))
    assert all(w.category is SpecificationWarning for w in caught)
    return result, [str(w.message) for w in caught]


def test_diagnose_names_a_material_no_training_blend_used_and_judges_the_row_without_it() -> None:
    """#2051: a blend that uses a material the fit left out is judged without it, and diagnose now says so.

    A column of zeros has no variance, so the fit leaves it out and diagnose reads its cells as missing.
    A new blend with an amount there got the scores, the predictions and the SPE of the same blend with
    that cell missing, whatever the amount, and nothing said so: the fit names the column, but the
    reader meets the consequence here.
    """
    model, blocks = _with_materials_no_blend_uses("unused")
    new = {"F": {"G": blocks["F"]["G"].iloc[:5].copy()}, "Z": {"Z1": blocks["Z"]["Z1"].iloc[:5]}}
    new["F"]["G"].loc[["blend1", "blend3"], "unused"] = [0.3, 0.6]
    missing = copy.deepcopy(new)
    missing["F"]["G"].loc[["blend1", "blend3"], "unused"] = np.nan

    result, said = _told(model, new)
    without, said_of_missing = _told(model, missing)

    assert said == [_NOT_SEEN.format(found="F[\"G\"]: 'unused' (2 rows of 5)")]
    assert said_of_missing == []
    pd.testing.assert_frame_equal(result.t_scores_super, without.t_scores_super)
    pd.testing.assert_frame_equal(result.hat["Y1"], without.hat["Y1"])
    pd.testing.assert_frame_equal(result.spe["F"]["G"], without.spe["F"]["G"])
    pd.testing.assert_frame_equal(result.cumulative_hotellings_t2, without.cumulative_hotellings_t2)
    assert _told(model, blocks)[1] == []  # the training rows hold what the fit saw
    one = {"F": {"G": new["F"]["G"].loc[["blend1"]]}, "Z": {"Z1": new["Z"]["Z1"].loc[["blend1"]]}}
    assert _told(model, one)[1] == [_NOT_SEEN.format(found="F[\"G\"]: 'unused' (1 row of 1)")]


def test_each_group_is_named_once_with_its_columns_in_the_training_order() -> None:
    """One warning for the call: each group with its columns, in the model's order, and its rows counted.

    The rows come with their columns in another order. A condition every training blend ran at is
    left out of Z as a material no blend used is left out of F. A group with no column left out comes
    first: it is passed over, and the groups after it are still read. A material that the new rows do
    not use either is not named.
    """
    d_matrix, blocks = _synthetic()
    other_d, other = _synthetic(seed=1)
    d_matrix = {"every_material_used": other_d["G"], "G": d_matrix["G"]}
    blocks["F"] = {"every_material_used": other["F"]["G"], "G": blocks["F"]["G"]}
    for name in ("first", "second", "used_by_no_row"):
        d_matrix["G"].loc[name] = [0.1, 0.2, 0.3]
        blocks["F"]["G"][name] = 0.0
    blocks["Z"]["Z1"]["z2"] = 30.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    new = {
        "F": {key: frame.iloc[:5, ::-1].copy() for key, frame in blocks["F"].items()},
        "Z": {"Z1": blocks["Z"]["Z1"].iloc[:5, ::-1].copy()},
    }
    assert list(new["F"]) == ["every_material_used", "G"]
    new["F"]["G"].loc["blend0", "second"] = 0.2
    new["F"]["G"].loc["blend1", "first"] = 0.2
    new["F"]["G"].loc["blend2", ["first", "second"]] = 0.1
    new["Z"]["Z1"].loc["blend4", "z2"] = 35.0

    _, said = _told(model, new)

    assert said == [_NOT_SEEN.format(found="F[\"G\"]: 'first', 'second' (3 rows of 5); Z[\"Z1\"]: 'z2' (1 row of 5)")]


@pytest.mark.parametrize("skip_f", [False, True], ids=["F-scaled", "F-as-is"])
def test_f_used_as_given_keeps_its_columns_so_only_z_is_looked_at(skip_f: bool) -> None:
    """F used as given is not scaled, so the fit leaves none of its columns out: an amount in one moves the scores.

    Its Z block is scaled either way, so a condition the fit left out is named either way.
    """
    d_matrix, blocks = _synthetic()
    d_matrix["G"].loc["unused"] = [0.1, 0.2, 0.3]
    blocks["F"]["G"]["unused"] = 0.0
    blocks["Z"]["Z1"]["z2"] = 30.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = TPLS(n_components=2, d_matrix=d_matrix, skip_f_matrix_preprocessing=skip_f)
        model.fit(DataFrameDict(copy.deepcopy(blocks)))
    new = {"F": {"G": blocks["F"]["G"].iloc[:5].copy()}, "Z": {"Z1": blocks["Z"]["Z1"].iloc[:5].copy()}}
    new["F"]["G"].loc["blend1", "unused"] = 0.3
    in_f = _told(model, new)
    new["Z"]["Z1"].loc[["blend2", "blend3", "blend4"], "z2"] = 35.0
    in_both = _told(model, new)

    of_z = "Z[\"Z1\"]: 'z2' (3 rows of 5)"
    of_f = "F[\"G\"]: 'unused' (1 row of 5)"
    assert in_f[1] == ([] if skip_f else [_NOT_SEEN.format(found=of_f)])
    assert in_both[1] == [_NOT_SEEN.format(found=of_z if skip_f else f"{of_f}; {of_z}")]
    moved = in_f[0].t_scores_super.loc["blend1"].to_numpy() - model.t_scores_super.loc["blend1"].to_numpy()
    assert (np.abs(moved) > 1e-3).all() == skip_f
    np.testing.assert_allclose(in_both[0].t_scores_super, in_f[0].t_scores_super, rtol=0, atol=0)


def test_a_value_is_named_only_when_it_is_not_the_one_the_training_rows_had() -> None:
    """A material at one fraction in every training blend is left out too: only another fraction is named.

    The model keeps the column's mean, and the mean of twenty values of 0.3 is not 0.3 to the last bit.
    Rows read back from a file in single precision are not 0.3 to the last bit either, and the fit
    refuses that precision while diagnose takes it. So the comparison is to single precision, and no
    looser: a fraction a millionth larger is named. A missing value is not a value.
    """
    d_matrix, blocks = _synthetic()
    blocks["F"]["G"]["mat3"] = 0.3
    blocks["Z"]["Z1"]["z2"] = 298.15
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))
    assert model.preproc_["F"]["G"]["center"]["mat3"] != 0.3

    assert _told(model, blocks)[1] == []
    in_single_precision = {b: {key: frame.astype("float32") for key, frame in blocks[b].items()} for b in ("F", "Z")}
    assert in_single_precision["F"]["G"]["mat3"].astype(float).iloc[0] != 0.3
    assert _told(model, in_single_precision)[1] == []
    blocks["F"]["G"].loc["blend0", "mat3"] = np.nan
    assert _told(model, blocks)[1] == []
    blocks["F"]["G"].loc["blend7", "mat3"] = 0.3 * (1 + 1e-6)
    assert _told(model, blocks)[1] == [_NOT_SEEN.format(found="F[\"G\"]: 'mat3' (1 row of 20)")]


def test_an_amount_is_named_in_any_units() -> None:
    """An amount in a column of zeros differs from zero whatever its units: there is no floor under it."""
    model, blocks = _with_materials_no_blend_uses("unused")
    blocks["F"]["G"].loc["blend5", "unused"] = 1e-160

    assert _told(model, blocks)[1] == [_NOT_SEEN.format(found="F[\"G\"]: 'unused' (1 row of 20)")]


@pytest.mark.parametrize(("dtype", "missing"), [("Float64", pd.NA), (object, np.nan)], ids=["nullable", "object"])
def test_rows_of_a_dtype_that_diagnose_takes_are_read_as_it_reads_them(dtype: object, missing: object) -> None:
    """Diagnose reads rows of a nullable or an object dtype as float, and so does the check: a missing cell is no value.

    Read in the frame's own dtype, an object column raised a TypeError after diagnose had answered.
    """
    model, blocks = _with_materials_no_blend_uses("unused")
    blocks["F"]["G"] = blocks["F"]["G"].astype(dtype)
    blocks["F"]["G"].loc[["blend2", "blend5"], "unused"] = [missing, 0.3]

    assert _told(model, blocks)[1] == [_NOT_SEEN.format(found="F[\"G\"]: 'unused' (1 row of 20)")]


@pytest.mark.parametrize(("block", "group", "column"), [("F", "G", "mat3"), ("Z", "Z1", "z2")], ids=["F", "Z"])
def test_a_value_in_a_column_the_fit_never_observed_is_named(block: str, group: str, column: str) -> None:
    """A column with no observed value is left out as a constant one is, and any value a new row has in it is named."""
    d_matrix, blocks = _synthetic()
    blocks[block][group][column] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = TPLS(n_components=2, d_matrix=d_matrix).fit(DataFrameDict(copy.deepcopy(blocks)))

    assert _told(model, blocks)[1] == []
    blocks[block][group].loc[["blend2", "blend9"], column] = [0.0, 0.4]
    assert _told(model, blocks)[1] == [_NOT_SEEN.format(found=f"{block}[\"{group}\"]: '{column}' (2 rows of 20)")]


def test_what_the_fit_did_with_f_decides_and_not_the_parameter_as_it_stands_now() -> None:
    """A parameter set after the fit changes nothing until the next fit: the fitted model still scales F."""
    model, blocks = _with_materials_no_blend_uses("unused")
    blocks["F"]["G"].loc["blend5", "unused"] = 0.3
    model.set_params(skip_f_matrix_preprocessing=True)

    assert _told(model, blocks)[1] == [_NOT_SEEN.format(found="F[\"G\"]: 'unused' (1 row of 20)")]


@pytest.mark.parametrize("judge", [TPLS.score, _score], ids=["score", "scorer"])
def test_scoring_reads_its_rows_through_diagnose_and_says_the_same(judge: Callable) -> None:
    """A score is computed from diagnose's predictions, so a fold with a material its model left out says so."""
    model, blocks = _with_materials_no_blend_uses("unused")
    blocks["F"]["G"].loc["blend5", "unused"] = 0.3

    with pytest.warns(SpecificationWarning) as caught:
        judge(model, DataFrameDict(blocks))

    assert [str(w.message) for w in caught] == [_NOT_SEEN.format(found="F[\"G\"]: 'unused' (1 row of 20)")]


def test_optimal_inversion_is_not_told_about_the_points_it_probes() -> None:
    """The inversion reads the model at points of its own, which are not rows the caller gave: they are not named.

    Only this warning is looked for. What the inversion says of an answer that uses a material the fit
    left out is another matter (#2051), and this test leaves it open.
    """
    model, _ = _with_materials_no_blend_uses("unused")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.optimal_inversion(InversionRules(targets={"y": 0.2}, bounds={"z1": (-2, 2), "z2": (-2, 2)}))

    assert result.feasible
    assert not [w for w in caught if str(w.message).startswith("Rows differ from the training data")]
