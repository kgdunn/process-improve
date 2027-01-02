"""Every seed that the library fixes itself is listed here, with what it is for (docs/development/reproducibility.rst).

A function takes the caller's ``random_state`` and resolves it with ``check_random_state``. A generator made in any
other way, and a seed written as a number, is an exception to that, and the contract allows two: a fixed internal
sample, and a fixed draw of a reference distribution. This scan reads the source of the package and fails on a call
that is in neither list, so that a new one needs a stated reason, and on an entry whose call is gone.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import process_improve
from process_improve.experiments._analyses import lenth
from process_improve.experiments.optimal import point_exchange
from process_improve.multivariate.methods import PCA
from process_improve.univariate.metrics import tietjen_moore_test

PACKAGE = Path(process_improve.__file__).resolve().parent

#: The resolver itself, which makes the generators of the rest of the package.
RESOLVER = "_random.py"

#: Rule 3 of the contract: the file, the function, and why the caller's seed must not change the sample.
#: One entry for each call.
FIXED_SAMPLES = [
    ("batch/control.py", "evaluate_control_policies", "starts of a search: the best trajectory is not a draw"),
    ("batch/plotting.py", "colors_per_batch_id", "the order of the colors of a plot"),
    ("batch/plotting.py", "plot_all_batches_per_tag", "the order of the colors of a plot"),
    ("experiments/_count_rules.py", "sets", "candidate sets of factors: a region has one set of candidates"),
    ("experiments/_uniform_sampling.py", "_probe_points", "points that check an affine fit: any points do"),
    ("experiments/compare.py", "_curved_boundary", "points a maximum is searched over, the same for every design"),
    ("experiments/compare.py", "_g_points", "points a maximum is searched over, the same for every design"),
    ("experiments/compare.py", "_region_points", "quadrature points, the same for every design"),
    ("experiments/compare.py", "_region_points", "the categorical levels at the quadrature points"),
    ("experiments/covering_arrays.py", "combination_coverage", "the order of a search for a run that exists or not"),
    ("experiments/designs_constrained.py", "__init__", "ties between candidates, from the start the caller seeds"),
    ("experiments/designs_constrained.py", "_g_polish", "ties between candidates, from the start the caller seeds"),
    ("experiments/designs_constrained.py", "search_directions", "candidates: a region has one set of candidates"),
    ("experiments/designs_omars_ilp.py", "__init__", "weights of a hash: every match is checked"),
    ("experiments/designs_optimal.py", "_exchange_scale_metadata", "quadrature points of a reported criterion"),
    ("experiments/designs_response_surface.py", "_least_inflated_columns", "sets of columns a search tries"),
    ("experiments/designs_screening.py", "_mixed_projection_columns", "starts of a search for columns"),
    ("experiments/evaluate.py", "_columns_the_rules_leave", "points that show the rank of a model over a region"),
    ("experiments/incomplete_blocks.py", "_base_blocks", "the orders a search tries candidates in"),
    ("experiments/simulate.py", "_grid", "starts of the search for the true optimum"),
    ("experiments/simulate.py", "_one_study", "starts of a search, the same for every simulated study"),
    ("experiments/variance_dispersion.py", "_monomial_form", "points of an exact polynomial fit: any points do"),
    ("experiments/visualization/plots/surfaces.py", "_build_design_point_layer", "how replicates are set apart"),
    ("multivariate/_optimal_inversion.py", "_check_affine", "points that check a function is affine: any points do"),
    ("simulation/batch.py", "simulate_campaign", "starts of a search: the best trajectory is not a draw"),
    ("univariate/classical.py", "rank_sum_test", "never drawn from: every arrangement is listed"),
]

#: Rule 4 of the contract: the file, the function, and the reported value that is estimated from one fixed draw.
FIXED_DRAWS = [
    ("experiments/_analyses/diagnostics.py", "_p_value_on_these_runs", "two p-values of tests of the residuals"),
    ("experiments/_analyses/lenth.py", "_selected_null", "Lenth's margins and p-values, for the design as run"),
    ("experiments/_analyses/lenth.py", "independent_null", "Lenth's margins and p-values, for orthogonal contrasts"),
    ("experiments/_analyses/model_selection.py", "_select_by_p_value", "the family-wise error rate of the search"),
    ("experiments/least_squares_means.py", "_dunnett", "Dunnett's p-values and critical value (quadrature)"),
    ("experiments/next_step.py", "_stands_out", "the critical value of the test for any effect"),
    ("experiments/omars.py", "_noise_every_active", "the test that every main effect is active"),
    ("experiments/omars.py", "_noise_p_values", "the p-value of a second-order test"),
    ("experiments/omars.py", "_noise_smallest_p_values", "the test of the main effects without an error estimate"),
    ("review/rules.py", "_by_chance", "the chance of a run order as regular as the one made, in a review by rule"),
]

#: Rule 5 of the contract: the one call that touches a global generator, which it seeds from the caller's and restores.
GLOBAL_SEEDS = [("experiments/designs_optimal.py", "_global_numpy_seed", "pyoptex draws from NumPy's global generator")]


def _numbers(tree: ast.Module) -> set[str]:
    """Return the names a module gives to a number."""
    return {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign) and _is_number(node.value, set())
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _is_number(node: ast.expr | None, names: set[str]) -> bool:
    """Say whether an argument is a number written in the source, itself or by the name of a constant."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    return isinstance(node, ast.Name) and node.id in names


def _fixes_a_seed(call: ast.Call, names: set[str]) -> bool:
    """Say whether a call makes a generator other than by the resolver, or writes its seed as a number."""
    callee = ast.unparse(call.func)
    last = callee.rsplit(".", maxsplit=1)[-1]
    if last in ("default_rng", "RandomState", "Random") or callee.endswith("random.seed"):
        return True
    seeds = [keyword.value for keyword in call.keywords if keyword.arg in ("random_state", "seed", "rng")]
    if last == "check_random_state":
        seeds += call.args[:1]
    return any(_is_number(seed, names) for seed in seeds)


def fixed_seeds(source: str) -> list[tuple[str, int]]:
    """Return the function and the line of each call in ``source`` that fixes a seed."""
    tree = ast.parse(source)
    names = _numbers(tree)
    found: list[tuple[str, int]] = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call) and _fixes_a_seed(child, names):
                found.append((function, child.lineno))
            inner = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            visit(child, child.name if inner else function)

    visit(tree, "<module>")
    return found


def _in_the_package() -> list[tuple[str, str, int, list[str]]]:
    """Return the file, function, line and source lines of each call of the package that fixes a seed."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if name != RESOLVER:
            source = path.read_text(encoding="utf-8")
            found += [(name, function, line, source.splitlines()) for function, line in fixed_seeds(source)]
    return found


def test_every_fixed_seed_of_the_package_is_listed_with_its_reason() -> None:
    """A new one resolves the caller's ``random_state``, or states here why it must not."""
    listed = [*FIXED_SAMPLES, *FIXED_DRAWS, *GLOBAL_SEEDS]
    assert all(reason for *_, reason in listed)
    expected = Counter((name, function) for name, function, _ in listed)
    actual = Counter((name, function) for name, function, *_ in _in_the_package())
    assert dict(actual - expected) == {}, "resolve random_state with check_random_state, or add the reason here"
    assert dict(expected - actual) == {}, "listed here, and no longer in the source"


@pytest.mark.parametrize(("listed", "marker"), [(FIXED_SAMPLES, "# Fixed sample: "), (FIXED_DRAWS, "# Fixed draw: ")])
def test_each_fixed_seed_says_on_the_line_above_which_exception_it_is(
    listed: list[tuple[str, str, str]], marker: str
) -> None:
    """The contract asks for the comment, so that a reader of the line can tell an allowed seed from a forgotten one."""
    places = {(name, function) for name, function, _ in listed}
    unmarked = [
        f"{name}:{line}"
        for name, function, line, source in _in_the_package()
        if (name, function) in places and not source[line - 2].strip().startswith(marker)
    ]
    assert unmarked == []


@pytest.mark.parametrize(
    "call",
    [
        "np.random.default_rng(0)",
        "np.random.default_rng(seed=0)",
        "np.random.default_rng()",
        "default_rng([len(y), 3])",
        "np.random.RandomState(1)",
        "np.random.seed(1)",
        "random.seed(13)",
        "random.Random(13)",
        "check_random_state(0)",
        "check_random_state(SEED)",
        "search(x, random_state=0)",
        "stats.multivariate_t(shape=x, seed=SEED)",
    ],
)
def test_the_scan_finds_each_form_of_a_fixed_seed(call: str) -> None:
    assert fixed_seeds(f"SEED = 7\nclass A:\n    def f(self, x, y):\n        return {call}\n") == [("f", 4)]


@pytest.mark.parametrize(
    "call",
    ["check_random_state(random_state)", "check_random_state(None)", "search(x, random_state=rng)", "g(seed=x)"],
)
def test_the_scan_passes_the_callers_own_seed(call: str) -> None:
    assert fixed_seeds(f"SEED = 7\ndef f(x, random_state, rng):\n    return {call}\n") == []


@pytest.mark.parametrize("refused", [True, [0, 1]], ids=["bool", "list"])
def test_a_seed_the_contract_does_not_name_is_refused(refused: object) -> None:
    """These functions handed ``random_state`` to NumPy, which reads ``True`` as the seed 1 and takes a list."""
    x = pd.DataFrame(np.random.default_rng(0).normal(size=(12, 3)), columns=["A", "B", "C"])
    calls = [
        lambda: PCA.parallel_analysis(x, n_simulations=2, random_state=refused),
        lambda: PCA.select_n_components(x, max_components=1, random_state=refused),
        lambda: point_exchange(x, 6, random_state=refused),
        lambda: tietjen_moore_test(x["A"], 1, n_simulations=2, random_state=refused),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="random_state must be"):
            call()


def test_a_fixed_draw_carries_the_monte_carlo_error_that_the_contract_states() -> None:
    """Lenth's simultaneous margin for 15 contrasts, drawn with 20 other seeds, varies by about 1% of its value."""
    contrasts, level = 15, 0.95

    def margin(seed: int) -> float:
        sizes = np.abs(np.random.default_rng([contrasts, seed]).standard_normal((lenth._NULL_DRAWS, contrasts)))
        return float(np.quantile((sizes / lenth._pseudo_standard_error(sizes)[:, None]).max(axis=1), level))

    redrawn = np.array([margin(seed) for seed in range(20)])
    reported = float(np.quantile(lenth._independent_samples(contrasts)[1], level))
    spread = redrawn.std(ddof=1)
    assert 0.005 < spread / np.median(redrawn) < 0.02  # 0.0095: "about 1%" in reproducibility.rst
    assert abs(reported - np.median(redrawn)) < 3 * spread  # the library's own draw is one of them
