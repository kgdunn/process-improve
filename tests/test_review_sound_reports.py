"""Correct reports, in every standard way of printing them: the review rules call no number of them wrong.

Each report is made with statsmodels, scipy or a closed form, and not with the package. The wrong reports at the end
are the other half: a reading that explains them away would be found there.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from functools import cache
from itertools import combinations, product
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats

from process_improve.review import calls, readings, rules, schema

FACTORS = ["Temp", "Time", "Conc", "Speed"]
CENTRE, HALF_RANGE = np.array([160.0, 30.0, 8.0, 300.0]), np.array([10.0, 5.0, 2.0, 50.0])
THREE = ["Temp", "Time", "Temp:Time"]
SIX = ["Temp", "Time", "Conc", "Temp:Time", "Temp:Conc", "Time:Conc"]
HEAD = ["Term", "Coefficient", "Std error", "t", "p-value"]
TITLE = "A printed number is not the one the table gives"
SEEDS = (1, 2, 3)

CUBE = [list(map(float, run)) for run in product((-1, 1), repeat=3)]
TESSERACT = [list(map(float, run)) for run in product((-1, 1), repeat=4)]
STAR = [[float(way) * (at == axis) for at in range(3)] for axis in range(3) for way in (-1, 1)]
DESIGNS = {
    "2^3 twice": CUBE * 2,
    "2^4": TESSERACT,
    "2^4 and 3 at the centre": [*TESSERACT, *[[0.0] * 4] * 3],
    "face-centred": [*CUBE, *STAR, *[[0.0] * 3] * 4],
}

Case = tuple[pd.DataFrame, str]  # the runs, coded or in units, with y; and the report


def runs(seed: int, design: str = "2^3 twice", scale: float = 1.0) -> pd.DataFrame:
    """Return the runs of a design in a random order, coded, and results that Temp, Time and their product move."""
    rng = np.random.default_rng(seed)
    at = rng.permutation(np.array(DESIGNS[design]))
    noise = rng.standard_normal(len(at))
    y = 60 + 4 * at[:, 0] - 2.5 * at[:, 1] + 1.5 * at[:, 0] * at[:, 1] + 0.4 * at[:, 2] + noise
    return pd.DataFrame(at, columns=FACTORS[: at.shape[1]]).assign(y=y * scale)


def in_units(data: pd.DataFrame) -> pd.DataFrame:
    count = data.shape[1] - 1
    return (data.iloc[:, :count] * HALF_RANGE[:count] + CENTRE[:count]).assign(y=data["y"])


def fitted(data: pd.DataFrame, terms: Sequence[str] = THREE, response: str = "y") -> pd.DataFrame:
    """Return the coefficient, standard error, t ratio and p-value of each term, as statsmodels fits them."""
    given = smf.ols(f"{response} ~ {' + '.join(terms)}", data).fit()
    rows = pd.DataFrame({"b": given.params, "s": given.bse, "t": given.tvalues, "p": given.pvalues})
    limits = given.conf_int()
    return rows.assign(low=limits[0], high=limits[1]).loc[list(terms)]


def printed(head: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    said = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in said)


def plain(rows: pd.DataFrame, decimals: int = 3, head: Sequence[str] = HEAD) -> str:
    """Print the four statistics of each term, a t ratio with two decimals at least."""
    return printed(
        head,
        [
            [
                term.replace(":", " x "),
                f"{b:.{decimals}f}",
                f"{s:.{decimals}f}",
                f"{t:.{max(2, decimals - 1)}f}",
                f"{p:.{max(3, decimals)}f}",
            ]
            for term, (b, s, t, p) in zip(rows.index, rows[["b", "s", "t", "p"]].to_numpy(), strict=True)
        ],
    )


def figures(value: float, count: int) -> str:
    """Write a number to a few significant figures, as 5300 and 0.012."""
    if value == 0:
        return "0"
    exponent = count - 1 - math.floor(math.log10(abs(value)))
    return f"{round(value, exponent):.{max(0, exponent)}f}"


# --------------------------------------------------------------------------- the ways to print a correct report
SOUND: dict[str, Callable[[int], Case]] = {}


def sound(name: str) -> Callable[[Callable[[int], Case]], Callable[[int], Case]]:
    def kept(build: Callable[[int], Case]) -> Callable[[int], Case]:
        SOUND[name] = build
        return build

    return kept


def of(
    name: str, report: Callable[[pd.DataFrame], str], design: str = "2^3 twice", terms: Sequence[str] = THREE
) -> None:
    """Add a report that only needs the fit's own statistics."""

    def build(seed: int) -> Case:
        data = runs(seed, design)
        return data, report(fitted(data, terms))

    SOUND[name] = build


for places in (1, 2, 3, 4):
    of(f"{places} decimals", lambda rows, places=places: plain(rows, places))
for each in DESIGNS:
    of(f"the plain report of a {each}", plain, each)
for count, size in product((2, 3), (1.0, 1234.0, 12340.0)):

    @sound(f"{count} significant figures of a response near {60 * size:.0f}")
    def rounded(seed: int, count: int = count, size: float = size) -> Case:
        data = runs(seed, "2^4", size)
        rows = fitted(data)[["b", "s", "t", "p"]]
        return data, printed(
            HEAD,
            [
                [t.replace(":", " x "), *(figures(v, count) for v in row)]
                for t, row in zip(rows.index, rows.to_numpy(), strict=True)
            ],
        )


def tail(rows: pd.DataFrame) -> pd.DataFrame:
    """Test that each effect goes the way that was expected: up, and down for Time."""
    way = np.where(rows.index == "Time", -1.0, 1.0)
    return rows.assign(p=np.where(rows["t"] * way > 0, rows["p"] / 2, 1 - rows["p"] / 2))


of("one-sided p-values, said in the text", lambda rows: "The p-values are one-sided.\n" + plain(tail(rows), 4))
of("one-sided p-values, said in the heading", lambda rows: plain(tail(rows), 4, [*HEAD[:4], "p-value (one-sided)"]))
of("one-sided p-values, not said", lambda rows: plain(tail(rows), 4))
of("one term, with a one-sided p-value", lambda rows: plain(tail(rows), 4), terms=["Temp"])


def for_six(p: pd.Series, method: str) -> np.ndarray:
    ranked = np.argsort(p.to_numpy())
    times = np.full(len(p), len(p)) if method == "Bonferroni" else np.arange(len(p), 0, -1)
    adjusted = np.minimum(1, p.to_numpy()[ranked] * times)
    kept = np.empty(len(p))
    kept[ranked] = adjusted if method == "Bonferroni" else np.maximum.accumulate(adjusted)
    return kept


for method in ("Bonferroni", "Holm"):
    said = f"The p-values are adjusted for six tests by the {method} method.\n"
    of(
        f"{method}, in a column headed adjusted",
        lambda rows, method=method, said=said: (
            said + plain(rows.assign(p=for_six(rows["p"], method)), 3, [*HEAD[:4], "Adjusted p-value"])
        ),
        terms=SIX,
    )
    of(
        f"{method}, said in the text alone",
        lambda rows, method=method, said=said: said + plain(rows.assign(p=for_six(rows["p"], method))),
        terms=SIX,
    )
of(
    "a p-value and an adjusted one",
    lambda rows: printed(
        [*HEAD, "Adjusted p-value (Holm)"],
        [
            [t.replace(":", " x "), f"{r.b:.3f}", f"{r.s:.3f}", f"{r.t:.2f}", f"{r.p:.3f}", f"{a:.3f}"]
            for (t, r), a in zip(rows.iterrows(), for_six(rows["p"], "Holm"), strict=True)
        ],
    ),
    terms=SIX,
)


def split_plot(seed: int, before: str, column: bool = False) -> Case:
    """Temp is set for four whole plots of four runs, and tested against their error, on 2 degrees of freedom."""
    rng = np.random.default_rng(seed)
    at = np.array(sorted(CUBE) * 2)
    plot = np.repeat([0, 1, 2, 3], 4)
    y = (
        60
        + 4 * at[:, 0]
        - 2.5 * at[:, 1]
        + 1.5 * at[:, 0] * at[:, 1]
        + rng.normal(0, 1.5, 4)[plot]
        + rng.standard_normal(16)
    )
    model = np.column_stack([np.ones(16), at, *(at[:, a] * at[:, b] for a, b in combinations(range(3), 2))])
    b = np.linalg.lstsq(model, y, rcond=None)[0]
    left = y - model @ b
    whole = 4 * sum(left[plot == each].mean() ** 2 for each in range(4))
    rows = []
    for term, value in zip(SIX, b[1:], strict=True):
        freedom, error = (
            (2, math.sqrt(whole / 2 / 16)) if term == "Temp" else (7, math.sqrt((left @ left - whole) / 7 / 16))
        )
        t = value / error
        row = [
            term.replace(":", " x "),
            f"{value:.3f}",
            f"{error:.3f}",
            f"{t:.2f}",
            f"{2 * stats.t.sf(abs(t), freedom):.3f}",
        ]
        rows.append([*row[:4], freedom, row[4]] if column else row)
    head = [*HEAD[:4], "df", HEAD[4]] if column else HEAD
    return pd.DataFrame(at, columns=FACTORS[:3]).assign(y=y), f"A split-plot design.\n{before}\n{printed(head, rows)}"


SOUND["a split plot, with both errors stated"] = lambda seed: split_plot(
    seed, "Whole-plot error degrees of freedom: 2. Subplot error degrees of freedom: 7."
)
SOUND["a split plot, with no degrees of freedom"] = lambda seed: split_plot(seed, "It was fitted by REML.")
SOUND["a split plot, the residual's 7 stated"] = lambda seed: split_plot(
    seed, "The residual degrees of freedom are 7; Temp is tested on 2."
)
SOUND["a split plot, with a column of them"] = lambda seed: split_plot(
    seed, "Residual degrees of freedom: 7.", column=True
)


@sound("an analysis of variance")
def anova(seed: int) -> Case:
    data = runs(seed)
    rows = [[t.replace(":", " x "), 1, f"{r.t**2:.2f}", f"{r.p:.3f}"] for t, r in fitted(data).iterrows()]
    return data, "Residual degrees of freedom: 12\n" + printed(["Source", "df", "F", "p-value"], rows)


@sound("a column of ones for the degrees of freedom of each term")
def of_each_term(seed: int) -> Case:
    data = runs(seed)
    rows = [
        [t.replace(":", " x "), 1, f"{r.b:.3f}", f"{r.s:.3f}", f"{r.t:.2f}", f"{r.p:.4f}"]
        for t, r in fitted(data).iterrows()
    ]
    return data, printed(["Term", "DF", "Estimate", "Standard error", "t value", "p-value"], rows)


def lenth(seed: int, simulated: bool) -> Case:
    data = runs(seed, "2^4")
    groups = [group for size in range(1, 5) for group in combinations(FACTORS, size)]
    effect = np.array([2 * np.mean(data["y"] * data[list(group)].prod(axis=1)) for group in groups])

    def pseudo(values: np.ndarray) -> np.ndarray:
        first = 1.5 * np.median(abs(values), axis=-1, keepdims=True)
        return 1.5 * np.nanmedian(np.where(abs(values) < 2.5 * first, abs(values), np.nan), axis=-1, keepdims=True)

    error = pseudo(effect)
    t = effect / error
    p = 2 * stats.t.sf(abs(t), 5)
    if simulated:
        noise = np.random.default_rng(seed).standard_normal((4000, 15))
        p = np.mean(abs(noise / pseudo(noise)).ravel()[:, None] >= abs(t), axis=0)
    rows = [
        [" x ".join(g), f"{e:.3f}", f"{error[0]:.3f}", f"{r:.2f}", f"{c:.3f}"]
        for g, e, r, c in zip(groups, effect, t, p, strict=True)
    ]
    return data, "Lenth's method.\n" + printed(["Term", "Effect", "Pseudo standard error", "t ratio", "p-value"], rows)


SOUND["Lenth's method, on 5 degrees of freedom"] = lambda seed: lenth(seed, simulated=False)
SOUND["Lenth's method, with simulated p-values"] = lambda seed: lenth(seed, simulated=True)


def known_error(seed: int, heading: str) -> Case:
    data = runs(seed, "2^4")
    rows = fitted(data).assign(s=1 / 4)
    rows = rows.assign(t=rows["b"] / rows["s"], p=2 * stats.norm.sf(abs(rows["b"] / rows["s"])))
    return data, "The error is known from earlier work: 1.0.\n" + plain(rows, 4, ["Term", *HEAD[1:3], heading, HEAD[4]])


SOUND["a known error, headed z"] = lambda seed: known_error(seed, "z")
SOUND["a known error, headed t"] = lambda seed: known_error(seed, "t")


def robust(seed: int, kind: str, t: bool, heading: str = HEAD[2]) -> Case:
    data = runs(seed)
    given = smf.ols(f"y ~ {' + '.join(SIX)}", data).fit().get_robustcov_results(kind, use_t=t)
    rows = pd.DataFrame({"b": given.params, "s": given.bse, "t": given.tvalues, "p": given.pvalues}).iloc[1:]
    return data, plain(rows.set_axis(SIX), 3, [*HEAD[:2], heading, *HEAD[3:]])


SOUND["robust errors HC3"] = lambda seed: robust(seed, "HC3", t=True)
SOUND["robust errors HC1, with normal p-values"] = lambda seed: robust(seed, "HC1", t=False)
SOUND["robust errors, said in the heading"] = lambda seed: robust(seed, "HC3", True, "Robust standard error")


@sound("weighted least squares")
def weighted(seed: int) -> Case:
    data = runs(seed)
    given = smf.wls(f"y ~ {' + '.join(THREE)}", data, weights=np.random.default_rng(seed).uniform(0.5, 2, 16)).fit()
    rows = pd.DataFrame({"b": given.params, "s": given.bse, "t": given.tvalues, "p": given.pvalues}).loc[THREE]
    return data, plain(rows)


for words in (
    "",
    "Residual degrees of freedom: 15.\n",
    "Pure error degrees of freedom: 2.\n",
    "The full model leaves 8 residual degrees of freedom; the table is of the reduced model.\n",
    "The replicates give 2 error degrees of freedom.\n",
):

    @sound(f"the logarithm of the response. {words.strip()}")
    def logarithm(seed: int, words: str = words) -> Case:
        data = runs(seed, "2^4 and 3 at the centre")
        return data, f"The model is of log(y). {words}" + plain(fitted(data, response="np.log(y)"), 4)


# --------------------------------------------------------------------------- effects, and the headings of columns
def doubled(rows: pd.DataFrame, error: bool = True) -> pd.DataFrame:
    return rows.assign(b=2 * rows["b"], s=(2 if error else 1) * rows["s"])


for heading in ("Effect", "Estimated effect", "Effect estimate", "Effect (low to high)"):
    of(
        f"{heading}, with the error of the effect",
        lambda rows, heading=heading: plain(doubled(rows), 3, ["Term", heading, *HEAD[2:]]),
    )
of(
    "effects, with the error of the coefficient",
    lambda rows: plain(doubled(rows, error=False), 3, ["Term", "Effect", *HEAD[2:]]),
)
of(
    "one estimated effect",
    lambda rows: plain(doubled(rows), 3, ["Term", "Estimated effect", *HEAD[2:]]),
    terms=["Temp"],
)
of("twice the coefficient, headed coefficient", lambda rows: plain(doubled(rows)))
of(
    "the error headed SE of the effect",
    lambda rows: plain(doubled(rows), 3, ["Term", "Effect", "SE of the effect", *HEAD[3:]]),
)
of(
    "an effect, a coefficient and a standardized effect",
    lambda rows: printed(
        ["Term", "Effect", *HEAD[1:3], "Standardized effect", HEAD[4]],
        [
            [t.replace(":", " x "), f"{2 * r.b:.3f}", f"{r.b:.3f}", f"{r.s:.3f}", f"{r.t:.2f}", f"{r.p:.3f}"]
            for t, r in rows.iterrows()
        ],
    ),
)
for ends in (
    ("Lower 95% limit of the coefficient", "Upper 95% limit of the coefficient"),
    ("Coefficient, low", "Coefficient, high"),
):
    of(
        f"limits headed {ends[0]}",
        lambda rows, ends=ends: printed(
            [*HEAD[:4], *ends, HEAD[4]],
            [
                [
                    t.replace(":", " x "),
                    f"{r.b:.3f}",
                    f"{r.s:.3f}",
                    f"{r.t:.2f}",
                    f"{r.low:.3f}",
                    f"{r.high:.3f}",
                    f"{r.p:.3f}",
                ]
                for t, r in rows.iterrows()
            ],
        ),
    )
of(
    "limits headed Effect, 95% low",
    lambda rows: printed(
        ["Term", "Effect", *HEAD[2:4], "Effect, 95% low", "Effect, 95% high"],
        [
            [
                t.replace(":", " x "),
                f"{2 * r.b:.3f}",
                f"{2 * r.s:.3f}",
                f"{r.t:.2f}",
                f"{2 * r.low:.3f}",
                f"{2 * r.high:.3f}",
            ]
            for t, r in rows.iterrows()
        ],
    ),
)
of(
    "limits in one cell",
    lambda rows: printed(
        ["Term", "Coefficient", "95% CI"],
        [[t.replace(":", " x "), f"{r.b:.3f}", f"{r.low:.2f} to {r.high:.2f}"] for t, r in rows.iterrows()],
    ),
)
of(
    "a percentage headed effect",
    lambda rows: printed(
        ["Term", "Effect (%)"],
        [[t.replace(":", " x "), f"{100 * abs(r.b) / abs(rows.b).sum():.1f}"] for t, r in rows.iterrows()],
    ),
)
of(
    "absolute effects",
    lambda rows: printed(
        ["Term", "Absolute effect"], [[t.replace(":", " x "), f"{abs(2 * r.b):.3f}"] for t, r in rows.iterrows()]
    ),
)
of(
    "effects with no sign",
    lambda rows: printed(
        ["Term", "Effect"], [[t.replace(":", " x "), f"{abs(2 * r.b):.3f}"] for t, r in rows.iterrows()]
    ),
)
of(
    "the size of t",
    lambda rows: plain(
        doubled(rows).assign(t=abs(rows["t"])), 3, ["Term", "Effect", "Std error", "Absolute t value", "p-value"]
    ),
)
of(
    "a standardized coefficient",
    lambda rows: printed(
        ["Term", "Standardized coefficient", "t", "p"],
        [[t.replace(":", " x "), f"{r.b / 5:.3f}", f"{r.t:.2f}", f"{r.p:.3f}"] for t, r in rows.iterrows()],
    ),
)
of(
    "p-values in words",
    lambda rows: printed(
        HEAD,
        [
            [t.replace(":", " x "), f"{r.b:.3f}", f"{r.s:.3f}", f"{r.t:.2f}", "<0.05" if r.p < 0.05 else "n.s."]
            for t, r in rows.iterrows()
        ],
    ),
    terms=SIX,
)
of("every two-factor interaction", plain, terms=SIX)


def by_tabs(rows: pd.DataFrame, head: Sequence[str]) -> str:
    """Return the table as an analysis prints it: tabs between the cells, and no name over the terms."""
    lines = [line.strip("| ").replace(" | ", "\t") for line in plain(rows).splitlines()[2:]]
    return "\n".join(["\t".join(["", *head]), *lines])


of("headings with a bar, by tabs", lambda rows: by_tabs(rows, ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]))


@sound("the full model and the pooled one in one report")
def pooled(seed: int) -> Case:
    data = runs(seed)
    return (
        data,
        f"{plain(fitted(data, SIX))}\n\nAfter pooling, with 12 residual degrees of freedom:\n{plain(fitted(data))}",
    )


# --------------------------------------------------------------------------- units, levels, signs and labels
@sound("natural units, with a product")
def natural(seed: int) -> Case:
    data = in_units(runs(seed, "2^4"))
    return data, plain(fitted(data, [*FACTORS, "Temp:Time"]), 5)


@sound("natural units, with the pure error's degrees of freedom")
def natural_and_pure(seed: int) -> Case:
    data = in_units(runs(seed))
    return data, "The replicates give 8 error degrees of freedom; the table is tested by the residual.\n" + plain(
        fitted(data), 5
    )


@sound("a coded report of a table in units")
def coded(seed: int) -> Case:
    data = runs(seed)
    return in_units(data), plain(fitted(data))


@sound("coefficients in both units, in two columns")
def both_units(seed: int) -> Case:
    data = runs(seed)
    rows = zip(fitted(data, FACTORS[:3]).iterrows(), fitted(in_units(data), FACTORS[:3])["b"], strict=True)
    head = ["Term", "Coefficient (coded)", "Coefficient (natural)", "t", "p-value"]
    return in_units(data), printed(
        head, [[t, f"{r.b:.3f}", f"{b:.4f}", f"{r.t:.2f}", f"{r.p:.3f}"] for (t, r), b in rows]
    )


@sound("a coded report, from 0 to 1")
def from_zero(seed: int) -> Case:
    data = runs(seed)
    return data, plain(fitted(((data.iloc[:, :3] + 1) / 2).assign(y=data["y"])))


@sound("numbers cut off")
def cut_off(seed: int) -> Case:
    data = runs(seed)
    rows = fitted(data)
    return data, plain(
        rows.assign(
            **{key: np.trunc(rows[key] * 1000) / 1000 for key in ("b", "s", "p")}, t=np.trunc(rows["t"] * 100) / 100
        )
    )


@sound("a family of tests, with no method named")
def family_wise(seed: int) -> Case:
    data = runs(seed)
    rows = fitted(data)
    return data, "Family-wise p-values (three tests).\n" + plain(rows.assign(p=1 - (1 - rows["p"]) ** 3))


for words in (
    "The coded levels are Temp: -1 = 170, +1 = 150; Time: -1 = 25, +1 = 35.",
    "Temp was coded with 170 (-1) and 150 (+1).",
    "| Factor | -1 | +1 |\n|---|---|---|\n| Temp | 170 | 150 |\n| Time | 25 | 35 |\n",
):

    @sound(f"levels the other way round: {words[:40]}")
    def other_levels(seed: int, words: str = words) -> Case:
        data = runs(seed)
        return in_units(data), f"{words}\n\n" + plain(fitted(data.assign(Temp=-data["Temp"])))


for words in ("The model is of the loss, which is 100 - y.", "The signs are opposite to those of the yield."):

    @sound(f"a response the other way round: {words}")
    def other_response(seed: int, words: str = words) -> Case:
        data = runs(seed)
        return in_units(data), f"{words}\n" + plain(fitted(data.assign(y=100 - data["y"])))


@sound("a loss, with levels the other way round")
def both_ways(seed: int) -> Case:
    data = runs(seed)
    turned = data.assign(Temp=-data["Temp"], y=100 - data["y"])
    return in_units(data), "The model is of the loss. Temp: -1 = 170, +1 = 150.\n\n" + plain(fitted(turned))


for words in (
    "An effect is the average at the low setting minus the average at the high setting.",
    "An effect is the change from the high to the low setting.",
):
    of(
        f"effects low minus high: {words[-20:]}",
        lambda rows, words=words: (
            f"{words}\n" + printed(["Term", "Effect"], [[t, f"{-2 * r.b:.3f}"] for t, r in rows.iterrows()])
        ),
        terms=["Temp", "Time"],
    )


def of_labels(seed: int, coding: tuple[float, float], crossed: bool) -> Case:
    """Make the third factor a supplier, which a report codes as it likes."""
    data = runs(seed)
    named = np.where(data["Conc"] > 0, "Acme", "Zeta")
    data = data.assign(y=data["y"] + 3 * data["Conc"], Supplier=data["Conc"] * coding[0] + coding[1])
    terms = ["Temp", "Time", "Supplier", *(["Temp:Supplier"] if crossed else [])]
    return data[["Temp", "Time"]].assign(Supplier=named, y=data["y"]), plain(fitted(data, terms))


for coding, crossed in product(((1, 0), (-1, 0), (0.5, 0.5), (-0.5, 0.5)), (False, True)):
    SOUND[f"two labels coded {coding}, crossed {crossed}"] = lambda seed, coding=coding, crossed=crossed: of_labels(
        seed, coding, crossed
    )


def in_blocks(seed: int, in_model: bool) -> Case:
    data = runs(seed).assign(Day=np.repeat(["d1", "d2"], 8))
    data["y"] += 3 * (data["Day"] == "d2")
    rows = fitted(data, [*THREE, *(["Day"] if in_model else [])][:3]) if not in_model else None
    if rows is None:
        given = smf.ols(f"y ~ Day + {' + '.join(THREE)}", data).fit()
        rows = pd.DataFrame({"b": given.params, "s": given.bse, "t": given.tvalues, "p": given.pvalues}).loc[THREE]
    return data, plain(rows)


SOUND["fixed blocks"] = lambda seed: in_blocks(seed, in_model=True)
SOUND["blocks left out of the model"] = lambda seed: in_blocks(seed, in_model=False)


def blend(seed: int, terms: Sequence[str]) -> Case:
    at = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]] * 2)
    data = pd.DataFrame(at, columns=["Oil", "Wax", "Gum"])
    y = 10 * data["Oil"] + 12 * data["Wax"] + 14 * data["Gum"] + 8 * data["Oil"] * data["Wax"]
    data["y"] = y + np.random.default_rng(seed).normal(0, 0.3, 12)
    given = smf.ols(f"y ~ {' + '.join(terms)}", data).fit()
    rows = pd.DataFrame({"b": given.params, "s": given.bse, "t": given.tvalues, "p": given.pvalues}).drop(
        "Intercept", errors="ignore"
    )
    rows.index = [term.replace("I(", "").replace(" ** 2)", "²") for term in rows.index]
    return data, plain(rows)


SOUND["a blending model"] = lambda seed: blend(seed, ["-1", "Oil", "Wax", "Gum", "Oil:Wax", "Oil:Gum", "Wax:Gum"])
SOUND["a slack-variable model"] = lambda seed: blend(seed, ["Oil", "Wax", "Oil:Wax", "I(Oil ** 2)", "I(Wax ** 2)"])


@sound("a square with a negative coefficient")
def square(seed: int) -> Case:
    data = runs(seed, "face-centred")
    data["y"] -= 3 * data["Temp"] ** 2
    rows = fitted(data, [*THREE, "I(Temp ** 2)"])
    return data, plain(rows.rename(index={"I(Temp ** 2)": "Temp²"}))


# --------------------------------------------------------------------------- the reviews
@cache
def made(tool: str, given: str, call_id: str) -> dict[str, Any]:
    """Make a call once: the reports of one table ask for the same ones."""
    return calls.run(tool, json.loads(given), call_id)


def reviewed(data: pd.DataFrame, report: str) -> dict[str, Any]:
    """Return the review of the runs and the report, once the checker has taken it."""
    roles = {"y": "response", "Day": "block"}
    columns = [{"name": name, "role": roles.get(name, "factor")} for name in data.columns]
    table = {"columns": columns, "rows": data.to_numpy().tolist(), "in_run_order": True}
    trace: dict[str, dict[str, Any]] = {}
    while new := [each for each in rules.plan(rules.read(table), trace, report) if each["id"] not in trace]:
        trace |= {each["id"]: made(each["tool"], json.dumps(each["input"]), each["id"]) for each in new}
    review = rules.write(table, trace, report)
    passed, said = schema.checked(review, trace, rules.document_of(table, report))
    assert passed, said
    return review


def called_wrong(review: dict[str, Any]) -> list[str]:
    wrong = [claim["quantity"] for claim in review["claims"] if claim.get("note") in readings.WRONG]
    assert bool(wrong) == (TITLE in [finding["title"] for finding in review["findings"]])
    return wrong


@pytest.mark.slow
@pytest.mark.parametrize("name", SOUND)
def test_a_correct_report_has_no_number_called_wrong(name: str) -> None:
    """An accusation needs a reading that is the only one: each of these has another."""
    for seed in SEEDS:
        data, report = SOUND[name](seed)
        assert called_wrong(reviewed(data, report)) == [], report


def said_of(review: dict[str, Any]) -> tuple[str, str]:
    """Return the check on the document's numbers: its status and its reason."""
    return next((each["status"], each["reason"]) for each in review["checks"] if each["id"] == "data_as_analyzed")


def headline(review: dict[str, Any]) -> str:
    return schema.rating(schema.Review.model_validate(review))


CLEAN = "No check found a problem"
MAY = "the report may "
#: Whether the check is sure of a correct report, and words of its reason: a reading that the table itself states is
#: what it prints, and one that it does not state is left to the reader, whatever the text says.
NAMED = {
    "3 decimals": ("ok", "12 are those these fits give."),
    "one-sided p-values, said in the heading": ("ok", "of a one-sided test, as the table says."),
    "one term, with a one-sided p-value": ("cannot_tell", "that of a one-sided test: " + MAY + "test one side."),
    "Holm, in a column headed adjusted": ("ok", "adjusted for 6 tests by the Holm method, as the table says."),
    "Bonferroni, said in the text alone": ("cannot_tell", "by the Bonferroni method: " + MAY + "adjust them."),
    "robust errors HC1, with normal p-values": ("cannot_tell", "those of the normal distribution: "),
    "robust errors, said in the heading": ("cannot_tell", "The heading 'Robust standard error' says 'robust'"),
    "absolute effects": ("ok", "is the fit's but for a minus sign, as the table says."),
    "effects with no sign": ("cannot_tell", "but for a minus sign: " + MAY + "print sizes under the heading 'Effect'."),
    "one estimated effect": ("ok", "The standard error is twice the fit's, as the table says."),
    "twice the coefficient, headed coefficient": ("cannot_tell", "The 3 standard errors are twice the fit's"),
    "natural units, with a product": (
        "cannot_tell",
        "in the units of the table: " + MAY + "fit the factors in their own",
    ),
    "coefficients in both units, in two columns": (
        "ok",
        "The 3 coefficients are the fit's in the units of the table, as",
    ),
    "a coded report, from 0 to 1": ("cannot_tell", "the fit's with each factor from 0 to 1: "),
    "numbers cut off": ("cannot_tell", "cut off at the last decimal, and not rounded: "),
    "two labels coded (0.5, 0.5), crossed False": ("cannot_tell", "with two labels coded another way: "),
    "levels the other way round: Temp was coded with 170 (-1) and 150 (+1)": (
        "ok",
        "-1 is the high level, as the table",
    ),
    "a response the other way round: The model is of the loss, which is 100 - y.": (
        "cannot_tell",
        readings.OTHER_RESPONSE,
    ),
    "headings with a bar, by tabs": ("ok", "12 are those these fits give."),
    "an analysis of variance": ("cannot_tell", "The column headed 'F' was not read."),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMED)
def test_a_reading_is_counted_apart_and_left_to_the_reader_unless_the_table_states_it(name: str) -> None:
    build = SOUND.get(name) or next(build for kind, build in SOUND.items() if kind.startswith(name[:66]))
    status, words = NAMED[name]
    found = [reviewed(*build(seed)) for seed in SEEDS]
    review = next((each for each in found if words in said_of(each)[1]), found[0])
    assert words in said_of(review)[1]
    assert said_of(review)[0] == status
    if not review["findings"]:
        assert headline(review).startswith(CLEAN) == (status == "ok")
    plain = sum(claim["status"] == "reproduced" for claim in review["claims"])
    assert f"could place, {plain} are those these fits give." in said_of(review)[1]
    assert f" {plain} number(s) of the document were reproduced" in review["summary"]


# --------------------------------------------------------------------------- the reports that are wrong
Row = list[float]


def _change(at: int, column: int, by: Callable[[float], float]) -> Callable[[list[Row]], list[Row]]:
    def changed(rows: list[Row]) -> list[Row]:
        return [[by(x) if (n, m) == (at, column) else x for m, x in enumerate(row)] for n, row in enumerate(rows)]

    return changed


FAULTS: dict[str, Callable[[list[Row]], list[Row]]] = {
    "every number times 1.2": lambda rows: [[1.2 * x for x in row] for row in rows],
    "invented": lambda _: [[1.7, 0.4, -2.9, 0.61], [-0.9, 1.3, 3.3, 0.02], [2.2, 0.8, 0.4, 0.33]],
    "one coefficient times 1.5": _change(0, 0, lambda b: 1.5 * b),
    "two coefficients of three": lambda rows: [
        [1.3 * row[0], *row[1:]] if at < 2 else row for at, row in enumerate(rows)
    ],
    "one standard error": _change(1, 1, lambda s: 1.3 * s),
    "one t ratio": _change(2, 2, lambda t: 1.3 * t),
    "one p-value": _change(1, 3, lambda _: 0.4),
    "one sign of a coefficient": _change(0, 0, lambda b: -b),
    "one sign of a t ratio": _change(0, 2, lambda t: -t),
}


@pytest.mark.slow
@pytest.mark.parametrize("fault", FAULTS)
def test_a_wrong_report_is_still_found(fault: str) -> None:
    for seed, design in product(SEEDS, DESIGNS):
        data = runs(seed, design)
        rows = fitted(data)
        wrong = FAULTS[fault](rows[["b", "s", "t", "p"]].to_numpy().tolist())
        review = reviewed(data, plain(pd.DataFrame(wrong, columns=["b", "s", "t", "p"], index=rows.index)))
        assert called_wrong(review), (seed, design)
        assert said_of(review)[0] == "concern"


# --------------------------------------------------------------------------- numbers that only a reading gives
ASSUMED: dict[str, tuple[Callable[[list[Row]], list[Row]], str]] = {
    "every sign reversed": (lambda rows: [[-b, s, -t, p] for b, s, t, p in rows], readings.OTHER_RESPONSE),
    "every sign lost": (
        lambda rows: [[abs(b), s, abs(t), p] for b, s, t, p in rows],
        "may print sizes under the heading 't'",
    ),
    "every coefficient doubled": (
        lambda rows: [[2 * b, s, t, p] for b, s, t, p in rows],
        "The 3 coefficients are twice the fit's: the report may print effects under the heading 'Coefficient'.",
    ),
    "every coefficient and error doubled": (
        lambda rows: [[2 * b, 2 * s, t, p] for b, s, t, p in rows],
        "The 3 standard errors are twice the fit's: the report may print effects",
    ),
    "every p-value halved": (lambda rows: [[b, s, t, p / 2] for b, s, t, p in rows], "those of a one-sided test: "),
    "the signs of the terms that hold Temp": (
        lambda rows: [[b * way, s, t * way, p] for (b, s, t, p), way in zip(rows, (-1, 1, -1), strict=True)],
        "The signs of the terms that hold Temp are the opposite of the fit's: the report may code it the other way",
    ),
}
#: Sentences that say nothing of the table, and hold words that once decided what its numbers mean.
IDLE = (
    "",
    "There was no loss of material during the trial.",
    "The temperature was lowered from its high to its low setting between runs.",
    "The low setting costs less than the high setting. The signs of wear did not change.",
    "The pH was adjusted by adding acid. A process simulator chose the ranges.",
    "Tukey's box plot shows the results.",
)
HEADINGS = {
    "Fitted coefficient": ["Term", "Fitted coefficient", "Std error", "Observed t", "p-value"],
    "Linear coefficient": ["Term", "Linear coefficient", "SE Coef", "t ratio", "Prob > t"],
}


def faint(seed: int) -> pd.DataFrame:
    """Return runs whose effects are small enough for each p-value to be printed."""
    data = runs(seed)
    noise = np.random.default_rng(seed + 50).standard_normal(16)
    return data.assign(y=60 + 0.7 * data["Temp"] - 0.6 * data["Time"] + 0.5 * data["Temp"] * data["Time"] + noise)


def changed(rows: pd.DataFrame, by: Callable[[list[Row]], list[Row]]) -> pd.DataFrame:
    numbers = by(rows[["b", "s", "t", "p"]].to_numpy().tolist())
    return pd.DataFrame(numbers, columns=["b", "s", "t", "p"], index=rows.index)


@pytest.mark.slow
@pytest.mark.parametrize("sentence", IDLE)
@pytest.mark.parametrize("kind", ASSUMED)
def test_a_reading_the_table_does_not_state_is_no_confirmation_and_no_sentence_makes_it_one(
    kind: str, sentence: str
) -> None:
    by, words = ASSUMED[kind]
    for seed in SEEDS:
        data = faint(seed)
        review = reviewed(data, f"{sentence}\n{plain(changed(fitted(data), by), 4)}")
        status, reason = said_of(review)
        assert called_wrong(review) == []
        assert (status, words in reason) == ("cannot_tell", True), reason
        apart = sum(claim.get("cause") == "method" for claim in review["claims"])
        assert 0 < apart <= 12
        assert (
            f" {12 - apart} number(s) of the document were reproduced, and {apart} more by a reading"
            in review["summary"]
        )
        assert not headline(review).startswith(CLEAN)
        assert "The document says" not in reason


@pytest.mark.slow
def test_a_p_value_headed_two_sided_is_not_read_as_one_sided() -> None:
    for seed in SEEDS:
        data = faint(seed)
        halved = changed(fitted(data), ASSUMED["every p-value halved"][0])
        review = reviewed(data, plain(halved, 4, [*HEAD[:4], "p-value (two-sided)"]))
        assert len(called_wrong(review)) == 3


@pytest.mark.slow
@pytest.mark.parametrize("before", [*IDLE, *HEADINGS])
@pytest.mark.parametrize("fault", FAULTS)
def test_no_sentence_and_no_idle_word_of_a_heading_hides_a_wrong_number(fault: str, before: str) -> None:
    for seed in SEEDS[:2]:
        data = faint(seed)
        wrong = plain(changed(fitted(data), FAULTS[fault]), 4, HEADINGS.get(before, HEAD))
        review = reviewed(data, wrong if before in HEADINGS else f"{before}\n{wrong}")
        assert called_wrong(review), wrong
        assert " are wrong: " in said_of(review)[1]


@pytest.mark.slow
def test_coefficients_without_their_signs_beside_signed_t_ratios_are_wrong() -> None:
    data = faint(1)
    review = reviewed(data, plain(changed(fitted(data), lambda rows: [[abs(b), s, t, p] for b, s, t, p in rows]), 4))
    assert called_wrong(review) == ["Coefficient of Time on y"]
    cells = [[t.replace(":", " x "), f"{abs(r.b):.4f}", f"{r.t:.2f}"] for t, r in fitted(data).iterrows()]
    alone = reviewed(data, printed(["Term", "Coefficient", "t"], cells))
    assert called_wrong(alone) == ["Coefficient of Time on y"], "with no column of errors"


@pytest.mark.slow
@pytest.mark.parametrize("twice", ["b", "s"])
def test_a_table_with_effects_and_coefficients_says_which_is_which(twice: str) -> None:
    data = faint(1)
    rows = fitted(data)
    wrong = rows.assign(**{twice: 2 * rows[twice]})
    cells = [
        [t.replace(":", " x "), f"{2 * rows.b[t]:.3f}", f"{r.b:.3f}", f"{r.s:.3f}", f"{r.t:.2f}", f"{r.p:.4f}"]
        for t, r in wrong.iterrows()
    ]
    review = reviewed(data, printed(["Term", "Effect", "Coef", "SE Coef", "T-Value", "P-Value"], cells))
    assert said_of(review)[0] != "ok"
    assert "twice" not in said_of(review)[1]
    assert not headline(review).startswith(CLEAN)


@pytest.mark.slow
@pytest.mark.parametrize("heading", ["b", "Value", "Koeffizient"])
def test_a_column_of_values_that_was_not_read_is_said_to_be_not_read(heading: str) -> None:
    data = faint(1)
    review = reviewed(data, plain(fitted(data), 4, ["Term", heading, *HEAD[2:]]))
    assert said_of(review)[0] == "cannot_tell"
    assert f" The column headed '{heading}' was not read." in said_of(review)[1]
    assert not headline(review).startswith(CLEAN)
    alone = reviewed(data, printed(["Term", heading], [[t, f"{r.b:.3f}"] for t, r in fitted(data).iterrows()]))
    bare = reviewed(data, "\n".join(plain(fitted(data)).splitlines()[2:]))
    assert said_of(bare)[1].endswith(" A table with no headings was not read.")
    assert not headline(bare).startswith(CLEAN)
    assert not headline(alone).startswith(CLEAN)


@pytest.mark.slow
def test_a_wrong_effect_given_in_a_sentence_alone_is_said_to_be_not_read() -> None:
    data = runs(1)
    b = fitted(data).loc["Temp", "b"]
    review = reviewed(data, f"The effect of Temp was {3 * b:.3f}, and the R-squared was high.")
    assert "An effect given in a sentence was not read" in said_of(review)[1]
    assert not headline(review).startswith(CLEAN)


STATEMENTS = (
    "| Factor | Low | High |\n|---|---|---|\n| Temp | 170 | 150 |\n| Time | 25 | 35 |\n",
    "Low level of Temp: 170. High level of Temp: 150.",
    "Temp ran from 170 (low, -1) to 150 (high, +1).",
    "x1 = (160 - Temp)/10 and x2 = (Time - 30)/5",
    "Temp (-1: 170, +1: 150)",
    "The model is of -y, so that a lower value is better.",
    "A negative coefficient means that y rises.",
    "We minimised the defect rate, which is 1 less the y.",
    "The response modelled is the scrap, 100 % minus y.",
)


@pytest.mark.slow
@pytest.mark.parametrize("statement", STATEMENTS)
def test_a_correct_report_that_states_its_signs_in_any_words_is_not_wrong(statement: str) -> None:
    for seed in SEEDS:
        data = runs(seed)
        turned = data.assign(Temp=-data["Temp"]) if "Temp" in statement else data.assign(y=100 - data["y"])
        review = reviewed(in_units(data), f"{statement}\n\n{plain(fitted(turned))}")
        assert called_wrong(review) == []
        listed = statement.startswith("Temp (-1")
        assert (said_of(review)[0] == "ok") == listed
        assert ("opposite of the fit's: " in said_of(review)[1]) != (
            listed and "as the table" not in said_of(review)[1]
        )


@pytest.mark.slow
@pytest.mark.parametrize("decimals", [2, 3])
def test_numbers_worked_out_from_the_printed_ones_are_the_fit_s(decimals: int) -> None:
    for seed in range(1, 7):
        data = runs(seed)
        rows = []
        for term, r in fitted(data).iterrows():
            b, s = round(r.b, decimals), round(r.s, decimals)
            p = 2 * stats.t.sf(abs(b / s), 12)
            rows.append(
                [str(term).replace(":", " x "), f"{b:.{decimals}f}", f"{s:.{decimals}f}", f"{b / s:.2f}", f"{p:.4f}"]
            )
        assert said_of(reviewed(data, printed(HEAD, rows)))[0] == "ok"
        halves = [[row[0], f"{2 * float(row[1]):.1f}", f"{round(2 * float(row[1]), 1) / 2:.2f}"] for row in rows]
        assert said_of(reviewed(data, printed(["Term", "Effect", "Coefficient"], halves)))[0] == "ok"


# --------------------------------------------------------------------------- one reading at a time
@pytest.mark.parametrize(
    ("heading", "key", "caution"),
    [
        ("Coefficient", "coefficient", ""),
        ("Estimate", "coefficient", ""),
        ("Average effect", "effects", ""),
        ("Coefficient (natural)", "coefficient", "natural"),
        ("Effect on Strength (MPa)", "effects", ""),
        ("Effect (%)", "effects", "%"),
        ("Rank of the effect", "effects", "Rank"),
        ("Effect, low to high", "effects", ""),
        ("Effect low", None, ""),
        ("Std. Err.", "std_error", ""),
        ("Robust standard error", "std_error", "Robust"),
        ("Standardized effect", "t_value", ""),
        ("Standardized coefficient", None, ""),
        ("Prob > t", "p_value", ""),
        ("p-value (permutation)", "p_value", "permut"),
        ("Adjusted p", "p_value", "Adjusted"),
        ("df", "freedom", ""),
        ("Comment", None, ""),
    ],
)
def test_a_heading_says_what_its_column_holds_and_what_gives_it_another_meaning(
    heading: str, key: str | None, caution: str
) -> None:
    column = readings.column_of(heading, ["Strength", "MPa"])
    assert (column.key if column else None, column.caution if column else "") == (key, caution)


def test_the_caption_and_the_footnote_that_touch_a_table_are_its_words_and_no_other_line() -> None:
    table = "| Term | p |\n|---|---|\n| A | 0.1 |"
    for text, beside in (
        (f"Table 2. One-sided tests\n{table}\n* p < 0.05", "Table 2. One-sided tests * p < 0.05"),
        (f"The tests are one-sided.\n{table}\nThey are adjusted.", ""),
        (f"Table 2. One-sided tests\n\n{table}", ""),
    ):
        assert [found[2] for found in rules._tables(text)] == [beside]


@pytest.mark.parametrize(
    ("cell", "half"),
    [("5300", 50), ("360", 5), ("14", 0.5), ("4.10", 0.005), ("0", 0.5), ("0.000", 0.0005), ("−20", 5)],  # noqa: RUF001
)
def test_the_zeros_that_end_a_whole_number_may_be_its_rounding(cell: str, half: float) -> None:
    assert readings.half_unit(cell) == pytest.approx(half, rel=1e-6)


@pytest.mark.parametrize(
    ("p", "freedom", "wrong"),
    [
        (2 * stats.t.sf(2.5, 12), 12, False),
        (2 * stats.t.sf(2.5, 3), 12, True),
        (2 * stats.t.sf(2.5, 3), None, False),  # some model leaves 3
        (2 * stats.norm.sf(2.5), None, False),  # the error is known
        (1 - stats.t.sf(2.5, 12), 12, False),  # one-sided, the other way
        (0.6, None, True),
    ],
)
def test_a_p_value_is_held_to_the_degrees_of_freedom_of_its_row(p: float, freedom: float | None, wrong: bool) -> None:
    """One row in units of its own, whose t ratio is 2.50, beside a fit that gives none of it."""
    cells = (("coefficient", "5.00"), ("std_error", "2.00"), ("t_value", "2.50"), ("p_value", f"{p:.4f}"))
    numbers = [readings.Printed("A", "A", "A", readings.Column(key, key), cell, 0, freedom) for key, cell in cells]
    notes = readings.judge(readings.Table(numbers, {0: 1.0, 1: 0.1, 2: 10.0, 3: 0.0001}, {"A": 10.0}, freedom=12))
    assert (notes[3] == readings.AT_ODDS) == wrong


@pytest.mark.parametrize("terms", [["Temp", "Time", "Temp:Time"], ["Temp", "Time", "Temp:Time", "I(Temp ** 2)"]])
def test_a_fit_in_other_units_is_the_one_statsmodels_makes_in_them(terms: list[str]) -> None:
    data = runs(1, "face-centred")
    given = smf.ols(f"y ~ {' + '.join(terms)}", data).fit()
    names = given.params.index[1:]
    rows = {term: {"coefficient": given.params[term], "std_error": given.bse[term]} for term in names}
    covariance = given.cov_params()
    held = {a: {b: covariance.loc[a, b] / given.bse[a] / given.bse[b] for b in names} for a in names}
    found = readings.recoded(rows, held, {"Temp": (160.0, 10.0), "Time": (30.0, 5.0)}, given.df_resid)
    own = fitted(in_units(data), terms)
    for term in terms:
        assert list(found[term].values()) == pytest.approx(own.loc[term, ["b", "s", "t", "p"]].tolist(), rel=1e-6)
    assert readings.recoded({"Temp:Time": rows["Temp:Time"]}, held, {"Temp": (160.0, 10.0)}, 5.0) == {}
