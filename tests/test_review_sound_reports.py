"""Correct reports, in every standard way of printing them: the review rules call no number of them wrong.

Each report is made with statsmodels, scipy or a closed form, and not with the package. The wrong reports at the end
are the other half: a reading that explains them away would be found there.
"""

from __future__ import annotations

import json
import math
import re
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


def reviewed(data: pd.DataFrame, report: str, response: str = "y") -> dict[str, Any]:
    """Return the review of the runs and the report, once the checker has taken it."""
    roles = {"y": "response", "Day": "block"}
    names = {"y": response}
    columns = [{"name": names.get(name, name), "role": roles.get(name, "factor")} for name in data.columns]
    table = {"columns": columns, "rows": data.to_numpy().tolist(), "in_run_order": True}
    trace: dict[str, dict[str, Any]] = {}
    while new := [each for each in rules.plan(rules.read(table), trace, report) if each["id"] not in trace]:
        trace |= {each["id"]: made(each["tool"], json.dumps(each["input"]), each["id"]) for each in new}
    review = rules.write(table, trace, report)
    passed, said = schema.checked(review, trace, rules.document_of(table, report))
    assert passed, said
    return review


def called_wrong(review: dict[str, Any]) -> list[str]:
    wrong = [claim["quantity"] for claim in review["claims"] if readings.is_wrong(claim.get("note", ""))]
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
CHECK = " Check that the report says so."
#: Whether the check is sure of a correct report, and words of its reason: a reading that a heading states is what the
#: column prints, and one that no heading states is left to the reader, whatever the caption and the text say.
NAMED = {
    "3 decimals": ("ok", "12 are those these fits give."),
    "one-sided p-values, said in the heading": (
        "ok",
        "is half the fit's, as in a one-sided test, as the heading 'p-value (one-sided)' says.",
    ),
    "one term, with a one-sided p-value": ("cannot_tell", "is half the fit's, as in a one-sided test." + CHECK),
    "Holm, in a column headed adjusted": ("ok", ", as the heading 'Adjusted p-value' says."),
    "Bonferroni, said in the text alone": ("cannot_tell", "is 6 times the fit's, none above 1"),
    "robust errors HC1, with normal p-values": ("cannot_tell", "is what the normal distribution gives for the fit's"),
    "robust errors, said in the heading": ("cannot_tell", "The heading 'Robust standard error' says 'robust'"),
    "absolute effects": ("ok", "without its minus sign, as the heading 'Absolute effect' says."),
    "effects with no sign": ("cannot_tell", "is the fit's without its minus sign; the other"),
    "one estimated effect": ("ok", "is twice the fit's, as the heading 'Estimated effect' says."),
    "twice the coefficient, headed coefficient": (
        "cannot_tell",
        "Each of the 3 standard errors is twice the fit's." + CHECK,
    ),
    "natural units, with a product": ("cannot_tell", "is the fit's in the units of the table." + CHECK),
    "coefficients in both units, in two columns": (
        "ok",
        "Each of the 3 coefficients is the fit's in the units of the table, as the heading",
    ),
    "a coded report, from 0 to 1": ("cannot_tell", "is the fit's with every factor coded from 0 to 1"),
    "numbers cut off": ("cannot_tell", "is the fit's cut off at its last decimal, and not rounded"),
    "two labels coded (0.5, 0.5), crossed False": ("cannot_tell", "as when two labels are coded another way"),
    "levels the other way round: Temp was coded with 170 (-1) and 150 (+1)": (
        "cannot_tell",
        "The signs of Temp's terms are opposite to the fit's, as when -1 is its high level." + CHECK,
    ),
    "a response the other way round: The model is of the loss, which is 100 - y.": (
        "cannot_tell",
        "Each of the 3 coefficients has the opposite sign of the fit's." + CHECK,
    ),
    "headings with a bar, by tabs": ("ok", "12 are those these fits give."),
    "an analysis of variance": ("ok", "The column headed 'F' was not read."),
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
    "every sign reversed": (
        lambda rows: [[-b, s, -t, p] for b, s, t, p in rows],
        "Each of the 3 coefficients has the opposite sign of the fit's." + CHECK,
    ),
    "every sign lost": (
        lambda rows: [[abs(b), s, abs(t), p] for b, s, t, p in rows],
        "Only the t ratio of Time can tell: it is the fit's without its minus sign; the others are",
    ),
    "every coefficient doubled": (
        lambda rows: [[2 * b, s, t, p] for b, s, t, p in rows],
        "Each of the 3 coefficients is twice the fit's." + CHECK,
    ),
    "every coefficient and error doubled": (
        lambda rows: [[2 * b, 2 * s, t, p] for b, s, t, p in rows],
        "Each of the 3 standard errors is twice the fit's." + CHECK,
    ),
    "every p-value halved": (lambda rows: [[b, s, t, p / 2] for b, s, t, p in rows], "as in a one-sided test"),
    "the signs of the terms that hold Temp": (
        lambda rows: [[b * way, s, t * way, p] for (b, s, t, p), way in zip(rows, (-1, 1, -1), strict=True)],
        "The signs of Temp's terms are opposite to the fit's, as when -1 is its high level." + CHECK,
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
        assert re.search(r" (?:1 is|\d+ are) wrong: ", said_of(review)[1])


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
def test_a_column_of_values_that_was_not_read_is_said_to_be_not_read() -> None:
    data = faint(1)
    review = reviewed(data, plain(fitted(data), 4, ["Term", "Koeffizient", *HEAD[2:]]))
    assert said_of(review)[0] == "cannot_tell"
    assert " The column headed 'Koeffizient' was not read." in said_of(review)[1]
    assert not headline(review).startswith(CLEAN)
    alone = reviewed(data, printed(["Term", "Koeffizient"], [[t, f"{r.b:.3f}"] for t, r in fitted(data).iterrows()]))
    names_none = " A table was not read: its headings (Term, Koeffizient) name no statistic these rules know."
    assert said_of(alone)[1].endswith(names_none)
    assert not headline(alone).startswith(CLEAN)
    bare = reviewed(data, "\n".join(plain(fitted(data)).splitlines()[2:]))
    assert said_of(bare)[1].endswith(" A table with no headings was not read.")
    assert not headline(bare).startswith(CLEAN)


@pytest.mark.slow
@pytest.mark.parametrize("heads", [["b", *HEAD[2:]], ["Value", *HEAD[2:4], "Sig."], ["B", "Std. Error", "t", "Sig."]])
def test_the_other_usual_headings_of_a_coefficient_and_a_p_value_are_read(heads: list[str]) -> None:
    for seed in SEEDS:
        data = faint(seed)
        assert said_of(reviewed(data, plain(fitted(data), 4, ["Term", *heads])))[0] == "ok"
        for fault in ("one coefficient times 1.5", "one p-value"):
            review = reviewed(data, plain(changed(fitted(data), FAULTS[fault]), 4, ["Term", *heads]))
            assert len(called_wrong(review)) == 1, fault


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
        assert said_of(review)[0] == "cannot_tell"
        turned_round = "opposite to the fit's" if "Temp" in statement else "has the opposite sign of the fit's"
        assert turned_round in said_of(review)[1]
        assert not headline(review).startswith(CLEAN)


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


@pytest.mark.parametrize(
    ("heading", "name", "left"),
    [
        ("Erreur type", "y", "Erreur type"),
        ("Coefficient", "C", "Coefficient"),
        ("Std error", "E", "Std error"),
        ("Effect on y (MPa)", "y", "Effect on   (MPa)"),
        ("Effect on Yield", "yield", "Effect on  "),
        ("Effect on t", "t", "Effect on  "),
        ("t", "t", "t"),
        ("p-value", "p", "p-value"),
        ("SE Coef", "SE", "SE Coef"),
    ],
)
def test_a_response_s_name_is_taken_out_of_a_heading_as_a_word(heading: str, name: str, left: str) -> None:
    assert readings.without_name(heading, name) == left


@pytest.mark.slow
def test_a_heading_that_holds_the_letter_y_is_not_read_as_a_t_ratio() -> None:
    for seed in SEEDS:
        data = runs(seed)
        review = reviewed(data, plain(fitted(data), 3, ["Term", "Coefficient", "Erreur type", "t", "p"]))
        assert said_of(review)[0] == "ok"
        assert said_of(review)[1].endswith("9 are those these fits give. The column headed 'Erreur type' was not read.")


@pytest.mark.slow
@pytest.mark.parametrize("name", ["C", "E", "Co", "t", "p", "SE"])
def test_a_response_with_a_short_name_hides_no_column(name: str) -> None:
    for seed in SEEDS:
        data = runs(seed)
        for fault in ("", "one coefficient times 1.5"):
            rows = changed(fitted(data), FAULTS[fault]) if fault else fitted(data)
            review = reviewed(data, plain(rows, 3, [*HEAD[:2], "SE Coef", *HEAD[3:]]), name)
            assert called_wrong(review) == ([f"Coefficient of Temp on {name}"] if fault else [])
            assert said_of(review)[0] == ("concern" if fault else "ok")
            assert f" {11 if fault else 12} are those these fits give." in said_of(review)[1]


def test_a_table_is_of_the_response_whose_name_is_a_word_of_its_headings() -> None:
    table = {"columns": [{"name": "Temp", "role": "factor"}], "rows": [[x, x, x] for x in (1.0, 2.0, 3.0)]}
    table["columns"] += [{"name": name, "role": "response"} for name in ("C", "t")]
    read = rules.read(table)
    responses = [response["name"] for response in read.responses]
    assert rules._of_response(["Term", "Effect on C", "t"], read, responses) == responses[0]
    assert rules._of_response(["Term", "Coefficient", "t"], read, responses) == ""


# --------------------------------------------------------------------------- the words beside a table
def benjamini_hochberg(p: pd.Series) -> np.ndarray:
    """Return p-values adjusted for the false discovery rate."""
    values = p.to_numpy()
    ranked = np.argsort(values)[::-1]
    times = len(values) / np.arange(len(values), 0, -1)
    adjusted = np.empty(len(values))
    adjusted[ranked] = np.minimum(1, np.minimum.accumulate(values[ranked] * times))
    return adjusted


def permuted(data: pd.DataFrame, terms: Sequence[str], count: int = 499) -> np.ndarray:
    """Return the p-values of a permutation test of each t ratio."""
    rng = np.random.default_rng(3)
    model = np.column_stack([np.ones(len(data)), *(data[term.split(":")].prod(axis=1) for term in terms)])
    solve = np.linalg.pinv(model)

    def ratios(y: np.ndarray) -> np.ndarray:
        b = solve @ y
        left = y - model @ b
        return abs(b / np.sqrt((left @ left) * np.diag(solve @ solve.T)))[1:]

    first = ratios(data["y"].to_numpy())
    larger = sum(ratios(rng.permutation(data["y"].to_numpy())) >= first - 1e-9 for _ in range(count))
    return (larger + 1) / (count + 1)


def with_p(data: pd.DataFrame, method: str, terms: Sequence[str] = SIX) -> pd.DataFrame:
    rows = fitted(data, terms)
    if method == "permutation":
        return rows.assign(p=permuted(data, terms))
    return rows.assign(p=benjamini_hochberg(rows["p"]) if method == "BH" else for_six(rows["p"], method))


BESIDE = {
    "BH, caption": ("BH", "Table 2. The model, with {}.", "p-values adjusted by the Benjamini-Hochberg method", 6),
    "BH, footnote": ("BH", "\nNote: {}.", "p-values are adjusted for the false discovery rate", 6),
    "Bonferroni, half the rows": (
        "Bonferroni",
        "Table 2. The three main effects; {}.",
        "p-values adjusted for six tests (Bonferroni)",
        3,
    ),
    "Bonferroni": ("Bonferroni", "Table 2. {}.", "p-values adjusted by the Bonferroni method", 6),
    "Holm": ("Holm", "Table 2. {}.", "p-values adjusted by the Holm method", 6),
    "permutation": ("permutation", "Table 2. {}.", "p-values from a permutation test, 499 permutations", 6),
}


@pytest.mark.slow
@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("kind", BESIDE)
def test_a_caption_or_a_footnote_keeps_a_column_from_being_judged_and_is_quoted(kind: str, bound: bool) -> None:
    method, line, phrase, count = BESIDE[kind]
    for seed in SEEDS:
        data = faint(seed)
        table = plain(with_p(data, method).iloc[:count])
        table = table.replace("| 0.000 |", "| <0.001 |") if bound else table
        said = line.format(phrase)
        review = reviewed(data, f"{table}{said}" if said.startswith("\n") else f"{said}\n{table}")
        assert called_wrong(review) == []
        assert said_of(review)[0] == "cannot_tell"
        assert f"The table's caption or footnote says '{phrase}', {readings.UNJUDGED}" in said_of(review)[1]
        assert "the heading" not in said_of(review)[1]
        assert "times the fit's" not in said_of(review)[1]
        assert not headline(review).startswith(CLEAN)


@pytest.mark.slow
def test_a_p_value_printed_as_a_bound_is_one_of_the_tests() -> None:
    """The count of a reading for several tests is that of the rows that print a p-value in any form."""
    for method, seed in product(("Bonferroni", "Holm"), SEEDS):
        data = faint(seed)
        table = plain(with_p(data.assign(y=data["y"] + 2 * data["Temp"]), method))
        assert "| 0.000 |" in table
        moved = data.assign(y=data["y"] + 2 * data["Temp"])
        for cell in ("0.000", "<0.001"):
            review = reviewed(moved, table.replace("| 0.000 |", f"| {cell} |"))
            assert called_wrong(review) == []
            assert re.search("6 times the fit's|from [56] for the smallest one printed", said_of(review)[1])


@pytest.mark.slow
def test_robust_errors_said_in_the_caption_leave_the_t_ratios_and_p_values_open_too() -> None:
    for seed in SEEDS:
        data, table = robust(seed, "HC3", t=False)
        review = reviewed(data, f"Table 2. Robust standard errors (HC3).\n{table}")
        assert called_wrong(review) == []
        reason = said_of(review)[1]
        assert "says 'Robust standard errors (HC3)', " in reason
        assert "The p-values follow from the standard errors, " in reason


#: A caption or a footnote whose words say nothing of the table's numbers, beside numbers that are not the fit's.
WORDS = {
    "Table 2. Coefficients of the main effects and their interaction.": "every coefficient doubled",
    "Table 2. Effect of temperature and time on y.": "every coefficient doubled",
    "Table 2. Effects on absorbance.": "every sign lost",
    "Table 2. Effect sizes.": "every sign lost",
    "Note: sample size 16 runs.": "every sign lost",
    "Table 2. The fitted model (adjusted R2 = 0.95).": "three times each p-value",
    "Table 2. Yield corrected for moisture.": "three times each p-value",
    "Table 2. The model of one side of the sheet.": "every p-value halved",
    "Table 2. Results in normal production.": "normal p-values",
}


@pytest.mark.slow
@pytest.mark.parametrize("words", WORDS)
def test_no_word_of_a_caption_confirms_a_reading(words: str) -> None:
    kind = WORDS[words]
    for seed in SEEDS:
        data = faint(seed)
        rows = fitted(data)
        if kind == "normal p-values":
            rows = rows.assign(p=2 * stats.norm.sf(abs(rows["t"])))
        elif kind == "three times each p-value":
            rows = rows.assign(p=np.minimum(1, 3 * rows["p"]))
        else:
            rows = changed(rows, ASSUMED[kind][0])
        table = plain(rows, 4)
        review = reviewed(data, f"{table}\n{words}" if words.startswith("Note") else f"{words}\n{table}")
        assert said_of(review)[0] == "cannot_tell"
        assert readings.CHECK in said_of(review)[1]
        assert "says" not in said_of(review)[1].replace("the report says so", "")
        assert not headline(review).startswith(CLEAN)


@pytest.mark.slow
@pytest.mark.parametrize(
    "words", ["", "Table 2. Effects from half the runs.", "Table 2. Effects, coefficients in Table 3."]
)
def test_effects_that_are_half_the_fit_s_are_left_to_the_reader(words: str) -> None:
    for seed in SEEDS:
        data = runs(seed)
        cells = [[t.replace(":", " x "), f"{r.b:.3f}"] for t, r in fitted(data).iterrows()]
        review = reviewed(data, f"{words}\n{printed(['Term', 'Effect'], cells)}")
        assert said_of(review)[0] == "cannot_tell"
        assert "Each of the 3 effects is half the fit's. Check that the report says so." in said_of(review)[1]
        assert not headline(review).startswith(CLEAN)


@pytest.mark.parametrize(
    ("key", "beside", "quoted"),
    [
        ("p_value", "Table 1. Adjusted p-values (Holm). n = 16", "Adjusted p-values (Holm)"),
        ("p_value", "Note: the p-values have been corrected for 6 tests", "p-values have been corrected for 6 tests"),
        ("p_value", "Table 1. One-sided p-values", "One-sided p-values"),
        ("p_value", "* p-values obtained by simulation; n = 16", "p-values obtained by simulation"),
        ("p_value", "Table 1. Yield corrected for moisture, with p-values", ""),
        ("p_value", "Table 1. Adjusted R2 = 0.95 and p-values", ""),
        ("p_value", "Table 1. The p-values of the adjusted yield", ""),
        ("p_value", "* p < 0.05", ""),
        ("std_error", "Table 1. HC3 standard errors", "HC3 standard errors"),
        ("std_error", "Note: standard errors are robust", "standard errors are robust"),
        ("std_error", "Table 1. A robust process, and its standard errors", ""),
        ("t_value", "Note: t ratios with robust errors", "t ratios with robust errors"),
        ("coefficient", "Table 1. Coefficients in natural units.", "Coefficients in natural units"),
        ("coefficient", "Table 1. Coefficients of the actual plant", ""),
        ("effects", "Table 1. Absolute effects", "Absolute effects"),
        ("effects", "Table 1. Effects on absorbance", ""),
        ("effects", "Table 1. Effects of natural rubber", ""),
    ],
)
def test_a_phrase_of_the_caption_counts_only_when_it_names_the_statistic(key: str, beside: str, quoted: str) -> None:
    headings = {"p_value": "p", "std_error": "SE", "t_value": "t", "coefficient": "Coefficient", "effects": "Effect"}
    column = readings.column_of(headings[key], [], beside)
    assert column is not None
    words = f"The table's caption or footnote says '{quoted}', {readings.UNJUDGED}" if quoted else ""
    assert (column.key, column.unjudged) == (key, words)


def test_the_caption_adds_nothing_to_a_heading_that_states_its_reading() -> None:
    for heading in ("p-value (one-sided)", "Holm-adjusted p-value", "Adjusted p"):
        column = readings.column_of(heading, [], "Table 1. One-sided p-values adjusted by the Holm method")
        assert column is not None
        assert column.unjudged == ""


# --------------------------------------------------------------------------- what the heading states
@pytest.mark.slow
@pytest.mark.parametrize("heading", ["Coefficient (natural units)", "Uncoded coefficient", "Coefficient per unit"])
def test_a_table_headed_natural_units_is_judged_in_them(heading: str) -> None:
    head = ["Term", heading, *HEAD[2:]]
    for seed in SEEDS:
        data = in_units(runs(seed))
        right = reviewed(data, plain(fitted(data), 5, head))
        assert said_of(right)[0] == "ok"
        assert f"is the fit's in the units of the table, as the heading '{heading}' says." in said_of(right)[1]
        wrong = reviewed(data, plain(changed(fitted(data), FAULTS["one coefficient times 1.5"]), 5, head))
        assert called_wrong(wrong) == ["Coefficient of Temp on y"]
        assert "do not compute" not in said_of(wrong)[1]
        left = f"2 of the 3 coefficients are the fit's in the units of the table, as the heading '{heading}' says."
        assert left in said_of(wrong)[1]
        assert "Each of the 2" not in said_of(wrong)[1]
        assert "Each of the 3 coefficients is the fit's in the units of the table" in said_of(right)[1]
        in_code = reviewed(data, plain(fitted(runs(seed)), 5, head))
        assert said_of(in_code)[0] == "cannot_tell"
        assert f"and not as the heading '{heading}' says. Check which one the report means." in said_of(in_code)[1]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("heading", "by"),
    [
        ("p-value (one-sided)", lambda p: p / 2),
        ("Bonferroni-adjusted p-value", lambda p: np.minimum(1, 3 * p)),
        ("Sidak p-value", lambda p: 1 - (1 - p) ** 3),
        ("Holm p-value", lambda p: for_six(p, "Holm")),
        ("p-value, normal distribution", None),
    ],
)
def test_a_p_value_is_judged_by_the_test_that_its_heading_names(heading: str, by: Callable | None) -> None:
    for seed in SEEDS:
        data = faint(seed)
        rows = fitted(data)
        rows = rows.assign(p=by(rows["p"]) if by else 2 * stats.norm.sf(abs(rows["t"])))
        head = [*HEAD[:4], heading]
        right = reviewed(data, plain(rows, 4, head))
        assert (said_of(right)[0], f"as the heading '{heading}' says." in said_of(right)[1]) == ("ok", True)
        wrong = reviewed(data, plain(changed(rows, FAULTS["one p-value"]), 4, head))
        assert called_wrong(wrong) == ["P value of Time on y"]
        two_sided = reviewed(data, plain(fitted(data), 4, head))
        same = plain(fitted(data), 4) == plain(rows, 4)  # the decimals do not tell the two
        assert (said_of(two_sided)[0], called_wrong(two_sided)) == ("ok" if same else "cannot_tell", [])


@pytest.mark.slow
@pytest.mark.parametrize("statement", ["", *(words for words in STATEMENTS if "Temp" in words)])
@pytest.mark.parametrize("terms", [["Temp"], ["Temp", "Time"], ["Temp", "Time", "Conc"]])
def test_one_factor_coded_the_other_way_is_a_reading_also_where_it_turns_one_row(
    terms: list[str], statement: str
) -> None:
    """A lone wrong sign in a table with no product has the same numbers: what is said is true of both."""
    for seed in SEEDS:
        data = runs(seed)
        turned = fitted(data.assign(Temp=-data["Temp"]), terms)
        review = reviewed(in_units(data), f"{statement}\n\n{plain(turned)}")
        assert called_wrong(review) == []
        status, reason = said_of(review)
        assert status == "cannot_tell"
        one = "The coefficient of Temp has the opposite sign of the fit's."
        many = "The sign of Temp's term is opposite to the fit's, as when -1 is its high level."
        assert f"{many if len(terms) > 1 else one} Check that the report says so." in reason
        assert not headline(review).startswith(CLEAN)


@pytest.mark.slow
@pytest.mark.parametrize("heading", ["Bonferroni-adjusted p-value", "Adjusted p-value"])
def test_p_values_adjusted_for_more_tests_than_the_table_shows_are_not_wrong(heading: str) -> None:
    for seed in SEEDS:
        data = faint(seed)
        review = reviewed(data, plain(with_p(data, "Bonferroni").iloc[:3], 4, [*HEAD[:4], heading]))
        assert (said_of(review)[0], called_wrong(review)) == ("cannot_tell", [])
        assert readings.ANOTHER in said_of(review)[1]


@pytest.mark.slow
def test_a_method_that_the_heading_does_not_name_is_not_put_down_to_another_for_some_of_the_rows() -> None:
    """The smallest and the largest of the Benjamini-Hochberg p-values are Holm's too."""
    for seed in SEEDS:
        data = faint(seed)
        review = reviewed(data, plain(with_p(data, "BH", THREE), 4, [*HEAD[:4], "Adjusted p-value"]))
        assert (said_of(review)[0], called_wrong(review)) == ("cannot_tell", [])
        assert "an adjustment for several tests" not in said_of(review)[1]


def noted(rows: dict[str, tuple[str, str, str, str]], fit: dict[str, Row], p: str = "p") -> dict[str, list[str]]:
    """Return the notes of a table of coefficients, errors, t ratios and p-values, by its rows."""
    columns = [readings.Column(key, key) for key in ("coefficient", "std_error", "t_value")]
    columns.append(readings.Column("p_value", p))
    numbers = [
        readings.Printed(term, term, term, column, cell, place, tests=len(rows))
        for place, (term, cells) in enumerate(rows.items())
        for column, cell in zip(columns, cells, strict=True)
    ]
    given = dict(enumerate(value for term in rows for value in fit[term]))
    notes = readings.judge(readings.Table(numbers, given, {term: fit[term][2] for term in rows}, freedom=12))
    return {term: [notes[4 * at + n] for n in range(4)] for at, term in enumerate(rows)}


def test_a_heading_in_units_that_the_fit_has_no_numbers_in_is_left_open() -> None:
    column = readings.Column("coefficient", "Coefficient (natural)")
    numbers = [readings.Printed("A", "A", "A", column, "4.0")]
    notes = readings.judge(readings.Table(numbers, {0: 4.0}, {"A": 1.0}))
    assert notes[0] == f"The fit has no numbers for the heading 'Coefficient (natural)', {readings.UNJUDGED}"


def test_an_error_that_is_the_fit_s_by_its_rounding_does_not_settle_the_t_ratio_beside_it() -> None:
    """Robust errors of 0.27 and 0.41 where the fit's are 0.31 and 0.31, with one decimal."""
    fit = {"A": [4.0, 0.31, 12.903, 0.00001], "B": [2.0, 0.31, 6.452, 0.00003]}
    rows = {"A": ("4.0", "0.3", "14.8", "0.000"), "B": ("2.0", "0.4", "4.9", "0.000")}
    found = noted(rows, fit)
    assert found["A"] == ["", "", readings.ANOTHER, ""]
    settled = noted(rows | {"B": ("2.0", "0.3", "6.5", "0.000")}, fit)
    assert readings.is_wrong(settled["A"][2])


def test_half_the_p_value_of_the_rounded_coefficient_and_error_is_no_reading() -> None:
    """The fit's error is 0.24, so the t ratio is 2.08 with a p-value of 0.059; 0.5 over 0.2 has one of 0.028."""
    found = noted({"A": ("0.5", "0.2", "2.08", "0.014")}, {"A": [0.5, 0.24, 2.083, 0.0594]})
    assert readings.is_wrong(found["A"][3])
    assert noted({"A": ("0.5", "0.2", "2.08", "0.028")}, {"A": [0.5, 0.24, 2.083, 0.0594]})["A"][3] == readings.BY_HAND


def test_only_the_fit_s_own_number_can_be_cut_off() -> None:
    """The p-value of a t ratio of 2.46 is 0.0300, and that of 2.5, as it is printed, 0.0279: 0.027 is neither's."""
    exact = {"A": [2.46, 1.0, 2.46, 2 * stats.t.sf(2.46, 12)]}
    wrong = noted({"A": ("2.46", "1.00", "2.5", "0.027")}, exact)
    assert readings.is_wrong(wrong["A"][3])
    exact = {"A": [2.5, 1.0, 2.5, 2 * stats.t.sf(2.5, 12)]}
    cut = noted({"A": ("2.50", "1.00", "2.5", "0.027")}, exact)
    assert cut["A"][3] == f"The p-value of A {readings.CUT}. {readings.CHECK}"


def test_one_adjusted_p_value_that_agrees_accuses_no_other() -> None:
    """Adjusted for four tests of which the table shows two: twice 0.0003 and four times that both print 0.001."""
    fit = {"A": [4.0, 1.0, 4.0, 0.0003], "B": [2.5, 1.0, 2.5, 0.028]}
    rows = {"A": ("4.0", "1.0", "4.0", "0.001"), "B": ("2.5", "1.0", "2.5", "0.112")}
    found = noted(rows, fit, "Bonferroni-adjusted p-value")
    assert (found["A"][3].endswith("says."), found["B"][3]) == (True, readings.ANOTHER)


# --------------------------------------------------------------------------- the numbers of a row
def by_decimals(rows: pd.DataFrame, decimals: Sequence[int]) -> str:
    return printed(
        HEAD,
        [
            [str(term).replace(":", " x "), *(f"{v:.{d}f}" for v, d in zip(row, decimals, strict=True))]
            for term, row in zip(rows.index, rows[["b", "s", "t", "p"]].to_numpy(), strict=True)
        ],
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "decimals", [(1, 1, 1, 3), (1, 1, 2, 3), (2, 1, 2, 3), (2, 2, 2, 3), (2, 2, 1, 3), (3, 3, 2, 3)]
)
def test_a_wrong_t_ratio_or_p_value_is_found_beside_a_rounded_neighbour(decimals: tuple[int, ...]) -> None:
    """The coefficient and its error are the fit's, so the t ratio is too, and then the p-value."""
    for seed, design in product(SEEDS, DESIGNS):
        data = runs(seed, design)
        rows = fitted(data)
        right = by_decimals(rows, decimals)
        assert said_of(reviewed(data, right))[0] == "ok"
        ways = [_change(at, 2, lambda t, by=by: by * t) for at in (0, 1, 2) for by in (1.05, 1.1, 1.2, 1.3)]
        ways += [lambda numbers: [[b, s, 1.1 * t, p] for b, s, t, p in numbers]]
        for way in ways:
            wrong = changed(rows, way)
            by_hand = [round(b, decimals[0]) / round(s, decimals[1]) for b, s in rows[["b", "s"]].to_numpy()]
            shown = [f"{t:.{decimals[2]}f}" for t in wrong["t"]]
            if any(
                cell in (f"{t:.{decimals[2]}f}", f"{hand:.{decimals[2]}f}") and moved != t
                for cell, t, hand, moved in zip(shown, rows["t"], by_hand, wrong["t"], strict=True)
            ):
                continue  # the decimals do not show it
            review = reviewed(data, by_decimals(wrong, decimals))
            assert len(called_wrong(review)) == sum(rows["t"] != wrong["t"]), by_decimals(wrong, decimals)
            assert all(quantity.startswith("T value") for quantity in called_wrong(review))
            assert not headline(review).startswith(CLEAN)


@pytest.mark.slow
@pytest.mark.parametrize("decimals", [(1, 1, 1, 3), (2, 2, 1, 3), (2, 2, 2, 4)])
def test_a_p_value_is_that_of_the_fit_or_of_the_printed_t_ratio(decimals: tuple[int, ...]) -> None:
    for seed in SEEDS:
        data = faint(seed)
        rows = fitted(data)
        by_hand = rows.assign(p=2 * stats.t.sf(abs(rows["t"].round(decimals[2])), 12))
        assert said_of(reviewed(data, by_decimals(by_hand, decimals)))[0] == "ok"
        for at, by in product(range(3), (0.8, 1.25, 1.5)):
            wrong = changed(rows, _change(at, 3, lambda p, by=by: min(1, by * p)))
            cell = f"{wrong['p'].iloc[at]:.{decimals[3]}f}"
            if cell in (f"{rows['p'].iloc[at]:.{decimals[3]}f}", f"{by_hand['p'].iloc[at]:.{decimals[3]}f}"):
                continue
            review = reviewed(data, by_decimals(wrong, decimals))
            assert [quantity.split()[0] for quantity in called_wrong(review)] == ["P"]
            assert not headline(review).startswith(CLEAN)


@pytest.mark.slow
def test_a_p_value_is_that_of_a_t_ratio_which_is_the_fit_s_also_with_no_coefficient_beside_it() -> None:
    for seed in SEEDS:
        data = faint(seed)
        for by, wrong in ((1.0, 0), (1.2, 3)):
            cells = [
                [t.replace(":", " x "), f"{r.t:.2f}", f"{min(1, by * r.p):.4f}"] for t, r in fitted(data).iterrows()
            ]
            assert len(called_wrong(reviewed(data, printed(["Term", "t", "p-value"], cells)))) == wrong


@pytest.mark.slow
def test_a_p_value_worked_out_from_the_printed_coefficient_and_error_is_the_fit_s() -> None:
    for seed in SEEDS:
        data = faint(seed)
        rows = fitted(data).round({"b": 1, "s": 1})
        rows = rows.assign(t=rows["b"] / rows["s"])
        review = reviewed(data, by_decimals(rows.assign(p=2 * stats.t.sf(abs(rows["t"]), 12)), (1, 1, 1, 3)))
        assert said_of(review)[0] == "ok"
        assert readings.BY_HAND in said_of(review)[1]


@pytest.mark.slow
@pytest.mark.parametrize("heading", ["Std error", "Robust std error"])
def test_a_coefficient_over_its_error_is_its_t_ratio_whatever_the_error_is(heading: str) -> None:
    for seed in SEEDS:
        data = runs(seed)
        wrong = changed(fitted(data), lambda rows: [[1.2 * b, s, t, p] for b, s, t, p in rows])
        review = reviewed(data, plain(wrong, 3, [*HEAD[:2], heading, *HEAD[3:]]))
        assert called_wrong(review) == [f"Coefficient of {term} on y" for term in ("Temp", "Time", "Temp x Time")]
        data, table = robust(seed, "HC3", t=True, heading="Robust std error")
        cells = table.splitlines()[2].split(" | ")
        cells[1] = f"{1.2 * float(cells[1]):.3f}"
        review = reviewed(data, table.replace(table.splitlines()[2], " | ".join(cells)))
        assert called_wrong(review) == ["Coefficient of Temp on y"]


@pytest.mark.slow
def test_an_effect_over_the_error_of_its_coefficient_is_twice_the_t_ratio_and_wrong() -> None:
    for seed in SEEDS:
        data = runs(seed)
        rows = doubled(fitted(data), error=False).round({"b": 2, "s": 2})
        head = ["Term", "Effect", *HEAD[2:]]
        cells = [
            [t.replace(":", " x "), f"{r.b:.2f}", f"{r.s:.2f}", f"{r.b / r.s / by:.1f}", f"{r.p:.3f}"]
            for (t, r), by in zip(rows.iterrows(), (1, 2, 2), strict=True)
        ]
        assert called_wrong(reviewed(data, printed(head, cells))) == ["T value of Temp on y"]


@pytest.mark.slow
@pytest.mark.parametrize("seed", [6, 40])
def test_a_p_value_that_follows_from_its_printed_t_ratio_is_not_said_to_be_half_the_fit_s(seed: int) -> None:
    """In natural units the p-value of Temp is 0.0011, and half of it is printed as 0.001 too; the fit's is 1e-8."""
    data = in_units(runs(seed))
    review = reviewed(data, by_decimals(fitted(data), (5, 5, 2, 3)))
    assert (said_of(review)[0], called_wrong(review)) == ("cannot_tell", [])
    assert said_of(review)[1].endswith(f" {readings.BY_HAND}")
    assert "half the fit's" not in said_of(review)[1]
    coded = fitted(runs(seed))
    halved = reviewed(runs(seed), plain(coded.assign(p=coded["p"] / 2), 10))
    assert "is half the fit's, as in a one-sided test" in said_of(halved)[1]


@pytest.mark.slow
def test_t_ratios_worked_out_from_coefficients_of_the_other_sign_are_not_said_to_be_all_reversed() -> None:
    for seed in SEEDS:
        data = runs(seed)
        rows = fitted(data.assign(Temp=-data["Temp"])).round({"b": 1, "s": 1})
        rows = rows.assign(t=rows["b"] / rows["s"])
        review = reviewed(data, by_decimals(rows, (1, 1, 1, 3)))
        assert (said_of(review)[0], called_wrong(review)) == ("cannot_tell", [])
        assert "The signs of Temp's terms are opposite" in said_of(review)[1]
        assert "has the opposite sign" not in said_of(review)[1]


SAYS = re.compile(r"The fit that gives most of the (other )?(.*) of this table gives another number here\.")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("heads", "kind"),
    [
        (["Coefficient"], "coefficients"),
        (["Effect"], "effects"),
        (["Coefficient", "Std error"], "standard errors"),
        (["Coefficient", "t"], "t ratios"),
        (["Coefficient", "p-value"], "p-values"),
        (["Effect", "p-value"], "p-values"),
    ],
)
def test_the_note_of_a_misprint_names_the_numbers_of_which_the_fit_gives_most(heads: list[str], kind: str) -> None:
    """The count is made here from the table's cells and the numbers of statsmodels."""
    column = {"Coefficient": "b", "Effect": "e", "Std error": "s", "t": "t", "p-value": "p"}
    called = {"b": "coefficients", "e": "effects", "s": "standard errors", "t": "t ratios", "p": "p-values"}
    seen = 0
    for seed, wrong_too in product(SEEDS, (False, True)):
        data = faint(seed)
        rows = fitted(data, SIX).assign(e=lambda r: 2 * r["b"])
        shown = rows[[column[head] for head in heads]]
        wrong = shown.copy()
        wrong.iloc[2, -1] *= 1.3
        if wrong_too and len(heads) > 1:  # no coefficient or effect is the fit's
            wrong.iloc[:, 0] *= 1.2
        cells = [[str(t).replace(":", " x "), *(f"{x:.4f}" for x in row)] for t, row in wrong.T.items()]
        review = reviewed(data, printed(["Term", *heads], cells))
        for claim in review["claims"]:
            if not (said := SAYS.fullmatch(claim.get("note", ""))):
                assert not claim.get("note", "").endswith(readings.MISPRINT)
                continue
            seen += 1
            assert (said[1], said[2]) == ("other ", kind)
            place = next(k for k, name in called.items() if name == kind)
            gives = [f"{x:.4f}" == f"{y:.4f}" for x, y in zip(wrong[place], shown[place], strict=True)]
            assert not gives[2]
            assert 2 * sum(gives) > len(gives) - 1
    assert seen >= len(SEEDS)


def test_a_misprint_that_its_own_kind_does_not_show_is_said_of_a_kind_that_does() -> None:
    """Of the other two p-values the fit gives one, and it gives every standard error."""
    columns = [readings.Column(key, key) for key in ("std_error", "p_value")]
    numbers = [
        readings.Printed(term, term, term, column, cell, place)
        for place, (term, p) in enumerate({"A": "0.0300", "B": "0.0500", "C": "0.0020"}.items())
        for column, cell in zip(columns, ("0.25", p), strict=True)
    ]
    notes = readings.judge(readings.Table(numbers, dict(enumerate([0.25, 0.002] * 3)), dict.fromkeys("ABC", 4.0)))
    said = "The fit that gives most of the standard errors of this table gives another number here."
    assert [notes[at] for at in (1, 3, 5)] == [said, said, ""]


# --------------------------------------------------------------------------- a column that holds two things
@pytest.mark.slow
@pytest.mark.parametrize("alone", [True, False])
@pytest.mark.parametrize(("count", "of_them"), [(2, 3), (3, 5), (4, 5), (1, 3)])
def test_a_column_that_mixes_effects_with_coefficients_is_found_and_its_right_rows_are_not(
    count: int, of_them: int, alone: bool
) -> None:
    terms = ["Temp", "Time", "Temp:Time"] if of_them == 3 else SIX[:5]
    for seed in SEEDS:
        data = runs(seed)
        rows = fitted(data, terms)
        doubled_ = rows.assign(b=rows["b"] * np.where(np.arange(of_them) < count, 2, 1))
        cells = [[t.replace(":", " x "), f"{b:.3f}"] for t, b in doubled_["b"].items()]
        review = reviewed(data, printed(HEAD[:2], cells) if alone else plain(doubled_))
        named = [f"Coefficient of {term.replace(':', ' x ')} on y" for term in terms]
        assert called_wrong(review) == named[:count]
        right = [claim["quantity"] for claim in review["claims"] if claim["status"] == "reproduced"]
        assert set(named[count:]) <= set(right)
        first = f"{count} of the {of_them} coefficients are twice" if count > 1 else "The coefficient of Temp is twice"
        left = of_them - count
        rest = "the other is" if left == 1 else f"the other {left} are"
        words = f"{first} the fit's; {rest} the fit's: one column holds one or the other."
        assert words in said_of(review)[1]
        assert words in review["findings"][-1]["detail"]
        verb = "is wrong: " if count == 1 else "are wrong: "
        assert f" {count} {verb}" in said_of(review)[1]


@pytest.mark.slow
def test_one_sign_out_of_line_with_a_product_is_found_and_named() -> None:
    for seed in SEEDS:
        data = runs(seed)
        cells = [[t.replace(":", " x "), f"{-r.b if t == 'Temp' else r.b:.3f}"] for t, r in fitted(data).iterrows()]
        review = reviewed(data, printed(HEAD[:2], cells))
        assert called_wrong(review) == ["Coefficient of Temp on y"]
        assert (
            "The coefficient of Temp has the opposite sign of the fit's; the other 2 are the fit's"
            in said_of(review)[1]
        )


@pytest.mark.slow
def test_a_t_ratio_that_lost_its_sign_beside_ratios_that_kept_theirs_is_wrong() -> None:
    """Where some t ratio of a column has a minus sign, none is a size."""
    data = runs(1)
    data = data.assign(y=data["y"] - 3 * data["Conc"])
    rows = fitted(data, ["Temp", "Time", "Conc"])
    assert (rows["t"] < 0).tolist() == [False, True, True]
    review = reviewed(data, plain(changed(rows, _change(1, 2, abs))))
    assert called_wrong(review) == ["T value of Time on y"]


# --------------------------------------------------------------------------- what the review says, word for word
@pytest.mark.slow
def test_numbers_that_no_reading_gives_are_left_with_what_to_check() -> None:
    data = runs(1)
    review = reviewed(data, printed(HEAD[:2], [["Temp", "1.70"], ["Time", "-0.90"], ["Temp x Time", "2.20"]]))
    assert called_wrong(review) == []
    assert said_of(review)[1].endswith(
        " No reading of the column that these rules know gives these numbers. Check them against the data, or ask "
        "which analysis gave them."
    )


@pytest.mark.slow
def test_the_reason_for_a_lone_p_value_names_its_row() -> None:
    data = runs(1).assign(y=lambda d: d["y"] - 1.1 * d["Temp"] * d["Time"])
    rows = fitted(data)
    assert rows["p"].lt(0.0002).tolist() == [True, True, False]
    halved = rows.assign(p=rows["p"] / 2)
    for table in (plain(halved), plain(halved).replace("| 0.000 |", "| <0.001 |")):
        assert (
            "Only the p-value of Temp x Time can tell: it is half the fit's, as in a one-sided test; the others are "
            "too small to say. Check that the report says so."
        ) in said_of(reviewed(data, table))[1]


SENTENCES = {
    "The effect of Temp was studied from 150 to 170.": False,
    "Conc had no effect in our 2 earlier trials.": False,
    "The largest effect was that of Temp (see Figure 2).": False,
    "The effect of Temp was 24.1.": True,
    "The effects of Temp and Time were 24.1 and -9.": True,
    "Temp had a large effect of 24.1 on y.": True,
    "The Temp effect: 24.1.": True,
}


@pytest.mark.slow
@pytest.mark.parametrize("sentence", SENTENCES)
def test_an_effect_in_a_sentence_is_missed_only_where_the_sentence_gives_a_number_for_it(sentence: str) -> None:
    data = runs(1)
    said = " An effect given in a sentence was not read"
    assert (said in said_of(reviewed(data, sentence))[1]) == SENTENCES[sentence]
    right = reviewed(data, f"{sentence}\n{plain(fitted(data))}")
    assert (said_of(right)[0], said in said_of(right)[1]) == ("ok", False)
    assert headline(right) == headline(reviewed(data, plain(fitted(data))))


LEVELS = "| Factor | {} | {} |\n|---|---|---|\n| Temp | 150 | 170 |\n| Time | 25 | 35 |\n"


@pytest.mark.slow
@pytest.mark.parametrize("ends", [("Low", "High"), ("-1", "+1")])
def test_a_table_of_levels_is_no_table_of_effects(ends: tuple[str, str]) -> None:
    for seed in SEEDS:
        data = runs(seed)
        review = reviewed(in_units(data), f"{LEVELS.format(*ends)}\n{plain(fitted(data))}")
        said = f" A table was not read: its headings (Factor, {ends[0]}, {ends[1]}) name no statistic these rules know."
        assert (said_of(review)[0], said in said_of(review)[1]) == ("ok", True)
        assert headline(review) == headline(reviewed(in_units(data), plain(fitted(data))))


def variances(rows: pd.DataFrame) -> str:
    """Return the analysis of variance of a balanced design with an error of 1."""
    cells = [
        [t.replace(":", " x "), 1, *[f"{r.t**2:.3f}"] * 2, f"{r.t**2:.2f}", f"{r.p:.3f}"] for t, r in rows.iterrows()
    ]
    return printed(["Source", "df", "SS", "MS", "F", "p-value"], cells)


@pytest.mark.slow
def test_an_analysis_of_variance_alone_or_beside_the_coefficients_is_right() -> None:
    for seed in SEEDS:
        data = faint(seed)
        rows = fitted(data)
        for report in (variances(rows), f"{plain(rows)}\n\n{variances(rows)}"):
            review = reviewed(data, report)
            assert said_of(review)[0] == "ok"
            assert " The columns headed 'SS', 'MS', 'F' were not read." in said_of(review)[1]
            assert headline(review) == headline(reviewed(data, plain(rows)))
        wrong = reviewed(data, variances(changed(rows, FAULTS["one p-value"])))
        assert not headline(wrong).startswith(CLEAN)


@pytest.mark.slow
def test_numbers_that_are_of_no_fit_beside_a_right_table_change_nothing() -> None:
    data = faint(1)
    rows = fitted(data)
    factors = printed(["Term", "VIF"], [[t.replace(":", " x "), "1.00"] for t in rows.index])
    portion = printed(
        ["Source", "SS", "Contribution", "p-value"],
        [[t.replace(":", " x "), f"{r.t**2:.2f}", f"{r.t**2 / 40:.2f}", f"{r.p:.3f}"] for t, r in rows.iterrows()],
    )
    for report in (f"{plain(rows)}\n\n{factors}", portion):
        assert said_of(reviewed(data, report))[0] == "ok"
    alone = said_of(reviewed(data, factors))
    assert alone[0] == "cannot_tell"


@pytest.mark.slow
def test_a_row_with_no_p_value_is_not_one_of_the_tests() -> None:
    data = faint(1)
    rows = fitted(data)
    table = plain(rows.assign(p=np.minimum(1, 3 * rows["p"])), 4)
    for cell in ("n/a", "-", ""):
        reason = said_of(reviewed(data, f"{table}\n| Conc | {cell} | {cell} | {cell} | {cell} |"))[1]
        assert "is 3 times the fit's, none above 1. Check" in reason


# --------------------------------------------------------------------------- squares, and tests for several terms
def bent(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return runs with a square, and the statistics of the four terms."""
    data = runs(seed, "face-centred")
    data = data.assign(y=data["y"] - 3 * data["Temp"] ** 2)
    return data, fitted(data, [*THREE, "I(Temp ** 2)"])


@pytest.mark.slow
def test_effects_doubled_but_for_a_square_are_one_reading() -> None:
    """The tools give a square's coefficient as its effect; a report can print either."""
    for seed in SEEDS:
        data, rows = bent(seed)
        twice = np.where(rows.index == "I(Temp ** 2)", 1, 2)
        both = plain(rows.assign(b=twice * rows["b"], s=twice * rows["s"]).rename(index={"I(Temp ** 2)": "Temp²"}))
        status, reason = said_of(reviewed(data, both))
        assert status == "cannot_tell"
        said = "Only the {0} of Temp, Time and Temp x Time can tell: each is twice the fit's, but for a square"
        assert said.format("coefficients") in reason
        assert said.format("standard errors") in reason
        assert reason.startswith("Of the document's numbers that the rules could place, 10 are those")


@pytest.mark.slow
@pytest.mark.parametrize(("heading", "column"), [("Coefficient (effect)", "b"), ("Effect", "s")])
def test_a_heading_of_effects_states_that_all_but_the_square_are_doubled(heading: str, column: str) -> None:
    """Without the reading of its own, the doubled numbers beside a square would be left to the reader."""
    for seed in SEEDS:
        data, rows = bent(seed)
        twice = np.where(rows.index == "I(Temp ** 2)", 1, 2)
        rows = rows.assign(b=twice * rows["b"], s=twice * rows["s"]).rename(index={"I(Temp ** 2)": "Temp²"})
        cells = [[t.replace(":", " x "), f"{r.b:.3f}", f"{r.s:.3f}"] for t, r in rows.iterrows()]
        width = 2 if column == "b" else 3
        table = printed(["Term", heading, "Std error"][:width], [row[:width] for row in cells])
        status, reason = said_of(reviewed(data, table))
        assert status == "ok"
        kind = "coefficients" if column == "b" else "standard errors"
        said = f"3 of the 4 {kind} are twice the fit's, but for a square, as the heading '{heading}' says."
        assert said in reason


@pytest.mark.slow
def test_the_coefficient_of_a_square_beside_its_effect_is_the_same_number() -> None:
    for seed in SEEDS:
        data, rows = bent(seed)
        cells = []
        for term, b in rows["b"].items():
            by = 1 if str(term).startswith("I(") else 2
            effect = f"{by * b:.1f}"
            cells.append([str(term).replace("I(Temp ** 2)", "Temp²"), effect, f"{float(effect) / by:.2f}"])
        assert said_of(reviewed(data, printed(["Term", "Effect", "Coefficient"], cells)))[0] == "ok"


@pytest.mark.slow
def test_effects_in_percent_that_are_the_fit_s_are_right_and_others_are_left_open() -> None:
    data = runs(1)
    for by, status in ((1.0, "ok"), (1.2, "cannot_tell")):
        cells = [[t.replace(":", " x "), f"{by * 2 * r.b:.3f}"] for t, r in fitted(data).iterrows()]
        found = said_of(reviewed(data, printed(["Term", "Effect in percent"], cells)))
        assert (found[0], "says 'percent': these rules do not compute that" in found[1]) == (status, by > 1)


@pytest.mark.slow
def test_a_one_sided_p_value_on_the_other_side_is_said_to_be_one_less_the_half() -> None:
    data = faint(1)
    rows = fitted(data)
    for p, other in ((rows["p"] / 2, False), (1 - rows["p"] / 2, True)):
        reason = said_of(reviewed(data, plain(rows.assign(p=p), 4)))[1]
        assert "is half the fit's, " in reason
        assert ("or 1 less that half, as in a one-sided test" in reason) == other


@pytest.mark.slow
def test_sidak_s_adjustment_is_told_from_bonferroni_s() -> None:
    for seed in SEEDS:
        data = faint(seed)
        rows = fitted(data)
        status, reason = said_of(reviewed(data, plain(rows.assign(p=1 - (1 - rows["p"]) ** 3), 5)))
        assert (status, " is 1 less the power 3 of (1 less the fit's)" in reason) == ("cannot_tell", True)


# --------------------------------------------------------------------------- one reading at a time
@pytest.mark.parametrize(
    ("heading", "key", "unknown"),
    [
        ("Coefficient", "coefficient", ""),
        ("Estimate", "coefficient", ""),
        ("Average effect", "effects", ""),
        ("Coefficient (natural)", "coefficient", ""),
        ("Coefficient per unit", "coefficient", ""),
        ("Coefficient corrected for blocks", "coefficient", "corrected"),
        ("Effect on Strength (MPa)", "effects", ""),
        ("Effect (%)", "effects", "%"),
        ("Effect per level", "effects", "per"),
        ("Rank of the effect", "effects", "rank"),
        ("Effect, low to high", "effects", ""),
        ("Effect low", None, ""),
        ("Std. Err.", "std_error", ""),
        ("Robust standard error", "std_error", "robust"),
        ("Standardized effect", "t_value", ""),
        ("Standardized coefficient", None, ""),
        ("Prob > t", "p_value", ""),
        ("Sig.", "p_value", ""),
        ("b", "coefficient", ""),
        ("p-value (permutation)", "p_value", "permutation"),
        ("False discovery rate p", "p_value", "false discovery"),
        ("Adjusted p", "p_value", ""),
        ("df", "freedom", ""),
        ("Sum of squares", "variance", ""),
        ("Adj SS", "variance", ""),
        ("MS", "variance", ""),
        ("F value", "variance", ""),
        ("Comment", None, ""),
    ],
)
def test_a_heading_says_what_its_column_holds_and_whether_the_rules_compute_it(
    heading: str, key: str | None, unknown: str
) -> None:
    column = readings.column_of(heading, ["Strength", "MPa"])
    assert (column.key if column else None) == key
    said = f" says '{unknown}': these rules do not compute that, " if unknown else ""
    assert said in (column.unjudged if column else "")
    assert bool(column and column.unjudged) == bool(unknown)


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


@pytest.mark.parametrize(("heading", "wrong"), [("p", False), ("p (two-sided)", True)])
def test_half_a_p_value_beside_a_t_ratio_of_another_model_is_wrong_only_where_the_heading_says_two_sided(
    heading: str, wrong: bool
) -> None:
    cells = {"coefficient": "5.00", "std_error": "2.00", "t_value": "2.50", "p_value": f"{stats.t.sf(2.5, 12):.4f}"}
    numbers = [
        readings.Printed("A", "A", "A", readings.Column(key, heading if key == "p_value" else key), cell, 0, 12)
        for key, cell in cells.items()
    ]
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
