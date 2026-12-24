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
SOUND["robust errors, said in the heading"] = lambda seed: robust(seed, "HC1", False, "Robust standard error")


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
of(
    "headings with a bar, by tabs",
    lambda rows: plain(rows).replace("|---", "").replace(" | ", "\t").replace("p-value", "Pr(>|t|)"),
)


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


NAMED = {
    "one-sided p-values, not said": readings.ONE_SIDED,
    "robust errors HC1, with normal p-values": readings.NORMAL,
    "absolute effects": readings.SIZES,
    "one estimated effect": readings.ERROR_TWICE,
    "levels the other way round: Temp was coded with 170 (-1) and 150 (+1)."[:68]: readings.OTHER_LEVELS,
    "a response the other way round: The model is of the loss, which is 100 - y.": readings.OTHER_RESPONSE,
    "two labels coded (0.5, 0.5), crossed False": readings.OTHER_LABELS,
}


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMED)
def test_the_convention_of_a_report_is_named(name: str) -> None:
    build = SOUND.get(name) or next(build for kind, build in SOUND.items() if kind.startswith(name[:55]))
    claims = [claim for seed in SEEDS for claim in reviewed(*build(seed))["claims"]]
    assert NAMED[name] in " ".join(claim.get("note") or "" for claim in claims)
    assert {claim.get("cause") for claim in claims} <= {None, "method", "unexplained"}


# --------------------------------------------------------------------------- the reports that are wrong
Row = list[float]


def _change(at: int, column: int, by: Callable[[float], float]) -> Callable[[list[Row]], list[Row]]:
    def changed(rows: list[Row]) -> list[Row]:
        return [[by(x) if (n, m) == (at, column) else x for m, x in enumerate(row)] for n, row in enumerate(rows)]

    return changed


FAULTS: dict[str, Callable[[list[Row]], list[Row]]] = {
    "every number times 1.2": lambda rows: [[1.2 * x for x in row] for row in rows],
    "invented": lambda _: [[1.7, 0.4, -2.9, 0.61], [-0.9, 1.3, 3.3, 0.02], [2.2, 0.8, 0.4, 0.33]],
    "every sign reversed, and no word on why": lambda rows: [[-b, s, -t, p] for b, s, t, p in rows],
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


@pytest.mark.slow
@pytest.mark.parametrize("said", ["The model is of the loss, which is 100 - y.", "The p-values are one-sided."])
def test_one_number_out_of_line_with_the_convention_a_report_states_is_found(said: str) -> None:
    data = runs(1)
    rows = fitted(data)
    if "loss" in said:
        rows = rows.assign(b=-rows["b"], t=-rows["t"])
        rows.loc["Time", ["b", "t"]] *= -1
    else:
        rows = tail(rows)
        rows.loc["Time", "p"] = 0.4
    wrong = called_wrong(reviewed(data, f"{said}\n{plain(rows, 4)}"))
    assert wrong
    assert all(quantity.endswith("of Time on y") for quantity in wrong)


# --------------------------------------------------------------------------- one reading at a time
@pytest.mark.parametrize(
    ("heading", "key", "sure"),
    [
        ("Coefficient", "coefficient", True),
        ("Estimate", "coefficient", True),
        ("Coefficient (natural)", "coefficient", False),
        ("Effect on Strength (MPa)", "effects", True),
        ("Effect (N)", "effects", True),
        ("Effect (%)", "effects", False),
        ("Rank of the effect", "effects", False),
        ("Effect, low to high", "effects", True),
        ("Effect low", None, False),
        ("Std. Err.", "std_error", True),
        ("SE", "std_error", True),
        ("Robust standard error", "std_error", False),
        ("Standardized effect", "t_value", True),
        ("Standardized coefficient", None, False),
        ("t ratio", "t_value", True),
        ("Prob > t", "p_value", True),
        ("p-value (permutation)", "p_value", False),
        ("q-value", None, False),
        ("Adjusted p", None, False),
        ("df", "freedom", True),
        ("Comment", None, False),
    ],
)
def test_a_heading_says_what_its_column_holds_and_whether_that_is_sure(
    heading: str, key: str | None, sure: bool
) -> None:
    column = readings.column_of(heading, ["Strength", "MPa"])
    assert (column.key if column else None, bool(column and column.sure)) == (key, sure)


@pytest.mark.parametrize(
    ("said", "freedom"),
    [
        ("With 12 residual degrees of freedom.", 12),
        ("Residual df: 12", 12),
        ("Pure error degrees of freedom: 2", None),
        ("Residual df = 12, error df = 9", None),
        ("There are 8 pure error degrees of freedom.", None),
        ("No word of it.", None),
    ],
)
def test_only_the_one_residual_a_report_states_gives_its_degrees_of_freedom(said: str, freedom: int | None) -> None:
    assert readings.words_of(said, "y", {}).freedom == freedom


@pytest.mark.parametrize(
    ("cell", "half"),
    [("5300", 50), ("360", 5), ("14", 0.5), ("4.10", 0.005), ("0", 0.5), ("0.000", 0.0005), ("−20", 5)],  # noqa: RUF001
)
def test_the_zeros_that_end_a_whole_number_may_be_its_rounding(cell: str, half: float) -> None:
    assert readings.half_unit(cell) == pytest.approx(half, rel=1e-6)


def row_of(p: str, freedom: float | None = None, stated: int | None = None) -> dict[int, str]:
    """Judge one row in units of its own, whose t ratio is 2.50, beside a fit that leaves 12 degrees of freedom."""
    cells = (("coefficient", "5.00"), ("std_error", "2.00"), ("t_value", "2.50"), ("p_value", p))
    numbers = [readings.Printed("A", "A", "A", key, cell, freedom=freedom) for key, cell in cells]
    given = {0: 1.0, 1: 0.1, 2: 10.0, 3: 0.0001}
    return readings.judge(readings.Table(numbers, given, {"A": 10.0}, readings.Words(freedom=stated), freedom=12))


def test_a_p_value_is_held_to_the_degrees_of_freedom_that_are_known() -> None:
    chance = {df: f"{2 * stats.t.sf(2.5, df):.4f}" for df in (3, 12)}
    for p, freedom, stated, wrong in (
        (chance[12], 12, None, False),
        (chance[3], 12, None, True),
        (chance[3], None, None, False),  # some model leaves 3
        (chance[3], None, 12, True),
        (chance[3], None, 8, False),  # the 8 stated are not those of this table's model
        (f"{stats.norm.sf(2.5) * 2:.4f}", None, 12, False),  # the error is known
        (f"{1 - stats.t.sf(2.5, 12):.4f}", 12, None, False),  # one-sided, the other way
        ("0.6000", None, None, True),
    ):
        assert (row_of(p, freedom, stated)[3] == readings.AT_ODDS) == wrong, (p, freedom, stated)
