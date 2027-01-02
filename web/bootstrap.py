"""Python glue between the browser page and ``process_improve.experiments``.

Pyodide loads this file into the web worker (``worker.js``). The page calls the
public functions at the bottom; each takes and returns a JSON string, so only
plain text crosses the JavaScript boundary and no ``PyProxy`` has to be kept
alive or destroyed on the JavaScript side.

The page has no state of its own. Everything needed to analyze a campaign
travels inside the ``.xlsx`` workbook the reader holds: the run sheet, and a
hidden sheet with the design specification (factors, ranges, design type).

Security
--------
A workbook can arrive by e-mail, so its contents are data and are never
executed. The specification is read with ``json.loads``. The model is **not**
read from the file as a formula, because patsy evaluates formula terms as
Python: only the names in :data:`MODELS` are accepted, and each maps to a
formula that ``analyze_experiment`` builds itself.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import functools
import importlib
import importlib.abc
import importlib.util
import io
import itertools
import json
import keyword
import logging
import math
import operator
import platform
import re
import sys
import time
import unicodedata
import warnings
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import t as t_distribution

from process_improve import experiments as doe
from process_improve._linalg import DEFAULT_RTOL, is_negligible, relative_tolerance
from process_improve._warnings import is_numerical_noise
from process_improve.experiments import (
    Constraint,
    DesignRegion,
    Factor,
    NotSeparableError,
    TrueProcess,
    augment_design,
    compare_designs,
    constraint_through_cuts,
    evaluate_design,
    generate_design,
    rename_factors,
    separating_constraint,
    signal_to_noise,
    yates_table,
)
from process_improve.experiments._desirability import composite_desirability, individual_desirability
from process_improve.experiments._formula import suggest_identifier
from process_improve.experiments._orthogonal_arrays import orthogonal_array
from process_improve.experiments.compare import MODELS as COMPARISON_MODELS
from process_improve.experiments.design_measures import estimable_models, model_matrix
from process_improve.experiments.designs_constrained import MAX_EXPRESSION_LENGTH, factor_lookup, parse_constraint
from process_improve.experiments.designs_mixture_constrained import extreme_vertices, mixture_inequalities
from process_improve.experiments.designs_mixture_process import mixture_process_model
from process_improve.experiments.evaluate import _FULL_ALIAS_THRESHOLD
from process_improve.experiments.run_sheet import _without_the_clock
from process_improve.univariate import (
    bartlett_test,
    dunnett_value,
    kruskal_wallis_test,
    least_favorable_means,
    one_way_power,
    one_way_sample_size,
    randomization_interval,
    randomization_test,
    rank_sum_test,
    studentized_range_value,
    ttest_independent,
    ttest_paired,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator
    from types import ModuleType

    from process_improve.experiments.factor import DesignResult

SPEC_SHEET = "_pi_design"
RUN_SHEET = "Runs"
SPEC_VERSION = 1
#: The sheet that holds each run's curve, when the study reads one: a row per run and a column per point.
CURVE_SHEET = "Curves"
#: The sheet that says how each run is made, for whoever reads the workbook at the bench; it is read back.
PROCEDURE_SHEET = "Procedure"
#: The run sheet's order columns; the Curves sheet repeats them, so the reader sees which run each row is.
RUN_ORDER = "Run order"
ORDERS = ("Std order", RUN_ORDER)

#: The run sheet's column marking simulated results. Its space keeps it apart from every factor
#: and response, which must be variable names; workbooks written before used ``Source``.
MARKS = "Result source"

#: The run sheet's column marking a confirmation run: a run made at the best settings, to test the model
#: there. Its space keeps it apart from every factor and response, as for :data:`MARKS`. A run sheet has it
#: once the reader adds confirmation runs, and the model is never fitted to the runs it marks.
CONFIRMATION = "Confirmation run"

#: What that column holds for a confirmation run; a run of the design leaves it blank.
CONFIRMS = "yes"

#: What that column holds for a run on the path of steepest ascent (or descent): a run made past the ranges, in
#: the path's order, to find where the next study belongs. As a confirmation run, it is no run of the design.
ON_PATH = "path"

#: What that column holds for a run of the design that failed: it was started and gave no result. It stays on the
#: run sheet with no result, as a run still to do does, and the next step does not wait for it.
FAILED = "failed"

#: The most factors a study has on this page: a screening design's, made to find the few factors that matter among
#: many, such as Plackett-Burman's 44 runs in 40 factors, or the catalog's largest, 40 factors in 81 runs.
#: logic.js and campaign.js mirror it.
MAX_FACTORS = 40

#: The most factors the page models the interactions of: 12 factors have 66 two-factor interactions, and 23 have
#: 253, more than a screening design has runs. With more, a study aims to learn the main effects, a fraction is
#: made at resolution III or IV, and Learn fits the main effects, or the terms the reader chooses. logic.js mirrors it.
MAX_INTERACTION_FACTORS = 12

#: The most coefficients of the model an optimal design is made for: those of the largest model the page fits,
#: the quadratic in :data:`MAX_INTERACTION_FACTORS` factors. The optimal designs are limited by this and not by a
#: number of factors: the main effects of :data:`MAX_FACTORS` factors are 41 coefficients, and every two-factor
#: interaction of 13 factors makes 92. logic.js mirrors it.
MAX_OPTIMAL_TERMS = 1 + 2 * MAX_INTERACTION_FACTORS + MAX_INTERACTION_FACTORS * (MAX_INTERACTION_FACTORS - 1) // 2

#: The seconds an optimal design's search takes in a browser, at most, for each coefficient of its model and each
#: factor. Under Pyodide 314 in Node.js 22 (Nov 2026) the searches for a quadratic model in 6, 8 and 12 factors,
#: every interaction in 12, and the main effects in 20 and 40 took from 1 to 14 s (D), 12 to 89 s (I) and 3 to
#: 96 s (A), each within this rate. The runs asked for do not lengthen a search, which bounds its own work.
#: logic.js mirrors it.
SEARCH_SECONDS = {"d_optimal": 0.016, "i_optimal": 0.07, "a_optimal": 0.06}

#: A search expected to take this many seconds or more is the reader's to start: the designs listed as the
#: reader types leave it out until asked, so the list is not held up, and the design form says how long it
#: takes. logic.js mirrors it.
SLOW_SEARCH = 5

#: A search expected to take this many seconds or more is timed, to learn how fast the reader's device is against
#: the rates of SEARCH_SECONDS (#1298): a shorter one is mostly the call's own cost. The page keeps the ratio, at
#: least 1, as its ``pace``, and sends it with the next comparison; a pace of more than MAX_PACE is refused.
TIMED_SEARCH = 0.5
MAX_PACE = 100

#: The most factors the page compares designs for on every measure. G, the worst prediction, is searched for at
#: every corner of the ranges, 2^k of them: a million at 20 factors. With more, the designs are scored as for a
#: factor of several levels: their runs, their spare runs and their power (see :func:`_powers`).
MAX_COMPARED_FACTORS = 12

#: The most factors the page works out the next step for. The step weighs runs for every factor whose effect
#: stands out, and in a screening design of many factors and few spare runs many do: natively it takes 7 s at
#: 24 factors, and from 30 s to 3 minutes at 40, and the browser is slower again.
MAX_NEXT_STEP_FACTORS = 24

#: Design types the page offers. Each one is pure numpy / scipy, so it runs
#: under WebAssembly. Excluded: ``omars_ilp`` (its HiGHS multistart needs
#: scipy >= 1.15, newer than Pyodide's, and takes too long for a page).
#:
#: ``min_factors`` is what the construction needs. ``max_factors`` keeps the run
#: sheet readable and the page responsive: a full factorial in 8 factors has 256
#: runs, and a Box-Behnken design jumps from 59 to 115 runs at 8 factors. The screening
#: designs whose construction is quick at any size take :data:`MAX_FACTORS`; a fraction
#: stops at 24, since past it the library's search for its generators takes from seconds
#: to minutes. The optimal designs take :data:`MAX_FACTORS` too: what limits them is the
#: size of their model (:data:`MAX_OPTIMAL_TERMS`), and a search that takes long is the
#: reader's to start (:data:`SLOW_SEARCH`).
DESIGNS: dict[str, dict[str, Any]] = {
    "full_factorial": {
        "label": "Full factorial (2-level)",
        "hint": "Every combination of low and high. 2^k runs, plus center points.",
        "model": "interactions",
        "options": ["n_center_points", "n_replicates", "n_blocks"],
        "min_factors": 1,
        "max_factors": 7,
    },
    "fractional_factorial": {
        "label": "Fractional factorial (2-level)",
        "hint": "A fraction of the full factorial; its resolution says what is aliased with what.",
        "model": "main_effects",
        "options": ["n_center_points", "resolution", "n_replicates", "n_blocks"],
        "min_factors": 3,
        "max_factors": 24,
    },
    "plackett_burman": {
        "label": "Plackett-Burman screening",
        "hint": (
            "Main effects only, in a multiple of 4 runs plus center points; each main effect is partly "
            "or fully aliased with two-factor interactions."
        ),
        "model": "main_effects",
        "options": ["n_center_points", "n_replicates", "n_blocks"],
        "min_factors": 2,
        "max_factors": MAX_FACTORS,
    },
    "taguchi": {
        "label": "Taguchi orthogonal array",
        "hint": (
            "Main effects in a standard array of 4 to 81 runs, and at three levels each numeric factor's square; "
            "interactions are aliased with them. A categorical factor stays at its two levels."
        ),
        "model": "main_effects",
        "options": ["n_levels", "n_replicates", "n_blocks"],
        "min_factors": 2,
        "max_factors": MAX_FACTORS,
    },
    "dsd": {
        "label": "Definitive screening (DSD)",
        "hint": (
            "Three levels in 2k+1 runs (2k+3 for odd k, 13 for 3 or 4 factors); main effects clear of "
            "interactions and quadratics."
        ),
        "model": "main_effects",
        "options": ["n_center_points", "n_replicates", "n_blocks"],
        "min_factors": 3,
        "max_factors": MAX_FACTORS,
    },
    "omars": {
        "label": "OMARS (three levels, runs you choose)",
        "hint": (
            "Three levels, with main effects clear of interactions and squares as a definitive screening design "
            "has them, in the number of runs you choose above its own: the extra runs sharpen the squares and the "
            "interactions. The search takes up to a minute at five factors."
        ),
        "model": "main_effects",
        "options": ["budget", "n_replicates"],
        "min_factors": 3,
        "max_factors": 5,
    },
    "box_behnken": {
        "label": "Box-Behnken",
        "hint": "Response surface with every run inside the factor ranges and none at the corners.",
        "model": "quadratic",
        "options": ["n_center_points", "n_replicates", "n_blocks"],
        "min_factors": 3,
        "max_factors": 7,
    },
    "ccd": {
        "label": "Central composite (CCD)",
        "hint": "Response surface: factorial corners, axial points and center points.",
        "model": "quadratic",
        "options": ["n_center_points", "alpha", "n_replicates", "n_blocks"],
        "min_factors": 2,
        "max_factors": 7,
    },
    "d_optimal": {
        "label": "D-optimal",
        "hint": "Best estimates of the chosen model's coefficients for a fixed number of runs.",
        "model": "quadratic",
        "options": ["budget", "model_type", "n_replicates", "n_blocks", "hard_to_change"],
        "min_factors": 2,
        "max_factors": MAX_FACTORS,
    },
    "i_optimal": {
        "label": "I-optimal",
        "hint": (
            "Most precise predictions, on average over the factor space, for a fixed number of runs. "
            "The search takes longest of the designs here."
        ),
        "model": "quadratic",
        "options": ["budget", "model_type", "n_replicates", "n_blocks", "hard_to_change"],
        "min_factors": 2,
        "max_factors": MAX_FACTORS,
    },
    "a_optimal": {
        "label": "A-optimal",
        "hint": (
            "Smallest average variance of the chosen model's coefficients for a fixed number of runs: each "
            "coefficient counts the same, where a D-optimal design lets one be known well at another's cost."
        ),
        "model": "quadratic",
        "options": ["budget", "model_type", "n_replicates", "n_blocks", "hard_to_change"],
        "min_factors": 2,
        "max_factors": MAX_FACTORS,
    },
    "maximin_lhs": {
        "label": "Space-filling (Latin hypercube)",
        "hint": (
            "Runs spread evenly through the ranges, made for no model: each factor takes as many different settings "
            "as there are runs. For mapping a response whose shape is unknown, or for a machine-learning model."
        ),
        "model": "quadratic",
        "options": ["budget", "n_replicates", "n_blocks"],
        "min_factors": 2,
        "max_factors": 8,
    },
    "sobol": {
        "label": "Space-filling (Sobol sequence)",
        "hint": (
            "Runs laid through the ranges by a Sobol sequence, made for no model: quick at any size. Evenest at 8, "
            "16, 32 or 64 runs."
        ),
        "model": "quadratic",
        "options": ["budget", "n_replicates", "n_blocks"],
        "min_factors": 2,
        "max_factors": 8,
    },
}

#: The library's MaxPro design is not offered: its search ends at slightly other settings under WebAssembly than
#: natively, so the Python the page shows would not make the page's own run sheet.
#: The space-filling designs (``designs_space_filling.py``): their runs spread through the ranges for no model in
#: particular, so the comparison of designs for a model leaves them out, and Learn analyzes one with the model the
#: study aims to learn. A maximin Latin hypercube keeps each factor's settings apart as well as the runs.
SPACE_FILLING = ("maximin_lhs", "sobol")

#: Designs the reader chooses from the design list, which the comparison of designs for a model does not make:
#: an OMARS design's search is too long to run on every change of the brief, and an A-optimal design would be a
#: third optimal design to search for beside the two compared.
CHOSEN_BY_NAME = ("omars", "a_optimal")

#: The runs an OMARS design has above a definitive screening design's own, unless the reader gives a number.
OMARS_EXTRA_RUNS = 4

#: Runs a factor in a space-filling design, unless the reader gives a number: the usual start for a model fitted
#: to a computer experiment (Loeppky, Sacks and Welch 2009), and the library's default (logic.js mirrors it).
SPACE_FILLING_RUNS = 10

#: The most runs an OMARS design has on this page: past them its search takes minutes under WebAssembly.
MAX_OMARS_RUNS = 41

#: The most runs a space-filling design has on this page, as the Runs box allows.
MAX_SPACE_FILLING_RUNS = 200

#: The design the page holds but does not make: runs taken as they are given, such as a design a book
#: prints, opened from the design catalog. It is not in :data:`DESIGNS`, so the comparison never tries
#: it; the design list (index.html) holds its option hidden, and shows it once a run sheet of given
#: runs is open, so the reader can make those runs again after changing the brief.
GIVEN = "given"
GIVEN_INFO: dict[str, Any] = {
    "label": "Runs as given",
    "hint": "The runs of a design you have already, such as one a book prints: the page takes them as they are.",
    "min_factors": 1,
    "max_factors": MAX_FACTORS,
}

#: The most runs a design of given runs may have: as many as a study the page holds (campaign.js).
MAX_GIVEN_RUNS = 2000

#: How far a given run may sit past a limit on the settings, in the limit's own units, and still meet it.
LIMIT_TOLERANCE = 1e-9

#: What a design of given runs says of itself. It names no factor, so a renaming keeps it.
GIVEN_NOTE = "These runs are taken as they were given, in that order: the page made none of them."

#: The option of a study of runs as given whose order was not known (true), and what its notes then say in place of
#: :data:`GIVEN_NOTE`. The page's words for the residuals by run read it: ``orderUnknown`` in logic.js.
ORDER_UNKNOWN = "order_unknown"
UNKNOWN_ORDER_NOTE = (
    "These runs are taken as they were given, in that order, and the order they were made in is not known: the page "
    "made none of them."
)

#: Mixture designs: the factors are the components of a blend, each a proportion between its lower and upper
#: bounds, and the proportions of every run sum to 1. Each is ``generate_design(design_type="mixture")``, built
#: for the Scheffé model its options name, but extreme vertices up to a chosen face dimension, which are the
#: library's ``design_type="extreme_vertices"``. They are not in :data:`DESIGNS`, as the runs as given are not: a
#: mixture has no ranges to code, no center runs and no blocks, so the comparison of designs never tries one.
#: The simplex centroid stops at four components, since from five the library's design for the special cubic
#: model blends at most three of them, which is not the whole simplex centroid.
MIXTURES: dict[str, dict[str, Any]] = {
    "simplex_lattice": {
        "label": "Simplex lattice (mixture)",
        "hint": (
            "The pure components and, at degree 2, every 50:50 blend of two, with the overall centroid to check "
            "the fit."
        ),
        "options": ["lattice_degree", "n_replicates"],
        "min_factors": 3,
        "max_factors": 6,
    },
    "simplex_centroid": {
        "label": "Simplex centroid (mixture)",
        "hint": (
            "Every blend of equal parts: the pure components, the 50:50 blends, the blends in thirds, and so on to "
            "the overall centroid."
        ),
        "options": ["n_replicates"],
        "min_factors": 3,
        "max_factors": 4,
    },
    "extreme_vertices": {
        "label": "Extreme vertices (mixture with bounds)",
        "hint": (
            "The corners of the blends your lower and upper proportions allow, the midpoints of the edges between "
            "them for the quadratic model, and their centroid."
        ),
        "options": ["mixture_model", "face_dimension", "n_replicates"],
        "min_factors": 3,
        "max_factors": 6,
    },
    "mixture_process": {
        "label": "Mixture with process variables (optimal)",
        "hint": (
            "Blends of the components, each made at a setting of every process variable, such as a temperature: "
            "the runs that best estimate the blending model and how each process variable changes it."
        ),
        "options": ["mixture_model", "process_model", "budget"],
        "min_factors": 3,
        "max_factors": 8,
    },
}

#: The library's design type for a mixture design sized to its model.
MIXTURE = "mixture"

#: The mixture design whose factors are components and process variables: a factor the page holds is a process
#: variable when its ``process`` is true, and a component otherwise. The fewest components of such a design.
BLEND_PROCESS = "mixture_process"
MIN_COMPONENTS = 2
#: How the process variables enter a mixture's model, as the page names it, and how the library joins the two
#: models: crossed, every blending term changes with each process variable; added, each shifts every blend alike.
PROCESS_MODELS = {"crossed": "*", "added": "+"}
#: The most runs of a mixture with process variables: beyond these the search for the runs is slow in a browser.
MAX_BLEND_PROCESS_RUNS = 60

#: The models a mixture is analyzed with, as ``analyze_experiment`` names them: the Scheffé models, which have no
#: intercept, since the proportions sum to 1. Each is named in a sentence by its words.
MIXTURE_MODELS = ("scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic")
MIXTURE_WORDS = {
    "scheffe_linear": "linear blending",
    "scheffe_quadratic": "quadratic blending",
    "scheffe_special_cubic": "special cubic blending",
}

#: A simplex lattice's degree, and the Scheffé model its runs are built for: the pure components alone (with the
#: centroid) for the linear model, and with every 50:50 blend for the quadratic one.
LATTICE_DEGREES = {1: "scheffe_linear", 2: "scheffe_quadratic"}
DEFAULT_LATTICE_DEGREE = 2

#: The models an extreme vertices design is built for; the first is the page's default.
VERTICES_MODELS = ("scheffe_quadratic", "scheffe_linear")

#: The face dimensions an extreme vertices design may go up to, by choice (the library's ``face_dimension``): the
#: vertices, then the centroids of the edges, the 2-dimensional faces and so on. With ``q`` components the region
#: has ``q - 1`` dimensions, and that one adds the overall centroid.
FACE_DIMENSIONS = range(MIXTURES["extreme_vertices"]["max_factors"])
#: A face's dimension in a note, in words: below the region's own, which is the overall centroid.
DIMENSION_WORDS = {2: "two", 3: "three", 4: "four"}

#: How far a proportion may sit past 0 or 1, or a sum of bounds from 1, and still be read as it.
PROPORTION_TOLERANCE = 1e-9

#: Significant digits of a proportion on the run sheet: a third reads 0.333333333333, and an edge's midpoint
#: 0.15 rather than the 0.15000000000000002 that the arithmetic leaves.
PROPORTION_DIGITS = 12

#: The number of components of a blend of equal parts, in words.
PARTS = {2: "two", 3: "three", 4: "four", 5: "five"}

#: The seed a design's runs are put in random order with, unless its specification names one. The page names one
#: for each study it begins, the moment it began, so this is the seed of the worked example, the book's examples and
#: the studies saved before then. A study's report names its seed (report.js's RUN_ORDER_SEED).
RUN_ORDER_SEED = 42

#: Designs whose non-center runs all lie on one sphere (Box-Behnken at any size, a
#: rotatable CCD at 2 or 4 factors), so without a center run the squared terms sum
#: to a constant and the quadratic model cannot be fitted.
NEEDS_CENTER_RUN = {"box_behnken": None, "ccd": "rotatable"}

#: Runs an optimal design gets beyond its model's coefficients, when no budget is
#: given, so the fit keeps degrees of freedom to estimate the error.
SPARE_RUNS = 4

#: The most times the page makes each run of a design, center runs excepted.
MAX_REPLICATES = 10

#: The most runs at each level of a design in one factor, which are its replicates: a comparison of two levels can
#: need many more runs at each than a design of more factors repeats each of its runs.
MAX_LEVEL_RUNS = 50

#: The most blocks the page splits a design's runs into.
MAX_BLOCKS = 8

#: The most blocks runs as given may come in: a source's paired comparison of ten pairs, or a design in 27 blocks.
MAX_GIVEN_BLOCKS = 32

#: The designs that take a categorical factor, one whose levels are labels (supplier A and B):
#: the two-level designs, which need only the two levels of each factor, the Taguchi arrays,
#: which give a categorical factor a column of its own beside the numeric factors' columns, and the
#: optimal designs, which choose each run's level as they choose its settings.
CATEGORICAL_DESIGNS = (
    "full_factorial",
    "fractional_factorial",
    "plackett_burman",
    "taguchi",
    "d_optimal",
    "i_optimal",
    "a_optimal",
)

#: Of those, the designs that take a categorical factor of three levels or more: the full factorial,
#: which runs every combination of the levels, the Taguchi arrays, which have mixed-level columns, and
#: the optimal designs, whose model has a column for each level but one.
SEVERAL_LEVEL_DESIGNS = ("full_factorial", "taguchi", "d_optimal", "i_optimal", "a_optimal")

#: The most levels a categorical factor takes on this page; each level but one is a column of the model.
MAX_LEVELS = 8

#: The longest label a level of a categorical factor may have.
LABEL_MOST = 64

#: What joins a factor's name to the number of a level in the name of its column of the model, for a
#: categorical factor of three levels or more: ``Catalyst_L1`` is +1 at the first level, -1 at the last.
#: (The library refuses a double underscore in a name.)
LEVEL_JOIN = "_L"

#: What joins a factor's name to the number of a level in the name of its indicator column, 1 at that level and 0
#: elsewhere: ``Supplier_I1``. A model takes a factor's indicators where another factor is nested in it, as
#: Batch is in ``Supplier + Supplier:Batch``, so the term holds Batch's effect within each supplier.
INDICATOR_JOIN = "_I"

#: The levels a Taguchi array can run each numeric factor at: low and high, or low, center and high.
#: The array is the smallest standard one with a column for every factor (``dispatch_taguchi``).
TAGUCHI_LEVELS = (2, 3)

#: The model a Taguchi array at three levels is made for: the main effects and each numeric factor's
#: square, Taguchi's additive model at three levels. The comparison names it so too; the page fits it as
#: the list of its terms, and the reader does not choose it by name.
MAIN_QUADRATIC = "main_quadratic"

#: What the analysis of a Taguchi array says once, unless the model fitted holds interactions: what the array
#: estimates, the main effects or the main effects and squares, and that the interactions are aliased with them.
TAGUCHI_NOTE = (
    "An orthogonal array estimates the {estimates}; the interactions are aliased with them, in full or in part, "
    "so a large effect may belong to an interaction."
)

#: What the analysis says when it compares the levels of a factor and fits a transformed response.
COMPARED_AS_MEASURED = (
    "The levels are compared on the results as measured, in {units}; the model is fitted to {scale}, so its "
    "coefficients and tests are on that scale."
)

#: What the next step says first when it judges a transformed response, whose numbers are on the model's scale.
NEXT_STEP_SCALE = "The model is fitted to {scale}, so the numbers below are on that scale."

#: The power of Box-Cox's family each transform of :data:`TRANSFORMS` is, for the hint the analysis gives.
BOX_COX_POWERS = {"log": 0.0, "sqrt": 0.5, "inverse": -1.0}

#: The most limits a study can have on its settings. The optimal designs take the corners of the region the
#: limits leave as candidate runs, and with 8 limits in 8 factors those are still quick to find in the browser.
MAX_CONSTRAINTS = 8

#: The designs that keep every run inside limits on the settings: they choose their runs among candidates inside.
REGION_DESIGNS = ("d_optimal", "i_optimal", "a_optimal")
#: Those designs, as a sentence offers them to a reader with limits.
KEEPS_LIMITS = "the D-, I- or A-optimal design"

#: The most characters of a limit's note, which the page shows beside it and never reads.
NOTE_LENGTH = 80

#: The functions a limit can use, as the library reads them.
LIMIT_FUNCTIONS = ("abs", "sqrt", "exp", "log", "log10")

#: The most numeric factors whose corners the page lists for marking: 2**8 = 256 settings, and the center.
PROBE_FACTORS = 8

#: The fraction of a factor's range the limits must take off one end before the page says the range is narrower.
NARROWED = 0.005

#: Text a spreadsheet reads back as a blank cell (pandas' defaults), so no level's label can be it.
BLANK_LABELS = frozenset(
    {"#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA"}
    | {"NULL", "NaN", "None", "n/a", "nan", "null"}
)

#: The run sheet's column naming each run's block, as ``generate_design`` names it. No factor may
#: take the name, which the library refuses, and no response either.
BLOCK = "Block"
#: The run sheet's column of each run's whole plot: the runs made one after another at one setting of the
#: factors that are hard to change. Mirrored by logic.js.
WHOLE_PLOT = "Whole plot"
#: The run sheet's second column of plots, in a design with two kinds: the sub-plot inside each whole plot (a
#: split-split-plot design), or the plot row and plot column that cross (a strip-plot design), whose plot rows
#: take the place of the whole plots. Their marks keep them apart from every factor. Mirrored by logic.js.
SUB_PLOT = "Sub-plot"
PLOT_ROW, PLOT_COLUMN = "Plot row", "Plot column"
#: The specification's key for each column of plots of runs as given, by the run sheet's heading for it.
PLOT_KEYS = {WHOLE_PLOT: "whole_plots", SUB_PLOT: "sub_plots", PLOT_ROW: "plot_rows", PLOT_COLUMN: "plot_columns"}
#: The library's name for each column of plots, as the fit takes it, and the plots a term set once in each is judged
#: against.
PLOT_FRAME = {WHOLE_PLOT: "WholePlot", SUB_PLOT: "SubPlot", PLOT_ROW: "PlotRow", PLOT_COLUMN: "PlotColumn"}
PLOT_SPREADS = {WHOLE_PLOT: "whole plots", SUB_PLOT: "sub-plots", PLOT_ROW: "plot rows", PLOT_COLUMN: "plot columns"}

#: Fractional factorial resolutions offered on the page, and the default.
RESOLUTIONS = (3, 4, 5)
DEFAULT_RESOLUTION = 4

#: From this resolution a fraction keeps two-factor interactions clear of main
#: effects and of each other, so it can be analyzed with them.
INTERACTIONS_CLEAR_FROM = 5

#: Terms whose centered columns have a correlation this close to 1 are fully aliased.
ALIAS_TOLERANCE = 1e-9

#: Below this many effects, Lenth's pseudo standard error rests on fewer than about two
#: degrees of freedom (one per three effects), so its margins are very wide.
LENTH_FEW_EFFECTS = 7

#: Above this variance inflation factor, a term is correlated with the others enough for a note: its standard
#: error is more than twice (the square root of 5) what runs that kept the terms uncorrelated would give.
VIF_HIGH = 5.0

#: How many alias groups a summary sentence names before saying how many more.
ALIASES_SHOWN = 4
#: The words of a defining relation the design's note lists before it counts the rest: a 2^(k-3) fraction's whole one.
RELATION_SHOWN = 7
#: The most words of the defining relation of runs as given that the design's facts list, as the library lists a
#: fraction's: ten generators' worth. A relation with more, as of a 2^(15-11) fraction, has its shortest words named.
RELATION_LISTED = 1023

#: A coefficient within this fraction of the largest result is round-off, not an estimate: an
#: orthogonal design whose results make a term exactly zero estimates it as 1e-16, and the page
#: would show that. A least squares fit on coded factors is far more accurate than this.
ROUND_OFF = 1e-12

#: From this many factors a CCD uses a resolution V half fraction of the cube, the
#: switch ``process_improve.experiments.strategy.budget`` assumes.
CCD_HALF_FRACTION_FROM = 6

ROMAN = {3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}

#: The only models an uploaded workbook may request. Mapped by name, never
#: parsed from the file, so a workbook cannot smuggle a patsy formula in.
MODELS = ("main_effects", "interactions", "quadratic")

#: The models of those with every two-factor interaction, which a study of more than
#: :data:`MAX_INTERACTION_FACTORS` factors is not fitted with.
INTERACTION_MODELS = ("interactions", "quadratic")

#: What the reader wants of the response, as the library's ``ResponseGoal`` names it, or ``learn``:
#: to see how the factors act on it, with no setting to aim for.
GOALS = ("maximize", "minimize", "target", "learn")

#: What a response can be besides a measured amount, which has no kind, with the family of the generalized linear
#: model Learn fits it with: a pass and fail result is the number of the units tested in a run that passed, out of
#: its ``trials``; a count is a whole number of events in a run.
RESULT_KINDS = {"pass_fail": "binomial", "count": "poisson"}

#: The most units a run of a pass and fail response tests.
MAX_TRIALS = 100_000

#: A pass and fail result of one unit, as typed: as ``PASS_FAIL_WORDS`` in web/logic.js reads it.
PASS_FAIL_WORDS = {"pass": 1, "fail": 0}

#: A whole number as typed, its thousands marked by commas or not: "18", "99,000". As ``WHOLE`` in web/logic.js.
WHOLE = r"\d{1,3}(?:,\d{3})+|\d+"

#: How many of its units a pass and fail result says passed, as a spreadsheet writes it: "18 of 20" or "18/20".
OUT_OF = re.compile(rf"({WHOLE})\s*(?:of|/)\s*({WHOLE})")

#: What a generalized linear model's equation is of, by its family: the logit of the chance of passing, the log of the
#: mean count. The page says what p and mu are under it.
GLM_SCALE = {"binomial": "logit(p)", "poisson": "ln(μ)"}


#: The transforms a response can be analyzed with, as ``analysis_transforms`` names them, with the scale each
#: fits on and the least a result may be. Each is increasing, so a goal and an acceptable range mean the same on
#: the model's scale as on the response's, and the search for the best settings is unchanged. That is why
#: ``inverse`` fits -1/y: its tests are 1/y's, and the Box-Cox transform of lambda -1 is 1 - 1/y for the same
#: reason. The log is natural, as the library's ``transform="log"`` is.
TRANSFORMS: dict[str, dict[str, Any]] = {
    "log": {"scale": "ln({})", "words": "log", "positive": True},
    "sqrt": {"scale": "√{}", "words": "square root", "positive": False},
    "inverse": {"scale": "-1/{}", "words": "inverse", "positive": True},
}

#: The most responses a study measures. Each has a column of its own on the run sheet, its own model and its own
#: analysis; the first one sizes the design, as the brief's typical value, noise and smallest change are its own.
MAX_RESPONSES = 5

#: The most points along a curve a study measures each run's curve at, as many as a spectrum has.
MAX_CURVE_POINTS = 1000
#: The most points the page draws a predicted curve at: a curve measured at more is drawn at this many, evenly
#: spaced, which keeps the bootstrap's maps the page predicts from small.
CURVE_DRAWN = 61
#: Said of the curves of a design whose runs share two kinds of plot that cross: the bootstrap keeps one kind together.
CURVES_IN_CROSSED_PLOTS = (
    "The runs were made in plot rows that cross plot columns. The bands of the curve take every run as made by itself, "
    "so they are too narrow for the factors that were set once for a row or a column."
)
#: The fewest bootstrap replicates a curve's bands are worked from: few enough for Pyodide to refit in a few
#: seconds, enough for the spread of the predicted curves and its shape along them, which both bands rest on.
CURVE_REPLICATES = 200
#: The replicates that lie past the quantile of the band's level: 200 in all at 95%, and 1,000 at 99%, where a band is
#: wider and its width is to be known as well. Those take about twice as long natively, and make a reply five times
#: the size.
CURVE_TAIL = 10
#: The significant figures the maps are sent with: the bands need no more, and the reply is a third the size.
CURVE_FIGURES = 6
#: The column that carries each run's place on the run sheet through to the runs fitted, so its curve follows it.
CURVE_ROW = "_curve_row"
#: The random starts of the search for the settings that reproduce a target curve: each start costs Pyodide a
#: fraction of a second, and a model of a few factors has few local minima for more starts to find.
CURVE_STARTS = 8

#: How far apart the seeds of two responses' simulated noise are: the response in place j (0 for the first) draws
#: its noise with the seed plus j times this, so each response has noise of its own and the first keeps the seed's.
SEED_STEP = 1000

#: A model of terms the reader chose, each a list of factor names (see :func:`_chosen_terms`),
#: is named this in a reply. It too is read as data and never as a formula.
CHOSEN = "chosen"

#: The most factors in a chosen interaction.
MAX_ORDER = 3

ALPHAS = ("face_centered", "rotatable", "orthogonal")

#: Processes the page can simulate results from, in coded units. A term is a tuple of
#: factor positions: ``()`` the intercept, ``(0,)`` the first factor the reader
#: entered, ``(0, 1)`` the interaction of the first two, ``(2, 2)`` the square of the
#: third. A term naming a factor the reader does not have is left out, and a factor
#: no term names has no effect. ``None`` draws the process at random from the seed.
SCENARIOS: dict[str, dict[str, Any]] = {
    "reactor": {
        "label": "A typical process",
        "hint": "Two strong main effects, an interaction between them, and curvature in the third factor.",
        "terms": {(): 62.0, (0,): 4.0, (1,): -3.1, (2,): 1.75, (0, 1): 1.5, (2, 2): -2.25},
        "sigma": 1.0,
    },
    "main_effects": {
        "label": "Main effects only",
        "hint": "Each of the first three factors changes the response on its own, along a straight line.",
        "terms": {(): 50.0, (0,): 3.0, (1,): -2.0, (2,): 1.5},
        "sigma": 1.0,
    },
    "interaction": {
        "label": "An interaction",
        "hint": "The effect of the first factor depends on the level of the second.",
        "terms": {(): 40.0, (0,): 1.0, (1,): 0.5, (0, 1): 3.0},
        "sigma": 1.0,
    },
    "optimum": {
        "label": "A maximum inside the ranges",
        "hint": "A curved surface in the first two factors, highest at a point inside their ranges.",
        "terms": {(): 80.0, (0,): 1.2, (1,): -0.8, (0, 1): 1.0, (0, 0): -3.0, (1, 1): -2.5},
        "sigma": 1.0,
    },
    "nothing": {
        "label": "Nothing active",
        "hint": "No factor changes the response: whatever the analysis finds is noise.",
        "terms": {(): 50.0},
        "sigma": 1.0,
    },
    "random": {
        "label": "A random process",
        "hint": (
            "Two or three active factors drawn at random (the one, in a study of one factor), with an interaction or "
            "curvature; "
            "simulating again draws a new process."
        ),
        "terms": None,
        "sigma": 1.0,
    },
}

#: Processes a mixture's results can be simulated from, as a Scheffé quadratic model in the proportions. ``pure``
#: is the response of each pure component, the components taken in the order the reader entered them, as a size
#: in noise standard deviations from the scenario's ``centre``; a component it does not name gives the center.
#: ``blends`` are the two-component blending terms, in noise standard deviations: positive where a blend gives
#: more than the average of its two pure components (synergy), negative where it gives less (antagonism).
MIXTURE_SCENARIOS: dict[str, dict[str, Any]] = {
    "blend": {
        "label": "A synergy and an antagonism",
        "hint": "The first two components blend in synergy, and the second and third against each other.",
        "centre": 50.0,
        "pure": {0: 4.0, 1: -2.0, 2: 1.0},
        "blends": {(0, 1): 12.0, (1, 2): -10.0},
        "sigma": 1.0,
    },
}

#: The worked example, which "Explore a worked example" shows and "Run it again in your browser" runs live. Its
#: response is the reactor's yield, near 62 % with a run-to-run noise of 1 %: the reactor process's own
#: intercept and noise, so the results are those the process gives in coded units, and a change of 2 % is a
#: coefficient of one noise standard deviation, the size a comparison scores power at by default.
DEMO: dict[str, Any] = {
    "design": {
        "design_type": "box_behnken",
        "factors": [
            {"name": "Temperature", "low": 150, "high": 200, "units": "degC"},
            {"name": "Pressure", "low": 1, "high": 3, "units": "bar"},
            {"name": "Flow", "low": 10, "high": 20, "units": "L/min"},
        ],
        "response": "Yield",
        "response_info": {
            "label": "Yield",
            "units": "%",
            "goal": "maximize",
            "typical": 62.0,
            "noise": 1.0,
            "smallest_change": 2.0,
        },
        "aim": "main_quadratic",
        "n_center_points": 3,
    },
    "scenario": "reactor",
    "sigma": 1.0,
    "seed": 1,
    "model": "",
}


# --------------------------------------------------------------------------- helpers
def _clean(value: object) -> object:
    """Turn numpy scalars, NaN and inf into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


#: The packages start-up leaves out, by the name each is imported by: what a workbook and a chart are made with, and
#: what a model is fitted with, statsmodels and scikit-learn and the two packages only they bring with them. A visit
#: that makes a run sheet and no more waits for none of them. The worker installs each when a call first lacks it
#: (``onDemand`` in ``web/python-boot.js``), and what a model is fitted with as soon as the page is ready
#: (``web/worker.js``).
ON_DEMAND = ("openpyxl", "plotly", "statsmodels", "sklearn", "joblib", "threadpoolctl")


def _absent(package: str) -> bool:
    """Say whether a package cannot be imported as Python now stands."""
    try:
        return importlib.util.find_spec(package) is None
    except ImportError:  # a finder may say so itself, as Pyodide's does of a package of its release
        return True


class _NotYet(importlib.abc.MetaPathFinder):
    """Refuse a package of :data:`ON_DEMAND` until the worker says it is in.

    A package's files are in place before it can be imported: the browser unpacks it, then loads its compiled
    modules one at a time, and other calls are answered in between. An import in that gap finds the files, fails
    on a module half loaded, and leaves the package broken for the rest of the visit. So a package that is absent
    as this file is imported is refused, as one that is not there, until the worker has finished installing it
    (:func:`installed`). A call that imports it sooner is answered with ``needs``, like any other that lacks it:
    the worker waits for its own install, and makes the call again. Where every package is there from the start,
    as under the tests' own Python, nothing is refused.
    """

    def __init__(self, packages: Iterable[str]) -> None:
        self.waiting = {package for package in packages if _absent(package)}

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:  # noqa: ARG002
        """Raise, as Python does for a module that is not there, for any module of a package still waited for."""
        if fullname.partition(".")[0] in self.waiting:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


_NOT_YET = _NotYet(ON_DEMAND)
sys.meta_path.insert(0, _NOT_YET)


def installed(packages: str) -> None:
    """Take the worker's word that these packages are in, each by the name it is imported by, as a JSON list."""
    _NOT_YET.waiting.difference_update(json.loads(packages))


def _lacking(error: BaseException) -> str | None:
    """Name the package of :data:`ON_DEMAND` that a call stopped for want of; None for any other error.

    Python raises the same error wherever the import is: in this file, or in a module of the library that is
    imported when a call first needs it. A package that is there, while something it imports is not, is an error
    like any other: the worker has nothing to install for it.
    """
    if not isinstance(error, ModuleNotFoundError):
        return None
    package = (error.name or "").partition(".")[0]
    return package if package in ON_DEMAND else None


def _installed(package: str) -> ModuleType:
    """Import a package of :data:`ON_DEMAND` before code that needs it but would not say so in Python's own way.

    pandas, for one, reports a missing openpyxl in words of its own, and the library draws no chart without plotly.
    Imported here first, a missing package ends the call as :func:`_lacking` reads it.
    """
    return importlib.import_module(package)


def _reply(fn: Callable[[dict], dict], payload: str) -> str:
    """Run ``fn`` on the decoded payload; report errors as data, not exceptions.

    Whatever the library warned about during the call travels with the reply as
    ``warnings``, so the page can show it rather than leave it in the console. An error
    nothing here expected comes back in one line, its type and message: the page shows
    the error as it is, and a traceback is no sentence for a reader. An error that is a step for the reader to take is
    marked ``todo``. A call that lacks a package start-up leaves out says so in ``needs``, for the worker and not for
    the reader: it installs the package and calls again.
    """
    with _listening() as heard:
        try:
            request = _request(payload)
            _take_significance(request)
            reply: dict[str, Any] = {"ok": True, "result": _clean(fn(request))}
        except (ValueError, KeyError, TypeError) as exc:
            reply = {"ok": False, "error": str(exc)}
            if isinstance(exc, StepToTakeError):
                reply["todo"] = True
        except Exception as exc:  # noqa: BLE001 - anything else still reaches the reader as one line
            if needs := _lacking(exc):
                return json.dumps({"ok": False, "needs": needs})
            reply = {"ok": False, "error": f"Python stopped with {type(exc).__name__}: {exc}"}
        finally:  # the level is the call's own: what runs next, without a request, runs at the default
            _CALL["significance"] = DEFAULT_SIGNIFICANCE
    reply["warnings"] = list(dict.fromkeys(_LOG_PREFIX.sub("", message) for message in heard))
    return json.dumps(reply)


#: The significance levels a study may set, in the page's Settings; 0.05 unless the study says otherwise.
SIGNIFICANCE_LEVELS = (0.01, 0.05, 0.1)
DEFAULT_SIGNIFICANCE = 0.05

#: The level of the call that is running. Every request carries its study's level, so no call sees another's.
_CALL = {"significance": DEFAULT_SIGNIFICANCE}


def curve_replicates() -> int:
    """Return the bootstrap replicates a curve's bands are worked from at the study's level (:data:`CURVE_TAIL`)."""
    return max(CURVE_REPLICATES, round(CURVE_TAIL / significance()))


def significance() -> float:
    """Return the study's significance level: what every test's verdict is judged at."""
    return _CALL["significance"]


def confidence_level() -> float:
    """Return the confidence of every interval: one minus the study's significance level."""
    return round(1 - significance(), 2)


def _take_significance(request: dict) -> None:
    """Take ``significance_level`` out of the request, as the level of this call; refuse one the page does not offer."""
    level = request.pop("significance_level", DEFAULT_SIGNIFICANCE)
    if isinstance(level, bool) or level not in SIGNIFICANCE_LEVELS:
        raise ValueError(
            f"Unknown significance level {level!r}: the page offers {', '.join(map(str, SIGNIFICANCE_LEVELS))}."
        )
    _CALL["significance"] = float(level)


def _request(payload: str) -> dict:
    """Decode a request: a JSON object, or an empty one for no payload."""
    request = json.loads(payload or "{}")
    if not isinstance(request, dict):
        raise ValueError("The page sent a request that is not a JSON object.")  # noqa: TRY004 - a refusal, like the rest
    return request


#: The function name some library log messages start with, which a warning of the
#: same text does not carry.
_LOG_PREFIX = re.compile(r"^\w+: ")


class _Heard(logging.Handler):
    """Keep the library's logged warnings in a list, for the reply, instead of the console."""

    def __init__(self, heard: list[str]) -> None:
        super().__init__(logging.WARNING)
        self.heard = heard

    def emit(self, record: logging.LogRecord) -> None:
        """Keep the record's message."""
        self.heard.append(record.getMessage())


@contextlib.contextmanager
def _listening() -> Iterator[list[str]]:
    """Collect what the library warns about inside the block, and send it nowhere else.

    Both channels are heard: ``warnings.warn``, and the ``process_improve`` logger, whose
    records would otherwise reach the browser console as errors. The logger's handlers are
    swapped for the duration and restored after, so an enclosing block (or a test's log
    capture) is not affected. The numerical packages' own noise, such as a saturated fit's
    division by zero, is left out; what they say about a fit that did not converge or a matrix
    near singularity is kept (``is_numerical_noise``, which the library's tools use too).
    """
    heard: list[str] = []
    logger = logging.getLogger("process_improve")
    saved = logger.handlers[:], logger.propagate
    logger.handlers, logger.propagate = [_Heard(heard)], False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield heard
    finally:
        logger.handlers, logger.propagate = saved
    heard.extend(str(w.message) for w in caught if not is_numerical_noise(w.filename, w.category))


def _relay(heard: list[str]) -> None:
    """Pass warnings heard in an inner block on to the enclosing one."""
    for message in heard:
        logging.getLogger("process_improve").warning(message)


def _number(value: object) -> float | None:
    """Return a finite number, or None for a blank (the page sends a blank box as null) or anything else."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _factor_names(raw: list) -> list[str]:
    """Read and check the factors' names: one at least, each a variable name a model can hold, none twice."""
    if not raw:
        raise ValueError("Enter at least one factor.")
    names = [str(f.get("name", "")).strip() for f in raw]
    unfit = [name for name in names if not name.isidentifier() or keyword.iskeyword(name)]
    if unfit:
        tries = ", ".join(f"{suggest_identifier(name)!r} for {name!r}" for name in unfit)
        raise ValueError(
            "Factor names must look like variable names (letters, digits, _) and cannot be Python keywords: "
            f"try {tries}."
        )
    if len(set(names)) != len(names):
        raise ValueError("Factor names must be unique.")
    return names


def _factors(spec: dict) -> list[Factor]:
    """Build and check the ``Factor`` list from the specification."""
    if spec.get("design_type") in MIXTURES:
        components = _components(spec)
        if not _with_process(spec):
            return components
        held = {f.name: f for f in [*components, *_process_factors(spec)]}
        return [held[name] for name in _factor_names(spec["factors"])]  # in the order the reader has them
    raw = spec.get("factors") or []
    names = _factor_names(raw)
    factors = []
    for f, name in zip(raw, names, strict=True):
        if f.get("type") == "categorical" or "levels" in f:  # a type the page says, and its levels, any text
            factors.append(_categorical_factor(name, f.get("levels")))
            continue
        labels = _label(f.get("low")), _label(f.get("high"))
        if f.get("type") != "numeric" and None not in labels:  # two labels, as the page has always sent them
            factors.append(_categorical_factor(name, list(labels)))
            continue
        low, high = _number(f.get("low")), _number(f.get("high"))
        if low is None or high is None:
            raise ValueError(
                f"Factor {name}: enter a number for both the low and the high value, or a label for both, as for "
                "a supplier A and B."
            )
        if not low < high:
            raise ValueError(f"Factor {name}: the low value must be below the high value.")
        factors.append(Factor(name=name, low=low, high=high, units=str(f.get("units", ""))))
    columns = {
        f"{f.name}{join}{j}"
        for f in factors
        if f.type == "categorical"
        for join, most in ((LEVEL_JOIN, len(f.levels or []) - 1), (INDICATOR_JOIN, len(f.levels or [])))
        for j in range(1, most + 1)
    }
    if taken := sorted(set(names) & columns):
        raise ValueError(f"Factor {taken[0]}: rename it, as the page names a column of another factor's levels so.")
    return factors


def _label(value: object) -> str | None:
    """Return a level typed as a label, such as ``old``; None for a number, a blank or anything else."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        float(value)  # a number, or inf and nan, which are no labels either
    except ValueError:
        return value.strip()
    return None


def _categorical_factor(name: str, raw: object) -> Factor:
    """Make a categorical factor from its levels, in their order: 2 to :data:`MAX_LEVELS` labels, any text.

    A label may read as a number, such as lot 1, 2 and 3: the factor is categorical because the page
    says so, not because of its labels. Two labels may not read as the same number (1 and 1.0), as a
    spreadsheet would make them one; nor may a label read as a blank cell there.
    """
    if not isinstance(raw, list) or not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in raw):
        raise ValueError(f"Factor {name}: list its levels, each a label.")
    levels = [_level_text(v) for v in raw]
    if not 2 <= len(levels) <= MAX_LEVELS:  # a factor varies: two levels at least
        raise ValueError(f"Factor {name}: give it 2 to {MAX_LEVELS} levels; it has {len(levels)}.")
    if "" in levels:
        raise ValueError(f"Factor {name}: a level is blank; give each level a label.")
    if long := next((v for v in levels if len(v) > LABEL_MOST), None):
        raise ValueError(f"Factor {name}: the level {long[:20]!r}... is longer than {LABEL_MOST} characters.")
    if blank := next((v for v in levels if v in BLANK_LABELS), None):
        raise ValueError(f"Factor {name}: a spreadsheet reads {blank!r} back as a blank cell; choose another label.")
    seen: dict[object, str] = {}
    for level in levels:
        key = _number(level) if _number(level) is not None else level
        if key in seen:
            if seen[key] == level:
                raise ValueError(f"Factor {name}: {level} is listed twice; its levels must differ.")
            raise ValueError(
                f"Factor {name}: {level} and {seen[key]} read as the same number; its levels must differ. To keep "
                f"both, put a letter before each, such as L{level}."
            )
        seen[key] = level
    return Factor(name=name, type="categorical", levels=levels)


def _level_text(value: object) -> str:
    """Write a level as the label it is: a number a spreadsheet read back, such as 2.0, as the 2 it was.

    A long whole number of a table is the digits typed (:class:`_Typed`).
    """
    if isinstance(value, _Typed) and value.digits:
        return value.digits
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _factor_spec(f: Factor) -> dict[str, Any]:
    """Write a factor as the page holds it.

    A categorical factor of two labels that read as no number keeps them as its low and high values,
    as every study before categorical factors of more levels. Any other says its type and lists its
    levels; one of two levels keeps them as its low and high too, as every two-level design reads them.
    """
    if f.type == "categorical":
        levels = list(f.levels or [])
        two = {"low": levels[0], "high": levels[1]} if len(levels) == 2 else {}
        if two and all(_label(v) is not None for v in levels):
            return {"name": f.name, **two, "units": ""}
        return {"name": f.name, "type": "categorical", "levels": levels, **two, "units": ""}
    return {"name": f.name, "low": f.low, "high": f.high, "units": f.units}


def _factor_specs(spec: dict, factors: list[Factor]) -> list[dict[str, Any]]:
    """Write a study's factors as the page holds them: in a mixture with process variables, those marked as such."""
    if not _with_process(spec):
        return [_factor_spec(f) for f in factors]
    return [_factor_spec(f) if f.type == "mixture" else {**_factor_spec(f), "process": True} for f in factors]


def _categorical(factor: dict) -> bool:
    """Say whether a factor the page holds is categorical: its type says so, or its two levels are labels."""
    return factor.get("type") == "categorical" or isinstance(factor.get("low"), str)


def _levels_of(factor: dict) -> list[str]:
    """Return a categorical factor's levels, in their order: its list of levels, or its two labels."""
    return list(factor["levels"]) if "levels" in factor else [factor["low"], factor["high"]]


def _several(factor: dict) -> bool:
    """Say whether a factor is categorical with three levels or more: a column of the model per level but one."""
    return _categorical(factor) and len(_levels_of(factor)) > 2  # a two-level factor is one column


def _level_index(value: object, levels: list[str]) -> int | None:
    """Return which of a factor's levels a setting is: its label, or the number a spreadsheet read it as."""
    text = _level_text(value) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
    if text is None:
        return None
    if text in levels:
        return levels.index(text)
    number = _number(text)
    matches = [i for i, level in enumerate(levels) if number is not None and _number(level) == number]
    return matches[0] if len(matches) == 1 else None


def _level_at(factor: dict, coded: float) -> str:
    """Return the level of a categorical factor nearest its coded setting: -1 its first, +1 its last."""
    levels = _levels_of(factor)
    return levels[min(len(levels) - 1, max(0, round((coded + 1) / 2 * (len(levels) - 1))))]


def _held_columns(hold: dict[str, float], spec: dict) -> dict[str, float]:
    """Write coded settings over the columns the model is fitted on: a factor of several levels as its contrasts.

    A categorical factor's indicators are written too, 1 at its level and 0 at the others, for a model with a factor
    nested in it; a model without them leaves them unused.
    """
    out: dict[str, float] = {}
    for f in spec["factors"]:
        if f["name"] not in hold:
            continue
        if _categorical(f):
            levels = _levels_of(f)
            at = levels.index(_level_at(f, hold[f["name"]]))
            out.update({name: float(j == at) for j, name in enumerate(_indicator_names(f))})
        if not _several(f):
            out[f["name"]] = hold[f["name"]]
            continue
        levels = _levels_of(f)
        index = np.array([levels.index(_level_at(f, hold[f["name"]]))])
        out.update(zip(_contrast_names(f), _contrasts(index, len(levels))[0], strict=True))
    return out


def _indicator_names(factor: dict) -> list[str]:
    """Name a categorical factor's indicator columns, one for each of its levels: ``Supplier_I1``, ``Supplier_I2``."""
    return [f"{factor['name']}{INDICATOR_JOIN}{j}" for j in range(1, len(_levels_of(factor)) + 1)]


def _indicators(index: np.ndarray, k: int) -> np.ndarray:
    """Return the indicator columns of a factor of ``k`` levels: column j is 1 at level j and 0 elsewhere."""
    return (index[:, None] == np.arange(k)[None, :]).astype(float)


def _nested(terms: list[str], spec: dict) -> dict[str, str]:
    """Find the terms in which a categorical factor takes its indicators, as patsy codes them, and name it for each.

    In a term with a categorical factor of three levels or more, a categorical factor takes its indicators, not
    its contrasts, when the model lacks the term without it: in ``Supplier + Supplier:Batch`` the term less
    Supplier is Batch, which the model lacks, so Supplier takes its indicators and the term holds Batch's effect
    within each supplier. A term in which two factors would need them is refused: the model cannot tell it from
    the terms it lacks. A term of two-level and numeric factors stays the product of their -1/+1 columns, the
    effect a two-level design estimates, with the terms below it in the model or not.
    """
    categorical = set(_categorical_names(spec))
    several = {f["name"] for f in spec["factors"] if _several(f)}
    present = {frozenset()} | {frozenset(t.split(":")) for t in terms if not t.startswith("I(")}
    out = {}
    for term in terms:
        parts = [] if term.startswith("I(") or not several & set(term.split(":")) else term.split(":")
        full = [p for p in parts if p in categorical and len(parts) > 1 and frozenset(parts) - {p} not in present]
        if len(full) > 1:
            lacking = _listed([_pretty(":".join(q for q in parts if q != p)) for p in reversed(full)], last="or")
            raise ValueError(
                f"The term {_pretty(term)} needs {lacking} in the model too: add one of them, or take it out."
            )
        if full:
            out[term] = full[0]
    return out


def _contrast_names(factor: dict) -> list[str]:
    """Name the columns of the model of a categorical factor of three levels or more: one per level but the last."""
    return [f"{factor['name']}{LEVEL_JOIN}{j}" for j in range(1, len(_levels_of(factor)))]


def _contrasts(index: np.ndarray, k: int) -> np.ndarray:
    """Return the sum-to-zero columns of a factor of ``k`` levels: column j is +1 at level j, -1 at the last, else 0.

    Each column's coefficient is then how far that level lies from the average of the levels, and the last
    level's is minus the sum of the others', as the blocks' are (``Block1``, ``Block2``, ...).
    """
    columns = np.zeros((len(index), k - 1))
    for j in range(k - 1):
        columns[:, j] = (index == j).astype(float) - (index == k - 1).astype(float)
    return columns


def _model_columns(spec: dict) -> list[str]:
    """Name the columns the model is fitted on: each factor's own, or a factor of several levels' contrasts."""
    return [c for f in spec["factors"] for c in (_contrast_names(f) if _several(f) else [f["name"]])]


def _expanded_terms(terms: list[str], spec: dict, model: list[str] | None = None) -> list[str]:
    """Write a model's terms, named over the factors, over the columns the model is fitted on.

    A categorical factor of three levels or more is its contrasts: its main effect is a column per
    level but the last, and its interaction with another factor is each of those columns times the
    other factor's. A factor another is nested in is its indicators in that term (:func:`_nested`),
    judged in ``model``, the whole model, when ``terms`` are only some of its terms. A square is a
    numeric factor's, and stays as it is.
    """
    columns = {f["name"]: _contrast_names(f) if _several(f) else [f["name"]] for f in spec["factors"]}
    indicators = {f["name"]: _indicator_names(f) for f in spec["factors"] if _categorical(f)}
    nested = _nested(terms if model is None else model, spec)
    out = []
    for term in terms:
        if term.startswith("I("):
            out.append(term)
            continue
        each = [indicators[name] if nested.get(term) == name else columns[name] for name in term.split(":")]
        out += [":".join(product) for product in itertools.product(*each)]
    return out


def _fitted_model(model: str | list[str], spec: dict) -> tuple[str | list[str], list[str]]:
    """Return the model as it is fitted, and the columns it is fitted on.

    Without a categorical factor of three levels or more, or one another is nested in, these are the
    model itself and the factors' names. Otherwise its terms written over the columns
    (:func:`_expanded_terms`), since a named model would multiply a factor's own contrasts together,
    and the columns with the indicators of each factor another is nested in.
    """
    names = [f["name"] for f in spec["factors"]]
    terms = _model_terms(model, names, _categorical_names(spec))
    nested = _nested(terms, spec)
    if not any(_several(f) for f in spec["factors"]) and not nested:
        return model, names
    factors = {f["name"]: f for f in spec["factors"]}
    indicators = [c for name in dict.fromkeys(nested.values()) for c in _indicator_names(factors[name])]
    return _expanded_terms(terms, spec), [*_model_columns(spec), *indicators]


def _level_words(text: str, spec: dict) -> str:
    """Write a fitted column of a categorical factor as the page shows it: ``Catalyst_L1`` as ``Catalyst[A]``.

    A contrast column and an indicator column of the same level read alike: the term each is in says which it is.
    """
    for f in spec["factors"]:
        if _categorical(f):
            levels = _levels_of(f)
            for j, column in enumerate(_indicator_names(f)):
                text = re.sub(rf"\b{re.escape(column)}\b", f"{f['name']}[{levels[j]}]", text)
        if _several(f):
            levels = _levels_of(f)
            for j, column in enumerate(_contrast_names(f)):
                text = re.sub(rf"\b{re.escape(column)}\b", f"{f['name']}[{levels[j]}]", text)
    return text


def _categorical_names(spec: dict) -> tuple[str, ...]:
    """Name the categorical factors of a checked specification."""
    return tuple(f["name"] for f in spec["factors"] if _categorical(f))


# --------------------------------------------------------------------------- a mixture's components
def _mixture(spec: dict) -> bool:
    """Say whether a specification is a mixture's: its factors are the components of a blend."""
    return spec.get("design_type") in MIXTURES


def _with_process(spec: dict) -> bool:
    """Say whether a specification is a mixture's with process variables: some factors are no part of the blend."""
    return spec.get("design_type") == BLEND_PROCESS


def _not_with_process(spec: dict, what: str) -> None:
    """Refuse ``what``, which starts the sentence, for a mixture with process variables: the page lacks it so far."""
    if _with_process(spec):
        raise ValueError(f"{what} not yet offered for a mixture with process variables.")


def _is_process(spec: dict, factor: dict) -> bool:
    """Say whether a factor the page holds is a process variable of a mixture with them: ``process`` says so."""
    return _with_process(spec) and factor.get("process") is True


def _blend_alone(spec: dict) -> dict:
    """Return a mixture's specification with its components alone, as the helpers of a blend take it.

    A blend's bounds, its triangle and its Cox directions are of the components. With process variables, each
    is found at settings of those, on the model held there (:func:`_held_at`).
    """
    return {**spec, "factors": [f for f in spec["factors"] if not _is_process(spec, f)]}


def _process_factors(spec: dict) -> list[Factor]:
    """Build and check the process variables of a mixture with them: each a factor with a low and a high value."""
    raw = spec.get("factors") or []
    process = []
    for f, name in zip(raw, _factor_names(raw), strict=True):
        if not _is_process(spec, f):
            continue
        low, high = _number(f.get("low")), _number(f.get("high"))
        if _categorical(f) or low is None or high is None:
            raise ValueError(f"Process variable {name}: enter a number for both its low and its high value.")
        if not low < high:
            raise ValueError(f"Process variable {name}: the low value must be below the high value.")
        process.append(Factor(name=name, low=low, high=high, units=str(f.get("units", ""))))
    return process


def _components(spec: dict) -> list[Factor]:
    """Build and check a mixture's components: each a proportion between its lower and upper bounds.

    A component's low and high are its lower and upper proportions, 0 and 1 when left blank (the
    page sends a blank box as null). A proportion lies between 0 and 1, so a factor with a range
    beyond them is a process variable, which one design takes (:data:`BLEND_PROCESS`), where the
    reader marks it as one; a mixture takes no categorical factor. The lower proportions must sum to
    less than 1, and the upper ones to more than 1, or no blend meets them, or only one. The design
    type decides how many components there may be, and whether they may have bounds (see
    :func:`_check_bounds`).
    """
    design_type = spec["design_type"]
    raw = spec.get("factors") or []
    components = [
        _component(spec, f, name) for f, name in zip(raw, _factor_names(raw), strict=True) if not _is_process(spec, f)
    ]
    _check_component_count(spec, len(components), len(raw) - len(components))
    lows, highs = sum(c.low for c in components), sum(c.high for c in components)  # type: ignore[misc]
    if lows > 1 - PROPORTION_TOLERANCE:
        raise ValueError(
            f"The lower proportions sum to {lows:.4g}, and must sum to less than 1: above 1 no blend gives every "
            "component its lower proportion, and at 1 only one blend does. Lower some of them."
        )
    if highs < 1 + PROPORTION_TOLERANCE:
        raise ValueError(
            f"The upper proportions sum to {highs:.4g}, and must sum to more than 1: below 1 no blend of the "
            "components reaches 1, and at 1 only one does. Raise some of them."
        )
    if not _with_process(spec):  # an optimal design takes components with bounds and without
        _check_bounds(design_type, components, limited=bool(spec.get("constraints")))
    return components


def _component(spec: dict, f: dict, name: str) -> Factor:
    """Build and check one component of a mixture, from the factor the page holds: a proportion with its bounds."""
    if _categorical(f) or (_label(f.get("low")) is not None and _label(f.get("high")) is not None):
        raise ValueError(
            f"A mixture's factors are its components, each a proportion, and {name} is categorical: remove it, "
            "or choose a design for factors with ranges."
        )
    low, high = _proportion(f.get("low"), 0.0), _proportion(f.get("high"), 1.0)
    if low is None or high is None:
        raise ValueError(
            f"Component {name}: enter its lower and upper proportions as numbers, or leave them blank for 0 and 1."
        )
    if low < -PROPORTION_TOLERANCE or high > 1 + PROPORTION_TOLERANCE:
        way = (
            f"If {name} is no part of the blend, mark it as a process variable."
            if _with_process(spec)
            else f"For a process variable, such as a temperature, choose the design "
            f"{MIXTURES[BLEND_PROCESS]['label']!r} and mark {name} as one."
        )
        raise ValueError(
            f"Factor {name} runs from {low:g} to {high:g}, which is no proportion: each component of a mixture "
            f"lies between 0 and 1, so 20% is entered as 0.2. {way}"
        )
    if not low < high:
        raise ValueError(f"Component {name}: its lower proportion must be below its upper proportion.")
    return Factor(name=name, type="mixture", low=max(low, 0.0), high=min(high, 1.0), units=str(f.get("units", "")))


def _check_component_count(spec: dict, q: int, m: int) -> None:
    """Refuse a mixture of too few or too many components, or one with process variables and none marked."""
    info = MIXTURES[spec["design_type"]]
    if not _with_process(spec):
        if not info["min_factors"] <= q <= info["max_factors"]:
            raise ValueError(
                f"The {info['label']} design takes {info['min_factors']} to {info['max_factors']} components on "
                f"this page; you have {q}."
            )
        return
    if q < MIN_COMPONENTS or not m or q + m > info["max_factors"]:
        raise ValueError(
            f"The {info['label']} design takes {MIN_COMPONENTS} components or more and 1 process variable or "
            f"more, {info['max_factors']} factors at most; you have {q} component{'s' if q != 1 else ''} and "
            f"{m} process variable{'s' if m != 1 else ''}."
        )


def _proportion(value: object, blank: float) -> float | None:
    """Read a component's bound: ``blank`` for a blank box, the number typed, or None for anything else."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return blank
    return _number(value)


def _check_bounds(design_type: str, components: list[Factor], *, limited: bool = False) -> None:
    """Refuse bounds the design type cannot take: extreme vertices need one, or a limit, the simplex designs none."""
    bounded = [
        c.name
        for c in components
        if c.low > PROPORTION_TOLERANCE or c.high < 1 - PROPORTION_TOLERANCE  # type: ignore[operator]
    ]
    if design_type == "extreme_vertices" and not bounded and not limited:
        raise ValueError(
            "Extreme vertices are for a mixture with bounds: give a component a lower or upper proportion, or a "
            "limit, or choose the simplex lattice or simplex centroid."
        )
    if design_type != "extreme_vertices" and bounded:
        verb = "has" if len(bounded) == 1 else "have"
        raise ValueError(
            f"The {MIXTURES[design_type]['label']} design covers every blend, each component from 0 to 1, and "
            f"{_listed(bounded)} {verb} bounds: choose extreme vertices for a mixture with bounds."
        )


def _process_model(model: object) -> tuple[str, str] | None:
    """Split the model of a mixture with process variables into its blending model and how the process enters.

    The model is written as the library takes it, ``scheffe_quadratic * main_effects``: a blending model, then
    ``*`` (crossed) or ``+`` (added), then the process variables' main effects. None for any other text.
    """
    parts = str(model).split()
    if len(parts) != 3 or parts[0] not in VERTICES_MODELS or parts[2] != "main_effects":
        return None
    enters = next((name for name, sign in PROCESS_MODELS.items() if sign == parts[1]), None)
    return (parts[0], enters) if enters else None


def _mixture_model(model: object, spec: dict | None = None) -> str:
    """Read the model a mixture is analyzed with: one of :data:`MIXTURE_MODELS`.

    A mixture with process variables (``spec`` says so) is analyzed with the model its design was made for,
    written as the library takes it (see :func:`_process_model`).
    """
    if spec is not None and _with_process(spec):
        if _process_model(model) is None:
            raise ValueError(
                "A mixture with process variables is analyzed with the linear or quadratic blending model, its "
                f"process variables crossed with it or added to it, not {model!r}."
            )
        return str(model)
    if model not in MIXTURE_MODELS:
        raise ValueError(
            f"A mixture is analyzed with the linear, quadratic or special cubic blending model, not {model!r}."
        )
    return str(model)


def _default_mixture_model(spec: dict) -> str:
    """Return the model a mixture is analyzed with when none is named: quadratic blending, the process crossed."""
    return f"{MIXTURE_MODELS[1]} * main_effects" if _with_process(spec) else MIXTURE_MODELS[1]


def _mixture_terms(q: int, model: str) -> int:
    """Count a Scheffé model's coefficients in ``q`` components: no intercept, as the proportions sum to 1."""
    return q + math.comb(q, 2) * (model != "scheffe_linear") + math.comb(q, 3) * (model == "scheffe_special_cubic")


# --------------------------------------------------------------------------- limits on the settings
#: What a reader may type or paste in a limit for an operator, and the operator a limit is written with: the
#: signs for at most, at least and not equal, the minus sign and the en dash, the multiplication sign and the
#: middle dot, the division sign, and ^ for a power, as a spreadsheet writes it.
_SYMBOLS = str.maketrans(
    {
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
        "\u2212": "-",
        "\u2013": "-",
        "\u00d7": "*",
        "\u00b7": "*",
        "\u00f7": "/",
        "^": "**",
    }
)

#: A number written against a name, as in 2T or 2 T for two times T.
_UNWRITTEN_PRODUCT = re.compile(r"(?<![\w.])(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*([A-Za-z_]\w*)")

#: An equals sign on its own, or a comparison written backwards, as =< or =>.
_EQUALS = re.compile(r"=<|=>|(?<![<>=!])=(?!=)")
# Two factors set to a total, "Zinc + Binder = 100": what a reader with the two parts of a recipe types.
_TWO_TO_A_TOTAL = re.compile(r"\s*([^\W\d]\w*)\s*\+\s*([^\W\d]\w*)\s*=\s*(\d+\.?\d*)\s*")

#: How each comparison a limit cannot make is written.
_NOT_A_LIMIT = {ast.Eq: "==", ast.NotEq: "!=", ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in"}


def _limit_items(raw: object) -> list[tuple[str, str]]:
    """Read the limits the page sent as ``(text, note)`` pairs, refusing a list this page did not write.

    A note is the reader's own words beside a limit: its spaces are joined into one, as on one line.
    """
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(i, dict) and isinstance(i.get("expression"), str) for i in raw):
        raise ValueError("The page sent limits this page did not write.")
    if len(raw) > MAX_CONSTRAINTS:
        raise ValueError(f"A study can have at most {MAX_CONSTRAINTS} limits on its settings.")
    items = []
    for item in raw:
        note = item.get("note") or ""
        note = " ".join(note.split()) if isinstance(note, str) else None
        if note is None or len(note) > NOTE_LENGTH or any(unicodedata.category(ch) == "Cc" for ch in note):
            raise ValueError(f"A limit's note is at most {NOTE_LENGTH} characters, on one line.")
        items.append((item["expression"].strip().translate(_SYMBOLS), note))
    return items


def _read_limit(text: str, factors: list[Factor]) -> tuple[str, list[str]]:
    """Return a limit's canonical text and the factors it names, in the factors' order; refuse it saying what to change.

    The text is parsed and checked as the library parses it, and never evaluated. The canonical
    text is the library's (``ast.unparse``), so a limit written in two ways is stored one way.
    """
    numeric = [f.name for f in factors if f.type != "categorical"]
    if not text:
        raise ValueError(f"Write each limit as an inequality of your factors, such as {_example(numeric)}.")
    _short_enough(text)
    tree, hint = _parsed(text)
    if hint:
        raise ValueError(f"The limit {text!r} cannot be read: {hint}")
    if _names_a_level(tree, factors):
        return _read_rule(text, tree, factors)
    _one_comparison(text, tree, numeric)
    named = _factors_named(text, tree, factors)
    try:
        parse_constraint(text, set(numeric))
    except ValueError as exc:
        found = re.fullmatch(r"Unsupported syntax in constraint: (.+)\.", str(exc), re.DOTALL)
        raise ValueError(
            f"The limit {text!r} cannot use {found[1] if found else exc}: a limit is written with numbers, your "
            f"factors, + - * / ** and the functions {_listed(list(LIMIT_FUNCTIONS))}."
        ) from exc
    # The library's canonical text, with each factor written as it is named: the parsed text holds a name's NFKC
    # form, the plain T of a full-width one (#808).
    canonical = rename_factors(text, {name: name for name in named})
    _short_enough(canonical)
    return canonical, [name for name in numeric if name in named]


#: The comparison that holds when a rule's own does not: ``not (K == 'B' and T > 170)`` is "at B, T <= 170".
_OTHERWISE: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
}


def _names_a_level(tree: ast.AST | None, factors: list[Factor]) -> bool:
    """Say whether a parsed limit names a categorical factor: such a limit holds at some of its levels only."""
    labelled = {f.name for f in factors if f.type == "categorical"}
    return tree is not None and any(isinstance(node, ast.Name) and node.id in labelled for node in ast.walk(tree))


def _rule_parts(tree: ast.AST | None, factors: list[Factor]) -> tuple[dict[str, str], str | None] | None:
    """Read a limit for some levels: the levels it is for, and the limit on the numeric factors that holds there.

    The page reads one form, ``not (K == 'B' and T > 170)``: any number of levels, each of a factor of
    its own, and at most one inequality. It says "at catalyst B, T is at most 170"; without the
    inequality, ``not (K == 'B' and S == 'X')``, it says that the two levels are never run together.
    None for any other form.
    """
    # shortcut: one form of the rules the library reads (experiments/_rules.py), upgrade when a reader needs "or".
    labelled = {f.name: [str(level) for level in f.levels or []] for f in factors if f.type == "categorical"}
    if not (isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.Not)):
        return None
    inner = tree.operand
    parts = inner.values if isinstance(inner, ast.BoolOp) and isinstance(inner.op, ast.And) else [inner]
    when: dict[str, str] = {}
    holds: str | None = None
    for part in parts:
        if not (isinstance(part, ast.Compare) and len(part.ops) == 1):
            return None
        left, op, right = part.left, part.ops[0], part.comparators[0]
        if isinstance(left, ast.Name) and left.id in labelled:
            if not (isinstance(op, ast.Eq) and isinstance(right, ast.Constant)) or left.id in when:
                return None
            when[left.id] = str(right.value)
        elif type(op) in _OTHERWISE and holds is None:
            holds = ast.unparse(ast.Compare(left=left, ops=[_OTHERWISE[type(op)]()], comparators=[right]))
        else:
            return None
    return (when, holds) if when and (holds is not None or len(when) > 1) else None


def _read_rule(text: str, tree: ast.expr | None, factors: list[Factor]) -> tuple[str, list[str]]:
    """Return the canonical text of a limit for some levels and the numeric factors it names; refuse it otherwise."""
    numeric = [f.name for f in factors if f.type != "categorical"]
    labelled = [f for f in factors if f.type == "categorical"]
    parts = _rule_parts(tree, factors)
    if parts is None:
        name = next(f.name for f in labelled if _names_a_level(tree, [f]))
        level = str((next(f for f in labelled if f.name == name).levels or ["B"])[-1])
        example = f"not ({name} == {level!r} and {_example(numeric).replace('<=', '>')})"
        raise ValueError(
            f"The limit {text!r} names {name}, which is categorical: write a limit for one of its levels as "
            f"{example}, which keeps the settings where that does not hold."
        )
    when, holds = parts
    if holds is not None:  # the inequality is checked as any limit is, in the numeric factors
        _read_limit(holds, [f for f in factors if f.type != "categorical"])
    for name, level in when.items():
        levels = [str(one) for one in next(f for f in labelled if f.name == name).levels or []]
        if level not in levels:
            raise ValueError(
                f"The limit {text!r} names the level {level!r}, which {name} does not have: {_listed(levels)}."
            )
    canonical = ast.unparse(tree)  # type: ignore[arg-type]
    _short_enough(canonical)
    _region(factors, [canonical])  # the library reads it too, and refuses what it cannot keep
    named = set(_named(tree))  # type: ignore[arg-type]
    return canonical, [name for name in numeric if name in named]


def _one_comparison(text: str, tree: ast.expr, numeric: list[str]) -> None:
    """Refuse a limit that is not one comparison with <, <=, > or >=, a chain such as ``a <= b <= c`` included."""
    if not isinstance(tree, ast.Compare):
        if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.Or):
            raise ValueError(  # noqa: TRY004 - a refusal, like the rest
                f"The limit {text!r} joins comparisons with or, which a limit cannot: each limit must hold."
            )
        parts = tree.values if isinstance(tree, ast.BoolOp) else tree.elts if isinstance(tree, ast.Tuple) else []
        if len(parts) > 1 and all(isinstance(part, ast.Compare) for part in parts):
            raise ValueError(f"The limit {text!r} holds {len(parts)} comparisons: type each as a limit of its own.")
        raise ValueError(  # noqa: TRY004 - a refusal, like the rest
            f"The limit {text!r} is not an inequality: write it as one, such as {_example(numeric)}."
        )
    if wrong := [_NOT_A_LIMIT[type(op)] for op in tree.ops if type(op) in _NOT_A_LIMIT]:
        raise ValueError(f"The limit {text!r} must compare with <, <=, > or >=, not with {wrong[0]}.")


def _factors_named(text: str, tree: ast.expr, factors: list[Factor]) -> list[str]:
    """Return the factors a limit uses, by their names, refusing a function, a factor or a name it cannot use.

    The parsed limit holds each name in its NFKC form, so a name is matched through that form (#808).
    """
    names = [f.name for f in factors]
    numeric = [f.name for f in factors if f.type != "categorical"]
    lookup = factor_lookup(names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in LIMIT_FUNCTIONS):
            raise ValueError(
                f"The limit {text!r} uses {ast.unparse(node.func)}, which a limit cannot: the functions it can use "
                f"are {_listed(list(LIMIT_FUNCTIONS))}."
            )
    named = [lookup.get(name, name) for name in _named(tree)]
    kind = "components" if all(f.type == "mixture" for f in factors) else "factors"
    for name in named:
        if name not in numeric:
            raise ValueError(f"The limit {text!r} names {name}, which is not one of your {kind}: {_listed(names)}.")
    if not named:
        raise ValueError(f"The limit {text!r} names none of your {kind}.")
    return named


def _short_enough(text: str) -> None:
    """Refuse a limit longer than the library reads: as typed, and as the page writes it out."""
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"The limit {text[:24] + '...'!r} is longer than {MAX_EXPRESSION_LENGTH} characters.")


def _parsed(text: str) -> tuple[ast.expr | None, str | None]:
    """Parse a limit's text: return its expression, or None and what to change for Python to read it."""
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError) as err:  # ValueError: a null byte, before Python 3.12
        return None, _misread(text, err)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Constant):  # 2(T + P), for 2 times (T + P)
            number, inner = ast.unparse(node.func), ", ".join(ast.unparse(a) for a in node.args)
            return None, f"write {number}*({inner}) for {number} times ({inner})."
    if isinstance(tree, ast.Tuple) and re.search(r"\d,\d", text):
        return None, "write a decimal number with a point, as in 0.5, not 0,5."
    return tree, None


def _misread(text: str, error: Exception) -> str:
    """Say what to change in a limit Python cannot read, for the slips a reader makes most."""
    if found := _UNWRITTEN_PRODUCT.search(text):
        return f"write {found[1]}*{found[2]} for {found[1]} times {found[2]}."
    if found := _EQUALS.search(text):
        return "write <= for at most, and >= for at least." + (_adds_up(text) if found[0] == "=" else "")
    message = str(getattr(error, "msg", error))
    return (
        "check it for a missing number, factor or bracket." if message.startswith("invalid syntax") else f"{message}."
    )


def _adds_up(text: str) -> str:
    """Say what to do with factors that add up to a total, which is what an equality with a sum says; else ""."""
    if found := _TWO_TO_A_TOTAL.fullmatch(text):
        first, second, total = found.groups()
        return (
            f" {first} and {second} add up to {total}, so they are one factor: leave {second} out, as it is "
            f"{total} minus {first}."
        )
    if "+" not in text.partition("=")[0]:
        return ""
    return (
        " Factors that add up to a total are the parts of a mixture: choose a mixture design, or leave one out, as "
        "it is the total minus the others."
    )


def _named(tree: ast.AST) -> list[str]:
    """Return the names a parsed limit uses for factors, every name but a function's, in the order they are written."""
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    found = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in called]
    return list(dict.fromkeys(node.id for node in sorted(found, key=lambda node: node.col_offset)))


def _example(numeric: list[str]) -> str:
    """Write an example limit in the reader's own factors, as a refusal shows it."""
    if len(numeric) == 1:
        return f"2*{numeric[0]} <= 10"
    first, second = numeric[:2] if numeric else ("A", "B")
    return f"2*{first} + {second} <= 10"


def _checked_possible(raw: object, factors: list[Factor]) -> dict[str, list[float | None]]:
    """Read each numeric factor's possible range: the lowest and highest settings the process can take, either blank.

    A pressure cannot go below zero, nor a fraction past 1. The path of steepest ascent stops before a run past
    them, a study's next ranges stay inside them, and Learn adds no run outside them. ``raw`` maps a factor's name
    to its lowest and highest possible settings, in its own units; the study's range lies inside them. None, or no
    bound at all, is no possible range.
    """
    if raw is None or raw == {}:
        return {}
    numeric = {f.name: f for f in factors if f.type != "categorical"}
    if not isinstance(raw, dict) or len(raw) > len(numeric):
        raise ValueError("The page sent possible ranges this page did not write.")
    checked: dict[str, list[float | None]] = {}
    for name, bounds in raw.items():
        f = numeric.get(name)
        if f is None or not isinstance(bounds, list) or len(bounds) != 2:  # a lowest and a highest
            raise ValueError(f"Only a numeric factor of the study has a possible range, and {str(name)[:40]} is none.")
        lowest, highest = (None if b is None else _number(b) for b in bounds)
        if any(b is not None and value is None for b, value in zip(bounds, (lowest, highest), strict=True)):
            raise ValueError(f"Factor {name}: its lowest and highest possible settings are numbers, or blank.")
        if lowest is not None and lowest > f.low:
            raise ValueError(f"Factor {name}: its range starts at {f.low:g}, below its lowest possible setting.")
        if highest is not None and highest < f.high:
            raise ValueError(f"Factor {name}: its range ends at {f.high:g}, above its highest possible setting.")
        if lowest is not None or highest is not None:
            checked[name] = [lowest, highest]
    return checked


def _impossible(spec: dict, runs: pd.DataFrame) -> dict[str, list[int]]:
    """Name the factors some runs, in their own units, set past their possible range, with those runs' positions."""
    past: dict[str, list[int]] = {}
    for name, (lowest, highest) in (spec.get("possible") or {}).items():
        values = pd.to_numeric(runs[name], errors="coerce").to_numpy(dtype=float)
        tolerance = 1e-9 * max(1.0, *(abs(b) for b in (lowest, highest) if b is not None))
        below = values < lowest - tolerance if lowest is not None else np.zeros(len(values), dtype=bool)
        above = values > highest + tolerance if highest is not None else np.zeros(len(values), dtype=bool)
        if outside := np.flatnonzero(below | above).tolist():
            past[name] = outside
    return past


def _checked_constraints(raw: object, factors: list[Factor]) -> list[dict[str, Any]]:
    """Check the limits a specification carries, and return them as a study stores them.

    Each limit is its canonical text (see :func:`_read_limit`), its ``type``, which is worked out
    here and never read, and the reader's ``note`` when there is one, which is shown and never
    read either. A specification without limits stores none, so it stays as it was before the
    page had them.
    """
    limits = [(_read_limit(text, factors)[0], note) for text, note in _limit_items(raw)]
    if any(f.type == "mixture" for f in factors):
        if limits:  # the library refuses a limit not straight in the proportions, saying why
            DesignRegion(factors, [text for text, _ in limits])
        curved: set[int] = set()
    else:
        curved = _curved_limits(factors, [text for text, _ in limits])
    return [
        {"expression": text, "type": "nonlinear" if i in curved else "linear", **({"note": note} if note else {})}
        for i, (text, note) in enumerate(limits)
    ]


def _for_levels(expression: str, factors: list[Factor]) -> tuple[dict[str, str], str | None] | None:
    """Return the levels a stored limit is for and the limit that holds there, or None for a limit of every level."""
    tree = ast.parse(expression, mode="eval").body
    return _rule_parts(tree, factors) if _names_a_level(tree, factors) else None


def _curved_limits(factors: list[Factor], expressions: list[str]) -> set[int]:
    """Return which limits are curved, by their place: a limit for some levels by the inequality it holds there."""
    numeric = [f for f in factors if f.type != "categorical"]
    plain = {i: text for i, text in enumerate(expressions) if _for_levels(text, factors) is None}
    curved = (
        {list(plain)[j] for j in DesignRegion(numeric, list(plain.values())).curved_constraints()} if plain else set()
    )
    for i, text in enumerate(expressions):
        parts = _for_levels(text, factors)
        if parts and parts[1] is not None and DesignRegion(numeric, [parts[1]]).curved_constraints():
            curved.add(i)
    return curved


def _region(factors: list[Factor], expressions: list[str]) -> DesignRegion:
    """Return the region of settings that meets every limit.

    It is over the numeric factors, as every limit is that names them alone. With a limit for some
    levels of a categorical factor it is over all the factors, and holds a region of the numeric
    factors for each combination of levels the limits allow: :func:`_at` gives the one at given levels.
    """
    if any(_for_levels(text, factors) is not None for text in expressions):
        try:
            return DesignRegion(factors, expressions)
        except ValueError as exc:
            raise ValueError(f"The limits cannot be kept together: {exc}") from exc
    return DesignRegion([f for f in factors if f.type != "categorical"], expressions)


class StepToTakeError(ValueError):
    """A refusal that says what the reader does next, where nothing failed: the page says it in ochre, not in red."""


class _NotAllowedError(ValueError):
    """The limits never run these levels together."""


def _limited_levels(region: DesignRegion | None) -> set[str]:
    """Name the categorical factors the limits name: a search tries their levels, in the model or not."""
    return set() if region is None or region.rules is None else set(region.rules.factors)


def _region_at(region: DesignRegion | None, spec: dict, levels: dict[str, float]) -> DesignRegion | None:
    """Return the region of the numeric factors at coded levels of the categorical factors.

    ``levels`` holds each searched factor's level by its code, -1 to +1 over its levels in their order.
    A factor the limits name that is not among them takes the first level they allow beside the others.
    Raises :class:`_NotAllowedError` when the limits never run those levels together.
    """
    if region is None or region.rules is None:
        return region
    return region.given(**_labels_at(region, spec, levels))


def _labels_at(region: DesignRegion | None, spec: dict, levels: dict[str, float]) -> dict[str, str]:
    """Return the level, by its label, of each categorical factor the limits name, at coded levels (see above)."""
    if region is None or region.rules is None:
        return {}
    labels = {}
    for f in spec["factors"]:
        if _categorical(f) and f["name"] in levels:
            names = _levels_of(f)
            labels[f["name"]] = str(names[round((levels[f["name"]] + 1) / 2 * (len(names) - 1))])
    for allowed in region.allowed_combinations().drop(columns="limits").astype(str).to_dict("records"):
        if all(labels.get(name, level) == level for name, level in allowed.items()):
            return allowed
    raise _NotAllowedError(str(labels))


def _feasible(region: DesignRegion, coded: np.ndarray, labels: Any = None) -> np.ndarray:  # noqa: ANN401 - a frame or a mapping
    """Say which coded settings meet every limit; ``labels`` holds each one's level of the categorical factors."""
    if region.rules is None:
        return region.feasible(coded)
    return region.feasible(coded, labels={name: list(labels[name]) for name in region.rules.factors})


# --------------------------------------------------------------------------- public API
def _release() -> str | None:
    """Name the process-improve release the page runs, or None when it is not installed as a package."""
    try:
        return version("process-improve")
    except PackageNotFoundError:
        return None


#: The packages whose releases decide an analysis's numbers, which a study's report names beside process-improve.
RUNTIME_PACKAGES = ("numpy", "pandas", "scipy", "statsmodels")


def _runtime() -> dict[str, Any]:
    """Name the Python the page runs, each of :data:`RUNTIME_PACKAGES` installed, and Pyodide's release.

    Pyodide is the one that has already imported its own ``pyodide`` package, so outside a browser it is None.
    """
    packages = {}
    for name in RUNTIME_PACKAGES:
        with contextlib.suppress(PackageNotFoundError):
            packages[name] = version(name)
    pyodide = sys.modules.get("pyodide")
    return {"python": platform.python_version(), "packages": packages, "pyodide": getattr(pyodide, "__version__", None)}


def catalogue(_: dict) -> dict:
    """List what the page offers: design types, mixtures, models, CCD axial choices, processes, and the worked example.

    ``version`` is the process-improve release the page runs, which a notebook it writes installs, and ``runtime``
    the Python, packages and Pyodide it runs on (see :func:`_runtime`), which a study's report names.
    """
    scenarios = {key: {"label": s["label"], "hint": s["hint"], "sigma": s["sigma"]} for key, s in SCENARIOS.items()}
    mixture_scenarios = {
        key: {"label": s["label"], "hint": s["hint"], "sigma": s["sigma"]} for key, s in MIXTURE_SCENARIOS.items()
    }
    return {
        "designs": DESIGNS,
        "mixtures": MIXTURES,
        "models": list(MODELS),
        "mixture_models": list(MIXTURE_MODELS),
        "alphas": list(ALPHAS),
        "scenarios": scenarios,
        "mixture_scenarios": mixture_scenarios,
        "demo": DEMO,
        "version": _release(),
        "runtime": _runtime(),
    }


def make_design(spec: dict) -> dict:
    """Generate a design and return its runs, in randomized order and in the factors' own units.

    Each response has an empty column for the reader to fill in. The workbook of the runs is written when the
    reader asks for it (:func:`workbook`), so making a design needs nothing that reads or writes one.
    """
    design_type = spec.get("design_type", "")
    if design_type == GIVEN:
        return _given_design(spec)
    if design_type in MIXTURES:
        return _mixture_design(spec)
    if design_type not in DESIGNS:
        raise ValueError(f"Unknown design type {design_type!r}.")
    factors = _factors(spec)
    _check_factor_count(design_type, len(factors))
    limits = _checked_constraints(spec.get("constraints"), factors)
    possible = _checked_possible(spec.get("possible"), factors)
    expressions = [limit["expression"] for limit in limits]
    region = _region_refusal(factors, _region(factors, expressions), design_type) if limits else None
    _check_categorical(design_type, factors)
    responses = _checked_responses(spec, factors, blank="y")
    described = {**_stored_responses(responses), **_aimed(spec)}

    kwargs = _design_options(spec, design_type)
    if kwargs.get("hard_to_change"):
        _check_hard_to_change(kwargs)
    made, asked = _library_arguments(factors, kwargs, design_type)
    # The limits are passed apart from the options, which hold one design's settings, as the comparison reuses them.
    result = generate_design(made, design_type=design_type, **asked, **({"constraints": expressions} if limits else {}))

    runs = _made_runs(result, factors, design_type, kwargs)
    for response in responses:  # a column for each response's results, in the brief's order
        runs[response["name"]] = np.nan

    stored = {
        "version": SPEC_VERSION,
        "design_type": design_type,
        "factors": [_factor_spec(f) for f in factors],
        "response": responses[0]["name"],
        "model": kwargs.get("model_type") or _designed_model(design_type, result.resolution, made, spec.get("aim")),
        "options": kwargs,
        **described,
        **({"constraints": limits} if limits else {}),
        **({"possible": possible} if possible else {}),
    }
    coded = _coded(runs, stored["factors"])
    facts = _design_facts(result, coded.to_numpy(dtype=float), stored["factors"], kwargs)
    facts["notes"] += _impossible_notes(stored, runs)
    if array := (result.metadata or {}).get("orthogonal_array"):
        facts["notes"].insert(0, _array_sentence(array, stored["model"]))
    if design_type in SPACE_FILLING:
        facts["notes"].insert(0, _spread_sentence(design_type, kwargs["budget"]))
    if region is not None:
        if not _feasible(region, coded[region.names].to_numpy(dtype=float), runs).all():
            raise RuntimeError("The design has a run outside the limits on the settings, which it must not have.")
        facts["notes"].append(INSIDE_LIMITS)
    return {
        "n_runs": len(runs),
        "columns": list(runs.columns),
        "rows": [list(row) for row in runs.itertuples(index=False)],
        "outside_range": _outside_range(runs, factors),
        "model": stored["model"],
        "facts": facts,
        "spec": stored,
    }


def _made_runs(result: Any, factors: list[Factor], design_type: str, kwargs: dict[str, Any]) -> pd.DataFrame:  # noqa: ANN401
    """Lay out the runs the library made as the run sheet lists them, before the responses' columns.

    The library returns the runs already randomized, and ``run_order[i]`` is the standard-order
    position of its i-th run: the sheet keeps the rows as they come, under their "Std order" and
    "Run order", with their block first when they come in blocks. A space-filling design's settings
    are rounded to what can be set (:func:`_round_spread`). A categorical factor's settings are its
    labels, as the reader typed them: the library reads labels such as 1 and 2 as numbers.
    """
    names = [f.name for f in factors]
    runs = pd.DataFrame(result.design_actual[names].to_numpy(), columns=names)
    for f in factors:
        if f.type == "categorical":
            levels = [str(v) for v in f.levels or []]
            runs[f.name] = [levels[i] for i in _level_indices(runs, {"name": f.name, "levels": levels})]
    if BLOCK in result.design_actual.columns:  # the runs are listed block by block
        runs.insert(0, BLOCK, result.design_actual[BLOCK].to_numpy())
    if "WholePlot" in result.design_actual.columns:  # and whole plot by whole plot, in the order the library gives
        runs.insert(0, WHOLE_PLOT, result.design_actual["WholePlot"].to_numpy())
    if design_type in SPACE_FILLING:
        _round_spread(runs, factors, kwargs["budget"])
    runs.insert(0, "Run order", range(1, len(runs) + 1))
    runs.insert(0, "Std order", result.run_order)
    return runs


#: What a design made with limits on the settings says of its runs. It names no factor, so a renaming keeps it.
INSIDE_LIMITS = "Every run is inside your limits on the settings."


def _given_design(spec: dict) -> dict:
    """Take a design's runs as they are given, in the factors' own units and in the order given.

    ``runs`` holds one list per run, a setting for each factor in the order of ``factors``: a number,
    or one of a categorical factor's two labels. The run sheet keeps the runs in that order. The
    design's model is the largest of :data:`MODELS` its runs estimate in full. With limits on the
    settings, the runs stay as they are, and the design's notes say which of them the limits rule out.
    """
    factors = _factors(spec)
    low, high = GIVEN_INFO["min_factors"], GIVEN_INFO["max_factors"]
    if not low <= len(factors) <= high:
        raise ValueError(f"Runs as given take {low} to {high} factors on this page; you have {len(factors)}.")
    names = [f.name for f in factors]
    rows = spec.get("runs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The runs as given are not there: choose a design to make, or open the runs again.")
    if len(rows) > MAX_GIVEN_RUNS:
        raise ValueError(f"Runs as given hold at most {MAX_GIVEN_RUNS} runs; these are {len(rows)}.")
    if bad := next((i for i, row in enumerate(rows, 1) if not isinstance(row, list) or len(row) != len(names)), None):
        raise ValueError(f"Run {bad} does not give one setting for each of the {len(names)} factors.")
    runs = _given_settings(rows, factors)
    responses = _checked_responses(spec, factors, blank="y")
    limits = _checked_constraints(spec.get("constraints"), factors)
    possible = _checked_possible(spec.get("possible"), factors)
    blocks = _given_blocks(spec.get("blocks"), len(rows))
    plots, plot_kinds = _given_plots(spec, runs, blocks)
    stored: dict[str, Any] = {
        "version": SPEC_VERSION,
        "design_type": GIVEN,
        "factors": [_factor_spec(f) for f in factors],
        "response": responses[0]["name"],
        "options": {
            **({"n_blocks": len(set(blocks))} if blocks else {}),
            **({"random_state": int(spec["random_state"])} if "random_state" in spec else {}),
            **({ORDER_UNKNOWN: True} if spec.get(ORDER_UNKNOWN) is True else {}),
            **plot_kinds,
        },
        **_stored_responses(responses),
        **_aimed(spec),
        **({"constraints": limits} if limits else {}),
        **({"possible": possible} if possible else {}),
    }
    coded = _coded(runs, stored["factors"]).to_numpy(dtype=float)
    kinds = ["categorical" if f.type == "categorical" else "numeric" for f in factors]
    stored["model"] = _largest_model(coded, kinds, blocks)
    for heading, labels in reversed(plots.items()):
        runs.insert(0, heading, labels)
    if blocks:
        runs.insert(0, BLOCK, blocks)
    runs.insert(0, "Run order", range(1, len(runs) + 1))
    runs.insert(0, "Std order", range(1, len(runs) + 1))
    for response in responses:
        runs[response["name"]] = np.nan
    several = [f["name"] for f in stored["factors"] if _several(f)]
    groups = _aliased_groups(coded, names, several)
    said = (
        _levels_sentence(stored["factors"][0], coded[:, 0], given=True)
        if len(names) == 1
        else _aliasing_sentence(coded, names, several)
    )
    relation, words = _relation_of_runs(coded, names) if len(names) > 1 else ([], 0)
    notes = [
        UNKNOWN_ORDER_NOTE if ORDER_UNKNOWN in stored["options"] else GIVEN_NOTE,
        *([_relation_sentence(relation, words)] if relation else []),
        said,
        *([_blocks_sentence(coded, blocks, stored)] if blocks else []),
        *(
            [_plots_sentence(plot_kinds, {heading: len(set(labels)) for heading, labels in plots.items()})]
            if plots
            else []
        ),
    ]
    if limits:
        notes.append(_given_limits_sentence(factors, limits, coded))
    facts = {
        "resolution": min(w.lstrip("-").count("·") + 1 for w in relation) if relation else None,
        "generators": [],
        "defining_relation": [f"I = {w}" for w in relation] if len(relation) == words else [],
        "aliases": groups,
        "center_runs": int(np.all(np.abs(coded) < ALIAS_TOLERANCE, axis=1).sum()),
        "notes": notes,
    }
    return {
        "n_runs": len(runs),
        "columns": list(runs.columns),
        "rows": [list(row) for row in runs.itertuples(index=False)],
        "outside_range": _outside_range(runs, factors),
        "model": stored["model"],
        "facts": facts,
        "spec": stored,
    }


def _given_settings(rows: list[list], factors: list[Factor]) -> pd.DataFrame:
    """Read the runs as given, a setting per factor: each numeric factor's a number, a categorical one's a label.

    A categorical factor's setting is written as its level's label, so a level 2 given as the number
    2.0, as a spreadsheet reads it, is the label 2. A setting at none of its levels is refused.
    """
    runs = pd.DataFrame(rows, columns=[f.name for f in factors], dtype=object)
    for f in factors:
        if f.type == "categorical":
            levels = [str(v) for v in f.levels or []]
            runs[f.name] = [levels[i] for i in _level_indices(runs, {"name": f.name, "levels": levels})]
            continue
        values = [_number(v) for v in runs[f.name]]
        if None in values:
            raise ValueError(f"Factor {f.name}: each run's setting must be a number.")
        runs[f.name] = values
    return runs


def _given_limits_sentence(factors: list[Factor], limits: list[dict], coded: np.ndarray) -> str:
    """Say which runs as given, coded, the limits on the settings rule out, or that every run meets them.

    The limits alone are checked: a given run may lie beyond a factor's range, as an axial run does, and still
    meet them.
    """
    names = [f.name for f in factors]
    region = _region(factors, [limit["expression"] for limit in limits])
    points = coded[:, [names.index(name) for name in region.names]]
    if region.rules is None:
        meets = np.all([g(points) <= LIMIT_TOLERANCE for g in region.inequalities], axis=0)
    else:  # a limit for some levels: each run is judged in the region at its own levels
        allowed = region.allowed_combinations().drop(columns="limits").astype(str).to_dict("records")
        meets = np.zeros(len(points), dtype=bool)
        for i, point in enumerate(points):
            levels = {}
            for name in region.rules.factors:
                labels = [str(level) for level in next(f for f in factors if f.name == name).levels or []]
                levels[name] = labels[round((coded[i, names.index(name)] + 1) / 2 * (len(labels) - 1))]
            here = region.given(**levels).inequalities if levels in allowed else None
            meets[i] = here is not None and all(g(point[None, :])[0] <= LIMIT_TOLERANCE for g in here)
    outside = np.flatnonzero(~meets).tolist()
    return _outside_limits_sentence(outside) if outside else INSIDE_LIMITS


def _blocks_sentence(coded: np.ndarray, blocks: list, spec: dict) -> str:
    """Say how a design's runs, coded, fall into their blocks, and which terms of its model the blocks confound."""
    names = [f["name"] for f in spec["factors"]]
    categorical = _categorical_names(spec)
    frame = pd.DataFrame(coded, columns=names).assign(**{BLOCK: list(blocks)})
    terms = _model_terms(spec["model"], names, categorical)
    sizes = pd.Series(list(blocks)).value_counts().sort_index().tolist()
    confounded = [_pretty(t) for t in _confounded_with_blocks(frame, terms, categorical)]
    in_turn = len(list(itertools.groupby(blocks))) == len(sizes)
    return _blocking_sentence(sizes, confounded, in_turn=in_turn)


def _given_blocks(raw: object, n_runs: int) -> list[int]:
    """Read the block of each run as given, a whole number from 1 per run; none (an empty list) for runs in no blocks.

    Runs taken as they are given can come in blocks: a study Learn added runs to holds its later runs as a
    block of their own, and keeps them when its runs are made again. One block is no blocking.
    """
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) != n_runs:
        raise ValueError("The runs as given need one block for each run, or none at all.")
    blocks = [_number(b) for b in raw]
    if not all(b is not None and b >= 1 and b == int(b) for b in blocks):
        raise ValueError("Each run's block must be a whole number from 1.")
    blocks = [int(b) for b in blocks]  # type: ignore[arg-type]
    if len(set(blocks)) > MAX_GIVEN_BLOCKS:
        raise ValueError(f"Runs as given come in at most {MAX_GIVEN_BLOCKS} blocks on this page.")
    if n_runs > 1 and len(set(blocks)) == n_runs:
        raise ValueError(
            "Each run is in a block of its own, so the blocks leave nothing to compare: give the runs in fewer blocks."
        )
    return blocks if len(set(blocks)) > 1 else []


def _given_plots(spec: dict, runs: pd.DataFrame, blocks: list[int]) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Read the runs' plots as given: each column of plots the run sheet gains, by its heading, and the options.

    Whole plots alone make a split-plot design, whose factors set once for each whole plot are ``hard_to_change``.
    Sub-plots inside the whole plots make a split-split-plot design, and plot rows crossed by plot columns a
    strip-plot design: the factors set once for each whole plot or plot row are then ``very_hard_to_change``, those
    set once for each sub-plot or plot column ``hard_to_change``, and ``crossed`` says which of the two it is, as
    ``generate_design`` takes them. A sub-plot is numbered inside its whole plot: sub-plot 1 of two whole plots is
    two sub-plots, and the run sheet numbers them apart. Plots numbered afresh in each block are numbered apart too.
    """
    given = [heading for heading, key in PLOT_KEYS.items() if spec.get(key) is not None]
    if given in ([], [WHOLE_PLOT]):
        plots, hard = _given_whole_plots(spec.get("whole_plots"), runs, blocks)
        return ({WHOLE_PLOT: plots} if plots else {}), ({"hard_to_change": hard} if hard else {})
    if given not in ([WHOLE_PLOT, SUB_PLOT], [PLOT_ROW, PLOT_COLUMN]):
        raise ValueError(
            "Give the runs' whole plots alone, their whole plots and their sub-plots, or their plot rows and their "
            "plot columns."
        )
    outer, inner = (
        _apart_in_blocks(_plot_numbers(spec[PLOT_KEYS[heading]], len(runs), heading.lower()), blocks)
        for heading in given
    )
    crossed = given[0] == PLOT_ROW
    if not crossed:
        inner = _numbered(list(zip(outer, inner, strict=True)))
    for heading, plots in zip(given, (outer, inner), strict=True):
        _check_plots(plots, heading.lower())
    if not crossed and len(set(inner)) == len(set(outer)):
        raise ValueError(
            "Each whole plot holds one sub-plot, so the sub-plots split nothing: give the whole plots alone, or, if "
            "each sub-plot holds several whole plots, give the two columns the other way round."
        )
    if crossed and _inside(inner, outer) and _inside(outer, inner):
        raise ValueError("The plot rows and the plot columns are the same groups: give them as the whole plots alone.")
    if crossed and (_inside(inner, outer) or _inside(outer, inner)):
        raise ValueError(
            "The plot rows and plot columns do not cross: each lies inside one of the other. Give the larger as the "
            "whole plots and the smaller as the sub-plots."
        )
    very = _set_once(runs, outer)
    hard = [name for name in _set_once(runs, inner) if name not in very]
    outer_word, inner_word = (heading.lower() for heading in given)
    if not very:
        raise ValueError(
            f"No factor keeps one setting inside every {outer_word}, so these groups are not {outer_word}s: a factor "
            "that is very hard to change is set once for each of them."
        )
    if not hard:
        inside = "" if crossed else " and changes between the sub-plots of a whole plot"
        raise ValueError(
            f"No factor keeps one setting inside every {inner_word}{inside}, so these groups are not {inner_word}s: "
            "a factor that is hard to change is set once for each of them."
        )
    return dict(zip(given, (outer, inner), strict=True)), {
        "very_hard_to_change": very,
        "hard_to_change": hard,
        "crossed": crossed,
    }


def _given_whole_plots(raw: object, runs: pd.DataFrame, blocks: list[int]) -> tuple[list[int], list[str]]:
    """Read the whole plot of each run as given, and find the factors that are hard to change; none without.

    A whole plot is a group of runs made at one setting of the factors that are hard to change, a batch of pulp
    split into samples for the temperatures: those factors are the ones that keep one setting inside every
    whole plot. A whole plot lies inside one block, and the plots must group the runs, neither one run apiece
    nor all in one: whole plots numbered afresh in each block are numbered apart.
    """
    if raw is None:
        return [], []
    plots = _apart_in_blocks(_plot_numbers(raw, len(runs), "whole plot"), blocks)
    _check_plots(plots, "whole plot")
    hard = _set_once(runs, plots)
    if not hard:
        raise ValueError(
            "No factor keeps one setting inside every whole plot, so these groups are not whole plots: a factor "
            "that is hard to change is set once for each of them."
        )
    return plots, hard


def _plot_numbers(raw: object, n_runs: int, word: str) -> list[int]:
    """Read each run's plot of one kind as given: a whole number from 1 for every run."""
    if not isinstance(raw, list) or len(raw) != n_runs:
        raise ValueError(f"The runs as given need one {word} for each run, or none at all.")
    plots = [_number(p) for p in raw]
    if not all(p is not None and p >= 1 and p == int(p) for p in plots):
        raise ValueError(f"Each run's {word} must be a whole number from 1.")
    return [int(p) for p in plots]  # type: ignore[arg-type]


def _apart_in_blocks(plots: list[int], blocks: list[int]) -> list[int]:
    """Give each block its own plot numbers when a plot's number comes again in another block, else keep them.

    A plot is a group of runs inside one block, so a number found in two blocks is two plots: books number the
    whole plots afresh in each block (replicate), as they number the sub-plots afresh in each whole plot.
    """
    if not blocks or _inside(plots, blocks):
        return plots
    return _numbered(list(zip(blocks, plots, strict=True)))


def _check_plots(plots: list[int], word: str) -> None:
    """Refuse plots that do not group the runs: neither one run apiece nor all in one."""
    if not 1 < len(set(plots)) < len(plots):
        raise ValueError(f"The {word}s must group the runs: two or more of them, and fewer than one for each run.")


def _inside(inner: list[int], outer: list[int]) -> bool:
    """Say whether every group of ``inner`` lies inside one group of ``outer``."""
    return bool(pd.Series(outer).groupby(inner).nunique().max() == 1)


def _set_once(runs: pd.DataFrame, plots: list[int]) -> list[str]:
    """Return the factors that keep one setting inside every plot, in the factors' order."""
    settled = runs.astype(str).groupby(plots).nunique().max() == 1
    return [name for name in runs.columns if settled[name]]


def _mixture_design(spec: dict) -> dict:
    """Make a mixture design: its runs are blends, in proportions that sum to 1, in randomized order.

    The run sheet lists each component's proportion as it is to be weighed out. The design's
    model is the Scheffé model it supports: linear for a lattice of degree 1, else quadratic, and
    for extreme vertices the model they were built for. Extreme vertices keep to the limits on the
    components (see :func:`_blend_limits`), and the study stores them.
    """
    design_type = spec["design_type"]
    if _with_process(spec):
        _blend_limits(spec, [])
        return _blend_process_design(spec)
    components = _components(spec)
    limits = _blend_limits(spec, components)
    responses = _checked_responses(spec, components, blank="y")
    kwargs = _mixture_options(spec, design_type)
    result = _mixture_runs(components, kwargs, [limit["expression"] for limit in limits])
    names = [c.name for c in components]
    blends = np.array([[_proportion_shown(v) for v in row] for row in result.design_actual[names].to_numpy(float)])
    runs = pd.DataFrame(blends, columns=names)
    runs.insert(0, "Run order", range(1, len(runs) + 1))
    runs.insert(0, "Std order", result.run_order)
    for response in responses:  # a column for each response's results, in the brief's order
        runs[response["name"]] = np.nan
    model_type = kwargs["model_type"]
    stored = {
        "version": SPEC_VERSION,
        "design_type": design_type,
        "factors": [_factor_spec(c) for c in components],
        "response": responses[0]["name"],
        "model": "scheffe_quadratic" if design_type == "simplex_centroid" else model_type,
        "options": kwargs,
        **_stored_responses(responses),
        **_aimed(spec),
        **({"constraints": limits} if limits else {}),
    }
    facts = {
        "resolution": None,
        "generators": [],
        "defining_relation": [],
        "aliases": [],
        "center_runs": 0,
        "notes": _mixture_notes(design_type, blends, result.metadata or {}, kwargs, limited=bool(limits)),
    }
    return {
        "n_runs": len(runs),
        "columns": list(runs.columns),
        "rows": [list(row) for row in runs.itertuples(index=False)],
        "outside_range": [],
        "model": stored["model"],
        "facts": facts,
        "spec": stored,
    }


def _mixture_runs(components: list[Factor], kwargs: dict[str, Any], limits: list[str]) -> DesignResult:
    """Make a mixture design's runs: the library's mixture design chooses its blends for the model, and a face
    dimension names them, in the library's extreme vertices design. Both keep to the limits on the components.
    """
    kept = {"constraints": limits} if limits else {}
    if "face_dimension" not in kwargs:
        result = generate_design(components, design_type=MIXTURE, **kwargs, **kept)
    else:
        try:
            result = generate_design(components, design_type="extreme_vertices", **kwargs, **kept)
        except ValueError as error:
            if "cannot estimate them all" not in str(error):  # the library's words for blends too few for the model
                raise
            raise ValueError(
                f"The blends up to dimension {kwargs['face_dimension']} cannot estimate the "
                f"{MIXTURE_WORDS[kwargs['model_type']]} model in your bounds: choose more blends, or linear blending."
            ) from None
    if len(result.design) > MAX_GIVEN_RUNS:  # a study holds no more: it could not be saved, nor opened again
        raise ValueError(
            f"These blends make {len(result.design)} runs, and a study holds {MAX_GIVEN_RUNS} at most: choose fewer "
            "blends or replicates."
        )
    return result


def _blend_process_model(spec: dict) -> str:
    """Read the model a mixture with process variables is designed for, as the library takes it."""
    blending = spec.get("mixture_model", VERTICES_MODELS[0])
    if blending not in VERTICES_MODELS:
        raise ValueError(
            f"A mixture with process variables is built for the linear or quadratic blending model, not {blending!r}."
        )
    enters = spec.get("process_model", next(iter(PROCESS_MODELS)))
    if enters not in PROCESS_MODELS:
        raise ValueError("The process variables are crossed with the blending model, or added to it.")
    return f"{blending} {PROCESS_MODELS[enters]} main_effects"


def _blend_process_design(spec: dict) -> dict:
    """Make an optimal design for the components of a blend together with process variables.

    Each run is a blend, in proportions that sum to 1, made at a setting of every process variable, in its own
    units. The library chooses the runs that estimate the model best (D-optimal) from the blends the bounds allow
    at the low and high setting of each process variable. The reader gives the number of runs, else it is the
    model's coefficients and :data:`SPARE_RUNS` more.
    """
    factors = _factors(spec)
    responses = _checked_responses(spec, factors, blank="y")
    model = _blend_process_model(spec)
    seed = int(spec.get("random_state", spec.get("random_seed", RUN_ORDER_SEED)))
    names = [f.name for f in factors]
    components = [f.name for f in factors if f.type == "mixture"]
    n_terms = mixture_process_model(components, [n for n in names if n not in components], model).n_parameters
    asked = _number(spec.get("budget")) if spec.get("budget") not in (None, "") else None
    if asked is not None and (asked != int(asked) or not n_terms <= asked <= MAX_BLEND_PROCESS_RUNS):
        raise ValueError(
            f"This model has {n_terms} coefficients, so the design has {n_terms} to {MAX_BLEND_PROCESS_RUNS} runs."
        )
    budget = int(asked) if asked is not None else n_terms + SPARE_RUNS
    result = generate_design(factors, design_type="d_optimal", model_type=model, budget=budget, random_state=seed)
    runs = result.design_actual[names].astype(float)
    for name in components:
        runs[name] = [_proportion_shown(v) for v in runs[name]]
    runs = runs.reset_index(drop=True)
    runs.insert(0, "Run order", range(1, len(runs) + 1))
    runs.insert(0, "Std order", result.run_order)
    for response in responses:  # a column for each response's results, in the brief's order
        runs[response["name"]] = np.nan
    kwargs = {"model_type": model, "budget": budget, "random_state": seed}
    stored = {
        "version": SPEC_VERSION,
        "design_type": BLEND_PROCESS,
        "factors": _factor_specs(spec, factors),
        "response": responses[0]["name"],
        "model": model,
        "options": kwargs,
        **_stored_responses(responses),
        **_aimed(spec),
    }
    blending, enters = _process_model(model)  # type: ignore[misc]
    how = (
        "every blending term changes with each process variable"
        if enters == "crossed"
        else "each process variable shifts the response alike for every blend"
    )
    facts = {
        "resolution": None,
        "generators": [],
        "defining_relation": [],
        "aliases": [],
        "center_runs": 0,
        "notes": [
            "Each run is a blend, whose proportions sum to 1, made at a setting of every process variable.",
            (
                f"The {len(runs)} runs are a D-optimal choice for the {MIXTURE_WORDS[blending]} model with the "
                f"process variables {enters}: {how}. The model has {n_terms} coefficients."
            ),
        ],
    }
    return {
        "n_runs": len(runs),
        "columns": list(runs.columns),
        "rows": [list(row) for row in runs.itertuples(index=False)],
        "outside_range": [],
        "model": model,
        "facts": facts,
        "spec": stored,
    }


def _blend_limits(spec: dict, components: list[Factor]) -> list[dict[str, Any]]:
    """Check the limits on a mixture's components, and return them as a study stores them (see
    :func:`_checked_constraints`).

    A limit is straight in the proportions, such as ``A + B <= 0.6`` or ``A <= 2 * B``. Only extreme
    vertices keep their blends inside limits: the simplex designs cover every blend, and a mixture with
    process variables takes none yet. The limits and the bounds must leave more than one blend.
    """
    if not spec.get("constraints"):
        return []
    if _with_process(spec):
        raise ValueError(
            "Limits on a mixture with process variables are not yet offered on this page: remove the limits."
        )
    limits = _checked_constraints(spec["constraints"], components)
    if limits and spec["design_type"] != "extreme_vertices":
        raise ValueError(
            f"The {MIXTURES[spec['design_type']]['label']} design covers every blend, and cannot keep its blends "
            "inside your limits: choose extreme vertices, or remove the limits."
        )
    _blend_vertices(components, [limit["expression"] for limit in limits], refuse=True)
    return limits


def _blend_vertices(components: list[Factor], limits: list[str], *, refuse: bool = False) -> np.ndarray:
    """Return the corners of the blends the components' bounds and the limits allow, one row each.

    With ``refuse``, no corner, or one, is refused: the limits leave no blend to make, or one only. So are
    corners that leave the blends no room in some direction, as ``A <= 0`` or ``A + B >= 1`` do: no design
    in them estimates every blending term.
    """
    vertices = extreme_vertices(*mixture_inequalities(components, [Constraint(expression=text) for text in limits]))
    if refuse and len(vertices) == 0:
        raise ValueError("No blend in your bounds meets every limit: loosen a limit, or widen a bound.")
    if refuse and len(vertices) == 1:
        raise ValueError("Your bounds and limits leave one blend only: loosen a limit, or widen a bound.")
    if refuse and np.linalg.matrix_rank(vertices[1:] - vertices[0], tol=1e-9) < len(components) - 1:
        held = [f"{c.name} at {vertices[0, i]:g}" for i, c in enumerate(components) if np.ptp(vertices[:, i]) <= 1e-9]
        said = f"hold {', '.join(held)}" if held else "leave the blends no room in one direction"
        raise ValueError(f"Your bounds and limits {said}: loosen a limit, or widen a bound.")
    return vertices


def _blend_region(spec: dict) -> DesignRegion:
    """Return the blends a stored mixture allows: each component between its bounds, inside the study's limits, and
    each process variable of a mixture with them between its low and high.
    """
    factors = [*_components(spec), *_process_factors(spec)]
    return DesignRegion(factors, [limit["expression"] for limit in spec.get("constraints") or []])


def _proportion_shown(value: float) -> float:
    """Round a proportion as the run sheet lists it, to :data:`PROPORTION_DIGITS` significant digits; -0 reads 0."""
    return float(f"{value:.{PROPORTION_DIGITS}g}") + 0.0


def _mixture_options(spec: dict, design_type: str) -> dict[str, Any]:
    """Pick the ``generate_design`` keyword arguments of a mixture design: its seed, its model, its replicates, and
    for extreme vertices the face dimension its blends go up to, when the reader chose one.

    The simplex centroid is the library's design for the special cubic model, which in three or
    four components is every blend of equal parts.
    """
    kwargs: dict[str, Any] = {"random_state": int(spec.get("random_state", spec.get("random_seed", RUN_ORDER_SEED)))}
    if design_type == "simplex_lattice":
        degree = _number(spec.get("lattice_degree", DEFAULT_LATTICE_DEGREE))
        if degree not in LATTICE_DEGREES:
            raise ValueError("A simplex lattice's degree is 1 or 2 on this page.")
        kwargs["model_type"] = LATTICE_DEGREES[int(degree)]  # type: ignore[arg-type]
    elif design_type == "simplex_centroid":
        kwargs["model_type"] = "scheffe_special_cubic"
    else:
        model = spec.get("mixture_model", VERTICES_MODELS[0])
        if model not in VERTICES_MODELS:
            raise ValueError(f"Extreme vertices are built for the linear or quadratic blending model, not {model!r}.")
        kwargs["model_type"] = model
        if spec.get("face_dimension") not in (None, ""):
            kwargs["face_dimension"] = _face_dimension(spec)
    if (replicates := _replicates(spec)) > 1:
        kwargs["n_replicates"] = replicates
    return kwargs


def _face_dimension(spec: dict) -> int:
    """Read the largest dimension of the faces whose centroids an extreme vertices design takes: 0 to ``q - 1``."""
    most = len(spec.get("factors") or []) - 1
    chosen = spec.get("face_dimension")
    dimension = None if isinstance(chosen, bool) else _number(chosen)
    if dimension is None or not dimension.is_integer() or not 0 <= dimension <= most:
        raise ValueError(
            f"With {most + 1} components the faces go up to dimension {most}, whose centroid is the overall centroid: "
            f"choose a whole number from 0, the vertices alone, to {most}, not {spec.get('face_dimension')!r}."
        )
    return int(dimension)


def _face_centroids_note(vertices: int, faces: list[int], q: int, allowed: str) -> str:
    """Say what an extreme vertices design up to a face dimension holds: its vertices, then each dimension's centroids.

    An edge's centroid is its midpoint, and the face of ``q - 1`` dimensions is the whole region, whose centroid is
    the overall centroid.
    """
    parts = [
        f"the midpoints of their {count} edges"
        if dimension == 1
        else "the overall centroid"
        if dimension == q - 1
        else f"the centroids of their {count} {DIMENSION_WORDS[dimension]}-dimensional faces"
        for dimension, count in enumerate(faces, start=1)
    ]
    return (
        f"The {vertices} extreme vertices of the blends {allowed} allow{', with ' + _listed(parts) if parts else ''}."
    )


def _mixture_notes(
    design_type: str, blends: np.ndarray, metadata: dict, kwargs: dict[str, Any], *, limited: bool = False
) -> list[str]:
    """Say what a mixture design's runs are: the kinds of blend, by how many components each holds.

    No note names a component, so a renaming keeps them all. With ``limited``, the study has limits on its blends, and
    the vertices are those of the blends its bounds and limits allow.
    """
    allowed = "your bounds and limits" if limited else "your bounds"
    q = blends.shape[1]
    distinct = np.unique(blends.round(9), axis=0)
    notes = ["Each run is a blend: its proportions sum to 1."]
    if design_type == "simplex_lattice":
        degree = next(d for d, m in LATTICE_DEGREES.items() if m == kwargs["model_type"])
        lattice = distinct[(distinct > PROPORTION_TOLERANCE).sum(axis=1) < q]
        notes.append(
            f"The {{{q}, {degree}}} simplex lattice: {_listed(_blend_kinds(lattice))}. The overall centroid, 1/{q} "
            "of each component, is added to check the fit."
        )
    elif design_type == "simplex_centroid":
        notes.append(f"The simplex centroid: {_listed(_blend_kinds(distinct))}.")
    elif metadata.get("method") == "extreme_vertices":
        vertices = int(metadata.get("n_vertices", 0))
        edges = len(distinct) - vertices - 1
        between = f", the {edges} midpoints of the edges between them" if edges > 0 else ""
        notes.append(f"The {vertices} extreme vertices of the blends {allowed} allow{between}, and their centroid.")
    elif metadata.get("method") == "extreme_vertices_face_centroids_by_dimension":
        notes.append(_face_centroids_note(int(metadata["n_vertices"]), metadata["n_faces_by_dimension"], q, allowed))
    else:
        notes.append(
            f"Your bounds leave {metadata.get('n_vertices')} extreme vertices, more than the model needs: the runs "
            "are a D-optimal choice among those vertices, the midpoints of the edges between them and their centroid."
        )
    replicates = kwargs.get("n_replicates", 1)
    if replicates > 1:
        notes.append(f"Each blend appears {replicates} times, so the repeats estimate the pure error.")
    return notes


def _blend_kinds(blends: np.ndarray) -> list[str]:
    """Name the kinds of blend of equal parts among distinct runs: the pure components, the blends of two, ..."""
    q = blends.shape[1]
    sizes = (blends > PROPORTION_TOLERANCE).sum(axis=1)
    kinds = []
    for size in sorted(set(sizes.tolist())):
        n = int((sizes == size).sum())
        if size == 1:
            kinds.append(f"the {n} pure components")
        elif size == q:
            kinds.append(f"the overall centroid, 1/{q} of each component")
        else:
            kinds.append(f"the {n} blends of {PARTS[size]} at 1/{size} each")
    return kinds


def _impossible_notes(spec: dict, runs: pd.DataFrame) -> list[str]:
    """Say which runs, by their place on the run sheet, set a factor past its possible range, as an axial run can."""
    past = _impossible(spec, runs) if spec.get("possible") else {}
    units = {f["name"]: f.get("units") or "" for f in spec["factors"]}

    def bounds(name: str) -> str:
        lowest, highest = spec["possible"][name]
        unit = f" {units[name]}" if units[name] else ""
        if lowest is None:
            return f"at most {highest:g}{unit}"
        return f"at least {lowest:g}{unit}" if highest is None else f"{lowest:g} to {highest:g}{unit}"

    said = []
    for name, at in past.items():
        shown = [str(i + 1) for i in at]
        which = f"Run {shown[0]} sets" if len(shown) == 1 else f"Runs {_listed(shown)} set"
        said.append(f"{which} {name} past what it can be, {bounds(name)}")
    if not said:
        return []
    return [f"{'; '.join(said)}. Choose another design, or narrower ranges, so that every run can be made."]


def _outside_limits_sentence(outside: list[int]) -> str:
    """Say which given runs the limits on the settings rule out, by their place in the run sheet."""
    shown = [str(i + 1) for i in outside]
    which = f"Run {shown[0]} is" if len(shown) == 1 else f"Runs {_listed(shown)} are"
    return f"{which} outside your limits on the settings: choose {KEEPS_LIMITS} to make runs inside them."


def _region_refusal(factors: list[Factor], region: DesignRegion, design_type: str | None = None) -> DesignRegion:
    """Refuse limits on the settings that no design on this page can keep to, and return the region they leave.

    The optimal designs are the only ones that place their runs inside limits, and they take two
    factors or more. A limit names numeric factors, and holds at every level of a categorical factor
    beside them. ``design_type`` is the design asked for, or None when none is asked for yet.
    """
    if len(factors) == 1:  # the optimal designs, which keep to limits, take two factors or more
        raise ValueError(
            f"A limit on {factors[0].name} alone narrows its range: set its low and high to the settings you can "
            "run, and remove the limit."
        )
    if design_type is not None and design_type not in REGION_DESIGNS:
        raise ValueError(
            f"The {DESIGNS[design_type]['label']} design cannot keep its runs inside limits on the settings: choose "
            f"{KEEPS_LIMITS}, or remove the limits."
        )
    if region.rules is None and region.is_empty():
        raise ValueError("No setting in your ranges meets every limit: loosen a limit, or widen a range.")
    if region.rules is not None:  # every combination of levels the limits allow must have settings to run
        for levels in region.allowed_combinations().drop(columns="limits").astype(str).to_dict("records"):
            if region.given(**levels).is_empty():
                at = _listed([f"{name} = {level}" for name, level in levels.items()])
                raise ValueError(
                    f"No setting in your ranges meets every limit at {at}: loosen a limit, or widen a range."
                )
    return region


def _response_name(response: str, factors: list[Factor]) -> str:
    """Check the response's name: a variable name, unlike every factor's and the run sheet's blocks column."""
    if not response.isidentifier():
        raise ValueError(
            f"The response name must be a variable name (letters, digits, _): try {suggest_identifier(response)!r}."
        )
    if response in {f.name for f in factors}:
        raise ValueError("The response name must be a variable name different from every factor.")
    if response == BLOCK:
        raise ValueError(f"The response cannot be named {BLOCK}: a blocked design's run sheet has a {BLOCK} column.")
    return response


def _response_info(raw: object) -> dict[str, Any]:
    """Clean what the page says about the response besides its column's name.

    The reader's own words for it (``label``) and its ``units``; the ``goal``, one of
    :data:`GOALS`, with its ``target`` when the goal is a value; and what the reader knows of
    it: its ``typical`` value now, its run-to-run ``noise`` (a standard deviation) and the
    ``smallest_change`` worth finding, all in its units. Every field is optional and an
    empty one is left out; a goal this page does not know is left out too, so a later page
    can add one. A field of the wrong kind is refused, as any other part of a specification.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("The page sent a description of the response this page did not write.")  # noqa: TRY004
    info: dict[str, Any] = {}
    for key, most in (("label", 64), ("units", 32)):
        if text := _described_text(raw.get(key), most):
            info[key] = text
    if raw.get("goal") in GOALS:
        info["goal"] = raw["goal"]
    info |= _kind_of(raw)
    numbers = (
        ("target", "target", False),
        ("typical", "typical value", False),
        ("noise", "run-to-run noise", True),
        ("smallest_change", "smallest change worth finding", True),
    )
    for key, what, positive in numbers:
        if (number := _described_number(raw.get(key), what, positive=positive)) is not None:
            info[key] = number
    for key in _NOT_KEPT_FOR.get(info.get("kind"), ()):
        info.pop(key, None)
    return info


#: What a response's description leaves out for each kind. What the reader knows of a measured amount sizes a design,
#: and a pass rate or a count has no run-to-run noise of its own to size it by; a pass and fail result has no units, as
#: it is a number of units passing, out of its trials.
_NOT_KEPT_FOR = {
    "pass_fail": ("units", "typical", "noise", "smallest_change"),
    "count": ("typical", "noise", "smallest_change"),
}


def _kind_of(raw: dict) -> dict[str, Any]:
    """Return a response's kind and, for pass and fail, the number of units each run tests (1 when not given).

    A kind this page does not know is refused, not dropped: dropped, its results would be fitted as measured amounts.
    """
    kind, trials = raw.get("kind"), raw.get("trials")
    if kind is not None and kind not in RESULT_KINDS:
        raise ValueError("The page sent a kind of response this page does not know.")
    if trials is not None and kind != "pass_fail":
        raise ValueError("The page sent a number tested in each run for a response that is not pass and fail.")
    if kind != "pass_fail":
        return {} if kind is None else {"kind": kind}
    trials = 1 if trials is None else trials
    whole = isinstance(trials, int | float) and not isinstance(trials, bool) and float(trials).is_integer()
    if not whole or not 1 <= trials <= MAX_TRIALS:
        raise ValueError(f"The number tested in each run must be a whole number from 1 to {MAX_TRIALS:,}.")
    return {"kind": kind, "trials": int(trials)}


def _described_text(text: object, most: int) -> str:
    """Return a part of the response's description in words, stripped; refuse anything else."""
    if text is None:
        return ""
    if not isinstance(text, str) or len(text) > most:
        raise ValueError("The page sent a description of the response this page did not write.")
    return text.strip()


def _described_number(value: object, what: str, *, positive: bool) -> float | None:
    """Return a number of the response's description, None when not given; refuse one that is no number."""
    if value is None:
        return None
    number = _number(value)
    if positive and (number is None or number <= 0):
        raise ValueError(f"The {what} must be a number above 0.")
    if number is None:
        raise ValueError(f"The response's {what} must be a number.")
    return number


def _aimed(spec: dict) -> dict[str, Any]:
    """Return the model the study aims to learn, cleaned: one of the comparison's models, or nothing.

    It is optional: a design made before the page asked for it has none, and keeps working. One
    this page does not know is left out.
    """
    return {"aim": spec["aim"]} if spec.get("aim") in COMPARISON_MODELS else {}


def _described(spec: dict) -> dict[str, Any]:
    """Return the specification's description of the first response and the model it aims to learn, cleaned."""
    info = _response_info(spec.get("response_info"))
    return {**({"response_info": info} if info else {}), **_aimed(spec)}


def _checked_responses(spec: dict, factors: list[Factor], *, blank: str = "") -> list[dict[str, Any]]:
    """Check the responses a specification names, and return each as its column's ``name`` and its description.

    A study made before the page measured several responses names one, ``response``, described by
    ``response_info``. One with several lists them all in ``responses``, up to :data:`MAX_RESPONSES`, each
    ``{name, ...}`` with its description beside its name, and the first of them is ``response``. Each name
    is a variable name unlike every factor's, the blocks column's and every other response's. ``blank`` is
    the name a blank first response takes when a design is made, as it always has; elsewhere it is refused.
    """
    raw = spec.get("responses")
    if raw is None:
        name = _response_name(str(spec.get("response") or blank).strip(), factors)
        info = _response_info(spec.get("response_info"))
        return [{"name": name, **info}]
    if not isinstance(raw, list) or not raw or not all(isinstance(r, dict) for r in raw):
        raise ValueError("The page sent a list of responses this page did not write.")
    if len(raw) > MAX_RESPONSES:
        raise ValueError(f"A study measures at most {MAX_RESPONSES} responses; this one has {len(raw)}.")
    responses: list[dict[str, Any]] = []
    for r in raw:
        name = _response_name(str(r.get("name") or "").strip(), factors)
        if any(name == other["name"] for other in responses):
            raise ValueError(f"Two responses cannot share the name {name}.")
        responses.append({"name": name, **_response_info({key: v for key, v in r.items() if key != "name"})})
    if spec.get("response") not in (None, "", responses[0]["name"]):
        raise ValueError("The page sent a list of responses this page did not write.")
    return responses


def _stored_responses(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """Return what a specification keeps of its responses, besides the first one's name (``response``).

    The first response's description is its ``response_info``, as a study of one response has always
    kept it, so a study of one response is stored as before. With several, ``responses`` lists them all.
    """
    info = {key: value for key, value in responses[0].items() if key != "name"}
    return {**({"response_info": info} if info else {}), **({"responses": responses} if len(responses) > 1 else {})}


def _responses(spec: dict) -> list[dict[str, Any]]:
    """Return the responses of a checked specification, the first first, each its column's ``name`` and description."""
    return spec.get("responses") or [{"name": spec["response"], **(spec.get("response_info") or {})}]


def _for_response(spec: dict, name: object) -> dict[str, Any]:
    """Return a checked specification as one response's analysis reads it: with that response as its ``response``.

    The analysis, its charts and the best settings read the response from ``response`` and
    ``response_info``. ``name`` is the column of the response the page asks about; None asks about the
    first. A workbook keeps the model each response was last analyzed with, the first's as
    ``analysis_model`` and the others' in ``analysis_models``: the response's own is its ``analysis_model``.
    """
    if name is None or name == spec["response"]:
        return spec
    found = next((r for r in _responses(spec) if r["name"] == name), None)
    if found is None:
        raise ValueError(f"The study measures no response named {name!r}.")
    info = {key: value for key, value in found.items() if key != "name"}
    view = {key: value for key, value in spec.items() if key not in ("response_info", "analysis_model")}
    if (model := (spec.get("analysis_models") or {}).get(name)) is not None:
        view["analysis_model"] = model
    return {**view, "response": name, **({"response_info": info} if info else {})}


def _transform_of(spec: dict) -> str | None:
    """Return the transform a specification's response, its ``response``, is analyzed with: a key of TRANSFORMS."""
    return (spec.get("analysis_transforms") or {}).get(spec["response"])


def _to_model_scale(values: object, transform: str) -> np.ndarray:
    """Put results, a target or a range's ends on the scale ``transform`` fits on (see :data:`TRANSFORMS`)."""
    v = np.asarray(values, dtype=float)
    if transform == "log":
        return np.log(v)
    return np.sqrt(v) if transform == "sqrt" else -1.0 / v


def _put_back(value: Any, transform: str | None) -> Any:  # noqa: ANN401 - a number, a list of them, or None
    """Put a number on a transform's scale back in the response's units; a list item by item, None as None.

    A prediction put back is the response's median, not its mean: an increasing transform keeps the median.
    An interval's end past the transform's range is the edge of the response's: a square root below 0 is a
    result of 0, and -1/y at 0 or above, like a log too large to put back, is a result without bound: None.
    """
    if transform is None or value is None:
        return value
    if isinstance(value, list):
        return [_put_back(v, transform) for v in value]
    v = float(value)
    if transform == "sqrt":
        return max(v, 0.0) ** 2
    if transform == "inverse":
        return -1.0 / v if v < 0 else None
    return math.exp(v) if v < math.log(sys.float_info.max) else None


def _on_model_scale(runs: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Put each response the reader transforms on the scale its model is fitted on: its results and its target.

    Every fit, the search for the best settings and the next step then work as for any response, and each
    reply puts what it says in the response's units back (see :func:`_put_back`). A result or a target the
    transform cannot take, 0 or below for the log, is refused, naming the run.
    """
    chosen = spec.get("analysis_transforms") or {}
    if not chosen:
        return runs, spec
    runs = runs.copy()
    responses = [_scaled(runs, r, chosen[r["name"]]) if r["name"] in chosen else r for r in _responses(spec)]
    return runs, {**spec, **_stored_responses(responses)}


def _scaled(runs: pd.DataFrame, response: dict, transform: str) -> dict[str, Any]:
    """Put one response's results, in ``runs``, on its model's scale, and return it with its target put there too."""
    results = pd.to_numeric(runs[response["name"]], errors="coerce")
    words = f"The {TRANSFORMS[transform]['words']} of {_words(response)} needs"
    if (bad := results[~_in_domain(results, transform)].dropna()).size:
        run = runs.loc[bad.index[0], "Run order"] if "Run order" in runs.columns else bad.index[0] + 1
        raise ValueError(
            f"{words} every result {_least(transform)}, and run {int(run)} has {bad.iloc[0]:g}. "
            "Analyze it as it is, or with another transform."
        )
    runs[response["name"]] = _to_model_scale(results, transform)
    if "target" not in response:
        return response
    if not _in_domain(pd.Series([response["target"]]), transform).all():
        raise ValueError(f"{words} a target {_least(transform)}.")
    return {**response, "target": float(_to_model_scale(response["target"], transform))}


def _in_domain(values: pd.Series, transform: str) -> pd.Series:
    """Say which values a transform takes: above 0 for the log and the inverse, 0 or more for the square root."""
    return values > 0 if TRANSFORMS[transform]["positive"] else values >= 0


def _least(transform: str) -> str:
    """Say the least result a transform takes, in words."""
    return "above 0" if TRANSFORMS[transform]["positive"] else "of 0 or more"


def _check_factor_count(design_type: str, n_factors: int) -> None:
    """Refuse a design the factor count rules out, saying which counts it takes."""
    info = DESIGNS[design_type]
    low, high = info["min_factors"], info["max_factors"]
    if not low <= n_factors <= high:
        raise ValueError(
            f"The {info['label']} design takes {low} to {high} factors on this page; you have {n_factors}."
        )


def _designed_model(design_type: str, resolution: int | None, factors: list[Factor], aim: str | None = None) -> str:
    """Name the model a design is analyzed with when the reader does not choose one.

    A fraction keeps two-factor interactions clear of main effects and of each other
    only from resolution V, so below that it is analyzed for its main effects. A Taguchi
    array estimates the main effects, and with a numeric factor at three levels (``factors``
    as the library made the design) each numeric factor's square too. A space-filling design
    is made for no model, so it is analyzed with the smallest model that holds the study's
    ``aim``, as an optimal design is made for. One factor has no interaction, so its design is
    analyzed for its main effect.
    """
    if len(factors) == 1:
        return "main_effects"
    if design_type in SPACE_FILLING and aim in OPTIMAL_MODEL:
        return OPTIMAL_MODEL[aim]
    if design_type == "fractional_factorial" and (resolution or 0) >= INTERACTIONS_CLEAR_FROM:
        return "interactions"
    if design_type == "taguchi" and any(f.type != "categorical" and f.levels for f in factors):
        return MAIN_QUADRATIC
    return DESIGNS[design_type]["model"]


def _library_arguments(
    factors: list[Factor], kwargs: dict[str, Any], design_type: str
) -> tuple[list[Factor], dict[str, Any]]:
    """Return the factors and keyword arguments ``generate_design`` takes for a design's page options.

    The options are what the specification stores. Each one is a keyword argument of the
    library but ``n_levels``, a Taguchi array's levels: at three, each numeric factor is given
    its low, center and high values as its ``levels``, which the library reads as a
    three-level factor, and a categorical factor keeps its two labels. The page's ``budget`` is
    the runs of one copy of the design, and the library's counts every run, an OMARS design's
    center run made once (python.js's ``libraryOptions`` does the same).
    """
    asked = {key: value for key, value in kwargs.items() if key != "n_levels"}
    if asked.get("budget") and (replicates := asked.get("n_replicates", 1)) > 1:
        once = 1 if design_type == "omars" else 0
        asked["budget"] = (asked["budget"] - once) * replicates + once
    if kwargs.get("n_levels", TAGUCHI_LEVELS[0]) == TAGUCHI_LEVELS[0]:  # the low and the high, as every design here
        return factors, asked
    made = []
    for f in factors:
        if f.type == "categorical":
            made.append(f)
            continue
        low, high = float(f.low), float(f.high)  # type: ignore[arg-type]
        made.append(Factor(name=f.name, low=low, high=high, units=f.units, levels=[low, (low + high) / 2, high]))
    return made, asked


def _check_categorical(design_type: str, factors: list[Factor]) -> None:
    """Refuse a design that cannot hold the brief's categorical factors, saying which designs can."""
    if (labelled := [f.name for f in factors if f.type == "categorical"]) and design_type not in CATEGORICAL_DESIGNS:
        verb = "is" if len(labelled) == 1 else "are"
        raise ValueError(
            f"The {DESIGNS[design_type]['label']} design needs numeric factors, and {_listed(labelled)} {verb} "
            "categorical: choose a full factorial, fractional factorial, Plackett-Burman, Taguchi or optimal design."
        )
    if (several := _several_names(factors)) and design_type not in SEVERAL_LEVEL_DESIGNS:
        verb = "has" if len(several) == 1 else "have"
        raise ValueError(
            f"The {DESIGNS[design_type]['label']} design runs each categorical factor at two levels, and "
            f"{_listed(several)} {verb} more: choose a full factorial, a Taguchi or an optimal design."
        )


def _several_names(factors: list[Factor]) -> list[str]:
    """Name the categorical factors of three levels or more."""
    return [f.name for f in factors if f.type == "categorical" and len(f.levels or []) > 2]


def _array_sentence(name: str, model: str) -> str:
    """Say which orthogonal array a Taguchi design is, its runs, and what it estimates: ``Taguchi L12 (2^11): ...``.

    The array is written from its columns' level counts, as Taguchi writes it: the library keeps
    names that do not always describe the array (its L27 is all three-level), and its six-level
    column holds a two-level and a three-level column, as Taguchi writes the L18 as ``2^1 3^7``.
    """
    array = orthogonal_array(name)
    counts: dict[int, int] = {}
    for column in range(array.shape[1]):
        n = int(array[:, column].max()) + 1
        for part in (2, 3) if n == 6 else (n,):  # a six-level column is a 2-level and a 3-level one
            counts[part] = counts.get(part, 0) + 1
    columns = " ".join(f"{n}^{c}" for n, c in sorted(counts.items()))
    estimates = "main effects and squares" if model == MAIN_QUADRATIC else "main effects"
    return f"Taguchi L{len(array)} ({columns}): {len(array)} runs, {estimates}."


def _design_options(spec: dict, design_type: str) -> dict[str, Any]:
    """Pick the ``generate_design`` keyword arguments this design type accepts."""
    kwargs: dict[str, Any] = {"random_state": int(spec.get("random_state", spec.get("random_seed", RUN_ORDER_SEED)))}
    allowed = DESIGNS[design_type]["options"]
    n_factors = len(spec.get("factors") or [])
    alpha = _alpha(spec) if "alpha" in allowed else None
    if "n_center_points" in allowed:
        kwargs["n_center_points"] = _center_points(spec, design_type, alpha, n_factors)
    if alpha is not None:
        kwargs["alpha"] = alpha
    if design_type == "ccd" and n_factors >= CCD_HALF_FRACTION_FROM:
        kwargs["cube"] = "fractional"
    if "resolution" in allowed:
        kwargs["resolution"] = _resolution(spec, n_factors)
    if "n_levels" in allowed and (levels := _levels(spec)) != TAGUCHI_LEVELS[0]:
        kwargs["n_levels"] = levels
    if "model_type" in allowed:
        kwargs["model_type"] = _model_type(spec, design_type, n_factors)
    if "budget" in allowed:
        kwargs["budget"] = _budget(spec, design_type, n_factors, kwargs.get("model_type"))
    if "n_replicates" in allowed and (replicates := _replicates(spec)) > 1:
        kwargs["n_replicates"] = replicates
    if "n_blocks" in allowed and (blocks := _blocks(spec)) > 1:
        kwargs["n_blocks"] = blocks
    return {**kwargs, **_hard_to_change(spec, allowed)}


def _hard_to_change(spec: dict, allowed: list[str]) -> dict[str, list[str]]:
    """Read the factors that are hard to change, as the option a design that takes them stores.

    They are names of the study's factors, kept in the factors' order. A design that sets no factor once for
    a group of runs stores no such option, as a design made before the page had it.
    """
    raw = spec.get("hard_to_change")
    if raw is None or "hard_to_change" not in allowed:
        return {}
    names = _factor_names(spec.get("factors") or [])
    if not isinstance(raw, list) or not all(isinstance(name, str) and name in names for name in raw):
        raise ValueError("Each factor that is hard to change must be one of the study's factors.")
    hard = [name for name in names if name in raw]
    return {"hard_to_change": hard} if hard else {}


#: The options that say which factors are set once for each of a group of runs, and how the groups lie.
PLOT_OPTIONS = ("very_hard_to_change", "hard_to_change", "crossed")


def _plot_kinds(spec: dict) -> dict[str, Any]:
    """Read the options of a design whose runs come in plots: the factors set once for each, and how the plots lie.

    ``hard_to_change`` alone makes whole plots. With ``very_hard_to_change`` as well, the runs come in two kinds
    of plot, and ``crossed`` says which: plot rows that cross plot columns, or sub-plots inside whole plots.
    """
    kinds = _hard_to_change(spec, ["hard_to_change"])
    # The fit holds each run's plots in columns of these names beside the factors (see :func:`_split_plot`).
    frames = PLOT_FRAME.values()
    if kinds and (taken := [name for name in _factor_names(spec.get("factors") or []) if name in frames]):
        raise ValueError(f"A factor of runs made in plots cannot be named {taken[0]}: the fit names the plots so.")
    raw = spec.get("very_hard_to_change")
    if not raw:
        return kinds
    names = _factor_names(spec.get("factors") or [])
    if not isinstance(raw, list) or not all(isinstance(name, str) and name in names for name in raw):
        raise ValueError("Each factor that is very hard to change must be one of the study's factors.")
    if not kinds or set(raw) & set(kinds["hard_to_change"]):
        raise ValueError(
            "A design with factors that are very hard to change has others that are hard to change, and no factor "
            "is both."
        )
    very = [name for name in names if name in raw]
    return {"very_hard_to_change": very, **kinds, "crossed": spec.get("crossed") is True}


def _plot_columns(spec: dict) -> list[str]:
    """Return the run sheet's columns of plots of a checked specification: none, the whole plots, or two kinds."""
    options = spec.get("options") or {}
    if not options.get("hard_to_change"):
        return []
    if not options.get("very_hard_to_change"):
        return [WHOLE_PLOT]
    return [PLOT_ROW, PLOT_COLUMN] if options.get("crossed") else [WHOLE_PLOT, SUB_PLOT]


def _check_hard_to_change(kwargs: dict[str, Any]) -> None:
    """Refuse what a design with a factor that is hard to change cannot have: the library's search takes no blocks."""
    hard = _listed(kwargs["hard_to_change"])
    if kwargs.get("n_blocks", 1) > 1:
        raise ValueError(
            f"A design that sets {hard} once for a group of runs is not made in blocks on this page yet: "
            "set the blocks to 1, or mark no factor as hard to change."
        )


def _model_type(spec: dict, design_type: str, k: int) -> str:
    """Read the model an optimal design is made for: one of :data:`MODELS`, the quadratic unless named.

    A model of more than :data:`MAX_OPTIMAL_TERMS` coefficients is refused: the page fits none so large.
    """
    model_type = spec.get("model_type", "quadratic")
    if model_type not in MODELS:
        raise ValueError(f"Unknown model {model_type!r}.")
    if (n_terms := _n_coefficients(model_type, spec)) > MAX_OPTIMAL_TERMS:
        raise ValueError(
            f"The {model_type.replace('_', ' ')} model in {k} factors has {n_terms} coefficients, and the "
            f"{DESIGNS[design_type]['label']} design is made for a model of up to {MAX_OPTIMAL_TERMS} on this page: "
            "choose the main effects model, or fewer factors."
        )
    return model_type


def _search_seconds(design_type: str, k: int, model_type: str, pace: float = 1.0) -> float:
    """Return the seconds a design's search is expected to take in a browser, at most: 0 for a design not searched for.

    The time follows the size of the model and the number of factors (see :data:`SEARCH_SECONDS`), not the
    runs asked for, and ``pace``, how many times slower than those rates the reader's device searches (#1298).
    logic.js's ``searchSeconds`` mirrors it.
    """
    return SEARCH_SECONDS.get(design_type, 0) * _n_terms(k, model_type) * k * pace


def _pace(request: dict) -> float:
    """Return the ``pace`` the page measured on this device, 1 when it sent none: a number from 1 to MAX_PACE."""
    pace = request.get("pace", 1)
    if isinstance(pace, bool) or not isinstance(pace, int | float) or not 1 <= pace <= MAX_PACE:
        raise ValueError(f"pace must be a number from 1 to {MAX_PACE}.")
    return float(pace)


def _timed(spec: dict) -> tuple[dict, float]:
    """Make a design as :func:`make_design` does, and say how many seconds it took."""
    started = time.perf_counter()
    design = make_design(spec)
    return design, time.perf_counter() - started


def _budget(spec: dict, design_type: str, k: int, model_type: str | None) -> int:
    """Read the runs of a design that takes a number of them, or give its own (logic.js's ``defaultBudget``).

    A space-filling design has :func:`_space_filling_runs`; an optimal one the reader's number, else the
    coefficients of the model it is made for and :data:`SPARE_RUNS` more. A number below the coefficients
    is refused, as the library refuses it, rather than enlarged.
    """
    if design_type in SPACE_FILLING:
        return _space_filling_runs(spec, k)
    if design_type == "omars":
        return _omars_runs(spec, k)
    budget = spec.get("budget")
    n_terms = _n_coefficients(model_type, spec)
    if budget and int(budget) < n_terms:
        model = model_type.replace("_", " ")
        raise ValueError(
            f"The {model} model in {k} factors has {n_terms} coefficients, so it needs at least {n_terms} runs."
        )
    return int(budget) if budget else n_terms + SPARE_RUNS


def _space_filling_runs(spec: dict, k: int) -> int:
    """Read a space-filling design's runs: :data:`SPACE_FILLING_RUNS` a factor, unless the reader gives a number.

    The fewest is one more than the factors, which the main effects take to fit.
    """
    budget = spec.get("budget")
    if budget is None or budget in ("", 0):
        return SPACE_FILLING_RUNS * k
    runs = _number(budget)
    if runs is None or runs != int(runs) or not k + 1 <= runs <= MAX_SPACE_FILLING_RUNS:
        raise ValueError(f"A space-filling design in {k} factors has {k + 1} to {MAX_SPACE_FILLING_RUNS} runs.")
    return int(runs)


def _omars_runs(spec: dict, k: int) -> int:
    """Read an OMARS design's runs: :data:`OMARS_EXTRA_RUNS` above a definitive screening design's, unless given.

    The design is a foldover and a center run, so it has an odd number of runs: the library makes the largest
    such design within the number given. Its fewest is two above the definitive screening design's, the first
    that leaves a run to judge the main effects and squares with; the definitive screening design itself is
    the smallest OMARS design, and has its own place in the design list.
    """
    own = 2 * k + 1 if k % 2 == 0 else 2 * k + 3  # a definitive screening design's runs
    budget = spec.get("budget")
    if budget is None or budget in ("", 0):
        return own + OMARS_EXTRA_RUNS
    runs = _number(budget)
    if runs is None or runs != int(runs) or not own + 2 <= runs <= MAX_OMARS_RUNS:
        raise ValueError(f"An OMARS design in {k} factors has {own + 2} to {MAX_OMARS_RUNS} runs on this page.")
    return int(runs)


def _round_spread(runs: pd.DataFrame, factors: list[Factor], budget: int) -> None:
    """Round a space-filling design's settings, in place, to what can be set: to a tenth of their step, or finer.

    A Latin hypercube cuts each factor's range into ``budget`` equal steps and sets one run in the middle of each,
    such as 12.833... L/min. Rounded to the decimal place of a tenth of a step, each setting moves by at most a
    twentieth of a step, so it stays in its own step, and the settings keep their order and stay apart.
    """
    for f in factors:
        step = (f.high - f.low) / budget
        decimals = max(0, math.ceil(1 - math.log10(step)))
        runs[f.name] = runs[f.name].astype(float).round(decimals) + 0.0  # -0.0 reads 0


def _spread_sentence(design_type: str, runs: int) -> str:
    """Say how a space-filling design spreads its runs: every factor's settings, and the runs among themselves."""
    if design_type == "sobol":
        return (
            f"The {runs} runs follow a Sobol sequence, which fills the ranges evenly however many factors are "
            "read together."
        )
    return (
        f"Each factor takes {runs} different settings, evenly spaced across its range, and the runs are placed so "
        "the nearest two are as far apart as the search could make them."
    )


def _alpha(spec: dict) -> str | float:
    """Read a CCD's axial distance: one of :data:`ALPHAS`, or a distance in coded units, such as 1.4."""
    alpha = spec.get("alpha", "face_centered")
    if alpha in ALPHAS:
        return str(alpha)
    if alpha is None:  # a blank box
        raise ValueError("Enter the axial distance in coded units: a number above 0, such as 1.4.")
    distance = None if isinstance(alpha, bool) else _number(alpha)
    if distance is None:
        raise ValueError(f"Unknown axial distance {alpha!r}.")
    if distance <= 0:
        raise ValueError(f"The axial distance must be above 0 in coded units, not {distance:g}.")
    return distance


def _replicates(spec: dict) -> int:
    """Read how many times each run is made, center runs excepted: 1 (no repeats) to :data:`MAX_REPLICATES`.

    A design in one factor makes its two levels that many times each, up to :data:`MAX_LEVEL_RUNS`.
    """
    most = MAX_LEVEL_RUNS if len(spec.get("factors") or []) == 1 else MAX_REPLICATES
    replicates = _number(spec.get("n_replicates", 1))
    if replicates is None or replicates != int(replicates) or not 1 <= replicates <= most:
        raise ValueError(f"Replicates must be a whole number from 1 to {most}.")
    return int(replicates)


def _levels(spec: dict) -> int:
    """Read the levels a Taguchi array runs each numeric factor at: one of :data:`TAGUCHI_LEVELS`."""
    levels = _number(spec.get("n_levels", TAGUCHI_LEVELS[0]))
    if levels not in TAGUCHI_LEVELS:
        raise ValueError("A Taguchi array runs each numeric factor at 2 levels or at 3 on this page.")
    return int(levels)  # type: ignore[arg-type]


def _blocks(spec: dict, most: int = MAX_BLOCKS) -> int:
    """Read how many blocks the runs are made in: 1 (no blocks) to ``most``, :data:`MAX_BLOCKS` unless said."""
    blocks = _number(spec.get("n_blocks", 1))
    if blocks is None or blocks != int(blocks) or not 1 <= blocks <= most:
        raise ValueError(f"Blocks must be a whole number from 1 to {most}.")
    return int(blocks)


def _center_points(spec: dict, design_type: str, alpha: str | float | None, n_factors: int) -> int:
    """Read the number of center runs, refusing none where the quadratic model would be singular."""
    n_center = int(spec.get("n_center_points", 3))
    if n_center < 0:
        raise ValueError("The number of center points cannot be negative.")
    if n_center == 0 and _needs_center_run(design_type, alpha, n_factors):
        raise ValueError(
            "This design needs at least one center point: without one every other run lies on one sphere "
            "around the center, so the squared terms cannot be told apart from the intercept."
        )
    return n_center


def _needs_center_run(design_type: str, alpha: str | float | None, n_factors: int) -> bool:
    """Say whether a design's runs other than the center runs all lie on one sphere around the center.

    A Box-Behnken design's always do; a CCD's do when its axial distance is the cube corners'
    distance from the center, the square root of the number of factors, as the rotatable
    distance is at two or four factors (the page asks for a center run at any rotatable CCD).
    """
    if design_type not in NEEDS_CENTER_RUN:
        return False
    named = NEEDS_CENTER_RUN[design_type]
    if named is None or alpha == named:
        return True
    return isinstance(alpha, float) and math.isclose(alpha**2, n_factors)


def _resolution(spec: dict, n_factors: int) -> int:
    """Read the resolution asked for, which can be at most the number of factors.

    Past :data:`MAX_INTERACTION_FACTORS` factors it is at most IV: the page models no interactions there, and a
    fraction of resolution V is made to estimate them.
    """
    highest = min(max(RESOLUTIONS), n_factors)
    if n_factors > MAX_INTERACTION_FACTORS:
        highest = min(highest, INTERACTIONS_CLEAR_FROM - 1)
    resolution = int(spec.get("resolution") or min(DEFAULT_RESOLUTION, highest))
    if not min(RESOLUTIONS) <= resolution <= highest:
        allowed = " to ".join(dict.fromkeys(ROMAN[r] for r in (min(RESOLUTIONS), highest)))
        raise ValueError(
            f"A fractional factorial in {n_factors} factors can have resolution {allowed} "
            f"on this page, not {ROMAN.get(resolution, resolution)}."
        )
    return resolution


def _design_facts(result: Any, coded: np.ndarray, factors: list[dict], kwargs: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """State what the generated design is, read off the design rather than its type.

    A fraction's resolution and generators come from the library; which main effects and
    two-factor interactions are fully aliased is read from the coded runs, so it holds for
    every design type and every naming of the factors. A design in one factor has nothing to
    alias, and says instead how many runs it makes at each level. ``notes`` are the sentences
    the page shows.
    """
    names = [f["name"] for f in factors]
    several = [f["name"] for f in factors if _several(f)]
    groups = _aliased_groups(coded, names, several)
    notes = []
    if result.resolution:
        notes.append(_resolution_sentence(result.resolution, [_spaced(g, names) for g in result.generators or []]))
    replicates = kwargs.get("n_replicates", 1)
    notes.append(
        _levels_sentence(factors[0], coded[:, 0]) if len(names) == 1 else _aliasing_sentence(coded, names, several)
    )
    if replicates > 1 and len(names) > 1:
        notes.append(
            f"Each run other than the center runs appears {replicates} times, so the repeats estimate the pure error."
        )
    if BLOCK in result.design_actual.columns:
        sizes = result.design_actual[BLOCK].value_counts().sort_index().tolist()
        blocking = (result.metadata or {}).get("blocking", {})
        words = [_factor_word(w, names) for w in blocking.get("confounded_with") or []]
        # A word confounded with the blocks takes its aliases with it (in a 2^(4-1), C·D goes with A·B).
        confounded = list(dict.fromkeys(t for w in words for t in next((g for g in groups if w in g), [w])))
        notes.append(_blocking_sentence(sizes, confounded))
    if hard := kwargs.get("hard_to_change"):
        notes.append(_whole_plots_sentence(hard, (result.metadata or {})["n_whole_plots"]))
    return {
        "resolution": result.resolution,
        "generators": [_spaced(g, names) for g in result.generators or []],
        "defining_relation": [_spaced(w, names) for w in result.defining_relation or []],
        "aliases": groups,
        "center_runs": int(np.all(np.abs(coded) < ALIAS_TOLERANCE, axis=1).sum()),
        "notes": notes,
    }


def _whole_plots_sentence(hard: list[str], n_plots: int) -> str:
    """Say how the runs of a design with factors that are hard to change are made."""
    verb = "is" if len(hard) == 1 else "are"
    return (
        f"{_listed(hard)} {verb} hard to change, so the runs are made in {n_plots} groups, called whole plots: set "
        f"{_listed(hard)} once for each whole plot, as the {WHOLE_PLOT} column says, and keep the runs in the order "
        "given. Before each new whole plot, set them again, even to the same values."
    )


#: What :func:`_plots_sentence` says of a design with two kinds of plot, the plots of each counted.
TWO_PLOTS_SAID = re.compile(r" hard to change, so the runs are made in (\d+) (?:whole plots|plot rows) and (\d+) ")


def _plots_sentence(kinds: dict[str, Any], counts: dict[str, int]) -> str:
    """Say how the runs of a design with factors set once for each of a group of runs are made, by ``kinds``.

    ``kinds`` holds the design's options (``hard_to_change``, and with two kinds of plot ``very_hard_to_change``
    and ``crossed``), and ``counts`` the number of plots of each kind, by the run sheet's heading for them.
    """
    hard, very = kinds["hard_to_change"], kinds.get("very_hard_to_change")
    if not very:
        return _whole_plots_sentence(hard, counts[WHOLE_PLOT])
    if kinds.get("crossed"):
        return (
            f"{_listed([*very, *hard])} are hard to change, so the runs are made in {counts[PLOT_ROW]} plot rows and "
            f"{counts[PLOT_COLUMN]} plot columns, which cross: set {_listed(very)} once for each plot row and "
            f"{_listed(hard)} once for each plot column, as the {PLOT_ROW} and {PLOT_COLUMN} columns say. Each run "
            "is where a plot row meets a plot column. Before each new plot row or plot column, set them again, even "
            "to the same values."
        )
    return (
        f"{_listed(very)} {'is' if len(very) == 1 else 'are'} very hard to change and {_listed(hard)} "
        f"{'is' if len(hard) == 1 else 'are'} hard to change, so the runs are made in {counts[WHOLE_PLOT]} whole plots "
        f"and {counts[SUB_PLOT]} sub-plots: set {_listed(very)} once for each whole plot and {_listed(hard)} once for "
        f"each sub-plot inside it, as the {WHOLE_PLOT} and {SUB_PLOT} columns say, and keep the runs in the order "
        "given. Before each new plot, set them again, even to the same values."
    )


def _aliased_groups(coded: np.ndarray, names: list[str], several: Collection[str] = ()) -> list[list[str]]:
    """Group the main effects and two-factor interactions the design cannot tell apart.

    Two terms are fully aliased when their centered columns are parallel, so the data
    determine only their sum (or difference). A partial correlation, such as the 1/3
    between a main effect and an interaction in a 12-run Plackett-Burman design, is not
    aliasing in this sense. Each group lists its main effect first. A categorical factor of
    three levels or more (``several``) is no one column, and is left out here: a full factorial
    keeps its main effect clear, a Taguchi array need not, and :func:`_level_correlations`
    judges it by its levels together.
    """
    labels, r = _effect_correlations(coded, names, several)
    parallel = r > 1 - ALIAS_TOLERANCE
    groups, placed = [], set()
    for i in range(len(labels)):
        if i in placed:
            continue
        members = np.flatnonzero(parallel[i]).tolist()
        placed.update(members)
        if len(members) > 1:
            groups.append([labels[m] for m in members])
    return groups


def _effect_correlations(
    coded: np.ndarray, names: list[str], several: Collection[str] = ()
) -> tuple[list[str], np.ndarray]:
    """Return the main effects and two-factor interactions that vary over the coded runs, and each pair's |r|.

    The main effects come first, then the interactions (``A·B``); a factor of ``several`` levels is left out.
    """
    keep = [j for j, n in enumerate(names) if n not in several]
    coded, names = coded[:, keep], [names[j] for j in keep]
    pairs = list(itertools.combinations(range(len(names)), 2))
    labels = list(names) + [f"{names[i]}·{names[j]}" for i, j in pairs]
    columns = np.column_stack([coded, *[coded[:, i] * coded[:, j] for i, j in pairs]])
    centred = columns - columns.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    varying = np.flatnonzero(norms > ALIAS_TOLERANCE)
    unit = centred[:, varying] / norms[varying]
    return [labels[v] for v in varying], np.abs(unit.T @ unit)


def _level_correlations(coded: np.ndarray, names: list[str], several: Collection[str]) -> list[tuple[str, np.ndarray]]:
    """Return each factor of ``several`` levels with its correlation to each interaction, its levels taken together.

    The interactions are those of :func:`_effect_correlations`, in its order. The multiple correlation is 1 where the
    interaction is the same in every run of a level, so that its effect is a difference between the levels.
    """
    labels, _ = _effect_correlations(coded, names, several)
    crossed = [[names.index(name) for name in label.split("·")] for label in labels if "·" in label]
    found = []
    for name in (n for n in names if n in several):
        levels = np.unique(coded[:, names.index(name)], return_inverse=True)[1]
        row = []
        for i, j in crossed:
            product = pd.Series(coded[:, i] * coded[:, j])
            between = product.groupby(levels).transform("mean") - product.mean()
            row.append(np.linalg.norm(between) / np.linalg.norm(product - product.mean()))
        found.append((name, np.array(row, dtype=float)))
    return found


def _levels_sentence(factor: dict, coded: np.ndarray, *, given: bool = False) -> str:
    """Say how a design in one factor compares its levels: how many runs at its low, at its high and at its center.

    ``coded`` is the factor's coded setting in each run. A design the page makes runs in random order;
    runs as given (``given``) keep their order, so the sentence does not claim one. A categorical
    factor of three levels or more is counted at each of its levels.
    """
    order = "" if given else ", in random order"
    if _several(factor):
        levels = _levels_of(factor)
        codes = np.linspace(-1.0, 1.0, len(levels))
        counts = [int(np.isclose(coded, c, atol=ALIAS_TOLERANCE).sum()) for c in codes]
        each = (
            f"{counts[0]} runs at each"
            if len(set(counts)) == 1
            else _listed(
                [f"{n} run{'s' if n != 1 else ''} at {level}" for n, level in zip(counts, levels, strict=True)]
            )
        )
        return f"The runs compare {factor['name']} at {_listed(levels)}: {each}{order}."
    low, high = factor["low"], factor["high"]
    categorical = _categorical(factor)
    units = "" if categorical or not factor.get("units") else f" {factor['units']}"
    at = {level: int(np.isclose(coded, level, atol=ALIAS_TOLERANCE).sum()) for level in (-1, 0, 1)}
    shown = (low, high) if categorical else (_in_figures(factor, low), _in_figures(factor, high))
    if at[-1] + at[0] + at[1] < len(coded):  # runs as given at other settings: a curve, not a comparison
        levels = len(np.unique(np.round(coded, 6)))
        return f"The runs set {factor['name']} at {levels} levels, from {shown[0]} to {shown[1]}{units}."
    each = f"{at[-1]} runs at each" if at[-1] == at[1] else f"{at[-1]} runs at {shown[0]} and {at[1]} at {shown[1]}"
    centre = ""
    if at[0]:
        middle = f"{_in_figures(factor, (low + high) / 2)}{units}"
        centre = f", and {at[0]} run{'s' if at[0] != 1 else ''} at its center, {middle}"
    return f"The runs compare {factor['name']} at {shown[0]} and at {shown[1]}{units}: {each}{centre}{order}."


def _relation_of_runs(coded: np.ndarray, names: list[str]) -> tuple[list[str], int]:
    """Return the defining relation of runs that make a regular two-level fraction, and its number of words.

    Each run must be a corner of the cube or its center. The corners make a regular fraction 2^(k-p) when they
    are 2^(k-p) distinct runs on which the product of some of the factors' columns is the same run for run:
    each such product is a word of the relation, ``A·B·C·D``, or ``-A·B·C·D`` where it is -1 on every run, and
    there are 2^p - 1 of them. A full factorial has none, and nor has a design that is no such fraction, such
    as a Plackett-Burman design: for those, ``([], 0)``.

    The words come shortest first, and in the order of their factors: all of them, up to :data:`RELATION_LISTED`,
    else the :data:`RELATION_SHOWN` shortest. With a bit per factor, set where a run is at -1, a word is a set of
    factors with an even number of bits set in each run's difference from the first: the relation is the null space
    of those differences over GF(2), read by elimination, since the 2^k sets of factors are too many to try one by one.
    """
    corner = np.all(np.isclose(np.abs(coded), 1.0), axis=1)
    centre = np.all(np.abs(coded) < ALIAS_TOLERANCE, axis=1)
    k = len(names)
    if k < 3 or not np.all(corner | centre):
        return [], 0
    distinct = np.unique(np.sign(coded[corner]), axis=0)
    n = len(distinct)
    if n < 4 or n >= 2**k or n & (n - 1):
        return [], 0
    low = [sum(1 << j for j in range(k) if run[j] < 0) for run in distinct]
    rows = _reduced(v ^ low[0] for v in low)
    if 2 ** len(rows) != n:  # the runs are no coset of a subspace: not a regular fraction
        return [], 0
    count = 2 ** (k - len(rows)) - 1
    masks = _null_space(rows, k) if count <= RELATION_LISTED else _shortest_words(rows, k, RELATION_SHOWN)
    factors = {mask: [j for j in range(k) if mask >> j & 1] for mask in masks}
    words = [
        ("-" if (mask & low[0]).bit_count() % 2 else "") + "·".join(names[j] for j in factors[mask])
        for mask in sorted(masks, key=lambda mask: (mask.bit_count(), factors[mask]))
    ]
    return words, count


def _reduced(vectors: Iterable[int]) -> list[tuple[int, int]]:
    """Reduce vectors over GF(2), each an integer with a bit per factor, to the rows of their reduced echelon form.

    Each row comes with its pivot, the bit that is set in that row alone.
    """
    rows: list[tuple[int, int]] = []
    for given in vectors:
        vector = given
        for pivot, row in rows:
            if vector >> pivot & 1:
                vector ^= row
        if vector:
            pivot = vector.bit_length() - 1
            rows = [(p, row ^ vector if row >> pivot & 1 else row) for p, row in rows]
            rows.append((pivot, vector))
    return rows


def _null_space(rows: list[tuple[int, int]], k: int) -> list[int]:
    """Return every nonzero vector over GF(2) of ``k`` bits orthogonal to the rows of a reduced echelon form."""
    pivots = {pivot for pivot, _ in rows}
    basis = [
        1 << free | sum(1 << pivot for pivot, row in rows if row >> free & 1) for free in range(k) if free not in pivots
    ]
    vectors = [0]
    for vector in basis:
        vectors += [v ^ vector for v in vectors]
    return vectors[1:]


def _shortest_words(rows: list[tuple[int, int]], k: int, most: int) -> list[int]:
    """Return the ``most`` shortest nonzero vectors orthogonal to the rows, in the order of their bits.

    A set of factors is orthogonal when each row has an even number of its bits: when the factors' columns of the
    rows, each an integer with a bit per row, add to 0.
    """
    columns = [sum((row >> j & 1) << i for i, (_, row) in enumerate(rows)) for j in range(k)]
    words = (
        sum(1 << j for j in subset)
        for size in range(1, k + 1)
        for subset in itertools.combinations(range(k), size)
        if not functools.reduce(operator.xor, (columns[j] for j in subset))
    )
    return list(itertools.islice(words, most))


def _relation_sentence(words: list[str], count: int) -> str:
    """Say the resolution and the defining relation of runs given as a regular fraction, its first words listed."""
    resolution = min(w.lstrip("-").count("·") + 1 for w in words)
    shown = " = ".join(words[:RELATION_SHOWN])
    more = f", and {count - RELATION_SHOWN} more words" if count > RELATION_SHOWN else ""
    return f"Resolution {ROMAN.get(resolution, resolution)}: the runs make the defining relation I = {shown}{more}."


def _resolution_sentence(resolution: int, generators: list[str]) -> str:
    """Say a fraction's resolution and the generators that make it, each written with its factors apart."""
    label = "generator" if len(generators) == 1 else "generators"
    return f"Resolution {ROMAN.get(resolution, resolution)}, {label} {', '.join(generators)}."


def _aliasing_sentence(coded: np.ndarray, names: list[str], several: Collection[str] = ()) -> str:
    """Say what the alias groups of the coded runs mean for the analysis (see :func:`_aliased_groups`).

    With interactions aliased with each other alone, the main effects are clear of them only when no main effect
    moves with an interaction at all, as in a regular fraction of resolution IV. Runs that are no such fraction, as
    an optimal design's, can leave one partly aliased: the pair that moves together most is then named. A factor of
    ``several`` levels is judged by its levels together, as the analysis tests it.
    """
    labels, r = _effect_correlations(coded, names, several)
    mains = sum("·" not in label for label in labels)
    in_levels = _level_correlations(coded, names, several)
    groups = [
        *([name, *(labels[mains + i] for i in np.flatnonzero(row > 1 - ALIAS_TOLERANCE))] for name, row in in_levels),
        *_aliased_groups(coded, names, several),
    ]
    groups = [group for group in groups if len(group) > 1]
    if not groups:
        return "No main effect or two-factor interaction is fully aliased with another."
    mixed = [g for g in groups if any("·" not in term for term in g)]
    shown = mixed or groups
    listed = "; ".join(" = ".join(g) for g in shown[:ALIASES_SHOWN])
    more = f"; and {len(shown) - ALIASES_SHOWN} more" if len(shown) > ALIASES_SHOWN else ""
    if mixed:
        return f"Main effects are aliased with two-factor interactions: {listed}{more}."
    judged = [*labels[:mains], *(name for name, _ in in_levels)]
    between = np.vstack([r[:mains, mains:], *(row for _, row in in_levels)])
    main, other = np.unravel_index(np.round(between, 9).argmax(), between.shape)  # of equals, the first
    if between[main, other] <= ALIAS_TOLERANCE:
        return f"Main effects are clear of two-factor interactions, which are aliased with each other: {listed}{more}."
    first, second = judged[main], labels[mains + other]
    return (
        f"No main effect is fully aliased with a two-factor interaction, but {first} is partly aliased with {second} "
        f"(correlation {_correlation_words(float(between[main, other]))}), so an effect of {second} shifts the "
        f"estimate of {first}. Two-factor interactions are aliased with each other: {listed}{more}."
    )


def _spaced(word: str, names: list[str]) -> str:
    """Write a generator or defining word with its factors apart: ``D=ABC`` as ``D = A·B·C``."""
    left, _, right = (side.strip() for side in word.partition("="))
    return f"{left if left == 'I' else _factor_word(left, names)} = {_factor_word(right, names)}"


def _factor_word(part: str, names: list[str]) -> str:
    """Write a word of factors with the factors apart: ``ABC`` as ``A·B·C``, and ``-AB`` as ``-A·B``.

    The library writes one-letter names side by side and longer ones joined with ``:``
    (``Temp:Feed``). A word that does not split into the factor names is left as the
    library wrote it.
    """
    pattern = re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)))
    sign, body = ("-", part[1:]) if part.startswith("-") else ("", part.lstrip("+"))
    if ":" in body:
        found = body.split(":")
        return sign + "·".join(found) if set(found) <= set(names) else part
    found = pattern.findall(body)
    return sign + "·".join(found) if found and "".join(found) == body else part


def _listed(items: list[str], last: str = "and") -> str:
    """Join items as a sentence does: ``A``, ``A and B``, ``A, B and C``, or with ``or`` before the last."""
    return f"{', '.join(items[:-1])} {last} {items[-1]}" if len(items) > 1 else "".join(items)


def _blocking_sentence(sizes: list[int], confounded: list[str], *, in_turn: bool = True) -> str:
    """Say how the runs are split into blocks, and which effects the split confounds with them.

    ``in_turn`` says that each block's runs are listed together, as every design the page makes lists them.
    """
    of = f"{sizes[0]} runs each" if len(set(sizes)) == 1 else f"{_listed([str(n) for n in sizes])} runs"
    turn = "one block after another" if in_turn else "whose runs are mixed in the order listed"
    text = (
        f"The runs are made in {len(sizes)} blocks of {of}, {turn}, as the {BLOCK} column says; "
        "the analysis fits the blocks, so a shift between them does not inflate the error."
    )
    if confounded:
        verb, pronoun = ("is", "it") if len(confounded) == 1 else ("are", "them")
        text += f" {_listed(confounded)} {verb} confounded with the blocks, so the analysis leaves {pronoun} out."
    return text


def _outside_range(runs: pd.DataFrame, factors: list[Factor]) -> list[str]:
    """Factors with runs beyond the ranges entered (CCD axial points can be); a category has no range."""
    numeric = [f for f in factors if f.type != "categorical"]
    return [f.name for f in numeric if runs[f.name].min() < f.low - 1e-9 or runs[f.name].max() > f.high + 1e-9]


def _to_workbook(runs: pd.DataFrame, spec: dict, curves: np.ndarray | None = None) -> str:
    """Write the run sheet and the hidden specification sheet, base64-encoded; and the curves, when the study reads one.

    The Curves sheet has a row per run, in the run sheet's order and with its run order, and a column per
    point along the curve, headed by its value. The workbook holds no time of day, so one study gives one file.
    """
    _installed("openpyxl")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        runs.to_excel(xl, sheet_name=RUN_SHEET, index=False)
        pd.DataFrame({"spec": [json.dumps(spec)]}).to_excel(xl, sheet_name=SPEC_SHEET, index=False)
        xl.book[SPEC_SHEET].sheet_state = "hidden"
        xl.book[RUN_SHEET].freeze_panes = "A2"
        if (spec.get("procedure") or "").strip():  # only spaces is no procedure, as in the page's box
            _procedure_sheet(xl.book, spec["procedure"])
        if curves is not None:
            orders = runs[[c for c in ORDERS if c in runs.columns]].reset_index(drop=True)
            points = pd.DataFrame(curves, columns=spec["curve"]["argument"]["values"])
            pd.concat([orders, points], axis=1).to_excel(xl, sheet_name=CURVE_SHEET, index=False)
            xl.book[CURVE_SHEET].freeze_panes = "A2"
    return base64.b64encode(_without_the_clock(buf.getvalue())).decode("ascii")


def _procedure_sheet(book: Any, procedure: str) -> None:  # noqa: ANN401 - openpyxl's Workbook, imported lazily
    """Write the procedure on a sheet of its own, beside the run sheet, as text whatever it starts with.

    A sheet cannot hold a control character, which text pasted from a slide can carry (a soft line break is
    U+000B), so the sheet's copy has each as a space, the soft line break as a line break. The page reads back the
    copy it stores, exactly as typed, so an edit on this sheet is not read: its heading says so.
    """
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE  # noqa: PLC0415
    from openpyxl.styles import Alignment  # noqa: PLC0415

    sheet = book.create_sheet(PROCEDURE_SHEET, 1)
    sheet["A1"] = "How each run is made. The page keeps its own copy, so an edit here is not read back."
    cell = sheet["A2"]
    cell.value = ILLEGAL_CHARACTERS_RE.sub(" ", procedure.replace("\v", "\n"))
    cell.data_type = "s"  # the reader's words: never a formula, even one that starts with "="
    cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.column_dimensions["A"].width = 100


def _read_workbook(data: bytes) -> tuple[pd.DataFrame, dict, pd.DataFrame | None]:
    _installed("openpyxl")
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
    except Exception as exc:  # openpyxl raises several unrelated types on a bad file
        raise ValueError("That file could not be read as an .xlsx workbook.") from exc
    if RUN_SHEET not in sheets or SPEC_SHEET not in sheets:
        raise ValueError(f"This workbook was not made by this page: it needs the {RUN_SHEET!r} sheet and its design.")
    spec = json.loads(str(sheets[SPEC_SHEET]["spec"].iloc[0]))
    if spec.get("version") != SPEC_VERSION:
        raise ValueError("This workbook was made by a different version of the page.")
    return sheets[RUN_SHEET], spec, sheets.get(CURVE_SHEET)


def _curves_read(sheet: pd.DataFrame | None, curve: dict, runs: pd.DataFrame) -> list[list[float | None] | None]:
    """Read each run's curve back from the Curves sheet: None for a run whose row is blank, None for a blank point.

    A row belongs to the run of its run order, so a sheet sorted in Excel still finds its runs; without run
    orders, the rows are the runs in the run sheet's order.
    """
    if sheet is None:
        return [None] * len(runs)
    columns = [c for c in sheet.columns if _number(c) is not None]
    points = curve["argument"]["values"]
    if len(columns) != len(points) or not np.allclose([float(c) for c in columns], points, rtol=1e-9):
        raise ValueError("The Curves sheet's columns are not the points along the curve this study reads it at.")
    values = sheet[columns].apply(pd.to_numeric, errors="coerce")
    if RUN_ORDER in sheet.columns and RUN_ORDER in runs.columns:
        values.index = pd.to_numeric(sheet[RUN_ORDER], errors="coerce")
        if values.index.has_duplicates:
            raise ValueError("The Curves sheet lists one run order twice: each run has one row there.")
        values = values.reindex(pd.to_numeric(runs[RUN_ORDER], errors="coerce"))
    elif len(values) != len(runs):
        raise ValueError(f"The Curves sheet has {len(values)} rows for {len(runs)} runs.")
    return [
        None if row.isna().all() else [None if pd.isna(v) else float(v) for v in row] for _, row in values.iterrows()
    ]


def analyze(request: dict) -> dict:
    """Fit the model to the completed runs of an uploaded workbook.

    Factors are coded to -1 / +1 from the ranges stored in the workbook, so the
    coefficients are comparable with each other whatever the factors' units.
    Rows with an empty response are left out and reported, so a partly filled
    workbook can be analyzed as the runs come in.
    """
    runs, stored, _ = _read_workbook(base64.b64decode(request["xlsx_base64"]))
    # A workbook can arrive from anywhere: its specification is checked as data. ``response`` names the response to
    # analyze, by its column; the first without it.
    checked = _checked_spec(stored)
    runs, _ = _on_model_scale(runs, checked)
    spec = _for_response(checked, request.get("response"))
    return _analysis(runs, spec, request.get("model") or spec.get("analysis_model") or spec["model"])


def _runs_lacking(pending: list[int], aside: Collection[int], failed: Collection[int] = ()) -> str:
    """Say which runs a fit lacks, by their run order: those still to do, those set aside, and those that failed."""
    waiting = [run for run in pending if run not in aside]
    held = [run for run in pending if run in aside]
    lacking = [("Still to run", waiting), ("Set aside", held), ("Failed", list(failed))]
    return "".join(f" {words}: {', '.join(map(str, runs))}." for words, runs in lacking if runs)


def _without_result(runs: pd.DataFrame, done: pd.Series, failed: Collection[int]) -> tuple[list[int], list[int]]:
    """Return the run orders of the runs without a result: those still to do, then those that failed.

    ``failed`` holds the run orders of the runs that failed. Such a run has no result and will have
    none, so it is named apart from a run still to do.
    """
    if RUN_ORDER not in runs:
        return [], []
    order = runs.loc[~done, RUN_ORDER].astype(int).tolist()
    return [run for run in order if run not in failed], [run for run in order if run in failed]


def _failed_orders(runs: pd.DataFrame) -> set[int]:
    """Return the run orders of the runs that failed, read before :func:`_design_runs` drops the column marking them."""
    return set(runs.loc[_failed(runs), RUN_ORDER].astype(int)) if RUN_ORDER in runs else set()


def _analysis(
    runs: pd.DataFrame,
    spec: dict,
    model: str,
    truth: list[dict] | None = None,
    *,
    control: object = None,
    aside: Collection[int] = (),
) -> dict:
    """Fit the model to the completed runs of a run sheet, from a workbook or from the page.

    With the true process the results were simulated from, each coefficient also
    carries the true value of what it estimates (see :func:`_add_true_values`). A study of
    one categorical factor of three levels or more compares each level with ``control``,
    one of its levels, the first unless named (see :func:`_comparison`). ``aside`` holds the
    run orders the reader set aside from this fit: they come without a result, as runs still
    to do, and a refusal for too few runs names them apart.
    """
    runs, failed = _design_runs(runs), _failed_orders(runs)  # the failed runs are read before the column goes
    if _mixture(spec):
        return _mixture_analysis(runs, spec, model, truth, aside, failed)
    response = spec["response"]
    factors = spec["factors"]
    names = [f["name"] for f in factors]
    categorical = _categorical_names(spec)
    name = _model_name(model)
    model = _checked_model(model, names, categorical)
    fitted, columns = _fitted_model(model, spec)
    missing_cols = [c for c in [*names, *_grouping_columns(spec), response] if c not in runs.columns]
    if missing_cols:
        raise ValueError(f"The Runs sheet is missing column(s): {', '.join(missing_cols)}.")

    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna()
    pending, failed = _without_result(runs, done, failed)

    coded = _design_frame(runs, spec, columns)[done].reset_index(drop=True)
    n_terms = _n_coefficients(model, spec)
    if (pending or failed) and done.sum() < n_terms:
        complete = int(done.sum())
        raise ValueError(
            f"The {name} model has {n_terms} coefficients, so it needs at least {n_terms} "
            f"completed runs, and {complete} {'is' if complete == 1 else 'are'} complete."
            f"{_runs_lacking(pending, aside, failed)}"
        )

    y_done = y[done].reset_index(drop=True).rename(response)
    if "kind" in (spec.get("response_info") or {}):
        return {
            "spec": spec,
            "model": model if isinstance(model, str) else CHOSEN,
            "n_completed": int(done.sum()),
            "pending_runs": pending,
            "failed_runs": failed,
            **_glm_analysis(coded, y_done, spec, (fitted, columns, categorical), runs[done]),
        }
    fit = _fit_estimable(coded, y_done, fitted, columns, categorical)
    out, fit, split = _judged(coded.assign(**{response: y_done}), fit, runs[done], spec)
    zero = ROUND_OFF * float(y[done].abs().max())
    transform = _transform_of(spec)  # the runs hold the response on its model's scale (see _on_model_scale)
    raw = y if transform is None else y.map(lambda v: _put_back(v, transform) if pd.notna(v) else np.nan)
    coefficients = _with_verdicts(
        [
            {
                **c,
                "coefficient": _snapped(c["coefficient"], zero),
                "label": _level_words(fit["labels"].get(c["term"], _pretty(c["term"])), spec),
                "aliases": fit["chains"].get(c["term"], []),
                "block": _block_contrast(c["term"], columns),
                "vif": fit["vifs"].get(c["term"]),  # none for the intercept
                # On the log scale a main effect is a ratio: the response's median from the factor's low to its high.
                **(
                    {"ratio": _put_back(2 * c["coefficient"], "log") if c["term"] in names else None}
                    if transform == "log"
                    else {}
                ),
            }
            for c in out.get("coefficients", [])
        ],
        spec,
    )
    lenth = fit["lenth"]
    if lenth:  # an effect is twice its coefficient at most, so twice the coefficients' round-off
        lenth["effects"] = [{**e, "effect": _snapped(e["effect"], 2 * zero)} for e in lenth["effects"]]
    if truth and transform is None:  # a simulated process is in the response's units, not on a transform's scale
        _add_true_values(coefficients, coded, fit["formula"], _true_coefficients(truth, columns))
    anova = [{**a, "source": fit["labels"].get(a["source"], _pretty(a["source"]))} for a in out.get("anova_table", [])]
    if columns != names:  # a factor of several levels is tested as one term, over its contrasts together
        anova = _grouped_anova(anova, coded, y_done, fit["formula"], spec, exact=bool(out["no_noise"]))
    anova = [{**a, "source": _level_words(a["source"], spec)} for a in anova]
    notes = [_level_words(note, spec) for note in fit["notes"]] + [n for n in (fit["lone_blocks"],) if n]
    order = runs.loc[done, "Run order"].astype(int).tolist() if "Run order" in runs else None
    comparison = _comparison(  # of the results as measured, in the response's units, with or without a transform
        _coded(runs, factors)[done].reset_index(drop=True),
        raw[done].to_numpy(dtype=float),
        spec,
        order,
        control,
        runs.loc[done, BLOCK].tolist() if _blocked(spec) else None,
    )
    notes += _compared_as_measured(spec, transform) if comparison else []
    if comparison and comparison["difference"] and truth:  # a two-level factor's coefficient is half its difference
        true = next((c.get("true_value") for c in coefficients if c["term"] == names[0]), None)
        comparison["difference"]["true"] = None if true is None else 2 * true
    diagnostics = _diagnostics(coded, y_done, fit["formula"], order, out)
    terms = _model_terms(model, names, categorical)
    if spec["design_type"] == "taguchi" and not any(":" in term for term in terms):
        # A model with interactions has the alias chains' note instead.
        estimates = "main effects and squares" if any(term.startswith("I(") for term in terms) else "main effects"
        notes = [TAGUCHI_NOTE.format(estimates=estimates), *notes]
    return {
        "spec": spec,
        "model": model if isinstance(model, str) else CHOSEN,
        "formula": fit["formula"],  # what was fitted: the model, less what the design cannot estimate
        "n_completed": int(done.sum()),
        "pending_runs": pending,
        "failed_runs": failed,
        "summary": out["model_summary"],
        "coefficients": coefficients,
        "anova": anova,
        "lack_of_fit": out.get("lack_of_fit"),
        "lenth": lenth,
        "not_estimable": [_level_words(_pretty(t), spec) for t in fit["not_estimable"]],
        "notes": notes,
        "lone_blocks": fit["lone_blocks"],
        "left_to_centers": fit["left_to_centers"] and _level_words(fit["left_to_centers"], spec),
        "equation": _equation(
            _scale_words(_response_words(spec)[0], transform), [c for c in coefficients if not c["block"]]
        ),
        "comparison": comparison,
        "transform": transform,
        "box_cox": _box_cox_hint(coded, raw[done].reset_index(drop=True).rename(response), fit, transform),
        "spread": _spread(_coded(runs, factors)[done].reset_index(drop=True), raw[done].to_numpy(float), spec, order),
        "diagnostics": diagnostics,
        "findings": _with_level_tests(
            _findings(spec, coefficients, out["model_summary"], lenth, out.get("lack_of_fit"), diagnostics), comparison
        ),
        "yates": _yates(_coded(runs, factors)[done].reset_index(drop=True), y_done, spec, transform),
        **split,
    }


def _typed_results(values: pd.Series, info: dict) -> pd.Series:
    """Read a workbook's results as the run sheet reads them (logic.js readResult), else as numbers.

    A pass and fail result may be typed "pass" or "fail" where each run tests one unit, or "18 of 20" with the
    number tested; it and a count may mark thousands with commas, "99,000". Text that is no result is a run not
    yet made, as for a measured amount. A number a result cannot be is kept, so that the analysis names its run
    (:func:`_checked_results`).
    """
    tested = info.get("trials") if info.get("kind") == "pass_fail" else None

    def whole(text: str) -> int:
        return int(text.replace(",", ""))

    def one(value: object) -> object:
        said = value.strip().lower() if isinstance(value, str) else None
        if said is None or "kind" not in info:
            return value
        if tested == 1 and said in PASS_FAIL_WORDS:
            return PASS_FAIL_WORDS[said]
        out_of = OUT_OF.fullmatch(said)
        if tested is not None and out_of and whole(out_of[2]) == tested:
            return whole(out_of[1])
        return whole(said) if re.fullmatch(WHOLE, said) else value

    return pd.to_numeric(values.map(one), errors="coerce")


def _result_takes(info: dict) -> str:
    """Say what a pass and fail result or a count takes, in the words of the run sheet (logic.js readResult)."""
    if info["kind"] == "count":
        return "takes a whole number of 0 or more"
    trials = info.get("trials", 1)
    return (
        "takes pass or fail, or 1 or 0"
        if trials == 1
        else f"takes how many of the {trials} units tested passed, from 0 to {trials}"
    )


def _checked_results(y: pd.Series, orders: list[int], spec: dict) -> None:
    """Refuse a pass and fail result or a count that is not one, naming its run, and results with nothing to fit."""
    info = spec["response_info"]
    label = _response_words(spec)[0]
    top = info.get("trials", 1) if info["kind"] == "pass_fail" else math.inf
    for run, value in zip(orders, y, strict=True):
        if not (float(value).is_integer() and 0 <= value <= top):
            raise ValueError(f"{label}, run {run}, holds {value:g}, and {_result_takes(info)}.")
    if (y == 0).all() or (y == top).all():
        said = {0: "Every unit failed", top: "Every unit passed"} if top < math.inf else {0: "Every count is 0"}
        raise ValueError(f"{said[float(y.iloc[0])]} in every run, so {label} shows no effect to fit.")


def _glm_analysis(
    coded: pd.DataFrame, y: pd.Series, spec: dict, model: tuple[Any, list[str], tuple[str, ...]], runs: pd.DataFrame
) -> dict[str, Any]:
    """Fit a pass and fail result or a count by a generalized linear model, as the Python code shown fits it.

    The terms are those of the model the design can estimate, found as for a measured amount (see
    :func:`_fit_estimable`); a pass and fail result is fitted by the binomial family with its ``trials``, a count by
    the Poisson family, each with its canonical link, on the factors in coded units. Each coefficient carries its
    ``ratio``: the odds ratio or the rate ratio per coded unit. ``fitted`` holds each run's result as a fraction
    passing or a count, with the model's mean there and its interval. ``runs`` are the run sheet's runs with a result.
    """
    orders = runs[RUN_ORDER].astype(int).tolist() if RUN_ORDER in runs else list(range(1, len(y) + 1))
    if _plot_columns(spec) or _transform_of(spec) is not None:  # a mixture's is refused in _mixture_analysis
        raise ValueError(
            "A pass and fail result or a count is not yet fitted for a mixture, for a design whose runs come in plots, "
            "or with a transform."
        )
    _checked_results(y, orders, spec)
    fitted, columns, categorical = model
    fit = _fit_estimable(coded, y, fitted, columns, categorical)
    info = spec["response_info"]
    trials = info.get("trials", 1)
    family = RESULT_KINDS[info["kind"]]
    simple = [f for f in spec["factors"] if not _several(f)]
    # Each factor of one column at its low and its high, the others at their middle (a factor of several levels's
    # contrasts at 0, the average of its levels): a leading factor's span. shortcut: a blocked design's points are
    # in its first run's block, as patsy takes no average block; upgrade when blocks are fitted with sum contrasts.
    points = coded.iloc[[0] * 2 * len(simple)].reset_index(drop=True)
    points[[name for name in columns if name in points]] = 0.0
    for i, f in enumerate(simple):
        points.loc[[2 * i, 2 * i + 1], f["name"]] = [-1.0, 1.0]
    with _listening():  # an overflow on the way to a refusal (see below) is not the reader's to read
        out = doe.analyze_experiment(
            coded,
            y,
            model=fit["formula"],
            analysis_type="glm",
            family=family,
            trials=trials if family == "binomial" and trials > 1 else None,
            coding="actual",
            significance_level=significance(),
            new_points=points,
        )
    glm = out["glm"]
    if "separation" in glm:  # the library names the runs by their rows in the coded settings
        runs = sorted(orders[row] for row in glm["separation"]["runs"])
        said = f"run {runs[0]}" if len(runs) == 1 else f"runs {_listed([str(run) for run in runs])}"
        # Its coefficients run off to infinity: the fit stops somewhere along the way, at numbers that mean nothing.
        raise ValueError(
            f"The results separate: the model fits {said} with a chance of exactly 0% or 100%, so its coefficients "
            "have no finite estimate. Choose a smaller model, or add runs where some units pass and some fail."
            if family == "binomial"
            else f"The results separate: the model fits {said} with a mean count of exactly 0, so its coefficients "
            "have no finite estimate. Choose a smaller model, or add runs where the count is above 0."
        )
    zero = ROUND_OFF * max(abs(c["coefficient"]) for c in glm["coefficients"])
    coefficients = [
        {
            **{key: c[key] for key in ("term", "std_error", "z_value", "p_value", "ci_low", "ci_high")},
            "coefficient": _snapped(c["coefficient"], zero),
            "label": _level_words(fit["labels"].get(c["term"], _pretty(c["term"])), spec),
            "aliases": fit["chains"].get(c["term"], []),
            "block": _block_contrast(c["term"], columns),
            "ratio": c["exp_coefficient"],
            "ratio_low": c["exp_ci_low"],
            "ratio_high": c["exp_ci_high"],
        }
        for c in glm["coefficients"]
    ]
    observed = y / trials if family == "binomial" else y
    spans = {f["name"]: glm["predictions"][2 * i : 2 * i + 2] for i, f in enumerate(simple)}
    return {
        "formula": fit["formula"],
        "family": family,
        "trials": trials if family == "binomial" else None,
        "coefficients": coefficients,
        "fit": {
            key: glm[key] for key in ("deviance", "null_deviance", "df_residual", "pearson_chi2", "goodness_of_fit")
        },
        "fitted": [
            {"run": run, "observed": float(seen), **row}
            for run, seen, row in zip(orders, observed, glm["fitted"], strict=True)
        ],
        "not_estimable": [_level_words(_pretty(t), spec) for t in fit["not_estimable"]],
        # A fit with no runs to spare is judged by Lenth's method under least squares; a binomial or Poisson model
        # fixes its dispersion, so its own tests stand without spare runs.
        "notes": [_level_words(note, spec) for note in fit["notes"] if note not in fit["saturated_notes"]],
        "equation": _equation(GLM_SCALE[family], [c for c in coefficients if not c["block"]]),
        "findings": _glm_findings(spec, coefficients, spans, glm, trials),
    }


def _glm_findings(
    spec: dict, coefficients: list[dict], spans: dict[str, list[dict]], glm: dict, trials: int
) -> list[dict[str, Any]]:
    """Find what a generalized linear model says, for the page to write in sentences (logic.findingWords).

    As for a measured amount (see :func:`_findings`), a factor is real through any term that holds it, and the factor
    that matters most moves the linear predictor furthest. Its finding, ``leads_mean``, gives the model's mean at the
    factor's low and high settings with the others at their middle: a chance of passing, or a count, as ``chance``
    says. The others real are ``also``, or ``none`` is; ``overdispersed`` says the runs vary more than the family
    allows, which a pass and fail result of one unit cannot show.
    """
    simple = {f["name"]: f for f in spec["factors"] if not _several(f)}
    by_term = {c["term"]: c for c in coefficients}
    judged = {c["term"]: c["p_value"] < significance() for c in coefficients if c["term"] != "Intercept"}
    chance = glm["family"] == "binomial"  # the mean is a chance of passing, else a count
    reach: dict[str, float] = {}
    for term, is_real in judged.items():
        for name in (n for n in _factors_of(term) if is_real and n in simple):
            reach[name] = max(reach.get(name, 0.0), _swing(term, by_term[term]["coefficient"]))
    found: list[dict[str, Any]] = []
    ranked = sorted(reach, key=lambda name: -reach[name])
    if ranked and judged.get(ranked[0]):
        first, low, high = ranked[0], *spans[ranked[0]]
        effect = {key: value for key, value in _effect(by_term[first], simple[first], spec).items() if key != "change"}
        mean = {"from": low["predicted"], "to": high["predicted"], "chance": chance}
        found.append({"kind": "leads_mean", **effect, **mean, "terms": [first]})
    elif ranked:  # through an interaction or a square alone: no chart or finding here shows how, so its terms say
        terms = [t for t, is_real in judged.items() if is_real and ranked[0] in _factors_of(t)]
        through = [by_term[t]["label"] for t in terms]
        found.append({"kind": "leads_through", "factor": ranked[0], "through": through, "terms": terms})
    steady = [{"name": n, "up": by_term[n]["coefficient"] > 0} for n in ranked[1:] if judged.get(n)]
    if steady:
        found.append({"kind": "also", "factors": steady, "terms": [one["name"] for one in steady]})
    if not ranked and any(name in judged for name in simple):
        found.append({"kind": "none"})
    pearson = glm["goodness_of_fit"]["pearson"]["p_value"]
    if (not chance or trials > 1) and pearson is not None and pearson < significance():
        found.append({"kind": "overdispersed", "chance": chance})
    return [{"terms": [], "picture": None, **finding} for finding in found]


def _yates(settings: pd.DataFrame, y: pd.Series, spec: dict, transform: str | None) -> dict | None:
    """Return Yates's algorithm on the corner runs of a two-level full factorial, for a check by hand (#803).

    The corners are the runs with every factor at -1 or +1; a corner run more than once enters as the average of its
    runs, and the other runs (center runs, runs made at other settings) are left out. ``None`` when the corners are
    not every run of the full factorial in all the factors, as in a fraction, a design at three levels or more, or a
    study with a corner still to run. The response is on the scale its model is fitted on, and named so.
    """
    names = list(settings.columns)
    response = _scale_words(_response_words(spec)[0], transform)
    corner = (settings.abs() - 1).abs().le(1e-9).all(axis=1)
    if not names or not corner.any():
        return None
    at = settings[corner].round().astype(int)
    averaged = y[corner].groupby([at[name] for name in names]).agg(["mean", "size"])
    if len(averaged) != 2 ** len(names):
        return None
    runs = averaged.index.to_frame(index=False).assign(**{response: averaged["mean"].to_numpy()})
    try:
        table = yates_table(runs, response, names)
    except ValueError:  # a factor named as a column the table adds, such as "effect"
        return None
    columns = [f"({j})" for j in range(1, len(names) + 1)]
    return {
        "factors": names,
        "response": response,
        "rows": [
            {
                "signs": [int(row[name]) for name in names],
                "response": float(row[response]),
                "columns": [float(row[c]) for c in columns],
                "effect": "Mean" if row["effect"] == "mean" else _pretty(row["effect"]),
                "estimate": float(row["estimate"]),
                "sum_sq": float(row["sum_sq"]),
            }
            for _, row in table.iterrows()
        ],
        "sums_of_squares": list(table.attrs["sum_of_squares"].values()),
        "replicates": sorted({int(n) for n in averaged["size"]}),
        "left_out": int((~corner).sum()),
    }


def _grouping_columns(spec: dict) -> list[str]:
    """Return the run sheet's columns that group a checked specification's runs: its blocks, its plots."""
    return [*([BLOCK] if _blocked(spec) else []), *_plot_columns(spec)]


def _judged(data: pd.DataFrame, fit: dict, runs: pd.DataFrame, spec: dict) -> tuple[dict, dict, dict]:
    """Return a fit's output, the fit and what the reply adds, each as its plots change it, if it has them.

    ``data`` holds the coded runs with a result and those results, and ``runs`` the same runs of the run sheet.
    """
    if not _plot_columns(spec) or fit["out"]["no_noise"]:
        return fit["out"], fit, {}
    split = _split_plot(data, fit, _plot_groups(runs, spec), spec)
    notes = [*fit["notes"], split["note"]]
    if split["told"] is None:
        return fit["out"], {**fit, "notes": notes}, {}
    told = {**split["told"], "tests": _split_tests(data, fit, runs, spec)}
    return {**fit["out"], **split["out"]}, {**fit, "notes": notes, "lenth": None}, {"split_plot": told}


#: The run sheet's column of plots each stratum of the library's split-plot fit is named for; the others are the runs.
PLOT_STRATA = {"whole_plot": WHOLE_PLOT, **{frame: column for column, frame in PLOT_FRAME.items()}}


def _plot_groups(runs: pd.DataFrame, spec: dict) -> dict[str, np.ndarray]:
    """Return each run's plot of each kind the specification has, by the library's name for the kind.

    A sub-plot is numbered apart in each whole plot, so sub-plot 1 of two whole plots is two sub-plots.
    """
    groups = {}
    for column in _plot_columns(spec):
        plots = pd.to_numeric(runs[column], errors="coerce")
        if plots.isna().any():
            raise ValueError(f"Each run needs a whole number in the {column} column.")
        groups[PLOT_FRAME[column]] = plots.astype(int).to_numpy()
    whole, sub = PLOT_FRAME[WHOLE_PLOT], PLOT_FRAME[SUB_PLOT]
    if sub in groups:
        groups[sub] = np.array(_numbered(list(zip(groups[whole], groups[sub], strict=True))))
    return groups


def _split_tests(data: pd.DataFrame, fit: dict, runs: pd.DataFrame, spec: dict) -> list[dict[str, Any]] | None:
    """Test each source of a split-plot fit, a factor of several levels as one, against the spread it meets.

    A source set once for each plot of a kind is tested against the spread from plot to plot of that kind, on
    those plots' degrees of freedom, and the others against the spread from run to run (Satterthwaite's degrees
    of freedom, as the library gives them). The fit names a factor of several levels by its contrasts, one
    column each, so the library is asked again with that factor's labels in their place, which it tests as one
    term. ``data`` holds the coded runs with a result and those results, ``runs`` the same runs of the run sheet.

    shortcut: none for a model with a nested factor, whose indicators have no factor of their own to stand for
    them; group its indicators by their source if such a design is ever made hard to change.
    """
    terms = [t.strip() for t in fit["formula"].split("+")]
    if any(INDICATOR_JOIN in term for term in terms):
        return None
    frame = data.copy()
    for f in spec["factors"]:
        if _several(f):
            frame = frame.drop(columns=_contrast_names(f)).assign(**{f["name"]: runs[f["name"]].astype(str).to_numpy()})
    names = [f["name"] for f in spec["factors"]]
    sources = dict.fromkeys(_source_of(t, spec) for t in terms if t != BLOCK and not _block_contrast(t, names))
    groups = _plot_groups(runs, spec)
    with _listening():
        found = doe.analyze_experiment(
            frame.assign(**groups),
            model=" + ".join([*([BLOCK] if BLOCK in terms else []), *sources]),
            analysis_type="split_plot",
            coding="actual",
            whole_plot=list(groups) if len(groups) > 1 else PLOT_FRAME[WHOLE_PLOT],
            response_column=str(data.columns[-1]),
            significance_level=significance(),
        )["split_plot"]
    exact = _agree_in_plots(data, fit["out"], groups, list(data.columns[:-1]))
    return [
        {
            "source": "Blocks" if t["source"] == BLOCK else _level_words(_pretty(t["source"]), spec),
            "df": int(t["df"]),
            "df_error": float(t["df_denominator"]),
            "F": None if exact and t["stratum"] not in PLOT_STRATA else float(t["F"]),
            "p_value": None if exact and t["stratum"] not in PLOT_STRATA else float(t["p_value"]),
            "against": PLOT_SPREADS.get(PLOT_STRATA.get(t["stratum"], ""), "runs"),
        }
        for t in found["tests"]
    ]


def _agree_in_plots(data: pd.DataFrame, out: dict, groups: dict[str, np.ndarray], names: list[str]) -> bool:
    """Say whether the model, beside a level for each plot, fits every result exactly: no run-to-run noise is left.

    REML then stops at some small spread of its own, which is no estimate of one.
    """
    plots = pd.DataFrame(groups).astype(str)
    terms = _model_matrix(data[names], [c["term"] for c in out["coefficients"]], names)
    matrix = np.column_stack([terms, pd.get_dummies(plots, dtype=float).to_numpy()])
    y = data.iloc[:, -1].to_numpy(dtype=float)
    left = y - matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
    return _rank(matrix) < len(y) and _rounding(float(np.abs(left).max()), y)


def _split_plot(data: pd.DataFrame, fit: dict, groups: dict[str, np.ndarray], spec: dict) -> dict[str, Any]:
    """Judge each coefficient of a design with factors that are hard to change against the spread it meets.

    Such a factor is set once for a plot, a group of runs, so its coefficient moves with the spread from plot
    to plot, which is larger than the spread from run to run. The library fits the spreads (REML) and gives
    each coefficient its own standard error and degrees of freedom. ``data`` holds the coded runs and their
    results, ``fit`` the ordinary fit of them, and ``groups`` each run's plot of each kind (:func:`_plot_groups`).
    The reply's ``out`` holds the coefficients so judged, in place of the ordinary fit's, and no ANOVA table or
    lack-of-fit test, which have one error only; ``told`` is what the page shows of the spreads, and ``note``
    says it in a sentence. While the results are too few for the spreads, the ordinary fit stands, ``told`` is
    None and the note says what that means.

    shortcut: the residuals, the predictions and the settings Learn finds still come from the ordinary fit, which
    the page says beside each (best.js groupsLeftOut);
    use the split-plot fit there when its estimates differ from the ordinary ones by more than their errors.
    """
    options, columns = spec["options"], _plot_columns(spec)
    found = None
    if all(1 < len(set(plots)) < len(plots) for plots in groups.values()):
        try:
            with _listening():
                found = doe.analyze_experiment(
                    data.assign(**groups),
                    model=fit["formula"],
                    analysis_type="split_plot",
                    coding="actual",
                    whole_plot=list(groups) if len(groups) > 1 else PLOT_FRAME[WHOLE_PLOT],
                    response_column=str(data.columns[-1]),
                    significance_level=significance(),
                )["split_plot"]
        except (ValueError, np.linalg.LinAlgError):
            found = None
    if found is None:
        return {"out": {}, "note": _too_few_plots(options, columns), "told": None}
    by_term = {c["term"]: c for c in found["coefficients"]}
    keys = ("coefficient", "std_error", "t_value", "p_value", "ci_low", "ci_high")
    coefficients = [
        {**c, **{key: by_term[c["term"]][key] for key in keys}, "stratum": by_term[c["term"]]["stratum"]}
        if c["term"] in by_term
        else c
        for c in fit["out"].get("coefficients", [])
    ]
    # The key is written in two parts: the library's analysis of the same name, of the sources of variation, is one
    # the app does not offer, and the feature list is checked against this file for it.
    components = found["variance_" + "components"]
    names = [f["name"] for f in spec["factors"]]
    plots = []
    for column in columns:
        stratum = PLOT_FRAME[column] if len(columns) > 1 else "whole_plot"
        terms = dict.fromkeys(  # by source, one name for a factor of several levels, and no block
            _pretty(_source_of(c["term"], spec))
            for c in coefficients
            if c.get("stratum") == stratum and c["term"] != "Intercept" and not _block_contrast(c["term"], names)
        )
        n = found["n_whole_plots"]
        plots.append(
            {
                "column": column,
                "n": int(n[stratum] if isinstance(n, dict) else n),
                "sd": math.sqrt(max(components[stratum], 0.0)),
                "terms": list(terms),
            }
        )
    within = math.sqrt(components["residual"])
    if _agree_in_plots(data, fit["out"], groups, list(data.columns[:-1])):  # nothing to judge the run-to-run terms by
        within = 0.0
        coefficients = [c if c.get("stratum") in PLOT_STRATA else _unjudged(c) for c in coefficients]
    out = {"coefficients": coefficients, "anova_table": [], "lack_of_fit": None}
    note = _plots_judged(options, plots, within)
    if len(plots) == 1:  # the blocks are said apart, in the note on them
        told = {
            "hard_to_change": options["hard_to_change"],
            "n_whole_plots": plots[0]["n"],
            "sd_whole_plot": plots[0]["sd"],
            "sd_run": within,
            "whole_plot_terms": plots[0]["terms"],
        }
    else:
        told = {**{key: options[key] for key in PLOT_OPTIONS}, "plots": plots, "sd_run": within}
    return {"out": out, "note": note, "told": told}


def _too_few_plots(options: dict, columns: list[str]) -> str:
    """Say that the results so far are too few to judge the factors set once for each plot against their spreads."""
    hard = [*options.get("very_hard_to_change", []), *options["hard_to_change"]]
    if len(columns) == 1:
        set_once = f"{_listed(hard)} {'was' if len(hard) == 1 else 'were'} set once for each whole plot"
        spread = "the spread from whole plot to whole plot"
    else:
        set_once = f"{_listed(hard)} were set once for each {columns[0].lower()} or {columns[1].lower()}"
        spread = f"the spreads between the {PLOT_SPREADS[columns[0]]} and between the {PLOT_SPREADS[columns[1]]}"
    return (
        f"{set_once}, and the results so far are too few to judge {'it' if len(hard) == 1 else 'them'} against "
        f"{spread}. Every term is judged against one spread for now, which makes a factor that is hard to change "
        "look more certain than it is."
    )


def _plots_judged(options: dict, plots: list[dict[str, Any]], within: float) -> str:
    """Say how much the results differ between the plots of each kind and from run to run, and what is judged how."""
    if len(plots) == 1:
        hard, (plot,) = options["hard_to_change"], plots
        head = (
            f"{_listed(hard)} {'was' if len(hard) == 1 else 'were'} set once for each of the {plot['n']} whole plots. "
            f"The results differ from whole plot to whole plot by a standard deviation of {plot['sd']:.3g}, and from "
            f"run to run inside one by {within:.3g}. "
        )
    else:
        very, hard = options["very_hard_to_change"], options["hard_to_change"]
        outer, inner = plots
        each = [f"{p['column'].lower()} to {p['column'].lower()}" for p in plots]
        head = (
            f"{_listed(very)} {'was' if len(very) == 1 else 'were'} set once for each of the {outer['n']} "
            f"{PLOT_SPREADS[outer['column']]}, and {_listed(hard)} once for each of the {inner['n']} "
            f"{PLOT_SPREADS[inner['column']]}. The results differ from {each[0]} by a standard deviation of "
            f"{outer['sd']:.3g}, from {each[1]} by {inner['sd']:.3g}, and from run to run by {within:.3g}. "
        )
    said = [(p["terms"], order) for p, order in zip(plots, ("first", "second"), strict=False) if p["terms"]]
    last = "second" if len(plots) == 1 else "third"
    if not said:
        return f"{head}Every term is judged against the {last}."
    (terms, order), *more = said
    others = "".join(f"{_listed(t)} against the {o}, " for t, o in more)
    verb = "is" if len(terms) == 1 else "are"
    return f"{head}{_listed(terms)} {verb} judged against the {order}, {others}and every other term against the {last}."


#: A factor whose variance inflation factor is past this moved with the others too closely to be judged alone.
TANGLED_VIF = 10.0


def _diagnostics(
    coded: pd.DataFrame, y: pd.Series, formula: str, order: list[int] | None, out: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """Return what the fitted model says of each run: its fitted value, residual, leverage and Cook's distance.

    None when the model uses every run: there is then no residual to judge.

    ``studentized`` is the residual in standard deviations, with the run itself left out of the fit that
    estimates them. It follows Student's t when the run is like the others, so ``unusual`` marks a run past
    the t value that one of the study's runs in :func:`significance` would pass by chance (the Bonferroni outlier
    test): a fixed limit of 3 would mark runs of a small study that are nothing out of the way. Each run is named
    by its place in the order the runs were made, and the values are on the model's scale. Where the fit ``out``
    has ``no_noise`` the residuals are rounding: each is 0, and none is judged.
    """
    residual_df, exact = int(out["model_summary"]["df_residual"]), bool(out["no_noise"])
    if residual_df < 1:
        return None
    with warnings.catch_warnings():
        # Its tests of the residuals as a whole, which the page does not show, warn when the runs are few.
        warnings.simplefilter("ignore")
        found = doe.analyze_experiment(
            coded,
            y,
            model=formula,
            analysis_type="residual_diagnostics",
            coding="actual",
            significance_level=significance(),
        )
    found = found["residual_diagnostics"]

    def finite(value: float | None) -> float | None:
        return float(value) if value is not None and math.isfinite(value) else None

    n = len(y)
    limit = float(t_distribution.ppf(1 - significance() / (2 * n), residual_df - 1)) if residual_df > 1 else math.inf
    rows = []
    for i in range(n):
        studentized = None if exact else finite(found["externally_studentized_residuals"][i])
        rows.append(
            {
                "run": order[i] if order else i + 1,
                "fitted": finite(found["fitted_values"][i]),
                "residual": 0.0 if exact else finite(found["residuals"][i]),
                "studentized": studentized,
                "leverage": finite(found["leverage"][i]),
                "cooks": None if exact else finite(found["cooks_distance"][i]),
                "unusual": studentized is not None and abs(studentized) > limit,
            }
        )
    return rows


def _real(coefficient: dict, beyond_margin: dict[str, bool]) -> bool | None:
    """Say whether an effect stands out from the noise: by its p-value, else by Lenth's margin; None when untested."""
    p = coefficient.get("p_value")
    if p is not None and math.isfinite(p):
        return p < significance()
    return beyond_margin.get(coefficient["term"])


def _effect(coefficient: dict, factor: dict, spec: dict) -> dict[str, Any]:
    """Return what a factor does to the response from its low setting to its high one, on average over the others.

    ``up`` says whether the response rises. ``change`` is by how much, in the response's units; on the log scale
    ``ratio`` is the factor it is multiplied or divided by instead; on another scale the change in the
    response's units depends on where the other factors are set, and neither is given.
    """
    transform = _transform_of(spec)
    change = 2 * coefficient["coefficient"]
    effect: dict[str, Any] = {
        "factor": factor["name"],
        "categorical": _categorical(factor),
        "low": factor["low"],
        "high": factor["high"],
        "factor_units": factor.get("units") or "",
        "up": change > 0,
    }
    if transform == "log":
        effect["ratio"] = max(coefficient["ratio"], 1 / coefficient["ratio"])
    elif transform is None:
        effect["change"] = abs(change)
    return effect


def _fit_findings(
    summary: dict, lenth: dict | None, lack_of_fit: dict | None, diagnostics: list[dict] | None
) -> list[dict[str, Any]]:
    """Find how well the model fits, whether a term may be missing, and which runs to look at again.

    A fit whose predictions change over the runs by too little, against their standard error, to read its surface
    is ``imprecise`` (the library's ``adequate_precision`` below its threshold, #797 R1).
    """
    found: list[dict[str, Any]] = []
    if summary["df_residual"] > 0:
        if summary["mse_residual"] is None:  # see _noise_judged
            found.append({"kind": "exact", "alike": summary["response_min"] == summary["response_max"]})
        unseen = summary.get("r_squared_pred")
        found.append(
            {"kind": "fit", "explained": summary["r_squared"], "unseen": None if unseen is None else max(unseen, 0)}
        )
        # Box and Wetz's check, at the library's own threshold: below it the surface is not known well enough to read.
        # Results that are all the same have no variation to explain, and their ratio is one of round-off.
        precision = summary.get("adequate_precision")
        varies = summary["r_squared"] is not None and math.isfinite(summary["r_squared"])
        # The module loads statsmodels, which the page installs only for a fit; the fit is made by the time it is read.
        from process_improve.experiments._analyses._shared import precision_note  # noqa: PLC0415

        if precision is not None and varies and precision_note(precision):
            found.append({"kind": "imprecise", "precision": precision})
    else:
        found.append({"kind": "saturated", "lenth": bool(lenth)})
    if lack_of_fit and lack_of_fit.get("significant"):
        found.append({"kind": "lack_of_fit"})
    unusual = [d["run"] for d in diagnostics or [] if d["unusual"]]
    if unusual:
        found.append({"kind": "unusual", "runs": unusual})
    return found


#: A fitted term that is a factor's square, as the library names it: ``I(T ** 2)``.
_SQUARE = re.compile(r"I\((.+) \*\* 2\)")


def _factors_of(term: str) -> list[str]:
    """Name the factors a fitted term holds: one for a main effect or a square, two or three for an interaction."""
    squared = _SQUARE.fullmatch(term)
    return [squared[1]] if squared else term.split(":")


def _swing(term: str, coefficient: float) -> float:
    """Return how far a term moves the response over the factors' ranges: a square from the center to an end."""
    return abs(coefficient) if _SQUARE.fullmatch(term) else 2 * abs(coefficient)


#: The verdicts on an effect against the smallest change worth finding, in the order the findings say them.
VERDICTS = ("matters", "cannot_tell", "too_small")


def _verdict(coefficient: dict, worth: float) -> str | None:
    """Judge an effect's interval, in the response's units over its factors' ranges, against the change worth finding.

    The interval is the coefficient's, at the study's significance level, times the term's swing (see :func:`_swing`).
    ``matters`` when it lies wholly beyond the change, on one side of zero; ``too_small`` when it lies wholly inside
    the band from minus to plus the change, so the runs leave out every change worth finding; and ``cannot_tell`` when
    it crosses an edge of the band, which more runs would settle. None for a term with no interval: the fit uses every
    run.
    """
    low, high = coefficient.get("ci_low"), coefficient.get("ci_high")
    if low is None or high is None or not math.isfinite(low) or not math.isfinite(high):
        return None
    span = _swing(coefficient["term"], 1.0)
    low, high = span * low, span * high
    if low >= worth or high <= -worth:
        return "matters"
    return "too_small" if -worth < low and high < worth else "cannot_tell"


def _with_verdicts(coefficients: list[dict], spec: dict) -> list[dict]:
    """Give each effect its verdict against the smallest change worth finding, when the reader gave one.

    Only an effect in the response's own units is judged, so none is on a transform's scale. The intercept, a block
    and a term of a factor of three levels or more, which has no one effect, have none.
    """
    worth = (spec.get("response_info") or {}).get("smallest_change")
    if not worth or _transform_of(spec) is not None:
        return coefficients
    simple = {f["name"] for f in spec["factors"] if not _several(f)}

    def judged(c: dict) -> bool:
        return c["term"] != "Intercept" and not c.get("block") and set(_factors_of(c["term"])) <= simple

    return [{**c, "verdict": _verdict(c, worth) if judged(c) else None} for c in coefficients]


def _verdict_findings(coefficients: list[dict], spec: dict) -> list[dict[str, Any]]:
    """Find, for each verdict an effect has, the effects that have it, named as the table of coefficients names them."""
    worth = (spec.get("response_info") or {}).get("smallest_change")
    found = []
    for verdict in VERDICTS:
        terms = [c for c in coefficients if c.get("verdict") == verdict]
        if terms:
            found.append(
                {
                    "kind": "verdict",
                    "verdict": verdict,
                    "worth": worth,
                    "terms": [c["term"] for c in terms],
                    "names": [c["label"] for c in terms],
                }
            )
    return found


def _leading_finding(first: str, by_term: dict, judged: dict, simple: dict, spec: dict) -> list[dict[str, Any]]:
    """Find which factor matters most, and by how much when it moves the response steadily across its range.

    A factor may matter most through its square or an interaction while its own main effect is nothing to speak
    of: the response then does not rise or fall steadily with it, and no one amount says what it does.
    """
    if not judged.get(first):
        return [{"kind": "leads_unsteadily", "factor": first}]
    found: list[dict[str, Any]] = [
        {"kind": "leads", **_effect(by_term[first], simple[first], spec), "terms": [first], "picture": "slope"}
    ]
    worth = (spec.get("response_info") or {}).get("smallest_change")
    # With an interval, the verdicts judge it against the change (see _verdict_findings), and say more than this.
    if worth and _transform_of(spec) is None and by_term[first].get("verdict") is None:
        change = abs(2 * by_term[first]["coefficient"])
        found.append(
            {
                "kind": "worth",
                "than": "more" if change > worth else "less" if change < worth else "same",
                "worth": worth,
            }
        )
    return found


def _shape_findings(judged: dict, simple: dict) -> list[dict[str, Any]]:
    """Find which effects depend on another factor, and over which factors the response curves."""
    found: list[dict[str, Any]] = []
    for term, is_real in judged.items():
        named = _factors_of(term)
        if not is_real or not set(named) <= set(simple):
            continue
        if _SQUARE.fullmatch(term):
            found.append({"kind": "curves", "factor": named[0], "terms": [term], "picture": "curve"})
        elif len(named) == len("ab"):
            found.append({"kind": "depends", "factor": named[0], "on": named[1], "terms": [term], "picture": "pair"})
    return found


def _stands_on(upper: str, lower: str) -> bool:
    """Say whether the term ``upper`` holds ``lower``: a square or an interaction holds each of its factors' effects."""
    return upper != lower and not _SQUARE.fullmatch(lower) and set(_factors_of(lower)) <= set(_factors_of(upper))


def _no_sign_finding(judged: dict, by_term: dict, simple: dict) -> list[dict[str, Any]]:
    """Find the fitted terms the test does not tell from the noise, named as the table of coefficients names them.

    A term a real one holds is not listed: a factor that acts through its square or an interaction does act. Nor
    is one that moved with other terms in these runs, which the runs cannot judge alone.
    """
    real = [term for term, is_real in judged.items() if is_real and term != "Intercept"]
    unclear = [
        term
        for term, is_real in judged.items()
        if is_real is False
        and term != "Intercept"
        and set(_factors_of(term)) <= set(simple)
        and (by_term[term].get("vif") or 0) <= TANGLED_VIF
        and not any(_stands_on(upper, term) for upper in real)
    ]
    if not unclear:
        return []
    return [{"kind": "no_sign", "terms": unclear, "names": [by_term[t]["label"] for t in unclear], "picture": "flat"}]


def _findings(
    spec: dict,
    coefficients: list[dict],
    summary: dict,
    lenth: dict | None,
    lack_of_fit: dict | None,
    diagnostics: list[dict] | None,
) -> list[dict[str, Any]]:
    """Find what the analysis says, from its numbers alone, for the page to write in sentences (logic.findingWords).

    Each finding is ``{"kind": ..., ...}``, in the order the page says them: which factor matters most and by
    how much (``leads``, or ``leads_unsteadily``; then ``worth``, against the change the reader said is worth
    finding, when no effect has an interval), which others are real (``also``) or that none is (``none``), which
    terms are not told from the noise at the study's level (``no_sign``), which effects matter, are too small to
    matter or cannot be told yet against that change (``verdict``, one for each, see :func:`_verdict`), which terms
    cannot be told from each other (``tangled``), which effects depend on another factor
    (``depends``), where the response curves (``curves``), how well the model fits (``fit``, or ``saturated``, and
    ``exact`` first where it fits every result, so that nothing can be tested),
    whether its predictions change too little over the runs to read its surface (``imprecise``),
    whether a term may be missing (``lack_of_fit``), and which runs to look at again (``unusual``). The same
    results give the same findings.

    Each finding also names the fitted ``terms`` it is about, none for one about the whole fit, and the
    ``picture`` the page draws beside its sentence from those terms' coefficients: a ``slope`` for a factor's own
    effect, a ``curve`` for a square, a ``pair`` of lines for two factors that act together, a ``flat`` line for
    terms not told from the noise, and none otherwise. A picture shows a finding; it does not make one.

    A factor matters through any term that holds it, so one whose square or interaction is real is never
    lost in the noise, and the factor that matters most is the one whose largest real term moves the response
    furthest. A factor of three levels or more has no one effect, and is left to its table.
    """
    simple = {f["name"]: f for f in spec["factors"] if not _several(f)}
    beyond = {e["term"]: bool(e["active_ME"]) for e in (lenth or {}).get("effects", [])}
    judged = {c["term"]: _real(c, beyond) for c in coefficients if c.get("coefficient") is not None}
    by_term = {c["term"]: c for c in coefficients}
    mains = [name for name in simple if judged.get(name) is not None]
    # How far each factor's largest real term moves the response, and all of its real terms together, which
    # settles a tie: none for a factor no real term holds.
    reach: dict[str, float] = {}
    total: dict[str, float] = {}
    for term, is_real in judged.items():
        if is_real and term != "Intercept":
            swing = _swing(term, by_term[term]["coefficient"])
            for name in (n for n in _factors_of(term) if n in simple):
                reach[name] = max(reach.get(name, 0.0), swing)
                total[name] = total.get(name, 0.0) + swing
    ranked = sorted(reach, key=lambda name: (-reach[name], -total[name]))
    found: list[dict[str, Any]] = []
    if ranked:
        first, *others = ranked
        found += _leading_finding(first, by_term, judged, simple, spec)
        steady = [{"name": n, "up": by_term[n]["coefficient"] > 0} for n in others if judged.get(n)]
        if steady:
            found.append(
                {"kind": "also", "factors": steady, "terms": [one["name"] for one in steady], "picture": "slope"}
            )
        found += _no_sign_finding(judged, by_term, simple)
    elif mains:
        found.append({"kind": "none"})
    found += _verdict_findings(coefficients, spec)
    tangled = [n for n in mains if n not in reach and (by_term[n].get("vif") or 0) > TANGLED_VIF]
    if tangled:
        found.append({"kind": "tangled", "factors": tangled})
    found += [*_shape_findings(judged, simple), *_fit_findings(summary, lenth, lack_of_fit, diagnostics)]
    return [{"terms": [], "picture": None, **finding} for finding in found]


def _with_level_tests(findings: list[dict[str, Any]], comparison: dict | None) -> list[dict[str, Any]]:
    """Say of an exact fit whether tests of the levels stand all the same: those of the arrangements and the ranks."""
    stands = bool(comparison and (comparison["difference"] or comparison["several"]))
    return [finding | {"tested": stands} if finding["kind"] == "exact" else finding for finding in findings]


def _compared_as_measured(spec: dict, transform: str | None) -> list[str]:
    """Say, when a transformed response's levels are compared, that the comparison is of the results as measured."""
    if transform is None:
        return []
    words, units = _response_words(spec)
    return [COMPARED_AS_MEASURED.format(units=units or "its own units", scale=_scale_words(words, transform))]


def _scale_words(name: str, transform: str | None) -> str:
    """Write the quantity a model is fitted to: the response's name, or its transform, such as ``ln(Yield)``."""
    return name if transform is None else TRANSFORMS[transform]["scale"].format(name)


def _box_cox_hint(coded: pd.DataFrame, raw: pd.Series, fit: dict, transform: str | None) -> dict[str, Any] | None:
    """Say what Box-Cox's lambda, for this model fitted to the results as measured, makes of a transform.

    ``lambda`` and its interval ``ci`` at the study's level; ``suggests``, the transform of :data:`TRANSFORMS` the
    interval holds nearest lambda (``log`` at 0, ``sqrt`` at 0.5, ``inverse`` at -1), or None when it holds 1, the
    results as they are, or none of them; and ``current``, the transform fitted. None when the method
    cannot be used: a result at 0 or below, or too few residual degrees of freedom to choose a power by,
    as the library judges.
    """
    try:
        with _listening():
            found = doe.analyze_experiment(
                coded,
                raw,
                model=fit["formula"],
                analysis_type="box_cox",
                coding="actual",
                significance_level=significance(),
            )
    except (ValueError, np.linalg.LinAlgError):
        return None
    found = found.get("box_cox") or {}
    if found.get("lambda") is None:  # the results or the model's residuals cannot choose one
        return None
    low, high = found["lambda_ci"]
    inside = [t for t, power in BOX_COX_POWERS.items() if low <= power <= high]
    suggests = (
        None if low <= 1 <= high or not inside else min(inside, key=lambda t: abs(BOX_COX_POWERS[t] - found["lambda"]))
    )
    return {"lambda": found["lambda"], "ci": [low, high], "suggests": suggests, "current": transform}


def _grouped_anova(
    rows: list[dict], frame: pd.DataFrame, y: pd.Series, formula: str, spec: dict, *, exact: bool
) -> list[dict]:
    """Test each term of a factor of several levels as one source, its contrasts together.

    The fit lists each contrast as a source of one degree of freedom. A factor of k levels is one
    source of k - 1, and so is its interaction with another factor. Its sum of squares is of Type II,
    as the fit's other rows are: how much the residual sum of squares grows when its columns are
    left out of the model without the terms that contain it (the catalyst's interaction with T,
    for the catalyst). Its F is that over its degrees of freedom, against the residual mean square
    of the whole model. An ``exact`` fit has none to test against.
    """
    terms = [t.strip() for t in formula.rsplit("~", maxsplit=1)[-1].split("+") if t.strip() and t.strip() != BLOCK]
    sources: dict[str, list[str]] = {}
    for term in terms:
        sources.setdefault(_source_of(term, spec), []).append(term)
    grouped = {source: members for source, members in sources.items() if len(members) > 1}
    # A source within a grouped one, as Supplier is within Supplier:Batch when Batch is nested in it, is
    # worked out here too: the fit cannot tell that Supplier_I1:Batch contains Supplier.
    inner = {s for s in sources if any(set(g.split(":")) > set(s.split(":")) for g in grouped)}
    grouped |= {source: sources[source] for source in inner}
    if not grouped:
        return rows
    full = _sse(frame, y, terms)
    residual = next((r for r in rows if r["source"] == "Residual"), None)
    df_resid = int(residual["df"]) if residual else len(y) - len(terms) - 1
    mse = full / df_resid if df_resid > 0 else math.nan
    from scipy import stats  # noqa: PLC0415 - scipy is loaded with the library

    out, done = [], set()
    for row in rows:
        source = "Residual" if row["source"] == "Residual" else _source_of(str(row["source"]), spec)
        members = grouped.get(source)
        if not members:
            out.append(row)
            continue
        if source in done:
            continue
        done.add(source)
        held = set(source.split(":"))
        kept = [t for t in terms if not set(_source_of(t, spec).split(":")) > held]  # the terms that contain it out
        ss = _sse(frame, y, [t for t in kept if t not in members]) - _sse(frame, y, kept)
        mean_sq = ss / len(members)
        f_value = mean_sq / mse if mse > 0 else math.nan
        p_value = float(stats.f.sf(f_value, len(members), df_resid)) if math.isfinite(f_value) else None
        out.append(
            {
                **row,
                "source": _pretty(source),  # written as the page writes an interaction, Catalyst·T
                "df": len(members),
                "sum_sq": ss,
                "mean_sq": mean_sq,
                "F": f_value,
                "p_value": p_value,
            }
        )
    return _untested_anova(out, y) if exact else out


def _source_of(term: str, spec: dict) -> str:
    """Name the source a fitted term belongs to, over the factors: ``Catalyst_L1:T`` is part of ``Catalyst:T``."""
    several = {f["name"] for f in spec["factors"] if _several(f)}
    categorical = set(_categorical_names(spec))

    def factor(part: str) -> str:
        stem, join, j = part.rpartition(LEVEL_JOIN)
        if join and stem in several and j.isdigit():
            return stem
        stem, join, j = part.rpartition(INDICATOR_JOIN)
        return stem if join and stem in categorical and j.isdigit() else part

    return ":".join(factor(part) for part in term.replace("·", ":").split(":"))


def _sse(frame: pd.DataFrame, y: pd.Series, terms: list[str]) -> float:
    """Return the residual sum of squares of a least-squares fit of these terms, an intercept and any blocks."""
    columns = [np.ones(len(frame))]
    for term in terms:
        square = re.fullmatch(r"I\((\w+) \*\* 2\)", term)
        values = frame[square.group(1)] ** 2 if square else frame[term.split(":")].prod(axis=1)
        columns.append(values.to_numpy(float))
    if BLOCK in frame.columns:
        columns += list(pd.get_dummies(frame[BLOCK], drop_first=True, dtype=float).to_numpy().T)
    x = np.column_stack(columns)
    fitted = x @ np.linalg.lstsq(x, y.to_numpy(float), rcond=None)[0]
    return float(((y.to_numpy(float) - fitted) ** 2).sum())


#: The most arrangements of the runs the randomization test counts: every one up to this many, else this many
#: drawn at random. Its interval, which counts every arrangement, is given only then.
ARRANGEMENTS = 200_000


def _comparison(
    coded: pd.DataFrame,
    y: np.ndarray,
    spec: dict,
    order: list[int] | None,
    control: object = None,
    blocks: list | None = None,
) -> dict | None:
    """Compare one factor's levels: each level's results, and the differences between them.

    Each level lists its runs (their run order and result), their average, standard deviation and the
    interval for the average from those runs alone. With the runs at the low and the high only, two
    or more at each, ``difference`` is the high's average less the low's, tested four ways: the
    t-test with one variance for both levels (the model's own test), Welch's t-test with each level's
    own variance, the randomization test, which counts the arrangements of the runs the random order
    could have made, and Wilcoxon's rank-sum test. A categorical factor run at three levels or more
    has ``several`` instead (:func:`_several_levels`). A study of more factors has none.

    Runs in ``blocks`` of two, one at each level, are pairs: the difference is taken within each pair, which
    leaves the blocks' effects out of it (see :func:`_paired_difference`). Runs in other blocks have no
    comparison: the model's analysis of variance, with its blocks, compares the levels. Runs that agree exactly at
    every level (in every pair, differences that agree) leave no noise for a t-test or an analysis of variance: they
    have the tests that need none, of the arrangements and of the ranks.
    """
    factors = spec["factors"]
    if len(factors) != 1:
        return None
    factor = factors[0]
    x = np.round(coded[factor["name"]].to_numpy(dtype=float), 6)
    pairs = _pairs(x, y, blocks) if blocks is not None else None
    if blocks is not None and pairs is None:
        return None
    runs = order if order is not None else list(range(1, len(y) + 1))
    levels = [
        _level(factor, setting, y[x == setting], [r for r, at in zip(runs, x, strict=True) if at == setting])
        for setting in np.unique(x)
    ]
    out: dict[str, Any] = {"factor": factor["name"], "levels": levels, "difference": None, "several": None}
    within = y - np.array([y[x == setting].mean() for setting in x]) if pairs is None else np.diff(pairs, axis=0)[0]
    exact = len(within) > 0 and _rounding(float(np.abs(within - within.mean()).max()), y)
    if exact and _rounding(float(np.abs(y - y.mean() if pairs is None else within).max()), y):
        return out  # every result, or every pair, is alike: there is no difference to test
    if len(levels) > 2 and _categorical(factor):  # two levels have their difference
        out["several"] = _several_levels(levels, control, exact=exact)
        return out
    seed = spec.get("options", {}).get("random_state", 0)
    if pairs is not None:
        out["difference"] = _paired_difference(*pairs, factor, seed, exact=exact) if len(pairs[0]) >= 2 else None
        return out
    low, high = y[x == -1], y[x == 1]
    if len(levels) == 2 and min(len(low), len(high)) >= 2:  # two levels, two runs each, for a variance
        out["difference"] = _difference(low, high, factor, seed, exact=exact)
    return out


def _pairs(x: np.ndarray, y: np.ndarray, blocks: list) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the low and the high result of each block that is a pair, in the blocks' order; None for other blocks.

    A pair is a block of two runs, one at each of the two levels. A block with one result in, its other run still
    to do, waits; any other block, such as two runs at one level, means the runs are not in pairs.
    """
    if not set(np.unique(x)) <= {-1.0, 1.0}:
        return None
    low, high = [], []
    for block in sorted(set(blocks)):  # in the blocks' order, as the code the page shows takes them
        at = [i for i, b in enumerate(blocks) if b == block]
        if len(at) == 1:
            continue
        if len(at) != 2 or sorted(x[at]) != [-1.0, 1.0]:  # a pair is two runs
            return None
        first, second = at if x[at[0]] < 0 else at[::-1]
        low.append(y[first])
        high.append(y[second])
    return np.array(low, dtype=float), np.array(high, dtype=float)


def _paired_difference(low: np.ndarray, high: np.ndarray, factor: dict, seed: int, *, exact: bool) -> dict[str, Any]:
    """Test the difference between a factor's high and low levels within each pair, three ways.

    Each pair's difference, its high result less its low, leaves out the block both runs share. The paired
    t-test asks whether the differences average zero, from their spread; the randomization test counts
    every pattern of signs the random choice, within each pair, of which run got which level could have
    made; Wilcoxon's signed-rank test does the same with the differences' ranks, ties at their average,
    so it is exact with ties too. Differences that agree (``exact``) have no spread for the t-test.
    """
    differences = high - low
    tests: list[dict[str, Any]] = []
    if not exact:
        paired = ttest_paired(pd.Series(differences), conflevel=confidence_level())
        tests.append(
            {
                "test": "paired",
                "statistic": float(paired["t value"]),
                "df": int(paired["Degrees of freedom"]),
                "ci_low": float(paired["ConfInt: Lo"]),
                "ci_high": float(paired["ConfInt: Hi"]),
                "p_value": float(paired["p value"]),
            }
        )
    found = randomization_test(differences, max_arrangements=ARRANGEMENTS, random_state=seed)
    interval: dict[str, Any] = {"ci_low": None, "ci_high": None, "confidence": None}
    if found["exact"]:
        with contextlib.suppress(ValueError):  # too few patterns of signs for the level: 5 pairs make 32
            made = randomization_interval(differences, confidence=confidence_level())
            interval = {k: made[k] for k in interval}
    tests.append(
        {
            "test": "sign_flip",
            "p_value": found["p_value_two_sided"],
            "n_arrangements": found["n_arrangements"],
            "exact": found["exact"],
            **interval,
        }
    )
    moved = differences[differences != 0]  # a pair that does not differ has no sign, and drops out
    ranks = pd.Series(np.abs(moved)).rank().to_numpy() * np.sign(moved)
    signed = randomization_test(ranks, max_arrangements=ARRANGEMENTS, random_state=seed) if len(ranks) else None
    tests.append(
        {
            "test": "signed_rank",
            "statistic": float(ranks[ranks > 0].sum()),
            "p_value": signed["p_value_two_sided"] if signed else 1.0,
            "exact": signed["exact"] if signed else True,
        }
    )
    labels = (factor["low"], factor["high"]) if _categorical(factor) else (_actual(factor, -1), _actual(factor, 1))
    return {
        "estimate": float(differences.mean()),
        "from": labels[0],
        "to": labels[1],
        "true": None,
        "paired": len(differences),
        "tests": tests,
    }


def _several_levels(levels: list[dict], control: object = None, *, exact: bool) -> dict[str, Any] | None:
    """Compare three levels or more: the one-way analysis of variance, Tukey's pairs, and Dunnett's against a control.

    Every test rests on the pooled standard deviation of the runs about their level's average. The
    F test asks whether the levels' averages differ at all. Tukey's intervals (``pairs``), one for
    each pair of levels, hold every difference between pairs together at the study's confidence
    level, from the studentized range of the k averages (Tukey and Kramer's, for levels of unequal runs). Dunnett's
    intervals (``versus``) compare each level with the control alone, so there are fewer of them and
    each is narrower; the control is the level named, the first unless another is. ``checks`` test what
    they assume (:func:`_level_checks`). None when the runs leave no degree of freedom for the error. Where the runs
    at each level agree (``exact``) there is no standard deviation to rest on: only the check of the ranks stands.
    """
    groups = [np.array([r["value"] for r in level["runs"]]) for level in levels]
    names = [level["level"] for level in levels]
    n = np.array([len(g) for g in groups])
    k, df = len(groups), int(n.sum()) - len(groups)
    if df < 1:
        return None
    if exact:
        return {"test": None, "pairs": [], "control": names[0], "versus": [], "checks": _level_checks(groups)}
    from scipy import stats  # noqa: PLC0415 - scipy is loaded with the library

    means = np.array([g.mean() for g in groups])
    mse = sum(float(((g - g.mean()) ** 2).sum()) for g in groups) / df
    s = math.sqrt(mse)
    grand = float(np.concatenate(groups).mean())
    between = float((n * (means - grand) ** 2).sum()) / (k - 1)
    f_value = between / mse if mse > 0 else math.inf
    test = {
        "f_value": f_value,
        "df_between": k - 1,
        "df_within": df,
        "p_value": float(stats.f.sf(f_value, k - 1, df)) if math.isfinite(f_value) else 0.0,
        "std_dev": s,
    }
    q = studentized_range_value(confidence_level(), k, df)
    pairs = []
    for i, j in itertools.combinations(range(k), 2):
        se = s * math.sqrt((1 / n[i] + 1 / n[j]) / 2)
        difference = float(means[j] - means[i])
        pairs.append(
            {
                "from": names[i],
                "to": names[j],
                "estimate": difference,
                "ci_low": difference - q * se,
                "ci_high": difference + q * se,
                "p_value": float(stats.studentized_range.sf(abs(difference) / se, k, df)) if se > 0 else 0.0,
            }
        )
    c = next((i for i, name in enumerate(names) if str(name) == str(control)), 0)
    others = [i for i in range(k) if i != c]
    d = _dunnett_critical(n[others], n[c], df)
    versus = []
    for i in others:
        se = s * math.sqrt(1 / n[i] + 1 / n[c])
        difference = float(means[i] - means[c])
        versus.append(
            {
                "level": names[i],
                "estimate": difference,
                "ci_low": difference - d * se,
                "ci_high": difference + d * se,
                "differs": bool(abs(difference) > d * se),
            }
        )
    checks = _level_checks(groups)
    return {"test": test, "pairs": pairs, "control": names[c], "versus": versus, "q": q, "d": d, "checks": checks}


def _level_checks(groups: list[np.ndarray]) -> list[dict[str, Any]]:
    """Check what the one-way analysis of variance assumes: Bartlett's test, then the Kruskal-Wallis test.

    Bartlett's test asks whether the runs at every level spread alike, as the noise pooled from them all
    takes them to; a level with one run, or with every result alike, has no spread to test, and leaves it
    out. The Kruskal-Wallis test is the analysis of variance of the results' ranks, which does not assume
    normal noise; results all alike leave it out too.
    """
    checks = []
    if all(len(np.unique(g)) > 1 for g in groups):
        checks.append({"test": "bartlett", **bartlett_test(*groups)})
    with contextlib.suppress(ValueError):  # every result alike: the ranks do not vary
        checks.append({"test": "kruskal_wallis", **kruskal_wallis_test(*groups)})
    keep = ("test", "statistic", "df", "p_value")
    return [{k: check[k] for k in keep} for check in checks]


def _dunnett_critical(runs: np.ndarray, control_runs: int, df: int) -> float:
    """Return Dunnett's critical value for levels of these runs against a control of ``control_runs``.

    Two comparisons with the control share its average, so they are correlated: level i's and level j's by
    sqrt(c_i c_j), with c_i = n_i / (n_i + n_0), which is one half when every level has as many runs as the
    control. The library's ``dunnett_value`` takes each level's c_i, so the value is exact for unequal runs too.
    """
    return dunnett_value(confidence_level(), len(runs), df, correlation=(runs / (runs + control_runs)).tolist())


def _level(factor: dict, setting: float, values: np.ndarray, runs: list[int]) -> dict[str, Any]:
    """Summarize one level's results: its runs, their average, standard deviation and the interval for the average."""
    name = _level_at(factor, setting) if _categorical(factor) else _actual(factor, setting)
    n = len(values)
    sd = _std_dev(values) if n > 1 else None
    half = float(_critical_t(n - 1) * sd / math.sqrt(n)) if sd else None  # results all alike give no interval
    mean = float(values.mean())
    return {
        "level": name,
        "coded": float(setting),
        "n": n,
        "mean": mean,
        "std_dev": sd,
        "ci_low": None if half is None else mean - half,
        "ci_high": None if half is None else mean + half,
        "runs": [{"run": r, "value": float(v)} for r, v in zip(runs, values, strict=True)],
    }


def _actual(factor: dict, coded: float) -> float:
    """Return a numeric factor's setting in its own units from its coded value."""
    return float(f"{(factor['low'] + factor['high']) / 2 + coded * (factor['high'] - factor['low']) / 2:.6g}")


def _critical_t(df: int) -> float:
    """Return the two-sided critical value of Student's t at :func:`confidence_level` on ``df`` degrees of freedom."""
    from scipy import stats  # noqa: PLC0415 - scipy is loaded with the library

    return float(stats.t.ppf(1 - (1 - confidence_level()) / 2, df))


def _difference(low: np.ndarray, high: np.ndarray, factor: dict, seed: int, *, exact: bool) -> dict[str, Any]:
    """Test the difference between a factor's high and low levels; see :func:`_comparison`.

    There are four ways, and two where the runs at each level agree (``exact``), which gives the t-tests no spread.
    """
    tests = []
    for name, equal in () if exact else (("pooled", True), ("welch", False)):
        found = ttest_independent(pd.Series(low), pd.Series(high), conflevel=confidence_level(), equal_var=equal)
        tests.append(
            {
                "test": name,
                "statistic": found["t value"],
                "df": found["Degrees of freedom"],
                "ci_low": found["ConfInt: Lo"],
                "ci_high": found["ConfInt: Hi"],
                "p_value": found["p value"],
            }
        )
    found = randomization_test(low, high, max_arrangements=ARRANGEMENTS, random_state=seed)
    interval: dict[str, Any] = {"ci_low": None, "ci_high": None, "confidence": None}
    if found["exact"]:
        with contextlib.suppress(ValueError):  # too few arrangements for the level: 3 runs each make 20
            made = randomization_interval(low, high, confidence=confidence_level())
            interval = {k: made[k] for k in interval}
    tests.append(
        {
            "test": "randomization",
            "p_value": found["p_value_two_sided"],
            "n_arrangements": found["n_arrangements"],
            "exact": found["exact"],
            **interval,
        }
    )
    ranks = rank_sum_test(low, high, max_arrangements=ARRANGEMENTS)
    exact = "exact_p_value_less" in ranks
    p = min(1.0, 2 * min(ranks["exact_p_value_less"], ranks["exact_p_value_greater"])) if exact else ranks["p_value"]
    tests.append({"test": "rank_sum", "statistic": ranks["rank_sum_y"], "p_value": p, "exact": exact})
    labels = (factor["low"], factor["high"]) if _categorical(factor) else (_actual(factor, -1), _actual(factor, 1))
    return {
        "estimate": float(high.mean() - low.mean()),
        "from": labels[0],
        "to": labels[1],
        "true": None,
        "tests": tests,
    }


def _snapped(value: float | None, zero: float) -> float | None:
    """Return 0 for a value no larger than ``zero``, the fit's round-off, and the value otherwise."""
    return 0.0 if value is not None and abs(value) <= zero else value


# --------------------------------------------------------------------------- the readings repeated at a setting
#: The signal-to-noise ratio each goal reads a setting's readings by, of Taguchi's three; to learn has none.
SN_KINDS = {"maximize": "larger", "minimize": "smaller", "target": "nominal"}

#: What each setting's readings are summed up as, and whether the higher (1) or the lower (-1) of it is the better.
SUMMARIES = {"mean": 0, "ln_std_dev": -1, "sn": 1}


def _spread(coded: pd.DataFrame, y: np.ndarray, spec: dict, order: list[int] | None) -> dict[str, Any] | None:
    """Sum up the results read more than once at a setting, and how each factor's levels move them.

    The runs at one setting, whatever their blocks, are readings of it. Each setting read twice or
    more gives its readings' ``mean``, standard deviation, its natural logarithm ``ln_std_dev`` and,
    for a response with a goal, Taguchi's signal-to-noise ratio ``sn`` (see :data:`SN_KINDS`). The
    response table, ``factors``, averages each summary over the settings at each level of a factor; a
    factor's ``delta`` of a summary is its largest average less its smallest, ``rank`` orders the
    factors by it (1 the largest), and ``best`` names the level of the smallest spread and of the
    highest ratio. For a target, ``adjustment`` names the factor that moves the mean most for its
    effect on the spread, each as a fraction of the largest; Taguchi's second step moves the mean to the
    target with it. A setting read once is left out, and ``left_out`` lists its runs. None unless two
    settings are read twice or more, and None for a study of one factor, whose comparison of its levels
    gives each level's mean and spread. A summary a setting cannot give, such as the ln s of readings
    that do not vary, is left out of the averages.
    """
    names = list(coded.columns)
    if len(names) < 2:
        return None
    runs = np.array(order if order is not None else range(1, len(y) + 1))
    kind = SN_KINDS.get((spec.get("response_info") or {}).get("goal", ""))
    groups = list(coded.round(9).groupby(names, sort=True).indices.values())  # equal settings agree to round-off
    kept = [rows for rows in groups if len(rows) > 1]
    if len(kept) < 2:
        return None
    summaries = [key for key in SUMMARIES if key != "sn" or kind]
    settings = [_readings_at(coded.iloc[rows[0]], y[rows], runs[rows], spec, kind) for rows in kept]
    frame = pd.DataFrame(
        [{**dict(zip(names, coded.iloc[rows[0]], strict=True)), **s} for rows, s in zip(kept, settings, strict=True)]
    )
    frame[summaries] = frame[summaries].astype(float)  # a summary a setting cannot give is NaN, left out of means
    zero = ROUND_OFF * frame[summaries].abs().max()  # a delta no larger is round-off: the levels tie
    factors = [_level_table(frame, f, summaries, zero) for f in spec["factors"]]
    ranks = pd.DataFrame([f["delta"] for f in factors]).rank(ascending=False, method="min")
    for f, (_, rank) in zip(factors, ranks.iterrows(), strict=True):
        f["rank"] = {key: None if pd.isna(r) else int(r) for key, r in rank.items()}
    return {
        "kind": kind,
        "settings": settings,
        "left_out": sorted(int(r) for rows in groups if len(rows) == 1 for r in runs[rows]),
        "factors": factors,
        "adjustment": _adjustment(factors) if kind == "nominal" else None,
    }


def _std_dev(values: np.ndarray) -> float:
    """Return the standard deviation of some results: 0 for results that are all alike, not their mean's rounding."""
    s = float(values.std(ddof=1))
    return 0.0 if _rounding(s, values) else s


def _readings_at(at: pd.Series, values: np.ndarray, runs: np.ndarray, spec: dict, kind: str | None) -> dict[str, Any]:
    """Sum up the readings at one setting: where it is, its runs, and its readings' mean, spread and ratio."""
    s = _std_dev(values)
    try:
        ratio = None if kind is None else float(signal_to_noise(values, kind))  # type: ignore[arg-type]
    except ValueError:  # readings the ratio has no meaning for: all alike, negative, or 0 where it divides by them
        ratio = None
    return {
        "settings": {f["name"]: _level_name(f, at[f["name"]]) for f in spec["factors"]},
        "runs": runs.tolist(),
        "n": len(values),
        "mean": float(values.mean()),
        "std_dev": s,
        "ln_std_dev": math.log(s) if s > 0 else None,
        "sn": ratio if ratio is not None and math.isfinite(ratio) else None,
    }


def _level_name(factor: dict, coded: float) -> object:
    """Name a factor's level at its coded setting: a category's label, or a number in the factor's own units."""
    return _level_at(factor, coded) if _categorical(factor) else _actual(factor, coded)


def _level_table(frame: pd.DataFrame, factor: dict, summaries: list[str], zero: pd.Series) -> dict[str, Any]:
    """Return a factor's row of the response table: each summary's average at each of its levels, delta and best.

    A delta no larger than ``zero``, the round-off of its summary, is 0, and levels that tie have no best.
    """
    by_level = frame.groupby(factor["name"], sort=True)
    means = by_level[summaries].mean()
    delta = means.max() - means.min()
    delta = delta.mask(delta <= zero, 0.0)  # one that no setting gives stays missing, and has no rank
    best = {
        key: _level_name(factor, means[key].idxmax() if SUMMARIES[key] > 0 else means[key].idxmin())
        for key in summaries
        if SUMMARIES[key] and delta[key] > 0
    }
    return {
        "name": factor["name"],
        "levels": [
            {"level": _level_name(factor, coded), "coded": float(coded), "n": int(by_level.size()[coded]), **row}
            for coded, row in means.to_dict("index").items()
        ],
        "delta": delta.to_dict(),
        "best": best,
    }


def _adjustment(factors: list[dict]) -> str | None:
    """Name the factor that moves the mean most for its effect on the spread, or None when none moves the mean more.

    Each factor's delta of the mean and of ln s is taken as a fraction of the largest of its kind, so the two
    compare in no units, and the factor of the largest fraction of the mean less its fraction of the spread is
    the one; none when that is not above 0.
    """
    deltas = pd.DataFrame([f["delta"] for f in factors], index=[f["name"] for f in factors])[["mean", "ln_std_dev"]]
    relative = (deltas / deltas.max()).fillna(0.0)  # a delta of 0 over a largest of 0 is none
    score = relative["mean"] - relative["ln_std_dev"]
    return str(score.idxmax()) if score.max() > 0 else None


# --------------------------------------------------------------------------- the analysis of a mixture
#: What the page asks of a mixture's fit: the library's mixture ANOVA, which tests the linear blending terms
#: together, the coefficients, the lack of fit, and each component's effect along its Cox direction.
MIXTURE_ANALYSES = ["anova", "coefficients", "lack_of_fit", "effects"]

#: What every analysis of a mixture says of its model, and of the two-level methods it does without.
MIXTURE_NOTES = [
    (
        "A mixture's proportions sum to 1, so its model has no intercept: each component's coefficient is the "
        "response to that component alone, and a blend's coefficient is positive where the blend gives more than "
        "its components on average, negative where it gives less."
    ),
    (
        "Lenth's method and the effects of two-level factors do not apply to a mixture: its components are "
        "proportions, which move together, so each component's effect is taken along its Cox direction instead."
    ),
]


def _mixture_analysis(
    runs: pd.DataFrame,
    spec: dict,
    model: object,
    truth: list[dict] | None = None,
    aside: Collection[int] = (),
    failed: Collection[int] = (),
) -> dict:
    """Fit a Scheffé model to a mixture's completed runs, in their proportions, which are not coded.

    The mixture ANOVA tests the linear blending terms together, whether the components blend
    alike, and each blending term on its own. Each component's effect is the change in the fitted
    response along its Cox direction, through the centroid of the design's blends (see
    :func:`_cox_effects`). A model the design cannot fit is refused, saying how many of its
    coefficients the runs can estimate.
    """
    if "kind" in (spec.get("response_info") or {}):
        raise ValueError(
            "A pass and fail result or a count is not yet fitted for a mixture, for a design whose runs come in plots, "
            "or with a transform."
        )
    if _with_process(spec):
        return _blend_process_analysis(runs, spec, model, truth, aside, failed)
    response = spec["response"]
    names = [f["name"] for f in spec["factors"]]
    model = _mixture_model(model)
    missing_cols = [c for c in [*names, response] if c not in runs.columns]
    if missing_cols:
        raise ValueError(f"The Runs sheet is missing column(s): {', '.join(missing_cols)}.")
    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna()
    pending, failed = _without_result(runs, done, failed)
    n_terms = _mixture_terms(len(names), model)
    if (pending or failed) and done.sum() < n_terms:
        complete = int(done.sum())
        raise ValueError(
            f"The {_model_name(model)} model has {n_terms} coefficients, so it needs at least {n_terms} "
            f"completed runs, and {complete} {'is' if complete == 1 else 'are'} complete."
            f"{_runs_lacking(pending, aside, failed)}"
        )
    blends = runs.loc[done, names].astype(float).reset_index(drop=True)
    out = _mixture_fit(blends, y[done].reset_index(drop=True).rename(response), model)
    zero = ROUND_OFF * float(y[done].abs().max())
    coefficients = [
        {
            **c,
            "coefficient": _snapped(c["coefficient"], zero),
            "label": _pretty(c["term"]),
            "aliases": [],
            "block": False,
        }
        for c in out["coefficients"]
    ]
    if truth:
        _add_true_values(coefficients, blends, model, _true_coefficients(truth, names))
    anova = [{**a, "source": _mixture_source(a["source"])} for a in out.get("anova_table", [])]
    notes = list(MIXTURE_NOTES)
    if out["model_summary"]["df_residual"] == 0:
        notes.append(
            "The model uses every run, so no degrees of freedom are left to estimate the error and nothing can "
            "be tested. Add runs, or fit fewer terms."
        )
    notes += [note for note in (out["no_noise"],) if note]
    return {
        "spec": spec,
        "model": model,
        "formula": model,  # the model's name is what the library fits: a Scheffé model of every component
        "n_completed": int(done.sum()),
        "pending_runs": pending,
        "failed_runs": failed,
        "summary": out["model_summary"],
        "coefficients": coefficients,
        "anova": anova,
        "lack_of_fit": out.get("lack_of_fit"),
        "lenth": None,
        "not_estimable": [],
        "notes": notes,
        "equation": _equation(_response_words(spec)[0], coefficients),
        "effects": _cox_effects(out, names),
    }


#: What the page says of a fit of a mixture with process variables, whose coefficients read unlike a factorial's.
BLEND_PROCESS_NOTES = [
    (
        "A component's coefficient is the response predicted for that component alone, with every process variable "
        "at the middle of its range. A term of two components is how far their blends depart from a straight line "
        "between the two."
    ),
    (
        "A term with a process variable is how much the term before it changes from the middle of that variable's "
        "range to its high value: the variable is coded, -1 at its low value and +1 at its high value."
    ),
    (
        "The settings for a target and the balance of several responses are not yet offered for a mixture with "
        "process variables: What if, and the fitted equation, give the response at any blend and setting."
    ),
]


def _blend_process_frame(runs: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Return a mixture's runs as its model is fitted: each proportion as it is, each process variable coded."""
    frame = pd.DataFrame(index=runs.index)
    for f in spec["factors"]:
        values = runs[f["name"]].astype(float)
        if f.get("process"):  # -1 at its low value and +1 at its high value, as the design was made
            middle, half = (f["high"] + f["low"]) / 2, (f["high"] - f["low"]) / 2
            values = (values - middle) / half
        frame[f["name"]] = values
    return frame


def _blend_process_fit(frame: pd.DataFrame, y: pd.Series, spec: dict, model: str, analyses: list[str]) -> dict:
    """Fit the model of a mixture with process variables to its runs, refusing one the runs cannot estimate in full.

    ``frame`` holds each proportion as it is and each process variable coded (:func:`_blend_process_frame`), and
    the model is fitted on the frame as it is (``coding="actual"``). Left to choose, the library codes each
    column again from -1 to +1 unless it sees components in the data, which it does not in runs of pure
    components alone, whose proportions are all 0 or 1: the coefficients were then of another scale.
    """
    names = [f["name"] for f in spec["factors"]]
    process = [f["name"] for f in spec["factors"] if f.get("process")]
    fitted = mixture_process_model([n for n in names if n not in process], process, _mixture_model(model, spec))
    out = _analyzed(frame, y, fitted.formula_rhs(), analyses, names)
    summary = out["model_summary"]
    if summary["rank_deficient"]:
        raise ValueError(
            f"These {summary['n_obs']} runs cannot fit this model: only {summary['model_rank']} of its "
            f"{summary['n_terms']} coefficients can be estimated from them."
        )
    return out


def _blend_process_analysis(
    runs: pd.DataFrame,
    spec: dict,
    model: str,
    truth: list[dict] | None = None,
    aside: Collection[int] = (),
    failed: Collection[int] = (),
) -> dict:
    """Fit the model of a mixture with process variables to the completed runs.

    The model is the one the design was made for: the blending model in the components, and each process
    variable crossed with it or added to it (see :func:`_process_model`). It has no intercept, as the proportions
    sum to 1. A model the completed runs cannot fit is refused, saying how many of its coefficients they estimate.
    With the true process the results were simulated from, each coefficient carries the value the same fit gives
    on that process's results without noise, as :func:`_add_true_values` gives a design of factors with ranges.
    """
    response = spec["response"]
    names = [f["name"] for f in spec["factors"]]
    model = _mixture_model(model, spec)
    missing_cols = [c for c in [*names, response] if c not in runs.columns]
    if missing_cols:
        raise ValueError(f"The Runs sheet is missing column(s): {', '.join(missing_cols)}.")
    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna()
    pending, failed = _without_result(runs, done, failed)
    process = [f["name"] for f in spec["factors"] if f.get("process")]
    fitted = mixture_process_model([n for n in names if n not in process], process, model)
    n_terms = fitted.n_parameters
    if done.sum() < n_terms:
        complete = int(done.sum())
        raise ValueError(
            f"This model has {n_terms} coefficients, so it needs at least {n_terms} completed runs, and {complete} "
            f"{'is' if complete == 1 else 'are'} complete.{_runs_lacking(pending, aside, failed)}"
        )
    frame = _blend_process_frame(runs.loc[done], spec).reset_index(drop=True)
    with _listening() as heard:
        analyses = ["anova", "coefficients", "lack_of_fit"]
        out = _blend_process_fit(frame, y[done].reset_index(drop=True).rename(response), spec, model, analyses)
    summary = out["model_summary"]
    _relay(heard)
    zero = ROUND_OFF * float(y[done].abs().max())
    coefficients = [
        {
            **c,
            "coefficient": _snapped(c["coefficient"], zero),
            "label": _pretty(c["term"]),
            "aliases": [],
            "block": False,
        }
        for c in out["coefficients"]
    ]
    if truth:
        mean = TrueProcess(_true_coefficients(truth, names), sigma=1.0).mean(frame)
        with _listening():
            noiseless = _blend_process_fit(frame, pd.Series(mean, name="y"), spec, model, ["coefficients"])
        # Rounded to drop the rounding error of a fit with no noise (a true zero reads 1e-14).
        expected = {c["term"]: round(c["coefficient"], 9) + 0.0 for c in noiseless["coefficients"]}
        for c in coefficients:
            c["true_value"] = expected.get(c["term"])
    notes = list(BLEND_PROCESS_NOTES)
    if summary["df_residual"] == 0:
        notes.append(
            "The model uses every run, so no degrees of freedom are left to estimate the error and nothing can "
            "be tested. Add runs."
        )
    notes += [note for note in (out["no_noise"],) if note]
    return {
        "spec": spec,
        "model": model,
        "formula": fitted.formula_rhs(),
        "n_completed": int(done.sum()),
        "pending_runs": pending,
        "failed_runs": failed,
        "summary": summary,
        "coefficients": coefficients,
        "anova": [{**a, "source": _pretty(a["source"])} for a in out.get("anova_table", [])],
        "lack_of_fit": out.get("lack_of_fit"),
        "lenth": None,
        "not_estimable": [],
        "notes": notes,
        "equation": _equation(_response_words(spec)[0], coefficients),
        "effects": [],
    }


def _mixture_fit(blends: pd.DataFrame, y: pd.Series, model: str, analyses: list[str] | None = None) -> dict:
    """Fit a Scheffé model to blends, refusing one the runs cannot estimate in full."""
    with _listening() as heard:
        out = _analyzed(blends, y, model, analyses or MIXTURE_ANALYSES, list(blends.columns))
    summary = out["model_summary"]
    if summary["rank_deficient"]:
        raise ValueError(
            f"This design cannot fit the {_model_name(model)} model: only {summary['model_rank']} of its "
            f"{summary['n_terms']} coefficients can be estimated from these {summary['n_obs']} runs. Choose a "
            "smaller model."
        )
    _relay(heard)
    return out


def _mixture_source(source: str) -> str:
    """Name a row of the mixture ANOVA as the page shows it: the linear blending terms, or a blend as ``A·B``."""
    return "Linear blending" if source == "Linear mixture" else _pretty(source)


def _cox_effects(out: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    """List each component's effect along its Cox direction, with the span of its proportion the effect is over.

    On a component's Cox direction the others keep their proportions to each other, so only the
    blend's fraction of that component changes. The effect is the fitted response at the end of the
    span, less the response at its start, from the reference blend: the centroid of the design's
    blends (``reference``, the same for every component).
    """
    effects, spans, reference = (
        out.get("effects") or {},
        out.get("effect_range") or {},
        out.get("effect_reference") or {},
    )
    return [
        {"component": n, "effect": effects[n], "low": spans[n][0], "high": spans[n][1], "reference": reference[n]}
        for n in names
        if n in effects
    ]


#: What the page asks of every fit; the effects carry the alias chains of a design
#: that cannot tell some terms apart.
ANALYSES = ["anova", "coefficients", "lack_of_fit", "effects"]


def _fit_estimable(
    coded: pd.DataFrame, y: pd.Series, model: str | list[str], names: list[str], categorical: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Fit the model, estimating each group of terms the design cannot tell apart once.

    A pseudo-inverse fit of exactly aliased terms spreads their joint estimate evenly
    over them, so ``T`` aliased with ``P:F`` would read half of what the data say about
    their sum. The library reports those groups as alias chains and the terms that move
    with the intercept as confounded with the mean; the model is then refitted with one
    term per chain, the chain's leader, labeled with the whole chain. A design that
    still cannot fit the model is refused. With no runs to spare for the error, the
    effects of an orthogonal two-level design are judged with Lenth's method.

    The runs of a blocked design carry their ``Block``, and the blocks are fitted as a
    fixed effect. A term the design confounds with them is left out, with a note: its
    effect cannot be told apart from the differences between blocks.

    Each term fitted gets its variance inflation factor (see :func:`_vifs`), and a note
    names the terms whose VIF is above :data:`VIF_HIGH`: runs as given, or runs left
    blank, can leave the terms correlated, so that no single term looks active.
    """
    blocked = BLOCK in coded.columns and len(set(coded[BLOCK])) > 1
    formula, early = _first_formula(coded, model, names, categorical, blocked=blocked)
    with _listening() as heard:
        out = _analyzed(coded, y, formula, ANALYSES, names)
    chains: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    not_estimable: list[str] = []
    if out["model_summary"]["rank_deficient"]:
        # Keyed by the chain's leader, the term kept for it; the library's label keeps each member's sign.
        for label, members in (out.get("alias_chains") or {}).items():
            chains[members[0]] = members
            labels[members[0]] = _pretty(label)
        not_estimable = list(out.get("confounded_with_mean") or [])
        dropped = set(not_estimable) | {m for members in chains.values() for m in members[1:]}
        kept = [term for term in _fitted_terms(out, names) if term not in dropped]
        if dropped and kept:
            formula = _formula(kept, names, blocked=blocked)
            out = _analyzed(coded, y, formula, ANALYSES, names)
    else:
        _relay(heard)
    summary = out["model_summary"]
    if summary["rank_deficient"]:
        raise ValueError(
            f"This design cannot fit the {_model_name(model)} model: only {summary['model_rank']} of its "
            f"{summary['n_terms']} coefficients can be estimated from these {summary['n_obs']} runs. Choose a "
            "smaller model."
        )
    notes = [*early, *_analysis_notes(list(labels.values()), not_estimable)]
    if blocked:
        notes.append(
            "The blocks are fitted as a fixed effect, so a shift between blocks is not counted as error: each "
            "Block coefficient is how far that block lies from the average block, and the equation is for the "
            "average block."
        )
    labels.update(_block_labels(out, names))
    vifs = _vifs(coded, out, names)
    notes += _correlated_sentences(vifs, labels, names)
    lenth, said = None, []
    if note := out["no_noise"]:
        said = [note]
        notes += said
    if summary["df_residual"] == 0:
        lenth, said = _saturated(coded, y, formula, _fitted_terms(out, names), labels, names)
        notes += said
        if lenth is None and _orthogonal_two_level(coded[names], _fitted_terms(out, names)):  # its effects are rounding
            out = {**out, "no_noise": said[0]}
    return {
        "out": out,
        "formula": formula,
        "chains": chains,
        "labels": labels,
        "not_estimable": not_estimable,
        "lenth": lenth,
        "notes": notes,
        "saturated_notes": said,
        "vifs": vifs,
        "lone_blocks": _lone_blocks(coded[BLOCK]) if blocked else None,
        "left_to_centers": (
            _left_to_centers(coded, _model_terms(model, names, categorical), categorical) if blocked else None
        ),
    }


#: What a run alone in its block does to the fit: its block's effect, fitted to it alone, fits it exactly.
LONE_RUN = "so {it} no effect of a factor and {help} not help to judge the noise"


def _lone_blocks(blocks: pd.Series) -> str | None:
    """Say what the blocks of one result each do to the fit and to its predictions, or None when there are none.

    A block counts the results that are in: one of five runs with one result is such a block until the next is typed.
    With the block's own effect fitted to it, such a run has no residual and tells nothing of the factors. The
    predictions are for the average block, each block counted alike, so with it the average moves by its result less
    the prediction there without it, divided by the number of blocks.
    """
    sizes = blocks.value_counts().sort_index()
    alone = [str(int(b)) for b in sizes.index[sizes == 1]]
    if not alone:
        return None
    if len(alone) == 1:
        return (
            f"Block {alone[0]} has one result. It only sets how far that block is shifted, "
            f"{LONE_RUN.format(it='it changes', help='does')}. It does move every prediction, since a prediction is "
            f"for the average of the {len(sizes)} blocks, each counted alike: by its result minus the prediction there "
            f"without it, divided by {len(sizes)}."
        )
    return (
        f"Blocks {_listed(alone)} have one result each. These only set how far those blocks are shifted, "
        f"{LONE_RUN.format(it='they change', help='do')}. They do move every prediction, since a prediction is for the "
        f"average of the {len(sizes)} blocks, each counted alike."
    )


#: What a fit says of the noise, estimated by its residuals: none of it means anything once they are rounding.
NOISE_STATISTICS = (
    "mse_residual",
    "std_dev_residual",
    "coefficient_of_variation",
    "adequate_precision",
    "average_fitted_variance",
    "press",
    "f_statistic",
    "f_p_value",
    "log_likelihood",
    "aic",
    "aicc",
    "bic",
    "aic_step",
    "model_note",
)


def _rounding(size: float | None, results: pd.Series | np.ndarray) -> bool:
    """Say whether an estimate of the noise, made from ``results``, is only their rounding: the library's own line."""
    # The module loads statsmodels, which the page installs only for a fit; the fit is made by now.
    from process_improve.experiments._analyses._shared import fits_exactly  # noqa: PLC0415

    return size is not None and math.isfinite(size) and fits_exactly([size], results)


def _analyzed(frame: pd.DataFrame, y: pd.Series, model: str, analyses: list[str], names: list[str]) -> dict[str, Any]:
    """Fit a model as every fit of the page is made: by the library, and asked whether it leaves noise to judge by.

    The noise is asked by :func:`_noise_judged`, and :class:`_FittedModel`, whose intervals are a prediction's, reads
    what it left. ``tests/web/api/test_noise_sites.py`` lists the other calls that estimate a noise, and the fits the
    page works out itself, each with what asks it; it fails on a call that is not listed.
    """
    out = doe.analyze_experiment(
        frame, y, model=model, analysis_type=analyses, coding="actual", significance_level=significance()
    )
    return _noise_judged(out, frame, y, names)


def _noise_judged(out: dict[str, Any], frame: pd.DataFrame, y: pd.Series, names: list[str]) -> dict[str, Any]:
    """Return a fit's output with ``no_noise``: None, or a note when the model fits every result exactly.

    Its residuals are then rounding, and so is every number worked from them: each is taken out (None), as it is
    for a model that uses every run. ``frame`` holds the runs as they were fitted.
    """
    # The module loads statsmodels, which the page installs only for a fit; the fit is made by now.
    from process_improve.experiments._analyses._shared import fits_exactly  # noqa: PLC0415

    summary, coefficients = out["model_summary"], out["coefficients"]
    results = y.to_numpy(dtype=float)
    matrix = _model_matrix(frame, [c["term"] for c in coefficients], names)
    residuals = results - matrix @ np.array([c["coefficient"] for c in coefficients], dtype=float)
    if summary["df_residual"] < 1 or not fits_exactly(residuals, results):
        return {**out, "no_noise": None}
    alike = np.ptp(results) == 0
    judged = {
        "model_summary": summary
        | {key: None for key in NOISE_STATISTICS if key in summary}
        | {"ss_residual": 0.0}
        | (dict.fromkeys(("r_squared", "r_squared_adj", "r_squared_pred")) if alike else {}),
        "coefficients": [_unjudged(c) for c in coefficients],
        "no_noise": (
            f"The noise is zero: {'every result is the same' if alike else 'the model fits every result exactly'}, so "
            "no standard error, interval or p-value can be made from it. Results worked out from a formula are like "
            "this; if these were measured, type every digit that was read."
        ),
    }
    if "anova_table" in out:
        judged["anova_table"] = _untested_anova(out["anova_table"], results)
    if (out.get("lack_of_fit") or {}).get("df_pure_error"):
        note = "The noise is zero, so the ratio of lack of fit to pure error cannot be formed."
        untested = {"note": note} | out["lack_of_fit"] | dict.fromkeys(("f_statistic", "p_value", "significant"))
        judged["lack_of_fit"] = untested | {"ss_lack_of_fit": 0.0, "ms_lack_of_fit": 0.0}
    return {**out, **judged}


def _unjudged(coefficient: dict[str, Any]) -> dict[str, Any]:
    """Return a coefficient with nothing said of how well it is known."""
    return coefficient | dict.fromkeys(("std_error", "t_value", "p_value", "ci_low", "ci_high"))


def _untested_anova(rows: list[dict], results: pd.Series | np.ndarray) -> list[dict]:
    """Return an analysis of variance with no noise: no F, no p-value, and 0 for a sum of squares that is rounding."""
    return [
        row
        | {"F": None, "p_value": None}
        | (
            {"sum_sq": 0.0, "mean_sq": 0.0}
            if row["source"] == "Residual" or _rounding(math.sqrt(abs(row["sum_sq"])), results)
            else {}
        )
        | (
            {"percent_of_total": 0.0}
            if row.get("percent_of_total") and _rounding(math.sqrt(abs(row["sum_sq"])), results)
            else {}
        )
        for row in rows
    ]


def _vifs(coded: pd.DataFrame, out: dict[str, Any], names: list[str]) -> dict[str, float]:
    """Return the variance inflation factor (VIF) of each term a fit estimated, its block contrasts included.

    A term's VIF is how many times larger the variance of its coefficient is than it would be
    were the term's column uncorrelated with the others over the runs fitted: 1 for the terms of
    an orthogonal design. It is ``evaluate_design``'s, on the same runs and the same terms: the
    diagonal of (X'X)^-1 times each column's centered sum of squares, the intercept left out.
    There a block contrast is named ``Block[S.1]``, ``Block[S.2]``, ..., where the fit names it
    ``Block1``, ``Block2``, ...; both take the blocks in the same order. A model the runs cannot
    fit by ``evaluate_design``'s reckoning of the rank has no VIF.
    """
    blocked = BLOCK in coded.columns and len(set(coded[BLOCK])) > 1
    formula = _formula(_fitted_terms(out, names), names, blocked=blocked)
    with _listening():  # a given run far beyond its range is warned about as uncoded, which it is not
        found: dict[str, float] = (
            evaluate_design(coded, model=formula, metric="vif", alpha=significance()).get("vif") or {}
        )
    if not found:
        return {}
    contrasts = [c["term"] for c in out["coefficients"] if _block_contrast(c["term"], names)]
    blocks = [value for key, value in found.items() if key.startswith(f"{BLOCK}[")]
    terms = {key: value for key, value in found.items() if not key.startswith(f"{BLOCK}[")}
    return {**terms, **dict(zip(contrasts, blocks, strict=True))}


def _correlated_sentences(vifs: dict[str, float], labels: dict[str, str], names: list[str]) -> list[str]:
    """Name the terms whose VIF is above :data:`VIF_HIGH`, say what that does to them, and what to do; or nothing.

    A block contrast is left out: its VIF says how unevenly the runs fill the blocks, which
    no term of the model can change.
    """
    high = [
        f"{labels.get(term, _pretty(term))} (VIF {_two_figures(vif)})"
        for term, vif in vifs.items()
        if vif > VIF_HIGH and not _block_contrast(term, names)
    ]
    if not high:
        return []
    subject = f"{_listed(high)} {'is' if len(high) == 1 else 'are'}"
    return [
        (
            f"{subject} correlated with other terms in these runs. A term's variance inflation factor, VIF, is how "
            "many times larger the variance of its coefficient is than with uncorrelated runs, so its standard "
            "error is about √VIF times as large. A term can then look inactive even while the model explains the "
            "response. Add runs that separate the correlated terms, or drop one of them from the model."
        )
    ]


def _two_figures(value: float) -> str:
    """Write a positive number to two significant figures, with no exponent: ``5.0``, ``9.8``, ``12``, ``1200``."""
    rounded = value
    for _ in range(2):  # again from the rounded value, which may have reached the next power of ten
        decimals = 1 - math.floor(math.log10(abs(rounded)))
        rounded = round(value, decimals)
    return f"{rounded:.{max(decimals, 0)}f}"


def _first_formula(
    coded: pd.DataFrame, model: str | list[str], names: list[str], categorical: tuple[str, ...], *, blocked: bool
) -> tuple[str, list[str]]:
    """Return the model to fit first, and a note for each term it leaves out before fitting.

    An interaction that is zero in every run cannot be estimated at all, and in a blocked
    design one that takes one value in each block is confounded with the blocks; both are
    left out. A named model the design can fit as it is goes to the library by name, which
    fits any blocks itself; the quadratic model has no square of a categorical factor.
    """
    terms = _model_terms(model, names, categorical)
    early: list[str] = []
    if inert := [t for t in terms if not t.startswith("I(") and np.allclose(coded[t.split(":")].prod(axis=1), 0)]:
        early.append(_inert_sentence(inert))
        terms = [t for t in terms if t not in inert]
    if blocked and (confounded := _confounded_with_blocks(coded, terms, categorical)):
        early += _confounded_sentences(coded, confounded)
        terms = [t for t in terms if t not in confounded]
    if not terms and not blocked:
        raise ValueError("None of the model's terms can be estimated from this design.")
    whole = isinstance(model, str) and terms == _model_terms(model, names)
    return (model if whole else _formula(terms, names, blocked=blocked)), early


def _saturated(
    coded: pd.DataFrame, y: pd.Series, formula: str, terms: list[str], labels: dict[str, str], names: list[str]
) -> tuple[dict | None, list[str]]:
    """Judge the effects of a fit with no runs to spare: by Lenth's method if the design allows, else say why not."""
    if not _orthogonal_two_level(coded[names], terms):
        return None, [
            (
                "The model uses every run, so no degrees of freedom are left to estimate the error and nothing can "
                "be tested. Add runs, or fit fewer terms."
            )
        ]
    lenth = doe.analyze_experiment(
        coded, y, model=formula, analysis_type="lenth_method", significance_level=significance()
    )["lenth_method"]
    if _rounding(lenth.get("PSE"), y):
        return None, [
            (
                "The model uses every run, and half of the effects or more are zero, so Lenth's method finds no noise "
                "to judge the others by. Add runs, or make these again."
            )
        ]
    lenth["effects"] = [{**e, "label": labels.get(e["term"], _pretty(e["term"]))} for e in lenth["effects"]]
    notes = [
        (
            "The model uses every run, so no degrees of freedom are left to estimate the error. Each effect, "
            "twice its coefficient (the change from the factor's low level to its high level), is judged with "
            f"Lenth's method instead: it is likely real beyond the margin of error ME = "
            f"{lenth['ME']:.4g}, and still so, allowing for the number of effects tested, beyond SME = "
            f"{lenth['SME']:.4g}."
        )
    ]
    if len(lenth["effects"]) < LENTH_FEW_EFFECTS:
        notes.append(
            f"With only {len(lenth['effects'])} effects to compare, these margins are wide. Center points "
            "or more runs leave degrees of freedom for an ordinary test."
        )
    return lenth, notes


def _checked_model(model: object, names: list[str], categorical: tuple[str, ...] = ()) -> str | list[str]:
    """Read the model to fit: the name of one in :data:`MODELS`, or ``{"terms": [...]}``, the terms a reader chose.

    A design can also be made for :data:`MAIN_QUADRATIC`, which the reader does not choose by name: it
    is fitted as the list of its terms, the main effects and each numeric factor's square. Past
    :data:`MAX_INTERACTION_FACTORS` factors, a model with every two-factor interaction is refused.
    """
    if isinstance(model, dict) and set(model) == {"terms"}:
        return _chosen_terms(model["terms"], names, categorical)
    if model == MAIN_QUADRATIC:
        return _model_terms(MAIN_QUADRATIC, names, categorical)
    if model not in MODELS:
        raise ValueError(f"Model must be one of {', '.join(MODELS)}.")
    if model in INTERACTION_MODELS and (k := len(names)) > MAX_INTERACTION_FACTORS:
        raise ValueError(
            f"Past {MAX_INTERACTION_FACTORS} factors, the page fits the main effects, or the terms you choose: "
            f"{k} factors have {k * (k - 1) // 2} two-factor interactions."
        )
    return str(model)


def _chosen_terms(chosen: object, names: list[str], categorical: tuple[str, ...] = ()) -> list[str]:
    """Read the terms a reader chose, and name them as ``analyze_experiment`` does.

    Each term is a list of factor names: one name is the factor's main effect, two or three
    different names their interaction, and one name twice its square. A model of chosen terms
    reaches the library as a formula, which is evaluated as Python, so the formula is written
    here from these names, each checked against the design's factors, and never read in.
    """
    if not isinstance(chosen, list) or not chosen:
        raise ValueError("Choose at least one term for the model.")
    terms = []
    for term in chosen:
        if not isinstance(term, list) or not term or not all(isinstance(n, str) and n in names for n in term):
            raise ValueError(f"A model term can name only the design's factors, {_listed(names)}, not {term!r}.")
        if len(term) == 2 and term[0] == term[1]:  # a factor named twice is its square
            if term[0] in categorical:
                raise ValueError(f"{term[0]} is categorical, so it has no square: it is +1 at both its levels.")
            terms.append(f"I({term[0]} ** 2)")
        elif len(term) <= MAX_ORDER and len(set(term)) == len(term):
            terms.append(":".join(sorted(term, key=names.index)))
        else:
            raise ValueError(
                "A model term is a factor, an interaction of two or three different factors, or a factor squared."
            )
    return list(dict.fromkeys(terms))


def _model_name(model: object) -> str:
    """Name a model in a sentence: ``main effects``, ``quadratic blending``, or ``chosen`` for terms a reader chose."""
    if model == MAIN_QUADRATIC:
        return "main effects and squares"
    return MIXTURE_WORDS.get(model, model.replace("_", " ")) if isinstance(model, str) else CHOSEN


def _model_terms(model: str | list[str], names: list[str], categorical: tuple[str, ...] = ()) -> list[str]:
    """List a model's terms as ``analyze_experiment`` names them: a named model's, or the ones chosen.

    A categorical factor has no square: it is +1 at both its levels, so the quadratic model leaves it out.
    """
    if not isinstance(model, str):
        return list(model)
    terms = list(names)
    if model in ("interactions", "quadratic"):
        terms += [":".join(pair) for pair in itertools.combinations(names, 2)]
    if model in ("quadratic", MAIN_QUADRATIC):
        terms += [f"I({name} ** 2)" for name in names if name not in categorical]
    return terms


def _fitted_terms(out: dict[str, Any], names: list[str]) -> list[str]:
    """List the model terms a fit estimated: its coefficients, less the intercept and any block contrasts."""
    terms = [c["term"] for c in out["coefficients"] if c["term"] != "Intercept"]
    return [term for term in terms if not _block_contrast(term, names)]


def _formula(terms: list[str], names: list[str], *, blocked: bool) -> str:
    """Write a model of these terms as a formula, each checked first; a blocked design's blocks come first."""
    return " + ".join([*([BLOCK] if blocked else []), *(_checked_term(term, names) for term in terms)])


def _block_contrast(term: str, names: list[str]) -> bool:
    """Say whether a fitted term is one of the library's block contrasts: ``Block1``, ``Block2``, ..."""
    return term not in names and re.fullmatch(rf"{BLOCK}\d+_*", term) is not None


def _block_labels(out: dict[str, Any], names: list[str]) -> dict[str, str]:
    """Name each block contrast as the page shows it: ``Block1`` as ``Block 1``."""
    contrasts = [c["term"] for c in out["coefficients"] if _block_contrast(c["term"], names)]
    return {term: f"{BLOCK} {term[len(BLOCK) :].rstrip('_')}" for term in contrasts}


def _confounded_with_blocks(coded: pd.DataFrame, terms: list[str], categorical: tuple[str, ...] = ()) -> list[str]:
    """List the main effects and interactions that a blocked design confounds with its blocks.

    A blocked two-level factorial puts each block's runs at one level of the interactions it
    confounds, so their effects cannot be told apart from the differences between blocks. Such
    a term takes one value within every block, away from the center runs, which a block may
    hold at zero. A square is not confounded this way; what it shares with the intercept, the
    fit reports.
    """
    numeric = [c for c in coded.columns if c != BLOCK and c not in categorical]  # a center run's category is +-1
    away = coded[(coded[numeric].abs() > ALIAS_TOLERANCE).any(axis=1)] if numeric else coded
    confounded = []
    for term in terms:
        if term.startswith("I("):
            continue
        column = away[term.split(":")].prod(axis=1)
        spread = column.groupby(away[BLOCK].to_numpy()).agg(lambda v: v.max() - v.min())
        if spread.max() < ALIAS_TOLERANCE < column.max() - column.min():
            confounded.append(term)
    return confounded


def _inert_sentence(terms: list[str]) -> str:
    """Say which interactions are zero in every run, so the design cannot estimate them."""
    if len(terms) == 1:
        return (
            f"{_pretty(terms[0])} cannot be estimated: it is zero in every run, since no run sets all its factors "
            "away from their centers at once, and the model leaves it out."
        )
    return (
        f"{_listed([_pretty(t) for t in terms])} cannot be estimated: each is zero in every run, since no run "
        "sets all its factors away from their centers at once, and the model leaves them out."
    )


def _told_by_centers(coded: pd.DataFrame, confounded: list[str]) -> list[str]:
    """List the terms confounded with the blocks but for the center runs, which tell them from the blocks."""
    spread = {term: coded[term.split(":")].prod(axis=1).groupby(coded[BLOCK].to_numpy()) for term in confounded}
    return [term for term, by_block in spread.items() if (by_block.max() - by_block.min()).max() > ALIAS_TOLERANCE]


def _confounded_sentences(coded: pd.DataFrame, confounded: list[str]) -> list[str]:
    """Say which terms the blocks absorb and why, apart for those that the center runs do tell from the blocks."""
    told = _told_by_centers(coded, confounded)
    said = [_confounded_sentence(rest)] if (rest := [term for term in confounded if term not in told]) else []
    if told:
        one = len(told) == 1
        said.append(
            f"{_listed([_pretty(t) for t in told])} {'is' if one else 'are'} confounded with the blocks but for the "
            f"center runs: in the other runs {'it' if one else 'each'} takes one value in each block. So only the "
            f"center runs tell {'its effect' if one else 'their effects'} from the differences between blocks, and "
            f"the model leaves {'it' if one else 'them'} out."
        )
    return said


def _left_to_centers(coded: pd.DataFrame, terms: list[str], categorical: tuple[str, ...]) -> str | None:
    """Say, beside a prediction, which terms the model leaves out that the center runs show, else None."""
    told = _told_by_centers(coded, _confounded_with_blocks(coded, terms, categorical))
    if not told:
        return None
    each = "it is" if len(told) == 1 else "one of them is"
    return (
        f"The model leaves out {_listed([_pretty(t) for t in told])}, which only the center runs tell from the "
        f"differences between blocks. If {each} real, a prediction here is off by what it adds or takes away, and the "
        "best settings can be others."
    )


def _confounded_sentence(terms: list[str]) -> str:
    """Say which terms the blocks absorb, and that the model leaves them out."""
    if len(terms) == 1:
        return (
            f"{_pretty(terms[0])} is confounded with the blocks: it takes one value in each block, so its effect "
            "cannot be told apart from the differences between blocks, and the model leaves it out."
        )
    return (
        f"{_listed([_pretty(t) for t in terms])} are confounded with the blocks: each takes one value in each "
        "block, so their effects cannot be told apart from the differences between blocks, and the model leaves "
        "them out."
    )


#: The model terms a refit may name: a factor, a product of factors, or a factor squared.
_TERM = re.compile(r"I\((\w+) \*\* 2\)|\w+(?::\w+)*")


def _checked_term(term: str, names: list[str]) -> str:
    """Pass a model term into a formula only if it is built from the factors' own names.

    The terms come from the library's fit, not from the workbook, but a formula is
    evaluated as Python, so each one is checked before it is used.
    """
    match = _TERM.fullmatch(term)
    factors = [match.group(1)] if match and match.group(1) else term.split(":")
    if match is None or not all(f in names for f in factors):
        raise ValueError(f"Unexpected model term {term!r}.")
    return term


def _pretty(term: str) -> str:
    """Write a model term as the page shows it: ``I(T ** 2)`` as ``T²`` and ``T:P`` as ``T·P``."""
    return re.sub(r"I\((\w+) \*\* 2\)", r"\1²", term).replace(":", "·")


def _orthogonal_two_level(coded: pd.DataFrame, terms: list[str]) -> bool:
    """Say whether the runs are at two levels only and the terms' columns are orthogonal.

    Lenth's method treats the effects as independent estimates of equal variance, which
    holds for the main effects and interactions of a two-level factorial or
    Plackett-Burman design, not for a saturated optimal design at three levels.
    """
    values = coded.to_numpy(dtype=float)
    if not np.all(np.isclose(np.abs(values), 1.0)) or any(t.startswith("I(") for t in terms):
        return False
    columns = np.column_stack([np.prod(coded[t.split(":")].to_numpy(dtype=float), axis=1) for t in terms])
    gram = columns.T @ columns
    return bool(np.allclose(gram - np.diag(np.diag(gram)), 0.0, atol=1e-9))


def _analysis_notes(chain_labels: list[str], not_estimable: list[str]) -> list[str]:
    """Say which terms the design could not estimate separately, or at all."""
    notes = []
    if chain_labels:
        groups = "; ".join(chain_labels)
        notes.append(
            f"This design cannot tell these terms apart, so each group is estimated once, as its sum: {groups}. "
            "A large estimate may belong to any term in its group."
        )
    if not_estimable:
        terms = ", ".join(_pretty(t) for t in not_estimable)
        notes.append(
            f"{terms} cannot be estimated: they take the same value at every run, like the intercept. "
            "Center points would separate them."
        )
    return notes


def _n_terms(k: int, model: str) -> int:
    """Count the coefficients, intercept included, of a named model in k numeric factors."""
    interactions = k * (k - 1) // 2
    return 1 + k + {"main_effects": 0, "interactions": interactions, "quadratic": interactions + k}[model]


def _n_coefficients(model: str | list[str], spec: dict) -> int:
    """Count the coefficients, intercept included, of a named model or of chosen terms over a study's factors.

    A categorical factor has no square, and one of three levels or more is a column per level but one, in its
    main effect and in each interaction (logic.js's ``nCoefficients`` mirrors it for a named model).
    """
    names = [f["name"] for f in spec["factors"]]
    return 1 + len(_expanded_terms(_model_terms(model, names, _categorical_names(spec)), spec))


def _equation(response: str, coefficients: list[dict]) -> str:
    """Write the fitted model, in coded units, out as one line; an alias chain is one bracketed term."""
    parts = []
    for c in coefficients:
        label = c["label"]
        value = c["coefficient"]
        if " + " in label or " - " in label:
            label = f"({label})"
        text = f"{abs(value):.4g}" if label == "Intercept" else f"{abs(value):.4g}·{label}"
        sign = "-" if value < 0 else "+"
        parts.append(text if not parts and value >= 0 else f"{sign} {text}")
    return f"{response} = " + " ".join(parts)


# --------------------------------------------------------------------------- runs held by the page
def _checked_spec(spec: dict) -> dict[str, Any]:
    """Check a design specification sent back by the page, as ``make_design`` stored it.

    The specification travels through the page, and a workbook can carry one in, so it
    is checked as data: the design type and model must be ones the page offers, the
    factor and response names must be variable names, the blocks a whole number, and the
    limits on the settings ones the page reads, each stored in its canonical text.
    """
    if not isinstance(spec, dict) or spec.get("design_type") not in (*DESIGNS, GIVEN, *MIXTURES):
        raise ValueError("The page sent a design this page did not make.")
    factors = _factors(spec)
    responses = _checked_responses(spec, factors)
    if _mixture(spec):
        model = _mixture_model(spec.get("model") or _default_mixture_model(spec), spec)
        _blend_limits(spec, [] if _with_process(spec) else factors)
    else:
        model = spec.get("model") or DESIGNS.get(spec["design_type"], {}).get("model", MODELS[0])
        if model not in (*MODELS, MAIN_QUADRATIC):  # the second, a model a design is made for: see _checked_model
            raise ValueError(f"Model must be one of {', '.join(MODELS)}.")
    options = spec.get("options") or {}
    if not isinstance(options, dict):
        raise ValueError("The page sent a design this page did not make.")  # noqa: TRY004 - a refusal, like the rest
    most = MAX_GIVEN_BLOCKS if spec["design_type"] == GIVEN else MAX_BLOCKS
    names = [f.name for f in factors]
    labelled = tuple(f.name for f in factors if f.type == "categorical")
    chosen = [spec["analysis_model"]] if "analysis_model" in spec else []  # last analyzed with, as a workbook keeps
    if "analysis_models" in spec:  # and those of the other responses, by their columns
        others = spec["analysis_models"]
        if not isinstance(others, dict) or not set(others) <= {r["name"] for r in responses[1:]}:
            raise ValueError("The page sent a design this page did not make.")
        chosen += list(others.values())
    for one in chosen:
        if _mixture(spec):
            _mixture_model(one, spec)
        else:
            _checked_model(one, names, labelled)
    # read_workbook checks what_if itself.
    dropped = (
        "response_info",
        "responses",
        "aim",
        "constraints",
        "analysis_transforms",
        "what_if",
        "targets",
        "windows",
        "builds_on",
        "procedure",
        "curve",
        "possible",
    )
    checked = {key: value for key, value in spec.items() if key not in dropped}
    limits = _checked_constraints(spec.get("constraints"), factors)
    possible = _checked_possible(spec.get("possible"), factors)
    transforms = _checked_transforms(spec, responses)
    return {
        **checked,
        "factors": _factor_specs(spec, factors),
        "response": responses[0]["name"],
        "model": model,
        "options": {
            **{key: value for key, value in options.items() if key not in PLOT_OPTIONS},
            **({"n_blocks": blocks} if (blocks := _blocks(options, most)) > 1 else {}),
            **_plot_kinds({**options, "factors": spec.get("factors")}),
        },
        **_stored_responses(responses),
        **_aimed(spec),
        **({"constraints": limits} if limits else {}),
        **({"possible": possible} if possible else {}),
        **({"analysis_transforms": transforms} if transforms else {}),
        **({"curve": _checked_curve(spec["curve"])} if spec.get("curve") is not None else {}),
    }


def _checked_curve(raw: object) -> dict[str, Any]:
    """Check a study's curve response: the reader's words for it and its units, and where along it each run is read.

    ``argument`` says what the points along the curve are (its ``label`` and ``units``, such as a time in
    minutes) and their ``values``: 3 to :data:`MAX_CURVE_POINTS` numbers, each larger than the one before.
    Every run is read at the same points; a point a run lacks is a blank in its curve.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("argument"), dict):
        raise ValueError("The page sent a curve this page did not write.")  # noqa: TRY004 - a refusal, like the rest
    argument = raw["argument"]
    values = argument.get("values")
    if not isinstance(values, list) or any(isinstance(v, bool) or _number(v) is None for v in values):
        raise ValueError("The page sent a curve this page did not write.")
    points = [float(v) for v in values]
    if not 3 <= len(points) <= MAX_CURVE_POINTS or any(b <= a for a, b in itertools.pairwise(points)):
        raise ValueError(
            f"A curve is read at 3 to {MAX_CURVE_POINTS} points along it, each one after the point before."
        )

    def words(of: dict) -> dict[str, str]:
        fields = (("label", 64), ("units", 32))
        return {key: text for key, most in fields if (text := _described_text(of.get(key), most))}

    return {**words(raw), "argument": {**words(argument), "values": points}}


def _checked_transforms(spec: dict, responses: list[dict[str, Any]]) -> dict[str, str]:
    """Check the transform each response is analyzed with, by its column: a key of :data:`TRANSFORMS`.

    A response renamed since keeps no transform, rather than stopping every reply: the name is dropped.
    """
    raw = spec.get("analysis_transforms")
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(t is None or t in TRANSFORMS for t in raw.values()):
        raise ValueError("A response is analyzed as it is, or as its log, square root or inverse.")
    names = {r["name"] for r in responses}
    kept = {str(name): t for name, t in raw.items() if t is not None and name in names}
    if kept and _mixture(spec):
        raise ValueError("A mixture's responses are analyzed as they are on this page.")
    return kept


def _response_words(spec: dict) -> tuple[str, str]:
    """Return the response's name as the reader wrote it, else its column's, and its units, else ''."""
    info = spec.get("response_info") or {}
    return info.get("label") or spec["response"], info.get("units") or ""


def _with_units(name: str, units: str) -> str:
    """Write a quantity's name with its units, as an axis title: ``T [degC]``, or the name alone.

    Units are in square brackets wherever the page writes them after a name (numbers.js ``withUnits``).
    """
    return f"{name} [{units}]" if units else name


def _blocked(spec: dict) -> bool:
    """Say whether a checked specification's runs are made in blocks, so its run sheet has a Block column."""
    return spec.get("options", {}).get("n_blocks", 1) > 1


def _runs_frame(request: dict, spec: dict) -> pd.DataFrame:
    """Rebuild the run sheet the page shows, with the results it holds in the responses' columns.

    ``responses`` holds the first response's results, one per run, as the page has always sent them;
    ``more_responses`` the others', a list per run for each of their columns.
    """
    columns = [str(c) for c in request.get("columns") or []]
    rows = request.get("rows") or []
    names = [f["name"] for f in spec["factors"]]
    missing = [n for n in names if n not in columns]
    if missing or not rows:
        raise ValueError(f"The run sheet is missing the factor column(s) {missing}." if missing else "No runs.")
    runs = pd.DataFrame(rows, columns=columns)
    numeric = [f["name"] for f in spec["factors"] if not _categorical(f)]  # a category's labels stay text
    runs[numeric] = runs[numeric].apply(pd.to_numeric, errors="raise")
    first, *others = [r["name"] for r in _responses(spec)]
    results = {first: request.get("responses")} if request.get("responses") is not None else {}
    more = request.get("more_responses") or {}
    if not isinstance(more, dict) or not set(more) <= set(others):
        raise ValueError("The page sent results for a response the study does not measure.")
    for name, values in {**results, **more}.items():
        if not isinstance(values, list) or len(values) != len(runs):
            sent = len(values) if isinstance(values, list) else 0
            raise ValueError(f"{sent} responses were sent for {len(runs)} runs.")
        runs[name] = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").to_numpy()
    return runs


def _runs_marked(runs: pd.DataFrame, mark: str) -> pd.Series:
    """Say which runs of a run sheet its :data:`CONFIRMATION` column marks with ``mark``."""
    if CONFIRMATION not in runs.columns:
        return pd.Series(False, index=runs.index)
    return runs[CONFIRMATION].map(lambda held: isinstance(held, str) and held.strip().lower() == mark)


def _confirming(runs: pd.DataFrame) -> pd.Series:
    """Say which runs of a run sheet are confirmation runs: those its :data:`CONFIRMATION` column marks."""
    return _runs_marked(runs, CONFIRMS)


def _on_path(runs: pd.DataFrame) -> pd.Series:
    """Say which runs of a run sheet are runs on the path of steepest ascent: those marked :data:`ON_PATH`."""
    return _runs_marked(runs, ON_PATH)


def _failed(runs: pd.DataFrame) -> pd.Series:
    """Say which runs of a run sheet failed: those marked :data:`FAILED`, which have no result and will have none."""
    return _runs_marked(runs, FAILED)


def _design_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the runs the model is fitted to: the run sheet less its confirmation runs and its runs on the path.

    A confirmation run is made at the settings the model recommends, to see whether the process
    gives what the model predicts there. Fitted to it, the model would be judged on a run it was
    made to fit, so every fit leaves the confirmation runs out, as if they were not on the sheet.
    A run on the path of steepest ascent is made past the ranges, where this study's model does
    not reach: it belongs to the next study, which is centered on the best of them.
    """
    apart = _confirming(runs) | _on_path(runs)
    if apart.all():
        raise ValueError(
            "Every run on the run sheet is marked as a confirmation run, and the model is fitted to the design's runs."
        )
    return runs.loc[~apart].drop(columns=[CONFIRMATION], errors="ignore").reset_index(drop=True)


def _coded(runs: pd.DataFrame, factors: list[dict]) -> pd.DataFrame:
    """Code each factor's settings to -1 at its low value and +1 at its high value, a category's labels too."""
    return pd.DataFrame({f["name"]: _coded_column(runs, f) for f in factors})


def _coded_column(runs: pd.DataFrame, factor: dict) -> pd.Series:
    """Code one factor's settings; a categorical factor's runs must each be at one of its levels.

    A categorical factor of k levels is coded as the library codes it, its levels spread evenly from
    -1 to +1 in their order (``categorical_codes``): -1 and +1 for two, -1, 0 and +1 for three.
    """
    column = runs[factor["name"]]
    if not _categorical(factor):
        return (column - (factor["high"] + factor["low"]) / 2) / ((factor["high"] - factor["low"]) / 2)
    codes = np.linspace(-1.0, 1.0, len(_levels_of(factor)))
    return pd.Series(codes[_level_indices(runs, factor)], index=column.index)


def _level_indices(runs: pd.DataFrame, factor: dict) -> np.ndarray:
    """Return which level each run of a categorical factor is at, refusing a run at none of them.

    A blank setting is named by its run, never by the ``nan`` that pandas reads it as (#1006).
    """
    levels = _levels_of(factor)
    column = runs[factor["name"]]
    found = [_level_index(v, levels) for v in column]
    if None in found:
        at = found.index(None)
        other = column.iloc[at]
        if pd.isna(other) or (isinstance(other, str) and not other.strip()):
            run = runs["Run order"].iloc[at] if "Run order" in runs.columns else at + 1
            raise ValueError(
                f"Factor {factor['name']}: run {int(run)} has no setting; each run must be at {_listed(levels, 'or')}."
            )
        raise ValueError(f"Factor {factor['name']}: each run must be at {_listed(levels, 'or')}, not {other!r}.")
    return np.array(found, dtype=int)


def _design_frame(runs: pd.DataFrame, spec: dict, columns: list[str] | tuple[str, ...] = ()) -> pd.DataFrame:
    """Return the runs as the analysis fits them: the coded settings, and each run's block if it has one.

    A categorical factor of three levels or more is fitted as its contrasts (:func:`_contrasts`), a
    column per level but the last, in place of its one coded column. A factor whose indicators the
    model's ``columns`` name has them too (:func:`_nested`).
    """
    frame = _coded(runs, spec["factors"])
    for f in spec["factors"]:
        if _several(f):
            index = _level_indices(runs, f)
            at = frame.columns.get_loc(f["name"])
            frame = frame.drop(columns=f["name"])
            for j, name in enumerate(_contrast_names(f)):
                frame.insert(at + j, name, _contrasts(index, len(_levels_of(f)))[:, j])
        if _categorical(f) and set(_indicator_names(f)) & set(columns):
            index = _level_indices(runs, f)
            for j, name in enumerate(_indicator_names(f)):
                frame[name] = _indicators(index, len(_levels_of(f)))[:, j]
    if _blocked(spec):
        frame[BLOCK] = runs[BLOCK].to_numpy()
    return frame


def _term_name(term: tuple[int, ...], names: list[str]) -> str:
    """Name a scenario's term, given as factor positions, as ``analyze_experiment`` names it."""
    if not term:
        return "Intercept"
    if len(term) == 2 and term[0] == term[1]:
        return f"I({names[term[0]]} ** 2)"
    return ":".join(names[i] for i in term)


def _random_terms(k: int, rng: np.random.Generator) -> dict[tuple[int, ...], float]:
    """Draw a process: two or three active factors, with an interaction or curvature among them.

    The one factor of a study of one is active, with curvature.
    """

    def size() -> float:
        return round(float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 4.0)), 2)

    active = sorted(int(i) for i in rng.choice(k, size=min(k, int(rng.integers(2, 4))), replace=False))
    terms: dict[tuple[int, ...], float] = {(): round(float(rng.uniform(40.0, 80.0)), 1)}
    terms.update({(i,): size() for i in active})
    if len(active) == 1:
        terms[(active[0], active[0])] = size()
        return terms
    i, j = (int(v) for v in sorted(rng.choice(active, size=2, replace=False)))
    terms[(i, j) if rng.random() < 0.6 else (i, i)] = size()
    return terms


def _scenario_process(
    key: str,
    names: list[str],
    request: dict,
    categorical: tuple[str, ...] = (),
    typical: float | None = None,
    noise: float | None = None,
    place: int = 0,
) -> TrueProcess:
    """Return the scenario's process over the reader's factors, with the noise the reader chose.

    A term over a factor the reader does not have is left out, and so is the square of a categorical
    factor, which takes one value, +1, at both of its levels. A scenario's effects are sizes in
    noise standard deviations; given the response's ``typical`` value and run-to-run ``noise``,
    the process is centered on the one and its effects scaled by the other, so practice results
    look like the reader's own. Without them the scenario's own center and a noise of 1 are kept.

    ``place`` is the response's place in the brief, 0 for the first. The first response follows the
    scenario, with the noise the reader chose (``sigma``); a later one follows it moved to other factors
    (see :func:`_moved_terms`), with its own run-to-run noise, else the scenario's.
    """
    if key in MIXTURE_SCENARIOS:
        raise ValueError(
            f"The process {MIXTURE_SCENARIOS[key]['label']!r} is for a mixture's components: choose another for "
            "factors with ranges."
        )
    if key not in SCENARIOS:
        raise ValueError(f"Unknown process {key!r}.")
    scenario = SCENARIOS[key]
    terms = scenario["terms"]
    if terms is None:
        terms = _random_terms(len(names), np.random.default_rng(int(request.get("seed", 1))))
    kept = _moved_terms({t: c for t, c in terms.items() if all(i < len(names) for i in t)}, place, len(names))
    squares = {t for t in kept if len(t) == 2 and t[0] == t[1] and names[t[0]] in categorical}
    scale = 1.0 if noise is None else noise
    coefficients = {
        _term_name(t, names): (c if typical is None else typical) if not t else c * scale
        for t, c in kept.items()
        if t not in squares
    }
    if place:
        return TrueProcess(coefficients, sigma=scenario["sigma"] if noise is None else noise)
    return TrueProcess(coefficients, sigma=_noise(request, scenario["sigma"]))


def _noise(request: dict, default: float) -> float:
    """Read the noise standard deviation a simulation asks for, or ``default`` when it names none."""
    # A noise of 0 is refused, not read as "not given": the reader would see results with noise they did not ask for.
    sigma = default if request.get("sigma") is None else _number(request["sigma"])
    if sigma is None or sigma <= 0:
        raise ValueError("The noise standard deviation must be a number above 0.")
    return sigma


def _mixture_process(
    key: str,
    names: list[str],
    request: dict,
    typical: float | None = None,
    noise: float | None = None,
    place: int = 0,
) -> TrueProcess:
    """Return a mixture scenario's process over the reader's components, a Scheffé quadratic model in proportions.

    As for a process over factors with ranges (see :func:`_scenario_process`), the scenario's sizes
    are in noise standard deviations: given the response's ``typical`` value and run-to-run
    ``noise``, each pure component's response sits around the one, at the scenario's distances
    scaled by the other. A blend of a component the reader does not have is left out.

    ``place`` is the response's place in the brief, 0 for the first. A later response follows the
    scenario turned ``place`` components along, so a different component is best for it, with its own
    run-to-run noise, else the scenario's.
    """
    if key in SCENARIOS:
        labels = _listed([repr(s["label"]) for s in MIXTURE_SCENARIOS.values()])
        raise ValueError(
            f"The process {SCENARIOS[key]['label']!r} is for factors with ranges: a mixture's results are simulated "
            f"from {labels}."
        )
    if key not in MIXTURE_SCENARIOS:
        raise ValueError(f"Unknown process {key!r}.")
    scenario = MIXTURE_SCENARIOS[key]
    scale = 1.0 if noise is None else noise
    centre = scenario["centre"] if typical is None else typical
    k = len(names)

    def turned(i: int) -> int:
        return (i + place) % k

    coefficients = {name: centre + scenario["pure"].get((i - place) % k, 0.0) * scale for i, name in enumerate(names)}
    for (i, j), size in scenario["blends"].items():
        if j < k:
            first, second = sorted((turned(i), turned(j)))
            coefficients[f"{names[first]}:{names[second]}"] = size * scale
    if place:
        return TrueProcess(coefficients, sigma=scenario["sigma"] if noise is None else noise)
    return TrueProcess(coefficients, sigma=_noise(request, scenario["sigma"]))


#: How far each process variable of a mixture moves the response of two of its components, from the middle of
#: its range to its high value, in noise standard deviations: up for one component, down for the next.
PROCESS_SHIFTS = (6.0, -3.0)


def _blend_process_truth(key: str, spec: dict, request: dict, **known: Any) -> TrueProcess:  # noqa: ANN401
    """Return a mixture scenario's process over the components, each process variable changing how two of them act.

    The blend's part is the scenario's own (:func:`_mixture_process`). Each process variable then raises the
    response of one component and lowers that of the next (:data:`PROCESS_SHIFTS`), a different pair for each
    variable, so the fit has an effect of each process variable to find.
    """
    names = [f["name"] for f in spec["factors"]]
    process = [f["name"] for f in spec["factors"] if f.get("process")]
    components = [n for n in names if n not in process]
    blend = _mixture_process(key, components, request, **known)
    coefficients = dict(blend.coefficients)
    for i, variable in enumerate(process):
        for step, shift in enumerate(PROCESS_SHIFTS):
            coefficients[f"{components[(i + step) % len(components)]}:{variable}"] = shift * blend.sigma
    return TrueProcess(coefficients, sigma=blend.sigma)


def _moved_terms(terms: dict[tuple[int, ...], float], place: int, k: int) -> dict[tuple[int, ...], float]:
    """Move a scenario's terms to other factors, for the response in ``place`` (0 for the first) of ``k`` factors.

    The first response follows the scenario as it is. A later one follows it moved, so its best settings lie
    elsewhere and the responses have to be balanced: what the scenario puts on factor ``i`` acts on factor
    ``(i + place) mod k``, and for an odd ``place`` every factor's setting is reflected, high for low, which
    flips the sign of each term of odd order (a main effect, a three-factor interaction) and keeps the others
    (the intercept, a two-factor interaction, a square). Moving the factors round is one to one, so no two
    terms land on one.
    """
    if not place:
        return terms
    sign = -1.0 if place % 2 else 1.0
    return {tuple(sorted((i + place) % k for i in t)): c * sign ** len(t) for t, c in terms.items()}


def _truth(process: TrueProcess) -> list[dict[str, Any]]:
    """List a process's terms as the analysis lists its coefficients."""
    return [{"term": t, "label": _pretty(t), "coefficient": c} for t, c in process.coefficients.items()]


def simulate(request: dict) -> dict:
    """Simulate the results of the page's runs from a known process, in coded units, plus noise.

    The responses are rounded to the noise's precision, two significant decimals below
    its standard deviation, as a measurement would be.

    Each response has a process of its own (see :func:`_scenario_process`), and its noise is drawn
    with the seed plus :data:`SEED_STEP` times its place. The first response's results, process and
    noise are the reply's own keys, as for a study of one response; with several, ``more`` holds
    each later response's, by its column, with its ``seed``.
    """
    spec = _checked_spec(request.get("spec") or {})
    if any("kind" in response for response in _responses(spec)):  # the page says so beside its practice buttons
        raise ValueError(
            "Practice results are simulated as measured amounts, so a study with a pass and fail result or a count "
            "has none."
        )
    runs = _runs_frame(request, spec)
    names = [f["name"] for f in spec["factors"]]
    mixture = _mixture(spec)
    key = str(request.get("scenario") or ("blend" if mixture else "reactor"))
    seed = int(request.get("seed", 1))
    # A mixture's process is in the proportions themselves, which are not coded; its process variables are.
    if _with_process(spec):
        settings = _blend_process_frame(runs, spec)
    else:
        settings = runs[names].astype(float) if mixture else _coded(runs, spec["factors"])
    simulated = []
    for place, response in enumerate(_responses(spec)):
        known = {"typical": response.get("typical"), "noise": response.get("noise"), "place": place}
        if _with_process(spec):
            process = _blend_process_truth(key, spec, request, **known)
        elif mixture:
            process = _mixture_process(key, names, request, **known)
        else:
            process = _scenario_process(key, names, request, _categorical_names(spec), **known)
        values = process.simulate(settings, random_state=seed + SEED_STEP * place)
        decimals = max(0, 2 - math.floor(math.log10(process.sigma)))
        truth = _contrast_truth(_truth(process), spec)
        simulated.append(
            {
                "sigma": process.sigma,
                "seed": seed + SEED_STEP * place,
                "responses": [round(float(v), decimals) for v in values],
                "truth": truth,
                "equation": _equation(response.get("label") or response["name"], truth),
                "inactive": [name for name in names if name not in process.factors],  # factors the process leaves out
            }
        )
    first, *more = simulated
    label = (MIXTURE_SCENARIOS if mixture else SCENARIOS)[key]["label"]
    reply = {"scenario": key, "label": label, **first, "seed": seed}
    if more:
        reply["more"] = {r["name"]: one for r, one in zip(_responses(spec)[1:], more, strict=True)}
    return reply


def _contrast_truth(truth: list[dict], spec: dict) -> list[dict]:
    """Write a simulated process over the columns the model is fitted on.

    The process moves the response by its coefficient times a factor's coded setting, so a
    categorical factor of k levels moves it evenly across its levels, from -c at the first to +c at
    the last. Over the factor's contrasts (:func:`_contrasts`) that is the coefficient c times each
    level's code, for each level but the last, and the same for each of its interactions: a term's
    coefficient is spread over the products of its factors' contrasts, each times their levels' codes.
    """
    several = {f["name"]: f for f in spec["factors"] if _several(f)}
    if not several:
        return truth
    out: dict[str, float] = {}
    for t in truth:
        term, value = str(t["term"]), float(t["coefficient"])
        if term == "Intercept" or term.startswith("I("):
            out[term] = out.get(term, 0.0) + value
            continue
        choices = []
        for name in term.split(":"):
            if name in several:
                codes = np.linspace(-1.0, 1.0, len(_levels_of(several[name])))
                choices.append(list(zip(_contrast_names(several[name]), codes[:-1], strict=True)))
            else:
                choices.append([(name, 1.0)])
        for product in itertools.product(*choices):
            column = ":".join(name for name, _ in product)
            out[column] = out.get(column, 0.0) + value * math.prod(code for _, code in product)
    return [
        {"term": term, "label": _level_words(_pretty(term), spec), "coefficient": round(value, 12) + 0.0}
        for term, value in out.items()
    ]


def analyze_runs(request: dict) -> dict:
    """Fit the model to the runs the page holds, with the responses typed or simulated there.

    ``truth``, the process the results were simulated from, adds each coefficient's true value.
    ``response`` names the response to analyze, by its column; the first without it. Each response
    is fitted to the runs that have its result, so a run with some of its results in counts for those.
    ``set_aside`` lists the run orders the reader set aside from this fit, which come with no result:
    a refusal for too few runs then says which runs are set aside, and which are still to do.
    """
    spec = _checked_spec(request.get("spec") or {})
    runs, _ = _on_model_scale(_runs_frame(request, spec), spec)  # the spec as sent: the reply gives it back
    spec = _for_response(spec, request.get("response"))
    model = request.get("model") or spec["model"]
    sent = request.get("set_aside")
    aside = {run for run in sent if isinstance(run, int)} if isinstance(sent, list) else set()
    return _analysis(runs, spec, model, request.get("truth"), control=request.get("control"), aside=aside)


def _true_coefficients(truth: list[dict], names: list[str]) -> dict[str, float]:
    """Read a simulated process's terms, refusing any that are not terms of the reader's factors."""
    process = TrueProcess({str(t["term"]): float(t["coefficient"]) for t in truth}, sigma=1.0)
    missing = [f for f in process.factors if f not in names]
    if missing:
        raise ValueError(f"The true process names factors the design does not have: {missing}.")
    return dict(process.coefficients)


def _add_true_values(coefficients: list[dict], coded: pd.DataFrame, formula: str, truth: dict[str, float]) -> None:
    """Give each coefficient the value the same fit gives on the true process's results without noise.

    That is the true value of what the coefficient estimates: the term's own coefficient
    when the design separates it from the others, the signed sum over its chain when the
    design cannot, and the intercept together with any square a two-level design cannot
    tell apart from it. A term the process has but the model leaves out shifts the
    estimates it is correlated with, and the true values show by how much.
    """
    mean = TrueProcess(truth, sigma=1.0).mean(coded)
    with _listening():
        noiseless = doe.analyze_experiment(
            coded,
            pd.Series(mean, name="y"),
            model=formula,
            analysis_type="coefficients",
            coding="actual",
            significance_level=significance(),
        )
    # Rounded to drop the rounding error of a fit with no noise (a true zero reads 1e-14).
    expected = {c["term"]: round(c["coefficient"], 9) + 0.0 for c in noiseless["coefficients"]}
    for c in coefficients:
        c["true_value"] = expected.get(c["term"])


# --------------------------------------------------------------------------- a table of the reader's own
#: The most a table of the reader's own may hold: its text or file in bytes, and its columns. Its rows are a
#: study's, :data:`MAX_GIVEN_RUNS`.
MAX_TABLE_BYTES = 2_000_000
MAX_TABLE_COLUMNS = 60

#: The most a workbook may unpack to: it is a zip file, and its size as sent says little of its size in memory.
MAX_UNPACKED_BYTES = 50_000_000

#: A numeric column at this many settings or fewer looks set by a design, not measured.
FEW_SETTINGS = 5

#: Cells a spreadsheet or a logger writes for "no value".
_BLANK_CELLS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}

#: What a column of a table can be in a study: a factor, a response, the runs' block or one of their plots, the order
#: the runs were made in, or none of them.
TABLE_ROLES = ("factor", "response", "block", "whole_plot", "sub_plot", "plot_row", "plot_column", "order", "ignore")

#: The specification's key for the runs as given of each column that groups them, by its role.
GROUPING_KEYS = {
    "block": "blocks",
    "whole_plot": "whole_plots",
    "sub_plot": "sub_plots",
    "plot_row": "plot_rows",
    "plot_column": "plot_columns",
}

#: Headings of columns that group the runs, in blocks or in whole plots (a split-plot design), by the role each guesses.
_GROUPING = {
    "block": re.compile(r"(?i)^blocks?$"),
    "whole_plot": re.compile(r"(?i)^(whole[ _-]?plots?|wholeplots?)$"),
    "sub_plot": re.compile(r"(?i)^(sub[ _-]?plots?)$"),
    "plot_row": re.compile(r"(?i)^(plot[ _-]?rows?)$"),
    "plot_column": re.compile(r"(?i)^(plot[ _-]?columns?)$"),
}

#: Headings of columns that number or date the runs: no factor and no response.
_BOOKKEEPING = re.compile(
    r"(?i)^(run|runs|std|standard|order|run[ _-]?order|std[ _-]?order|id|index|no\.?|#|obs\w*|date)$"
)

#: The heading of a column that holds the order the runs were made in, as Minitab and others head it; and those that
#: may hold it. "Run" alone is left to the reader, as a table numbers its runs in many orders.
_RUN_ORDER = re.compile(r"(?i)^run[ _-]?order$")
_MAYBE_RUN_ORDER = re.compile(r"(?i)^(runs?|order|run[ _-]?order)$")

#: The columns each DOE program writes beside a design's factors and responses, to number and place its runs, as
#: (headings that name the program, any set of them; the program's bookkeeping columns), each heading compared
#: without case or marks, its words kept apart: Minitab writes "StdOrder" and Design-Expert "Std Order". Minitab's
#: CenterPt and OptPoint hold 0 and 1, so without this they are guessed factors. A block column is kept, as the runs'
#: blocks. Sources: Minitab's "How Minitab stores design information in the worksheet" and
#: Stat-Ease's "Design Layout Screen".
_EXPORTERS = {
    "Minitab": (({"stdorder", "runorder"},), {"stdorder", "runorder", "centerpt", "pttype", "optpoint"}),
    "MODDE": (({"exp no", "exp name"}, {"exp no", "inclexcl"}), {"exp no", "exp name", "run order", "inclexcl"}),
    "Design-Expert": (
        ({"std order", "run order"}, {"std", "run", "space type"}, {"std", "run", "build type"}),
        {
            *("std order", "run order", "std", "run", "design id"),
            *("space point type", "build point type", "space type", "build type"),
        },
    ),
    "JMP": (({"pattern"},), {"pattern"}),
}

#: Design-Expert heads each factor's column with its letter: "A:Temp", or "a:Temp" when the factor is hard to change.
#: Seen in Design-Expert 12 (April 2020), whose exports head the run columns Std and Run, where Stat-Ease's current
#: documentation names them Std Order and Run Order: both are read.
_DESIGN_EXPERT_FACTOR = re.compile(r"^([A-Za-z]{1,2}):\s*(\S.*)$")

#: The line Design-Expert writes in a workbook above the headings: "Factor 1", "Response 1".
_DESIGN_EXPERT_ABOVE = re.compile(r"(?i)^(factor|response) \d+$")

#: A heading that ends in its units: "Temp (degC)" or "Yield [%]".
_WITH_UNITS = re.compile(r"^(.*?)\s*[\(\[]\s*([^\)\]]{1,32})\s*[\)\]]\s*$")

#: How strongly two factors must move together before the page says so, and before it says they can hardly be separated.
MOVED_TOGETHER = 0.7
NOT_SEPARABLE = 0.95
#: Past this correlation two terms are one column to the runs, and no number of runs like them tells the two apart;
#: short of it, enough runs do. Mirrors logic.js's ONE_COLUMN, for the words of the correlation map.
ONE_COLUMN = 0.999


class _Typed(float):
    """A number of a table, with its ``digits`` as typed when it is a whole number that no float holds exactly.

    It is a number wherever a number is asked for, and its digits wherever the column names a block, a plot or a
    level, so that 12345678901234567 and 12345678901234568 stay two.
    """

    digits: str | None = None


def _with_digits(number: float, text: str) -> float:
    """Return a number read from ``text`` with its digits, when it is a whole number that a float does not hold."""
    if not re.fullmatch(r"[-+]?\d+", text) or int(text) == int(number):
        return number
    typed = _Typed(number)
    typed.digits = str(int(text))
    return typed


def _cell(value: object) -> float | str | None:
    """Read one cell of a table: a finite number, a label, or None for a blank. Nothing in it is ever evaluated."""
    if value is None or isinstance(value, bool):
        return None if value is None else str(value)
    if isinstance(value, (int, float)):
        try:
            return float(value) if math.isfinite(value) else None
        except OverflowError:  # a whole number past what a float holds: no setting and no result
            return None
    text = str(value).strip()
    if text.lower() in _BLANK_CELLS:
        return None
    number = _number(text) if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", text) else None
    return text[:64] if number is None else _with_digits(number, text)


def _is_number(text: str, *, comma: bool) -> bool:
    """Say whether a cell is a number, one with a comma in it (1,5 or 1,050.5) where ``comma`` says it may be."""
    marked = [r"[-+]?\d+,\d+", *_GROUPED.values()] if comma else []
    return isinstance(_cell(text), float) or any(re.fullmatch(pattern, text) for pattern in marked)


def _split_lines(text: str) -> tuple[list[list[str]], str]:
    """Split delimited text into cells, and say which mark splits it: a tab, a semicolon, a comma or a bar.

    It is the mark that splits every line, the headings included, into the same number of cells, two or more. Of
    several, it is the one that leaves the most of the runs' cells numbers, and of those that leave as many the first
    of a tab, a semicolon, a comma and a bar. A fraction would not do: a wrong split makes fewer and longer cells. A bar
    is also typed inside a cell (10|20), so it is out unless it makes more columns than every other such mark, and then
    wins a tie. When no mark does, as in a table with a short line, it is the one most often found in the first lines,
    of those that split the headings: decimal commas are in the numbers, not in the headings.
    """
    import csv  # noqa: PLC0415 - only a reader's own table needs it

    split: dict[str, list[list[str]]] = {}
    unclosed: dict[str, csv.Error] = {}
    wide = {}  # the marks that split the line of headings, with into how many
    alike = {}  # those that split every line into as many cells, with how many of the runs' cells are numbers
    for mark in "\t;,|":
        try:
            split[mark] = list(csv.reader(io.StringIO(text), delimiter=mark))
        except csv.Error as err:
            unclosed[mark] = err
            continue
        lines = [row for row in split[mark] if any(map(str.strip, row))]
        if lines and len(lines[0]) > 1:
            wide[mark] = len(lines[0])
            # A mark at the end of every line splits nothing: two columns or more hold something.
            as_many = len({len(row) for row in lines}) == 1
            if as_many and sum(any(map(str.strip, column)) for column in zip(*lines, strict=True)) > 1:
                alike[mark] = sum(_is_number(cell.strip(), comma=mark != ",") for row in lines[1:] for cell in row)
    if "|" in alike and any(wide[mark] >= wide["|"] for mark in alike if mark != "|"):
        del alike["|"]
    if alike:
        mark = max(alike, key=lambda m: (alike[m], m == "|"))  # a bar still here makes the most columns, and wins a tie
        return split[mark], mark
    sample = "\n".join(text.splitlines()[:20])
    delimiter = max([mark for mark in ",;\t|" if mark in wide or mark in unclosed] or ",;\t|", key=sample.count)
    if delimiter in unclosed:
        raise ValueError(
            "The table could not be split into columns: look for a quote that is opened and never closed."
        ) from unclosed[delimiter]
    return split[delimiter], delimiter


#: The other mark, by a number's decimal mark: the one that may separate its thousands.
_THOUSANDS = {".": ",", ",": "."}

#: A number with its thousands apart, by its decimal mark: 1,050 and 1,234,567.5 for a point.
_GROUPED = {
    mark: re.compile(rf"[-+]?[1-9]\d{{0,2}}(?:{re.escape(other)}\d{{3}})+(?:{re.escape(mark)}\d+)?")
    for mark, other in _THOUSANDS.items()
}


class _TwoWays(_Typed):
    """A number typed so that it can be read two ways, as 1,050 is 1.05 or 1050, or with its thousands apart.

    ``typed`` is the cell as it stood, ``mark`` the decimal mark its own column shows, if it shows one, and
    ``elsewhere`` what the other columns show.
    """

    typed: str
    mark: str | None
    elsewhere: str


def _decimal_mark(text: str) -> str | None:
    """Say which decimal mark a cell shows: a point in 12.5, 1,050.5 and 1,234,567, a comma in 950,25, none in 1,050."""
    for mark, other in _THOUSANDS.items():
        if _GROUPED[mark].fullmatch(text) and (mark in text or text.count(other) > 1):
            return mark
        if re.fullmatch(rf"[-+]?\d*{re.escape(mark)}\d+([eE][-+]?\d+)?", text) and not _GROUPED[other].fullmatch(text):
            return mark
    return None


def _csv_cells(text: str) -> list[list[float | str | None]]:
    """Read delimited text. Where its columns are not split by commas, a comma may be a decimal mark in its numbers.

    A column's decimal mark is the one its own unambiguous cells show (:func:`_decimal_mark`), and the other mark then
    separates its thousands. In a column whose cells show none, or both, a comma and a point are each a decimal mark.
    What another column shows decides nothing, as a time (14.30) or a label (1.1) has a point in any country. A cell
    that may be a thousand times off is a :class:`_TwoWays`, for the page to say how it was read.
    """
    rows, delimiter = _split_lines(text)
    if delimiter == ",":
        return [[_cell(value) for value in row] for row in rows]
    rows = [row for row in ([value.strip() for value in row] for row in rows) if any(row)]
    if not rows:
        return []
    head, *body = rows
    columns = list(itertools.zip_longest(*body, fillvalue=""))
    shown = [{_decimal_mark(value) for value in column} - {None} for column in columns]
    names = [head[j] if j < len(head) and head[j] else f"Column {j + 1}" for j in range(len(columns))]
    read = [_marked_column(column, j, shown, names) for j, column in enumerate(columns)]
    return [[_marked_cell(value, None) for value in head], *map(list, zip(*read, strict=True))]


def _marked_column(
    cells: tuple[str, ...], at: int, shown: list[set[str | None]], names: list[str]
) -> list[float | str | None]:
    """Read column ``at`` of a table by the decimal mark it shows, given the marks and the name of every column."""
    own = shown[at]
    mark = next(iter(own)) if len(own) == 1 else None
    others = {m: [names[j] for j, marks in enumerate(shown) if j != at and m in marks] for m in _THOUSANDS}
    said = [
        f"the column {_heading({'heading': found[0]})[:40]} writes a decimal {'point' if m == '.' else 'comma'}"
        for m, found in others.items()
        if found
    ]
    # 1,050 is always in doubt; 1.050, as every English table writes a density, only beside a decimal comma.
    doubtful = ",." if others[","] or "," in own else ","
    read = []
    for text in cells:
        cell = _marked_cell(text, mark)
        two_ways = _GROUPED["."].fullmatch(text) or _GROUPED[","].fullmatch(text)
        apart = mark and _GROUPED[mark].fullmatch(text)
        if two_ways and isinstance(cell, float) and (apart or (not mark and any(m in text for m in doubtful))):
            digits = getattr(cell, "digits", None)
            cell = _TwoWays(cell)
            cell.digits = digits
            cell.typed, cell.mark, cell.elsewhere = text, mark, " and ".join(said)
        read.append(cell)
    return read


def _marked_cell(text: str, mark: str | None) -> float | str | None:
    """Read one cell of a column whose decimal mark is ``mark``, or that does not show it (None)."""
    if mark and _GROUPED[mark].fullmatch(text):
        text = text.replace(_THOUSANDS[mark], "")
    return _cell(text.replace(",", ".") if re.fullmatch(r"[-+]?\d+,\d+", text) else text)


def _xlsx_cells(data: bytes, sheet: object) -> tuple[list[list[float | str | None]], list[str], str]:
    """Read one sheet of a workbook, the first unless named: its cells' values, never its formulas."""
    import zipfile  # noqa: PLC0415

    load_workbook = _installed("openpyxl").load_workbook
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as packed:
            unpacked = sum(part.file_size for part in packed.infolist())
    except Exception as err:
        raise ValueError("The file could not be read as an Excel workbook (.xlsx).") from err
    # A workbook is a zip file, and a small one can unpack to gigabytes, which would end Python.
    if unpacked > MAX_UNPACKED_BYTES:
        raise ValueError(f"The workbook unpacks to more than this page reads: {MAX_UNPACKED_BYTES // 1_000_000} MB.")
    try:
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as err:
        raise ValueError("The file could not be read as an Excel workbook (.xlsx).") from err
    names = [str(name) for name in book.sheetnames]
    name = sheet if isinstance(sheet, str) and sheet in names else names[0]
    rows = []
    for i, row in enumerate(book[name].iter_rows(values_only=True)):
        if i > MAX_GIVEN_RUNS + 50:  # blank lines above the heading are few
            break
        rows.append([_cell(value) for value in row[: MAX_TABLE_COLUMNS + 1]])
    return rows, names, name


def _table_of(request: dict) -> tuple[list[str], list[list[float | str | None]], list[str], str | None]:
    """Read the table a reader gave, as text or as a workbook: its headings, its rows, and the workbook's sheets.

    The first line that holds anything is the headings. Lines and columns with nothing in them are left out.
    """
    text, encoded = request.get("text"), request.get("xlsx_base64")
    sheets: list[str] = []
    sheet: str | None = None
    if isinstance(encoded, str) and encoded:
        if len(encoded) > MAX_TABLE_BYTES * 4 // 3 + 4:
            raise ValueError(f"The file is larger than this page reads: {MAX_TABLE_BYTES // 1_000_000} MB at most.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError as err:
            raise ValueError("The file could not be read as an Excel workbook (.xlsx).") from err
        cells, sheets, sheet = _xlsx_cells(data, request.get("sheet"))
    elif isinstance(text, str) and text.strip():
        if len(text.encode()) > MAX_TABLE_BYTES:
            raise ValueError(f"The table is larger than this page reads: {MAX_TABLE_BYTES // 1_000_000} MB at most.")
        cells = _csv_cells(text)
    else:
        raise ValueError("There is no table to read: paste one, or choose a .csv or .xlsx file.")
    cells = [row for row in cells if any(value is not None for value in row)]
    if len(cells) < 3:
        raise ValueError("The table needs a line of headings and at least two runs below it.")
    width = max(len(row) for row in cells)
    cells = _headed_cells([[*row, *[None] * (width - len(row))] for row in cells])
    # A column with a heading and no values is kept: a design exported before it was run has empty responses.
    keep = [j for j in range(width) if any(row[j] is not None for row in cells)]
    if len(keep) > MAX_TABLE_COLUMNS:
        raise ValueError(f"The table has {len(keep)} columns; this page reads {MAX_TABLE_COLUMNS} at most.")
    if len(cells) - 1 > MAX_GIVEN_RUNS:
        raise ValueError(f"The table has {len(cells) - 1} runs; a study holds {MAX_GIVEN_RUNS} at most.")
    headings = [str(cells[0][j]) if cells[0][j] is not None else f"Column {j + 1}" for j in keep]
    headings = [_plain_number(h) for h in headings]
    if len(set(headings)) != len(headings):
        twice = sorted({h for h in headings if headings.count(h) > 1})
        raise ValueError(f"Two columns share the heading {_listed(twice)}: give each column its own.")
    return headings, [[row[j] for j in keep] for row in cells[1:]], sheets, sheet


def _headed_cells(cells: list[list[float | str | None]]) -> list[list[float | str | None]]:
    """Make the three lines Design-Expert writes at the top of a workbook into one line of headings.

    Above the headings it writes "Factor 1" or "Response 1", and below them each one's units; a heading takes its
    units in brackets ("yield [%D]"), as :func:`_column` reads them. Any other table is as it was.
    """
    above = [value for value in cells[0] if value is not None]
    if len(cells) < 5 or not above or not all(isinstance(v, str) and _DESIGN_EXPERT_ABOVE.match(v) for v in above):
        return cells
    names, units = cells[1], cells[2]
    if any(isinstance(value, float) for value in units):  # the first run, not a line of units
        return cells[1:]
    return [
        [f"{n} [{u}]" if n is not None and u is not None else n for n, u in zip(names, units, strict=True)],
        *cells[3:],
    ]


def _plain_number(heading: str) -> str:
    """Write a heading a spreadsheet read as a number, such as 2024.0, as it was typed."""
    return heading[:-2] if re.fullmatch(r"\d+\.0", heading) else heading


def _read_as(values: list[float | str | None]) -> str | None:
    """Say how a column's cells that can be read two ways were read, and what to do if that is wrong; or None."""
    said = []
    for mark in _THOUSANDS:  # the decimal mark the cells were read with
        word, instead = ("point", "comma") if mark == "." else ("comma", "point")
        doubted = [v for v in values if isinstance(v, _TwoWays) and (v.mark == mark if v.mark else mark in v.typed)]
        if not (cells := {v.typed: _level_text(v) for v in doubted}):
            continue
        listed = [f"{typed} as {read}" for typed, read in itertools.islice(cells.items(), 3)]
        shown = "; ".join([*listed, *([f"and {len(cells) - 3} more"] if len(cells) > 3 else [])])
        if doubted[0].mark:
            said.append(
                f"Read with a {instead} between the thousands, as the numbers of this column show a decimal {word}: "
                f"{shown}. If the {instead} is a decimal mark, write a {word} in its place and read the table again."
            )
        else:
            elsewhere = f"; {doubted[0].elsewhere}" if doubted[0].elsewhere else ""
            said.append(
                f"Read with a decimal {word}: {shown}. Nothing in this column settles this{elsewhere}. If the {word} "
                "separates thousands, take it out of these numbers and read the table again."
            )
    return " ".join(said) or None


def _column(heading: str, values: list[float | str | None]) -> dict[str, Any]:
    """Describe one column of a table: what it holds, and the name and units its heading gives a factor or response."""
    there = [v for v in values if v is not None]
    numbers = [v for v in there if isinstance(v, float)]
    kind = "number" if there and len(numbers) == len(there) else "text" if there else "empty"
    with_units = _WITH_UNITS.match(heading)
    words, units = (with_units[1], with_units[2]) if with_units and with_units[1] else (heading, "")
    distinct = list(dict.fromkeys(map(_level_text, there)))
    return {
        "heading": heading,
        "name": suggest_identifier(words),
        "label": words[:64],
        "units": units,
        "kind": kind,
        "filled": len(there),
        "settings": len(distinct),
        "low": min(numbers) if kind == "number" else None,
        "high": max(numbers) if kind == "number" else None,
        "levels": distinct[: MAX_LEVELS + 1] if kind == "text" else None,
        "read_as": _read_as(there),
    }


def _exported_from(headings: list[str]) -> tuple[str | None, list[str]]:
    """Say which DOE program exported a table, from its headings, and which of them that program numbers runs with."""
    plain = [" ".join(re.sub(r"[^a-z0-9 ]", "", heading.lower()).split()) for heading in headings]
    lettered = "run" in plain and any(_DESIGN_EXPERT_FACTOR.match(heading) for heading in headings)
    for program, (signs, bookkeeping) in _EXPORTERS.items():
        if any(sign <= set(plain) for sign in signs) or (lettered and program == "Design-Expert"):
            return program, [heading for heading, key in zip(headings, plain, strict=True) if key in bookkeeping]
    return None, []


def _design_expert_roles(columns: list[dict[str, Any]], aside: frozenset[str]) -> None:
    """Say what each column of a Design-Expert export is, as Design-Expert marks it, in place of a guess.

    A heading with a factor's letter ("a:Temp") is that factor, named without its letter. Group numbers the
    whole plots of a split-plot design. Any other column of numbers, or an empty one not yet measured, that is
    neither bookkeeping nor the block is a response. A table without the letters keeps the guesses.
    """
    if not any(_DESIGN_EXPERT_FACTOR.match(c["label"]) for c in columns):
        return
    for c in columns:
        lettered = _DESIGN_EXPERT_FACTOR.match(c["label"])
        if lettered:
            c["label"], c["name"] = lettered[2], suggest_identifier(lettered[2])
            c["role"] = "factor" if c["settings"] > 1 else "ignore"
        elif c["label"].lower() == "group" and c["settings"] > 1:
            c["role"] = "whole_plot"
        elif c["heading"] not in aside and c["role"] != "block" and c["kind"] in ("number", "empty"):
            c["role"] = "response"


def _guess_roles(columns: list[dict[str, Any]], aside: frozenset[str] = frozenset()) -> None:
    """Guess what each column of a table is: a factor, a response, or neither. The reader changes any of them.

    A column of one setting, of numbers or dates of the runs, or of more labels than a factor has levels, is
    neither. Numbers at a few settings were set, so they are a factor, and labels at a few are a categorical
    one. Numbers at many settings were measured: in a table that looks designed (two columns or more at a few
    settings, or one beside a result or two) they are responses; in a table where nothing was set, as a
    plant's records are, the last is the response and the others are factors. The headings ``aside`` are a DOE
    program's bookkeeping (see :func:`_exported_from`), and so neither.
    """

    def idle(c: dict[str, Any]) -> bool:
        return c["settings"] < 2 or c["heading"] in aside or bool(_BOOKKEEPING.match(c["label"]))

    kept = [c for c in columns if not idle(c)]
    measured = [c for c in kept if c["kind"] == "number" and c["settings"] > FEW_SETTINGS]
    few = [c for c in kept if c["settings"] <= FEW_SETTINGS and (c["kind"] == "number" or c["settings"] <= MAX_LEVELS)]
    # One column at a few settings among many that were measured is a shift or a line in a plant's records, not
    # a design: a design sets two columns or more, or one beside a result or two.
    designed = len(few) > 1 or (len(few) == 1 and len(measured) <= 2)
    for c in columns:
        if idle(c):
            c["role"] = "ignore"
        elif grouping := next((role for role, heading in _GROUPING.items() if heading.match(c["label"])), None):
            c["role"] = grouping
        elif c["kind"] == "text":
            c["role"] = "factor" if c["settings"] <= MAX_LEVELS else "ignore"
        elif c["settings"] <= FEW_SETTINGS:
            c["role"] = "factor"
        else:
            c["role"] = "response" if designed or c is measured[-1] else "factor"
    numbers = [c for c in columns if c["role"] == "factor" and c["kind"] == "number"]
    if numbers and not any(c["role"] == "response" for c in columns):
        numbers[-1]["role"] = "response"  # a table's results are most often its last column
    responses = [c for c in columns if c["role"] == "response"]
    for c in responses[MAX_RESPONSES:]:
        c["role"] = "ignore"
    factors = [c for c in columns if c["role"] == "factor"]
    for c in factors[MAX_FACTORS:]:
        c["role"] = "ignore"


def _guess_run_order(columns: list[dict[str, Any]], n_rows: int, program: str | None) -> None:
    """Mark the column that holds the order the runs were made in: one headed so, with a place of its own for each run.

    Design-Expert heads it "Run". An order that starts again in each block, or has a blank, is the reader's to name.
    """
    for c in columns:
        named = _RUN_ORDER.match(c["label"]) or (program == "Design-Expert" and c["label"].lower() == "run")
        if named and c["kind"] == "number" and c["settings"] == n_rows:
            c["role"] = "order"
            return


def _order_unread(label: str, values: list[float | str | None]) -> str | None:
    """Say what stops a column headed as the run order from being it: a cell that is blank or text. None without one.

    A date or a time that is text is no place either. It could be sorted, but 03/04 is in March or in April, runs of
    one day share a date, and the review page takes numbers alone; the reader who numbers the runs settles all three.
    """
    if not _RUN_ORDER.match(label):
        return None
    if words := next((v for v in values if isinstance(v, str)), None):
        return f"it holds text, such as {words[:40]}, and a run's place is a number"
    return "it has no number for some of the runs" if None in values else None


def _may_be_run_order(label: str, values: list[float | str | None]) -> bool:
    """Say whether a column may hold a run order that the table's rows are not in: it does not hold rising numbers.

    A column headed "Run" or "Order" is one only if it holds numbers, as labels under such a heading are treatments.
    """
    if _order_unread(label, values):
        return True
    if not _MAYBE_RUN_ORDER.match(label) or not any(isinstance(v, float) for v in values):
        return False
    return not all(isinstance(v, float) for v in values) or any(b <= a for a, b in itertools.pairwise(values))


def _order_left_out(label: str, values: list[float | str | None]) -> str | None:
    """Say in the list what to do about a column left out that may hold the run order; None when there is nothing."""
    if why := _order_unread(label, values):
        return (
            f"This column is headed as the order the runs were made in, but {why}. Number the runs 1, 2, 3 in the "
            "order they were made and read the table again."
        )
    if _may_be_run_order(label, values):
        return (
            'If this is the order the runs were made in, choose "The run order": the rows of the table are not in this '
            "order."
        )
    return None


def read_table(request: dict) -> dict:
    """Read a table of the reader's own, pasted or in a .csv or .xlsx file, and guess what each column is.

    ``text`` holds delimited text, or ``xlsx_base64`` a workbook with the ``sheet`` to read (its first without).
    The reply holds the headings and the rows as read, each cell a number, a label or null, and for each column
    what :func:`_column` says of it with a guessed ``role`` (see :func:`_guess_roles`): the page shows them for
    the reader to correct, and sends them back to :func:`import_study`. Nothing in the table is evaluated. A
    design exported from JMP, Minitab, Design-Expert or MODDE is known by its headings: ``exported_from`` names
    the program, and ``set_aside`` the columns it numbers and places the runs with, which are left out. A column's
    ``order_left_out`` says what to do when it is left out and may hold the order the runs were made in, an order the
    rows are not in; its ``read_as`` says how its cells that can be read two ways were read, such as 1,050; and its
    ``digits`` holds, by the row, each whole number that a float does not hold, as it was typed.
    """
    headings, rows, sheets, sheet = _table_of(request)
    columns = [_column(heading, [row[j] for row in rows]) for j, heading in enumerate(headings)]
    program, aside = _exported_from(headings)
    _guess_roles(columns, frozenset(aside))
    if program == "Design-Expert":
        _design_expert_roles(columns, frozenset(aside))
    _guess_run_order(columns, len(rows), program)
    for j, c in enumerate(columns):
        c["order_left_out"] = _order_left_out(c["label"], [row[j] for row in rows])
        typed = {str(i): row[j].digits for i, row in enumerate(rows) if isinstance(row[j], _Typed) and row[j].digits}
        c["digits"] = typed or None
    return {
        "columns": columns,
        "rows": rows,
        "n_rows": len(rows),
        "sheets": sheets,
        "sheet": sheet,
        "exported_from": program,
        "set_aside": [c["heading"] for c in columns if c["heading"] in aside and c["role"] != "order"],
    }


def _sent_table(request: dict) -> tuple[list[dict], list[list]]:
    """Check the table the page sends back with the reader's choices: the columns as read, and their rows."""
    columns, rows = request.get("columns"), request.get("rows")
    if (
        not isinstance(columns, list)
        or not isinstance(rows, list)
        or not 0 < len(columns) <= MAX_TABLE_COLUMNS
        or not 1 < len(rows) <= MAX_GIVEN_RUNS
        or not all(isinstance(c, dict) and c.get("role") in TABLE_ROLES for c in columns)
        or not all(isinstance(row, list) and len(row) == len(columns) for row in rows)
        or not all(value is None or isinstance(value, (int, float, str)) for row in rows for value in row)
    ):
        raise ValueError("The page sent a table this page did not read.")
    cells = [[_cell(value) for value in row] for row in rows]
    for j, column in enumerate(columns):
        digits = column.get("digits")
        for i, row in enumerate(cells if isinstance(digits, dict) else []):
            text, value = digits.get(str(i)), row[j]
            # The digits are the page's to send back, so they count only where they are of the number beside them.
            if isinstance(text, str) and re.fullmatch(r"-?\d{1,309}", text) and value == _number(text):
                row[j] = _with_digits(value, text)
    return columns, cells


def _imported_factor(column: dict, values: list) -> dict[str, Any]:
    """Make a factor of a column the reader chose: numeric over the range of its settings, or categorical."""
    name = str(column.get("name") or "").strip()
    there = [v for v in values if v is not None]
    if all(isinstance(v, float) for v in there):
        low, high = _number(column.get("low")), _number(column.get("high"))
        low, high = (min(there) if low is None else low), (max(there) if high is None else high)
        labels = list(dict.fromkeys(map(_level_text, there)))
        if not low < high and len(labels) > len(set(there)):  # set at two numbers that no float tells apart
            raise ValueError(
                f"Factor {name}: {labels[0]} and {labels[1]} read as the same number. To keep both, put a letter "
                f"before each, such as L{labels[0]}, and read the table again."
            )
        if not low < high:
            raise ValueError(f"{name} has one setting in every run, so these runs say nothing of it: leave it out.")
        return {"name": name, "type": "numeric", "low": low, "high": high, "units": str(column.get("units") or "")[:32]}
    levels = list(dict.fromkeys(map(_level_text, there)))
    if not 2 <= len(levels) <= MAX_LEVELS:
        raise ValueError(
            f"{name} has {len(levels)} different labels, and a categorical factor has 2 to {MAX_LEVELS} levels: "
            "leave it out, or make its column numbers."
        )
    return {"name": name, "type": "categorical", "levels": levels}


def _heading(column: dict) -> str:
    """Name a column of the table as the reader headed it, for a sentence about it."""
    return str(column.get("heading") or "its column")[:120]


#: How :func:`_moved_together` says it, in each of its notes.
MOVED_SAID = re.compile(r" moved together( in these runs \(correlation |\.$)")


def _moved_together(coded: pd.DataFrame) -> list[str]:
    """Say which factors moved together in the runs, strongest first: their effects are then hard to tell apart."""
    names = [name for name in coded.columns if coded[name].std() > 0]
    if len(names) < 2:
        return []
    r = coded[names].corr().to_numpy()
    pairs = sorted(
        ((abs(r[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))), reverse=True
    )
    pairs = [(size, a, b) for size, a, b in pairs if size >= MOVED_TOGETHER]
    said = [
        f"{a} and {b} moved together in these runs (correlation {_correlation_words(size)}): "
        + (
            "their effects cannot be told apart."
            if size > ONE_COLUMN
            else "their effects can hardly be told apart, each known much less precisely than alone."
            if size >= NOT_SEPARABLE
            else "their effects are known less precisely than either alone would be."
        )
        for size, a, b in pairs[:5]
    ]
    if len(pairs) > len(said):
        said.append(f"{len(pairs) - len(said)} more pairs of factors moved together.")
    return said


def _correlation_words(size: float) -> str:
    """Write the size of a correlation to two decimals: one that would round to 1 as above 0.99, to 0 as below 0.01."""
    if size < 0.005:
        return "below 0.01"
    return f"{size:.2f}" if size < 0.995 else "above 0.99"


def _order_made(
    rows: list[list], kept: list[int], at: int | None, block: int | None, heading: str
) -> tuple[list[int], str]:
    """Return the runs ``kept``, by their row, in the order they were made, and the note that says where it is from.

    Column ``at`` holds each run's place in that order, and ``block`` the block of each run, if a column does. The
    places are read as the review page reads them: gaps are nothing, two runs in one place are refused, and places
    that start again in each block take the blocks in the order the table gives them. Without that column the runs are
    in the table's order, which is the order made as far as the page can tell.
    """
    if at is None:
        return kept, (
            "These runs are taken as they were given, in that order, which the page takes as the order they were made "
            "in: the page made none of them."
        )
    from process_improve.review.rules import _in_order  # noqa: PLC0415 - only a table with a run order needs it

    # A block is known by its label, so that two long numbers are two blocks.
    runs = [(i + 1, [_level_text(v) if j == block else v for j, v in enumerate(rows[i])]) for i in kept]
    made = [number - 1 for number, _ in _in_order(runs, at, block)]
    restarts = len({rows[i][at] for i in kept}) < len(kept)
    again = ", a block at a time, as its numbers start again in each block" if restarts else ""
    return made, (
        f"These runs are taken as they were given, in the order they were made, which the column {heading} gives"
        f"{again}: the page made none of them."
    )


def import_study(request: dict) -> dict:
    """Make a study of a table of the reader's own: its factors and responses as chosen, its runs as given.

    ``columns`` and ``rows`` are what :func:`read_table` returned, each column with the ``role`` the reader
    left it, and for a factor or a response the ``name``, ``units`` and (a numeric factor) the ``low`` and
    ``high`` they gave. A run with no setting for some factor is left out, and ``left_out`` lists those by
    their line in the table. The design is :data:`GIVEN`, made by :func:`_given_design`, so everything the
    page does with a design's runs it does with these. With a column whose role is ``order``, the runs are listed in
    the order it gives (see :func:`_order_made`); without one, in the table's.

    ``campaign`` is the study as the page opens one (``checkCampaign`` in campaign.js): the design, and each
    response's results with their sources. The design's notes say what the runs can and cannot show: which
    factors moved together (see :func:`_moved_together`), and, when the factors were not set at a few levels,
    that the runs were not planned as an experiment.
    """
    columns, rows = _sent_table(request)
    at = {id(c): j for j, c in enumerate(columns)}
    chosen = [c for c in columns if c["role"] == "factor"]
    measured = [c for c in columns if c["role"] == "response"]
    if not chosen or not measured:
        raise ValueError("A study needs at least one factor and one response: choose which columns they are.")
    grouping = {role: [c for c in columns if c["role"] == role] for role in GROUPING_KEYS}
    orders = [c for c in columns if c["role"] == "order"]
    if any(len(found) > 1 for found in (*grouping.values(), orders)):
        raise ValueError(
            "Choose one column at most as the block, one at most as the run order, and one at most as each kind of "
            "plot: the whole plot, the sub-plot, the plot row and the plot column."
        )
    needed = [*chosen, *(c for found in grouping.values() for c in found)]
    kept = [i for i, row in enumerate(rows) if all(row[at[id(c)]] is not None for c in needed)]
    if len(kept) < 2:
        raise ValueError("Fewer than two runs have a setting for every factor: leave out a factor with blanks.")
    factors = [_imported_factor(c, [rows[i][at[id(c)]] for i in kept]) for c in chosen]
    if text := next((c for c in measured if any(isinstance(rows[i][at[id(c)]], str) for i in kept)), None):
        raise ValueError(f"The response {text.get('name')} holds text in some runs: a response is a number.")
    unsaid = [] if orders else [c for c in columns if c["role"] == "ignore"]
    unsaid = [
        (c, values)
        for c in unsaid
        if _may_be_run_order(str(c.get("label") or ""), values := [row[at[id(c)]] for row in rows])
    ]
    made, taken = _order_made(
        rows,
        kept,
        at[id(orders[0])] if orders else None,
        at[id(grouping["block"][0])] if grouping["block"] else None,
        _heading(orders[0]) if orders else "",
    )
    # The groups are numbered as they come in the table, whatever order the runs were made in, as levels are listed.
    groups = {
        GROUPING_KEYS[role]: dict(zip(kept, _numbered([rows[i][at[id(c)]] for i in kept]), strict=True))
        for role, found in grouping.items()
        for c in found
    }
    spec = {
        "design_type": GIVEN,
        "factors": factors,
        "responses": [
            {
                "name": str(c.get("name") or "").strip(),
                "label": c.get("label"),
                "units": c.get("units"),
                "goal": "learn",
            }
            for c in measured
        ],
        "runs": [
            [
                rows[i][at[id(c)]] if f["type"] == "numeric" else _level_text(rows[i][at[id(c)]])
                for c, f in zip(chosen, factors, strict=True)
            ]
            for i in made
        ],
        ORDER_UNKNOWN: bool(unsaid),
        **{key: [numbers[i] for i in made] for key, numbers in groups.items()},
    }
    design = _given_design(spec)
    stored = design["spec"]
    settings = pd.DataFrame(spec["runs"], columns=[f["name"] for f in factors])
    notes = _moved_together(
        _coded(settings, stored["factors"])[[f["name"] for f in stored["factors"] if not _several(f)]]
    )
    planned = all(settings[f["name"]].nunique() <= FEW_SETTINGS for f in factors if f["type"] == "numeric")
    if not planned:
        notes.append(
            "These runs were not set out as an experiment: an effect found in them may belong to something else "
            "that changed at the same time. Confirm what matters with runs you plan."
        )
    if grouping["block"] and BLOCK not in design["columns"]:
        notes.append(
            f"The block column, {_heading(grouping['block'][0])}, has one value in every run, so the study has "
            "no blocks."
        )
    notes += [
        f"{_heading(c)}: {str(c['read_as'])[:1000]}" for c in columns if c.get("read_as") and c["role"] != "ignore"
    ]
    notes += [
        f"The column {_heading(c)} was left out: {why}. The runs are in the order of the table, and nothing says "
        "whether they were made in that order."
        if (why := _order_unread(str(c.get("label") or ""), values))
        else f"The column {_heading(c)} was left out. If it holds the order the runs were made in, this study is not "
        "in that order: import the table again with it as the run order."
        for c, values in unsaid
    ]
    left_out = [i + 2 for i in range(len(rows)) if i not in set(kept)]  # its line in the table, under the headings
    if left_out:
        notes.append(
            f"{len(left_out)} of the table's {len(rows)} runs had no setting for some factor, and were left out."
        )
    first, *others = design["facts"]["notes"]  # GIVEN_NOTE, or that the order is not known
    design["facts"]["notes"] = [first if unsaid else taken, *others, *notes]
    results = {str(c.get("name") or "").strip(): [rows[i][at[id(c)]] for i in made] for c in measured}
    first, *others = [r["name"] for r in _responses(stored)]
    sources = {name: ["entered" if v is not None else None for v in values] for name, values in results.items()}
    return {
        "campaign": {
            "title": str(request.get("title") or "")[:200],
            "design": {
                key: design[key] for key in ("spec", "columns", "rows", "model", "n_runs", "facts", "outside_range")
            },
            "responses": results[first],
            "sources": sources[first],
            **(
                {"more_responses": {n: results[n] for n in others}, "more_sources": {n: sources[n] for n in others}}
                if others
                else {}
            ),
            # Runs that were not planned seldom hold a surface's worth of settings: Learn starts on the main effects.
            "model": "" if planned else "main_effects",
        },
        "left_out": left_out,
        "notes": notes,
    }


def _numbered(labels: list) -> list[int]:
    """Give each group of a column a number from 1, in the order they first appear: its blocks or whole plots."""
    order: dict[str, int] = {}
    return [order.setdefault(_level_text(label), len(order) + 1) for label in labels]


def read_workbook(request: dict) -> dict:
    """Read an uploaded workbook into the runs, responses and sources the page holds.

    The first response's results and their sources are ``responses`` and ``sources``, as for a study of
    one response; with several, ``more_responses`` and ``more_sources`` hold each later one's, by its column.
    A run the workbook marks as simulated has every result it holds marked so. ``what_if`` holds the settings
    the reader kept from the what-if panel, when the workbook keeps any (see :func:`_kept_settings`), and
    ``procedure`` how each run is made, from the stored specification, not from the Procedure sheet. A study
    that reads a curve has each run's in ``curves``, from the Curves sheet (see :func:`_curves_read`).
    """
    runs, stored, curve_sheet = _read_workbook(base64.b64decode(request["xlsx_base64"]))
    spec = _checked_spec(stored)
    names = [r["name"] for r in _responses(spec)]
    if missing := next((name for name in names if name not in runs.columns), None):
        raise ValueError(f"The Runs sheet has no {missing!r} column for the results.")
    column = _marks_column(runs, spec)
    marks = runs[column].fillna("").astype(str) if column else pd.Series("", index=runs.index)
    sheet = runs.drop(columns=[column] if column else [])
    results = {}
    infos = {r["name"]: r for r in _responses(spec)}
    for name in names:
        values = _typed_results(runs[name], infos[name])
        sheet[name] = np.nan
        results[name] = (
            [None if pd.isna(v) else float(v) for v in values],
            [
                None if pd.isna(v) else ("simulated" if mark == "simulated" else "entered")
                for v, mark in zip(values, marks, strict=True)
            ],
        )
    (responses, sources), *_ = results.values()
    reply = {
        "spec": spec,
        "columns": list(sheet.columns),
        "rows": [list(row) for row in sheet.itertuples(index=False)],
        "responses": responses,
        "sources": sources,
    }
    if len(names) > 1:
        reply["more_responses"] = {name: results[name][0] for name in names[1:]}
        reply["more_sources"] = {name: results[name][1] for name in names[1:]}
    reply |= _kept_beside(stored) | _kept_asked(stored, names)
    if spec.get("curve") is not None:
        reply["curves"] = _curves_read(curve_sheet, spec["curve"], runs)
    return reply


#: The most settings a study keeps from the what-if panel, and the most characters of the name each is kept under:
#: as ``SCENARIOS_HELD`` in web/campaign.js holds them (tests/web/page/test_parity.py keeps the two in step).
SCENARIOS_HELD = {"count": 20, "name": 80}


def _kept_beside(held: dict) -> dict[str, Any]:
    """Return what a study keeps beside its runs, each checked: what-if settings, the round before, settings, procedure.

    ``held`` is the page's request when a workbook is written and the workbook's stored specification when one is
    read, so both ways keep the same things under the same names.
    """
    checks = {
        "what_if": _kept_settings,
        "builds_on": _built_on,
        "settings": _study_settings,
        "procedure": _procedure,
    }
    return {name: check(held[name]) for name, check in checks.items() if held.get(name)}


#: The most characters of a study's procedure, as ``PROCEDURE_HELD`` in web/campaign.js holds it.
PROCEDURE_HELD = 2000


def _procedure(value: object) -> str:
    """Check how each run is made, in the reader's words: text of at most :data:`PROCEDURE_HELD` characters.

    The characters are counted as the page counts them, in UTF-16 units: a character beyond the first 65,536 (an
    emoji, a mathematical letter) is two, so that a procedure this check keeps, the page keeps too.
    """
    if not isinstance(value, str) or len(value.encode("utf-16-le")) // 2 > PROCEDURE_HELD:
        raise ValueError(f"The procedure is not text of at most {PROCEDURE_HELD:,} characters.")
    return value


#: The most settings a study holds, as ``SETTINGS_HELD`` in web/campaign.js, and what a setting is named.
SETTINGS_HELD = 32
_SETTING_NAME = re.compile(r"[a-z][a-z_]{0,31}")


def _study_settings(value: object) -> dict[str, Any]:
    """Check a study's settings, such as its color map, as ``studySettings`` in web/campaign.js checks them.

    Each is a short text, a number, or true or false, under a name in small letters. One this page does not
    know is kept as it came, so a later page's workbook opens and is saved whole. The significance level is the
    exception: it changes what the study finds, so one the page does not offer is refused.
    """
    if not isinstance(value, dict) or len(value) > SETTINGS_HELD:
        raise ValueError("The workbook's settings are not settings the page reads.")
    for name, held in value.items():
        number = isinstance(held, (int, float)) and math.isfinite(held)
        plain = number or (isinstance(held, str) and len(held) <= 64)  # true and false are numbers to Python
        if not (isinstance(name, str) and _SETTING_NAME.fullmatch(name) and plain):
            raise ValueError(f"The workbook's setting {str(name)[:40]!r} is not a setting the page reads.")
    level = value.get("significance_level", DEFAULT_SIGNIFICANCE)
    if isinstance(level, bool) or level not in SIGNIFICANCE_LEVELS:
        raise ValueError(f"The workbook is judged at a significance level the page does not offer, {level!r}.")
    return dict(value)


def _kept_settings(value: object) -> list[dict[str, Any]]:
    """Check the settings the reader kept from the what-if panel, each under a name, as ``checkCampaign`` checks them.

    Only their shape is checked: a name of one line, each name once, and each setting a number or a
    level, by its factor's name. Whether they still fit the factors is judged where the page lists
    them, so a workbook edited since still opens; what they predict is worked out from its results.
    """
    if (
        not isinstance(value, list)
        or len(value) > SCENARIOS_HELD["count"]
        or not all(map(_kept_one, value))
        or len({one["name"] for one in value}) < len(value)  # each name once
    ):
        raise ValueError("The page sent kept settings this page did not write.")
    return [{"name": one["name"], "settings": dict(one["settings"])} for one in value]


#: The most studies a study builds on (``BUILT_ON_HELD`` in ``web/campaign.js``).
BUILT_ON_HELD = 4


def _built_on(value: object) -> list[dict[str, Any]]:
    """Check the studies a study builds on, the round before it, as ``checkBuiltOn`` in ``web/campaign.js`` checks them.

    Each is the ``id`` that names the earlier study, the ``sha256`` of its runs and results when this
    one was built on it (None when the browser could not work one out), and its ``title`` then. A
    workbook carries them so the study is still a round of its campaign when it comes back.
    """
    if not isinstance(value, list) or len(value) > BUILT_ON_HELD or not all(map(_built_on_one, value)):
        raise ValueError("The page sent a study this one builds on that this page did not write.")
    return [
        {"id": one["id"], "sha256": one.get("sha256"), **({"title": one["title"]} if one.get("title") else {})}
        for one in value
    ]


def _built_on_one(one: object) -> bool:
    """Say whether one study built on is an id of one line, a SHA-256 or none, and a title of one line or none."""
    if not isinstance(one, dict):
        return False
    name, digest, title = one.get("id"), one.get("sha256"), one.get("title")
    line = lambda text, most: (  # noqa: E731
        isinstance(text, str) and len(text) <= most and not any(unicodedata.category(ch) == "Cc" for ch in text)
    )
    return (
        line(name, 100)
        and bool(name.strip())
        and (digest is None or (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None))
        and (title is None or line(title, 200))
    )


def _kept_one(one: object) -> bool:
    """Say whether one kept setting is a name of one line and a number or a level for each factor it names."""
    if not isinstance(one, dict) or not isinstance(one.get("name"), str) or not isinstance(one.get("settings"), dict):
        return False
    name, settings = one["name"], one["settings"]
    return (
        bool(name.strip())
        and len(name) <= SCENARIOS_HELD["name"]
        and not any(unicodedata.category(ch) == "Cc" for ch in name)
        and len(settings) <= MAX_FACTORS
        and all(isinstance(k, str) and len(k) <= LABEL_MOST and _kept_value(v) for k, v in settings.items())
    )


def _kept_value(value: object) -> bool:
    """Say whether a kept setting is a finite number or a level's label."""
    if isinstance(value, str):
        return len(value) <= LABEL_MOST
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _marks_column(runs: pd.DataFrame, spec: dict) -> str | None:
    """Name the run sheet's column of marks, if it has one: an older workbook's ``Source``, unless that is data."""
    data = {*(r["name"] for r in _responses(spec)), *(f["name"] for f in spec["factors"])}
    return next((c for c in (MARKS, "Source") if c in runs.columns and c not in data), None)


def workbook(request: dict) -> dict:
    """Write the page's runs and responses to a workbook the page can analyze again.

    Simulated responses are marked, in the ``MARKS`` column and in the stored
    specification, so the workbook says which values were measured. The model the reader
    analyses with, ``model``, is kept as the specification's ``analysis_model``, so the
    workbook is analyzed the same way when it comes back; with several responses, ``models``
    holds each later response's, by its column, kept as ``analysis_models``.

    A run is marked simulated when every result it holds is: ``sources`` holds the first
    response's sources, and ``more_sources`` each later response's, by its column. The settings the
    reader kept from the what-if panel, ``what_if``, are kept in the stored specification too, and so
    is how each run is made, ``procedure``, which the Procedure sheet also shows. A study that reads a
    curve has each run's ``curves`` on a sheet of their own.
    """
    spec = _checked_spec(request.get("spec") or {})
    if request.get("model"):
        if _mixture(spec):
            _mixture_model(request["model"], spec)
        else:
            _checked_model(request["model"], [f["name"] for f in spec["factors"]], _categorical_names(spec))
        spec = {**spec, "analysis_model": request["model"]}
    if models := request.get("models"):  # each later response's, but one analyzed as designed, as for the first
        chosen = {name: m for name, m in models.items() if m} if isinstance(models, dict) else models
        spec = _checked_spec({**spec, "analysis_models": chosen})
    runs = _runs_frame(request, spec)
    marks = [request.get("sources"), *(request.get("more_sources") or {}).values()]
    marks = [m for m in marks if m and any(m)]
    if marks:
        if bad := next((m for m in marks if not isinstance(m, list) or len(m) != len(runs)), None):
            raise ValueError(f"{len(bad)} sources were sent for {len(runs)} runs.")
        runs[MARKS] = [
            "simulated" if "simulated" in run and all(s in (None, "simulated") for s in run) else ""
            for run in zip(*marks, strict=True)
        ]
    simulated = request.get("simulated")
    if simulated:
        spec = {**spec, "simulated": {k: simulated.get(k) for k in ("scenario", "sigma", "seed")}}
    spec = {**spec, **_kept_beside(request), **_kept_asked(request, [r["name"] for r in _responses(spec)])}
    curves = None
    if spec.get("curve") is not None:
        points = len(spec["curve"]["argument"]["values"])
        curves = _curves_sent(request.get("curves") or [None] * len(runs), len(runs), points)
    return {"xlsx_base64": _to_workbook(runs, spec, curves)}


def _contour_pair(coefficients: list[dict], names: list[str]) -> list[str]:
    """Pick the two factors with the largest main effects, for the response surface."""
    size = {c["term"]: abs(c["coefficient"] or 0.0) for c in coefficients}
    return sorted(names, key=lambda n: -size.get(n, 0.0))[:2]


#: The most settings of a factor the runs are averaged at, for the plots of the runs' averages. A factor at more
#: settings, as in a rotatable central composite design, has settings only a run or two were made at.
MAX_AVERAGED_SETTINGS = 3


def _chosen_pair(raw: object, axes: list[str]) -> list[str] | None:
    """Return the two factors the reader chose to draw the response surface over, or None when they chose none."""
    if raw is None:
        return None
    if not (isinstance(raw, list) and len(raw) == 2 and raw[0] != raw[1] and all(name in axes for name in raw)):
        raise ValueError(f"A response surface is drawn over two different factors of {axes}.")
    return list(raw)


def _residuals_drawn(out: dict[str, Any]) -> bool:
    """Say whether a fit has residuals to draw: not when it uses every run, nor when they are rounding."""
    return out["model_summary"]["df_residual"] > 0 and not out["no_noise"]


def _more_charts(
    spec: dict, axes: list[str], pair: list[str], coded: pd.DataFrame, transform: str | None, *, residuals: bool
) -> dict[str, list[str]]:
    """List the page's further charts this study can draw (see :data:`MORE_CHARTS`), each with the factors it draws.

    ``coded`` holds the runs fitted, a column a factor of ``axes``. A chart of the residuals draws no factor.
    """
    surface = len(pair) > 1
    # Averages of the runs at each setting say something only where runs share settings: three settings or fewer.
    few = [name for name in axes if coded[name].round(6).nunique() <= MAX_AVERAGED_SETTINGS]
    corners = sorted(axes, key=lambda n: (n not in pair, axes.index(n)))[:3]  # the pair drawn, and the next factor
    drawn = {
        "perturbation": axes,
        "main_effects": few or None,
        "interaction": pair if surface and set(pair) <= set(few) else None,
        "surface_3d": pair if surface else None,
        # The library prints the corners on the model's scale, so a transformed fit has no cube.
        "cube": corners if len(corners) == len("xyz") and transform is None else None,
        "normal_probability": [] if residuals else None,
        "residuals_order": [] if residuals else None,
        "prediction_variance": pair if surface else None,
    }
    return {key: drawn[key] for key in MORE_CHARTS if drawn[key] is not None}


#: The library's plots with a point for each run's residual, and how each orders its points given the runs' numbers
#: (``order``) and their residuals, both in the order the runs are listed: as listed, by their number, or by size.
RESIDUAL_PLOTS: dict[str, Callable[[list[int], list[float]], list[int]]] = {
    "residuals_vs_fitted": lambda order, _: order,
    "residuals_vs_order": lambda order, _: sorted(order),
    "normal_probability": lambda order, residuals: [order[i] for i in np.argsort(residuals, kind="stable")],
}


#: How a figure's trace says each of its points is a run, named in the trace's customdata: charts.js marks a run
#: the reader rests on or presses on every chart that draws it, and in the run sheet.
DRAWS_RUNS = "runs"


def _name_runs(figure: dict, kind: str, results: dict, order: list[int]) -> None:
    """Say which run each residual is, where the pointer rests on its point: its place in the order the runs were made.

    A residual out of line is a run to look at again, and the point alone does not say which one.
    """
    residuals = (results.get("residual_diagnostics") or {}).get("residuals")
    if kind not in RESIDUAL_PLOTS or not residuals:
        return
    runs = RESIDUAL_PLOTS[kind](order, residuals)
    for trace in figure["data"]:
        if trace.get("mode") == "markers":
            trace.update(
                customdata=runs, meta=DRAWS_RUNS, hovertemplate="Run %{customdata}<br>Residual %{y:.3g}<extra></extra>"
            )
        else:  # a line through the points, which the pointer would rest on in place of the run under it
            trace["hoverinfo"] = "skip"


def _runs_on_surface(rows: list[dict], pair: list[str], order: list[int]) -> list[int]:
    """Return the run of each point the library draws on a response surface, in the order it draws them.

    shortcut: this repeats how the library's contour plot orders its points (``_design_point_layer``): the runs at
    one setting of the two factors together, the settings in the order the runs first reach them. The plot gives
    each point's words and not its run; were it to give the run, this would read it. A test holds the two in step
    (``test_each_run_on_the_surface_is_named``): each point's result must be its run's.
    """
    places: dict[tuple[float, float], list[int]] = {}
    for run, row in zip(order, rows, strict=True):
        places.setdefault((round(float(row[pair[0]]), 6), round(float(row[pair[1]]), 6)), []).append(run)
    return [run for runs in places.values() for run in runs]


#: How a figure's trace says it is part of an interval drawn around a line, and no line of the library's own.
INTERVAL = "interval"


def interval_words() -> str:
    """Return the name, in a figure's legend, of the band drawn around each of its lines."""
    return f"{confidence_level():.0%} interval"


def _seen_through(colour: str, alpha: float = 0.16) -> str:
    """Return a color as the fill of a band around a line of that color: the same, seen through."""
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", colour):
        return f"rgba(128,128,128,{alpha})"
    red, green, blue = (int(colour[at : at + 2], 16) for at in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def _interval_bands(figure: dict, fitted: _FittedModel, transform: str | None) -> None:
    """Draw the confidence interval, at the study's level, of each line of the chart of each factor's effect, as a band.

    A line alone says where the model puts the response and not how well it knows it there. The band is the
    interval of the prediction, from the fit's own covariance, put back in the response's units with the line;
    each point of a line says its interval where the pointer rests on it. A fit that uses every run has no
    estimate of the error, and its lines have no band.
    """
    lines = figure["data"]
    bands = []
    for line in lines:
        predicted, half = fitted.along(line["name"], np.asarray(line["x"], dtype=float))
        if half is None:
            return
        low, high = (_put_back((predicted + side * half).tolist(), transform) for side in (-1, 1))
        edge = {"type": "scatter", "mode": "lines", "x": line["x"], "line": {"width": 0}, "meta": INTERVAL}
        edge.update(showlegend=False, hoverinfo="skip", legendgroup=line["name"])
        bands += [
            {**edge, "y": low},
            {**edge, "y": high, "fill": "tonexty", "fillcolor": _seen_through(line["line"]["color"])},
        ]
        line.update(
            customdata=list(zip(low, high, strict=True)),
            legendgroup=line["name"],
            hovertemplate="%{y:.4g} (%{customdata[0]:.4g} to %{customdata[1]:.4g})",
        )
    key = {"type": "scatter", "mode": "lines", "x": [None], "y": [None], "name": interval_words(), "meta": INTERVAL}
    key.update(line={"width": 10, "color": _seen_through("", 0.4)}, hoverinfo="skip")
    figure["data"] = [*bands, *lines, key]
    # Where the pointer rests is a coded setting, which the axis marks only at its ends and its middle.
    figure["layout"]["xaxis"].update(
        hoverformat="+.2f", unifiedhovertitle={"text": "At %{x:+.2f}, from -1 (low) to +1 (high)"}
    )


def _average_intervals(figure: dict, fitted: _FittedModel, runs: pd.DataFrame) -> None:
    """Draw the model's interval for the mean at each setting of the chart of the average result at each setting.

    The average of the results at a setting holds whatever the other factors were at in those runs, so their own
    spread is too wide an interval for it. The model's is the least-squares mean's (:meth:`_FittedModel.averaged`):
    a bar at each setting, in the line's color seen through, on the model's scale as the averages are (#1242).
    A fit that uses every run has no estimate of the error, and its averages have no bars.
    """
    codes = {word: code for code, word in SETTING_WORDS.items()}  # each setting's coded value, from its word
    bars = []
    for line in figure["data"]:  # each a factor with numeric settings: one of several levels is not drawn
        if line.get("mode") == "markers":  # the runs behind the line
            continue
        means = [fitted.averaged(line["name"], float(codes.get(x, x)), runs) for x in line["x"]]
        if any(half is None for _, half in means):
            return
        xs = [part for x in line["x"] for part in (x, x, None)]
        ys = [part for mean, half in means for part in (mean - half, mean + half, None)]
        bar = {"type": "scatter", "mode": "lines", "x": xs, "y": ys, "meta": INTERVAL, "hoverinfo": "skip"}
        bar.update(xaxis=line.get("xaxis", "x"), yaxis=line.get("yaxis", "y"))  # in the line's own panel
        bar.update(
            showlegend=False,
            legendgroup=line["name"],
            line={"width": 8, "color": _seen_through(line["line"]["color"], 0.3)},
        )
        bars.append(bar)
        line["legendgroup"] = line["name"]
    if bars:
        key = {"type": "scatter", "mode": "lines", "x": [None], "y": [None], "name": interval_words(), "meta": INTERVAL}
        key.update(line={"width": 8, "color": _seen_through("", 0.4)}, hoverinfo="skip")
        figure["data"] = [*bars, *figure["data"], key]


class _Figures:
    """The figures of one analysis, drawn with the library's plots from its runs (``rows``, in coded units).

    ``order`` numbers each run by its place in the order the runs were made, and ``fitted`` is the fit the figures
    are drawn from. ``drawn`` holds each figure by the page's key for it, as JSON text for Plotly.js; ``asked``
    holds what each asked the library for beyond the runs and their analysis (see :data:`STATED_OPTIONS`), under
    its ``plot_type``.
    """

    def __init__(
        self, spec: dict, rows: list[dict], order: list[int], plotly: ModuleType, fitted: _FittedModel
    ) -> None:
        self.spec, self.rows, self.order, self.plotly, self.fitted = spec, rows, order, plotly, fitted
        self.drawn: dict[str, str] = {}
        self.asked: dict[str, dict[str, Any]] = {}

    def draw(self, key: str, kind: str, results: dict, scale: str | None, **options: Any) -> None:  # noqa: ANN401
        """Draw the library's plot ``kind`` of ``results`` as the page's figure ``key``, on a transform's ``scale``."""
        from process_improve.experiments.visualization.plots import create_plot  # noqa: PLC0415 - imports plotly

        given = options.pop("region_given", None)
        rows = self.rows
        if kind == "residuals_vs_order":  # each residual at its run's own number, which the library reads from here
            rows = [{**row, "RunOrder": number} for row, number in zip(rows, self.order, strict=True)]
        figure = create_plot(
            kind,
            # The runs are fitted as the page codes them. Without the ranges the library reads off the runs, its
            # plots draw -1 to +1 as the page's low and high, whether or not a run is at the end of a range.
            analysis_results={name: value for name, value in results.items() if name != "factor_coding"},
            design_data=rows,
            response_column=self.spec["response"],
            **options,
            confidence_level=confidence_level(),
        )
        dressed = _dressed(figure.to_plotly(), kind, self.spec, options.get("factors_to_plot", []), scale)
        _name_runs(dressed, kind, results, self.order)
        if kind == "perturbation":
            _interval_bands(dressed, self.fitted, scale)
        if kind == "main_effects":
            _average_intervals(dressed, self.fitted, pd.DataFrame(self.rows))
        if kind == "contour":
            runs = _runs_on_surface(self.rows, options["factors_to_plot"], self.order)
            for trace in dressed["data"]:
                if trace.get("mode") == "markers":  # the runs, each named where the pointer rests on it
                    words = [f"Run {run}<br>{said}" for run, said in zip(runs, trace["text"], strict=True)]
                    trace.update(customdata=runs, meta=DRAWS_RUNS, text=words)
        self.drawn[key] = json.dumps(dressed, cls=self.plotly.utils.PlotlyJSONEncoder)
        self.asked[key] = {"plot_type": kind, **{name: options[name] for name in STATED_OPTIONS if name in options}}
        if given is not None:  # the code builds the region from step 1's limits, at the levels the page holds
            self.asked[key]["region_given"] = given
        if kind == "residuals_vs_order":  # the code numbers each residual as the page does, not by its place (#1242)
            self.asked[key]["run_order"] = list(self.order)


def plots(request: dict) -> dict:
    """Draw the analysis of the page's runs with the library's plots, as Plotly figures.

    The response surface of the fitted model over the two factors with the largest
    main effects, the others held at their center; the true surface beside it when the
    results were simulated; the residuals against the fitted values; and, for a
    saturated two-level design, the half-normal plot of the effects with Lenth's
    margins. Each figure is JSON text, for Plotly.js at the version ``plotly_js`` names.

    ``contour_factors`` in the request names the two factors to draw the surface over
    instead (``contour_chosen`` says so, and ``axes`` lists the factors to choose from).
    Beside those, the page's further charts: the same surface in three dimensions and the
    variance of a prediction over it; each factor's effect on the prediction with the others
    at their center (``perturbation``); the runs' averages at each setting (``main_effects``)
    and at each pair of settings of the surface's two factors (``interaction``), for factors
    at three settings or fewer; the predictions at the corners of three factors (``cube``);
    and the residuals against the normal distribution and against the order of the runs.

    With limits on the settings, the surfaces are ``shaded`` where a setting cannot be run;
    when the center of the ranges cannot be run either, the other factors are held at a
    central setting that can, which ``held`` lists in their own units.

    ``plot_options`` holds, for each figure drawn from the analysis, what the library was asked
    for beyond the runs and their analysis: its ``plot_type``, the factors it draws and the coded
    values the others are held at. The page writes the Python that draws each figure from it.
    """
    plotly = _installed("plotly")  # before the library's charts, which import it
    spec = _checked_spec(request.get("spec") or {})
    every_run, _ = _on_model_scale(_runs_frame(request, spec), spec)
    spec = _for_response(spec, request.get("response"))  # the response drawn: the first, or the one named
    if _with_process(spec):
        return _blend_process_plots(request, spec)
    if _mixture(spec):
        return _mixture_plots(request, spec)
    transform = _transform_of(spec)
    names = [f["name"] for f in spec["factors"]]
    categorical = _categorical_names(spec)
    model = _checked_model(request.get("model") or spec["model"], names, categorical)
    fitted, columns = _fitted_model(model, spec)
    runs = _design_runs(every_run)
    response = spec["response"]
    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna().to_numpy()
    coded = _design_frame(runs, spec, columns)[done].reset_index(drop=True)
    y = y[done].reset_index(drop=True).rename(response)
    with _listening():
        fit = _fit_estimable(coded, y, fitted, columns, categorical)
        out = _analyzed(coded, y, fit["formula"], ["coefficients", "residual_diagnostics"], columns)
    rows = coded.assign(**{response: y}).to_dict("records")
    order = runs.loc[done, RUN_ORDER].astype(int).tolist() if RUN_ORDER in runs else list(range(1, len(rows) + 1))
    # A factor of several levels is no axis: the surface holds it at its average level, its contrasts at 0.
    axes = [f["name"] for f in spec["factors"] if not _several(f)]
    chosen = _chosen_pair(request.get("contour_factors"), axes)
    pair = chosen or _contour_pair(out["coefficients"], axes)
    best = _held_at_best(request.get("best"), spec, pair)
    shading, held = _shading(spec, pair, best)

    figures = _Figures(spec, rows, order, plotly, _FittedModel(fit, coded, columns))
    draw = figures.draw
    # One factor has no surface to draw: the page draws its levels, from the analysis's comparison.
    surface = len(pair) > 1
    if surface:
        draw("contour", "contour", out, transform, factors_to_plot=pair, **shading)
    truth = request.get("truth")
    if truth and surface:
        process = TrueProcess({t["term"]: t["coefficient"] for t in truth}, sigma=1.0)
        missing = [f for f in process.factors if f not in columns]
        if missing:
            raise ValueError(f"The true process names factors the design does not have: {missing}.")
        # the simulated process is in the response's units: its surface has nothing to put back
        draw("true_contour", "contour", {"coefficients": _truth(process)}, None, factors_to_plot=pair, **shading)
        del figures.asked["true_contour"]  # drawn from the simulation, which a reader's own analysis does not have
    if _residuals_drawn(fit["out"]):
        draw("residuals", "residuals_vs_fitted", out, transform)
    if fit["lenth"]:
        effects = doe.analyze_experiment(
            coded, y, model=fit["formula"], analysis_type="effects", significance_level=significance()
        )["effects"]
        draw("half_normal", "half_normal", {"effects": effects, "lenth_method": fit["lenth"]}, transform)
    more = _more_charts(spec, axes, pair, coded, transform, residuals=_residuals_drawn(fit["out"]))
    for key, drawn in more.items():
        chart = MORE_CHARTS[key]
        options = {**({"factors_to_plot": drawn} if drawn else {}), **(shading if chart.on_surface else {})}
        draw(key, chart.plot, out, transform if chart.scaled else None, **options)
    return {
        "figures": figures.drawn,
        "contour_factors": pair,
        "contour_chosen": chosen is not None,
        "axes": axes,
        "shaded": "region" in shading,
        "held": held,
        "held_best": best is not None,
        "plot_options": figures.asked,
        "plotly_js": plotly.offline.get_plotlyjs_version(),
    }


def simpler_model(request: dict) -> dict:
    """Propose the terms of the fitted model that the results support, for the reader to accept or not.

    The search is the library's stepwise selection, scored by AICc and keeping effect heredity: an
    interaction stays only with both its main effects. A categorical factor is kept or dropped whole, every
    level with it, and the blocks of a blocked design are in every model the search scores. It
    searches the terms of the standard model ``within``. ``terms`` holds what it keeps, as the page ticks them
    (see :func:`_chosen_terms`); ``kept`` names them as the tables do, ``dropped`` the fitted terms it leaves
    out and ``added`` those it brings in, and ``changed`` says whether they differ from the model fitted.

    A model with one factor nested in another is not searched. A standard model crosses every pair of its
    factors, so within one the search proposes the crossed model back; and the model's own terms cannot be
    given to the library as the page fits them, since the page codes a factor by its levels in one term and by
    its contrasts in another (:func:`_nested`), which a formula over the factors' labels cannot say.
    Nothing is fitted for the reader here: the page puts the terms in its list when the reader asks.
    """
    spec = _checked_spec(request.get("spec") or {})
    every_run, _ = _on_model_scale(_runs_frame(request, spec), spec)
    spec = _for_response(spec, request.get("response"))
    names = [f["name"] for f in spec["factors"]]
    if _mixture(spec):
        raise ValueError("A mixture's model is chosen by name, under Model: the page proposes no simpler one.")
    if "kind" in (spec.get("response_info") or {}):
        raise ValueError("The page proposes no simpler model for a pass and fail result or a count.")
    categorical = _categorical_names(spec)
    model = _checked_model(request.get("model") or spec["model"], names, categorical)
    fitted, columns = _fitted_model(model, spec)
    runs = _design_runs(every_run)
    response = spec["response"]
    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna().to_numpy()
    coded = _design_frame(runs, spec, columns)[done].reset_index(drop=True)
    y = y[done].reset_index(drop=True).rename(response)
    with _listening():
        fit = _fit_estimable(coded, y, fitted, columns, categorical)
        if fit["out"]["model_summary"]["df_residual"] < 1:
            raise ValueError(
                "The model uses every run, so none is left to compare a simpler model with: "
                "judge the effects by Lenth's method, in the table of effects."
            )
        if fit["out"]["no_noise"]:
            raise ValueError(
                "The model fits every result exactly, so these runs leave no noise to judge a simpler model by: take "
                "out the terms whose coefficients are zero, in the list of terms."
            )
        before = _factor_terms(_fitted_terms(fit["out"], columns), spec)
        if _nested(before, spec):
            raise ValueError(
                "The page proposes no simpler model where one factor is nested in another: "
                "take terms out, or add them, in the list of terms."
            )
        # The library searches the terms of a standard model: the one fitted, or for terms the reader chose the
        # smallest that holds them all, so a term they took out can come back when the results call for it.
        within = model if isinstance(model, str) else _standard_model_of(before)
        searched = _searched_frame(runs, spec)[done].reset_index(drop=True)
        chosen = doe.analyze_experiment(
            searched,
            y,
            model=within,
            analysis_type="model_selection",
            coding="actual",
            significance_level=significance(),
        )
    kept = chosen["model_selection"]["selected_terms"]
    return {
        "terms": [_page_term(term) for term in kept],
        "kept": [_pretty(term) for term in kept],
        "dropped": [_pretty(term) for term in before if term not in kept],
        "added": [_pretty(term) for term in kept if term not in before],
        "changed": set(kept) != set(before),
        "within": within,
        "adjusted_r_squared": chosen["model_selection"]["r_squared_adj"],
    }


def _searched_frame(runs: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Return the runs as the search for a simpler model reads them: a column for each factor, and each run's block.

    A numeric factor is coded as the analysis codes it. A categorical factor is its levels' labels, where the
    analysis fits a column for each contrast: the library then knows it for a category, keeps or drops all its
    contrasts together, and searches no square of it. In a standard model every term has the terms below it,
    and there the library's columns for the labels span what the page's own columns do.
    """
    frame = _coded(runs, spec["factors"])
    for f in spec["factors"]:
        if _categorical(f):
            levels = _levels_of(f)
            frame[f["name"]] = [levels[i] for i in _level_indices(runs, f)]
    if _blocked(spec):
        frame[BLOCK] = runs[BLOCK].to_numpy()
    return frame


def _factor_terms(terms: list[str], spec: dict) -> list[str]:
    """Name fitted terms by their factors, each once: a term over a level's column of a factor is the factor's.

    The analysis fits a categorical factor of several levels as a column for each contrast, or for each level
    where another factor is nested in it; the search, and the list the reader ticks, know the factor.
    """
    owner = {
        column: f["name"]
        for f in spec["factors"]
        if _categorical(f)
        for column in (*_contrast_names(f), *_indicator_names(f))
    }
    named = [
        term if term.startswith("I(") else ":".join(dict.fromkeys(owner.get(part, part) for part in term.split(":")))
        for term in terms
    ]
    return list(dict.fromkeys(named))


def _standard_model_of(terms: list[str]) -> str:
    """Name the smallest standard model that holds every one of some fitted terms."""
    if any(term.startswith("I(") for term in terms):
        return "quadratic"
    return "interactions" if any(":" in term for term in terms) else "main_effects"


def _page_term(term: str) -> list[str]:
    """Write a fitted term as the page ticks it: a factor's name once, an interaction's names, a square's twice."""
    squared = _SQUARE.fullmatch(term)
    return [squared[1], squared[1]] if squared else term.split(":")


def _held_at_best(raw: object, spec: dict, pair: list[str]) -> tuple[dict[str, float], list[dict[str, Any]]] | None:
    """Return where the response surface holds the factors it does not draw when the page has the best settings.

    ``raw`` is the best settings as :func:`best_settings` gives them, every factor coded, or None.
    The surface is then a slice through the best settings, so the star the page puts on it sits on
    the surface it marks. Returns the coded values to hold, and each held factor in its own units,
    or its level, for the caption to say; None without best settings.
    """
    if raw is None:
        return None
    factors = spec["factors"]
    if not (
        isinstance(raw, dict)
        and set(raw) == {f["name"] for f in factors}
        and all(_number(v) is not None and -1 - AT_EDGE <= _number(v) <= 1 + AT_EDGE for v in raw.values())  # type: ignore[operator]
    ):
        raise ValueError("The page sent best settings this page did not write.")
    hold: dict[str, float] = {}
    held = []
    for f in factors:
        if f["name"] in pair:
            continue
        coded = float(raw[f["name"]])
        hold[f["name"]] = coded
        value = (
            _level_at(f, coded) if _categorical(f) else (f["low"] + f["high"]) / 2 + coded * (f["high"] - f["low"]) / 2
        )
        held.append({"name": f["name"], "value": value})
    return _held_columns(hold, spec), held


def _shading(
    spec: dict, pair: list[str], best: tuple[dict[str, float], list[dict[str, Any]]] | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return what a response surface needs to shade the settings that cannot be run, and where it holds the others.

    Without limits on the settings, nothing. With them, the region, and the coded values the
    factors not plotted are held at: their center when the center of the ranges can be run, as
    without limits, else a central setting that can be (see ``DesignRegion.centroid``), which is
    listed in the factors' own units for the caption to say.
    """
    shading, held = _limits_shading(spec, pair, best[0] if best else None)
    return ({**shading, "hold_values": best[0]}, best[1]) if best else (shading, held)


def _limits_shading(
    spec: dict, pair: list[str], hold: dict[str, float] | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the region a surface shades by and the settings it holds the other factors at, from the limits alone."""
    if not spec.get("constraints"):
        return {}, []
    factors = _factors(spec)
    whole = _region(factors, [limit["expression"] for limit in spec["constraints"]])
    if whole.rules is not None and set(pair) & set(whole.rules.factors):
        # shortcut: a surface with a limited factor's levels on an axis is drawn unshaded; shade each level's
        # half apart when readers ask for it.
        return {}, []
    # With a limit for some levels: the region at the levels the surface is held at, which the best settings give
    # and so the limits allow, or the first allowed.
    region = _region_at(whole, spec, hold or {})
    assert region is not None  # there are limits, so there is a region
    given = _labels_at(whole, spec, hold or {})  # the levels it is at, for the code that draws the surface (#1242)
    if region.feasible(np.zeros((1, len(region.names))))[0]:
        return {"region": region, "region_given": given}, []
    centroid = region.centroid() or {}
    others = [f for f in factors if f.type != "categorical" and f.name not in pair]
    hold = {f.name: (centroid[f.name] - (f.low + f.high) / 2) / ((f.high - f.low) / 2) for f in others}
    shading = {"region": region, "region_given": given, "hold_values": hold}
    return shading, [{"name": f.name, "value": centroid[f.name]} for f in others]


def _ticks(factor: dict) -> dict[str, Any]:
    """Mark a coded axis at -1, 0 and +1 with the factor's own settings, or a category's two labels."""
    if _categorical(factor):
        return {"tickvals": [-1, 1], "ticktext": [factor["low"], factor["high"]]}
    low, high = factor["low"], factor["high"]
    return {"tickvals": [-1, 0, 1], "ticktext": [_in_figures(factor, v) for v in (low, (low + high) / 2, high)]}


def _in_figures(factor: dict, value: float) -> str:
    """Write a setting of a factor with a range to four significant figures, or to a hundredth of the range if finer.

    Four are too few for a narrow range far from zero: the middle of 1000 to 1005 is 1002.5, not 1002.
    """
    digits = 4
    if value and factor["high"] != factor["low"]:
        finest = math.floor(math.log10(abs(factor["high"] - factor["low"]))) - 2
        digits = max(digits, math.floor(math.log10(abs(value))) - finest + 1)
    return f"{float(f'{value:.{digits}g}'):.15g}"


def _dressed(figure: dict, kind: str, spec: dict, pair: list[str], transform: str | None = None) -> dict:
    """Title a library figure's axes in the reader's words and units, as the page shows it.

    The library draws in coded units and names the axes for any reader: the factors by their
    names, the fitted values as "Fitted Values". Here a response surface's axes are the two
    factors with their units, ticked at their own low, middle and high settings, its colors
    are the response with its units, and the residuals and effects are in the response's units.
    A model fitted on a ``transform``'s scale has its surface put back in the response's units (the
    median there), and its residuals and effects named on that scale, which has no units.
    """
    label, units = _response_words(spec)
    scaled, scale_units = (_scale_words(label, transform), "") if transform else (label, units)
    layout = figure.setdefault("layout", {})

    def title(axis: str, text: str, **more: Any) -> None:  # noqa: ANN401
        layout[axis] = {**layout.get(axis, {}), "title": {"text": text}, **more}

    if kind == "contour":
        factors = {f["name"]: f for f in spec["factors"]}
        for axis, name in zip(("xaxis", "yaxis"), pair, strict=False):
            title(axis, _with_units(name, factors[name]["units"]), **_ticks(factors[name]))
        for trace in figure.get("data", []):  # the response's contours; the shading of a region's limits has no scale
            if trace.get("type") == "contour" and trace.get("contours", {}).get("type") != "constraint":
                trace["colorbar"] = {**trace.get("colorbar", {}), "title": {"text": _with_units(label, units)}}
                if transform is not None:
                    z = np.asarray(trace["z"], dtype=float).tolist()
                    trace["z"] = [[_put_back(v, transform) for v in row] for row in z]
        layout.update(LEGEND_ABOVE)
        # Plotly wraps a legend above the plot at the plot's width, which the color bar leaves narrow, and lets one
        # that starts left of the plot use the left margin too: the runs and the best settings' star stay on one line.
        layout["legend"] = {**LEGEND_ABOVE["legend"], "x": -0.001, "xanchor": "left"}
    elif kind == "residuals_vs_fitted":
        title("xaxis", _with_units(f"Fitted {scaled}", scale_units))
        title("yaxis", _with_units("Residual", scale_units))
    elif kind == "half_normal":
        title("yaxis", _with_units("|Effect|", scale_units))
    else:
        _dressed_more(figure, kind, spec, pair, transform)
    return figure


def _setting_words(factor: dict, coded: float) -> str:
    """Write a coded setting in the factor's own units, or as its level."""
    if _categorical(factor):
        return _level_at(factor, coded)
    return _in_figures(factor, (factor["low"] + factor["high"]) / 2 + coded * (factor["high"] - factor["low"]) / 2)


#: What a figure asks of the library beyond the runs and their analysis, and a reader's own code can state: the
#: factors it draws, and the coded values the others are held at. The region of a study with limits is not one.
STATED_OPTIONS = ("factors_to_plot", "hold_values")

#: A legend above the plot, where it meets neither the axis title under the plot nor, in a narrow card, the plot.
LEGEND_ABOVE = {"legend": {"y": 1.02, "yanchor": "bottom"}, "margin": {"t": 40}}

#: The pattern of each line of a chart that draws one line for each factor or setting, in the lines' order.
LINE_DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")

#: The three settings most designs run a factor at, as the plots of every factor at once name them.
SETTING_WORDS = {-1.0: "Low", 0.0: "Middle", 1.0: "High"}

#: The library's mark on a factor whose average at its middle setting holds other factors' curvature.
MIDDLE_MARK = " *"


def _titled(layout: dict, axis: str, text: str, **more: Any) -> None:  # noqa: ANN401
    """Title an axis of a figure's layout, keeping what the library set on it."""
    layout[axis] = {**layout.get(axis, {}), "title": {"text": text}, **more}


def _factor_axis(factor: dict) -> dict[str, Any]:
    """Return a coded axis named for a factor with its units, ticked at its own settings."""
    return {"title": {"text": _with_units(factor["name"], factor["units"])}, **_ticks(factor)}


def _without_runs(figure: dict) -> None:
    """Leave the library's markers of the runs out of a figure in three dimensions.

    shortcut: the page's surface and cube draw no runs, as the library's markers name each run in coded units
    and on the model's scale; draw them once their tooltips are in the factors' units and the response's (#1358).
    """
    figure["data"] = [trace for trace in figure["data"] if trace.get("name") != "Runs"]


def _dress_surface_3d(figure: dict, w: dict) -> None:
    """Name a surface's axes, in the response's units. It has no color bar: its upright axis has the same numbers."""
    _without_runs(figure)
    response = {"title": {"text": _with_units(w["label"], w["units"])}}
    for trace in figure["data"]:
        if w["transform"] is not None:
            z = np.asarray(trace["z"], float).tolist()
            trace["z"] = [[_put_back(v, w["transform"]) for v in row] for row in z]
        trace["showscale"] = False  # a bar would say the upright axis twice, and take the room a narrow card lacks
    x, y = (_factor_axis(f) for f in w["drawn"])
    figure["layout"]["scene"] = {"xaxis": x, "yaxis": y, "zaxis": response}


def _dress_cube(figure: dict, w: dict) -> None:
    _without_runs(figure)
    x, y, z = (_factor_axis(f) for f in w["drawn"])
    figure["layout"].update(scene={"xaxis": x, "yaxis": y, "zaxis": z}, showlegend=False)


def _dress_prediction_variance(figure: dict, w: dict) -> None:
    for axis, factor in zip(("xaxis", "yaxis"), w["drawn"], strict=True):
        figure["layout"][axis] = _factor_axis(factor)
    # In coded units, as the response surface above it: one step of each factor is as long on the page.
    figure["layout"]["yaxis"].update(scaleanchor="x", scaleratio=1)
    for trace in figure["data"]:  # the variance's contours; the shading of a region's limits has no scale
        if trace.get("type") == "contour" and trace.get("contours", {}).get("type") != "constraint":
            trace["colorbar"] = {"title": {"text": "Relative variance"}}


#: A figure's layout ``meta`` that asks the page to name its lines where they end, beside the legend: charts.NAME_LINES.
NAME_LINES = "name-lines"


def _dress_perturbation(figure: dict, w: dict) -> None:
    figure["layout"]["meta"] = NAME_LINES
    for trace in figure["data"]:
        trace["y"] = [_put_back(v, w["transform"]) for v in np.asarray(trace["y"], float).tolist()]
    _titled(figure["layout"], "xaxis", "Each factor's setting", tickvals=[-1, 0, 1], ticktext=["Low", "Center", "High"])
    _titled(figure["layout"], "yaxis", _with_units(f"Predicted {w['label']}", w["units"]))


def _dress_main_effects(figure: dict, w: dict) -> None:
    layout = figure["layout"]
    # The library stars a panel's title where the middle average holds other factors' curvature; the page drops
    # the panels' titles, so the star moves to the factor's axis, and the caption says what it means.
    starred = {
        note["text"][: -len(MIDDLE_MARK)]
        for note in layout.get("annotations", [])
        if note.get("text", "").endswith(MIDDLE_MARK)
    }
    for trace in figure["data"]:
        trace["x"] = [SETTING_WORDS.get(float(v), v) for v in trace["x"]]
        if trace.get("mode") != "markers":  # a factor's line, which its panel's axis names: not in the legend
            trace["showlegend"] = False
    # The line of all runs' average, named once; the panels' titles repeat their axes' names, so they go.
    notes = [note for note in layout.get("annotations", []) if "Grand Mean" in note.get("text", "")]
    layout["annotations"] = [{**note, "text": note["text"].replace("Grand Mean", "All runs")} for note in notes]
    # A panel for each factor, in the order drawn: its axis is its settings, named with the factor's units.
    axes = sorted((key for key in layout if key.startswith("xaxis")), key=lambda key: int(key[5:] or 1))
    for axis, factor in zip(axes, w["drawn"], strict=False):
        order = {"categoryorder": "array", "categoryarray": list(SETTING_WORDS.values())}
        star = MIDDLE_MARK if factor["name"] in starred else ""
        _titled(layout, axis, _with_units(factor["name"], factor["units"]) + star, **order)
    _titled(layout, "yaxis", _with_units(f"Average {w['scaled']}", w["scale_units"]))


def _dress_interaction(figure: dict, w: dict) -> None:
    lines, across = w["drawn"]
    figure["layout"]["meta"] = NAME_LINES
    for trace in figure["data"]:
        trace["x"] = [_setting_words(across, float(v)) for v in trace["x"]]
        trace["name"] = f"{lines['name']} = {_setting_words(lines, float(trace['name'].rsplit('=', 1)[1]))}"
    _titled(figure["layout"], "xaxis", _with_units(across["name"], across["units"]), type="category")
    _titled(figure["layout"], "yaxis", _with_units(f"Average {w['scaled']}", w["scale_units"]))


def _order_unknown(spec: dict) -> bool:
    """Say whether the order a study's runs were made in is not known, as its import said (:data:`ORDER_UNKNOWN`).

    Only runs as given can say so: a design the page made has its order, whatever a link or a file says.
    """
    return spec.get("design_type") == GIVEN and (spec.get("options") or {}).get(ORDER_UNKNOWN) is True


def _dress_in_order(figure: dict, w: dict) -> None:
    order = "in the order of the table" if w["order_unknown"] else "in the order made"
    _dress_residuals(f"Run, {order}")(figure, w)


def _dress_residuals(axis_title: str) -> Callable[[dict, dict], None]:
    def dress(figure: dict, w: dict) -> None:
        _titled(figure["layout"], "xaxis", axis_title)
        _titled(figure["layout"], "yaxis", _with_units("Residual", w["scale_units"]))
        figure["layout"]["showlegend"] = False

    return dress


class _Chart(NamedTuple):
    """One of the page's further charts: the library's plot, and how the page draws it.

    ``plot`` is the library's name for the plot; ``dress`` puts its figure in the reader's words; ``scaled`` says
    it shows the response, and so follows a transform's scale; ``on_surface`` that it is drawn over the response
    surface's two factors, with the surface's shading and held values; ``legend_above`` that it has a line per
    factor or setting, whose legend sits above the plot, off the axis title.
    """

    plot: str
    dress: Callable[[dict, dict], None]
    scaled: bool = True
    on_surface: bool = False
    legend_above: bool = False


#: The charts drawn after the first ones, in the page's order, by the key the page knows each by: those under
#: "More charts", and the fitted surface in three dimensions, which the page shows in the contour's card, by a
#: switch there. logic.js's CHARTS holds each one's heading and caption, and tests/web/page/test_parity.py keeps
#: the two in step.
MORE_CHARTS: dict[str, _Chart] = {
    "perturbation": _Chart("perturbation", _dress_perturbation, legend_above=True),
    "main_effects": _Chart("main_effects", _dress_main_effects, legend_above=True),
    "interaction": _Chart("interaction", _dress_interaction, legend_above=True),
    "normal_probability": _Chart(
        "normal_probability", _dress_residuals("Expected, were the residuals normally distributed")
    ),
    "residuals_order": _Chart("residuals_vs_order", _dress_in_order),
    "prediction_variance": _Chart("prediction_variance", _dress_prediction_variance, scaled=False, on_surface=True),
    "surface_3d": _Chart("surface_3d", _dress_surface_3d, on_surface=True),
    "cube": _Chart("cube_plot", _dress_cube, scaled=False),
}

#: Each further chart by the library's name for its plot, as a figure's dressing knows it.
_BY_PLOT = {chart.plot: chart for chart in MORE_CHARTS.values()}


def _dressed_more(figure: dict, kind: str, spec: dict, drawn: list[str], transform: str | None) -> None:
    """Title the page's further charts in the reader's words and units, as :func:`_dressed` does the first ones.

    ``drawn`` names the factors the figure draws, in its order. A prediction on a ``transform``'s scale is put
    back in the response's units; the runs' averages and the residuals stay on that scale, and are named on it.
    """
    label, units = _response_words(spec)
    scaled, scale_units = (_scale_words(label, transform), "") if transform else (label, units)
    factors = {f["name"]: f for f in spec["factors"]}
    words = {"label": label, "units": units, "scaled": scaled, "scale_units": scale_units, "transform": transform}
    words[ORDER_UNKNOWN] = _order_unknown(spec)
    figure.setdefault("data", [])
    _BY_PLOT[kind].dress(figure, {**words, "drawn": [factors[name] for name in drawn]})
    if _BY_PLOT[kind].legend_above:
        figure["layout"].update(LEGEND_ABOVE)
        # Each line has a pattern of its own as well as a color, so the lines are told apart in print and by a
        # reader who does not see the colors apart; and a mark at each average, which is all the runs give.
        lines = [trace for trace in figure["data"] if trace.get("mode") != "markers"]  # not the runs behind them
        for trace, dash in zip(lines, itertools.cycle(LINE_DASHES), strict=False):
            trace["line"] = {**trace.get("line", {}), "dash": dash}
            trace["hovertemplate"] = "%{y:.4g}"
            if len(trace["x"]) <= MAX_AVERAGED_SETTINGS:
                trace["mode"] = "lines+markers"
        figure["layout"]["hovermode"] = "x unified"  # every line's value at one setting, read together


# --------------------------------------------------------------------------- the pictures of a mixture
#: Steps along each side of the triangle the fitted response is drawn on, for three components: 861 blends.
TERNARY_STEPS = 40

#: Blends along each component's Cox direction, for the trace plot of four components or more.
COX_POINTS = 41


def _mixture_plots(request: dict, spec: dict) -> dict:
    """Draw the analysis of a mixture's runs: its fitted response over the blends, and the residuals.

    For three components, ``ternary`` holds the fitted response on a grid of blends over the
    triangle of the blends the bounds allow, with the runs and their results, for the page to draw
    as a ternary plot (see ``ternaryFigure`` in ``charts.js``). For four components or more,
    ``cox`` holds the fitted response along each component's Cox direction through the reference
    blend, for a trace plot (``coxFigure``). With the true process the results were simulated from,
    each also holds the true response, on the same blends.

    With the best blend (``best``, as :func:`_best_blend` gives it), ``held_best`` is true: the page
    stars the blend on the triangle, and the Cox directions go through the best blend instead (see
    :func:`_cox_through`), so they cross at its prediction, where the page puts the star.
    """
    plotly = _installed("plotly")  # before the library's charts, which import it
    from process_improve.experiments.visualization.plots import create_plot  # noqa: PLC0415

    names = [f["name"] for f in spec["factors"]]
    model = _mixture_model(request.get("model") or spec["model"])
    best = _blend_sent(request.get("best"), spec)
    runs = _design_runs(_runs_frame(request, spec))
    response = spec["response"]
    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna().to_numpy()
    blends = runs.loc[done, names].astype(float).reset_index(drop=True)
    y = y[done].reset_index(drop=True).rename(response)
    with _listening():
        out = _mixture_fit(blends, y, model, ["coefficients", "residual_diagnostics", "effects"])
    fitted = {c["term"]: c["coefficient"] for c in out["coefficients"]}
    truth = request.get("truth")
    true = _true_coefficients(truth, names) if truth else None
    figures = {}
    if _residuals_drawn(out):
        rows = blends.assign(**{response: y}).to_dict("records")
        figure = create_plot(
            "residuals_vs_fitted",
            analysis_results=out,
            design_data=rows,
            response_column=response,
            confidence_level=confidence_level(),
        )
        dressed = _dressed(figure.to_plotly(), "residuals_vs_fitted", spec, [])
        figures["residuals"] = json.dumps(dressed, cls=plotly.utils.PlotlyJSONEncoder)
    reply: dict[str, Any] = {
        "figures": figures,
        "contour_factors": [],
        "shaded": False,
        "held": [],
        "held_best": best is not None,
        "plotly_js": plotly.offline.get_plotlyjs_version(),
    }
    picked = _triangle_picked(request.get("triangle"), names)  # checked for every mixture, used for four or more
    if len(names) == 3:
        reply["ternary"] = _ternary(spec, blends, y, fitted, true)
        return reply
    reply["cox"] = _cox_traces(names, out, fitted, true) if best is None else _cox_through(spec, best, fitted, true)
    through = best if best is not None else np.array([out["effect_reference"][n] for n in names])
    shown = picked or _largest_three(reply["cox"])
    if (triangle := _sub_triangle(spec, through, shown, fitted, true)) is not None:
        reply["ternary"] = triangle | {"chosen": request.get("triangle") is not None}
    return reply


#: Where the pictures over the blends can be drawn along a process variable, by the word the page sends, coded.
PROCESS_AT = {"low": -1.0, "middle": 0.0, "high": 1.0}


def _blend_process_plots(request: dict, spec: dict) -> dict:
    """Draw the analysis of a mixture with process variables: the response over the blends, and the residuals.

    The pictures over the blends are a mixture's (:func:`_mixture_plots`): the triangle of three components, or
    of three of more with the Cox directions. A process variable changes them, so they are drawn at one setting
    of each (``process_at`` in the reply, see :func:`_process_at`), on the model held there, which is then a
    model of the blend alone (:func:`_blend_model_at`). The runs drawn on a triangle are those made at these
    settings. ``range`` of a triangle is the least and the most of the response over its blends at every low and
    high value of the process variables, so the colors mean the same whichever settings it is drawn at.

    ``held_best`` says the pictures are at the best settings' own process settings: the page then stars the
    best blend on the triangle, and the Cox directions go through it. Else they go through the centroid of the
    design's blends.
    """
    plotly = _installed("plotly")  # before the library's charts, which import it
    from process_improve.experiments.visualization.plots import create_plot  # noqa: PLC0415

    response = spec["response"]
    names = [f["name"] for f in spec["factors"]]
    blend = _blend_alone(spec)
    of_blend = [f["name"] for f in blend["factors"]]
    runs = _design_runs(_runs_frame(request, spec))
    y = pd.to_numeric(runs[response], errors="coerce")
    done = y.notna()
    frame = _blend_process_frame(runs.loc[done], spec).reset_index(drop=True)
    y = y[done].reset_index(drop=True).rename(response)
    with _listening():
        out = _blend_process_fit(
            frame, y, spec, request.get("model") or spec["model"], ["coefficients", "residual_diagnostics"]
        )
    figures = {}
    if _residuals_drawn(out):
        figure = create_plot(
            "residuals_vs_fitted",
            analysis_results=out,
            design_data=frame.assign(**{response: y}).to_dict("records"),
            response_column=response,
            confidence_level=confidence_level(),
        )
        dressed = _dressed(figure.to_plotly(), "residuals_vs_fitted", spec, [])
        figures["residuals"] = json.dumps(dressed, cls=plotly.utils.PlotlyJSONEncoder)
    best = _best_sent(request.get("best"), spec)
    at, drawn_at = _process_at(request.get("process_at"), spec, best)
    at_best = best is not None and all(abs(at[name] - best[name]) <= PROPORTION_TOLERANCE for name in at)
    models = {"fitted": [{"term": c["term"], "coefficient": c["coefficient"]} for c in out["coefficients"]]}
    if truth := request.get("truth"):
        models["true"] = [{"term": t, "coefficient": c} for t, c in _true_coefficients(truth, names).items()]
    fitted, true = (_blend_model_at(models[key], at, of_blend) if key in models else None for key in ("fitted", "true"))
    here = np.all(np.abs(frame[list(at)].to_numpy() - np.array(list(at.values()))) <= PROPORTION_TOLERANCE, axis=1)
    reply: dict[str, Any] = {
        "figures": figures,
        "contour_factors": [],
        "shaded": False,
        "held": [],
        "held_best": at_best,
        "process_at": drawn_at,
        "plotly_js": plotly.offline.get_plotlyjs_version(),
    }
    picked = _triangle_picked(request.get("triangle"), of_blend)
    if len(of_blend) == 3:
        triangle = _ternary(blend, frame.loc[here, of_blend], y[here], fitted, true)
    else:
        centroid = frame[of_blend].mean().to_numpy()  # of the design's blends, where no best blend is to go through
        through = np.array([best[name] for name in of_blend]) if at_best else centroid  # type: ignore[index]
        reply["cox"] = _cox_through(blend, through, fitted, true)
        if not at_best:
            del reply["cox"]["through"]
        triangle = _sub_triangle(blend, through, picked or _largest_three(reply["cox"]), fitted, true)
        if triangle is not None:
            triangle["chosen"] = request.get("triangle") is not None
    if triangle is not None:
        reply["ternary"] = triangle | {"range": _range_over_process(triangle, models, spec)}
    return reply


def _best_sent(raw: object, spec: dict) -> dict[str, float] | None:
    """Return the best settings the page sends with the charts of a mixture with process variables; None without.

    ``raw`` is the settings as :func:`_best_blend` gives them, ``coded``: the blend, checked as
    :func:`_blend_sent` checks a mixture's, and each process variable coded, within its range.
    """
    if raw is None:
        return None
    names = [f["name"] for f in spec["factors"]]
    if not (isinstance(raw, dict) and set(raw) == set(names)):
        raise ValueError("The page sent a best blend this page did not write.")
    blend = _blend_alone(spec)
    of_blend = [f["name"] for f in blend["factors"]]
    sent = dict(zip(of_blend, _blend_sent({n: raw[n] for n in of_blend}, blend).tolist(), strict=True))  # type: ignore[union-attr]
    for name in names:
        if name in sent:
            continue
        coded = _number(raw[name])
        if coded is None or abs(coded) > 1 + PROPORTION_TOLERANCE:
            raise ValueError("The page sent a best blend this page did not write.")
        sent[name] = coded
    return sent


def _process_at(
    raw: object, spec: dict, best: dict[str, float] | None
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Return each process variable's coded setting the pictures over the blends are drawn at, and what to say of it.

    ``raw`` holds the reader's choice for a process variable, one of :data:`PROCESS_AT`. A process variable
    without one is at its best setting (``best``, coded) when there is one, else at the middle of its range.
    What is said of each is its ``name``, where it is ``at`` (``best``, or the reader's word), that setting in
    its own units (``value``) and coded, its ``units``, and the ``best`` setting in its own units, or None.
    """
    process = [f for f in spec["factors"] if _is_process(spec, f)]
    chosen = {} if raw is None else raw
    if not (
        isinstance(chosen, dict)
        and set(chosen) <= {f["name"] for f in process}
        and all(isinstance(word, str) and word in PROCESS_AT for word in chosen.values())
    ):
        raise ValueError("Draw the blends at the low, the middle or the high value of each process variable.")
    at, said = {}, []
    for f in process:
        name = f["name"]
        word = chosen.get(name) or ("middle" if best is None else "best")
        coded = best[name] if word == "best" else PROCESS_AT[word]  # type: ignore[index]
        middle, half = (f["high"] + f["low"]) / 2, (f["high"] - f["low"]) / 2
        at[name] = coded
        said.append(
            {
                "name": name,
                "at": word,
                "value": middle + coded * half,
                "coded": coded,
                "units": f["units"],
                "best": None if best is None else middle + best[name] * half,
            }
        )
    return at, said


def _blend_model_at(model: list[dict], at: dict[str, float], components: list[str]) -> dict[str, float]:
    """Return a model of a blend and process variables with those held at ``at``: a model of the blend alone.

    Each term loses its process variables, its coefficient multiplied by their settings (:func:`_held_at`). A
    process variable added to the blending model leaves a constant, which is the same amount on every
    component's own term, as the proportions sum to 1: so the model keeps the form :func:`_blended` evaluates.
    """
    held = {c["term"]: c["coefficient"] for c in _held_at(model, at)}
    constant = held.pop("Intercept", 0.0)
    return {term: value + (constant if term in components else 0.0) for term, value in held.items()}


def _range_over_process(triangle: dict, models: dict[str, list[dict]], spec: dict) -> list[float]:
    """Return the least and the most of the response over a triangle's blends, at every end of the process ranges.

    The models are linear in each process variable, so over its range a blend's response is least and most
    at an end: the corners of the process ranges hold the extremes. With the true process's model too, the
    range is of both, as the page draws them on one scale.
    """
    names = [f["name"] for f in spec["factors"]]
    of_process = [f["name"] for f in spec["factors"] if _is_process(spec, f)]
    grid = triangle["grid"]
    points = pd.DataFrame({name: np.full(len(grid["a"]), triangle.get("held", {}).get(name, 0.0)) for name in names})
    for axis, name in zip("abc", triangle["components"], strict=True):
        points[name] = grid[axis]
    values = []
    for corner in itertools.product((-1.0, 1.0), repeat=len(of_process)):
        points[of_process] = corner
        values += [_predict(model, names, points[names].to_numpy(dtype=float)) for model in models.values()]
    return [float(f"{np.min(values):.6g}"), float(f"{np.max(values):.6g}")]


def _blend_sent(raw: object, spec: dict) -> np.ndarray | None:
    """Return the best blend the page sends with its charts, checked as a blend of the components; None without one.

    ``raw`` is the blend as :func:`_best_blend` gives it, ``coded``: each component's proportion,
    within its bounds, the proportions summing to 1.
    """
    if raw is None:
        return None
    names = [f["name"] for f in spec["factors"]]
    low, high = _bounds(spec)
    values = [_number(raw.get(n)) for n in names] if isinstance(raw, dict) and set(raw) == set(names) else [None]
    blend = np.array(values, dtype=float) if None not in values else np.full(len(names), np.nan)
    if not (
        np.all(blend >= low - PROPORTION_TOLERANCE)
        and np.all(blend <= high + PROPORTION_TOLERANCE)
        and abs(blend.sum() - 1.0) <= 1e-6
    ):
        raise ValueError("The page sent a best blend this page did not write.")
    return blend


def _blended(coefficients: dict[str, float], blends: pd.DataFrame) -> list[float]:
    """Return a Scheffé model's response at each blend: each term's coefficient times the product of its components.

    The terms are the fit's (``A``, ``A:B``, ``A:B:C``) or a checked true process's, so each names
    columns of ``blends``; the formula is never evaluated as text.
    """
    total = np.zeros(len(blends))
    for term, value in coefficients.items():
        total += value * blends[term.split(":")].prod(axis=1).to_numpy(dtype=float)
    return [float(f"{v:.6g}") for v in total]


def _ternary(
    spec: dict, blends: pd.DataFrame, y: pd.Series, fitted: dict[str, float], true: dict[str, float] | None
) -> dict:
    """Return the fitted response over a grid of blends of three components, and the runs, for a ternary plot.

    The grid is :func:`_ternary_grid`'s, so the response is not drawn where the design has no runs
    to support it.
    """
    names = [f["name"] for f in spec["factors"]]
    grid, _ = _ternary_grid(spec)
    frame = pd.DataFrame(grid, columns=names)
    return {
        "components": names,
        "grid": {
            "a": grid[:, 0].tolist(),
            "b": grid[:, 1].tolist(),
            "c": grid[:, 2].tolist(),
            "fitted": _blended(fitted, frame),
            "true": None if true is None else _blended(true, frame),
        },
        "runs": {
            "a": blends[names[0]].tolist(),
            "b": blends[names[1]].tolist(),
            "c": blends[names[2]].tolist(),
            "y": y.tolist(),
        },
    }


def _triangle_picked(raw: object, names: list[str]) -> list[str] | None:
    """Return the three components the reader picked for the triangle, in the order picked; None for no pick."""
    if raw is None:
        return None
    if not (isinstance(raw, list) and len(raw) == 3 and len(set(raw)) == 3 and set(raw) <= set(names)):
        raise ValueError("Pick three different components of the study to draw the triangle over.")
    return list(raw)  # the order the drop-downs hold them in, so a pick stays where it was made


def _largest_three(cox: dict) -> list[str]:
    """Return the three components whose Cox trace moves the fitted response most, in the study's order."""
    span = {t["component"]: max(t["fitted"]) - min(t["fitted"]) for t in cox["traces"]}
    largest = sorted(span, key=lambda name: -span[name])[:3]
    return [name for name in cox["components"] if name in largest]


def _sub_triangle(
    spec: dict, through: np.ndarray, shown: list[str], fitted: dict[str, float], true: dict[str, float] | None
) -> dict | None:
    """Return the fitted response over the triangle of three components, the others held at the blend ``through``.

    The three share what the held components leave, ``sum``, so each point reads in the real proportions of the
    recipe, not rescaled to 1. The triangle keeps the blends the bounds allow, as :func:`_ternary_grid` does; None
    when the held components leave the three nothing to share. The runs are not drawn: a run of four components or
    more is not on this triangle unless it holds the others at these same proportions.
    """
    names = [f["name"] for f in spec["factors"]]
    at = [names.index(name) for name in shown]
    held = [i for i in range(len(names)) if i not in at]
    low, high = _bounds(spec)
    left = float(1.0 - through[held].sum())
    if left - low[at].sum() <= PROPORTION_TOLERANCE:
        return None
    grid, _ = _lattice(low[at], high[at], left)
    blends = np.tile(through, (len(grid), 1))
    blends[:, at] = grid
    frame = pd.DataFrame(blends, columns=names)
    return {
        "components": shown,
        "grid": {
            "a": grid[:, 0].tolist(),
            "b": grid[:, 1].tolist(),
            "c": grid[:, 2].tolist(),
            "fitted": _blended(fitted, frame),
            "true": None if true is None else _blended(true, frame),
        },
        "runs": {"a": [], "b": [], "c": [], "y": []},
        "sum": round(left, 9),
        "held": {names[i]: round(float(through[i]), 9) for i in held},
    }


def _lattice(low: np.ndarray, high: np.ndarray, total: float) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return the blends of three proportions summing to ``total``, each in its bounds, and their lattice places.

    The lattice starts from the lower bounds, so an upper bound can fall between two of its steps. A blend less
    than a step past an upper bound is moved onto it, and the excess goes to the components with room, in
    proportion to how far each is above its lower bound (evenly when none is). A component on its lower bound
    stays there, so the corners where an upper and a lower bound meet are drawn. The one exception is a corner of
    the lattice less than a step past an upper bound: its two corners on that bound are less than a step apart,
    and the excess split evenly puts its one blend between them, less than half a step from each. Each blend
    keeps the place it was moved from, so two places can hold the same blend.
    """
    n = TERNARY_STEPS
    places = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    steps = np.array([(i, j, n - i - j) for i, j in places], dtype=float) / n
    span = total - low.sum()
    grid = low + span * steps
    near = np.all(grid - high < max(span / n, 2 * PROPORTION_TOLERANCE) - PROPORTION_TOLERANCE, axis=1)
    for _ in range(len(low)):  # each pass sets at least one more component on its bound, or moves nothing
        full = grid >= high - PROPORTION_TOLERANCE
        grid = np.minimum(grid, high)
        above = ~full * (grid - low)
        weight = np.where(above.sum(axis=1, keepdims=True) > PROPORTION_TOLERANCE, above, ~full)
        grid = (
            grid + weight * ((total - grid.sum(axis=1)) / np.maximum(weight.sum(axis=1), PROPORTION_TOLERANCE))[:, None]
        )
    kept = near & np.all(grid <= high + PROPORTION_TOLERANCE, axis=1) & np.isclose(grid.sum(axis=1), total)
    return grid[kept].round(9), [place for place, keep in zip(places, kept, strict=True) if keep]


def _ternary_grid(spec: dict) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return the blends of three components a triangle is drawn over, and each one's place ``(i, j)`` on its lattice.

    The grid covers the smallest triangle holding the blends the lower proportions allow (the whole
    triangle without lower bounds), in :data:`TERNARY_STEPS` steps a side: the blend at ``(i, j)`` has
    ``i`` and ``j`` steps of the first two components. It keeps the blends the upper proportions
    allow, and a blend within a step of an upper bound is moved onto it (:func:`_lattice`).
    """
    low, high = _bounds(spec)
    return _lattice(low, high, 1.0)


def _cox_traces(names: list[str], out: dict, fitted: dict[str, float], true: dict[str, float] | None) -> dict:
    """Return the fitted response along each component's Cox direction through the reference blend.

    On component ``i``'s Cox direction the others keep their proportions to each other, so a
    blend there is the reference blend ``s`` with ``x_i`` in place of ``s_i`` and every other
    proportion scaled by ``(1 - x_i) / (1 - s_i)``. Each trace runs over the span of ``x_i`` the
    library's effects are taken over, within the range each component takes in the design, and is
    drawn against ``x_i - s_i``, the change from the reference blend, so every trace crosses the
    others at the reference blend's response.
    """
    reference = np.array([out["effect_reference"][n] for n in names])
    traces = []
    for i, name in enumerate(names):
        start, stop = out["effect_range"][name]
        fraction = np.linspace(start, stop, COX_POINTS)
        points = reference[None, :] * ((1.0 - fraction) / (1.0 - reference[i]))[:, None]
        points[:, i] = fraction
        frame = pd.DataFrame(points, columns=names)
        traces.append(
            {
                "component": name,
                "change": [float(f"{v:.6g}") for v in fraction - reference[i]],
                "fitted": _blended(fitted, frame),
                "true": None if true is None else _blended(true, frame),
            }
        )
    return {"components": names, "reference": dict(zip(names, reference.tolist(), strict=True)), "traces": traces}


def _cox_through(spec: dict, blend: np.ndarray, fitted: dict[str, float], true: dict[str, float] | None) -> dict:
    """Return the fitted response along each component's Cox direction through the best blend.

    As :func:`_cox_traces`, with the best blend in place of the reference blend: each trace moves one
    component from the best blend, the others keeping their proportions to each other (see
    :func:`_cox_moved`), over the span every component's bounds and the study's limits allow, and holds the best blend
    itself, a change of 0. So the traces cross at the best blend's prediction. ``through`` says
    which blend they go through.
    """
    names = [f["name"] for f in spec["factors"]]
    low, high = _bounds(spec)
    forms = [form for form in _blend_region(spec).linear_forms() if form] if spec.get("constraints") else []
    traces = []
    for i, name in enumerate(names):
        direction = _cox_moved(blend, i, 1.0) - blend  # a change of 1 in component i, the others moving with it
        start, stop = _span_along(blend, direction, low, high)
        for weights, lowest, highest in forms:  # and keeping each limit, lowest <= w'x <= highest
            w = np.array([weights.get(n, 0.0) for n in names])
            at, rate = float(w @ blend), float(w @ direction)
            for edge, upper in ((lowest, False), (highest, True)):
                if edge is None or abs(rate) <= 1e-15:
                    continue
                reaching = (edge - at) / rate  # the move that takes w'x to the edge: ahead when it rises towards it
                if (rate > 0) == upper:
                    stop = min(stop, max(reaching, 0.0))
                else:
                    start = max(start, min(reaching, 0.0))
        change = np.unique(np.append(np.linspace(start, stop, COX_POINTS), 0.0))
        frame = pd.DataFrame(blend[None, :] + change[:, None] * direction[None, :], columns=names)
        traces.append(
            {
                "component": name,
                "change": [float(f"{v:.6g}") for v in change],
                "fitted": _blended(fitted, frame),
                "true": None if true is None else _blended(true, frame),
            }
        )
    reference = dict(zip(names, blend.tolist(), strict=True))
    return {"components": names, "reference": reference, "through": "best", "traces": traces}


def _span_along(blend: np.ndarray, direction: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
    """Return how far a blend can move along a direction, either way, with every component within its bounds."""
    start, stop = -np.inf, np.inf
    for d, x, lo, hi in zip(direction, blend, low, high, strict=True):
        if d > 0:
            start, stop = max(start, (lo - x) / d), min(stop, (hi - x) / d)
        elif d < 0:
            start, stop = max(start, (hi - x) / d), min(stop, (lo - x) / d)
    return min(start, 0.0), max(stop, 0.0)  # the blend itself is inside, to rounding


# --------------------------------------------------------------------------- renaming the factors
def relabel(request: dict) -> dict:
    """Rename a run sheet's factors and their units, keeping its runs and their results.

    A factor's name and units are labels, so the runs stay as they were made. ``factors`` are
    the design's factors in the same places with the same levels; only their names and units may
    differ, and each new name must be a variable name the run sheet does not use already.
    Everything this module wrote with the old names is written again with the new: the run
    sheet's columns, the limits on the settings, the design's facts and notes, the factors
    outside their ranges and, when
    ``simulation`` is given, the process the results were simulated from, with its equation and
    the factors it leaves out. Renaming a design this way gives what making it under the new
    names would have, which ``tests/web/api/test_relabel.py`` checks for each kind of note.
    """
    design = request.get("design") or {}
    spec = _checked_spec(design.get("spec") or {})
    renamed = _factors({"factors": request.get("factors"), "design_type": spec["design_type"]})
    before = spec["factors"]
    after = _factor_specs(spec, renamed)  # a process variable of a mixture stays one under its new name

    def settings(f: dict) -> object:
        return ("labels", _levels_of(f)) if _categorical(f) else ("range", f["low"], f["high"])

    if [settings(f) for f in after] != [settings(f) for f in before]:
        raise ValueError("Only the factors' names and units can change without making the run sheet again.")
    columns = [str(c) for c in design.get("columns") or []]
    for taken in (*(r["name"] for r in _responses(spec)), *([BLOCK] if BLOCK in columns else [])):
        if taken in {f.name for f in renamed}:
            raise ValueError(f"A factor cannot be named {taken}: the run sheet has a {taken} column.")
    names = {old["name"]: new["name"] for old, new in zip(before, after, strict=True)}
    spec = _relabelled_spec(spec, after, names)
    reply: dict[str, Any] = {
        "spec": spec,
        "columns": [names.get(c, c) for c in columns],
        "outside_range": [names.get(n, n) for n in design.get("outside_range") or []],
    }
    if design.get("facts") and _mixture(spec):  # a mixture's notes name no component, and it has no aliases
        reply["facts"] = design["facts"]
    elif design.get("facts"):
        runs = _design_runs(_runs_frame({**design, "columns": reply["columns"]}, spec))
        coded = _coded(runs, after).to_numpy(dtype=float)
        reply["facts"] = _relabelled_facts(design["facts"], coded, names, spec)
    if simulation := request.get("simulation"):
        words = {r["name"]: r.get("label") or r["name"] for r in _responses(spec)}
        reply["simulation"] = _relabelled_process(simulation, words[spec["response"]], names)
        if isinstance(more := simulation.get("more"), dict):
            reply["simulation"]["more"] = {
                name: _relabelled_process(p, words.get(name, name), names) for name, p in more.items()
            }
    return reply


def _relabelled_spec(spec: dict, after: list[dict], names: dict[str, str]) -> dict[str, Any]:
    """Write a specification again with its factors renamed: the factors, the limits, and the models a workbook keeps.

    The limits on the settings are written with the new names all at once, so a swap works; so are the
    terms a workbook was last analyzed with, for the first response and each later one.
    """

    def terms_renamed(chosen: object) -> object:
        if not isinstance(chosen, dict):
            return chosen
        return {"terms": [[names.get(n, n) for n in term] for term in chosen["terms"]]}

    spec = {**spec, "factors": after}
    for key in ("very_hard_to_change", "hard_to_change"):
        if hard := (spec.get("options") or {}).get(key):
            spec["options"] = {**spec["options"], key: [names.get(n, n) for n in hard]}
    if possible := spec.get("possible"):
        spec["possible"] = {names.get(n, n): bounds for n, bounds in possible.items()}
    if limits := spec.get("constraints"):
        spec["constraints"] = [{**limit, "expression": rename_factors(limit["expression"], names)} for limit in limits]
    if "analysis_model" in spec:
        spec["analysis_model"] = terms_renamed(spec["analysis_model"])
    if "analysis_models" in spec:
        spec["analysis_models"] = {name: terms_renamed(m) for name, m in spec["analysis_models"].items()}
    return spec


def _relabelled_process(process: dict, label: str, names: dict[str, str]) -> dict[str, Any]:
    """Write one response's simulated process again with its factors renamed: its terms, equation and quiet factors."""
    truth = [
        {"term": term, "label": _pretty(term), "coefficient": t["coefficient"]}
        for t in process.get("truth") or []
        for term in [_renamed_term(str(t["term"]), names)]
    ]
    return {
        **process,
        "truth": truth,
        "equation": _equation(label, truth),
        "inactive": [names.get(n, n) for n in process.get("inactive") or []],
    }


def _renamed_term(term: str, names: dict[str, str]) -> str:
    """Rename the factors of a term as the analysis names it: ``T``, ``T:P`` or ``I(T ** 2)``."""
    if square := re.fullmatch(r"I\((\w+) \*\* 2\)", term):
        return f"I({names.get(square[1], square[1])} ** 2)"
    return ":".join(names.get(part, part) for part in term.split(":"))


def _renamed_word(word: str, names: dict[str, str]) -> str:
    """Rename the factors of a word written with its factors apart: ``A·B``, or ``-A·B``."""
    sign, body = ("-", word[1:]) if word.startswith("-") else ("", word)
    return sign + "·".join(names.get(part, part) for part in body.split("·"))


def _relabelled_facts(facts: dict, coded: np.ndarray, names: dict[str, str], spec: dict) -> dict[str, Any]:
    """Write a design's facts again under new factor names and units, from the same runs.

    The alias groups are found again in the renamed runs, so they come out as the design would
    have found them, and so do the factors of an imported table that moved together; the generators
    and the defining relation, written with their factors apart, are renamed word by word. Each note
    that names factors is written again from its parts, and a one-factor design's, which gives its
    settings in their units, from ``spec``'s factor; the others name none, and stay as they are.
    """

    def spaced(word: str, *, identity: bool = False) -> str:
        # The defining relation's I is the identity, a generator's is a factor: a factor may be named I.
        left, _, right = word.partition(" = ")
        return f"{left if identity else _renamed_word(left, names)} = {_renamed_word(right, names)}"

    generators = [spaced(g) for g in facts.get("generators") or []]
    several = [f["name"] for f in spec["factors"] if _several(f)]
    groups = _aliased_groups(coded, list(names.values()), several)
    together = _moved_together(pd.DataFrame(coded, columns=list(names.values())).drop(columns=several))
    notes = []
    for note in _relabelled_together(facts.get("notes") or [], together):
        if note.startswith("Resolution ") and facts.get("resolution"):
            notes.append(_resolution_sentence(facts["resolution"], generators))
        elif note.startswith(("No main effect", "Main effects are")):
            notes.append(_aliasing_sentence(coded, list(names.values()), several))
        elif note.startswith("The runs are made in "):
            notes.append(_relabelled_blocking(note, names))
        elif (plots := re.search(r" hard to change, so the runs are made in (\d+) groups", note)) is not None:
            notes.append(_whole_plots_sentence(spec["options"]["hard_to_change"], int(plots[1])))
        elif (plots := TWO_PLOTS_SAID.search(note)) is not None:
            counts = dict(zip(_plot_columns(spec), map(int, plots.groups()), strict=True))
            notes.append(_plots_sentence(spec["options"], counts))
        elif " past what it can be, " in note:
            notes.extend(_impossible_notes(spec, _actual_runs(spec, coded)))
        elif note.startswith(("The runs compare ", "The runs set ")) and len(spec["factors"]) == 1:
            notes.append(_levels_sentence(spec["factors"][0], coded[:, 0], given=spec["design_type"] == GIVEN))
        else:
            notes.append(_relabelled_recommended(note, names))
    return {
        **facts,
        "generators": generators,
        "defining_relation": [spaced(w, identity=True) for w in facts.get("defining_relation") or []],
        "aliases": groups,
        "notes": notes,
    }


def _relabelled_together(notes: list[str], together: list[str]) -> list[str]:
    """Return a design's notes with those on the factors that moved together, if any, as ``together`` has them."""
    before = [i for i, note in enumerate(notes) if MOVED_SAID.search(note)]
    if not before:
        return notes
    kept = [note for i, note in enumerate(notes) if i not in before]
    return [*kept[: before[0]], *together, *kept[before[0] :]]


def _relabelled_recommended(note: str, names: dict[str, str]) -> str:
    """Return the note on the runs the results called for without its headline, when that names a factor renamed.

    The headline is the library's own sentence, whose words are not told from the names in it. Any other note is
    returned as it is.
    """
    head, said, headline = note.partition(RECOMMENDED_SAID)
    renamed = [old for old, new in names.items() if old != new]
    return head + said.rstrip() if any(re.search(rf"\b{re.escape(n)}\b", headline) for n in renamed) else note


def _relabelled_blocking(note: str, names: dict[str, str]) -> str:
    """Rename the effects a blocking sentence says are confounded with the blocks."""
    head, said, tail = note.partition("does not inflate the error. ")
    found = re.fullmatch(r"(.+?) (is|are) (confounded with the blocks.*)", tail)
    if not said or not found:
        return note
    listed, verb, rest = found.groups()
    words = [_renamed_word(word, names) for word in re.split(r", | and ", listed)]
    return f"{head}{said}{_listed(words)} {verb} {rest}"


# --------------------------------------------------------------------------- comparing designs
#: The options each design is compared with: the page's own defaults, so a design in the
#: comparison is the one Design would make. The CCD is face-centered, to keep its runs
#: inside the ranges the other designs are scored over.
COMPARE_OPTIONS: dict[str, dict[str, Any]] = {
    "full_factorial": {"n_center_points": 3},
    "fractional_factorial": {"n_center_points": 3},
    "plackett_burman": {"n_center_points": 3},
    "taguchi": {},
    "dsd": {"n_center_points": 3},
    "box_behnken": {"n_center_points": 3},
    "ccd": {"n_center_points": 3, "alpha": "face_centered"},
    "d_optimal": {},
    "i_optimal": {},
}

#: The model an optimal design is built for, in a comparison on each model: the smallest
#: model the optimal designs take that contains it.
OPTIMAL_MODEL = {
    "main_effects": "main_effects",
    "interactions": "interactions",
    "main_quadratic": "quadratic",
    "quadratic": "quadratic",
}

#: The models a Taguchi array is compared at three levels for: those with squares, which two levels cannot estimate.
#: A model without squares is compared on the array at two levels, the page's default.
TAGUCHI_THREE_LEVELS = ("main_quadratic", "quadratic")

#: Each design's name as a comparison's column heading, short as the book writes them.
COMPARE_LABELS = {
    "full_factorial": "Full factorial",
    "fractional_factorial": "Fractional factorial",
    "plackett_burman": "Plackett-Burman",
    "taguchi": "Taguchi",
    "dsd": "DSD",
    "box_behnken": "Box-Behnken",
    "ccd": "CCD",
    "d_optimal": "D-optimal",
    "i_optimal": "I-optimal",
}

#: What a comparison with limits on the settings says of the designs it lists.
LIMITED_DESIGNS = (
    "With limits on the settings, only the optimal designs keep every run inside them: the D- and I-optimal, compared "
    "here, and the A-optimal, which Design makes when you choose it."
)

#: Points the FDS curves are computed from, and points along each curve.
FDS_SAMPLES = 4096
FDS_POINTS = 101


def compare_plan(request: dict) -> dict:
    """List the designs a comparison for these factors includes, each as ``make_design`` takes it.

    Every design the factor count allows is included, with the page's default options;
    the optimal designs are built for the comparison's model (see :data:`OPTIMAL_MODEL`), and
    a Taguchi array runs its numeric factors at three levels for a model with squares.
    The response is the reader's, so a design taken into the plan keeps it. A comparison has
    no results, so when that name is blank or a factor's, the first of y, y1, y2, ... that
    no factor takes stands in. With limits on the settings (``constraints``), only the designs
    that keep their runs inside them are listed, each made with the limits. ``left_out`` lists
    each design the page offers that the comparison leaves out, with why (see :func:`_left_out`),
    so Design can say why a design is not listed.
    """
    model = request.get("model") or "main_quadratic"
    if model not in COMPARISON_MODELS:
        raise ValueError(f"Model must be one of {', '.join(COMPARISON_MODELS)}.")
    factors = _factors(request)
    limits = _checked_constraints(request.get("constraints"), factors)
    if limits:
        _region_refusal(factors, _region(factors, [limit["expression"] for limit in limits]))
    k = len(factors)
    if k > MAX_INTERACTION_FACTORS and model != MODELS[0]:
        raise ValueError(
            f"Past {MAX_INTERACTION_FACTORS} factors, a study aims to find which factors matter, and the designs are "
            f"compared for their main effects: {k} factors have {k * (k - 1) // 2} two-factor interactions."
        )
    names = {f.name for f in factors}
    candidates = [str(request.get("response") or "").strip(), "y", *(f"y{i}" for i in range(1, k + 1))]
    response = next(name for name in candidates if name.isidentifier() and name not in names)
    plan, left_out = [], []
    labelled = any(f.type == "categorical" for f in factors)
    levels = _level_plan(request, factors, model)
    # A design taken from the comparison keeps the reader's description of the response, and aims to learn the
    # model it was compared on.
    described = _described({"response_info": request.get("response_info"), "aim": model})
    # The study's seed, so a design taken from the comparison keeps it.
    seeded = {"random_state": request["random_state"]} if "random_state" in request else {}
    for design_type in DESIGNS:
        if design_type in SPACE_FILLING or design_type in CHOSEN_BY_NAME:
            continue  # made for no model, so not one to compare on a model; or made only when chosen
        why = _left_out(design_type, k, labelled=labelled, limited=bool(limits), several=bool(_several_names(factors)))
        if why:
            left_out.append({"design_type": design_type, "label": COMPARE_LABELS[design_type], **why})
            continue
        options = _compare_options(design_type, model, levels)
        spec = {"design_type": design_type, "factors": request["factors"], "response": response, **options, **described}
        spec.update(seeded)
        if limits:
            spec["constraints"] = limits
        plan.append({"design_type": design_type, "label": COMPARE_LABELS[design_type], "spec": spec})
    notes = [LIMITED_DESIGNS] if limits else []
    if model != OPTIMAL_MODEL[model] and any("model_type" in DESIGNS[d["design_type"]]["options"] for d in plan):
        notes.append(
            f"The D- and I-optimal designs are built for the {OPTIMAL_MODEL[model]} model, the smallest model "
            f"they can be built for that contains this one."
        )
    # Two levels estimate the factor's main effect alone, whatever else the aim names: they are scored on it.
    scored = "main_effects" if levels else model
    return {"model": scored, "designs": plan, "notes": notes, "left_out": left_out, "levels": levels}


def _compare_options(design_type: str, model: str, levels: dict[str, Any] | None) -> dict[str, Any]:
    """Return the options a design is compared with: the page's defaults, made for the comparison's model.

    An optimal design is built for the model (see :data:`OPTIMAL_MODEL`), a Taguchi array runs its numeric factors
    at three levels for a model with squares, and a design in one factor runs each of its two levels as often as
    its plan (``levels``, from :func:`_level_plan`) asks, with no center runs.
    """
    options = dict(COMPARE_OPTIONS[design_type])
    allowed = DESIGNS[design_type]["options"]
    if levels:
        options.update(n_center_points=0, n_replicates=levels["n"])
    if "model_type" in allowed:
        options["model_type"] = OPTIMAL_MODEL[model]
    if "n_levels" in allowed and model in TAGUCHI_THREE_LEVELS:
        options["n_levels"] = TAGUCHI_LEVELS[-1]
    return options


#: The power a design in one factor is sized for: the fewest runs at each of its two levels whose t-test has this
#: chance of finding the smallest change worth finding.
LEVEL_POWER = 0.8

#: The runs at each level the plan of a design in one factor lists, beside the number that reaches its power.
LEVEL_RUNS = (2, 3, 4, 5, 6, 8, 10, 15, 20, 30, MAX_LEVEL_RUNS)


def _level_plan(request: dict, factors: list[Factor], model: str) -> dict[str, Any] | None:
    """Size a design in one factor, its levels compared: the power of its test for each number of runs at each level.

    The change is the reader's smallest change worth finding, over the run-to-run noise, or two noise standard
    deviations without them, as designs are compared (:func:`_effect_size`), between two of the factor's levels,
    the others midway, where it is hardest to find (``least_favorable_means``). The power is the one-way analysis
    of variance's (``one_way_power``), which for two levels is the two-sided t-test's, and the model's test of the
    factor. ``n`` is the fewest runs at each level that reach :data:`LEVEL_POWER`, or :data:`MAX_LEVEL_RUNS` when
    none does (``reached`` says which). None for more factors, or for a numeric factor the study aims to see curve,
    which a third level shows.
    """
    if len(factors) != 1 or (factors[0].type != "categorical" and model in (MAIN_QUADRATIC, "quadratic")):
        return None
    info = _response_info(request.get("response_info"))
    k = len(factors[0].levels or []) if factors[0].type == "categorical" else 2
    difference = 2 * _effect_size({key: info.get(key) for key in ("noise", "smallest_change")})
    means = least_favorable_means(difference, k)
    try:
        n = int(one_way_sample_size(LEVEL_POWER, 1.0, means, max_n=MAX_LEVEL_RUNS, alpha=significance())["n"])
    except ValueError:  # no number of runs the page makes reaches it
        n = MAX_LEVEL_RUNS
    rows = [
        {"n": m, "runs": k * m, "power": one_way_power(m, 1.0, means, alpha=significance())["power"]}
        for m in sorted({*LEVEL_RUNS, n})
    ]
    reached = next(row["power"] for row in rows if row["n"] == n) >= LEVEL_POWER
    return {"n": n, "power": LEVEL_POWER, "reached": reached, "rows": rows}


def _left_out(
    design_type: str, k: int, *, labelled: bool, limited: bool, several: bool = False
) -> dict[str, Any] | None:
    """Say why the comparison leaves a design out for this brief, or None when it is in.

    ``reason`` is ``factors`` for a factor count outside the design's (with its ``low`` and ``high``),
    ``categorical`` for a design of numeric factors with a categorical one in the brief, ``levels``
    for a two-level design with a categorical factor of three levels or more (``several``), and
    ``limits`` for a design that cannot keep its runs inside limits on the settings, in that order.
    """
    info = DESIGNS[design_type]
    if not info["min_factors"] <= k <= info["max_factors"]:
        return {"reason": "factors", "low": info["min_factors"], "high": info["max_factors"]}
    if labelled and design_type not in CATEGORICAL_DESIGNS:
        return {"reason": "categorical"}
    if several and design_type not in SEVERAL_LEVEL_DESIGNS:
        return {"reason": "levels"}
    if limited and design_type not in REGION_DESIGNS:
        return {"reason": "limits"}
    return None


def _effect_size(request: dict) -> float:
    """Return the coefficient, in noise standard deviations, a comparison scores power at.

    The reader's smallest change worth finding is a change from a factor's low setting to its
    high one, and a two-level factor's coefficient is half that change: so with the run-to-run
    noise it is ``smallest_change / (2 * noise)``. Without both, one noise standard deviation.
    """
    info = _response_info({key: request.get(key) for key in ("noise", "smallest_change")})
    if "noise" in info and "smallest_change" in info:
        return info["smallest_change"] / (2 * info["noise"])
    return 1.0


def _comparison_formula(model: str, names: list[str], categorical: list[str]) -> str:
    """Write the comparison's model as ``evaluate_design`` takes it: a categorical factor has no square."""
    if model == "main_quadratic":
        return " + ".join([*names, *(f"I({n} ** 2)" for n in names if n not in categorical)])
    if model == "quadratic" and categorical:
        return " + ".join(_model_terms(model, names, tuple(categorical)))
    return model


def _compared(runs: pd.DataFrame, factors: list[dict]) -> pd.DataFrame:
    """Code the factors as :func:`_coded` does, a two-level categorical factor's labels kept as labels.

    ``compare_designs`` and ``evaluate_design`` read a column of labels as a categorical factor: no
    square, and its two levels the only settings a prediction is made at.
    """
    coded = _coded(runs, factors)
    for f in factors:
        if _categorical(f):
            coded[f["name"]] = np.array(_levels_of(f), dtype=object)[_level_indices(runs, f)]
    return coded


def compare(request: dict) -> dict:
    """Score the generated designs for one model on the nine measures, with their FDS curves.

    Each design arrives as the page holds it (its stored specification, columns and rows)
    and is coded from its own ranges. The FDS curve is each design's prediction variance,
    in units of the noise variance, sorted over points drawn uniformly from the cube; with
    limits on the settings, the first design's, from the settings that meet them, and the
    measures that average or search the prediction variance do so over those settings too.
    """
    from process_improve.experiments import evaluate_design  # noqa: PLC0415

    model = request.get("model") or "main_quadratic"
    if model not in COMPARISON_MODELS:
        raise ValueError(f"Model must be one of {', '.join(COMPARISON_MODELS)}.")
    designs = {}
    region = None
    for item in request.get("designs") or []:
        spec = _checked_spec(item.get("spec") or {})
        designs[str(item["label"])] = _compared(_runs_frame(item, spec), spec["factors"])
        if region is None and spec.get("constraints"):
            region = _region(_factors(spec), [limit["expression"] for limit in spec["constraints"]])
    # shortcut: with a limit for some levels the designs are scored over the whole ranges, since the library scores
    # over one region and such limits give one for each combination of levels; score level by level when it can.
    by_level = region is not None and region.rules is not None
    if by_level:
        region = None
    with _listening():
        comparison = compare_designs(
            designs, model, effect_size=_effect_size(request), region=region, significance_level=significance()
        )
    result = comparison.to_dict()
    result["limits_by_level"] = by_level
    table = comparison.table
    result["display"] = {label: table[label].tolist() for label in comparison.designs}
    first = next(iter(designs.values()))
    names = list(first.columns)
    formula = _comparison_formula(model, names, [n for n in names if not pd.api.types.is_numeric_dtype(first[n])])
    fds = {}
    for coded, sized in zip(designs.values(), comparison.designs, strict=True):
        if not comparison.values[sized]["fits"]:
            continue
        with _listening():
            curve = evaluate_design(
                coded,
                model=formula,
                metric="fds",
                n_samples=FDS_SAMPLES,
                fds_resolution=FDS_POINTS,
                random_state=1,
                region=region,
                alpha=significance(),
            )["fds"]["curve"]
        fds[sized] = {"fraction": curve["fraction"], "variance": curve["prediction_variance"]}
    result["fds"] = fds
    # What each curve was asked of the library with, for the code the page shows of the figure.
    result["fds_asked"] = {"model": formula, "n_samples": FDS_SAMPLES, "fds_resolution": FDS_POINTS, "random_state": 1}
    return result


#: The pairs of terms the correlation map lists in words: those correlated this far or more, and this many at most.
PARTLY_TOGETHER = 0.3
MOST_PAIRS = 12


def _moved_with_blocks(coded: pd.DataFrame, blocks: pd.Series, terms: list[str]) -> dict[str, float]:
    """Return how far each term moves with the blocks: the correlation of its column with its own means by block.

    0 for a term the blocks balance, and 1 for one that differs only between blocks, which the runs cannot tell
    from a difference between the blocks. A term that does not vary in the runs has no correlation: it is left out.
    """
    moved = {}
    for term in terms:
        column = coded[list(_parts(term))].prod(axis=1)
        centred = column - column.mean()
        total = float((centred**2).sum())
        if total > ALIAS_TOLERANCE:
            between = centred.groupby(blocks.to_numpy()).transform("mean")
            moved[term] = math.sqrt(float((between**2).sum()) / total)
    return moved


def correlations(request: dict) -> dict:
    """Return how far each pair of the runs' terms moves together: the comparison's correlation map, for one study.

    The terms are the main effects, the squares and the two-factor interactions, and the number for a pair is the
    correlation between their columns over the runs, with its sign, as ``compare_designs`` reckons it: 0 for a pair
    the runs tell apart in full, 1 or -1 for a pair they cannot tell apart at all. ``terms`` and ``matrix`` are the map;
    a term that does not vary in the runs has no correlation, and ``constant`` lists those of the model the design
    estimates: the runs left once some have failed may all be at one setting of a factor.

    ``pairs`` lists the pairs that matter to the model the design estimates (``model``): two of its terms, which
    are then known less precisely (``both``), or one of its terms with a term it leaves out, whose effect would
    show as the model's term (aliasing). A pair of terms the model leaves out says nothing of it, and is not
    listed. In a blocked design a term of the model may move with the blocks, which the fit holds too: such a pair
    has ``blocks`` set, and its size is the term's correlation with its own means by block; the map itself draws
    the factors' terms only. The pairs are those at ``listed_from`` (:data:`PARTLY_TOGETHER`) or above, the largest
    first and :data:`MOST_PAIRS` at most, each ``{a, b, r, both, blocks}`` with the model's term as ``a``;
    ``n_pairs`` counts them all. The page's words turn on two more correlations: a pair at ``together_from`` or
    above moves together, and one at ``inseparable_from`` or above can hardly be told apart; below the first, a
    pair moves together a little.

    The runs are the ones a model is fitted to: a design made here, or runs as given, such as a table of the
    reader's own, without the confirmation runs, which no fit uses, and the runs marked failed, which have no result.
    """
    spec = _checked_spec(request.get("spec") or {})
    if _mixture(spec):
        raise ValueError("A mixture's components sum to one, so they move together by design: no map is drawn.")
    if any(_several(f) for f in spec["factors"]):
        raise ValueError("This map is for factors with ranges or of two levels, not for one of three levels or more.")
    names = [f["name"] for f in spec["factors"]]
    if not 2 <= len(names) <= MAX_INTERACTION_FACTORS:
        raise ValueError(
            f"This map is drawn for 2 to {MAX_INTERACTION_FACTORS} factors, and the study has {len(names)}."
        )
    _, _, runs = _study_runs(request)
    if runs is None:
        raise ValueError("Every run of the design failed, so there are no runs to draw this map of.")
    coded = _coded(runs, spec["factors"])
    with _listening():
        (frame,) = compare_designs({"runs": coded}).correlations.values()
    r, terms = frame.to_numpy(), list(frame.index)
    categorical = _categorical_names(spec)
    estimated = set(_model_terms(spec["model"], names, categorical))
    together = []
    for i, j in itertools.combinations(range(len(terms)), 2):
        inside = [terms[i] in estimated, terms[j] in estimated]
        # The map keeps each correlation's sign; how far two terms move together is its size. False for a term that
        # does not vary: it has no correlation.
        if abs(r[i, j]) >= PARTLY_TOGETHER and any(inside):
            a, b = (terms[i], terms[j]) if inside[0] else (terms[j], terms[i])
            together.append({"a": a, "b": b, "r": float(abs(r[i, j])), "both": all(inside), "blocks": False})
    if _blocked(spec):
        in_model = [term for term in terms if term in estimated]
        # A term that takes one value in each block is confounded with the blocks, whatever the center runs add:
        # the design's own note says so and every fit leaves it out, so here it is one column with them.
        gone = _confounded_with_blocks(coded.assign(**{BLOCK: runs[BLOCK].to_numpy()}), in_model, categorical)
        for term, moved in _moved_with_blocks(coded, runs[BLOCK], in_model).items():
            size = 1.0 if term in gone else moved
            if size >= PARTLY_TOGETHER:
                together.append({"a": term, "b": BLOCK, "r": size, "both": True, "blocks": True})
    # The largest first; pairs equal to six decimals stay in the map's order, under WebAssembly's rounding as natively.
    together.sort(key=lambda pair: -round(pair["r"], 6))
    return {
        "terms": terms,
        "matrix": r.tolist(),
        "k": len(names),
        "model": spec["model"],
        "constant": [term for i, term in enumerate(terms) if term in estimated and math.isnan(r[i, i])],
        "pairs": together[:MOST_PAIRS],
        "n_pairs": len(together),
        "listed_from": PARTLY_TOGETHER,
        "together_from": MOVED_TOGETHER,
        "inseparable_from": NOT_SEPARABLE,
    }


def _powers(request: dict) -> dict[str, Any]:
    """Score designs with a categorical factor of three levels or more: their runs, spare runs, and power.

    The comparison's measures are for factors coded from -1 to +1, which such a factor is not, so each
    design is scored on the model the reader aims to learn, over the columns it is fitted on: its spare
    runs, and, for each kind of term, the power of the F test of the term the hardest to find. A term of a
    factor of several levels is tested over its contrasts together; the change it is to find is the
    reader's, between the two of its levels where it is the hardest to find, the others on the average (see
    :func:`_least_favorable`). The reply has the comparison's shape, so Design lists the designs as it lists any.
    """
    effect = _effect_size(request)
    model = request.get("model") or "main_quadratic"
    designs, values, terms = [], {}, []
    for item in request.get("designs") or []:
        spec = _checked_spec(item.get("spec") or {})
        names = [f["name"] for f in spec["factors"]]
        aimed = _model_terms(model, names, _categorical_names(spec)) if model != "main_quadratic" else None
        aimed = aimed if aimed is not None else _model_terms(MAIN_QUADRATIC, names, _categorical_names(spec))
        columns = _model_columns(spec)
        frame = _design_frame(_runs_frame(item, spec), spec)
        expanded = _expanded_terms(aimed, spec)
        x = _model_matrix(frame, ["Intercept", *expanded], columns)
        n, p = x.shape
        rank = int(np.linalg.matrix_rank(x))
        fits = rank == p
        df = n - p if fits else 0
        power: dict[str, float | None] = {"main": None, "interaction": None, "quadratic": None}
        if fits and df > 0:
            inverse = np.linalg.inv(x.T @ x)
            for term in aimed:
                kind = "quadratic" if term.startswith("I(") else "interaction" if ":" in term else "main"
                members = _expanded_terms([term], spec, aimed)
                index = [expanded.index(m) + 1 for m in members]  # after the intercept
                found = _group_power(_least_favorable(members, spec, effect), inverse[np.ix_(index, index)], df)
                power[kind] = found if power[kind] is None else min(power[kind], found)  # type: ignore[type-var]
        sized = f"{item['label']} [n={n}]"
        designs.append(sized)
        values[sized] = {
            "runs": n,
            "fits": fits,
            "residual_df": df,
            "power_main": power["main"],
            "power_interaction": power["interaction"],
            "power_quadratic": power["quadratic"],
        }
        terms = ["Intercept", *expanded]
    return {
        "model": model,
        "terms": terms,
        "effect_size": effect,
        "significance_level": significance(),
        "designs": designs,
        "values": values,
        "measures": [],
        "display": {},
        "fds": {},
    }


def _least_favorable(members: list[str], spec: dict, effect: float) -> np.ndarray:
    """Return the coefficients of a term's columns at each way the change worth finding can lie, a row each.

    A numeric or two-level factor's coefficient of ``effect`` noise standard deviations is the change, as
    the comparison scores power, and there is one way. A factor of several levels has that change between two of
    its levels, one at -``effect`` and the other at +``effect``, the others on the average: a way for each pair,
    since the pair with the fewest runs is the hardest to find. Its contrast j has the coefficient of its level j,
    and the last level, which has no column, is minus their sum. An interaction's columns take the product.
    """
    several = {f["name"]: len(_levels_of(f)) for f in spec["factors"] if _several(f)}
    parts = [[part.rpartition(LEVEL_JOIN) for part in member.split(":")] for member in members]
    held = [name for name in several if any(stem == name for member in parts for stem, _, _ in member)]
    ways = []
    for pairs in itertools.product(*(itertools.combinations(range(1, several[name] + 1), 2) for name in held)):
        at = {
            (name, str(level)): sign
            for name, pair in zip(held, pairs, strict=True)
            for level, sign in zip(pair, (-1, 1), strict=True)
        }
        ways.append(
            [effect * math.prod(at.get((stem, j), 0) for stem, _, j in member if stem in several) for member in parts]
        )
    return np.array(ways, dtype=float)


def _group_power(ways: np.ndarray, block: np.ndarray, df: int) -> float:
    """Return the power of the F test of a term's columns together, at the study's level, for the hardest way to find.

    ``ways`` holds the coefficients of the columns, a row for each way the change can lie, and ``block`` their
    variances and covariances V in units of the noise variance: the noncentrality is the least b' V^-1 b.
    """
    from scipy import stats  # noqa: PLC0415 - scipy is loaded with the library

    noncentrality = float(np.einsum("ij,ji->i", ways, np.linalg.solve(block, ways.T)).min())
    critical = stats.f.ppf(confidence_level(), len(block), df)
    return float(stats.ncf.sf(critical, len(block), df, noncentrality))


def _compared_sentence(k: int) -> str:
    """Say how designs in more than :data:`MAX_COMPARED_FACTORS` factors are compared, and why."""
    return (
        f"Past {MAX_COMPARED_FACTORS} factors, the designs are compared on their runs, spare runs and power alone: "
        f"the other measures search every corner of the ranges, and {k} factors have {2**k:,} of them."
    )


def candidates(request: dict) -> dict:
    """Make and score, in one call, every design the page offers for these factors and this aim.

    The designs are :func:`compare_plan`'s, each made as :func:`make_design` makes it, with
    the library's warnings for it kept beside it, and all of them scored by :func:`compare` on
    the model the reader aims to learn, at the power for the response's smallest change worth
    finding. A design that cannot be made is left out, with a note saying why. An optimal
    design whose search is expected to take :data:`SLOW_SEARCH` seconds or more is left out
    unless ``search`` is true, and listed in ``waiting`` with those ``seconds``, so the reader
    chooses the wait; with limits on the settings the optimal designs are the only designs,
    so then ``made`` can be empty and ``result`` null. Past
    :data:`MAX_COMPARED_FACTORS` factors the designs are scored as for a factor of several levels
    (see :func:`_powers`), and a note says why.
    """
    plan = compare_plan(request)
    k, pace = len(request.get("factors") or []), _pace(request)
    made, waiting, notes, paces = [], [], list(plan["notes"]), []
    for item in plan["designs"]:
        rated = _search_seconds(item["design_type"], k, item["spec"].get("model_type", MODELS[0]))
        if rated * pace >= SLOW_SEARCH and not request.get("search"):
            waiting.append({"design_type": item["design_type"], "label": item["label"], "seconds": rated * pace})
            continue
        with _listening() as heard:
            try:
                design, took = _timed(item["spec"])
            except Exception as exc:  # one design that cannot be made leaves the others to compare
                if _lacking(exc):
                    raise  # no fault of the design: the worker installs the package, and calls again
                notes.append(f"{item['label']} could not be made: {exc}")
                continue
        paces += [took / rated] if rated >= TIMED_SEARCH else []
        made.append({**item, "design": design, "warnings": list(dict.fromkeys(heard))})
    if not made and not waiting:
        raise ValueError("None of the designs this page offers can be made for these factors.")
    info = _response_info(request.get("response_info"))
    scored = [{"label": m["label"], **{key: m["design"][key] for key in ("spec", "columns", "rows")}} for m in made]
    asked = {"model": plan["model"], "designs": scored, **{k: info.get(k) for k in ("noise", "smallest_change")}}
    several = made and any(_several(f) for f in made[0]["design"]["spec"]["factors"])
    if k > MAX_COMPARED_FACTORS:
        notes.append(_compared_sentence(k))
    result = (_powers(asked) if several or k > MAX_COMPARED_FACTORS else compare(asked)) if made else None
    return {
        "model": plan["model"],
        "made": made,
        "waiting": waiting,
        "notes": notes,
        "result": result,
        "left_out": plan["left_out"],
        "levels": plan["levels"],
        # How many times slower than the rates this device searched, at the slowest of the timed searches (#1298).
        "pace": round(max(paces), 3) if paces else None,
    }


# --------------------------------------------------------------------------- limits, as the reader types them
def limits(request: dict) -> dict:
    """Describe the limits on the settings the reader is typing, and propose limits from the settings marked.

    ``factors`` are the brief's and ``constraints`` its limits, each ``{expression, note}`` in the
    factors' own units. Each limit comes back in its canonical text with what it does, or with
    the sentence that says what to change, so a limit that cannot be read leaves the others
    described. What a limit does over the factors' ranges:

    - ``removed``, the fraction of the ranges it rules out on its own, and ``removes``, the rows of
      ``probes`` it rules out;
    - ``redundant``: ``"alone"`` when it rules out nothing within the ranges, ``"others"`` when
      the other limits rule out all it does, else null;
    - ``linear``, its straight form ``low <= lhs <= high`` for a bound box to edit, else null.

    Over every limit that can be read: ``kept``, the fraction of the ranges left; ``empty``;
    ``center_allowed``, whether the center of the ranges can still be run; ``bounds``, each factor
    whose range they narrow at an end, by more than :data:`NARROWED` of it (null with a curved
    limit, where the narrowing is not exact, or with nothing left); ``refusal``, the sentence
    making a design would refuse them with, or null; and ``picture``, the region on each pair of
    numeric factors (see :func:`_picture`; ``every_pair`` asks for every pair).

    ``probes`` are the corners of the numeric factors' ranges, then their center, with the limits
    that rule out each (see :func:`_probes`). ``marked`` lists the rows the reader marked "cannot
    run", and ``proposals`` the straight limit proposed for each group of them (see
    :func:`_proposals`); ``cuts`` asks for a proposal rebuilt through a cut on each factor, which
    comes back as ``adjusted`` (see :func:`_adjusted`); and ``slice`` asks to look inside the
    region at given values of the other factors (see :func:`_sliced`).

    With ``mixture`` true the factors are a mixture's components, and the limits are told over the
    blends (see :func:`_blend_limits_told`).
    """
    if request.get("mixture") is True:
        return _blend_limits_told(request)
    factors = _factors(request)
    numeric = [f for f in factors if f.type != "categorical"]
    entries = _limit_entries(request, factors)
    read = [i for i, entry in enumerate(entries) if "problem" not in entry]
    probes = _probes(numeric)
    # With a limit for some levels, everything below is told at one combination of levels, the reader's or the first
    # the limits allow: the limits that hold there are the region, and one that holds at other levels rules out nothing.
    try:
        whole = _region(factors, [entries[i]["expression"] for i in read])
    except ValueError as exc:  # the limits leave a level with nothing to run
        entries[read[-1]]["problem"] = str(exc)
        read, whole = [], DesignRegion(numeric, [])
    chosen = _chosen_levels(request.get("levels"), whole)
    for i in read:
        entries[i]["holds"] = _holds_at(entries[i]["expression"], factors, chosen)
    applies = [i for i in read if entries[i]["holds"]]
    region = DesignRegion(numeric, [entries[i]["holds"] for i in applies])
    alone = _describe_each(entries, applies, region, factors, probes)
    elsewhere = _curved_limits(factors, [entries[i]["expression"] for i in read])
    for j, i in enumerate(read):
        if i not in applies:
            kind = "nonlinear" if j in elsewhere else "linear"
            entries[i].update(
                type=kind, removed=0.0, removes=None if probes is None else [], redundant=None, linear=None
            )
    marked = _marked(request.get("marked"), probes)
    table = None if probes is None else _probe_table(probes[1], numeric, entries, read)
    empty = region.is_empty()
    curved = any(entries[i]["type"] == "nonlinear" for i in read)
    reply = {
        "constraints": entries,
        "probes": table,
        "kept": region.volume_fraction(),
        "empty": empty,
        "center_allowed": not read or bool(region.feasible(np.zeros((1, len(numeric))))[0]),
        "bounds": None if curved or empty else _narrowed(region.implied_bounds(), numeric),
        "refusal": _limits_refusal(entries, read, factors, whole),
        "levels": _levels_told(whole, chosen),
        "proposals": [],
        "picture": _picture(region, factors, entries, alone, every_pair=request.get("every_pair") is True),
    }
    if marked and probes is not None and table is not None:
        reply["proposals"] = _proposals(marked, probes, numeric, [bool(by) for by in table["ruled_out_by"]])
    if "cuts" in request:
        reply["adjusted"] = _adjusted(request["cuts"], probes, numeric)
    if "slice" in request:
        reply["slice"] = _sliced(request["slice"], factors, region, entries, alone)
    return reply


def _blend_limits_told(request: dict) -> dict:
    """Describe the limits on a mixture's components over the blends their bounds allow, as :func:`limits` does
    over a box of ranges.

    The reply has the same keys. Each limit is straight in the proportions, and ``removed`` is the
    fraction of the blends it rules out on its own; ``redundant`` is decided by the corners of the
    blends, which decide a straight limit exactly. ``bounds`` lists each component whose range of
    proportions the limits narrow, from the range the bounds alone leave it. A blend has no table of
    corners to mark, no levels and no picture here, and the centroid is not asked for: ``probes``,
    ``levels`` and ``picture`` are null, and ``center_allowed`` is true. ``refusal`` is the sentence
    extreme vertices, the design that keeps to limits, would refuse them with.
    """
    raw = request.get("factors") or []
    process = [f for f in raw if isinstance(f, dict) and f.get("process") is True]
    if process:  # refused once a limit is typed: the page takes none on a mixture with process variables yet
        _blend_limits({"design_type": BLEND_PROCESS, "constraints": request.get("constraints")}, [])
        raw = [f for f in raw if f not in process]
    # The components as extreme vertices, the design that keeps to limits, takes them: with limits, no bound is needed.
    components = _components(
        {"design_type": "extreme_vertices", "factors": raw, "constraints": request.get("constraints")}
    )
    entries = _limit_entries(request, components)
    names = [c.name for c in components]
    for entry in entries:
        if "problem" not in entry:
            try:
                own = DesignRegion(components, [entry["expression"]])
            except ValueError as exc:  # not straight in the proportions, or divides by one that can be 0
                entry["problem"] = str(exc)
                continue
            entry.update(
                type="linear",
                holds=entry["expression"],
                removed=1.0 - own.volume_fraction(),
                removes=None,
                linear=_linear_entry(own.linear_forms()[0], names),
            )
    read = [entry for entry in entries if "problem" not in entry]
    texts = [entry["expression"] for entry in read]
    first = _blend_vertices(components, [])
    for j, entry in enumerate(read):
        alone = DesignRegion(components, [entry["expression"]])
        others = _blend_vertices(components, texts[:j] + texts[j + 1 :])
        entry["redundant"] = (
            "alone"
            if alone.feasible(first).all()
            else "others"
            if len(others) and alone.feasible(others).all()
            else None
        )
    left = _blend_vertices(components, texts)
    return {
        "constraints": entries,
        "probes": None,
        "kept": DesignRegion(components, texts).volume_fraction(),
        "empty": len(left) == 0,
        "center_allowed": True,
        "bounds": _blend_narrowed(first, left, names),
        "refusal": _blend_refusal(entries, components, texts),
        "levels": None,
        "proposals": [],
        "picture": None,
        "mixture": True,
    }


def _blend_narrowed(first: np.ndarray, left: np.ndarray, names: list[str]) -> list[dict[str, Any]] | None:
    """List the components whose range of proportions the limits narrow, as :func:`_narrowed` lists factors: from
    the range the bounds alone leave each, ``first`` and ``left`` being the corners of the blends before and after.
    """
    if not len(left):
        return None
    narrowed = []
    for j, name in enumerate(names):
        low, high, span = left[:, j].min(), left[:, j].max(), np.ptp(first[:, j])
        ends = (
            float(low) if low - first[:, j].min() > NARROWED * span else None,
            float(high) if first[:, j].max() - high > NARROWED * span else None,
        )
        if ends != (None, None):
            narrowed.append({"name": name, "low": ends[0], "high": ends[1]})
    return narrowed


def _blend_refusal(entries: list[dict], components: list[Factor], texts: list[str]) -> str | None:
    """Return the sentence extreme vertices would refuse a mixture's limits with: a limit's problem, or the blends'."""
    if problem := next((entry["problem"] for entry in entries if "problem" in entry), None):
        return problem
    try:
        _blend_vertices(components, texts, refuse=True)
    except ValueError as exc:
        return str(exc)
    return None


def _chosen_levels(raw: object, region: DesignRegion) -> dict[str, str]:
    """Return the levels the limits are told at: the reader's, when the limits allow them, or the first they allow."""
    if region.rules is None:
        return {}
    allowed = region.allowed_combinations().drop(columns="limits").astype(str).to_dict("records")
    asked = {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else None
    return asked if asked in allowed else allowed[0]


def _holds_at(expression: str, factors: list[Factor], chosen: dict[str, str]) -> str | None:
    """Return the limit on the numeric factors that a limit is at given levels, or None where it does not hold."""
    parts = _for_levels(expression, factors)
    if parts is None:
        return expression
    when, holds = parts
    return holds if all(chosen.get(name) == level for name, level in when.items()) else None


def _levels_told(region: DesignRegion, chosen: dict[str, str]) -> dict[str, Any] | None:
    """Return the levels the reply is told at and every combination the limits allow, or None with no such limit."""
    if region.rules is None:
        return None
    allowed = region.allowed_combinations()
    names = [name for name in allowed.columns if name != "limits"]
    return {
        "factors": names,
        "chosen": chosen,
        "combinations": [
            {"levels": {name: str(row[name]) for name in names}, "limits": [str(limit) for limit in row["limits"]]}
            for row in allowed.to_dict("records")
        ],
    }


def _limit_entries(request: dict, factors: list[Factor]) -> list[dict[str, Any]]:
    """Read each limit the panel holds: its canonical text and the factors it names, or its problem."""
    return [_limit_entry(text, note, factors) for text, note in _limit_items(request.get("constraints"))]


def _limit_entry(text: str, note: str, factors: list[Factor]) -> dict[str, Any]:
    """Read one limit: its canonical text and the factors it names, or the sentence that says what to change."""
    try:
        canonical, named = _read_limit(text, factors)
    except ValueError as exc:
        return {"expression": text, "note": note, "problem": str(exc)}
    entry: dict[str, Any] = {"expression": canonical, "note": note, "factors": named}
    if parts := _for_levels(canonical, factors):  # for some levels: which, and what holds there in words
        entry["when"], entry["at_levels"] = parts
    return entry


def _describe_each(
    entries: list[dict[str, Any]],
    read: list[int],
    region: DesignRegion,
    factors: list[Factor],
    probes: tuple[np.ndarray, np.ndarray] | None,
) -> dict[int, DesignRegion]:
    """Add to each limit that can be read what it does over the factors' ranges; return each one's own region."""
    names = [f.name for f in factors if f.type != "categorical"]
    curved = {read[j] for j in region.curved_constraints()}
    covered = {read[j] for j in region.redundant_constraints()}
    alone = {}
    for i in read:
        alone[i] = own = DesignRegion([f for f in factors if f.type != "categorical"], [entries[i]["holds"]])
        removed = 1.0 - own.volume_fraction()
        removes = None if probes is None else np.flatnonzero(~own.feasible(probes[0])).tolist()
        # A straight limit that keeps every corner keeps the whole box, so the corners decide it exactly; a curved
        # one is judged by them and the sample, as the library judges it.
        nothing = bool(own.redundant_constraints()) if removes is None else not removes and removed == 0
        entries[i].update(
            type="nonlinear" if i in curved else "linear",
            removed=removed,
            removes=removes,
            redundant="alone" if nothing else "others" if i in covered else None,
            linear=_linear_entry(own.linear_forms()[0], names),
        )
    return alone


def _limits_refusal(entries: list[dict], read: list[int], factors: list[Factor], region: DesignRegion) -> str | None:
    """Return the sentence making a design would refuse the limits with: the first limit's problem, or the region's."""
    if problem := next((entry["problem"] for entry in entries if "problem" in entry), None):
        return problem
    if not read:
        return None
    try:
        _region_refusal(factors, region)
    except ValueError as exc:
        return str(exc)
    return None


def _probes(numeric: list[Factor]) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the settings the page lists for marking, coded and in actual units: the corners, then the center.

    The corners of the numeric factors' ranges come in ``itertools.product`` order, the first factor
    changing slowest and each factor's low end before its high end; the center of the ranges is
    last. None without numeric factors, or with more than :data:`PROBE_FACTORS`.
    """
    k = len(numeric)
    if not 1 <= k <= PROBE_FACTORS:
        return None
    coded = np.vstack([np.array(list(itertools.product((-1.0, 1.0), repeat=k))), np.zeros((1, k))])
    low = np.array([f.low for f in numeric], dtype=float)
    high = np.array([f.high for f in numeric], dtype=float)
    return coded, np.where(coded < 0, low, np.where(coded > 0, high, (low + high) / 2))


def _probe_table(actual: np.ndarray, numeric: list[Factor], entries: list[dict], read: list[int]) -> dict[str, Any]:
    """Return the probes as the page's table of corners: each row's settings, and the limits that rule it out."""
    removes = {i: set(entries[i]["removes"]) for i in read}
    return {
        "columns": [f.name for f in numeric],
        "rows": actual.tolist(),
        "center": len(actual) - 1,
        "ruled_out_by": [[i for i in read if row in removes[i]] for row in range(len(actual))],
    }


def _linear_entry(form: tuple[dict[str, float], float | None, float | None] | None, names: list[str]) -> dict | None:
    """Return a straight limit as ``{lhs, low, high}``, ``low <= lhs <= high`` with null for an open side, or None."""
    if form is None:
        return None
    coefficients, low, high = form
    terms: list[str] = []
    for name in names:
        if not (c := coefficients.get(name, 0.0)):
            continue
        size = str(int(abs(c))) if float(c).is_integer() and abs(c) < 1e15 else repr(abs(c))
        term = name if size == "1" else f"{size} * {name}"
        terms.append((f"-{term}" if c < 0 else term) if not terms else f"{'-' if c < 0 else '+'} {term}")
    return {"lhs": ast.unparse(ast.parse(" ".join(terms), mode="eval")), "low": low, "high": high}


def _narrowed(implied: dict[str, tuple[float, float]] | None, numeric: list[Factor]) -> list[dict[str, Any]] | None:
    """List the factors whose range the limits narrow, with each new end, or null for an end left where it was."""
    if implied is None:
        return None
    narrowed = []
    for f in numeric:
        low, high = implied[f.name]
        span = f.high - f.low
        ends = (low if low - f.low > NARROWED * span else None, high if f.high - high > NARROWED * span else None)
        if ends != (None, None):
            narrowed.append({"name": f.name, "low": ends[0], "high": ends[1]})
    return narrowed


# --------------------------------------------------------------------------- limits proposed from the settings marked
#: What the page says when every corner is marked or ruled out. A straight cut that rules out every corner of the
#: box rules out all of it, since the box is the convex hull of its corners.
EVERY_CORNER = (
    "Every corner is marked or ruled out: a straight cut that rules them all out leaves no settings. Narrow the "
    "ranges instead, or type a curved limit."
)


def _marked(raw: object, probes: tuple[np.ndarray, np.ndarray] | None) -> list[int]:
    """Check the rows of the table of corners the reader marked "cannot run"; return each once, in order."""
    if raw is None:
        return []
    count = 0 if probes is None else len(probes[0])
    if not isinstance(raw, list) or not all(type(row) is int and 0 <= row < count for row in raw):
        raise ValueError("The page sent marked settings this page did not write.")
    return sorted(set(raw))


def _proposals(
    marked: list[int], probes: tuple[np.ndarray, np.ndarray], numeric: list[Factor], ruled_out: list[bool]
) -> list[dict[str, Any]]:
    """Propose one straight limit for each group of marked settings that no limit rules out yet.

    One straight cut removes corners that hang together along the edges of the box, so the
    marked corners are grouped by those edges and each group gets its own limit: the cut of
    :func:`~process_improve.experiments.separating_constraint` between the group and the
    settings neither marked nor ruled out, the other groups counting neither way. The center,
    which no edge joins to a corner, goes with the first group that one cut can rule out
    together with it, or else is a group of its own.
    """
    coded = probes[0]
    centre = len(coded) - 1
    left = [row for row in marked if not ruled_out[row]]
    if not left:
        return []
    if all(row in marked or ruled_out[row] for row in range(centre)):
        return [{"marked": left, "problem": EVERY_CORNER}]
    runnable = [row for row in range(len(coded)) if row not in marked and not ruled_out[row]]
    proposals = []
    centre_left = centre in left
    for group in _joined([row for row in left if row != centre], coded):
        proposal = _proposal([*group, centre], runnable, probes, numeric) if centre_left else None
        if proposal is None or "problem" in proposal:
            proposal = _proposal(group, runnable, probes, numeric)
        if centre_left and centre in proposal.get("removes", ()):
            proposal["marked"], centre_left = [*group, centre], False
        proposals.append(proposal)
    if centre_left:
        proposals.append(_proposal([centre], runnable, probes, numeric))
    return proposals


def _joined(rows: list[int], coded: np.ndarray) -> list[list[int]]:
    """Group corners joined by the edges of the box, two corners being joined when they differ in one factor."""
    left, groups = sorted(rows), []
    while left:
        group, reach = [], [left.pop(0)]
        while reach:
            row = reach.pop()
            group.append(row)
            joined = [r for r in left if np.count_nonzero(coded[r] != coded[row]) == 1]
            left = [r for r in left if r not in joined]
            reach += joined
        groups.append(sorted(group))
    return groups


def _proposal(
    group: list[int], runnable: list[int], probes: tuple[np.ndarray, np.ndarray], numeric: list[Factor]
) -> dict[str, Any]:
    """Propose the straight limit that rules out the rows of ``group`` and keeps ``runnable``, or say why none can."""
    actual = probes[1]
    try:
        constraint = separating_constraint(numeric, actual[group], actual[runnable])
    except NotSeparableError as exc:
        return {"marked": group, "problem": _inseparable(exc, group, runnable, len(actual) - 1)}
    return {"marked": group, **_limit_proposed(constraint.expression, group, probes, numeric)}


def _inseparable(exc: NotSeparableError, group: list[int], runnable: list[int], centre: int) -> str:
    """Say why no straight cut rules out a group of marked settings and keeps the others.

    A corner of the box lies between no other settings of the box, so the setting to blame, when
    there is one, is the center: marked, between corners that can be run, or runnable, between
    marked corners.
    """
    if centre in [group[i] for i in exc.inside_can]:
        return (
            "The center of the ranges lies between settings you can run, so no straight cut rules it out alone. Type "
            "a curved limit, or mark more."
        )
    if centre in [runnable[i] for i in exc.inside_cannot]:
        return (
            "The center of the ranges lies between the corners you marked, so a straight cut that rules them out "
            "rules it out too. Mark it as well, or type a limit."
        )
    return (
        "No single straight cut rules out these corners and keeps the others. Mark them in smaller groups, or type a "
        "limit."
    )


def _limit_proposed(
    expression: str, group: list[int], probes: tuple[np.ndarray, np.ndarray], numeric: list[Factor]
) -> dict[str, Any]:
    """Describe a proposed limit as a typed one is described, with where it cuts each factor from one corner.

    The corner is the marked corner deepest beyond the limit. Each factor's cut is where the
    limit's boundary crosses the edge from that corner to the factor's other end, the others held
    at the corner, so the limit is the plane through the cuts and the reader can move them one at
    a time (see :func:`_adjusted`). When the boundary misses the edge of a factor the limit
    depends on, no question about that edge gives this limit, and ``corner`` and ``cuts`` are null.
    """
    coded, actual = probes
    alone = DesignRegion(numeric, [expression])
    form = alone.linear_forms()[0]
    if form is None:  # a limit proposed is straight, with one bound
        raise RuntimeError(f"The limit proposed, {expression!r}, is not a straight limit with one bound.")
    coefficients, low, high = form
    names = [f.name for f in numeric]
    a = np.array([coefficients.get(name, 0.0) for name in names])
    bound = high if high is not None else low
    corners = [row for row in group if row != len(coded) - 1]
    depth = [abs(float(a @ actual[row]) - bound) for row in corners]
    corner = corners[int(np.argmax(depth))] if corners else None
    cuts = None if corner is None else _cuts(a, bound, actual[corner], numeric)
    return {
        "expression": expression,
        "type": "linear",
        "linear": _linear_entry(form, names),
        "removes": np.flatnonzero(~alone.feasible(coded)).tolist(),
        "removed": 1.0 - alone.volume_fraction(),
        "corner": None if cuts is None else corner,
        "cuts": cuts,
    }


def _cuts(a: np.ndarray, bound: float, corner: np.ndarray, numeric: list[Factor]) -> list[dict[str, Any]] | None:
    """Return where a limit's boundary crosses each edge of the box from a corner, or None when it misses one.

    A factor the limit does not depend on has no cut: moving it alone never reaches the boundary.
    """
    cuts = []
    for weight, at, factor in zip(a, corner, numeric, strict=True):
        if weight == 0:
            cuts.append({"name": factor.name, "at": float(at), "cut": None})
            continue
        cut = float(f"{at + (bound - float(a @ corner)) / weight:.12g}")
        far = factor.low if at == factor.high else factor.high
        if cut == at or not min(at, far) <= cut <= max(at, far):
            return None
        cuts.append({"name": factor.name, "at": float(at), "cut": cut})
    return cuts


def _adjusted(raw: object, probes: tuple[np.ndarray, np.ndarray] | None, numeric: list[Factor]) -> dict[str, Any]:
    """Rebuild a proposed limit through the cut the reader gave each factor, from the corner it was proposed at.

    ``raw`` is ``{marked, corner, values}``: the marked rows the limit is for, the row of its
    corner, and per numeric factor the value it can reach from the corner with the others held
    there, or null where the factor does not limit it. A cut no limit can be drawn through
    (outside the range, or at or beyond the corner) comes back as the problem to show.
    """
    values = raw.get("values") if isinstance(raw, dict) else None
    if probes is None or not (
        isinstance(values, list)
        and len(values) == len(numeric)
        and all(v is None or _number(v) is not None for v in values)
        and type(raw.get("corner")) is int
        and 0 <= raw["corner"] < len(probes[0]) - 1
    ):
        raise ValueError("The page sent marked settings this page did not write.")
    marked = _marked(raw.get("marked"), probes)
    corner = probes[1][raw["corner"]]
    cuts = {f.name: None if v is None else _number(v) for f, v in zip(numeric, values, strict=True)}
    try:
        constraint = constraint_through_cuts(numeric, corner.tolist(), cuts)
    except ValueError as exc:
        return {"marked": marked, "problem": str(exc)}
    return {"marked": marked, **_limit_proposed(constraint.expression, [raw["corner"]], probes, numeric)}


# --------------------------------------------------------------------------- pictures of the region
#: Up to this many numeric factors, the picture of the region shows every pair of them.
PICTURE_EVERY_PAIR = 4

#: Points along each axis of the grid a curved limit's boundary is traced on, as many as a slice's mask has.
TRACE_POINTS = 61

#: How many times the step between two points of that grid is halved to find where the boundary crosses it.
TRACE_HALVINGS = 20


def _picture(
    region: DesignRegion,
    factors: list[Factor],
    entries: list[dict[str, Any]],
    alone: dict[int, DesignRegion],
    *,
    every_pair: bool,
) -> dict[str, Any]:
    """Return the region on each pair of numeric factors, for the panels the page draws.

    Each pair's ``shadow`` is the settings of the two that some setting of the others can run
    (see :meth:`~process_improve.experiments.DesignRegion.shadow`), and ``lines`` the boundary of
    each straight limit that names no other factor, numbered by its place in the list. With
    curved limits that name no factor but the pair's, ``trace`` traces the shadow exactly (see
    :func:`_trace`), and ``curves`` the boundary of each, numbered alike; else ``trace`` is null,
    and the shadow is a mask. Every pair
    is shown up to :data:`PICTURE_EVERY_PAIR` numeric factors, or with ``every_pair``; from more,
    the pairs of the factors the limits name. ``center`` is where the page holds the other factors
    when it looks inside: the center of the ranges when it can be run, else a central setting
    that can be, and null when none can.
    """
    numeric = [f for f in factors if f.type != "categorical"]
    names = [f.name for f in numeric]
    named = {name for i in alone for name in entries[i]["factors"]}
    shown = names if every_pair or len(names) <= PICTURE_EVERY_PAIR else [n for n in names if n in named]
    curved = [i for i in alone if entries[i]["type"] == "nonlinear"]
    straight = DesignRegion(numeric, [entries[i]["holds"] for i in alone if entries[i]["type"] == "linear"])
    within = DesignRegion(numeric, [entries[i]["holds"] for i in curved])
    ends = {f.name: f for f in numeric}
    pairs = []
    for x, y in itertools.combinations(shown, 2):
        lines = [
            {"limit": i, "points": line["points"]}
            for i, own in alone.items()
            if entries[i]["type"] == "linear" and set(entries[i]["factors"]) <= {x, y}
            for line in own.slice_lines(x, y)
        ]
        on_pair = [i for i in curved if set(entries[i]["factors"]) <= {x, y}]
        trace = None
        if curved and len(on_pair) == len(curved):
            # The curved limits name no other factor, so the shadow is the straight limits' shadow cut by them.
            inside = _inside_shadow(straight.shadow(x, y), ends[x], ends[y])
            meets = _runnable_at(within, numeric, x, y)
            trace = _trace(lambda u, v, inside=inside, meets=meets: inside(u, v) & meets(u, v), numeric, x, y)
        curves = _curves(alone, on_pair, lambda own, x=x, y=y: _trace(_runnable_at(own, numeric, x, y), numeric, x, y))
        pairs.append({"x": x, "y": y, "shadow": region.shadow(x, y), "lines": lines, "trace": trace, "curves": curves})
    middle = {f.name: (f.low + f.high) / 2 for f in numeric}
    center = middle if region.feasible(np.zeros((1, len(numeric))))[0] else region.centroid()
    return {"pairs": pairs, "shown": shown, "center": center}


def _sliced(
    raw: object,
    factors: list[Factor],
    region: DesignRegion,
    entries: list[dict[str, Any]],
    alone: dict[int, DesignRegion],
) -> dict[str, Any]:
    """Return the slice of the region the page looks inside: two factors, the others held at ``at``.

    ``region`` is the settings of ``x`` and ``y`` that can be run there (see
    :meth:`~process_improve.experiments.DesignRegion.slice_polygon`), ``lines`` each straight
    limit's boundary there, numbered by its place in the list. With a curved limit, ``trace``
    traces the settings that can be run (see :func:`_trace`), else it is null, and ``curves`` is
    the boundary of each curved limit there (see :func:`_curves`).
    """
    names = [f.name for f in factors if f.type != "categorical"]
    at = raw.get("at") if isinstance(raw, dict) else None
    if not (
        isinstance(at, dict)
        and raw.get("x") in names
        and raw.get("y") in names
        and raw["x"] != raw["y"]
        and all(name in names and _number(value) is not None for name, value in at.items())
    ):
        raise ValueError("The page sent a slice of the settings this page did not write.")
    x, y, held = raw["x"], raw["y"], {name: _number(value) for name, value in at.items()}
    lines = [
        {"limit": i, "points": line["points"]}
        for i, own in alone.items()
        if entries[i]["type"] == "linear"
        for line in own.slice_lines(x, y, held)
    ]
    numeric = [f for f in factors if f.type != "categorical"]
    curved = [i for i in alone if entries[i]["type"] == "nonlinear"]
    return {
        "x": x,
        "y": y,
        "at": held,
        "region": region.slice_polygon(x, y, held),
        "lines": lines,
        "trace": _trace(_runnable_at(region, numeric, x, y, held), numeric, x, y) if curved else None,
        "curves": _curves(alone, curved, lambda own: _trace(_runnable_at(own, numeric, x, y, held), numeric, x, y)),
    }


def _curves(
    alone: dict[int, DesignRegion], limits: list[int], trace: Callable[[DesignRegion], dict]
) -> list[dict[str, Any]]:
    """Return the boundary of each of these curved limits, as ``trace`` traces the limit on its own.

    Each is ``{"limit": i, "trace": ...}`` (see :func:`_trace`), numbered by its place in the list;
    a limit whose boundary misses the rectangle of the two factors' ranges has none.
    """
    curves = [{"limit": i, "trace": trace(alone[i])} for i in limits]
    return [curve for curve in curves if curve["trace"]["crossings"]]


def _trace(runnable: Callable[[np.ndarray, np.ndarray], np.ndarray], numeric: list[Factor], x: str, y: str) -> dict:
    """Return which settings of two factors can be run on a grid, and where the boundary crosses the grid's lines.

    ``runnable`` takes coded values of ``x`` and ``y``, two arrays of one shape, and says which of
    those settings can be run. In the result, ``x`` and ``y`` are :data:`TRACE_POINTS` values from
    each factor's low end to its high end, and ``z[i][j]`` is 1 where ``(x[j], y[i])`` can be run.
    Each crossing is ``[i, j, along, t]``: on the grid line from point ``(i, j)`` to ``(i, j + 1)``
    (``along`` 0) or to ``(i + 1, j)`` (``along`` 1), the fraction ``t`` of the way along it where the
    setting changes between can and cannot be run, found by halving the step
    :data:`TRACE_HALVINGS` times. The page draws a smooth boundary through the crossings, where a
    mask of the settings that can be run would be stepped.
    """
    grid = np.linspace(-1.0, 1.0, TRACE_POINTS)
    step = grid[1] - grid[0]
    gx, gy = np.meshgrid(grid, grid)
    can = runnable(gx, gy)
    crossings = []
    for along, (di, dj) in enumerate([(0, 1), (1, 0)]):
        first = can[: TRACE_POINTS - di, : TRACE_POINTS - dj]
        rows, cols = np.nonzero(first != can[di:, dj:])
        lo, hi = np.zeros(len(rows)), np.ones(len(rows))  # the fraction of the step, from the end that can be run
        from_first = first[rows, cols]
        for _ in range(TRACE_HALVINGS):
            middle = (lo + hi) / 2
            fraction = np.where(from_first, middle, 1.0 - middle)
            ok = runnable(grid[cols] + fraction * step * dj, grid[rows] + fraction * step * di)
            lo, hi = np.where(ok, middle, lo), np.where(ok, hi, middle)
        fraction = np.where(from_first, (lo + hi) / 2, 1.0 - (lo + hi) / 2)
        crossings += [[int(i), int(j), along, round(float(t), 6)] for i, j, t in zip(rows, cols, fraction, strict=True)]
    ends = {f.name: f for f in numeric}

    def actual(factor: Factor) -> list[float]:
        return [float(f"{(factor.low + factor.high) / 2 + c * (factor.high - factor.low) / 2:.12g}") for c in grid]

    return {"x": actual(ends[x]), "y": actual(ends[y]), "z": can.astype(int).tolist(), "crossings": crossings}


def _runnable_at(
    region: DesignRegion, numeric: list[Factor], x: str, y: str, held: dict[str, float] | None = None
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return the region's test of settings of ``x`` and ``y``, the others held at ``held`` (else at their center)."""
    names = [f.name for f in numeric]
    ix, iy = names.index(x), names.index(y)
    given = held or {}
    base = np.array([_coded_value(f, given[f.name]) if f.name in given else 0.0 for f in numeric])

    def runnable(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        points = np.tile(base, (u.size, 1))
        points[:, ix], points[:, iy] = u.ravel(), v.ravel()
        return region.feasible(points).reshape(u.shape)

    return runnable


def _inside_shadow(shadow: dict, fx: Factor, fy: Factor) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return the test of settings of two factors, in coded units, against a region's shadow on them.

    The shadow is a polygon (see :func:`_inside_polygon`), or, past the factors whose corners the region lists
    exactly, a mask of cells: a setting is inside when the cell it falls in holds an allowed point.
    """
    if shadow["kind"] == "polygon":
        return _inside_polygon(shadow["points"], fx, fy)
    cells = np.asarray(shadow["z"], dtype=bool)

    def inside(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        column = np.clip(np.floor((u + 1.0) / 2.0 * cells.shape[1]), 0, cells.shape[1] - 1).astype(int)
        row = np.clip(np.floor((v + 1.0) / 2.0 * cells.shape[0]), 0, cells.shape[0] - 1).astype(int)
        return cells[row, column]

    return inside


def _inside_polygon(
    polygon: list[list[float]], fx: Factor, fy: Factor
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return the test of settings of two factors, in coded units, against a convex polygon in actual units.

    The polygon's corners run counter-clockwise, as :meth:`~process_improve.experiments.DesignRegion.shadow`
    gives them; a setting on an edge is inside. A segment or a point holds no setting.
    """
    corners = np.array([[_coded_value(fx, px), _coded_value(fy, py)] for px, py in polygon]).reshape(-1, 2)

    def inside(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        held = np.full(u.shape, len(corners) >= 3)
        for (ax, ay), (bx, by) in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            held &= (bx - ax) * (v - ay) - (by - ay) * (u - ax) >= -1e-9
        return held

    return inside


def _coded_value(factor: Factor, value: float) -> float:
    """Return a numeric factor's value in coded units: -1 at its low end, +1 at its high end."""
    return (value - (factor.low + factor.high) / 2) / ((factor.high - factor.low) / 2)


# --------------------------------------------------------------------------- the best settings for the response's goal
#: The goals the page finds the best settings for: what the reader wants of the response, less ``learn``.
AIMED = ("maximize", "minimize", "target")


def predicted_runs() -> int:
    """Return how many runs the page draws a prediction as, each as likely as the next.

    They are the t values at the middle of that many equal parts, so the least and the greatest of them are the
    two ends of the prediction interval at :func:`confidence_level`: 20 runs for 95%.
    """
    return round(1 / significance())


#: How far each numeric factor moves from the best settings, either way, to show how tightly it must be held: this
#: fraction of its range, 0.1 in coded units.
NUDGE = 0.05

#: How many confirmation runs the page adds at the best settings: enough for their average to vary less than one run.
CONFIRMATION_RUNS = 3

#: Within this, in coded units, of an end of its range a factor is at that end, and of a limit's boundary the best
#: settings are on that limit. The optimizer stops on a bound or a limit to far better than this.
AT_EDGE = 1e-5

#: How many combinations of the categorical factors' levels the optimizer searches in full: the best of them, judged
#: first at :data:`LEVEL_SAMPLE` settings of the numeric factors and every corner of their ranges. One search takes
#: about a tenth of a second in the browser, so a study with many categorical factors still answers at once.
SEARCHED_LEVELS = 3
LEVEL_SAMPLE = 64

#: The most combinations of the categorical factors' levels judged one by one: every combination of 12 factors of two
#: levels. Past it the levels are chosen a factor at a time (see :func:`_searched_levels`): 40 factors have 2^40.
LEVEL_COMBINATIONS = 4096

#: The most corners of the numeric factors' ranges each combination of levels is judged at: all of them up to 8 factors.
LEVEL_CORNERS = 256

#: The best settings are a stationary point when no slope there is above this fraction of the model's spread: the
#: optimizer stops far closer to a flat point than this.
STATIONARY = 1e-4

#: A factor whose slope is below this fraction of the largest is left out of the way the prediction improves fastest.
SHARE = 0.01

#: How far past a limit, in its own units, the optimizer accepts its settings as inside it (the library's
#: ``_within_region``): the best settings on a limit lie on it to this, and so do the confirmation runs made there.
ON_LIMIT = 1e-6


def best_settings(request: dict) -> dict:
    """Find the settings that best meet the response's goal on the fitted model, and say how well they are known.

    The goal is the brief's (``response_info.goal``): ``maximize``, ``minimize``, or ``target`` with its
    ``target``. For ``learn``, or a target not yet typed, the reply says so and holds nothing else. A
    mixture's best blend is found by :func:`_best_blend`, whose reply follows this one's.

    The search is :func:`~process_improve.experiments.optimize_responses` with the desirability method
    and one response, over the numeric factors' ranges and inside the limits on the settings. Its
    limits are set beyond anything the model predicts in the ranges (see :func:`_goal`), so the
    desirability is a straight line in the prediction, or in its distance from the target, and its
    best is the goal's best. Each categorical factor is held at each of its levels in turn (see
    :func:`_held_at`): every combination of levels is judged at a sample of settings, and the
    :data:`SEARCHED_LEVELS` best are searched in full.

    At the best settings the reply gives the prediction with its confidence interval for the
    mean and prediction interval for one new run, at the study's level (``level``),
    from the fit's covariance and residual variance;
    the leverage there against the largest leverage of the runs fitted; each factor at an end of its
    range and each limit the settings are on, with whether the goal improves beyond it, or the kind
    of stationary point when the settings are inside; and the change in the prediction when each
    numeric factor alone moves by :data:`NUDGE` of its range either way. ``confirm_at`` is where
    confirmation runs go, each setting rounded for the plant (see :func:`_practical`), and
    ``confirmation`` judges the confirmation runs on the sheet: the average of each group's results
    against the prediction interval for the average of that many runs. ``search`` is what the code
    the page shows needs to make the same search.
    """
    whole = _checked_spec(request.get("spec") or {})
    spec = _for_response(whole, request.get("response"))  # the response whose goal is met: the first, or the one named
    info = spec.get("response_info") or {}
    goal = info.get("goal", "learn")
    if goal not in AIMED:
        return {"goal": "learn"}
    target = info.get("target")
    if goal == "target" and target is None:
        return {"goal": goal, "target": None}
    if _mixture(spec):  # a blend's proportions sum to 1: the search keeps to the blends, not to each factor's range
        return _best_blend(request, whole, spec, goal, target)
    # A transformed response is searched on its model's scale, its target too; the reply is put back after.
    every_run, scaled = _on_model_scale(_runs_frame(request, whole), whole)
    spec = _for_response(scaled, request.get("response"))
    on_scale = (spec.get("response_info") or {}).get("target")
    names = [f["name"] for f in spec["factors"]]
    categorical = _categorical_names(spec)
    model = _checked_model(request.get("model") or spec["model"], names, categorical)
    design = _design_runs(every_run)
    fitted = _fitted(design, spec, model)
    zero = ROUND_OFF * float(pd.to_numeric(design[spec["response"]], errors="coerce").abs().max())
    coefficients = [  # as the analysis shows them: a coefficient within the fit's round-off of 0 is 0
        {"term": c["term"], "coefficient": _snapped(c["coefficient"], zero)} for c in fitted.out["coefficients"]
    ]
    region = _spec_region(spec)
    found = _search(coefficients, spec, region, goal, on_scale)
    reply: dict[str, Any] = {"goal": goal, "target": target, "flat": found is None, "confirmation": []}
    if found is None:
        return reply
    x, levels, reduced = found["x"], found["levels"], found["model"]
    # From here the region is the one at the levels found: a limit for other levels does not hold there.
    labels, region = _labels_at(region, spec, levels), _region_at(region, spec, levels)
    numeric = [f for f in spec["factors"] if not _categorical(f)]
    point = _full_point(spec, x, levels)
    predicted, confidence, prediction, leverage = fitted.at(point)
    reached = None if goal != "target" else abs(predicted - on_scale) <= 1e-4 * max(found["spread"], 1e-12)
    sense = _sense(goal, on_scale, predicted, reached=bool(reached))
    gradient = _gradient(reduced, [f["name"] for f in numeric], x)
    tiny = 1e-9 * max(found["spread"], 1.0)
    in_model = _factors_in(coefficients, spec)
    ascent = _ascent(numeric, sense * gradient, tiny) if sense else None
    judged = _judged_coefficients(design, spec, fitted)  # the tests the findings show
    reply |= {
        "predicted": predicted,
        "reached": reached,
        "level": confidence_level(),
        "confidence": confidence,
        "prediction": prediction,
        "leverage": leverage,
        "max_leverage": fitted.max_leverage,
        "extrapolating": leverage > fitted.max_leverage * (1 + 1e-9) + 1e-12,
        "settings": _settings_reply(spec, point, in_model, sense * gradient, tiny),
        "coded": point,
        "limits": _limits_on(spec, region, x, sense * gradient, tiny, labels) if not reached else [],
        "stationary": _stationary(reduced, numeric, x, sense * gradient, region, in_model, found["spread"])
        if sense
        else None,
        "ascent": ascent,
        "ascent_unclear": _in_the_noise(judged, ascent, fitted.lenth) if ascent else [],
        "unclear": _unclear(judged, names),
        "sensitivity": _sensitivity(reduced, numeric, x, region, in_model),
        "confirm_at": _practical(spec, point, region),
        "confirmation": _confirmation(every_run, spec, fitted),
        "search": {"held": _used(found["held"], fitted.out["coefficients"]), "goal": found["goal"]},
    }
    return _best_put_back(reply, _transform_of(spec))


def _best_put_back(reply: dict[str, Any], transform: str | None) -> dict[str, Any]:
    """Put what the best settings' reply says in the response's units back in them, for a transformed response.

    The prediction becomes the response's median there, and each interval's ends are put back; a move's
    change is the change in that median; a confirmation group's average is the average of its results on
    the model's scale, put back (for the log, their geometric mean). The search, ``search``, stays on the
    model's scale, as the code the page shows makes it.
    """
    if transform is None:
        return reply
    at = reply["predicted"]

    def change(by: float | None) -> float | None:
        moved, here = _put_back(None if by is None else at + by, transform), _put_back(at, transform)
        return None if moved is None or here is None else moved - here

    return {
        **reply,
        "predicted": _put_back(at, transform),
        "confidence": _put_back(reply["confidence"], transform),
        "prediction": _put_back(reply["prediction"], transform),
        "sensitivity": [{**s, "down": change(s["down"]), "up": change(s["up"])} for s in reply["sensitivity"]],
        "confirmation": [
            {**c, **{key: _put_back(c[key], transform) for key in ("mean", "predicted", "interval")}}
            for c in reply["confirmation"]
        ],
    }


class _FittedModel:
    """A least-squares fit as the page made it, with what a prediction at new settings needs.

    The model matrix is built from the fitted terms over the coded runs (a mixture's over its
    proportions, see :func:`_blend_fit`), so the covariance of the coefficients is the fit's own:
    ``mse_residual`` times the inverse of ``X'X``. A new point's row holds its coded settings in the
    same terms, and zero in each block contrast, which is the average block, as the equation is written.
    """

    def __init__(self, fit: dict[str, Any], coded: pd.DataFrame, names: list[str], spec: dict | None = None) -> None:
        from scipy import stats  # noqa: PLC0415 - scipy is loaded with the library

        self.out = fit["out"]
        self.formula = fit["formula"]
        self.lenth = fit.get("lenth")  # with no run to spare, the margins its effects are judged by
        self.names = names
        self.spec = spec  # with a factor of several levels, whose point's level is written over its contrasts
        self.terms = [c["term"] for c in self.out["coefficients"]]
        self.beta = np.array([c["coefficient"] for c in self.out["coefficients"]], dtype=float)
        x = _model_matrix(coded, self.terms, names)
        self.fitted = x @ self.beta  # at the runs the model is fitted to
        self.inverse = np.linalg.pinv(x.T @ x)
        summary = self.out["model_summary"]
        # The degrees of freedom the noise is estimated with: none where the model fits every result exactly.
        self.df = 0 if summary["mse_residual"] is None else int(summary["df_residual"])
        self.mse = float(summary["mse_residual"]) if self.df > 0 else None
        self.t = float(stats.t.ppf(1 - (1 - confidence_level()) / 2, self.df)) if self.df > 0 else None
        fractions = (np.arange(predicted_runs()) + 0.5) / predicted_runs()
        self.run_quantiles = stats.t.ppf(fractions, self.df).tolist() if self.df > 0 else None
        leverages = np.einsum("ij,jk,ik->i", x, self.inverse, x)
        self.max_leverage = float(leverages.max())
        self.residuals: pd.Series | None = None  # by the run each belongs to, once with_residuals has them

    def with_residuals(self, results: pd.Series) -> _FittedModel:
        """Keep the fit's residuals by the run each belongs to: ``results`` are those it was fitted to, in its order."""
        self.residuals = pd.Series(results.to_numpy(dtype=float) - self.fitted, index=results.index)
        return self

    def row(self, point: dict[str, float]) -> np.ndarray:
        """Return a point's row of the model matrix, its settings coded, in the average block."""
        if self.spec is not None:
            point = {**point, **_held_columns(point, self.spec)}
        frame = pd.DataFrame([{name: point[name] for name in self.names}])
        return _model_matrix(frame, self.terms, self.names)[0]

    def at(self, point: dict[str, float]) -> tuple[float, list[float] | None, list[float] | None, float]:
        """Return the prediction at a point, its confidence and prediction intervals, and its leverage.

        Without residual degrees of freedom there is no estimate of the error, and both intervals are None.
        """
        row = self.row(point)
        predicted = float(row @ self.beta)
        leverage = float(row @ self.inverse @ row)
        if self.mse is None or self.t is None:
            return predicted, None, None, leverage
        mean = self.t * math.sqrt(self.mse * leverage)
        single = self.t * math.sqrt(self.mse * (1 + leverage))
        return predicted, [predicted - mean, predicted + mean], [predicted - single, predicted + single], leverage

    def averaged(self, name: str, setting: float, runs: pd.DataFrame) -> tuple[float, float | None]:
        """Return the mean at one setting of a column with the others averaged over ``runs``, and half its interval.

        It is the least-squares mean: the model's prediction at each run with ``name`` moved to ``setting``,
        averaged over the runs, so that the other factors, their squares and their products are at the averages
        the runs give them, which is what the average of the results at that setting has under it (#1242).
        Without residual degrees of freedom there is no interval, and its half is None.
        """
        row = _model_matrix(runs[self.names].assign(**{name: setting}), self.terms, self.names).mean(axis=0)
        mean = float(row @ self.beta)
        if self.mse is None or self.t is None:
            return mean, None
        return mean, self.t * math.sqrt(self.mse * float(row @ self.inverse @ row))

    def along(self, name: str, settings: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the prediction as one column moves over ``settings``, and half the width of its confidence interval.

        Every other column is at 0: a factor at its center, a factor of several levels at its average level. The
        half-width is None without residual degrees of freedom, which leave no estimate of the error.
        """
        frame = pd.DataFrame(0.0, index=range(len(settings)), columns=self.names)
        frame[name] = settings
        x = _model_matrix(frame, self.terms, self.names)
        if self.mse is None or self.t is None:
            return x @ self.beta, None
        return x @ self.beta, self.t * np.sqrt(self.mse * np.einsum("ij,jk,ik->i", x, self.inverse, x))

    def over(self, point: dict[str, float], names: list[str], settings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the prediction and the leverage at each row of ``settings``, the other columns as at ``point``.

        ``settings`` holds coded settings of the columns ``names``, a row each.
        """
        if self.spec is not None:
            point = {**point, **_held_columns(point, self.spec)}
        frame = pd.DataFrame({name: np.full(len(settings), float(point[name])) for name in self.names})
        frame[names] = settings
        x = _model_matrix(frame, self.terms, self.names)
        return x @ self.beta, np.einsum("ij,jk,ik->i", x, self.inverse, x)

    def average_of(self, point: dict[str, float], runs: int) -> list[float] | None:
        """Return the prediction interval for the average of ``runs`` new runs at a point; None without error left."""
        if self.mse is None or self.t is None:
            return None
        row = self.row(point)
        predicted = float(row @ self.beta)
        half = self.t * math.sqrt(self.mse * (1 / runs + float(row @ self.inverse @ row)))
        return [predicted - half, predicted + half]


def _fitted(runs: pd.DataFrame, spec: dict, model: str | list[str]) -> _FittedModel:
    """Fit the model to the runs with results, as the analysis fits it, and return the fit with its covariance."""
    names = [f["name"] for f in spec["factors"]]
    y = pd.to_numeric(runs[spec["response"]], errors="coerce")
    done = y.notna().to_numpy()
    if not done.any():
        raise ValueError("Enter results first: the best settings are found on the model fitted to them.")
    fitted, columns = _fitted_model(model, spec)
    coded = _design_frame(runs, spec, columns)[done].reset_index(drop=True)
    with _listening():
        fit = _fit_estimable(
            coded, y[done].reset_index(drop=True).rename(spec["response"]), fitted, columns, _categorical_names(spec)
        )
    return _FittedModel(fit, coded, columns, spec if columns != names else None).with_residuals(y[done])


def _model_matrix(coded: pd.DataFrame, terms: list[str], names: list[str]) -> np.ndarray:
    """Return the model matrix of the fitted terms over coded settings: a column per term, as the fit made it.

    A block contrast (``Block1``, ...) is coded as the library codes it, against the blocks in sorted
    order, the last one -1 in every contrast; settings without a ``Block`` are the average block, 0.
    """
    blocks = sorted(coded[BLOCK].unique(), key=str) if BLOCK in coded.columns else []
    columns = []
    for term in terms:
        if term == "Intercept":
            columns.append(np.ones(len(coded)))
        elif _block_contrast(term, names):
            if not blocks:
                columns.append(np.zeros(len(coded)))
                continue
            level = blocks[int(re.fullmatch(rf"{BLOCK}(\d+)_*", term)[1]) - 1]  # type: ignore[index]
            block = coded[BLOCK].to_numpy()
            columns.append(np.where(block == level, 1.0, np.where(block == blocks[-1], -1.0, 0.0)))
        else:
            columns.append(np.prod([coded[p].to_numpy(dtype=float) for p in _parts(term)], axis=0))
    return np.column_stack(columns)


def _used(held: dict[str, float], coefficients: list[dict]) -> dict[str, float]:
    """Keep the held columns the model's terms hold: a factor's indicators only where another factor is nested in it."""
    used = {part for c in coefficients for part in _parts(c["term"])}
    return {name: value for name, value in held.items() if name in used}


def _parts(term: str) -> tuple[str, ...]:
    """Return the factors a model term multiplies: none for the intercept, ``(T, T)`` for ``I(T ** 2)``."""
    if term == "Intercept":
        return ()
    if square := re.fullmatch(r"I\((\w+) \*\* 2\)", term):
        return (square[1], square[1])
    return tuple(term.split(":"))


def _factors_in(coefficients: list[dict], spec: dict) -> set[str]:
    """Return the factors some term of the fitted model names, block contrasts aside: a contrast names its factor."""
    columns = _model_columns(spec)
    return {
        _source_of(p, spec) for c in coefficients if not _block_contrast(c["term"], columns) for p in _parts(c["term"])
    }


def _spec_region(spec: dict) -> DesignRegion | None:
    """Return the region the limits on the settings leave, or None for a study without limits."""
    limits = spec.get("constraints") or []
    return _region(_factors(spec), [limit["expression"] for limit in limits]) if limits else None


def _searched_levels(
    spec: dict, in_model: set[str], score: Callable[[dict[str, float]], float]
) -> list[dict[str, float]]:
    """Return the combinations of the levels of the categorical factors in the model to search in full, by their codes.

    Up to :data:`LEVEL_COMBINATIONS` combinations, every one is listed, and past :data:`SEARCHED_LEVELS` of them
    the best by ``score`` are kept. With more, as 13 factors of two levels have, one combination is built a factor
    at a time: each takes its best level, the others held, until none moves.
    """
    labelled = [f for f in spec["factors"] if _categorical(f) and f["name"] in in_model]
    names = [f["name"] for f in labelled]
    codes = [np.linspace(-1.0, 1.0, len(_levels_of(f))).tolist() for f in labelled]
    if math.prod(len(c) for c in codes) <= LEVEL_COMBINATIONS:
        every = [dict(zip(names, levels, strict=True)) for levels in itertools.product(*codes)]
        if len(every) <= SEARCHED_LEVELS:
            return every
        scores = [score(levels) for levels in every]
        return [every[i] for i in sorted(range(len(every)), key=lambda i: -scores[i])[:SEARCHED_LEVELS]]
    # shortcut: a factor at a time finds the best of a model whose categorical factors do not interact with each
    # other, and a good combination otherwise; search jointly if studies of so many interacting factors appear.
    chosen = {name: levels[0] for name, levels in zip(names, codes, strict=True)}
    moved = True
    while moved:
        moved = False
        for name, levels in zip(names, codes, strict=True):
            best = max(levels, key=lambda v, name=name: score({**chosen, name: v}))
            if score({**chosen, name: best}) > score(chosen) * (1 + 1e-12) + 1e-12:
                chosen[name], moved = best, True
    return [chosen]


def _held_at(coefficients: list[dict], held: dict[str, float]) -> list[dict]:
    """Return the model with some columns held at a value: a block contrast at 0, a categorical factor at its level.

    Each term loses the columns held, its coefficient multiplied by their values, and the terms that
    are then the same are added together, in the order each first appears. The code the page shows
    (``web/python.js``) holds them in the same way, so both hand the optimizer the same model.
    """
    model: dict[str, float] = {}
    for c in coefficients:
        parts = c["term"].split(":")
        term = ":".join(p for p in parts if p not in held) or "Intercept"
        model[term] = model.get(term, 0.0) + c["coefficient"] * math.prod(held.get(p, 1.0) for p in parts)
    return [{"term": term, "coefficient": value} for term, value in model.items()]


def _predict(model: list[dict], names: list[str], points: np.ndarray) -> np.ndarray:
    """Return a model's predictions at coded settings of ``names``, one row each."""
    values = np.zeros(len(points))
    for c in model:
        column = np.ones(len(points))
        for p in _parts(c["term"]):
            column = column * points[:, names.index(p)]
        values += c["coefficient"] * column
    return values


def _gradient(model: list[dict], names: list[str], x: np.ndarray) -> np.ndarray:
    """Return a model's gradient at coded settings ``x``: the change in the prediction per coded unit of each factor."""
    gradient = np.zeros(len(names))
    for c in model:
        parts = _parts(c["term"])
        for i, p in enumerate(parts):
            rest = math.prod(x[names.index(q)] for j, q in enumerate(parts) if j != i)
            gradient[names.index(p)] += c["coefficient"] * rest
    return gradient


def _hessian(model: list[dict], names: list[str], x: np.ndarray) -> np.ndarray:
    """Return a model's matrix of second derivatives at coded settings ``x``."""
    hessian = np.zeros((len(names), len(names)))
    for c in model:
        parts = _parts(c["term"])
        for i, j in itertools.permutations(range(len(parts)), 2):
            rest = math.prod(x[names.index(q)] for m, q in enumerate(parts) if m not in (i, j))
            hessian[names.index(parts[i]), names.index(parts[j])] += c["coefficient"] * rest
    return hessian


def _objective(goal: str, value: float, target: float | None) -> float:
    """Score a prediction for the goal: larger is better."""
    if goal == "maximize":
        return value
    if goal == "minimize":
        return -value
    return -abs(value - float(target))  # type: ignore[arg-type]


def _goal(goal: str, target: float | None, model: list[dict], response: str) -> dict[str, Any]:
    """Return the desirability goal whose best is the goal's best, for one response on this model.

    In the ranges, every term of a coded model is between -1 and +1, so no prediction is further
    from the intercept than the sum of the other coefficients' sizes, the model's ``spread``. Over
    the blends, every term of a Scheffé model is between 0 and 1, and its intercept is 0, so the same
    holds of it.
    Limits twice that far out leave every prediction strictly inside them, where the desirability
    is a straight line: rising with the prediction to maximize it, falling to minimize it, and for
    a target, with limits as far out on each side, falling with the distance from the target.
    """
    intercept = next((c["coefficient"] for c in model if c["term"] == "Intercept"), 0.0)
    spread = sum(abs(c["coefficient"]) for c in model if c["term"] != "Intercept")
    if goal == "target":
        reach = abs(intercept - float(target)) + 2 * spread  # type: ignore[arg-type]
        return {"response": response, "goal": goal, "target": target, "low": target - reach, "high": target + reach}  # type: ignore[operator]
    return {"response": response, "goal": goal, "low": intercept - 2 * spread, "high": intercept + 2 * spread}


def _search(
    coefficients: list[dict], spec: dict, region: DesignRegion | None, goal: str, target: float | None
) -> dict[str, Any] | None:
    """Find the best settings on the fitted model: the numeric factors coded, and each categorical factor's level.

    Returns ``x``, the numeric factors' coded settings; ``levels``, each categorical factor's coded
    level; ``model``, the model with those levels held; ``held``, what is held (the block contrasts
    at 0 too); ``goal``, the desirability goal searched with, or None when no numeric factor is in the
    model; and ``spread``, the most the prediction moves from its intercept in the ranges. None when
    no factor is in the model, so no setting is better than another.
    """
    from process_improve.experiments import optimize_responses  # noqa: PLC0415 - loaded when a goal asks for it

    numeric = [f for f in spec["factors"] if not _categorical(f)]
    numeric_names = [f["name"] for f in numeric]
    in_model = _factors_in(coefficients, spec)
    if not in_model or all(c["coefficient"] == 0 for c in coefficients if _parts(c["term"])):
        return None
    blocks = {c["term"]: 0.0 for c in coefficients if _block_contrast(c["term"], _model_columns(spec))}
    whole = region  # with a limit for some levels, the region of the numeric factors differs from level to level

    def score(levels: dict[str, float]) -> float:
        try:
            points = _sample(len(numeric), _region_at(whole, spec, levels))
        except _NotAllowedError:
            return -math.inf
        held = _held_at(coefficients, {**blocks, **_held_columns(levels, spec)})
        return max(_objective(goal, v, target) for v in _predict(held, numeric_names, points))

    combinations = _searched_levels(spec, in_model | _limited_levels(whole), score)
    best: dict[str, Any] | None = None
    # None of these is at levels the limits never run together: up to three combinations are one factor's levels,
    # each of which the limits allow, and among more the search scores such levels last.
    for levels in combinations:
        region = _region_at(whole, spec, levels)
        held = {**blocks, **_held_columns(levels, spec)}
        model = _held_at(coefficients, held)
        sought = _goal(goal, target, model, spec["response"])
        spread = sum(abs(c["coefficient"]) for c in model if c["term"] != "Intercept")
        if spread > 0 and numeric:
            with _listening() as heard:
                result = optimize_responses(
                    [{"response_name": spec["response"], "coefficients": model, "factor_names": numeric_names}],
                    goals=[sought],
                    factor_ranges={f["name"]: {"low": f["low"], "high": f["high"]} for f in numeric},
                    region=region,
                    significance_level=significance(),
                )["desirability"]
            _relay(heard)
            x = np.array([result["optimal_coded"][n] for n in numeric_names])
            at_end = np.abs(np.abs(x) - 1) <= 1e-9  # stopped on an end of the range, to rounding: put it there
            x[at_end] = np.sign(x[at_end])
        else:
            x, sought = _centre(numeric, region), None
        x = _unmodelled_at_centre(x, numeric_names, in_model, region)
        value = float(_predict(model, numeric_names, x[None, :])[0])
        found = {
            "x": x,
            "levels": levels,
            "model": model,
            "held": held,
            "goal": sought,
            "spread": spread,
            "value": value,
        }
        if best is None or _objective(goal, value, target) > _objective(goal, best["value"], target) + 1e-12:
            best = found
    return best


def _sample(k: int, region: DesignRegion | None) -> np.ndarray:
    """Return settings of ``k`` numeric factors, coded, to judge each combination of levels at: corners, center, random.

    Every corner of the ranges up to 8 factors (a model without squares is best at one of them), the
    centre, and :data:`LEVEL_SAMPLE` settings drawn at random, from a fixed seed, so a study is judged
    the same way each time. Settings outside the limits are left out.
    """
    if k == 0:
        return np.zeros((1, 0))
    rng = np.random.default_rng(1)
    if 2**k <= LEVEL_CORNERS:
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))
    else:
        corners = rng.choice([-1.0, 1.0], size=(LEVEL_CORNERS, k))
    points = np.vstack([corners, np.zeros((1, k)), rng.uniform(-1.0, 1.0, size=(LEVEL_SAMPLE, k))])
    if region is not None:
        points = points[region.feasible(points)]
    return points if len(points) else np.zeros((1, k))


def _centre(numeric: list[dict], region: DesignRegion | None) -> np.ndarray:
    """Return the center of the ranges, coded, or a central setting the limits allow when they rule the center out."""
    x = np.zeros(len(numeric))
    if region is None or region.feasible(x[None, :])[0]:
        return x
    centroid = region.centroid() or {}
    return np.array(
        [(centroid[f["name"]] - (f["low"] + f["high"]) / 2) / ((f["high"] - f["low"]) / 2) for f in numeric]
    )


def _unmodelled_at_centre(
    x: np.ndarray, names: list[str], in_model: set[str], region: DesignRegion | None
) -> np.ndarray:
    """Hold each numeric factor the model leaves out at the center of its range, where the limits allow it.

    The prediction does not depend on such a factor, so the optimizer may stop anywhere along it.
    """
    x = x.copy()
    for i, name in enumerate(names):
        if name in in_model:
            continue
        moved = x.copy()
        moved[i] = 0.0
        if region is None or region.feasible(moved[None, :])[0]:
            x = moved
    return x


def _full_point(spec: dict, x: np.ndarray, levels: dict[str, float]) -> dict[str, float]:
    """Return the best settings of every factor, coded: a categorical factor the model leaves out at its first level."""
    numeric = iter(x.tolist())
    return {
        f["name"]: levels.get(f["name"], -1.0) if _categorical(f) else float(next(numeric)) for f in spec["factors"]
    }


def _sense(goal: str, target: float | None, predicted: float, *, reached: bool) -> float:
    """Return which way the prediction should move: +1 up, -1 down, 0 for a target reached."""
    if goal == "maximize":
        return 1.0
    if goal == "minimize":
        return -1.0
    return 0.0 if reached else float(np.sign(float(target) - predicted))  # type: ignore[arg-type]


def _settings_reply(
    spec: dict, point: dict[str, float], in_model: set[str], ascent: np.ndarray, tiny: float
) -> list[dict[str, Any]]:
    """Describe each factor's best setting: its value in its own units or its level, and where it lies in its range.

    ``end`` is ``low`` or ``high`` for a numeric factor at that end of its range, and ``beyond`` says
    whether the goal improves past that end, by the gradient's sign there (``ascent``, which points
    the way the prediction should move, coded, for the numeric factors in order).
    """
    numeric = iter(ascent.tolist())
    settings = []
    for f in spec["factors"]:
        coded = point[f["name"]]
        if _categorical(f):
            level = _level_at(f, coded)
            settings.append(
                {
                    "name": f["name"],
                    "kind": "categorical",
                    "value": level,
                    "coded": coded,
                    "in_model": f["name"] in in_model,
                    "end": None,
                    "beyond": False,
                }
            )
            continue
        slope = next(numeric)
        end = "low" if coded <= -1 + AT_EDGE else "high" if coded >= 1 - AT_EDGE else None
        beyond = (end == "high" and slope > tiny) or (end == "low" and slope < -tiny)
        value = (f["low"] + f["high"]) / 2 + coded * (f["high"] - f["low"]) / 2
        settings.append(
            {
                "name": f["name"],
                "kind": "numeric",
                "value": value,
                "coded": coded,
                "units": f["units"],
                "in_model": f["name"] in in_model,
                "end": end,
                "beyond": beyond,
            }
        )
    return settings


def _limits_on(
    spec: dict,
    region: DesignRegion | None,
    x: np.ndarray,
    ascent: np.ndarray,
    tiny: float,
    labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """List the limits the best settings are on, numbered by their place, and whether the goal improves beyond each.

    A limit is on the boundary of the settings it allows when the best settings are within
    :data:`AT_EDGE` of it, in coded units: its value over the length of its gradient there. The goal
    improves beyond it when the way the prediction should move (``ascent``) leaves the limit's side.
    """
    if region is None:
        return []
    factors = _factors(spec)
    numeric = [f for f in factors if f.type != "categorical"]
    bounds = len(DesignRegion(numeric, []).inequalities)  # a mixture region lists its components' bounds first
    on = []
    for i, limit in enumerate(spec["constraints"]):
        holds = _holds_at(limit["expression"], factors, labels or {})  # a limit for other levels is not met here
        if holds is None:
            continue
        alone = DesignRegion(numeric, [holds])
        for g in alone.inequalities[bounds:]:
            value, normal = _value_and_normal(g, x)
            length = float(np.linalg.norm(normal))
            if length > 0 and value / length >= -AT_EDGE:
                on.append({"index": i, "expression": limit["expression"], "beyond": bool(normal @ ascent > tiny)})
                break
    return on


def _value_and_normal(
    g: Callable[[np.ndarray], np.ndarray], x: np.ndarray, step: float = 1e-6
) -> tuple[float, np.ndarray]:
    """Return a limit's value at coded settings ``x`` and its gradient there, by central differences."""
    value = float(g(x[None, :])[0])
    eye = np.eye(len(x)) * step
    normal = (g(x + eye) - g(x - eye)) / (2 * step)
    return value, np.asarray(normal, dtype=float)


def _stationary(
    model: list[dict],
    numeric: list[dict],
    x: np.ndarray,
    ascent: np.ndarray,
    region: DesignRegion | None,
    in_model: set[str],
    spread: float,
) -> dict[str, Any] | None:
    """Say where the surface is flat at the best settings: along the factors inside their ranges, or everywhere.

    ``factors`` are the numeric factors the model holds that are inside their ranges at the best
    settings, and ``inside`` says they are all of them, so the best settings are a stationary point
    inside the region. Along those factors the surface is flat there, and its curvature over them
    names the ``kind``: ``maximum``, ``minimum``, ``saddle``, or ``ridge`` when it is flat along some
    direction too, so settings along it predict alike. None when no such factor is left, when the
    best settings are on a limit (the surface is then flat along the limit, not along the factors),
    or when a slope along them is not flat.
    """
    names = [f["name"] for f in numeric]
    held = [i for i, name in enumerate(names) if name in in_model]
    free = [i for i in held if abs(x[i]) < 1 - AT_EDGE]
    if not free:
        return None
    if region is not None:
        for g in region.inequalities:
            value, normal = _value_and_normal(g, x)
            length = float(np.linalg.norm(normal))
            if length > 0 and value / length >= -AT_EDGE:
                return None
    if np.abs(ascent[free]).max() > STATIONARY * spread:
        return None
    eigenvalues = np.linalg.eigvalsh(_hessian(model, names, x)[np.ix_(free, free)])
    scale = float(np.abs(eigenvalues).max())
    if scale == 0:
        kind = "ridge"
    else:
        curved = eigenvalues[np.abs(eigenvalues) > 1e-8 * scale]
        if len(curved) < len(eigenvalues):
            kind = "ridge"
        else:
            kind = "maximum" if np.all(curved < 0) else "minimum" if np.all(curved > 0) else "saddle"
    return {"factors": [names[i] for i in free], "inside": len(free) == len(held), "kind": kind}


def _ascent(numeric: list[dict], ascent: np.ndarray, tiny: float) -> dict[str, float] | None:
    """Return the way the prediction improves fastest from the best settings, a fraction per factor; None when flat.

    Each factor's fraction is its slope over the largest slope, in coded units: a factor with fraction 1
    moves half its range while another with fraction -0.5 moves a quarter of its range down.
    """
    if not len(ascent) or np.abs(ascent).max() <= tiny:
        return None
    largest = float(np.abs(ascent).max())
    return {f["name"]: float(s / largest) for f, s in zip(numeric, ascent, strict=True) if abs(s) >= SHARE * largest}


def _unclear(coefficients: list[dict], names: list[str]) -> bool:
    """Say whether no term of the model is clearly larger than the noise: no p-value below :func:`significance`."""
    p_values = [
        c.get("p_value") for c in coefficients if c["term"] != "Intercept" and not _block_contrast(c["term"], names)
    ]
    known = [p for p in p_values if p is not None and math.isfinite(p)]
    return bool(known) and all(p >= significance() for p in known)


def _judged_coefficients(runs: pd.DataFrame, spec: dict, fitted: _FittedModel) -> list[dict]:
    """Return a fit's coefficients with the tests the findings show: with runs in plots, the split-plot fit's."""
    if not _plot_columns(spec) or fitted.out["no_noise"]:
        return fitted.out["coefficients"]
    y = pd.to_numeric(runs[spec["response"]], errors="coerce")
    done = y.notna().to_numpy()
    data = _design_frame(runs, spec, fitted.names)[done].assign(**{spec["response"]: y[done]}).reset_index(drop=True)
    fit = {"formula": fitted.formula, "out": fitted.out}
    split = _split_plot(data, fit, _plot_groups(runs[done], spec), spec)
    return split["out"].get("coefficients", fitted.out["coefficients"])


def _in_the_noise(coefficients: list[dict], names: Iterable[str], lenth: dict | None = None) -> list[str]:
    """Return the factors among ``names`` that no real term holds: the fit moves them by what may be noise alone.

    A term is real as the findings judge it (:func:`_real`). A fit that tests nothing judges no factor.
    """
    beyond = {e["term"]: bool(e["active_ME"]) for e in (lenth or {}).get("effects", [])}
    real = {c["term"]: _real(c, beyond) for c in coefficients if c["term"] != "Intercept"}
    judged = [n for n in names if any(is_real is not None and n in _factors_of(t) for t, is_real in real.items())]
    return [n for n in judged if not any(is_real and n in _factors_of(t) for t, is_real in real.items())]


def _sensitivity(
    model: list[dict], numeric: list[dict], x: np.ndarray, region: DesignRegion | None, in_model: set[str]
) -> list[dict[str, Any]]:
    """Return how much the prediction changes when each numeric factor alone moves :data:`NUDGE` of its range.

    ``down`` and ``up`` are the changes from the prediction at the best settings; ``step`` is the
    move in the factor's own units; ``down_runnable`` and ``up_runnable`` say whether the setting
    moved to is still inside the ranges and the limits.
    """
    names = [f["name"] for f in numeric]
    at = float(_predict(model, names, x[None, :])[0])
    out = []
    for i, f in enumerate(numeric):
        moved = np.vstack([x, x])
        moved[0, i] -= 2 * NUDGE
        moved[1, i] += 2 * NUDGE
        down, up = (_predict(model, names, moved) - at).tolist()
        inside = np.all(np.abs(moved) <= 1 + 1e-9, axis=1)
        if region is not None:
            inside &= region.feasible(moved)
        out.append(
            {
                "name": f["name"],
                "step": NUDGE * (f["high"] - f["low"]),
                "down": down,
                "up": up,
                "down_runnable": bool(inside[0]),
                "up_runnable": bool(inside[1]),
                "in_model": f["name"] in in_model,
            }
        )
    return out


def _practical(spec: dict, point: dict[str, float], region: DesignRegion | None) -> dict[str, Any]:
    """Return the best settings as a confirmation run is made at them: each in its own units, rounded for the plant.

    A numeric setting is rounded to a thousandth of its range's order of magnitude (0.01 degC for a
    range of 50 degC), and kept inside its range; when the rounding takes the settings outside the
    limits, it is done again a digit finer, up to 12 digits. Inside means as the optimizer means it,
    to :data:`ON_LIMIT`: the best settings on a limit are on it to that. A categorical factor's
    setting is its level.
    """
    factors = spec["factors"]
    numeric = [f for f in factors if not _categorical(f)]
    for extra in range(10):
        values: dict[str, Any] = {}
        for f in factors:
            coded = point[f["name"]]
            if _categorical(f):
                values[f["name"]] = _level_at(f, coded)
                continue
            decimals = 3 - math.floor(math.log10(f["high"] - f["low"])) + extra
            exact = (f["low"] + f["high"]) / 2 + coded * (f["high"] - f["low"]) / 2
            values[f["name"]] = min(max(round(exact, decimals), f["low"]), f["high"]) + 0.0
        coded_values = np.array([[_coded_value(_factor_of(f), values[f["name"]]) for f in numeric]])
        if region is None or region.feasible(coded_values, tol=ON_LIMIT)[0]:
            return values
    return {
        f["name"]: (f["low"] + f["high"]) / 2 + point[f["name"]] * (f["high"] - f["low"]) / 2
        if not _categorical(f)
        else values[f["name"]]
        for f in factors
    }


def _factor_of(factor: dict) -> Factor:
    """Return a numeric factor the page holds as the library's ``Factor``."""
    return Factor(name=factor["name"], low=factor["low"], high=factor["high"], units=factor.get("units", ""))


def _confirmation(runs: pd.DataFrame, spec: dict, fitted: _FittedModel) -> list[dict[str, Any]]:
    """Judge the confirmation runs on the run sheet against the model fitted to the design's runs.

    The confirmation runs are grouped by their settings, in the order each group first appears.
    Each group's ``rows`` are its places on the run sheet; ``runs`` how many it has and ``done``
    how many have a result; ``mean`` their average; ``predicted`` the model's prediction there; and
    ``interval`` the prediction interval for the average of ``done`` new runs there (of ``runs``
    while none has a result), which the average falls ``inside`` when the model holds there. The
    settings are coded, or a mixture's proportions as they are, as each model is fitted.
    """
    confirming = _confirming(runs).to_numpy()
    if not confirming.any():
        return []
    names = [f["name"] for f in spec["factors"]]
    values = pd.to_numeric(runs[spec["response"]], errors="coerce")
    # As each model is fitted: a mixture's proportions as they are, and each process variable coded.
    coded = _blend_process_frame(runs, spec) if _mixture(spec) else _coded(runs, spec["factors"])
    groups: dict[tuple, list[int]] = {}
    for i in np.flatnonzero(confirming).tolist():
        groups.setdefault(tuple(runs.loc[i, names].tolist()), []).append(i)
    out = []
    for rows in groups.values():
        point = {name: float(coded.loc[rows[0], name]) for name in names}
        results = values.iloc[rows].dropna()
        done = len(results)
        predicted = float(fitted.row(point) @ fitted.beta)
        interval = fitted.average_of(point, done or len(rows))
        mean = float(results.mean()) if done else None
        out.append(
            {
                "rows": rows,
                "at": {name: runs.loc[rows[0], name] for name in names},
                "runs": len(rows),
                "done": done,
                "mean": mean,
                "predicted": predicted,
                "interval": interval,
                "inside": None if mean is None or interval is None else bool(interval[0] <= mean <= interval[1]),
            }
        )
    return out


# --------------------------------------------------------------------------- a mixture's best blend
#: How many decimals each proportion of the best blend is weighed out to for a confirmation run: a thousandth of
#: the blend, 1 g in 1 kg.
BLEND_DECIMALS = 3

#: A Scheffé model whose predictions over the design's blends span less than this fraction of the results' size predicts
#: the same at every blend. Its fit leaves more round-off than a coded fit, as its proportions sum to 1 in every run.
FLAT_BLEND = 1e-9


def _best_blend(request: dict, whole: dict, spec: dict, goal: str, target: float | None) -> dict:
    """Find the blend that best meets the response's goal on its Scheffé model, and say how well it is known.

    The search is :func:`~process_improve.experiments.optimize_responses` with the desirability method
    over the region of blends, a ``DesignRegion`` of the components (see :func:`_components`): each
    component between its bounds, and the proportions summing to 1. The model is the analysis's, on
    the proportions as they are, and the goal is a straight line in the prediction, as for factors
    with ranges (see :func:`_goal`).

    The reply holds what :func:`best_settings` holds wherever it applies to a blend. ``settings`` gives
    each component's proportion, of ``kind`` ``component`` (see :func:`_blend_settings`), and ``coded``
    the blend, the scale the model is fitted on. The prediction, its intervals and the leverage are as
    for factors with ranges. ``sensitivity`` moves each component along its Cox direction (see
    :func:`_blend_sensitivity`). ``confirm_at`` is the blend as it is weighed out, and ``rounding`` says
    how it was rounded (see :func:`_weighed`). A way to move on and a stationary point do not apply to a
    blend: ``ascent`` and ``stationary`` are None. ``limits`` names the study's limits the blend is on, and
    whether the goal improves beyond each, along the blends (see :func:`_limits_on`).

    With process variables the search is over the blends and each process variable's range together, on
    the model of both. A process variable's setting is of ``kind`` ``numeric``, as a factor's with a range
    (see :func:`_settings_reply`), coded in ``coded``; in ``sensitivity`` it moves alone, the blend as found,
    and each component moves along its Cox direction with the process as found; and ``confirm_at`` gives it
    rounded for the plant (see :func:`_practical`).
    """
    from process_improve.experiments import optimize_responses  # noqa: PLC0415 - loaded when a goal asks for it

    every_run = _runs_frame(request, whole)
    design = _design_runs(every_run)
    names = [f["name"] for f in spec["factors"]]
    fitted = _blend_fit(design, spec, _mixture_model(request.get("model") or spec["model"], spec))
    size = float(pd.to_numeric(design[spec["response"]], errors="coerce").abs().max())
    coefficients = [  # as the analysis shows them: a coefficient within the fit's round-off of 0 is 0
        {"term": c["term"], "coefficient": _snapped(c["coefficient"], ROUND_OFF * size)}
        for c in fitted.out["coefficients"]
    ]
    at_runs = _blend_process_frame(design, spec)[names].to_numpy(dtype=float)
    if np.ptp(_predict(coefficients, names, at_runs)) <= FLAT_BLEND * size:
        return {"goal": goal, "target": target, "flat": True, "confirmation": []}  # every blend predicts the same
    sought = _goal(goal, target, coefficients, spec["response"])
    with _listening() as heard:
        found = optimize_responses(
            [{"response_name": spec["response"], "coefficients": coefficients, "factor_names": names}],
            goals=[sought],
            region=_blend_region(whole),
            significance_level=significance(),
        )["desirability"]
    _relay(heard)
    blend = _blend_alone(spec)
    process = [f for f in spec["factors"] if _is_process(spec, f)]
    of_blend, of_process = [f["name"] for f in blend["factors"]], [f["name"] for f in process]
    x = _on_bounds(found["optimal_coded"], of_blend, *_bounds(blend))
    z = _on_bounds(found["optimal_coded"], of_process, -np.ones(len(process)), np.ones(len(process)))
    blend_at, process_at = dict(zip(of_blend, x.tolist(), strict=True)), dict(zip(of_process, z.tolist(), strict=True))
    point = {name: (blend_at | process_at)[name] for name in names}
    predicted, confidence, prediction, leverage = fitted.at(point)
    spread = sum(abs(c["coefficient"]) for c in coefficients)
    reached = None if goal != "target" else abs(predicted - target) <= 1e-4 * max(spread, 1e-12)  # type: ignore[operator]
    slopes = _gradient(coefficients, names, np.array([point[name] for name in names]))
    ascent = dict(zip(names, (_sense(goal, target, predicted, reached=bool(reached)) * slopes).tolist(), strict=True))
    tiny = 1e-9 * max(spread, 1.0)
    uphill = np.array([ascent[name] for name in of_blend])
    uphill -= uphill.mean()  # the way the blend can move: its proportions still sum to 1
    weighed, rounding = _weighed(blend, x)
    confirm_at = weighed | _practical({"factors": process}, point, None)
    settings = [
        *_blend_settings(blend, x, np.array([ascent[name] for name in of_blend]), tiny),
        *_settings_reply(
            {"factors": process}, point, set(names), np.array([ascent[name] for name in of_process]), tiny
        ),
    ]
    sensitivity = [  # each component with the process as found, and each process variable with the blend as found
        *_blend_sensitivity(_held_at(coefficients, process_at), blend, x),
        *_sensitivity(_held_at(coefficients, blend_at), process, z, None, set(names)),
    ]
    return {
        "goal": goal,
        "target": target,
        "flat": False,
        "predicted": predicted,
        "reached": reached,
        "level": confidence_level(),
        "confidence": confidence,
        "prediction": prediction,
        "leverage": leverage,
        "max_leverage": fitted.max_leverage,
        "extrapolating": leverage > fitted.max_leverage * (1 + 1e-9) + 1e-12,
        "settings": _in_order(settings, names),
        "coded": point,
        "limits": _limits_on(blend, _blend_region(blend) if blend.get("constraints") else None, x, uphill, tiny),
        "stationary": None,
        "ascent": None,
        "unclear": _unclear_blend(fitted.out, set(of_blend) if process else None),
        "sensitivity": _in_order(sensitivity, names),
        "confirm_at": {name: confirm_at[name] for name in names},
        "rounding": rounding,
        "confirmation": _confirmation(every_run, spec, fitted),
        "search": {"held": {}, "goal": sought},
    }


def _in_order(items: list[dict[str, Any]], names: list[str]) -> list[dict[str, Any]]:
    """Return what is said of each factor in the factors' own order, as the run sheet lists them."""
    by_name = {item["name"]: item for item in items}
    return [by_name[name] for name in names]


def _blend_fit(runs: pd.DataFrame, spec: dict, model: str) -> _FittedModel:
    """Fit a mixture's Scheffé model to the runs with results, as its analysis does, and return it with its covariance.

    A Scheffé model is fitted on the proportions as they are, with no intercept, so a blend's row of
    the model matrix is its proportions and their products: :class:`_FittedModel` builds it from the
    terms, as it does a coded row. With process variables the model holds them too, each coded
    (:func:`_blend_process_fit`), and a row is the products of the proportions and the coded settings.
    """
    names = [f["name"] for f in spec["factors"]]
    y = pd.to_numeric(runs[spec["response"]], errors="coerce")
    done = y.notna().to_numpy()
    if not done.any():
        raise ValueError("Enter results first: the best blend is found on the model fitted to them.")
    blends = _blend_process_frame(runs.loc[done], spec).reset_index(drop=True)
    results = y[done].reset_index(drop=True).rename(spec["response"])
    if _with_process(spec):
        of_process = [f["name"] for f in spec["factors"] if f.get("process")]
        formula = mixture_process_model([n for n in names if n not in of_process], of_process, model).formula_rhs()
        with _listening():
            out = _blend_process_fit(blends, results, spec, model, ["coefficients", "anova"])
        fit = {"out": out, "formula": formula}
    else:
        fit = {"out": _mixture_fit(blends, results, model, ["coefficients", "anova"]), "formula": model}
    return _FittedModel(fit, blends, names).with_residuals(y[done])


def _on_bounds(found: dict[str, float], names: list[str], low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Return the optimizer's blend, each proportion within :data:`PROPORTION_TOLERANCE` of a bound put on it.

    SLSQP keeps to the bounds, and stops on one to rounding (3e-17 for a component a blend leaves
    out), so a proportion at its bound is the bound itself, as the page shows it.
    """
    x = np.clip([found[n] for n in names], low, high)
    x = np.where(x <= low + PROPORTION_TOLERANCE, low, x)
    return np.where(x >= high - PROPORTION_TOLERANCE, high, x)


def _bounds(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return a mixture's lower and upper proportions, a component each, as its checked specification holds them."""
    return (
        np.array([f["low"] for f in spec["factors"]], dtype=float),
        np.array([f["high"] for f in spec["factors"]], dtype=float),
    )


def _unclear_blend(out: dict[str, Any], untested: Collection[str] | None = None) -> bool:
    """Say whether no test of a mixture's ANOVA finds anything clearly larger than the noise: no p-value below 0.05.

    The mixture ANOVA tests whether the components blend alike, and each blending term on its own (a
    component's own coefficient is not tested against 0). With no runs left to estimate the noise it
    tests nothing, and nothing is said. The ANOVA of a mixture with process variables does test each
    component's own coefficient against 0, which a response far from 0 passes whatever the blends do:
    those rows, ``untested``, are left out, so the blending terms and the process variables decide.
    """
    rows = [row for row in out.get("anova_table") or [] if row.get("source") not in (untested or ())]
    p_values = [row.get("p_value") for row in rows]
    known = [p for p in p_values if p is not None and math.isfinite(p)]
    return bool(known) and all(p >= significance() for p in known)


def _blend_settings(spec: dict, x: np.ndarray, ascent: np.ndarray, tiny: float) -> list[dict[str, Any]]:
    """Describe each component's proportion in the best blend, and where it lies between its bounds.

    ``end`` is ``low`` or ``high`` for a component at that bound, to :data:`AT_EDGE` of half its range,
    as for a factor at an end of its range. ``beyond`` says whether the goal improves past a bound the
    reader set, by the prediction's gradient there (``ascent``, signed the way the prediction should
    move). Moving a component past its bound takes the difference from another component, or gives it
    to one, that its own bounds leave free to move that way; the goal improves past the bound when it
    does for one such component. No proportion passes 0 or 1, so a bound at either has no ``beyond``.
    """
    low, high = _bounds(spec)
    edge = AT_EDGE * (high - low) / 2
    at_low, at_high = x <= low + edge, x >= high - edge
    others = [[k for k in range(len(x)) if k != i] for i in range(len(x))]
    settings = []
    for i, f in enumerate(spec["factors"]):
        end = "low" if at_low[i] else "high" if at_high[i] else None
        gain = 0.0
        if end == "low" and low[i] > PROPORTION_TOLERANCE:  # less of it: another, not at its upper bound, takes more
            gain = max((ascent[k] - ascent[i] for k in others[i] if not at_high[k]), default=0.0)
        elif end == "high" and high[i] < 1 - PROPORTION_TOLERANCE:  # more of it: another, not at its lower, takes less
            gain = max((ascent[i] - ascent[k] for k in others[i] if not at_low[k]), default=0.0)
        settings.append(
            {
                "name": f["name"],
                "kind": "component",
                "value": float(x[i]),
                "coded": float(x[i]),
                "units": f["units"],
                "low": f["low"],
                "high": f["high"],
                "in_model": True,
                "end": end,
                "beyond": bool(gain > tiny),
            }
        )
    return settings


def _cox_moved(blend: np.ndarray, i: int, change: float) -> np.ndarray:
    """Return a blend with component ``i`` moved by ``change`` along its Cox direction, so it still sums to 1.

    On the Cox direction the other components keep their proportions to each other, as along the
    direction the analysis takes each component's effect: each is scaled by ``(1 - x_i - change) /
    (1 - x_i)``. A blend of component ``i`` alone leaves the others no proportions to keep, and they
    share the change equally.
    """
    moved = blend.copy()
    rest = 1.0 - blend[i]
    others = np.arange(len(blend)) != i
    if rest > PROPORTION_TOLERANCE:
        moved[others] *= (rest - change) / rest
    else:
        moved[others] = (rest - change) / others.sum()
    moved[i] = blend[i] + change
    return moved


def _blend_sensitivity(model: list[dict], spec: dict, x: np.ndarray) -> list[dict[str, Any]]:
    """Return how much the prediction changes when each component moves :data:`NUDGE` of its range, along its Cox line.

    ``step`` is the change in the component's proportion; ``down`` and ``up`` are the changes from the
    prediction at the best blend; ``down_runnable`` and ``up_runnable`` say whether the blend moved to
    keeps every component within its bounds, and inside the study's limits. Every component is in a
    Scheffé model.
    """
    names = [f["name"] for f in spec["factors"]]
    low, high = _bounds(spec)
    region = _blend_region(spec) if spec.get("constraints") else None
    at = float(_predict(model, names, x[None, :])[0])
    out = []
    for i, name in enumerate(names):
        step = NUDGE * (high[i] - low[i])
        moved = np.vstack([_cox_moved(x, i, -step), _cox_moved(x, i, step)])
        down, up = (_predict(model, names, moved) - at).tolist()
        inside = np.all((moved >= low - PROPORTION_TOLERANCE) & (moved <= high + PROPORTION_TOLERANCE), axis=1)
        if region is not None:
            inside &= region.feasible(moved, tol=PROPORTION_TOLERANCE)
        out.append(
            {
                "name": name,
                "step": float(step),
                "down": down,
                "up": up,
                "down_runnable": bool(inside[0]),
                "up_runnable": bool(inside[1]),
                "in_model": True,
            }
        )
    return out


def _weighed(spec: dict, x: np.ndarray) -> tuple[dict[str, float], dict[str, Any]]:
    """Return the best blend as it is weighed out for a confirmation run, and how it was rounded.

    Each proportion is rounded to :data:`BLEND_DECIMALS` decimals, and what the rounding leaves over,
    or short, goes on the largest component whose bounds leave it room (``adjusted``; None when the
    rounding leaves nothing), so the proportions still sum to 1, as decimals. When no component has the
    room, or the rounding takes one outside its bounds, it is done again a decimal finer, up to 12
    decimals; past that the blend is given as found, with ``decimals`` None.

    Under limits the rounded blend must keep them too. A blend on a limit, such as ``A <= 2 * B`` at
    (2/3, 1/3, 0), rounds to one just past it, so the blend moved two rounding units towards the middle of
    the blends the limits allow is rounded as well, and kept when the blend as found is not.
    """
    names = [f["name"] for f in spec["factors"]]
    low, high = _bounds(spec)
    region = _blend_region(spec) if spec.get("constraints") else None
    limits = [limit["expression"] for limit in spec.get("constraints") or []]
    inward = np.zeros_like(x) if region is None else _blend_vertices(_components(spec), limits).mean(axis=0) - x
    largest_first = np.argsort(-x, kind="stable")

    def kept(blend: np.ndarray) -> bool:
        inside = np.all(blend >= low - PROPORTION_TOLERANCE) and np.all(blend <= high + PROPORTION_TOLERANCE)
        return bool(inside and (region is None or region.feasible(blend[None, :], tol=PROPORTION_TOLERANCE)[0]))

    for decimals in range(BLEND_DECIMALS, 13):
        scale = 10**decimals
        reach = float(np.abs(inward).max())
        for start in (x, x + inward * min(1.0, 2 / scale / reach)) if reach > 0 else (x,):
            units = np.rint(start * scale).astype(np.int64)
            short = scale - int(units.sum())
            for k in largest_first:
                weighed = units.copy()
                weighed[k] += short
                if kept(weighed / scale):
                    adjusted = names[k] if short else None
                    blend = (weighed / scale).tolist()
                    return dict(zip(names, blend, strict=True)), {"decimals": decimals, "adjusted": adjusted}
    return dict(zip(names, x.tolist(), strict=True)), {"decimals": None, "adjusted": None}


# --------------------------------------------------------------------------- the settings that balance the responses
#: The importance a response has in the overall desirability unless the reader sets it: the middle of 1 to 5, so a
#: response can count more, or less, than the others.
IMPORTANCE = 3

#: The importances the reader can give a response, from least to most.
IMPORTANCES = (1, 2, 3, 4, 5)

#: How strongly the good end of a response's acceptable range counts: the exponent of its desirability's ramp. At 1,
#: the desirability rises in a straight line across the range; above 1, a result counts well only near the good
#: end; below 1, most of the range counts nearly as well as the good end. The page offers these, by its words.
SHAPES = {"less": 0.5, "even": 1.0, "more": 2.0, "much_more": 4.0}

#: The shape with no exponent: Harrington's smooth curve in place of a ramp. A result at the end of the acceptable
#: range to stay clear of scores 0.37, one beyond it less, and none 0, so a response outside its range lowers the
#: overall desirability and does not rule the settings out.
SMOOTH = "smooth"

#: The shape a response's desirability has unless the reader chooses another.
SHAPE = "even"

#: How many points each axis of the overlay of the acceptable ranges has.
OVERLAY_POINTS = 51

#: The fraction of a response's results' size a range takes when every result is the same, so it is still a range.
FLAT_RANGE = 0.1

#: What the library's desirability takes of a goal.
DESIRABILITY_KEYS = ("response", "goal", "target", "low", "high", "weight", "importance")


def balance(request: dict) -> dict:
    """Find the settings that balance the responses with a goal, by their overall desirability, on the fitted models.

    Each response with a goal (maximize, minimize, or a target typed) is fitted with its own model
    (``models``, by its column; the design's without one) to the runs that have its result. Its goal
    becomes a Derringer-Suich desirability d, from 0 (not acceptable) to 1 (as good as it gets), over
    an acceptable range (``low`` to ``high``), with an ``importance`` from 1 to 5 and a ``shape``, how
    strongly the good end counts (see :data:`SHAPES`), or Harrington's smooth curve, which is never 0
    (see :data:`SMOOTH`). ``goals`` holds the reader's, by its column; a
    part left out takes its default (see :func:`_balance_goal`). The overall desirability D is the
    geometric mean of the d's, each weighted by its importance.

    The search is :func:`~process_improve.experiments.optimize_responses` with the desirability method
    and every model, over the numeric factors' ranges and inside the limits on the settings, each
    categorical factor held at each of its levels as for the best settings (see :func:`_balance_search`).

    The reply lists each response's goal, as used and as the defaults would have it; the settings,
    coded and in their own units, with ``confirm_at`` rounded for the plant; at them, each response's
    prediction with its confidence and prediction intervals at the study's level, its d, and D; the
    response that holds D down most (``limiting``); the leverage there against the runs' for the model that
    leans furthest; the limits the settings are on; the confirmation runs judged response by response; the
    ``overlay`` of the acceptable ranges over two factors (see :func:`_overlay`); and ``search``, what
    the code the page shows needs. With fewer than two responses with a goal it says so and holds no
    more. A mixture's responses are balanced over its blends, each fitted with its Scheffé model (see
    :func:`_balanced_blend`).
    """
    whole, every_run, aimed, fits, goals = _balance_fits(request)
    transforms = whole.get("analysis_transforms") or {}
    if len(aimed) < 2:  # two responses or more are balanced
        return {"balanced": False, "aimed": [r["name"] for r in aimed]}
    if _mixture(whole):
        shown = _triangle_picked(request.get("triangle"), [f["name"] for f in whole["factors"]])
        return _balanced_blend(every_run, whole, aimed, fits, goals, shown)
    region = _spec_region(whole)
    found = _balance_search(fits, goals, whole, region)
    labels, region = _labels_at(region, whole, found["levels"]), _region_at(region, whole, found["levels"])
    point = _full_point(whole, found["x"], found["levels"])
    in_model = set().union(*(_factors_in(fit.out["coefficients"], whole) for fit in fits.values()))
    numeric = [f for f in whole["factors"] if not _categorical(f)]
    still = np.zeros(len(numeric))  # no way to move from the balanced settings is said, so no end has a "beyond"
    reply = {
        **_balanced_at(aimed, goals, fits, point),
        "settings": _settings_reply(whole, point, in_model, still, 1.0),
        "limits": _limits_on(whole, region, found["x"], still, 1.0, labels),
        "confirm_at": _practical(whole, point, region),
        "confirmation": _balanced_confirmation(every_run, whole, aimed, fits),
        "overlay": _overlay(whole, found, goals, region),
        "search": {
            "held": _used(found["held"], [c for fit in fits.values() for c in fit.out["coefficients"]]),
            "goals": goals,
            "formulas": {n: fit.formula for n, fit in fits.items()},
        },
    }
    return _balance_put_back(reply, transforms)


def _balance_fits(
    request: dict,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict], dict[str, _FittedModel], list[dict[str, Any]]]:
    """Return what a balance is found on: the study, its runs, the responses with a goal, their fits and their goals.

    The study and its runs are on each model's scale (see :func:`_on_model_scale`). With fewer than two
    responses with a goal there is nothing to balance, and no fit or goal is made.
    """
    whole = _checked_spec(request.get("spec") or {})
    _not_with_process(whole, "The settings that balance several responses are")
    transforms = whole.get("analysis_transforms") or {}
    # Each transformed response is balanced on its model's scale, its range's ends put there (see _scaled_range).
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    design = _design_runs(every_run)
    aimed = [r for r in _responses(whole) if r.get("goal") in AIMED and (r["goal"] != "target" or "target" in r)]
    fits: dict[str, _FittedModel] = {}
    goals: list[dict[str, Any]] = []
    if len(aimed) < 2:  # two responses or more are balanced
        return whole, every_run, aimed, fits, goals
    mixture = _mixture(whole)
    names = [f["name"] for f in whole["factors"]]
    categorical = _categorical_names(whole)
    raw_goals = request.get("goals") or {}
    raw_models = request.get("models") or {}
    if not isinstance(raw_goals, dict) or not isinstance(raw_models, dict):
        raise ValueError("The page sent goals for the responses this page did not write.")  # noqa: TRY004
    for r in aimed:
        spec = _for_response(whole, r["name"])
        model = raw_models.get(r["name"]) or spec["model"]
        model = _mixture_model(model) if mixture else _checked_model(model, names, categorical)
        results = pd.to_numeric(design[r["name"]], errors="coerce").dropna()
        if results.empty:
            raise ValueError(f"Enter results for {_words(r)} first: the balance is found on each response's model.")
        fits[r["name"]] = _blend_fit(design, spec, model) if mixture else _fitted(design, spec, model)
        goals.append(_balance_goal(r, results, _scaled_range(raw_goals.get(r["name"]), r, transforms.get(r["name"]))))
    return whole, every_run, aimed, fits, goals


#: The trade-off chart of a balance: how many candidate settings are drawn, evenly, from the factors' ranges (those
#: the limits rule out are then left out), the seed they are drawn with, how many other settings nearly as good as
#: the balanced ones the search may report, and how far, coded, such settings lie from the balanced ones at least.
TRADE_OFF_DRAWN = 2000
TRADE_OFF_SEED = 1
TRADE_OFF_ALTERNATIVES = 3
TRADE_OFF_APART = 0.5


def trade_offs(request: dict) -> dict:
    """Return what the trade-off chart of a balance draws: candidate settings, each response there, and alternatives.

    The request is the balance's (see :func:`balance`), with ``at``: the balanced settings it found, every
    factor coded, as its reply's ``coded``. The candidates are :data:`TRADE_OFF_DRAWN` settings of the numeric
    factors drawn evenly from their ranges, without those the limits on the settings rule out; each categorical
    factor is at its level in ``at`` (``held``; the page sends another level to draw the chart at it), and each block
    at the average block. ``held_columns`` writes them over the columns the models are fitted on. ``candidates``
    holds, a list each, in the candidates' order: every numeric factor's setting in its own units
    (``settings``), every balanced response's prediction (``responses``, in its units), the overall
    desirability ``d``, and ``far``, 1 where some response's model predicts further from its runs than any
    run lies (its leverage above the runs' largest): a guess, as the page draws it.

    ``alternatives`` are other settings nearly as good as the balanced ones, and at least
    :data:`TRADE_OFF_APART` coded units from them and from each other: optima the library's search found
    from other starts (``optimize_responses`` with ``n_alternatives``), each with its settings, each
    response's prediction and desirability there, and its overall desirability. ``asked`` is what the
    candidates were drawn with, for the code the page shows.

    """
    from process_improve.experiments import optimize_responses  # noqa: PLC0415 - loaded when a balance is asked for

    spec, _, aimed, fits, goals = _balance_fits(request)
    numeric = [f for f in spec["factors"] if not _categorical(f)]
    if len(aimed) >= 2 and _mixture(spec):
        return _blend_trade_offs(request, spec, fits, goals)
    if len(aimed) < 2 or not numeric:
        raise ValueError("The trade-offs are drawn for two responses or more with a goal, over factors with ranges.")
    point = _point_sent(request.get("at"), spec)
    names = [f["name"] for f in numeric]
    transforms = spec.get("analysis_transforms") or {}
    coefficients, blocks = _searched_models(fits, spec)
    levels = {f["name"]: point[f["name"]] for f in spec["factors"] if _categorical(f)}
    region = _region_at(_spec_region(spec), spec, levels)  # a limit for some levels: the region at the balance's
    held = {**blocks, **_held_columns(levels, spec)}
    models = {name: _held_at(c, held) for name, c in coefficients.items()}
    tried = np.random.default_rng(TRADE_OFF_SEED).uniform(-1.0, 1.0, size=(TRADE_OFF_DRAWN, len(numeric)))
    if region is not None:
        tried = tried[region.feasible(tried[:, [names.index(n) for n in region.names]])]
    far = np.zeros(len(tried), dtype=bool)
    for fit in fits.values():
        far |= fit.over(point, names, tried)[1] > fit.max_leverage * (1 + 1e-9) + 1e-12
    with _listening():
        found = optimize_responses(
            [{"response_name": n, "coefficients": m, "factor_names": names} for n, m in models.items()],
            goals=[_desirability_of(g) for g in goals],
            factor_ranges={f["name"]: {"low": f["low"], "high": f["high"]} for f in numeric},
            region=region,
            n_alternatives=TRADE_OFF_ALTERNATIVES,
            significance_level=significance(),
        )["desirability"]
    balanced = np.array([point[n] for n in names])
    in_model = set().union(*(_factors_in(fit.out["coefficients"], spec) for fit in fits.values()))
    others = []
    for other in [
        found,
        *found.get("alternatives", []),
    ]:  # the search's own best is another choice when it is elsewhere
        # A factor in no model changes nothing, so a search stops anywhere along it: it is at the center here, as
        # at the balanced settings, and settings that differ in it alone are not other settings.
        x = _unmodelled_at_centre(np.array([other["optimal_coded"][n] for n in names]), names, in_model, region)
        if all(float(np.linalg.norm(x - seen)) >= TRADE_OFF_APART for seen in [balanced, *(o["x"] for o in others)]):
            others.append({"x": x, **other})

    def in_its_units(name: str, values: Any) -> list:  # noqa: ANN401 - numbers, on the model's scale
        return _put_back(_figures(np.asarray(values, dtype=float)), transforms.get(name))

    return {
        "candidates": {
            "settings": {
                f["name"]: _figures((f["low"] + f["high"]) / 2 + tried[:, i] * (f["high"] - f["low"]) / 2)
                for i, f in enumerate(numeric)
            },
            "responses": {
                g["response"]: in_its_units(g["response"], _predict(models[g["response"]], names, tried)) for g in goals
            },
            "d": _figures(_overall(models, goals, names, tried)),
            "far": far.astype(int).tolist(),
        },
        "held": [
            {"name": f["name"], "value": _level_at(f, point[f["name"]])} for f in spec["factors"] if _categorical(f)
        ],
        "held_columns": held,
        "alternatives": [
            {
                "settings": {f["name"]: _in_units(f, float(o["x"][i])) for i, f in enumerate(numeric)},
                "responses": {n: _put_back(float(v), transforms.get(n)) for n, v in o["predicted_responses"].items()},
                "d": {n: float(v) for n, v in o["individual_desirability"].items()},
                "composite": float(o["composite_desirability"]),
            }
            for o in others
        ],
        "asked": {"drawn": TRADE_OFF_DRAWN, "seed": TRADE_OFF_SEED},
    }


def _blend_trade_offs(request: dict, spec: dict, fits: dict[str, _FittedModel], goals: list[dict]) -> dict:
    """Return what the trade-off chart of a mixture's balance draws, as :func:`trade_offs` does over a cube of factors.

    The candidates are :data:`TRADE_OFF_DRAWN` blends drawn evenly from those the components' bounds allow, as a
    specification of a mixture draws them, each with every component's proportion (``settings``). ``at`` is the
    balanced blend, as the balance's reply has it in ``coded``. Nothing is held: a mixture has no level or block.
    ``too_close`` says that the bounds leave no blend as far from the balanced one as another best must lie, so that
    the page says why it lists none.

    shortcut: that distance is one for factors coded from -1 to +1, and proportions between narrow bounds never lie
    so far apart; the library's search asks the same one (``n_alternatives``), so scale both by the region's extent
    once it can.
    """
    from process_improve.experiments import optimize_responses  # noqa: PLC0415 - loaded when a balance is asked for

    names = [f["name"] for f in spec["factors"]]
    at = _blend_sent(request.get("at"), spec)
    if at is None:
        raise ValueError("The page sent balanced settings this page did not write.")
    region = _blend_region(spec)
    tried = region.sample(TRADE_OFF_DRAWN, np.random.default_rng(TRADE_OFF_SEED))
    corners = tried  # with process variables, whose ranges are longer than the distance asked for
    if not _process_factors(spec):  # the blend the furthest from another is a corner, which a draw comes short of
        corners = _blend_vertices(_components(spec), [limit["expression"] for limit in spec.get("constraints") or []])
    models = {
        name: [{"term": c["term"], "coefficient": c["coefficient"]} for c in fit.out["coefficients"]]
        for name, fit in fits.items()
    }
    point = dict(zip(names, at.tolist(), strict=True))
    far = np.zeros(len(tried), dtype=bool)
    for fit in fits.values():
        far |= fit.over(point, names, tried)[1] > fit.max_leverage * (1 + 1e-9) + 1e-12
    with _listening():
        found = optimize_responses(
            [{"response_name": n, "coefficients": m, "factor_names": names} for n, m in models.items()],
            goals=[_desirability_of(g) for g in goals],
            region=region,
            n_alternatives=TRADE_OFF_ALTERNATIVES,
            significance_level=significance(),
        )["desirability"]
    others: list[dict[str, Any]] = []
    for other in [found, *found.get("alternatives", [])]:
        x = np.array([other["optimal_coded"][n] for n in names])
        if all(float(np.linalg.norm(x - seen)) >= TRADE_OFF_APART for seen in [at, *(o["x"] for o in others)]):
            others.append({"x": x, **other})
    return {
        "candidates": {
            "settings": {name: _figures(tried[:, i]) for i, name in enumerate(names)},
            "responses": {
                g["response"]: _figures(np.asarray(_predict(models[g["response"]], names, tried))) for g in goals
            },
            "d": _figures(_overall(models, goals, names, tried)),
            "far": far.astype(int).tolist(),
        },
        "held": [],
        "held_columns": {},
        "too_close": bool(np.linalg.norm(corners - at, axis=1).max() < TRADE_OFF_APART),
        "alternatives": [
            {
                "settings": dict(zip(names, (round(float(v), 9) for v in o["x"]), strict=True)),
                "responses": {n: float(v) for n, v in o["predicted_responses"].items()},
                "d": {n: float(v) for n, v in o["individual_desirability"].items()},
                "composite": float(o["composite_desirability"]),
            }
            for o in others
        ],
        "asked": {"drawn": TRADE_OFF_DRAWN, "seed": TRADE_OFF_SEED, "blends": True},
    }


def _point_sent(raw: object, spec: dict) -> dict[str, float]:
    """Return the balanced settings the page sends back, every factor coded, refusing what the page did not write."""
    names = {f["name"] for f in spec["factors"]}
    if not isinstance(raw, dict) or set(raw) != names:
        raise ValueError("The page sent balanced settings this page did not write.")
    point = {name: _number(value) for name, value in raw.items()}
    if any(value is None or not -1 - AT_EDGE <= value <= 1 + AT_EDGE for value in point.values()):
        raise ValueError("The page sent balanced settings this page did not write.")
    return {name: float(value) for name, value in point.items()}  # type: ignore[arg-type]


#: Settings for a target: how many settings are tried, drawn evenly from the factors' ranges (those the limits rule
#: out are then left out), over every combination of the categorical factors' levels up to this many; the seed they
#: are drawn with; how near its target a response must be predicted for settings to give it, as a fraction of the
#: range of its results; and how many settings of one factor a response is followed over to find where it meets a
#: target.
TARGET_DRAWN = 20_000
TARGET_LEVELS = 400
TARGET_SEED = 1
TARGET_NEAR = 0.02
SOLVE_POINTS = 401

#: How near its target a prediction counts as on it when one factor is solved for, as a fraction of the larger of the
#: target and the range of the predictions: what rounding leaves.
SOLVE_ON = 1e-9

#: How many settings are judged against a specification, for the fraction of the ranges that meets it, and the seed
#: they are drawn with; and the most combinations of the categorical factors' levels it is judged at, a row each.
SPECIFICATION_DRAWN = 20_000
SPECIFICATION_SEED = 1
SPECIFICATION_LEVELS = 48

#: The fewest runs the fits must leave, past the terms of the largest model, for the responses' errors to be taken
#: as correlated as the fits' residuals are. With fewer the correlation is too poorly known to use: with one run
#: to spare, two fits' residuals are always perfectly correlated.
CORRELATED_FROM = 5

#: The chances that one new run meets a specification, each drawn as a line and counted: 0.9 is the design space.
CHANCES = (0.5, 0.9)


def target_settings(request: dict) -> dict:
    """Find the settings at which each response named is predicted at its target: the models run backwards.

    ``targets`` holds a target for each response to reach, by its column, in the response's units; each
    is fitted with its own model (``models``, by its column; the design's without one) to the runs that
    have its result. :data:`TARGET_DRAWN` settings are drawn evenly from the numeric factors' ranges,
    without those the limits on the settings rule out, at each combination of the categorical factors'
    levels, and every response is predicted at each. Settings give the targets when each response is
    predicted within :data:`TARGET_NEAR` of the range of its results from its target. Of the settings that
    do, the answer is the one nearest the center of the ranges, which is where the runs of most designs
    are gathered; when none does, it is the one whose predictions miss by least. From there a
    least-squares step moves the numeric factors to meet the targets exactly where the models can, staying
    by that setting and inside the ranges. It is kept when the limits allow where it ends and no response
    within reach of its target is moved out of it. A numeric factor in no response's model is at its center.

    The reply lists each response's target, its prediction at the answer with its intervals at the study's level and
    whether it is within reach of its target (``given``); whether every one is (``reached``); the settings,
    coded and in their own units, with ``confirm_at`` rounded for the plant; the leverage there against the
    runs' for the model that leans furthest; ``fraction``, the part of the settings tried that give the targets;
    the ``overlay`` over two factors (``pair``, when the reader chose them) of the line along which each
    response is predicted at its target, the others at the answer, with the design's runs marked (see
    :func:`_target_overlay`); and ``search``, what the code the page shows needs.
    """
    from scipy import optimize  # noqa: PLC0415 - scipy is loaded with the library

    whole = _checked_spec(request.get("spec") or {})
    _not_with_process(whole, "The settings that meet a target are")
    if _mixture(whole):
        return _target_blend(request, whole)
    transforms = whole.get("analysis_transforms") or {}
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    design = _design_runs(every_run)
    numeric = [f for f in whole["factors"] if not _categorical(f)]
    if not numeric:
        raise ValueError("A target is met by moving a factor with a range, and this study has none.")
    names = [f["name"] for f in numeric]
    targets = _targets_sent(request.get("targets"), whole, transforms)
    fits, near = _target_fits(request, whole, design, list(targets))
    region = _spec_region(whole)
    rng = np.random.default_rng(TARGET_SEED)
    combinations = _level_combinations(whole)
    drawn = rng.uniform(-1.0, 1.0, size=(TARGET_DRAWN // len(combinations), len(numeric)))
    if region is not None and region.rules is None:  # a limit for some levels is judged level by level, below
        drawn = drawn[region.feasible(drawn[:, [names.index(n) for n in region.names]])]
    if not len(drawn):
        raise ValueError("The limits on the settings leave no setting to try.")
    off_target, missed, tried = _target_misses(fits, targets, near, names, (region, whole))
    best, giving = _start_of_those_tried(drawn, combinations, missed)
    start, levels = best["x"], best["levels"]
    region = _region_at(region, whole, levels)  # from here, the region at the levels found
    # Meet the targets exactly where the models can, staying by the setting found: a small pull keeps it there.
    stay = math.sqrt(1e-4)
    polished = optimize.least_squares(
        lambda x: np.concatenate([off_target(levels, x[None, :])[0], stay * (x - start)]), start, bounds=(-1.0, 1.0)
    ).x
    allowed = region is None or bool(region.feasible(polished[None, [names.index(n) for n in region.names]])[0])
    after = off_target(levels, polished[None, :])[0]
    # The step lowers the misses taken together, which can push one response out of reach to bring the others
    # nearer: settings that give every target are left only for settings that give them all too.
    closer = float((after**2).sum()) <= best["miss"] + 1e-12 and (not best["given"] or np.abs(after).max() <= 1.0)
    in_model = set().union(*(_factors_in(fit.out["coefficients"], whole) for fit in fits.values()))
    x = _unmodelled_at_centre(polished if allowed and closer else start, names, in_model, region)
    point = _full_point(whole, x, levels)
    responses = _targets_at(whole, targets, near, fits, point)
    leaning = max(responses, key=lambda r: r["leverage"] / r["max_leverage"] if r["max_leverage"] else 0.0)
    coefficients, blocks = _searched_models(fits, whole)
    held = {**blocks, **_held_columns(levels, whole)}
    goals = [
        {"response": n, "goal": "target", "target": t, "low": t - near[n], "high": t + near[n]}
        for n, t in targets.items()
    ]
    surfaces = {"models": {n: _held_at(c, held) for n, c in coefficients.items()}, "x": x, "levels": levels}
    reply = {
        "responses": responses,
        "reached": all(r["given"] for r in responses),
        "coded": point,
        "settings": _settings_reply(whole, point, in_model, np.zeros(len(numeric)), 1.0),
        "confirm_at": _practical(whole, point, region),
        "leverage": leaning["leverage"],
        "max_leverage": leaning["max_leverage"],
        "leverage_of": leaning["name"],
        "extrapolating": any(r["extrapolating"] for r in responses),
        "fraction": giving / tried[0],
        "tried": tried[0],
        "near": TARGET_NEAR,
        "overlay": _target_overlay(whole, surfaces, goals, region, _pair_sent(request.get("pair"), names), design),
        "search": {
            "held": _used(held, [c for fit in fits.values() for c in fit.out["coefficients"]]),
            "formulas": {n: fit.formula for n, fit in fits.items()},
            "targets": targets,
            "reach": near,
            "drawn": TARGET_DRAWN // len(combinations),
            "seed": TARGET_SEED,
        },
    }
    return _targets_put_back(reply, transforms)


def _target_overlay(
    spec: dict,
    found: dict,
    goals: list[dict],
    region: DesignRegion | None,
    pair: list[str] | None,
    design: pd.DataFrame,
) -> dict[str, Any] | None:
    """Return each response's surface over two factors with the line of its target, and the design's runs marked.

    It is :func:`_overlay`'s, the other factors at the settings found, but each response has one level drawn, its
    target: every setting on that line gives the target, and where the responses' lines cross, the settings give
    them all. A response's reach is thinner than the grid, so nothing is shaded (``acceptable`` is None). ``runs``
    adds where the design's runs lie over the two factors, coded, each place once, whatever their other settings.
    """
    overlay = _overlay(spec, found, goals, region, pair)
    if overlay is None:
        return None
    targets = {goal["response"]: goal["target"] for goal in goals}
    overlay = {
        **overlay,
        "responses": [{**surface, "levels": [targets[surface["name"]]]} for surface in overlay["responses"]],
        "acceptable": None,
    }
    return {**overlay, "runs": _runs_over(design, spec, overlay)}


def _target_blend(request: dict, whole: dict) -> dict:
    """Find the blend at which each response named is predicted at its target, on their Scheffé models.

    It is :func:`target_settings` for a mixture. :data:`TARGET_DRAWN` blends are drawn evenly from the region
    of blends (each component between its bounds, the proportions summing to 1), and every response is
    predicted at each. Of the blends that give the targets, the answer is the one nearest the center of the
    region, the average of the blends drawn; when none does, it is the one whose predictions miss by least.
    From there a least-squares step moves the blend to meet the targets exactly where the models can, staying
    by it, inside the bounds and summing to 1; it is kept when no response within reach of its target is
    moved out of it.

    The reply is :func:`target_settings`'s, with each component's proportion in ``settings`` (see
    :func:`_blend_settings`), the blend as it is weighed out in ``confirm_at`` and how it was rounded in
    ``rounding`` (see :func:`_weighed`). ``overlay`` is drawn over the triangle of three components, each
    response's line at its target and the design's blends marked (see :func:`_blend_picture`); it is None for more.
    """
    from scipy import optimize  # noqa: PLC0415 - scipy is loaded with the library

    transforms = whole.get("analysis_transforms") or {}
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    design = _design_runs(every_run)
    names = [f["name"] for f in whole["factors"]]
    targets = _targets_sent(request.get("targets"), whole, transforms)
    fits, near = _target_fits(request, whole, design, list(targets))
    region = _blend_region(whole)
    drawn = region.sample(TARGET_DRAWN, np.random.default_rng(TARGET_SEED))
    centre = drawn.mean(axis=0)
    models = _blend_models(fits)

    def missed(blends: np.ndarray) -> np.ndarray:
        """Return how far each response is predicted from its target at each blend, in units of its reach."""
        return np.column_stack([(_predict(models[n], names, blends) - targets[n]) / near[n] for n in targets])

    best, giving = _start_of_those_tried(drawn - centre, [{}], lambda _, offsets: missed(offsets + centre))
    start = best["x"] + centre
    low, high = _bounds(whole)
    # Meet the targets exactly where the models can, staying by the blend found: a small pull keeps it there.
    polished = optimize.minimize(
        lambda x: float((missed(x[None, :])[0] ** 2).sum() + 1e-4 * ((x - start) ** 2).sum()),
        start,
        method="SLSQP",
        bounds=list(zip(low, high, strict=True)),
        constraints=[{"type": "eq", "fun": lambda x: float(x.sum() - 1.0)}, *_limits_kept(region, names)],
        options={"ftol": 1e-14},
    ).x
    moved = _on_bounds(dict(zip(names, polished.tolist(), strict=True)), names, low, high)
    after = missed(moved[None, :])[0]
    closer = float((after**2).sum()) <= best["miss"] + 1e-12 and (not best["given"] or np.abs(after).max() <= 1.0)
    kept = abs(float(moved.sum()) - 1.0) <= PROPORTION_TOLERANCE and region.feasible(moved[None, :])[0]
    x = moved if closer and kept else start
    point = dict(zip(names, x.tolist(), strict=True))
    responses = _targets_at(whole, targets, near, fits, point)
    leaning = max(responses, key=lambda r: r["leverage"] / r["max_leverage"] if r["max_leverage"] else 0.0)
    confirm_at, rounding = _weighed(whole, x)
    shown = _triangle_picked(request.get("triangle"), [f["name"] for f in whole["factors"]])
    overlay = _blend_picture(whole, models, lambda name, z: (np.zeros(len(z), dtype=bool), [targets[name]]), x, shown)
    reply = {
        "responses": responses,
        "reached": all(r["given"] for r in responses),
        "coded": point,
        "settings": _blend_settings(whole, x, np.zeros(len(x)), 1.0),  # no way to move is said, as for a balance
        "confirm_at": confirm_at,
        "rounding": rounding,
        "leverage": leaning["leverage"],
        "max_leverage": leaning["max_leverage"],
        "leverage_of": leaning["name"],
        "extrapolating": any(r["extrapolating"] for r in responses),
        "fraction": giving / len(drawn),
        "tried": len(drawn),
        "near": TARGET_NEAR,
        # A response's reach is thinner than the grid, so nothing is shaded, as over two factors. A run of four
        # components or more is not on a triangle of three of them, as _window_triangle says.
        "overlay": overlay
        and {**overlay, "acceptable": None, "runs": [] if "held" in overlay else _blends_run(design, names)},
        "search": {
            "held": {},
            "formulas": {n: fit.formula for n, fit in fits.items()},
            "targets": targets,
            "reach": near,
            "drawn": TARGET_DRAWN,
            "seed": TARGET_SEED,
        },
    }
    return _targets_put_back(reply, transforms)


def _limits_kept(region: DesignRegion, names: list[str]) -> list[dict]:
    """Return the region's straight limits as inequalities SLSQP keeps to, each ``fun(x) >= 0`` at a blend ``x``.

    A ratio, ``A / B <= 2``, comes as its straight form, ``A - 2 * B <= 0``. The caller still checks the
    blend found against the region, which keeps any limit this leaves out.
    """
    kept = []
    for form in region.linear_forms():
        if form is None:
            continue
        weights, low, high = form
        w = np.array([weights.get(name, 0.0) for name in names])
        kept += [{"type": "ineq", "fun": lambda x, w=w, low=low: float(x @ w - low)}] if low is not None else []
        kept += [{"type": "ineq", "fun": lambda x, w=w, high=high: float(high - x @ w)}] if high is not None else []
    return kept


def _blend_models(fits: dict[str, _FittedModel]) -> dict[str, list[dict]]:
    """Return each fit's Scheffé model as the terms and coefficients a blend is predicted from."""
    return {
        name: [{"term": c["term"], "coefficient": c["coefficient"]} for c in fit.out["coefficients"]]
        for name, fit in fits.items()
    }


def _blends_run(design: pd.DataFrame, names: list[str]) -> list[list[float]]:
    """Return the blends the design's runs were made at, each once, for a picture of the triangle to mark."""
    return design[names].astype(float).drop_duplicates().to_numpy().tolist()


def _target_misses(
    fits: dict[str, _FittedModel],
    targets: dict[str, float],
    near: dict[str, float],
    names: list[str],
    limited: tuple[DesignRegion | None, dict],
) -> tuple[Callable[..., np.ndarray], Callable[..., np.ndarray], list[int]]:
    """Return how far settings are from the targets, the same for a search, and the count of settings it tried.

    The first gives how far each response is predicted from its target at each setting, at given levels, in
    units of its reach. The second puts a setting the limits do not allow at those levels infinitely far, and
    counts the others in the list it shares: with a limit for some levels, what can be run differs by level.
    ``limited`` is the region of the limits and the study's specification.
    """
    region, spec = limited
    tried = [0]

    def off_target(levels: dict[str, float], settings: np.ndarray) -> np.ndarray:
        point = {**dict.fromkeys(names, 0.0), **levels}
        return np.column_stack([(fits[n].over(point, names, settings)[0] - targets[n]) / near[n] for n in targets])

    def missed(levels: dict[str, float], settings: np.ndarray) -> np.ndarray:
        miss = off_target(levels, settings)
        try:
            here = _region_at(region, spec, levels)
            allowed = (
                np.ones(len(settings), dtype=bool) if here is None or region.rules is None else here.feasible(settings)
            )  # type: ignore[union-attr]
        except _NotAllowedError:
            allowed = np.zeros(len(settings), dtype=bool)
        tried[0] += int(allowed.sum())
        miss[~allowed] = np.inf
        return miss

    return off_target, missed, tried


def _start_of_those_tried(
    drawn: np.ndarray,
    combinations: list[dict[str, float]],
    missed: Callable[[dict[str, float], np.ndarray], np.ndarray],
) -> tuple[dict[str, Any], int]:
    """Return the setting to start from, of those tried at each combination of levels, and how many give the targets.

    Of the settings that give the targets, it is the nearest the center of the ranges; with none, the one whose
    predictions miss by least. ``missed`` gives how far each response is predicted from its target at each
    setting, in units of its reach: settings give the targets when none is further than 1.
    """
    best: dict[str, Any] | None = None
    giving = 0
    for levels in combinations:
        miss = missed(levels, drawn)
        given = np.abs(miss).max(axis=1) <= 1.0
        giving += int(given.sum())
        score = np.where(given, (drawn**2).sum(axis=1), np.inf) if given.any() else (miss**2).sum(axis=1)
        at = int(np.argmin(score))
        found = {"levels": levels, "x": drawn[at], "given": bool(given[at]), "miss": float((miss[at] ** 2).sum())}
        found["rank"] = (not found["given"], float((drawn[at] ** 2).sum()) if found["given"] else found["miss"])
        if best is None or found["rank"] < best["rank"]:
            best = found
    assert best is not None  # there is always one combination of levels, the empty one
    if not math.isfinite(best["miss"]):  # the limits on the settings allow none of those tried, at any levels
        raise ValueError("The limits on the settings leave no setting to try.")
    return best, giving


def _kept_asked(held: dict, names: list[str]) -> dict[str, dict]:
    """Return the targets and the windows typed in Learn as a workbook keeps them, checked: those there are.

    ``held`` is the page's request, or the specification a workbook stores. A target is a number for a
    response the study measures; a window is two ends for one, a number or None for an end left open,
    and not both open. They are kept as typed, on the response's own scale: the page works out what
    they give when the workbook is opened, as it does for a study it kept.
    """
    kept: dict[str, dict] = {}
    targets, windows = held.get("targets"), held.get("windows")
    if targets:
        if not isinstance(targets, dict) or not set(targets) <= set(names):
            raise ValueError("The workbook holds a target for a response the study does not measure.")
        if any(_number(value) is None for value in targets.values()):
            raise ValueError("The workbook holds a target that is not a number.")
        kept["targets"] = {name: float(_number(value)) for name, value in targets.items()}  # type: ignore[arg-type]
    if windows:
        if not isinstance(windows, dict) or not set(windows) <= set(names):
            raise ValueError("The workbook holds a window for a response the study does not measure.")
        ends_of = {}
        for name, ends in windows.items():
            if not isinstance(ends, list) or len(ends) != 2 or all(end is None for end in ends):  # two ends, one typed
                raise ValueError("The workbook holds a window that does not have two ends.")
            if any(end is not None and _number(end) is None for end in ends):
                raise ValueError("The workbook holds a window with an end that is not a number.")
            ends_of[name] = [None if end is None else float(_number(end)) for end in ends]  # type: ignore[arg-type]
        kept["windows"] = ends_of
    return kept


def _targets_sent(raw: object, spec: dict, transforms: dict[str, str]) -> dict[str, float]:
    """Return the target the reader typed for each response, by its column, on the scale its model is fitted on."""
    known = {r["name"]: r for r in _responses(spec)}
    if not isinstance(raw, dict) or not raw or not set(raw) <= set(known):
        raise ValueError("Type a target for a response, or for more than one.")
    targets = {}
    for name, value in raw.items():
        target = _number(value)
        if target is None:
            raise ValueError(f"The target of {_words(known[name])} must be a number.")
        transform = transforms.get(name)
        if transform is not None and not _in_domain(pd.Series([target]), transform).all():
            raise ValueError(
                f"The {TRANSFORMS[transform]['words']} of {_words(known[name])} needs a target {_least(transform)}."
            )
        targets[name] = target if transform is None else float(_to_model_scale(target, transform))
    return targets


def _target_fits(
    request: dict, spec: dict, design: pd.DataFrame, names: list[str], asked: str = "its target is met"
) -> tuple[dict[str, _FittedModel], dict[str, float]]:
    """Return each named response's fit, and how near its target counts as given: a fraction of its results' range.

    ``asked`` says what a response's model is wanted for, for the refusal of a response with no result.
    """
    factors = [f["name"] for f in spec["factors"]]
    categorical = _categorical_names(spec)
    raw_models = request.get("models") or {}
    if not isinstance(raw_models, dict):
        raise ValueError("The page sent models for the responses this page did not write.")  # noqa: TRY004
    known = {r["name"]: r for r in _responses(spec)}
    fits, near = {}, {}
    for name in names:
        one = _for_response(spec, name)
        results = pd.to_numeric(design[name], errors="coerce").dropna()
        if results.empty:
            raise ValueError(f"Enter results for {_words(known[name])} first: {asked} on its model.")
        model = raw_models.get(name) or one["model"]
        if _mixture(spec):  # a blend's, on its proportions
            fits[name] = _blend_fit(design, one, _mixture_model(model))
        else:
            fits[name] = _fitted(design, one, _checked_model(model, factors, categorical))
        spread = float(results.max() - results.min())
        near[name] = TARGET_NEAR * (spread if spread > 0 else max(abs(float(results.max())), 1.0))
    return fits, near


def _level_combinations(spec: dict) -> list[dict[str, float]]:
    """Return each combination of the categorical factors' levels, coded: the first :data:`TARGET_LEVELS` of them.

    Each combination has its fraction of the settings tried, which leaves 50 or more of them to each.

    shortcut: a study with more combinations than that (five factors of four levels, say) has only the first
    tried; search the levels in two passes once such a study asks for the settings of a target.
    """
    coded = [
        [(f["name"], -1.0 + 2.0 * i / (len(_levels_of(f)) - 1)) for i in range(len(_levels_of(f)))]
        for f in spec["factors"]
        if _categorical(f)
    ]
    return [dict(levels) for levels in itertools.islice(itertools.product(*coded), TARGET_LEVELS)]


def _targets_at(
    spec: dict,
    targets: dict[str, float],
    near: dict[str, float],
    fits: dict[str, _FittedModel],
    point: dict[str, float],
) -> list[dict[str, Any]]:
    """Describe each response at the settings found: its target, its prediction and intervals, and its leverage."""
    known = {r["name"]: r for r in _responses(spec)}
    out = []
    for name, target in targets.items():
        fit = fits[name]
        predicted, confidence, prediction, leverage = fit.at(point)
        out.append(
            {
                "name": name,
                "label": _words(known[name]),
                "units": known[name].get("units", ""),
                "target": target,
                "predicted": predicted,
                "confidence": confidence,
                "prediction": prediction,
                "given": abs(predicted - target) <= near[name] * (1 + 1e-9),
                "leverage": leverage,
                "max_leverage": fit.max_leverage,
                "extrapolating": leverage > fit.max_leverage * (1 + 1e-9) + 1e-12,
            }
        )
    return out


def _pair_sent(raw: object, names: list[str]) -> list[str] | None:
    """Return the two numeric factors the reader chose to draw over, or None to draw over the two that matter most."""
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != 2 or raw[0] == raw[1] or not set(raw) <= set(names):
        raise ValueError("Choose two different factors with ranges to draw over.")
    return [str(name) for name in raw]


def _targets_put_back(reply: dict[str, Any], transforms: dict[str, str]) -> dict[str, Any]:
    """Put what the settings for a target say in each transformed response's units back in them."""
    if not transforms:
        return reply
    said = ("target", "predicted", "confidence", "prediction")
    responses = [
        {**r, **{k: _put_back(r[k], transforms[r["name"]]) for k in said}, "transform": transforms[r["name"]]}
        if r["name"] in transforms
        else r
        for r in reply["responses"]
    ]
    out = {**reply, "responses": responses}
    if reply.get("overlay"):
        surfaces = reply["overlay"]["responses"]
        out["overlay"] = {**reply["overlay"], "responses": [_surface_put_back(s, transforms) for s in surfaces]}
    return out


def solve_for(request: dict) -> dict:
    """Find the setting of one factor at which a response is predicted at a target, the other factors held.

    ``response`` and ``target`` name the response and what it should be; ``factor`` is the numeric factor to
    solve for; ``settings`` holds every other factor: a numeric one's setting in its own units, a categorical
    one's level. The response's model is followed over :data:`SOLVE_POINTS` settings of the factor across its
    range, and each place it crosses the target is a solution. With residual degrees of freedom a solution has
    an interval: the settings around it at which the confidence interval of the prediction, at the study's
    level, still holds the target, so the factor is known no better than that; an end of ``interval`` is None
    where it runs to the end of the range. Without a solution, ``nearest`` is the setting at which the
    prediction comes closest. A factor that does not change the prediction at these settings is refused: it is
    not in the model, or its effect cancels there.
    """
    whole = _checked_spec(request.get("spec") or {})
    if _mixture(whole):
        raise ValueError("A component cannot move alone: set the blend under What if.")
    transforms = whole.get("analysis_transforms") or {}
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    name = request.get("response")
    targets = _targets_sent({name: request.get("target")} if isinstance(name, str) else None, whole, transforms)
    fits, _ = _target_fits(request, whole, _design_runs(every_run), [name])
    fit, target, transform = fits[name], targets[name], transforms.get(name)
    factor = next((f for f in whole["factors"] if f["name"] == request.get("factor") and not _categorical(f)), None)
    if factor is None:
        raise ValueError("Choose a factor with a range to solve for.")
    point = _point_of(request.get("settings"), whole, factor["name"])
    grid = np.linspace(-1.0, 1.0, SOLVE_POINTS)
    predicted, leverage = fit.over(point, [factor["name"]], grid[:, None])
    if np.ptp(predicted) <= ROUND_OFF * max(float(np.abs(predicted).max()), 1.0):
        # Not in the model, or its effect cancels at these settings: every setting of it predicts the same.
        known = {r["name"]: r for r in _responses(whole)}
        raise ValueError(
            f"{factor['name']} does not change {_words(known[name])} at these settings, by its model: "
            "no setting of it gives the target more than another."
        )
    gap = predicted - target
    # A prediction within rounding of the target is on it: a target met at the very end of the range is then a
    # solution whichever side of it the arithmetic lands, as it differs between machines.
    gap[np.abs(gap) <= SOLVE_ON * max(abs(target), float(np.ptp(predicted)), 1.0)] = 0.0
    half = None if fit.mse is None or fit.t is None else fit.t * np.sqrt(fit.mse * leverage)
    in_units = lambda coded: float((factor["low"] + factor["high"]) / 2 + coded * (factor["high"] - factor["low"]) / 2)  # noqa: E731

    def interval(at: int, value: float) -> list[float | None] | None:
        """Return the settings around a solution whose confidence interval holds the target, the solution among them.

        The solution lies between places ``at`` and ``at + 1`` of the grid: the interval runs out from there, place
        by place, while the interval of the prediction holds the target.
        """
        if half is None:
            return None
        holds = np.abs(gap) <= half
        low, high = at + 1, at
        while low > 0 and holds[low - 1]:
            low -= 1
        while high < len(grid) - 1 and holds[high + 1]:
            high += 1
        return [
            None if low == 0 else min(value, in_units(grid[low])),
            None if high == len(grid) - 1 else max(value, in_units(grid[high])),
        ]

    solutions = []
    for i in np.flatnonzero(gap[:-1] * gap[1:] <= 0):
        # Where the line between two settings meets the target; on it at both, where the first is.
        along = gap[i] / (gap[i] - gap[i + 1]) if gap[i] != gap[i + 1] else 0.0
        value = in_units(grid[i] + (grid[i + 1] - grid[i]) * along)
        if not solutions or abs(value - solutions[-1]["value"]) > 1e-9 * abs(factor["high"] - factor["low"]):
            solutions.append({"value": value, "interval": interval(int(i), value)})
    closest = int(np.argmin(np.abs(gap)))
    return {
        "response": name,
        "factor": factor["name"],
        "target": _put_back(target, transform),
        "solutions": solutions,
        "nearest": {"value": in_units(grid[closest]), "predicted": _put_back(float(predicted[closest]), transform)},
    }


def _point_of(raw: object, spec: dict, but: str) -> dict[str, float]:
    """Return the settings the page sends as a point, every factor coded; the factor ``but`` is at its center."""
    if not isinstance(raw, dict):
        raise ValueError("The page sent settings this page did not write.")  # noqa: TRY004
    point = {}
    for f in spec["factors"]:
        if f["name"] == but:
            point[f["name"]] = 0.0
        elif _categorical(f):
            levels = _levels_of(f)
            if raw.get(f["name"]) not in levels:
                raise ValueError(f"Set {f['name']} to one of its levels: {', '.join(levels)}.")
            point[f["name"]] = -1.0 + 2.0 * levels.index(raw[f["name"]]) / (len(levels) - 1)
        else:
            point[f["name"]] = _coded_value(_factor_of(f), _setting_of(f, raw))
    return point


def specification(request: dict) -> dict:
    """Find the settings at which every response is predicted inside its window, and how surely a new run is.

    ``windows`` holds a window for each response to judge, by its column: ``[low, high]`` in the response's
    units, an end of None left open. Each is fitted with its own model (``models``, by its column; the
    design's without one) to the runs that have its result. ``at`` holds every factor's setting, as the
    what-if panel has them: a categorical factor is at its level there throughout, and the chart holds the
    numeric factors it is not drawn over there. ``search["at"]`` holds them as the columns the models are fitted on.
    ``levels`` says what the windows give at each combination of the categorical factors' levels beside it
    (see :func:`_windows_by_level`), since a level is chosen, not moved to.

    :data:`SPECIFICATION_DRAWN` settings of the numeric factors are drawn evenly from their ranges, without
    those the limits on the settings rule out, and judged with the library's ``feasible_region``: ``fraction`` is
    the part of them at which every prediction is inside its window, and ``likely`` the part at which one new
    run meets every window with each of :data:`CHANCES` or more. ``surest`` is the setting tried at which that
    chance is highest. Both are None when a model has no runs left to estimate the noise from. With several
    windows the responses' errors are taken as correlated as their fits' residuals are, when the runs allow
    (see :func:`_residual_correlation`; ``search["correlation"]`` holds it, or None). ``overlay`` is
    the picture over two factors (``pair``, when the reader chose them; see :func:`_window_overlay`), and
    ``search`` what the code the page shows needs.
    """
    from process_improve.experiments import feasible_region  # noqa: PLC0415 - loaded when a window is typed

    whole = _checked_spec(request.get("spec") or {})
    _not_with_process(whole, "The settings inside a specification are")
    if _mixture(whole):
        return _blend_specification(request, whole)
    transforms = whole.get("analysis_transforms") or {}
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    design = _design_runs(every_run)
    names = [f["name"] for f in whole["factors"] if not _categorical(f)]
    if not names:
        raise ValueError("A specification is met by moving a factor with a range, and this study has none.")
    windows = _windows_sent(request.get("windows"), whole, transforms)
    fits, spread = _target_fits(request, whole, design, list(windows), asked="its window is judged")
    whole_region = _spec_region(whole)
    point = _point_of(request.get("at"), whole, "")
    try:  # with a limit for some levels: the region at the levels the what-if panel has
        region = _region_at(
            whole_region, whole, {f["name"]: point[f["name"]] for f in whole["factors"] if _categorical(f)}
        )
    except _NotAllowedError:
        raise ValueError("The limits on the settings leave no setting to try.") from None
    every = np.random.default_rng(SPECIFICATION_SEED).uniform(-1.0, 1.0, size=(SPECIFICATION_DRAWN, len(names)))
    drawn = every
    if region is not None:
        drawn = drawn[region.feasible(drawn[:, [names.index(n) for n in region.names]])]
    if not len(drawn):
        raise ValueError("The limits on the settings leave no setting to try.")

    def drawn_at(at: dict[str, float]) -> np.ndarray:
        """Return the settings tried at a point's levels: a limit for some levels allows others there."""
        if whole_region is None or whole_region.rules is None:
            return drawn
        try:
            here = _region_at(
                whole_region, whole, {f["name"]: at[f["name"]] for f in whole["factors"] if _categorical(f)}
            )
        except _NotAllowedError:
            return every[:0]
        return every if here is None else every[here.feasible(every)]

    models = _region_models(fits)
    correlation = _residual_correlation(fits)
    judge = lambda settings, at=point: feasible_region(  # noqa: E731
        models, windows, _region_frame(fits, at, names, settings), **_correlated(correlation)
    )
    tried = judge(drawn)
    chance = tried["probability"].to_numpy()
    known = not bool(np.isnan(chance).any())
    levels = {f["name"]: point[f["name"]] for f in whole["factors"] if _categorical(f)}
    surest = None
    if known:
        best = int(np.argmax(chance))
        at_best = _full_point(whole, drawn[best], levels)
        surest = {
            "probability": float(chance[best]),
            "coded": at_best,
            "settings": {f["name"]: _in_units(f, at_best[f["name"]]) for f in whole["factors"]},
            "confirm_at": _practical(whole, at_best, region),
            "responses": {n: _put_back(float(tried[n].iloc[best]), transforms.get(n)) for n in windows},
        }
    reply = {
        "responses": _window_responses(whole, windows, transforms),
        "fraction": float(tried["feasible"].mean()),
        "likely": {f"{c:g}": float((chance >= c).mean()) for c in CHANCES} if known else None,
        "surest": surest,
        "tried": len(drawn),
        "held": [
            {"name": f["name"], "value": _in_units(f, point[f["name"]])} for f in whole["factors"] if _categorical(f)
        ],
        "levels": _windows_by_level(
            whole, point, lambda at: judge(tried_at, at) if len(tried_at := drawn_at(at)) else None
        ),
        "levels_in_all": _level_count(whole),
        "overlay": _window_overlay(
            whole,
            fits,
            {"windows": windows, "spread": spread, "point": point, "judge": judge if known else None},
            region,
            _pair_sent(request.get("pair"), names),
            design,
        ),
        "search": {
            "formulas": {n: fit.formula for n, fit in fits.items()},
            "windows": {n: list(ends) for n, ends in windows.items()},
            "at": _region_frame(fits, point, names, np.array([[point[n] for n in names]])).iloc[0].to_dict(),
            "correlation": None if correlation is None else correlation[0].tolist(),
            "correlation_df": None if correlation is None else correlation[1],
            "drawn": SPECIFICATION_DRAWN,
            "seed": SPECIFICATION_SEED,
        },
    }
    return _windows_put_back(reply, transforms)


def _window_responses(
    spec: dict, windows: dict[str, tuple[float | None, float | None]], transforms: dict
) -> list[dict]:
    """Return each response with a window as the reply names it: its words, its units and its window in them."""
    known = {r["name"]: r for r in _responses(spec)}
    return [
        {
            "name": n,
            "label": _words(known[n]),
            "units": known[n].get("units", ""),
            "low": _put_back(low, transforms.get(n)),
            "high": _put_back(high, transforms.get(n)),
        }
        for n, (low, high) in windows.items()
    ]


def _windows_put_back(reply: dict[str, Any], transforms: dict[str, str]) -> dict[str, Any]:
    """Put the surfaces a specification is drawn with back in each transformed response's units."""
    if not reply["overlay"] or not transforms:
        return reply
    surfaces = [_surface_put_back(s, transforms) for s in reply["overlay"]["responses"]]
    return {**reply, "overlay": {**reply["overlay"], "responses": surfaces}}


def _blend_specification(request: dict, whole: dict) -> dict:
    """Find the blends at which every response is predicted inside its window, and how surely a new run is.

    It is :func:`specification` for a mixture. :data:`SPECIFICATION_DRAWN` blends are drawn evenly from the
    region of blends and judged with the library's ``feasible_region`` on the responses' Scheffé models:
    ``fraction``, ``likely`` and ``surest`` are :func:`specification`'s, of blends. A mixture has no what-if
    panel to judge through and no level to hold, so ``held`` and ``levels`` are empty; ``surest`` gives the
    blend as each component's proportion, and as it is weighed out in ``confirm_at`` (see :func:`_weighed`).
    ``overlay`` is drawn over the triangle of three components (see :func:`_window_triangle`), None for more.
    """
    from process_improve.experiments import feasible_region  # noqa: PLC0415 - loaded when a window is typed

    transforms = whole.get("analysis_transforms") or {}
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    design = _design_runs(every_run)
    names = [f["name"] for f in whole["factors"]]
    windows = _windows_sent(request.get("windows"), whole, transforms)
    fits, _ = _target_fits(request, whole, design, list(windows), asked="its window is judged")
    drawn = _blend_region(whole).sample(SPECIFICATION_DRAWN, np.random.default_rng(SPECIFICATION_SEED))
    models = _region_models(fits)
    correlation = _residual_correlation(fits)
    judge = lambda blends: feasible_region(  # noqa: E731
        models, windows, pd.DataFrame(blends, columns=names), **_correlated(correlation)
    )
    tried = judge(drawn)
    chance = tried["probability"].to_numpy()
    known = not bool(np.isnan(chance).any())
    surest, x = None, None
    if known:
        best = int(np.argmax(chance))
        x = drawn[best]
        blend = dict(zip(names, x.tolist(), strict=True))
        surest = {
            "probability": float(chance[best]),
            "coded": blend,
            "settings": blend,
            "confirm_at": _weighed(whole, x)[0],
            "responses": {n: _put_back(float(tried[n].iloc[best]), transforms.get(n)) for n in windows},
        }
    reply = {
        "responses": _window_responses(whole, windows, transforms),
        "fraction": float(tried["feasible"].mean()),
        "likely": {f"{c:g}": float((chance >= c).mean()) for c in CHANCES} if known else None,
        "surest": surest,
        "tried": len(drawn),
        "held": [],
        "levels": [],
        "overlay": _window_triangle(
            whole, fits, windows, x, judge if known else None, design, _triangle_picked(request.get("triangle"), names)
        ),
        "search": {
            "formulas": {n: fit.formula for n, fit in fits.items()},
            "windows": {n: list(ends) for n, ends in windows.items()},
            "at": {},
            "correlation": None if correlation is None else correlation[0].tolist(),
            "correlation_df": None if correlation is None else correlation[1],
            "drawn": SPECIFICATION_DRAWN,
            "seed": SPECIFICATION_SEED,
        },
    }
    return _windows_put_back(reply, transforms)


def _window_triangle(
    spec: dict,
    fits: dict[str, _FittedModel],
    windows: dict[str, tuple[float | None, float | None]],
    x: np.ndarray | None,
    judge: Callable[[np.ndarray], pd.DataFrame] | None,
    design: pd.DataFrame,
    shown: list[str] | None = None,
) -> dict[str, Any] | None:
    """Return the picture of a specification over the triangle of three components (see :func:`_blend_picture`).

    It is :func:`_blend_picture`'s: each response's surface with the ends of its window as the levels drawn,
    and ``acceptable``, 1 at a blend where every prediction is inside its window, the ends counted as inside.
    ``at`` is the blend at which a new run is surest to meet the windows, None when no chance can be given.
    ``chances`` adds, for each of :data:`CHANCES`, the line along which one new run meets every window with
    that chance (``judge`` gives the chance at some blends; None when it cannot be said), and ``runs`` the
    blends the design's runs were made at, of three components only.
    """

    def inside(name: str, z: np.ndarray) -> tuple[np.ndarray, list[float]]:
        low, high = windows[name]
        within = (z >= (-np.inf if low is None else low)) & (z <= (np.inf if high is None else high))
        return within, [end for end in (low, high) if end is not None]

    names = [f["name"] for f in spec["factors"]]
    picture = _blend_picture(spec, _blend_models(fits), inside, x, shown)
    if picture is None:
        return None
    lines = None
    if judge is not None:
        blends, grid, places, _, _ = _picture_blends(spec, x, picture["components"] if "held" in picture else None)
        chance = judge(blends)["probability"].to_numpy()
        lines = [{"chance": c, **_crossings(grid, places, chance, c)} for c in CHANCES]
    runs = _blends_run(design, names) if "held" not in picture else []  # a run is not on a triangle of three of four
    return {**picture, "chances": lines, "runs": runs}


def _residual_correlation(fits: dict[str, _FittedModel]) -> tuple[np.ndarray, int] | None:
    """Return the correlation of the responses' residuals, in the order of ``fits``, and its degrees of freedom.

    Responses measured on the same run often miss their predictions together, and two windows are then likelier
    to be met together than their chances multiplied say. The correlation is that of the fits' residuals over
    the runs every fit used, and its degrees of freedom those runs less the terms of the largest model, so the
    chance can carry the doubt in it. None, for independent errors, with one response, with fewer than
    :data:`CORRELATED_FROM` such degrees of freedom, or when a response's residuals do not vary.
    """
    if len(fits) < 2:
        return None
    residuals = pd.concat({name: fit.residuals for name, fit in fits.items()}, axis=1).dropna()
    df = len(residuals) - max(len(fit.terms) for fit in fits.values())
    if df < CORRELATED_FROM:
        return None
    correlation = residuals.corr().to_numpy()
    return None if np.isnan(correlation).any() else (correlation, df)


def _correlated(estimate: tuple[np.ndarray, int] | None) -> dict[str, Any]:
    """Return what ``feasible_region`` is given of the responses' error correlation: nothing for independent errors.

    The correlation is an estimate, so its degrees of freedom go with it, and the draws its doubt is averaged over
    are seeded as the settings tried are, so the same study gives the same chances.
    """
    if estimate is None:
        return {}
    correlation, df = estimate
    return {
        "residual_correlation": correlation,
        "correlation_degrees_of_freedom": df,
        "random_state": SPECIFICATION_SEED,
    }


def _level_count(spec: dict) -> int:
    """Return how many combinations of the categorical factors' levels a study has; 0 without such a factor."""
    counts = [len(_levels_of(f)) for f in spec["factors"] if _categorical(f)]
    return math.prod(counts) if counts else 0


def _windows_by_level(
    spec: dict, point: dict[str, float], judged: Callable[[dict[str, float]], pd.DataFrame | None]
) -> list[dict[str, Any]]:
    """Return what the windows give at each combination of the categorical factors' levels; none without such a factor.

    For each combination: its ``levels``, by their factors; ``fraction``, the part of the settings tried at which
    every prediction is inside its window there; ``surest``, the highest chance that one new run meets every
    window there, None when no chance can be given; and ``here``, whether it is the combination ``point`` holds,
    whose fraction is the reply's own. ``judged`` judges the settings tried with every factor as at a point.

    shortcut: the first :data:`SPECIFICATION_LEVELS` combinations are judged, each a row of a table, since each
    costs a judging of every setting tried; the reply's ``levels_in_all`` says how many there are, so the page says
    when the table leaves some out. Judge them on fewer settings each, or as the reader asks, when a study has more.
    """
    categorical = [f for f in spec["factors"] if _categorical(f)]
    out = []
    for levels in _level_combinations(spec)[:SPECIFICATION_LEVELS] if categorical else []:
        tried = judged({**point, **levels})
        if tried is None:  # the limits on the settings leave nothing to run at these levels
            continue
        chance = tried["probability"].to_numpy()
        out.append(
            {
                "levels": [{"name": f["name"], "value": _in_units(f, levels[f["name"]])} for f in categorical],
                "fraction": float(tried["feasible"].mean()),
                "surest": None if np.isnan(chance).any() else float(chance.max()),
                "here": all(math.isclose(levels[f["name"]], point[f["name"]], abs_tol=1e-9) for f in categorical),
            }
        )
    return out


def _windows_sent(raw: object, spec: dict, transforms: dict[str, str]) -> dict[str, tuple[float | None, float | None]]:
    """Return the window the reader typed for each response, by its column, on the scale its model is fitted on."""
    known = {r["name"]: r for r in _responses(spec)}
    if not isinstance(raw, dict) or not raw or not set(raw) <= set(known):
        raise ValueError("Type a window for a response, or for more than one.")
    windows: dict[str, tuple[float | None, float | None]] = {}
    for name, ends in raw.items():
        words = _words(known[name])
        if not isinstance(ends, list) or len(ends) != 2:  # a window has two ends
            raise ValueError("The page sent windows this page did not write.")
        low, high = (None if end is None else _number(end) for end in ends)
        if any(end is not None and _number(end) is None for end in ends):
            raise ValueError(f"The ends of the window of {words} must be numbers.")
        if low is None and high is None:
            raise ValueError(f"Type an end of the window of {words}.")
        if low is not None and high is not None and low > high:
            raise ValueError(f"The window of {words} must run from a lower value to a higher one.")
        transform = transforms.get(name)
        typed = pd.Series([end for end in (low, high) if end is not None])
        if transform is not None and not _in_domain(typed, transform).all():
            raise ValueError(f"The {TRANSFORMS[transform]['words']} of {words} needs a window {_least(transform)}.")
        scaled = lambda end, t=transform: end if end is None or t is None else float(_to_model_scale(end, t))  # noqa: E731
        windows[name] = (scaled(low), scaled(high))
    return windows


def _region_models(fits: dict[str, _FittedModel]) -> list[dict[str, Any]]:
    """Return each fit as the library's ``feasible_region`` takes a model, with what a new run's scatter is worked from.

    Its coefficients are over the columns the model is fitted on, a block contrast a column too, and its
    unscaled covariance is the inverse of its ``X'X``, in the order of its terms.
    """
    return [
        {
            "response_name": name,
            "coefficients": [{"term": t, "coefficient": float(b)} for t, b in zip(fit.terms, fit.beta, strict=True)],
            "factor_names": [*fit.names, *(t for t in fit.terms if _block_contrast(t, fit.names))],
            "mse_residual": fit.mse,
            "df_residual": fit.df,
            "unscaled_covariance": fit.inverse,
        }
        for name, fit in fits.items()
    ]


def _region_frame(
    fits: dict[str, _FittedModel], point: dict[str, float], names: list[str], settings: np.ndarray
) -> pd.DataFrame:
    """Return settings of the numeric factors as the frame the models are judged over.

    Every other column a model is fitted on is as at ``point``, a categorical factor's level as its contrasts,
    and each block contrast is 0: the average block, as the equation is written.
    """
    columns: dict[str, np.ndarray] = {}
    for fit in fits.values():
        held = {**point, **_held_columns(point, fit.spec)} if fit.spec is not None else point
        for name in fit.names:
            columns.setdefault(name, np.full(len(settings), float(held[name])))
        for term in fit.terms:
            if _block_contrast(term, fit.names):
                columns.setdefault(term, np.zeros(len(settings)))
    frame = pd.DataFrame(columns)
    frame[names] = settings
    return frame


def _window_overlay(
    spec: dict,
    fits: dict[str, _FittedModel],
    judged: dict[str, Any],
    region: DesignRegion | None,
    pair: list[str] | None,
    design: pd.DataFrame,
) -> dict[str, Any] | None:
    """Return the picture of a specification over two factors: where it is met, and how surely by a new run.

    It is :func:`_overlay`'s, the other factors at the what-if panel's settings (``judged["point"]``): each
    response's surface with the ends of its window as the levels drawn, and ``acceptable``, 1 where every
    prediction is inside its window. ``probability`` adds the chance that one new run meets every window, over
    the same grid, or None when it cannot be said, with :data:`CHANCES` as the ``chances`` to draw; ``runs``
    adds where the design's runs lie over the two factors.
    """
    windows, point = judged["windows"], judged["point"]
    names = [f["name"] for f in spec["factors"] if not _categorical(f)]
    levels = {f["name"]: point[f["name"]] for f in spec["factors"] if _categorical(f)}
    coefficients, blocks = _searched_models(fits, spec)
    held = {**blocks, **_held_columns(levels, spec)}
    x = np.array([point[n] for n in names])
    found = {"models": {n: _held_at(c, held) for n, c in coefficients.items()}, "x": x, "levels": levels}
    goals = [_window_goal(n, low, high, judged["spread"][n] / TARGET_NEAR) for n, (low, high) in windows.items()]
    overlay = _overlay(spec, found, goals, region, pair)
    if overlay is None:
        return None
    chance = None
    if judged["judge"] is not None:
        axis = np.asarray(overlay["grid"])
        u, v = np.meshgrid(axis, axis)
        over = np.tile(x, (u.size, 1))
        over[:, names.index(overlay["x"])] = u.ravel()
        over[:, names.index(overlay["y"])] = v.ravel()
        chance = _grid(judged["judge"](over)["probability"].to_numpy(), u.shape)
    return {**overlay, "probability": chance, "chances": list(CHANCES), "runs": _runs_over(design, spec, overlay)}


def _window_goal(name: str, low: float | None, high: float | None, spread: float) -> dict[str, Any]:
    """Return a window as the overlay takes a goal: bounded below, above, or on both sides.

    A window open at one end is a goal to maximize or to minimize, whose boundary is its one end; the other
    end, which only ranks the factors to draw over, is the spread of the response's results away.
    """
    if high is None:
        return {"response": name, "goal": "maximize", "low": low, "high": low + spread}  # type: ignore[operator]
    if low is None:
        return {"response": name, "goal": "minimize", "low": high - spread, "high": high}
    return {"response": name, "goal": "target", "low": low, "high": max(high, low + 1e-9 * max(abs(low), 1.0))}


def _runs_over(design: pd.DataFrame, spec: dict, overlay: dict[str, Any]) -> list[list[float]]:
    """Return where the design's runs lie over an overlay's two factors, coded: each place once."""
    factors = {f["name"]: f for f in spec["factors"]}
    coded = [
        (design[n].to_numpy(dtype=float) - (factors[n]["low"] + factors[n]["high"]) / 2)
        / ((factors[n]["high"] - factors[n]["low"]) / 2)
        for n in (overlay["x"], overlay["y"])
    ]
    return np.unique(np.column_stack(coded).round(6), axis=0).tolist()


def _scaled_range(raw: object, response: dict, transform: str | None) -> object:
    """Put the ends of the acceptable range the reader set for a transformed response on its model's scale.

    Its desirability is then worked on that scale between the same two ends, and its target with them, so
    a result at an end scores as the reader set it; between them, d is a straight line on the model's scale.
    """
    if transform is None or not isinstance(raw, dict):
        return raw
    ends = {key: _number(raw[key]) for key in ("low", "high") if raw.get(key) is not None}
    if any(v is None or not _in_domain(pd.Series([v]), transform).all() for v in ends.values()):
        raise ValueError(
            f"The {TRANSFORMS[transform]['words']} of {_words(response)} needs an acceptable range {_least(transform)}."
        )
    return {**raw, **{key: float(_to_model_scale(v, transform)) for key, v in ends.items()}}


def _balance_put_back(reply: dict[str, Any], transforms: dict[str, str]) -> dict[str, Any]:
    """Put what a balance says in each transformed response's units back in them, and say its ``transform``.

    Its prediction, intervals, acceptable range, target and their defaults; its confirmation groups'
    averages and predictions; and its surface on the overlay, with the levels drawn on it. Each
    response's d is as found, on its model's scale; the search, ``search``, stays on that scale.
    """
    if not transforms:
        return reply
    said = ("predicted", "confidence", "prediction", "low", "high", "target", "default_low", "default_high")

    def back(entry: dict, keys: tuple[str, ...]) -> dict:
        if (transform := transforms.get(entry["name"])) is None:
            return entry
        return {**entry, **{k: _put_back(entry[k], transform) for k in keys if k in entry}, "transform": transform}

    out = {**reply, "responses": [back(r, said) for r in reply["responses"]]}
    out["confirmation"] = [
        {**group, "responses": [back(r, ("mean", "predicted", "interval")) for r in group["responses"]]}
        for group in reply["confirmation"]
    ]
    if reply.get("overlay"):
        surfaces = reply["overlay"]["responses"]
        out["overlay"] = {**reply["overlay"], "responses": [_surface_put_back(s, transforms) for s in surfaces]}
    return out


def _surface_put_back(surface: dict, transforms: dict[str, str]) -> dict:
    """Put a response's surface on the balance's overlay, and the levels drawn on it, back in its units."""
    if (transform := transforms.get(surface["name"])) is None:
        return surface
    # Rows over two factors, or a list over the triangle's blends: _put_back takes either, item by item.
    return {**surface, "z": _put_back(surface["z"], transform), "levels": _put_back(list(surface["levels"]), transform)}


def _balanced_at(
    aimed: list[dict], goals: list[dict], fits: dict[str, _FittedModel], point: dict[str, float]
) -> dict[str, Any]:
    """Return what the balance says at the settings it found, or the blend: each response there, D and what holds it.

    Each response's prediction, intervals, d and leverage (see :func:`_balanced_responses`); the overall
    desirability D; the response that holds D down most (``limiting``), its d counted by its
    importance; and the leverage there of the model that leans furthest on its runs.
    """
    responses = _balanced_responses(aimed, goals, fits, point)
    weights = [g["importance"] for g in goals]
    parts = [r["d"] ** (w / sum(weights)) for r, w in zip(responses, weights, strict=True)]
    leaning = max(responses, key=lambda r: r["leverage"] / r["max_leverage"] if r["max_leverage"] else 0.0)
    return {
        "balanced": True,
        "aimed": [r["name"] for r in aimed],
        "responses": responses,
        "composite": float(composite_desirability([r["d"] for r in responses], weights)),
        "limiting": responses[int(np.argmin(parts))]["name"],
        "coded": point,
        "leverage": leaning["leverage"],
        "max_leverage": leaning["max_leverage"],
        "leverage_of": leaning["name"],
        "extrapolating": any(r["extrapolating"] for r in responses),
    }


def _words(response: dict) -> str:
    """Name a response as the reader does: its label, else its column."""
    return response.get("label") or response["name"]


def _balance_goal(response: dict, results: pd.Series, raw: object) -> dict[str, Any]:
    """Return a response's desirability goal: the reader's acceptable range, importance and shape, else the defaults.

    The default range is the results' own, the least to the greatest: for a response to maximize, the
    worst result scores 0 and the best 1, and for one to minimize the other way round. For a target it
    is centered on the target and reaches the result farthest from it, so every result is inside it. A
    range the results cannot span, all of them alike, is widened by :data:`FLAT_RANGE` of their size.
    ``default_low`` and ``default_high`` keep the defaults beside the range used.
    """
    least, most = float(results.min()), float(results.max())
    if most - least <= ROUND_OFF * max(abs(least), abs(most), 1.0):
        spread = FLAT_RANGE * max(abs(least), 1.0)
        least, most = least - spread, most + spread
    goal = response["goal"]
    if goal == "target":
        target = float(response["target"])
        half = max(target - least, most - target, (most - least) / 2)
        least, most = target - half, target + half
    if raw is not None and not isinstance(raw, dict):
        raise ValueError("The page sent goals for the responses this page did not write.")
    raw = raw or {}
    words = _words(response)
    low = least if raw.get("low") is None else _number(raw["low"])
    high = most if raw.get("high") is None else _number(raw["high"])
    if low is None or high is None or not low < high:
        raise ValueError(f"The acceptable range of {words} must run from a lower value to a higher one.")
    if goal == "target" and not low < response["target"] < high:
        raise ValueError(f"The target of {words}, {response['target']:g}, must lie inside its acceptable range.")
    importance = raw.get("importance", IMPORTANCE)
    if isinstance(importance, bool) or importance not in IMPORTANCES:
        raise ValueError(f"The importance of {words} must be a whole number from 1 to 5.")
    shape = raw.get("shape", SHAPE)
    if shape != SMOOTH and shape not in SHAPES:
        raise ValueError(f"The shape of {words}'s desirability must be one the page offers.")
    return {
        "response": response["name"],
        "goal": goal,
        **({"target": float(response["target"])} if goal == "target" else {}),
        "low": float(low),
        "high": float(high),
        **({} if shape == SMOOTH else {"weight": SHAPES[shape]}),  # a smooth curve has no exponent
        "importance": int(importance),
        "shape": shape,
        "default_low": least,
        "default_high": most,
    }


def _desirability_of(goal: dict) -> dict[str, Any]:
    """Return a goal as the library's desirability takes it, without the page's own keys.

    The page's ``shape`` is the ramp's ``weight`` already, but for the smooth one, which the library takes by that name.
    """
    taken = {key: goal[key] for key in DESIRABILITY_KEYS if key in goal}
    return {**taken, "shape": SMOOTH} if goal.get("shape") == SMOOTH else taken


def _balance_search(
    fits: dict[str, _FittedModel], goals: list[dict], spec: dict, region: DesignRegion | None
) -> dict[str, Any]:
    """Find the settings with the best overall desirability: the numeric factors coded, each categorical one's level.

    Each categorical factor some model holds is held at each of its levels, and the block contrasts at 0,
    the average block, as for the best settings (see :func:`_search`): every combination of levels is
    judged at a sample of settings, and the :data:`SEARCHED_LEVELS` best are searched in full with the
    library's optimizer. Returns ``x``, ``levels``, ``held``, each response's ``models`` with the levels
    held, and ``D``.
    """
    from process_improve.experiments import optimize_responses  # noqa: PLC0415 - loaded when the balance is asked for

    numeric = [f for f in spec["factors"] if not _categorical(f)]
    numeric_names = [f["name"] for f in numeric]
    coefficients, blocks = _searched_models(fits, spec)
    in_model = set().union(*(_factors_in(c, spec) for c in coefficients.values()))
    desirable = [_desirability_of(g) for g in goals]

    def held_models(levels: dict[str, float]) -> dict[str, list[dict]]:
        return {name: _held_at(c, {**blocks, **_held_columns(levels, spec)}) for name, c in coefficients.items()}

    def overall(models: dict[str, list[dict]], points: np.ndarray) -> np.ndarray:
        return _overall(models, goals, numeric_names, points)

    whole = region  # with a limit for some levels, the region of the numeric factors differs from level to level

    def score(levels: dict[str, float]) -> float:
        try:
            points = _sample(len(numeric), _region_at(whole, spec, levels))
        except _NotAllowedError:
            return -math.inf
        return float(overall(held_models(levels), points).max())

    combinations = _searched_levels(spec, in_model | _limited_levels(whole), score)
    best: dict[str, Any] | None = None
    # None of these is at levels the limits never run together: up to three combinations are one factor's levels,
    # each of which the limits allow, and among more the search scores such levels last.
    for levels in combinations:
        region = _region_at(whole, spec, levels)
        models = held_models(levels)
        heard: list[str] = []
        x = np.zeros(0)
        if numeric:
            with _listening() as heard:
                result = optimize_responses(
                    [{"response_name": n, "coefficients": m, "factor_names": numeric_names} for n, m in models.items()],
                    goals=desirable,
                    factor_ranges={f["name"]: {"low": f["low"], "high": f["high"]} for f in numeric},
                    region=region,
                    significance_level=significance(),
                )["desirability"]
            x = np.array([result["optimal_coded"][n] for n in numeric_names])
            at_end = np.abs(np.abs(x) - 1) <= 1e-9  # stopped on an end of the range, to rounding: put it there
            x[at_end] = np.sign(x[at_end])
        x = _unmodelled_at_centre(x, numeric_names, in_model, region)
        value = float(overall(models, x[None, :])[0])
        if best is None or value > best["D"] + 1e-12:
            best = {
                "x": x,
                "levels": levels,
                "held": {**blocks, **_held_columns(levels, spec)},
                "models": models,
                "D": value,
                "heard": heard,
            }
    assert best is not None  # there is always one combination of levels, the empty one
    _relay(best.pop("heard"))
    return best


def _searched_models(fits: dict[str, _FittedModel], spec: dict) -> tuple[dict[str, list[dict]], dict[str, float]]:
    """Return each response's model as a search takes it, and its block contrasts at 0: the average block."""
    coefficients = {
        name: [{"term": c["term"], "coefficient": c["coefficient"]} for c in fit.out["coefficients"]]
        for name, fit in fits.items()
    }
    columns = _model_columns(spec)
    blocks = {c["term"]: 0.0 for cs in coefficients.values() for c in cs if _block_contrast(c["term"], columns)}
    return coefficients, blocks


def _overall(models: dict[str, list[dict]], goals: list[dict], names: list[str], points: np.ndarray) -> np.ndarray:
    """Return the overall desirability D at coded settings of ``names``, a row each, on models with the levels held."""
    desirable = [_desirability_of(g) for g in goals]
    weights = [g["importance"] for g in goals]
    predicted = [_predict(models[g["response"]], names, points) for g in goals]
    each = [[individual_desirability(float(v), g) for v in p] for p, g in zip(predicted, desirable, strict=True)]
    return np.array([composite_desirability(list(d), weights) for d in zip(*each, strict=True)])


def _balanced_responses(
    aimed: list[dict], goals: list[dict], fits: dict[str, _FittedModel], point: dict[str, float]
) -> list[dict[str, Any]]:
    """Describe each response at the balanced settings: its goal, its prediction and intervals, its d and leverage."""
    out = []
    for r, goal in zip(aimed, goals, strict=True):
        fit = fits[r["name"]]
        predicted, confidence, prediction, leverage = fit.at(point)
        out.append(
            {
                "name": r["name"],
                "label": _words(r),
                "units": r.get("units", ""),
                **{key: value for key, value in goal.items() if key != "response"},
                "predicted": predicted,
                "confidence": confidence,
                "prediction": prediction,
                "d": float(individual_desirability(predicted, _desirability_of(goal))),
                "leverage": leverage,
                "max_leverage": fit.max_leverage,
                "extrapolating": leverage > fit.max_leverage * (1 + 1e-9) + 1e-12,
            }
        )
    return out


def _balanced_confirmation(
    runs: pd.DataFrame, spec: dict, aimed: list[dict], fits: dict[str, _FittedModel]
) -> list[dict[str, Any]]:
    """Judge the confirmation runs on the run sheet response by response, each against its own model.

    The groups are those of :func:`_confirmation`, by their settings; each lists every balanced
    response's verdict in ``responses``: its results' average against the prediction interval for the
    average of that many runs.
    """
    judged = {r["name"]: _confirmation(runs, _for_response(spec, r["name"]), fits[r["name"]]) for r in aimed}
    first = judged[aimed[0]["name"]]
    keep = ("done", "mean", "predicted", "interval", "inside")
    return [
        {
            "rows": group["rows"],
            "at": group["at"],
            "runs": group["runs"],
            "responses": [{"name": r["name"], **{k: judged[r["name"]][i][k] for k in keep}} for r in aimed],
        }
        for i, group in enumerate(first)
    ]


def _overlay(
    spec: dict, found: dict, goals: list[dict], region: DesignRegion | None, pair: list[str] | None = None
) -> dict[str, Any] | None:
    """Return the overlay of the acceptable ranges over two numeric factors, the others at the balanced settings.

    The two factors are those that move the responses' desirabilities most: each factor's main effects,
    summed over the responses, each over its acceptable range's width. Over a grid of their coded
    settings, each response's prediction (``z``) and the levels its acceptable boundary is at (``levels``:
    the low end to maximize, the high end to minimize, both for a target); ``acceptable``, 1 where every
    response has a desirability above 0; and ``runnable``, 1 where the limits on the settings allow the
    setting, or None without limits. ``at`` is the balanced settings, coded; ``ticks`` mark each axis
    with the factor's own settings; ``held`` lists the other factors at the balanced settings, in their
    own units or levels. None when the study has fewer than two numeric factors.
    """
    numeric = [f for f in spec["factors"] if not _categorical(f)]
    if len(numeric) < 2:  # an overlay is over two factors
        return None
    names = [f["name"] for f in numeric]
    size = dict.fromkeys(names, 0.0)
    for goal in goals:
        for c in found["models"][goal["response"]]:
            if c["term"] in size:
                size[c["term"]] += abs(c["coefficient"]) / (goal["high"] - goal["low"])
    pair = pair or sorted(names, key=lambda n: -size[n])[:2]
    axis = np.linspace(-1.0, 1.0, OVERLAY_POINTS)
    u, v = np.meshgrid(axis, axis)  # v down the rows, u across: z[row][column] as Plotly draws it
    points = np.tile(found["x"], (u.size, 1))
    points[:, names.index(pair[0])] = u.ravel()
    points[:, names.index(pair[1])] = v.ravel()
    acceptable = np.ones(u.size, dtype=bool)
    surfaces = []
    for goal in goals:
        z = _predict(found["models"][goal["response"]], names, points)
        inside, levels = _acceptable(goal, z)
        acceptable &= inside
        surfaces.append({"name": goal["response"], "z": _grid(z, u.shape), "levels": levels})
    runnable = None
    if region is not None:
        runnable = region.feasible(points[:, [names.index(n) for n in region.names]]).astype(int)
        runnable = runnable.reshape(u.shape).tolist()
    factors = {f["name"]: f for f in spec["factors"]}
    point = _full_point(spec, found["x"], found["levels"])
    return {
        "x": pair[0],
        "y": pair[1],
        "grid": axis.tolist(),
        "ticks": {name: _ticks(factors[name]) for name in pair},
        "responses": surfaces,
        "acceptable": acceptable.astype(int).reshape(u.shape).tolist(),
        "runnable": runnable,
        "at": [point[pair[0]], point[pair[1]]],
        "held": [
            {"name": f["name"], "value": _in_units(f, point[f["name"]])}
            for f in spec["factors"]
            if f["name"] not in pair
        ],
    }


def _acceptable(goal: dict, z: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Return where a response is acceptable, a desirability above 0, and the levels its acceptable boundary is at."""
    if goal["goal"] == "maximize":
        return z > goal["low"], [goal["low"]]
    if goal["goal"] == "minimize":
        return z < goal["high"], [goal["high"]]
    return (z > goal["low"]) & (z < goal["high"]), [goal["low"], goal["high"]]


def _in_units(factor: dict, coded: float) -> float | str:
    """Return a factor's coded setting in its own units, or a categorical factor's level."""
    if _categorical(factor):
        return _level_at(factor, coded)
    return (factor["low"] + factor["high"]) / 2 + coded * (factor["high"] - factor["low"]) / 2


def _grid(values: np.ndarray, shape: tuple[int, ...]) -> list[list[float]]:
    """Return a surface's values on its grid, rows of columns, each to six significant figures: enough to draw it."""
    return [[float(f"{v:.6g}") for v in row] for row in values.reshape(shape)]


def _balanced_blend(
    every_run: pd.DataFrame,
    whole: dict,
    aimed: list[dict],
    fits: dict[str, _FittedModel],
    goals: list[dict],
    shown: list[str] | None = None,
) -> dict:
    """Find the blend that balances the responses with a goal, by their overall desirability, on their Scheffé models.

    The search is :func:`balance`'s, over the region of blends (see :func:`_best_blend`): every
    response's model, fitted on the proportions, with its goal as a desirability. The reply is
    :func:`balance`'s, with each component's proportion in ``settings`` (see :func:`_blend_settings`)
    and the blend weighed out for the confirmation runs (see :func:`_weighed`). ``overlay`` is drawn
    over the triangle of three components (see :func:`_blend_overlay`), ``shown`` of four or more.
    """
    from process_improve.experiments import optimize_responses  # noqa: PLC0415 - loaded when the balance is asked for

    names = [f["name"] for f in whole["factors"]]
    models = {
        name: [{"term": c["term"], "coefficient": c["coefficient"]} for c in fit.out["coefficients"]]
        for name, fit in fits.items()
    }
    with _listening() as heard:
        found = optimize_responses(
            [{"response_name": name, "coefficients": model, "factor_names": names} for name, model in models.items()],
            goals=[_desirability_of(g) for g in goals],
            region=_blend_region(whole),
            significance_level=significance(),
        )["desirability"]
    _relay(heard)
    low, high = _bounds(whole)
    x = _on_bounds(found["optimal_coded"], names, low, high)
    confirm_at, rounding = _weighed(whole, x)
    return {
        **_balanced_at(aimed, goals, fits, dict(zip(names, x.tolist(), strict=True))),
        "settings": _blend_settings(whole, x, np.zeros(len(x)), 1.0),  # no way to move is said: no bound has a "beyond"
        "limits": _limits_on(
            whole, _blend_region(whole) if whole.get("constraints") else None, x, np.zeros(len(x)), 1.0
        ),
        "confirm_at": confirm_at,
        "rounding": rounding,
        "confirmation": _balanced_confirmation(every_run, whole, aimed, fits),
        "overlay": _blend_overlay(whole, models, goals, x, shown),
        "search": {"held": {}, "goals": goals, "formulas": {n: fit.formula for n, fit in fits.items()}},
    }


def _blend_overlay(
    spec: dict, models: dict[str, list[dict]], goals: list[dict], x: np.ndarray, shown: list[str] | None = None
) -> dict[str, Any] | None:
    """Return the overlay of the acceptable ranges over the triangle of three components (see :func:`_blend_picture`).

    It is :func:`_blend_picture`'s: the levels drawn on a response are those its acceptable boundary is at
    (as :func:`_acceptable` gives them), ``acceptable`` is 1 at a blend where every response has a
    desirability above 0, and ``at`` is the balanced blend.
    """
    by_name = {goal["response"]: goal for goal in goals}
    return _blend_picture(
        spec, {name: models[name] for name in by_name}, lambda name, z: _acceptable(by_name[name], z), x, shown
    )


def _blend_picture(
    spec: dict,
    models: dict[str, list[dict]],
    drawn_on: Callable[[str, np.ndarray], tuple[np.ndarray, list[float]]],
    x: np.ndarray | None,
    shown: list[str] | None = None,
) -> dict[str, Any] | None:
    """Return the responses over the triangle of three components, each with the levels drawn on it; None for more.

    Over the triangle's grid of blends (see :func:`_ternary_grid`), as ``a``, ``b`` and ``c``: each
    response's prediction (``z``), the ``levels`` drawn on it and where it crosses each (``lines``, see
    :func:`_crossings`); ``acceptable``, 1 at a blend the study's limits allow and every response accepts;
    and ``at``, the blend marked,
    None for none. ``drawn_on`` gives, for a response's name and its predictions over the grid, where it
    accepts a blend and the levels to draw.

    Of four components or more the picture is over three, ``shown`` (else the three with the largest fractions of
    ``x``), the others held at ``x``, as :func:`_sub_triangle` draws the fitted response; ``held`` and ``sum``
    say so. None then without a blend to hold them at, or when the held components leave the three nothing.
    """
    names = [f["name"] for f in spec["factors"]]
    placed = _picture_blends(spec, x, shown)
    if placed is None:
        return None
    blends, grid, places, three, held = placed
    # A blend the study's limits rule out is not acceptable, whatever the responses predict there.
    acceptable = _blend_region(spec).feasible(blends) if spec.get("constraints") else np.ones(len(grid), dtype=bool)
    surfaces = []
    for name, model in models.items():
        z = _predict(model, names, blends)
        inside, levels = drawn_on(name, z)
        acceptable &= inside
        surfaces.append(
            {
                "name": name,
                "z": [float(f"{v:.6g}") for v in z],
                "levels": levels,
                "lines": [_crossings(grid, places, z, level) for level in levels],
            }
        )
    at = [names.index(name) for name in three]
    return {
        "kind": "ternary",
        "components": three,
        "a": grid[:, 0].tolist(),
        "b": grid[:, 1].tolist(),
        "c": grid[:, 2].tolist(),
        "responses": surfaces,
        "acceptable": acceptable.astype(int).tolist(),
        "at": None if x is None else x[at].tolist(),
        **({"held": held, "sum": round(1.0 - sum(held.values()), 9)} if held else {}),
    }


def _picture_blends(
    spec: dict, x: np.ndarray | None, shown: list[str] | None
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[str], dict[str, float]] | None:
    """Return the blends a triangle is drawn over: in full, the three shown, their lattice places, and what is held.

    Of three components the blends are :func:`_ternary_grid`'s and nothing is held. Of four or more, the three
    ``shown`` (else the three with the largest fractions of ``x``) share what the others leave at ``x``; None
    without ``x``, or when they leave the three nothing.
    """
    names = [f["name"] for f in spec["factors"]]
    if len(names) == 3:
        grid, places = _ternary_grid(spec)
        return grid, grid, places, names, {}
    if x is None:
        return None
    three = shown or [names[i] for i in sorted(np.argsort(-x, kind="stable")[:3])]
    at = [names.index(name) for name in three]
    others = [i for i in range(len(names)) if i not in at]
    low, high = _bounds(spec)
    left = float(1.0 - x[others].sum())
    if left - low[at].sum() <= PROPORTION_TOLERANCE:
        return None
    grid, places = _lattice(low[at], high[at], left)
    blends = np.tile(x, (len(grid), 1))
    blends[:, at] = grid
    return blends, grid, places, three, {names[i]: round(float(x[i]), 9) for i in others}


def _crossings(
    grid: np.ndarray, places: list[tuple[int, int]], z: np.ndarray, level: float
) -> dict[str, list[float | None]]:
    """Return where a response crosses a level over the triangle's grid, as segments of line for a ternary plot.

    The grid's lattice splits the triangle into small triangles. One whose corners lie on both sides
    of the level holds a segment of the line, from where it crosses one side to where it crosses
    another, each found by straight-line interpolation along the side. The segments are listed end
    to end in ``a``, ``b`` and ``c``, each followed by None, so a plot draws them apart.
    """
    at = {place: k for k, place in enumerate(places)}
    ends: dict[str, list[float | None]] = {"a": [], "b": [], "c": []}
    for i, j in places:
        for corners in (((i, j), (i + 1, j), (i, j + 1)), ((i + 1, j), (i, j + 1), (i + 1, j + 1))):
            if not all(c in at for c in corners):  # a corner past the triangle, or outside the bounds
                continue
            k = [at[c] for c in corners]
            v = z[k] - level
            crossed = [
                grid[k[p]] + v[p] / (v[p] - v[q]) * (grid[k[q]] - grid[k[p]])
                for p, q in ((0, 1), (1, 2), (2, 0))
                if (v[p] >= 0) != (v[q] >= 0)
            ]
            if len(crossed) == 2:  # a straight line crosses two sides of a triangle, or none
                for point in crossed:
                    for axis, value in zip("abc", point, strict=True):
                        ends[axis].append(round(float(value), 6))
                for axis in "abc":
                    ends[axis].append(None)
    return ends


# --------------------------------------------------------------------------- what if: the models at any settings
def predictors(request: dict) -> dict:
    """Return each response's fitted model as numbers, so the page predicts at any settings without asking again.

    Each response with results is fitted with its own model (``models``, by its column; the design's
    without one) as Learn fits it (:func:`_fitted`). Its reply holds the formula fitted, for the code
    the page shows, and what :meth:`_FittedModel.at` needs: each term as the columns it multiplies
    (``I(T ** 2)`` as ``T`` twice), the coefficients, ``(X'X)^-1``, the residual mean square, the
    t value of the intervals at the study's level and the t values of :func:`predicted_runs` equally likely runs
    (all None without residual degrees of freedom), and the largest leverage of the runs fitted. The page
    (``predictAt`` and ``runsAt`` in ``web/best.js``) then gives the prediction, its intervals, its
    leverage and the runs a reader might get as the reader moves a setting, at once. A block
    contrast is 0 in the average block, where the page predicts, so its term, its coefficient and
    its row and column of ``(X'X)^-1`` are left out: they add nothing there.

    ``factors`` says how a setting becomes the columns, the same for every response: a numeric
    factor is coded from its range, and a categorical factor's level is the columns
    :func:`_held_columns` writes for it, its contrasts and its indicators. A response without
    results is ``waiting``; one whose model cannot be fitted has its ``error``.

    A mixture says ``mixture``, and each response is fitted as its analysis fits it (:func:`_blend_fit`).
    A component's column is its proportion as it is (``kind`` ``component``, with its bounds), and a
    process variable's is its setting coded from its range, as a numeric factor's.
    """
    whole = _checked_spec(request.get("spec") or {})
    raw_models = request.get("models") or {}
    if not isinstance(raw_models, dict):
        raise ValueError("The page sent models for the responses this page did not write.")  # noqa: TRY004
    if _mixture(whole):
        return _blend_predictors(request, whole, raw_models)
    every_run, whole = _on_model_scale(_runs_frame(request, whole), whole)
    design = _design_runs(every_run)
    names = [f["name"] for f in whole["factors"]]
    categorical = _categorical_names(whole)
    transforms = whole.get("analysis_transforms") or {}
    responses = []
    for r in _responses(whole):
        # a transformed response is fitted on its model's scale; the page puts each prediction back (putBack)
        words = {
            "name": r["name"],
            "label": _words(r),
            "units": r.get("units") or "",
            **({"transform": transforms[r["name"]]} if r["name"] in transforms else {}),
        }
        if pd.to_numeric(design[r["name"]], errors="coerce").dropna().empty:
            responses.append(words | {"waiting": True})
            continue
        spec = _for_response(whole, r["name"])
        try:
            model = _checked_model(raw_models.get(r["name"]) or spec["model"], names, categorical)
            responses.append(words | _predictor(_fitted(design, spec, model)))
        except ValueError as exc:
            responses.append(words | {"error": str(exc)})
    return {"mixture": False, "factors": [_coding(f, whole) for f in whole["factors"]], "responses": responses}


def _blend_predictors(request: dict, whole: dict, raw_models: dict) -> dict:
    """Return each response of a mixture fitted as :func:`predictors` fits it, and how a blend becomes the columns."""
    design = _design_runs(_runs_frame(request, whole))
    responses = []
    for r in _responses(whole):
        words = {"name": r["name"], "label": _words(r), "units": r.get("units") or ""}
        if pd.to_numeric(design[r["name"]], errors="coerce").dropna().empty:
            responses.append(words | {"waiting": True})
            continue
        spec = _for_response(whole, r["name"])
        try:
            model = _mixture_model(raw_models.get(r["name"]) or spec["model"], spec)
            responses.append(words | _predictor(_blend_fit(design, spec, model)))
        except ValueError as exc:
            responses.append(words | {"error": str(exc)})
    factors = [
        {"name": f["name"], "kind": "numeric" if f.get("process") else "component", "low": f["low"], "high": f["high"]}
        for f in whole["factors"]
    ]
    return {"mixture": True, "factors": factors, "responses": responses}


def _predictor(fitted: _FittedModel) -> dict[str, Any]:
    """Return a fit as the page predicts from it: its terms but the block contrasts, as numbers."""
    kept = [i for i, term in enumerate(fitted.terms) if not _block_contrast(term, fitted.names)]
    return {
        "formula": fitted.formula,
        "terms": [list(_parts(fitted.terms[i])) for i in kept],
        "coefficients": [float(fitted.beta[i]) for i in kept],
        "inverse": fitted.inverse[np.ix_(kept, kept)].tolist(),
        "mse": fitted.mse,
        "t": fitted.t,
        "run_quantiles": fitted.run_quantiles,
        "df": fitted.df,
        "level": confidence_level(),
        "max_leverage": fitted.max_leverage,
    }


def _coding(factor: dict, spec: dict) -> dict[str, Any]:
    """Say how a factor's setting becomes the columns the models are fitted on.

    A numeric factor's column is its setting coded from its range, as :func:`_coded_column` codes it.
    A categorical factor's level, coded as the library codes it (-1 for its first, +1 for its last),
    is the columns :func:`_held_columns` writes: its own coded column, or its contrasts, and its
    indicators.
    """
    if not _categorical(factor):
        return {"name": factor["name"], "kind": "numeric", "low": factor["low"], "high": factor["high"]}
    levels = _levels_of(factor)
    codes = np.linspace(-1.0, 1.0, len(levels))
    columns = [_held_columns({factor["name"]: float(code)}, spec) for code in codes]
    return {"name": factor["name"], "kind": "categorical", "levels": levels, "columns": columns}


def functional(request: dict) -> dict:
    """Fit a study's curves, and return the fit as numbers the page predicts whole curves from, with their bands.

    Each run's curve (``curves``: a list per run of one value per point of the study's ``curve``, a blank
    where it was not read, or null for a run not measured yet) is reduced by functional PCA, and each kept
    score modeled against the factors with :func:`~process_improve.experiments.analyze_functional_experiment`.
    The runs are coded and the model made estimable as Learn fits a response (:func:`_fit_estimable`), so a
    curve is predicted from the same columns as the what-if panel predicts a response from (``factors``, as
    :func:`predictors` sends them), and a curve is predicted for the average block.

    The curve at settings whose model row is ``x`` is ``mean + x @ map``; ``replicates`` hold the same for
    each wild-bootstrap replicate, 1,000 at the 0.01 level and else 200 (:func:`curve_replicates`;
    :meth:`~process_improve.experiments.FunctionalFit.curve_maps`), which the page turns into bands
    (``curveAt`` in ``web/best.js``) as :meth:`~process_improve.experiments.FunctionalFit.predict` does,
    with ``t`` and ``critical``, the multiples of the two bands. Runs made in whole plots keep them, so the
    multiples rest on the few degrees of freedom between the plots. A curve read
    at more than :data:`CURVE_DRAWN` points is drawn at that many, evenly spaced (``points``).

    ``target``, one value per point or a blank, asks for the settings whose predicted curve comes closest
    to it (:meth:`~process_improve.experiments.FunctionalFit.match_target`), a categorical factor held at
    its level in ``held``. shortcut: the search ignores the limits on the settings; keep to them there
    once a study with both limits and curves needs it.
    """
    plotly = _installed("plotly")
    from scipy import stats  # noqa: PLC0415 - scipy is loaded with the library

    spec = _checked_spec(request.get("spec") or {})
    if spec.get("curve") is None:
        raise ValueError("This study measures no curve: describe the curve each run gives, then paste the curves.")
    if _mixture(spec):
        raise ValueError("A mixture's curves are not analyzed on this page yet.")
    grid = np.asarray(spec["curve"]["argument"]["values"])
    runs = _runs_frame(request, spec)
    sent = _curves_sent(request.get("curves"), len(runs), grid.size)
    design = _design_runs(runs.assign(**{CURVE_ROW: np.arange(len(runs))}))
    values = sent[design[CURVE_ROW].to_numpy()]
    done = np.isfinite(values).any(axis=1)  # a run with no point read has no curve yet
    names = [f["name"] for f in spec["factors"]]
    categorical = _categorical_names(spec)
    model, columns = _fitted_model(_checked_model(request.get("model") or spec["model"], names, categorical), spec)
    coded = _design_frame(design, spec, columns)[done].reset_index(drop=True)
    curves = pd.DataFrame(values[done], columns=grid)
    plots = {PLOT_FRAME[WHOLE_PLOT]: design[WHOLE_PLOT].to_numpy()[done]} if WHOLE_PLOT in design else {}
    with _listening():
        # which terms the runs can estimate depends on the runs alone, so any one number per run decides it
        stand_in = pd.Series(np.nanmean(values[done], axis=1), name="curve")
        fit = _fit_estimable(coded, stand_in, model, columns, categorical)
        result = doe.analyze_functional_experiment(
            coded.assign(**plots), curves, model=fit["formula"], significance_level=significance()
        )
        drawn = grid if grid.size <= CURVE_DRAWN else np.linspace(grid[0], grid[-1], CURVE_DRAWN)
        maps = result.curve_maps(grid=drawn, n_bootstrap=curve_replicates(), random_state=0)
    kept = [i for i, term in enumerate(maps["terms"]) if not _block_contrast(term, columns)]
    t = float(stats.t.ppf(0.5 + confidence_level() / 2, max(maps["df_residual"], 1)))
    reply = {
        "points": drawn,
        "runs": len(curves),
        "factors": [_coding(f, spec) for f in spec["factors"]],
        "formula": result.formula,
        "terms": [list(_parts(maps["terms"][i])) for i in kept],
        "mean": _figures(maps["mean"]),
        "map": _figures(maps["map"][kept]),
        "replicates": [
            {"mean": _figures(mean), "map": _figures(linear[kept])}
            for mean, linear in zip(maps["replicate_means"], maps["replicate_maps"], strict=True)
        ],
        "t": t,
        "critical": max(t, float(np.quantile(maps["largest_departures"], confidence_level()))),
        "level": confidence_level(),
        "components": [
            {"name": str(name), "variance": float(row["variance_ratio"]), "kept": bool(row["kept"])}
            for name, row in result.components.iterrows()
        ],
        # Whether the runs leave noise is asked of the curves, not of the average the terms were found with.
        "notes": [note for note in fit["notes"] if note != fit["out"]["no_noise"]]
        + ([CURVES_IN_CROSSED_PLOTS] if PLOT_ROW in design else []),
        "plotly_js": plotly.offline.get_plotlyjs_version(),
    }
    if request.get("target") is not None:
        reply["match"] = _matched(result, request, spec, grid.size)
    return reply


def _curves_sent(raw: object, n_runs: int, n_points: int) -> np.ndarray:
    """Return the runs' curves as an array, a row per run and a column per point; NaN where nothing was read."""
    if not isinstance(raw, list) or len(raw) != n_runs:
        raise ValueError(f"{len(raw) if isinstance(raw, list) else 0} curves were sent for {n_runs} runs.")
    rows = np.full((n_runs, n_points), np.nan)
    for i, curve in enumerate(raw):
        if curve is None:
            continue
        if not isinstance(curve, list) or len(curve) != n_points or any(isinstance(v, bool) for v in curve):
            raise ValueError(f"Each run's curve holds {n_points} values, one per point along it, or blanks.")
        rows[i] = [np.nan if (number := _number(v)) is None else number for v in curve]
    return rows


def _figures(values: np.ndarray) -> list:
    """Return an array as nested lists of numbers, each to :data:`CURVE_FIGURES` significant figures.

    Each is an integer over a power of ten (or times one), so it is the double nearest that decimal, which
    JSON then writes in its few digits.
    """
    array = np.asarray(values, dtype=float)
    size = np.floor(np.log10(np.abs(array), out=np.zeros_like(array), where=array != 0))
    places = CURVE_FIGURES - 1 - size
    up = 10.0 ** np.maximum(places, 0)
    down = 10.0 ** np.maximum(-places, 0)
    return (np.round(array * up / down) * down / up).tolist()


def _matched(result: Any, request: dict, spec: dict, n_points: int) -> dict[str, Any]:  # noqa: ANN401 - a FunctionalFit
    """Return the settings, in the factors' own units or levels, whose predicted curve comes closest to the target.

    The search runs over the coded columns the model names; a categorical factor is held at its level.
    """
    target = _curves_sent([request["target"]], 1, n_points)[0]
    if not np.isfinite(target).any():
        raise ValueError("Enter the target curve: at least one value along it.")
    held_levels = request.get("held") or {}
    if not isinstance(held_levels, dict):
        raise ValueError("The page sent settings this page did not write.")  # noqa: TRY004 - a refusal, like the rest
    bounds: dict[str, float] = {}
    for f in spec["factors"]:
        if _categorical(f):
            levels = _levels_of(f)
            level = held_levels.get(f["name"], levels[0])
            if level not in levels:
                raise ValueError(f"{f['name']} at {level} is none of its levels, {_listed(levels)}.")
            code = float(np.linspace(-1.0, 1.0, len(levels))[levels.index(level)])
            named = _held_columns({f["name"]: code}, spec).items()
            bounds |= {c: v for c, v in named if re.search(rf"\b{re.escape(c)}\b", result.formula)}
    found = result.match_target(target, bounds=bounds or None, n_starts=CURVE_STARTS, random_state=0)
    settings = {}
    for f in spec["factors"]:
        if _categorical(f):
            settings[f["name"]] = held_levels.get(f["name"], _levels_of(f)[0])
        elif f["name"] in found["settings"]:
            settings[f["name"]] = f["low"] + (float(found["settings"][f["name"]]) + 1) / 2 * (f["high"] - f["low"])
    return {"settings": settings, "distance": found["distance"]}


def outside_limits(request: dict) -> dict:
    """Name the limits on the settings that some settings break, each by its place in the study's list.

    ``settings`` holds each numeric factor's setting, a number in its own units inside its range, and
    each categorical factor's level where the page has one. Each limit is judged alone, as the library
    judges a point (:meth:`~process_improve.experiments.DesignRegion.feasible`); a limit for some levels
    is broken only at those levels.
    """
    spec = _checked_spec(request.get("spec") or {})
    settings = request.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("The page sent settings this page did not write.")  # noqa: TRY004
    factors = _factors(spec)
    numeric = [f for f in spec["factors"] if not _categorical(f)]
    # A blend is judged in the proportions themselves: a mixture region takes them uncoded, summing to 1.
    blend = any(f.type == "mixture" for f in factors)
    x = np.array(
        [
            [
                _setting_of(f, settings) if blend else _coded_value(_factor_of(f), _setting_of(f, settings))
                for f in numeric
            ]
        ]
    )
    labels = {f["name"]: str(settings[f["name"]]) for f in spec["factors"] if _categorical(f) and f["name"] in settings}
    ranges = [f for f in factors if f.type != "categorical"]
    broken = []
    for i, limit in enumerate(spec.get("constraints") or []):
        parts = _for_levels(limit["expression"], factors)
        if parts is not None and any(labels.get(name) != level for name, level in parts[0].items()):
            continue  # a limit for other levels
        holds = limit["expression"] if parts is None else parts[1]
        if holds is None or not bool(DesignRegion(ranges, [holds]).feasible(x)[0]):
            broken.append({"index": i, "expression": limit["expression"]})
    return {"broken": broken}


def _setting_of(factor: dict, settings: dict) -> float:
    """Return a numeric factor's setting as sent, refusing one that is no number or lies outside its range."""
    value = _number(settings.get(factor["name"]))
    if value is None or not min(factor["low"], factor["high"]) <= value <= max(factor["low"], factor["high"]):
        raise ValueError(f"Set {factor['name']} to a number from {factor['low']:g} to {factor['high']:g}.")
    return value


# --------------------------------------------------------------------------- runs added to a study
#: The ways Learn offers to add runs to a study, in the order it lists them, each the library's
#: ``augment_design`` with the augmentation it names:
#:
#: - ``foldover``: every run of a two-level design again with each setting switched to its other end, which
#:   separates every main effect from the two-factor interactions it is aliased with;
#: - ``axial``: runs on the faces of the ranges and at the center, which turn a two-level design that fits the
#:   interactions into a face-centered central composite design that fits the full quadratic model;
#: - ``center``: runs at the center of the ranges, to test for curvature and estimate the noise;
#: - ``optimal``: runs chosen for the model the study aims to learn (D-optimal), the runs made so far kept;
#: - ``replicate``: every run again, to estimate the noise from the repeats.
#:
#: ``blocked`` says whether the runs added are a block of their own. Runs made later can sit at a shifted level,
#: and a block keeps that shift out of the effects. Center runs are never a block of their own: the shift between
#: the blocks would then be the curvature they are added to test. ``name`` names the runs in a sentence.
EXTENSIONS: dict[str, dict[str, Any]] = {
    "foldover": {"augmentation": "foldover", "blocked": True, "name": "The runs of a fold-over"},
    "axial": {"augmentation": "upgrade_to_rsm", "blocked": True, "name": "Axial runs"},
    "center": {"augmentation": "add_center_points", "blocked": False, "name": "Center runs"},
    "optimal": {"augmentation": "add_runs_optimal", "blocked": True, "name": "Runs chosen for the model"},
    "replicate": {"augmentation": "replicate", "blocked": True, "name": "The runs made again"},
}

#: What each run a move adds is for, by the move's kind. An axial move's runs are of two sorts: see _run_reasons.
RUN_REASONS = {
    "foldover": "A run made before, with every setting switched to its other end.",
    "center": "At the center of the ranges: it shows curvature, and how much runs differ.",
    "optimal": "Chosen for the model: with the runs before, it lets every term be estimated.",
    "replicate": "A run made before, made again: the two show how much runs differ.",
}


def _run_reasons(kind: str, new: np.ndarray, factors: list[dict]) -> list[str]:
    """Say what each run a move adds is for: a sentence a run, in the runs' order, for the page to list them by.

    ``new`` holds the runs, coded, a row each. An axial run is named by the factor it moves to an end of its
    range; a run at the center, among axial runs, ties them to the runs made before.
    """
    if kind != "axial":
        return [RUN_REASONS[kind]] * len(new)
    reasons = []
    for row in new:
        moved = [j for j, value in enumerate(row) if abs(value) > ALIAS_TOLERANCE]
        if not moved:
            reasons.append("At the center: it ties these runs to the runs made before.")
            continue
        name = factors[moved[0]]["name"]
        end = "high" if row[moved[0]] > 0 else "low"
        reasons.append(f"{name} at its {end} end, the others at their center: it shows how {name} curves.")
    return reasons


#: How many center runs Learn adds to a design that has none: the library's own number.
EXTRA_CENTER_RUNS = 3

#: What center runs made after the first runs cannot tell: they are no block of their own (:data:`EXTENSIONS`), so the
#: fit takes a shift of the process since then for curvature.
CENTER_SHIFT = (
    "If they are made on another day than the runs before, a shift of the process since then looks the same as "
    "curvature: make one or two of the runs before again beside them, and see whether their results have moved too."
)

#: The option that marks a study Learn added runs to: runs as given, made by the page in random order within each set,
#: rather than handed over in an order of their own.
GROWN = "grown"

#: The fewest runs a model should leave to estimate the noise, as Design marks a design's spare runs (logic.js's
#: SPARE_FOR_NOISE). With fewer, Learn offers to make every run again.
SPARE_FOR_NOISE = 3

#: Each model in the words a sentence names it with, as "the full quadratic model".
MODEL_WORDS = {
    "main_effects": "main effects",
    "interactions": "main effects and two-factor interactions",
    MAIN_QUADRATIC: "main effects and squares",
    "quadratic": "full quadratic",
}


def next_runs(request: dict) -> dict:
    """Say what the results call for next, and list the ways Learn offers to add runs to the study.

    The study is the page's run sheet (``spec``, ``columns`` and ``rows``), with its results as the
    analysis takes them (``responses``, ``more_responses`` and ``response``); its confirmation runs
    are no runs of the design, and are left out of the offers. ``recommendation`` is what the
    results call for (see :func:`_recommended`), or None, with ``waiting`` saying why when there is
    a reason the reader can act on. Each offer is one of :data:`EXTENSIONS`, in that order, and
    only where it applies: ``kind``, its ``label`` for the button, the ``runs`` it adds, ``why`` in a
    sentence or two, ``model``, what the grown design is analyzed with, and ``blocked``.
    ``added`` holds the runs themselves before they are made, each factor's setting by its name, and
    ``reasons`` what each is for, so the page can show a move's runs and its price before a reader pays it.
    An extension whose runs would break a limit on the settings is not offered, and ``notes`` says so.
    A mixture is offered nothing: its runs are blends, which these extensions do not make.
    """
    spec, _, design = _study_runs(request)
    nothing = {"offers": [], "recommendation": None, "waiting": None, "failed_limit": None}
    if _mixture(spec):
        return nothing | {"notes": [MIXTURE_EXTENSIONS]}
    if (spec.get("options") or {}).get("hard_to_change"):
        return nothing | {"notes": [WHOLE_PLOT_EXTENSIONS]}
    recommendation, waiting = _recommended(request, spec)
    offers, notes = [], []
    for kind in EXTENSIONS if design is not None else ():
        made = _extension(spec, design, kind)
        if made is None:
            continue
        if not _runnable(spec, made["new"]):
            name = EXTENSIONS[kind]["name"]
            notes.append(f"{name} would fall outside your limits on the settings, so [Learn] does not offer them.")
            continue
        shown = {key: made[key] for key in ("kind", "label", "why", "model", "blocked")}
        runs = [{f["name"]: _setting(f, row[j]) for j, f in enumerate(spec["factors"])} for row in made["new"]]
        reasons = _run_reasons(kind, made["new"], spec["factors"])
        offers.append(shown | {"runs": len(runs), "added": runs, "reasons": reasons})
    reply = {"offers": offers, "notes": notes, "recommendation": recommendation, "waiting": waiting}
    return reply | {"failed_limit": _failed_limit(request, spec)}


def _failed_limit(request: dict, spec: dict) -> dict[str, Any] | None:
    """Propose the straight limit that rules out the runs that failed and keeps the runs that gave a result.

    A run fails where the process cannot be run there: the product chars, a pressure trips. The
    runs that gave a result are settings that can be run, so the cut between the two in the
    numeric factors (see :func:`~process_improve.experiments.separating_constraint`) is the limit
    the failures suggest. ``runs`` holds the run order of the runs that failed. The proposal is
    the limit's ``expression``, the fraction of the ranges it ``removed``, and ``constraints``,
    the study's limits with it added as the study stores them; or ``problem``, why none is
    proposed. None when no run failed, none gave a result, the limits already rule out every run
    that failed, or the study has no numeric factor.
    """
    runs = _runs_frame(request, spec)
    runs = runs[~(_confirming(runs) | _on_path(runs))].reset_index(drop=True)
    failed = _failed(runs)
    measured = [r["name"] for r in _responses(spec) if r["name"] in runs.columns]
    # A run set aside was made: the page holds its result back from the fit, not from the runs that can be run.
    aside = runs[RUN_ORDER].isin(request.get("set_aside") or []) if RUN_ORDER in runs else False
    done = (runs[measured].notna().any(axis=1) | aside) & ~failed
    factors = _factors(spec)
    numeric = [f for f in factors if f.type != "categorical"]
    if not failed.any() or not done.any() or not numeric:
        return None
    # A run the study's limits rule out already needs no new one, as once the reader adds the one proposed.
    failed[failed] = _within_limits(spec, _coded(runs[failed], spec["factors"]).to_numpy(dtype=float))
    if not failed.any():
        return None
    order = runs.loc[failed, RUN_ORDER].astype(int).tolist() if RUN_ORDER in runs else []
    limits = spec.get("constraints") or []
    if len(limits) >= MAX_CONSTRAINTS:
        return {"runs": order, "problem": f"A study can have at most {MAX_CONSTRAINTS} limits on its settings."}
    actual = runs[[f.name for f in numeric]].to_numpy(dtype=float)
    used = actual[(failed | done).to_numpy()]
    # A run past the ranges (a star run, a run that left the plan) is cut on ranges that reach it.
    reach = [
        f.model_copy(update={"low": min(f.low, low), "high": max(f.high, high)})
        for f, low, high in zip(numeric, used.min(axis=0), used.max(axis=0), strict=True)
    ]
    try:
        constraint = separating_constraint(reach, actual[failed.to_numpy()], actual[done.to_numpy()])
    except NotSeparableError:
        return {
            "runs": order,
            "problem": (
                "No straight limit rules out the runs that failed and keeps the runs that gave a result: a run that "
                "failed lies between runs that did not, or at their settings. Type a limit in [Plan]."
            ),
        }
    except ValueError:  # a run that failed with a setting left blank, say
        return {"runs": order, "problem": "No limit can be written for these runs here. Type a limit in [Plan]."}
    named = f"Run {order[0]}" if len(order) == 1 else f"Runs {', '.join(map(str, order))}" if order else "Runs"
    note = f"{named} failed"[:NOTE_LENGTH]
    added = [*limits, {"expression": constraint.expression, "note": note}]
    return {
        "runs": order,
        "expression": constraint.expression,
        "removed": 1.0 - DesignRegion(numeric, [constraint.expression]).volume_fraction(),
        "constraints": _checked_constraints(added, factors),
    }


#: The option marking a study started with its ranges widened because nothing stood out in the study before it:
#: if nothing stands out again, the next step stops rather than widen them a second time.
WIDENED = "widened"

#: What the next step says while a run of the design, or a confirmation run, has no result yet.
RESULTS_FIRST = "Once every run has its result, the results say what to run next."

#: The steps whose runs Learn adds to the run sheet, as ``add_runs`` adds the runs of an extension.
ADDED_STEPS = (
    "add_center_points",
    "replicate",
    "de_alias",
    "augment_to_rsm",
    "add_runs_for_model",
    "add_runs_by_expected_improvement",
)

#: The kind ``add_runs`` takes for the runs the results call for: :func:`_recommended`'s step, made again from the
#: same request, which gives the same runs.
RECOMMENDED = "recommended"
#: What a study's note says of those runs, before the headline of the step that called for them.
RECOMMENDED_SAID = "are the runs the results called for. "


def _recommended_runs(request: dict, whole: dict, design: pd.DataFrame) -> dict[str, Any] | None:
    """Make the runs the results call for, as :func:`_extension` makes an extension's; None when they call for none.

    They are a block of their own, a later round of the study, except center runs, whose block
    would be the curvature they are added to test.
    """
    found = _next_step(request, whole)
    if not isinstance(found, dict) or found["action"] not in ADDED_STEPS:
        return None
    kinds = ["categorical" if _categorical(f) else "numeric" for f in whole["factors"]]
    new = _coded(pd.DataFrame(found["runs"]), whole["factors"]).to_numpy(dtype=float)
    before = _coded(design, whole["factors"]).to_numpy(dtype=float)
    headline = found["headline"].replace("{", "{{").replace("}", "}}")
    centers = found["action"] == "add_center_points"
    return {
        "kind": RECOMMENDED,
        "new": new,
        "label": f"Add these {len(new)} runs",
        "why": found["headline"],
        "said": f"Runs {{first}} to {{last}} {RECOMMENDED_SAID}{headline}" + (f" {CENTER_SHIFT}" if centers else ""),
        "model": _grown_model(whole, np.vstack([before, new]), kinds),
        "blocked": not centers,
    }


def _recommended(request: dict, whole: dict) -> tuple[dict[str, Any] | None, str | None]:
    """Return what the results call for next, as the page shows it, and why there is nothing to show instead.

    The decision is :func:`~process_improve.experiments.next_step.recommend_next_step`'s, for the
    response the page analyzes, toward its goal, from every run of the design that has a result.
    The latest :data:`CONFIRMATION_RUNS` confirmation runs are judged as confirmation runs; any
    made before them missed (else the study would have stopped) and are runs of the study, in its
    latest block. A study whose runs are in blocks has a shift fitted for each.

    The reply holds the step (``action``, ``headline``, ``reasons``, ``after``, ``n_runs``), the
    model it read (``judged_by``, ``active``), and how the page carries it out: ``does`` is
    ``confirm`` (confirmation runs at ``settings``, rounded for the plant), ``runs`` (``add_runs``
    with the kind ``recommended``), ``study`` (a new study with the ``ranges`` given) or None.
    ``outside_limits`` says the runs would break a limit on the settings, so the page offers none.
    A move along the path also holds ``path``: its runs in the path's order, each its ``settings``
    in the factors' own units and what the model ``predicted`` there, for the page to add to the
    run sheet; None when a run of the path would break a limit on the settings.
    Nothing is shown for a goal of learning, a mixture, or before the results are sent.
    """
    found = _next_step(request, whole)
    if found is None or isinstance(found, str):
        return None, found
    return _shown_step(_for_response(whole, request.get("response")), found), None


def _next_step(request: dict, whole: dict) -> dict[str, Any] | str | None:
    """Return recommend_next_step's reply for the run sheet, or why it has none: a sentence for the page, or None.

    None is for a study the step does not apply to: a goal of learning, a target not yet typed, a
    mixture, or a request that sends no results. A study of more than :data:`MAX_INTERACTION_FACTORS` factors
    is judged on its main effects, as Learn fits them: judging every term its runs can test, the step would
    write a formula of hundreds of interactions, deeper than Python's recursion limit lets patsy read. A
    study of more than :data:`MAX_NEXT_STEP_FACTORS` factors has no step worked out, and the sentence says why.
    """
    spec = _for_response(whole, request.get("response"))
    info = spec.get("response_info") or {}
    goal, target = info.get("goal", "learn"), info.get("target")
    sent = request.get("responses") is not None or bool(request.get("more_responses"))
    if goal not in AIMED or (goal == "target" and target is None) or _mixture(spec) or not sent:
        return None
    if (k := len(spec["factors"])) > MAX_NEXT_STEP_FACTORS:
        return (
            f"Past {MAX_NEXT_STEP_FACTORS} factors, the page does not work out what to run next: it weighs runs for "
            f"every factor whose effect stands out, and with {k} factors that can take minutes here. The factors whose "
            "effects stand out are the ones to study next."
        )
    try:
        from process_improve.experiments.next_step import recommend_next_step  # noqa: PLC0415 - not in older releases
    except ImportError as missing:
        if _lacking(missing):
            raise  # not an older release: the worker installs the package, and calls again
        return "This version of process-improve cannot say what the results call for yet."
    response = spec["response"]
    # A transformed response's step is judged on its model's scale, as the analysis fits it, its target there too.
    runs, scaled = _on_model_scale(_runs_frame(request, whole), whole)
    target = (_for_response(scaled, request.get("response")).get("response_info") or {}).get("target")
    runs = runs.loc[~_failed(runs)]  # a failed run has no result to wait for: the step is judged without it
    confirming = _confirming(runs)
    # The runs on the path are of neither kind: the step is judged without them, made or not.
    design = runs.loc[~confirming & ~_on_path(runs)].drop(columns=[CONFIRMATION], errors="ignore")
    confirmations = runs.loc[confirming]
    if "Run order" in runs.columns:
        confirmations = confirmations.sort_values("Run order", kind="stable")
    if design[response].isna().any() or confirmations[response].isna().any():
        return RESULTS_FIRST
    latest = confirmations.iloc[-CONFIRMATION_RUNS:]
    earlier = confirmations.iloc[: len(confirmations) - len(latest)]
    block = BLOCK if BLOCK in design.columns and len(set(design[BLOCK].dropna())) > 1 else None
    if block is not None and len(earlier):
        earlier = earlier.assign(**{BLOCK: design[BLOCK].dropna().iloc[-1]})  # made after every run of the design
    history = ["widen_ranges"] if spec.get("options", {}).get(WIDENED) else []
    history += ["confirm"] * math.ceil(len(confirmations) / CONFIRMATION_RUNS)
    factors = _factors(whole)
    mains = [f.name for f in factors] if len(factors) > MAX_INTERACTION_FACTORS else None
    try:
        with _listening() as heard:
            found = recommend_next_step(
                factors,
                pd.concat([design, earlier.drop(columns=[CONFIRMATION], errors="ignore")], ignore_index=True),
                response,
                goal=goal,  # type: ignore[arg-type]
                target=target,  # type: ignore[arg-type]
                confirmation_runs=latest if len(latest) else None,
                n_confirmation_runs=CONFIRMATION_RUNS,
                history=history,
                block=block,
                model_terms=mains,
                alpha=significance(),
            )
        _relay(heard)
    except ValueError as exc:
        return f"The results cannot say what to run next: {exc}"
    if (transform := _transform_of(spec)) is not None:  # the step's numbers are on the model's scale: say which
        words = _scale_words(_response_words(spec)[0], transform)
        found = {**found, "reasons": [NEXT_STEP_SCALE.format(scale=words), *found["reasons"]]}
    return _noise_asked(found, design, spec, request.get("model") or spec["model"])


#: What the next step says of results with no noise to judge by, after why there is none.
NO_NOISE_NEXT = (
    "{why}, so these runs leave no noise to judge by, and the results cannot say what to run next. "
    'Make some of the runs again, with "Add a run you made at other settings" in [Run], and type every digit that was '
    "read."
)


def _noise_asked(found: dict[str, Any], design: pd.DataFrame, spec: dict, model: object) -> dict[str, Any] | str:
    """Return a step of recommend_next_step, or why there is none where a noise it speaks of is rounding.

    It judges the terms by the noise of one model, and works the prediction's interval from the fit of another, the
    terms it kept. Each is asked, and so is the ``model`` that Learn shows, so that the two never say opposite things of
    one study.
    """
    kept = [model, {"terms": [list(_parts(term)) for term in found["model"]["terms"]]}]
    results = design[spec["response"]]
    if np.ptp(results) == 0:
        return NO_NOISE_NEXT.format(why="Every result is the same")
    for terms in (_fits_every_result(design, spec, one) for one in kept):
        if terms:
            listed = _listed([_level_words(_pretty(term), spec) for term in terms])
            with_terms = f"with the term{'s' if len(terms) > 1 else ''} {listed}"
            return NO_NOISE_NEXT.format(why=f"A model of these runs fits every result exactly, {with_terms}")
    if _rounding(found["evidence"]["noise_sd"], results):  # of repeated runs that agree, or of effects that are zero
        return NO_NOISE_NEXT.format(why="The noise these results are judged by comes out as zero")
    return found


def _fits_every_result(design: pd.DataFrame, spec: dict, model: Any) -> list[str]:  # noqa: ANN401 - as _checked_model
    """Return the terms of a model that fits every result of the design exactly, by its own fit; none where it does not.

    One that cannot be fitted does not.
    """
    names = [f["name"] for f in spec["factors"]]
    try:
        fitted = _fitted(design, spec, _checked_model(model, names, _categorical_names(spec)))
    except ValueError:
        return []
    return _fitted_terms(fitted.out, fitted.names) if fitted.out["no_noise"] else []


def _shown_step(spec: dict, found: dict[str, Any]) -> dict[str, Any]:
    """Return a step of recommend_next_step as the page shows it, with how the page carries it out."""
    action = found["action"]
    shown: dict[str, Any] = {key: found[key] for key in ("action", "headline", "reasons", "after", "n_runs")} | {
        "response": spec["response"],
        "judged_by": found["model"]["judged_by"],
        "active": found["evidence"]["active_terms"],
        "does": None,
        "label": None,
        "settings": None,
        "ranges": None,
        "path": None,
        "path_stopped": False,
        "outside_limits": False,
    }
    if action == "confirm":
        settings = _practical(spec, found["evidence"]["optimum"]["coded"], _spec_region(spec))
        coded = np.array(
            [
                [
                    _coded_value(_factor_of(f), settings[f["name"]]) if not _categorical(f) else 0.0
                    for f in spec["factors"]
                ]
            ]
        )
        shown |= {"settings": settings, "does": "confirm", "label": f"Add {found['n_runs']} confirmation runs here"}
        shown["outside_limits"] = not _runnable(spec, coded)
    elif action in ADDED_STEPS:
        coded = _coded(pd.DataFrame(found["runs"]), spec["factors"]).to_numpy(dtype=float)
        shown |= {"does": "runs", "label": f"Add these {found['n_runs']} runs"}
        if action == "add_center_points":
            shown["reasons"] = [*shown["reasons"], CENTER_SHIFT]
        shown["outside_limits"] = not _runnable(spec, coded)
    elif action in ("widen_ranges", "move_region"):
        shown |= {"does": "study", "label": "Start a new study with these ranges", "ranges": _moved(spec, found)}
        if action == "move_region":
            shown["path"] = _path_runs(spec, found)
            shown["path_stopped"] = shown["path"] is not None and len(shown["path"]) < len(found["runs"])
    if shown["outside_limits"]:
        shown |= {"does": None, "label": None}
    return shown


def _path_runs(spec: dict, found: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Return the runs along the path of steepest ascent as the page lists them, or None when one breaks a limit.

    Each run holds its ``settings``, a numeric factor's to three significant figures of its range
    (0.1 degC for a range of 50 degC), as a plant can set it, and what the model ``predicted``
    there, which is an extrapolation. A transformed response's predictions are on the model's
    scale, so none is given.
    """
    runs = pd.DataFrame(found["runs"])
    coded = _coded(runs, spec["factors"]).to_numpy(dtype=float)
    # The path goes on in a straight line, so it stops before its first run past a limit or a possible range.
    kept = next((i for i in range(len(runs)) if not _runnable(spec, coded[i : i + 1])), len(runs))
    if not kept:
        return None
    runs = runs.iloc[:kept]
    predictions = found.get("path_predictions") or []
    shown = _transform_of(spec) is None and len(predictions) >= len(runs)
    path = []
    for i, (_, run) in enumerate(runs.iterrows()):
        settings: dict[str, Any] = {}
        for f in spec["factors"]:
            value = run[f["name"]]
            if _categorical(f):
                settings[f["name"]] = str(value)
            else:
                decimals = 2 - math.floor(math.log10(f["high"] - f["low"]))
                settings[f["name"]] = round(float(value), decimals) + 0.0
        path.append({"settings": settings, "predicted": float(predictions[i]) if shown else None})
    return path


def _moved(spec: dict, found: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the factors of the new study a step points to: the ranges widened, or moved along the path.

    Moving, each factor the path moves has its range shifted by its fraction of half the range, to two
    significant figures, as the page's own next study moves it (best.js's ``nextRanges``); the
    others, and every categorical factor, keep theirs.
    """
    widened = found.get("new_ranges") or {}
    slopes = found.get("direction") or {}
    moved = []
    for f in spec["factors"]:
        if _categorical(f):
            moved.append(dict(f))
        elif f["name"] in widened:
            low, high = _inside_possible(spec, f["name"], *widened[f["name"]], keep_width=False)
            moved.append({**f, "low": float(f"{low:.12g}"), "high": float(f"{high:.12g}")})
        elif f["name"] in slopes:
            step = float(f"{slopes[f['name']] * (f['high'] - f['low']) / 2:.2g}")
            low, high = _inside_possible(spec, f["name"], f["low"] + step, f["high"] + step, keep_width=True)
            moved.append({**f, "low": float(f"{low:.12g}"), "high": float(f"{high:.12g}")})
        else:
            moved.append(dict(f))
    return moved


def _inside_possible(spec: dict, name: str, low: float, high: float, *, keep_width: bool) -> tuple[float, float]:
    """Bring a factor's next range inside its possible range: moved back whole, or cut at the bound when widened."""
    lowest, highest = (spec.get("possible") or {}).get(name, [None, None])
    if lowest is not None and low < lowest:
        low, high = (lowest, high + lowest - low) if keep_width else (lowest, high)
    if highest is not None and high > highest:
        low, high = (low - (high - highest), highest) if keep_width else (low, highest)
    return low, high


#: What ``add_runs`` calls the runs a model of every run suggests (:func:`suggest_runs`), and the most at once.
SUGGESTED = "suggested"
MAX_SUGGESTED = 8

#: The ``improvement_ratio`` below which there is little left to gain: the expected improvement as a fraction of the
#: range of the results, or of the best's distance from a target.
LITTLE_TO_GAIN = 0.01


def suggest_runs(request: dict) -> dict:
    """Propose the next runs from a Gaussian process of every run with a result: where the most is expected to gain.

    For a study whose goal is to make its first response as large or as small as it can be, or to bring it to a
    target, of numeric factors and no mixture. Every run with a result is a run of the model, the confirmation runs
    and the path's among them; a failed run is left out. ``n_runs`` (1 to :data:`MAX_SUGGESTED`) are the runs to make
    before any result is read, each chosen with the ones before it taken to give their prediction
    (``suggest_next_runs``). The limits on the settings are kept. The draws are seeded by the study's seed and the
    number of its results, so the same results suggest the same runs, as ``add_runs`` then adds them.

    ``windows`` are the windows typed in Learn, as :func:`_windows_sent` reads them: the responses other than the one
    improved are held inside theirs, each with a model of its own, and the expected gain at a run is multiplied by
    the chance that the model's mean of every one is inside its window there (``suggest_next_runs``'s
    ``response_limits``). A run with a result missing for one of them is left out. A window of one value, or a
    response whose results are all the same, is refused.

    In a study run in blocks, the shifts between the blocks are taken out of every response first
    (:func:`_without_block_shifts`), or the model would take a day that read high for a better region. The runs, the
    ``best`` and the predictions are then all those of the average block, as the page's other predictions are.
    ``blocks`` says so in a sentence, and is None in a study with one block; ``unsure`` says which interactions the runs
    cannot tell from the shifts, and what settles it, or is None.

    The reply holds ``runs``, each its ``settings`` in the factors' own units, to three significant figures of its
    range as a plant sets them (unrounded where rounding would break a limit), what the model ``predicted`` there,
    its ``std_error``, the ``expected_improvement``, ``within_windows``, the chance just named (None with no window
    held), and ``why``, in words; the ``best`` so far, None while by the models no run is inside the windows; the
    ``improvement_ratio`` (None then too); ``held``, the responses held inside their windows; ``stop``, a
    sentence when the model expects little more to gain, else None; and ``repeated``, how many of the runs asked for
    are left out because, rounded, each is a run above it. The model can put two runs closer together than a plant
    sets them apart, and two such runs are one run on the run sheet.
    """
    whole = _checked_spec(request.get("spec") or {})
    spec = _for_response(whole, request.get("response"))
    info = spec.get("response_info") or {}
    goal = info.get("goal")
    target = _number(info.get("target")) if goal == "target" else None
    if goal not in ("maximize", "minimize", "target") or (goal == "target" and target is None):
        raise StepToTakeError(
            "Runs from a model of every run are suggested for a goal of making the response as large or as small as "
            "it can be, or of bringing it to a target: choose that goal in [Design]."
        )
    if _mixture(spec) or any(_categorical(f) for f in spec["factors"]):
        raise ValueError("Runs from a model of every run are suggested for numeric factors only on this page.")
    asked = request.get("n_runs", 1)
    if not (isinstance(asked, int) and not isinstance(asked, bool) and 1 <= asked <= MAX_SUGGESTED):
        raise ValueError(f"Ask for 1 to {MAX_SUGGESTED} runs.")
    runs = _runs_frame(request, whole)
    response, names = spec["response"], [f["name"] for f in spec["factors"]]
    windows = request.get("windows")
    held = {n: ends for n, ends in (_windows_sent(windows, whole, {}) if windows else {}).items() if n != response}
    measured = [response, *held]
    runs = runs.loc[~_failed(runs)].assign(**{n: pd.to_numeric(runs[n], errors="coerce") for n in measured})
    measurable = runs[measured].notna().all(axis=1)
    done = runs.loc[measurable, [*names, *measured]].astype(float).reset_index(drop=True)
    _check_suggested_runs(done, len(names) + 3, response, held, whole)
    # A run in no block (a confirmation run, a run on the path) was made after the block listed above it.
    block = pd.to_numeric(runs[BLOCK], errors="coerce")[measurable].ffill().bfill() if _blocked(spec) else None
    in_blocks = block is not None and bool(block.max() > block.min())
    unsure = None
    if in_blocks:
        coded = _coded(done, spec["factors"]).to_numpy(dtype=float)
        runs_at = block.to_numpy(), ~(_confirming(runs) | _on_path(runs))[measurable].to_numpy()
        unsure = _shifts_told_apart(request, spec, (coded, done[response].to_numpy(), *runs_at))
        done = done.assign(**{n: _without_block_shifts(coded, done[n].to_numpy(), *runs_at) for n in measured})
        _check_suggested_runs(done, len(names) + 3, response, held, whole)
    factors = _factors(spec)
    seed = (spec.get("options") or {}).get("random_state", RUN_ORDER_SEED)
    found = doe.suggest_next_runs(
        factors,
        done,
        response,
        goal=goal,
        target=target,
        region=_spec_region(spec),
        n_runs=asked,
        response_limits=held or None,
        random_state=int(seed) + len(done),
    )
    none_inside = math.isnan(found.best)  # no run so far is inside the windows

    def loss(value: float) -> float:
        """How far a result is from the goal: the less, the better."""
        return {"maximize": -value, "minimize": value}.get(goal, abs(value - (target or 0.0)))

    suggested, kept = [], set()
    for _, run in found.runs.iterrows():
        rounded = {f["name"]: _plant_setting(f, float(run[f["name"]])) for f in spec["factors"]}
        # Two runs the plant sets alike are one run, even where one is kept unrounded at the edge of a limit:
        # the batch gathers its runs near the best, closer together than a plant sets them apart.
        if (same := tuple(rounded.values())) in kept:
            continue
        kept.add(same)
        settings = rounded
        if not _runnable(spec, _coded(pd.DataFrame([rounded]), spec["factors"]).to_numpy(dtype=float)):
            settings = {name: float(run[name]) for name in names}  # rounded, it would break a limit
        predicted = float(run["predicted"])
        nearer = loss(predicted) < loss(found.best)
        gain = float(run["expected_improvement"])
        suggested.append(
            {
                "settings": settings,
                "predicted": predicted,
                "std_error": float(run["std_error"]),
                "expected_improvement": None if math.isnan(gain) else gain,
                "within_windows": float(run["within_limits"]) if held else None,
                "why": _suggested_why(gain=gain, nearer=nearer, none_inside=none_inside),
            }
        )
    stop = (
        "The model expects little more to gain: confirm the best settings so far with runs made there."
        if found.improvement_ratio < LITTLE_TO_GAIN
        else None
    )
    return {
        "runs": suggested,
        "best": None if none_inside else found.best,
        "improvement_ratio": None if none_inside else found.improvement_ratio,
        "held": list(held),
        "stop": stop,
        "repeated": len(found.runs) - len(suggested),
        "blocks": _shifts_taken_out(block[runs_at[1]]) if in_blocks else None,
        "unsure": unsure,
    }


#: What is left of a term's column beside the others of a fit, as a fraction of its sum of squares, from which the runs
#: can hardly tell it apart: 1 less the R squared of the correlation the library calls two columns aliased at.
ONE_WITH_OTHERS = 1 - _FULL_ALIAS_THRESHOLD**2

#: The stricter line, the variance inflation past which the page judges no factor alone: a fit too full for the
#: interactions is thinned at it, and past it the shifts between the blocks are said to be known only roughly.
NEARLY_ONE_WITH_OTHERS = 1 / TANGLED_VIF

#: What the other columns leave of a column, in coded units and not as a fraction, where its coefficient is known as
#: well as the difference between two runs is: the variance of a coefficient is the noise's over what is left.
AS_TWO_RUNS_TELL = 0.5

#: Half-way from the middle of a factor's range to an end, in coded units: a run set farther out is a run at that end,
#: and one set here or nearer the middle is a run in the middle, which is what sees a curve.
#:
#: shortcut: a factor whose every setting is on one side of this gets no curve, and levels of -1, -0.5, 0.5 and 1 are on
#: it, so a setting typed 1% off may cross; read the levels from the plan when such studies come in blocks.
HALFWAY_TO_AN_END = 0.5


class _ShiftModel(NamedTuple):
    """What the shifts between the blocks are fitted beside, and what the runs cannot tell apart from them.

    ``terms`` are the model's, each the places of the factors it multiplies: ``(0,)`` for a main effect, ``(0, 0)`` for
    a square. ``one_with`` is ``"factors"`` or ``"curve"`` where the main effects or the squares cannot be told from
    the shifts, so that no shift is fitted; ``left_out`` are the two-factor interactions that cannot, each alone, or,
    with ``together``, only as a group. ``barely`` says that the runs tell a little of what is given up, too little to
    fit it, ``for_curve`` that they would tell every one of the group without the squares, and ``scattered`` that some
    term has a little of its own that is not counted, as settings off their levels leave it.
    """

    terms: list[tuple[int, ...]]
    one_with: str | None = None
    left_out: list[tuple[int, ...]] = []  # noqa: RUF012 - a named tuple's default, never changed
    together: bool = False
    barely: bool = False
    for_curve: bool = False
    scattered: bool = False


def _left_beside(matrix: np.ndarray, column: np.ndarray) -> float:
    """Return what the columns of a matrix leave of a column, a fraction of its sum of squares; 0 for rounding.

    It is 1 less an R squared about zero, not about the mean: the square of a factor run at its two ends is 1 in every
    run, or nearly, and what it varies by about its mean is the settings' own error, which no other column explains.
    """
    size = np.linalg.norm(column)
    left = np.linalg.norm(column - matrix @ np.linalg.lstsq(matrix, column, rcond=None)[0])
    return 0.0 if is_negligible(left, size) else float(left / size) ** 2


class _Fitted(NamedTuple):
    """Terms taken one by one into a fit: those it ``holds``, those ``wholly`` or ``nearly`` a sum of the ones before,
    and those ``one_with_shifts``, which only the shifts between the blocks stand in for, each with what they leave.
    """

    holds: list[tuple[int, ...]]
    wholly: list[tuple[int, ...]]
    nearly: list[tuple[int, ...]]
    one_with_shifts: dict[tuple[int, ...], float]


def _taken_in(
    coded: np.ndarray,
    shifts: np.ndarray,
    before: list[tuple[int, ...]],
    terms: list[tuple[int, ...]],
    line: float,
    sure: Collection[tuple[int, ...]] = (),
) -> _Fitted:
    """Take terms into a fit of the ones ``before``, one by one, where the others leave more than ``line`` of each.

    A term in ``sure`` is also taken where the runs know its coefficient as well as the difference between two of
    them (:data:`AS_TWO_RUNS_TELL`), however small a fraction that is: the fraction is of the column's size, which
    grows with the runs, so that one center run among 128 corners leaves a square less than ``line`` of its own and
    yet says as much of the curve as it does among 8.
    """
    # Met to rounding, so that a column on the line falls on one side of it on every processor and in any units.
    line += relative_tolerance(1.0)
    alone = _terms_matrix(coded, before)
    beside = np.column_stack([alone[:, :1], shifts, alone[:, 1:]])
    found = _Fitted([], [], [], {})
    for term in terms:
        column = coded[:, list(term)].prod(axis=1)
        left = _left_beside(alone, column)
        known = term in sure and left * (column @ column) > AS_TWO_RUNS_TELL + relative_tolerance(1.0)
        if left <= line and not known:
            (found.nearly if left else found.wholly).append(term)
            continue
        found.holds.append(term)
        alone = np.column_stack([alone, column])
        if (left := _left_beside(beside, column)) <= line:
            found.one_with_shifts[term] = left
        else:
            beside = np.column_stack([beside, column])
    return found


def _at_an_end(coded: np.ndarray) -> np.ndarray:
    """Say of each setting whether it is at an end of its factor's range, 1, or in the middle, 0."""
    return (np.abs(coded) > HALFWAY_TO_AN_END + relative_tolerance(1.0)).astype(float)


def _with_own_curve(coded: np.ndarray) -> list[int]:
    """List the factors whose square has a column of its own among the squares, by where their runs were set.

    A run is at an end of a factor's range or in the middle (:data:`HALFWAY_TO_AN_END`), and a square counts where the
    column of a factor's runs at an end is not a sum of those of the factors before it. No line on precision says
    this: a two-level factor has a square of 1 in every run, and one with center runs that of every other factor, but
    settings scattered by 10% leave each up to 17% of its own, more than some plans leave their squares.
    """
    own, zones = [], np.ones((len(coded), 1))
    for i, column in enumerate(_at_an_end(coded).T):
        if _left_beside(zones, column):
            own.append(i)
            zones = np.column_stack([zones, column])
    return own


def _shift_left(matrix: np.ndarray, shifts: np.ndarray) -> float:
    """Return what a model leaves of the shift between the blocks, or the sum of shifts, that it leaves least of."""
    if not shifts.shape[1]:
        return 1.0
    basis = np.linalg.qr(shifts)[0]
    left = basis - matrix @ np.linalg.lstsq(matrix, basis, rcond=None)[0]
    return float(np.linalg.svd(left, compute_uv=False)[-1]) ** 2


def _shift_model(coded: np.ndarray, blocks: np.ndarray) -> _ShiftModel:
    """Return the largest model of the runs, coded, that they tell apart from the shifts between their blocks.

    The model and one shift a block are one fit, and a term is in it where the other columns leave more than
    :data:`ONE_WITH_OTHERS` of its own: by precision, and not by rank, since a setting typed as it was measured gives
    any column a little. An interaction that the shifts stand in for is left out by name, and the others stay; squares
    that do are not, since without the curve the best is at a corner by construction. The model may use every run. Past
    :data:`MAX_INTERACTION_FACTORS` factors it holds the main effects, as the page models no more there.

    Scattered settings can leave a fit too full to hold every interaction beside the shifts, where the plan's was not.
    It is then thinned at the stricter line, :data:`NEARLY_ONE_WITH_OTHERS`, before the interactions are given up as a
    group; a plan's own fit is not, since a square has as little of its own there.
    """
    found = _shift_model_at(coded, blocks, ONE_WITH_OTHERS)
    if not (found.together and found.scattered):
        return found
    thinned = _shift_model_at(coded, blocks, NEARLY_ONE_WITH_OTHERS)
    return found if thinned.together or thinned.one_with else thinned


def _shift_model_at(coded: np.ndarray, blocks: np.ndarray, line: float) -> _ShiftModel:
    """Return :func:`_shift_model`'s model, its squares and interactions held to ``line``.

    The interactions are given up as a group where all of them at once leave next to nothing of a shift and took
    nearly all that the main effects and squares had left of it. The second matters where the squares leave the shift
    little already: scattered settings let any three columns take some of that.
    """
    fewest = ONE_WITH_OTHERS + relative_tolerance(1.0)  # what the main effects and the shifts are held to
    k, labels = coded.shape[1], np.unique(blocks)
    shifts = (blocks[:, None] == labels[1:]).astype(float)
    mains = [(i,) for i in range(k)]
    first = _taken_in(coded, shifts, [], mains, ONE_WITH_OTHERS)
    if first.one_with_shifts and _shift_left(_terms_matrix(coded, first.holds), shifts) <= fewest:
        return _ShiftModel(mains, "factors")
    if k > MAX_INTERACTION_FACTORS:
        return _ShiftModel(mains)
    held = [*first.holds, *first.wholly]
    own = [(i, i) for i in _with_own_curve(coded)]
    squares = _taken_in(coded, shifts, held, [(i, i) for i in range(k)], line, own)
    known = [*squares.wholly, *own]
    dropped = not {*squares.holds, *squares.nearly} <= set(known)
    if dropped:
        squares = _taken_in(coded, shifts, held, sorted(known), line, own)
    base = [*held, *squares.holds]
    base_left = _shift_left(_terms_matrix(coded, base), shifts)
    if squares.one_with_shifts and base_left <= fewest:
        return _ShiftModel(mains, "curve", barely=not is_negligible(math.sqrt(base_left), 1.0))
    pairs = list(itertools.combinations(range(k), 2))
    each = {pair: _taken_in(coded, shifts, base, [pair], line) for pair in pairs}
    left_out = [pair for pair in pairs if each[pair].one_with_shifts]
    others = [pair for pair in pairs if pair not in left_out]
    curve = sorted([*squares.holds, *squares.wholly])
    whole = _taken_in(coded, shifts, base, others, line)
    with_pairs = _shift_left(_terms_matrix(coded, [*base, *others]), shifts)
    if with_pairs <= min(fewest, ONE_WITH_OTHERS * base_left + relative_tolerance(base_left)):
        full = np.column_stack([_terms_matrix(coded, [*held, *pairs]), shifts])
        at = range(1 + len(held), 1 + len(held) + len(pairs))
        return _ShiftModel(
            [*mains, *curve],
            left_out=[pair for pair in pairs if each[pair].holds],
            together=True,
            barely=not is_negligible(math.sqrt(with_pairs), 1.0),
            for_curve=all(_left_beside(np.delete(full, i, axis=1), full[:, i]) > fewest for i in at),
            scattered=dropped
            or any(one.nearly or any(one.one_with_shifts.values()) for one in (first, squares, whole, *each.values())),
        )
    barely = any(each[pair].one_with_shifts[pair] for pair in left_out)
    return _ShiftModel([*mains, *sorted([*whole.holds, *whole.wholly]), *curve], left_out=left_out, barely=barely)


def _terms_matrix(coded: np.ndarray, terms: list[tuple[int, ...]]) -> np.ndarray:
    """Return the matrix of some terms over runs, coded: a column for the intercept, then one a term."""
    return np.column_stack([np.ones(len(coded)), *(coded[:, list(term)].prod(axis=1) for term in terms)])


def _rank(matrix: np.ndarray) -> int:
    """Return a matrix's rank, a singular value that is rounding beside the largest counted as zero."""
    sizes = np.linalg.svd(matrix, compute_uv=False)
    return int((~is_negligible(sizes, sizes)).sum())


def _with_results(blocks: np.ndarray, of_design: np.ndarray) -> np.ndarray:
    """Say which of the design's runs are in a block of two or more: one alone is fitted by its block's own shift."""
    labels, sizes = np.unique(blocks[of_design], return_counts=True)
    return of_design & np.isin(blocks, labels[sizes > 1])


def _without_block_shifts(coded: np.ndarray, y: np.ndarray, blocks: np.ndarray, of_design: np.ndarray) -> np.ndarray:
    """Return a response's results without the shifts between the blocks, as if each run was in the average block.

    The shifts are fitted by least squares to the design's runs, beside the model :func:`_shift_model` gives. A block
    with one result has a shift of its own that fits it, so it takes no part in the choice of that model: it is put on
    the model's prediction at its settings, by the largest model that says what it is.
    """
    compared = _with_results(blocks, of_design)
    shared, every = np.unique(blocks[compared]), np.unique(blocks)
    model = _shift_model(coded[compared], blocks[compared]).terms
    terms = _terms_matrix(coded, model)
    others = (blocks[compared][:, None] == shared[1:]).astype(float)
    found = np.linalg.lstsq(np.column_stack([terms[compared], others]), y[compared], rcond=DEFAULT_RTOL)[0]
    level = dict.fromkeys(every, 0.0) | dict(zip(shared[1:], found[terms.shape[1] :], strict=True))
    left = y - np.array([level[b] for b in blocks])
    for label in np.setdiff1d(np.unique(blocks[of_design]), shared):
        here = of_design & (blocks == label)
        for one in (model, model[: coded.shape[1]]):  # the main effects where the larger says nothing at its settings
            fitted, at = _terms_matrix(coded[compared], one), _terms_matrix(coded[here], one)
            level[label] = float((y[here] - at @ np.linalg.lstsq(fitted, left[compared], rcond=DEFAULT_RTOL)[0])[0])
            if _left_beside(fitted.T, at[0]) <= ONE_WITH_OTHERS:
                break
    shifts = np.array([level[label] for label in every])
    left = y - (blocks[:, None] == every).astype(float) @ (shifts - shifts.mean())
    # Results that differ by their block alone leave nothing to model but round-off.
    return np.full(len(y), left.mean()) if np.ptp(left) <= ROUND_OFF * np.abs(y).max() else left


def _shifts_told_apart(
    request: dict, spec: dict, at: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
) -> str | None:
    """Say which interactions the runs so far cannot tell from the shifts between their blocks, or None for none.

    ``at`` holds the runs with a result: their settings, coded, their results, their blocks, and which are the design's.
    What :func:`_shifts_known_roughly` says of the shifts follows.

    Runs that cannot tell the main effects or a curve from the shifts are refused, since each reading sends the next
    runs elsewhere. Both say what settles it here (:func:`_what_settles`).
    """
    names = [f["name"] for f in spec["factors"]]
    done, _, block, of_design = at
    compared = _with_results(block, of_design)
    found = _shift_model(done[compared], block[compared]) if compared.any() else _ShiftModel([], "factors")
    if found.one_with == "factors":
        raise StepToTakeError(
            f"The shifts between the blocks cannot be told apart from what {_listed(names)} do, since the factors "
            "change from block to block and too little inside one. Make more runs inside a block first, at different "
            "settings, and enter their results."
        )
    if found.one_with == "curve":
        raise StepToTakeError(
            f"These runs cannot tell whether the response curves or the blocks differ: a curve over {_listed(names)} "
            f"and a shift between the blocks give {'nearly ' if found.barely else ''}the same results, and each "
            "would send the next runs elsewhere. "
            f"{_what_settles(request, spec)}"
        )
    rough = _shifts_known_roughly(*at, spec)
    if not found.left_out:
        return rough
    after = f" {rough}" if rough else ""
    told = "can hardly" if found.barely else "cannot"
    if found.for_curve:
        ends = _at_an_end(done[compared])
        curve = _listed([names[i] for i in range(len(names)) if (i, i) in found.terms and np.ptp(ends[:, i])])
        return (
            f"Beside a curve over {curve}, these runs {told} tell which factors act together from the shift between "
            "the blocks, so the shift may hold some of that: the suggestion fits the curve, and takes it that no two "
            f"factors act together. {_what_settles(request, spec, together=True)}"
        )
    if found.together or len(found.left_out) > MOST_PAIRS_NAMED:
        return (
            f"Whether two factors act together {told} be told from the shift between the blocks in these runs, so the "
            "shift may hold it: the suggestion takes it that they do not. "
            f"{_what_settles(request, spec, together=found.together)}{after}"
        )
    pairs = [f"{names[i]} and {names[j]}" for i, j in found.left_out]
    # Another pair with the same column, as the second half of a 2^(4-1): what parts it from the shift does not from it.
    x = done[compared]
    every = _terms_matrix(x, list(itertools.combinations(range(len(names)), 2)))[:, 1:].T
    left_out = _terms_matrix(x, found.left_out)[:, 1:].T
    as_one = any(sum(_left_beside(one[:, None], other) <= ONE_WITH_OTHERS for other in every) > 1 for one in left_out)
    return (
        f"Whether {_listed(pairs, 'or')} act together {told} be told from the shift between the blocks in these runs: "
        f"the suggestion takes it that they do not. {_what_settles(request, spec, as_one=as_one)}{after}"
    )


def _shifts_known_roughly(
    coded: np.ndarray, y: np.ndarray, block: np.ndarray, of_design: np.ndarray, spec: dict
) -> str | None:
    """Say how roughly the shifts are known where the runs hardly tell a term of the model from them, else None.

    A term can be known well enough to be in the fit and no better, by a setting typed some way off its level or by
    the plan itself, as a central composite design in 2 blocks with 1 center run. The shift beside it then has a wide
    interval, which the best so far and the prediction share.
    """
    compared = _with_results(block, of_design)
    x, b = coded[compared], block[compared]
    found = _shift_model(x, b)
    if found.together:  # what is said of the group holds more than an interval that takes it for zero
        return None
    matrix, shifts = _terms_matrix(x, found.terms), (b[:, None] == np.unique(b)[1:]).astype(float)
    both = np.column_stack([matrix, shifts])
    if _shift_left(matrix, shifts) > NEARLY_ONE_WITH_OTHERS:
        return None
    beyond = [i + 1 for i, term in enumerate(found.terms) if len(term) > 1]
    hardly = (_left_beside(np.delete(both, i, axis=1), both[:, i]) for i in beyond)
    if not any(0 < left <= NEARLY_ONE_WITH_OTHERS for left in hardly):
        return None
    df, results = len(both) - _rank(both), y[compared]
    left = results - both @ np.linalg.lstsq(both, results, rcond=DEFAULT_RTOL)[0]
    noise = math.sqrt(float(left @ left) / df) if df else None
    within = ""
    if noise is not None and not _rounding(noise, results):
        # The widest interval of a difference between two blocks, the first of which has no column of its own.
        spread = np.linalg.pinv(both, rcond=DEFAULT_RTOL)[matrix.shape[1] :]
        between = [*spread, *(one - other for one, other in itertools.combinations(spread, 2))]
        half = _critical_t(df) * noise * max(float(np.linalg.norm(one)) for one in between)
        units = _response_words(spec)[1]
        within = f", to within {_two_figures(half)}{f' {units}' if units else ''} either way"
    return (
        f"The shift between the blocks is known only roughly{within}: at these settings the runs hardly tell it from "
        "what the factors do. The best so far and the predictions share that doubt."
    )


#: The most pairs of factors the page names as one with the shift between the blocks; past it, it says "two factors".
MOST_PAIRS_NAMED = 3


def _what_settles(request: dict, spec: dict, *, together: bool = False, as_one: bool = False) -> str:
    """Say what tells an effect from the shift between the blocks: results to come, the runs again, or a new plan.

    With ``as_one`` it tells the effects from the shift only: they stay one with each other, or with another.
    """
    settle, settles = (
        ("part them from the shift", "parts them from the shift") if as_one else ("settle it", "settles it")
    )
    _, runs, design = _study_runs(request)
    whole = runs[~(_failed(runs) | _confirming(runs) | _on_path(runs))]
    coded = _coded(whole, spec["factors"]).to_numpy(dtype=float)
    block = pd.to_numeric(whole[BLOCK], errors="coerce").to_numpy()
    results = [r["name"] for r in _responses(spec)]
    sheet = _runs_frame(request, spec)
    waiting = sheet.loc[whole.index, [n for n in results if n in sheet]].isna().any(axis=1).to_numpy()
    settled = lambda x, b: (found := _shift_model(x, b)).one_with is None and not found.left_out  # noqa: E731
    if waiting.any() and settled(coded, block):
        centers = (np.abs(coded[waiting]) < ALIAS_TOLERANCE).all(axis=1).any()
        among = ", those of the center runs among them," if centers else ""
        return f"Enter the results still to come{among} to {settle}."
    again = None if design is None else _extension(spec, design, "replicate")
    if again is not None and _runnable(spec, again["new"]):
        twice = np.vstack([coded, coded]), np.concatenate([block, np.full(len(block), block.max() + 1)])
        if settled(*twice):
            return f'"{again["label"]}", above, {settles}: every run once more, in a block of its own.'
    if together:
        return f"More runs in the blocks of the next study would {settle}."
    return f"Center runs in every block of the next study would {settle}."


def _shifts_taken_out(blocks: pd.Series) -> str:
    """Say that the blocks' shifts are taken out of the results, and which blocks have one result and so say nothing."""
    said = (
        "This study was run in blocks. The shifts between the blocks are taken out of the results first, so the best "
        "so far and the predictions are those of the average block."
    )
    alone = [str(int(b)) for b, runs in blocks.value_counts().sort_index().items() if runs == 1]
    if not alone:
        return said
    return (
        f"{said} {'Block' if len(alone) == 1 else 'Blocks'} {_listed(alone)} "
        f"{'has' if len(alone) == 1 else 'each have'} one result: it cannot be told apart from the shift of "
        "its block, so it does not say which settings are better."
    )


def _check_suggested_runs(done: pd.DataFrame, fewest: int, response: str, held: dict, whole: dict) -> None:
    """Refuse, in the reader's words, too few runs with every result, a window of one value, or a constant result."""
    words = {r["name"]: _words(r) for r in _responses(whole)}
    if len(done) < fewest:
        each = f"a result for {_listed([words[n] for n in [response, *held]])}" if held else "a result here"
        raise StepToTakeError(
            f"A model of every run needs at least {fewest} runs with {each}; this study has {len(done)}."
        )
    for name, (low, high) in held.items():
        if low is not None and low == high:
            raise StepToTakeError(
                f"The window of {words[name]} is one value: widen it in [Learn] to hold runs inside it."
            )
        if (done[name] == done[name].iloc[0]).all():
            raise ValueError(f"The results of {words[name]} are all the same, so no model can hold it inside a window.")


def _suggested_why(*, gain: float, nearer: bool, none_inside: bool) -> str:
    """Say why a run is suggested: by its gain, or, while no run so far is inside the windows, by where they are met."""
    if math.isnan(gain):  # chosen before any run is taken to be inside the windows
        return "the windows are likeliest to be met there"
    if none_inside:  # a run above it is taken to be inside the windows, and this one to do better
        return "it may do better than the runs above it"
    return "it looks better than the best so far" if nearer else "little is known there"


def _plant_setting(factor: dict, value: float) -> float:
    """Round a numeric setting as a plant sets it: to three significant figures of the factor's range."""
    decimals = 2 - math.floor(math.log10(factor["high"] - factor["low"]))
    return round(value, decimals) + 0.0


#: What ``add_runs`` calls a run the reader made at settings of their own, such as an exploratory run before the design.
OWN = "own"


def _own_made(request: dict, spec: dict) -> dict[str, Any]:
    """Make the run the reader made at settings of their own, as :func:`_extension` makes an extension's.

    ``settings`` holds the run's value of each factor, in the factor's own units, or its level. The run may lie
    outside a factor's range, as an exploratory run often does: the run sheet then says so. The study keeps its
    model: such a run is one more to estimate it from, and to judge the noise by, not a reason to fit a larger one.
    In a study run in blocks it is a block of its own, and is neither (see :func:`_lone_blocks`).
    """
    typed = request.get("settings")
    typed = typed if isinstance(typed, dict) else {}
    settings: dict[str, float | str] = {}
    for factor in spec["factors"]:
        name, value = factor["name"], typed.get(factor["name"])
        if _categorical(factor):
            levels = [str(level) for level in _levels_of(factor)]
            if str(value) not in levels:
                raise ValueError(f"Choose the level of {name} the run was made at: {_listed(levels, 'or')}.")
            settings[name] = str(value)
        else:
            number = None if isinstance(value, bool) else _number(value)
            if number is None:
                raise ValueError(f"Type the setting of {name} the run was made at, as a number.")
            settings[name] = number
    return {
        "kind": OWN,
        "new": _coded(pd.DataFrame([settings]), spec["factors"]).to_numpy(dtype=float),
        "said": "Run {first} was made at settings of your own"
        + ("." if _blocked(spec) else ", and the model is fitted on it with the rest."),
        "model": spec["model"],
        "blocked": False,
    }


def _suggested_made(request: dict, spec: dict, design: pd.DataFrame) -> dict[str, Any]:
    """Make the runs :func:`suggest_runs` suggests, as :func:`_extension` makes an extension's, for the run sheet."""
    found = suggest_runs(request)
    suggested = found["runs"]
    held = [_words(r) for r in _responses(spec) if r["name"] in found["held"]]
    labels = _listed(held).replace("{", "{{").replace("}", "}}")  # the note is filled in with str.format
    inside = f", weighted by the chance that the models put {labels} inside the windows" if held else ""
    kinds = ["numeric"] * len(spec["factors"])
    new = _coded(pd.DataFrame([run["settings"] for run in suggested]), spec["factors"]).to_numpy(dtype=float)
    before = _coded(design, spec["factors"]).to_numpy(dtype=float)
    one = len(new) == 1
    return {
        "kind": SUGGESTED,
        "new": new,
        "label": "Add this run" if one else f"Add these {len(new)} runs",
        "why": "Where a model of every run expects the most to gain.",
        "said": f"{'Run {first} is' if one else 'Runs {first} to {last} are'} where a model of every run expected "
        f"the most to gain{inside}.",
        "model": _grown_model(spec, np.vstack([before, new]), kinds),
        "blocked": False,
    }


#: What Learn says of a mixture, to which it offers to add no runs.
#: Why a design with factors that are hard to change is offered no runs to add.
WHOLE_PLOT_EXTENSIONS = (
    "This design sets a factor once for each group of runs, and the runs [Learn] adds to a design are made one by one, "
    "so it offers none here."
)
MIXTURE_EXTENSIONS = (
    "A mixture's runs are blends, and the runs [Learn] adds to a design are not, so it offers none here."
)


def add_runs(request: dict) -> dict:
    """Add the runs of one extension (``kind``, one of :data:`EXTENSIONS`) to the end of the study's run sheet.

    The runs made so far stay as they are, in their places, so the results the page holds for them still
    belong to them; the runs added follow, in random order, with blank results. The order is drawn with the
    study's seed (its ``random_state`` option) plus the number of runs before them. A blocked extension puts
    them in a block of their own: the run sheet gains its Block column the first time, the runs before
    in block 1, and a confirmation run in no block. The study is then a design of runs as given (its
    ``design_type`` is ``given``), analyzed with the model :func:`_grown_model` gives, and its notes
    say what was added and what the design now separates. The reply is a design as :func:`make_design`
    returns it, with ``added``, the number of runs added.
    """
    kind = request.get("kind")
    if kind not in EXTENSIONS and kind not in (RECOMMENDED, SUGGESTED, OWN):
        raise ValueError(f"Unknown way to add runs {kind!r}.")
    spec, runs, design = _study_runs(request)
    made = _made_for(request, spec, design, kind)
    names = [f["name"] for f in spec["factors"]]
    # The runs before are sent back as they came, cell for cell; only a Block column the sheet gains is new to them.
    columns = [str(c) for c in request["columns"]]
    rows = [list(row) for row in request["rows"]]
    if made["blocked"] and BLOCK not in columns:  # the runs before are block 1; a confirmation run is in no block
        at = columns.index(names[0])
        columns.insert(at, BLOCK)
        for row, apart in zip(rows, _confirming(runs) | _on_path(runs), strict=True):
            row.insert(at, None if apart else 1)
    before = pd.DataFrame(rows, columns=columns)
    first_std, first_run = _last(before, "Std order") + 1, _last(before, "Run order") + 1
    # In a study run in blocks, runs added later are a block of their own whatever their kind: made at another time,
    # they are in none of the blocks before, and a run of the design with no block could not be fitted.
    block = _last(before, BLOCK) + 1 if BLOCK in columns else None
    # The study's seed plus the runs before, so each set of runs added has an order of its own. A study saved before
    # studies had a seed keeps the page's one seed, as its report says.
    seed = (spec.get("options") or {}).get("random_state")
    rng = np.random.default_rng(RUN_ORDER_SEED if seed is None else int(seed) + len(before))
    order = rng.permutation(len(made["new"]))
    for place, i in enumerate(order):  # in run order, each with its place in the standard order of the runs added
        settings = {f["name"]: _setting(f, made["new"][i][j]) for j, f in enumerate(spec["factors"])}
        numbers = {"Std order": first_std + int(i), "Run order": first_run + place, BLOCK: block}
        rows.append([settings.get(c, numbers.get(c)) for c in columns])
    sheet = _runs_frame({"columns": columns, "rows": rows}, spec)
    n_blocks = _last(sheet, BLOCK) if BLOCK in columns else 1
    stored = {
        **{key: value for key, value in spec.items() if key not in ("design_type", "options", "model")},
        "design_type": GIVEN,
        "model": made["model"],
        "options": {
            GROWN: True,
            **({"random_state": int(seed)} if seed is not None else {}),
            **({"n_blocks": n_blocks} if n_blocks > 1 else {}),
            **({WIDENED: True} if spec.get("options", {}).get(WIDENED) else {}),
            **({ORDER_UNKNOWN: True} if _order_unknown(spec) else {}),
        },
    }
    extended = _design_runs(sheet)
    coded = _coded(extended, spec["factors"])
    groups = _aliased_groups(coded.to_numpy(dtype=float), names)
    aliasing = _aliasing_sentence(coded.to_numpy(dtype=float), names)
    notes = [made["said"].format(first=first_run, last=first_run + len(order) - 1), aliasing]
    if n_blocks > 1:
        notes.append(_blocks_sentence(coded.to_numpy(dtype=float), extended[BLOCK].tolist(), stored))
        if len(order) == 1:
            notes.insert(
                1,
                f"It is a block of its own, {LONE_RUN.format(it='it will change', help='will')}. Its result "
                "will move every prediction, which is for the average block.",
            )
    if spec.get("constraints") and _runnable(spec, coded.to_numpy(dtype=float)):
        notes.append(INSIDE_LIMITS)
    if _order_unknown(spec):
        notes.append("The order the runs of the table were made in is not known; the runs added since have theirs.")
    factors = _factors(spec)
    return {
        "n_runs": len(rows),
        "columns": columns,
        "rows": rows,
        "outside_range": _outside_range(extended, factors),
        "model": made["model"],
        "facts": {
            "resolution": None,
            "generators": [],
            "defining_relation": [],
            "aliases": groups,
            "center_runs": int(np.all(np.abs(coded.to_numpy(dtype=float)) < ALIAS_TOLERANCE, axis=1).sum()),
            "notes": notes,
        },
        "spec": stored,
        "added": len(order),
    }


def _made_for(request: dict, spec: dict, design: pd.DataFrame | None, kind: str) -> dict[str, Any]:
    """Make the runs ``add_runs`` adds of one kind, or refuse, saying why the study cannot take them."""
    if _mixture(spec):
        raise ValueError("A mixture's runs are blends, and the runs [Learn] adds to a design are not.")
    if (spec.get("options") or {}).get("hard_to_change"):
        raise ValueError(
            "This design sets a factor once for each group of runs, and the runs [Learn] adds are made one by one."
        )
    if design is None and kind != OWN:  # a run of the reader's own is not chosen from the runs
        raise ValueError("Every run of the design failed, so no runs can be chosen from them.")
    if kind == RECOMMENDED:
        made = _recommended_runs(request, spec, design)
        if made is None:
            raise ValueError("The results call for no runs to add to this study: see what the next step says.")
        name = "The runs the results call for"
    elif kind == SUGGESTED:
        made, name = _suggested_made(request, spec, design), "The runs a model of every run suggests"
    elif kind == OWN:
        made, name = _own_made(request, spec), "A run at these settings"
    else:
        made = _extension(spec, design, kind)
        if made is None:
            raise ValueError(f"This study's runs cannot be extended that way: {EXTENSION_REFUSALS[kind]}")
        name = EXTENSIONS[kind]["name"]
    if not _runnable(spec, made["new"]):
        raise ValueError(f"{name} would fall outside your limits on the settings.")
    return made


#: Why a study's runs cannot be extended each way, as the refusal of :func:`add_runs` says it.
EXTENSION_REFUSALS = {
    "foldover": "a fold-over takes a two-level design whose main effects are aliased with two-factor interactions.",
    "axial": (
        "axial runs take a two-level design of numeric factors that fits the two-factor interactions and not yet "
        "the full quadratic model."
    ),
    "center": "center runs take a two-level design of numeric factors, in no blocks, with no run at the center yet.",
    "optimal": (
        "runs for the model the study aims to learn take numeric factors, a model the design cannot fit yet, and "
        "room enough inside your limits on the settings to fit it."
    ),
    "replicate": "the model leaves enough runs to estimate the noise already.",
}


def _study_runs(request: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame | None]:
    """Return the study's checked specification, its whole run sheet, and the runs of its design that did not fail.

    A run that failed was not made, so the runs added to the study are chosen without it. The design's runs are
    None when every one of them failed.
    """
    spec = _checked_spec(request.get("spec") or {})
    runs = _runs_frame({"columns": request.get("columns"), "rows": request.get("rows")}, spec)
    failed = _failed(runs)
    made = runs[~failed]
    if failed.any() and (made.empty or (_confirming(made) | _on_path(made)).all()):
        return spec, runs, None
    return spec, runs, _design_runs(made)


def _last(sheet: pd.DataFrame, column: str) -> int:
    """Return the largest whole number in a column of the run sheet, or 0 when it has none (or no such column)."""
    if column not in sheet.columns:
        return 0
    largest = pd.to_numeric(sheet[column], errors="coerce").max()
    return int(largest) if pd.notna(largest) else 0


def _setting(factor: dict, coded: float) -> float | str:
    """Return a coded setting in the factor's own units, rounded off as a run sheet lists it, or a category's level."""
    if _categorical(factor):
        return _level_at(factor, coded)
    return float(f"{_in_units(factor, coded):.12g}")


def _runnable(spec: dict, new: np.ndarray) -> bool:
    """Say whether runs, coded, meet every limit on the settings and stay in each factor's possible range."""
    if spec.get("possible") and len(new) and _impossible(spec, _actual_runs(spec, new)):
        return False
    return bool(_within_limits(spec, new).all())


def _within_limits(spec: dict, new: np.ndarray) -> np.ndarray:
    """Say which runs, coded, meet every limit on the settings: all of them in a study without limits."""
    region = _spec_region(spec)
    if region is None or not len(new):
        return np.ones(len(new), dtype=bool)
    names = [f["name"] for f in spec["factors"]]
    labels = {}  # each run's level of the categorical factors, for a limit that holds at some of them
    for f in spec["factors"]:
        if _categorical(f):
            levels = _levels_of(f)
            codes = new[:, names.index(f["name"])]
            labels[f["name"]] = [str(levels[round((c + 1) / 2 * (len(levels) - 1))]) for c in codes]
    return np.asarray(_feasible(region, new[:, [names.index(name) for name in region.names]], labels), dtype=bool)


def _actual_runs(spec: dict, coded: np.ndarray) -> pd.DataFrame:
    """Return runs, coded, in their numeric factors' own units: the columns a possible range is judged on."""
    names = [f["name"] for f in spec["factors"]]
    return pd.DataFrame(
        {
            f["name"]: (f["low"] + f["high"]) / 2 + coded[:, names.index(f["name"])] * (f["high"] - f["low"]) / 2
            for f in spec["factors"]
            if not _categorical(f)
        }
    )


def _model_rank(coded: np.ndarray, kinds: list[str], model: str) -> tuple[int, int]:
    """Return a model's coefficient count and the rank the runs give it: equal when they estimate it in full."""
    matrix = _model_columns_of(coded, kinds, model)
    return matrix.shape[1], int(np.linalg.matrix_rank(matrix))


def _spare_runs(coded: np.ndarray, kinds: list[str], model: str, blocks: pd.Series | None) -> int:
    """Return how many runs a model leaves to estimate the noise: its fit holds a shift for each block as well."""
    matrix = _model_columns_of(coded, kinds, model)
    if blocks is not None:
        matrix = np.column_stack([matrix, pd.get_dummies(blocks, dtype=float)])
    return len(coded) - int(np.linalg.matrix_rank(matrix))


def _model_columns_of(coded: np.ndarray, kinds: list[str], model: str) -> np.ndarray:
    """Return a named model's matrix over runs, coded: a column for the intercept and one for each term."""
    base = "quadratic" if model == "quadratic" else "interactions" if model == "interactions" else "main_effects"
    matrix = model_matrix(coded, kinds, base)
    if model == MAIN_QUADRATIC:
        matrix = np.column_stack([matrix, *[coded[:, [j]] ** 2 for j, kind in enumerate(kinds) if kind == "numeric"]])
    return matrix


def _largest_model(coded: np.ndarray, kinds: list[str], blocks: list[int] | None = None) -> str:
    """Return the largest of :data:`MODELS` the runs estimate in full, as a design of runs as given is analyzed.

    Runs in blocks estimate a model beside the blocks' effects, which take a column for each block after the first.
    Past :data:`MAX_INTERACTION_FACTORS` factors it is the main effects model, as the page models no interactions there.
    """
    if coded.shape[1] > MAX_INTERACTION_FACTORS:
        return MODELS[0]
    fits = estimable_models(coded, kinds)
    labels = sorted(set(blocks or []))
    if len(labels) > 1:
        indicators = np.column_stack([np.asarray(blocks) == b for b in labels[1:]]).astype(float)
        for model in (m for m in MODELS if fits.get(m)):
            matrix = np.column_stack([model_matrix(coded, kinds, model), indicators])
            fits[model] = int(np.linalg.matrix_rank(matrix)) == matrix.shape[1]
    return next((m for m in reversed(MODELS) if fits.get(m)), MODELS[0])


def _grown_model(spec: dict, coded: np.ndarray, kinds: list[str]) -> str:
    """Return the model a study with runs added is analyzed with: the largest its runs, coded, estimate in full.

    Main effects and squares are none of :data:`MODELS`, so a study that aims at them keeps them by name once its runs
    fit them, unless they fit the full quadratic model, which holds them. Any other model would leave the squares
    out, or be a model that the runs were not chosen for.
    """
    largest = _largest_model(coded, kinds)
    aims = MAIN_QUADRATIC in (spec.get("aim"), spec["model"]) and spec.get("aim") != "interactions"
    if not aims or largest == "quadratic" or len(kinds) > MAX_INTERACTION_FACTORS:
        return largest
    n_terms, rank = _model_rank(coded, kinds, MAIN_QUADRATIC)
    return MAIN_QUADRATIC if rank == n_terms else largest


def _optimal_runs(frame: pd.DataFrame, formula: str, n_new: int, region: DesignRegion | None) -> dict[str, Any] | None:
    """Add ``n_new`` D-optimal runs to ``frame`` for ``formula``; None where the limits leave too little room."""
    try:
        with _listening():  # the exchange's own notes are about its budget, which the page sets
            return augment_design(
                frame,
                "add_runs_optimal",
                target_model=formula,
                n_additional_runs=n_new,
                factor_names=list(frame.columns),
                region=region,
            )
    except ValueError:
        if region is None:
            raise
        return None


def _extension(spec: dict, design: pd.DataFrame, kind: str) -> dict[str, Any] | None:  # noqa: C901, PLR0911
    """Make one extension's runs for the study, coded, with what Learn says of them; None where it does not apply.

    ``new`` holds the runs added, coded, a row each; ``label`` names them for the button, ``why`` says what they
    are for, ``said`` what the design's notes say of them once added (its ``{first}`` and ``{last}`` are the run
    order of the first and last), ``model`` is what the grown design is analyzed with, and ``blocked``
    whether they are a block of their own.
    """
    names = [f["name"] for f in spec["factors"]]
    kinds = ["categorical" if _categorical(f) else "numeric" for f in spec["factors"]]
    numeric = "categorical" not in kinds
    coded = _coded(design, spec["factors"]).to_numpy(dtype=float)
    measured = [j for j, k in enumerate(kinds) if k == "numeric"]  # a center run is at the center of these
    at_center = np.all(np.abs(coded[:, measured]) < ALIAS_TOLERANCE, axis=1) if measured else np.zeros(len(coded), bool)
    away = coded[~at_center]
    two_level = len(away) > 0 and bool(np.all(np.abs(np.abs(away) - 1) < ALIAS_TOLERANCE))
    blocks = len(set(design[BLOCK])) if BLOCK in design.columns and _blocked(spec) else 1
    frame = pd.DataFrame(coded, columns=names)
    info = EXTENSIONS[kind]
    out: dict[str, Any] = {"kind": kind, "blocked": info["blocked"]}
    if kind == "foldover":
        if not two_level or not _mains_aliased(away):
            return None
        result = augment_design(frame[~at_center], "foldover", factor_names=names)
        out |= {
            "label": f"Fold the design over: {len(away)} runs",
            "why": (
                "Main effects are aliased, in full or in part, with two-factor interactions, so a large effect may "
                "belong to an interaction. The design folded over, each run again with every setting switched to "
                "its other end, separates every main effect from the two-factor interactions."
            ),
            "said": "Runs {first} to {last} fold the design over: each is a run made before, every setting switched.",
        }
    elif kind == "axial":
        # Past MAX_INTERACTION_FACTORS factors the page fits no full quadratic model, so the runs are not looked at.
        fits = (
            estimable_models(coded, kinds)
            if numeric and two_level and 2 <= len(names) <= MAX_INTERACTION_FACTORS
            else {}
        )
        if not fits.get("interactions") or fits.get("quadratic"):
            return None
        result = augment_design(frame, "upgrade_to_rsm", alpha="face_centered", factor_names=names)
        n_axial, n_center = 2 * len(names), len(result["new_runs"]) - 2 * len(names)
        centres = f" and {n_center} center run{'s' if n_center != 1 else ''}" if n_center else ""
        out |= {
            "label": f"Add {n_axial} axial runs{centres}",
            "why": (
                "The runs are at two levels, so the model cannot hold the squares that curvature needs. Axial runs "
                f"on the faces of the ranges{', with runs at the center,' if n_center else ''} make the design a "
                "face-centered central composite design, which fits the full quadratic model."
            ),
            "said": (
                "Runs {first} to {last} are axial runs on the faces of the ranges"
                + (" and runs at the center" if n_center else "")
                + ": with the runs before, a face-centered central composite design."
            ),
        }
    elif kind == "center":
        if not numeric or not two_level or at_center.any() or blocks > 1:
            return None
        result = augment_design(frame, "add_center_points", n_additional_runs=EXTRA_CENTER_RUNS, factor_names=names)
        out |= {
            "label": f"Add {EXTRA_CENTER_RUNS} center runs",
            "why": (
                "No run is at the center of the ranges. Runs there show whether the response curves between the low "
                f"and high settings, and their repeats estimate the noise. {CENTER_SHIFT}"
            ),
            "said": "Runs {first} to {last} are at the center of the ranges, to test for curvature. " + CENTER_SHIFT,
        }
    elif kind == "optimal":
        if not numeric:  # the exchange takes every factor as numeric
            return None
        # A study of more than MAX_INTERACTION_FACTORS factors aims at the main effects, whatever its spec says.
        aim = (spec.get("aim") or spec["model"]) if len(names) <= MAX_INTERACTION_FACTORS else MODELS[0]
        target = aim if aim in MODEL_WORDS else spec["model"] if spec["model"] in MODEL_WORDS else MODELS[0]
        n_terms, rank = _model_rank(coded, kinds, target)
        # Where the axial runs fit a quadratic model, they keep the runs on a few levels.
        if rank == n_terms or (target == "quadratic" and _extension(spec, design, "axial") is not None):
            return None
        formula = _comparison_formula(target, names, []) if target == MAIN_QUADRATIC else target
        result = _optimal_runs(frame, formula, n_terms - rank + SPARE_RUNS, _spec_region(spec))
        if result is None:
            return None
        n_new = len(result["new_runs"])
        out |= {
            "label": f"Add {n_new} runs for the {MODEL_WORDS[target]} model",
            "why": (
                f"The design cannot fit the {MODEL_WORDS[target]} model the study aims to learn. {n_new} runs chosen "
                "for that model (D-optimal), the runs made so far kept as they are, let it be fitted, with runs to "
                "spare to estimate the noise."
            ),
            "said": f"Runs {{first}} to {{last}} are chosen to fit the {MODEL_WORDS[target]} model (D-optimal).",
        }
    else:  # replicate
        model = spec["model"] if spec["model"] in MODEL_WORDS else MODELS[0]
        spare = _spare_runs(coded, kinds, model, design[BLOCK] if blocks > 1 else None)
        if spare >= SPARE_FOR_NOISE:
            return None
        result = augment_design(frame, "replicate", factor_names=names)
        beside = ", with the blocks," if blocks > 1 else ""
        out |= {
            "label": f"Make the {len(coded)} runs again",
            "why": (
                f"The {MODEL_WORDS[model]} model{beside} leaves {spare} run{'s' if spare != 1 else ''} to "
                "estimate the noise. "
                "Every run made again estimates it from the repeats, and halves the variance of every coefficient."
            ),
            "said": "Runs {first} to {last} make every run of the design again.",
        }
    out["new"] = pd.DataFrame(result["new_runs"], columns=names).to_numpy(dtype=float)
    out["model"] = _grown_model(spec, np.vstack([coded, out["new"]]), kinds)
    return out


def _mains_aliased(coded: np.ndarray) -> bool:
    """Say whether a main effect is correlated, in full or in part, with a two-factor interaction in these runs."""
    k = coded.shape[1]
    pairs = [coded[:, i] * coded[:, j] for i, j in itertools.combinations(range(k), 2)]
    if not pairs:
        return False
    mains, products = coded - coded.mean(axis=0), np.column_stack(pairs)
    products -= products.mean(axis=0)
    norms_m, norms_p = np.linalg.norm(mains, axis=0), np.linalg.norm(products, axis=0)
    keep_m, keep_p = norms_m > ALIAS_TOLERANCE, norms_p > ALIAS_TOLERANCE
    r = (mains[:, keep_m] / norms_m[keep_m]).T @ (products[:, keep_p] / norms_p[keep_p])
    return bool(r.size) and float(np.abs(r).max()) > ALIAS_TOLERANCE


# --------------------------------------------------------------------------- JSON entry points
def api_catalogue(payload: str = "{}") -> str:
    """JSON wrapper around :func:`catalogue`."""
    return _reply(catalogue, payload)


def api_make_design(payload: str) -> str:
    """JSON wrapper around :func:`make_design`."""
    return _reply(make_design, payload)


def api_analyze(payload: str) -> str:
    """JSON wrapper around :func:`analyze`."""
    return _reply(analyze, payload)


def api_simulate(payload: str) -> str:
    """JSON wrapper around :func:`simulate`."""
    return _reply(simulate, payload)


def api_analyze_runs(payload: str) -> str:
    """JSON wrapper around :func:`analyze_runs`."""
    return _reply(analyze_runs, payload)


def api_workbook(payload: str) -> str:
    """JSON wrapper around :func:`workbook`."""
    return _reply(workbook, payload)


def api_simpler_model(payload: str) -> str:
    """JSON wrapper around :func:`simpler_model`."""
    return _reply(simpler_model, payload)


def api_plots(payload: str) -> str:
    """JSON wrapper around :func:`plots`."""
    return _reply(plots, payload)


def api_read_table(payload: str) -> str:
    """JSON wrapper around :func:`read_table`."""
    return _reply(read_table, payload)


def api_import_study(payload: str) -> str:
    """JSON wrapper around :func:`import_study`."""
    return _reply(import_study, payload)


def api_read_workbook(payload: str) -> str:
    """JSON wrapper around :func:`read_workbook`."""
    return _reply(read_workbook, payload)


def api_compare_plan(payload: str) -> str:
    """JSON wrapper around :func:`compare_plan`."""
    return _reply(compare_plan, payload)


def api_compare(payload: str) -> str:
    """JSON wrapper around :func:`compare`."""
    return _reply(compare, payload)


def api_candidates(payload: str) -> str:
    """JSON wrapper around :func:`candidates`."""
    return _reply(candidates, payload)


def api_correlations(payload: str) -> str:
    """JSON wrapper around :func:`correlations`."""
    return _reply(correlations, payload)


def api_relabel(payload: str) -> str:
    """JSON wrapper around :func:`relabel`."""
    return _reply(relabel, payload)


def api_limits(payload: str) -> str:
    """JSON wrapper around :func:`limits`."""
    return _reply(limits, payload)


def api_best_settings(payload: str) -> str:
    """JSON wrapper around :func:`best_settings`."""
    return _reply(best_settings, payload)


def api_balance(payload: str) -> str:
    """JSON wrapper around :func:`balance`."""
    return _reply(balance, payload)


def api_trade_offs(payload: str) -> str:
    """JSON wrapper around :func:`trade_offs`."""
    return _reply(trade_offs, payload)


def api_target_settings(payload: str) -> str:
    """JSON wrapper around :func:`target_settings`."""
    return _reply(target_settings, payload)


def api_solve_for(payload: str) -> str:
    """JSON wrapper around :func:`solve_for`."""
    return _reply(solve_for, payload)


def api_specification(payload: str) -> str:
    """JSON wrapper around :func:`specification`."""
    return _reply(specification, payload)


def api_next_runs(payload: str) -> str:
    """JSON wrapper around :func:`next_runs`."""
    return _reply(next_runs, payload)


def api_suggest_runs(payload: str) -> str:
    """JSON wrapper around :func:`suggest_runs`."""
    return _reply(suggest_runs, payload)


def api_add_runs(payload: str) -> str:
    """JSON wrapper around :func:`add_runs`."""
    return _reply(add_runs, payload)


def api_predictors(payload: str) -> str:
    """JSON wrapper around :func:`predictors`."""
    return _reply(predictors, payload)


def api_functional(payload: str) -> str:
    """JSON wrapper around :func:`functional`."""
    return _reply(functional, payload)


def api_outside_limits(payload: str) -> str:
    """JSON wrapper around :func:`outside_limits`."""
    return _reply(outside_limits, payload)


# --------------------------------------------------------------------------- for the worker, which no page calls
def _fitting(_: dict) -> dict:
    """Import the library's analysis code, and name what the page then runs on (see :func:`_runtime`)."""
    importlib.import_module("process_improve.experiments.analysis")
    return _runtime()


def warm(payload: str = "{}") -> str:
    """Make ready what a first analysis needs, and say what the page then runs on.

    Start-up leaves out the packages a model is fitted with (:data:`ON_DEMAND`), so the page is ready as soon as a
    design can be made. The worker fetches them once it is, and then calls this: the library's analysis code is
    imported here, so a first fit waits for nothing, and the reply names statsmodels beside the packages the
    catalog found at the start, for a report to name.
    """
    return _reply(_fitting, payload)
