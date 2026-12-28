Experimental Strategy Recommendation
=====================================

Before running any experiments, the most important question is: *"How should
I plan my experimental program?"*  The ``recommend_strategy`` function answers
this by generating a complete multi-stage experimental plan - screening,
optimization, and confirmation - using deterministic decision rules collected
from textbooks and the NIST e-Handbook.

The recommender is fully deterministic: identical inputs always produce
identical outputs.  There is no randomness and no LLM - just ~50 codified
rules that encode best practices from the DOE literature.

When to Use This Tool
---------------------

- **Before your first experiment** - plan the entire workflow upfront so that
  budget and time are spent efficiently.
- **When you have many candidate factors** - the tool decides whether a
  screening stage is needed and which design to use.
- **When budget is limited** - it allocates runs across stages to maximize
  information per experiment.
- **When working in a specialized domain** - domain-specific templates
  (fermentation, cell culture, pharma, etc.) adjust design choices and
  center-point requirements automatically.

Concepts
--------

Multi-stage workflows
~~~~~~~~~~~~~~~~~~~~~

Most experimental programs follow a three-stage sequence:

1. **Screening** - Identify the vital few factors from many candidates.
   Typical designs: Definitive Screening Design (DSD), Plackett-Burman, or
   fractional factorial. Four or more mixture components get Snee and
   Marquardt's mixture screening design (``"mixture_screening"``), also in a
   region that upper bounds or constraints cut; a region in pieces, which a
   ``min_when_used`` makes, gets a D-optimal mixture design. Component bounds
   or constraints that no blend meets, or that one blend only meets, are
   refused.
2. **Optimization** - Fit a response surface model for the significant
   factors.  Typical designs: face-centered Central Composite Design (CCD),
   Box-Behnken, or D-optimal.
3. **Confirmation** - Run replicates at the predicted optimum to verify
   that the model predictions hold.

Each stage has *transition rules* that tell you what to do next based on
the results.  For example, after screening:

- 0–1 significant factors found: broaden factor ranges or check the
  measurement system.
- 2–5 significant factors: proceed to optimization.
- 6+ significant factors: sub-group factors or run additional screening.
- Curvature detected at center points: proceed to optimization. The plan
  counts that stage as a new design, complete with its own two-level runs.

Six or more continuous factors are screened with a DSD by default. Its main
effects are orthogonal to every two-factor interaction and square, whereas in a
12-run Plackett-Burman design each interaction biases the main effects of the
factors outside it by a third of its size, which can hide a real factor. The DSD
gets the center runs that leave its analysis (``analyze_omars``) four degrees of
freedom for error; under a budget too tight for them, it keeps only its own.

Conditional stages
~~~~~~~~~~~~~~~~~~

An optimization stage is often not needed. When the screening design can test
for curvature (a DSD, or a two-level design with center runs), the optimization
stage after it is *conditional*: ``stage["conditional"]`` is ``True`` and
``stage["run_if"]`` names the evidence that calls for it and the analysis that
gives that evidence. Without that evidence, the screening model already locates
the best settings and the study goes straight to confirmation.
``minimum_total_runs`` counts the runs when no conditional stage is called for,
and ``total_estimated_runs`` counts them all. A screening design that cannot
test for curvature, such as a Plackett-Burman design with a categorical factor,
is followed by an optimization stage that is always run.

Budget allocation
~~~~~~~~~~~~~~~~~

When a budget is specified, runs are allocated across stages by this
library's own rule of thumb. The first number holds without a domain, and the
range covers the domain templates:

- **Screening**: 34% of the budget (30 to 39%)
- **Optimization**: 56% of the budget (51 to 56%)
- **Confirmation**: 10% of the budget (10 to 15%), and at least 3 runs

The allocation does not size a stage by itself: when a plan has to shrink, the
stage furthest over its fraction takes a smaller design first.

When the plan does not fit the budget, its stages take smaller designs until
it does. Runs that this leaves over go back to the stages, the stage that lost
the most runs first: it has its larger design back when the runs hold it, and
otherwise a design of any size (an optimal design, or a mixture design of a
region that bounds or constraints cut) takes them.

Quick Start
-----------

A 7-factor fermentation problem with a budget of 40 runs:

.. code-block:: python

   from process_improve.experiments.factor import Factor, Response
   from process_improve.experiments.strategy import recommend_strategy

   factors = [
       Factor(name="Temperature", low=25, high=40, units="degC"),
       Factor(name="pH", low=5.0, high=7.5),
       Factor(name="Glucose", low=10, high=50, units="g/L"),
       Factor(name="Yeast extract", low=1, high=10, units="g/L"),
       Factor(name="Agitation", low=100, high=400, units="rpm"),
       Factor(name="Aeration", low=0.5, high=2.0, units="vvm"),
       Factor(name="Inoculum", low=2, high=10, units="%v/v"),
   ]
   responses = [Response(name="Yield", goal="maximize", units="g/L")]

   strategy = recommend_strategy(
       factors=factors,
       responses=responses,
       budget=40,
       domain="fermentation",
   )

   for stage in strategy["stages"]:
       print(f"Stage {stage['stage_number']}: {stage['stage_name']}")
       print(f"  Design: {stage['design_type']}, Runs: {stage['estimated_runs']}")
       print(f"  Purpose: {stage['purpose']}")

This outputs::

   Stage 1: Screening
     Design: plackett_burman, Runs: 11
     Purpose: Screen 7 candidate factors to identify the vital few.
   Stage 2: Optimization
     Design: ccd, Runs: 19
     Purpose: Fit quadratic response surface model for the 3 significant factors. ...
   Stage 3: Confirmation
     Design: replicates_at_optimum, Runs: 3
     Purpose: Run replicates at the predicted optimum to verify the model predictions. ...

The engine selected Plackett-Burman screening (the fermentation domain
default) with 3 center runs, a face-centered CCD for response surface
optimization, and 3 confirmation replicates - all within the 40-run budget.
The CCD is conditional on the center runs showing curvature, so the study needs
14 runs when they do not and 33 when they do.

Interpreting the Output
-----------------------

``recommend_strategy`` returns a dictionary with these keys:

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Key
     - Description
   * - ``stages``
     - Ordered list of experimental stages.  Each stage contains
       ``stage_number``, ``stage_name``, ``design_type``, ``design_params``,
       ``factors``, ``estimated_runs``, ``purpose``, ``success_criteria``,
       ``transition_rules``, ``conditional`` and ``run_if`` (see
       `Conditional stages`_).  ``design_type`` and ``design_params`` are a
       ``generate_design`` call: ``generate_design(factors,
       design_type=stage["design_type"], **stage["design_params"])`` builds the
       stage.  The confirmation stage (``"replicates_at_optimum"``) is the
       exception: its runs are replicates at the optimum that
       ``optimize_responses`` finds.
   * - ``total_estimated_runs``
     - Sum of estimated runs across all stages, the conditional ones included.
   * - ``minimum_total_runs``
     - Sum of estimated runs across the stages that are not conditional.
   * - ``budget_allocation``
     - Dictionary mapping stage names to allocated run counts.
   * - ``reasoning``
     - Step-by-step explanation of the decision logic.
   * - ``assumptions``
     - Key assumptions underlying the recommendation (e.g. factor ranges
       are wide enough, measurement system is adequate).
   * - ``risks``
     - Potential issues and warnings (e.g. tight budget, split-plot
       requirements).
   * - ``alternative_strategies``
     - Brief descriptions of other approaches worth considering.
   * - ``strategy_id``
     - Deterministic hash of the input - same inputs always produce the
       same ID.
   * - ``domain``
     - The application domain used.
   * - ``detail_level``
     - ``"novice"`` or ``"intermediate"``.

To inspect transition rules after screening:

.. code-block:: python

   for rule in strategy["stages"][0]["transition_rules"]:
       print(f"If {rule['condition']}:")
       print(f"  -> {rule['action']}")
       print(f"  Otherwise -> {rule['fallback']}")

Working with Budget Constraints
-------------------------------

The budget parameter controls how many total runs are available.  The engine
adjusts stage complexity accordingly:

.. code-block:: python

   for b in [60, 25, 20, None]:
       result = recommend_strategy(
           factors=factors, responses=responses, budget=b, domain="fermentation"
       )
       designs = [stage["design_type"] for stage in result["stages"]]
       print(f"Budget={str(b):>4s}: {result['total_estimated_runs']:>2d} runs, {designs}")

::

   Budget=  60: 33 runs, ['plackett_burman', 'ccd', 'replicates_at_optimum']
   Budget=  25: 23 runs, ['dsd', 'replicates_at_optimum']
   Budget=  20: 20 runs, ['dsd', 'replicates_at_optimum']
   Budget=None: 33 runs, ['plackett_burman', 'ccd', 'replicates_at_optimum']

With a tight budget, the engine changes the designs, not only their run
counts: it drops center points, replaces a stage's design with a smaller one
(a Plackett-Burman screen, a D-optimal quadratic design), and plans a single
Definitive Screening Design when separate screening and optimization stages
cannot fit. It plans that DSD too, for six or more factors, when the reduction
would take the center runs out of the screening design: the optimization stage
would then have to be run whatever the screening showed, and one DSD both
screens and tests for curvature. The budget must hold the conditional stages
too, since the screening may call for them. ``estimated_runs`` is always the size of the design the
stage's ``design_params`` build, and ``result["risks"]`` says what was
reduced, or that the budget is below the smallest plan. When ``budget=None``,
the ideal designs are used without constraint.

Using Prior Knowledge
---------------------

If you already know something about which factors matter, pass a free-text
description via the ``prior_knowledge`` parameter.  The engine parses
keywords to set a confidence level:

- **High confidence** (0.9): "confirmed", "validated", "published",
  "well-established"
- **Medium confidence** (0.7): "literature suggests", "preliminary data",
  "pilot study"
- **Low confidence** (0.4): "suspect", "expected", "based on theory"
- **No knowledge** (0.1): "no prior data", "first time", "exploratory"

High confidence (>= 0.8 with supporting data) skips the screening stage
entirely:

.. code-block:: python

   # No prior knowledge - full screening
   s1 = recommend_strategy(factors=factors, budget=40, domain="fermentation")
   print(f"No prior: {len(s1['stages'])} stages")

   # Low confidence - still screens
   s2 = recommend_strategy(
       factors=factors,
       budget=40,
       domain="fermentation",
       prior_knowledge="We suspect Temperature and pH are important.",
   )
   print(f"Low confidence: {len(s2['stages'])} stages")

   # High confidence - screening skipped
   s3 = recommend_strategy(
       factors=factors,
       budget=40,
       domain="fermentation",
       prior_knowledge=(
           "Published and validated results confirm Temperature " "and pH are significant."
       ),
   )
   print(f"High confidence: {len(s3['stages'])} stages")

::

   No prior: 2 stages
   Low confidence: 2 stages
   High confidence: 2 stages

(With no response to optimize, the first two plans are a screening and a confirmation
stage. The third is an optimization of the two factors named, and a confirmation.)

Domain-Specific Strategies
--------------------------

The ``domain`` parameter selects a domain template that adjusts screening
design preferences, RSM design choices, center-point counts, and budget
weights.  Eight domains are available:

.. list-table::
   :widths: 22 30 48
   :header-rows: 1

   * - Domain
     - Screening / RSM preference
     - Notes
   * - ``"fermentation"``
     - Plackett-Burman / CCD
     - Five center points in the CCD for biological variability, when the budget holds them.
   * - ``"cell_culture"``
     - DSD / Box-Behnken
     - Minimizes runs for expensive, slow experiments (14–21 days).
   * - ``"pharma_formulation"``
     - DSD / Face-centered CCD
     - ICH QbD guidelines; the models can support a design space, which may be proposed.
   * - ``"food_science"``
     - Fractional factorial / BBD
     - Mixture handling; avoids extreme factor combinations.
   * - ``"extraction"``
     - Fractional factorial / CCD
     - Strongly quadratic responses; a rotatable CCD where the ranges are not hard limits.
   * - ``"analytical_method"``
     - Fractional factorial / CCD
     - AQbD / ICH Q2/Q14; names a robustness study, which it does not schedule.
   * - ``"bioprocess"``
     - Plackett-Burman / CCD
     - Scale-up considerations for bench-to-production transfer.
   * - ``"general"``
     - Rule-engine defaults
     - No domain-specific adjustments.

Comparing two domains on the same factors shows how design choices differ:

.. code-block:: python

   for domain in ["fermentation", "cell_culture"]:
       result = recommend_strategy(factors=factors, budget=40, domain=domain)
       screening = result["stages"][0]
       print(
           f"{domain:>15s}: {screening['design_type']}, "
           f"{screening['estimated_runs']} screening runs"
       )

::

   fermentation: plackett_burman, 11 screening runs
   cell_culture: dsd, 20 screening runs

Fermentation uses Plackett-Burman (efficient, many-factor screening, here with
3 center runs), while
cell culture uses a Definitive Screening Design because it combines screening
and curvature detection in a single stage - saving an entire experimental
cycle when each run takes 2–3 weeks.

Hard-to-Change Factors
----------------------

When some factors are expensive or time-consuming to reset between runs
(e.g. reactor temperature, equipment configuration), flag them with
``hard_to_change_factors``.  ``generate_design`` builds split-plot structure in
the optimal designs, so each stage that contains a hard-to-change factor becomes
a D-optimal split-plot design of the same size, with ``hard_to_change`` naming
its whole-plot factors:

.. code-block:: python

   result = recommend_strategy(
       factors=factors,
       responses=responses,
       budget=40,
       domain="fermentation",
       hard_to_change_factors=["Temperature"],
   )

   for stage in result["stages"]:
       params = stage["design_params"]
       if "hard_to_change" in params:
           print(f"{stage['stage_name']}: {stage['design_type']}, {params['model_type']} model")
           print(f"  Whole-plot (hard to change): {params['hard_to_change']}")

::

   Screening: d_optimal, main_effects model
     Whole-plot (hard to change): ['Temperature']
   Optimization: d_optimal, quadratic model
     Whole-plot (hard to change): ['Temperature']

With split-plot designs, runs are grouped within whole-plot factor levels
to minimize the number of hard-to-change factor resets. The design records each
run's whole plot in a ``WholePlot`` column. The output risks include a reminder
that standard ANOVA gives incorrect p-values for split-plot experiments: runs in
one whole plot share its error, so ordinary least squares makes the
hard-to-change factors look more significant than they are. Analyze the results
with ``analysis_type="split_plot"``, a restricted maximum likelihood (REML) fit
that tests each factor against the right error; see :ref:`split-plot-analysis`.

Multiple Responses
------------------

When optimizing for more than one response, define each with its own goal:

.. code-block:: python

   responses = [
       Response(name="Yield", goal="maximize", units="g/L"),
       Response(name="Purity", goal="maximize", units="%"),
       Response(name="Cost", goal="minimize", units="USD/kg"),
   ]

   result = recommend_strategy(
       factors=factors,
       responses=responses,
       budget=40,
       domain="fermentation",
   )

The strategy structure is the same - the engine plans the experimental
stages needed to build models for all responses simultaneously.  After
running the experiments, fit each response with
:func:`~process_improve.experiments.analyze_experiment` and
``coding="coded"``, and pass the results to
:func:`~process_improve.experiments.optimize_responses` with desirability
functions to find the best trade-off across responses.
:ref:`reading-an-optimum` draws the result.

The optimizer evaluates the models at coded settings, from -1 to +1, so it
needs coefficients on that scale. Fitted in actual units (degrees, minutes,
bar), a model's coefficients would be searched over -1 to +1 of those units,
so the optimizer refuses them and says how to refit. Coded coefficients
carry the ranges they were coded from, so the optimum comes back in actual
units as well. When the data's extremes are not the levels that should be
-1 and +1, as with a central composite design's axial runs, give the ranges
instead: ``coding={"T": {"low": 150, "high": 200}, ...}``.

The reverse question is which settings give results inside a specification,
such as a yield from 78 to 82 with an impurity of 0.5 at most.
:func:`~process_improve.experiments.feasible_region` takes the same models, a
window for each response and the settings to judge, and says at each setting
whether every prediction is inside its window, and how probable it is that one
new run there meets them all:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from process_improve.experiments import feasible_region

   def model(name, intercept, a, b):
       """One response's model in coded units, as ``optimize_responses`` takes it."""
       terms = {"Intercept": intercept, "A": a, "B": b}
       coefficients = [{"term": term, "coefficient": value} for term, value in terms.items()]
       return {"response_name": name, "factor_names": ["A", "B"], "coefficients": coefficients}

   models = [model("yield", 80.0, 4.0, -3.0), model("impurity", 0.4, 0.2, 0.1)]
   axis = np.linspace(-1, 1, 41)  # coded settings, over two factors
   grid = pd.DataFrame({"A": np.repeat(axis, 41), "B": np.tile(axis, 41)})
   region = feasible_region(models, {"yield": (78, 82), "impurity": (None, 0.5)}, grid)
   print(f"{region['feasible'].mean():.0%} of the ranges meets the specification")

::

   33% of the ranges meets the specification

The ``probability`` column needs what the scatter of a new run is worked from,
which a model holds as ``"mse_residual"``, ``"df_residual"`` and
``"unscaled_covariance"`` (the inverse of ``X'X``, which a statsmodels fit
holds as ``normalized_cov_params``). A result of
``analyze_experiment(..., analysis_type="coefficients")`` holds all three, so
it is passed as it is. With them, ``grid[region["probability"] >= 0.9]`` is
where a new run meets the specification nine times in ten. Without them the
region is still found, and the probability is NaN.

Responses measured on the same run often have errors that move together, and
two windows are then likelier to be met together, or missed together, than
their separate chances multiplied say. ``residual_correlation`` takes the
correlation of the responses' errors, which the correlation of the models'
residuals estimates when the fits leave several degrees of freedom, and the
probability allows for it.

See Also
--------

- :doc:`/api/experiments` - Full API reference for all DOE functions.
- :func:`~process_improve.experiments.generate_design` - Generate the actual
  design matrix once you know which design to use.
- :func:`~process_improve.experiments.analyze_experiment` - Analyze the
  results after running experiments.
- :func:`~process_improve.experiments.optimize_responses` - Find optimal
  factor settings for single or multiple responses.
- :func:`~process_improve.experiments.feasible_region` - Find the settings
  that meet a specification window on every response, and how surely.
