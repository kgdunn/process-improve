Evaluating Design Quality
=========================

Once you have a candidate design, the next question is: *"How good is it for
the model I intend to fit?"*  The :func:`~process_improve.experiments.evaluate_design`
function answers this by computing a complete, model-aware set of quality
metrics from the design matrix and a chosen model.  A single call can fully
characterize a response-surface design: its efficiency, where it predicts well
or badly, how its coefficients are correlated, and what bias it carries from
terms left out of the model.

Every metric is computed against the *model you specify*, not against the
design in isolation.  A design that is excellent for a main-effects model can
be poor for a full quadratic model, so the model always comes first.

When to Use This Tool
---------------------

- **Comparing candidate designs** - score Box-Behnken, central composite,
  definitive screening, OMARS, and optimal designs on the same footing before
  committing runs.
- **Checking a design against a reduced model** - verify that an explicit
  formula (for example main effects plus pure quadratics) is estimable and
  well-conditioned.
- **Diagnosing where a design predicts poorly** - the fraction-of-design-space
  (FDS) curve shows the spread of prediction variance across the whole region,
  not just at the design points.
- **Quantifying bias** - the alias matrix reports how much omitted two-factor
  interactions would bias the fitted coefficients.

Quick Start
-----------

.. code-block:: python

   from process_improve.experiments import generate_design, evaluate_design, Factor

   factors = [Factor(name=n, low=-1, high=1) for n in "ABCDE"]
   design = generate_design(factors, design_type="box_behnken", n_center_points=6)

   # A reduced model: main effects plus pure quadratics (no two-factor interactions).
   model = "A+B+C+D+E+I(A**2)+I(B**2)+I(C**2)+I(D**2)+I(E**2)"

   metrics = evaluate_design(
       design,
       model=model,
       metric=["d_efficiency", "a_optimality", "e_optimality", "fds"],
   )

To compute every available metric in one call, pass ``metric="all"`` or use the
:func:`~process_improve.experiments.evaluate_all` convenience wrapper:

.. code-block:: python

   from process_improve.experiments import evaluate_all

   everything = evaluate_all(design, model=model)

The Metrics
-----------

Optimality and efficiency
~~~~~~~~~~~~~~~~~~~~~~~~~~~

These summarize the information matrix :math:`X^\top X` for the fitted model.

- ``d_efficiency`` - :math:`100 \cdot \det(X^\top X)^{1/p} / N`; overall
  information content (higher is better).
- ``a_optimality`` - :math:`\operatorname{trace}((X^\top X)^{-1})`, the sum of the
  coefficient variances (**lower** is better).  Reported alongside an
  ``a_efficiency`` score for parity with ``d_efficiency``.

  The D-, A- and E-efficiencies are 100 for a design whose model columns are orthogonal with
  entries of size 1. No design for a model with squares reaches that, none for a mixture in
  proportions comes near it (a good one can score 4), and runs outside -1 to +1 change what it can
  be. So they compare designs of the same model and coding, and do not grade one; for a mixture, and
  for runs outside, a note says so. The G-efficiency keeps its meaning for every model.
- ``e_optimality`` - the smallest eigenvalue of :math:`X^\top X`, the
  worst-estimated direction in parameter space (**higher** is better).
- ``vif`` - variance inflation factor per term; how much each coefficient
  variance is inflated by non-orthogonality. With ``random_effects`` it is still that alone: 1
  for every term of an orthogonal split-plot design, whose costlier whole-plot factor shows in
  ``estimation_efficiency``.
- ``estimation_efficiency`` - per term, the relative standard error
  :math:`\sqrt{c_{jj}}` (the coefficient's standard error in units of :math:`\sigma`,
  known before any run is made), and how much longer its confidence interval is than in
  an ideal design with as many runs, :math:`\sqrt{N c_{jj}} - 1`, with
  :math:`c = (X^\top X)^{-1}`. The VIF sees only correlation between terms; this also
  sees spread. Each main effect of the 15-run three-factor Box-Behnken design has a VIF
  of 1, yet a confidence interval 37% longer than ideal, because each factor is at its
  low or high setting in only 8 of the 15 runs: :math:`1 / c_{jj} = 8`, so the design
  estimates each main effect as well as an ideal 8-run design would. With ``sigma`` given,
  ``standard_error`` is the relative standard error times it. A label factor of three or more
  levels is in orthogonal contrasts here, not the effect coding a fit reports; pass
  ``categorical_coding="effect"`` for the standard errors of those coefficients.
- ``condition_number`` - conditioning of the model matrix.
- ``scaled_condition_number`` - the same with each column scaled to unit length, so
  the factors' units do not count: 1 for orthogonal columns. For a model the design cannot
  fit, both are ``None`` with a note, as the efficiencies are.
- ``information_matrix`` - :math:`X^\top X` itself, entry by entry, with what is
  read from it: its determinant, the D-criterion :math:`\det(X^\top X)^{1/p}`, the
  eigenvalues and the E-criterion, the rank of :math:`X` and the residual degrees of
  freedom :math:`N - \operatorname{rank}(X)`, and for an estimable model the inverse,
  whose entries are the coefficients' variances and covariances in units of
  :math:`\sigma^2`, its trace (the A-criterion) and that trace over :math:`p`. It needs
  no responses, so a design's residual degrees of freedom are known before it is run.
- ``estimable_interactions`` - how many of the two-factor interactions left out of the
  model the design can estimate beside it: the rank the omitted interaction columns add
  to :math:`X`.

Split-plot and two-way split-plot designs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a split-plot design the runs that share a setting of the hard-to-change factors (a
whole plot) are correlated, and in a two-way split-plot (strip-plot) design the runs that
share a row or a column are; ordinary least squares then misstates the variances. Pass
``random_effects``, mapping each column that labels a random effect's groups to its
variance over the run variance :math:`\eta_k`. Every metric then uses the generalized
least squares information :math:`X^\top V^{-1} X`, with
:math:`V = I + \sum_k \eta_k Z_k Z_k^\top` and :math:`Z_k` the indicators of effect
:math:`k`'s groups, in place of :math:`X^\top X`. The variances are in units of the run
variance, as commercial software reports them. The ``"power_curve"``, ``"fds_plot"`` and
``"prediction_variance"`` plots of :func:`~process_improve.experiments.visualization.api.visualize_doe`
take the same ``random_effects``, so a split-plot design's power curve shows the power that
``evaluate_design`` reports.

.. code-block:: python

   import itertools

   import pandas as pd

   # A 2^3 twice, in four whole plots: A is hard to change, B and C change from run to run.
   split_plot = pd.DataFrame(
       [{"WholePlot": wp, "A": a, "B": b, "C": c}
        for wp, a in enumerate([-1, 1, -1, 1]) for b, c in itertools.product([-1, 1], repeat=2)]
   )
   evaluate_design(
       split_plot,
       model="A * B * C",
       metric=["information_matrix", "average_prediction_variance"],
       random_effects={"WholePlot": 1.0},
   )

   # A two-way split-plot design: x1 set on four rows, x2 on four columns, every row in every column.
   strip_plot = pd.DataFrame(
       [{"Row": r, "Column": c, "x1": x1, "x2": x2}
        for (r, x1), (c, x2) in itertools.product(enumerate([-1, 1, -1, 1]), enumerate([-1, -1, 1, 1]))]
   )
   evaluate_design(strip_plot, model="x1 * x2", metric="information_matrix",
                   random_effects={"Row": 1.0, "Column": 1.0})

Correlation between columns
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``column_correlation`` is the Pearson correlation between every pair of columns: the terms of
the model, then the terms outside it that ``alias_terms`` names (the two-factor interactions
the model leaves out, and with ``alias_terms="quadratic"`` the squares too). It is the matrix
that a colour map of correlations draws, and it answers the two questions asked first of a
screening design: is one main effect correlated with another, and is a main effect correlated
with an interaction that the model leaves out?

.. code-block:: python

   # The 12-run Plackett-Burman design in 11 factors: its first run, moved along by one
   # place for each of the next ten, and a last run with every factor low.
   first = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]
   screening = pd.DataFrame(
       [first[-i:] + first[:-i] for i in range(11)] + [[-1] * 11], columns=list("ABCDEFGHJKL")
   )
   found = evaluate_design(screening, model="main_effects", metric="column_correlation")
   found = found["column_correlation"]
   print(found["max_abs_r_main_effects"])                 # 0.0
   print(round(found["max_abs_r_model_and_alias"], 3))    # 0.333

The 11 main effects are orthogonal to each other, and each is correlated at 1/3 with the 45
interactions of the other factors. The result has:

- ``terms``: the ``model_terms`` (without the intercept), then the ``alias_terms``;
- ``matrix``: the correlations, from -1 to +1, in that order;
- ``max_abs_r``: the largest size between two different terms, with
  ``max_abs_r_main_effects`` between two main effects and ``max_abs_r_model_and_alias``
  between a term of the model and a term outside it;
- ``constant_terms``: the terms that do not vary over the runs, such as each square of a
  two-level design. They have no correlation: their entries of the matrix are ``None``.

A covariate, a block or a time trend named in the model is a column like any other, counted
with the main effects. A categorical factor of three or more levels is coded in orthogonal
contrasts, as for the alias matrix, so a design that runs every level equally often has
uncorrelated columns for it. The metric needs no inverse of :math:`X^\top X`: it is there for a
design of fewer runs than terms, where the alias matrix is not.

Term correlation
~~~~~~~~~~~~~~~~~

``correlation`` summarizes the pairwise correlation among the *second-order*
terms (pure quadratics and two-factor interactions).  It first residualizes each
second-order column against the intercept and the main effects, so it measures what two
second-order terms have in common beyond the first-order model, and does not change when a
factor's coding is shifted.  The plain correlation of the columns does change then; it is in
``column_correlation``, and is the max :math:`|r|` that ``compare_designs`` reports.  The two
agree when the second-order columns are orthogonal to the main effects.  A square at two levels does
not vary, so it has no correlation, nor has an interaction that the main effects reproduce: its entries
are ``None`` and a note names it.  It returns ``max_abs_r``,
``mean_abs_r``, the full ``matrix``, and ``by_pair``: the largest and the mean
:math:`|r|`, and the number of pairs, for each kind of pair Jones and Nachtsheim
(2011) tabulate for definitive screening designs: ``two_squares``,
``square_and_own_interaction``, ``square_and_other_interaction`` and
``two_interactions``. Under the full quadratic model of a DSD this is their Table 3.

Correlation of estimates
~~~~~~~~~~~~~~~~~~~~~~~~

``estimate_correlation`` compares what the fit *estimates* rather than the columns:
:math:`r_{ij} = c_{ij} / \sqrt{c_{ii} c_{jj}}` with :math:`c = (X^\top X)^{-1}`, for the
model's second-order terms. A large :math:`|r_{ij}|`
means the runs cannot tell the two effects apart, so an active square can show up as an
interaction. It returns ``terms``, ``matrix`` and ``by_pair``, the same summary by kind of pair
as ``correlation``. A definitive screening design cannot fit the full quadratic model in all its
factors, so its estimates are compared in the projections onto three factors, where it can (Jones
and Nachtsheim's Table 4):

.. code-block:: python

   from process_improve.experiments import Factor, evaluate_projections, generate_design

   dsd = generate_design([Factor(name=f"x{i}", low=-1, high=1) for i in range(1, 7)], "dsd")
   found = evaluate_projections(dsd, 3, model="quadratic", metric="estimate_correlation")
   first = found["projections"][0]["metrics"]["estimate_correlation"]
   first["by_pair"]["square_and_other_interaction"]["mean_abs_r"]  # 0.483

Alias (bias) matrix
~~~~~~~~~~~~~~~~~~~~~

``alias_matrix`` generalizes the two-level alias structure to any design and
model.  Given the fitted model :math:`X_1` and a set of potential extra terms
:math:`X_2` (by default the two-factor interactions *not* already in the
model), it computes

.. math::

   A = (X_1^\top X_1)^{-1} X_1^\top X_2,

so the expected fitted coefficients are biased as
:math:`\mathbb{E}[b_1] = \beta_1 + A\,\beta_2`.  The result reports the matrix,
the worst single bias (``max_abs``), the maximum over the main-effect rows
(``max_abs_main_effect_rows``), and the Frobenius norm.

Prediction variance and the FDS curve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``prediction_variance`` is the leverage :math:`d(x) = x^\top (X^\top X)^{-1} x`
*at the design runs*.  ``fds`` instead samples :math:`d(x)` over the **whole
design region**, giving the fraction-of-design-space distribution.  From the
same region sample it reports:

- ``average_prediction_variance`` - the region average (I / V-optimality),
- ``max_prediction_variance`` - the region maximum (G-optimality), in
  :math:`\sigma^2` units,
- the run-count-scaled SPV variants (each multiplied by ``N``), and
- a coarse 11-point ``quantiles`` summary.

The ``average_prediction_variance`` and ``g_efficiency`` metrics are derived from
this same region machinery, so by default they are consistent with the ``fds`` payload,
which always reads the sample whatever ``integration`` and ``max_search`` are.

Two options make the region average and maximum exact rather than sampled:

- ``integration="exact"`` works out the average prediction variance as
  :math:`\operatorname{trace}((X^\top X)^{-1} W)`, with :math:`W` the region's moment
  matrix, by quadrature. It is exact for a model of degree up to four, and independent
  of the random sample. Over the cube the quadrature is Gauss-Legendre. Over a mixture
  region, or a region with linear constraints, the region is cut into simplices and
  each takes a rule that is exact for polynomials (Grundmann and Moeller, 1978). The
  model's degree is read from its formula, and the smallest rule that is exact for it is
  used.
- ``max_search="optimize"`` climbs from the best sampled and corner points by a compass
  search inside the cube, or inside the ball when ``region="spherical"``. The largest
  prediction variance of a quadratic model can
  lie inside a face or an edge, where a sample can miss it and overstate the
  G-efficiency, by more with more factors and fewer samples. Over a region with constraints there is no such search, and a note says so.

.. code-block:: python

   exact = evaluate_design(
       design,
       model=model,
       metric=["average_prediction_variance", "g_efficiency", "information_matrix"],
       integration="exact",
       max_search="optimize",
   )

A mixture design carries its region, so the same option gives the exact average over
the blends the components' bounds allow:

.. code-block:: python

   blend_factors = [Factor(name=name, type="mixture", low=0.0, high=0.7) for name in ("resin", "filler", "solvent")]
   blend_design = generate_design(blend_factors, design_type="mixture", model_type="quadratic", budget=9, random_state=1)
   blend_exact = evaluate_design(
       blend_design, model="quadratic", metric="average_prediction_variance", integration="exact"
   )
   print(round(blend_exact["average_prediction_variance"], 4))   # 0.4381

The sample gives 0.4379 to 0.4386 for this design over six seeds. The exact
average is the one to compare two designs by when they differ in the third decimal.

The average is sampled, and a note says why, when it cannot be exact:

- the region has a curved constraint, a rule on a categorical factor, or a factor that
  can be left out;
- the model's formula is no polynomial of degree four or less: it has an inverse term,
  a fractional power or a function such as ``np.log``;
- the region has seven or more dimensions and is no simplex, as a mixture of eight or
  more components with upper bounds is; it could not be cut into simplices that fill
  it, which happens for some boxes of six factors with several constraints; or the
  quadrature would take more than 250,000 points.

A mixture with upper bounds on up to seven components gets the exact average in under a
second. So does a mixture of any number of components with lower bounds only, which is
a simplex.

Projections
~~~~~~~~~~~

A screening design is often judged by what it can do once most factors turn out not
to matter: the runs already made are then a design in the few that do.
:func:`~process_improve.experiments.evaluate_projections` evaluates a design on every
projection onto a given number of its factors, or on a given number from each group
of factors, and reports how many projections estimate the model (the projection
estimation capacity) and each metric's average over them:

.. code-block:: python

   from process_improve.experiments import evaluate_projections

   found = evaluate_projections(design, 3, model="quadratic", metric=["d_efficiency", "g_efficiency"])
   found["n_estimable"], found["n_projections"], found["averages"]["d_efficiency"]

Under ``model="quadratic"`` a projection's model squares only the factors it runs at
three or more levels, so a mixed-level design's two-level factors enter by their main
effects and interactions alone.

Power
~~~~~

``power`` reports the statistical power to detect each model term.  Pass
``effect_size`` for a single power value per term, or omit it for a power curve
over a range of effect sizes.  ``effect_size`` is the anticipated coefficient in
coded units, which for a two-level factor is half its high-minus-low effect.
A term with several columns, such as a categorical factor of three or more levels,
is also tested whole, by the F test that all its columns are zero, each at
``effect_size``: ``effect_power`` (or ``effect_power_curves``), keyed by term.

When the runs share ``random_effects``, each power is that of an F test against the error of
its own term: the differences between the whole plots for a factor set once for a whole plot, and
those within them for the others. The degrees of freedom are Satterthwaite's at the ratios given,
and in a balanced design those of the analysis of variance. With four whole plots a whole-plot
factor is tested on 2 degrees of freedom, so more whole plots, not more runs in each, raise its
power. A factor that uses up the whole plots has no error to be tested against, and its power is
``None``, with a note. ``analyze_experiment`` with ``whole_plot`` fits the variances by REML, which
with few whole plots often puts the one between them at zero. With four whole plots it then finds an
effect less often than the F test, in 15 of 100 experiments against 19 in one example; with six
or more the two agree. In a small strip-plot design the REML test can also find an effect more
often: in 41 of 100 experiments against 36, with 4 rows, 4 columns and a variance ratio of 0.25.

The tests estimate sigma from the runs, on the residual degrees of freedom. When the
analysis will be given sigma instead, from past records (``analyze_experiment``'s
``sigma``), pass ``sigma_known=True``: the test of each coefficient then reads the normal
distribution, not the t, and a saturated design has a power too. A term of several columns is
still tested whole on the residual, as the ANOVA tests it. The result records the choice under
``power_sigma_known``, and under ``effect_power_sigma_known`` for the terms tested whole, where it is
always ``False``: so a stored result says which test its powers are of.
``compare_designs`` and the ``"power_curve"`` plot take the same ``sigma_known``.

``replicates_for_power`` turns the question round: how many copies of the design does each
test need for its power at ``effect_size`` to reach ``target_power`` (0.8 by default)? A copy
is every run of the design, its center runs too, run in blocks and whole plots of its own: it
adds its information, and its runs less its blocks to the residual degrees of freedom. A half-sigma
coefficient in a :math:`2^3` design needs five copies, 40 runs, or four with sigma known:

.. code-block:: python

   import itertools

   import pandas as pd

   cube = pd.DataFrame(list(itertools.product((-1, 1), repeat=3)), columns=["A", "B", "C"])
   copies = evaluate_design(cube, model="main_effects", metric="replicates_for_power", effect_size=0.5)
   print(copies["replicates_for_power"]["coefficients"]["A"]["runs"])  # 40
   known = evaluate_design(
       cube, model="main_effects", metric="replicates_for_power", effect_size=0.5, sigma_known=True
   )
   print(known["replicates_for_power"]["coefficients"]["A"]["runs"])  # 32

A term of several columns, such as a categorical factor of three or more levels, is also
counted whole, under ``terms``.

``screening_power`` asks instead how likely a screening design is to find one active term of
each kind, in the model an analyst would fit to find it: Jones and Nachtsheim's (2011) six
hypotheses, a linear effect, a quadratic effect or an interaction, each tested alone among the
main effects (hypotheses 1 to 3) or in the full quadratic model of two factors (4 to 6). It
averages each test's power over every factor or pair of factors, at Table 7's coefficients of
1, 2 and 3 times sigma unless ``effect_size`` is given, and it ignores ``model``. A test that a
design cannot make is marked ``"aliased"`` (every square of a two-level design with center runs
has the same column) or ``"not estimable"``:

.. code-block:: python

   from process_improve.experiments import evaluate_design

   study = evaluate_design(dsd, metric="screening_power")["screening_power"]
   [(h["hypothesis"], h["status"], h["average_power"]) for h in study["hypotheses"]]

Fractional-factorial structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For two-level fractional factorials the tool also reports ``alias_structure``,
``confounding``, ``resolution``, ``defining_relation``, ``clear_effects``, and
``minimum_aberration`` from the generators. A fraction given as its runs, without
generators, has its ``defining_relation`` and ``resolution`` found from them: the words
whose product column is constant over the runs (center runs aside), each with its sign. A
design that is not a regular two-level fraction, such as a Plackett-Burman design or one
with axial runs, has a note that says why there is none. The relation is read from the
distinct runs, so a fraction with some runs repeated more often than others has the
relation of its distinct runs, while ``moment_aberration``, which counts every run, can
give a different resolution.

``alias_structure`` lists each set of aliased effects once, under its lowest-order member,
with each alias signed against that effect. A word of one-letter factors is written as
the textbook writes it (``BD``); longer names are joined with ``:`` (``Temp:Feed``), and
generators and the defining relation use the same form. ``max_alias_order`` (default 3)
is the most factors in an interaction a chain lists:

.. code-block:: python

   from process_improve.experiments import Factor, evaluate_design, generate_design

   factors = [Factor(name=name, low=-1, high=1) for name in "ABCDE"]
   quarter = generate_design(factors, design_type="fractional_factorial", generators=["D=AB", "E=-AC"])
   print(evaluate_design(quarter, metric="alias_structure")["alias_structure"][:3])
   # ['A = BD - CE', 'B = AD - CDE', 'C = -AE - BDE']
   print(evaluate_design(quarter, metric="alias_structure", max_alias_order=2)["alias_structure"][:3])
   # ['A = BD - CE', 'B = AD', 'C = -AE']

``clear_effects`` names the main effects and two-factor interactions that the model of all of them
determines: an effect whose column is not a linear combination of the others (a multiple
correlation with them above 0.995, a variance inflation above 100, counts as one). Each numeric
factor is first coded about its center, here and in ``alias_structure`` and ``confounding``,
so the answer does not depend on the units of the settings. The center is the setting about which the
most runs have a mirrored setting, so a run lost from a symmetric design does not move it; a tie goes to
the center nearest the middle of the range. A factor whose settings have no center of symmetry, such as
the levels 0, 1 and 10 or those of a constrained region, gets an origin by the same rule, and in a
design too small to fit every effect the clear effects depend on that origin. The components of a
mixture stay proportions. On a regular
fraction that is an effect aliased with no other main effect and no two-factor interaction. A
12-run Plackett-Burman design in 11 factors has no clear effect, a definitive screening design in
four factors or more has its main effects only, and a design of :math:`N` runs has at most
:math:`N - 1` of them. Squares are not looked at. In designs like those two, effects are aliased in part:
``alias_structure`` and ``confounding`` list full aliases only, and ``result["notes"]`` then says how many
pairs are partly aliased and how large the largest correlation is. The ``alias_matrix`` metric of the
main-effects model gives the bias, and ``column_correlation`` the correlation of each pair.

A design run in fixed blocks loses the words confounded with its blocks, and every
alias of those words. A main effect or two-factor interaction among them is the
difference between blocks, so it is not clear: ``clear_effects`` lists it under
``confounded_with_blocks``, and ``alias_structure`` and ``confounding`` end its chain
with ``Block``. A half fraction of five factors in two blocks, the blocks confounded
with ``ABC``, has ``DE = ABC + Block``: nine clear interactions, not ten. The
``resolution`` is the fraction's own and does not count the blocks. Blocks named in
``random_effects`` are not fixed blocks and confound nothing.

A factor of three or more levels is listed when any part of its effect is confounded,
however it is coded. Center runs are left out of the judgment: with center runs in
every block, a confounded effect could be estimated only from how the curvature
differs between the blocks.

Categorical factors
~~~~~~~~~~~~~~~~~~~

A categorical factor (a column of level labels) enters the model in effect
(sum-to-zero) coding, the usual convention in DoE software: a factor with
:math:`L` levels gives :math:`L - 1` columns that each sum to zero over the
levels. A two-level factor is coded -1 for its first level and +1 for its
second (in sorted order), like a coded continuous factor; with more levels, the
last level in sorted order is -1 in every column. The terms read ``C[S.lo]``.
This is the coding ``power`` and ``vif`` use by default, as they describe the
coefficients of the model that is fitted.

The metrics that describe the design itself code a factor of three or more levels
orthogonally by default: its effect-coding columns are made orthogonal and each is
scaled so its squares over the :math:`L` levels sum to :math:`L` (terms ``C[O.1]``,
``C[O.2]``, ...). A design that runs every level equally often then has
:math:`X^\top X = N I` in the factor's columns, the ideal design the efficiencies are
measured against, and so scores 100. In
effect coding the same design scores less: for the main effects of a 4- and a 5-level
factor, a 40-run design orthogonal in both has a D-efficiency of 38.7. A two-level factor is coded the same way
in both. The built-in optimal designs (``generate_design``) are searched for in this
coding, so the criterion a design reports is the one ``evaluate_design`` returns. The
D-, I- and G-criteria pick the same designs in any coding; the A-, E- and K-criteria
do not, and they are optimized for the ideal the efficiencies are measured against.

The rule, in short: a number about the design (an efficiency, a criterion, the aliasing)
uses orthogonal coding, and a number about a fitted coefficient (its power, its VIF, the
analysis) uses effect coding.

The coding matters for some metrics and not others. The D-, A- and E-criteria, VIF,
the condition numbers, power, estimation efficiency, the correlations and the alias
matrix depend on it; the prediction variance (``average_prediction_variance``,
``g_efficiency``, ``fds``), the ranking of designs by D-efficiency and the degrees of
freedom do not. Pass ``categorical_coding="effect"`` or ``"orthogonal"`` to code every
metric one way, or ``"treatment"`` for 0/1 dummy coding against the first level
(terms ``C[T.mid]``), which earlier releases used.
:func:`~process_improve.experiments.analyze_experiment` codes its coefficients'
categorical factors much the same way by default (``coding="auto"``): a two-level
factor at -1 and +1 and, in a named model, a factor with more levels in sum-to-zero
contrasts. With ``coding="actual"`` they keep treatment coding. Its effects already
run from the low level to the high level.

Region Sampling and Reproducibility
-----------------------------------

The region-integrated metrics (``average_prediction_variance``, ``g_efficiency``,
``max_prediction_variance`` and ``fds``) are computed by Monte-Carlo sampling the
design region.  The sampling is fully controllable and seeded:

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Meaning
   * - ``region``
     - ``"cuboidal"``
     - ``"cuboidal"`` samples :math:`[-1, 1]^k`; ``"spherical"`` samples the
       ball of radius :math:`\sqrt{k}`, through the cube's corners. (The spherical
       region of ``integrated_bias`` and ``region_moments`` has radius 1.)
   * - ``n_samples``
     - ``100_000``
     - Number of random points drawn over the region.
   * - ``include_vertices``
     - ``True``
     - Append the :math:`2^k` cube corners (crossed with every combination of
       categorical levels), where the prediction variance of a main-effects
       or an interactions model is largest; for the spherical region, also ``n_samples`` points of its surface.
       They serve the maximum only; the average and the FDS distribution
       come from the uniform sample.
   * - ``random_state``
     - ``42``
     - Seed for the region sampler; fixing it makes the maximum reproducible.

The region **average** (I) is stable across seeds, but the region **maximum**
(G) of a quadratic model is sensitive to the sample: the worst point can lie away
from the corners, and a denser sample then finds higher worst-case values.  In a face-centred composite
design of five factors the default sample finds a maximum 4 to 9% low. ``max_search="optimize"`` climbs
from the sample's largest points to the maximum; a larger ``n_samples`` only tightens the estimate:

.. code-block:: python

   metrics = evaluate_design(
       design,
       model=model,
       metric="fds",
       n_samples=120_000,
       random_state=1,
   )
   metrics["fds"]["max_prediction_variance"]  # reproducible run to run

The region, sample size, vertex flag, and seed actually used are echoed back in
the ``fds`` payload.

Tunable FDS Curve
-----------------

By default ``fds`` returns the coarse 11-point ``quantiles`` summary.  For a
smooth plot, set ``fds_resolution`` to the number of points you want.  The
payload then gains a ``curve`` sub-dict with ``fraction``,
``prediction_variance``, and ``scaled_prediction_variance`` (the run-count
scaled SPV) arrays of that length, evaluated on evenly spaced fractions in
:math:`[0, 1]`.  The arrays are monotonically non-decreasing, and their
endpoints equal the minimum and maximum prediction variance.

.. code-block:: python

   fds = evaluate_design(
       design,
       model=model,
       metric="fds",
       fds_resolution=200,
       random_state=1,
   )["fds"]

   curve = fds["curve"]
   curve["fraction"]  # 200 evenly spaced fractions in [0, 1]
   curve["prediction_variance"]  # the FDS curve, sigma^2 units
   curve["scaled_prediction_variance"]  # the same, scaled by N (SPV)

Setting ``fds_resolution`` is fully backward compatible: when it is ``None``
(the default) the output is unchanged and the coarse quantile summary is still
present.

Comparing Designs on Nine Measures
----------------------------------

:func:`~process_improve.experiments.compare_designs` sets several designs side by
side for one model. The model is fixed first, so the designs differ only in where
they place their runs, and each design is scored at its own size: the table labels
it with its run count rather than dividing the measures by it. The measures are the
nine that *Process Improvement using Data* defines in `Nine measures down one column
<https://learnche.org/pid/design-analysis-experiments/omars-designs#doe-omars-metric-choice>`__,
after three rows that say whether a design can fit the model at all:

.. code-block:: python

   from process_improve.experiments import Factor, compare_designs, generate_design

   factors = [Factor(name=n, low=-1, high=1) for n in "ABCD"]
   comparison = compare_designs(
       {
           "Box-Behnken": generate_design(factors, "box_behnken", n_center_points=3),
           "CCD": generate_design(factors, "ccd", alpha="face_centered", n_center_points=3),
           "DSD": generate_design(factors, "dsd", n_center_points=3, budget=11),
       },
       model="main_quadratic",
   )
   print(comparison.table.to_string())

.. code-block:: text

                                      Better Box-Behnken [n=27] CCD [n=27] DSD [n=11]
   Runs                                                      27         27         11
   Fits the model?                                          yes        yes        yes
   Residual degrees of freedom                               18         18          2
   A/p, average coefficient variance       ↓             0.1574     0.2126     0.3004
   I, average prediction variance          ↓             0.2333     0.2741     0.5012
   E, smallest eigenvalue of M             ↑              1.453      2.000      2.000
   G, largest prediction variance          ↓             0.8333     0.6543      1.000
   D, |M|^(1/p)                            ↑              9.706      9.052      4.352
   Max |r| between second-order terms      ↓             0.2000     0.6667     0.6055
   Power, main effect                      ↑             0.9056     0.9797     0.2909
   Power, interaction                      ↑
   Power, quadratic                        ↑             0.5891     0.3296     0.1527

The ``main_quadratic`` model has the intercept, the main effects and the pure
quadratics, :math:`p = 2k + 1` terms; every measure but max :math:`|r|` is read from
its information matrix :math:`\mathbf{M} = \mathbf{X}^T\mathbf{X}`:

- :math:`A/p` and :math:`I` are averages: of the coefficients' variances, and of the
  variance of a prediction over the cube :math:`[-1, 1]^k`, both in units of the
  noise variance :math:`\sigma^2`.
- :math:`E` and :math:`G` are the worst cases of the same two quantities: the
  worst-estimated combination of the coefficients has variance :math:`\sigma^2/E`,
  and :math:`G` is the prediction variance at the worst point of the cube.
- :math:`D = |\mathbf{M}|^{1/p}` is the joint precision of all the coefficients, and
  max :math:`|r|` the largest correlation between the columns of two second-order terms,
  which the correlation map below draws. The ``correlation`` metric of ``evaluate_design``
  takes the main effects out of the columns first, and can differ.
- Power is the probability of detecting a coefficient of ``effect_size`` noise
  standard deviations at ``significance_level``, for the least precisely estimated
  term of each type the model has. This model has no interactions, so that row is
  empty.

No design is best on every row. The two twenty-seven-run designs have the same size:
the Box-Behnken design has the smaller average variances, the smaller max
:math:`|r|` and more power for a quadratic, while the face-centered CCD has the
smaller worst cases and more power for a main effect. The eleven-run DSD spends fewer
runs, and every measure that improves with runs is weaker for it, with two degrees of
freedom left to estimate the error. Which row matters depends on what the experiment
is for: :math:`A/p` or :math:`E` for precise coefficients, :math:`I` or :math:`G` for
prediction over the region, max :math:`|r|` for keeping second-order effects apart,
and power for detecting an effect of a stated size.

A design that cannot fit the model reports its rank instead of the measures, and
says which terms it cannot separate: a two-level factorial, for instance, cannot
tell its squares apart from each other or from the intercept.
:attr:`~process_improve.experiments.compare.DesignComparison.values` holds every
number at full precision, and ``to_dict()`` a JSON-ready copy.

The correlation map
~~~~~~~~~~~~~~~~~~~

The ``correlation_map`` plot draws the correlation r between each pair of terms, as
``evaluate_design`` computes it with ``metric="column_correlation"``: first the terms of the
model, then, past a line, the second-order terms outside it. A cell off the diagonal and away from
zero means the two estimates are partly confounded (partial aliasing); a cell at 1 or -1 means the
runs cannot tell the two terms apart. A term that does not vary in the design has no row; the
chart's metadata names it under ``constant_terms``.

.. code-block:: python

   from process_improve.experiments.visualization.plots import create_plot

   dsd = generate_design(factors, "dsd", n_center_points=3, budget=11)
   rows = dsd.design[["A", "B", "C", "D"]].to_dict("records")
   chart = create_plot("correlation_map", design_data=rows)
   figure = chart.to_plotly()
   found = chart.to_spec().metadata
   print(found["model"], found["max_abs_r_model_and_alias"], round(found["max_abs_r"], 2))
   # main_effects 0.0 0.61

Given no ``model``, the map uses the richest model the runs can estimate: for this 11-run
definitive screening design, the main effects. Each main effect is uncorrelated with every
interaction and square outside the model, while those second-order terms are correlated with each
other, up to 0.61. Pass ``model`` to see the map for another model.

.. _design-points-plot:

The runs over each pair of factors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``design_points`` plot draws a design's runs over each pair of its factors, one panel
a pair. A marker is a place that was run, and holds the number of runs there when it is
more than one. The chart's metadata counts each panel:

.. code-block:: python

   import itertools

   import pandas as pd

   from process_improve.experiments import augment_design
   from process_improve.experiments.visualization import visualize_doe

   # A half fraction of four factors, of resolution IV: D = ABC.
   half = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
   half["D"] = half["A"] * half["B"] * half["C"]
   chart = visualize_doe(plot_type="design_points", design_data=half.to_dict("records"))
   panels = chart["data"]["metadata"]["projections"]
   print(len(panels), {(p["n_places"], p["fewest_runs_at_a_place"], p["most_runs_at_a_place"]) for p in panels})
   # 6 {(4, 2, 2)}

Each of the six panels holds the four corners, twice each: over any two of its factors, the
fraction is a full factorial that was run twice. A panel with a corner that was not run, or
with most of its runs at one place, shows what the table of runs does not.

The runs are grouped, by marker and by color, from the first of these that applies:

- ``color_by``, a column of the design: the day, the operator, the lot;
- **the original and the added runs**, when ``analysis_results`` is the output of
  :func:`~process_improve.experiments.augment_design`;
- the design's ``Block`` column, when it holds more than one block.

.. code-block:: python

   cube = half[["A", "B", "C"]]
   grown = augment_design(cube, "upgrade_to_rsm")
   chart = visualize_doe(plot_type="design_points", analysis_results=grown)
   drawn = chart["data"]["metadata"]
   print(drawn["grouped_by"], drawn["groups"])
   # augmentation {'Original runs': 8, 'Added runs': 11}
   a_b = drawn["projections"][0]
   print(a_b["factors"], a_b["n_places"], a_b["most_runs_at_a_place"])            # ['A', 'B'] 9 7

   chart = visualize_doe(plot_type="design_points", design_data=grown["augmented_design"])
   print(chart["data"]["metadata"]["groups"])                                     # {'Block 1': 8, 'Block 2': 11}

Over A and B the 19 runs are at 9 places, and 7 of the added runs are at the center: the
center runs, and the two axial runs of C, which differ only in C. Two groups with runs at
one place are drawn side by side there, each with its own number of runs.

``factors_to_plot`` keeps the panels to the factors it names.

Testing an analysis on a known process
--------------------------------------

:class:`~process_improve.experiments.TrueProcess` holds a second-order model in coded
units and a noise standard deviation. Its runs can be simulated for any design and
analyzed as if they had come from the plant, so the estimates can be set beside the
truth before any experiment is spent:

.. code-block:: python

   import pandas as pd

   from process_improve.experiments import TrueProcess, analyze_experiment

   design = generate_design(factors, "box_behnken", n_center_points=3, random_state=1)
   process = TrueProcess(
       {"Intercept": 62, "A": 4, "B": -3.1, "C": 1.75, "A:B": 1.5, "I(C ** 2)": -2.25},
       sigma=1.0,
   )
   y = process.simulate(design, random_state=2)
   fit = analyze_experiment(design.design[["A", "B", "C", "D"]], y, model="quadratic",
                            analysis_type="coefficients")
   estimated = pd.DataFrame(fit["coefficients"]).set_index("term")["coefficient"]
   print(pd.DataFrame({"true": pd.Series(dict(process.coefficients)), "estimated": estimated})
         .fillna(0.0).round(2).loc[["Intercept", "A", "B", "C", "D", "A:B", "I(C ** 2)"]])

.. code-block:: text

               true  estimated
   Intercept  62.00      62.67
   A           4.00       4.09
   B          -3.10      -2.66
   C           1.75       1.24
   D           0.00      -0.06
   A:B         1.50       1.28
   I(C ** 2)  -2.25      -2.99

Factor ``D`` is not in the model, so it has no effect, and its estimate differs from
zero by the noise alone. The terms are named as ``analyze_experiment`` names them;
``A*B``, ``B:A``, ``C**2`` and ``C^2`` are accepted too.

A factor of labels is coded as the analysis codes it. Two labels are one column, -1 at the
first label in sorted order and +1 at the second, so the term is the factor's name. Three or
more labels are effects coded: a column ``"M[S.x]"`` for each level but the last, +1 at that
level, -1 at the last level and 0 elsewhere. A pass/fail or count response takes
``distribution="binomial"`` (with ``trials``, the number of trials behind each run) or
``"poisson"``; the coefficients are then on the logit or the log scale, as
``analyze_experiment(..., analysis_type="glm")`` fits them:

.. code-block:: python

   defects = TrueProcess({"Intercept": 1.5, "A": 0.4, "M[S.x]": 0.3, "M[S.y]": -0.5}, distribution="poisson")
   runs = pd.DataFrame({"A": [0, 0, 0, 1], "M": ["x", "y", "z", "z"]})
   print(defects.mean(runs).round(2))       # [6.05 2.72 5.47 8.17]
   print(defects.simulate(runs, random_state=1).tolist())  # [8.0, 0.0, 6.0, 10.0]

The log of the mean count is raised by 0.3 with level ``"x"``, lowered by 0.5 with ``"y"``,
and so raised by 0.2 with ``"z"``, the last level.

.. _simulating-designs:

Simulating the Studies a Design Would Give
------------------------------------------

The measures above take the model as known and complete. Two things they cannot see decide
how a screening study goes: a term outside the model (an interaction that a 12-run
Plackett-Burman design was not built to estimate) biases the effects inside it, and the
analysis has to choose the model from the same noisy runs.
:func:`~process_improve.experiments.simulate_design_performance` sees both. It makes each
design many times on a :class:`~process_improve.experiments.TrueProcess`, the process you
expect, and judges every simulated study the way
:func:`~process_improve.experiments.recommend_next_step` judges real runs (see
:doc:`next_step`).

.. code-block:: python

   from process_improve.experiments import Factor, TrueProcess, generate_design, simulate_design_performance

   factors = [Factor(name=n, low=-1, high=1) for n in "ABCDEFGH"]
   truth = TrueProcess({"Intercept": 100, "A": 10, "C": 7, "G": -6, "A:C": 8}, sigma=3)
   designs = {
       "PB": generate_design(factors, "plackett_burman", n_center_points=0),
       "PB + 3 centre": generate_design(factors, "plackett_burman", n_center_points=3),
       "2^(8-4) + 3 centre": generate_design(factors, "fractional_factorial", resolution=4, n_center_points=3),
       "DSD + 5 centre": generate_design(factors, "dsd", n_center_points=5),
   }
   report = simulate_design_performance(designs, truth, n_simulations=200)
   for label, design in report["designs"].items():
       print(f"{label:28} {design['found_all']:.2f} {design['false_alarms']:.2f} {design['nothing_stood_out']:.2f}")

.. code-block:: text

   PB [n=12]                    0.53 0.21 0.41
   PB + 3 centre [n=15]         0.95 0.38 0.00
   2^(8-4) + 3 centre [n=19]    1.00 0.48 0.00
   DSD + 5 centre [n=21]        0.99 0.55 0.00

The columns are the fraction of studies that find every true term, the mean number of terms
found that are not true, and the fraction in which nothing stood out from the noise. A fraction
from 200 studies is within about 0.07 of its limit (95%). The 12-run Plackett-Burman design
finds the process in half of the studies: the ``A:C`` interaction biases every main effect
outside it, and with no runs to spare for error, nothing stands out in two studies of five.
Three center runs give it the degrees of freedom to see the interaction. The false alarms are
the price of testing every term at 0.05: a design that tests more terms raises more of them. A true term counts as found when
the analysis finds it, or a term the design makes identical to it: ``D`` for ``A:B`` in a
resolution III fraction whose generator is ``D = AB``, or the curvature at the center runs
for a square. The design can do no better than that, so it is no false alarm.

With ``goal="maximize"`` (or ``"minimize"``, or ``"target"`` with a ``target``), each study
also predicts its best settings, and the report says how far the true response there falls
short of the true best inside the ranges, in the response's units and in noise standard
deviations. ``report["true_optimum"]`` holds the true best. Each design's ``summary`` says the
main numbers in a sentence, and ``found`` gives each true term's fraction.

The simulation is also an MCP tool, ``simulate_design_performance``, which takes each
design's coded runs as ``generate_design`` returns them; ``compare_designs`` is one too.

See Also
--------

- :func:`~process_improve.experiments.compare_designs` - several designs, one model.
- :func:`~process_improve.experiments.simulate_design_performance` - several designs, by simulated studies.
- :func:`~process_improve.experiments.evaluate_design` - full API reference.
- :func:`~process_improve.experiments.evaluate_all` - compute every metric in
  one call.
- :doc:`doe_strategy` - choosing which design to generate in the first place.

Run order and time trends
-------------------------

When the runs are made one after another, a slow drift in the process adds a smooth function of
time to every response, and biases any effect whose column follows it.
:func:`~process_improve.experiments.run_order_trends` measures that exposure. For each model
term, it gives the cosine between the term's column and each orthogonal polynomial time trend:
0 when the column is orthogonal to the trend, 1 when it follows the trend exactly.
:func:`~process_improve.experiments.trend_robust_run_order` searches for an order that brings
those cosines to zero, starting with the main effects against the linear trend.

.. code-block:: python

   import itertools
   import numpy as np
   from process_improve.experiments import run_order_trends, trend_robust_run_order

   cube = np.array(list(itertools.product((-1, 1), repeat=3)))   # the 2^3 in standard order
   run_order_trends(cube, model="main_effects", degree=1)["summary"]["linear"]["main_effects"]
   found = trend_robust_run_order(cube, model="main_effects", degree=1, random_state=0)
   found["order"], found["trends"]["total_level_changes"]

The search is a heuristic: it does not prove that a better order does not exist.

A run order within a budget for changing costly factors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some factors cost time or money each time their level changes, such as an oven's temperature. The
runs made between two changes of such a factor share its setting without a reset, so they share an
error, as the runs of a whole plot do. An order that changes the factor once is the cheapest, and its
effect is then judged against almost nothing.
:func:`~process_improve.experiments.cost_aware_run_order` takes each costly factor's stretches of
unchanged runs as a random effect. Among the orders whose changes cost no more than the budget, it
searches for the one whose estimates of the model's terms hold the most information.

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import cost_aware_run_order

   runs = pd.DataFrame(list(itertools.product((-1, 1), repeat=3)) * 2, columns=["T", "P", "C"])
   found = cost_aware_run_order(runs, {"T": 10.0}, budget=30.0, model="interactions", random_state=1)
   found["cost"], found["changes"], found["cheapest_cost"]
   found["design"]   # the runs in order, with T_stretch: the column to analyse T's stretches with

A budget below the cost of the cheapest order is refused, and the message gives that cost. With no
costly factor, the order is the trend-robust one above.

A design and its order within a budget
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the runs are not chosen yet, :func:`~process_improve.experiments.cost_aware_design` chooses them
and their order together. Each run costs ``run_cost`` and each change of a costly factor costs its
``change_cost``; the total stays within the budget. A smaller design leaves more of the budget for
changes, so the search compares a few numbers of runs, or keeps the one given as ``n_runs``. Each
costly factor has its own stretches of unchanged runs, so two costly factors may change at
different runs (a staggered-level design). With one costly factor its stretches are the whole plots
of a split-plot design.

.. code-block:: python

   from process_improve.experiments import Factor, cost_aware_design

   factors = [Factor(name=name, low=-1, high=1) for name in ("T", "P", "C")]
   found = cost_aware_design(
       factors, {"T": 10.0, "P": 3.0}, budget=60.0, n_runs=16, model="interactions", random_state=1
   )
   found["n_runs"], found["cost"], found["changes"]   # (16, 51.0, {'T': 2, 'P': 5})
   found["design"]   # the runs in order, with T_stretch and P_stretch, the strata to analyse them with

The criterion takes the variance ratio as known, so it may spend the budget on runs and change a
costly factor only once. That leaves the factor's stratum no residual to test it against when the
ratio is estimated from the data. Fixing ``n_runs`` leaves more of the budget for changes: here T
changes twice, and its stratum keeps one residual degree of freedom, which
:func:`~process_improve.experiments.multistratum_anova` with ``strata="T_stretch + P_stretch"``
shows. Without ``n_runs``, the same budget buys 32 runs and changes T once.

A budget below the cost of the cheapest design that estimates the model, of ``n_runs`` runs when
that is given, is refused, and the message gives that cost. With no costly factor, the design is the D-optimal one of
:func:`~process_improve.experiments.generate_design`, in the trend-robust order.

References
----------

- Grundmann, A. and Möller, H. M. (1978). Invariant integration formulas for the n-simplex by
  combinatorial methods. *SIAM Journal on Numerical Analysis*, 15(2), 282-290.
- Jones, B. and Nachtsheim, C. J. (2011). A class of three-level designs for definitive screening in
  the presence of second-order effects. *Journal of Quality Technology*, 43(1), 1-15.
