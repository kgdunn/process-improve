Supersaturated, Main-Effects and Space-Filling Designs
======================================================

Two families sit at opposite ends of the run budget. A supersaturated design screens
more factors than it has runs; a space-filling design spends its runs on covering the
region evenly, with no model in mind. Between them, a main-effects plan
gives each main effect of factors with different numbers of levels its own estimate,
in as few runs as that takes, and a mixture screening design finds the few components
of a blend that matter.

Supersaturated designs: more factors than runs
----------------------------------------------

With ``k`` factors, any design that estimates every main effect needs at least
``k + 1`` runs. A supersaturated design uses fewer, so the columns cannot all be
orthogonal. It works under *effect sparsity*: when only a few of the many factors
matter, a selection method (stepwise regression, the lasso) can still find them.

``generate_design`` chooses one automatically when the budget is below ``k + 1``:

.. code-block:: python

   from process_improve.experiments import Factor, generate_design

   factors = [Factor(name=f"X{i + 1}", low=0, high=1) for i in range(22)]
   result = generate_design(factors, budget=12)
   m = result.metadata
   print(result.design_type, result.n_runs)                      # supersaturated 12
   print(round(m["e_s2"], 2), round(m["e_s2_lower_bound"], 2))   # 6.86 6.86
   print(m["max_abs_s"], m["n_fully_aliased_pairs"])             # 4 0

The quality measure is ``E(s^2)``, the average over all pairs of columns of
``s_ij^2``, where ``s_ij = x_i' x_j`` is zero for orthogonal columns. This 12-run
design for 22 factors reaches the theoretical lower bound for balanced designs. The
largest ``|s_ij|`` is 4 out of a possible 12, and no pair of columns is fully aliased.

The reported ``e_s2_efficiency`` is the bound divided by ``E(s^2)``. The bound is not
attainable at every size, so a value below 1 does not by itself mean that a better
balanced design exists. Fifteen factors in the same 12 runs show the gap:

.. code-block:: python

   fifteen = [Factor(name=f"X{i + 1}", low=0, high=1) for i in range(15)]
   m = generate_design(fifteen, "supersaturated", budget=12).metadata
   print(round(m["e_s2"], 2), round(m["e_s2_lower_bound"], 2))   # 5.94 3.74
   print(round(m["e_s2_efficiency"], 2))                         # 0.63

The construction is Lin's (1993): take a Hadamard matrix of order ``2n``, keep the
``n`` rows where one *branching* column is +1, and drop that column. Every branching
column is tried and the best half-fraction is kept. Hadamard matrices built by
Kronecker products (orders 16, 24, 32 in pyDOE3) leave identical columns in their
half-fractions, so Paley's construction is used wherever it exists (orders ``N`` with
``N - 1`` a prime congruent to 3 mod 4, including 12, 20, 24, 32, 44 and 60). When a
requested run count forces fully aliased pairs, a warning names the run count that
avoids them.

Group-orthogonal supersaturated designs
---------------------------------------

A group-orthogonal supersaturated design (GO-SSD; Jones, Lekivetz, Majumdar, Nachtsheim and
Stallrich 2020) puts the factors in groups whose columns are orthogonal to the columns of every
other group. It is the Kronecker product ``H ⊗ T`` of a Hadamard matrix ``H`` of order ``m``
and the first ``w`` rows ``T`` of a Hadamard matrix of order ``q``: ``m w`` runs and ``m q``
columns, in ``m`` groups of ``q`` columns, each group of rank ``w``. The first group is the
intercept and ``q - 1`` fake factors: no factor is assigned to them, and they estimate the error
variance free of every main effect.

.. code-block:: python

   twelve = [Factor(name=f"X{i + 1}", low=-1, high=1) for i in range(12)]
   go = generate_design(twelve, design_type="go_ssd")
   groups = go.metadata["factor_groups"]
   print(go.n_runs, go.metadata["n_groups"], go.metadata["group_rank"])   # 12 4 3
   print(groups[0], go.metadata["error_df"])                              # ['X1', 'X2', 'X3', 'X4'] 2

Twelve factors take three groups of four in 12 runs, with two degrees of freedom for error from
the fake factors. The sizes are few: ``w`` must lie between ``q/2`` and ``q``, so the columns
are fewer than twice the runs. Without a budget the fewest runs are used; ``budget`` asks for an
exact number of runs, ``n_groups`` for ``m`` (2, or a multiple of 4 up to 200), and a size with no
design is refused with the nearest run counts that have one.

``analyze_go_ssd`` uses the groups in two stages, as the paper does. Each group is tested with an
F-test against the fake factors' error, and the inactive groups are pooled into that error. Then,
in each active group, the fewest factors that leave no significant residual are found. A group of
rank ``w`` resolves up to ``w - 1`` active factors; a group with more is listed in
``unresolved_groups``, and runs that vary only its factors are needed.

.. code-block:: python

   import numpy as np

   from process_improve.experiments import analyze_go_ssd

   runs = go.design[go.factor_names]
   y = 3 + 1.2 * runs["X1"] + 0.7 * runs["X5"] + np.random.default_rng(1).normal(scale=0.1, size=12)
   found = analyze_go_ssd(runs, y, groups=groups)
   print(found.active_groups, found.active_main_effects)   # ['group 2', 'group 3'] ['X1', 'X5']
   print(found.unresolved_groups)                          # []

Main effects of factors with different numbers of levels
--------------------------------------------------------

A screening experiment often mixes factors of two levels with a supplier of four and a
material grade of six. The main effects are estimated independently of each other when
every two factors show each combination of their levels equally often: an orthogonal
array. The standard arrays (``"taguchi"``) cover a few sets of level counts.
``"main_effects_plan"`` looks for an array for the factors given, in the number of
runs given:

.. code-block:: python

   from process_improve.experiments import evaluate_design

   mixed = [
       Factor(name="supplier", type="categorical", levels=["A", "B", "C", "D"]),
       Factor(name="grade", type="categorical", levels=["G1", "G2", "G3", "G4", "G5", "G6"]),
       *[Factor(name=f"S{i + 1}", low=0, high=1) for i in range(11)],
   ]
   screen = generate_design(mixed, design_type="main_effects_plan", random_state=0)
   print(screen.n_runs, screen.metadata["orthogonal"])                             # 24 True
   print(round(evaluate_design(screen, model="main_effects")["d_efficiency"], 1))  # 100.0

   by_model = generate_design(mixed, design_type="d_optimal", model_type="main_effects", budget=24, random_state=0)
   print(round(evaluate_design(by_model, model="main_effects")["d_efficiency"], 1))  # 96.8

The thirteen factors are orthogonal in 24 runs, the fewest in which they can be: 24 is
the smallest multiple of 4 x 6 that holds the 20 parameters of the main-effects model.
A D-optimal design of the same 24 runs comes close and is not orthogonal.

An orthogonal array does not exist at every size. Four suppliers and a two-level
factor need a multiple of 8 runs to show each of their 8 combinations equally often.
In 12 runs the design is the nearest to orthogonal that the search finds, and it says
which pairs of factors are not:

.. code-block:: python

   twelve = generate_design([mixed[0], *mixed[2:6]], design_type="main_effects_plan", budget=12, random_state=0)
   reached = twelve.metadata
   print(reached["orthogonal"], round(reached["chi_square"], 2))   # False 5.33
   print(round(reached["chi_square_lower_bound"], 2))                # 5.33
   print([(a, b, round(value, 2)) for a, b, value in reached["pairs_not_orthogonal"]])
   # [('supplier', 'S1', 1.33), ('supplier', 'S2', 1.33), ('supplier', 'S3', 1.33), ('supplier', 'S4', 1.33)]

The measure is Pearson's chi-square statistic of independence between two columns of
the design: zero when the two factors are orthogonal, and larger the more the level of
one tells about the level of the other. ``chi_square`` is its sum over the pairs of
factors. Here each supplier has three runs, so a two-level factor is high in one or two
of them and never in half: 4/3 is the least such a pair can have in 12 runs, and the
four two-level factors are orthogonal to each other.

``chi_square_lower_bound`` is that least value, summed over the pairs: the total when
every pair shows its combinations as equally often as the number of runs allows. A
design that reaches it, as this one does, is proven to be the nearest to orthogonal of
its size. When the number of runs is no multiple of a factor's level count, it is a
lower bound among the designs whose factors use their levels as equally often as they
can; a design whose level counts are unequal in proportion can have a smaller total. The bound is zero when the number of runs is a multiple of every pair's
number of combinations, and a zero bound does not say that an orthogonal array exists:
one 3-level and five 2-level factors in 12 runs have a bound of zero and no array.
``pairwise_chi_square`` and ``least_chi_square`` in
``process_improve.experiments.designs_main_effects`` give the measure for every pair of
columns of any design, and the bound for any set of level counts.

- **The number of runs** is at least the number of parameters of the main-effects
  model. Without ``budget`` it is the fewest runs in which the factors can be
  orthogonal. When it is no multiple of a factor's level count, that factor uses its
  levels as equally often as it can, its first levels one run more than the others, and
  the bound and the search allow for that: one 3-level and three 2-level factors in 10
  runs reach the bound.
- **Arrays that are built, not searched.** A stored array of that size, or a Hadamard
  matrix for two-level factors, is used when it holds the factors. Otherwise an array
  is built when one here fits: a difference scheme developed into one ``r``-level and
  ``c`` columns of ``s`` levels in ``r s`` runs, or a stored array, in which a column
  may be replaced by a small array of as many runs as it has levels (a 12-level column
  by a 3 x 4 full factorial, a 4-level column by three 2-level columns), and a column
  of ``s`` levels serves a factor of ``t`` levels when ``t`` divides ``s``.
  ``construction`` says how. ``random_state`` changes only the order of a built
  design's runs:

  .. code-block:: python

     twelve_threes = [Factor(name=f"T{i + 1}", type="categorical", levels=["a", "b", "c"]) for i in range(12)]
     line = Factor(name="line", type="categorical", levels=[f"L{i + 1}" for i in range(12)])
     built = generate_design([line, *twelve_threes], design_type="main_effects_plan")
     print(built.n_runs, built.metadata["orthogonal"], built.metadata["construction"])  # 36 True D(12, 12, 3)

- **The search**, for any other factors, builds the columns one at a time and
  interchanges the levels of two runs of a column while that lowers the total
  chi-square (Xu, 2002).
- **What it finds.** In each of the 16 sets of level counts tested up to 27 runs, the
  search found an orthogonal array at every one of 10 seeds. In more runs it can miss
  one; the eight sets from 28 to 50 runs in which it was seen to miss are now built.
  ``orthogonal``, ``chi_square`` and ``pairs_not_orthogonal`` say what was reached, so
  try another ``random_state`` when the design is not orthogonal and the bound is zero.
- **Time.** A design that reaches the bound is returned as soon as it is found, most
  within a second. One that does not uses the whole search: up to 4 s at 12 runs, and
  15 to 45 s from 28 runs on.
- **Interactions** are not in the model. As in any main-effects design, a two-factor
  interaction that is active biases the main effects of other factors.
- The search takes up to 100 runs, and a plan up to 256. A stored, Hadamard or built
  array may have more than 100: 127 two-level factors in 128 runs, or seventeen 16-level
  factors in 256. Two-level factors in one run fewer than a multiple of 4 take a Hadamard
  design less one run, which reaches the bound.

.. _mixture-screening-effects:

Screening the components of a mixture
-------------------------------------

The components of a blend cannot be screened with a two-level design, as their
proportions sum to 1. ``design_type="mixture_screening"`` gives the simplex screening
design of Snee and Marquardt (1976): for ``q`` components, the ``q`` pure blends, the
``q`` axial check blends midway between the centroid and each pure blend, the overall
centroid, and the ``q`` end-effect blends, each leaving one component out. That is
``3q + 1`` runs, enough to fit the linear Scheffé model with ``2q + 1`` degrees of
freedom to spare.

A component's effect is read along its Cox direction, the line through the centroid on
which the other components keep equal proportions. It is the change in the fitted
response from the blend that leaves the component out to the pure component, and
``analysis_type="effects"`` gives it with its standard error:

.. code-block:: python

   import numpy as np
   import pandas as pd

   from process_improve.experiments import analyze_experiment

   names = ["resin", "filler", "pigment", "solvent", "binder", "additive"]
   blend = [Factor(name=name, type="mixture") for name in names]
   screen = generate_design(blend, design_type="mixture_screening", random_state=1)
   print(screen.n_runs)  # 19

   runs = screen.design_actual[names]
   hardness = runs.to_numpy() @ [12, 8, 8, 8, 4, 8] + np.random.default_rng(2).normal(0, 0.5, len(runs))
   found = analyze_experiment(
       runs, pd.Series(hardness, name="hardness"), model="scheffe_linear", analysis_type="effects"
   )
   print({name: round(effect, 1) for name, effect in found["effects"].items()})
   # {'resin': 5.0, 'filler': 0.3, 'pigment': -0.6, 'solvent': 0.5, 'binder': -5.3, 'additive': 0.0}
   print(round(found["effect_std_errors"]["resin"], 2))  # 0.45

The resin and the binder stand out; their true effects are 4.8 and -4.8.

With lower bounds on the components the region is a smaller simplex, and the design is
built in L-pseudocomponents. Cox's line, on which the others keep their proportions,
then leaves the region before the component reaches the end of its range. Along
**Piepel's direction** (Piepel 1982) the others keep the proportions of what each holds
above its lower bound: it is Cox's direction in the pseudocomponents. The line runs from
the design's blend that leaves the component out to its vertex, the component's whole
range, and ``effect_direction="piepel"`` reads the effect along it:

.. code-block:: python

   lowest = {"resin": 0.1, "filler": 0.3, "pigment": 0.0}
   bounded = [Factor(name=name, type="mixture", low=low) for name, low in lowest.items()]
   screen = generate_design(bounded, design_type="mixture_screening", random_state=1)
   runs = screen.design_actual[list(lowest)]
   strength = pd.Series(runs.to_numpy() @ [10, 6, 4], name="strength")
   for direction in ("cox", "piepel"):
       found = analyze_experiment(
           runs, strength, model="scheffe_linear", analysis_type="effects", effect_direction=direction
       )
       span = [round(end, 2) for end in found["effect_range"]["resin"]]
       print(direction, span, round(found["effects"]["resin"], 2))
   # cox [0.1, 0.58] 2.19
   # piepel [0.1, 0.7] 3.0

The resin can be from 0.1 to 0.7 of the blend. Cox's line stops at 0.58, where the
filler reaches its lower bound of 0.3. Piepel's line covers the range, and its effect is
Snee and Marquardt's: the range times the resin's coefficient less the mean of the
others, 0.6 x (10 - 5). With no lower bounds the two directions are the same line. The
lower bounds are the least of each component in the runs, and ``effect_range`` gives the
span each effect is over.

An upper bound that cuts the simplex, or a constraint, leaves another region. With more
vertices than components it is not a simplex, and the screening design is then Snee and
Marquardt's for such a region: vertices
of the region, chosen for the linear Scheffé model (the largest ``|X'X|``, no vertex
twice), and the centroid of the chosen vertices. It has ``q + 10`` runs, their rule of
thumb, or ``budget`` runs, at least ``q + 2``. A region with fewer vertices gives all of
them and their centroid.

.. code-block:: python

   limits = {
       "resin": (0.10, 0.45),
       "filler": (0.05, 0.50),
       "pigment": (0.00, 0.10),
       "solvent": (0.10, 0.40),
       "binder": (0.05, 0.25),
   }
   cut = [Factor(name=name, type="mixture", low=low, high=high) for name, (low, high) in limits.items()]
   screen = generate_design(cut, design_type="mixture_screening", random_state=1)
   print(screen.n_runs, screen.metadata["n_vertices"])  # 15 26
   print(round(screen.metadata["max_prediction_variance"], 2), round(screen.metadata["g_efficiency"]))  # 0.39 85

   runs = screen.design_actual[list(limits)]
   viscosity = pd.Series(runs.to_numpy() @ [30, 10, 12, 2, 11], name="viscosity")
   found = analyze_experiment(
       runs, viscosity, model="scheffe_linear", analysis_type="effects", effect_direction="piepel"
   )
   print({name: round(effect, 1) for name, effect in found["effects"].items()})
   # {'resin': 7.6, 'filler': -2.5, 'pigment': -0.2, 'solvent': -4.4, 'binder': -0.6}

The region has 26 vertices, and the design is 14 of them and their centroid.
``max_prediction_variance`` is the largest variance of a predicted response over every
vertex of the region, in units of the error variance, and ``g_efficiency`` is
``100 q / (n d)`` for ``n`` runs and that variance ``d``. Snee and Marquardt look for a
variance of at most 1 and a G-efficiency of at least 50%. The effects are read through
the centroid of the design's blends, which is the design's centroid run.

A cut region can be a simplex itself: no component above a half of a three-component
blend leaves the triangle between the three 50:50 blends. Such a region takes the
``3q + 1`` blends of the simplex design, in its own coordinates. With ``n_replicates``,
``budget`` counts every replicate, and ``max_prediction_variance`` is that of the
finished design. A region too large to list every vertex of takes a sample of its
vertices, and ``vertices_sampled`` in the metadata says so. A ``min_when_used`` or a constraint that
leaves the region in pieces is refused, with the reason: ``design_type="mixture"``
builds a design inside such a region. From four components on, a screening design
cannot estimate every blending term of a pair.

- Piepel, G. F. (1982). Measuring component effects in constrained mixture experiments.
  *Technometrics* 24(1), 29-39.
- Snee, R. D. and Marquardt, D. W. (1976). Screening concepts and designs for experiments
  with mixtures. *Technometrics* 18(1), 19-29.

Space-filling designs: no model assumed
---------------------------------------

Space-filling designs suit computer experiments, Gaussian-process and machine-learning
surrogates, and exploration where the shape of the response is unknown. ``budget``
sets the number of runs; the default is ``10 * k``.

.. code-block:: python

   box = [Factor(name=n, low=0, high=10) for n in "ABC"]
   methods = ["latin_hypercube", "maximin_lhs", "uniform", "sobol", "halton", "maximin", "audze_eglais"]
   methods.append("maximum_entropy")
   methods.append("imse")
   for design_type in methods:
       m = generate_design(box, design_type=design_type, budget=20, random_state=0).metadata
       print(design_type, round(m["min_distance"], 2), round(m["centered_l2_discrepancy"], 4))

.. list-table:: Twenty runs in three factors (coded distances)
   :header-rows: 1

   * - Design type
     - Smallest distance between runs (higher is more spread)
     - Squared centered L2 discrepancy (lower is more uniform)
   * - ``latin_hypercube``
     - 0.21
     - 0.0062
   * - ``maximin_lhs``
     - 0.68
     - 0.0030
   * - ``uniform``
     - 0.47
     - 0.0023
   * - ``sobol``
     - 0.35
     - 0.0051
   * - ``halton``
     - 0.40
     - 0.0039
   * - ``maximin``
     - 1.07
     - 0.0790
   * - ``audze_eglais``
     - 1.00
     - 0.1636
   * - ``maximum_entropy``
     - 1.00
     - 0.1376
   * - ``imse``
     - 0.71
     - 0.0195

The two columns measure different things. A maximin design keeps runs as far apart as
possible, which pushes them to the faces and corners of the region; in 8 or more factors
most runs of a ``"maximin"`` design sit on the levels -1, 0 and +1, so runs coincide
when projected onto a few factors. A uniform design matches the fraction of runs in
every sub-box to that sub-box's volume. The discrepancy column is Hickernell's squared
centered L2 discrepancy, ``CD^2``, the value ``scipy.stats.qmc.discrepancy`` returns and
``metadata["centered_l2_discrepancy"]`` reports. The Latin
hypercube types also guarantee that each factor's range is cut into ``n`` slices with
one run in each, which the maximin and sequence designs do not.

``"audze_eglais"`` treats the runs as charges that repel each other, and gives the
design of least potential energy: the sum over the pairs of runs of
:math:`1 / d_{ij}^2`, with :math:`d_{ij}` the distance between two runs (Audze and Eglais,
1977). ``"maximin"`` looks only at the closest pair, so many arrangements tie and the runs
away from that pair are placed loosely. The energy counts every pair, so each run is
placed against all the others: nine runs in two factors are the 3 by 3 grid, and the
twenty runs in the table have an energy of 60.9 against 71.1 for the maximin design. Like
``"maximin"`` it puts runs on the faces and corners. ``metadata["potential_energy"]``
reports the energy.

A design for a Gaussian-process surrogate: maximum entropy
----------------------------------------------------------

A Gaussian-process model says that the responses at two runs are correlated, the more so
the closer the runs:

.. math::

   R_{ij} = \exp\Big(-\sum_k \theta_k (x_{ik} - x_{jk})^2\Big).

Two runs that are close tell nearly the same thing. ``"maximum_entropy"`` gives the design
whose responses are the least predictable from each other: the determinant of the runs'
correlation matrix :math:`R` is as large as it can be, which is the design of largest
entropy (Shewry and Wynn, 1987). The other space-filling types look at distances alone.
This one is made for a surrogate with a stated correlation.

``theta`` holds :math:`\theta_k` for each factor by name, in 1 / (the factor's units
squared). A larger value says the response changes over a shorter distance in that factor,
and the design then gives that factor more levels:

.. code-block:: python

   surrogate_factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
   rough_in_t = generate_design(
       surrogate_factors,
       design_type="maximum_entropy",
       budget=8,
       random_state=0,
       theta={"T": 0.0016, "P": 0.0625},
   )
   print(sorted(rough_in_t.design_actual["T"].round(0).unique().tolist()))  # [100.0, 129.0, 138.0, 162.0, 171.0, 200.0]
   print(sorted(rough_in_t.design_actual["P"].round(0).unique().tolist()))  # [1.0, 5.0]

Here the correlation between two runs 50 degrees apart is :math:`\exp(-0.0016 \times 50^2)
= 0.02`, and between two runs 2 bar apart it is :math:`\exp(-0.0625 \times 2^2) = 0.78`.
The response changes fast with ``T`` and slowly with ``P``, so the eight runs take six
levels of ``T`` and the two ends of ``P``.

* **Without** ``theta`` each of the ``k`` factors takes ``4 / (k range^2)``: a correlation
  of 0.37 between two runs half a range apart in every factor. The same eight runs are
  then the 3 by 3 grid without its center.
* **After a first set of runs**, a fitted model gives the values:
  ``theta=dict(zip(fit.inputs, fit.theta))``, with ``fit`` from
  :func:`~process_improve.experiments.gaussian_process.fit_gaussian_process`.
* **As** ``theta`` **grows** the runs become uncorrelated and the design tends to a maximin
  design (Johnson, Moore and Ylvisaker, 1990). Seven runs in two factors are within 8% of
  the largest smallest distance seven points in a square can have at ``theta`` of 1 per
  coded unit squared, and within 0.5% at 10.
* **The runs lie on the bounds**, more so in many factors: with 6 factors and 60 runs, 95%
  of the settings are a low or a high. When the projections onto single factors matter,
  use ``"maximin_lhs"`` or ``"maxpro"``.
* **Two refusals.** When the runs are so strongly correlated that their correlation matrix
  is singular to working precision (20 runs in one factor at the default), and when no two
  runs are correlated at all, the determinant cannot rank designs: the message says which,
  and to give a larger or a smaller ``theta``.

``metadata["log_det_correlation"]`` reports the log determinant, 0 for uncorrelated runs
and negative otherwise, and ``metadata["theta"]`` the values used. The search exchanges
runs with points of a sample of the region and follows with a continuous search within
the region, from up to 31 starts. The determinant has several local optima close to
the best one, so two seeds can differ in the last half percent of the determinant to the
power ``1 / n``.

The design that predicts best: IMSE
-----------------------------------

A surrogate is built to predict the response where no run was made. Under the
Gaussian-process model above, the prediction at a point :math:`x` has an error variance
that is this fraction of the process variance:

.. math::

   1 - r^T R^{-1} r + \frac{(1 - 1^T R^{-1} r)^2}{1^T R^{-1} 1},

with :math:`r` the correlations between the response at :math:`x` and at the runs. It is 0
at a run and grows away from the runs. ``"imse"`` gives the design that makes its average
over the box, the integrated mean squared error, as small as it can be (Sacks, Welch,
Mitchell and Wynn, 1989). The average is the square of the ``std_error`` that
``fit.predict`` reports, averaged over the box and divided by ``fit.sigma2``.

.. code-block:: python

   from process_improve.experiments.designs_space_filling import integrated_mse

   predicting = generate_design(box, design_type="imse", budget=20, random_state=0)
   print(round(predicting.metadata["integrated_mse"], 3))  # 0.068
   settings = predicting.design_actual[["A", "B", "C"]]
   print(round(float(settings.min().min()), 1), round(float(settings.max().max()), 1))  # 1.0 9.0

   for design_type in [*methods, "maxpro"]:
       runs = generate_design(box, design_type=design_type, budget=20, random_state=0).design_actual
       coded = (runs[["A", "B", "C"]].to_numpy() - 5) / 5
       print(design_type, round(integrated_mse(coded, theta=1.0), 3))

.. list-table:: Twenty runs in three factors: the integrated mean squared error, as a fraction of the process variance
   :header-rows: 1

   * - Design type
     - Integrated mean squared error (lower predicts better)
   * - ``imse``
     - 0.068
   * - ``maximin_lhs``
     - 0.093
   * - ``maxpro``
     - 0.103
   * - ``uniform``
     - 0.110
   * - ``sobol``
     - 0.118
   * - ``halton``
     - 0.122
   * - ``latin_hypercube``
     - 0.131
   * - ``maximin``
     - 0.186
   * - ``maximum_entropy``
     - 0.269
   * - ``audze_eglais``
     - 0.377

* **The runs stay off the faces of the box.** A run on a face spends half of what it tells
  on points outside the box. The twenty runs above have settings from 1.0 to 9.0 in
  factors that go from 0 to 10, and the three designs that put runs on the faces and
  corners are at the bottom of the table.
* **Without** ``theta`` each factor takes ``4 / range^2``: a correlation of 0.37 between
  two runs half a range apart in one factor, whatever the number of factors. That differs
  from ``"maximum_entropy"``, whose default shrinks with the number of factors.
  ``theta`` is given in the same way for both.
* **The value says what the runs are worth.** ``metadata["integrated_mse"]`` is the
  fraction of the response's variance that the prediction misses, on average over the box:
  0 for a perfect prediction, and ``1 + 1 / n`` for ``n`` runs that tell nothing about the
  rest of the box. At the default ``theta`` ten runs per factor leave 0.0007 in 2
  factors, 0.12 in 4, 0.42 in 6 and 0.87 in 10: a response that changes that fast in every
  one of 10 factors is not predicted from 100 runs, whatever the design.
* **Small designs are not the usual shapes.** Nine runs in two factors are not the 3 by 3
  grid, whose best spacing leaves 0.0292 against the design's 0.0287. Eight runs in three
  factors are not a cube: they are four corners of one cube and the other four corners of
  a smaller one.
* **The runs gather when** ``theta`` **is small in many factors.** A response that changes
  slowly is predicted well from its slopes at one point, and runs close together tell the
  slopes. Forty runs in 10 factors at a ``theta`` of 0.05 per coded unit squared all end
  within 0.15 of the center in every factor. No experiment can use such runs, so the
  design is refused when the runs are that strongly correlated (the least eigenvalue of
  their correlation matrix is under ``1e-5``), and the message says to give a larger
  ``theta``. Ten runs in one factor at the default are refused for the same reason. A
  ``theta`` at which no two runs are correlated is refused too.
* **The plain box only.** A constrained region, mixture components and a factor with a
  ``min_when_used`` are refused: the average over the box has a closed form, which the
  search relies on.

The search moves the runs by a bounded continuous method, with the exact criterion and its
gradient, from up to 8 Latin hypercubes, fewer for a large design. In the tests every seed
reaches the same value to 7 digits for up to 50 runs in 5 factors. Twenty runs in 3 factors
take 0.1 s, 60 runs in 6 factors 1 s, and 100 runs in 10 factors 12 s.

Constrained regions and mixtures
--------------------------------

``"sobol"``, ``"halton"``, ``"maximin"``, ``"audze_eglais"`` and
``"maximum_entropy"`` also work inside a
constrained region or a constrained mixture, through :class:`~process_improve.experiments.DesignRegion`:

.. code-block:: python

   from process_improve.experiments import Constraint

   factors = [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)]
   heat = Constraint(expression="3*T + 5*D <= 600")
   result = generate_design(factors, design_type="maximin", budget=12, constraints=[heat])

* ``"sobol"`` and ``"halton"`` map the sequence onto the region (onto the simplex for
  a mixture, through a map that keeps uniform points uniform) and skip its infeasible
  points. A Sobol design is balanced only in a plain box and with a power of two runs: at
  8, 16, 32 or 64, each factor's range cut into as many equal slices has one run in each.
  The twenty runs of the table above are the first twenty of a longer sequence, so some
  slices hold two or three runs and others none.
* ``"maximin"`` chooses the runs from a dense uniform sample of the region plus its
  boundary points, by a farthest-point build followed by exchanges. A continuous search
  within the region then moves them off the sample's points. In a constrained or mixture
  region the search is made once, on the best runs the exchanges found, and for up to 200
  coordinates (runs times factors) only; a larger design, and one in a region with a count
  rule, keeps the sample's points. ``"audze_eglais"``, ``"maximum_entropy"`` and
  ``"maxpro"`` follow their exchanges with the same search.
* ``"audze_eglais"`` chooses them from the same sample, by exchanges that lower the
  energy. Six blends of three components are the pure components and the 50:50 blends.
* ``"maximum_entropy"`` chooses them from the same sample, by exchanges that raise the
  determinant. For a mixture, ``theta`` is per proportion squared.

The Latin hypercube types refuse a constrained or mixture region, and a factor with a
``min_when_used``: their guarantee is about each factor's range, which a constraint or a
gap cuts into pieces of unequal length. ``"imse"`` refuses them too.

Categorical factors, or many runs: clustered MaxPro
---------------------------------------------------

``"clustered_maxpro"`` is the one space-filling type that takes a categorical factor
beside the continuous ones, and it places hundreds of runs in seconds (Lekivetz and Jones,
2015). A constraint may name the levels:

.. code-block:: python

   reactor = [
       Factor(name="T", low=100, high=200),
       Factor(name="P", low=1, high=5),
       Factor(name="catalyst", type="categorical", levels=["A", "B", "C"]),
   ]
   no_b_when_hot = Constraint(expression="not (catalyst == 'B' and T > 150)")
   sheet = generate_design(
       reactor, design_type="clustered_maxpro", budget=30, constraints=[no_b_when_hot], random_state=0
   ).design_actual
   print(sheet.groupby("catalyst")["T"].agg(["count", "min", "max"]).round(0))
   #           count    min    max
   # catalyst
   # A            12  103.0  198.0
   # B             7  100.0  150.0
   # C            11  101.0  200.0

Catalyst B is run only up to 150, and gets fewer runs: it may be used in half of the region
the other two cover.

How the runs are chosen:

* A uniform sample of the region is drawn, 50 points for each run (2000 at least, 5000 at
  most), each with a level of every categorical factor.
* Ward's method cuts the sample into as many clusters as there are runs, by the settings
  of the continuous factors.
* One sample point is taken from each cluster: the set that does best on the maximum
  projection criterion, found by exchanges from several starting sets. So every run is a
  point of the region, and no two runs share a setting of a continuous factor.

With categorical factors the criterion is that of Joseph, Gul and Ba (2020). Two runs at
one level of a factor with :math:`L` levels count :math:`(L + 1)^2` times as much as two
runs at different levels, so the runs that share a level are the ones kept furthest apart
in the continuous factors. Nothing forces the levels to be used equally often; without
constraints they come out within a run or two of equal.

On the plain box ``"maxpro"`` reaches a lower (better) value of the same criterion, and
takes longer. ``"clustered_maxpro"`` places 1000 runs at most, and needs one
continuous factor or more.

Filling the gaps beside runs already made
-----------------------------------------

A factorial puts its runs on the corners of the region, which suits a polynomial and
leaves the inside empty. Before a Gaussian-process model, or any model that needs runs
throughout the region, ``augment_design`` adds runs that fill the gaps. The existing runs
stay as they are, and count as runs the new ones keep away from:

.. code-block:: python

   import itertools

   import numpy as np
   import pandas as pd

   from process_improve.experiments import augment_design

   corners = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=["A", "B", "C"])
   for method in ("maximin", "maxpro"):
       filled = augment_design(corners, "add_runs_space_filling", n_additional_runs=6, method=method)
       levels = np.unique(pd.DataFrame(filled["new_runs"])["A"].round(6))
       print(method, round(filled["min_distance"], 2), len(levels))
   # maximin 1.41 3
   # maxpro 0.87 6

* ``"maximin"``, the default, makes the smallest distance from a new run to any other run,
  new or existing, as large as it can. Here the six new runs are the centers of the cube's
  six faces, each 1.41 from its nearest run. They take only three levels of ``A``, so
  several of them coincide when the runs are projected onto one factor.
* ``"maxpro"`` minimizes the maximum projection criterion over the pairs of runs that hold
  a new one. Each new run then takes a level of every factor that no other run uses, so the
  runs stay apart when only some of the factors turn out to matter. The price is a
  smaller distance in the full space.

``result["min_distance"]`` is the smallest distance from a new run to any other run, in
coded units. The pairs between two existing runs do not count in either criterion: no
choice of the new runs changes them.

Pass ``region=`` to keep the new runs to its limits, as for ``"add_runs_optimal"``. A
mixture design is filled in the simplex its blends span, and its distances are in
proportions. The new runs are chosen from a uniform sample of the region, which
``random_state`` seeds, and then moved by a continuous search within the region.

References
----------

- Audze, P. and Eglais, V. (1977). New approach for planning out of experiments. *Problems of
  Dynamics and Strengths*, 35, 104-107.
- Johnson, M. E., Moore, L. M. and Ylvisaker, D. (1990). Minimax and maximin distance designs.
  *Journal of Statistical Planning and Inference*, 26(2), 131-148.
- Jones, B., Lekivetz, R., Majumdar, D., Nachtsheim, C. J. and Stallrich, J. W. (2020).
  Construction, properties, and analysis of group-orthogonal supersaturated designs.
  *Technometrics*, 62(3), 403-414.
- Joseph, V. R., Gul, E. and Ba, S. (2020). Designing computer experiments with multiple types of
  factors: the MaxPro approach. *Journal of Quality Technology*, 52(4), 343-354.
- Lekivetz, R. and Jones, B. (2015). Fast flexible space-filling designs for nonrectangular regions.
  *Quality and Reliability Engineering International*, 31(5), 829-837.
- Lin, D. K. J. (1993). A new class of supersaturated designs. *Technometrics*, 35(1), 28-31.
- Sacks, J., Welch, W. J., Mitchell, T. J. and Wynn, H. P. (1989). Design and analysis of computer
  experiments. *Statistical Science*, 4(4), 409-423.
- Shewry, M. C. and Wynn, H. P. (1987). Maximum entropy sampling. *Journal of Applied Statistics*,
  14(2), 165-170.
- Xu, H. (2002). An algorithm for constructing orthogonal and nearly-orthogonal arrays with mixed
  levels and small runs. *Technometrics*, 44(4), 356-368.
