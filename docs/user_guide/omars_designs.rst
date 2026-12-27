Generating OMARS Designs
========================

OMARS designs (orthogonal minimally aliased response surface designs) are
three-level designs that sit between screening designs and full response
surface designs.  Every main effect is orthogonal to every other main effect
*and* to all second-order terms (the pure quadratics and the two-factor
interactions), so all aliasing is confined to the second-order block, where it
is kept *minimal*.

:func:`~process_improve.experiments.generate_omars` constructs such designs on
demand with an integer linear program (ILP).  Unlike the minimal
conference-foldover member produced by ``generate_design(design_type="omars")``
(which has fewer runs than the full second-order model has terms: with an even
number of factors the main and quadratic effects alone use them all), the designs
from ``generate_omars`` are sized to support a full second-order analysis with
:func:`~process_improve.experiments.analyze_omars`.

.. note::

   OMARS® is a registered trademark of KU Leuven Research & Development.
   process-improve uses the name only for the class of designs defined by
   Núñez Ares and Goos (2020), and is not affiliated with, or endorsed by,
   KU Leuven, Minitab or Effex.

.. note::

   ``generate_omars`` solves its ILP with HiGHS, through ``scipy.optimize.milp``,
   which is part of the core install, so no extra is needed.  The ``ilp`` extra
   that used to supply the CBC solver is deprecated and now installs nothing.

Quick start
-----------

.. code-block:: python

   from process_improve.experiments import Factor, generate_omars, analyze_omars

   factors = [Factor(name=n, low=-1, high=1) for n in "ABCDE"]

   # Smallest foldover OMARS design that still leaves error degrees of freedom.
   result = generate_omars(factors)
   print(result.metadata["n_runs_selected"], result.metadata["expected_error_df"])
   print(result.metadata["omars_verified"])  # True

   # The design is ready for the staged OMARS analysis. A simulated response
   # stands in for the measurements here.
   import numpy as np

   design = result.design[result.factor_names]
   rng = np.random.default_rng(1)
   y = 3 * design["A"] - 2 * design["B"] + 1.5 * design["A"] ** 2 + rng.normal(0, 0.5, len(design))
   analysis = analyze_omars(design, y)
   print(analysis.success, analysis.active_main_effects)  # True ['A', 'B']

For a design run in blocks, keep its ``Block`` column, or pass ``blocks=``. The blocks
are fitted as a fixed effect: a difference between blocks is not counted as error and is
not found as an interaction or a square, and no result changes when every response of
one block is shifted by a constant. The main effects must be orthogonal to the blocks,
as a blocked definitive screening design has them: ``generate_design`` keeps each run
and its mirror image in one block, with a center run in each block (Jones and
Nachtsheim, 2016), so the blocks are orthogonal to the main effects and to the fake
factors that give the error.

.. code-block:: python

   from process_improve.experiments import generate_design

   blocked = generate_design(
       factors, design_type="dsd", n_blocks=2, budget=18, n_center_points=2, random_state=1
   )
   blocked_runs = blocked.design[[*blocked.factor_names, "Block"]]
   rng = np.random.default_rng(1)
   blocked_y = (
       3 * blocked_runs["A"] - 2 * blocked_runs["B"] + 4 * (blocked_runs["Block"] == 2)
       + rng.normal(0, 0.5, len(blocked_runs))
   )
   analysis = analyze_omars(blocked_runs, blocked_y)
   print(analysis.details["n_blocks"], analysis.active_main_effects)  # 2 ['A', 'B']

A design can leave no degrees of freedom for error: a definitive screening design of an
even number of factors with one center run fills every degree of freedom of the full
second-order model, and ``generate_design`` warns when it builds one. ``analyze_omars``
then has no t-test of each main effect. It judges the main effects by their size (Jones
and Nachtsheim, 2017) and against the second-order space, and the main effects it finds
inactive are its error estimate for the second-order terms. ``initial_error_df`` is zero,
and ``details`` holds each test. This misses main effects when second-order effects are
active, so add center runs or fake factors where the budget allows. The documentation of
:mod:`process_improve.experiments.omars` gives the steps, where they differ from the
paper, and how often they are right.

.. code-block:: python

   import warnings

   six = [Factor(name=n, low=-1, high=1) for n in "ABCDEF"]
   with warnings.catch_warnings():
       warnings.simplefilter("ignore")  # the warning that nothing is left for error
       smallest = generate_design(six, design_type="dsd", n_center_points=1)
   runs = smallest.design[smallest.factor_names]
   rng = np.random.default_rng(1)
   y = 3 * runs["A"] - 2 * runs["B"] + rng.normal(0, 0.5, len(runs))
   analysis = analyze_omars(runs, y)
   print(len(runs), analysis.initial_error_df, analysis.active_main_effects)  # 13 0 ['A', 'B']
   print(analysis.details["no_main_effect_p_value"] < 0.05)  # True

You can pin an exact run size or search a window:

.. code-block:: python

   result = generate_omars(factors, n_runs=33)
   result = generate_omars(factors, n_runs_range=(31, 41))

The method
----------

Every design produced here is a **foldover** :math:`[H; -H; 0]`: a half-design
:math:`H`, its mirror image :math:`-H`, and a single center run.  The foldover
structure makes three of the four OMARS-defining conditions hold automatically,
which is what keeps the construction tractable.

For a design coded to :math:`\{-1, 0, +1\}`:

- **Balance** is automatic: a run :math:`h` and its mirror :math:`-h` cancel,
  so every main-effect column sums to zero.
- **Main effects clear of the two-factor interactions** is automatic: the term
  :math:`x_i x_a x_b` is an *odd* function, so the contributions from :math:`h`
  and :math:`-h` cancel.
- **Main effects clear of the pure quadratics** is automatic: :math:`x_i x_j^2`
  is odd in :math:`x_i`, so those contributions cancel too.
- **Quadratics are estimable** because the center run makes each :math:`x_i^2`
  column take the value 0 at least once (so it is not constant).

The condition that is **not** automatic is the mutual orthogonality of the
main effects.  That condition is *linear* in the binary "include half-run"
variables :math:`s_r`: for every pair of factors :math:`i < j`,

.. math::

   \sum_r \left( x_{r,i}\, x_{r,j} \right) s_r = 0 .

Each factor must also reach an outer level in at least one half-run,
:math:`\sum_r |x_{r,i}|\, s_r \ge 1`; a factor left at its middle level
throughout has an all-zero column, which is orthogonal to everything but is not
a three-level factor.  The run count is :math:`N = 2\sum_r s_r + 1`.  The ILP
therefore selects a half-design from the :math:`(3^k - 1)/2` distinct non-mirror
three-level runs subject to only :math:`k(k-1)/2` equality constraints and
:math:`k` coverage constraints.  Because the coefficients are integers, the
constraints are exact.  Every selection the solver returns is re-checked
exactly, and a floating-point :func:`~process_improve.experiments.is_omars`
re-check guards every accepted design as a sanity check.

The estimability frontier
~~~~~~~~~~~~~~~~~~~~~~~~~

A foldover cannot fit a full second-order model at just any run size, and the
threshold is higher than simply counting parameters.

Every second-order term is an **even** function of the factors, so the
quadratic and interaction columns of :math:`H` and :math:`-H` are *identical*.
The even block of the model matrix therefore has at most :math:`h + 1` distinct
rows, against :math:`1 + k(k+1)/2` columns (an intercept, :math:`k` quadratics
and :math:`k(k-1)/2` interactions).  The main effects live in the odd block and
contribute at most :math:`k` more, so for every foldover

.. math::

   \mathrm{rank}(X) \le k + \min\!\left(h + 1,\; 1 + \tfrac{k(k+1)}{2}\right),

with equality for half-designs in general position.  The full second-order
model is therefore estimable only from

.. math::

   N = k^2 + k + 1

runs: 13, 21, 31, 43 and 57 runs for three to seven factors.  This exceeds the
parameter count :math:`1 + 2k + k(k-1)/2` by exactly :math:`k(k-1)/2`, the number
of two-factor interactions, so "more runs than parameters" is *not* a sufficient
test at any factor count.
Sizing starts at this frontier, and ``n_runs`` below it is refused.

Choosing ``model="main_quadratic"`` drops the interactions from the model being
sized for, which lowers the frontier to the definitive screening design's
:math:`2k + 1` runs.

Choosing the run size and the design
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- When ``n_runs`` is given it is used directly.  ``n_runs - center_runs`` must
  be even, and ``n_runs`` must reach the **estimability frontier** described
  above; a smaller value is rejected rather than silently producing a design
  that cannot fit the model.
- Otherwise the solver minimizes the run count within a window to find the
  smallest feasible design that still leaves error degrees of freedom.  A
  feasible size is not always a usable one: when no design found at that size
  can estimate the model, the search moves up the window one size at a time
  (``omars_search.run_sizes_searched`` counts the sizes tried).  A size that
  needs more half-runs than the :math:`(3^k - 1)/2` distinct ones can only be
  built by repeating half-runs, which the exhaustive search does for three and
  four factors.
- Candidate designs are then collected at that run size, in one of two ways
  (``metadata["search_mode"]`` says which):

  - ``"exhaustive"``: when the design class is small enough (three or four
    factors at moderate sizes), every feasible design is enumerated, so the
    selection below is exact.
  - ``"multistart"``: otherwise the ILP is solved repeatedly with random linear
    objectives (``n_restarts`` of them).  Each objective steers the solver
    towards a different feasible design.  Each of these solves stops after a
    fixed number of branch-and-bound nodes (``solver_options["node_limit"]``,
    default 100) and returns the best design found by then, which ends it at
    the same point on every run, so a fixed ``random_state`` reproduces the
    design.  Designs that differ only in run order, factor order or factor
    signs are counted once.  For the ``"dominance"`` and ``"d_efficiency"``
    criteria, each design found is then improved by a local search that swaps
    one, two or three half-runs at a time while keeping the main effects
    orthogonal, moving to a swap whenever it raises the D-efficiency.

  A valid OMARS design can still leave the model it was sized for
  rank-deficient; such designs are set aside before the selection, and each
  one adds a constraint to later solves that excludes every design sharing its
  rank deficiency.  The winner is chosen by ``selection_criterion``:

  - ``"d_efficiency"`` maximizes the D-efficiency of the model the design is
    sized for.
  - ``"dominance"`` (default) does the same.  It keeps the Pareto front on
    D-efficiency (higher is better) and the maximum second-order correlation
    (lower is better), and takes the member of highest D-efficiency.  Of designs
    that tie exactly on it, this is the one of lowest correlation.
  - ``"min_second_order_correlation"`` minimizes the largest second-order
    correlation.
  - ``"a_optimal"`` minimizes the summed coefficient variance
    :math:`\operatorname{tr}\left((X^\top X)^{-1}\right)` of that model.

  Under every criterion, a design with a second-order column that never
  varies (a term it cannot estimate) ranks last.

- Optionally, ``satisfice`` sets *acceptability thresholds* that are applied
  **before** the dominance/criterion step: a design is kept only if it clears
  every threshold.  Supported keys are ``"d_efficiency"`` (a minimum) and
  ``"max_second_order_correlation"`` (a maximum), e.g.
  ``satisfice={"d_efficiency": 5.0, "max_second_order_correlation": 0.7}``.
  A limit on the correlation is how to weigh it against the D-efficiency: the
  default then returns the most D-efficient design within the limit.  Nunez Ares
  and Goos (2020) discard designs that fail such bars (satisficing), drop the
  dominated ones, and leave the choice along the Pareto front to the
  experimenter; ``generate_omars`` returns one design of that front, not the
  front.  A ``ValueError`` is raised if no enumerated design meets the thresholds.

The returned :class:`~process_improve.experiments.DesignResult` records the
provenance and a search report under ``metadata`` (``family``, ``sparsity``,
``expected_error_df``, ``d_efficiency``, ``max_second_order_correlation``,
``solver_status`` and an ``omars_search`` report).  The report counts the ILP
solves and their time, the solves a node or time limit stopped, and the
rank-deficient designs set aside, and it says whether the run size was proven to
be the smallest in the window.

Performance: iterations and timing by factor count
--------------------------------------------------

The table below reports, for the automatic smallest-size search at
``n_restarts=8``, the size of the candidate half-pool, the run size of the
design returned, the resulting error degrees of freedom, how the candidates were
collected, the number of ILP solves performed (the *iteration count*: the
minimize-size solve, plus a feasibility solve and the restarts on the multistart
path) and the wall-clock time of the whole call.  The run size is the
estimability frontier :math:`k^2 + k + 1` described above, and the error degrees
of freedom follow as :math:`N - (1 + 2k + k(k-1)/2)`; both are exact.  Times were
measured on an ``x86_64`` machine with CPython 3.11 and SciPy 1.17.1 (HiGHS
1.12), single-threaded, with the default ``solver_options``; they are indicative,
vary by machine, and scale with ``n_restarts``.

.. list-table::
   :header-rows: 1
   :widths: 8 12 8 8 12 9 10

   * - Factors :math:`k`
     - Half-pool size
     - Runs :math:`N`
     - Error df
     - Search
     - ILP solves
     - Time (s)
   * - 3
     - 13
     - 13
     - 3
     - exhaustive
     - 1
     - < 0.1
   * - 4
     - 40
     - 21
     - 6
     - exhaustive
     - 1
     - 11
   * - 5
     - 121
     - 31
     - 10
     - multistart
     - 10
     - 2.8
   * - 6
     - 364
     - 43
     - 15
     - multistart
     - 10
     - 13
   * - 7
     - 1093
     - 57
     - 21
     - multistart
     - 10
     - 41

On the exhaustive path the time is the enumeration (about 250,000 four-factor
designs), not the solver.  On the multistart path the iteration count is set by
``n_restarts`` and can be lower when the search stops early because new solves
only repeat designs already found.  Each restart is bounded by
``solver_options["node_limit"]`` (default 100 branch-and-bound nodes), so its cost
grows with the half-pool size :math:`(3^k - 1)/2` and the run size the frontier
demands, but not without limit.  The time beyond the solves is the local search.
At the default ``n_restarts=50`` the five-factor search takes about 20 s and the
six-factor search about 70 s.

``generate_design(factors, design_type="omars_ilp", budget=N)`` does not spend a
fixed number of restarts: it stops at a run size once eight solves in a row have
returned an estimable design that, after the local search, does not improve the
Pareto front on D-efficiency and the maximum second-order correlation, with 50
restarts as the ceiling.  For six factors and ``budget=17`` that is about 20
solves, under 20 s.

``solver_options["time_limit"]`` (default 60 s per solve) is a safety cap, not
the budget: if it stops a solve, the result depends on the machine's speed, and
``metadata["omars_search"].time_limited_solves`` counts those solves.  Beyond
seven factors the half-pool triples with each factor; pin ``n_runs`` or use
``model="main_quadratic"``, whose frontier is only :math:`2k + 1`.

The level of the second-order tests
-----------------------------------

:func:`~process_improve.experiments.analyze_omars` tests the main effects against the
error of the full second-order model, pools the main effects it finds inactive into
that error, and tests the second-order terms against the pooled variance. The
main-effect tests are exact. A second-order test holds its level in the analyses where
every main effect found active is real: given that every other main effect was pooled,
the pooled sum of squares does not depend on what was pooled.

A main effect found active by chance is the exception. It is found when the error
estimate happens to be too small, and the second-order tests divide by that estimate,
so they then reject several times more often than their level (in 48% of such analyses
at a level of 5%, for the first design below). Over all analyses of pure noise the
second-order tests reject more often than their level:

.. list-table:: Fraction of analyses of pure noise in which the overall second-order test rejects
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Design
     - ``alpha_main``
     - At 0.05
     - At 0.10
     - At 0.20
   * - Definitive screening design, 6 factors, 17 runs
     - 0.05
     - 0.11
     - 0.17
     - 0.27
   * - Definitive screening design, 6 factors, 17 runs
     - 0.20
     - 0.22
     - 0.31
     - 0.44
   * - OMARS design, 5 factors, 31 runs
     - 0.05
     - 0.08
     - 0.14
     - 0.26

The excess grows with ``alpha_main``, because a looser main-effect test finds more main
effects by chance, and it is larger with few degrees of freedom for error.

``second_order_p_values="simulated"`` gives each second-order test the fraction of 100,000
analyses of pure noise, run in the same stages with the same degrees of freedom, whose
F-test p-value is at most the one found. These tests reject pure noise at their level.
They reject less often than their level when main effects are active, as fewer main
effects are then pooled than in the analyses of noise: the simulated p-value is the
cautious one of the two, and is never below the F-test's.

.. code-block:: python

   # The blocked runs and their response, from the quick start.
   by_f = analyze_omars(blocked_runs, blocked_y)
   simulated = analyze_omars(blocked_runs, blocked_y, second_order_p_values="simulated")
   print(by_f.second_order_overall_p_value, simulated.second_order_overall_p_value)  # 0.03282 0.077819

A main effect whose p-value is close to ``alpha_main`` is the sign to look for: if it is
not real, the second-order terms found beside it may not be either.

Limitations
-----------

- **Foldover family only.**  ``generate_omars`` builds the (dominant) foldover
  OMARS family.  The rarer non-foldover members from the enumerated catalog
  are a documented future extension.
- **Run-count parity.**  A foldover design has :math:`2h` half-runs and mirrors
  plus its center runs, so ``n_runs - center_runs`` must be even.
- **Second-order aliasing remains.**  Reaching the estimability frontier makes
  the full second-order model *fittable*; it does not make the second-order
  block orthogonal.  The quadratics and interactions stay mutually aliased -
  that is the "minimally aliased" in OMARS, not a defect - which is why
  :func:`~process_improve.experiments.analyze_omars` resolves them in stages
  rather than fitting them all at once.  Ask for more than the frontier run
  size to buy error degrees of freedom and lower second-order correlations.

References
----------

- Jones, B. and Nachtsheim, C. J. (2016).  "Blocking schemes for definitive
  screening designs."  *Technometrics*, 58(1):74-83.
- Jones, B. and Nachtsheim, C. J. (2017).  "Effective design-based model
  selection for definitive screening designs."  *Technometrics*, 59(3):319-329.
- Nunez Ares, J. and Goos, P. (2020).  "Enumeration and multicriteria selection
  of orthogonal minimally aliased response surface designs."  *Technometrics*,
  62(1):21-36.
- Nunez Ares, J. and Goos, P. (2019).  "An integer linear programing approach
  to find trend-robust run orders of experimental designs."  *Journal of Quality
  Technology*, 51(1):37-50.
