.. _split-plot-analysis:

Split-plot experiments
======================

Some factors are slow or expensive to change: a furnace temperature, a reactor
configuration, a batch of raw material. A split-plot experiment sets such a
*hard-to-change* factor once and then runs several settings of the easy factors
before changing it again. Each group of runs that shares one setting of the hard
factors is a *whole plot*; each run within it is a *subplot*.

That restriction gives the experiment two sources of error. Runs in the same whole
plot share whatever happened when it was set up (the furnace was a little hotter
than its dial said that day), and each run also has its own run-to-run error. The
hard-to-change factors change only from one whole plot to the next, so their effects
must be judged against the larger, whole-plot error, with as many degrees of freedom
as there are whole plots to spare. The easy factors are compared within whole plots,
where the whole-plot error cancels, so they are judged against the smaller run-to-run
error.

Ordinary least squares, which every other ``analysis_type`` uses, treats all the runs
as independent. It judges every effect against one pooled error, so the hard-to-change
factors look more significant than they are, and the easy factors less.
``analysis_type="split_plot"`` fits the model with a random whole-plot effect instead.

The corrosion experiment
------------------------

Box, Hunter and Hunter (2005, chapter 9) describe steel bars treated with four
coatings and baked at three furnace temperatures. Resetting the furnace is slow, so
six heats were run, each temperature twice, with one bar of each coating placed at
random in the furnace in every heat. The heats are the whole plots.

.. code-block:: python

   from process_improve.experiments import analyze_experiment, datasets

   df = datasets.corrosion().drop(columns="Position")
   df["Temperature"] = df["Temperature"].astype(str)  # three settings, analyzed as categories, as in the book

   result = analyze_experiment(
       df, response_column="Resistance", whole_plot="Heat", analysis_type=["anova", "split_plot"]
   )
   ols_p = {row["source"]: row["p_value"] for row in result["anova_table"]}
   print(f"{'term':<22}{'stratum':<12}{'F':>7}{'df':>9}{'p':>8}{'OLS p':>8}")
   for row in result["split_plot"]["tests"]:
       df_text = f"{row['df']}, {row['df_denominator']:.0f}"
       print(
           f"{row['source']:<22}{row['stratum']:<12}{row['F']:>7.2f}{df_text:>9}"
           f"{row['p_value']:>8.3f}{ols_p[row['source']]:>8.3f}"
       )

::

   term                  stratum           F       df       p   OLS p
   Temperature           whole_plot     2.75     2, 3   0.209   0.003
   Coating               subplot       11.48     3, 9   0.002   0.386
   Temperature:Coating   subplot        4.38     6, 9   0.024   0.852

The two analyses reach opposite conclusions. Least squares finds temperature highly
significant and coating not significant at all. The split-plot analysis tests
temperature against the variation between heats, on 3 degrees of freedom (6 heats,
less 3 for the temperature means), and finds it not significant. It tests coating and
the interaction against the variation between bars within a heat, which is much
smaller, and finds both significant. These F ratios follow from the sums of squares
of the book's split-plot ANOVA (Table 9.2).

The variance components say why:

.. code-block:: python

   components = result["split_plot"]["variance_components"]
   print(f"whole plot {components['whole_plot']:.1f}, residual {components['residual']:.1f}, "
         f"eta {components['eta']:.1f}")
   print(result["split_plot"]["error_df"])

::

   whole plot 1172.2, residual 124.5, eta 9.4
   {'whole_plot': 3, 'subplot': 9}

Heat-to-heat variation is more than nine times the bar-to-bar variation. Least squares
spreads that large heat-to-heat variation across all 24 bars, which drowns the coating
effects. It also compares temperature with a pooled error far smaller than the
heat-to-heat error temperature actually has to beat.

From a split-plot design to its analysis
----------------------------------------

``generate_design`` builds a split-plot design when ``hard_to_change`` names the slow
factors: a coordinate exchange sets them once for each whole plot, and chooses the runs
for the generalized least squares information. The design records each run's whole plot
in a ``WholePlot`` column, numbered from 1, so the analysis finds the whole plots without
being told:

.. code-block:: python

   import numpy as np

   from process_improve.experiments import Factor, generate_design

   factors = [
       Factor(name="Temperature", low=360, high=380, units="degC"),
       Factor(name="Pressure", low=1, high=3, units="bar"),
       Factor(name="Ratio", low=0.5, high=1.5),
   ]
   design = generate_design(
       factors, design_type="d_optimal", budget=20, hard_to_change=["Temperature"], model_type="interactions"
   )
   runs = design.design
   print(runs.head(4))

::

      RunOrder  Temperature  Pressure  Ratio  WholePlot
   1         1          1.0       1.0   -1.0          1
   2         2          1.0       1.0    1.0          1
   3         3          1.0      -1.0    1.0          1
   4         4          1.0      -1.0   -1.0          2
   Name: d_optimal design (coded)
   Size: 4 experiments; 5 columns.

The design is in the order the search leaves it: whole plot by whole plot, and not
randomized. ``random_state`` seeds the search, not a run order. To guard against a drift
over time, randomize it before running, within what the whole plots allow: the whole plots
in random order, and the runs in random order within each whole plot. That changes neither
the design nor its criterion:

.. code-block:: python

   import pandas as pd

   rng = np.random.default_rng(7)  # note the seed on the run sheet
   plots = rng.permutation(runs["WholePlot"].unique())
   shuffled = [runs[runs["WholePlot"] == plot].sample(frac=1, random_state=rng) for plot in plots]
   run_sheet = pd.concat(shuffled).assign(RunOrder=range(1, len(runs) + 1))

   setups = (run_sheet["WholePlot"] != run_sheet["WholePlot"].shift()).sum()
   print(setups == runs["WholePlot"].nunique())  # True: each whole plot is still set up once

Runs that were made already (``fixed_runs``) stay first, with the whole plots they are in.

Run the experiment, join the responses on, and analyze. Here the responses are
simulated, with a whole-plot error whose standard deviation is four times the run-to-run error's:

.. code-block:: python

   rng = np.random.default_rng(1)
   whole_plot_error = rng.normal(0, 2.0, runs["WholePlot"].max() + 1)[runs["WholePlot"]]
   y = (
       50 + 3 * runs["Temperature"] + 2 * runs["Pressure"] + runs["Pressure"] * runs["Ratio"]
       + whole_plot_error + rng.normal(0, 0.5, len(runs))
   )
   analysis = analyze_experiment(runs.assign(y=y), response_column="y", analysis_type="split_plot")
   for row in analysis["split_plot"]["tests"]:
       print(f"{row['source']:<22}{row['stratum']:<12}{row['df_denominator']:>6.1f}{row['p_value']:>9.4f}")

::

   Temperature           whole_plot     3.9   0.0014
   Pressure              subplot        9.1   0.0000
   Ratio                 subplot        9.2   0.7574
   Temperature:Pressure  subplot        9.1   0.5563
   Temperature:Ratio     subplot        9.1   0.8609
   Pressure:Ratio        subplot        9.1   0.0000

The 20 runs sit in 6 whole plots. Temperature, the only whole-plot term, is judged on
about 4 degrees of freedom; the others on about 9. Any other ``analysis_type`` on a
frame with a ``WholePlot`` column warns that least squares ignores the whole plots.
For data from elsewhere, name the column that labels the whole plots with
``whole_plot="Heat"``; it is never treated as a factor.

Two kinds of plot
-----------------

Some experiments have two sets of slow factors. A furnace temperature is set once for a
day; a coating thickness is set once for a tray of parts; the other factors are set for
each part. ``very_hard_to_change`` names the first set and ``hard_to_change`` the second.

In a *split-split-plot* design the two are nested: the very-hard-to-change factors are set
once for each whole plot, and the hard-to-change factors once for each *subplot* inside
it. The design has a ``WholePlot`` and a ``SubPlot`` column:

.. code-block:: python

   factors = [
       Factor(name="Furnace", low=800, high=900, units="degC"),
       Factor(name="Coating", low=10, high=30, units="um"),
       Factor(name="Time", low=5, high=15, units="min"),
       Factor(name="Speed", low=1, high=2, units="m/min"),
   ]
   nested = generate_design(
       factors,
       budget=24,
       model_type="main_effects",
       very_hard_to_change=["Furnace"],
       hard_to_change=["Coating"],
       random_state=1,
   )
   runs = nested.design
   print(nested.metadata["n_whole_plots"], nested.metadata["n_subplots"])
   # 4 8
   print(runs.head(7).to_string())

.. shortcut: tests/test_docs_doe_pages.py does not compare this block. Designs that are equally good tie in the
   search, and the last digit of a sum decides between them (issue 1988), so another processor may print
   another design. Compare it once the search breaks a tie by order.

::

      RunOrder  Furnace  Coating  Time  Speed  WholePlot  SubPlot
   1         1     -1.0     -1.0  -1.0    1.0          1        1
   2         2     -1.0     -1.0  -1.0    1.0          1        1
   3         3     -1.0     -1.0   1.0   -1.0          1        1
   4         4     -1.0      1.0   1.0    1.0          1        2
   5         5     -1.0      1.0   1.0   -1.0          1        2
   6         6     -1.0      1.0  -1.0   -1.0          1        2
   7         7      1.0      1.0   1.0    1.0          2        3

This order is not randomized either. Before running, put the whole plots in random order,
the subplots in random order within each whole plot, and the runs in random order within
each subplot. There are now three sources of error: the whole plots,
the subplots and the runs. ``analysis_type="split_plot"`` finds both columns and gives each
term the error of its own stratum. Here the responses are simulated:

.. code-block:: python

   rng = np.random.default_rng(1)
   plots = rng.normal(0, 2.0, 5)[runs["WholePlot"]] + rng.normal(0, 1.0, 9)[runs["SubPlot"]]
   y = 50 + 3 * runs["Furnace"] + 2 * runs["Coating"] + runs["Time"] + plots + rng.normal(0, 0.5, len(runs))
   analysis = analyze_experiment(
       runs.assign(y=y), response_column="y", analysis_type="split_plot", model="main_effects"
   )
   for row in analysis["split_plot"]["tests"]:
       print(f"{row['source']:<10}{row['stratum']:<11}{row['df_denominator']:>6.1f}{row['p_value']:>9.4f}")
   print(analysis["split_plot"]["error_df"])

.. shortcut: tests/test_docs_doe_pages.py does not compare this block. Designs that are equally good tie in the
   search, and the last digit of a sum decides between them (issue 1988), so another processor may print
   another design. Compare it once the search breaks a tie by order.

::

   Furnace   WholePlot     2.0   0.1307
   Coating   SubPlot       2.9   0.0020
   Time      residual     14.9   0.0000
   Speed     residual     14.9   0.0142
   {'WholePlot': 2, 'SubPlot': 3, 'residual': 14}

Furnace is judged on the 2 degrees of freedom that 4 whole plots leave, so its effect of 3
is not found: a factor that is set only 4 times is the least precisely known. A larger
budget gives more whole plots. Speed has no effect in the simulated process, so its p-value of
0.0142 is a false alarm, which a test at 5% raises one time in twenty.

In a *strip-plot* (two-way split-plot) design the two sets are crossed, with
``crossed=True``. The parts of a furnace load are then spread over the trays, and each
furnace load meets each tray in one run. The very-hard-to-change factors are set once for
each row, the hard-to-change factors once for each column, and the budget is the rows
times the columns:

.. code-block:: python

   crossed = generate_design(
       factors,
       budget=24,
       model_type="main_effects",
       very_hard_to_change=["Furnace"],
       hard_to_change=["Coating"],
       crossed=True,
       random_state=1,
   )
   print(crossed.metadata["n_rows"], crossed.metadata["n_columns"])
   # 4 6
   print(list(crossed.design.columns))
   # ['RunOrder', 'Furnace', 'Coating', 'Time', 'Speed', 'Row', 'Column']

Before running, put the rows in random order and the columns in random order.

The analysis is the same call: it finds the ``Row`` and ``Column`` columns of such a
design. For data from elsewhere, name the columns: ``whole_plot=["Lot", "Cycle"]``.

Both designs are D-optimal by default (``design_type="i_optimal"`` or ``"a_optimal"`` for
the others), for a variance of each kind of plot that is half the run-to-run variance.
``evaluate_design(design, random_effects={"WholePlot": 0.5, "SubPlot": 0.5})`` and
``compare_designs`` score them with those variances. The entry points differ in the ratio they
assume and in their default model:

.. list-table::
   :header-rows: 1
   :widths: 60 20 20

   * - Entry point
     - Variance ratio
     - Default model
   * - ``generate_design`` with ``hard_to_change``, and with ``very_hard_to_change``, nested or crossed
     - 0.5 (fixed)
     - ``"interactions"``
   * - ``split_plot_design`` with ``SplitPlotOptions``
     - 0.5
     - ``"interactions"``
   * - ``strip_plot_design`` with ``StripPlotOptions``, ``split_split_plot_design`` with ``SplitSplitPlotOptions``
     - 1.0 for each
     - ``"main_effects"``
   * - ``cost_aware_design``, ``cost_aware_run_order``
     - 1.0
     - ``"quadratic"``

``split_plot_design``, ``strip_plot_design`` and ``split_split_plot_design`` are in
``process_improve.experiments.designs_split_plot``; give their options the ratio an earlier experiment
estimated, such as the 9.4 of the corrosion experiment. Nested and crossed designs both take ``constraints`` and
``fixed_runs``; a candidate set and blocks are not yet taken with two kinds of plot.

How the analysis works
----------------------

The model is :math:`y = X\beta + Zu + e`, with :math:`Z` assigning each run to its whole
plot, independent whole-plot effects :math:`u` of variance :math:`\sigma^2_{wp}`, and
run errors :math:`e` of variance :math:`\sigma^2`.

* **Restricted maximum likelihood (REML).** The variance components are estimated by
  REML, which allows for the degrees of freedom the fixed effects use up, as the ANOVA
  mean squares do. With a single random effect, the likelihood depends only on the
  ratio :math:`\eta = \sigma^2_{wp} / \sigma^2`, and the fit solves for it to machine
  precision. In a balanced design such as the corrosion experiment, REML gives exactly
  the classical split-plot ANOVA. A whole-plot variance can be estimated as zero; the
  estimates are then those of least squares, and ``split_plot_note`` says so.
* **Satterthwaite's degrees of freedom.** Each test's denominator degrees of freedom
  come from Satterthwaite's approximation, which in a balanced design gives the
  whole-plot and subplot error degrees of freedom exactly. A comparison that spans both
  strata gets a value in between. They are computed from the expected information, so
  they equal Kenward and Roger's degrees of freedom; R's lmerTest uses the observed
  information instead, and in an unbalanced design gives slightly larger ones. Kenward
  and Roger's inflation of the standard errors is not applied. In a balanced design
  all of these agree. The tests check the results against lme4, lmerTest and pbkrtest.
* **The strata.** A term is in the ``whole_plot`` stratum when its model columns are
  constant within every whole plot, and in the ``subplot`` stratum otherwise. An
  interaction of a hard-to-change factor with an easy one is a subplot term.
* **Marginal (Type III) tests.** Each term is tested adjusted for all the others, with
  every categorical factor coded to sum-to-zero contrasts for the test, so that a main
  effect is averaged over the factors it interacts with. A formula gets the same tests
  whether it writes ``method``, ``C(method)`` or ``C(method, Sum)``; only its
  coefficients follow the coding it writes. The named models sum-code their categorical
  factors, so their coefficients are deviations from the grand mean.

The analysis refuses a model it cannot separate: one with aliased terms, one whose
whole-plot terms use up every whole plot (no whole-plot error is left to judge them
by), or one with no run-to-run error left.

The result, under ``result["split_plot"]``, holds:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Contents
   * - ``variance_components``
     - ``whole_plot`` and ``residual`` variances, and their ratio ``eta``, which a
       split-plot design is optimized for (``generate_design`` assumes 0.5)
   * - ``error_df``
     - Degrees of freedom of the ``whole_plot`` and ``subplot`` error strata
   * - ``tests``
     - One F-test per model term: ``df``, ``df_denominator``, ``F``, ``p_value`` and ``stratum``
   * - ``coefficients``
     - One t-test per model column, on its own degrees of freedom, with a confidence interval
   * - ``significant_terms``, ``not_significant_terms``
     - The terms on either side of ``significance_level``
   * - ``method``, ``df_method``, ``test_type``
     - ``"REML"``, ``"Satterthwaite"`` and ``"III"``

References
----------

* Box, G. E. P., Hunter, J. S. and Hunter, W. G. (2005). *Statistics for Experimenters*,
  2nd edition, chapter 9. Wiley.
* Goos, P. and Jones, B. (2011). *Optimal Design of Experiments: A Case Study
  Approach*, chapters 10 and 11. Wiley.
* Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance
  components. *Biometrics Bulletin* 2(6), 110-114.
* Fai, A. H.-T. and Cornelius, P. L. (1996). Approximate F-tests of multiple degree of
  freedom hypotheses in generalized least squares analyses of unbalanced split-plot
  experiments. *Journal of Statistical Computation and Simulation* 54(4), 363-378.
