.. _life-test-plans:

Accelerated life tests: where to test, and how many units at each level
=======================================================================

A product that lasts for years cannot be tested at its use conditions: too few units fail before
the test has to stop. An accelerated life test raises a stress, such as temperature or voltage, so
that the units fail sooner, and a model of life against stress carries the result back to the use
conditions. The plan of the test is the stress levels and the number of units at each.

:func:`~process_improve.experiments.accelerated_life_test_plan` chooses the plan, and
:func:`~process_improve.experiments.evaluate_life_test_plan` gives the precision of a plan of your
own. Both need *planning values*: what you expect of the units before the test.

The plan with the best precision
--------------------------------

A component is used at 50 °C. The chamber can hold 60 to 120 °C, there are 100 units, and the test
runs for 5000 hours. Life is expected to follow a Weibull distribution with a shape of 2, a
characteristic life of 200 000 hours at 50 °C, and an activation energy of 0.7 eV.

.. code-block:: python

   from process_improve.experiments import accelerated_life_test_plan

   stresses = {"temperature": {"relationship": "arrhenius", "use": 50, "low": 60, "high": 120}}
   planning = {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7}

   best = accelerated_life_test_plan(stresses, planning, n_units=100, censoring_time=5000)
   print(best["plan"].round(2))
   #    temperature  n_units  failure_probability  expected_failures
   # 0        95.57       70                 0.27              18.77
   # 1       120.00       30                 0.99              29.76
   print(round(best["precision_factor"], 2), round(best["efficiency_lower_bound"], 4))
   # 2.47 0.9999

The plan estimates the life that 90% of the units reach at 50 °C (``quantile=0.1``). Most of the
units are at the lower level, which is nearer the use temperature. The precision factor of 2.47
says that the 95% confidence interval for that life will run from the estimate divided by 2.47 to
the estimate multiplied by 2.47. ``efficiency_lower_bound`` says that no other plan has a variance
that is more than 0.01% smaller.

The three kinds of planning value are:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Name
     - Meaning
   * - ``life_at_use``
     - The time by which 63.2% of the units fail at the use conditions for a Weibull life (the
       characteristic life), or 50% for a lognormal life (the median)
   * - ``sigma``
     - The scale of the natural logarithm of life: 1 over the Weibull shape, or the lognormal
       standard deviation of the logarithm
   * - A stress's name
     - ``"arrhenius"``: the activation energy in eV, for a temperature in °C.
       ``"inverse_power"``: the power, where life is proportional to the stress to minus that
       power. ``"linear"``: the fall in the natural logarithm of life per unit of stress

A plan of your own
------------------

The best plan has two levels, so it cannot show that the relationship is wrong, and its lower
level has few failures. A plan with a level between them costs some precision:

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import evaluate_life_test_plan

   three_levels = pd.DataFrame({"temperature": [90, 105, 120], "n_units": [55, 20, 25]})
   compromise = evaluate_life_test_plan(three_levels, stresses, planning, censoring_time=5000)
   print(compromise["plan"].round(2))
   #    temperature  n_units  failure_probability  expected_failures
   # 0         90.0       55                 0.15               8.08
   # 1        105.0       20                 0.61              12.16
   # 2        120.0       25                 0.99              24.80
   print(round(compromise["precision_factor"], 2))
   # 2.63
   efficiency = (best["quantile_standard_error"] / compromise["quantile_standard_error"]) ** 2
   print(round(efficiency, 3))
   # 0.878

The plan with three levels has 88% of the efficiency of the best one: it needs 100 / 0.878 = 114
units for the same precision.

Planning values that are not well known
---------------------------------------

The best plan depends on the planning values. A planning value can be a prior in place of a
number, as for :func:`~process_improve.experiments.nonlinear_design`, and the plan then has the
smallest mean variance over the prior. A table of planning values, one row per set, is a prior too.

.. code-block:: python

   prior = {
       "life_at_use": {"distribution": "lognormal", "median": 200_000, "sd_log": 0.7},
       "sigma": {"distribution": "uniform", "low": 0.4, "high": 0.7},
       "temperature": {"distribution": "normal", "mean": 0.7, "sd": 0.05},
   }
   robust = accelerated_life_test_plan(stresses, prior, n_units=100, censoring_time=5000)
   print(robust["plan"].round(2).to_dict("list"))
   # {'temperature': [97.1, 120.0], 'n_units': [64, 36], 'failure_probability': [0.41, 0.86], 'expected_failures': [26.15, 31.07]}

All the coefficients, not one quantile
--------------------------------------

``criterion="d_optimal"`` gives the plan that estimates the coefficients of the model best, taken
together. It places more units at the highest level and predicts the life at use less well:

.. code-block:: python

   d_best = accelerated_life_test_plan(stresses, planning, 100, 5000, criterion="d_optimal")
   print(d_best["plan"].round(2).to_dict("list"))
   # {'temperature': [99.8, 120.0], 'n_units': [38, 62], 'failure_probability': [0.4, 0.99], 'expected_failures': [15.28, 61.5]}
   print(round(d_best["precision_factor"], 2))
   # 2.97

Two stresses
------------

With two stresses the logarithm of life falls in a straight line with each, with no interaction
between them. The plan below raises the temperature and the voltage:

.. code-block:: python

   two = {
       "temperature": {"relationship": "arrhenius", "use": 40, "low": 60, "high": 110},
       "voltage": {"relationship": "inverse_power", "use": 10, "low": 10, "high": 20},
   }
   planning_two = {"life_at_use": 500_000, "sigma": 0.6, "temperature": 0.65, "voltage": 2.0}
   both = accelerated_life_test_plan(two, planning_two, n_units=200, censoring_time=3000)
   print(both["plan"].round(2))
   #    temperature  voltage  n_units  failure_probability  expected_failures
   # 0        82.57    20.00      101                 0.22              21.85
   # 1       107.41    10.01       36                 0.22               7.79
   # 2       110.00    20.00       63                 0.95              60.04

The first two settings have the same failure probability: they are one lower level of stress,
divided over two settings so that the effect of each stress can be estimated.

Fitting the results of the test
-------------------------------

:func:`~process_improve.experiments.analyze_life_test` fits the same model to the units once the
test is over, by maximum likelihood. It takes one row per unit: the stress it was tested at, its
``time`` (when it failed, or when its test stopped) and ``failed`` (1 for a failure, 0 for a unit
still running). Each unit may stop at its own time. Below, lives drawn from the planning values
stand in for the results of the plan chosen above.

.. code-block:: python

   import numpy as np
   from process_improve.experiments import analyze_life_test

   rng = np.random.default_rng(7)
   units = best["plan"].loc[best["plan"].index.repeat(best["plan"]["n_units"]), ["temperature"]]
   kelvin = units["temperature"].to_numpy() + 273.15
   location = np.log(200_000) - 0.7 / 8.617333262e-5 * (1 / 323.15 - 1 / kelvin)
   life = np.exp(location + 0.5 * np.log(rng.exponential(size=len(units))))
   results = units.assign(time=np.minimum(life, 5000), failed=(life < 5000).astype(int))

   fit = analyze_life_test(results, {"temperature": {"relationship": "arrhenius", "use": 50}})
   rounded = fit["coefficients"].T.round({"life_at_use": -2, "temperature": 3, "sigma": 3}).T
   print(rounded[["estimate", "std_error", "ci_low", "ci_high"]])
   #                estimate   std_error     ci_low     ci_high
   # coefficient
   # life_at_use  241700.000  143400.000  75500.000  773400.000
   # temperature       0.725       0.103      0.524       0.927
   # sigma             0.566       0.070      0.444       0.721
   print(rounded[["likelihood_ci_low", "likelihood_ci_high"]])
   #              likelihood_ci_low  likelihood_ci_high
   # coefficient
   # life_at_use          87000.000          945000.000
   # temperature              0.545               0.958
   # sigma                    0.449               0.731
   print(round(fit["quantile_at_use"]["estimate"]), round(fit["quantile_at_use"]["precision_factor"], 2))
   # 67639 2.77

The coefficients have the names of the planning values. Forty-eight of the 100 units failed. The
life that 90% of the units reach at 50 °C is estimated at 67 600 hours, with a 95% confidence
interval from that divided by 2.77 to that multiplied by 2.77. The plan promised 2.47 at its
planning values; at the values the test estimated, the same plan gives about 2.78, so the wider
interval comes from the planning values, not from the units drawn. ``fit["planning_values"]`` is
the estimates in the form :func:`~process_improve.experiments.accelerated_life_test_plan` takes,
for the plan of a further test.

The standard errors are from the observed information. The intervals of ``life_at_use``,
``sigma`` and the quantile are taken on the logarithm, so they stay positive and are not symmetric.

These ``ci_low`` and ``ci_high`` are large-sample (Wald) intervals: the estimate plus or minus a
multiple of its standard error. ``likelihood_ci_low`` and ``likelihood_ci_high``, and the same keys
of ``quantile_at_use``, are the likelihood-ratio intervals: every value of the quantity at which the
log-likelihood, maximised over the other coefficients, is within half the chi-square quantile of
its maximum. The more failures, the closer the two. With few failures the likelihood-ratio
interval follows the shape of the likelihood and is the more accurate of the two (Meeker and
Escobar, 1998, section 8.3). Here, with 48 failures, the life at use is extrapolated far from the
stresses tested, and its likelihood-ratio interval sits higher than the Wald interval.

Limits
------

- Every unit is tested at a constant stress until it fails or until one censoring time. There are
  no inspections at intervals, no stress that is stepped up, and no censoring time for each level.
- The relationships are the three above, with no interaction between stresses.
- The figures are for a large sample. With few expected failures at a level the interval will be
  wider than the precision factor says, and a level can end with no failure at all: look at
  ``expected_failures``.
- The precision factor of the plan is for a large sample; after the test, compare the Wald and the
  likelihood-ratio intervals of the quantile to see how far the sample is from large.

References
----------

- Meeker, W. Q. and Escobar, L. A. (1998). *Statistical Methods for Reliability Data*. Wiley.
