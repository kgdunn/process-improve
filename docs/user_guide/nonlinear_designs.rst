.. _nonlinear-designs:

Designs for a nonlinear model: runs that depend on the parameters
=================================================================

A factorial or response-surface design is chosen before anything is known about the coefficients,
because for a model that is linear in its coefficients the best runs do not depend on them. A rate
law, a dose-response curve or a logistic model for a pass/fail response is different: how much a run
tells about the parameters depends on the values of the parameters. The design therefore starts
from what is known about them.

:func:`~process_improve.experiments.nonlinear_design` takes the model, the factors, and a prior for
each parameter. It returns the runs that maximise the expected log-determinant of the information
matrix over the prior, which is the Bayesian D-criterion.

A best guess for each parameter
-------------------------------

The Michaelis-Menten model gives a reaction rate from the substrate concentration. With a best
guess for each parameter, the design is the *locally D-optimal* design for those values.

.. code-block:: python

   from process_improve.experiments import Factor, nonlinear_design

   model = "v_max * substrate / (k_m + substrate)"
   substrate = [Factor(name="substrate", low=0, high=10, units="mM")]

   local = nonlinear_design(model, substrate, {"v_max": 2.0, "k_m": 1.5}, n_runs=6, random_state=0)
   print(local["support_points"].round(3))
   #    substrate  n_runs
   # 0      1.154       3
   # 1     10.000       3

Half the runs are at the highest concentration, where the rate is closest to ``v_max``. The other
half are at ``k_m * high / (2 * k_m + high)``, on the rising part of the curve. A design with two
settings estimates two parameters and cannot show that the model is wrong; add runs at other
concentrations if the form of the model is in doubt.

The model is the mean of the response, written with the factors' and parameters' names, numbers,
``+ - * / **`` and the functions ``abs``, ``sqrt``, ``exp``, ``log`` and ``log10``. A Python
function that takes the factors and parameters as keyword arguments, each a numpy array, serves a
model that an expression cannot hold. A constant that is known goes in the model as a number: only
the parameters with a prior are estimated.

A prior for a parameter that is not well known
----------------------------------------------

A parameter's prior is a number, or one of three distributions:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Prior
     - For
   * - ``{"distribution": "normal", "mean": ..., "sd": ...}``
     - An estimate with a standard error
   * - ``{"distribution": "lognormal", "median": ..., "sd_log": ...}``
     - A positive parameter known to within a factor; ``sd_log`` is the standard deviation of its
       natural logarithm
   * - ``{"distribution": "uniform", "low": ..., "high": ...}``
     - A parameter known only to lie in a range

The priors are independent. When ``k_m`` is known to within a factor of about 1.3
(``sd_log=0.3``), the design is close to the local one. When it is known only to within a factor
of about 4.5 (``sd_log=1.5``), the runs on the rising part of the curve spread out, so that some of
them are informative whichever value is the true one.

.. code-block:: python

   for sd_log in (0.3, 1.5):
       prior = {"v_max": 2.0, "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": sd_log}}
       robust = nonlinear_design(model, substrate, prior, n_runs=6, random_state=0)
       print(sd_log, robust["support_points"].round(3).to_dict("list"))
   # 0.3 {'substrate': [1.149, 10.0], 'n_runs': [3, 3]}
   # 1.5 {'substrate': [0.371, 1.807, 10.0], 'n_runs': [1, 2, 3]}

A prior that tells about as much as the runs
--------------------------------------------

By default the criterion is the information of the runs alone: the prior says where the runs are
informative, but its own information is not counted. With ``prior_information=True`` the inverse of
each prior's variance (of the covariance, for a table of parameter values) is added to the runs'
information, as a normal prior of that covariance would add. The runs then go where they tell what the prior does not. For a normal response
``sigma``, the response's standard deviation, weighs the two. Here ``v_max`` is known to within 0.2
and each rate is measured to within 0.5, so four runs at the highest concentration would tell less
about ``v_max`` than is known already, and every run goes to the rising part of the curve, which
tells about ``k_m``.

.. code-block:: python

   prior = {
       "v_max": {"distribution": "normal", "mean": 2.0, "sd": 0.2},
       "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": 0.5},
   }
   for extra in ({}, {"prior_information": True, "sigma": 0.5}):
       found = nonlinear_design(model, substrate, prior, n_runs=4, random_state=0, **extra)
       print(found["support_points"].round(3).to_dict("list"))
   # {'substrate': [1.14, 10.0], 'n_runs': [2, 2]}
   # {'substrate': [1.382], 'n_runs': [4]}

With the prior's information, fewer runs than parameters can be asked for, and every parameter's
prior must vary. The lower bound on the D-efficiency then compares with designs that can split a
run between two settings, so it can be near 0 for the best design. Leave the prior's information
off when the prior is a fit of ``fixed_runs`` (see :ref:`below <nonlinear-adding-runs>`): the fit's
covariance holds those runs' information already.

A pass/fail response or a count
-------------------------------

For ``response="binomial"`` the model is the probability of a success, and for
``response="poisson"`` it is the expected count. The variance of such a response changes with its
mean, and the criterion allows for that. For a logistic dose-response curve with a best guess for
each parameter, the runs are at the doses where the probability of a success is 0.176 and 0.824:

.. code-block:: python

   logistic = "1 / (1 + exp(-(intercept + slope * dose)))"
   dose = [Factor(name="dose", low=0, high=100, units="mg")]

   guess = {"intercept": -4.0, "slope": 0.1}
   print(
       nonlinear_design(logistic, dose, guess, n_runs=12, response="binomial", random_state=0)[
           "support_points"
       ].round(1)
   )
   #    dose  n_runs
   # 0  24.6       6
   # 1  55.4       6

   prior = {
       "intercept": {"distribution": "normal", "mean": -4.0, "sd": 1.0},
       "slope": {"distribution": "uniform", "low": 0.05, "high": 0.2},
   }
   spread = nonlinear_design(logistic, dose, prior, n_runs=12, response="binomial", random_state=0)
   print(spread["support_points"].round(1).to_dict("list"))
   # {'dose': [13.4, 27.2, 36.9, 54.0, 80.4], 'n_runs': [4, 2, 3, 2, 1]}

Limits between the factors
--------------------------

Some combinations of the factors cannot be run: a high speed with a high feed overloads the
machine, say. ``constraints`` takes inequalities between the factors in their own units, as
:func:`~process_improve.experiments.generate_design` does, and every chosen run keeps to them. For
a count of defects that falls with the speed and the feed, the run at the highest feed moves to the
limit:

.. code-block:: python

   counts = "exp(a + b * speed + c * feed)"
   machine = [Factor(name="speed", low=0, high=5), Factor(name="feed", low=0, high=5)]
   guess = {"a": 2.0, "b": -1.0, "c": -0.5}

   free = nonlinear_design(counts, machine, guess, n_runs=3, response="poisson", random_state=0)
   print(free["support_points"].round(3).to_dict("list"))
   # {'speed': [0.0, 0.0, 2.0], 'feed': [0.0, 4.0, 0.0], 'n_runs': [1, 1, 1]}

   kept = nonlinear_design(
       counts, machine, guess, n_runs=3, response="poisson", random_state=0, constraints=["speed + feed <= 3"]
   )
   print(kept["support_points"].round(3).sort_values(["speed", "feed"]).to_dict("list"))
   # {'speed': [0.0, 0.0, 2.0], 'feed': [0.0, 3.0, 0.0], 'n_runs': [1, 1, 1]}

The model must still be defined over the whole of the factors' ranges, because the search tries
settings outside the limits on its way. ``fixed_runs`` need not keep to the limits.

A categorical factor
--------------------

A categorical factor, such as the catalyst, gives each of its levels a parameter of its own. In
the model, ``catalyst == 'A'`` is 1 at level ``'A'`` and 0 at the others. For a first-order decay
whose rate depends on the catalyst, the locally D-optimal run for each catalyst is at the time
``1 / rate``:

.. code-block:: python

   decay = "exp(-(rate_a * (catalyst == 'A') + rate_b * (catalyst == 'B')) * time)"
   reactor = [Factor(name="time", low=0, high=40), Factor(name="catalyst", type="categorical", levels=["A", "B"])]

   by_catalyst = nonlinear_design(decay, reactor, {"rate_a": 0.25, "rate_b": 0.1}, n_runs=4, random_state=0)
   print(by_catalyst["support_points"].round(3).to_dict("list"))
   # {'time': [4.0, 10.0], 'catalyst': ['A', 'B'], 'n_runs': [2, 2]}

A callable model gets the catalyst's levels by name, so ``np.where(catalyst == "A", rate_a,
rate_b)`` writes the same model. ``fixed_runs`` give a categorical factor by its level. A constraint
names continuous factors only.

How good the design is
----------------------

The search is a coordinate exchange from several random designs, followed by a joint adjustment of
all the settings. It finds a local optimum. ``d_efficiency_lower_bound`` says how far from the best
design that can be: it is a lower bound on the D-efficiency of the runs against the best choice of
that many runs, from the general equivalence theorem (Kiefer and Wolfowitz, 1960).

.. code-block:: python

   print(round(local["d_efficiency_lower_bound"], 3), round(spread["d_efficiency_lower_bound"], 3))
   # 1.0 0.999

The bound compares with a design that may place any fraction of the runs at a setting, which a few
whole runs cannot match, so a design that is the best there is can be below 1. It is a bound and
not the efficiency itself. A wide prior can need more settings than the runs have, so the bound is
also taken from fractions spread over the runs' settings, the corners of the region and a random
sample of it. That brings it closer to the efficiency, but it can still be below it, most where the
best settings are neither corners nor near the sample.

.. _nonlinear-adding-runs:

Adding runs to a design
-----------------------

Once the first runs are made, the fit replaces the first prior, and the runs that are made count
towards the information. :func:`~process_improve.experiments.fit_nonlinear` fits the model to the
runs by maximum likelihood, starting from the first guess. Its ``parameter_values`` are 256 sets of
values spread over the approximate distribution of the estimates, so they keep the correlation
between the estimates, which the three distributions above cannot. Pass them as the prior, and the
runs as ``fixed_runs``.

.. code-block:: python

   import numpy as np
   from process_improve.experiments import fit_nonlinear

   # Simulated rates stand in for the measurements here.
   rng = np.random.default_rng(7)
   runs = local["design"].copy()
   runs["rate"] = 2.2 * runs["substrate"] / (2.4 + runs["substrate"]) + rng.normal(0, 0.03, len(runs))

   fit = fit_nonlinear(model, substrate, runs, "rate", start={"v_max": 2.0, "k_m": 1.5})
   print(fit["estimates"].round(2).to_dict(), fit["standard_errors"].round(2).to_dict())
   # {'v_max': 2.18, 'k_m': 2.4} {'v_max': 0.02, 'k_m': 0.07}

   more = nonlinear_design(model, substrate, fit["parameter_values"], n_runs=4, fixed_runs=runs, random_state=0)
   print(more["support_points"].round(3))
   #    substrate  n_runs
   # 0      1.657       2
   # 1     10.000       2

The first guess of ``k_m`` was 1.5 and the fit gives 2.4, so the added runs on the rising part of
the curve move to a higher concentration. A binomial or Poisson response is fitted the same way,
with ``response="binomial"`` or ``response="poisson"``.

Limits
------

- A continuous factor lies between its ``low`` and ``high``. Constraints between the continuous
  factors are inequalities; none can name a categorical factor.
- There is one response.
- A distribution is integrated over 256 parameter values. Pass a table of parameter values to use
  more, or to use an integration rule of your own.
- The criterion is the expected log-determinant of the information matrix (Chaloner and
  Verdinelli, 1995). With
  ``prior_information`` the prior's own information is that of a normal prior with the same
  covariance, whatever the prior's distribution.

References
----------

- Chaloner, K. and Verdinelli, I. (1995). Bayesian experimental design: a review. *Statistical
  Science*, 10(3), 273-304.
- Kiefer, J. and Wolfowitz, J. (1960). The equivalence of two extremum problems. *Canadian Journal
  of Mathematics*, 12, 363-366.
