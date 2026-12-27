.. _glm-analysis:

Counts, proportions and skewed responses: generalized linear models
===================================================================

Least squares assumes that the response varies by the same amount about every fitted value.
Several common responses do not:

- a count of defects varies more where the count is larger;
- a number of successes out of a number of trials is bounded by 0 and the trials;
- a time to failure spreads in proportion to its size.

A generalized linear model relates the mean of such a response to the factors through a *link*
(the log of a count's mean, the log-odds of a proportion), and lets the variance follow the mean as
the response's distribution (its *family*) says it should. ``analysis_type="glm"`` fits one, by
maximum likelihood.

The coupon experiment
---------------------

Montgomery (2013, section 15.1) describes a test of three features of a coupon mailing: A, B and C,
each at two levels. Each of the eight combinations was mailed to 1000 customers, and the response is
the number who redeemed the coupon: a number of successes out of 1000 trials, so the family is
binomial.

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import analyze_experiment

   runs = pd.DataFrame({
       "A": [-1, 1, -1, 1, -1, 1, -1, 1],
       "B": [-1, -1, 1, 1, -1, -1, 1, 1],
       "C": [-1, -1, -1, -1, 1, 1, 1, 1],
       "redeemed": [200, 250, 265, 347, 210, 286, 271, 326],
   })
   out = analyze_experiment(
       runs, response_column="redeemed", model="redeemed ~ A + B + C + B:C",
       analysis_type="glm", family="binomial", trials=1000,
   )["glm"]
   a = out["coefficients"][1]
   print(round(a["coefficient"], 4), round(a["exp_coefficient"], 2))   # 0.1687 1.18

Under the logit link, a coefficient is a change in the log-odds of redemption, and
``exp_coefficient`` is the *odds ratio*: moving A by one coded unit multiplies the odds of
redemption by 1.18. The result also holds:

- each coefficient's Wald ``z_value``, ``p_value`` and interval;
- the ``log_likelihood``, ``deviance`` and ``pearson_chi2``;
- the ``goodness_of_fit`` tests, with Hosmer and Lemeshow's for a binomial response. Pearson's and the
  deviance's compare the scatter with a known dispersion: 1 for a count, or the ``dispersion`` given as
  a number. When the dispersion is estimated from the runs, as for a gamma response, there is nothing
  left to compare it with, and their ``p_value`` is None. Both need counts that are not small: with one
  trial per run they say nothing of the fit;
- the ``fitted`` mean of each run with its interval.

With a single pass or fail in each run, the Wald test of a small design has little power, so a large p-value there is
no evidence that a factor has no effect. Eight such runs of three factors cannot give a small one at all: over every
outcome, the least p-value of a main effect is 0.178. Counts out of ``trials``, or replicated runs, give the test power.

The interval for a mean is worked on the scale of the link and carried back, so a proportion's
interval stays between 0 and 1, and is not symmetric about the fitted value.

When a factor decides the outcome
---------------------------------

In a small pass and fail experiment, every unit may pass at one setting of a factor and every unit fail at
the other. The likelihood then rises for ever as the factor's coefficient grows, so no finite estimate exists,
and a Wald test at the value where the search stopped is of no use: its standard error grows faster than the
coefficient. The results are said to *separate*. The same happens when only one label of a factor has all
passes or all failures, and for a count that is 0 in every run at a label.

.. code-block:: python

   tested = pd.DataFrame({
       "Seal": [-1, 1, -1, 1, -1, 1, -1, 1],
       "Speed": [-1, -1, 1, 1, -1, -1, 1, 1],
       "passed": [0, 1, 0, 1, 0, 1, 0, 1],
   })
   out = analyze_experiment(
       tested, response_column="passed", model="main_effects", analysis_type="glm", family="binomial",
   )["glm"]
   print(out["separation"]["terms_whose_removal_ends_it"])              # ['Seal']
   print(out["separation"]["terms_without_finite_estimate"])            # ['Seal', 'Speed']
   print(out["coefficients"][1]["p_value"])                             # None

The call warns. ``separation`` names the terms without a finite estimate, whose coefficient, standard error,
Wald test and interval are None: Speed is among them, as with every run at 0 or 1 nothing is left to estimate it
from. It also names the terms whose removal ends the separation, here Seal. There may be none, as when either of
two factors would separate the results.

Neither the size of these effects nor a p-value for them can be estimated from such runs. Do not take the
separation itself for evidence. With few runs for the terms of the model, a response that no factor affects often
separates by chance: of the 254 outcomes of eight runs of three factors that are not all alike, 40% separate
completely, with every run at 0 or 1. To get an answer:

- replicate the runs, or make runs at settings between the two, where some units pass and some fail;
- test several units in each run, and give the number that passed with ``trials``;
- fit a model with fewer terms.

A separated run is fitted exactly, whatever the spread of the response, so it says nothing of the dispersion, and
few other runs are left to estimate it from. With ``dispersion="pearson"`` or ``"deviance"`` the ``dispersion`` and
every standard error, Wald test and interval are therefore None where the results separate, and ``dispersion_note``
says why.

Families, links and conventions
-------------------------------

``family`` is ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"gaussian"`` or
``"inverse_gaussian"``, and ``link`` defaults to the family's canonical link (logit, log, inverse,
identity and inverse squared, in that order). A gamma response is often fitted with
``link="log"`` instead, so the factors act on the response multiplicatively.

Packages differ in two choices, and both are offered:

- ``dispersion``: the binomial and Poisson families fix it at 1. For the others it is
  estimated by Pearson's statistic over the residual degrees of freedom by default, as R's
  ``glm`` does, or by maximum likelihood with ``dispersion="ml"``, as some commercial software does.
  With an estimated dispersion the tests and intervals read the t distribution on the residual
  degrees of freedom; with ``"ml"`` they keep the normal distribution, and ``dispersion_note`` says
  how far that is from the level stated. ``reference_distribution`` names the one in use.
- ``information``: the covariance of the coefficients inverts the expected information by
  default, as R does, or the observed information with ``information="observed"``, as some commercial
  software does. The two agree under the canonical link, and differ otherwise.

Montgomery's gamma model of the worsted yarn (Table 15.6) is reproduced, interval for interval,
with ``family="gamma", link="log", dispersion="ml", information="observed"``.

How the coefficients are coded
------------------------------

The coefficients are on the scale ``coding`` asks for, as the least-squares ``"coefficients"`` are,
and carry the same names, so the two can be set side by side term by term. By default:

- a numeric factor is coded from -1 at its lowest setting to +1 at its highest;
- a factor of two labels is one column, -1 at the first label in sorted order and +1 at the
  second, so the ratio between its two labels is the square of its ``exp_coefficient``;
- a factor of three or more labels is effects coded, with a column such as ``M[S.x]`` for each
  level but the last. The coefficient compares that level with the average over all the levels on
  the scale of the link. Under the log link, ``exp_coefficient`` is then the mean at that level over
  the geometric mean of the means.

With ``coding="actual"`` the factors are taken as given, and a factor of labels is treatment
coded: ``M[T.y]`` compares level y with the first level, the usual reading of an odds or rate
ratio. The fitted means, the tests of fit and the predictions are the same under either coding.
Before release 2.9.0 the generalized linear model always used ``coding="actual"``.

References
----------

- Montgomery, D. C. (2013). *Design and Analysis of Experiments*, 8th edition. Wiley.
