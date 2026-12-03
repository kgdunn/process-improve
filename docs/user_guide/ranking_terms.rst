.. _ranking-terms:

Which terms matter: the Pareto chart of a fitted model
======================================================

The Pareto chart ranks the terms of a fitted model by how clearly the data show each one. A term
is shown clearly when its effect is large **against its own standard error**, so by default the
bars are the t ratios, with two limits drawn across them. A term's size alone can rank it
differently, because the terms of one model are not estimated equally well.

The chart reads the results of :func:`~process_improve.experiments.analyze_experiment`, with
``"effects"`` among the analyses asked for.

The example is a central composite design in two factors, the reaction time and the temperature,
with the yield of a chemical process as the response (Montgomery, 2017, Example 11.2):

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import analyze_experiment
   from process_improve.experiments.visualization import visualize_doe

   axial = 2**0.5
   runs = pd.DataFrame(
       [
           (-1, -1, 76.5), (-1, 1, 77.0), (1, -1, 78.0), (1, 1, 79.5),
           (0, 0, 79.9), (0, 0, 80.3), (0, 0, 80.0), (0, 0, 79.7), (0, 0, 79.8),
           (axial, 0, 78.4), (-axial, 0, 75.6), (0, axial, 78.5), (0, -axial, 77.0),
       ],
       columns=["time", "temperature", "yield"],
   )
   fit = analyze_experiment(
       runs, response_column="yield", model="quadratic", analysis_type=["coefficients", "effects"],
   )
   chart = visualize_doe(plot_type="pareto", analysis_results=fit)

The chart's metadata holds each bar and the limits:

.. code-block:: python

   drawn = chart["data"]["metadata"]
   for bar in drawn["terms"]:
       print(f"{bar['term']:24} effect {bar['effect']:6.2f}   std. error {bar['std_error']:.2f}   t {bar['t']:6.2f}")
   # I(time ** 2)             effect  -2.75   std. error 0.20   t -13.65
   # time                     effect   2.81   std. error 0.27   t  10.58
   # I(temperature ** 2)      effect  -2.00   std. error 0.20   t  -9.93
   # temperature              effect   1.46   std. error 0.27   t   5.48
   # time:temperature         effect   0.50   std. error 0.27   t   1.88
   limits = drawn["limits"]
   print(f"{limits['individual']:.2f} {limits['simultaneous']:.2f} on {limits['df_residual']} df")  # 2.36 3.38 on 7 df

A term's effect is the change in the response from the lowest to the highest value of its column
in the design: its coefficient times the column's span. Here a main effect spans 2.83, as the axial
runs reach 1.41 on either side, and the interaction and each square span 2. Each t ratio is the one
in the table of coefficients.

Ranked by t ratio, with two limits
----------------------------------

A bar is the size of a term's effect divided by its standard error. Two limits are drawn across the
bars, both at the significance level ``alpha`` (0.05 unless the analysis says otherwise):

- **The individual limit** is the t value that one term, tested on its own, passes with probability
  ``alpha`` when it has no effect. Here it is 2.36, on the fit's 7 residual degrees of freedom.
- **The simultaneous limit** is the value that *all* the terms of a model with no effects stay
  under together, with probability ``1 - alpha``. With 5 terms it is 3.38: when no term has an
  effect, the chance that some bar passes it is at most 5%, and the chance that some bar passes the
  individual limit is much larger.

The simultaneous limit is the studentized maximum modulus: the terms share one estimate of the
error, so their t ratios are not independent, and the limit takes that into account. It is exact
when the estimates are uncorrelated, as in an orthogonal design, and on the safe side when they are
correlated (Šidák, 1967): the chance of a false bar past it is then below ``alpha``. It is never
wider than the Bonferroni limit, and with few degrees of freedom it is much narrower. With 7 terms
on 3 degrees of freedom, for example, the simultaneous limit is 5.41 and the Bonferroni limit is
6.58. When the analysis is given a known ``sigma``, both limits are normal quantiles instead.

In the example, four terms pass both limits and the interaction passes neither. The library's
tests check both limits on 20,000 simulated responses of pure noise. On an orthogonal design, each
term passes the individual limit 5% of the time and some term passes the simultaneous limit 5% of
the time, within the Monte Carlo error. On a composite design, whose estimates are correlated, some
term passes the simultaneous limit less than 5% of the time.

Why the two rankings differ
---------------------------

Ranked by the size of its effect, ``time`` is first. Ranked by t ratio, its square is:

.. code-block:: python

   by_effect = visualize_doe(plot_type="pareto", analysis_results=fit, rank_by="effect")
   print([bar["term"] for bar in by_effect["data"]["metadata"]["terms"]])
   # ['time', 'I(time ** 2)', 'I(temperature ** 2)', 'temperature', 'time:temperature']
   print([bar["term"] for bar in drawn["terms"]])
   # ['I(time ** 2)', 'time', 'I(temperature ** 2)', 'temperature', 'time:temperature']

The effects are not measured against the same standard error: 0.27 for a main effect and 0.20 for
a square in this design. The t ratio puts each effect on the scale of its own standard error, which
does not depend on how a column was coded. When all the standard errors are equal, as in a
two-level factorial, the two rankings are the same.

Ranked by effect, with Lenth's margins
--------------------------------------

``rank_by="effect"`` draws the size of each effect instead, with a bar of one standard error on
either side when the fit has one, and the cumulative percentage of the total. This ranking is the
default when the analysis has ``"lenth_method"``: an unreplicated two-level design leaves no
degrees of freedom to estimate the error, and Lenth's margin of error and simultaneous margin of
error (Lenth, 1989) are then drawn on the scale of the effects.

A fit that leaves no residual degrees of freedom and was given no ``sigma`` has no standard
errors, so the chart draws the effects; asking for ``rank_by="t"`` then raises an error that says
what is missing.

What is not on the chart
------------------------

- **The intercept**, which is not an effect of any factor.
- **The blocks.** A block is not a factor that was set, and the t ratio of a block's contrast
  depends on how the blocks are coded. The analysis of variance tests the blocks as one term.

References
----------

- Lenth, R. V. (1989). Quick and easy analysis of unreplicated factorials. *Technometrics*, 31(4),
  469-473.
- Montgomery, D. C. (2017). *Design and Analysis of Experiments*, 9th edition. Wiley.
- Šidák, Z. (1967). Rectangular confidence regions for the means of multivariate normal
  distributions. *Journal of the American Statistical Association*, 62(318), 626-633.
