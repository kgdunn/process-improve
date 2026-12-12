.. _checking-a-fit:

Checking a fit: actual by predicted, and outlying runs
=======================================================

Two plots are the first look at a fitted model:

- **actual by predicted** shows how closely the model follows the responses;
- the **studentized residuals**, with limits, show whether any one run is out of line with the rest.

Both read the results of :func:`~process_improve.experiments.analyze_experiment`, with
``"residual_diagnostics"`` among the analyses asked for.

The example is the time taken by 25 service calls to vending machines, against the number of cases
stocked and the distance walked (Montgomery, Peck and Vining, 2012, Example 3.1):

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import analyze_experiment
   from process_improve.experiments.visualization import visualize_doe

   delivery = pd.DataFrame(
       [
           (16.68, 7, 560), (11.50, 3, 220), (12.03, 3, 340), (14.88, 4, 80), (13.75, 6, 150),
           (18.11, 7, 330), (8.00, 2, 110), (17.83, 7, 210), (79.24, 30, 1460), (21.50, 5, 605),
           (40.33, 16, 688), (21.00, 10, 215), (13.50, 4, 255), (19.75, 6, 462), (24.00, 9, 448),
           (29.00, 10, 776), (15.35, 6, 200), (19.00, 7, 132), (9.50, 3, 36), (35.10, 17, 770),
           (17.90, 10, 140), (52.32, 26, 810), (18.75, 9, 450), (19.83, 8, 635), (10.75, 4, 150),
       ],
       columns=["time", "cases", "distance"],
   ).astype(float)
   found = analyze_experiment(
       delivery, response_column="time", model="time ~ cases + distance",
       analysis_type=["anova", "residual_diagnostics"],
   )

Actual by predicted
-------------------

Each run is a point: the response it gave, against the response the model fits to it.

.. code-block:: python

   chart = visualize_doe(plot_type="actual_vs_predicted", analysis_results=found)
   print(chart["title"])        # Actual by Predicted: RMSE 3.259, R² 0.9596, p < 0.0001

- The points of a model that fits lie along the solid line, where the two are equal. A run's vertical
  distance from that line is its residual.
- The dashed line is the mean response: what a model of no term at all predicts for every run. The
  whole-model F test, whose p-value is in the title, asks whether the points follow the solid line
  more closely than the dashed one.
- With a ``transform``, both axes are on the transformed scale, the scale the model is fitted on.

``chart["data"]["metadata"]`` holds the three numbers of the title (``rmse``, ``r_squared``,
``p_value``), and ``chart["plotly"]`` and ``chart["echarts"]`` the figure for each library.

Studentized residuals, with limits
----------------------------------

Residuals are not on one scale. A run far from the others in its settings pulls the fit toward
itself, so its residual is smaller than its error. The **externally studentized residual** corrects
for that: the run's residual, over its own standard error, with the error standard deviation taken
from the fit of the other runs.

Under the model, with normal errors, it follows a t distribution exactly, on one degree of freedom
fewer than the fit's residual. That gives two limits at ``1 - confidence_level``:

.. list-table::
   :header-rows: 1

   * - Limit
     - Drawn
     - What it says
   * - Individual
     - Dashed
     - A run named before the data were seen is beyond it in 5% of studies.
   * - Simultaneous
     - Solid
     - One run or more, of all the runs, is beyond it in 5% of studies at most (Bonferroni's limit).

``studentized=True`` draws them, against run order or against the fitted values:

.. code-block:: python

   chart = visualize_doe(plot_type="residuals_vs_order", analysis_results=found, studentized=True)
   limits = chart["data"]["metadata"]
   print(f"{limits['individual_limit']:.3f} {limits['simultaneous_limit']:.3f}")    # 2.080 3.527
   print(limits["rows_beyond_individual"], limits["rows_beyond_simultaneous"])      # [9] [9]

   print(f"{found['residual_diagnostics']['externally_studentized_residuals'][8]:.4f}")   # 4.3108

Call 9, the largest delivery and the longest walk, is beyond the simultaneous limit: 4.3108, as in
Table 4.1 of the book. The individual limit does not allow for a search of 25 runs for the largest
residual: on pure noise, one run or more of these 25 is beyond 2.080 in 85% of studies, and beyond
3.527 in 5%.

Which limit to read depends on the question:

- a run that was suspect before the analysis (a note in the lab book) is judged by the individual limit;
- the largest residual of the experiment is judged by the simultaneous one.

A run beyond the limits is unlikely under the model. That is a reason to look at the record of the
run, not yet a reason to remove it: a missing term gives large residuals too.

Why not a limit of 3
--------------------

A fixed limit of 3 is a rule for large samples. Designed experiments often leave few residual degrees
of freedom, and then it means something else:

.. code-block:: python

   from scipy import stats

   for df in (3, 6, 10, 20, 60):
       print(df, f"{2 * stats.t.sf(3, df):.3f}")
   # 3 0.058
   # 6 0.024
   # 10 0.013
   # 20 0.007
   # 60 0.004

A run is beyond 3 with a probability that goes from 0.058 to 0.004 with the degrees of freedom, so
the limit holds no one error rate.

It fails in the other direction for the *internally* studentized residual, which takes the error
standard deviation from the fit of all the runs, the suspect run included. An outlier inflates that
standard deviation, and the residual cannot be larger than the square root of the residual degrees of
freedom. With fewer than ten residual degrees of freedom it cannot be beyond 3, whatever the data:

.. code-block:: python

   import numpy as np

   corners = [(a, b, c) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
   runs = pd.DataFrame(corners + [(0, 0, 0)] * 4, columns=["A", "B", "C"]).astype(float)
   runs["y"] = 50.0
   runs.loc[8, "y"] = 1_000_000.0             # one run a million units out
   wild = analyze_experiment(
       runs, response_column="y", model="y ~ A + B + C + A:B", analysis_type=["residual_diagnostics"],
   )
   print(wild["model_summary"]["df_residual"])                                            # 7
   print(f"{wild['residual_diagnostics']['studentized_residuals'][8]:.3f}")               # 2.646
   print(f"{np.sqrt(7):.3f}")                                                             # 2.646

The externally studentized residual of that run has no such bound, which is why the plot draws it.

A fit that weighs an outlying run less
--------------------------------------

A run out of line with the rest pulls a least squares fit towards itself. A robust fit weighs each
run by its residual, so that such a run counts for less, and a comparison of the two fits shows how
much the model depends on it. :func:`~process_improve.experiments.robust_fit` refits the model by
iteratively reweighted least squares (Box and Draper, 2007, Section 3.13):

.. code-block:: python

   from process_improve.experiments import robust_fit

   robust = robust_fit(delivery, "time", "cases + distance", weight="t", tuning=5)
   print(robust["weights"].idxmin(), f"{robust['weights'].min():.2f}")                   # 8 0.25
   print(f"{robust['estimates']['cases']:.3f}")                                          # 1.508

Call 9, the run beyond the simultaneous limit, has a weight of 0.25, where a run the fit follows
closely weighs up to 1.2, which is (f + 1)/f at f = 5. The time per case falls from 1.616 minutes in the least squares fit to 1.508.

- ``weight="t"`` is the fit for errors from a t distribution on ``tuning`` degrees of freedom. Fewer
  degrees of freedom allow more outlying runs, and ``math.inf`` is least squares.
- ``"huber"`` and ``"bisquare"`` are the other two weights. The bisquare weight gives a run far
  enough out no weight at all.

A robust fit does not say why a run is out of line: the record of that run is still the first place
to look.

References
----------

- Box, G. E. P. and Draper, N. R. (2007). *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
  edition. Wiley.
- Cook, R. D. and Weisberg, S. (1982). *Residuals and Influence in Regression*. Chapman and Hall.
- Montgomery, D. C., Peck, E. A. and Vining, G. G. (2012). *Introduction to Linear Regression
  Analysis*, 5th edition. Wiley.
