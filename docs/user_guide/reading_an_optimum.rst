.. _reading-an-optimum:

Reading an optimum: the sweet spot, the desirability and the runs behind them
=============================================================================

An optimizer returns one set of settings. Three questions about it need a picture:

- **How much room is there?** Settings held to within a few percent stay good only if the best
  settings are well inside the limits.
- **What is traded?** Two responses rarely agree on where to run.
- **Was anything run there?** A model predicts everywhere in the region, also where there is no run
  nearby.

The first two are answered by the **overlay plot** and the **desirability contour plot**, which read
the result of :func:`~process_improve.experiments.optimize_responses` as it is. The third is
answered by the runs drawn on the **3D surface** and on the **cube plot**.

The example is a Box-Behnken design in three factors, in coded units, with two responses.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from process_improve.experiments import analyze_experiment, optimize_responses
   from process_improve.experiments.visualization import visualize_doe

   # The middle of each edge of the cube, and three runs at the center.
   runs = pd.DataFrame(
       [
           (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0),
           (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (1, 0, 1),
           (0, -1, -1), (0, 1, -1), (0, -1, 1), (0, 1, 1),
           (0, 0, 0), (0, 0, 0), (0, 0, 0),
       ],
       columns=["temperature", "pressure", "time"],
   ).astype(float)
   # Simulated responses stand in for the measurements here.
   rng = np.random.default_rng(1581)
   T, P, t = runs["temperature"], runs["pressure"], runs["time"]
   runs["strength"] = 50 + 5 * T - 3 * P + 2 * T * P - 4 * T**2 + 3 * t + rng.normal(0, 0.5, len(runs))
   runs["cost"] = 20 + 2 * T + 4 * t - 3 * P**2 + rng.normal(0, 0.5, len(runs))

   factors = ["temperature", "pressure", "time"]
   fits = {
       name: analyze_experiment(
           runs[[*factors, name]], response_column=name, model="quadratic",
           analysis_type=["coefficients", "residual_diagnostics"],
       )
       for name in ("strength", "cost")
   }

The strength is to be as high as possible and at least 45; the cost as low as possible and at most 21.

.. code-block:: python

   found = optimize_responses(
       [
           {"response_name": name, "factor_names": factors, "coefficients": fit["coefficients"]}
           for name, fit in fits.items()
       ],
       goals=[
           {"response": "strength", "goal": "maximize", "low": 45.0, "high": 56.0},
           {"response": "cost", "goal": "minimize", "low": 14.0, "high": 21.0},
       ],
   )
   best = found["desirability"]
   print({name: round(value, 2) for name, value in best["optimal_coded"].items()})
   # {'temperature': 0.18, 'pressure': -1.0, 'time': -0.7}
   print({name: round(value, 1) for name, value in best["predicted_responses"].items()})
   # {'strength': 50.8, 'cost': 14.7}
   print(f"{best['composite_desirability']:.3f}")                                 # 0.684

The overlay plot: where every limit is met
------------------------------------------

.. code-block:: python

   chart = visualize_doe(plot_type="overlay", analysis_results=found)
   drawn = chart["data"]["metadata"]
   print(drawn["factors"], {name: round(value, 2) for name, value in drawn["hold_values"].items()})
   # ['temperature', 'pressure'] {'time': -0.7}
   print(drawn["specification_limits"])
   # {'strength': [45.0, None], 'cost': [None, 21.0]}
   print(f"{drawn['sweet_spot_fraction']:.2f}")                                   # 0.72

The plot is over two factors, and has four parts:

- **A contour for each limit**, in the response's own color, named in the legend. A response's
  contour is where it is exactly at its limit.
- **The sweet spot**, shaded: the settings where every predicted response, a mean about which single
  runs scatter, is within its limits. Its edge is made of the limit contours.
- **The best settings**, as a diamond. Its tooltip gives the settings and the response predicted
  for each.
- **The factor not plotted** is held at its best setting (``time`` at -0.7 here), so the plot is the
  slice of the region that the best settings are on.

Here the sweet spot is 72% of the slice. The best settings are at the lowest pressure that was
studied: what stops the optimizer there is the range of the design, not a limit of a response.

**Which limits bound a response** follows from its goal:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Goal
     - Bounded by
   * - ``"maximize"``
     - ``low`` only. Above ``high`` the response is only better: ``high`` is where the desirability
       reaches 1, not a limit.
   * - ``"minimize"``
     - ``high`` only.
   * - ``"target"``, ``"in_range"``
     - ``low`` and ``high``.

So the sweet spot is where the composite desirability is above zero, for goals of the default,
linear shape. A goal of :ref:`smooth shape <smooth-desirability>` is above zero everywhere.

**A limit left out** of a goal to maximize, to minimize or to reach a target is taken from the
responses the model was fitted to, which the result of ``analyze_experiment`` holds in
``model_summary`` as ``response_min`` and ``response_max``: the least and the greatest of them, so the
worst result is at one limit and the best at the other. With a ``target``, a limit left out is as far from the
target as the result farthest from it, so with both left out the range is centered on the target. A ``target``
left out is the midpoint of the limits. Limits, given or left out, are on the scale the model was
fitted on: a transformed response's are its transformed values, and the result names that scale under
``prediction_scale``. The ``responses`` of the result list the limits used. Limits left out compare a
setting with the runs made;
they do not say what is acceptable, so give ``low`` and ``high`` when you know them.

**A categorical factor of two levels**, such as a catalyst, is coded -1 and +1 by ``analyze_experiment``,
and there is nothing in between. ``"desirability"`` and ``"pareto_front"`` search each combination of such
levels and report the best, with the labels under ``levels``, as ``{"catalyst": "new"}``. A stationary point,
a ridge and a path of steepest ascent move every factor through settings in between, so those methods refuse
such a factor. A ridge and a canonical analysis take it once ``restrictions=["catalyst == 1"]`` holds it at a
level.

The desirability contour plot: how good, and how fast it falls
--------------------------------------------------------------

.. code-block:: python

   chart = visualize_doe(plot_type="desirability_contour", analysis_results=found)
   print(f"{chart['data']['metadata']['best_settings']['desirability']:.3f}")     # 0.684

The same slice, with the composite desirability as filled contours: 0 outside the sweet spot, and
its highest value at the best settings, where the plot computes what the optimizer reported. Contours
close together near the diamond mean that a small change in a setting costs much.

.. _smooth-desirability:

A smooth desirability: when no setting meets every limit
--------------------------------------------------------

A goal scores its response on one of two curves, named by its ``shape``:

- ``"linear"``, the default, is the ramp of Derringer and Suich (1980). It is 0 at or beyond a limit
  and 1 at the target, or at the limit the response is to reach.
- ``"smooth"`` is the curve of Harrington (1965). It has no corner, and it comes close to 0 without
  reaching it, so a response that misses a limit lowers the composite desirability and does not set
  it to 0.

The two read ``low`` and ``high`` differently. On a smooth curve they are specification limits, at
which the response is at the edge of acceptable:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Goal
     - Linear
     - Smooth
   * - ``"maximize"``
     - 0 at ``low``, 1 at ``high``
     - 0.37 at ``low``, 0.99 at ``high``
   * - ``"minimize"``
     - 1 at ``low``, 0 at ``high``
     - 0.99 at ``low``, 0.37 at ``high``
   * - ``"target"``
     - 0 at ``low`` and ``high``, 1 at ``target``
     - 0.37 at ``low`` and ``high``, 1 at ``target``

The 0.37 is ``exp(-1)``, the value of Harrington's curves at a specification limit. A smooth goal
takes no ``weight``; these keys shape it instead:

- ``desirability_at_low`` and ``desirability_at_high``, for ``"maximize"`` and ``"minimize"``:
  the desirability at each limit, strictly between 0 and 1, in place of 0.37 and 0.99. The curve is
  ``exp(-exp(-(b0 + b1 * y)))``, with the two constants set by those two points.
- ``exponent``, for ``"target"`` (default 2): the curve is ``exp(-abs(z) ** exponent)``, where ``z``
  is the distance from the target as a fraction of the distance from the target to the limit on that
  side. A larger exponent keeps the desirability near 1 over more of the range.

The difference shows where the limits cannot all be met. Suppose the strength must be at least 52.5
and the cost at most 16. No setting of this region gives both, so with linear ramps the composite
desirability is 0 at every setting. The optimizer then warns that it reports the setting closest to
the limits, and the result does not say how close that is.

.. code-block:: python

   import warnings

   goals = [
       {"response": "strength", "goal": "maximize", "low": 52.5, "high": 56.0},
       {"response": "cost", "goal": "minimize", "low": 14.0, "high": 16.0},
   ]
   fitted = [
       {"response_name": name, "factor_names": factors, "coefficients": fit["coefficients"]}
       for name, fit in fits.items()
   ]
   with warnings.catch_warnings():
       warnings.simplefilter("ignore", UserWarning)  # "No setting ... the composite desirability is 0"
       nowhere = optimize_responses(fitted, goals=goals)["desirability"]
   print(f"{nowhere['composite_desirability']:.2f}")                              # 0.00

   smooth = optimize_responses(
       fitted, goals=[goal | {"shape": "smooth"} for goal in goals]
   )["desirability"]
   print({name: round(value, 1) for name, value in smooth["predicted_responses"].items()})
   # {'strength': 51.9, 'cost': 16.0}
   print({name: round(value, 2) for name, value in smooth["individual_desirability"].items()})
   # {'strength': 0.12, 'cost': 0.34}
   print(f"{smooth['composite_desirability']:.2f}")                               # 0.20

The smooth goals give the compromise a score: the cost is at its limit (0.34 is close to the 0.37 of
a limit), and the strength is 0.6 below its limit, which costs more. With the default values at the
limits, a composite desirability below 0.37 says that at least one limit is missed.

Two things to know about a smooth goal:

- Its best setting is proven where a linear goal's is: when every model and every constraint is a
  straight line in the factors, ``proven_optimal`` is True. The exception is a ``"target"`` with an
  ``exponent`` below 1, whose setting is searched for from starting points.
- The overlay plot still shades where every predicted response is within ``low`` and ``high``. The
  desirability contour plot is above 0 outside that shading.

Another slice
-------------

``factors_to_plot`` names the two factors of the axes, and ``hold_values`` moves the slice (in coded
units). The best settings are drawn only on a slice they are on.

.. code-block:: python

   chart = visualize_doe(plot_type="overlay", analysis_results=found, hold_values={"time": 0.0})
   drawn = chart["data"]["metadata"]
   print(f"{drawn['sweet_spot_fraction']:.2f}", drawn["best_settings"]["drawn"])  # 0.75 False

   chart = visualize_doe(
       plot_type="overlay", analysis_results=found, factors_to_plot=["temperature", "time"]
   )
   drawn = chart["data"]["metadata"]
   held = {name: round(value, 2) for name, value in drawn["hold_values"].items()}
   print(drawn["factors"], held, f"{drawn['sweet_spot_fraction']:.2f}")
   # ['temperature', 'time'] {'pressure': -1.0} 0.90

Limits without an optimizer
---------------------------

The overlay plot needs no optimizer: give it each response's coefficients and the limits it must
meet. A response with one limit is bounded on that side only. Without best settings, the factors not
plotted are held at the center.

.. code-block:: python

   limits = {
       "optimization": {
           "responses": [
               {"name": "strength", "coefficients": fits["strength"]["coefficients"], "low": 48.0},
               {"name": "cost", "coefficients": fits["cost"]["coefficients"], "low": 16.0, "high": 20.0},
           ]
       }
   }
   chart = visualize_doe(
       plot_type="overlay", analysis_results=limits, factors_to_plot=["temperature", "pressure"]
   )
   drawn = chart["data"]["metadata"]
   print(drawn["specification_limits"], f"{drawn['sweet_spot_fraction']:.2f}")
   # {'strength': [48.0, None], 'cost': [16.0, 20.0]} 0.42

The runs behind a surface
-------------------------

With ``design_data``, the 3D surface draws the runs that are on its slice: the runs at which every
factor not plotted is at its held value. A run is drawn at its measured response, so its height above
or below the surface is its residual.

.. code-block:: python

   asked = {
       "analysis_results": fits["strength"],
       "design_data": runs.to_dict("records"),
       "response_column": "strength",
   }
   plotted = ["temperature", "pressure"]
   chart = visualize_doe(plot_type="surface_3d", factors_to_plot=plotted, **asked)
   print(chart["data"]["metadata"]["n_runs"])                                     # 7
   chart = visualize_doe(
       plot_type="surface_3d", factors_to_plot=plotted, hold_values={"time": 1.0}, **asked
   )
   print(chart["data"]["metadata"]["n_runs"])                                     # 4

A part of the surface with no run near it is the model's alone.

The cube plot
-------------

The cube plot is over three factors. With a fitted model, each corner carries the response predicted
there, and the runs are marked where they were made:

.. code-block:: python

   chart = visualize_doe(plot_type="cube_plot", factors_to_plot=factors, **asked)
   cube = chart["data"]["metadata"]
   at_a_corner = [
       point for point in cube["design_points"] if all(abs(point[name]) == 1 for name in factors)
   ]
   print(len(cube["design_points"]), len(at_a_corner))                            # 13 0
   predicted = [corner["value"] for corner in cube["vertices"]]
   print(f"{min(predicted):.1f} to {max(predicted):.1f}")                         # 33.6 to 55.1
   print(f"{runs['strength'].min():.1f} to {runs['strength'].max():.1f}")         # 36.2 to 55.5

The 15 runs are at 13 settings, and none is at a corner: a Box-Behnken design has no run there. All
eight corner values are predictions beyond the runs, and the lowest of them, 33.6, is below every
strength that was measured. The plot shows that at a glance: the marked runs sit on the edges, and
the numbers sit on the corners.

Without a model (``design_data`` and ``response_column`` alone), each setting that was run carries
the mean of its measured responses, and a corner without a run carries nothing. A run's tooltip
gives its settings, the number of runs there and their mean.

Factors of labels, and blocks
-----------------------------

A factor of labels (a catalyst, a supplier) is held at one of its labels, and ``Block`` at one of the
blocks: ``hold_values={"catalyst": "B", "Block": 2}``. A plot averages the prediction over the levels of
one that ``hold_values`` does not name; the profiler takes a factor's first level. The result of
``analyze_experiment`` says which levels the model has, beside its ``"coefficients"``:

- ``"factor_levels"``: the labels of each factor of labels, and the blocks, in the order the
  contrasts code them.
- ``"numeric_levels"``: the values of a numeric factor that the formula takes as a category, ``C(x)``.

The plots read both, so pass them the result whole.

Options of one plot type
------------------------

``visualize_doe`` passes on the options that only some plot types take, and refuses one the plot
type does not take:

- ``extent``: how far the axes reach from the center, in coded units, for the plots over a grid. By
  default each axis covers the runs and the best settings, and at least -1 to 1.
- ``units="actual"`` and ``overlays``, for the contour plot.

.. code-block:: python

   chart = visualize_doe(plot_type="overlay", analysis_results=found, extent=1.5)
   try:
       visualize_doe(plot_type="overlay", analysis_results=found, colour="red")
   except TypeError as error:
       print(error)                              # plot_type 'overlay' takes no option 'colour'.

References
----------

- Derringer, G. and Suich, R. (1980). Simultaneous optimization of several response variables.
  *Journal of Quality Technology*, 12(4), 214-219.
- Harrington, E. C. (1965). The desirability function. *Industrial Quality Control*, 21(10),
  494-498.
