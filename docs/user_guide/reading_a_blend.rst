.. _reading-a-blend:

Reading a fitted blend: the Cox trace and the ternary plot
==========================================================

The components of a blend are proportions that sum to 1. One of them cannot change while the others
stay as they are, so the plots of a model over a box (a main-effects plot, a contour plot over two
factors) do not apply. Two plots take their place:

- the **Cox trace** shows what each component does to the fitted response;
- the **ternary plot** shows the fitted response over every blend of three components.

Both read a Scheffé model fitted by :func:`~process_improve.experiments.analyze_experiment`.

The example is the elongation of yarn spun from blends of three polymers (Cornell, 2002, Table 2.3):
each polymer alone and each 50:50 blend of two, made two or three times.

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import analyze_experiment
   from process_improve.experiments.visualization import visualize_doe

   yarn = pd.DataFrame(
       [
           (1, 0, 0, 11.0), (1, 0, 0, 12.4),
           (0.5, 0.5, 0, 15.0), (0.5, 0.5, 0, 14.8), (0.5, 0.5, 0, 16.1),
           (0, 1, 0, 8.8), (0, 1, 0, 10.0),
           (0, 0.5, 0.5, 10.0), (0, 0.5, 0.5, 9.7), (0, 0.5, 0.5, 11.8),
           (0, 0, 1, 16.8), (0, 0, 1, 16.0),
           (0.5, 0, 0.5, 17.7), (0.5, 0, 0.5, 16.4), (0.5, 0, 0.5, 16.6),
       ],
       columns=["polyethylene", "polystyrene", "polypropylene", "elongation"],
   ).astype(float)
   found = analyze_experiment(
       yarn, response_column="elongation", model="scheffe_quadratic",
       analysis_type=["coefficients", "effects"],
   )
   for row in found["coefficients"]:
       print(row["term"], f"{row['coefficient']:.1f}")
   # polyethylene 11.7
   # polystyrene 9.4
   # polypropylene 16.4
   # polyethylene:polystyrene 19.0
   # polyethylene:polypropylene 11.4
   # polystyrene:polypropylene -9.6

These are the coefficients of the book's model. The coefficient of one component is the fitted
response of that component alone. The coefficient of two says how far their blends are from the
straight line between the two: 19.0 / 4 = 4.75 above it, at the 50:50 blend of polyethylene and
polystyrene.

The Cox trace
-------------

For one component to change, the others must make room. Along the component's **Cox direction**
they do so in proportion: the others keep the ratios they have to each other in a **reference
blend**. The reference blend is the centroid of the design's distinct blends, which is equal thirds
here.

.. code-block:: python

   chart = visualize_doe(plot_type="cox_trace", analysis_results=found)
   traced = chart["data"]["metadata"]
   print(f"{traced['response_at_reference']:.2f}")                                # 14.81
   print({name: round(effect, 1) for name, effect in traced["effects"].items()})
   # {'polyethylene': 1.2, 'polystyrene': -7.5, 'polypropylene': 1.1}

The chart has a line for each component: the fitted response, against the change in the component's
proportion from the reference blend.

- Every line passes through the reference blend, at a change of 0.
- A line goes as far as the design does: no component leaves the range it takes in the runs.
- A steep line belongs to a component the response depends on.
- A curved line belongs to a component that blends non-linearly with the others.

``effects`` holds the fitted response at the far end of each line minus that at its near end, the
effects that ``analysis_type="effects"`` reports. A curved line moves by more than its two ends say:

.. code-block:: python

   for line in chart["data"]["panels"][0]["layers"][:3]:
       fitted = [point["response"] for point in line["data"]]
       print(line["name"], f"{min(fitted):.1f} to {max(fitted):.1f}")
   # polyethylene 10.5 to 15.5
   # polystyrene 9.4 to 16.9
   # polypropylene 14.8 to 16.4

The effect of polyethylene is 1.2, and along its line the fitted elongation rises by 5.0 and falls
back: with the other two in equal parts, the yarn stretches most at about half polyethylene. The
line of polystyrene falls all the way, by 7.5.

The ternary plot
----------------

.. code-block:: python

   chart = visualize_doe(
       plot_type="ternary", analysis_results=found,
       design_data=yarn.to_dict("records"), response_column="elongation",
   )
   drawn = chart["data"]["metadata"]
   print(drawn["levels"])              # [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
   for end in ("lowest", "highest"):
       blend = ", ".join(f"{name} {value:.2f}" for name, value in drawn[end]["blend"].items())
       print(end, f"{drawn[end]['response']:.1f}", "at", blend)
   # lowest 9.2 at polyethylene 0.00, polystyrene 0.87, polypropylene 0.13
   # highest 17.4 at polyethylene 0.30, polystyrene 0.00, polypropylene 0.70

How to read the triangle:

- Each corner is one component alone, and the side opposite it holds the blends without that
  component. The first component is at the top, the second at the bottom left and the third at the
  bottom right.
- A component's proportion falls in equal steps from its corner to the side opposite. Its grid lines
  run parallel to that side, and each is labeled where it leaves the triangle: the first component's
  on the left side, the second's along the bottom and the third's on the right side.
- Each contour joins the blends of one fitted response, and carries that value.
- The points are the runs. A run's tooltip gives its blend and its measured response.

``lowest`` and ``highest`` are the least and the most of the fitted response over the blends the
triangle is drawn from, 61 to a side. They say where to look.
``optimize_responses`` finds the best blend itself. Given the fit and no ``region``, it searches every blend,
each proportion 0 or more and their sum 1, and says so under ``constraint``. Pass the design's region when the
components have limits.

The stationary blend and its canonical axes
-------------------------------------------

The stationary blend of a quadratic blend model can be a maximum, a minimum or a saddle, and the
canonical analysis says which. The components cannot move one at a time, so the analysis is done in
the directions that keep their total at 1, given as ``restrictions`` (Box and Draper, 2007, Section
20.4):

.. code-block:: python

   from process_improve.experiments import optimize_responses

   shape = optimize_responses(
       [found], method="canonical_analysis",
       restrictions=["polyethylene + polystyrene + polypropylene == 1"],
   )
   stationary = shape["stationary_point"]
   print(stationary["classification"], f"{stationary['predicted_response']:.2f}")   # saddle_point 15.31
   print({name: round(value, 2) for name, value in stationary["stationary_point_coded"].items()})
   # {'polyethylene': 0.56, 'polystyrene': 0.36, 'polypropylene': 0.08}
   axes = shape["canonical_analysis"]
   print([round(value, 1) for value in axes["eigenvalues"]])                       # [-12.0, 5.1]

The yarn's stationary blend is a saddle. The fitted elongation falls away from it along the first
canonical axis, whose eigenvalue is negative, and rises both ways along the second. It is not a
blend to aim for: the most elongation is on an edge of the triangle, as the ternary plot shows.

Each canonical axis is a line through the stationary blend, and ``zero_crossings`` gives where it
meets each side of the triangle, the blends without one component. The second axis, along which the
elongation rises, ends here:

.. code-block:: python

   rising = axes["canonical_axes"][1]["zero_crossings"]
   for edge in ("polystyrene", "polypropylene"):
       others = ", ".join(f"{name} {value:.2f}" for name, value in rising[edge].items() if name != edge)
       print(f"no {edge}:", others)
   # no polystyrene: polyethylene 0.51, polypropylene 0.49
   # no polypropylene: polyethylene 0.58, polystyrene 0.42

- The ``eigenvalues`` and ``eigenvectors`` M are those of T B T', the curvature in the directions T
  that keep the total. ``restricted_form`` gives T and the surface written in these directions.
- ``canonical_axes`` gives each axis's equation in the components, W = M'T(x - x_S), as its
  ``coefficients`` and ``constant``. The coefficients sum to zero, so W does not change with the total.
- A component held at a value, such as ``"polystyrene == 0.2"``, added to ``restrictions``, gives the
  analysis along that line of blends.

Blends that cannot be run
-------------------------

A formulation is rarely free over the whole triangle. ``region`` takes the region of the blend: a
``DesignRegion`` of mixture components, with their bounds and any linear constraints
(:ref:`constrained-mixtures`). Suppose the yarn must be at least 20% polystyrene and at most 50%
polypropylene:

.. code-block:: python

   from process_improve.experiments import DesignRegion, Factor

   allowed = DesignRegion(
       [
           Factor(name="polyethylene", type="mixture", low=0.0, high=1.0),
           Factor(name="polystyrene", type="mixture", low=0.2, high=1.0),
           Factor(name="polypropylene", type="mixture", low=0.0, high=0.5),
       ]
   )
   chart = visualize_doe(
       plot_type="ternary", analysis_results=found, design_data=yarn.to_dict("records"),
       response_column="elongation", region=allowed,
   )
   drawn = chart["data"]["metadata"]
   blend = ", ".join(f"{name} {value:.2f}" for name, value in drawn["highest"]["blend"].items())
   print(f"{drawn['highest']['response']:.1f}", "at", blend)
   # 15.7 at polyethylene 0.44, polystyrene 0.20, polypropylene 0.36
   print(f"{drawn['cannot_run_fraction']:.2f}", drawn["n_runs"])                  # 0.15 8

- The triangle reaches from each component's lower bound, so that the blends that can be run fill
  it. Its corners are now the blends of 80% polyethylene, of polystyrene alone and of 80%
  polypropylene, and each corner is labeled with that proportion.
- A blend that an upper bound or a constraint rules out is marked in gray, and no contour is drawn
  over it. Here that is 15% of the blends the plot computes (14% of the area): those of more than 50%
  polypropylene.
- ``lowest`` and ``highest`` are over the blends that can be run. The most elongation within these
  limits is 15.7, against 17.4 without them.
- A run with less of a component than its lower bound is off the triangle, and is not drawn: 8 of
  the 15 runs are on this one.

Without a ``region``, the triangle reaches from the least of each component in ``design_data``, so a
design over part of the simplex fills the picture too.

More than three components
--------------------------

A triangle holds three components. Of four or more, three are drawn and the others are held:

- ``factors_to_plot`` names the three, the first of which is at the top. Without it, the three drawn
  are those whose Cox trace moves the fitted response most.
- ``hold_values`` gives the proportion of each of the others. Without it, each is held as in the
  reference blend.

.. code-block:: python

   import numpy as np
   from process_improve.experiments import generate_design

   names = ["resin", "hardener", "filler", "pigment"]
   components = [Factor(name=name, type="mixture") for name in names]
   design = generate_design(components, model_type="scheffe_quadratic")
   coating = design.design_actual[names].copy()
   # A simulated response stands in for the measurements here.
   rng = np.random.default_rng(7)
   coating["gloss"] = (
       60 * coating["resin"] + 40 * coating["hardener"] + 20 * coating["filler"] + 50 * coating["pigment"]
       + 80 * coating["resin"] * coating["hardener"] - 30 * coating["filler"] * coating["pigment"]
       + rng.normal(0, 1.0, len(coating))
   )
   fit = analyze_experiment(
       coating, response_column="gloss", model="scheffe_quadratic", analysis_type=["coefficients", "effects"]
   )
   asked = {"analysis_results": fit, "design_data": coating.to_dict("records"), "response_column": "gloss"}

   chart = visualize_doe(plot_type="ternary", **asked)
   print(chart["title"])     # Fitted gloss over the blends of resin, hardener, filler, pigment held at 0.25
   print(chart["data"]["metadata"]["n_runs"])                                     # 1

   chart = visualize_doe(
       plot_type="ternary", factors_to_plot=["resin", "hardener", "filler"], hold_values={"pigment": 0.0}, **asked
   )
   print(chart["data"]["metadata"]["n_runs"])                                     # 6

A run is drawn only on a triangle that holds the other components where the run does. The six blends
without pigment are on the second triangle. On the first, the only run is the blend of equal parts,
which has 25% pigment.

What the two plots do not draw
------------------------------

- **Components beside process variables** (blends made at several temperatures). The response over
  the blends then depends on the process settings, and both plots refuse the model.
- **Two components.** A triangle needs three, so only the Cox trace is drawn.

References
----------

- Cornell, J. A. (2002). *Experiments with Mixtures*, 3rd edition. Wiley.
- Cox, D. R. (1971). A note on polynomial response functions for mixtures. *Biometrika* 58(1),
  155-159.
