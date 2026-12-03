.. _model-selection:

Which terms to keep: stepwise model selection
=============================================

A model of every main effect and interaction usually holds terms the data do not support.
``analysis_type="model_selection"`` searches for the terms they do support, one term entering or
leaving at a time. Two rules hold throughout:

- **effect heredity**: an interaction is in the model only with both its main effects, and a square
  only with its main effect;
- the blocks of a blocked design stay in every model.

``criterion`` says what the search goes by:

- an information criterion, ``"aicc"`` (the default), ``"aic"`` or ``"bic"``: the model that scores
  lowest is kept;
- ``"p_value"``: stepwise regression. Terms enter and leave by the p-value of their partial F test,
  which is the test of what the term adds to the model that holds the others.

By p-value: forward, backward or mixed
--------------------------------------

``direction`` says how the search by p-value moves:

- ``"forward"`` starts from no term, and enters the term with the smallest p-value while that is
  below ``p_enter``;
- ``"backward"`` starts from every term the runs can estimate, and removes the term with the largest
  p-value while that is above ``p_leave``;
- ``"mixed"``, the default, goes forward, and after each entry removes any term whose p-value has
  risen above ``p_leave``.

Each threshold is ``significance_level`` unless given.

The heat given out by 13 cements, against the percent of four compounds in each (Woods, Steinour and
Starke, 1932), is the worked example of Draper and Smith (1998, chapter 15):

.. code-block:: python

   import pandas as pd
   from process_improve.experiments import analyze_experiment

   cement = pd.DataFrame({
       "x1": [7, 1, 11, 11, 7, 11, 3, 1, 2, 21, 1, 11, 10],
       "x2": [26, 29, 56, 31, 52, 55, 71, 31, 54, 47, 40, 66, 68],
       "x3": [6, 15, 8, 8, 6, 9, 17, 22, 18, 4, 23, 9, 8],
       "x4": [60, 52, 20, 47, 33, 22, 6, 44, 22, 26, 34, 12, 12],
       "y": [78.5, 74.3, 104.3, 87.6, 95.9, 109.2, 102.7, 72.5, 93.1, 115.9, 83.8, 113.3, 109.4],
   })
   found = analyze_experiment(
       cement, response_column="y", model="main_effects", analysis_type="model_selection",
       criterion="p_value", p_enter=0.10, p_leave=0.10,
   )["model_selection"]
   for step in found["steps"]:
       print(step["action"], step["term"], f"{step['p_value']:.4f}")
   # enter x4 0.0006
   # enter x1 0.0000
   # enter x2 0.0517
   # leave x4 0.2054
   print(found["selected_formula"])                    # y ~ x1 + x2

``x4`` enters first: alone, it explains the most. Once ``x1`` and ``x2`` are both in, it adds little,
and it leaves. Going ``"forward"`` it would have stayed, since a forward search never removes a term.

How often the search finds a term in noise
------------------------------------------

A test of one term, named before the data are seen, calls an inactive term significant in 5% of
studies at the 0.05 level. A search is not one test: at each step it takes the best of several. From a
response that is pure noise it therefore selects a term more often than ``p_enter`` says.

How often depends on the runs, the candidate terms and the thresholds, and not on the response. The
result gives it as ``familywise_error_rate``: the fraction of responses of pure noise, on these runs,
from which the same search selects at least one term.

.. code-block:: python

   print(found["familywise_error_rate"])                        # 0.253
   print(f"{found['p_enter_for_significance_level']:.3f}")      # 0.017

With four candidate terms and thresholds of 0.10, the search selects a term from noise in a quarter of
studies. ``p_enter_for_significance_level`` is the ``p_enter`` at which that fraction is
``significance_level``: pass it as ``p_enter`` to hold the rate there.

The rate grows with the number of candidates and with the thresholds. The 2\ :sup:`5` reactor
experiment of Box, Hunter and Hunter (1978) has 32 runs, and 15 candidate terms in the interactions
model:

.. code-block:: python

   from process_improve.experiments.reference_catalogue import reference_experiments

   case = next(e for e in reference_experiments("box-hunter-hunter-1978") if e["name"] == "bhh-reactor-2-5")
   reactor = pd.DataFrame(case["runs"]["rows"], columns=case["runs"]["columns"]).drop(columns="No.")
   for direction, thresholds in [
       ("mixed", {"p_enter": 0.05, "p_leave": 0.05}),
       ("mixed", {"p_enter": 0.25, "p_leave": 0.25}),
       ("backward", {"p_leave": 0.05}),
       ("backward", {"p_leave": 0.25}),
   ]:
       chosen = analyze_experiment(
           reactor.astype(float), response_column="y", model="interactions",
           analysis_type="model_selection", criterion="p_value", direction=direction, **thresholds,
       )["model_selection"]
       print(direction, thresholds, len(chosen["selected_terms"]), chosen["familywise_error_rate"])
   # mixed {'p_enter': 0.05, 'p_leave': 0.05} 5 0.2275
   # mixed {'p_enter': 0.25, 'p_leave': 0.25} 8 0.785
   # backward {'p_leave': 0.05} 5 0.5835
   # backward {'p_leave': 0.25} 10 0.9945

.. list-table::
   :header-rows: 1

   * - Search
     - Terms selected
     - Selects a term from pure noise in
   * - Mixed, thresholds of 0.05
     - 5
     - 23% of studies
   * - Mixed, thresholds of 0.25
     - 8
     - 79%
   * - Backward, ``p_leave`` of 0.05
     - 5
     - 58%
   * - Backward, ``p_leave`` of 0.25
     - 10
     - 99%

At 0.05 the search ends, from either end, at the five largest effects of the book's Table 12.1b:
catalyst, temperature, concentration, and the interactions of temperature with the other two.

Three things to keep in mind when reading the rate:

- it is the chance of selecting at least one term when no term is active. It says nothing about one
  selected term among others that are real;
- it is found from 2,000 seeded responses of noise, so its standard error is 0.011 at most, and the
  same call gives the same rate;
- the p-values of the selected terms, tested again on the data that selected them, are smaller than
  they should be. For that reason :doc:`next_step` tests each term in the largest model the runs can
  test it in.

References
----------

- Box, G. E. P., Hunter, W. G. and Hunter, J. S. (1978). *Statistics for Experimenters*. Wiley.
- Draper, N. R. and Smith, H. (1998). *Applied Regression Analysis*, 3rd edition. Wiley.
- Efroymson, M. A. (1960). Multiple regression analysis. In *Mathematical Methods for Digital
  Computers* (eds A. Ralston and H. S. Wilf). Wiley.
- Hurvich, C. M. and Tsai, C.-L. (1989). Regression and time series model selection in small samples.
  *Biometrika* 76(2), 297-307.
- Woods, H., Steinour, H. H. and Starke, H. R. (1932). Effect of composition of Portland cement on
  heat evolved during hardening. *Industrial and Engineering Chemistry* 24(11), 1207-1214.
