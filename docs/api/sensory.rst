Sensory Panel Analysis
======================

Descriptive panel-data analysis: validate the data, identify and optionally
correct panel anomalies, then relate the panel attributes back to the product.
The narrative walkthrough is in :doc:`/user_guide/sensory_panel`.

The subpackage ``__init__`` re-exports every name below, so
``from process_improve.sensory import validate_descriptive`` works. Each object is
documented once, under the module that defines it.

.. automodule:: process_improve.sensory
   :no-members:

Validation and ingest
---------------------

.. automodule:: process_improve.sensory.validation
   :members:
   :show-inheritance:

.. automodule:: process_improve.sensory.ingest
   :members:
   :show-inheritance:

Panel diagnostics
-----------------

.. automodule:: process_improve.sensory.panel
   :members:
   :show-inheritance:

.. Canonical entry lives in :doc:`/user_guide/sensory_diagnostics`, which documents these
   three alongside the prose that explains when to reach for them. Repeated here so the API
   reference is complete, without claiming the index entry.

.. automodule:: process_improve.sensory.diagnostics
   :members:
   :show-inheritance:
   :no-index:

.. automodule:: process_improve.sensory.mam
   :members:
   :show-inheritance:

Relating the panel to the product
---------------------------------

.. automodule:: process_improve.sensory.analysis
   :members:
   :show-inheritance:

.. automodule:: process_improve.sensory.designed
   :members:
   :show-inheritance:

Best-worst scaling (MaxDiff)
----------------------------

Each respondent sees a few items at a time and picks the best and the worst.
:func:`~process_improve.sensory.maxdiff.maxdiff_design` makes the sets,
:func:`~process_improve.sensory.maxdiff.maxdiff_counts` counts the picks, and
:func:`~process_improve.sensory.maxdiff.maxdiff_analysis` fits the maximum-difference model.

.. automodule:: process_improve.sensory.maxdiff
   :members:
   :show-inheritance:

.. autoexception:: process_improve.sensory._conditional_logit.NoFiniteEstimateError
   :show-inheritance:

Discrete choice experiments
---------------------------

Each respondent sees sets of product profiles and picks one from each.
:func:`~process_improve.sensory.choice.choice_design` makes the sets for the part-worths expected,
:func:`~process_improve.sensory.choice.choice_d_error` gives the D-error of any design, and
:func:`~process_improve.sensory.choice.choice_analysis` fits the conditional logit model. The
estimates of a pilot study are the prior of the main study's design.

.. automodule:: process_improve.sensory.choice
   :members:
   :show-inheritance:

When tastes differ, :func:`~process_improve.sensory.mixed_logit.choice_mixed_logit` fits the mixed
logit model: each part-worth has a mean over the respondents and a spread (with ``correlated``, a
correlation with each other part-worth too), and each respondent's own part-worths are estimated
from their answers.

.. automodule:: process_improve.sensory.mixed_logit
   :members:
   :show-inheritance:

When the respondents fall into a few segments, :func:`~process_improve.sensory.latent_class.choice_latent_class`
fits the latent class logit model: each class holds a fraction of the respondents and has part-worths
of its own, and each respondent's probability of each class is estimated from their answers. The
Bayesian information criterion it reports compares fits with different numbers of classes.

.. automodule:: process_improve.sensory.latent_class
   :members:
   :show-inheritance:

Recipes and agent-callable tools
--------------------------------

.. automodule:: process_improve.sensory.recipes
   :members:
   :show-inheritance:

.. automodule:: process_improve.sensory.tools
   :members:
   :show-inheritance:
