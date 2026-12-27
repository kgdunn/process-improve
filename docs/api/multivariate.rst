Multivariate Analysis
=====================

.. module:: process_improve.multivariate.methods

Models
------

PCA
~~~

.. autoclass:: PCA
   :members: fit, transform, fit_transform, predict, score, select_n_components, score_contributions, group_contributions, meda, omeda, detect_outliers
   :undoc-members:
   :show-inheritance:

PLS
~~~

.. autoclass:: PLS
   :members: fit, transform, fit_transform, predict, score, select_n_components, compare_cv_criteria, pseudo_validation_set, score_contributions, group_contributions, meda, omeda, detect_outliers, cross_validate, invert, optimal_inversion, inversion_sensitivity
   :undoc-members:
   :show-inheritance:

OPLS
~~~~

.. autoclass:: OPLS
   :members:
   :show-inheritance:

PLS-DA
~~~~~~

PLS discriminant analysis: PLS regression against a one-hot class indicator, with
the decision rule, the classifier diagnostics and the permutation test on top.
Everything :class:`PLS` offers is inherited, so a fitted ``PLSDA`` also has scores,
loadings, VIP, Hotelling's T2 and SPE.

.. autoclass:: PLSDA
   :members:
   :show-inheritance:

PRM
~~~

Partial Robust M-regression (Serneels et al., 2005): PLS with a bounded influence per
observation, so that a handful of outlying rows move the fit a little instead of a lot.
X is centered at its L1 median and y at its median, each row carries the product of a
residual weight and a leverage weight, and the fit and the weights are recomputed from
each other until the regression on the scores changes by less than 1%. With
``scale=False`` it is the paper's algorithm, and reproduces the R package chemometrics.
Everything :class:`PLS` offers is inherited, so a fitted ``PRM`` also has scores,
loadings, VIP, Hotelling's T2 and SPE.

.. autoclass:: PRM
   :members: fit, outlier_summary
   :show-inheritance:

CA
~~

Correspondence analysis of a two-way contingency table: "PCA for a table of counts".
Each row's profile is compared with the average profile by the chi-squared distance,
so a rare category that departs strongly from independence counts for as much as a
common one that departs a little. On the map, rows with similar profiles sit
together, and a row lying out toward a column co-occurs with it more often than
independence would predict.

.. autoclass:: CA
   :members: fit, transform, transform_columns, map_plot
   :show-inheritance:

MCA
~~~

Multiple correspondence analysis: correspondence analysis of the one-hot indicator
matrix of several categorical variables, "PCA for categorical data". Observations with
similar combinations of levels plot together, and so do levels that tend to occur
together. The raw eigenvalues of an indicator matrix understate the real association,
so ``correction`` reports each axis's fraction on the Benzecri or Greenacre scale.

.. autoclass:: MCA
   :members: fit, transform, transform_columns
   :show-inheritance:

FAMD
~~~~

Factor analysis of mixed data: one analysis of numeric and categorical columns
together, with each variable given an equal say. It is exactly PCA of the correlation
matrix when every column is numeric, and exactly MCA when every column is categorical.

.. autoclass:: FAMD
   :members: fit, transform, map_plot
   :show-inheritance:

MFA
~~~

Multiple factor analysis: one balanced analysis of several groups of variables
measured on the same observations. Each group is weighted by one over its first
eigenvalue, so a wide block (a spectrum) cannot outvote a narrow one (a lab panel)
by column count, and each observation's position is the average of one partial
position per group.

.. autoclass:: MFA
   :members: fit, transform, map_plot
   :show-inheritance:

TPLS
~~~~

.. autoclass:: TPLS
   :members:
   :undoc-members:
   :show-inheritance:

A T-shaped model carries its response inside ``X["Y"]``, so
:func:`~sklearn.model_selection.cross_val_score` is called without a ``y`` and a
scorer *string* such as ``scoring="r2"`` cannot be honored: sklearn's
``_Scorer`` needs a ``y_true`` it was never given, the call fails before TPLS is
reached, and every fold is recorded as ``NaN``. Build the scorer with
:func:`make_tpls_scorer` instead; sklearn passes a callable ``scoring=`` through
untouched.

.. autofunction:: make_tpls_scorer

Optimal inversion
~~~~~~~~~~~~~~~~~

The inputs a PLS or TPLS model vouches for, at the least cost or closest to
target qualities, under windows, bounds, linear rules (mixture totals, safety
limits), the T² and SPE limits and counting rules; with the shadow price of
every rule. See :doc:`../user_guide/model_inversion`.

.. autofunction:: optimal_inversion

.. autofunction:: inversion_sensitivity

.. autoclass:: InversionRules

.. autoclass:: LinearRule
   :no-index:

.. autofunction:: affine_model

.. autoclass:: AffineModel
   :members: predict, scores, hotellings_t2, spe

ASCA
~~~~

ANOVA-Simultaneous Component Analysis: partition a response matrix by its design terms,
then give each term's effect matrix its own PCA. This is the bridge between
:mod:`process_improve.experiments` and the latent-variable models: it answers which
*factor* owns which direction of multivariate variation, whether that is more than
chance, and which variables carry it.

.. autoclass:: ASCA
   :members:
   :show-inheritance:

FPCA
~~~~

Functional PCA of curves: a time course, a profile or a spectrum per sample. Each curve is
smoothed by one penalized B-spline smoother, and the components are found in the L2 metric of the
basis, so they are orthonormal functions of the curve's argument. Curves sampled at their own
points share the union of the points as their grid, with ``NaN`` where a curve was not measured.
The scores are ordinary numbers, ready to model against the factors of a designed experiment.

.. autoclass:: FPCA
   :members: fit, transform, inverse_transform
   :show-inheritance:

MBPLS
~~~~~

Multi-block PLS in the hierarchical / superblock formulation of
Westerhuis, Kourti & MacGregor (1998). Each X-block is preprocessed
independently and weighted by ``1/sqrt(K_b)`` before the inner NIPALS
loop, so blocks of unequal width contribute fairly to the consensus
super-score.

.. autoclass:: MBPLS
   :members: fit, transform, predict, select_n_components, spe_contributions,
             block_joint_t2, block_spe_limit, super_spe_limit, display_results,
             super_score_plot, super_weights_bar_plot,
             predictions_vs_observed_plot
   :undoc-members:
   :show-inheritance:

.. autofunction:: randomization_test_mbpls

MBPCA
~~~~~

Multi-block PCA / consensus-PCA. Same dict-of-DataFrames API as
:class:`MBPLS`; no Y-block.

.. autoclass:: MBPCA
   :members: fit, transform, predict, spe_contributions,
             block_joint_t2, block_spe_limit, super_spe_limit, display_results,
             super_score_plot, super_loadings_bar_plot
   :undoc-members:
   :show-inheritance:

GPA
~~~

Generalized Procrustes analysis: several configurations of the same objects (an
assessor's scores, an instrument's measurements) are centered, rotated and scaled onto
one consensus. The residuals show which configuration disagrees about which object,
and :meth:`GPA.consensus_test` shows whether the consensus is more than alignment
alone would produce. Takes the same dict-of-DataFrames input as :class:`MBPCA`;
:meth:`GPA.configurations_from_long` builds it from a sensory panel.

.. autoclass:: GPA
   :members: fit, transform, consensus_test, configurations_from_long, map_plot
   :show-inheritance:

AdaptivePCA
~~~~~~~~~~~

.. autoclass:: AdaptivePCA
   :members:
   :exclude-members: loadings_
   :show-inheritance:

AdaptivePLS
~~~~~~~~~~~

.. autoclass:: AdaptivePLS
   :members:
   :exclude-members: beta_coefficients_, beta_shift_, prediction_channels_
   :show-inheritance:

Analysis
--------

.. autofunction:: rv_coefficient

.. autofunction:: rv2_coefficient

Model selection
---------------

Predictive cross-validation (:math:`Q^2`, the 1-SE rule, van der Voet) placed beside
tests of the latent structure itself; see :doc:`../user_guide/cross_validation`.

.. autofunction:: compare_cv_criteria

.. autofunction:: pseudo_validation_set

.. Canonical entry lives in :doc:`/user_guide/permutation_nulls`. Repeated here so the API reference is
   complete, without claiming the index entry.

.. autofunction:: check_predictive_signal
   :no-index:

.. autofunction:: count_discoveries_under_null
   :no-index:

.. autofunction:: class_enrichment
   :no-index:

Containers
----------

.. autoclass:: BlockSet
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DataFrameDict
   :members:
   :undoc-members:
   :show-inheritance:

Preprocessing
-------------

.. autoclass:: MCUVScaler
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: center

.. autofunction:: scale

Diagnostics
-----------

These functions work with fitted :class:`PCA` and :class:`PLS` models. Each is
also bound as a convenience method on the model after :meth:`fit`.

.. note::

   **Two different "contributions" diagnostics.** The library has two methods
   whose names both contain "contributions"; they are not interchangeable and
   answer different questions about the same fitted score matrix.

   * :meth:`PCA.score_contributions` (and :meth:`PLS.score_contributions`) is
     *per-variable* and signed. It splits each score into the K terms
     :math:`x_{ik} R_{ka}` that form it, answering "which **variables**
     explain why this observation sits where it does?". It takes the
     preprocessed data and returns a sample-by-variable table whose rows sum
     to the score being decomposed.

   * :func:`observation_contributions` is *per-observation* and non-negative.
     It reports each observation's fraction of a component's total inertia
     (:math:`t_{ia}^2 / \sum_i t_{ia}^2`), answering "which **observations**
     most strongly shape this component?". It returns a sample-by-component
     table whose columns each sum to 1, and it takes no input beyond the
     fitted model.

   In short, ``score_contributions`` decomposes *across variables* while
   ``observation_contributions`` decomposes *across observations*.

.. autofunction:: vip

.. autofunction:: squared_cosine

.. autofunction:: observation_contributions

.. autofunction:: score_contributions

.. autofunction:: spe_contributions

.. autofunction:: t2_contributions

.. autofunction:: group_contributions

.. autofunction:: meda

.. autofunction:: omeda

.. autofunction:: eigenvalue_summary

.. autofunction:: project_variables

.. autofunction:: hotellings_t2_limit

.. autofunction:: spe_limit

.. autofunction:: score_limit

.. autofunction:: ellipse_coordinates

.. autofunction:: selectivity_ratio

.. autofunction:: target_projection

Warnings
--------

.. currentmodule:: process_improve.multivariate

Both classes are importable from ``process_improve.multivariate`` as well as
from :mod:`process_improve.multivariate.methods`, so a ``filterwarnings`` entry
never has to name a private module.

.. autoclass:: SpecificationWarning
   :show-inheritance:

.. autoclass:: UncenteredDataWarning
   :show-inheritance:

Plots
-----

.. module:: process_improve.multivariate.plots

.. autofunction:: score_plot

.. autofunction:: loading_plot

.. autofunction:: spe_plot

.. autofunction:: t2_plot

.. autofunction:: explained_variance_plot

.. autofunction:: correlation_loadings_plot

.. autofunction:: meda_plot

.. autofunction:: omeda_plot

.. autofunction:: predictions_vs_observed_plot

.. autofunction:: coefficient_plot

.. autofunction:: cv_criteria_plot

.. autofunction:: confusion_matrix_plot
.. autofunction:: effect_summary_plot
