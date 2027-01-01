Principal Component Analysis (PCA)
===================================

PCA finds the directions of maximum variance in a single data matrix **X**.
It is the workhorse of multivariate exploration, process monitoring, and
outlier detection.

Mathematical Background
-----------------------

PCA decomposes an (N × K) data matrix into scores, loadings, and residuals:

.. math::

   \mathbf{X} = \mathbf{T}\mathbf{P}^T + \mathbf{E}

where:

- **T** (N × A) - scores: the coordinates of each observation in the
  reduced space.
- **P** (K × A) - loadings: the direction vectors that define the model
  plane.
- **E** (N × K) - residuals: what the model does not explain.
- A - the number of components retained.

Geometrically, PCA fits a best-fit hyperplane through the cloud of
observations in K-dimensional space. Each observation is projected
perpendicularly onto this plane; the projected coordinates are the scores.
Minimizing the perpendicular residual distance is equivalent to maximizing
the variance captured in the scores - the two formulations yield the same
solution.

Preprocessing
-------------

Preprocessing decisions have a large influence on the model.

**Centering** subtracts the column means so that the model explains
*deviations* from average behavior. Mean centering is the default; median
centering is a robust alternative that simultaneously highlights outliers.

**Scaling** equalizes the influence of variables measured in different units
or ranges. Unit-variance scaling (dividing by the standard deviation) is the
most common choice. When combined with mean centering this is called
*autoscaling*. Use :class:`~process_improve.multivariate.methods.MCUVScaler`
for sklearn-compatible autoscaling:

.. code-block:: python

   from process_improve.multivariate.methods import PCA, MCUVScaler

   scaler = MCUVScaler()
   X_scaled = scaler.fit_transform(X)
   model = PCA(n_components=3).fit(X_scaled)

**Transformations** (log, square root) can reduce the effect of extreme
measurements or improve linearity. Consider adding derived columns
(interactions, squared terms, ratios) to the raw data matrix - the model
will sort out which are informative.

Interpreting Scores
-------------------

Scores (``model.scores_``) are the coordinates of each observation in the
latent variable space. They reveal the dominant patterns in the data:

- **Clusters** - observations that are similar in the original K variables
  will be close together in score space.
- **Outliers** - observations far from the main cluster may represent unusual
  operating conditions or measurement errors.
- **Time trends** - when rows are ordered by time, gradual drifts or sudden
  shifts become visible as trajectories in the score plot.
- **Groups** - coloring scores by a categorical variable (grade, shift,
  equipment ID) can reveal systematic differences.

Use ``model.score_plot(judged_rows="fitted")`` for quick visualization: the
ellipse it draws is the T² limit for the rows the model was fitted to.

Interpreting Loadings
---------------------

Loadings (``model.loadings_``) describe how each original variable
contributes to each component:

- Variables with **large absolute loadings** on a component are important for
  that component.
- Variables that are **positively correlated** cluster together in the
  loading plot; variables that are **negatively correlated** appear on
  opposite sides.
- The **sign of a loading** can flip between different runs or software - the
  sign of the component as a whole is arbitrary, so always interpret loading
  *patterns* rather than individual signs.

Use ``model.loading_plot()`` for quick visualization.

SPE (Squared Prediction Error)
------------------------------

SPE (``model.spe_``) measures how well each observation conforms to the
correlation structure captured by the model.  It is the sum of squared
residuals for that observation:

.. math::

   \text{SPE}_i = \mathbf{e}_i^T \mathbf{e}_i

- SPE = 0 means the observation lies exactly on the model plane.
- **High SPE** means the observation *breaks* the correlation structure - a
  new event or fault has introduced variation that the model's A components
  do not describe.
- Column-wise residuals give the per-variable R² (``model.r2_per_variable_``),
  showing which variables are well explained and which are not.

Use ``model.spe_plot()`` and ``model.spe_limit()`` to judge the rows the model was
fitted to, and ``model.spe_limit(judged_rows="new")`` to judge new rows. The loadings
were chosen to make the residuals of the fitted rows small, so a new row's SPE is
larger: with 30 rows of 20 variables and 3 components, about 20% of new rows in
control lie beyond the 95% limit for fitted rows, and about 7% beyond the one for new
rows. The two draw together as the number of rows grows.

Hotelling's T²
--------------

Hotelling's T² (``model.hotellings_t2_``) measures how far each
observation's projection is from the center of the model plane:

.. math::

   T^2_i = \sum_{a=1}^{A} \frac{t_{i,a}^2}{s_a^2}

where :math:`s_a^2` is the variance of the *a*-th score column.

- T² is always non-negative, and its law is known, so confidence limits
  (e.g., 95 %) can be computed analytically. The law depends on the row.
  A row the model was fitted to helped estimate the center and the spread
  of the scores, so its T² never exceeds :math:`(N - 1)^2 / N` and follows
  :math:`\frac{(N - 1)^2}{N} \mathrm{Beta}\left(\frac{A}{2}, \frac{N - A - 1}{2}\right)`.
  A new row follows
  :math:`\frac{A (N^2 - 1)}{N (N - A)} F(A, N - A)`, which is wider.
  ``judged_rows="fitted"`` or ``"new"`` picks the limit; left out, it gives the
  new-row limit until 3.0 and the fitted-row limit from 3.0, with a
  ``FutureWarning`` until then.
- **High T²** means the observation follows the correlation structure but
  with **unusual magnitude** - it is extreme *within* the model, not outside
  it.
- On a score plot of component *a* vs *b*, the T² limit traces an
  **elliptical boundary**. This single ellipse replaces examining
  A(A−1)/2 pairwise scatterplots.

Use ``model.t2_plot(judged_rows="fitted")`` to judge the rows the model was
fitted to, and ``model.hotellings_t2_limit(judged_rows="new")`` to judge new rows.

Quality of Representation (cos²)
--------------------------------

The squared cosine, or *cos²*, reports how well each observation is represented
on each component. It is the squared score divided by that observation's total
variation budget:

.. math::

   \cos^2_{i,a} = \frac{t_{i,a}^2}{\sum_{a=1}^{A} t_{i,a}^2 + \text{SPE}_i^2}

- cos² lies between 0 and 1. A value close to 1 means the component captures
  most of that observation's variation.
- Summed across all components, the cos² values plus the residual fraction
  add up to 1.
- For PCA, where the loadings are orthonormal, the denominator equals the
  squared distance of the observation from the origin, so cos² matches the
  classical factor-analysis definition.

cos² completes the trio of per-observation diagnostics: **Hotelling's T²**
measures distance *within* the model plane, **SPE** measures distance *to* it,
and **cos²** says how much of an observation's total variation a given
component accounts for.

.. code-block:: python

   model.squared_cosine()  # all components
   model.squared_cosine(n_components=2)  # first two components only

Score Contributions
-------------------

Score contributions decompose a score back into the original variable space,
answering: *"Which variables caused this observation to score where it did?"*

A score is a weighted sum of the variables, so it splits exactly into K terms,
one per variable:

.. math::

   t_{i,a} = \sum_{k=1}^{K} x_{i,k} \, p_{k,a}
   \qquad\Longrightarrow\qquad
   c_{i,k}^{(a)} = x_{i,k} \, p_{k,a}

The terms sum back to the score, which is what makes a bar chart of them
readable: each bar is the amount of :math:`t_{i,a}` that variable *k* supplied.
For PLS the weights are ``direct_weights_`` rather than the loadings, since
those are what generate the scores.

A contribution is not a loading. A loading :math:`p_{k,a}` describes the whole
data set; a contribution :math:`x_{i,k} p_{k,a}` describes one observation, and
a variable with a large loading contributes nothing to an observation sitting
at its mean. Ranking variables by loading can therefore point at a different
cause than ranking them by contribution: that difference is the reason the
diagnostic exists (Miller, Swanson and Heckler, 1998).

.. code-block:: python

   # Why does each observation score where it does on component 1?
   contrib = model.score_contributions(X_scaled, component=1)
   contrib.sum(axis=1)  # equals model.scores_[1]
   contrib.iloc[5].sort_values()  # the drivers for observation 5

Pass the same preprocessed data used to fit the model. To compare *groups* of
observations rather than one at a time, average the rows first with
``group_contributions``: this is the question a cluster on a score plot, or a
level shift part-way through a data set, actually poses.

.. code-block:: python

   # What do these five observations have in common?
   model.group_contributions(X_scaled, group=[31, 42, 47, 20, 21])

   # What changed between the first and second halves of the campaign?
   model.group_contributions(
       X_scaled, group=X_scaled.index[64:74], reference=X_scaled.index[74:84]
   )

Observations are selected by index label, or by a boolean mask the same length
as ``X``. To select by position, pass ``X.index[...]`` as above.

For contributions to Hotelling's :math:`T^2`, which pools every component
rather than reading one at a time, use ``model.t2_contributions(X_scaled)``.
Those sum to the observation's :math:`T^2`.

Observation Contributions
-------------------------

Observation contributions answer a different question: *"Which observations
shaped this component?"* The contribution of observation *i* to component *a*
is its squared score as a fraction of the total over all observations:

.. math::

   \text{contribution}_{i,a} = \frac{t_{i,a}^2}{\sum_{i=1}^{N} t_{i,a}^2}

- Each component column sums to 1, so a contribution well above the average
  :math:`1/N` flags an observation that strongly drives that component.
- Use it to find which observations a component is built on, and whether a
  single observation is dominating it.

This is **not** the same as *Score Contributions*, despite the similar name.
``score_contributions`` is *per-variable* and signed: it decomposes one
observation's position back onto the original variables.
``observation_contributions`` is *per-observation* and non-negative: it reports
each observation's fraction of a component's variation. The two are orthogonal
views of the same score matrix; one decomposes across variables, the other
across observations.

.. code-block:: python

   model.observation_contributions()  # all components
   model.observation_contributions(n_components=2)

Outlier Detection
-----------------

A 95% limit has about 5% of the rows of clean data above it, so a row above a limit
is not by itself an outlier. ``detect_outliers()`` judges the rows the model was fitted
to all together: at ``conf_level=0.95`` its list is empty about 95% of the time when
there is no outlier and the noise is close to normal, whatever the number of rows. Only
large values count:

1. **Hotelling's T²** against its limit for fitted rows, at a level that allows for the
   number of rows.
2. **SPE** by the generalized ESD (Extreme Studentized Deviate) test on its large side,
   for up to one fifth of the observations. The test sets the largest aside one at a
   time, so an outlier does not hide behind the spread it causes itself.

Results are returned as a list of dicts sorted by severity (most severe
first), each with the two limits for one row at the same level:

.. code-block:: python

   outliers = model.detect_outliers(conf_level=0.95, judged_rows="fitted")
   for o in outliers:
       print(f"{o['observation']}: {o['outlier_types']} (severity={o['severity']})")

Variable Importance in Projection (VIP)
---------------------------------------

VIP scores quantify how much each variable contributes to the PCA model. For
PCA, the loadings matrix is used as the weight matrix:

.. math::

   \text{VIP}_j = \sqrt{K \cdot
       \frac{\sum_{a=1}^{A} r2_a \cdot p_{ja}^2}{\sum_{a=1}^{A} r2_a}}

where :math:`p_{ja}` is the loading for feature :math:`j` on component
:math:`a`, and :math:`r2_a` is the fraction of variance explained by that
component.

- Variables with **VIP > 1** contribute more than average to the model.
- Variables with **VIP < 0.5** contribute very little.

.. code-block:: python

   model = PCA(n_components=3).fit(X_scaled)
   vip_scores = model.vip()
   print(vip_scores.sort_values(ascending=False))

   # Compute VIP using only the first 2 components
   vip_2 = model.vip(n_components=2)

Supplementary Variables
-----------------------

A *supplementary* (or passive) variable is an extra column that did not take
part in fitting the model but was measured on the same observations. Projecting
it shows how it relates to the model without letting it influence the model.

Each supplementary variable is represented by its correlation with each
component's scores, the standard representation for passive quantitative
variables. This is the column-wise counterpart of ``transform()``, which
projects supplementary *rows* (new observations).

A common use is to build a PCA on process variables and then project a quality
or outcome variable onto it, to see which components, and therefore which
process patterns, line up with that outcome.

.. code-block:: python

   # passive_columns: a DataFrame with the same rows as the training data
   model.project_variables(passive_columns)

Eigenvalue Summary
------------------

``model.eigenvalue_summary()`` collects the per-component variance information
into one tidy table, with one row per component and three columns:

- ``eigenvalue`` - the variance of that component's score column.
- ``percent_variance`` - the fraction of variance the component explains.
- ``cumulative_percent`` - the running total of ``percent_variance``.

It gathers ``explained_variance_``, ``r2_per_component_`` and
``r2_cumulative_`` into a single view, and is the numeric companion of
``model.explained_variance_plot()``. The cumulative column is a quick input to
the component-count decision discussed next.

.. code-block:: python

   model.eigenvalue_summary()

Model Selection
---------------

R² always increases as components are added, so it cannot tell you when to
stop. The cross-validated Q² metric *decreases* once the model begins
fitting noise rather than systematic structure. The point where Q² stops
improving indicates the useful number of components.

Use ``PCA.select_n_components()`` for automated selection. It cross-validates
by holding out individual cells of ``X`` (the element-wise k-fold scheme) and
recommends the component count with the lowest cross-validated PRESS; other
selection rules are available (see :doc:`cross_validation` for details).
Remember that the answer is never exact - examine one or two
components beyond and before the suggestion, and consider the interpretability
of each additional component in the context of your application.

Process Monitoring
------------------

PCA-based process monitoring is one of the most common industrial
applications. The workflow:

1. **Build a reference model** on data from normal, in-control operation.
2. **Preprocess new observations** using the *same* centering and scaling
   learned from the training data (e.g., the same ``MCUVScaler`` instance).
3. **Project new observations** into the model with ``model.diagnose(X_new)``.
   It returns a ``Bunch`` with the ``scores``, the ``cumulative_hotellings_t2``
   (one column per component) and the ``spe`` of each new observation.
4. **Monitor SPE and T²** - compare each new observation's SPE and T² against
   the control limits:

   .. code-block:: python

      result = model.diagnose(X_new)

      spe_lim = model.spe_limit(conf_level=0.95, judged_rows="new")
      t2_lim = model.hotellings_t2_limit(conf_level=0.95, judged_rows="new")

      spe_violations = result.spe > spe_lim
      t2_violations = result.cumulative_hotellings_t2.iloc[:, -1] > t2_lim

5. **Investigate violations** using score contributions to identify which
   original variables are responsible.

A high SPE signals a *new type* of event (the correlation structure has
changed). A high T² signals an *extreme* version of normal behavior.
Both can occur simultaneously.

Missing Data
------------

Real process data often has missing values - sensor failures, skipped lab
analyses, or variables recorded at different frequencies. The PCA
implementation supports two iterative algorithms for fitting models in
the presence of missing data:

- **TSR** (Trimmed Scores Regression) - generally the best choice, but not the default;
  uses the available data to estimate scores, then reconstructs missing
  values.
- **NIPALS** - the classical algorithm, and the one the default
  ``algorithm="auto"`` uses on incomplete data; handles moderate amounts of
  missing data well.

Choose the algorithm with ``algorithm=``, and its convergence settings with
``tol`` and ``max_iter``:

.. code-block:: python

   model = PCA(
       n_components=3,
       algorithm="tsr",
       tol=1e-6,  # convergence tolerance
       max_iter=200,  # maximum iterations
   )
   model.fit(X_with_nans)

   # Check convergence
   print(model.fitting_info_["iterations"])
   print(model.fitting_info_["timing"])

A new row with missing cells is scored from the cells it has. ``transform``,
``diagnose`` and, for PLS, ``predict`` use trimmed score regression, the default
of ``model.project(X_new)``, and take the row's SPE over its observed cells; the
contribution plots split those same scores, T² and SPE. A row with nothing
observed is NaN. ``project`` adds the choice of estimator (``method="scp"``,
single component projection, or ``"pmp"``), a ``ridge`` for a row with very few
observed cells, and each row's ``condition_number``. Nothing in the result marks
a row as estimated, so find such rows with ``X_new.isna().any(axis=1)``.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Symptom
     - Likely cause and remedy
   * - ``UserWarning``: columns with no variance
     - One or more columns are constant. The model is fitted; when the data were
       centered, each of them has a loading of zero. Remove them, or check for a
       stuck sensor. Collinear columns do not give this warning.
   * - Missing-data algorithm does not converge
     - Increase ``max_iter`` or relax ``tol``. If the fraction of
       missing data is very large (>40 %), the algorithm may struggle - try
       removing rows or columns with excessive missingness first.
   * - Shape mismatch in ``diagnose()`` or ``transform()``
     - The new data must have the same columns (K) as the training data, in
       the same order. If you used ``MCUVScaler``, call
       ``scaler.transform(X_new)`` to apply the training centering/scaling.
   * - Very different results with different software
     - Check that the same preprocessing (centering, scaling) was applied.
       Also note that the sign of a component can flip - this is normal and
       does not affect interpretation.
   * - First component explains almost all variance
     - The data may not have been centered. Without centering, the first
       component captures the mean rather than variation around it.
