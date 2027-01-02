Descriptive panel data: validate, check the panel, relate to the product
========================================================================

A descriptive panel study asks a group of assessors (panelists) to score a set
of products on a set of attributes, usually with replicates and sometimes
across several sessions. The recurring question is: *which product
characteristics drive the attribute scores, and can we trust the panel that
produced them?*

The :mod:`process_improve.sensory` subpackage answers that with a small,
generic pipeline. The data is described only as panelist, product, attribute,
replicate, and score; nothing about the pipeline is specific to any particular
kind of product. The flow is:

0. **reshape** a raw wide export into the long schema, if the data does not
   already arrive in it;
1. **validate** the panel data and a product-covariate table;
2. **check the panel**, then either correct each panelist's scale use (the
   Mixed Assessor Model) or drop anomalous panelists;
3. **relate** each attribute back to the product, and **discriminate** the
   descriptors that carry out-of-sample predictive signal from those that only
   correlate in this one sample.

The worked example near the end runs all of these on a synthetic dataset.

The data contract
-----------------

Panel data is supplied in the ``descriptive_long`` schema, one row per score:

================  ========================================================
Column            Meaning
================  ========================================================
``panelist_id``   Who gave the score.
``session``       Which sitting the score came from.
``product``       Which product was scored.
``attribute``     Which attribute was scored.
``replicate``     Which repeat of that product/attribute for that panelist.
``score``         The numeric rating.
================  ========================================================

Alongside it you supply a **product-covariate table**: one row per product,
describing what each product *is*. This table comes in two flavors, and the
distinction decides how the relate step works.

Designed versus observational
-----------------------------

The covariate table is one of two kinds, and you must say which with the
``mode`` argument:

- **Observational** (``mode="observational"``) - *implemented*. You did not set
  the formulation (for example the products are existing market products), but
  you measured each one, for example by chemical or instrumental analysis. These
  measured *descriptors* are correlated covariates, not a designed matrix, so
  the relate step reports *association*, not causation: the attribute block is
  related to the descriptors with PLS, and per-descriptor correlations show
  which descriptors track which attributes.

- **Designed** (``mode="designed"``) - *planned, not implemented yet*. You
  controlled the formulation, so each product is an experimental run and the
  covariates are the *design factors*. Because the factors were deliberately
  varied, the relate step will speak of *effects*: each attribute regressed on
  the factors, so a coefficient estimates how changing a factor changes the
  attribute. For now ``mode="designed"`` raises ``NotImplementedError``.

Keep the interpretation in mind: an observational analysis supports only "this
descriptor is associated with this attribute", whereas the future designed
analysis will support "increasing this factor raises this attribute".

A related but separate question does not need the covariate table at all: when
the products *are* the controlled treatments (for example five formulations, or
a formulation crossed with an aging condition) and you simply want to know which
treatments differ on each attribute, use the direct factorial-comparison API in
:func:`~process_improve.sensory.compare_products` (see
:ref:`comparing-designed-treatments` below). That path is implemented now; the
``mode="designed"`` relate switch above is the still-planned integration of the
same idea into the covariate-driven pipeline.

Step 0: get the data into long form
-----------------------------------

Panel data usually arrives wide (one column per attribute) rather than in the
long schema. :func:`~process_improve.sensory.reshape_to_long` turns a parsed
table into ``descriptive_long`` from an explicit column mapping, melting the
attribute columns when needed. It verifies round-trip invariants (the grand
mean, the mean per attribute, the mean per panelist, and the cell count are
identical before and after), so a reshape that loses a score fails
loudly. The check cannot see a wrong mapping, such as products read as
panelists, because both sides are read through the same mapping: look at the
panelists, products and attributes of the long table.

.. code-block:: python

   from process_improve.sensory import reshape_to_long

   # wide_table: rows are assessor x sample x replicate, one column per attribute.
   long_df, checks = reshape_to_long(
       wide_table,
       layout="wide_by_attribute",
       mapping={"panelist_id": "Assessor", "product": "Sample", "replicate": "Rep"},
   )
   assert checks["ok"]  # grand / per-attribute / per-panelist means preserved

Already-long data passes through with ``layout="long"`` and an ``attribute`` /
``score`` mapping. Means-only tables (no panelist column) are refused, since the
Mixed Assessor Model needs panelist-level scores.

Step 1: validate
----------------

:func:`~process_improve.sensory.validate_descriptive` coerces the inputs to the
schema and checks them: required columns and dtypes, the score range, panel
balance (the fraction of the full panelist x product x attribute x replicate
grid that is missing), label encoding, and mode-specific covariate checks. It
returns a result whose ``ok`` flag gates the rest of the pipeline.

.. code-block:: python

   import pandas as pd
   from process_improve.sensory import validate_descriptive, analyze_descriptive

   # panel: a DataFrame in the descriptive_long schema (loaded from your data).
   # descriptors: one row per product, with the measured (e.g. instrumental)
   # covariates for each product.
   descriptors = pd.DataFrame(
       {
           "product": ["A", "B", "C", "D"],
           "sodium": [0.2, 0.5, 0.8, 1.0],
           "fat": [3.1, 3.0, 2.9, 3.2],
       }
   )

   validated = validate_descriptive(
       panel, descriptors, mode="observational", score_min=0, score_max=10
   )
   print(validated.ok, validated.warnings)

Step 2 and 3: check the panel and relate
----------------------------------------

:func:`~process_improve.sensory.analyze_descriptive` runs the rest. It first
builds a per-panelist scorecard
(:func:`~process_improve.sensory.panel_scorecard`) rating each panelist on
discrimination (do they separate the products), agreement (do they rank
products like the rest of the panel), scale use, and drift across sessions. A
panelist is flagged when it is both an outlier and genuinely poor on agreement or
discrimination, or when its agreement is 0 or less and the panel has a consensus on
the products (a median agreement of 0.5 or more). Passing
``drop_panelists="auto"`` removes the flagged panelists before relating, so a noisy panelist does not contaminate the
product conclusions. A value that the panel cannot give is ``NaN``, and
``result.panel.notes`` says why.

Agreement is the correlation of a panelist's product means with those of the other
panelists, over all the attributes. Each attribute is centred first, so that it
measures the products and not the levels at which the attributes sit, which every
panelist reproduces. It is near 0 for a panelist who guesses. When the panel has no
consensus on the products, an agreement below 0 is not by itself a reason to flag a
panelist, and the notes say so.

Discrimination is the fraction of the variance of a panelist's scores that is between
products, adjusted for the degrees of freedom and averaged over the attributes. It averages 0
for panelists who cannot tell the products apart, whatever the number of products,
replicates and attributes, and is 1 for one who repeats every score exactly. With few
attributes and two replicates one value scatters widely, and about one guesser in eight
passes the flag level. It needs replicates: with one score for each product, the products cannot be told from the
noise.

Repeatability is the standard deviation of the scores that a panelist repeated, within
products, in the units of the scale: lower is better. ``result.panel.table`` holds it
pooled over the attributes, and ``result.panel.repeatability`` one value for each panelist
and attribute. Read it beside discrimination, which also depends on how far apart a
panelist puts the products: it tells a noisy panelist from a precise one. No panelist is
flagged for it.

Drift is the correlation of a panelist's mean score with the order of the sessions.
It needs three sessions or more, since two always lie on a line, and labels that give
an order: numbers, dates, an ordered categorical, or text that differs in one whole
number only, such as ``S1`` to ``S12``, or ``1.1`` to ``1.12``, where ``1.10`` follows
``1.9``. Labels that give one order as decimals and another as numbered parts, such as
``0.25``, ``0.5`` and ``0.75`` written as text, give no drift: pass them as numbers. A date written as one number with the day first, such as ``28012026``, cannot
be told from a number and is taken in the order of the numbers. On three sessions the
drift of a steady panelist is beyond 0.9 in size about 30% of the time, as any
correlation of three points is.

.. code-block:: python

   result = analyze_descriptive(validated, drop_panelists="auto")

   print(result.panel.flagged)  # panelists flagged as anomalous
   print(result.dropped)  # panelists actually removed

   # Observational relate: which descriptors are associated with which attributes.
   drivers = pd.DataFrame(result.relate["vip"])  # PLS descriptor importance
   assoc = pd.DataFrame(result.relate["associations"])  # attribute-descriptor links
   print(assoc[assoc["significant"]])

The observational relate output is:

- ``result.relate["vip"]`` ranks descriptors by their PLS variable-importance.
- ``result.relate["associations"]`` gives the per-(attribute, descriptor)
  correlation with a raw p-value, a Benjamini-Hochberg ``q_value`` across the
  whole family of tests, and a ``significant`` flag.
- ``result.relate["predictive_descriptors"]`` adds the out-of-sample evidence
  described in the next section.

The result also carries supporting context: ``result.product_means`` (each
product-by-attribute mean with a confidence interval over the panelists, each panelist
counted once, so a product is not marked down because a high scorer missed it) and ``result.pca`` (a PCA
sensory map of the products over the attributes, with each attribute centred
over the products first; the attributes are not scaled, so one in which the products
differ more weighs more).

The designed-mode relate (factor *effects* rather than associations) is planned;
``mode="designed"`` raises ``NotImplementedError`` for now.

Telling genuine drivers from proxies: the predictive descriptors
-----------------------------------------------------------------

The ``associations`` table reports *marginal* correlations: each
attribute-descriptor pair on its own. A pair can be significant for three
different reasons, which a marginal correlation cannot tell apart: the
descriptor genuinely drives the attribute; the descriptor only rides on a
genuine driver (a proxy); or the descriptor happens to line up with the
attribute in this particular set of products (a coincidence).
:func:`~process_improve.sensory.find_predictive_descriptors` adds out-of-sample
evidence to separate these:

- a per-attribute **cross-validated** :math:`Q^2` (leave-one-out): is the
  attribute predictable from the descriptor block at all, on products the model
  did not see? ``result.relate["predictive_descriptors"]["per_attribute"]`` reports
  ``q2_cv`` and a ``predictable`` flag. A coincidence does not predict held-out
  products, so its attribute often fails this gate.
- a **selectivity ratio** per descriptor, computed on the *target-projected*
  predictive direction (the single PLS component aligned with the attribute).
  The selectivity ratio is the fraction of a descriptor's variance that the
  predictive direction explains; unlike the marginal correlation it is judged
  *given the other descriptors*, so a descriptor that adds nothing beyond the
  real drivers scores low. Significance is assessed with a permutation test that
  controls for testing many descriptors at once (a max-statistic, or
  Westfall-Young, null), gated on the attribute being predictable.
  ``result.relate["predictive_descriptors"]["descriptors"]`` reports
  ``selectivity_ratio``, the raw permutation ``p_value``, the adjusted
  ``p_value_fwer`` and an ``is_predictive`` flag.

  .. important::

     That adjustment is **within an attribute, not across attributes**. The
     max-statistic null is rebuilt for each attribute over its own descriptors,
     so ``p_value_fwer`` controls the family-wise error rate for that
     attribute's descriptor family alone. On a panel of :math:`A` attributes at
     ``alpha``, roughly :math:`\alpha A` attributes are expected to throw up a
     spurious family by chance. Read one flagged descriptor on a wide panel with
     that in mind.
- a **collinear cluster id** per descriptor (``cluster_id``): descriptors whose
  absolute correlation exceeds a threshold are grouped. Two descriptors in the
  same cluster carry the same information, so they predict equally well and
  both are kept. This is the honest limit of an observational
  analysis: it can report that a group of descriptors is predictive, but it
  cannot say *which one* inside a collinear cluster is the cause. Separating
  them needs an external dataset that breaks the collinearity, a designed
  experiment, or mechanistic knowledge.

So the search demotes coincidences (they fail the gate or the
selectivity-ratio test) and groups proxies with their driver, but it does not,
and cannot, rank descriptors within a collinear cluster.

To screen a wide descriptor block *before* committing to this per-attribute
work, :func:`~process_improve.sensory.permutation_column_null` fits a single
multi-response PLS over the whole attribute block and returns one record per
descriptor, against a null of shuffled columns. It answers "which descriptors matter for
the panel as a whole"; use it to triage, and this function when the answer has
to name an attribute.

Under the hood, the two predictive-importance steps are the standalone
diagnostics :func:`~process_improve.multivariate.target_projection` and
:func:`~process_improve.multivariate.selectivity_ratio` (also available as PLS
methods). Target projection rotates the fitted PLS so that one component lies
along the regression vector :math:`b` for the chosen attribute: the weight is
:math:`w_{\text{TP}} = b / \lVert b \rVert` and the scores are
:math:`t_{\text{TP}} = X\, w_{\text{TP}}`. The selectivity ratio of descriptor
:math:`j` is the ratio of its explained to its residual sum of squares on that
single component,
:math:`\text{SR}_j = \text{SS}_{\text{explained},j} / \text{SS}_{\text{residual},j}`,
so it is large only for descriptors aligned with the predictive direction. A
missing descriptor value is skipped, as the PLS fit skips it, and each sum of
squares runs over the descriptor's observed values. A
descriptor that the single component reproduces exactly has no residual, and its
ratio is infinite (``inf``; the JSON tool output, which cannot carry infinity,
reports it as ``null``). Two
collinear descriptors carry near-identical selectivity ratios, which is why the
clustering step is needed alongside it.

.. rubric:: References

- Kvalheim, O. M. and Karstang, T. V. (1989). Interpretation of latent-variable
  regression models. *Chemometrics and Intelligent Laboratory Systems*, 7(1-2),
  39-51. (target projection)
- Rajalahti, T. et al. (2009). Biomarker discovery in mass spectral profiles by
  means of selectivity ratio plot. *Chemometrics and Intelligent Laboratory
  Systems*, 95(1), 35-48. (selectivity ratio)

Correcting the panel: the Mixed Assessor Model
----------------------------------------------

Panelists differ in how they use the scale: some compress it into a narrow
range, some expand it, some sit consistently high or low. The Mixed Assessor
Model (MAM) separates this *scale usage* from genuine *disagreement* about the
products. For each attribute it regresses every panelist's product scores on the
panel consensus; the slope is the panelist's scaling coefficient ``beta``:

- ``beta`` near 1: uses the scale like the panel;
- ``beta`` < 1: compresses; ``beta`` > 1: expands.

:func:`~process_improve.sensory.mixed_assessor_model` returns these coefficients
per panelist and attribute, plus two product-effect F-tests: the MAM one (using
the leftover disagreement as the error term) and the classical one (using the
raw interaction). Removing the scale-usage differences from the error makes the
MAM F-test more powerful when the panelists differ in scaling; when they do not,
it costs one degree of freedom for each panelist but one. The closed form needs every panelist to score every
product: for an attribute with a missing cell the F-tests are NaN, a
``RuntimeWarning`` names the panelists and products of the missing cells, and so
does the attribute's ``note`` column, which says why any F-test is NaN.

Instead of dropping a panelist who merely scales differently, you can *align*
the panel: :func:`~process_improve.sensory.align_scores` rescales every panelist
onto a common scale (a location lever removes their offset, a scale lever
divides by ``beta``), keeping their data while removing the scale-usage
artifact. ``analyze_descriptive`` exposes this through ``correction``:

.. code-block:: python

   from process_improve.sensory import mixed_assessor_model, align_scores

   mam = mixed_assessor_model(validated.normalized_df)
   print(mam.scaling.sort_values("beta").head())  # who compresses / expands
   print(mam.ftests)  # MAM vs classical F per attribute

   # Align all panelists onto a common scale, then relate to the product.
   result = analyze_descriptive(validated, correction="align")
   print(result.correction, result.mam.scaling.head())

Rescaling does not remove genuine disagreement, so a panelist who truly ranks
the products differently is better handled by dropping (``drop_panelists`` or
``correction="drop"``); align and drop can be combined.

The random-effects MAM
~~~~~~~~~~~~~~~~~~~~~~

:func:`~process_improve.sensory.mixed_assessor_model` works on replicate-averaged
cell means, which is exact for a balanced panel and one product factor. When the
products come from a design (TV sets by pictures, recipes by temperatures), or
the sessions themselves vary, use
:func:`~process_improve.sensory.mixed_assessor_model_reml`. It fits the model
the R package SensMixed fits, and reproduces SensMixed's results:

- **Fixed effects:** every product term (each factor and interaction), plus a
  ``scaling`` term that gives each panelist a slope on the consensus.
- **Random effects:** each product term crossed with the panelist, the replicate
  and both, then those three on their own.
- **Selection:** terms with zero variance are dropped. The rest are tested by
  likelihood ratio, and the least significant is eliminated while its p-value
  exceeds ``alpha_random``. The panelist and product-by-panelist terms are
  always kept.
- **Tests:** the final model's terms are tested in sequence, on Satterthwaite's
  degrees of freedom. Each product term is judged against the panelist
  variation the selection found for it. For example, a TV-set effect is tested
  against how much the panelists disagree about TV sets, not about pictures.

.. code-block:: python

   from process_improve.sensory import mixed_assessor_model_reml

   mam = mixed_assessor_model_reml(long_df, product_factors=("tv_set", "picture"))
   print(mam.anova)  # F-tests per attribute: tv_set, picture, tv_set:picture, scaling
   print(mam.random_effects.query("status != 'kept'"))  # what the selection removed
   print(mam.variance_components)  # how much each random term contributes
   print(mam.scaling)  # each panelist's beta

``replication`` names the replicate column (``"replicate"`` by default). A
replicate is taken to be a session the whole panel shares, so it gets random
effects of its own; pass ``replication=None`` to model the panelists only. For
a balanced panel and one product factor, the ``beta`` coefficients equal the
closed form's. With ``replication=None`` the product F-test does too, while the
panelist and the product-by-panelist variances are both estimated above zero. A
variance estimated as zero is pooled with the residual, and the product test then
has more degrees of freedom than the closed form's. With a replicate column, a
product-by-replicate term that the selection keeps also enters the error of the
product test, which the closed form does not have.

The fit is exact REML, in Python, with no R needed. The test suite checks it
against SensMixed 2.1 on the TVbo panel from the R package lmerTest: F, variance
components and ``beta`` agree to about 1e-6. SensMixed drops a term whose
variance its optimizer estimates within 1e-7 of zero, and where the optimizer
stops near zero differs from one attribute to the next. This implementation
lands exactly on zero, so the two can differ in which zero-variance terms they
list as dropped. That does not change the final model.

.. _comparing-designed-treatments:

Comparing designed treatments: ANOVA, Tukey HSD and Dunnett
-----------------------------------------------------------

When the products are controlled treatments rather than measured market samples
(five formulations, a formulation crossed with an aging condition, a process
setting), and the same panelists score every treatment, the design is a
**randomized complete block** with panelist as the block. The question is which
treatments differ, and by how much, on each attribute.
:func:`~process_improve.sensory.compare_products` answers it with a per-attribute
factorial ANOVA followed by the matching post-hoc multiple comparisons; the
pieces are also usable on their own
(:func:`~process_improve.sensory.factorial_anova`,
:func:`~process_improve.sensory.tukey_hsd`,
:func:`~process_improve.sensory.dunnett_vs_control`).

Per attribute the model is a Type III factorial ANOVA

.. math::

   \text{score} \sim C(\text{factor}_1) \times C(\text{factor}_2) \times \dots + C(\text{block})

Type III sums of squares keep the effects correct when the grid is unbalanced (a
panelist who skipped a sample, a missing cell), and the interaction terms test
whether one factor's effect depends on another, for example whether aging shifts
some formulations more than others.

Each effect is tested against **how much the panelists disagree on it**: the
formulations against the formulation-by-panelist interaction, the conditions against
the condition-by-panelist interaction. The panelists stand for the people who could
have scored, so a difference between products counts when it is large beside the
differences between people about it. This is the classical test of sensory analysis, and the one that
:func:`~process_improve.sensory.mixed_assessor_model` reports as
``p_product_classical``. Repeated scores are averaged first. They show how well a
panelist repeats, and are no more panelists: a test against the repeats calls
identical products different far more often than it states, in 1 panel of 3 for
8 panelists who disagree and score 4 products 3 times. The ``error`` column names the
row that each test is made against.

The row of a factor is its main effect: its levels are compared on their averages
over the levels of the other factors, with an interaction in the model or without
one. When a combination of the levels has no score at all, the main effects it touches have
no single value: those rows are ``NaN``, with the reason in the ``note`` column, and
``interactions=False`` can still test them. The interaction is tested on the degrees of
freedom that are left, and its ``note`` says how many.

When scores are missing, each row is also adjusted for the panelists' disagreement on the
other factors. Where the design leaves an effect no disagreement of its own, as in a
Latin square, its error is all the disagreements pooled, and ``error`` says so.

.. code-block:: python

   from process_improve.sensory import compare_products

   # panel: descriptive_long, with extra factor columns "formulation" and "condition".
   result = compare_products(
       panel,
       factors=["formulation", "condition"],
       block="panelist_id",
       within="condition",  # run the post-hoc tests within each condition (simple effects)
       control="Control",  # the reference level for Dunnett
   )

   result.anova  # Type III ANOVA table, one row per (attribute, source)
   result.tukey  # all-pairwise Tukey HSD contrasts
   result.dunnett  # each formulation vs the Control
   result.letters  # compact-letter display: shared letter => not separable
   result.means  # per-level mean with a confidence interval, and the adjusted mean

Set ``within="condition"`` to run the post-hoc tests as *simple effects*
separately within each aging condition, which is the right follow-up once the
``formulation`` x ``condition`` interaction is significant; leave it ``None`` to
compare the primary factor on averages over the levels of the others.

Two post-hoc procedures, two questions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both procedures control the family-wise error rate (the chance of *any* false
claim across the whole family of comparisons), but over different families:

- **Tukey HSD** compares **every pair** of treatments. Its critical difference
  uses the studentized-range distribution :math:`q` and the error of the factor in the
  analysis of variance, the mean square :math:`\text{MSE}` of the panelists'
  disagreement on the treatments:

  .. math::

     |\bar{y}_i - \bar{y}_j| \;>\; q_{\alpha,\,g,\,\nu}\,\sqrt{\text{MSE}/n}

  where :math:`g` is the number of treatments, :math:`n` the number of scores behind each
  mean and :math:`\nu` the error degrees of freedom. The compact-letter display in ``result.letters`` summarizes it:
  treatments that share a letter are not separable, or could not be compared: see
  the ``NaN`` rows of ``result.tukey``.

  The means :math:`\bar{y}` are adjusted for the panelists, as the error is: each
  panelist counts once in every mean. With a complete panel they are the plain
  means, and the rule above is exact. When a panelist missed a treatment, the
  adjusted means and their standard errors come from the fitted model, so that a
  treatment is not marked down because the panelists who score high did not score
  it. ``result.means`` lists both, as ``mean`` and ``adjusted_mean``. Two treatments
  that were scored by separate groups of panelists cannot be compared, and their row
  is ``NaN``. When no panelist scored two of the treatments, the attribute has no row, and
  a warning names it.

- **Dunnett** compares **each treatment to one control**. Because those
  comparisons all share the control mean they are correlated, so the critical
  value comes from the multivariate-*t* distribution rather than the studentized
  range. Guarding fewer comparisons makes Dunnett more
  powerful than Tukey for the treatment-vs-control question, but it cannot compare
  two treatments to each other. It compares the means that Tukey compares, on the same
  error.

A rule of thumb: use **Dunnett** when there is a genuine reference you are
benchmarking against (a Control formulation, or REF for the aging axis), and
**Tukey** when the treatments are peers and you want the full pairwise map.
Running both is common; report them as answering different questions.

Worked numbers
~~~~~~~~~~~~~~~

Take one attribute scored by five formulations, seven panelists each, with an
error mean square of :math:`\text{MSE}=1.0` on :math:`\nu=30` degrees of freedom.
The level means are:

=========  =======  ====  ====  ====  ====
Statistic  Control  T1    T2    T3    T4
=========  =======  ====  ====  ====  ====
mean       3.0      3.3   3.5   4.5   6.2
=========  =======  ====  ====  ====  ====

The standard error of a group mean is :math:`\sqrt{\text{MSE}/n}=\sqrt{1/7}=0.378`
and of a difference is :math:`\sqrt{2\,\text{MSE}/n}=0.535`.

*Tukey.* With :math:`q_{0.05,\,5,\,30}=4.102`, the critical difference is
:math:`4.102 \times 0.378 = 1.55`. Only the gaps involving T4 exceed it, so the
letter display is T4 = ``a`` and Control, T1, T2, T3 = ``b``.

*Dunnett.* The two-sided critical value for four treatments versus one control at
:math:`\nu=30` is about :math:`2.58`, giving a critical difference of
:math:`2.58 \times 0.535 = 1.38`.

The two cutoffs disagree on exactly one comparison:

===============  ==========  =====================  ========================
Comparison       Difference  Tukey (cutoff 1.55)    Dunnett (cutoff 1.38)
===============  ==========  =====================  ========================
T1 - Control     0.30        not significant        not significant
T2 - Control     0.50        not significant        not significant
T3 - Control     1.50        not significant        significant (p=0.03)
T4 - Control     3.20        significant            significant
===============  ==========  =====================  ========================

T3 sits 1.50 above the Control. Tukey, which must protect all ten pairwise
comparisons, raises its bar to 1.55 and calls it non-significant; Dunnett, which
protects only the four treatment-vs-control comparisons, has a lower bar (1.38)
and flags it. Same data, both correct: the procedures answer different questions
with correctly calibrated thresholds.

.. rubric:: Post-hoc references

- Tukey, J. W. (1949). Comparing individual means in the analysis of variance.
  *Biometrics*, 5(2), 99-114.
- Dunnett, C. W. (1955). A multiple comparison procedure for comparing several
  treatments with a control. *Journal of the American Statistical Association*,
  50(272), 1096-1121.
- Piepho, H.-P. (2004). An algorithm for a letter-based representation of
  all-pairwise comparisons. *Journal of Computational and Graphical Statistics*,
  13(2), 456-466.

Worked example
--------------

This example runs the whole pipeline on a small synthetic panel. Ten assessors
(J01-J10) scored eighteen products (Product A-R) on nine attributes (Aroma
intensity, Sweetness, Sourness, Bitterness, Firmness, Juiciness, Colour
intensity, Aftertaste, Liking), as integers on a 0-10 scale. The scores came out
of the scoring software in the wide layout, with an extra ``site`` column we do
not need and a few missing cells. We also have instrumental measurements per
product, in realistic physical units, split on purpose into three kinds:

- genuine mechanistic correlates: ``brix`` for sweetness, ``titratable_acidity``
  for sourness, ``polyphenols`` for bitterness, ``aroma_oav`` for aroma,
  ``viscosity`` for firmness;
- proxies that ride on a genuine driver: ``refractive_index`` and
  ``specific_gravity`` rise with dissolved sugar (``brix``); ``conductivity``
  rides on the acid ions; ``total_dissolved_solids`` is an aggregate; ``price``
  tracks Liking through the sample frame;
- unrelated measurement-condition nuisances with no causal link to any
  attribute: ``serving_temperature``, ``headspace_volume``, ``sample_mass`` and
  ``lab_humidity``.

Three assessors were constructed to misbehave: J07 scores at random, J03 rates
everything high, and J09 uses only the middle of the scale.

**Step 1, reshape.** The export is wide, so melt the attribute columns to the
long schema and ignore ``site``. The round-trip check confirms the grand,
per-attribute, and per-assessor means are unchanged.

.. code-block:: python

   from process_improve.sensory import (
       reshape_to_long,
       validate_descriptive,
       panel_scorecard,
       mixed_assessor_model,
       analyze_descriptive,
   )

   long_df, checks = reshape_to_long(
       wide_table,
       layout="wide_by_attribute",
       mapping={"panelist_id": "Assessor", "product": "Product", "ignore": ["site"]},
   )
   assert checks["ok"]

**Step 2, validate.**

.. code-block:: python

   validated = validate_descriptive(long_df, covariates, mode="observational")

Any out-of-range or missing-cell issues are surfaced as warnings.

**Step 3, check the panel.** The scorecard flags J07 (low agreement with the
panel: its random scores do not track the consensus). The Mixed Assessor Model
reports each assessor's scaling
coefficient ``beta``: about 1 for most, well below 1 for the compressor J09, and
a large offset for the high rater J03. Once the random assessor is removed, the
leftover assessor-by-product interaction is mostly scale usage, so the MAM
product F-test exceeds the classical one (the disagreement error term shrinks).

.. code-block:: python

   card = panel_scorecard(long_df)
   print(card.flagged)  # ['J07']
   mam = mixed_assessor_model(long_df)
   print(mam.scaling.sort_values("beta").head())

**Step 4, correct and relate.** Align all assessors onto a common scale (J03 is
brought down, J09's range is stretched), then relate the attributes to the
measurements.

.. code-block:: python

   result = analyze_descriptive(validated, correction="align")
   import pandas as pd

   assoc = pd.DataFrame(result.relate["associations"])
   print(assoc[assoc["significant"]])

The marginal test flags sixteen pairs. The genuine correlates are there
(``brix`` with Sweetness, ``titratable_acidity`` with Sourness, ``price`` with
Liking), but so are the proxies (``refractive_index`` and ``specific_gravity``
with Sweetness, which ride on ``brix``) and even a coincidence: ``lab_humidity``
correlates with Liking (r about -0.67) purely by chance in these eighteen
products. A within-sample correlation on its own cannot tell these three cases
apart.

**Step 5, find the predictive descriptors.** This adds the out-of-sample
evidence.

.. code-block:: python

   disc = result.relate["predictive_descriptors"]
   gate = pd.DataFrame(disc["per_attribute"])  # cross-validated Q-squared per attribute
   drivers = pd.DataFrame(disc["descriptors"])  # selectivity ratio, q-value, cluster id
   print(drivers[drivers["is_predictive"]])

It narrows the sixteen marginal hits to twelve:

- The cross-validated :math:`Q^2` gate keeps Sweetness (``q2_cv`` about 0.95) and
  Liking (about 0.94) but rejects Juiciness, Colour intensity and Aftertaste,
  for which no covariate predicts held-out products.
- ``lab_humidity`` is demoted: although it correlates with Liking in-sample, it
  carries no predictive selectivity, so the permutation test does not keep it,
  while the genuine ``brix`` and ``price`` for Liking remain significant. This is
  the coincidence caught: the panel is simulated, so it is known to be one. On a
  real panel a demoted descriptor is only not shown to be predictive, because with
  few products a real driver is missed as easily.
- ``brix``, ``refractive_index`` and ``specific_gravity`` all stay significant
  for Sweetness and share one ``cluster_id``. They are reported as a
  single inseparable group: from these data you cannot say which of the three is
  the cause, because each carries the same information.

This is the trap, stated precisely: a within-sample correlation is not a
transferable, causal link. Cross-validation demotes coincidences, and the
selectivity ratio plus clustering groups proxies with their driver, but ranking
descriptors *within* a collinear cluster needs evidence this single panel cannot
supply: an external dataset that breaks the collinearity, a designed experiment,
or mechanistic knowledge.

The full runnable scenario is in the test suite
(``tests/test_sensory_end_to_end.py``).

Using the tools from an agent
-----------------------------

The steps are exposed as agent-callable tools (see
:func:`process_improve.sensory.tools.get_sensory_tool_specs`), taking the panel
and covariate tables as lists of row-records and returning JSON:

- ``sensory_reshape_to_long`` - reshape a parsed wide/long table into the
  ``descriptive_long`` schema with round-trip checks.
- ``sensory_validate_descriptive`` - validate the inputs.
- ``sensory_panel_check`` - panel quality from the panel alone (no covariates):
  the scorecard with flags, the MAM scaling coefficients and F-tests, and,
  with ``align=true``, the rescaled panel.
- ``sensory_analyze_descriptive`` - the full pipeline, with a ``correction``
  option (``"none"`` / ``"align"`` / ``"drop"``), the MAM results, and (unless
  ``find_predictive`` is set false) the predictive descriptors in its output.

The analyze tool validates first and refuses to run if validation fails, so an
agent cannot skip the gate.
