"""(c) Kevin Dunn. MIT License.

Analysis recipes for the descriptive sensory pipeline.

Each recipe is a guided, multi-step workflow the agent follows, chaining the
sensory tools (``sensory_reshape_to_long``, ``sensory_validate_descriptive``,
``sensory_panel_check``, ``sensory_analyze_descriptive``) in the right order.
The recipes are registered into the package-wide catalog on import; see
:mod:`process_improve.recipes` for the framework and the general
``select_analysis_recipe`` tool.
"""

from __future__ import annotations

from process_improve.recipes import AnalysisRecipe, RecipeStep, register_recipe

_DOMAIN = "sensory"


_INTAKE = AnalysisRecipe(
    key="sensory_intake",
    title="Sensory data intake: organize and check a panel file",
    summary=(
        "Take a freshly received descriptive-panel spreadsheet from raw rows to a validated, canonical "
        "long table ready for analysis. Resolve the layout and column roles, reshape to the "
        "descriptive_long schema with round-trip checks, then validate the schema, score range and panel "
        "balance. Use this whenever new panel data arrives and needs organizing and checking."
    ),
    domain=_DOMAIN,
    cue_phrases=[
        "panel file",
        "panel data",
        "load panel",
        "import panel",
        "ingest",
        "raw panel",
        "new sensory data",
        "received data",
        "got a spreadsheet",
        "wide panel",
        "reshape",
        "organise the data",
        "organize the data",
        "tidy the data",
        "check the data",
        "clean the file",
        "descriptive panel",
    ],
    inputs_needed=[
        (
            "the parsed spreadsheet as rows (the front end or a code sandbox reads the file first; these "
            "recipes do not read files themselves)"
        ),
        "which columns hold the panelist, product, attribute, replicate, session and score",
        "the layout: one column per attribute, one column per product, or already one row per score",
        "the valid score range if known (for example 0 to 10)",
    ],
    stages=[
        RecipeStep(
            order=1,
            directive=(
                "Inspect the parsed rows (header names and a few sample rows) to decide the layout and the "
                "column roles. Choose 'wide_by_attribute' (one column per attribute), 'wide_by_product' "
                "(one column per product plus an attribute-label column), or 'long' (already one row per "
                "score). Note any nuisance columns (a site or batch code) to ignore."
            ),
        ),
        RecipeStep(
            order=2,
            directive=(
                "Reshape to the canonical descriptive_long schema with sensory_reshape_to_long, passing the "
                "explicit column mapping and any nuisance columns to ignore. Confirm checks.ok is true (the "
                "grand, per-attribute and per-panelist means and the cell count are preserved): the reshape kept "
                "every score. It does not show that the mapping is right, because swapped roles, such as "
                "products read as panelists, pass it too. List the panelists, products and attributes found in "
                "the long table and confirm them with the user before proceeding. If the tool returns an error, "
                "fix what it names and rerun."
            ),
            tools=["sensory_reshape_to_long"],
            arg_hints={
                "layout": "<one of long / wide_by_attribute / wide_by_product>",
                "panelist_id": "<panelist column name>",
                "product": "<product column name, for long / wide_by_attribute>",
                "ignore": "<list of nuisance columns to drop, if any>",
            },
        ),
        RecipeStep(
            order=3,
            directive=(
                "Validate the reshaped table (and the product-covariate table if one was supplied) with "
                "sensory_validate_descriptive. Read ok, warnings, errors, stats and content_hash. Stop and "
                "report the errors if ok is false; warnings (such as panel-imbalance notes) can be carried "
                "forward."
            ),
            tools=["sensory_validate_descriptive"],
            arg_hints={
                "mode": "observational",
                "score_min": "<lower score bound if known>",
                "score_max": "<upper score bound if known>",
            },
        ),
        RecipeStep(
            order=4,
            directive=(
                "Summarize for the user: counts of panelists, products, attributes and replicates, the "
                "score range, any balance warnings, and the content hash that identifies this dataset. The "
                "validated canonical descriptive_long table is the artifact the panel-processing recipe "
                "consumes next."
            ),
        ),
    ],
)


_PANEL_PROCESSING = AnalysisRecipe(
    key="sensory_panel_processing",
    title="Panel consistency and scale-use correction",
    summary=(
        "Check whether the panel is consistent and how each assessor uses the scale, explain the findings "
        "in plain language, and produce a corrected canonical table ready for relating to covariates. "
        "Covers the per-panelist scorecard, the Mixed Assessor Model scaling coefficient (beta), and "
        "rescaling the panel onto a common scale. Use this after intake and before relating."
    ),
    domain=_DOMAIN,
    cue_phrases=[
        "panel consistency",
        "panel performance",
        "panel check",
        "panelist",
        "assessor",
        "consistent",
        "agreement",
        "scale usage",
        "scale use",
        "using the scale",
        "beta",
        "scaling coefficient",
        "harmonise the panel",
        "harmonize the panel",
        "align the panel",
        "correct the panel",
        "process the panel",
        "ready for analysis",
    ],
    inputs_needed=[
        "a validated canonical descriptive_long table (from the intake recipe)",
        "a decision on whether to rescale every panelist, drop anomalous panelists, or both",
    ],
    stages=[
        RecipeStep(
            order=1,
            directive=(
                "Run sensory_panel_check on the validated panel (no covariates are needed). Read the "
                "scorecard (discrimination, agreement, scale_shift, scale_spread, drift, repeatability), the flagged "
                "panelists and their reasons, and the Mixed Assessor Model results: each panelist's scaling "
                "coefficient beta per attribute, and the MAM versus classical product-effect F-tests. Read "
                "scorecard_notes as well: a null discrimination (no replicates, for example) or drift (fewer "
                "than three sessions, for example) has its reason there, and is not a good or a bad result."
            ),
            tools=["sensory_panel_check"],
        ),
        RecipeStep(
            order=2,
            directive=(
                "Interpret the numbers for a non-statistician. beta near 1 means the panelist uses the scale "
                "like the rest of the panel; beta below 1 means they compress it (scores bunched together); "
                "beta above 1 means they stretch it. A large offset means they sit consistently high or low. "
                "Low agreement means their ranking of the products does not track the panel, which is "
                "genuine disagreement rather than a scale habit. A panelist is flagged when it is both an "
                "outlier and genuinely poor on agreement or discrimination. An agreement at or below 0 is a "
                "reason on its own when the panel has a consensus on the products; scorecard_notes says when it "
                "has none. A MAM product F larger than the classical one is not evidence of scale-use "
                "differences: it is larger in almost half of the panels where nobody scales differently. Test the "
                "differences themselves, per attribute, with F = df_product * f_product_mam / f_product_classical "
                "- (df_product - 1), on (number of panelists - 1) and df_disagreement degrees of freedom. Say that "
                "the panelists use the scale differently only where that F is significant, and add that a panelist "
                "whose replicates scatter much more than the others' can make it significant too."
            ),
        ),
        RecipeStep(
            order=3,
            directive=(
                "Decide the correction and produce the corrected canonical table. Call sensory_panel_check "
                "with align=true to rescale every panelist onto a common scale (a location lever removes "
                "their offset, a scale lever divides by beta); the returned aligned_panel is the new "
                "canonical descriptive_long table, with scale-use artifacts removed but genuine "
                "disagreement preserved. A panelist who truly disagrees (low agreement, not just scaling) is "
                "better dropped than rescaled; aligning and dropping can be combined."
            ),
            tools=["sensory_panel_check"],
            arg_hints={"align": "true", "align_method": "both"},
        ),
        RecipeStep(
            order=4,
            directive=(
                "Hand off: the corrected canonical descriptive_long table (aligned, with any genuine "
                "disagreers earmarked for dropping) plus the recorded correction decision are the inputs to "
                "the relate-to-covariates recipe. Report what was changed and why, in plain language."
            ),
        ),
    ],
)


_RELATE_COVARIATES = AnalysisRecipe(
    key="sensory_relate_covariates",
    title="Relate panel attributes to product covariates",
    summary=(
        "Relate each sensory attribute to measured product covariates and find the groups of descriptors that "
        "predict it on products left out of the fit. Runs PLS plus per-pair correlations and the per-attribute "
        "predictive-descriptor search (out-of-sample Q-squared gate, selectivity ratio, collinear "
        "clustering), then says what one observational panel can and cannot show about each descriptor. "
        "Use this after the panel has been processed."
    ),
    domain=_DOMAIN,
    cue_phrases=[
        "relate to",
        "relate the",
        "relate attributes",
        "covariate",
        "what drives",
        "drivers of",
        "which measurements",
        "instrumental",
        "descriptors",
        "chemistry",
        "correlate attributes",
        "predict liking",
        "explain sweetness",
        "link sensory",
        "selectivity",
        "confound",
        "spurious",
        "causal",
        "root cause",
    ],
    inputs_needed=[
        "the corrected canonical panel from the panel-processing recipe",
        "a product-covariate table: one row per product with the measured numeric descriptors",
        "mode is observational (designed / DoE relate is not implemented yet)",
    ],
    stages=[
        RecipeStep(
            order=1,
            directive=(
                "Assemble the product-covariate table: one row per product, numeric descriptors only (drop "
                "id and non-numeric columns). Confirm every product in the panel has covariates."
            ),
        ),
        RecipeStep(
            order=2,
            directive=(
                "Run sensory_analyze_descriptive on the corrected panel and the covariate table. Set "
                "correction to what was already applied in the processing recipe (use 'none' if the panel "
                "is already aligned) and drop the genuine disagreers identified there. This one call "
                "validates, relates the attributes to the descriptors with PLS and per-pair correlations, "
                "and finds the predictive descriptors per attribute."
            ),
            tools=["sensory_analyze_descriptive"],
            arg_hints={
                "mode": "observational",
                "correction": "<none if already aligned, else align>",
                "drop_flagged": "<true to drop the flagged disagreers>",
            },
        ),
        RecipeStep(
            order=3,
            directive=(
                "Read the marginal associations in relate.associations: each (attribute, descriptor) "
                "correlation with a Benjamini-Hochberg q_value and a significant flag. These flag every "
                "descriptor that correlates in this sample; a driver, a proxy for one and a coincidence look "
                "alike here."
            ),
        ),
        RecipeStep(
            order=4,
            directive=(
                "Read relate.predictive_descriptors: per_attribute gives the cross-validated q2_cv and a "
                "predictable flag; descriptors gives, per (attribute, descriptor), the "
                "selectivity_ratio, a raw permutation p_value, a family-wise-error-adjusted "
                "p_value_fwer, an is_predictive flag, and a cluster_id. The p_value_fwer correction "
                "is within an attribute, not across attributes."
            ),
        ),
        RecipeStep(
            order=5,
            directive=(
                "Interpret for a non-statistician. An association that is is_predictive (the attribute is "
                "predictable for products left out of the fit, and the descriptor is selectivity-significant) "
                "predicts the attribute among these products; whether it does for other products takes new "
                "products to show. An association that the marginal test flags but this step does not is not "
                "shown to be predictive. That is not evidence of a coincidence: with few products a real "
                "driver is easily missed. Descriptors that share a cluster_id carry nearly the same "
                "information and cannot be told apart, so a significant one may be a proxy for another."
            ),
        ),
        RecipeStep(
            order=6,
            directive=(
                "State the limit plainly. From one observational panel you cannot prove causation or rank "
                "descriptors within a collinear cluster; separating a genuine driver from a collinear proxy "
                "needs an external dataset that breaks the collinearity, a designed experiment, or "
                "mechanistic knowledge. Report the descriptors grouped by cluster, and give each one of three "
                "results: 'predictive (with its cluster)', 'associated, not shown to be predictive', or 'no "
                "association found'. Do not call a descriptor a genuine driver, a proxy or a coincidence."
            ),
        ),
    ],
)


_VISUALISATION = AnalysisRecipe(
    key="sensory_visualisation",
    title="Sensory visualization (planned)",
    summary=(
        "A planned workflow to turn relate and predictive-descriptor output into sensory maps, driver biplots and "
        "small-multiple panels. Not yet available; this entry advertises the workflow so the agent can tell "
        "the user it is coming rather than improvising plots."
    ),
    domain=_DOMAIN,
    cue_phrases=[
        "visualise sensory",
        "visualize sensory",
        "sensory map",
        "perceptual map",
        "biplot",
        "loadings plot",
        "spider plot",
        "plot the drivers",
        "chart the panel",
    ],
    inputs_needed=[
        "not yet available - this visualization workflow is planned for a later release",
    ],
    stages=[],
    status="planned",
)


#: The analysis recipes this subpackage registers.
#:
#: :meta hide-value:
SENSORY_RECIPES: list[AnalysisRecipe] = [
    _INTAKE,
    _PANEL_PROCESSING,
    _RELATE_COVARIATES,
    _VISUALISATION,
]

for _recipe in SENSORY_RECIPES:
    register_recipe(_recipe)


__all__ = ["SENSORY_RECIPES"]
