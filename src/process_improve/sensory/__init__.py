"""(c) Kevin Dunn, 2010-2026. MIT License.

Descriptive panel-data analysis.

This subpackage provides a small, generic pipeline for descriptive panel
data: validate the data, identify and (optionally) correct panel anomalies,
and relate the panel attributes back to the product. For now the product is
described by **observational** descriptors (measured covariates of products
whose formulation is unknown), and the relationship is analyzed by PLS as
association rather than causation. A **designed** mode (controlled experimental
runs, analyzed as factor effects) is stubbed and planned for a later release.

The public entry points are :func:`validate_descriptive` and
:func:`analyze_descriptive`. Agent-callable wrappers live in
``process_improve.sensory.tools``.

Best-worst (MaxDiff) studies are apart from that pipeline: :func:`maxdiff_design`
makes the sets and :func:`maxdiff_analysis` scores the items. So are choice
experiments: :func:`choice_design` makes the choice sets and
:func:`choice_analysis` estimates the part-worths, one set for all respondents;
:func:`choice_mixed_logit` estimates how they differ, and each respondent's own, and
:func:`choice_latent_class` finds segments of respondents with part-worths of their own.
"""

from process_improve.sensory._conditional_logit import NoFiniteEstimateError
from process_improve.sensory.analysis import (
    AnalysisResult,
    aggregate_to_product,
    analyze_descriptive,
    find_predictive_descriptors,
    permutation_column_null,
    product_means,
    relate_designed,
    relate_observational,
)
from process_improve.sensory.choice import choice_analysis, choice_d_error, choice_design
from process_improve.sensory.designed import (
    ComparisonResult,
    compare_products,
    dunnett_vs_control,
    factorial_anova,
    tukey_hsd,
)
from process_improve.sensory.diagnostics import (
    assessor_variance_equality,
    boundary_occupancy,
    detection_rate,
)
from process_improve.sensory.ingest import reshape_to_long
from process_improve.sensory.latent_class import choice_latent_class
from process_improve.sensory.mam import (
    MAMRemlResult,
    MAMResult,
    align_scores,
    mixed_assessor_model,
    mixed_assessor_model_reml,
)
from process_improve.sensory.maxdiff import maxdiff_analysis, maxdiff_counts, maxdiff_design
from process_improve.sensory.mixed_logit import choice_mixed_logit
from process_improve.sensory.panel import PanelScorecard, apply_correction, panel_scorecard
from process_improve.sensory.recipes import SENSORY_RECIPES
from process_improve.sensory.validation import (
    DESCRIPTIVE_LONG_COLUMNS,
    ValidationResult,
    validate_descriptive,
)

__all__ = [
    "DESCRIPTIVE_LONG_COLUMNS",
    "SENSORY_RECIPES",
    "AnalysisResult",
    "ComparisonResult",
    "MAMRemlResult",
    "MAMResult",
    "NoFiniteEstimateError",
    "PanelScorecard",
    "ValidationResult",
    "aggregate_to_product",
    "align_scores",
    "analyze_descriptive",
    "apply_correction",
    "assessor_variance_equality",
    "boundary_occupancy",
    "choice_analysis",
    "choice_d_error",
    "choice_design",
    "choice_latent_class",
    "choice_mixed_logit",
    "compare_products",
    "detection_rate",
    "dunnett_vs_control",
    "factorial_anova",
    "find_predictive_descriptors",
    "maxdiff_analysis",
    "maxdiff_counts",
    "maxdiff_design",
    "mixed_assessor_model",
    "mixed_assessor_model_reml",
    "panel_scorecard",
    "permutation_column_null",
    "product_means",
    "relate_designed",
    "relate_observational",
    "reshape_to_long",
    "tukey_hsd",
    "validate_descriptive",
]
