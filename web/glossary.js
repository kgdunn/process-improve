// What the page's words mean, each said once: the definition a dotted word opens (terms.js). The
// definitions follow the book, Process Improvement using Data, in its own words where it has them.
// A definition that depends on the study, such as a design's or a comparison measure's, is given
// with its word where the page draws it.

export const GLOSSARY = {
  // The brief
  response: "The result of each run, which you measure, such as a yield, a strength or a time.",
  "result-kind":
    "Pass or fail is how many of a run's units pass, such as 18 of 20. A count is a whole number, such as defects. " +
    "Learn fits both by a generalized linear model, which keeps predictions in range.",
  typical: "Where the response sits now, at the usual settings. Practice results are simulated around it.",
  noise:
    "How much the response varies when one run is repeated at the same settings: the standard deviation of those " +
    "repeats.",
  change:
    "The smallest difference in the response, from a factor's low setting to its high one, that matters to you. " +
    "Each design's power is its chance of finding a change this size.",
  factor:
    "Something you can change to influence the response, set differently from run to run, such as a temperature, " +
    "a speed or a supplier.",
  categorical:
    "A factor with labels rather than numbers, such as supplier A or B: two to eight levels, in your order. " +
    "Two-level designs take two, coded -1 and +1; full factorials, Taguchi arrays and D-, I- and A-optimal designs " +
    "take more.",
  limit:
    "Some combinations of settings are unsafe, infeasible or not of interest. A limit rules them out: an " +
    "inequality in the factors' own units, such as T + 25*P <= 250, which every run must meet.",
  "main-effect":
    "How much the response changes, on average over the other factors, when one factor goes from its low setting " +
    "to its high one.",
  interaction: "Two factors interact when the effect of one depends on the level of the other.",
  square:
    "A factor's squared, or quadratic, term: it lets the factor's effect curve, so the best setting can lie " +
    "inside its range rather than at one end.",
  quadratic:
    "The intercept, the main effects, every two-factor interaction and every square: the full second-order model, " +
    "which can place a maximum, a minimum or a saddle inside the region.",
  coefficient:
    "The change in the response for a one-unit change in a term's coded value, the other terms held constant. " +
    "The intercept is the response predicted at the center of every range.",

  // The design
  "center-points":
    "Runs with every factor at the middle of its range. Repeated, they estimate the run-to-run noise, and they " +
    "test whether the response curves.",
  axial:
    "Runs that move one factor at a time away from the center along its own axis, the others at their middles: " +
    "they let a central composite design estimate the squares.",
  foldover:
    "A second set of runs, each a run of the first with every setting switched to its other end. With the first " +
    "set, it keeps every main effect clear of the two-factor interactions.",
  resolution:
    "How clearly a fractional factorial separates its effects. At III, main effects are aliased with two-factor " +
    "interactions; at IV, two-factor interactions with each other; at V, only with three-factor ones.",
  replicates:
    "Each run but the center runs is made this many times, each a whole new run, set up, made and measured, so " +
    "the noise can be estimated from the repeats.",
  blocks:
    "Groups of runs that share conditions the study does not control, such as one day or one batch of raw " +
    "material: a shift between groups is taken up by a block effect, not a factor's. 1 for none.",
  aliasing:
    "Two terms are aliased, or confounded, when the design changes them together, so their effects cannot be " +
    "told apart: what is estimated is one plus or minus the other, or a fraction of it where they move together in part.",
  "lattice-degree":
    "A simplex lattice of degree m gives each component a proportion of 0, 1/m, 2/m and so on up to 1: degree 1 " +
    "is the pure components, and degree 2 adds every 50:50 blend of two.",

  // The runs
  "std-order":
    "The run's place in the order the design is listed in before it is randomized; for a two-level factorial, " +
    "the standard (Yates) order.",
  "run-order":
    "The order to make the runs in, chosen at random, so that disturbances you cannot measure show up as noise " +
    "rather than biasing a factor's effect.",
  "whole-plot":
    "Runs made one after another at one setting of the factors that are hard to change, or very hard to change where a " +
    "design has both. Set them afresh for each whole plot, even to the same values.",
  "sub-plot":
    "A group of runs inside a whole plot, made at one setting of the factors that are hard to change, while " +
    "those that are very hard to change keep the whole plot's setting.",
  "plot-row":
    "A group of runs made at one setting of the factors that are very hard to change. In a strip-plot design, " +
    "each plot row crosses every plot column.",
  "plot-column":
    "A group of runs made at one setting of the factors that are hard to change, across the plot rows: a later " +
    "stage that treats runs of several plot rows at once.",
  "tested-against":
    "The spread a term's F test is judged against: the spread between plots, for a factor set once for each " +
    "plot, or between the runs inside a plot, for the others.",
  "hard-to-change":
    "A factor you cannot set afresh for every run, such as an oven's temperature. Ticked, the design sets it " +
    "once for a group of runs, called a whole plot, and its effect is then known less well than the others'.",
  "true-process":
    "The process the practice results are simulated from. Its coefficients are known, so the analysis can be " +
    "checked against them.",

  // The analysis
  coded:
    "Each factor centered and scaled, as its setting less the center, over half its range: it runs from -1 at " +
    "its low setting to +1 at its high one.",
  "model-terms":
    "Press a term to put it in the model or to take it out: ticked terms are fitted, and the intercept always is. " +
    "Terms the design cannot tell apart are listed as one: their sum or their difference is estimated.",
  "std-error": "How precisely the coefficient is estimated: the standard deviation of its estimate.",
  interval:
    "The estimate plus or minus t standard errors, a range that holds the true coefficient as often as the study's " +
    "confidence level says. At 95%, t is near 2 with many runs to spare, 2.6 with five, 4.3 with two.",
  "p-value":
    "The probability of an estimate at least this far from zero if the true coefficient were zero. A small value " +
    "is evidence that it is not.",
  "true-value":
    "What the coefficient estimates for the process the results were simulated from: the estimate the same fit " +
    "gives without noise.",
  vif:
    "The variance inflation factor: how many times larger a coefficient's variance is because its term is " +
    "correlated with the other terms in the runs fitted. 1 means uncorrelated; above 5, the standard error is more " +
    "than doubled.",
  effect: "The change in the response from a factor's low setting to its high one: twice its coefficient.",
  verdict:
    "An effect's interval, in the response's units, against the smallest change worth finding: Matters if all of " +
    "it is beyond, Too small to matter if all is within, Cannot tell yet if it is on both sides.",
  "cox-direction":
    "The line on which one component's fraction of a blend changes while the others keep their proportions to each " +
    "other. The component's effect is the change in the fitted response along it.",
  "pooled-t":
    "A t-test of the difference between two averages that estimates one run-to-run variance from both levels' runs " +
    "together. It is the model's own test of the factor.",
  "welch-t":
    "A t-test of the difference between two averages that keeps each level's own variance, so it holds when one " +
    "level's runs vary more than the other's.",
  "randomization-test":
    "The difference between the levels for every way the random order, or the coin in each pair, could have given " +
    "the levels to the runs. The p-value is the fraction at least as far from zero as the one observed.",
  "one-way-anova":
    "The test of whether the averages at three levels or more differ at all: it sets how far the levels' averages " +
    "spread against how far the runs at each level spread about their own average, which is the noise.",
  tukey:
    "Tukey's intervals: one for the difference between each pair of levels, each made wider so that all " +
    "together hold their true differences at the study's confidence level. A pair whose interval holds no zero differs by more than " +
    "the noise.",
  dunnett:
    "Dunnett's intervals: one for each level's difference from the control, made wider so that " +
    "together they hold their true differences at the study's confidence level. There are fewer of them than pairs, so each is " +
    "narrower than Tukey's.",
  bartlett:
    "Bartlett's test of whether the runs at every level spread alike, as the one-way analysis of variance takes " +
    "them to. Noise that is not normal can look like unequal spread to it.",
  "kruskal-wallis":
    "The one-way analysis of variance of the results' ranks, all the runs ranked together. One wild result moves " +
    "it little; its p-value is approximate with few runs at each level.",
  "rank-sum":
    "Wilcoxon's test: the runs are ranked together, and one level's sum of ranks is compared with every way the " +
    "ranks could be split. It reads the order of the results, so one wild result moves it little.",
  "paired-t":
    "A t-test of the differences within pairs, each pair a block of two runs, one at each level. What the two runs " +
    "of a pair share drops out, so the test sees less noise.",
  "signed-rank":
    "Wilcoxon's test for pairs: the differences are ranked by size, and the ranks' signs are compared with every " +
    "pattern of signs they could have had. One wild pair moves it little.",
  pse: "The pseudo standard error: a robust estimate of the standard error of an effect, from the effects themselves.",
  me: "The margin of error, the individual cutoff at the study's significance level: an effect whose size exceeds it is significant on its own.",
  sme: "The simultaneous margin of error: the stricter cutoff, for scanning all the effects at once.",
  anova:
    "The analysis of variance: how much of the variation in the results each source explains, and how much is " +
    "left in the residuals.",
  df: "Degrees of freedom: how many independent pieces of information each source takes.",
  "sum-of-squares": "The variation a source accounts for, as a sum of squared differences.",
  "f-value":
    "A source's mean square over the residual mean square: it compares the variance the source explains with " +
    "the variance left in the residuals.",
  r2: "The variation the model explains, as a fraction of the total variation in the results.",
  "r2-adjusted":
    "R² computed with each sum of squares divided by its degrees of freedom: a term that adds little lowers it.",
  "r2-predicted":
    "How well the model predicts each run when that run is left out of the fit. Well below R², it warns of a " +
    "model that fits the noise.",
  "residual-df":
    "The runs left after fitting: they estimate the run-to-run noise, and every test and interval rests on them.",
  "lack-of-fit":
    "The part of the residuals the model failed to explain that is not just noise. A large F, with a small " +
    "p-value, is evidence that the model is missing a term.",
  "pure-error":
    "The spread among runs repeated at the same settings: the run-to-run variability of the system, without " +
    "reference to any model.",
  "signal-to-noise":
    "Taguchi's summary of the readings at one setting, in decibels, higher being better. Larger is better: " +
    "-10 log10 of the mean of 1/y². Smaller is better: -10 log10 of the mean of y². Nominal is best: 10 log10(ȳ²/s²).",
  "ln-s":
    "The natural logarithm of the standard deviation of the readings at one setting. Its averages show which " +
    "factors move the spread, apart from the mean.",
  "response-table":
    "Each summary of the readings averaged over the settings at each level of a factor. A factor's delta is its " +
    "largest average less its smallest; its rank orders the factors by it, 1 the largest.",
  "adjustment-factor":
    "A factor that moves the mean but not the spread. Once the other factors are set for the smallest spread, " +
    "Taguchi's second step moves the mean to the target with it.",
  "response-surface":
    "The fitted model drawn over two factors, as contours of the predicted response, with the other factors at " +
    "their centers.",
  residuals:
    "Each run's residual, its result less the model's fitted value, against that fitted value: with a good " +
    "model they show no structure.",
  "half-normal":
    "The effects' sizes, in order, against the quantiles of the half-normal distribution: effects that are " +
    "noise fall along a straight line through the origin.",
  pareto:
    "The coefficients' sizes as bars, largest first and the intercept left out: orange for a positive " +
    "coefficient, blue for a negative one.",
  fds:
    "Each design's prediction variance over the factors' region, sorted: a point at f along the bottom means a " +
    "fraction f of the region is predicted at least this well.",
  "correlation-map":
    "The correlation r between each pair of terms over the runs, from -1 to +1: at 0 the two are estimated " +
    "independently, at +1 or -1 they cannot be told apart. Red: they move the same way; blue: opposite ways.",

  // The best settings
  "confidence-interval":
    "The range that holds the mean response at these settings, the average of many runs there, at the study's " +
    "confidence level: 95% of the time unless Settings change it. For a response analyzed as its log, square root or " +
    "inverse it holds the median there: half of many runs above it, half below.",
  "prediction-interval":
    "The range that one new run at these settings falls in at the study's confidence level, 95% of the time unless " +
    "Settings change it. It is wider than the confidence " +
    "interval, since one run carries the run-to-run noise too.",
  leverage:
    "How far settings sit from the runs, as the model sees them: the variance of the prediction there, in units of " +
    "the noise variance. Above every run's, the prediction leans on the model beyond the runs.",
  "confirmation-run":
    "A run made at the best settings after the analysis, to test the model there. It does not enter the fit: its " +
    "result is compared with what the model predicts.",
  "stationary-point":
    "Settings where the fitted surface is flat in every direction: its top, its bottom, or a saddle between.",
  "steepest-ascent":
    "The direction in which the predicted response rises fastest, each factor changed in proportion to its slope; " +
    "steepest descent is the opposite direction.",
  "sensitivity":
    "How much the predicted response changes when one factor alone moves a little from the best settings: a factor " +
    "that moves it most must be held most tightly.",

  // Balancing several responses
  desirability:
    "A response's score for its goal, d, from 0 where it is not acceptable to 1 where it is as good as it gets, " +
    "rising across the range you accept. Derringer and Suich's measure.",
  "overall-desirability":
    "D, the geometric mean of every response's desirability, each counted by its importance. It is 0 where any " +
    "response's d is 0 (a smooth d never is), so a balance never trades one response away entirely.",
  importance: "How much a response counts in the overall desirability, from 1 to 5, beside the others.",
  "desirability-shape":
    "How d rises towards the good end. Evenly, in a straight line; more, it counts well only near the good end; " +
    "less, most of the range counts well. Smoothly, on a curve: 0.37 at the end to avoid, never 0.",
  overlay:
    "Each response's acceptable boundary drawn over the same two factors, the others held at the balanced " +
    "settings. Where the regions they leave overlap, every response is acceptable.",
};

/** Phrases marked wherever the page's sentences or the library's notes use them, and the entry each opens. */
export const MARKED = {
  aliased: "aliasing",
  "coded units": "coded",
  "random run order": "run-order",
  "center of the ranges": "center-points",
  "folded over": "foldover",
  "fold-over": "foldover",
  "axial runs": "axial",
  "R²": "r2",
  "Adjusted R²": "r2-adjusted",
  "Predicted R²": "r2-predicted",
  "Residual degrees of freedom": "residual-df",
  "Lack of fit": "lack-of-fit",
  "pure error": "pure-error",
  "signal-to-noise ratio": "signal-to-noise",
  "ln s": "ln-s",
  "response table": "response-table",
  "adjustment factor": "adjustment-factor",
  "variance inflation factor": "vif",
  PSE: "pse",
  ME: "me",
  SME: "sme",
  "confidence interval": "confidence-interval",
  "prediction interval": "prediction-interval",
  leverage: "leverage",
  "confirmation run": "confirmation-run",
  "confirmation runs": "confirmation-run",
  "stationary point": "stationary-point",
  "steepest ascent": "steepest-ascent",
  "steepest descent": "steepest-ascent",
  "overall desirability": "overall-desirability",
  desirability: "desirability",
  "t-test": "pooled-t",
  "Welch's t-test": "welch-t",
  "randomization test": "randomization-test",
  "rank-sum test": "rank-sum",
  "paired t-test": "paired-t",
  "signed-rank test": "signed-rank",
  "one-way analysis of variance": "one-way-anova",
  "Tukey's intervals": "tukey",
  "Dunnett's intervals": "dunnett",
  "Bartlett's test": "bartlett",
  "Kruskal-Wallis test": "kruskal-wallis",
};

/**
 * The term of the concept map (map/graph.json) for each design the page makes: what "See it in context" opens from
 * a design's name in the list of designs. A design the map has no term of its own for is not here.
 * tests/web/page/test_concept_map.py holds each term to the map.
 */
export const DESIGN_CONTEXT = {
  full_factorial: "full_factorial",
  fractional_factorial: "fractional_factorial",
  plackett_burman: "plackett_burman",
  box_behnken: "box_behnken",
  ccd: "ccd",
  dsd: "dsd",
  omars: "omars_design",
  d_optimal: "d_optimal",
  i_optimal: "i_optimal",
  a_optimal: "a_optimal",
  simplex_lattice: "mixture_design",
  simplex_centroid: "mixture_design",
  extreme_vertices: "mixture_design",
  mixture_process: "mixture_design",
};

/**
 * The term of the concept map (map/graph.json) for each measure of the comparison in detail, by its key in
 * process_improve.experiments.compare.MEASURES: what "See it in context" opens from the measure's name. The runs,
 * and whether a design fits the model, have no term of their own. tests/web/page/test_concept_map.py holds each term
 * to the map and each key to the library's measures.
 */
export const MEASURE_CONTEXT = {
  residual_df: "degrees_of_freedom",
  a: "a_optimal",
  i: "i_optimal",
  e: "e_optimality",
  g: "g_optimal",
  d: "d_efficiency",
  max_r: "maximum_absolute_correlation_between_model_terms",
  power_main: "statistical_power",
  power_interaction: "statistical_power",
  power_quadratic: "statistical_power",
};

/**
 * Where each word sits in the concept map (map/graph.json): the term its definition's "See it in context" opens
 * (terms.js), with the ideas around it and the book's line. A word the map has no term for, and no term near, is
 * not here, and its definition ends without a link. tests/web/page/test_concept_map.py holds each term to the map,
 * and names the words left out.
 */
export const CONTEXT = {
  // The word's own term.
  response: "response",
  noise: "noise_standard_deviation",
  factor: "factor",
  categorical: "categorical_factor",
  limit: "constraint",
  "main-effect": "main_effect",
  interaction: "interaction",
  quadratic: "quadratic_model",
  coefficient: "coefficient",
  "center-points": "center_point",
  axial: "axial_point",
  foldover: "foldover",
  resolution: "resolution",
  replicates: "replicate",
  blocks: "block",
  aliasing: "confounding",
  "std-order": "standard_order",
  "run-order": "randomization",
  "whole-plot": "split_plot_design",
  "hard-to-change": "split_plot_design",
  "sub-plot": "split_plot_design",
  "plot-row": "split_plot_design",
  "plot-column": "split_plot_design",
  "tested-against": "split_plot_design",
  coded: "coding",
  "std-error": "standard_error",
  interval: "confidence_interval",
  vif: "variance_inflation_factor",
  effect: "main_effect",
  verdict: "practical_significance",
  "randomization-test": "randomization_test",
  pse: "pseudo_standard_error",
  me: "margin_of_error",
  sme: "simultaneous_margin_of_error",
  anova: "analysis_of_variance",
  df: "degrees_of_freedom",
  "lack-of-fit": "lack_of_fit_test",
  "pure-error": "pure_error",
  "response-surface": "response_surface",
  residuals: "residual_analysis",
  "half-normal": "half_normal_plot",
  pareto: "pareto_plot",
  fds: "fraction_of_design_space_plot",
  "confidence-interval": "confidence_interval",
  "confirmation-run": "confirm_the_prediction",
  "stationary-point": "stationary_point",
  "steepest-ascent": "steepest_ascent",
  desirability: "individual_desirability",
  "overall-desirability": "overall_desirability",
  overlay: "overlay_surfaces",
  // No term of its own: the term the word is a part of, or rests on.
  change: "practical_significance",
  square: "curvature",
  "lattice-degree": "simplex_lattice_design",
  "p-value": "statistical_significance",
  "pooled-t": "two_group_comparison",
  "welch-t": "two_group_comparison",
  "paired-t": "pairing",
  "one-way-anova": "analysis_of_variance",
  "sum-of-squares": "analysis_of_variance",
  "f-value": "analysis_of_variance",
  "residual-df": "degrees_of_freedom",
  "ln-s": "dispersion_effect",
  "correlation-map": "maximum_absolute_correlation_between_model_terms",
  "prediction-interval": "prediction_variance",
  leverage: "prediction_variance",
  sensitivity: "robustness",
  importance: "overall_desirability",
  "desirability-shape": "individual_desirability",
};
