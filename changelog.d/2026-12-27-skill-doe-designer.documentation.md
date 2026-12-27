- **The `doe-designer` skill says what its tools return.** Its worked example listed three interactions of 1.8 points
  each. They are one alias chain, with one effect of 5.3 points that is past both of Lenth's margins, and the report at
  the end now says so. The budget split is the one `recommend_strategy` gives (20, 17 and 3 of 40 runs), the lists name
  all 38 design types and 15 analysis types, and the scripts ask for version 2.9.0, the first with every tool the skill
  names. It no longer offers a known sigma to the `analyze_experiment` tool, which takes none.
- **The skill's `verify_design.py` names the first moment above its lower bound.** It said "short of", which cannot
  happen. For a full factorial it now says that nothing is aliased, where it said that some interactions were, and
  `--require-resolution 5` passes a 2^3 full factorial.
