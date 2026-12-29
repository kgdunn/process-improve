- **`doe_knowledge` recommends a design that fits the budget, and answers more studies.** With
  `topic="design_selection"`,
  a number of factors and a goal, a rule gave a Plackett-Burman design for 25 factors in 20 runs, which needs 28, and
  most studies met no rule at all: three factors to screen, or five to optimize, came back empty. A rule now answers
  only when its design fits the budget; where none does, the design is the one `recommend_strategy` plans for that
  stage, with its runs and design parameters, for up to 47 factors. An alternative that needs more runs than the budget
  is left out. When no planned design fits, `recommendation["primary"]` is `None` and the text names a budget that
  holds one. Two factors to optimize now get a central composite design, as a 2^2 factorial does not fit a quadratic
  model. A count that is not a positive whole number is refused.
