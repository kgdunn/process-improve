- **`doe_knowledge` recommends the design `recommend_strategy` plans.** With `topic="design_selection"`, a number of
  factors and a goal, a rule gave a Plackett-Burman design for 25 factors in 20 runs, which needs 28, and most studies
  met no rule at all: three factors to screen, or five to optimize, came back empty. The design is now the one the
  strategy adviser plans for that stage and budget, with its runs and design parameters in the last result; a rule is
  served beside it only when it names the same design, and an alternative that needs more runs than the budget is left
  out. When no planned design fits, `recommendation["primary"]` is `None` and the text says how many runs are needed.
  Two factors now get a central composite design (it was a full factorial), four factors to screen a full factorial and
  six a definitive screening design (both were a fraction). A count that is not a positive whole number is refused,
  and so are more than 47 factors.
