- **The multivariate page fits what a narrow table allows, and says so.** With one X column and the three components
  the page starts with, it stopped with "score_vert must lie in [1, 1]; got 2". It now fits one component, and a
  sentence beside the box says that the model has 1 component and not the 3 asked for; with 9 asked on 5 columns
  the box said 9 for a model of 5. In Python code, `Fit.explain_group` works on such a model, a project no longer
  stores its T² as one more score, and `mva_fit` reports the number of components fitted. A project written
  before still opens as reproduced (#1976).
