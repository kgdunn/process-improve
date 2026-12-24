- **A factor that decides a pass or fail outcome is no longer reported at p = 0.999.** When every unit passes at one
  setting and fails at the other, or one label of a factor has only failures, or counts of 0, the coefficient has no
  finite estimate, and `analyze_experiment(analysis_type="glm")` gave a Wald test of the value at which its search
  stopped. In 12 runs that factor A decides, A had a coefficient of 22.6, a standard error of 22,939 and a p-value of
  0.9992. Such a term now has `None` for its `coefficient`, `std_error`, `z_value`, `p_value` and interval, and the call
  warns.
  The new `separation` has two lists, `terms_without_finite_estimate` and `terms_whose_removal_ends_it`, which may be
  empty, and a `note`. The note says that these runs give neither the size of the effects nor a p-value, that the
  separation is not evidence of an effect, since a small design often separates by chance, and what would give an
  answer. A plot that draws the model from its coefficients, such as a contour, refuses such a model and names the
  terms.
