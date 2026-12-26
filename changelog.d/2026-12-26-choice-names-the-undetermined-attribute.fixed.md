- **A choice experiment that does not determine its part-worths is refused by name.** An attribute level that no
  profile showed (a product withdrawn before the study) gave "The information matrix is singular" and nothing more
  from `choice_analysis`, `choice_mixed_logit` and `choice_latent_class`. The message now names the attribute and
  the level and says to leave the level out, or the attribute where one level only was shown. It also names an
  attribute that never differs within a task, levels no task compares, and attributes that change only together
  (#1991).
