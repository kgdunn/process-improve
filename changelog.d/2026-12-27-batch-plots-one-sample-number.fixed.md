- **`online_monitoring_plot` names its axis "Samples observed".** It counts from 1, and the loading and contribution
  plots number the samples from 0, under the same axis title, so the contributions looked up for an alarm were those of
  the sample after it. The docstrings say that an alarm after `n` samples is at `k = n - 1` (#1984).
- **`contribution_at_time_plot` names the tags for a model fitted with `group_by_batch=True`.** Every bar was labeled
  with the sample number (#1984).
