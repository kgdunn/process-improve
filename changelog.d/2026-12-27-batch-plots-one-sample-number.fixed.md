- **The batch plots number the samples alike, from 1.** `online_monitoring_plot` counted from 1, and
  `time_varying_loading_plot`, `unfolded_contribution_plot` and `contribution_at_time_plot` from 0, so the
  contributions looked up for an alarm were those of the sample after it. All count from 1 now, as
  `BatchMonitor.monitor` and `upto_k` do. **The `k` of `contribution_at_time_plot` therefore means one sample earlier
  than before**: write `k=121` for what was `k=120`; `k=0` is refused (#1984).
- **`contribution_at_time_plot` names the tags for a model fitted with `group_by_batch=True`.** Every bar was labeled
  with the sample number (#1984).
