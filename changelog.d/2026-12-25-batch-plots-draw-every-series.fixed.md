- **`plot_all_batches_per_tag(tag_y2=...)` shows both tags.** The right-hand axis covered the left one, so only the
  lines of `tag_y2` were visible, beside the scale of `tag`. The axes now lie over each other, and the lines of `tag_y2`
  are dashed, as a batch has one color for both tags (#1984).
- **The animation of `plot_multitags` keeps the batches that are not animated.** Each frame replaced the first lines of
  the figure, which are other batches, and the animated batch was drawn complete from the start. A frame now updates the
  lines of the animated batches alone, which start at their first sample; every axis holds the complete batches, and
  there is one frame per sample, where the last but one was skipped (#1984).
