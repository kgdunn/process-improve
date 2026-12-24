- **A panelist's `drift` follows the sessions in time.** `panel_scorecard` sorted text labels as text, so that "S10" to
  "S12" came before "S2": a panelist who rose 0.3 points in each of 12 sessions got a drift near 0, and 1.0 with the
  sessions numbered. The number in the label is now read as one. With two sessions every panelist got +1 or -1; drift is
  now NaN below three, and for labels that give no order ("morning", or a date with the day first). The new
  `PanelScorecard.notes`, `scorecard_notes` in the tools, says why a column is missing.
