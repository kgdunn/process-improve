- **A gap no longer drives the Holt-Winters chart's level up.** Each missing value was given an error the size of the
  ones before it, always above the forecast, and the trend compounded it: with 40 of 200 values missing around a level
  of 50, the level was 704 at the end of the gap and `s` was 3.95, against 2.58 without the gap. A missing value now
  carries the forecast forward: in that series the level goes along the last trend to 101, is within 2.3 of the level
  of the whole series from the 11th row after the gap, and `s` is 3.05. A chart of a series with a missing value after
  its second can give another target, `s` and set of flagged samples than before; one without missing values is
  unchanged (#1972).
