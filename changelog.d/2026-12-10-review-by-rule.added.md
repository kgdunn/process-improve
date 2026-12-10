- **A review of a table of runs by fixed rules, with no language model** (`process_improve.review.rules`, and
  "Your runs" on [Second opinion](https://factori.al/review/)). The rules ask the tools the same questions of every
  table: balance, aliasing, degrees of freedom, power, whether the order of the runs follows a factor, curvature,
  lack of fit, the residuals, and a run far out of line, which is fitted again without that run. The review is
  written from the answers, says that fixed rules wrote it, and passes the same checker as a review an assistant
  writes; the checks that need a reader are marked as not checked. A report on the same runs is optional: each
  effect and coefficient it prints, in a table or a sentence, is compared with what the tools compute.
  `python -m process_improve.review rules TABLE REVIEW TRACE [DOCUMENT]` runs it from a shell. On the page, a
  reader pastes the table or chooses a .csv or .xlsx file and corrects what the page guessed each column to be;
  every calculation runs in the browser, and the table is sent nowhere. The site counts that a review was made
  (the "Rules" column of `factorial-usage`), from one request that holds nothing of the table.
