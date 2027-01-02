- **The checker of a review compares each number that the document prints with the tool's.** Whether a number is
  "Reproduced" was the reviewer's word, so a review that called 6.60 reproduced where the tool gives 6.00 passed, and so
  did one that called a right number an error. Both are refused now, and the message gives the tool's number. A claim
  has a new field for it, `printed`: the number as the document prints it, copied from the quotation (#1974).
- **A plan listed part by part is no longer called random.** The review by rule passed a Box-Behnken design, a central
  composite design of two factors or in two blocks, and a factorial made twice, each in standard order (#1974).
- **The review by rule says when the model cannot tell which run is the wrong one.** In a small design with centre runs it
  could name another row than the wrong one, in 2 of 10 tables with an error of ten times the noise. It now names the rows
  that hold 95% of the chance, three at most (#1974).
- **A number in a sentence of a report counts only to the decimals printed.** The review by rule took 5.90 for 5.914
  (#1974).
- **The test of the residuals in run order shares the 5% of the other tests of the residuals.** A sound table had a doubt
  in 7% of cases. `analyze_experiment` gives its `p_value` in `residual_diagnostics["run_order"]`: that of pure noise on
  the same runs (#1974).
- **Sentences of the review pages that claimed too much.** Among them: that every number of a report is compared, that the
  Python code checks every number in a review, and that all plain text cites what it rests on (#1974).
