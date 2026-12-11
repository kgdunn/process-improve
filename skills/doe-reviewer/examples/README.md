# Three worked examples

Each folder holds a made-up report, written for this purpose, with faults put
there on purpose, and the review that finds them. The page at
<https://factori.al/second-opinion/> shows the same three.

| Folder | The report | Calls | Numbers reproduced |
|---|---|---|---|
| `milk-powder` | A plan with no results yet: five factors of a spray dryer in eight runs | 5 | 15 of 15 |
| `moulded-cover` | Results with no analysis yet: a two-level factorial in three factors, made on two days | 8 | 30 of 30 |
| `seal-strength` | A finished analysis: a two-level factorial in three factors with four centre runs | 4 | 17 of 17 |

The reviews of `milk-powder` and `moulded-cover` were made by an assistant that
was given the report and one instruction (run
`python -m process_improve.review instructions` and follow what it prints), and
not the faults.

## What was placed, and where the review says so

### `milk-powder`

| Placed in the report | Where the review says so |
|---|---|
| "The design is of resolution IV"; the eight runs are of resolution III | Claim C4, `differs`, `source_error`; finding F1; conclusion 1, not supported |
| "A power of more than 90 %" to detect 0.30 %; the tool gives 0.17 | Claim C5, `differs`, `source_error`; finding F2; conclusion 2, not supported |
| Atomizer speed is changed once, overnight, so it changes with the day | Finding F3; check `blocking` |
| The runs are made in the listed order | Finding F4; check `randomization` |
| No run is repeated and none is at the centre | Finding F5; checks `error_estimate` and `curvature` |

### `moulded-cover`

| Placed in the report | Where the review says so |
|---|---|
| Run 7 gave 1.56 %; run 15, at the same settings, gave 1.21 % | Finding F1; check `outliers` |
| The day is left out of the planned model; day 2 is higher | Finding F2; check `blocking`; conclusion 1, not supported |
| Run 14 is at 700 bar, where the design needs 500 bar | Finding F3; checks `design_as_stated` and `runs_complete` |
| The runs were made in the same order on both days | Finding F4; check `randomization` |

### `seal-strength`

| Placed in the report | Where the review says so |
|---|---|
| The effect of temperature is printed as 6.60; the printed runs give 6.00 | Claim C1, `differs`, `source_error`; finding F4 |
| "Their effects add", while the interaction of temperature and dwell time is 2.90 | Finding F1; conclusion 1, not supported |
| "The response is linear", while the centre runs are 1.6 N above the factorial runs | Finding F2; conclusion 3, not supported |
| The runs were made in the listed order, the centre runs last | Finding F3; check `randomization` |
| A standard deviation of the centre runs, which no tool returns | Claim C8, `not_checked`, `library_gap` |

## The files of an example

| File | What it is |
|---|---|
| `report.md` | The document under review |
| `inputs/*.json` | The input of each tool call |
| `trace.jsonl` | The calls as recorded: input, output, how each ended, when it started, its time |
| `review.json` | The review |

## Check one again

From the folder of an example:

```bash
python -m process_improve.review check review.json trace.jsonl report.md
# OK: Do not go on as planned

python -m process_improve.review code review.json trace.jsonl > /tmp/reproduce_review.py
python /tmp/reproduce_review.py          # makes every call again
# ... 15 of 15 numbers reproduced

python -m process_improve.review link review.json trace.jsonl
# https://factori.al/#c=...

python -m process_improve.review page review.json trace.jsonl /tmp/report.html
python -m process_improve.review stats ..   # the tools, over the three examples
```

To make one call again, and record it:

```bash
python -m process_improve.review call /tmp/trace.jsonl evaluate_design inputs/design.json
```

## What the traces show about the tools

- `seal-strength`: the second and the fourth call both make the curvature
  test. When the review was made, the test found no centre runs with the
  factors in their own units, so the fourth call made it again in coded units.
  The library now codes the factors first
  ([#1678](https://github.com/kgdunn/process-improve/issues/1678)), and the
  second call gives the same test.
- `milk-powder`: the first call is `ok`, but it returns no resolution for the
  table of runs, with the note that the runs are not a fractional factorial
  design. The third call asks another way.
- `moulded-cover`: `evaluate_design` leaves a block out of a named model, so
  the power with the day in the model is in `not_checked`.
