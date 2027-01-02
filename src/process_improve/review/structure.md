# The structure of a review

A review is one JSON file, `review.json`. Its structure is the pydantic models
of `process_improve.review.schema`. Read it as JSON Schema before you write a
review:

```bash
python -m process_improve.review schema
```

This part says why the structure is what it is.

## Three kinds of statement

| Kind | What it is | How it is written | On the page |
|---|---|---|---|
| Stated | What the document says | `{"text": "<quotation>", "page": 3}` | In quotation marks, with its page |
| Computed | A number or a text a tool returned | `{"value": 6.0, "call": "T2", "key": ["effects", "Temperature"], "data": "D1"}` | In a fixed-width face, with the tags of its call and its table |
| Judged | The reviewer's opinion | The plain text fields: `reason`, `detail`, `consequence`, `action` | Plain text, with the evidence it rests on |

A Stated text is the document's own words. Given the document's text, the
checker refuses a quotation that is not in it (line breaks, ligatures and a
table's rules aside).

Give every number of a tool as a Computed value: the checker does not read the
plain text, so a number there is proved by nothing. It looks for a Computed value
in the output of the call it names, at its `key`: the keys and list positions
from the top of that output, as `["effects", "Temperature"]` or
`["anova_table", 6, "mean_sq"]`. Give the key of every number. Without one, the
checker refuses a number the output holds at more than one place (a 1 can be a
variance inflation, a degree of freedom and a correlation in one call), and
lists the places.

The number in the review and the number in the output must agree to the last
decimal the review writes it with, and to two significant figures at least: `6.04` matches
6.035 to 6.045, `6.0` and `6` both match 5.95 to 6.05, `0.3` matches 0.295 to
0.305, and `0` matches only a zero. JSON keeps no trailing zero, so `6.00` is
`6.0` to the checker: write the figures that matter. A Computed text (an alias
chain, the name of a design) must be in that output word for word.

## The sections, always in this order

1. **What did the review find?** The findings, most serious first. Each has a
   severity (`changes_conclusion`, `limits_conclusion`, `presentation`), what it
   means, what to do, and the checks, claims or calls it rests on.
2. **Did it read your document correctly?** The aim, the factors, the responses,
   the design as stated and as found, and every table of runs as read. The
   reader checks this first: everything else rests on it.
3. **Is the design sound, and the analysis right for it?** The 13 checks below.
4. **Do the numbers reproduce?** One claim for each number the document reports.
5. **Do the conclusions follow?** Each conclusion quoted, with a verdict.
6. **What should happen next?**
7. **What was not checked?** And the tool calls behind the numbers.
8. **Can you check it yourself?** The link to Factorial and the Python code.

The headline is not written by the reviewer. It follows from the most serious
mark of the review, and from what the document is: a finished analysis has
conclusions, and a plan (of the runs, or of the analysis of results) does not
yet. A mark is a finding, and also a conclusion or a check: a conclusion that is
`not_supported` counts as `changes_conclusion`, and one that is `cannot_tell`, or
a check that is a `problem`, as `limits_conclusion` at least. So write the
finding for each of them: the headline does not wait for it.

| Most serious mark | A finished analysis | The same, with no conclusion judged | A plan, or results with no analysis |
|---|---|---|---|
| `changes_conclusion` | Do not rely on the conclusions as written | Do not rely on the conclusions as written | Do not go on as planned |
| `limits_conclusion` | The conclusions hold, with limits | The analysis has limits; no conclusion was judged | The plan holds, with limits |
| `presentation` | The conclusions hold; the document has errors to fix | The document has errors to fix; no conclusion was judged | The plan holds; the document has errors to fix |
| none | The conclusions hold | No check found a problem; no conclusion was judged | No conclusions to check yet; the design is sound |

A finished analysis with no mark, whose numbers were not reproduced
(`data_as_analyzed` is `cannot_tell`), has the headline "The document's numbers
were not reproduced", or "Not all of the document's numbers were reproduced".

A plan with no mark, and a check left at `cannot_tell`, has the headline "No
check found a problem; some could not be answered".

A review that gives no number and answers every check `not_applicable` has the
headline "No designed experiment to review", whatever its findings.

## The 13 checks

Every review answers the same questions, in the same order, so two reviews can
be read side by side. Each answer is `ok`, `concern`, `problem`,
`not_applicable` or `cannot_tell`.

| Id | Question |
|---|---|
| `design_as_stated` | Are the runs the design the document names? |
| `runs_complete` | Is every planned run there, once? |
| `balance` | Are the factors balanced and uncorrelated? |
| `aliasing` | Which effects can the design not tell apart? |
| `blocking` | Are blocks set up as stated, and in the model? |
| `randomization` | Was the run order randomized? |
| `error_estimate` | Is there an estimate of the noise, and from what? |
| `curvature` | Can the design see curvature? |
| `power` | Could the design detect an effect of a useful size? |
| `data_as_analyzed` | Is the analysis made from the data the document prints? |
| `model` | Is the fitted model right for the design? |
| `residuals` | Do the residuals support the model? |
| `outliers` | Is any run out of line with the others? |

## A claim: its status, its cause, its kind

| Status | Cause | Meaning |
|---|---|---|
| `reproduced` | none | The tools give the number the document prints |
| `differs` | `source_error` | The document is wrong. Allowed only for a confirmed table (below) |
| `differs` | `source_rounding` | The document rounded an intermediate value |
| `differs` | `method` | A different, defensible method: say which in the note |
| `differs` | `unexplained` | The numbers differ and the review cannot say why |
| `not_checked` | `data_not_printed` | The document does not hold the data the number needs |
| `not_checked` | `library_gap` | No tool returns this number |
| `not_checked` | `not_a_result` | A setting or a requirement, not a result of the data |

`printed` is the number itself, copied from the quotation with its sign, its
limit and its percent sign: `6.60`, `-3.2`, `< 0.001`, `94.5 %`, without a unit
or a mark (`24.06` of `24.06 N*`). The checker compares it with the tool's, to
the decimals the document prints, and refuses `reproduced` when they are not the
same and `differs` when they are. A limit must hold, a percentage may be of the
tool's fraction, and a number with no sign may be a size. Give `printed` whenever
the quotation holds a figure; a word (`eight`, `IV`) is copied too, and not
compared.

The causes are the ones the library's reference catalogue uses, so a review of a
document can be compared with a case in the catalogue.

Each claim also has a `kind` (effect, coefficient, standard error, sum of
squares, p-value, and so on). The statistics count reproduced and missing
numbers by kind, which says what the library should return and does not.

## The reading gate

A number that differs can mean two things: the document is wrong, or the table
was misread. From the number alone they look the same.

So a table of runs carries **anchors**: a number the document prints that one
column of the table must reproduce (its mean, sum, smallest, largest or count).
The checker computes each anchor from the table as read.

- An anchor that does not agree fails the review: read the table again.
- A claim may have the cause `source_error` only when its table has an anchor
  (or was `rebuilt` from printed results). Otherwise the cause is `unexplained`.
- The page shows each anchor as a confirmation under its table, and says so in
  ochre when a table has none.

## A line of the trace

The `call` command appends one line for each call:

| Field | Holds |
|---|---|
| `id` | `T1`, `T2`, ... in the order the calls were made |
| `tool` | The tool's name |
| `outcome` | `ok`, `invalid`, `refused` or `crashed` |
| `started` | When the call began: the date and the time to the second, in UTC |
| `seconds` | How long the call took |
| `where` | For a crash: the last line of the library the exception passed, as `file.py:line` |
| `refused_parts` | The parts of an `ok` output that hold an error, or are null with a note in `notes` on why |
| `warnings` | How many warnings the library raised |
| `input`, `output` | The call itself |

All but the last row hold no word of the document. Those fields are what the
`stats` command counts.

## What is written by code, and from what

Text in a review came from a language model that read a document nobody vetted.
So the structure allows no field it does not name, an id is a plain word, every
text has a longest length, and no list is endless. The page escapes every text.
The reproduction script holds every value as a Python literal, and the review's
title is a string it prints; no text of a review becomes code.
