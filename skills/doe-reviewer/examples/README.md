# A worked example

`report.md` is a made-up report, written for this example: the seal strength of
a heat-sealed pouch, a two-level factorial in three factors with four centre
runs. Five defects were placed in it. The review finds them.

| Placed in the report | Where the review says so |
|---|---|
| The effect of temperature is printed as 6.60; the printed runs give 6.00 | Claim C1, `differs`, `source_error`; finding F4 |
| "Their effects add", while the interaction of temperature and dwell time is 2.90 | Finding F1; conclusion 1, not supported |
| "The response is linear", while the centre runs are 1.6 N above the factorial runs | Finding F2; conclusion 3, not supported |
| The runs were made in the listed order, the centre runs last | Finding F3; check `randomization` |
| A standard deviation of the centre runs, which no tool returns | Claim C8, `not_checked`, `library_gap` |

## The files

| File | What it is |
|---|---|
| `report.md` | The document under review |
| `inputs/*.json` | The input of each tool call |
| `trace.jsonl` | The four calls as recorded: input, output, how each ended, its time |
| `review.json` | The review |

## Make it again

From the skill's folder:

```bash
rm -f /tmp/trace.jsonl
for input in design fit residuals curvature; do
  tool=$([ "$input" = design ] && echo evaluate_design || echo analyze_experiment)
  python scripts/review_tool.py call /tmp/trace.jsonl "$tool" "examples/inputs/$input.json"
done

python scripts/review_schema.py examples/review.json examples/trace.jsonl examples/report.md
# OK: Do not rely on the conclusions as written

python scripts/reproduce.py examples/review.json examples/trace.jsonl > /tmp/reproduce_review.py
python /tmp/reproduce_review.py
# ... 17 of 17 numbers reproduced

python scripts/factorial_link.py examples/review.json examples/trace.jsonl
# https://factori.al/#c=...

python scripts/render.py examples/review.json examples/trace.jsonl /tmp/report.html
python scripts/review_stats.py examples
```

Two things to see in the trace:

- The second call is `ok`, and its `refused_parts` names `curvature_test`: with
  the factors in their own units that test found no centre runs. The fourth call
  makes it again in coded units.
- The first call gives the design's properties in coded units. In the factors'
  own units the same call warns of collinearity that the design does not have.
