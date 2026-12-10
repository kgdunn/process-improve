# Shrinkage of a moulded cover: results of a factorial experiment

## Aim

The cover of the meter housing shrinks more than its drawing allows, which is 1.40 % at most. This
experiment is to find which settings of the moulding machine lower the shrinkage. The analysis has
not been made yet: these are the results, and the plan for the analysis.

## Factors and design

| Factor | Low | High | Units |
|---|---|---|---|
| Mould temperature | 40 | 60 | °C |
| Holding pressure | 500 | 700 | bar |
| Cooling time | 10 | 20 | s |

The design is a 2^3 factorial, made twice: all eight settings were run on Monday and again on
Tuesday, 16 runs in all. On each day the runs were made in the order of Table 1. The response is
the shrinkage of the cover's long side, in %, measured the day after moulding.

## Table 1. Runs and results

| Run | Day | Mould temperature | Holding pressure | Cooling time | Shrinkage |
|---|---|---|---|---|---|
| 1 | 1 | 40 | 500 | 10 | 1.65 |
| 2 | 1 | 60 | 500 | 10 | 1.79 |
| 3 | 1 | 40 | 700 | 10 | 1.19 |
| 4 | 1 | 60 | 700 | 10 | 1.52 |
| 5 | 1 | 40 | 500 | 20 | 1.55 |
| 6 | 1 | 60 | 500 | 20 | 1.71 |
| 7 | 1 | 40 | 700 | 20 | 1.56 |
| 8 | 1 | 60 | 700 | 20 | 1.45 |
| 9 | 2 | 40 | 500 | 10 | 1.78 |
| 10 | 2 | 60 | 500 | 10 | 1.88 |
| 11 | 2 | 40 | 700 | 10 | 1.32 |
| 12 | 2 | 60 | 700 | 10 | 1.62 |
| 13 | 2 | 40 | 500 | 20 | 1.65 |
| 14 | 2 | 60 | 700 | 20 | 1.55 |
| 15 | 2 | 40 | 700 | 20 | 1.21 |
| 16 | 2 | 60 | 700 | 20 | 1.51 |

The mean shrinkage of the 16 runs is 1.56 %. The lowest, 1.19 %, was run 3.

## Plan for the analysis

The two days are repeats of the same eight settings, so the day will be left out of the model. A
model with the three main effects and their two-factor interactions will be fitted to the 16
results, and the 9 degrees of freedom left over will estimate the noise.
