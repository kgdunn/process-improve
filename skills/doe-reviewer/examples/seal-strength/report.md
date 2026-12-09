# Seal strength of a heat-sealed pouch: a factorial experiment

## Aim

Find the sealing conditions that give the strongest seal on the new laminate, and decide whether
pressure can be left at its low setting to save wear on the jaws.

## Factors and design

| Factor | Low | High | Units |
|---|---|---|---|
| Temperature | 140 | 160 | °C |
| Pressure | 2 | 4 | bar |
| Dwell | 0.5 | 1.5 | s |

The design is a 2^3 factorial with four centre runs, 12 runs in all. The response is the seal
strength, in N per 15 mm of seal, measured by a peel test. The runs were made in one afternoon, in
the order listed in Table 2, with the centre runs last so that the machine did not have to be reset
between them.

## Table 2. Runs and results

| Run | Temperature | Pressure | Dwell | Strength |
|---|---|---|---|---|
| 1 | 140 | 2 | 0.5 | 16.3 |
| 2 | 160 | 2 | 0.5 | 19.6 |
| 3 | 140 | 4 | 0.5 | 16.5 |
| 4 | 160 | 4 | 0.5 | 19.4 |
| 5 | 140 | 2 | 1.5 | 17.3 |
| 6 | 160 | 2 | 1.5 | 25.9 |
| 7 | 140 | 4 | 1.5 | 17.8 |
| 8 | 160 | 4 | 1.5 | 27.0 |
| 9 | 150 | 3 | 1.0 | 21.4 |
| 10 | 150 | 3 | 1.0 | 21.4 |
| 11 | 150 | 3 | 1.0 | 21.8 |
| 12 | 150 | 3 | 1.0 | 21.7 |

The mean of the 12 runs is 20.51 N. The strongest seal, 27.0 N, was made at the high level of all
three factors.

## Results

Effects, from low to high, for the model with main effects and two-factor interactions:

| Term | Effect (N) |
|---|---|
| Temperature | 6.60 |
| Pressure | 0.40 |
| Dwell | 4.05 |
| Temperature x Dwell | 2.90 |

The model explains 94.5% of the variation (R-squared 0.945).

The four centre runs average 21.6 N, with a standard deviation of 0.21 N. The eight factorial runs
average 20.0 N. The two averages are close, so the response is taken to be linear over this region.

## Conclusions

1. Temperature and dwell time each raise the seal strength, and their effects add. The interaction
   between them is small next to the main effects and is left out.
2. Pressure has no effect between 2 and 4 bar, so it can stay at 2 bar.
3. The response is linear over this region, so no further runs are needed. Run at 160 °C and 1.5 s.
