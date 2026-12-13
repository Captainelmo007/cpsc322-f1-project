# Top Podium Predictors

Method: random forest trained on 2003-2018, tested on 2019-2024, scored by AUC (5 seeds averaged). See [AUC.md](AUC.md). Guessing = 0.500. Full model with all 9 attributes: **0.930**.

## Each attribute alone

| Rank | Attribute | AUC alone |
|---|---|---|
| 1 | `grid` | 0.915 |
| 2 | `qualifying_position` | 0.913 |
| 3 | `constructor` | 0.843 |
| 4 | `constructor_points` | 0.794 |
| 5 | `driver_age` | 0.544 |
| 6-9 | `year`, `circuit`, `round`, `home_race` | about 0.50 |

## Top 3

1. **`grid`** (0.915): the pole sitter reaches the podium about 79% of the time, P6-P10 about 7%.
2. **`qualifying_position`** (0.913): nearly identical to `grid` (0.96 rank correlation), so it adds little once `grid` is known.
3. **`constructor`** (0.843): team strength matters a lot. `constructor_points` (0.794) is a close fourth and measures the same thing.

## Why dropping one attribute barely changes AUC

Removing a single attribute from the full model changes AUC by only -0.003 to +0.002, which is within run-to-run noise. The attributes overlap, so the forest uses the others to make up for the missing one. Removing `grid` and `qualifying_position` together drops AUC from 0.930 to 0.882 (-0.048), the only large drop.

## Not useful

`year`, `circuit`, `round` and `home_race` score 0.50 alone, i.e. no better than guessing. Every race has 3 podium spots whatever the circuit, round or year, so these cannot tell drivers in the same race apart. `driver_age` is barely above chance (0.544).

## Caveats

- Based on a single 2019-2024 test period.
- Attributes alone vs. together can disagree: `constructor` is strong alone but adds almost nothing once `grid` is known.
