# Receiver-pair study: findings

## Decision

**Insufficient evidence to recommend receiver pairings.** In this exploratory
test, adding the chosen pair features did not improve held-out predictions of
offensive expected points added (EPA). This does not prove that player synergy
does not exist: the data, outcome, features, and model may not capture it.

## Question and sample

Can movement traits from two receivers' Combine drills predict the EPA of
shotgun plays better when the model includes their pairwise characteristics?

The analysis uses regular-season shotgun plays with exactly two cohort
receivers on offense, non-nullified penalty status, a recorded EPA, and
Combine player tracking for both receivers. Other receivers outside the
competition cohort may be on the field. The unit is a play, not a game or an
independent pair observation.

| Season | Plays | Distinct receiver pairs | Teams |
|---|---:|---:|---:|
| 2023 | 185 | 6 | 6 |
| 2024 | 1,322 | 34 | 16 |
| 2025 | 2,370 | 42 | 22 |

These are season-specific pair counts, not counts of unique pairs across all
three seasons. Results apply only to this selected population and formation.

## Method

We selected two receiver drills with broad coverage:
`DAGGER_ROUTE_LEFT` and `SLANT_ROUTE_LEFT`. For each attempt, the script
calculates the 90th percentiles of speed, provided acceleration and turning
rate, plus the average change in speed over the first second of the recorded
attempt. The last measure is not necessarily acceleration from a stationary
start. Turning rate uses wrapped direction changes on consecutive frames at
sufficient speed. We take the median across valid attempts of the same drill.
All 106 cohort receivers have all eight tracking features; 223 attempts passed
the quality checks and none were skipped.

The play-context inputs are down, yards to go, quarter, pre-snap expected
points, offense score difference, offense team and opponent. These are
available before the play. A separate conventional-metrics model uses height,
weight, 40-yard time and 10-yard split. Missing numeric inputs are imputed
within training; unknown categorical values are handled without fitting to
future data.

The tracking-individual model uses the mean of the two receivers' values for
each trait. The tracking-pair model adds the absolute difference and product
of each trait; these are invariant to player ordering. These nonlinear
features can capture more than genuine interaction, so an accuracy gain would
not by itself prove synergy.

We use ridge regression. Regularization is selected from 1, 10, 100 and 1,000
using 2024 after fitting on 2023. Each model is refit on 2023-2024 and tested
on 2025. All selected 1,000, the strongest value considered. The very small
number of 2023 pairs makes tuning unstable.

## Held-out results

Lower RMSE and MAE are better; both are measured in EPA per play.

| Model | 2025 RMSE | 2025 MAE |
|---|---:|---:|
| Context only | 1.7237 | 1.2769 |
| Context + individual tracking traits | 1.7236 | 1.2771 |
| Context + tracking pair features | 1.7278 | 1.2828 |
| Context + conventional pair features | 1.7255 | 1.2789 |
| Context + conventional and tracking pair features | 1.7281 | 1.2827 |

The pair model's RMSE was **0.0042 higher** than the tracking-individual
model's. For the difference defined as individual RMSE minus pair RMSE, the
game-cluster bootstrap 95% interval was approximately [-0.0059, -0.0026], and
the pair-cluster interval was [-0.0071, -0.0016]. These intervals resample
one cluster type at a time and keep fitted models fixed; they do not capture
all team, player and training uncertainty.

The tracking-pair model's average prediction was 0.012 EPA, compared with
the actual average of -0.139 EPA in the test set. Calibration across
prediction groups was also weak; see
[calibration.csv](study-output/calibration.csv).

## Generalization

The test set contains:

- **Previously observed pairs:** 785 plays across 11 pairs.
- **New pair of previously observed players:** 116 plays from just one pair.
- **At least one previously unseen player:** 1,469 plays across 30 pairs.

The single new-pair/known-player example is not enough to assess that
important use case. Separate subgroup and team metrics are in
[results.json](study-output/results.json); small groups are descriptive, not
reliable individual-player ratings.

## Coach-facing interpretation

The appropriate output for the proposed recommendation tool is
**"insufficient confidence"**, not a ranked list of players. An estimate of
which pair should be deployed requires evidence about counterfactual
combinations, not only prediction on historical lineups.

Key limitations:

- EPA is a team outcome affected by the quarterback, blocking, coaching,
  opponents, play calls and other players. The model does not fully control
  for them.
- Historical pairings are selected by coaches and are not randomized.
- Formation is a coarse strategy proxy; actual planned route combinations
  were not evaluated.
- The sample excludes players without this competition's Combine tracking
  and intentionally restricts plays to exactly two cohort receivers.
- The training season has only six pairs; many test players and pairs are
  new. Team indicators and feature effects are therefore poorly supported.
- Models are evaluated on observed plays, not on the outcome of replacing
  one player with another in the same situation.
- We did not independently verify every tracking-derived measure against
  video or use nflverse participation. The competition files supplied the
  participants and outcomes used here.

## Next research steps

Before attempting recommendations, obtain more seasons or broader tracking
coverage, investigate position- and play-concept-specific outcomes, validate
drill measurements and route labels, and design a stronger strategy for
handling coaching selection and other confounders. Evaluate any revised
approach on an independent future holdout; the 2025 results here have already
been inspected.

## Reproduce

Run the command in [README.md](README.md). The machine-readable results,
held-out predictions and derived features are in [study-output/](study-output/).
The chart below summarizes the held-out model comparison.

![2025 held-out RMSE by model](study-output/model_comparison.png)
