# Cross-position player combinations

## Result

We tested receiver-tight end, guard-tackle, tackle-tight end and guard-tight
end combinations. In these exploratory models, adding cross-player Combine
tracking interactions changed 2025 prediction error only slightly. The
evidence is **not strong enough to recommend particular combinations**.

This result does not rule out synergy or apply to every strategy or position.

## What was tested

Each analysis uses regular-season shotgun plays with exactly one player from
the competition cohort in each specified **roster position** on the offense.
Both players need a valid attempt in a selected Combine drill. Other players,
including players at those positions outside the cohort, may also be on the
field. Plays with missing EPA or nullified by penalty are excluded.

This is a coarse formation-level analysis. Roster position does not guarantee
a player's actual role on a particular play: a guard and tackle need not be
adjacent, and a tight end may run a route or block. The analysis does not
identify direct interaction or a particular play design.

We summarize receiver slant-route, tight-end flat-route and offensive-line
five-yard wave drill tracking. For each player we measure speed, acceleration,
initial speed change and direction-change rate, using the same measurement
procedure as the receiver-pair study. Position-specific drills are not
identical, so cross-position interactions are exploratory.

For each position pair, we compare:

1. A context-only model.
2. A model with separate tracking features for the two positions.
3. The same model plus products of corresponding tracking features.

Ridge regularization is selected using 2024 after training on 2023. Models
are then refit on 2023-2024 and evaluated on 2025. All comparisons use the
same plays within their position group. The 2025 data were already inspected
in the prior research and some plays overlap, so this is **not an untouched
confirmatory holdout**. Four comparisons were examined.

## Results

Lower RMSE is better. The pair improvement is the individual model's RMSE
minus the pair model's RMSE; positive values favor the pair model. EPA is a
team outcome, not a direct measure of pair contribution.

| Pair | 2023 plays / pairs | 2025 plays / pairs | Individual RMSE | Pair RMSE | Improvement |
|---|---:|---:|---:|---:|---:|
| WR-TE | 223 / 8 | 1,091 / 53 | 1.64138 | 1.64047 | +0.00091 |
| G-T | 13 / 2 | 2,501 / 18 | 1.57008 | 1.56967 | +0.00041 |
| T-TE | 125 / 3 | 1,101 / 20 | 1.66499 | 1.66510 | -0.00011 |
| G-TE | 100 / 3 | 536 / 13 | 1.66128 | 1.66241 | -0.00113 |

For WR-TE, the 95% game-cluster bootstrap interval for RMSE improvement was
approximately [-0.00010, 0.00179]; the pair-cluster interval was
[0.00029, 0.00175]. These are conditional on the fitted models and each
resamples one cluster type at a time; they do not capture all dependencies
or training uncertainty. The game interval includes zero, and the magnitude
is very small. We should not infer a deployable pairing effect.

The G-T 2023 training sample contains only **13 plays from two pairs**, making
its tuning particularly unreliable. For all four groups, the selected
individual and pair models used the strongest tested regularization value.

### New combinations

- WR-TE had **15 test plays from two new pairings of previously seen players**.
- G-T, T-TE and G-TE had **no** test plays with a new pairing of two
  previously seen players.
- Test plays with at least one previously unseen player exist in all four
  groups, but do not validate recommendations for specific unobserved
  combinations.

## Coverage limits

The competition player cohort contains no quarterbacks and only one
roster-position running back. We found no eligible WR-RB or TE-RB pairs under
the same regular-season shotgun criteria. Therefore this study cannot test
QB-WR or those RB pairings using both players' cohort Combine tracking.

Tracking coverage for the selected drills is 106/106 WRs, 41/42 TEs, 50/51
guards and 50/50 tackles. The result file records exclusions by season.

Other limitations from the receiver study remain: outcomes reflect
quarterback play, play calling, opponents and the rest of the lineup;
coaches choose historical combinations non-randomly; and observed
performance does not establish what would have happened with a replacement.
The analyses do not use nflverse participation or model defensive pairs.

## Reproduce

Run the command in [README.md](README.md). The machine-readable
[results](cross-position-output/results.json) contain season counts, all
model metrics, bootstrap intervals and subgroup metrics. Per-play predictions
and derived tracking features are in
[cross-position-output/](cross-position-output/).
