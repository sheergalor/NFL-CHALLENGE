# Offensive lineups and Combine physical traits

## Result

In this exploratory test, adding the chosen Combine traits and their
formation/cross-position interactions did **not** improve overall 2025
predictions of offensive expected points added (EPA). Adding an exact
lineup-and-formation indicator also did not improve them.

This is not evidence that physical traits or lineup fit do not matter. It
means this particular observational analysis did not identify a reliable
incremental predictive benefit. It cannot determine which lineup a coach
should use.

## Data and sample

We join competition plays and Combine data to nflverse's offensive
participation. Each included play:

- Is a non-nullified 2023-2025 regular-season play with recorded EPA and
  formation.
- Has 11 distinct offensive participants in nflverse.
- Has at least one tracked competition-cohort wide receiver, tight end,
  guard, tackle or center on offense.
- Has valid selected Combine tracking for every such cohort player on the
  play, and those players appear in the nflverse offensive lineup.

The unit of analysis is a **play**, not the whole game or 53-player roster.
The 11 participants are inferred from nflverse; they do not have complete
Combine tracking. A team's defense and other players are not included.

Of 72,822 candidate plays, 12 had an invalid lineup, 51 had a cohort player
missing from the nflverse lineup, and 538 lacked a valid selected tracking
attempt. The remaining 72,221 were included. The `LA` / `LAR` team
abbreviation difference was normalized during the join.

| Season | Plays | Games | Distinct 11-player lineups |
|---|---:|---:|---:|
| 2023 | 18,273 | 264 | 5,843 |
| 2024 | 24,217 | 272 | 7,749 |
| 2025 | 29,731 | 272 | 9,813 |

These are season-specific counts. The selection favors plays involving recent
prospects; findings do not cover all NFL plays.

## Physical traits

For tracked players, the analysis summarizes:

- 90th-percentile speed and reported acceleration.
- Speed change during the first second of the recorded drill.
- 90th-percentile direction-change rate.
- 40-yard time, 10-yard split, height and weight when available.

Tracking comes from receiver slant-route, tight-end flat-route and
offensive-line five-yard wave drills. These are different drills, so
cross-position comparisons are approximate. We average each trait within
tracked WR, TE and offensive-line groups; these are **not averages for every
player on the field**. Conventional measurements can be missing: group means
use available measurements, and remaining missing values are imputed using
training data with missingness indicators. The
[results file](offense-lineup-output/results.json) records per-season
coverage.

For 2025, 11,643 included plays have at least one tracked WR, 3,906 have a
tracked TE and 26,907 have a tracked lineman. Groups overlap.

## Models and evaluation

Each ridge model uses pre-snap context, offense team, opponent, formation and
the number of tracked players per role. We compare progressively richer
models:

1. **Context:** situation and formation.
2. **Individual:** context plus 11 player identity indicators.
3. **Individual + physical:** adds tracked-player group-average Combine traits.
4. **Formation-dependent players:** adds player-by-formation indicators.
5. **Physical interactions:** adds selected trait-by-formation and
   cross-role trait-product features.
6. **Exact lineup:** adds an indicator for the full 11-player lineup in that
   formation.

Player identity indicators estimate associations, not independent player
skill or causal contributions. Formation is a coarse strategy proxy, not a
playbook design. The interaction model can learn formation-dependent effects
and selected trait combinations, but its products do not prove player
chemistry.

Each model selects ridge regularization on 2024 after fitting on 2023, then
refits on 2023-2024 and evaluates on 2025. All selected 1,000, the strongest
value in the tested grid; tuning at a grid boundary is a limitation. The
2025 data were already inspected in prior analyses, so the results are
exploratory rather than an untouched confirmatory test.

## 2025 results

Lower RMSE and MAE are better, in EPA per play.

| Model | RMSE | MAE |
|---|---:|---:|
| Context | 1.45465 | 1.00670 |
| Individual | 1.45537 | 1.00877 |
| Individual + physical | 1.45566 | 1.00821 |
| Formation-dependent players | 1.45624 | 1.00873 |
| Physical interactions | 1.45748 | 1.00916 |
| Exact lineup | 1.45748 | 1.00914 |

Adding physical main effects to the individual model changed RMSE by
**-0.00028** when improvement is defined as baseline RMSE minus richer-model
RMSE; negative means the richer model was worse. The game-cluster bootstrap
95% interval was approximately [-0.00115, 0.00062], including zero.

Adding physical interactions to the formation-dependent player model changed
RMSE by **-0.00124**. The game-cluster interval was approximately
[-0.00201, -0.00045]. Both effects are very small compared with overall
prediction error. Bootstrap intervals keep models fixed and resample only
one cluster type at a time; they do not capture all team, player, fitting or
model-selection uncertainty.

## Can it handle a new lineup?

Among the 29,731 test plays:

- 194 used a lineup-formation combination observed during 2023-2024.
- 58 used a known lineup in a formation not observed with that lineup.
- 5,346 used a new lineup whose players had all appeared in training.
- 24,133 used a new lineup with at least one player unseen in training.

An unseen exact lineup-formation has no estimated exact-lineup coefficient.
The model can still use known individual, formation and physical-trait
features, but this is not evidence that it can rank untried combinations.
Formation-specific and lineup-group metrics are in the
[results file](offense-lineup-output/results.json).

## Limitations and next steps

EPA reflects the quarterback, opposing defense, play call, coaching,
conditions and many other factors. Historical lineups are selected by
coaches rather than randomized. The models cannot observe what would have
happened with another lineup in the same situation, and no counterfactual
lineup recommendations are validated.

A more targeted next study could focus on a football mechanism such as
pass-protection pressure for offensive lines, with role and matchup
information, then validate on genuinely independent future data. It would
still need to address selection bias and incomplete tracking.

## Reproduce and attribution

See [README.md](README.md) for the command and data setup. The machine-readable
[results](offense-lineup-output/results.json) include join counts, physical
trait coverage, all model comparisons and subgroup metrics.

2023-2025 participation is **FTN Data via nflverse** under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); competition
data has its own license and rules.
