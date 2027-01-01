# nflverse quarterback-receiver analysis

## What the additional data contributes

The [nflverse participation data](https://nflreadr.nflverse.com/reference/load_participation.html)
lists players on the field for a play. This lets us pair a competition-cohort
receiver with a quarterback even though quarterbacks are not included in the
competition's tracked-player cohort.

The linked [players_components release](https://github.com/nflverse/nflverse-data/releases/tag/players_components)
contains a player-ID crosswalk. The downloaded component file mapped 458 of
the competition's 510 players. The newer
[unified players release](https://github.com/nflverse/nflverse-data/releases/tag/players)
mapped all 510 uniquely, so we used that file. These figures are for the
downloaded versions and can change when nflverse updates its data.

For regular-season competition plays, all 92,318 distinct play keys joined to
2023-2025 participation records. Team abbreviations require normalization:
the Rams appear as `LAR` in the competition data and `LA` in some nflverse
records. A matching play key does not itself prove a valid lineup; the study
also checks that the receiver is listed on offense and that there is exactly
one player labeled QB.

## Sample and exclusions

We used regular-season shotgun plays with nonmissing EPA, no nullification,
exactly one competition-cohort receiver on offense, one QB in nflverse's
offensive lineup, and valid receiver Combine tracking. Other receivers outside
the competition cohort can also be present. The QB is identified by its
participation position label; this does not prove a pass was thrown to the
receiver or that the two directly interacted.

Among 17,160 candidate plays, one had a receiver missing from the nflverse
offense list and 46 did not have exactly one QB. Those 47 were excluded. No
candidate plays had missing play matches, lineup alignment errors, or team
mismatches after normalization. No further plays lacked the selected receiver
tracking.

| Season | Plays | QB-WR pairs | QBs | Cohort WRs |
|---|---:|---:|---:|---:|
| 2023 | 5,017 | 66 | 56 | 29 |
| 2024 | 6,001 | 103 | 64 | 53 |
| 2025 | 6,095 | 129 | 68 | 65 |

These are season-specific counts. The sample and football question differ
from the earlier WR-WR analysis, so its counts are not directly comparable.

## Analysis

We compare ridge regressions predicting team EPA:

1. **Context:** pre-snap situation, offense team and opponent.
2. **Individual:** context, receiver Combine tracking traits, and separate
   quarterback and receiver identity indicators.
3. **Pair:** the individual model plus a QB-WR pair identity indicator.

The receiver features come from the same two Combine drills as the prior
receiver study. The QB has no competition Combine tracking; its contribution
here is represented by its identity, not a pre-draft movement profile.

Regularization was selected on 2024 after fitting on 2023; models were refit
on 2023-2024 and evaluated on 2025. All selected the strongest tested
regularization value. The 2025 data were previously inspected in other
analyses, so this is exploratory rather than an untouched confirmatory test.

## Results

| Model | 2025 RMSE | 2025 MAE |
|---|---:|---:|
| Context | 1.652628 | 1.211956 |
| Individual | 1.651590 | 1.212216 |
| Pair identity | 1.651497 | 1.212007 |

Lower is better. The pair model's RMSE improvement over the individual model
was **0.000093 EPA per play**, very small relative to overall prediction
error. The 95% game-cluster bootstrap interval for that improvement was
approximately [-0.000092, 0.000266]; the pair-cluster interval was
[-0.000138, 0.000305]. Both include zero. They keep the fitted models fixed
and resample one type of cluster at a time, so they do not capture all
dependence or training uncertainty.

The 2025 sample includes 2,847 plays from 37 previously observed pairs, 1,253
plays from 33 new pairs of previously observed players, and 1,995 plays from
59 pairs with at least one new player.

**Important:** an unseen pair identity has no estimated pair-specific
coefficient. The model cannot infer a new QB-WR pair's chemistry from that
indicator. Predictions for new pairs rely on the other features.

## Interpretation and limitations

The added data makes broader observational research possible, but this test
still does **not** justify ranking combinations for a coach. The outcome is
for the entire offense; lineups and play calls are not randomized; QB and WR
identities can be confounded with teams and schemes; and the sample only
contains tracked cohort receivers. On-field presence does not establish a
direct interaction or the result under an alternative pair.

Possible next steps include comparing receiver-specific route or separation
outcomes where available, incorporating **past-only** QB and player
performance, and evaluating on genuinely independent future data. Any
candidate recommendation would need validation under comparable conditions.

## Attribution and reproduction

2023-2025 participation is **FTN Data via nflverse**, distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); competition
data has its own license and rules. See [README.md](README.md) for download
and execution instructions. The machine-readable
[results](nflverse-qb-wr-output/results.json) include subgroup metrics and
join counts.
