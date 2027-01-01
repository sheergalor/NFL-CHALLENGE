# Measured-player set network

## Result

Using only players with selected Combine tracking as player inputs, the set
network did **not show a consistent predictive benefit** from adding their
individual physical traits. Across three initializations the change in 2025
RMSE was very small, and all three game-bootstrap intervals included zero.
The tested networks also had higher RMSE than the simpler measured-player
identity ridge model.

This does not show that traits or player combinations do not matter. The
outcome reflects all 11 offensive players, most of whom are not represented
as player inputs, and the 2025 results are exploratory.

## Sample and data

The study starts from the valid offensive-play sample described in
[offense-lineup-findings.md](offense-lineup-findings.md), then keeps plays
with **at least two players** with valid selected position-specific Combine
tracking. The tracked positions are WR, TE, guard, tackle and center.
Other cohort positions, including the small number of RB and FB players,
are not included in this experiment.

| Season | Plays | Games | Exactly 2 measured | 3 or more measured |
|---|---:|---:|---:|---:|
| 2023 | 3,720 | 171 | 3,452 | 268 |
| 2024 | 12,053 | 258 | 7,549 | 4,504 |
| 2025 | 17,962 | 269 | 9,996 | 7,966 |

These are not all NFL plays. Only recent competition-cohort players with
valid tracking are measured; selection and coverage vary substantially by
season. The 2025 subset differs from the earlier all-lineup study, so their
absolute RMSE values should not be compared as if measured on the same plays.

The study uses all 11 nflverse offensive participants to **validate lineup
membership**, but the models use player identities and traits only for the
selected measured players. All models additionally receive game situation,
offense, opponent, formation and counts of measured players by role.

The 2025 sample includes 14,802 plays with measured players from at least
two distinct positions. For example, 2,401 plays contain measured guards and
wide receivers as their only measured position types, and 801 contain
measured tight ends and wide receivers as their only measured position types.
Other, unmeasured positions may be on those plays. These counts do not
establish that a particular cross-position combination works well.

## Models

The set network encodes each measured player using position, identity and
trait-availability indicators. When traits are enabled it also receives
that player's individual Combine measurements: drill speed, acceleration,
initial speed change and turning rate, plus available 40-yard time, 10-yard
split, height and weight. Missing values are imputed using training players
only. Role-specific drills differ, and positions identify the drill used.

A shared player encoder and masked mean pooling make predictions invariant
to the order in which the measured players are listed. During training,
20% of known player IDs are randomly replaced with an unknown-player token,
so that token receives training. Counts and availability indicators are
present in both trait and no-trait versions.

The comparison also includes:

- **Context ridge:** situation, teams, formation and measured-player counts.
- **Measured-identity ridge:** context plus measured-player identities.
- **Measured-identity ridge + traits:** adds role-group averages of the
  measured players' traits. This baseline does not use per-player traits.

The network is a single tested architecture, not an exhaustive search.
For each of three random seeds and each trait setting, training uses 2023,
early stopping uses 2024, and the selected number of epochs is refitted on
2023–2024 before evaluation on 2025. The selected epochs ranged from 1 to 5.
The small 2023 training sample and the larger refit sample are important
limitations. Ridge penalties are also selected on 2024.

## 2025 results

Lower RMSE and MAE are better, in EPA per play.

| Model | Physical traits | RMSE | MAE |
|---|---|---:|---:|
| Context ridge | No | 1.52592 | 1.07441 |
| Measured-identity ridge | No | 1.52535 | 1.07364 |
| Measured-identity ridge | Group averages | 1.52508 | 1.07069 |
| Set network, seed 11 | No | 1.52603 | 1.07577 |
| Set network, seed 11 | Individual | 1.52623 | 1.07680 |
| Set network, seed 42 | No | 1.52715 | 1.07500 |
| Set network, seed 42 | Individual | 1.52685 | 1.07344 |
| Set network, seed 2027 | No | 1.52735 | 1.07314 |
| Set network, seed 2027 | Individual | 1.52672 | 1.07611 |

| Network seed | RMSE improvement from traits | Game-bootstrap 95% interval |
|---|---:|---:|
| 11 | -0.00021 | [-0.00120, 0.00082] |
| 42 | 0.00030 | [-0.00079, 0.00139] |
| 2027 | 0.00063 | [-0.00059, 0.00178] |

Improvement is no-traits RMSE minus with-traits RMSE. The comparisons include
independently trained models and potentially different selected epoch
counts. The bootstrap resamples games while keeping fitted models fixed; it
does not capture all team and player dependence, training uncertainty or
model selection.

Of the 2025 plays, 3,618 used a measured-player set observed during
2023–2024, 1,205 used a new set of previously observed measured players,
and 13,139 included a measured player unseen in the selected training
plays. "Unseen" refers to this sample, not necessarily to the player's NFL
career. Detailed subgroup results are in
[results.json](measured-set-output/results.json).

## Interpretation and limitations

The network can learn nonlinear patterns across measured players, but a
prediction improvement alone would not demonstrate synergy or justify
changing a lineup. Coaches select lineups and plays for reasons not fully
observed here, and all unmeasured teammates and the opposing defense can
affect EPA. The 2025 season was already inspected in prior studies and is
not an untouched final test.

A stronger next test would require genuinely independent later plays with
compatible lineup and outcome data, and ideally a more specific football
outcome. Any decision-support use would still need counterfactual and
selection-bias evaluation.

## Reproduce and attribution

See [README.md](README.md) for the command. The output contains
[results.json](measured-set-output/results.json) and
[test_predictions.csv](measured-set-output/test_predictions.csv).

Participation data is FTN Data via nflverse under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
competition data has its own license and rules.
