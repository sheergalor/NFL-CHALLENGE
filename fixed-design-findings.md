# Corrected-design re-run: what the data shows once the setup faults are fixed

## Why this re-run

The [audit of the first six studies](README.md#corrected-design) found that
their null results were mostly attributable to the setup, not the data:

1. The route/wave-drill "speed" features barely tracked athleticism
   (r ≈ −0.05 to −0.46 with the official 40 time).
2. Team EPA per play is ~99.8% noise relative to pre-snap information, so a
   real player effect could not move RMSE measurably.
3. 81% of test plays involved players absent from training.
4. Ridge penalties always hit the grid edge; 2023 training samples were tiny.

This re-run fixes each: features come from the **40-yard-dash tracking** and
are validated on load (r = −0.83 to −0.92 with official 40 times, 222 of 269
offensive cohort players); outcomes are **player-specific** (`separation_at_pass_forward`
per route, `pressure_allowed` per pass-block snap, YAC over expected per
reception); the unit is the **player-season** or **pair-season**; role is
controlled (`nfl_position`, slot share); the penalty grid is wider and tuned by
inner grouped CV; players are never split across train and test folds.

Everything remains observational. Lineups and play calls were chosen by
coaches; nothing here is a causal estimate or a lineup recommendation.

## Study A — individual traits vs the player's own outcome

Replaces the full-lineup, ridge/tree/MLP and measured-set studies' individual
component. Script: `player_outcome_study.py`; output `fixed-player-output/`.

| Outcome | Player-seasons | Split-half reliability (odd/even weeks) | Role-only RMSE | Role + traits RMSE | Improvement [player-bootstrap 95%] |
|---|---:|---:|---:|---:|---:|
| Receiver separation at release (yd) | 164 (90 players) | **0.62** | 0.4321 | 0.4220 | +0.0100 [−0.022, +0.034] |
| Receiver YAC over expected (yd) | 108 (62) | 0.21 | 0.9944 | 1.0120 | −0.0175 [−0.039, +0.006] |
| Lineman pressure-allowed rate | 109 (65) | 0.33 | 0.0246 | 0.0273 | −0.0027 [−0.006, +0.0003] |

Temporal check (train 2023–24, test 2025): separation improvement +0.0185
[−0.010, +0.045]; pressure −0.0032 [−0.0057, −0.0007]; YAC −0.042 [−0.16, +0.08].

Within-position correlations worth noting (descriptive; many comparisons):

| Position | Trait | n | Spearman r | p |
|---|---|---:|---:|---:|
| WR | height → separation | 121 | **−0.45** | < 0.001 |
| WR | weight → separation | 121 | **−0.46** | < 0.001 |
| WR | dash max speed → separation | 108 | +0.20 | 0.038 |
| WR | dash max speed → YAC over expected | 71 | −0.34 | 0.003 |
| C | weight → pressure rate | 15 | −0.55 | 0.034 |

**Reading.** Separation is a genuinely stable receiver attribute (reliability
0.62), and conventional size measures predict it strongly within WRs: bigger
receivers get less separation at the throw. This is a real pattern, though it
may partly reflect role (boundary/contested-catch usage) rather than the trait
itself; slot share is controlled, route type is not. The multivariate trait
model improves held-out prediction by 2–6% but with ~160 player-seasons the
interval still includes zero. For YAC and pressure, the outcomes themselves are
only weakly reliable at these sample sizes, and adding ten traits overfits
(the penalty tuner correctly shrinks them out). The faster-WR/lower-YAC
correlation most likely reflects usage (deep targets, less run-after-catch),
not ability.

## Study B — pair synergy as a measurable quantity

Replaces the WR–WR, cross-position and QB–WR pair studies. Script:
`pair_synergy_study.py`; output `fixed-pair-output/`.

**Method.** For each pair of cohort players who share ≥ 30 plays with an
outcome, and who each have ≥ 30 plays *apart* in the same season, the pair
effect is: mean standardised outcome on shared plays − mean of the two
players' apart-play means. Outcomes are z-scored within position-season
(pressure sign-flipped so higher is better). If pair effects are real and
stable, the effect computed on odd weeks should correlate with the effect on
even weeks across pairs. A synthetic test confirms the method recovers an
injected synergy and returns ≈ 0 for additive players.

| Pair type | Pair-seasons | Effect SD (z) | Pairs with both halves | Odd/even r | p |
|---|---:|---:|---:|---:|---:|
| WR–WR | 34 | 0.18 | 25 | **+0.39** | 0.052 |
| WR–TE | 33 | 0.13 | 23 | +0.23 | 0.30 |
| G–T | 11 | 0.08 | 5 | — | — |
| T–TE | 14 | 0.09 | 11 | −0.43 | 0.19 |
| G–TE | 10 | 0.11 | 6 | — | — |
| **All cohort pairs pooled** | 102 | | 70 | +0.15 | 0.21 |

QB–WR (via nflverse participation; outcome = completion rate on targets):

| Version | Pair-seasons | Both halves | Odd/even r | p |
|---|---:|---:|---:|---:|
| One-way: WR with this QB − WR with other QBs | 39 | 25 | +0.55 | 0.005 |
| Two-way: also removes QB's rate to other cohort WRs | 14 | 7 | +0.78 | 0.039 |
| (same 7 pairs, one-way) | | 7 | +0.28 | — |

**Reading.** Pooled across cohort pairs there is **no reliable pair effect**
(r = 0.15, n.s.): whatever deviation a pair shows in odd weeks does not
predict its deviation in even weeks. WR–WR alone is borderline (r = 0.39,
p = 0.05, 25 pairs) and deserves a follow-up rather than a conclusion. Linemen
pairs have too few qualifying pair-seasons because linemen rarely play apart.

The QB–WR one-way effect is reliable but is largely a **QB-quality effect**: a
receiver's "other QBs" are typically backups. Removing the QB's own baseline
leaves only 7 testable pairs; they replicate strongly (r = 0.78) where the
one-way measure for the same pairs does not (r = 0.28), which is consistent
with a genuine pair component but is far too small a sample to claim one.

Trait associations with pair effects: 50 tests were run. One stands out —
WR–WR pairs whose 1-second burst speeds differ more have larger positive pair
effects (Spearman +0.64, p = 0.0002, n = 29). That survives a per-pair-type
Bonferroni correction but is a single finding from a screen, and should be
treated as a **hypothesis to test on new data**, not a result.

## Study C — do measured teammates' traits matter? (replaces lineup/set/NN)

Route plays by cohort receivers (37,790 plays, 115 receivers, 17,203 with at
least one other cohort receiver on the field). Outcome: the receiver's own
separation at release. 5-fold CV grouped by game.

| Model | Own traits RMSE | + teammate features RMSE | Improvement [game-bootstrap 95%] |
|---|---:|---:|---:|
| Ridge | 2.1480 | 2.1479 | +0.0002 [−0.0003, +0.0007] |
| Extra trees | 2.1439 | 2.1448 | −0.0009 [−0.0027, +0.0009] |

Predict-the-mean RMSE is 2.159. Neither model gains from the number or dash
speed of other measured receivers, or the number of measured linemen. Unlike
the earlier EPA studies, this test has power: the interval width is ~0.1% of
RMSE on a player-specific outcome. With only 2–3 of the 11 offensive players
measured, however, "teammate context" is still a thin description of the
lineup, so this rules out a large effect of *measured-cohort* teammates, not of
lineups in general. A neural network was not re-fitted here: with ~160
player-seasons (Study A) or ~100 pair-seasons (Study B) it cannot outperform
ridge, and on the 37,790-row problem the tree ensemble already captures
nonlinearity without improving on ridge.

## Bottom line: setup fault or no pattern?

| Original claim tested | Original verdict | Corrected verdict |
|---|---|---|
| Combine traits predict on-field performance | Not detected (setup fault) | **Yes, for receiver separation** — size strongly, speed modestly. Not detected for pass protection or YAC. |
| Player quality is stable enough to model | Never tested | **Yes** for separation (0.62), weakly for pressure (0.33), barely for YAC (0.21). |
| Pair synergy exists as a stable quantity | Not detected (setup fault) | **Not detected when pooled** (r = 0.15). WR–WR borderline; QB–WR suggestive after removing QB quality but n = 7. |
| Traits explain which pairs work together | Not detected (setup fault) | One screen hit (WR–WR burst-speed difference); needs replication. |
| Measured teammates change an individual's outcome | Not detected (setup fault) | **Not detected, now with adequate power.** |

So: the earlier nulls on *individual* traits were a setup fault — the data does
contain the pattern. The nulls on *synergy* are now better-founded: with valid
features, a reliable outcome and a method proven to detect injected synergy,
the pooled pair effect does not replicate across weeks. That is evidence that
stable pair synergy, as measurable in this data, is small relative to noise —
not proof it is absent, especially for QB–WR and WR–WR where the samples are
too thin to close the question.

## Reproduce

```sh
python player_outcome_study.py /path/to/extracted-data --output-dir fixed-player-output
python pair_synergy_study.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir fixed-pair-output
python -m unittest -v test_fixed_design
```

Participation data is FTN Data via nflverse under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); competition
data has its own license and rules.
