# League-wide QB–receiver synergy (nflverse play-by-play)

## Question

Is quarterback–receiver "chemistry" a stable, measurable quantity once each
player's own quality is removed? The earlier cohort-only test had 7 usable
pairs. This uses every NFL target from 2023–2025.

## Data

nflverse play-by-play, regular season, pass attempts with an identified passer
and receiver, excluding sacks, spikes, kneels and two-point tries. Outcomes:
**CPOE** (completion percentage over expected, which already adjusts for throw
difficulty) and **EPA per target**.

| Season | Targets | QBs | Receivers | Any pair | Identifiable pairs |
|---|---:|---:|---:|---:|---:|
| 2023 | 17,483 | 102 | 482 | 918 | 145 |
| 2024 | 17,013 | 99 | 494 | 883 | 126 |
| 2025 | 16,609 | 92 | 502 | 914 | 116 |

A pair is **identifiable** only if the QB has ≥ 15 targets to other receivers
*and* the receiver has ≥ 15 targets from other QBs (otherwise the pair's
interaction is absorbed into a player's main effect). That leaves 387
pair-seasons, median 30 targets each; 50 involve a competition-cohort receiver.

## Method

For each identifiable pair, fit an additive model `outcome ~ QB + receiver`
on all of that season's targets **except the pair's own**, then pair effect =
mean of the pair's outcomes − the model's prediction. Reliability is tested by
recomputing on odd and even weeks separately and correlating across pairs, and
by comparing the same pair across consecutive seasons. A shuffle control
permutes receivers within each QB-season (destroying real pairings) and reruns
everything. Synthetic tests confirm the method returns ≈ 0 for additive players
and recovers an injected +10-point effect on the correct pair.

## Results

| Outcome | Pairs with both halves | Odd/even r | p | Sign agreement | Shuffle-control r | Consecutive-season pairs | Cross-season r |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPOE | 267 | **+0.04** | 0.54 | 53% | +0.06 | 19 | −0.38 (n.s.) |
| EPA/target | 267 | +0.13 | 0.03 | 50% | −0.04 | 19 | 0.00 |

Robustness: CPOE Spearman +0.05; target-weighted +0.04; pairs with ≥ 40 targets
(n = 115) +0.05. EPA's +0.13 drops to +0.04 among ≥ 40-target pairs and to
+0.10 when weighted; its odd/even sign agreement is exactly chance.

The "true synergy variance" estimator (observed between-pair variance minus
mean sampling variance) reports ~8.5 CPOE points on real data — **but ~9.1 on
the shuffled data**. The estimator is biased upward by the additive model's
own estimation error, so the real-data value carries no evidence of synergy.
Reported for transparency; do not quote it as an effect size.

## Interpretation

With 267 pairs — nearly forty times the earlier 7-pair sample — a QB–receiver pair's
deviation from additivity in odd weeks does not predict its deviation in even
weeks (r ≈ 0.04 for CPOE). Sign agreement is at chance. The weak EPA signal
does not survive restriction to high-volume pairs or cross-season replication.
The shuffle control behaves as expected, and synthetic tests show the pipeline
would have found a real effect. **Within this design, stable QB–receiver
synergy is not detectable**; whatever exists is small relative to 30-target
sampling noise.

Two limitations bound that conclusion:

1. **Identifiability selects for disrupted situations.** A receiver with one
   QB all season cannot be evaluated. Identifiable pairs come from teams with
   QB changes (injury, benching), so long-tenured, stable partnerships — where
   chemistry is most plausible — are mostly excluded. Cross-season comparison
   partially addresses this but only 19 pairs qualify.
2. **Targets are chosen, not assigned.** A QB throws to the receiver he trusts
   in that situation; CPOE adjusts for throw difficulty but not for the
   decision to throw. Selection can mask or mimic synergy.

## What this means for the synergy research line

- The earlier cohort-only "QB–WR two-way r = 0.78 (n = 7)" should be treated
  as the small-sample fluctuation it looked like.
- Stable chemistry, if it exists, is not visible at the single-target level in
  one season. A design that can see it would need multi-season tenure
  tracking with within-pair variation (e.g., receiver traded mid-career) or
  within-play detail (route, coverage, timing) rather than target outcomes.
- Resources are better spent on **strategy fit** (route combinations,
  personnel groupings — things a coach chooses per play) than on searching
  for latent pair chemistry in outcome data.

## Reproduce

```sh
for y in 2023 2024 2025; do
  curl -fsSL -o /path/to/nflverse/play_by_play_$y.parquet \
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_$y.parquet"
done
python league_qb_wr_synergy.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir league-qb-wr-output
python -m unittest -v test_fixed_design
```

Per-pair effects (with cohort flags for later trait analysis) are in
`league-qb-wr-output/pair_effects_cpoe.csv` and `pair_effects_epa.csv`.
Play-by-play data via nflverse (nflfastR); see nflverse for licence terms.
