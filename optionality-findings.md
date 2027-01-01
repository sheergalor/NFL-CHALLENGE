# Do player parameters modulate route×route synergy? Who unlocks the most of it?

## Question

The route-combination effect replicates ([strategy-fit-findings.md](strategy-fit-findings.md)),
but the assignment test showed Combine traits do not pick who runs which leg.
Two sharper questions remain:

1. **Modulation.** Does a receiver's Combine/usage profile change the *size*
   of a replicated route×route effect he is part of — as the focal receiver or
   as the partner?
2. **Strategic optionality.** How many replicated, positive combinations does a
   receiver actually unlock, and does the Combine predict that?

## Method

Residuals come from the own-only model (identity, own route, alignment,
formation, down, distance, coverage), out-of-fold by game. Interactions are
estimated per own-route × partner-route cell with both marginals removed,
**separately on odd and even weeks**. A cell *replicates* if the halves agree
in sign and the mean |effect| ≥ 0.15 yd with ≥ 30 plays per half. Each play is
assigned the cell effect γ from the **other** half (cross-fitted), so no play
sees an estimate that used its own outcome.

Modulation regression on plays in cells:
`residual ~ γ + γ × z(own parameter) + γ × z(partner parameter)`, with
parameters = dash max speed, 1-s burst, height, weight, 3-cone, shuttle, slot
share (own) and dash speed, burst, height, weight (partner). Intervals from
2,000 game-cluster bootstraps; prediction check by grouped CV; shuffle control
permutes parameters across plays while leaving γ attached.

Optionality per receiver (≥ 50 route plays): **repertoire** = routes run on
≥ 5% of his plays (≥ 10 plays); **accessible** = replicated positive cells
whose own-route is in his repertoire; **magnitude** = their summed γ.

## Results

### Replicated cells

24 of 73 cells replicate (3,378 plays; 12,346 plays in any cell; 105
receivers). Cross-fitted γ predicts out-of-half residuals in replicated cells:
slope 0.64 [0.24, 1.05] (1.0 = perfect replication), RMSE gain over no cell
effect +0.017 [+0.007, +0.028]. On all 73 cells the slope is 0.39 and the gain
+0.002 [0.000, +0.004] — the non-replicated cells are mostly noise, as the
rule intends.

Positive replicated cells by focal route (summed γ, yards): FLAT 1.74 (four
cells: partner POST +0.58, IN +0.50, GO +0.44, HITCH +0.22), HITCH 0.50, OUT
0.47, CORNER 0.23, GO 0.18, SLANT 0.16, CROSS 0.15.

### Modulation — null

| Set | Plays | Modulation vs γ alone (RMSE gain) | 95% CI | Shuffle control |
|---|---:|---:|---:|---:|
| Replicated cells | 3,378 | −0.0025 | [−0.0099, +0.0049] | −0.0100 |
| All cells | 12,346 | −0.0010 | [−0.0034, +0.0012] | −0.0024 |

No γ × parameter coefficient excludes zero for any real parameter, own or
partner. The only terms that do are the **missing-dash-tracking** indicators
(47 of 269 cohort players lack 40-yard-dash tracking); that is a data-coverage
artefact, not a trait. The synergy magnitude is a property of the **route
pair**, not of who is running it.

### Optionality — real, reliable, and driven by role rather than Combine

92 receivers scored. Repertoire size has split-half reliability **0.70**;
mean 7.2 routes (SD 1.6). Accessible replicated positive cells: mean 7.4
(SD 2.3), range 2–11; summed magnitude mean 2.06 yd (SD 0.90).

Across all receivers, optionality correlates with **weight ρ = +0.52, height
+0.44, dash speed −0.44**. That is entirely position: TEs access 9.8 cells
(3.1 yd) versus WRs 6.6 (1.7 yd) because the FLAT row holds half the replicated
positive synergy and TEs run flats.

| Within position | n | dash speed | height | weight | slot share |
|---|---:|---:|---:|---:|---:|
| WR | 68 | −0.05 | +0.01 | +0.09 | **+0.33 (p = 0.007)** |
| TE | 24 | +0.08 | +0.10 | −0.09 | +0.28 (n.s.) |

Within WRs, weight given slot share: ρ = −0.01. **No Combine parameter
predicts optionality within a position.** What does is *slot share* — where
the coach lines him up — and, trivially, play volume (repertoire size vs
route plays ρ = 0.55).

A trait-modulated optionality score is also written to the output for
completeness, but it is built on modulation coefficients that did not differ
from zero and should not be used.

## Reading

- **Route×route synergy is assignment-level, not player-level.** Its size does
  not scale with the focal receiver's speed, size or agility, nor with the
  partner's. The same flat/post pairing yields the same ~0.5 yd whoever runs it.
- **Strategic optionality is a coherent, measurable roster quantity** — a
  receiver's repertoire is a stable attribute (0.70) and it maps onto a
  concrete set of replicated combinations. But it is **determined by usage**
  (position, slot deployment, volume), which the coaching staff chooses; the
  Combine does not predict it within position.
- For roster construction this means: optionality is something a team
  *creates* by how it deploys a receiver, not something it can *buy* off a
  Combine profile. The Combine link to synergy remains indirect — size
  predicts separation generally, routes decide the synergy.

Limits: replicated cells come from 2023–25 with most weight on 2024–25; the
0.15-yd threshold and the 5% repertoire rule are choices; slot share is
observed usage, not an assigned treatment; the 2025 season has been inspected
repeatedly. The repertoire→cell mapping treats a route as "accessible" if run
at all, not at a given quality.

## Reproduce

```sh
python optionality_study.py /path/to/extracted-data --output-dir optionality-output
python -m unittest -v test_fixed_design
```

Outputs: `route_cells.csv` (per-cell odd/even interactions and replication
flag), `optionality_scores.csv` (per-receiver repertoire, accessible cells,
magnitude, parameters), `results.json`.
