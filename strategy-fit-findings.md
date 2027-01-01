# Strategy fit: route combinations and adjacent linemen

Steps 2 and 3 of the synergy line. Step 1 ([league-qb-wr-findings.md](league-qb-wr-findings.md))
found no stable QB–receiver chemistry. These two studies ask a different
question: do **combinations of assignments** — what a coach chooses per play —
change an individual's outcome?

## Step 2 — Route combinations (receivers)

### Sample and method

Plays with exactly two competition-cohort receivers running routes, both with
a measured separation at pass release: **6,618 plays, 13,236 focal
receiver-plays, 105 receivers, 126 distinct route pairs** (2023: 1,076 rows;
2024: 5,020; 2025: 7,140).

Outcome: the focal receiver's `separation_at_pass_forward`. The baseline
("own-only") ridge model includes the receiver's identity, own route,
alignment (wide/slot/TE), formation, down, distance, coverage family and
coverage type. Nested models add the partner's route, the own×partner route
combination, and the partner's validated Combine traits (dash speed, size) plus
a vertical-partner × partner-speed term. 5-fold CV grouped by game. A shuffle
control permutes partner features across plays with the same own route.

Separately, out-of-fold residuals from the own-only model are averaged in each
own-route × partner-route cell (≥ 30 plays in both odd and even weeks; 73
cells). Both marginals are removed by weighted additive fitting, and the
remaining **interaction** is compared between odd and even weeks. Its null
distribution comes from 200 partner-route permutations.

### Results

Prediction (RMSE, yards; predict-the-mean 2.189):

| Model | RMSE | Step gain | Game-bootstrap 95% | Shuffle-control gain |
|---|---:|---:|---:|---:|
| Own only | 1.9523 | | | |
| + partner route | 1.9506 | +0.0017 | [−0.0002, +0.0037] | −0.0017 |
| + own×partner route combination | 1.9498 | +0.0008 | [−0.0038, +0.0054] | −0.0053 |
| + partner Combine traits | 1.9502 | −0.0004 | [−0.0015, +0.0006] | −0.0005 |
| Extra trees, same features | 1.9471 | +0.0031 | [−0.0073, +0.0133] | |

Partner-route main effect (residual separation for the focal receiver, yards):
partner POST +0.20, GO +0.11, IN/SLANT +0.04, HITCH −0.03, CORNER/OUT −0.06,
CROSS −0.09, **FLAT −0.18**. Odd/even reliability of these nine marginals: 0.70.

Route × route **interaction**, marginals removed:

| | Value |
|---|---:|
| Cells (≥ 30 plays per half) | 73 |
| Odd/even Pearson r | **0.43** (p = 0.0001) |
| Odd/even Spearman | 0.28 (p = 0.016) |
| Sign agreement | 58% |
| Permutation null for r (200 shuffles) | mean −0.00, SD 0.175, 95th pct 0.27 |
| **Permutation p-value** | **0.010** |
| Interaction SD (observed / noise-corrected) | 0.23 / 0.15 yards |

Largest stable cells (focal route | partner route → residual separation, odd / even):

| Focal | Partner | All | Odd | Even | Plays |
|---|---|---:|---:|---:|---:|
| FLAT | CORNER | −0.91 | −0.66 | −1.16 | 112 |
| FLAT | OUT | −0.53 | −0.24 | −0.83 | 71 |
| FLAT | CROSS | −0.50 | −0.66 | −0.33 | 153 |
| GO | CORNER | −0.43 | −0.20 | −0.60 | 86 |
| CROSS | OUT | −0.43 | −0.52 | −0.33 | 118 |
| FLAT | POST | +0.56 | +0.99 | +0.18 | 108 |
| FLAT | IN | +0.52 | +0.30 | +0.70 | 98 |
| FLAT | GO | +0.45 | +0.24 | +0.64 | 146 |
| OUT | CORNER | +0.44 | +0.21 | +0.72 | 131 |

### Reading

- **Route combination is a real, replicable effect.** The interaction
  structure survives removal of both main effects and beats a 200-permutation
  null (p = 0.01). The noise-corrected interaction SD (~0.15 yd) is larger
  than the partner-route main effect SD (~0.11 yd): *which* routes are paired
  matters more than *whether* the partner goes deep.
- **The pattern is football-coherent.** A flat-route receiver is squeezed when
  his partner also attacks the sideline (corner, out) and freed when the
  partner pulls coverage inside or deep (post, in, go). These are the familiar
  logic of high-low and inside-out stretches.
- **It is a combination effect, not chemistry.** Player identities are in the
  baseline; the effect lives in the route pairing, which the play call
  controls. It also holds after coverage family and type are controlled.
- **Partner Combine traits add nothing** (−0.0004, shuffle −0.0005). Once
  routes are known, the partner's speed and size do not change the focal
  receiver's separation.
- **Why the predictive gain is small.** The interaction applies to a subset
  of cells and is ~0.15 yd against 1.95 yd of residual noise; the expected
  RMSE gain (~0.006) is within the interval observed (+0.0008 [−0.004, +0.005]).
  Cell-level reliability is the more powerful test here, and it is positive.

Caveats: routes are labelled after the fact and depend on the play call and
coverage; the two cohort receivers are not the only receivers on the field;
separation is measured only at release. The 2023 sample is small and the 2025
season has been inspected repeatedly.

## Step 3 — Adjacent offensive linemen

Snap-frame positions for cohort linemen (106,838 snaps, 79,504 plays) give
lateral spacing with clean peaks at ~1.6 yd (adjacent), ~3.1 yd and ~4.6 yd.
Adjacent = same line (|Δx| ≤ 1.5) and |Δy| ≤ 2.4 yd: 13,631 adjacent cohort
pair-plays; 41% of same-line cohort pairs.

**Pair synergy:** 80 adjacent pair-seasons exist, but only **12** are
identifiable (both linemen also have ≥ 30 pass-block snaps apart from the
partner) and only 7 have both halves. Linemen almost never play apart from
their neighbour in a season, so adjacent-pair synergy **cannot be estimated
from this data** — not a null, an identifiability limit.

**Partner-trait test** (46,492 pass-block snaps facing a rusher, 89 linemen,
9,197 with an adjacent cohort partner; outcome = pressure allowed; baseline =
own identity, position, alignment, rushers faced, season; grouped CV by game):

| Addition | RMSE change | Game-bootstrap 95% | Shuffle |
|---|---:|---:|---:|
| Adjacent partner present + position | −0.000001 | [−0.00002, +0.00002] | +0.00003 |
| Partner dash speed, burst, weight, height | −0.000008 | [−0.00005, +0.00003] | −0.00004 |

Neither the presence nor the traits of an adjacent measured partner change a
lineman's pressure rate, with a very tight interval. Pass protection, at this
resolution, looks individual.

## What the synergy line now says

| Question | Answer | Basis |
|---|---|---|
| Latent QB–WR chemistry | Not detectable | 267 league pairs, r = 0.04, shuffle-clean |
| Receiver pair chemistry | Not detectable pooled; WR–WR borderline | 70 cohort pairs |
| **Route-combination effect** | **Yes, replicable, ~0.15 yd** | 73 cells, permutation p = 0.01 |
| Partner traits given routes | No | 13,236 rows, tight interval |
| Adjacent OL synergy | Unidentifiable | 12 pairs with partner variation |
| Adjacent OL partner traits | No | 46,492 snaps, tight interval |

The actionable synergy in this data is **assignment synergy**: which routes
are paired, not which players. That is a coaching lever, it is measurable, and
it is the piece worth building out — extending to three-receiver concepts,
conditioning on coverage, and validating the FLAT-row cells on a season that
has not been examined.

## Reproduce

```sh
python snap_positions.py /path/to/extracted-data --output ol-adjacency-output/lineman_snap_positions.csv
python route_combination_study.py /path/to/extracted-data --output-dir route-combination-output
python ol_adjacency_study.py /path/to/extracted-data \
  --snap-positions ol-adjacency-output/lineman_snap_positions.csv --output-dir ol-adjacency-output
python -m unittest -v test_fixed_design
```
