# Assignment optimisation: can Combine data say who should run which leg?

## Question

The route-combination study showed that *which routes are paired* changes a
receiver's separation ([strategy-fit-findings.md](strategy-fit-findings.md)).
The natural product is an assignment recommender: given a two-receiver concept
(e.g. FLAT | GO) and two receivers, which one should run which leg? This study
builds that engine from Combine traits and from NFL route history, and
validates it on the only counterfactual the data offers — plays where the same
two receivers ran the same concept **both ways**.

## Design

Focal rows are the 13,236 receiver-plays with exactly two cohort receivers
running routes. Four ridge engines predict each receiver's separation
out-of-fold. All share context, own route, alignment, coverage, partner route
and the route combination; they differ only in terms that can distinguish two
assignments of the same pair:

| Engine | Player-by-route knowledge |
|---|---|
| none | — (sees only context differences between the plays) |
| traits | Combine trait × own-route terms (dash speed, burst, height, weight, 3-cone, shuttle) |
| history | receiver identity × own-route terms (route skill from other plays) |
| both | traits + history |

**Swap groups**: same sorted pair, same unordered concept, both assignments
observed with ≥ 3 plays each (99 groups, 23 pairs, 1,123 plays) or ≥ 5 plays
(26 groups, 13 pairs, 392 plays). Observed advantage = mean total separation
under assignment 1 − assignment 2.

Because the two assignments occur on different plays, the raw observed
advantage contains context (coverage, down, who is in the slot). The `none`
engine captures that, so the test of assignment knowledge is the **increment**:
(engine − none) predicted advantage versus (observed − none) advantage. The
"recommendation gain" is the context-adjusted separation gained by following
the engine's choice, against a random-choice permutation null.

Two fold schemes: **by game** (a receiver's route history may include other
games with the same partner) and **by pair** (route history comes only from
plays with other partners — the strict test of a transferable engine).

## Results — increment over context

| Folds | Groups | Engine | Weighted r | Spearman (p) | Sign agreement | Gain, yd (perm. p) | Oracle |
|---|---:|---|---:|---:|---:|---:|---:|
| game | 99 | traits | +0.19 | +0.16 (0.13) | 57% | +0.24 (0.10) | 1.43 |
| game | 99 | history | **+0.35** | +0.37 (<0.001) | 71% | **+0.77 (<0.001)** | 1.43 |
| game | 99 | both | +0.34 | +0.35 (<0.001) | 67% | +0.64 (<0.001) | 1.43 |
| game | 26 | traits | +0.48 | +0.42 (0.03) | 65% | +0.52 (0.03) | 1.09 |
| game | 26 | history | +0.54 | +0.48 (0.01) | 73% | +0.57 (0.02) | 1.09 |
| **pair** | 99 | traits | +0.08 | +0.05 (0.63) | 53% | +0.13 (0.25) | 1.42 |
| **pair** | 99 | history | +0.06 | +0.10 (0.32) | 59% | +0.21 (0.14) | 1.42 |
| **pair** | 99 | both | +0.06 | +0.02 (0.84) | 53% | +0.00 (0.49) | 1.42 |
| pair | 26 | traits | +0.26 | +0.24 (0.24) | 58% | +0.35 (0.09) | 1.09 |
| pair | 26 | history | +0.11 | +0.04 (0.84) | 54% | +0.15 (0.29) | 1.09 |

Per-receiver RMSE (yards): none 1.950, history 1.954, traits 1.973, both 1.979
(game folds). The interaction engines predict *worse* than the no-interaction
engine — the player-by-route terms overfit.

## Reading

1. **The game-fold "success" was leakage, not skill.** With folds by game, the
   history engine recommends the right assignment 71% of the time and gains
   0.77 yd. With folds by pair — where a receiver's route skill is learned only
   from plays with other partners — that falls to 59% and +0.21 yd (n.s.). The
   engine had been learning each pair's own swap plays from other games.
2. **Combine traits do not choose the assignment.** Traits × route gives r ≈ 0.08
   under strict folds, and the traits engine is a worse predictor of separation
   than no interactions at all.
3. **Why: route-specific skill is not a stable attribute here.** Overall
   separation has split-half reliability 0.62, but per route it is 0.05–0.18
   for eight of ten routes (CROSS 0.49, SCREEN 0.64). The one robust trait
   effect — bigger receivers get less separation — appears on *every* route
   (CROSS −0.47, IN −0.45, POST −0.36, FLAT −0.33, SCREEN −0.63), so it cancels
   when two players swap legs. The route-specific trait hits (e.g. short
   shuttle on GO/HITCH, dash speed on CORNER) are scattered, small-n, sit on
   unreliable outcomes, and come from a 60-test screen.
4. **Power.** Context-adjusted swap advantage has SD ≈ 1.95 yd across 99
   groups with ~5 plays a side; a genuine 0.3-yd assignment effect would give
   r ≈ 0.15. The strict-fold result (0.06–0.08) is consistent with zero or
   with an effect too small to act on.

## Conclusion

Within a chosen two-route concept, **who runs which leg cannot be predicted
from Combine traits**, and only weakly — if at all — from each receiver's
route history with other partners. The route-combination effect itself stands:
the value is in choosing the *concept* against the coverage, not in matching
Combine profiles to legs. The assignment question would need either
within-pair history used in time order (a coach's actual situation, but not a
transferable model) or a far larger swap sample.

## Reproduce

```sh
python assignment_swap_study.py /path/to/extracted-data --output-dir assignment-swap-output
python -m unittest -v test_fixed_design
```

Outputs: `pair_plays_folds_by_{game,pair}.csv`, `swap_groups_folds_by_*_min{3,5}.csv`,
`results.json` (engines, both fold schemes, route-fit profiles).
