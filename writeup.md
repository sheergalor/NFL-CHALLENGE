# From the 40-yard dash to the first read: what Combine tracking does — and does not — tell you about how open a receiver gets

*NFL Big Data Bowl 2027 — Combine tracking and regular-season performance*

**Author:** Sheer Galor

## Executive summary

**The Combine signal that reaches the field is dash-derived speed plus size, and it projects a rookie's separation at the throw.** Using 40-yard-dash tracking (peak speed, speed one second after movement), height and weight, separation-at-release RMSE for receivers *never seen in training* falls from **0.353 to 0.295 yd** versus position alone (27 receiver-seasons; 0.432 → 0.422 across all 164 player-grouped receiver-seasons). Separation is a stable attribute to project (odd/even-week reliability 0.62), and within WRs the Combine relationship is dominated by size (height ρ = −0.45, weight ρ = −0.46, n = 121) with a modest speed effect (ρ = +0.20).

**Why the dash and not the route drills.** The competition's route and wave drills, summarised as peak speed and acceleration, correlate with a player's own 40 time at only r = −0.05 (WR) to −0.46 (OL); the 40-yard-dash tracking correlates at r = −0.83 to −0.92. A slant never reaches top speed, so its peak describes the rep, not the athlete. Six of our own studies were nulls because they used the route-drill summaries. A learned embedding of the raw route-drill trajectories did not recover anything the four dash/size numbers miss (RMSE change −0.019, indistinguishable from a shuffled embedding). *Scope note:* the short shuttle, 3-cone, vertical and broad jump were included in the trait model; none reached within-position significance (WR: shuttle ρ = +0.27, p = 0.06; 3-cone ρ = −0.26, p = 0.11; vertical ρ = +0.14; broad ρ = +0.04), and agility coverage is sparse (3-cone for 40 of 121 WR-seasons). They are **non-incremental at this sample**, not out of scope.

**Where the Combine stops.** Once a receiver is on the field, the next yard of separation comes from the *call*, not the profile. Which two routes are paired changes each receiver's separation by a replicable ±0.15–0.9 yd (73 route×route cells, odd/even r = 0.43, permutation p = 0.01), and that effect does not scale with any Combine parameter of either receiver. Player-pair "chemistry" — QB–receiver, receiver–receiver, lineman–lineman — does not replicate from one half of a season to the other (267 league QB–WR pairs on CPOE, r = 0.04; shuffle control r = 0.06). A receiver's **strategic optionality** — the replicated pairings his route repertoire gives a coordinator — is stable (0.70) and is set by deployment (slot share ρ = +0.33 within WRs), not by athleticism (dash speed ρ = −0.05).

**What separation is worth.** Separation at release is an intermediate outcome, so an outcome-context layer converts it: among 7,838 cohort targets, completion rises from 35% below 1.5 yd to 85% above 7 yd (odd/even curve r = 0.99, stable across seasons and within every depth class); with route, coverage, situation, **pass depth and QB identity** controlled, separation still lifts completion AUC from 0.72 to 0.76 and CPOE by **3.4 points per yard**. **EPA saturates near 3 yd** while completion keeps rising. The replicated route-pair effects reach outcomes: focal receivers in positive cells vs negative cells gain +0.9 yd, +2.7 points of target rate, **+11 points of completion** and **+7 CPOE**, but not EPA — the positive cells are shorter routes. Stage 2 is conditional on the quarterback's decision to target; the lineup-level EPA-per-play tests remain null and pre-snap context explains 0.2% of play EPA, so no lineup-to-EPA link is claimed. The 2025 season was examined repeatedly and is labelled exploratory; four checks are pre-registered for 2026 (§8).

## 1. First, does the tracking measure anything?

![Figure 1](figures/fig1_feature_audit.png)

*Figure 1. Correlation between a player's peak tracked speed and his official 40-yard time, by position and drill family.*

Our first six studies summarised receiver slant routes, tight-end flat routes and offensive-line wave drills as 90th-percentile speed, acceleration and turn rate, then asked whether those numbers — alone, in pairs, in full eleven-man lineups, through ridge, trees, an MLP and a permutation-invariant set network — predicted team EPA per play. They did not. Before concluding the Combine carried no signal, we audited the features. A slant route never reaches top speed; its peak is dominated by route execution. The 40-yard-dash tracking, by contrast, recovers the stopwatch almost exactly. The audit also showed that pre-snap context explains **0.2%** of play-level EPA variance, so a genuine 0.05 EPA/play player effect would have moved our RMSE by less than the confidence interval. The nulls were ours, not the data's.

Every analysis below uses dash-derived traits and validates this correlation on load.

## 2. The individual link: size, then speed

![Figure 2](figures/fig2_separation.png)

*Figure 2. Left: a receiver's mean separation at pass release in odd weeks against even weeks (164 receiver-seasons). Right: mean separation against Combine weight.*

Outcome: `separation_at_pass_forward`, averaged per receiver-season (≥ 50 routes). It is a reliable attribute (r = 0.62). Within WRs, bigger is less open — height ρ = −0.45, weight ρ = −0.46 — and faster is slightly more open (dash max speed ρ = +0.20). Adding Combine traits to a role-only ridge model (position, slot share, season; penalty tuned by inner grouped CV; no receiver in both train and test) lowers RMSE from 0.432 to 0.422 yd across all receiver-seasons, and from **0.353 to 0.295 yd for the 27 receiver-seasons of players absent from training** — the rookie-projection case the Combine exists for. The same traits do not predict pass-block pressure for linemen or yards-after-catch over expectation; those outcomes are much less reliable at these sample sizes (0.33 and 0.21).

Does a learned representation of the raw trajectories find more? We converted every Combine drill and every NFL route (snap → release) to the same speed/acceleration/turn-rate curves, fitted PCA and an autoencoder on training-fold players' NFL routes, and applied them to the Combine. The embedding recovers route type on unseen players (34% vs 18% chance) and in-game movement style is stable (0.5–0.67), but the Combine embedding predicts neither game style nor separation beyond four hand-made numbers (RMSE change −0.019 [−0.036, −0.003], same as a shuffled embedding). What reaches the field from the Combine is what a stopwatch and tape measure already capture.

## 3. Where synergy actually is

![Figure 3](figures/fig3_route_matrix.png)

*Figure 3. Residual separation for the focal receiver by his route (rows) and his partner's route (columns), with both main effects removed, estimated separately on odd and even weeks. Right: the odd/even correlation across cells against a 200-shuffle permutation null.*

Plays with exactly two cohort receivers running routes: 6,618 plays, 13,236 receiver-plays, 105 receivers. We model each receiver's separation from his identity, own route, alignment, formation, down, distance and coverage, then average the residual in each route×route cell. Removing both marginals leaves the **interaction** — the part that depends on the pairing itself.

It replicates. Across 73 cells with ≥ 30 plays in each half, odd-week and even-week interactions correlate at r = 0.43 (permutation null: mean 0.00, SD 0.18; p = 0.010). The noise-corrected interaction SD is 0.15 yd — larger than the partner-route main effect (0.11 yd). *Which* routes are paired matters more than *whether* the partner goes deep.

The structure is coherent football. A FLAT receiver loses 0.9 yd when his partner runs a CORNER and 0.5 yd with an OUT or CROSS — the partner is attacking the same sideline space. He gains 0.4–0.6 yd when the partner runs POST, IN or GO — the partner pulls coverage inside or deep. These are high-low and inside-out stretches, measured.

## 4. Where synergy is not: players

![Figure 4](figures/fig4_chemistry_null.png)

*Figure 4. Pair effects in odd weeks against even weeks. Left: every identifiable NFL QB–receiver pair 2023–25 on CPOE. Right: cohort receiver and line pairs on player-specific outcomes.*

If two players have chemistry, their joint performance should exceed what each does apart — and that excess should persist. We tested this at two scales.

**League.** From nflverse play-by-play, every QB–receiver pair where both players also have ≥ 15 targets with other partners (the interaction is otherwise unidentifiable): 387 pair-seasons, 267 with both halves. Pair effect = pair CPOE minus an additive QB + receiver model fitted without the pair's targets. Odd/even r = **0.04** (p = 0.54); sign agreement 53%. A shuffle control gives r = 0.06. Synthetic tests confirm the method recovers an injected +10-point effect, so this is a real null. The same holds for EPA per target once high-volume pairs are isolated.

**Cohort.** WR–WR, WR–TE, G–T, T–TE and G–TE pairs on player-specific outcomes (separation; pressure allowed), 70 pair-seasons with both halves: pooled r = 0.15 (n.s.). Adjacent offensive-line pairs, located from snap positions in the game tracking, cannot be tested at all — linemen almost never play apart from their neighbour.

Two honest limits: identifiable pairs come from teams with QB changes, so long-tenured partnerships are under-represented; and targets are chosen, not assigned. But within what this data can see, **stable player chemistry is small relative to noise**, and the coaching lever is the concept, not the pairing.

## 5. Strategic optionality: created by deployment

![Figure 5](figures/fig5_optionality.png)

*Figure 5. Left: replicated positive synergy a receiver's route repertoire unlocks, WR vs TE. Right: within WRs, against slot share.*

If synergy lives in route pairs, a receiver's value to a coordinator includes **how many replicated, positive pairings he can run**. Repertoire (routes on ≥ 5% of his plays) is a stable attribute (reliability 0.70). Receivers unlock 2–11 replicated positive cells, 2.1 yd of summed effect on average.

Across all receivers, optionality correlates with weight (ρ = +0.52) and against speed (−0.44). Within position it correlates with nothing the Combine measures (WR: speed −0.05, height +0.01, weight +0.09) — the cross-position pattern is that TEs run FLAT routes, and the FLAT row holds half of all replicated positive synergy. What does predict a WR's optionality is **slot share** (ρ = +0.33, p = 0.007): where the coach lines him up.

We also asked directly whether any Combine or usage parameter — the receiver's or his partner's — scales the interaction. Cross-fitted, game-bootstrapped, with a shuffle control: no coefficient excludes zero, and the modulation terms make prediction worse. The same flat/post pairing yields the same half-yard whoever runs it. We then tried to build an assignment recommender — who should run which leg — and validated it on 99 cases where the same two receivers ran the same concept both ways. Under strict folds (route skill learned only from plays with *other* partners) it predicts nothing; route-specific separation has reliability 0.05–0.18, too unstable to assign from.

## 6. Outcome context: what a yard of separation is worth

![Figure 6](figures/fig6_outcome_context.png)

*Figure 6. Completion rate and EPA per target by separation bin (game-bootstrap intervals), and model completion probability by depth class holding route, coverage, situation and QB fixed.*

Every result above is in yards at pass release. Two stages turn it into football value, because outcomes exist only for the 21% of routes that are targeted and quarterbacks target open receivers. **Stage 1**: P(target) rises from 15% below 1.5 yd to 38% above 7 yd (AUC 0.636 → 0.660 with separation). **Stage 2**: among 7,838 targets, completion rises from 35% to 85% across the same bins; the curve is essentially identical in odd and even weeks (r = 0.99), in each season, and within each depth class. With route, coverage, down, distance, pressure, **pass depth and QB identity** in the model, separation still lifts completion AUC from 0.723 to 0.760, and CPOE — which already adjusts for throw difficulty — rises 3.4 points per yard (SE 0.2). **EPA per target saturates near 3 yd** (−0.20 below 1.5 yd, +0.25 to +0.30 above) while completion keeps climbing: beyond three yards a receiver is buying completion probability, not expected points.

**Bridge test.** Do the replicated route-pair effects (§3) reach outcomes? Pooling focal receivers in replicated *positive* cells against *negative* cells: separation +0.89 yd [0.71, 1.07], target rate +2.7 points [0.2, 5.4], **completion +11.2 points [4.7, 18.6]**, **CPOE +7.3 [0.5, 14.2]**; EPA per target −0.10 [−0.31, +0.12]. Completion and CPOE move with the separation contrast; EPA does not, because the positive cells are dominated by FLAT and HITCH routes, where EPA is already on the flat part of the curve. The install lever changes *whether the ball is caught*, not necessarily *how much the play is worth* — and the card says which.

Limits of this layer: stage 2 is conditional on the QB's decision to target, so the curves describe what openness has carried when thrown to, not what forcing a throw would do; play EPA on a target mixes receiver, QB, protection and YAC; separation is measured at release only, because defenders are not tracked in this data.

## 7. Decision tool: the Receiver Fit Card, by decision mode

The brief asks for actionable output. The card (`receiver_fit_card.py`, demonstrated in the notebook) composes only components that replicated, and it is deliberately **not** a persona recommender: each mode below exposes the numbers that have evidence behind them and blocks the ones that do not.

| Layer | Inputs | Output | Evidence |
|---|---|---|---|
| **1. Combine** | height, weight, dash tracking, position, planned slot share | baseline separation at release with a player-grouped CV interval | reliability 0.62; 0.353 → 0.295 yd on unseen receivers |
| **2. Scheme** | focal route × partner route | route effect + partner effect + replicated, **shrunk** route×route interaction | 73 cells, r = 0.43, permutation p = 0.01; EB shrinkage τ = 0.18 yd |
| **3. Deployment** | planned repertoire | replicated positive synergy unlocked; routes that would unlock more | repertoire reliability 0.70 |
| **4. Outcome context** | projected separation band, route | historical target rate, completion when targeted, EPA and CPOE; depth-adjusted model completion for the route (calibrated monotonic GBDT, logistic alongside) | 7,838 targets; curve r = 0.99; AUC 0.72 → 0.77 with depth + QB controlled |

Worked example — a 5'10", 185 lb slot prospect, 11.3 yd/s dash top speed, planned FLAT/HITCH/OUT/SLANT/CROSS repertoire: baseline **3.4 yd** (95% band 2.6–4.2). His FLAT route projects to **5.5 yd with a POST clear-out** and **4.4 yd in a smash concept with a CORNER** — same player, a 1.1-yd swing decided by the call. The repertoire unlocks 9 replicated positive pairings (1.85 yd summed after shrinkage); a CORNER or GO route would unlock the most. Route-pair effects in the card are **empirical-Bayes shrunk** toward zero (signal SD 0.18 yd; factors 0.44–0.80), so the card's numbers are deliberately smaller than the raw cell means quoted in §3.

### Decision modes and guardrails

| Mode | What the card gives you | What it refuses to do (and why) |
|---|---|---|
| **Scouts / front office** | A rookie **separation expectation band** from Combine inputs alone (Layer 1), honestly wide: the band narrows a prospect's range, it does not rank him. | **No chemistry premium.** QB–receiver pair effects do not replicate (r = 0.04, 267 pairs, method proven to recover injected effects); paying for "fit with our QB" has no measurable basis here. **No optionality from athleticism.** Within position, no Combine parameter predicts how many replicated pairings a receiver unlocks. |
| **Offensive coordinators** | The **route×route spacing matrix** (Layer 2) as a concept/install tool: which partner routes squeeze or free each focal route, e.g. FLAT is −0.9 yd with a CORNER partner and +0.4 to +0.6 yd with POST/IN/GO. Effects are properties of the pairing and need no player assumption. | **"Who runs which leg" is blocked.** Under strict validation (route skill learned only from plays with other partners) neither Combine traits nor route history predicts the better assignment; route-specific separation has reliability 0.05–0.18. The card returns the concept value, not an assignment. |
| **Position coaches** | **Deployment diagnostics** (Layer 3): repertoire size and slot share, what the current repertoire unlocks, and which route additions would unlock the most replicated synergy. | **No drill-embedding feedback.** Learned Combine-trajectory representations predict neither in-game movement style nor separation beyond dash speed and size; the card does not surface them. |
| **All modes** | **Outcome context** (Layer 4): what a projected separation band has carried in targets, completions, EPA and CPOE, with the 3-yd EPA saturation stated. | **No EPA promise from separation alone.** Stage 2 is conditional on being targeted, and beyond 3 yd extra separation raises completion, not EPA. The card reports both and never sums them into a single "value". |

Two design choices keep the card honest. The band is wide because Combine inputs explain a modest share of between-receiver variance, and the card prints the residual SD. And the scheme layer contains no player parameter, because none was found to modulate it — so the card's sharpest numbers are *differences between plans*, which require no player-specific assumption at all.

## What a coach or GM takes from this

| Decision | Do | Don't | Basis |
|---|---|---|---|
| Projecting a rookie receiver | Use dash-derived speed + height/weight for a separation band | Use route/wave-drill tracking or agility/jump tests as incremental signal | 0.353 → 0.295 yd on unseen receivers; drill peak speed r = −0.05 with the 40; shuttle/3-cone/jumps non-incremental |
| Valuing a QB–receiver pairing | Price each player on his own | Pay a chemistry premium | 267 pairs, odd/even r = 0.04, shuffle r = 0.06 |
| Installing two-receiver concepts | Use the spacing matrix: clear-outs (POST/IN/GO) for the flat, avoid same-side stacking (CORNER/OUT/CROSS) | Assign legs from Combine profiles | 73 cells, r = 0.43, permutation p = 0.01; assignment test null under strict folds |
| Growing a receiver's value | Expand repertoire toward routes that unlock replicated pairings; slot usage unlocks more | Infer optionality from testing numbers | repertoire reliability 0.70; slot share ρ = +0.33; dash speed ρ = −0.05 within WR |
| Reading these numbers | Read separation through the outcome layer: completion rises steeply, EPA saturates at ~3 yd | Read lineup-level EPA effects into them, or promise EPA from separation alone | completion curve r = 0.99, AUC 0.72 → 0.76 with depth + QB; EPA flat beyond 3 yd; lineup EPA tests null |

## 8. Methods, limitations, pre-registration

Every model is evaluated with receivers never split across train and test; intervals come from player- or game-cluster bootstraps; every positive has a replication (odd/even weeks) or permutation test and every method has a synthetic positive control. Two of our own false positives are documented in the repository — a leave-one-game-out engine that learned pairs' own history, and a per-fold autoencoder whose latent spaces were not comparable — because both are traps a reader could fall into.

Limitations: observational throughout; only recent draft classes are measured; the two cohort receivers are not the only receivers on the field; **separation is measured at release only and is an intermediate outcome — the EPA-per-play and completion-based tests were null, so no Combine-to-EPA link is claimed**; the 2025 season was inspected repeatedly, so every 2025 result is exploratory rather than a clean holdout. The two false positives above — the leave-one-game-out assignment engine that learned pairs' own history (r = 0.35 by game folds, 0.06 by pair folds) and the per-fold autoencoder whose latent coordinates were not comparable (R² 0.66–0.92 before the fix, ≈ shuffled after) — are retained in the repository with their corrected versions.

**Pre-registered for 2026:** (1) the FLAT-row cells replicate in sign (CORNER/OUT/CROSS negative; POST/IN/GO positive, ≥ 30 plays each); (2) the route×route interaction matrix correlates > 0.25 with the 2023–25 matrix; (3) rookie separation is predicted from Combine height, weight and dash speed with lower RMSE than position alone; (4) league QB–receiver pair effects on CPOE have odd/even reliability < 0.15; (5) the completion-by-separation curve correlates > 0.9 with 2023–25 and targets in positive route-pair cells show higher completion than in negative cells.

**Code, tests and every intermediate result:** the accompanying notebook and repository (`README.md` lists each command; `python -m unittest test_fixed_design` runs 26 tests; `model_gate_comparison.py` reproduces the model-family comparison). Participation and play-by-play data: FTN Data / nflfastR via nflverse, CC BY-SA 4.0.
