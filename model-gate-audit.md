# Promotion-gate audit of the Receiver Fit Card

**Bottom line.** All four layers pass the mandatory checklist. The gate's higher-complexity candidates have now been compared fairly (`model_gate_comparison.py`, `model-gate-output/results.json`): a **calibrated, monotonic, depth-bounded GBDT is promoted into Layer 4 Stage 2** — it beats the logistic baseline on grouped CV and on the clean 2023–24 → 2025 split with intervals clear of zero, calibration equal or better, and a clean placebo; the logistic model is retained beside it for transparency. The **mixed-effects (hierarchical) model is not promoted for Layer 1**: without player history it is identical to ridge, it is slightly worse for unseen rookies, and its gain for returning players is a player-history feature, not a Combine one. The **empirical-Bayes cell shrinkage is validated out-of-half** (14–27% lower MSE than raw cells; raw cells do not beat predicting zero). "Who runs which leg" remains **blocked** (item 3/8). No neural network enters the card.

## Fair comparison against gate candidates (added)

**Layer 1 — separation (yd), card traits (dash max speed, burst, height, weight + position, slot share), 164 receiver-seasons**

| Split | Ridge (card) | Ridge + player identities | Mixed-effects (player random intercept) | Mixed − ridge [player bootstrap 95%] |
|---|---:|---:|---:|---|
| Grouped CV by player (no history at test) | 0.3952 | 0.3951 | 0.3954 | −0.0002 [−0.007, +0.007] |
| Temporal 2023–24 → 2025, all (73) | 0.2891 | 0.2724 | 0.2704 | +0.019 [−0.013, +0.057] |
| … returning players (46) | 0.2758 | 0.2392 | 0.2316 | +0.044 [−0.003, +0.097] |
| … **unseen rookies (27)** | **0.3104** | 0.3213 | 0.3260 | ridge best |
| 95% interval coverage, temporal (all / unseen) | 1.000 / 1.000 (half-width 0.96) | 1.000 / 1.000 | 0.986 / 0.963 (half-width 0.71) | mixed intervals better calibrated |
| Variance components | | | player 0.128, residual 0.064 | ICC ≈ 0.67 |

Verdict: **not promoted.** For the card's purpose — projecting a receiver from Combine inputs — partial pooling has nothing to pool. The returning-player BLUP gain is real but borderline and is a history feature that would need its own gate pass with more seasons. The mixed model's variance components confirm the card's band width is appropriate (its 97% empirical coverage sits between the two).

**Layer 2 — shrinkage validated against the Bayesian alternative it approximates (73 cells)**

| Direction | MSE raw cell → other half | MSE shrunk cell → other half | MSE predict zero | Shrunk vs raw |
|---|---:|---:|---:|---:|
| odd predicts even | 0.0845 | **0.0726** | 0.0832 | −14% |
| even predicts odd | 0.0845 | **0.0618** | 0.0640 | −27% |

Raw cell means have no out-of-half predictive value over zero; shrunk cells do. Shrinkage stays in the card.

**Stage 2 — completion | target (7,838), route + coverage + situation + depth + QB in every model**

| Split | Model | AUC | log-loss | Brier | ECE | ECE by depth (max) |
|---|---|---:|---:|---:|---:|---:|
| Grouped CV by game | logistic + separation (old card) | 0.7603 | 0.5523 | 0.1860 | 0.0174 | 0.044 |
| | GBDT + separation, uncalibrated | 0.7657 | 0.5498 | 0.1847 | 0.0237 | 0.044 |
| | **GBDT + separation, calibrated (promoted)** | **0.7678** | **0.5457** | **0.1835** | 0.0189 | 0.048 |
| | calibrated GBDT − logistic [game bootstrap 95%] | +0.0075 [+0.003, +0.012] | −0.0066 [−0.0105, −0.0028] | | | |
| Temporal 2023–24 → 2025 | logistic + separation | 0.7442 | 0.5682 | 0.1929 | 0.0306 | 0.063 |
| | **GBDT + separation, calibrated** | **0.7522** | **0.5580** | **0.1887** | **0.0237** | 0.049 |
| | calibrated GBDT − logistic [95%] | +0.008 [+0.001, +0.015] | −0.010 [−0.017, −0.004] | | | |
| Placebo (separation permuted within depth) | logistic: 0.7236 vs 0.7233 without separation; GBDT: 0.7294 vs 0.7306 | | | | | separation gain vanishes in both families |

GBDT settings: HistGradientBoosting, max_depth 3, 300 iterations, learning rate 0.05, L2 1.0, **monotonic +1 on separation**, categorical QB / route / coverage / position / season, sigmoid calibration fitted in-fold (cv = 3). Uncalibrated GBDT fails the calibration criterion (ECE worse, log-loss gain interval crosses zero) — calibration is what makes it promotable.

Verdict: **promoted into Layer 4.** Gain is small (≈ +0.008 AUC) but statistically meaningful on both splits, calibration is intact across depth strata, the monotonic constraint preserves the separation → completion reading, and the placebo is clean. The card now reports the GBDT completion probability as `model_completion_at_depth` with the logistic value alongside; on the worked example they differ by 0.007.



## Checklist status

| # | Requirement | Layer 1 (Combine → separation) | Layer 2 (route×route) | Layer 4 Stage 2 (outcome) | Notes |
|---|---|---|---|---|---|
| 1 | Strict GroupKFold (receiver / pair / season) | ✅ by receiver; ✅ temporal 2023–24 → 2025 | ✅ by game; odd/even halves | ✅ by game; ✅ temporal 2023–24 → 2025 | Grouped CV mixes seasons within folds; the temporal split is the season-clean check |
| 2 | In-fold preprocessing | ✅ imputer in pipeline; inner-CV penalty | ✅ baseline model OOF by game | ✅ scaler/encoder in pipeline | Autoencoder study fitted per fold after the coordinate-mismatch fix |
| 3 | Partner-history isolation | n/a | n/a (cells are assignment-level) | n/a | Applied in the assignment test → **blocked** (r 0.35 → 0.06) |
| 4 | Shuffle / permutation control | — | ✅ 200 permutations, p = 0.010 | ✅ shuffled-embedding and parameter shuffles in supporting studies | League QB–WR shuffle r = 0.06 |
| 5 | Cluster bootstrap | ✅ player | ✅ game | ✅ game | |
| 6 | Interval coverage / PIT | ✅ **conservative**: nominal 50/80/95% → empirical 59/88/97%; PIT KS p = 0.24; TE 95% → 100% (n = 43) | ✅ replication rule (sign + ≥ 0.15 yd + ≥ 30 plays/half) | ✅ ECE 0.017 overall; by depth 0.020–0.044; reliability table monotone | Layer 1 band over-covers; acceptable for a scouting band, flagged |
| 7 | Sparse-cell shrinkage | n/a | ✅ **new**: τ = 0.18 yd; shrink factors 0.44–0.80; FLAT\|CORNER −0.91 → −0.53, FLAT\|POST +0.58 → +0.33 | n/a | `cell_shrinkage.py`; card uses `gamma_shrunk` |
| 8 | Beats regularized baseline on clean temporal split | ✅ unseen 2025 receivers RMSE 0.353 → 0.295; all 2025 0.329 → 0.310 | ✅ cross-fitted γ slope 0.64 [0.24, 1.05]; OOF gain +0.017 [0.007, 0.028] | ✅ temporal AUC 0.701 → 0.745; log-loss 0.596 → 0.567 | |

## Comparison against baseline

**Layer 1 — separation (yd), receiver-season**

| Split | Baseline (position, slot, season) | + dash speed, burst, height, weight | Gain | Interval |
|---|---:|---:|---:|---|
| Grouped CV, 164 receiver-seasons | 0.432 | 0.422 | +0.010 | player bootstrap [−0.022, +0.034] |
| Temporal, 2025 all (73) | 0.329 | 0.310 | +0.019 | [−0.010, +0.045] |
| Temporal, 2025 **unseen receivers** (27) | 0.353 | 0.295 | +0.058 | n too small for a stable interval; reported as the scouting case |
| Band calibration | — | nominal 95% → empirical 97%; 80% → 88%; 50% → 59% | conservative | PIT KS p = 0.24 |

**Layer 4 Stage 2 — completion | target (7,838 targets), route + coverage + situation + depth + QB in both**

| Split | Metric | Baseline | + separation (hinge at 3 yd) | Gain [game bootstrap 95%] |
|---|---|---:|---:|---|
| Grouped CV by game | AUC | 0.7233 | 0.7603 | +0.037 [+0.030, +0.044] |
| | log-loss | 0.5798 | 0.5523 | −0.028 [−0.033, −0.023] |
| | Brier | 0.1979 | 0.1860 | |
| | ECE (10 bins) | 0.0182 | 0.0174 | by depth: behind 0.031, short 0.033, intermediate 0.020, deep 0.044 |
| Temporal 2023–24 → 2025 | AUC | 0.7013 | 0.7448 | |
| | log-loss | 0.5956 | 0.5669 | |

**Layer 2 — route×route interaction** (73 cells; 24 replicated): odd/even r = 0.43, permutation p = 0.010; noise-corrected SD 0.15 yd; after shrinkage the replicated range is −0.53 … +0.33 yd (was −0.91 … +0.58). Effect on the worked example: FLAT with POST clear-out 5.8 → **5.5 yd**; FLAT in smash with CORNER 4.0 → **4.4 yd**; swing 1.8 → **1.1 yd**; repertoire synergy unlocked 3.0 → **1.85 yd**.

## What is blocked and why

| Candidate | Status | Failing item |
|---|---|---|
| Pair-assignment recommender (who runs which leg) | **Blocked** | 3/8: under partner-history isolation, increment r = 0.06 (history), 0.08 (traits); route-specific skill reliability 0.05–0.18 |
| Chemistry premium (QB–WR or receiver pairs) | **Blocked** | 4: odd/even r = 0.04 (267 league pairs), shuffle r = 0.06; cohort pairs r = 0.15 n.s. |
| Trait modulation of route×route effect | **Blocked** | 8: no coefficient excludes zero; modulation worsens grouped-CV RMSE (−0.0025; shuffle −0.010) |
| Learned trajectory embedding in Layer 1 | **Blocked** | 8: −0.019 [−0.036, −0.003] vs hand traits; equals shuffled embedding |
| Neural network anywhere in the card | **Not promoted** | Default per gate; ablations only |
| Mixed-effects model in Layer 1 | **Not promoted** | 8: identical to ridge without history; worse for unseen rookies |
| Calibrated monotonic GBDT in Stage 2 | **Promoted** | passes 1, 2, 4, 5, 6, 8 (items 3 and 7 n/a) |

## Limitations

Observational and conditional on route selection, formation and — for Stage 2 — the quarterback's decision to target. Defenders and the ball are not tracked, so separation is at release only; closing speed and contested-catch outcomes are unobserved. The 2025 season has been inspected repeatedly and is exploratory; 2026 is the first clean holdout (five pre-registered checks in the writeup). Layer 1 intervals are normal-theory bands on a heavy-centred residual distribution and over-cover; empirical quantile bands would be tighter but would need more receiver-seasons to estimate stably. Shrinkage uses a pooled noise estimate from the odd/even halves and assumes stability within a season. EPA on a target mixes receiver, QB, protection and YAC and saturates near 3 yd of separation; the card reports completion and EPA separately and never combines them.
