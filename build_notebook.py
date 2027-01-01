"""Build the Kaggle notebook for the writeup from the existing modules and outputs."""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


SETUP = '''
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

ON_KAGGLE = Path("/kaggle/input").exists()
# Competition data (attach the competition dataset on Kaggle).
DATA_DIR = Path("/kaggle/input/nfl-big-data-bowl-2027") if ON_KAGGLE else Path(os.environ.get(
    "BDB_DATA_DIR", Path.home() / ".cache/kagglehub/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"))
# This repository (code + saved study outputs), uploaded as a Kaggle Dataset named "nfl-synergy-code".
CODE_DIR = Path("/kaggle/input/nfl-synergy-code") if ON_KAGGLE else Path(os.environ.get("BDB_CODE_DIR", ".")).resolve()
# nflverse files (players.csv, participation_2023-2025.parquet, play_by_play_2023-2025.parquet) as a Kaggle Dataset.
NFLVERSE_DIR = Path("/kaggle/input/nflverse-2023-2025") if ON_KAGGLE else Path(os.environ.get(
    "NFLVERSE_DIR", Path.home() / ".copilot/session-state/adf51ca3-c500-48c6-b06e-76549bb74e40/files/nflverse"))
# FULL_RUN=True re-runs every study (roughly 1-2 hours on CPU). False loads the saved outputs shipped with the code.
FULL_RUN = os.environ.get("FULL_RUN", "0") == "1"
OUT = Path("/kaggle/working/outputs") if (ON_KAGGLE and FULL_RUN) else CODE_DIR
FIG = Path("/kaggle/working/figures") if ON_KAGGLE else Path("figures")
sys.path.insert(0, str(CODE_DIR))
import make_figures as mf
print(f"data: {DATA_DIR}\\ncode: {CODE_DIR}\\nnflverse: {NFLVERSE_DIR}\\nfull run: {FULL_RUN}")
'''

AUDIT = '''
fig, audit_table = mf.figure_feature_audit(DATA_DIR, FIG)
display(fig); plt.close(fig)
display(audit_table.pivot(index="position", columns="drill", values="r").round(2))
'''

SEPARATION = '''
if FULL_RUN:
    import player_outcome_study
    player_outcome_study.evaluate(DATA_DIR, OUT / "fixed-player-output")
res = json.loads((OUT / "fixed-player-output/results.json").read_text())["outcomes"]["receiver_separation"]
fig = mf.figure_separation(OUT / "fixed-player-output", FIG); display(fig); plt.close(fig)
g, t = res["grouped_cv"], res["temporal_2025"]
display(Markdown(f"""
| | player-seasons | role-only RMSE | role + Combine RMSE |
|---|---:|---:|---:|
| grouped CV (player never in train and test) | {res["player_seasons"]} | {g["role_only"]["rmse"]:.3f} | {g["role_plus_traits"]["rmse"]:.3f} |
| train 2023-24 -> test 2025, all | {t["role_only"]["test_player_seasons"]} | {t["role_only"]["rmse"]:.3f} | {t["role_plus_traits"]["rmse"]:.3f} |
| train 2023-24 -> test 2025, **players unseen in training** | {t["role_only"]["test_player_seasons"] - t["role_only"]["test_players_seen_in_training"]} | {t["role_only"]["rmse_unseen_players_only"]:.3f} | {t["role_plus_traits"]["rmse_unseen_players_only"]:.3f} |

Split-half reliability of separation: **{res["split_half_reliability"]["odd_even_correlation"]:.2f}**. Within-WR Spearman: height {res["within_position_spearman"]["WR"]["combine_height"]["spearman"]:+.2f}, weight {res["within_position_spearman"]["WR"]["combine_weight"]["spearman"]:+.2f}, dash max speed {res["within_position_spearman"]["WR"]["dash_max_speed"]["spearman"]:+.2f}.
"""))
'''

ROUTES = '''
if FULL_RUN:
    import route_combination_study, optionality_study
    route_combination_study.evaluate(DATA_DIR, OUT / "route-combination-output")
    optionality_study.evaluate(DATA_DIR, OUT / "optionality-output")
rr = json.loads((OUT / "route-combination-output/results.json").read_text())
fig = mf.figure_route_matrix(OUT / "route-combination-output", FIG); display(fig); plt.close(fig)
ir, null = rr["route_interaction_reliability"], rr["shuffle_control_interaction_reliability"]
display(Markdown(f"""
Interaction (both marginals removed), {ir["cells"]} cells with >= 30 plays per half: odd/even **r = {ir["odd_even_correlation"]:.2f}**
(Spearman {ir["spearman"]:.2f}); permutation null mean {null["null_mean_r"]:+.2f}, SD {null["null_sd_r"]:.2f}, **permutation p = {null["permutation_p_value"]:.3f}**.
Noise-corrected interaction SD **{ir["estimated_true_interaction_sd_yards"]:.2f} yd**, versus a partner-route main-effect SD of about 0.11 yd.
"""))
cells = pd.read_csv(OUT / "optionality-output/route_cells.csv")
rep = cells.loc[cells["replicated"]].sort_values("gamma_mean")
display(Markdown("**Replicated cells** (same sign in both halves, |effect| >= 0.15 yd). Focal route | partner route -> extra separation for the focal receiver:"))
display(rep[["route_ran", "partner_route", "gamma_odd", "gamma_even", "gamma_mean", "plays"]].round(2).reset_index(drop=True))
'''

CHEMISTRY = '''
if FULL_RUN:
    import league_qb_wr_synergy, pair_synergy_study
    league_qb_wr_synergy.evaluate(DATA_DIR, NFLVERSE_DIR, OUT / "league-qb-wr-output")
    pair_synergy_study.evaluate(DATA_DIR, NFLVERSE_DIR, OUT / "fixed-pair-output")
lg = json.loads((OUT / "league-qb-wr-output/results.json").read_text())["outcomes"]
fig = mf.figure_chemistry_null(OUT / "league-qb-wr-output", OUT / "fixed-pair-output", FIG); display(fig); plt.close(fig)
rows = []
for outcome, o in lg.items():
    rows.append({"outcome": outcome, "identifiable pair-seasons": o["identifiable_pair_seasons"], "pairs with both halves": o["split_half"]["pairs_with_both_halves"],
                 "odd/even r": round(o["split_half"]["odd_even_correlation"], 3), "p": round(o["split_half"]["p_value"], 3),
                 "shuffle-control r": round(o["shuffle_control"]["split_half"]["odd_even_correlation"], 3),
                 "consecutive-season pairs": o["cross_season"]["pairs_in_consecutive_seasons"], "cross-season r": None if o["cross_season"]["correlation"] is None else round(o["cross_season"]["correlation"], 2)})
display(pd.DataFrame(rows))
'''

OPTIONALITY = '''
op = json.loads((OUT / "optionality-output/results.json").read_text())
fig = mf.figure_optionality(OUT / "optionality-output", FIG); display(fig); plt.close(fig)
scores = pd.read_csv(OUT / "optionality-output/optionality_scores.csv")
from scipy import stats
rows = []
for pos, sub in scores.groupby("nfl_position"):
    row = {"position": pos, "receivers": len(sub), "mean accessible cells": round(sub["accessible_replicated_positive_cells"].mean(), 1),
           "mean synergy unlocked (yd)": round(sub["accessible_positive_magnitude_yards"].mean(), 2)}
    for p in ("dash_max_speed", "combine_height", "combine_weight", "slot_share"):
        d = sub[["accessible_positive_magnitude_yards", p]].dropna()
        row[f"rho {p}"] = round(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0], 2) if len(d) >= 12 else None
    rows.append(row)
display(pd.DataFrame(rows))
display(Markdown(f"Repertoire size split-half reliability: **{op['optionality']['repertoire_size_split_half_reliability']:.2f}**. "
                 f"Modulation of the interaction by any own or partner parameter: no coefficient excludes zero; adding modulation terms changes grouped-CV RMSE by "
                 f"{op['modulation_replicated_cells']['prediction_check']['modulation_vs_gamma_only']['rmse_improvement']:+.4f} "
                 f"(shuffle control {op['modulation_replicated_cells']['shuffle_control_prediction_check']['modulation_vs_gamma_only']['rmse_improvement']:+.4f})."))
'''

NEGATIVES = '''
emb = json.loads((OUT / "trajectory-output/results.json").read_text())["encoders"]
sw = json.loads((OUT / "assignment-swap-output/results.json").read_text())["swap_validation"]
rows = [
    {"question": "Learned Combine-trajectory embedding adds to dash speed + size for separation?", "test": "163 player-seasons, player-grouped CV, PCA / autoencoder",
     "result": f"RMSE change {emb['pca']['separation']['embedding_over_hand_traits']['rmse_improvement']:+.3f} (PCA), {emb['ae']['separation']['embedding_over_hand_traits']['rmse_improvement']:+.3f} (AE); shuffled embedding {emb['pca']['separation']['shuffled_over_hand_traits']['rmse_improvement']:+.3f}"},
    {"question": "Combine movement style predicts in-game movement style?", "test": "115 receivers, 8 embedding dims", "result": "R2 with Combine embedding = R2 with shuffled embedding"},
    {"question": "Who should run which leg of a concept (Combine x route)?", "test": f"{sw['folds_by_pair']['min_3_plays_per_assignment']['swap_groups']} swap groups, pair-grouped folds",
     "result": f"increment r = {sw['folds_by_pair']['min_3_plays_per_assignment']['increment_over_context']['traits']['weighted_corr_with_adjusted_observed']:+.2f}; route-specific skill reliability 0.05-0.18"},
    {"question": "Do traits modulate the route x route effect size?", "test": "3,378 plays in replicated cells, cross-fitted", "result": "no parameter excludes zero; shuffle-equivalent"},
    {"question": "Adjacent offensive-line pair synergy?", "test": "snap-position adjacency, 13,631 pair-plays", "result": "12 identifiable pair-seasons: unidentifiable (linemen never play apart)"},
    {"question": "Team EPA per play from lineups / pairs (studies 1-6)?", "test": "up to 72k plays, ridge / trees / MLP / set network", "result": "null - but pre-snap context explains 0.2% of play EPA; a 0.05 EPA/play effect was undetectable by design"},
]
display(pd.DataFrame(rows))
'''

TOOL = '''
from receiver_fit_card import ReceiverFitCard
if FULL_RUN:
    card = ReceiverFitCard.fit(DATA_DIR, OUT / "optionality-output", OUT / "fixed-player-output", OUT / "route-combination-output")
else:
    card = ReceiverFitCard.load(CODE_DIR / "receiver_fit_card.json")
display(Markdown(f"Fitted on {card.sample['player_seasons']} receiver-seasons ({card.sample['players']} receivers), "
                 f"{card.sample['route_plays']:,} route plays, {card.sample['replicated_cells']} replicated route-pair cells. "
                 f"Projection residual SD (player-grouped CV): {card.residual_sd:.2f} yd."))

# A hypothetical slot prospect: Combine numbers only, plus the coordinator's planned usage.
prospect = card.card("Prospect A (slot WR)", "WR", combine_height=70, combine_weight=185, dash_max_speed=11.3, dash_speed_1s=6.5,
                     slot_share=0.6, repertoire=["FLAT", "HITCH", "OUT", "SLANT", "CROSS"])
display(Markdown("**Layer 1 - Combine -> baseline separation**")); display(pd.DataFrame([prospect["combine_layer"]]))
display(Markdown("**Layer 2 - Scheme: what each partner route does to his FLAT route** (replicated cells only)"))
display(card.concept_table("FLAT").round(2))
display(Markdown("**Layer 3 - Deployment: what his planned repertoire unlocks, and what would unlock more**"))
dep = prospect["deployment_layer"]
display(pd.DataFrame([{k: v for k, v in dep.items() if k != "concepts"}]))
display(Markdown("**Layer 4 - Outcome context at the projection and across the band** (conditional on being targeted)"))
oc_card = prospect["outcome_layer"]
display(pd.DataFrame([{k: v for k, v in oc_card["at_projection"].items() if not k.endswith("_ci") and k != "note"}]))
display(pd.DataFrame([oc_card["across_band"]]))
display(Markdown("**Same Combine profile, two deployment plans** - the scheme layer is where a coordinator changes the number:"))
rows = []
for plan, partner in (("FLAT with POST clear-out", "POST"), ("FLAT with CORNER (smash)", "CORNER"), ("FLAT with GO clear-out", "GO")):
    rows.append({"plan": plan, **card.project_in_concept(prospect["combine_layer"]["projected_separation_yards"], "FLAT", partner)})
display(pd.DataFrame(rows)[["plan", "baseline", "route_effect", "partner_main_effect", "replicated_interaction", "projected_separation_yards"]])
'''

OUTCOME = '''
if FULL_RUN:
    import outcome_context_layer
    outcome_context_layer.evaluate(DATA_DIR, NFLVERSE_DIR, OUT / "optionality-output/route_cells.csv", OUT / "outcome-context-output")
oc = json.loads((OUT / "outcome-context-output/results.json").read_text())
fig = mf.figure_outcome_context(OUT / "outcome-context-output", FIG); display(fig); plt.close(fig)
display(pd.DataFrame(oc["curves"]["ALL"])[["separation_bin", "routes", "targets", "target_rate", "completion", "epa_per_target", "cpoe", "mean_pass_length"]].round(3))
m = oc["models"]
display(Markdown(f"""
Stage 1 - P(target): AUC {m["target_model"]["auc_without_separation"]:.3f} -> **{m["target_model"]["auc_with_separation"]:.3f}** with separation.
Stage 2 - completion | target, with route, coverage, situation, **pass depth and QB identity** controlled: AUC {m["completion_model"]["auc_context_depth_qb"]:.3f} -> **{m["completion_model"]["auc_plus_separation"]:.3f}**.
CPOE (already difficulty-adjusted) rises **{m["cpoe_vs_separation"]["slope_points_per_yard"]:.1f} points per yard** of separation (SE {m["cpoe_vs_separation"]["se"]:.2f}).
Odd/even stability of the completion curve: r = {oc["curve_reliability"]["all_targets"]["odd_even_correlation"]:.2f}; within every depth class r >= {min(v["odd_even_correlation"] for k, v in oc["curve_reliability"].items() if k.startswith("depth_")):.2f}.
"""))
b = oc["bridge_route_pairs_to_outcomes"]
display(Markdown("**Bridge test - do the replicated route-pair effects reach outcomes?** Focal receivers in replicated *positive* cells vs *negative* cells (targets only for stage-2 rows):"))
rows = []
for k, v in b["positive_minus_negative"].items():
    rows.append({"quantity": k, "positive - negative": round(v["difference"], 3), "game-bootstrap 95% CI": [round(x, 3) for x in v["game_bootstrap_95_percent_interval"]]})
display(pd.DataFrame(rows))
display(Markdown(f"Positive cells: {b['by_sign']['positive']['routes']} routes / {b['by_sign']['positive']['targets']} targets; negative: {b['by_sign']['negative']['routes']} / {b['by_sign']['negative']['targets']}. "
                 "Completion and CPOE move with the separation contrast; EPA does not, because the positive cells are shorter routes and EPA saturates near 3 yd."))
'''


def build(path):
    nb = new_notebook()
    cells = [
        new_markdown_cell("""# From the 40-yard dash to the first read: what Combine tracking does — and does not — tell you about how open a receiver gets

**NFL Big Data Bowl 2027 — linking Combine sensor tracking to regular-season performance**

**Author:** Sheer Galor · Code: MIT licence · Data: competition data under competition rules; nflverse (FTN / nflfastR) under its own licence, see attribution below.

This notebook reproduces the figures and numbers in the writeup from the study code in this repository. Three linked, tested claims:

1. **Validity first.** Peak speed in the Combine *route* and *wave* drills barely tracks a player's own 40-yard time (r ≈ −0.05 to −0.46). The same sensor data from the *40-yard dash* tracks it at r ≈ −0.83 to −0.92. Which drill you summarise decides whether the tracking measures athleticism at all.
2. **Individual link.** Separation at pass release is a stable receiver attribute (odd/even-week reliability 0.62). Combine size predicts it strongly within WRs (height ρ = −0.45, weight ρ = −0.46), speed modestly (ρ = +0.20). For receivers never seen in training, Combine measurements cut separation prediction error by 16%.
3. **Synergy is in the assignment, not the player.** Which routes are paired changes a receiver's separation by a replicable ±0.15–0.9 yd (73 route×route cells, odd/even r = 0.43, permutation p = 0.01). That effect does not scale with any Combine parameter of either receiver. Player-pair "chemistry" does not replicate week to week — 267 league QB–receiver pairs, r = 0.04, shuffle-clean. A receiver's *strategic optionality* — the replicated combinations his route repertoire unlocks — is stable (0.70) and decided by deployment, not by the Combine.

Every positive result has a replication or permutation test; every negative has a power statement or a positive control. Set `FULL_RUN=1` in the environment to re-run all studies (1–2 h CPU); by default the notebook loads the saved outputs shipped with the code.

**Data and attribution.** Competition data under the competition rules. Participation and play-by-play: FTN Data / nflfastR via [nflverse](https://github.com/nflverse/nflverse-data), CC BY-SA 4.0. All analysis is observational; nothing here is a causal estimate or a lineup recommendation."""),
        new_code_cell(SETUP),
        new_markdown_cell("""## 1. Does the Combine tracking measure speed? It depends entirely on the drill

Six earlier studies summarised receiver slant routes, tight-end flat routes and offensive-line wave drills as 90th-percentile speed and acceleration, and found nothing. The audit below explains why: a slant never reaches top speed, so its peak speed says almost nothing about the athlete. The 40-yard-dash tracking recovers the official time almost perfectly. All later analyses use the dash and validate this on load (`fixed_traits.check_validity`)."""),
        new_code_cell(AUDIT),
        new_markdown_cell("""## 2. Separation is a stable attribute, and the Combine predicts it — mainly through size

Unit: receiver-season (≥ 50 routes). Outcome: mean `separation_at_pass_forward`. Models: role (position, slot share, season) with and without the validated Combine traits; ridge penalty chosen by inner grouped CV; no receiver appears in both train and test folds. The temporal row trains on the 2023–24 draft classes and predicts 2025 — the scouting case."""),
        new_code_cell(SEPARATION),
        new_markdown_cell("""## 3. Synergy lives in the route pairing

Plays with exactly two cohort receivers running routes (6,618 plays, 13,236 focal receiver-plays). Residual separation after the receiver's identity, own route, alignment, formation, down, distance and coverage. Cell = focal route × partner route. Both marginals (own-route, partner-route) are removed so only the **interaction** remains; it is estimated separately on odd and even weeks. The permutation null reshuffles partner routes within own route 200 times.

The pattern is coherent football: a flat-route receiver is squeezed when the partner also attacks the sideline (corner, out) and freed when the partner pulls coverage inside or deep (post, in, go)."""),
        new_code_cell(ROUTES),
        new_markdown_cell("""## 4. Player-pair "chemistry" does not replicate

**League scale.** Every NFL target 2023–25 from nflverse play-by-play. Pair effect = pair's mean CPOE minus an additive QB + receiver model fitted *without* the pair's targets; only pairs where both players have ≥ 15 targets with other partners are identifiable. If chemistry is real, odd-week effects should predict even-week effects. A shuffle control permutes receivers within QB-season. Synthetic tests confirm the method recovers an injected +10-point effect.

**Cohort scale.** WR–WR, WR–TE, G–T, T–TE, G–TE pairs with player-specific outcomes (separation; pressure allowed), shared-play mean minus apart-play means."""),
        new_code_cell(CHEMISTRY),
        new_markdown_cell("""## 5. Strategic optionality: created by deployment, not bought at the Combine

For each receiver: **repertoire** = routes run on ≥ 5% of his plays; **accessible** = replicated positive route×route cells whose focal route is in his repertoire; **synergy unlocked** = their summed effect. Also tested: whether any own or partner Combine/usage parameter scales the interaction (cross-fitted γ × parameter, game-cluster bootstrap)."""),
        new_code_cell(OPTIONALITY),
        new_markdown_cell("""## 6. Outcome context: what a yard of separation is worth

Separation at release is an intermediate outcome. This layer converts it to football value in two stages, because outcomes exist only for the ~21% of routes that are targeted and quarterbacks target open receivers: (1) P(target | separation, route, coverage, situation); (2) completion, EPA and CPOE | target, with pass depth and QB identity controlled. Curves are by separation bin with game-bootstrap intervals and checked odd vs even weeks. The bridge test asks whether the replicated route-pair effects from section 3 show up in targeted outcomes."""),
        new_code_cell(OUTCOME),
        new_markdown_cell("""## 7. The tool: a Receiver Fit Card

Everything above composes into a projection a scout or coordinator can use before a rookie has run a route, built **only from components that replicated**:

1. **Combine layer** - height, weight, 40-yard-dash tracking (+ position, planned slot share) -> baseline separation with a player-grouped CV interval.
2. **Scheme layer** - route main effect + partner-route effect + the replicated route x route interaction, **empirical-Bayes shrunk** toward zero for sparse cells -> what a concept adds or subtracts for his route. No player parameter enters here, because none was found to modulate it.
3. **Deployment layer** - a planned repertoire -> replicated positive synergy unlocked, and which routes would unlock more.
4. **Outcome-context layer** - the projected separation band -> historical target rate, completion when targeted, EPA and CPOE, plus the depth-adjusted model completion for the route; labelled as conditional on being targeted.

The interval is wide by design: Combine inputs explain a modest share of between-receiver variance, and the card says so. Its value is in the *difference between plans*, which the scheme layer produces with no player-specific assumption at all."""),
        new_code_cell(TOOL),
        new_markdown_cell("""## 8. What did not work, and why that is informative

Each line below is a full study in the repository with its own report and tests."""),
        new_code_cell(NEGATIVES),
        new_markdown_cell("""## 9. Limitations, pre-registration, reproduction

**Limitations.** Observational throughout: routes, lineups and targets are chosen, not assigned. Only competition-cohort receivers (recent draft classes) are measured; the two cohort receivers are not the only receivers on the field. Separation is measured at release only. The 2025 season has been inspected repeatedly across these studies, so it is exploratory rather than a clean holdout. Bootstrap and permutation intervals condition on fitted models and resample one cluster type at a time.

**Pre-registered tests for the 2026 season** (exact rules in `optionality_study.py` and `route_combination_study.py`):
1. The FLAT-row cells replicate in sign: FLAT|CORNER, FLAT|OUT, FLAT|CROSS negative; FLAT|POST, FLAT|IN, FLAT|GO positive, each with ≥ 30 plays.
2. The route×route interaction matrix (marginals removed) correlates > 0.25 with the 2023–25 matrix across cells with ≥ 30 plays.
3. Separation of 2026 rookies is predicted from Combine height, weight and dash speed with lower RMSE than position alone (player-grouped).
4. League QB–receiver pair effects on CPOE have odd/even reliability below 0.15 (i.e. the chemistry null holds).
5. The completion-by-separation curve correlates > 0.9 with 2023–25, and targets in positive route-pair cells show higher completion than in negative cells.

**Promotion gate.** Layer 1 stays ridge (a mixed-effects model is identical without player history and worse for unseen rookies); Layer 2 cells are empirical-Bayes shrunk (τ = 0.18 yd; validated out-of-half, raw cells do not beat zero); Stage 2 was promoted to a calibrated, monotonic GBDT (AUC 0.760 → 0.768, log-loss 0.552 → 0.546, CIs clear of zero on both splits, ECE 0.019, placebo clean). Pair-assignment, chemistry premia, trait modulation and learned embeddings remain blocked. Full audit and tables: `model-gate-audit.md`, `model_gate_comparison.py`.

**Reproduce.** `README.md` lists every command. Tests: `python -m unittest -v test_fixed_design` (26 tests, including positive controls that the pair-effect and route-interaction methods recover injected effects)."""),
    ]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "language_info": {"name": "python"}}
    nbformat.write(nb, path)


if __name__ == "__main__":
    build(Path("kaggle_notebook.ipynb"))
    print("wrote kaggle_notebook.ipynb")
