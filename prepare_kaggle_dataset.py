"""Assemble the public Kaggle dataset: code, licence, docs, figures and AGGREGATED outputs only.

Competition Rule 6(b) requires public code to be shared on Kaggle under an OSI-approved
licence; the competition data has its own terms. This script therefore copies the source,
the MIT licence and the reports, plus only those study outputs that are summary statistics
or player/pair/cell-level aggregates. Per-play derivatives of the competition data (per-play
predictions, per-route trajectories, snap positions) are excluded; the notebook regenerates
them with FULL_RUN=1 if needed.
"""

import argparse
import shutil
from pathlib import Path


CODE = [
    "receiver_pair_audit.py", "receiver_pair_study.py", "cross_position_study.py", "nflverse_qb_wr_study.py",
    "offense_lineup_study.py", "nonlinear_lineup_study.py", "measured_set_study.py", "fixed_traits.py",
    "player_outcome_study.py", "pair_synergy_study.py", "league_qb_wr_synergy.py", "route_combination_study.py",
    "snap_positions.py", "ol_adjacency_study.py", "assignment_swap_study.py", "optionality_study.py",
    "trajectory_features.py", "trajectory_embedding_study.py", "outcome_context_layer.py", "receiver_fit_card.py",
    "make_figures.py", "build_notebook.py", "prepare_kaggle_dataset.py", "prepare_submission.py", "cell_shrinkage.py", "model_gate_comparison.py",
    "test_receiver_pair_audit.py", "test_receiver_pair_study.py", "test_cross_position_study.py",
    "test_nflverse_qb_wr_study.py", "test_offense_lineup_study.py", "test_nonlinear_lineup_study.py",
    "test_measured_set_study.py", "test_fixed_design.py",
]
DOCS = ["LICENSE", "README.md", "writeup.md", "research-plan.md", "model-gate-audit.md", "kaggle_notebook.ipynb", "receiver_fit_card.json"]
DOC_GLOB = "*-findings.md"
# Aggregated outputs the notebook reads. Everything else under *-output/ stays local.
AGGREGATES = {
    "fixed-player-output": ["results.json", "receiver_separation_player_seasons.csv",
                            "receiver_yac_over_expected_player_seasons.csv", "lineman_pressure_rate_player_seasons.csv"],
    "fixed-pair-output": ["results.json", "pair_effects.csv"],
    "league-qb-wr-output": ["results.json", "pair_effects_cpoe.csv", "pair_effects_epa.csv"],
    "route-combination-output": ["results.json", "route_pair_cells.csv"],
    "optionality-output": ["results.json", "route_cells.csv", "optionality_scores.csv"],
    "ol-adjacency-output": ["results.json", "adjacent_pair_effects.csv"],
    "assignment-swap-output": ["results.json", "swap_groups_folds_by_game_min3.csv", "swap_groups_folds_by_pair_min3.csv",
                               "swap_groups_folds_by_game_min5.csv", "swap_groups_folds_by_pair_min5.csv"],
    "trajectory-output": ["results.json"],
    "outcome-context-output": ["results.json"], "model-gate-output": ["results.json"],
    "offense-lineup-output": ["results.json"], "nonlinear-lineup-output": ["results.json"],
    "measured-set-output": ["results.json"], "study-output": ["results.json"],
    "cross-position-output": ["results.json"], "nflverse-qb-wr-output": ["results.json"], "audit-output": ["summary.json"],
}
EXCLUDED_NOTE = (
    "Per-play outputs (test_predictions.csv, pair_plays*.csv, game/combine trajectories, lineman snap positions) are "
    "derivatives of the competition data and are not redistributed here. Run the study scripts or the notebook with "
    "FULL_RUN=1 to regenerate them."
)


def assemble(repo, target):
    target.mkdir(parents=True, exist_ok=True)
    copied, missing = [], []
    for name in CODE + DOCS + sorted(p.name for p in repo.glob(DOC_GLOB)):
        src = repo / name
        if src.is_file():
            shutil.copy2(src, target / name)
            copied.append(name)
        else:
            missing.append(name)
    figures = repo / "figures"
    if figures.is_dir():
        shutil.copytree(figures, target / "figures", dirs_exist_ok=True)
    for folder, files in AGGREGATES.items():
        for name in files:
            src = repo / folder / name
            if src.is_file():
                (target / folder).mkdir(exist_ok=True)
                shutil.copy2(src, target / folder / name)
                copied.append(f"{folder}/{name}")
            else:
                missing.append(f"{folder}/{name}")
    (target / "EXCLUDED_OUTPUTS.md").write_text(EXCLUDED_NOTE + "\n", encoding="utf-8")
    return copied, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--target", type=Path, default=Path("kaggle-dataset"))
    args = parser.parse_args()
    copied, missing = assemble(args.repo.resolve(), args.target.resolve())
    total = sum(p.stat().st_size for p in args.target.rglob("*") if p.is_file())
    print(f"copied {len(copied)} files ({total / 1e6:.1f} MB) to {args.target}")
    if missing:
        print("missing (skipped):", ", ".join(missing))


if __name__ == "__main__":
    main()
