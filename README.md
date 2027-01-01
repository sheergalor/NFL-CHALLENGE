# Receiver-pair research

This first step checks whether the competition data has enough receiver pairs
to support the study in [research-plan.md](research-plan.md). It does not fit a
model or establish player synergy.

1. Sign in to Kaggle and accept the competition rules if required, then download
   and extract the [competition data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data).
2. With Python and pandas installed, run:

   ```sh
   python receiver_pair_audit.py /path/to/extracted-data --output-dir audit-output
   ```

The directory must contain `players.csv`, `combine_results.csv`,
`combine_tracking.csv`, `games.csv`, and `player_play.csv`. The audit writes
`summary.json` and `pair_counts.csv` in the output directory. It streams Combine
tracking and counts distinct player drill attempts, not tracking frames.

The usable sample consists of regular-season shotgun plays with exactly two
cohort players whose roster position is WR on the offense, nonmissing EPA, a
non-nullified penalty status, and at least one Combine player-tracking attempt
for each receiver. Other receivers outside the competition cohort may be on the
field. Tracking coverage alone does not establish that the same drill or usable
movement features are available for both players. Missing-data counts can
overlap. The by-season summary compares pairs and players with earlier seasons,
not earlier games in the same season.

To run the synthetic-data checks:

```sh
python -m unittest -v test_receiver_pair_audit
```

The competition download may contain an additional nested
`nfl-big-data-bowl-2027` directory; pass the directory containing the CSVs.

## Run the study

The study also requires NumPy, scikit-learn and Matplotlib. It was run with
Python 3.13, pandas 3.0.3, NumPy 1.26.4, scikit-learn 1.8.0 and Matplotlib
3.10.9.

```sh
python receiver_pair_study.py /path/to/extracted-data --output-dir study-output
python -m unittest -v test_receiver_pair_audit test_receiver_pair_study
```

The analysis selects receiver pairs using the same audit, derives features from
the `DAGGER_ROUTE_LEFT` and `SLANT_ROUTE_LEFT` Combine drills, tunes on 2024
after training on 2023, and evaluates on 2025 after refitting on 2023-2024.
Results are observational and not a validated coaching recommendation.

Outputs include `results.json`, per-play `test_predictions.csv`, per-player
`combine_tracking_features.csv`, `calibration.csv`, and
`model_comparison.png`. See [receiver-pair-findings.md](receiver-pair-findings.md)
for the findings and limitations.

## Cross-position pairs

The cross-position study uses the same dependencies and tests WR-TE, G-T,
T-TE and G-TE pairs with role-specific Combine drills.

```sh
python cross_position_study.py /path/to/extracted-data --output-dir cross-position-output
python -m unittest -v test_receiver_pair_audit test_receiver_pair_study test_cross_position_study
```

See [cross-position-findings.md](cross-position-findings.md) for the sample
definitions, results and limitations. The results are exploratory, not a
validated coaching recommendation.

## nflverse quarterback-receiver pairs

This analysis additionally requires `pyarrow` for the public Parquet files.
Download the current nflverse player crosswalk and 2023-2025 participation
files into a local directory:

```sh
mkdir -p /path/to/nflverse
curl -fsSL https://github.com/nflverse/nflverse-data/releases/download/players/players.csv \
  -o /path/to/nflverse/players.csv
for year in 2023 2024 2025; do
  curl -fsSL "https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_${year}.parquet" \
    -o "/path/to/nflverse/participation_${year}.parquet"
done
python nflverse_qb_wr_study.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir nflverse-qb-wr-output
python -m unittest -v test_receiver_pair_audit test_receiver_pair_study \
  test_cross_position_study test_nflverse_qb_wr_study
```

Participation data is FTN Data via nflverse under CC BY-SA 4.0; see the
[nflverse documentation](https://nflreadr.nflverse.com/reference/load_participation.html).
See [nflverse-qb-wr-findings.md](nflverse-qb-wr-findings.md) for the join
checks, results, and limitations.

## Full offensive lineups and Combine traits

Using the same competition and nflverse inputs:

```sh
python offense_lineup_study.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir offense-lineup-output
python -m unittest -v test_receiver_pair_audit test_receiver_pair_study \
  test_cross_position_study test_nflverse_qb_wr_study test_offense_lineup_study
```

See [offense-lineup-findings.md](offense-lineup-findings.md) for sample
selection, physical traits, results and limitations. These are exploratory
observational results, not lineup recommendations.

## Neural-network and tree comparison

The nonlinear comparison uses the same inputs and selection as the full
offensive-lineup study. It tunes ridge regression, an extra-trees ensemble and
a small neural network on 2024, then refits on 2023-2024 and evaluates 2025.
Each model is evaluated both with and without the selected Combine traits;
the neural-network comparison uses three random initializations. A
context-only ridge model is also included as a simpler baseline.

```sh
python nonlinear_lineup_study.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir nonlinear-lineup-output
python -m unittest -v test_nonlinear_lineup_study test_offense_lineup_study
```

The output includes per-play predictions and comparison metrics. See
[nonlinear-lineup-findings.md](nonlinear-lineup-findings.md) for results and
limitations. The 2025 season was already inspected in prior studies and is
not a fresh confirmatory holdout.

## Measured-player set network

This study keeps plays with at least two tracked competition-cohort WR, TE,
guard, tackle or center players. It uses only these measured players as
player inputs; the other offensive participants still affect the outcome.
It additionally requires PyTorch. The recorded experiment used PyTorch
2.14.0.

```sh
python measured_set_study.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir measured-set-output
python -m unittest -v test_measured_set_study test_offense_lineup_study
```

See [measured-set-findings.md](measured-set-findings.md) for the selection,
results and limitations. The 2025 season was previously inspected and is
not an untouched test.

## Corrected design

An audit of the six studies above found their null results were largely
attributable to setup: drill-derived "speed" features that did not track the
official 40 time, a team-EPA-per-play outcome that is ~99.8% noise relative to
pre-snap information, test players absent from training, and penalties pinned
to the grid edge. The corrected studies use validated 40-yard-dash features
(`fixed_traits.py`), player-specific outcomes at player-season or pair-season
level, role controls, and grouped cross-validation.

```sh
python player_outcome_study.py /path/to/extracted-data --output-dir fixed-player-output
python pair_synergy_study.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir fixed-pair-output
python -m unittest -v test_fixed_design
```

See [fixed-design-findings.md](fixed-design-findings.md) for the audit
summary, results, and which original conclusions changed.

## League-wide QB–receiver synergy

Uses nflverse play-by-play for all NFL targets 2023–2025 (download commands in
[league-qb-wr-findings.md](league-qb-wr-findings.md)). Leave-pair-out additive
baselines, identifiable pairs only, odd/even and cross-season reliability, and
a shuffle control.

```sh
python league_qb_wr_synergy.py /path/to/extracted-data \
  --nflverse-dir /path/to/nflverse --output-dir league-qb-wr-output
```

## Strategy fit: route combinations and adjacent linemen

Route-combination synergy for cohort receiver pairs (with a permutation null
for the route×route interaction) and adjacent offensive-line pairs located
from snap positions in game tracking.

```sh
python snap_positions.py /path/to/extracted-data --output ol-adjacency-output/lineman_snap_positions.csv
python route_combination_study.py /path/to/extracted-data --output-dir route-combination-output
python ol_adjacency_study.py /path/to/extracted-data \
  --snap-positions ol-adjacency-output/lineman_snap_positions.csv --output-dir ol-adjacency-output
```

See [strategy-fit-findings.md](strategy-fit-findings.md).

## Assignment optimisation (who runs which leg)

Builds Combine-trait and route-history engines and validates them on plays
where the same receiver pair ran the same concept both ways, with game-grouped
and the stricter pair-grouped folds.

```sh
python assignment_swap_study.py /path/to/extracted-data --output-dir assignment-swap-output
```

See [assignment-swap-findings.md](assignment-swap-findings.md).

## Modulation and strategic optionality

Tests whether Combine/usage parameters scale the replicated route×route
interaction (cross-fitted, game-bootstrap, shuffle control) and scores each
receiver by the replicated positive combinations his repertoire unlocks.

```sh
python optionality_study.py /path/to/extracted-data --output-dir optionality-output
```

See [optionality-findings.md](optionality-findings.md).

## Learned trajectory embeddings

Converts Combine drill and NFL route tracking to a common kinematic
representation, fits PCA and autoencoder encoders on training-fold NFL routes,
and tests whether the Combine embedding predicts in-game movement style or
separation beyond hand-made traits. Requires PyTorch.

```sh
python trajectory_features.py /path/to/extracted-data --output-dir trajectory-output
python trajectory_embedding_study.py /path/to/extracted-data \
  --trajectory-dir trajectory-output --output-dir trajectory-output
```

See [trajectory-embedding-findings.md](trajectory-embedding-findings.md),
including the coordinate-system pitfall that produced a false positive in the
first run.

## Licensing and publishing (Competition Rules §6)

- **Code licence:** MIT (`LICENSE`) — OSI-approved, no commercial restriction, as Rule 6(b) requires for publicly shared competition code. Replace the copyright holder line with your name(s) before publishing.
- **Dependencies** (Rule 6(c)): pandas, numpy, scipy, scikit-learn, torch, threadpoolctl — BSD-3; pyarrow, kagglehub — Apache-2.0; matplotlib — PSF. All OSI-approved without commercial limits.
- **Where to share:** only on Kaggle (the competition notebook and/or a Kaggle Dataset attached to it). Do not share the code privately with other teams during the competition period (Rule 6(a)). A GitHub mirror is fine *after* it is on Kaggle, under the same licence.
- **What to publish:** `python prepare_kaggle_dataset.py` assembles `kaggle-dataset/` — source, LICENSE, reports, figures, the notebook and **aggregated** outputs only (results JSON; player-, pair- and cell-level tables). Per-play derivatives of the competition data (per-play predictions, route trajectories, snap positions) are excluded and are regenerated by the notebook with `FULL_RUN=1`. The notebook has been verified to run from this subset alone.
- **External data:** nflverse participation (FTN Data) and play-by-play are redistributed by nflverse under their own terms (participation: CC BY-SA 4.0). Upload them as a separate Kaggle Dataset with attribution; confirm the current licence text on each nflverse release page, and confirm external public data is permitted under the Competition-Specific Rules before submitting.

## Kaggle submission

- `writeup.md` — the competition writeup (figures in `figures/`, regenerated by `python make_figures.py /path/to/extracted-data`).
- `kaggle_notebook.ipynb` — built by `python build_notebook.py`; reproduces every figure and number from the saved study outputs, or re-runs all studies with `FULL_RUN=1`.

To run on Kaggle: attach the competition dataset; upload the `kaggle-dataset/` folder produced by `prepare_kaggle_dataset.py` as a **public** dataset named `nfl-synergy-code`; upload the nflverse files (`players.csv`, `participation_2023-2025.parquet`, `play_by_play_2023-2025.parquet`) as a dataset named `nflverse-2023-2025`. Paths can be overridden in the first code cell.

## Receiver Fit Card (tool)

`receiver_fit_card.py` fits the projection layers from the saved outputs and writes `receiver_fit_card.json`; `ReceiverFitCard.load()` gives a scout-facing object with `project_baseline`, `concept_table`, `project_in_concept`, `optionality` and `card`.

```sh
python receiver_fit_card.py /path/to/extracted-data
```

## Outcome-context layer

Converts separation at release into targets, completions, EPA and CPOE in two stages (P(target), then outcome | target with depth and QB controlled), with odd/even curve stability and a pooled bridge test from the replicated route-pair cells to outcomes. Feeds Layer 4 of the Receiver Fit Card.

```sh
python outcome_context_layer.py /path/to/extracted-data --nflverse-dir /path/to/nflverse
python receiver_fit_card.py /path/to/extracted-data   # re-fit the card with the outcome layer attached
```

## One-command staging

```sh
python prepare_submission.py --nflverse-dir /path/to/nflverse
```

Builds `kaggle-submission/` with the writeup and figures, the notebook, the two datasets (code under MIT; nflverse with attribution) each with a `dataset-metadata.json`, and `SUBMISSION_CHECKLIST.md`.

## Promotion gate

`model-gate-audit.md` audits every card layer against the pre-promotion checklist (grouped CV, in-fold preprocessing, partner-history isolation, shuffle controls, cluster bootstrap, interval coverage / calibration, sparse-cell shrinkage, baseline beat on a temporal split). Shrinkage: `python cell_shrinkage.py` (rewrites `optionality-output/route_cells.csv` with `gamma_shrunk`; the card uses it automatically).

Fair comparison against the gate's higher-complexity candidates (mixed-effects for Layer 1, calibrated monotonic GBDT for Stage 2, out-of-half validation of cell shrinkage): `python model_gate_comparison.py /path/to/extracted-data --nflverse-dir /path/to/nflverse` → `model-gate-output/results.json`. Requires `statsmodels` (BSD-3).
