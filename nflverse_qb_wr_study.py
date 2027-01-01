"""Explore quarterback-receiver pairs using nflverse participation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns
from receiver_pair_study import (
    ALPHAS, CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, TRACKING_TRAITS,
    cluster_rmse_difference, extract_tracking_features, load_play_context, metrics,
)


TARGET = "expected_points_added"


def build_candidate_rows(data_dir, nflverse_dir):
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string"
    )
    assert_unique(players, ["nfl_id"], "competition players")
    crosswalk = read_columns(
        nflverse_dir / "players.csv", ["nfl_id", "gsis_id"], dtype="string"
    ).dropna().drop_duplicates()
    crosswalk = crosswalk.loc[crosswalk["nfl_id"].isin(players["nfl_id"])]
    assert_unique(crosswalk, ["nfl_id"], "nflverse player crosswalk")
    assert_unique(crosswalk, ["gsis_id"], "nflverse player crosswalk")
    missing = set(players["nfl_id"]) - set(crosswalk["nfl_id"])
    if missing:
        raise ValueError(f"{len(missing)} competition players lack an nflverse crosswalk")
    receivers = players.loc[players["nfl_position"].eq("WR")]
    games = read_columns(
        data_dir / "games.csv", ["game_id", "season", "season_type"],
        dtype={"game_id": "string", "season_type": "string"},
    )
    assert_unique(games, ["game_id"], "games")
    columns = [
        *PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "offense_formation",
        "expected_points_added", "play_nullified_by_penalty",
    ]
    plays = read_columns(
        data_dir / "player_play.csv", columns,
        dtype={column: "string" for column in columns if column != TARGET},
    )
    if plays[PLAY_KEY + ["nfl_id", "team_abbr", "possession_team"]].isna().any().any():
        raise ValueError("Missing play, team, or player keys in player_play.csv")
    assert_unique(plays, PLAY_KEY + ["nfl_id"], "player_play.csv")
    for column in ["possession_team", "offense_formation", TARGET, "play_nullified_by_penalty"]:
        if plays.groupby(PLAY_KEY)[column].nunique(dropna=False).gt(1).any():
            raise ValueError(f"Inconsistent {column} within a play")
    plays = plays.merge(games, on="game_id", how="left", validate="many_to_one", indicator=True)
    if plays["_merge"].ne("both").any():
        raise ValueError("player_play.csv contains games missing from games.csv")
    plays = plays.drop(columns="_merge")
    plays = plays.loc[
        plays["season_type"].eq("REG")
        & plays["season"].isin([2023, 2024, 2025])
        & plays["team_abbr"].eq(plays["possession_team"])
        & plays["nfl_id"].isin(receivers["nfl_id"])
        & plays["offense_formation"].eq("SHOTGUN")
        & plays["play_nullified_by_penalty"].eq("N")
        & plays[TARGET].notna()
    ].copy()
    plays["cohort_receivers"] = plays.groupby(PLAY_KEY)["nfl_id"].transform("size")
    plays = plays.loc[plays["cohort_receivers"].eq(1)].merge(
        crosswalk, on="nfl_id", validate="many_to_one"
    )
    participation = []
    for year in [2023, 2024, 2025]:
        path = nflverse_dir / f"participation_{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Required nflverse participation file not found: {path}")
        frame = pd.read_parquet(
            path, columns=["old_game_id", "play_id", "possession_team",
                           "offense_players", "offense_positions"]
        )
        frame["game_id"] = frame["old_game_id"].astype("string")
        frame["play_id"] = frame["play_id"].astype("Int64").astype("string")
        frame["season"] = year
        participation.append(frame.drop(columns="old_game_id"))
    participation = pd.concat(participation, ignore_index=True)
    assert_unique(participation, PLAY_KEY + ["season"], "nflverse participation")
    joined = plays.merge(
        participation, on=PLAY_KEY + ["season"], how="left", validate="one_to_one",
        suffixes=("", "_nflverse"), indicator=True,
    )
    counts = {
        "cohort_players_mapped": len(crosswalk),
        "candidate_plays": len(joined),
        "unmatched_play": 0,
        "possession_mismatch": 0,
        "missing_or_misaligned_lineup": 0,
        "receiver_not_in_offense": 0,
        "not_exactly_one_qb": 0,
    }
    valid_rows = []
    for _, row in joined.iterrows():
        if row["_merge"] != "both":
            counts["unmatched_play"] += 1
            continue
        team_comp = "LAR" if row["possession_team"] == "LA" else row["possession_team"]
        nfl_team = row["possession_team_nflverse"]
        team_nfl = "LAR" if nfl_team == "LA" else nfl_team
        if pd.isna(team_nfl) or team_comp != team_nfl:
            counts["possession_mismatch"] += 1
            continue
        player_list, positions = row["offense_players"], row["offense_positions"]
        if not isinstance(player_list, str) or not isinstance(positions, str):
            counts["missing_or_misaligned_lineup"] += 1
            continue
        player_list, positions = player_list.split(";"), positions.split(";")
        if len(player_list) != len(positions):
            counts["missing_or_misaligned_lineup"] += 1
            continue
        if row["gsis_id"] not in player_list:
            counts["receiver_not_in_offense"] += 1
            continue
        qbs = [player for player, position in zip(player_list, positions) if position == "QB"]
        if len(qbs) != 1:
            counts["not_exactly_one_qb"] += 1
            continue
        valid_rows.append({
            "game_id": row["game_id"], "play_id": row["play_id"],
            "season": row["season"], "team_abbr": row["team_abbr"],
            "receiver_1": row["nfl_id"], "wr_gsis": row["gsis_id"], "qb_gsis": qbs[0],
            TARGET: row[TARGET],
        })
    counts["valid_plays"] = len(valid_rows)
    return pd.DataFrame(valid_rows), receivers, counts


def model(numeric, categories, alpha):
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categories),
    ])
    return Pipeline([("prepare", preprocess), ("ridge", Ridge(alpha=alpha))])


def run_models(plays):
    if plays[CONTEXT_NUMERIC + CONTEXT_CATEGORICAL].isna().any().any():
        raise ValueError("Eligible plays contain missing game context")
    train = plays.loc[plays["season"].eq(2023)]
    validation = plays.loc[plays["season"].eq(2024)]
    test = plays.loc[plays["season"].eq(2025)]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Eligible plays required in 2023, 2024 and 2025")
    history = pd.concat([train, validation])
    predictions = test[PLAY_KEY + ["season", "qb_gsis", "wr_gsis", TARGET]].copy()
    history_pairs = set(zip(history["qb_gsis"], history["wr_gsis"]))
    qbs, wrs = set(history["qb_gsis"]), set(history["wr_gsis"])
    predictions["pair_group"] = [
        "known_pair" if (qb, wr) in history_pairs else (
            "new_pair_known_players" if qb in qbs and wr in wrs else "new_player"
        )
        for qb, wr in zip(test["qb_gsis"], test["wr_gsis"])
    ]
    specs = {
        "context": (CONTEXT_NUMERIC, CONTEXT_CATEGORICAL),
        "individual": (CONTEXT_NUMERIC + TRACKING_TRAITS, CONTEXT_CATEGORICAL + ["qb_gsis", "wr_gsis"]),
        "pair": (CONTEXT_NUMERIC + TRACKING_TRAITS, CONTEXT_CATEGORICAL + ["qb_gsis", "wr_gsis", "pair_id"]),
    }
    results = {}
    for name, (numeric, categories) in specs.items():
        scores = {}
        for alpha in ALPHAS:
            fitted = model(numeric, categories, alpha)
            fitted.fit(train, train[TARGET])
            scores[alpha] = float(np.sqrt(mean_squared_error(validation[TARGET], fitted.predict(validation))))
        alpha = min(scores, key=scores.get)
        fitted = model(numeric, categories, alpha)
        fitted.fit(history, history[TARGET])
        predictions[name] = fitted.predict(test)
        results[name] = {
            "selected_alpha": alpha,
            "validation_rmse_by_alpha": {str(k): v for k, v in scores.items()},
            "test": metrics(test[TARGET], predictions[name]),
        }
    groups = {}
    for group, rows in predictions.groupby("pair_group"):
        groups[group] = {
            "plays": len(rows),
            "pairs": len(rows[["qb_gsis", "wr_gsis"]].drop_duplicates()),
            "games": int(rows["game_id"].nunique()),
            "models": {name: metrics(rows[TARGET], rows[name]) for name in specs},
        }
    comparison = {
        "rmse_improvement": results["individual"]["test"]["rmse"] - results["pair"]["test"]["rmse"],
        "game_bootstrap_95_percent_interval": cluster_rmse_difference(
            predictions[TARGET], predictions["individual"], predictions["pair"], predictions["game_id"]
        ),
        "pair_bootstrap_95_percent_interval": cluster_rmse_difference(
            predictions[TARGET], predictions["individual"], predictions["pair"],
            predictions["qb_gsis"] + "/" + predictions["wr_gsis"],
        ),
        "positive_favors": "pair",
    }
    return results, groups, comparison, predictions


def evaluate(data_dir, nflverse_dir, output_dir):
    candidates, receivers, join_counts = build_candidate_rows(data_dir, nflverse_dir)
    features, tracking_quality = extract_tracking_features(data_dir, set(receivers["nfl_id"]))
    plays = candidates.merge(
        features, left_on="receiver_1", right_on="nfl_id", how="left", validate="many_to_one"
    )
    before_tracking = len(plays)
    plays = plays.loc[plays[TRACKING_TRAITS].notna().all(axis=1)].copy()
    plays = load_play_context(data_dir, plays)
    plays["pair_id"] = plays["qb_gsis"] + "/" + plays["wr_gsis"]
    sample = {}
    for year in [2023, 2024, 2025]:
        subset = plays.loc[plays["season"].eq(year)]
        sample[str(year)] = {
            "plays": len(subset), "games": int(subset["game_id"].nunique()),
            "pairs": len(subset[["qb_gsis", "wr_gsis"]].drop_duplicates()),
            "quarterbacks": int(subset["qb_gsis"].nunique()),
            "receivers": int(subset["wr_gsis"].nunique()),
        }
    results, groups, comparison, predictions = run_models(plays)
    report = {
        "description": (
            "Exploratory observational QB-WR analysis, not a causal or deployment-ready ranking. "
            "2025 data were previously inspected and are not an untouched holdout."
        ),
        "selection": (
            "Regular-season, non-nullified shotgun plays with exactly one competition-cohort "
            "receiver on offense, one QB in nflverse participation, valid receiver Combine "
            "tracking, and nonmissing EPA."
        ),
        "join_counts": join_counts,
        "plays_missing_selected_receiver_tracking": before_tracking - len(plays),
        "tracking_quality": tracking_quality,
        "sample": sample,
        "split": {"train_for_tuning": 2023, "tune": 2024, "refit": [2023, 2024], "test": 2025},
        "models": results, "test_by_pair_group": groups, "comparison": comparison,
        "bootstrap": {
            "replicates": 2000, "seed": 2027, "units": ["game", "QB-WR pair"],
            "caveat": (
                "Each interval resamples one type of cluster, not all dependencies "
                "among teams, players and games; model fitting is not repeated."
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing competition CSVs")
    parser.add_argument("--nflverse-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.nflverse_dir, args.output_dir)
    print(json.dumps({key: report[key] for key in ["join_counts", "sample", "models", "comparison"]}, indent=2))


if __name__ == "__main__":
    main()
