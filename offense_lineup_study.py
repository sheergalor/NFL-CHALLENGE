"""Explore full offensive lineups using nflverse participation and Combine tracking."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns
from cross_position_study import ROLE_DRILLS, TRAITS, extract_role_features
from receiver_pair_study import (
    ALPHAS, CONTEXT_CATEGORICAL, CONTEXT_NUMERIC,
    cluster_rmse_difference, load_play_context, metrics,
)


TARGET = "expected_points_added"
ROLE_DRILLS = {
    **ROLE_DRILLS,
    "C": ("SKILL_DRILLS_OL", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"),
}
ROLE_GROUPS = {"WR": "WR", "TE": "TE", "G": "OL", "T": "OL", "C": "OL"}
GROUPS = ["WR", "TE", "OL"]
PHYSICAL_TRAITS = TRAITS + ["forty", "ten_yd_split", "combine_height", "combine_weight"]
INTERACTION_TRAITS = [
    "speed_p90", "initial_speed_change", "turn_rate_p90", "combine_height", "combine_weight",
]
GROUP_COUNTS = [f"tracked_{group}_count" for group in GROUPS]
GROUP_TRAITS = [f"{group}_{trait}" for group in GROUPS for trait in PHYSICAL_TRAITS]


def parse_lineup(value):
    if not isinstance(value, str):
        return None
    players = value.split(";")
    if len(players) != 11 or len(set(players)) != 11 or any(not item for item in players):
        return None
    return tuple(sorted(players))


def build_lineups(data_dir, nflverse_dir):
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string"
    )
    assert_unique(players, ["nfl_id"], "competition players")
    tracked = players.loc[players["nfl_position"].isin(ROLE_GROUPS)]
    crosswalk = read_columns(
        nflverse_dir / "players.csv", ["nfl_id", "gsis_id"], dtype="string"
    ).dropna().drop_duplicates()
    crosswalk = crosswalk.loc[crosswalk["nfl_id"].isin(tracked["nfl_id"])]
    assert_unique(crosswalk, ["nfl_id"], "tracked-player crosswalk")
    assert_unique(crosswalk, ["gsis_id"], "tracked-player crosswalk")
    if set(tracked["nfl_id"]) - set(crosswalk["nfl_id"]):
        raise ValueError("Some tracked offensive players lack a unique nflverse crosswalk")
    features, tracking_quality = extract_role_features(data_dir, players, ROLE_DRILLS)
    conventional = read_columns(
        data_dir / "combine_results.csv",
        ["nfl_id", "forty", "ten_yd_split", "combine_height", "combine_weight"],
        dtype={"nfl_id": "string"},
    )
    assert_unique(conventional, ["nfl_id"], "combine_results.csv")
    tracked_features = tracked.merge(crosswalk, on="nfl_id", validate="one_to_one")
    tracked_features = tracked_features.merge(
        features.drop(columns="nfl_position"), on="nfl_id", how="left", validate="one_to_one"
    ).merge(conventional, on="nfl_id", how="left", validate="one_to_one")

    games = read_columns(
        data_dir / "games.csv", ["game_id", "season", "season_type"],
        dtype={"game_id": "string", "season_type": "string"},
    )
    assert_unique(games, ["game_id"], "games")
    columns = [
        *PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "offense_formation",
        TARGET, "play_nullified_by_penalty",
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
    eligible = plays.loc[
        plays["season_type"].eq("REG")
        & plays["season"].isin([2023, 2024, 2025])
        & plays["team_abbr"].eq(plays["possession_team"])
        & plays["nfl_id"].isin(tracked["nfl_id"])
        & plays["play_nullified_by_penalty"].eq("N")
        & plays[TARGET].notna()
        & plays["offense_formation"].notna()
    ].copy()
    eligible = eligible.merge(tracked_features, on="nfl_id", how="left", validate="many_to_one")
    eligible["tracking_complete"] = eligible[TRAITS].notna().all(axis=1)
    eligible["role_group"] = eligible["nfl_position"].map(ROLE_GROUPS)
    for group in GROUPS:
        mask = eligible["role_group"].eq(group)
        eligible[f"tracked_{group}_count"] = mask.astype(int)
        for trait in PHYSICAL_TRAITS:
            eligible[f"{group}_{trait}"] = eligible[trait].where(mask)
    aggregated = eligible.groupby(PLAY_KEY, as_index=False).agg(
        season=("season", "first"),
        team_abbr=("team_abbr", "first"),
        possession_team=("possession_team", "first"),
        offense_formation=("offense_formation", "first"),
        expected_points_added=(TARGET, "first"),
        tracked_players=("gsis_id", list),
        all_tracking_complete=("tracking_complete", "all"),
        **{count: (count, "sum") for count in GROUP_COUNTS},
        **{trait: (trait, "mean") for trait in GROUP_TRAITS},
    )
    participation = []
    for year in [2023, 2024, 2025]:
        path = nflverse_dir / f"participation_{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing nflverse participation file: {path}")
        frame = pd.read_parquet(
            path, columns=["old_game_id", "play_id", "possession_team", "offense_players"]
        )
        frame["game_id"] = frame["old_game_id"].astype("string")
        frame["play_id"] = frame["play_id"].astype("Int64").astype("string")
        frame["season"] = year
        participation.append(frame.drop(columns="old_game_id"))
    participation = pd.concat(participation, ignore_index=True)
    assert_unique(participation, PLAY_KEY + ["season"], "nflverse participation")
    joined = aggregated.merge(
        participation, on=PLAY_KEY + ["season"], how="left", validate="one_to_one",
        suffixes=("", "_nflverse"), indicator=True,
    )
    counts = {
        "candidate_plays": len(joined), "unmatched_play": 0, "possession_mismatch": 0,
        "invalid_lineup": 0, "cohort_players_missing_from_lineup": 0,
        "incomplete_player_tracking": 0,
    }
    valid = []
    for _, row in joined.iterrows():
        if row["_merge"] != "both":
            counts["unmatched_play"] += 1
            continue
        comp_team = "LAR" if row["possession_team"] == "LA" else row["possession_team"]
        nfl_team = row["possession_team_nflverse"]
        nfl_team = "LAR" if nfl_team == "LA" else nfl_team
        if pd.isna(nfl_team) or comp_team != nfl_team:
            counts["possession_mismatch"] += 1
            continue
        lineup = parse_lineup(row["offense_players"])
        if lineup is None:
            counts["invalid_lineup"] += 1
            continue
        if not set(row["tracked_players"]).issubset(lineup):
            counts["cohort_players_missing_from_lineup"] += 1
            continue
        if not row["all_tracking_complete"]:
            counts["incomplete_player_tracking"] += 1
            continue
        values = {column: row[column] for column in [
            *PLAY_KEY, "season", "team_abbr", "offense_formation", TARGET,
            *GROUP_COUNTS, *GROUP_TRAITS,
        ]}
        values["lineup"] = lineup
        valid.append(values)
    counts["valid_plays"] = len(valid)
    if not valid:
        raise ValueError("No complete offensive lineups passed the join checks")
    return pd.DataFrame(valid), counts, tracking_quality


def add_lineup_features(plays):
    result = plays.copy()
    result["lineup_key"] = result["lineup"].map(lambda items: ";".join(sorted(items)))
    result["lineup_formation"] = result["offense_formation"] + "|" + result["lineup_key"]
    result["player_features"] = result["lineup"].map(lambda items: {str(item): 1.0 for item in items})
    result["player_formation_features"] = [
        {f"{formation}|{player}": 1.0 for player in lineup}
        for formation, lineup in zip(result["offense_formation"], result["lineup"])
    ]
    interactions = []
    for row in result.to_dict("records"):
        terms = {}
        for group in GROUPS:
            for trait in INTERACTION_TRAITS:
                value = row[f"{group}_{trait}"]
                if pd.notna(value):
                    terms[f"formation|{row['offense_formation']}|{group}|{trait}"] = float(value)
        for first, second in combinations(GROUPS, 2):
            for trait in INTERACTION_TRAITS:
                a, b = row[f"{first}_{trait}"], row[f"{second}_{trait}"]
                if pd.notna(a) and pd.notna(b):
                    terms[f"cross_role|{first}|{second}|{trait}"] = float(a) * float(b)
        interactions.append(terms)
    result["physical_interactions"] = interactions
    return result


def lineup_model(kind, alpha):
    numeric = CONTEXT_NUMERIC + GROUP_COUNTS
    if kind in ["individual_traits", "strategy", "traits_interaction", "lineup"]:
        numeric += GROUP_TRAITS
    categories = CONTEXT_CATEGORICAL + ["offense_formation"]
    if kind == "lineup":
        categories += ["lineup_formation"]
    transforms = [
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categories),
    ]
    if kind in ["individual", "individual_traits", "strategy", "traits_interaction", "lineup"]:
        transforms.append(("players", DictVectorizer(), "player_features"))
    if kind in ["strategy", "traits_interaction", "lineup"]:
        transforms.append(("player_formation", DictVectorizer(), "player_formation_features"))
    if kind in ["traits_interaction", "lineup"]:
        transforms.append(("physical_interactions", Pipeline([
            ("vectorize", DictVectorizer()),
            ("scale", StandardScaler(with_mean=False)),
        ]), "physical_interactions"))
    return Pipeline([
        ("prepare", ColumnTransformer(transforms, sparse_threshold=1.0)),
        ("ridge", Ridge(alpha=alpha)),
    ])


def classify_lineups(history, test):
    known_lineups = set(history["lineup_key"])
    known_formation_lineups = set(history["lineup_formation"])
    known_players = {player for lineup in history["lineup"] for player in lineup}
    return [
        "known_lineup_formation" if key_form in known_formation_lineups else (
            "known_lineup_new_formation" if key in known_lineups else (
                "new_lineup_known_players" if set(lineup).issubset(known_players)
                else "new_lineup_new_player"
            )
        )
        for key_form, key, lineup in zip(
            test["lineup_formation"], test["lineup_key"], test["lineup"]
        )
    ]


def run_models(plays):
    if plays[CONTEXT_NUMERIC + CONTEXT_CATEGORICAL + ["offense_formation"]].isna().any().any():
        raise ValueError("Eligible plays contain missing game context")
    train = plays.loc[plays["season"].eq(2023)]
    validation = plays.loc[plays["season"].eq(2024)]
    test = plays.loc[plays["season"].eq(2025)]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Eligible plays required in 2023, 2024 and 2025")
    history = pd.concat([train, validation])
    predictions = test[
        PLAY_KEY + ["season", "team_abbr", "offense_formation", "lineup_key",
                    "lineup_formation", TARGET]
    ].copy()
    predictions["lineup_group"] = classify_lineups(history, test)
    results = {}
    for kind in ["context", "individual", "individual_traits", "strategy", "traits_interaction", "lineup"]:
        scores = {}
        for alpha in ALPHAS:
            fitted = lineup_model(kind, alpha)
            fitted.fit(train, train[TARGET])
            scores[alpha] = float(
                np.sqrt(mean_squared_error(validation[TARGET], fitted.predict(validation)))
            )
        alpha = min(scores, key=scores.get)
        fitted = lineup_model(kind, alpha)
        fitted.fit(history, history[TARGET])
        predictions[kind] = fitted.predict(test)
        results[kind] = {
            "selected_alpha": alpha,
            "validation_rmse_by_alpha": {str(k): v for k, v in scores.items()},
            "test": metrics(test[TARGET], predictions[kind]),
        }
    groups = {}
    for group, rows in predictions.groupby("lineup_group"):
        groups[group] = {
            "plays": len(rows),
            "lineups": int(rows["lineup_key"].nunique()),
            "games": int(rows["game_id"].nunique()),
            "models": {name: metrics(rows[TARGET], rows[name]) for name in results},
        }
    comparisons = {}
    for name, first, second in [
        ("physical_traits_vs_individual", "individual", "individual_traits"),
        ("strategy_vs_individual_traits", "individual_traits", "strategy"),
        ("physical_interactions_vs_strategy", "strategy", "traits_interaction"),
        ("lineup_vs_physical_interactions", "traits_interaction", "lineup"),
        ("lineup_vs_individual_traits", "individual_traits", "lineup"),
    ]:
        comparisons[name] = {
            "rmse_improvement": results[first]["test"]["rmse"] - results[second]["test"]["rmse"],
            "game_bootstrap_95_percent_interval": cluster_rmse_difference(
                predictions[TARGET], predictions[first], predictions[second], predictions["game_id"]
            ),
            "lineup_bootstrap_95_percent_interval": cluster_rmse_difference(
                predictions[TARGET], predictions[first], predictions[second], predictions["lineup_key"]
            ),
            "positive_favors": second,
        }
    return results, groups, comparisons, predictions


def evaluate(data_dir, nflverse_dir, output_dir):
    lineups, join_counts, tracking_quality = build_lineups(data_dir, nflverse_dir)
    plays = add_lineup_features(load_play_context(data_dir, lineups))
    sample = {}
    for year in [2023, 2024, 2025]:
        subset = plays.loc[plays["season"].eq(year)]
        sample[str(year)] = {
            "plays": len(subset), "games": int(subset["game_id"].nunique()),
            "teams": int(subset["team_abbr"].nunique()),
            "lineups": int(subset["lineup_key"].nunique()),
            "lineup_formations": int(subset["lineup_formation"].nunique()),
            "formations": {str(k): int(v) for k, v in subset["offense_formation"].value_counts().items()},
            "plays_with_tracked_group": {
                group: int(subset[f"tracked_{group}_count"].gt(0).sum()) for group in GROUPS
            },
            "missing_group_traits_when_group_present": {
                f"{group}_{trait}": int(
                    (subset[f"tracked_{group}_count"].gt(0)
                     & subset[f"{group}_{trait}"].isna()).sum()
                )
                for group in GROUPS for trait in PHYSICAL_TRAITS
            },
        }
    results, groups, comparisons, predictions = run_models(plays)
    formations = {}
    for formation, rows in predictions.groupby("offense_formation"):
        formations[formation] = {
            "plays": len(rows),
            "lineups": int(rows["lineup_key"].nunique()),
            "games": int(rows["game_id"].nunique()),
            "models": {name: metrics(rows[TARGET], rows[name]) for name in results},
        }
    report = {
        "description": (
            "Exploratory observational 11-player offense study; not a causal or "
            "deployment-ready lineup recommender. 2025 data were previously inspected."
        ),
        "selection": (
            "Regular-season, non-nullified offensive plays with valid EPA and formation, "
            "at least one competition-cohort WR, TE, guard, tackle or center "
            "with Combine tracking, and "
            "11 distinct nflverse offensive participants."
        ),
        "join_counts": join_counts,
        "tracking_quality": tracking_quality,
        "sample": sample,
        "split": {"train_for_tuning": 2023, "tune": 2024, "refit": [2023, 2024], "test": 2025},
        "models": results, "test_by_lineup_group": groups,
        "test_by_formation": formations, "comparisons": comparisons,
        "bootstrap": {
            "replicates": 2000, "seed": 2027, "units": ["game", "11-player lineup"],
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
    print(json.dumps({key: report[key] for key in ["join_counts", "sample", "models", "comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
