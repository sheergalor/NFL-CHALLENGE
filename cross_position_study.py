"""Explore cross-position offensive pairs using Combine tracking."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns
from receiver_pair_study import (
    ALPHAS,
    CONTEXT_CATEGORICAL,
    CONTEXT_NUMERIC,
    cluster_rmse_difference,
    load_play_context,
    make_model,
    metrics,
    summarize_attempt,
)


PAIR_TYPES = [("WR", "TE"), ("G", "T"), ("T", "TE"), ("G", "TE")]
ROLE_DRILLS = {
    "WR": ("SKILL_DRILLS_WR", "SLANT_ROUTE_LEFT"),
    "TE": ("SKILL_DRILLS_TE", "FLAT_ROUTE_LEFT"),
    "G": ("SKILL_DRILLS_OL", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"),
    "T": ("SKILL_DRILLS_OL", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"),
}
TRAITS = ["speed_p90", "accel_p90", "initial_speed_change", "turn_rate_p90"]
TARGET = "expected_points_added"


def load_offensive_plays(data_dir):
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string"
    )
    assert_unique(players, ["nfl_id"], "players")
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
    plays = plays.merge(players, on="nfl_id", how="left", validate="many_to_one", indicator=True)
    if plays["_merge"].ne("both").any():
        raise ValueError("player_play.csv contains players missing from players.csv")
    plays = plays.drop(columns="_merge").merge(
        games, on="game_id", how="left", validate="many_to_one", indicator=True
    )
    if plays["_merge"].ne("both").any():
        raise ValueError("player_play.csv contains games missing from games.csv")
    mask = (
        plays["season_type"].eq("REG")
        & plays["season"].isin([2023, 2024, 2025])
        & plays["team_abbr"].eq(plays["possession_team"])
        & plays["offense_formation"].eq("SHOTGUN")
        & plays["play_nullified_by_penalty"].eq("N")
        & plays[TARGET].notna()
    )
    return players, plays.loc[mask].copy()


def extract_role_features(data_dir, players, role_drills=ROLE_DRILLS):
    columns = [
        "nfl_id", "entity_type", "event_id", "drill_type", "drill_name",
        "time", "s", "a", "dir",
    ]
    chunks = read_columns(
        data_dir / "combine_tracking.csv", columns,
        dtype={name: "string" for name in columns[:5]},
        chunksize=500_000,
    )
    roles = players.loc[players["nfl_position"].isin(role_drills), ["nfl_id", "nfl_position"]]
    chosen = []
    for chunk in chunks:
        rows = chunk.loc[chunk["entity_type"].eq("PLAYER")].merge(
            roles, on="nfl_id", how="inner", validate="many_to_one"
        )
        valid = pd.Series(False, index=rows.index)
        for role, (drill_type, drill_name) in role_drills.items():
            valid |= (
                rows["nfl_position"].eq(role)
                & rows["drill_type"].eq(drill_type)
                & rows["drill_name"].eq(drill_name)
            )
        if valid.any():
            chosen.append(rows.loc[valid])
    if not chosen:
        raise ValueError("No matching position-specific tracking attempts")
    tracking = pd.concat(chosen, ignore_index=True)
    if tracking[columns].isna().any().any():
        raise ValueError("Selected tracking has missing values")
    tracking["time"] = pd.to_datetime(tracking["time"], format="ISO8601", errors="raise")
    attempts = []
    skipped = 0
    for (player, position, event), group in tracking.groupby(
        ["nfl_id", "nfl_position", "event_id"], sort=False
    ):
        measures = summarize_attempt(group)
        if measures is None:
            skipped += 1
        else:
            attempts.append({"nfl_id": player, "nfl_position": position, **measures})
    if not attempts:
        raise ValueError("No position-specific attempts passed quality checks")
    features = pd.DataFrame(attempts).groupby(
        ["nfl_id", "nfl_position"], as_index=False
    )[TRAITS].median()
    assert_unique(features, ["nfl_id"], "tracking features")
    coverage = {
        role: {
            "cohort_players": int(players["nfl_position"].eq(role).sum()),
            "players_with_valid_attempt": int(features["nfl_position"].eq(role).sum()),
            "drill_type": role_drills[role][0],
            "drill_name": role_drills[role][1],
        }
        for role in role_drills
    }
    return features, {
        "coverage": coverage, "valid_attempts": len(attempts), "skipped_attempts": skipped
    }


def select_role_pairs(plays, role_a, role_b):
    """Keep one cohort player of each specified role on a play."""
    if role_a == role_b:
        raise ValueError("The two positions must differ")
    relevant = plays.loc[plays["nfl_position"].isin([role_a, role_b])].copy()
    relevant["role_count"] = relevant.groupby(PLAY_KEY + ["nfl_position"])["nfl_id"].transform("size")
    unique_roles = relevant.loc[relevant["role_count"].eq(1)]
    first = unique_roles.loc[
        unique_roles["nfl_position"].eq(role_a),
        PLAY_KEY + ["nfl_id", "team_abbr", "season", TARGET],
    ].rename(columns={"nfl_id": "receiver_1"})
    second = unique_roles.loc[
        unique_roles["nfl_position"].eq(role_b), PLAY_KEY + ["nfl_id"]
    ].rename(columns={"nfl_id": "receiver_2"})
    return first.merge(second, on=PLAY_KEY, how="inner", validate="one_to_one")


def attach_role_features(pair_plays, features):
    result = pair_plays.copy()
    for side in [1, 2]:
        values = features[["nfl_id", *TRAITS]].rename(
            columns={"nfl_id": f"receiver_{side}", **{t: f"role_{side}_{t}" for t in TRAITS}}
        )
        result = result.merge(values, on=f"receiver_{side}", how="left", validate="many_to_one")
    individual = [f"role_{side}_{trait}" for side in [1, 2] for trait in TRAITS]
    complete = result[individual].notna().all(axis=1)
    result = result.loc[complete].copy()
    for trait in TRAITS:
        result[f"interaction_{trait}"] = result[f"role_1_{trait}"] * result[f"role_2_{trait}"]
    return result


def test_pair_type(data_dir, plays, features, role_a, role_b):
    selected = select_role_pairs(plays, role_a, role_b)
    with_features = attach_role_features(selected, features)
    eligible = load_play_context(data_dir, with_features)
    if eligible[CONTEXT_NUMERIC + CONTEXT_CATEGORICAL].isna().any().any():
        raise ValueError(f"Missing play context for {role_a}-{role_b}")
    sample = {}
    for year in [2023, 2024, 2025]:
        initial = selected.loc[selected["season"].eq(year)]
        data = eligible.loc[eligible["season"].eq(year)]
        sample[str(year)] = {
            "plays_before_tracking_filter": len(initial),
            "plays_missing_selected_tracking": len(initial) - len(data),
            "plays": len(data),
            "pairs": len(data[["receiver_1", "receiver_2"]].drop_duplicates()),
            "teams": int(data["team_abbr"].nunique()),
            "games": int(data["game_id"].nunique()),
        }
    train = eligible.loc[eligible["season"].eq(2023)]
    validation = eligible.loc[eligible["season"].eq(2024)]
    test = eligible.loc[eligible["season"].eq(2025)]
    if min(len(train), len(validation), len(test)) == 0:
        return {"sample": sample, "status": "insufficient data for time split"}, None
    history = pd.concat([train, validation])
    model_features = {
        "context": CONTEXT_NUMERIC,
        "individual": CONTEXT_NUMERIC + [
            f"role_{side}_{trait}" for side in [1, 2] for trait in TRAITS
        ],
    }
    model_features["pair"] = model_features["individual"] + [
        f"interaction_{trait}" for trait in TRAITS
    ]
    predictions = test[PLAY_KEY + ["season", "team_abbr", "receiver_1", "receiver_2", TARGET]].copy()
    known_pairs = set(zip(history["receiver_1"], history["receiver_2"]))
    known_a = set(history["receiver_1"])
    known_b = set(history["receiver_2"])
    predictions["pair_group"] = [
        "known_pair" if (a, b) in known_pairs else (
            "new_pair_known_players" if a in known_a and b in known_b else "new_player"
        )
        for a, b in zip(test["receiver_1"], test["receiver_2"])
    ]
    results = {}
    for name, numeric in model_features.items():
        validation_scores = {}
        for alpha in ALPHAS:
            model = make_model(numeric, alpha)
            model.fit(train, train[TARGET])
            validation_scores[alpha] = float(
                np.sqrt(mean_squared_error(validation[TARGET], model.predict(validation)))
            )
        alpha = min(validation_scores, key=validation_scores.get)
        model = make_model(numeric, alpha)
        model.fit(history, history[TARGET])
        predictions[name] = model.predict(test)
        results[name] = {
            "selected_alpha": alpha,
            "validation_rmse_by_alpha": {str(k): v for k, v in validation_scores.items()},
            "test": metrics(test[TARGET], predictions[name]),
        }
    groups = {}
    for group, rows in predictions.groupby("pair_group"):
        groups[group] = {
            "plays": len(rows),
            "pairs": len(rows[["receiver_1", "receiver_2"]].drop_duplicates()),
            "games": int(rows["game_id"].nunique()),
            "models": {name: metrics(rows[TARGET], rows[name]) for name in model_features},
        }
    comparison = {
        "rmse_improvement": results["individual"]["test"]["rmse"] - results["pair"]["test"]["rmse"],
        "game_bootstrap_95_percent_interval": cluster_rmse_difference(
            predictions[TARGET], predictions["individual"], predictions["pair"], predictions["game_id"]
        ),
        "pair_bootstrap_95_percent_interval": cluster_rmse_difference(
            predictions[TARGET], predictions["individual"], predictions["pair"],
            predictions["receiver_1"] + "-" + predictions["receiver_2"],
        ),
        "positive_favors": "pair",
    }
    return {
        "sample": sample,
        "models": results,
        "test_by_pair_group": groups,
        "comparison": comparison,
        "status": "exploratory; not a validated coaching recommendation",
    }, predictions


def evaluate(data_dir, output_dir):
    players, plays = load_offensive_plays(data_dir)
    features, coverage = extract_role_features(data_dir, players)
    results = {}
    all_predictions = []
    for role_a, role_b in PAIR_TYPES:
        label = f"{role_a}-{role_b}"
        result, predictions = test_pair_type(data_dir, plays, features, role_a, role_b)
        results[label] = result
        if predictions is not None:
            predictions.insert(0, "position_pair", label)
            all_predictions.append(predictions)
    report = {
        "description": (
            "Exploratory cross-position results. The 2025 outcomes overlap previously "
            "inspected data and are not an untouched confirmatory holdout."
        ),
        "selection": (
            "Regular-season, non-nullified shotgun plays with one cohort player "
            "in each roster position on the same offense; both must have a valid "
            "specified Combine drill attempt."
        ),
        "split": {"train_for_tuning": 2023, "tune": 2024, "refit": [2023, 2024], "test": 2025},
        "tracking_quality": coverage,
        "pair_types": results,
        "bootstrap": {
            "units": ["game", "position pair"], "replicates": 2000, "seed": 2027,
            "caveat": (
                "Each interval resamples one type of cluster, not all dependencies "
                "among teams, players and games; model fitting is not repeated."
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    features.to_csv(output_dir / "tracking_features.csv", index=False)
    if all_predictions:
        pd.concat(all_predictions, ignore_index=True).to_csv(
            output_dir / "test_predictions.csv", index=False
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing competition CSVs")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    print(json.dumps({
        label: {"sample": item["sample"], "comparison": item.get("comparison"), "status": item["status"]}
        for label, item in report["pair_types"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
