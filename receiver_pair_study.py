"""Fit and evaluate the exploratory receiver-pair models."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from receiver_pair_audit import PLAY_KEY, assert_unique, build_audit, read_columns


DRILLS = {"DAGGER_ROUTE_LEFT": "dagger", "SLANT_ROUTE_LEFT": "slant"}
TRACKING_TRAITS = [
    f"{drill}_{trait}"
    for drill in DRILLS.values()
    for trait in ["speed_p90", "accel_p90", "initial_speed_change", "turn_rate_p90"]
]
CONVENTIONAL_TRAITS = ["forty", "ten_yd_split", "combine_height", "combine_weight"]
CONTEXT_NUMERIC = [
    "quarter", "down", "yards_to_go", "expected_points", "offense_score_difference",
]
CONTEXT_CATEGORICAL = ["team_abbr", "opponent"]
ALPHAS = [1.0, 10.0, 100.0, 1000.0]
SEED = 2027


def summarize_attempt(frames):
    """Return descriptive movement measures for a single ordered drill attempt."""
    frames = frames.sort_values("time")
    if frames["time"].duplicated().any():
        raise ValueError("A drill attempt has duplicate player timestamps")
    if len(frames) < 10:
        return None
    seconds = (frames["time"] - frames["time"].iloc[0]).dt.total_seconds()
    dt = seconds.diff()
    early = frames.loc[seconds.le(1.0)]
    early_seconds = seconds.loc[early.index]
    if len(early) < 3 or early_seconds.iloc[-1] <= 0:
        return None
    angle_change = ((frames["dir"].diff() + 180) % 360) - 180
    valid_turn = dt.between(0.05, 0.2) & frames["s"].ge(3) & frames["s"].shift().ge(3)
    turn_rates = (angle_change.abs() / dt).loc[valid_turn].dropna()
    if turn_rates.empty:
        return None
    return {
        "speed_p90": float(frames["s"].quantile(0.9)),
        "accel_p90": float(frames["a"].quantile(0.9)),
        "initial_speed_change": float(
            (early["s"].iloc[-1] - early["s"].iloc[0]) / early_seconds.iloc[-1]
        ),
        "turn_rate_p90": float(turn_rates.quantile(0.9)),
    }


def extract_tracking_features(data_dir, receiver_ids):
    columns = ["nfl_id", "entity_type", "event_id", "drill_name", "time", "s", "a", "dir"]
    chunks = read_columns(
        data_dir / "combine_tracking.csv", columns,
        dtype={"nfl_id": "string", "entity_type": "string", "event_id": "string",
               "drill_name": "string"},
        chunksize=500_000,
    )
    selected = []
    for chunk in chunks:
        rows = chunk.loc[
            chunk["entity_type"].eq("PLAYER")
            & chunk["nfl_id"].isin(receiver_ids)
            & chunk["drill_name"].isin(DRILLS)
        ].copy()
        if not rows.empty:
            selected.append(rows)
    if not selected:
        raise ValueError("No receiver tracking found for the selected drills")
    tracking = pd.concat(selected, ignore_index=True)
    if tracking[columns].isna().any().any():
        raise ValueError("Selected receiver drill frames contain missing values")
    tracking["time"] = pd.to_datetime(tracking["time"], format="ISO8601", errors="raise")
    attempts = []
    skipped = 0
    for (player, drill, event), group in tracking.groupby(
        ["nfl_id", "drill_name", "event_id"], sort=False
    ):
        measures = summarize_attempt(group)
        if measures is None:
            skipped += 1
            continue
        attempts.append({"nfl_id": player, "drill": DRILLS[drill], **measures})
    if not attempts:
        raise ValueError("No selected drill attempts met the tracking quality checks")
    attempt_frame = pd.DataFrame(attempts)
    player_drill = attempt_frame.groupby(["nfl_id", "drill"], as_index=False).median()
    wide = player_drill.pivot(index="nfl_id", columns="drill")
    wide.columns = [f"{drill}_{trait}" for trait, drill in wide.columns]
    wide = wide.reindex(columns=TRACKING_TRAITS).reset_index()
    return wide, {
        "selected_frames": len(tracking),
        "valid_attempts": len(attempts),
        "skipped_attempts": skipped,
        "players_with_each_trait": {
            trait: int(wide[trait].notna().sum()) for trait in TRACKING_TRAITS
        },
    }


def load_play_context(data_dir, pair_plays):
    columns = [
        *PLAY_KEY, "quarter", "down", "yards_to_go", "expected_points",
        "pre_snap_home_score", "pre_snap_visitor_score",
    ]
    context = read_columns(
        data_dir / "player_play.csv", columns,
        dtype={"game_id": "string", "play_id": "string"},
    ).drop_duplicates()
    assert_unique(context, PLAY_KEY, "play context")
    games = read_columns(
        data_dir / "games.csv", ["game_id", "home_team_abbr", "visitor_team_abbr"],
        dtype="string",
    )
    assert_unique(games, ["game_id"], "game teams")
    result = pair_plays.merge(context, on=PLAY_KEY, how="left", validate="one_to_one")
    result = result.merge(games, on="game_id", how="left", validate="many_to_one")
    home = result["team_abbr"].eq(result["home_team_abbr"])
    away = result["team_abbr"].eq(result["visitor_team_abbr"])
    if not (home | away).all():
        raise ValueError("Offensive team does not match the game home or visitor team")
    home_difference = result["pre_snap_home_score"] - result["pre_snap_visitor_score"]
    result["offense_score_difference"] = np.where(home, home_difference, -home_difference)
    result["opponent"] = np.where(home, result["visitor_team_abbr"], result["home_team_abbr"])
    return result


def add_pair_traits(plays, player_features, traits):
    """Add order-invariant individual and pair features."""
    assert_unique(player_features, ["nfl_id"], "player features")
    result = plays.copy()
    for side in [1, 2]:
        values = player_features[["nfl_id", *traits]].rename(
            columns={"nfl_id": f"receiver_{side}", **{t: f"{t}_{side}" for t in traits}}
        )
        result = result.merge(values, on=f"receiver_{side}", how="left", validate="many_to_one")
    for trait in traits:
        a, b = result[f"{trait}_1"], result[f"{trait}_2"]
        result[f"{trait}_mean"] = (a + b) / 2
        result[f"{trait}_difference"] = (a - b).abs()
        result[f"{trait}_product"] = a * b
    return result


def make_model(numeric, alpha):
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, CONTEXT_CATEGORICAL),
        ])),
        ("ridge", Ridge(alpha=alpha)),
    ])


def model_columns():
    def columns(traits, suffixes):
        return [f"{trait}_{suffix}" for trait in traits for suffix in suffixes]

    tracking_main = columns(TRACKING_TRAITS, ["mean"])
    tracking_pairs = columns(TRACKING_TRAITS, ["difference", "product"])
    conventional_main = columns(CONVENTIONAL_TRAITS, ["mean"])
    conventional_pairs = columns(CONVENTIONAL_TRAITS, ["difference", "product"])
    return {
        "context": CONTEXT_NUMERIC,
        "tracking_individual": CONTEXT_NUMERIC + tracking_main,
        "tracking_pair": CONTEXT_NUMERIC + tracking_main + tracking_pairs,
        "conventional_pair": CONTEXT_NUMERIC + conventional_main + conventional_pairs,
        "combined_pair": (
            CONTEXT_NUMERIC + conventional_main + conventional_pairs
            + tracking_main + tracking_pairs
        ),
    }


def metrics(actual, predicted):
    if len(actual) == 0:
        return None
    return {
        "plays": len(actual),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mean_prediction": float(np.mean(predicted)),
        "mean_outcome": float(np.mean(actual)),
    }


def cluster_rmse_difference(actual, first, second, clusters, n_bootstrap=2000):
    """Bootstrap clusters; positive differences favor the second prediction."""
    residuals = pd.DataFrame({
        "cluster": np.asarray(clusters),
        "first_sq": (np.asarray(actual) - np.asarray(first)) ** 2,
        "second_sq": (np.asarray(actual) - np.asarray(second)) ** 2,
    })
    grouped = residuals.groupby("cluster").agg(
        first_sq=("first_sq", "sum"), second_sq=("second_sq", "sum"),
        count=("cluster", "size"),
    )
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(grouped), size=(n_bootstrap, len(grouped)))
    counts = grouped["count"].to_numpy()[indices].sum(axis=1)
    first_rmse = np.sqrt(grouped["first_sq"].to_numpy()[indices].sum(axis=1) / counts)
    second_rmse = np.sqrt(grouped["second_sq"].to_numpy()[indices].sum(axis=1) / counts)
    bounds = np.quantile(first_rmse - second_rmse, [0.025, 0.975])
    return [float(bounds[0]), float(bounds[1])]


def evaluate(data_dir, output_dir):
    audit, _, pair_plays = build_audit(data_dir)
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string"
    )
    receiver_ids = set(players.loc[players["nfl_position"].eq("WR"), "nfl_id"])
    tracking, tracking_quality = extract_tracking_features(data_dir, receiver_ids)
    conventional = read_columns(
        data_dir / "combine_results.csv",
        ["nfl_id", *CONVENTIONAL_TRAITS], dtype={"nfl_id": "string"},
    )
    player_features = conventional.merge(tracking, on="nfl_id", how="left", validate="one_to_one")
    plays = load_play_context(data_dir, pair_plays)
    plays = add_pair_traits(plays, player_features, CONVENTIONAL_TRAITS + TRACKING_TRAITS)
    if plays[CONTEXT_NUMERIC + CONTEXT_CATEGORICAL].isna().any().any():
        raise ValueError("Selected plays have missing model context")
    train = plays.loc[plays["season"].eq(2023)].copy()
    validation = plays.loc[plays["season"].eq(2024)].copy()
    test = plays.loc[plays["season"].eq(2025)].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("The study requires eligible plays in all three seasons")
    history = pd.concat([train, validation])
    target = "expected_points_added"
    results = {}
    predictions = test[PLAY_KEY + ["season", "team_abbr", "receiver_1", "receiver_2", target]].copy()
    train_pairs = set(zip(history["receiver_1"], history["receiver_2"]))
    train_players = set(history["receiver_1"]) | set(history["receiver_2"])
    predictions["pair_group"] = [
        "known_pair" if (a, b) in train_pairs else (
            "new_pair_known_players" if a in train_players and b in train_players else "new_player"
        )
        for a, b in zip(test["receiver_1"], test["receiver_2"])
    ]
    for name, numeric in model_columns().items():
        validation_scores = {}
        for alpha in ALPHAS:
            model = make_model(numeric, alpha)
            model.fit(train, train[target])
            validation_scores[alpha] = float(
                np.sqrt(mean_squared_error(validation[target], model.predict(validation)))
            )
        best_alpha = min(validation_scores, key=validation_scores.get)
        fitted = make_model(numeric, best_alpha)
        fitted.fit(history, history[target])
        predicted = fitted.predict(test)
        predictions[name] = predicted
        results[name] = {
            "selected_alpha": best_alpha,
            "validation_rmse_by_alpha": {str(k): v for k, v in validation_scores.items()},
            "test": metrics(test[target], predicted),
        }
    results_by_group = {}
    for group, rows in predictions.groupby("pair_group"):
        results_by_group[group] = {
            "pairs": len(rows[["receiver_1", "receiver_2"]].drop_duplicates()),
            "games": int(rows["game_id"].nunique()),
            "models": {name: metrics(rows[target], rows[name]) for name in model_columns()},
        }
    comparisons = {}
    for name, first, second in [
        ("pair_vs_individual", "tracking_individual", "tracking_pair"),
        ("tracking_added_to_conventional", "conventional_pair", "combined_pair"),
        ("pair_vs_context", "context", "tracking_pair"),
    ]:
        comparisons[name] = {
            "rmse_improvement": results[first]["test"]["rmse"] - results[second]["test"]["rmse"],
            "game_bootstrap_95_percent_interval": cluster_rmse_difference(
                test[target], predictions[first], predictions[second], test["game_id"]
            ),
            "pair_bootstrap_95_percent_interval": cluster_rmse_difference(
                test[target], predictions[first], predictions[second],
                test["receiver_1"] + "-" + test["receiver_2"],
            ),
            "positive_favors": second,
        }
    results_by_team = {}
    for team, rows in predictions.groupby("team_abbr"):
        results_by_team[team] = {
            "plays": len(rows),
            "pairs": len(rows[["receiver_1", "receiver_2"]].drop_duplicates()),
            "models": {name: metrics(rows[target], rows[name]) for name in model_columns()},
        }
    calibration = predictions.copy()
    calibration["bin"] = pd.qcut(calibration["tracking_pair"], 5, duplicates="drop")
    calibration = calibration.groupby("bin", observed=True).agg(
        plays=(target, "size"), mean_prediction=("tracking_pair", "mean"),
        mean_epa=(target, "mean"),
    ).reset_index()
    calibration["bin"] = calibration["bin"].astype(str)
    report = {
        "description": "Exploratory, observational evaluation; not a causal or deployment-ready ranking.",
        "split": {
            "train_for_tuning": 2023, "tune": 2024, "refit": [2023, 2024], "test": 2025,
            "plays": {"2023": len(train), "2024": len(validation), "2025": len(test)},
        },
        "audit": audit,
        "tracking_feature_quality": tracking_quality,
        "models": results,
        "test_by_pair_group": results_by_group,
        "test_by_team": results_by_team,
        "comparisons": comparisons,
        "bootstrap": {
            "units": ["game", "receiver pair"], "replicates": 2000, "seed": SEED,
            "caveat": (
                "Each interval resamples one type of cluster, not all dependencies "
                "among repeated teams, players and games; model fitting is not repeated."
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    tracking.to_csv(output_dir / "combine_tracking_features.csv", index=False)
    calibration.to_csv(output_dir / "calibration.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(results)
    values = [results[label]["test"]["rmse"] for label in labels]
    bars = ax.barh(labels, values, color="#3273a8")
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3)
    ax.set_xlim(0, max(values) * 1.12)
    ax.set_xlabel("2025 held-out RMSE (EPA per play; lower is better)")
    ax.set_title("Receiver-pair models: exploratory held-out comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=160)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing competition CSVs")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    print(json.dumps({
        "split": report["split"],
        "test_metrics": {name: result["test"] for name, result in report["models"].items()},
        "comparisons": report["comparisons"],
    }, indent=2))


if __name__ == "__main__":
    main()
