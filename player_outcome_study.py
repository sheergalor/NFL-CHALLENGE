"""Corrected individual-trait study: Combine traits versus player-specific outcomes.

Replaces the team-EPA-per-play design. Units are player-seasons; outcomes are
the player's own on-field measurements; role is controlled; tuning uses an
inner grouped cross-validation so the penalty is not forced to a grid edge.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fixed_traits import ALL_TRAITS, build_traits, check_validity
from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns


ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
SEED = 2027
OUTCOMES = {
    "receiver_separation": {
        "positions": ("WR", "TE"), "column": "separation_at_pass_forward",
        "min_plays": 50, "description": "Mean separation (yards) at pass release on route plays",
    },
    "receiver_yac_over_expected": {
        "positions": ("WR", "TE"), "column": "yac_over_expected",
        "min_plays": 15, "description": "Mean yards after catch minus expected, on receptions",
    },
    "lineman_pressure_rate": {
        "positions": ("G", "T", "C"), "column": "pressure_allowed",
        "min_plays": 100, "description": "Share of pass-block snaps facing a rusher where pressure was allowed",
    },
}


def load_player_plays(data_dir):
    columns = [
        *PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "lined_up_position",
        "separation_at_pass_forward", "yards_after_catch", "expected_yards_after_catch",
        "pressure_allowed", "pass_rushers_encountered", "play_nullified_by_penalty",
    ]
    plays = read_columns(
        data_dir / "player_play.csv", columns,
        dtype={c: "string" for c in [*PLAY_KEY, "nfl_id", "team_abbr", "possession_team",
                                      "lined_up_position", "play_nullified_by_penalty"]},
    )
    assert_unique(plays, PLAY_KEY + ["nfl_id"], "player_play.csv")
    games = read_columns(
        data_dir / "games.csv", ["game_id", "season", "season_type", "week"],
        dtype={"game_id": "string", "season_type": "string"},
    )
    assert_unique(games, ["game_id"], "games")
    plays = plays.merge(games, on="game_id", how="left", validate="many_to_one", indicator=True)
    if plays["_merge"].ne("both").any():
        raise ValueError("player_play.csv contains games missing from games.csv")
    plays = plays.loc[
        plays["season_type"].eq("REG") & plays["play_nullified_by_penalty"].eq("N")
        & plays["team_abbr"].eq(plays["possession_team"])
    ].drop(columns="_merge").copy()
    plays["yac_over_expected"] = plays["yards_after_catch"] - plays["expected_yards_after_catch"]
    plays["pressure_allowed"] = plays["pressure_allowed"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    plays.loc[~plays["pass_rushers_encountered"].gt(0), "pressure_allowed"] = np.nan
    return plays


def player_seasons(plays, traits, outcome):
    spec = OUTCOMES[outcome]
    rows = plays.merge(traits, on="nfl_id", validate="many_to_one")
    rows = rows.loc[rows["nfl_position"].isin(spec["positions"]) & rows[spec["column"]].notna()]
    rows = rows.assign(slot=rows["lined_up_position"].eq("SLOT_WR").astype(float))
    agg = rows.groupby(["nfl_id", "season"], as_index=False).agg(
        outcome=(spec["column"], "mean"), plays=(spec["column"], "size"),
        odd_weeks=(spec["column"], lambda s: s[rows.loc[s.index, "week"] % 2 == 1].mean()),
        even_weeks=(spec["column"], lambda s: s[rows.loc[s.index, "week"] % 2 == 0].mean()),
        slot_share=("slot", "mean"), nfl_position=("nfl_position", "first"),
        **{trait: (trait, "first") for trait in ALL_TRAITS},
    )
    return agg.loc[agg["plays"].ge(spec["min_plays"])].reset_index(drop=True)


def split_half_reliability(frame):
    pairs = frame[["odd_weeks", "even_weeks"]].dropna()
    if len(pairs) < 10:
        return None
    r = float(np.corrcoef(pairs["odd_weeks"], pairs["even_weeks"])[0, 1])
    return {"player_seasons": len(pairs), "odd_even_correlation": r,
            "spearman_brown_full_season": 2 * r / (1 + r) if r > -1 else None}


def make_model(with_traits, alpha):
    numeric = ["slot_share"] + (ALL_TRAITS if with_traits else [])
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["nfl_position", "season_label"]),
        ])),
        ("ridge", Ridge(alpha=alpha)),
    ])


def tune_alpha(frame, with_traits, groups, seed):
    folds = min(5, len(np.unique(groups)))
    scores = {}
    for alpha in ALPHAS:
        errors = []
        for train_idx, test_idx in GroupKFold(n_splits=folds).split(frame, groups=groups):
            model = make_model(with_traits, alpha).fit(frame.iloc[train_idx], frame["outcome"].iloc[train_idx])
            errors.extend(frame["outcome"].iloc[test_idx] - model.predict(frame.iloc[test_idx]))
        scores[alpha] = float(np.sqrt(np.mean(np.square(errors))))
    return min(scores, key=scores.get), scores


def grouped_cv_predictions(frame, with_traits, repeats=10):
    """Out-of-fold predictions with players never split across train and test."""
    frame = frame.assign(season_label=frame["season"].astype(str))
    players = frame["nfl_id"].to_numpy()
    unique = np.unique(players)
    folds = min(5, len(unique))
    collected = np.zeros((repeats, len(frame)))
    alphas = []
    for repeat in range(repeats):
        rng = np.random.default_rng(SEED + repeat)
        shuffled = dict(zip(unique, rng.permutation(len(unique))))
        groups = np.array([shuffled[p] for p in players])
        for train_idx, test_idx in GroupKFold(n_splits=folds).split(frame, groups=groups):
            train = frame.iloc[train_idx]
            alpha, _ = tune_alpha(train, with_traits, groups[train_idx], SEED + repeat)
            alphas.append(alpha)
            model = make_model(with_traits, alpha).fit(train, train["outcome"])
            collected[repeat, test_idx] = model.predict(frame.iloc[test_idx])
    return collected.mean(axis=0), alphas


def temporal_predictions(frame, with_traits):
    frame = frame.assign(season_label=frame["season"].astype(str))
    train = frame.loc[frame["season"].lt(2025)]
    test = frame.loc[frame["season"].eq(2025)]
    if len(train) < 10 or len(test) < 10:
        return None
    alpha, scores = tune_alpha(train, with_traits, train["nfl_id"].to_numpy(), SEED)
    model = make_model(with_traits, alpha).fit(train, train["outcome"])
    test_seen = test["nfl_id"].isin(train["nfl_id"])
    prediction = model.predict(test)
    return {
        "selected_alpha": alpha, "train_player_seasons": len(train), "test_player_seasons": len(test),
        "test_players_seen_in_training": int(test_seen.sum()),
        "rmse": rmse(test["outcome"], prediction),
        "rmse_unseen_players_only": rmse(test["outcome"][~test_seen], prediction[~test_seen.to_numpy()]) if (~test_seen).sum() >= 5 else None,
        "validation_rmse_by_alpha": {str(k): v for k, v in scores.items()},
    }, prediction


def rmse(actual, predicted):
    return float(np.sqrt(np.mean(np.square(np.asarray(actual) - np.asarray(predicted)))))


def player_bootstrap(frame, baseline, candidate, n_bootstrap=2000, seed=SEED):
    """Resample players; positive values favour the candidate model."""
    rng = np.random.default_rng(seed)
    sq = pd.DataFrame({
        "player": frame["nfl_id"].to_numpy(),
        "base": np.square(frame["outcome"].to_numpy() - baseline),
        "cand": np.square(frame["outcome"].to_numpy() - candidate),
    }).groupby("player").agg(base=("base", "sum"), cand=("cand", "sum"), n=("base", "size"))
    draws = []
    for _ in range(n_bootstrap):
        sample = sq.iloc[rng.integers(0, len(sq), len(sq))]
        draws.append(np.sqrt(sample["base"].sum() / sample["n"].sum()) - np.sqrt(sample["cand"].sum() / sample["n"].sum()))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def trait_correlations(frame):
    """Within-position Spearman correlations; descriptive, many comparisons."""
    out = {}
    for position, group in frame.groupby("nfl_position"):
        out[position] = {}
        for trait in ALL_TRAITS:
            pairs = group[["outcome", trait]].dropna()
            if len(pairs) >= 15:
                r, p = stats.spearmanr(pairs["outcome"], pairs[trait])
                out[position][trait] = {"player_seasons": len(pairs), "spearman": float(r), "p_value": float(p)}
    return out


def run_outcome(plays, traits, outcome):
    frame = player_seasons(plays, traits, outcome)
    if len(frame) < 20:
        raise ValueError(f"Too few player-seasons for {outcome}")
    base_cv, base_alphas = grouped_cv_predictions(frame, with_traits=False)
    trait_cv, trait_alphas = grouped_cv_predictions(frame, with_traits=True)
    result = {
        "description": OUTCOMES[outcome]["description"],
        "player_seasons": len(frame), "players": int(frame["nfl_id"].nunique()),
        "by_season": {str(k): int(v) for k, v in frame["season"].value_counts().sort_index().items()},
        "by_position": {str(k): int(v) for k, v in frame["nfl_position"].value_counts().items()},
        "outcome_mean": float(frame["outcome"].mean()), "outcome_sd": float(frame["outcome"].std()),
        "split_half_reliability": split_half_reliability(frame),
        "grouped_cv": {
            "role_only": {"rmse": rmse(frame["outcome"], base_cv), "alphas_selected": sorted(set(base_alphas))},
            "role_plus_traits": {"rmse": rmse(frame["outcome"], trait_cv), "alphas_selected": sorted(set(trait_alphas))},
            "rmse_improvement_from_traits": rmse(frame["outcome"], base_cv) - rmse(frame["outcome"], trait_cv),
            "player_bootstrap_95_percent_interval": player_bootstrap(frame, base_cv, trait_cv),
            "predict_mean_rmse": float(frame["outcome"].std(ddof=0)),
        },
        "within_position_spearman": trait_correlations(frame),
    }
    temporal_base = temporal_predictions(frame, with_traits=False)
    temporal_traits = temporal_predictions(frame, with_traits=True)
    if temporal_base and temporal_traits:
        test = frame.loc[frame["season"].eq(2025)]
        result["temporal_2025"] = {
            "role_only": temporal_base[0], "role_plus_traits": temporal_traits[0],
            "rmse_improvement_from_traits": temporal_base[0]["rmse"] - temporal_traits[0]["rmse"],
            "player_bootstrap_95_percent_interval": player_bootstrap(test, temporal_base[1], temporal_traits[1]),
        }
    frame = frame.assign(cv_role_only=base_cv, cv_role_plus_traits=trait_cv)
    return result, frame


def evaluate(data_dir, output_dir):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    plays = load_player_plays(data_dir)
    report = {
        "description": (
            "Corrected design: player-specific outcomes aggregated to player-seasons, role "
            "controlled, 40-yard-dash traits validated against official times. Grouped CV keeps "
            "each player in one fold. Observational; not causal."
        ),
        "trait_quality": quality, "outcomes": {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for outcome in OUTCOMES:
        print(f"Running {outcome}", flush=True)
        result, frame = run_outcome(plays, traits, outcome)
        report["outcomes"][outcome] = result
        frame.to_csv(output_dir / f"{outcome}_player_seasons.csv", index=False)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    summary = {
        name: {k: v for k, v in r.items() if k in ("player_seasons", "split_half_reliability", "grouped_cv", "temporal_2025")}
        for name, r in report["outcomes"].items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
