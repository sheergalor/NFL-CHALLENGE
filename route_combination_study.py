"""Route-combination synergy: does a receiver's separation depend on the partner's route?

Focal rows are cohort receivers on plays with exactly two cohort route-runners.
Nested ridge models add, in turn, the partner's route, the own-route by
partner-route combination, and the partner's Combine traits. Grouped CV by game.
A shuffle control breaks the link between focal and partner by permuting partner
features across plays with the same own route. The route-pair interaction matrix
is also estimated on odd and even weeks separately to test its stability.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fixed_traits import build_traits, check_validity
from pair_synergy_study import game_bootstrap
from player_outcome_study import rmse
from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns


SEED = 2027
OUTCOME = "separation_at_pass_forward"
RECEIVERS = ("WR", "TE")
PARTNER_TRAITS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight"]
VERTICAL_ROUTES = ("GO", "POST", "CORNER", "WHEEL")
MIN_CELL = 30
N_PERMUTATIONS = 200
RIDGE_ALPHA = 10.0


def load_focal_rows(data_dir, traits):
    columns = [
        *PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "lined_up_position", "route_ran", OUTCOME,
        "down", "yards_to_go", "offense_formation", "team_coverage_man_zone", "team_coverage_type",
        "play_nullified_by_penalty",
    ]
    plays = read_columns(data_dir / "player_play.csv", columns,
                         dtype={c: "string" for c in columns if c not in (OUTCOME, "down", "yards_to_go")})
    assert_unique(plays, PLAY_KEY + ["nfl_id"], "player_play.csv")
    games = read_columns(data_dir / "games.csv", ["game_id", "season", "season_type", "week"],
                         dtype={"game_id": "string", "season_type": "string"})
    plays = plays.merge(games, on="game_id", validate="many_to_one")
    plays = plays.loc[
        plays["season_type"].eq("REG") & plays["play_nullified_by_penalty"].eq("N")
        & plays["team_abbr"].eq(plays["possession_team"])
    ]
    runners = plays.merge(traits, on="nfl_id", validate="many_to_one")
    runners = runners.loc[runners["nfl_position"].isin(RECEIVERS) & runners["route_ran"].notna() & runners[OUTCOME].notna()]
    runners = runners.loc[runners.groupby(PLAY_KEY)["nfl_id"].transform("size").eq(2)].copy()
    partner = runners[[*PLAY_KEY, "nfl_id", "route_ran", "lined_up_position", *PARTNER_TRAITS]].rename(
        columns={"nfl_id": "partner_id", "route_ran": "partner_route", "lined_up_position": "partner_alignment",
                 **{t: f"partner_{t}" for t in PARTNER_TRAITS}})
    focal = runners.merge(partner, on=PLAY_KEY)
    focal = focal.loc[focal["nfl_id"].ne(focal["partner_id"])].copy()
    if not focal.groupby(PLAY_KEY).size().eq(2).all():
        raise ValueError("Each play should contribute exactly two focal rows")
    focal["route_pair"] = focal["route_ran"] + "|" + focal["partner_route"]
    focal["partner_vertical"] = focal["partner_route"].isin(VERTICAL_ROUTES).astype(float)
    focal["partner_vertical_x_speed"] = focal["partner_vertical"] * focal["partner_dash_max_speed"]
    focal["season_label"] = focal["season"].astype(str)
    focal["half"] = np.where(focal["week"] % 2 == 1, "odd", "even")
    for column in OWN_CATEGORICAL + ["partner_route", "partner_alignment", "route_pair", "partner_id"]:
        focal[column] = focal[column].astype(object).where(focal[column].notna(), "missing")
    return focal.reset_index(drop=True)


OWN_NUMERIC = ["down", "yards_to_go"]
OWN_CATEGORICAL = ["nfl_id", "route_ran", "lined_up_position", "offense_formation",
                   "team_coverage_man_zone", "team_coverage_type", "season_label"]
MODELS = {
    "own_only": ([], []),
    "plus_partner_route": ([], ["partner_route", "partner_alignment"]),
    "plus_route_combination": ([], ["partner_route", "partner_alignment", "route_pair"]),
    "plus_partner_traits": ([*[f"partner_{t}" for t in PARTNER_TRAITS], "partner_vertical_x_speed"],
                            ["partner_route", "partner_alignment", "route_pair"]),
}


def make_model(kind, extra_numeric, extra_categorical):
    prepare = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), OWN_NUMERIC + extra_numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), OWN_CATEGORICAL + extra_categorical),
    ], sparse_threshold=1.0 if kind == "ridge" else 0.0)
    if kind == "ridge":
        return Pipeline([("prepare", prepare), ("model", Ridge(alpha=RIDGE_ALPHA))])
    return Pipeline([("prepare", prepare), ("model", ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=40, max_features=0.3, random_state=SEED, n_jobs=2))])


def out_of_fold(rows, kind, extra_numeric, extra_categorical):
    target = rows[OUTCOME].to_numpy()
    groups = rows["game_id"].to_numpy()
    out = np.zeros(len(rows))
    for train_idx, test_idx in GroupKFold(n_splits=5).split(rows, groups=groups):
        model = make_model(kind, extra_numeric, extra_categorical).fit(rows.iloc[train_idx], target[train_idx])
        out[test_idx] = model.predict(rows.iloc[test_idx])
    return out


def nested_comparison(rows):
    target = rows[OUTCOME].to_numpy()
    groups = rows["game_id"].to_numpy()
    predictions = {name: out_of_fold(rows, "ridge", *spec) for name, spec in MODELS.items()}
    predictions["trees_plus_partner_traits"] = out_of_fold(rows, "trees", *MODELS["plus_partner_traits"])
    results = {"predict_mean_rmse": float(np.std(target)),
               "models": {name: {"rmse": rmse(target, pred)} for name, pred in predictions.items()}}
    steps = [("own_only", "plus_partner_route"), ("plus_partner_route", "plus_route_combination"),
             ("plus_route_combination", "plus_partner_traits"), ("plus_partner_traits", "trees_plus_partner_traits"),
             ("own_only", "plus_partner_traits")]
    results["comparisons"] = {
        f"{b}_to_{c}": {"rmse_improvement": rmse(target, predictions[b]) - rmse(target, predictions[c]),
                        "game_bootstrap_95_percent_interval": game_bootstrap(target, predictions[b], predictions[c], groups)}
        for b, c in steps
    }
    return results, predictions


def shuffle_partner(rows, seed=SEED):
    """Permute partner features across plays with the same own route; own features untouched."""
    rng = np.random.default_rng(seed)
    shuffled = rows.copy()
    partner_columns = ["partner_id", "partner_route", "partner_alignment", "partner_vertical",
                       "partner_vertical_x_speed", *[f"partner_{t}" for t in PARTNER_TRAITS]]
    for _, idx in shuffled.groupby("route_ran").groups.items():
        idx = np.asarray(idx)
        shuffled.loc[idx, partner_columns] = shuffled.loc[idx[rng.permutation(len(idx))], partner_columns].to_numpy()
    shuffled["route_pair"] = shuffled["route_ran"] + "|" + shuffled["partner_route"]
    return shuffled


def remove_marginals(cells, column, iterations=25):
    """Weighted additive fit over own-route and partner-route; returns interaction residuals."""
    values = cells.pivot(index="route_ran", columns="partner_route", values=column)
    weights = cells.pivot(index="route_ran", columns="partner_route", values="plays")
    residual = values.copy()
    for _ in range(iterations):
        row_means = (residual * weights).sum(axis=1) / weights.sum(axis=1)
        residual = residual.sub(row_means, axis=0)
        column_means = (residual * weights).sum(axis=0) / weights.sum(axis=0)
        residual = residual.sub(column_means, axis=1)
    return residual.stack()


def interaction_reliability(cells):
    """Stability of the route x route interaction once both marginals are removed."""
    if len(cells) < 8:
        return {"cells": len(cells), "odd_even_correlation": None}
    odd, even, full = (remove_marginals(cells, c) for c in ("mean_odd", "mean_even", "mean_all"))
    joined = pd.concat([odd.rename("odd"), even.rename("even"), full.rename("all")], axis=1).dropna()
    r, p = stats.pearsonr(joined["odd"], joined["even"])
    rho, p_rho = stats.spearmanr(joined["odd"], joined["even"])
    return {
        "cells": len(joined), "odd_even_correlation": float(r), "p_value": float(p),
        "spearman": float(rho), "spearman_p_value": float(p_rho),
        "sign_agreement": float((np.sign(joined["odd"]) == np.sign(joined["even"])).mean()),
        "interaction_sd_yards": float(joined["all"].std()),
        "estimated_true_interaction_sd_yards": float(np.sqrt(max(r, 0.0)) * joined["all"].std()),
    }


def route_pair_matrix(rows, baseline_prediction):
    """Mean residual separation by own-route x partner-route, on odd and even weeks."""
    frame = rows.assign(residual=rows[OUTCOME].to_numpy() - baseline_prediction)
    cells = frame.groupby(["route_ran", "partner_route", "half"])["residual"].agg(["mean", "size"]).unstack("half")
    cells.columns = [f"{stat}_{half}" for stat, half in cells.columns]
    cells = cells.dropna()
    cells = cells.loc[cells["size_odd"].ge(MIN_CELL) & cells["size_even"].ge(MIN_CELL)]
    overall = frame.groupby(["route_ran", "partner_route"])["residual"].agg(["mean", "size"])
    cells = cells.join(overall.rename(columns={"mean": "mean_all", "size": "plays"}))
    if len(cells) >= 8:
        r, p = stats.pearsonr(cells["mean_odd"], cells["mean_even"])
        reliability = {"cells": len(cells), "odd_even_correlation": float(r), "p_value": float(p)}
    else:
        reliability = {"cells": len(cells), "odd_even_correlation": None}
    return cells.reset_index(), reliability


def evaluate(data_dir, output_dir):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    rows = load_focal_rows(data_dir, traits)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} focal receiver-plays", flush=True)
    real, predictions = nested_comparison(rows)
    print("shuffle control", flush=True)
    shuffled, _ = nested_comparison(shuffle_partner(rows))
    cells, reliability = route_pair_matrix(rows, predictions["own_only"])
    cells.to_csv(output_dir / "route_pair_cells.csv", index=False)
    interaction = interaction_reliability(cells)
    null_r = []
    for i in range(N_PERMUTATIONS):
        shuffled_cells, _ = route_pair_matrix(shuffle_partner(rows, seed=SEED + i), predictions["own_only"])
        null_r.append(interaction_reliability(shuffled_cells).get("odd_even_correlation"))
    null_r = np.asarray([v for v in null_r if v is not None])
    observed = interaction["odd_even_correlation"]
    shuffled_interaction = {
        "permutations": int(len(null_r)), "null_mean_r": float(null_r.mean()), "null_sd_r": float(null_r.std(ddof=1)),
        "null_95th_percentile_r": float(np.percentile(null_r, 95)),
        "permutation_p_value": float((np.sum(null_r >= observed) + 1) / (len(null_r) + 1)) if observed is not None else None,
    }
    shuffled_reliability = None
    partner_marginal = cells.groupby("partner_route").apply(
        lambda g: pd.Series({"odd": np.average(g["mean_odd"], weights=g["plays"]),
                             "even": np.average(g["mean_even"], weights=g["plays"]),
                             "all": np.average(g["mean_all"], weights=g["plays"])}), include_groups=False)
    vertical = rows.groupby("partner_vertical")[OUTCOME].agg(["mean", "size"])
    report = {
        "description": (
            "Route-combination synergy on cohort receiver pairs. Outcome is the focal receiver's separation at "
            "pass release; grouped 5-fold CV by game. Observational: routes are chosen by the play call."
        ),
        "sample": {"focal_rows": len(rows), "plays": int(rows.groupby(PLAY_KEY).ngroups),
                   "receivers": int(rows["nfl_id"].nunique()), "route_pairs_observed": int(rows["route_pair"].nunique()),
                   "by_season": {str(k): int(v) for k, v in rows["season"].value_counts().sort_index().items()}},
        "mean_separation_by_partner_vertical": {str(int(k)): {"mean": float(v["mean"]), "plays": int(v["size"])}
                                                for k, v in vertical.iterrows()},
        "real": real, "shuffle_control": shuffled,
        "route_pair_matrix_reliability": reliability,
        "route_interaction_reliability": interaction,
        "shuffle_control_interaction_reliability": shuffled_interaction,
        "shuffle_control_matrix_reliability": shuffled_reliability,
        "partner_route_marginal_yards": partner_marginal.round(4).to_dict(orient="index"),
        "partner_route_marginal_odd_even_correlation": float(stats.pearsonr(partner_marginal["odd"], partner_marginal["even"])[0]) if len(partner_marginal) >= 5 else None,
        "largest_route_pair_cells": cells.sort_values("plays", ascending=False).head(15).to_dict("records"),
    }
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    print(json.dumps({k: report[k] for k in ("sample", "real", "shuffle_control", "route_pair_matrix_reliability",
                                             "route_interaction_reliability", "shuffle_control_interaction_reliability")}, indent=2))


if __name__ == "__main__":
    main()
