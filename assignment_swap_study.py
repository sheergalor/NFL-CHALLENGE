"""Assignment optimisation: who should run which leg of a two-receiver route concept?

Engines predict each receiver's separation out-of-fold (grouped by game). They
share the same context, partner-route and route-combination terms and differ
only in the interaction terms that can tell two assignments apart:

- none:     no player-by-route terms (can only see context differences)
- traits:   Combine trait x own-route terms (route fit from the Combine)
- history:  player identity x own-route terms (route fit from past NFL plays)
- both

Validation uses swap groups: the same two receivers running the same two-route
concept in both assignments. Observed advantage = mean total separation under
assignment 1 minus assignment 2; the engines' predicted advantages are compared
with it, and the 'recommendation gain' is the separation gained by following
each engine's choice, against a random-choice permutation null.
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

from fixed_traits import build_traits, check_validity
from player_outcome_study import load_player_plays, rmse
from receiver_pair_audit import PLAY_KEY, read_columns
from route_combination_study import OUTCOME, OWN_CATEGORICAL, OWN_NUMERIC, load_focal_rows


SEED = 2027
FIT_TRAITS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight", "three_cone", "short_shuttle"]
SHARED_CATEGORICAL = ["partner_route", "partner_alignment", "route_pair"]
RIDGE_ALPHA = 10.0
MIN_SWAP_PLAYS = 3
N_PERMUTATIONS = 2000


def add_interaction_columns(rows, training_mask):
    """Trait x route and identity x route columns; trait scaling uses training rows only."""
    out = rows.copy()
    routes = sorted(out["route_ran"].unique())
    trait_columns = []
    for trait in FIT_TRAITS:
        values = out[trait].astype(float)
        train_values = values[training_mask]
        filled = values.fillna(train_values.median())
        scaled = (filled - train_values.median()) / (train_values.std() or 1.0)
        out[f"{trait}_missing"] = values.isna().astype(float)
        for route in routes:
            column = f"fit_{trait}_x_{route}"
            out[column] = scaled * out["route_ran"].eq(route).astype(float)
            trait_columns.append(column)
    out["player_route"] = out["nfl_id"].astype(str) + "|" + out["route_ran"].astype(str)
    return out, trait_columns


ENGINES = {
    "none": (False, False),
    "traits": (True, False),
    "history": (False, True),
    "both": (True, True),
}


def make_engine(trait_columns, use_traits, use_history):
    numeric = list(OWN_NUMERIC)
    categorical = OWN_CATEGORICAL + SHARED_CATEGORICAL
    if use_traits:
        numeric = numeric + trait_columns + [f"{t}_missing" for t in FIT_TRAITS]
    if use_history:
        categorical = categorical + ["player_route"]
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ], sparse_threshold=1.0)),
        ("ridge", Ridge(alpha=RIDGE_ALPHA)),
    ])


def pair_keys(rows):
    """Sorted receiver pair on each play, used for the strict pair-grouped folds."""
    first = rows["nfl_id"].astype(str).to_numpy()
    second = rows["partner_id"].astype(str).to_numpy()
    return np.where(first < second, first + "|" + second, second + "|" + first)


def out_of_fold_predictions(rows, fold_by="game"):
    target = rows[OUTCOME].to_numpy()
    groups = rows["game_id"].to_numpy() if fold_by == "game" else pair_keys(rows)
    predictions = {name: np.zeros(len(rows)) for name in ENGINES}
    for train_idx, test_idx in GroupKFold(n_splits=5).split(rows, groups=groups):
        mask = np.zeros(len(rows), dtype=bool)
        mask[train_idx] = True
        prepared, trait_columns = add_interaction_columns(rows, mask)
        for name, (use_traits, use_history) in ENGINES.items():
            engine = make_engine(trait_columns, use_traits, use_history)
            engine.fit(prepared.iloc[train_idx], target[train_idx])
            predictions[name][test_idx] = engine.predict(prepared.iloc[test_idx])
    return predictions


def play_level(rows, predictions):
    """One row per play: sorted pair, concept, assignment, observed and predicted totals."""
    frame = rows[[*PLAY_KEY, "season", "nfl_id", "route_ran", OUTCOME]].copy()
    for name, values in predictions.items():
        frame[f"pred_{name}"] = values
    records = []
    for key, group in frame.groupby(PLAY_KEY, sort=False):
        if len(group) != 2:
            continue
        group = group.sort_values("nfl_id")
        first, second = group.iloc[0], group.iloc[1]
        if first["route_ran"] == second["route_ran"]:
            continue
        record = {
            "game_id": key[0], "play_id": key[1], "season": first["season"],
            "player_a": first["nfl_id"], "player_b": second["nfl_id"],
            "concept": "|".join(sorted([first["route_ran"], second["route_ran"]])),
            "assignment": "a_first" if first["route_ran"] < second["route_ran"] else "b_first",
            "observed_total": first[OUTCOME] + second[OUTCOME],
        }
        for name in predictions:
            record[f"pred_{name}"] = first[f"pred_{name}"] + second[f"pred_{name}"]
        records.append(record)
    return pd.DataFrame(records)


def swap_groups(plays, min_plays):
    counts = plays.groupby(["player_a", "player_b", "concept", "assignment"]).size().unstack("assignment")
    eligible = counts.dropna()
    eligible = eligible.loc[eligible["a_first"].ge(min_plays) & eligible["b_first"].ge(min_plays)].index
    if len(eligible) == 0:
        return pd.DataFrame()
    subset = plays.set_index(["player_a", "player_b", "concept"]).loc[eligible].reset_index()
    value_columns = ["observed_total"] + [c for c in plays.columns if c.startswith("pred_")]
    means = subset.groupby(["player_a", "player_b", "concept", "assignment"])[value_columns].mean()
    sizes = subset.groupby(["player_a", "player_b", "concept", "assignment"]).size().rename("plays")
    advantage = means.xs("a_first", level="assignment") - means.xs("b_first", level="assignment")
    sizes = sizes.unstack("assignment")
    advantage["plays_a_first"] = sizes["a_first"]
    advantage["plays_b_first"] = sizes["b_first"]
    advantage["weight"] = 1.0 / (1.0 / sizes["a_first"] + 1.0 / sizes["b_first"])
    return advantage.reset_index()


def weighted_corr(x, y, w):
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.sum(w * (x - xm) * (y - ym))
    return float(cov / np.sqrt(np.sum(w * (x - xm) ** 2) * np.sum(w * (y - ym) ** 2)))


def recommendation_gain(observed, predicted, weights, rng):
    """Mean observed gain from choosing the assignment each engine prefers, with a random-choice null."""
    chosen = np.sign(predicted) * observed
    gain = float(np.average(chosen, weights=weights))
    null = np.array([np.average(rng.choice([-1.0, 1.0], size=len(observed)) * observed, weights=weights)
                     for _ in range(N_PERMUTATIONS)])
    oracle = float(np.average(np.abs(observed), weights=weights))
    return {"gain_yards": gain, "null_sd": float(null.std()), "null_95th_percentile": float(np.percentile(null, 95)),
            "permutation_p_value": float((np.sum(null >= gain) + 1) / (len(null) + 1)),
            "oracle_gain_yards": oracle, "share_of_oracle": gain / oracle if oracle else None}


def evaluate_swaps(advantage):
    """Raw comparison per engine, plus the increment over the no-interaction engine.

    The two assignments of a swap group occur on different plays, so the raw observed
    advantage contains context differences that every engine can see. The increment
    analysis removes the 'none' engine's prediction from both sides and is the test of
    assignment knowledge.
    """
    rng = np.random.default_rng(SEED)
    observed = advantage["observed_total"].to_numpy()
    weights = advantage["weight"].to_numpy()
    context = advantage["pred_none"].to_numpy()
    adjusted = observed - context
    result = {"swap_groups": len(advantage), "pairs": int(advantage[["player_a", "player_b"]].drop_duplicates().shape[0]),
              "plays": int((advantage["plays_a_first"] + advantage["plays_b_first"]).sum()),
              "observed_advantage_sd_yards": float(observed.std(ddof=1)),
              "context_adjusted_advantage_sd_yards": float(adjusted.std(ddof=1)),
              "raw_engines": {}, "increment_over_context": {}}
    for name in ENGINES:
        predicted = advantage[f"pred_{name}"].to_numpy()
        result["raw_engines"][name] = {
            "weighted_corr_with_observed": weighted_corr(predicted, observed, weights),
            "recommendation": recommendation_gain(observed, predicted, weights, rng),
        }
        if name == "none":
            continue
        increment = predicted - context
        rho, p_rho = stats.spearmanr(increment, adjusted)
        result["increment_over_context"][name] = {
            "increment_sd_yards": float(increment.std(ddof=1)),
            "weighted_corr_with_adjusted_observed": weighted_corr(increment, adjusted, weights),
            "spearman": float(rho), "spearman_p_value": float(p_rho),
            "sign_agreement": float((np.sign(increment) == np.sign(adjusted)).mean()),
            "recommendation": recommendation_gain(adjusted, increment, weights, rng),
        }
    return result


def route_fit_profiles(data_dir, traits):
    """Descriptive: within each route, do traits predict player-season separation?"""
    plays = load_player_plays(data_dir)
    routes = read_columns(data_dir / "player_play.csv", [*PLAY_KEY, "nfl_id", "route_ran"],
                          dtype={c: "string" for c in [*PLAY_KEY, "nfl_id", "route_ran"]})
    plays = plays.merge(routes, on=[*PLAY_KEY, "nfl_id"], how="left", validate="one_to_one")
    rows = plays.merge(traits, on="nfl_id", validate="many_to_one")
    rows = rows.loc[rows["nfl_position"].isin(("WR", "TE")) & rows[OUTCOME].notna() & rows["route_ran"].notna()]
    rows = rows.assign(half=np.where(rows["week"] % 2 == 1, "odd", "even"))
    result = {}
    for route, group in rows.groupby("route_ran"):
        seasons = group.groupby(["nfl_id", "season"]).agg(
            separation=(OUTCOME, "mean"), plays=(OUTCOME, "size"),
            odd=(OUTCOME, lambda s: s[group.loc[s.index, "half"].eq("odd")].mean()),
            even=(OUTCOME, lambda s: s[group.loc[s.index, "half"].eq("even")].mean()),
            **{t: (t, "first") for t in FIT_TRAITS},
        ).reset_index()
        seasons = seasons.loc[seasons["plays"].ge(15)]
        if len(seasons) < 20:
            continue
        halves = seasons[["odd", "even"]].dropna()
        entry = {"player_seasons": len(seasons), "plays": int(group.shape[0]),
                 "split_half_reliability": float(stats.pearsonr(halves["odd"], halves["even"])[0]) if len(halves) >= 10 else None,
                 "traits": {}}
        for trait in FIT_TRAITS:
            pairs = seasons[["separation", trait]].dropna()
            if len(pairs) >= 15:
                r, p = stats.spearmanr(pairs["separation"], pairs[trait])
                entry["traits"][trait] = {"n": len(pairs), "spearman": float(r), "p_value": float(p)}
        result[route] = entry
    return result


def evaluate(data_dir, output_dir):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    rows = load_focal_rows(data_dir, traits)
    for trait in FIT_TRAITS:
        if trait not in rows:
            rows = rows.merge(traits[["nfl_id", trait]], on="nfl_id", how="left")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = rows[OUTCOME].to_numpy()
    report = {
        "description": (
            "Assignment optimisation for two-receiver route concepts. Engines differ only in player-by-route "
            "interaction terms; validation on observed swapped assignments. Observational; the two assignments "
            "of a swap group occur on different plays."
        ),
        "focal_rows": len(rows), "fold_schemes": {
            "game": "5-fold grouped by game; a receiver's route history may include other games with the same partner",
            "pair": "5-fold grouped by receiver pair; route history comes only from plays with other partners",
        },
        "swap_validation": {},
    }
    for fold_by in ("game", "pair"):
        print(f"out-of-fold engines, folds by {fold_by}", flush=True)
        predictions = out_of_fold_predictions(rows, fold_by)
        plays = play_level(rows, predictions)
        plays.to_csv(output_dir / f"pair_plays_folds_by_{fold_by}.csv", index=False)
        report[f"engine_rmse_per_receiver_folds_by_{fold_by}"] = {name: rmse(target, pred) for name, pred in predictions.items()}
        report["swap_validation"][f"folds_by_{fold_by}"] = {}
        for min_plays in (MIN_SWAP_PLAYS, 5):
            advantage = swap_groups(plays, min_plays)
            if advantage.empty:
                report["swap_validation"][f"folds_by_{fold_by}"][f"min_{min_plays}_plays_per_assignment"] = {"swap_groups": 0}
                continue
            advantage.to_csv(output_dir / f"swap_groups_folds_by_{fold_by}_min{min_plays}.csv", index=False)
            report["swap_validation"][f"folds_by_{fold_by}"][f"min_{min_plays}_plays_per_assignment"] = evaluate_swaps(advantage)
    print("route-fit profiles", flush=True)
    report["route_fit_profiles"] = route_fit_profiles(data_dir, traits)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    print(json.dumps(report["swap_validation"], indent=2))


if __name__ == "__main__":
    main()
