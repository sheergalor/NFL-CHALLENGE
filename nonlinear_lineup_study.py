"""Compare nonlinear lineup models with and without Combine physical traits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from offense_lineup_study import (
    TARGET, add_lineup_features, build_lineups, classify_lineups, lineup_model,
)
from receiver_pair_audit import PLAY_KEY
from receiver_pair_study import ALPHAS, cluster_rmse_difference, load_play_context, metrics


SEED = 2027
NETWORK_SEEDS = (11, 42, 2027)
MAX_EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 512
NETWORK_CONFIGS = [
    {"hidden_layer_sizes": (16,), "alpha": 50.0},
    {"hidden_layer_sizes": (32,), "alpha": 500.0},
]
TREE_CONFIGS = [
    {"n_estimators": 60, "max_depth": 6, "min_samples_leaf": 40},
    {"n_estimators": 60, "max_depth": 10, "min_samples_leaf": 80},
]


def prepare_features(train, validation, history, test, with_traits, context_only=False):
    kind = "context" if context_only else ("individual_traits" if with_traits else "individual")
    template = lineup_model(kind, alpha=1).named_steps["prepare"]
    tuning_preprocessor = clone(template)
    train_x = tuning_preprocessor.fit_transform(train).astype(np.float32)
    validation_x = tuning_preprocessor.transform(validation).astype(np.float32)
    final_preprocessor = clone(template)
    history_x = final_preprocessor.fit_transform(history).astype(np.float32)
    test_x = final_preprocessor.transform(test).astype(np.float32)
    return train_x, validation_x, history_x, test_x


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def make_network(config, seed):
    return MLPRegressor(
        **config, random_state=seed, solver="adam", learning_rate_init=0.001,
        batch_size=BATCH_SIZE, max_iter=1,
    )


def tune_network(train_x, train_y, validation_x, validation_y, seed):
    best = None
    scores = []
    for config in NETWORK_CONFIGS:
        model = make_network(config, seed)
        best_score = float("inf")
        best_epoch = 0
        without_improvement = 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.partial_fit(train_x, train_y)
            score = rmse(validation_y, model.predict(validation_x))
            if score < best_score - 1e-5:
                best_score, best_epoch = score, epoch
                without_improvement = 0
            else:
                without_improvement += 1
            if without_improvement >= PATIENCE:
                break
        candidate = {
            "config": config, "best_epoch": best_epoch,
            "validation_rmse": best_score, "epochs_evaluated": epoch,
        }
        scores.append(candidate)
        if best is None or best_score < best["validation_rmse"]:
            best = candidate
    if best is None:
        raise ValueError("No neural network configurations to evaluate")
    return best, scores


def fit_network(history_x, history_y, config, epochs, seed):
    model = make_network(config, seed)
    for _ in range(epochs):
        model.partial_fit(history_x, history_y)
    return model


def tune_model(family, train_x, train_y, validation_x, validation_y, seed=SEED):
    if family == "network":
        return tune_network(train_x, train_y, validation_x, validation_y, seed)
    configs = [{"alpha": alpha} for alpha in ALPHAS] if family == "ridge" else TREE_CONFIGS
    if family not in ("ridge", "trees"):
        raise ValueError(f"Unknown model family: {family}")
    scores = []
    for config in configs:
        model = make_model(family, config)
        model.fit(train_x, train_y)
        scores.append({
            "config": config,
            "validation_rmse": rmse(validation_y, model.predict(validation_x)),
        })
    if not scores:
        raise ValueError(f"No {family} configurations to evaluate")
    return min(scores, key=lambda score: score["validation_rmse"]), scores


def make_model(family, config):
    if family == "ridge":
        return Ridge(**config)
    if family == "trees":
        return ExtraTreesRegressor(**config, random_state=SEED, n_jobs=2)
    raise ValueError(f"Unknown model family: {family}")


def run_models(plays):
    train = plays.loc[plays["season"].eq(2023)]
    validation = plays.loc[plays["season"].eq(2024)]
    test = plays.loc[plays["season"].eq(2025)]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Eligible plays required in 2023, 2024 and 2025")
    history = pd.concat([train, validation])
    predictions = test[
        PLAY_KEY + ["season", "team_abbr", "offense_formation", "lineup_key", TARGET]
    ].copy()
    predictions["lineup_group"] = classify_lineups(history, test)
    results = {}

    def fit_one(name, family, features, seed=SEED):
        train_x, validation_x, history_x, test_x = features
        print(f"Tuning {name}", flush=True)
        selected, candidates = tune_model(
            family, train_x, train[TARGET], validation_x, validation[TARGET], seed
        )
        if family == "network":
            fitted = fit_network(
                history_x, history[TARGET], selected["config"], selected["best_epoch"], seed
            )
        else:
            fitted = make_model(family, selected["config"])
            fitted.fit(history_x, history[TARGET])
        predictions[name] = fitted.predict(test_x)
        results[name] = {
            "selected": selected, "validation_candidates": candidates,
            "train_features": train_x.shape[1], "refit_features": history_x.shape[1],
            "test": metrics(test[TARGET], predictions[name]),
        }

    with threadpool_limits(limits=2):
        context_features = prepare_features(
            train, validation, history, test, with_traits=False, context_only=True
        )
        fit_one("context", "ridge", context_features)
        for with_traits in (False, True):
            features = prepare_features(train, validation, history, test, with_traits)
            suffix = "with_traits" if with_traits else "no_traits"
            for family in ("ridge", "trees"):
                fit_one(f"{family}_{suffix}", family, features)
            for seed in NETWORK_SEEDS:
                fit_one(f"network_{suffix}_seed_{seed}", "network", features, seed)
    comparisons = {}
    pairs = [
        (f"{family}_traits_vs_no_traits", f"{family}_no_traits", f"{family}_with_traits")
        for family in ("ridge", "trees")
    ] + [
        (f"{family}_vs_ridge_{suffix}", f"ridge_{suffix}", f"{family}_{suffix}")
        for family in ("trees",) for suffix in ("no_traits", "with_traits")
    ] + [
        (f"network_traits_vs_no_traits_seed_{seed}",
         f"network_no_traits_seed_{seed}", f"network_with_traits_seed_{seed}")
        for seed in NETWORK_SEEDS
    ] + [
        (f"network_vs_ridge_{suffix}_seed_{seed}",
         f"ridge_{suffix}", f"network_{suffix}_seed_{seed}")
        for seed in NETWORK_SEEDS for suffix in ("no_traits", "with_traits")
    ] + [
        (f"network_with_traits_vs_context_seed_{seed}", "context",
         f"network_with_traits_seed_{seed}")
        for seed in NETWORK_SEEDS
    ]
    for label, baseline, candidate in pairs:
        comparisons[label] = {
            "baseline": baseline, "candidate": candidate,
            "rmse_improvement": results[baseline]["test"]["rmse"] - results[candidate]["test"]["rmse"],
            "game_bootstrap_95_percent_interval": cluster_rmse_difference(
                predictions[TARGET], predictions[baseline], predictions[candidate],
                predictions["game_id"],
            ),
            "positive_favors": candidate,
        }
    groups = {}
    for group, rows in predictions.groupby("lineup_group"):
        groups[group] = {
            "plays": len(rows),
            "lineups": int(rows["lineup_key"].nunique()),
            "models": {name: metrics(rows[TARGET], rows[name]) for name in results},
        }
    return results, comparisons, groups, predictions


def evaluate(data_dir, nflverse_dir, output_dir):
    lineups, join_counts, tracking_quality = build_lineups(data_dir, nflverse_dir)
    plays = add_lineup_features(load_play_context(data_dir, lineups))
    models, comparisons, groups, predictions = run_models(plays)
    report = {
        "description": (
            "Exploratory comparison; 2025 was previously inspected and is not an "
            "untouched holdout. Not a causal or deployment-ready lineup recommender."
        ),
        "join_counts": join_counts,
        "tracking_quality": tracking_quality,
        "sample_plays_by_season": {
            str(year): int(plays["season"].eq(year).sum()) for year in (2023, 2024, 2025)
        },
        "split": {"train_for_tuning": 2023, "tune": 2024, "refit": [2023, 2024], "test": 2025},
        "tree_and_bootstrap_seed": SEED,
        "network_seeds": list(NETWORK_SEEDS),
        "models": models,
        "comparisons": comparisons,
        "test_by_lineup_group": groups,
        "bootstrap": {
            "replicates": 2000, "seed": SEED, "unit": "game",
            "caveat": (
                "Models are kept fixed. Game resampling does not capture model-selection "
                "or training uncertainty, or all player and team dependence."
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--nflverse-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.nflverse_dir, args.output_dir)
    print(json.dumps({"models": report["models"], "comparisons": report["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
