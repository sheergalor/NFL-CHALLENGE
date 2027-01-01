"""Explore measured-player sets and Combine traits on offensive plays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cross_position_study import TRAITS, extract_role_features
from offense_lineup_study import (
    GROUP_COUNTS, PHYSICAL_TRAITS, ROLE_DRILLS, TARGET, build_lineups, lineup_model,
)
from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns
from receiver_pair_study import ALPHAS, cluster_rmse_difference, load_play_context, metrics


POSITIONS = ("WR", "TE", "G", "T", "C")
POSITION_IDS = {position: index + 1 for index, position in enumerate(POSITIONS)}
SEEDS = (11, 42, 2027)
MAX_EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 256
ID_DROPOUT = 0.2
MAX_PLAYERS = 11


def attach_measured_players(lineups, rows):
    """Attach selected measured players and exclude plays with fewer than two."""
    assert_unique(rows, PLAY_KEY + ["nfl_id"], "measured player plays")
    by_play = {}
    for row in rows.itertuples(index=False):
        record = {
            "id": row.nfl_id, "gsis_id": row.gsis_id, "position": row.nfl_position,
            "traits": tuple(float(getattr(row, trait)) for trait in PHYSICAL_TRAITS),
        }
        by_play.setdefault((row.game_id, row.play_id), []).append(record)
    records = []
    for row in lineups.itertuples(index=False):
        measured = sorted(by_play.get((row.game_id, row.play_id), []), key=lambda p: p["id"])
        expected = sum(getattr(row, count) for count in GROUP_COUNTS)
        if len(measured) != expected:
            raise ValueError(f"Measured player count differs for {row.game_id}/{row.play_id}")
        if any(player["gsis_id"] not in row.lineup for player in measured):
            raise ValueError(f"Measured player missing from lineup for {row.game_id}/{row.play_id}")
        if len(measured) > MAX_PLAYERS:
            raise ValueError("A play cannot have more than 11 measured offensive players")
        if len(measured) >= 2:
            records.append({
                "game_id": row.game_id, "play_id": row.play_id,
                "measured_players": measured,
                "player_features": {player["id"]: 1.0 for player in measured},
                "measured_count": len(measured),
                "measured_key": ";".join(player["id"] for player in measured),
            })
    measured = pd.DataFrame(records)
    if measured.empty:
        raise ValueError("No plays have at least two measured players")
    return lineups.merge(measured, on=PLAY_KEY, how="inner", validate="one_to_one")


def load_measured_plays(data_dir, nflverse_dir):
    lineups, join_counts, tracking_quality = build_lineups(data_dir, nflverse_dir)
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string"
    )
    crosswalk = read_columns(
        nflverse_dir / "players.csv", ["nfl_id", "gsis_id"], dtype="string"
    ).dropna().drop_duplicates()
    crosswalk = crosswalk.loc[crosswalk["nfl_id"].isin(players["nfl_id"])]
    assert_unique(crosswalk, ["nfl_id"], "player crosswalk")
    features, _ = extract_role_features(data_dir, players, ROLE_DRILLS)
    conventional = read_columns(
        data_dir / "combine_results.csv",
        ["nfl_id", "forty", "ten_yd_split", "combine_height", "combine_weight"],
        dtype={"nfl_id": "string"},
    )
    assert_unique(conventional, ["nfl_id"], "combine results")
    measured = features.merge(crosswalk, on="nfl_id", validate="one_to_one").merge(
        conventional, on="nfl_id", how="left", validate="one_to_one"
    )
    if measured[TRAITS].isna().any().any():
        raise ValueError("Selected player tracking measurements are incomplete")
    appearances = read_columns(
        data_dir / "player_play.csv",
        [*PLAY_KEY, "nfl_id", "team_abbr", "possession_team"], dtype="string",
    )
    appearances = appearances.loc[appearances["team_abbr"].eq(appearances["possession_team"])]
    appearances = appearances.merge(lineups[PLAY_KEY], on=PLAY_KEY, validate="many_to_one")
    rows = appearances.merge(measured, on="nfl_id", validate="many_to_one")
    plays = attach_measured_players(lineups, rows)
    plays = load_play_context(data_dir, plays)
    join_counts["plays_with_at_least_two_measured_players"] = len(plays)
    return plays, join_counts, tracking_quality


def measured_groups(history, test):
    known_sets = set(history["measured_key"])
    known_players = {
        player["id"] for players in history["measured_players"] for player in players
    }
    return [
        "known_measured_set" if key in known_sets else (
            "new_set_known_players" if {p["id"] for p in players}.issubset(known_players)
            else "new_measured_player"
        )
        for key, players in zip(test["measured_key"], test["measured_players"])
    ]


class SetPreprocessor:
    def fit(self, plays):
        self.context = clone(lineup_model("context", 1).named_steps["prepare"])
        self.context.fit(plays)
        unique = {}
        for players in plays["measured_players"]:
            for player in players:
                unique[player["id"]] = player["traits"]
        if not unique:
            raise ValueError("Training plays contain no measured players")
        self.player_ids = {player: index + 2 for index, player in enumerate(sorted(unique))}
        values = np.asarray(list(unique.values()), dtype=np.float64)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(values)
        self.scaler = StandardScaler().fit(self.imputer.transform(values))
        return self

    def transform(self, plays):
        context = self.context.transform(plays)
        if hasattr(context, "toarray"):
            context = context.toarray()
        shape = (len(plays), MAX_PLAYERS)
        ids = np.zeros(shape, dtype=np.int64)
        positions = np.zeros(shape, dtype=np.int64)
        values = np.full((*shape, len(PHYSICAL_TRAITS)), np.nan, dtype=np.float64)
        mask = np.zeros(shape, dtype=bool)
        for i, players in enumerate(plays["measured_players"]):
            if not 2 <= len(players) <= MAX_PLAYERS:
                raise ValueError("Each play needs between 2 and 11 measured players")
            for j, player in enumerate(players):
                ids[i, j] = self.player_ids.get(player["id"], 1)
                positions[i, j] = POSITION_IDS[player["position"]]
                values[i, j] = player["traits"]
                mask[i, j] = True
        missing = np.isnan(values).astype(np.float32)
        flat = values.reshape(-1, len(PHYSICAL_TRAITS))
        scaled = self.scaler.transform(self.imputer.transform(flat)).reshape(values.shape)
        return (
            torch.as_tensor(np.asarray(context), dtype=torch.float32),
            torch.from_numpy(ids), torch.from_numpy(positions),
            torch.as_tensor(scaled, dtype=torch.float32), torch.from_numpy(missing),
            torch.from_numpy(mask),
        )


class MeasuredSetNetwork(nn.Module):
    def __init__(self, n_players, context_size, with_traits):
        super().__init__()
        self.with_traits = with_traits
        self.player_embedding = nn.Embedding(n_players + 2, 8, padding_idx=0)
        self.position_embedding = nn.Embedding(len(POSITIONS) + 1, 4, padding_idx=0)
        inputs = 8 + 4 + len(PHYSICAL_TRAITS) * (2 if with_traits else 1)
        self.player_network = nn.Sequential(nn.Linear(inputs, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.output_network = nn.Sequential(nn.Linear(16 + context_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, context, ids, positions, traits, missing, mask):
        if self.training:
            drop = (ids > 1) & (torch.rand(ids.shape, device=ids.device) < ID_DROPOUT)
            ids = torch.where(drop, torch.ones_like(ids), ids)
        features = [self.player_embedding(ids), self.position_embedding(positions), missing]
        if self.with_traits:
            features.append(traits)
        encoded = self.player_network(torch.cat(features, dim=-1))
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.output_network(torch.cat([context, pooled], dim=1)).squeeze(-1)


def make_loader(inputs, target, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    target_tensor = torch.from_numpy(np.array(target, dtype=np.float32, copy=True))
    return DataLoader(
        TensorDataset(*inputs, target_tensor), batch_size=BATCH_SIZE,
        shuffle=shuffle, generator=generator,
    )


def train_epoch(model, loader, optimizer):
    model.train()
    for *inputs, target in loader:
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(*inputs), target)
        loss.backward()
        optimizer.step()


def predict(model, inputs):
    model.eval()
    loader = DataLoader(TensorDataset(*inputs), batch_size=BATCH_SIZE)
    with torch.no_grad():
        return torch.cat([model(*batch) for batch in loader]).numpy()


def tune_network(train_inputs, train_y, validation_inputs, validation_y, n_players, with_traits, seed):
    torch.manual_seed(seed)
    model = MeasuredSetNetwork(n_players, train_inputs[0].shape[1], with_traits)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    loader = make_loader(train_inputs, train_y, True, seed)
    best_score = float("inf")
    best_epoch = 0
    stale = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(model, loader, optimizer)
        score = float(np.sqrt(np.mean((np.asarray(validation_y) - predict(model, validation_inputs)) ** 2)))
        if score < best_score - 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_epoch == 0:
        raise ValueError("Neural-network validation did not produce a finite score")
    return {"best_epoch": best_epoch, "validation_rmse": best_score, "epochs_evaluated": epoch}


def fit_network(inputs, target, n_players, with_traits, seed, epochs):
    torch.manual_seed(seed)
    model = MeasuredSetNetwork(n_players, inputs[0].shape[1], with_traits)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    loader = make_loader(inputs, target, True, seed)
    for _ in range(epochs):
        train_epoch(model, loader, optimizer)
    return model


def fit_ridge(train, validation, history, test, kind):
    template = lineup_model(kind, 1).named_steps["prepare"]
    tuning = clone(template)
    train_x = tuning.fit_transform(train)
    validation_x = tuning.transform(validation)
    scores = {}
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha).fit(train_x, train[TARGET])
        errors = validation[TARGET] - model.predict(validation_x)
        scores[alpha] = float(np.sqrt(np.mean(errors ** 2)))
    alpha = min(scores, key=scores.get)
    final = clone(template)
    history_x = final.fit_transform(history)
    model = Ridge(alpha=alpha).fit(history_x, history[TARGET])
    return model.predict(final.transform(test)), {
        "selected_alpha": alpha,
        "validation_rmse_by_alpha": {str(k): v for k, v in scores.items()},
    }


def run_models(plays):
    train = plays.loc[plays["season"].eq(2023)]
    validation = plays.loc[plays["season"].eq(2024)]
    test = plays.loc[plays["season"].eq(2025)]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Eligible plays required in 2023, 2024 and 2025")
    history = pd.concat([train, validation])
    predictions = test[
        PLAY_KEY + ["season", "team_abbr", "offense_formation", "measured_count", "measured_key", TARGET]
    ].copy()
    predictions["measured_group"] = measured_groups(history, test)
    models = {}
    with threadpool_limits(limits=2):
        for name, kind in [
            ("context", "context"), ("tracked_identity", "individual"),
            ("tracked_identity_traits", "individual_traits"),
        ]:
            print(f"Tuning {name}", flush=True)
            prediction, selection = fit_ridge(train, validation, history, test, kind)
            predictions[name] = prediction
            models[name] = {"selected": selection, "test": metrics(test[TARGET], prediction)}

        tuning = SetPreprocessor().fit(train)
        train_inputs, validation_inputs = tuning.transform(train), tuning.transform(validation)
        final = SetPreprocessor().fit(history)
        history_inputs, test_inputs = final.transform(history), final.transform(test)
        for with_traits in (False, True):
            variant = "with_traits" if with_traits else "no_traits"
            for seed in SEEDS:
                name = f"set_{variant}_seed_{seed}"
                print(f"Tuning {name}", flush=True)
                selected = tune_network(
                    train_inputs, train[TARGET], validation_inputs, validation[TARGET],
                    len(tuning.player_ids), with_traits, seed,
                )
                model = fit_network(
                    history_inputs, history[TARGET], len(final.player_ids), with_traits,
                    seed, selected["best_epoch"],
                )
                predictions[name] = predict(model, test_inputs)
                models[name] = {"selected": selected, "test": metrics(test[TARGET], predictions[name])}

    comparisons = {}
    pairs = [("ridge_traits_vs_no_traits", "tracked_identity", "tracked_identity_traits")]
    for seed in SEEDS:
        pairs += [
            (f"traits_vs_no_traits_seed_{seed}", f"set_no_traits_seed_{seed}", f"set_with_traits_seed_{seed}"),
            (f"set_vs_context_seed_{seed}", "context", f"set_with_traits_seed_{seed}"),
            (f"set_vs_tracked_identity_seed_{seed}", "tracked_identity", f"set_with_traits_seed_{seed}"),
        ]
    for name, baseline, candidate in pairs:
        comparisons[name] = {
            "baseline": baseline, "candidate": candidate,
            "rmse_improvement": models[baseline]["test"]["rmse"] - models[candidate]["test"]["rmse"],
            "game_bootstrap_95_percent_interval": cluster_rmse_difference(
                predictions[TARGET], predictions[baseline], predictions[candidate], predictions["game_id"]
            ),
        }
    groups = {}
    for group, rows in predictions.groupby("measured_group"):
        groups[group] = {
            "plays": len(rows),
            "measured_sets": int(rows["measured_key"].nunique()),
            "models": {name: metrics(rows[TARGET], rows[name]) for name in models},
        }
    return models, comparisons, groups, predictions


def evaluate(data_dir, nflverse_dir, output_dir):
    plays, join_counts, tracking_quality = load_measured_plays(data_dir, nflverse_dir)
    torch.set_num_threads(2)
    models, comparisons, groups, predictions = run_models(plays)
    report = {
        "description": (
            "Exploratory set model of measured players only; the outcome reflects all 11. "
            "2025 was previously inspected and is not an untouched holdout."
        ),
        "selection": (
            "Prior full-lineup sample restricted to plays with at least two players with valid "
            "selected WR, TE, G, T or C Combine tracking."
        ),
        "join_counts": join_counts,
        "tracking_quality": tracking_quality,
        "sample": {
            str(year): {
                "plays": int(plays["season"].eq(year).sum()),
                "games": int(plays.loc[plays["season"].eq(year), "game_id"].nunique()),
                "measured_players_per_play": {
                    str(k): int(v) for k, v in plays.loc[
                        plays["season"].eq(year), "measured_count"
                    ].value_counts().sort_index().items()
                },
            } for year in (2023, 2024, 2025)
        },
        "split": {"train_for_tuning": 2023, "tune": 2024, "refit": [2023, 2024], "test": 2025},
        "network": {
            "architecture": "shared player encoder, masked mean pooling, context head",
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "id_dropout": ID_DROPOUT,
        },
        "models": models, "comparisons": comparisons, "test_by_measured_group": groups,
        "bootstrap": {
            "replicates": 2000, "seed": 2027, "unit": "game",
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
    print(json.dumps({key: report[key] for key in ["sample", "models", "comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
