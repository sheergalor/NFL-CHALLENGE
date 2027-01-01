"""Trajectory embeddings: does Combine movement style carry over to NFL routes?

Encoders (PCA and a small autoencoder) are fitted on NFL route kinematics of
training-fold players only, then applied unchanged to Combine drill kinematics.
Player-level tests, all grouped by player:

  a. Combine embedding -> the player's NFL movement embedding (is style shared?)
  b. Combine embedding -> separation, beyond hand-made traits
  c. matched drill -> same route type in games
  d. shuffle control: Combine embeddings permuted across players
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from fixed_traits import build_traits, check_validity
from player_outcome_study import player_bootstrap, rmse
from receiver_pair_audit import read_columns


SEED = 2027
EMBED_DIM = 8
AE_EPOCHS = 20
AE_HIDDEN = 32
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
MIN_ROUTES = 50
MIN_ROUTE_TYPE = 15
HAND_TRAITS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight"]
ROUTE_DRILLS = ("SKILL_DRILLS_WR", "SKILL_DRILLS_TE")
MATCHED = {"GO": ["GO_ROUTE_RIGHT"], "SLANT": ["SLANT_ROUTE_LEFT"], "HITCH": ["CURL_ROUTE_RIGHT"],
           "OUT": ["SPEED_OUT_ROUTE_LEFT", "SPEED_OUT_LEFT"], "CORNER": ["POST_CORNER_ROUTE_RIGHT", "POST_CORNER_ROUTE_LEFT"],
           "CROSS": ["DAGGER_ROUTE_LEFT"]}


def load_inputs(trajectory_dir, data_dir):
    combine_meta = pd.read_csv(trajectory_dir / "combine_trajectories.csv", dtype={"nfl_id": "string"})
    combine_vectors = np.load(trajectory_dir / "combine_vectors.npy")
    game_meta = pd.read_csv(trajectory_dir / "game_trajectories.csv", dtype={"game_id": "string", "play_id": "string", "nfl_id": "string"})
    game_vectors = np.load(trajectory_dir / "game_vectors.npy")
    games = read_columns(data_dir / "games.csv", ["game_id", "season", "week", "season_type"], dtype={"game_id": "string", "season_type": "string"})
    game_meta = game_meta.merge(games, on="game_id", validate="many_to_one")
    keep = game_meta["season_type"].eq("REG").to_numpy()
    game_meta, game_vectors = game_meta.loc[keep].reset_index(drop=True), game_vectors[keep]
    game_meta["half"] = np.where(game_meta["week"] % 2 == 1, "odd", "even")
    return combine_meta, combine_vectors, game_meta, game_vectors


def full_vectors(meta, vectors):
    extra = meta[["duration", "path_length"]].to_numpy(dtype=np.float32)
    return np.hstack([vectors, extra])


class Autoencoder(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_inputs, AE_HIDDEN), nn.ReLU(), nn.Linear(AE_HIDDEN, EMBED_DIM))
        self.decoder = nn.Sequential(nn.Linear(EMBED_DIM, AE_HIDDEN), nn.ReLU(), nn.Linear(AE_HIDDEN, n_inputs))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit_encoders(train_x, seed=SEED):
    scaler = StandardScaler().fit(train_x)
    scaled = scaler.transform(train_x).astype(np.float32)
    pca = PCA(n_components=EMBED_DIM, random_state=seed).fit(scaled)
    torch.manual_seed(seed)
    model = Autoencoder(scaled.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = torch.from_numpy(scaled)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data), batch_size=256, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(AE_EPOCHS):
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        recon = float(nn.functional.mse_loss(model(data), data))
    pca_recon = float(np.mean((scaled - pca.inverse_transform(pca.transform(scaled))) ** 2))
    return {"scaler": scaler, "pca": pca, "ae": model, "ae_reconstruction_mse": recon, "pca_reconstruction_mse": pca_recon}


def encode(encoders, x, kind):
    scaled = encoders["scaler"].transform(x).astype(np.float32)
    if kind == "pca":
        return encoders["pca"].transform(scaled)
    with torch.no_grad():
        return encoders["ae"].encoder(torch.from_numpy(scaled)).numpy()


def player_combine_embedding(combine_meta, combine_encoded):
    frame = pd.DataFrame(combine_encoded, columns=[f"e{i}" for i in range(EMBED_DIM)])
    frame["nfl_id"] = combine_meta["nfl_id"].to_numpy()
    frame["group"] = np.where(combine_meta["drill_type"].isin(ROUTE_DRILLS), "route", np.where(combine_meta["drill_type"].eq("FORTY_YARD_DASH"), "dash", "other"))
    out = {}
    for group in ("route", "dash"):
        means = frame.loc[frame["group"].eq(group)].groupby("nfl_id")[[f"e{i}" for i in range(EMBED_DIM)]].mean()
        means.columns = [f"combine_{group}_{c}" for c in means.columns]
        out[group] = means
    return out["route"].join(out["dash"], how="outer")


def player_season_game(game_meta, game_encoded):
    frame = pd.DataFrame(game_encoded, columns=[f"g{i}" for i in range(EMBED_DIM)])
    for column in ("nfl_id", "season", "half", "separation_at_pass_forward", "route_ran"):
        frame[column] = game_meta[column].to_numpy()
    cols = [f"g{i}" for i in range(EMBED_DIM)]
    seasons = frame.groupby(["nfl_id", "season"]).agg(routes=("g0", "size"), separation=("separation_at_pass_forward", "mean"), **{c: (c, "mean") for c in cols})
    halves = frame.groupby(["nfl_id", "season", "half"])[cols + ["separation_at_pass_forward"]].mean().unstack("half")
    return seasons.loc[seasons["routes"].ge(MIN_ROUTES)].reset_index(), halves


def split_half(halves, columns):
    out = {}
    for c in columns:
        pair = halves[c].dropna()
        if len(pair) >= 10:
            out[c] = float(stats.pearsonr(pair["odd"], pair["even"])[0])
    return out


def ridge_cv_predict(x, y, groups, seed=SEED):
    """Player-grouped out-of-fold predictions with inner alpha selection."""
    preds = np.zeros(len(y))
    for train_idx, test_idx in GroupKFold(n_splits=5).split(x, groups=groups):
        best, best_score = None, np.inf
        for alpha in ALPHAS:
            inner = np.zeros(len(train_idx))
            for a, b in GroupKFold(n_splits=4).split(train_idx, groups=groups[train_idx]):
                m = Ridge(alpha=alpha).fit(x[train_idx[a]], y[train_idx[a]])
                inner[b] = m.predict(x[train_idx[b]])
            score = np.mean((y[train_idx] - inner) ** 2)
            if score < best_score:
                best, best_score = alpha, score
        preds[test_idx] = Ridge(alpha=best).fit(x[train_idx], y[train_idx]).predict(x[test_idx])
    return preds


def variance_explained(y, pred):
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def fisher_mean(values):
    values = [v for v in values if v is not None and abs(v) < 1]
    if not values:
        return None
    return float(np.tanh(np.mean(np.arctanh(values))))


def build_player_table(combine_meta, combine_encoded, game_meta, game_encoded, traits):
    combine_players = player_combine_embedding(combine_meta, combine_encoded)
    seasons, halves = player_season_game(game_meta, game_encoded)
    table = seasons.merge(combine_players, left_on="nfl_id", right_index=True, how="inner").merge(
        traits[["nfl_id", "nfl_position", *HAND_TRAITS]], on="nfl_id", how="left")
    return table, halves


def fit_predict(train_x, train_y, train_groups, test_x):
    best, best_score = None, np.inf
    for alpha in ALPHAS:
        inner = np.zeros(len(train_y))
        for a, b in GroupKFold(n_splits=4).split(train_x, groups=train_groups):
            inner[b] = Ridge(alpha=alpha).fit(train_x[a], train_y[a]).predict(train_x[b])
        score = np.mean((train_y - inner) ** 2)
        if score < best_score:
            best, best_score = alpha, score
    return Ridge(alpha=best).fit(train_x, train_y).predict(test_x)


def design_blocks(table, c_cols, positions):
    position = np.column_stack([table["nfl_position"].eq(p).to_numpy(dtype=float) for p in positions])
    hand = table[HAND_TRAITS].to_numpy(dtype=float)
    embed = table[c_cols].fillna(0.0).to_numpy(dtype=float)
    return position, hand, embed


def evaluate(trajectory_dir, data_dir, output_dir):
    """Everything is computed inside one encoder's coordinate system per fold.

    For each fold the encoder is fitted on training players' NFL routes, then both
    training and test players (Combine and game) are encoded with that encoder. Ridge
    models are fitted on training players and predict test players. Separation
    predictions are pooled across folds (yards are comparable); embedding-space
    quantities are summarised per fold and averaged.
    """
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    combine_meta, combine_vectors, game_meta, game_vectors = load_inputs(trajectory_dir, data_dir)
    combine_x, game_x = full_vectors(combine_meta, combine_vectors), full_vectors(game_meta, game_vectors)
    players = np.array(sorted(set(combine_meta["nfl_id"]) & set(game_meta["nfl_id"])))
    keep_c, keep_g = combine_meta["nfl_id"].isin(players).to_numpy(), game_meta["nfl_id"].isin(players).to_numpy()
    combine_meta, combine_x = combine_meta.loc[keep_c].reset_index(drop=True), combine_x[keep_c]
    game_meta, game_x = game_meta.loc[keep_g].reset_index(drop=True), game_x[keep_g]
    rng = np.random.default_rng(SEED)
    fold_of = dict(zip(players, rng.integers(0, 5, len(players))))
    game_fold = game_meta["nfl_id"].map(fold_of).to_numpy().astype(int)
    positions = sorted(traits.loc[traits["nfl_id"].isin(players), "nfl_position"].unique())
    g_cols = [f"g{i}" for i in range(EMBED_DIM)]
    report = {"description": ("Encoders fitted on NFL routes of training-fold players; Combine drills encoded with the same "
                              "encoder; all player-level models fitted on training players inside that coordinate system."),
              "sample": {"players_with_both": len(players), "combine_attempts": len(combine_meta), "game_routes": len(game_meta)},
              "encoders": {}}
    output_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("pca", "ae"):
        print(f"encoder {kind}", flush=True)
        oof = {}
        matched_oof = {route: {} for route in MATCHED}
        matched_truth = {route: [] for route in MATCHED}
        per_fold_style, per_fold_reliability, recon, route_truth, route_pred = [], [], [], [], []
        for fold in range(5):
            train_mask = game_fold != fold
            encoders = fit_encoders(game_x[train_mask], seed=SEED + fold)
            recon.append(encoders[f"{kind}_reconstruction_mse"])
            game_encoded = encode(encoders, game_x, kind)
            combine_encoded = encode(encoders, combine_x, kind)
            clf = LogisticRegression(max_iter=500).fit(game_encoded[train_mask], game_meta.loc[train_mask, "route_ran"])
            route_truth.extend(game_meta.loc[~train_mask, "route_ran"])
            route_pred.extend(clf.predict(game_encoded[~train_mask]))
            table, halves = build_player_table(combine_meta, combine_encoded, game_meta, game_encoded, traits)
            table[HAND_TRAITS] = table[HAND_TRAITS].fillna(table.loc[table["nfl_id"].map(fold_of).ne(fold), HAND_TRAITS].median())
            is_test = table["nfl_id"].map(fold_of).eq(fold).to_numpy()
            c_cols = [c for c in table.columns if c.startswith("combine_")]
            position, hand, embed = design_blocks(table, c_cols, positions)
            shuffled = embed.copy()
            train_idx = np.flatnonzero(~is_test)
            shuffled[train_idx] = embed[rng.permutation(train_idx)]
            groups = table["nfl_id"].to_numpy()
            # (a) style transfer within this coordinate system
            style = {}
            for gcol in g_cols:
                y = table[gcol].to_numpy()
                scale = y[~is_test].std() or 1.0
                yz = (y - y[~is_test].mean()) / scale
                r = {}
                for name, x in (("position", position), ("combine", np.hstack([position, embed])), ("shuffled", np.hstack([position, shuffled]))):
                    pred = fit_predict(x[~is_test], yz[~is_test], groups[~is_test], x[is_test])
                    r[name] = variance_explained(yz[is_test], pred)
                style[gcol] = r
            per_fold_style.append(style)
            test_players = [p for p, f in fold_of.items() if f == fold]
            test_halves = halves.loc[halves.index.get_level_values("nfl_id").isin(test_players)]
            per_fold_reliability.append(split_half(test_halves, g_cols))
            # (b) separation: pooled out-of-fold predictions
            y = table["separation"].to_numpy()
            designs = {"position": position, "position_hand_traits": np.hstack([position, hand]),
                       "position_combine_embedding": np.hstack([position, embed]),
                       "position_hand_plus_embedding": np.hstack([position, hand, embed]),
                       "position_hand_plus_shuffled": np.hstack([position, hand, shuffled])}
            for name, x in designs.items():
                store = oof.setdefault(name, {})
                pred = fit_predict(x[~is_test], y[~is_test], groups[~is_test], x[is_test])
                for key, value, truth in zip(zip(table.loc[is_test, "nfl_id"], table.loc[is_test, "season"]), pred, y[is_test]):
                    store[key] = (value, truth)
            # (c) matched drill -> same route type
            game_frame = pd.DataFrame(game_encoded, columns=g_cols)
            for col in ("nfl_id", "season", "route_ran", "separation_at_pass_forward"):
                game_frame[col] = game_meta[col].to_numpy()
            combine_frame = pd.DataFrame(combine_encoded, columns=[f"e{i}" for i in range(EMBED_DIM)])
            combine_frame["nfl_id"], combine_frame["drill_name"] = combine_meta["nfl_id"].to_numpy(), combine_meta["drill_name"].to_numpy()
            for route, drills in MATCHED.items():
                drill_embed = combine_frame.loc[combine_frame["drill_name"].isin(drills)].groupby("nfl_id")[[f"e{i}" for i in range(EMBED_DIM)]].mean()
                target = game_frame.loc[game_frame["route_ran"].eq(route)].groupby(["nfl_id", "season"]).agg(
                    n=("g0", "size"), sep=("separation_at_pass_forward", "mean")).reset_index()
                target = target.loc[target["n"].ge(MIN_ROUTE_TYPE)].merge(drill_embed, left_on="nfl_id", right_index=True).merge(
                    table[["nfl_id", "season", "nfl_position", *c_cols]], on=["nfl_id", "season"])
                t_test = target["nfl_id"].map(fold_of).eq(fold).to_numpy()
                if (~t_test).sum() < 20 or t_test.sum() == 0:
                    continue
                yy, gg = target["sep"].to_numpy(), target["nfl_id"].to_numpy()
                pos = np.column_stack([target["nfl_position"].eq(p).to_numpy(dtype=float) for p in positions])
                drill = target[[f"e{i}" for i in range(EMBED_DIM)]].to_numpy()
                overall = target[c_cols].fillna(0.0).to_numpy()
                for name, x in (("position", pos), ("matched_drill", np.hstack([pos, drill])), ("overall_combine", np.hstack([pos, overall]))):
                    pred = fit_predict(x[~t_test], yy[~t_test], gg[~t_test], x[t_test])
                    matched_oof[route].setdefault(name, []).extend(pred)
                matched_truth[route].extend(yy[t_test])
        # summarise
        style_summary = {}
        for gcol in g_cols:
            style_summary[gcol] = {
                "split_half_reliability": fisher_mean([f.get(gcol) for f in per_fold_reliability]),
                **{f"mean_test_r2_{name}": float(np.mean([f[gcol][name] for f in per_fold_style])) for name in ("position", "combine", "shuffled")},
            }
        keys = sorted(oof["position"])
        truth = np.array([oof["position"][k][1] for k in keys])
        preds = {name: np.array([oof[name][k][0] for k in keys]) for name in oof}
        boot_frame = pd.DataFrame({"nfl_id": [k[0] for k in keys], "outcome": truth})
        separation = {"player_seasons": len(keys), "players": int(boot_frame["nfl_id"].nunique()), "predict_mean_rmse": float(truth.std()),
                      "rmse": {k: rmse(truth, v) for k, v in preds.items()},
                      "hand_traits_over_position": {"rmse_improvement": rmse(truth, preds["position"]) - rmse(truth, preds["position_hand_traits"]),
                                                    "player_bootstrap_95_percent_interval": player_bootstrap(boot_frame, preds["position"], preds["position_hand_traits"])},
                      "embedding_over_hand_traits": {"rmse_improvement": rmse(truth, preds["position_hand_traits"]) - rmse(truth, preds["position_hand_plus_embedding"]),
                                                     "player_bootstrap_95_percent_interval": player_bootstrap(boot_frame, preds["position_hand_traits"], preds["position_hand_plus_embedding"])},
                      "embedding_alone_over_position": {"rmse_improvement": rmse(truth, preds["position"]) - rmse(truth, preds["position_combine_embedding"]),
                                                        "player_bootstrap_95_percent_interval": player_bootstrap(boot_frame, preds["position"], preds["position_combine_embedding"])},
                      "shuffled_over_hand_traits": {"rmse_improvement": rmse(truth, preds["position_hand_traits"]) - rmse(truth, preds["position_hand_plus_shuffled"])}}
        matched = {}
        for route in MATCHED:
            if not matched_truth[route]:
                matched[route] = {"note": "too few"}
                continue
            yy = np.asarray(matched_truth[route])
            matched[route] = {"player_seasons": len(yy), "drills": MATCHED[route],
                              **{f"rmse_{name}": rmse(yy, np.asarray(values)) for name, values in matched_oof[route].items()}}
        report["encoders"][kind] = {
            "mean_reconstruction_mse": float(np.mean(recon)),
            "route_type_accuracy_unseen_players": float(np.mean(np.asarray(route_truth) == np.asarray(route_pred))),
            "route_type_majority_baseline": float(game_meta["route_ran"].value_counts(normalize=True).iloc[0]),
            "style_transfer": style_summary, "separation": separation, "matched_drill": matched,
        }
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--trajectory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.trajectory_dir, args.data_dir, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
