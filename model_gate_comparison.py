"""Fair comparison of the card's regularized baselines against the gate's higher-complexity candidates.

Layer 1  Ridge (role + Combine traits)  vs  mixed-effects model with a player random intercept
         (statsmodels MixedLM) and vs ridge with penalized player identities. Grouped CV by
         player (no player history available at test) and a temporal split (history available
         for returning players). Interval coverage reported for every model.
Layer 2  Empirical-Bayes cell shrinkage validated out-of-half: odd-week cells (raw vs shrunk)
         predicting even-week cells, and vice versa.
Stage 2  Logistic (hinge on separation, QB fixed effects) vs monotonic, depth-bounded
         HistGradientBoosting with in-fold calibration. Grouped CV by game and temporal split;
         AUC / log-loss / Brier / ECE with game-bootstrap intervals; placebo with separation
         permuted within depth class.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from cell_shrinkage import shrink_cells
from fixed_traits import build_traits, check_validity
from outcome_context_layer import add_model_columns, load_route_plays, make_pipeline, targets_frame
from player_outcome_study import load_player_plays, player_seasons, rmse
from receiver_fit_card import CARD_TRAITS


SEED = 2027
N_BOOT = 500
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*converge.*")


# ---------------------------------------------------------------- Layer 1
def layer1_design(frame, medians):
    x = pd.DataFrame({"is_TE": frame["nfl_position"].eq("TE").astype(float), "slot_share": frame["slot_share"].astype(float)})
    for trait in CARD_TRAITS:
        x[trait] = frame[trait].astype(float).fillna(medians[trait])
    return x


def fit_mixed(train_x, train_y, train_groups):
    import statsmodels.api as sm
    exog = sm.add_constant(train_x.to_numpy(), has_constant="add")
    model = sm.MixedLM(train_y, exog, groups=train_groups)
    return model.fit(reml=True, method=["lbfgs"])


def mixed_predict(result, test_x, test_groups, train_groups, train_x, train_y):
    """Fixed-effect prediction plus the player's BLUP when the player was in training."""
    import statsmodels.api as sm
    fixed = sm.add_constant(test_x.to_numpy(), has_constant="add") @ result.fe_params
    re = result.random_effects
    blup = np.array([float(np.asarray(re[g]).ravel()[0]) if g in re else 0.0 for g in test_groups])
    seen = np.array([g in re for g in test_groups])
    var_re = float(np.asarray(result.cov_re).ravel()[0])
    var_resid = float(result.scale)
    # Conditional RE variance for a seen player with n_i observations: var_re * var_resid / (n_i * var_re + var_resid)
    counts = pd.Series(train_groups).value_counts()
    cond = np.array([var_re * var_resid / (counts[g] * var_re + var_resid) if g in re else var_re for g in test_groups])
    pred_sd = np.sqrt(var_resid + cond)
    return fixed + blup, pred_sd, seen, {"var_player": var_re, "var_resid": var_resid}


def coverage(y, pred, sd, level=0.95):
    z = stats.norm.ppf(0.5 + level / 2)
    return float(np.mean(np.abs(y - pred) <= z * sd))


def layer1(data_dir, rng):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    frame = player_seasons(load_player_plays(data_dir), traits, "receiver_separation").reset_index(drop=True)
    y = frame["outcome"].to_numpy()
    groups = frame["nfl_id"].to_numpy()
    out = {"receiver_seasons": len(frame), "players": int(frame["nfl_id"].nunique())}

    def ridge_fit_predict(train_idx, test_idx, with_identity):
        medians = frame.iloc[train_idx][CARD_TRAITS].median()
        xtr, xte = layer1_design(frame.iloc[train_idx], medians), layer1_design(frame.iloc[test_idx], medians)
        scaler = StandardScaler().fit(xtr)
        xtr_s, xte_s = scaler.transform(xtr), scaler.transform(xte)
        if with_identity:
            enc = OneHotEncoder(handle_unknown="ignore").fit(groups[train_idx].reshape(-1, 1))
            xtr_s = np.hstack([xtr_s, enc.transform(groups[train_idx].reshape(-1, 1)).toarray()])
            xte_s = np.hstack([xte_s, enc.transform(groups[test_idx].reshape(-1, 1)).toarray()])
        best, best_score = None, np.inf
        for alpha in (0.1, 1.0, 10.0, 100.0):
            inner = np.zeros(len(train_idx))
            for a, b in GroupKFold(n_splits=4).split(xtr_s, groups=groups[train_idx]):
                inner[b] = Ridge(alpha=alpha).fit(xtr_s[a], y[train_idx][a]).predict(xtr_s[b])
            score = np.mean((y[train_idx] - inner) ** 2)
            if score < best_score:
                best, best_score = alpha, score
        model = Ridge(alpha=best).fit(xtr_s, y[train_idx])
        resid_sd = float(np.sqrt(best_score))  # inner-CV residual SD, not in-sample
        return model.predict(xte_s), np.full(len(test_idx), resid_sd)

    def mixed_fit_predict(train_idx, test_idx):
        medians = frame.iloc[train_idx][CARD_TRAITS].median()
        xtr, xte = layer1_design(frame.iloc[train_idx], medians), layer1_design(frame.iloc[test_idx], medians)
        result = fit_mixed(xtr, y[train_idx], groups[train_idx])
        pred, sd, seen, var = mixed_predict(result, xte, groups[test_idx], groups[train_idx], xtr, y[train_idx])
        return pred, sd, seen, var

    # Grouped CV by player: no player history at test for any model
    preds = {k: np.zeros(len(frame)) for k in ("ridge", "ridge_identity", "mixed")}
    sds = {k: np.zeros(len(frame)) for k in preds}
    for tr, te in GroupKFold(n_splits=5).split(frame, groups=groups):
        preds["ridge"][te], sds["ridge"][te] = ridge_fit_predict(tr, te, False)
        preds["ridge_identity"][te], sds["ridge_identity"][te] = ridge_fit_predict(tr, te, True)
        preds["mixed"][te], sds["mixed"][te], _, _ = mixed_fit_predict(tr, te)
    out["grouped_cv_by_player"] = {k: {"rmse": rmse(y, preds[k]), "coverage_95": coverage(y, preds[k], sds[k]), "coverage_80": coverage(y, preds[k], sds[k], 0.8)} for k in preds}
    out["grouped_cv_by_player"]["mixed_minus_ridge_rmse_ci"] = player_boot_diff(y, preds["ridge"], preds["mixed"], groups, rng)
    # Temporal: 2023-24 -> 2025; returning players have history
    tr, te = np.flatnonzero(frame["season"] < 2025), np.flatnonzero(frame["season"] == 2025)
    temporal = {}
    r_pred, r_sd = ridge_fit_predict(tr, te, False)
    ri_pred, ri_sd = ridge_fit_predict(tr, te, True)
    m_pred, m_sd, seen, var = mixed_fit_predict(tr, te)
    for name, pred, sd in (("ridge", r_pred, r_sd), ("ridge_identity", ri_pred, ri_sd), ("mixed", m_pred, m_sd)):
        temporal[name] = {"rmse_all": rmse(y[te], pred), "rmse_seen": rmse(y[te][seen], pred[seen]), "rmse_unseen": rmse(y[te][~seen], pred[~seen]),
                          "coverage_95_all": coverage(y[te], pred, sd), "coverage_95_seen": coverage(y[te][seen], pred[seen], sd[seen]),
                          "coverage_95_unseen": coverage(y[te][~seen], pred[~seen], sd[~seen]), "mean_interval_halfwidth": float(1.96 * sd.mean())}
    temporal["n_test"], temporal["n_seen"], temporal["n_unseen"] = int(len(te)), int(seen.sum()), int((~seen).sum())
    temporal["mixed_variance_components"] = var
    temporal["mixed_minus_ridge_rmse_ci_all"] = player_boot_diff(y[te], r_pred, m_pred, groups[te], rng)
    temporal["mixed_minus_ridge_rmse_ci_seen"] = player_boot_diff(y[te][seen], r_pred[seen], m_pred[seen], groups[te][seen], rng)
    out["temporal_2023_24_to_2025"] = temporal
    return out


def player_boot_diff(y, base, cand, groups, rng):
    """RMSE(base) - RMSE(cand), players resampled; positive favours the candidate."""
    sq = pd.DataFrame({"g": groups, "b": (y - base) ** 2, "c": (y - cand) ** 2}).groupby("g").agg(b=("b", "sum"), c=("c", "sum"), n=("b", "size"))
    draws = []
    for _ in range(N_BOOT):
        s = sq.iloc[rng.integers(0, len(sq), len(sq))]
        draws.append(np.sqrt(s["b"].sum() / s["n"].sum()) - np.sqrt(s["c"].sum() / s["n"].sum()))
    return {"difference": float(rmse(y, base) - rmse(y, cand)), "ci_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


# ---------------------------------------------------------------- Layer 2
def layer2(cells_path):
    cells = pd.read_csv(cells_path)
    out = {"cells": len(cells)}
    for source, target in (("odd", "even"), ("even", "odd")):
        half = cells[["route_ran", "partner_route", "plays"]].copy()
        # treat the source half as the estimate; its noise from the other half via the same pooled estimator
        half["gamma_odd"], half["gamma_even"] = cells[f"gamma_{source}"], cells[f"gamma_{target}"]
        half["gamma_mean"] = cells[f"gamma_{source}"]
        half["plays"] = cells["plays"] / 2.0
        shrunk = shrink_cells(half)
        truth = cells[f"gamma_{target}"].to_numpy()
        raw_mse = float(np.mean((truth - cells[f"gamma_{source}"]) ** 2))
        shrunk_mse = float(np.mean((truth - shrunk["gamma_shrunk"]) ** 2))
        zero_mse = float(np.mean(truth ** 2))
        out[f"{source}_predicts_{target}"] = {"mse_raw": raw_mse, "mse_shrunk": shrunk_mse, "mse_predict_zero": zero_mse,
                                              "improvement_over_raw": (raw_mse - shrunk_mse) / raw_mse, "mean_shrink_factor": float(shrunk["shrink_factor"].mean())}
    return out


# ---------------------------------------------------------------- Stage 2
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def gbdt_pipeline(numeric, categorical, monotonic):
    prepare = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), categorical),
    ])
    n_num = len(numeric)
    cat_mask = [False] * n_num + [True] * len(categorical)
    cst = [monotonic.get(c, 0) for c in numeric] + [0] * len(categorical)
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                           categorical_features=cat_mask, monotonic_cst=cst, random_state=SEED)
    return Pipeline([("prepare", prepare), ("model", model)])


def stage2(data_dir, nflverse_dir, rng):
    plays = load_route_plays(data_dir, nflverse_dir)
    t = add_model_columns(targets_frame(plays)).reset_index(drop=True)
    t["qb_code"] = t["qb"].astype(str)
    y = t["completed"].to_numpy()
    games = t["game_id"].to_numpy()
    ctx_num = ["down", "yards_to_go", "pass_length_f", "pressure"]
    base_cat = ["route_ran", "coverage", "season_label", "nfl_position"]
    logit_cat = base_cat + ["qb"]
    gb_cat = base_cat + ["qb_code"]
    mono = {"sep": 1, "sep_hinge": 1}
    specs = {
        "logit_no_sep": lambda: make_pipeline("logit", ctx_num, logit_cat),
        "logit_sep": lambda: make_pipeline("logit", ctx_num + ["sep", "sep_hinge"], logit_cat),
        "gbdt_no_sep": lambda: gbdt_pipeline(ctx_num, gb_cat, {}),
        "gbdt_sep": lambda: gbdt_pipeline(ctx_num + ["sep"], gb_cat, mono),
        "gbdt_sep_calibrated": lambda: CalibratedClassifierCV(gbdt_pipeline(ctx_num + ["sep"], gb_cat, mono), method="sigmoid", cv=3),
    }

    def oof(frame, target, fold_groups):
        preds = {k: np.zeros(len(frame)) for k in specs}
        for tr, te in GroupKFold(n_splits=5).split(frame, groups=fold_groups):
            for name, make in specs.items():
                model = make().fit(frame.iloc[tr], target[tr])
                preds[name][te] = model.predict_proba(frame.iloc[te])[:, 1]
        return preds

    def metrics(target, p, depth=None):
        m = {"auc": float(roc_auc_score(target, p)), "log_loss": float(log_loss(target, p)), "brier": float(brier_score_loss(target, p)), "ece": ece(target, p)}
        if depth is not None:
            m["ece_by_depth"] = {d: ece(target[depth == d], p[depth == d]) for d in ("behind", "short", "intermediate", "deep") if (depth == d).sum() > 100}
        return m

    def game_boot(target, pa, pb, g):
        ug = np.unique(g)
        idx = {k: np.flatnonzero(g == k) for k in ug}
        d_auc, d_ll = [], []
        for _ in range(N_BOOT):
            s = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
            d_auc.append(roc_auc_score(target[s], pb[s]) - roc_auc_score(target[s], pa[s]))
            d_ll.append(log_loss(target[s], pa[s]) - log_loss(target[s], pb[s]))
        return {"auc_gain": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
                "log_loss_reduction": [float(np.percentile(d_ll, 2.5)), float(np.percentile(d_ll, 97.5))]}

    out = {"targets": len(t), "gbdt": "HistGradientBoosting, max_depth 3, 300 iters, lr 0.05, l2 1.0, monotonic +1 on separation; sigmoid calibration fitted in-fold (cv=3)"}
    depth = t["depth_bin"].to_numpy()
    preds = oof(t, y, games)
    out["grouped_cv_by_game"] = {k: metrics(y, p, depth) for k, p in preds.items()}
    out["grouped_cv_by_game"]["gbdt_sep_calibrated_vs_logit_sep"] = game_boot(y, preds["logit_sep"], preds["gbdt_sep_calibrated"], games)
    out["grouped_cv_by_game"]["gbdt_sep_vs_logit_sep"] = game_boot(y, preds["logit_sep"], preds["gbdt_sep"], games)
    # Placebo: separation permuted within depth class -> separation gain should vanish for both families
    placebo = t.copy()
    for d in placebo["depth_bin"].unique():
        m = placebo["depth_bin"].eq(d).to_numpy()
        placebo.loc[m, "sep"] = rng.permutation(placebo.loc[m, "sep"].to_numpy())
    placebo["sep_hinge"] = np.maximum(placebo["sep"] - 3.0, 0.0)
    pp = oof(placebo, y, games)
    out["placebo_separation_permuted_within_depth"] = {
        "logit_sep_auc": float(roc_auc_score(y, pp["logit_sep"])), "logit_no_sep_auc": float(roc_auc_score(y, pp["logit_no_sep"])),
        "gbdt_sep_auc": float(roc_auc_score(y, pp["gbdt_sep"])), "gbdt_no_sep_auc": float(roc_auc_score(y, pp["gbdt_no_sep"]))}
    # Temporal split
    tr, te = np.flatnonzero(t["season"] < 2025), np.flatnonzero(t["season"] == 2025)
    temporal = {"n_train": int(len(tr)), "n_test": int(len(te))}
    tp = {}
    for name, make in specs.items():
        model = make().fit(t.iloc[tr], y[tr])
        tp[name] = model.predict_proba(t.iloc[te])[:, 1]
        temporal[name] = metrics(y[te], tp[name], depth[te])
    temporal["gbdt_sep_calibrated_vs_logit_sep"] = game_boot(y[te], tp["logit_sep"], tp["gbdt_sep_calibrated"], games[te])
    out["temporal_2023_24_to_2025"] = temporal
    return out


def evaluate(data_dir, nflverse_dir, cells_path, output_dir):
    rng = np.random.default_rng(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"description": "Fair comparison of card baselines against gate candidates; same folds, features and controls."}
    print("layer 1", flush=True)
    report["layer1_separation"] = layer1(data_dir, rng)
    print("layer 2", flush=True)
    report["layer2_shrinkage_validation"] = layer2(cells_path)
    print("stage 2", flush=True)
    report["stage2_completion"] = stage2(data_dir, nflverse_dir, rng)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--nflverse-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=Path("optionality-output/route_cells.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("model-gate-output"))
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.nflverse_dir, args.cells, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
