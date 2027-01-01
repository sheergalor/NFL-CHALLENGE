"""Outcome-context layer: what separation at release is worth, in targets, completions and EPA.

Two stages, because outcomes exist only for the ~21% of routes that are targeted and
quarterbacks target open receivers:
  1. P(target | separation, route, coverage, situation)
  2. completion, EPA and CPOE | target, separation, pass depth, coverage, situation, QB

Curves are estimated by separation bin with game-cluster bootstrap intervals and checked
for odd/even-week stability. A pooled bridge test asks whether the replicated route x route
effects (measured in separation) appear in targeted outcomes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from fixed_traits import build_traits
from receiver_pair_audit import PLAY_KEY, read_columns


SEED = 2027
SEP_BINS = [0.0, 1.5, 3.0, 4.5, 7.0, 40.0]
SEP_LABELS = ["<1.5", "1.5-3", "3-4.5", "4.5-7", "7+"]
DEPTH_BINS = [-50, 0, 5, 15, 100]
DEPTH_LABELS = ["behind", "short", "intermediate", "deep"]
MIN_CELL = 30
N_BOOT = 500
HINGE = 3.0


def load_route_plays(data_dir, nflverse_dir):
    columns = [*PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "route_ran", "separation_at_pass_forward", "target",
               "pass_result", "pass_length", "expected_points_added", "team_coverage_man_zone", "down", "yards_to_go",
               "play_nullified_by_penalty"]
    plays = read_columns(data_dir / "player_play.csv", columns,
                         dtype={c: "string" for c in [*PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "route_ran", "pass_result",
                                                      "team_coverage_man_zone", "play_nullified_by_penalty", "target"]})
    games = read_columns(data_dir / "games.csv", ["game_id", "season", "week", "season_type"], dtype={"game_id": "string", "season_type": "string"})
    plays = plays.merge(games, on="game_id", validate="many_to_one")
    plays = plays.loc[plays["season_type"].eq("REG") & plays["play_nullified_by_penalty"].eq("N") & plays["team_abbr"].eq(plays["possession_team"])
                      & plays["route_ran"].notna() & plays["separation_at_pass_forward"].notna()].copy()
    traits, _ = build_traits(data_dir)
    plays = plays.merge(traits[["nfl_id", "nfl_position"]], on="nfl_id").loc[lambda d: d["nfl_position"].isin(("WR", "TE"))]
    plays["targeted"] = plays["target"].astype(str).str.upper().isin(["TRUE", "1", "1.0"]).astype(int)
    plays["half"] = np.where(plays["week"] % 2 == 1, "odd", "even")
    plays["sep_bin"] = pd.cut(plays["separation_at_pass_forward"], SEP_BINS, labels=SEP_LABELS, include_lowest=True).astype(str)
    plays["coverage"] = plays["team_coverage_man_zone"].map({"MAN_COVERAGE": "MAN", "ZONE_COVERAGE": "ZONE"}).astype(object).fillna("UNKNOWN")
    plays["depth_bin"] = pd.cut(plays["pass_length"], DEPTH_BINS, labels=DEPTH_LABELS).astype(str)
    # QB, pressure and CPOE from nflverse
    parts, pbp = [], []
    for season in (2023, 2024, 2025):
        frame = pd.read_parquet(nflverse_dir / f"participation_{season}.parquet",
                                columns=["old_game_id", "play_id", "offense_players", "offense_positions", "was_pressure", "time_to_throw"])
        frame["game_id"] = frame["old_game_id"].astype("string")
        frame["play_id"] = frame["play_id"].astype("Int64").astype("string")
        parts.append(frame.drop(columns="old_game_id"))
        p = pd.read_parquet(nflverse_dir / f"play_by_play_{season}.parquet", columns=["old_game_id", "play_id", "cpoe", "air_yards"])
        p["game_id"] = p["old_game_id"].astype("string")
        p["play_id"] = p["play_id"].astype("Int64").astype("string")
        pbp.append(p.drop(columns="old_game_id"))
    participation = pd.concat(parts, ignore_index=True)
    qbs = []
    for players, positions in zip(participation["offense_players"], participation["offense_positions"]):
        if isinstance(players, str) and isinstance(positions, str):
            ps, qs = players.split(";"), positions.split(";")
            found = [p for p, q in zip(ps, qs) if q == "QB"] if len(ps) == len(qs) else []
            qbs.append(found[0] if len(found) == 1 else None)
        else:
            qbs.append(None)
    participation["qb"] = qbs
    plays = plays.merge(participation[[*PLAY_KEY, "qb", "was_pressure", "time_to_throw"]], on=PLAY_KEY, how="left", validate="many_to_one")
    plays = plays.merge(pd.concat(pbp, ignore_index=True), on=PLAY_KEY, how="left", validate="many_to_one")
    plays["qb"] = plays["qb"].astype(object).fillna("unknown")
    plays["pressure"] = plays["was_pressure"].map({True: 1.0, False: 0.0, 1: 1.0, 0: 0.0}).fillna(0.0)
    return plays.reset_index(drop=True)


def targets_frame(plays):
    t = plays.loc[plays["targeted"].eq(1) & plays["pass_result"].isin(["C", "I", "IN"])].copy()
    t["completed"] = t["pass_result"].eq("C").astype(int)
    return t


# ---------- bin curves with game bootstrap ----------
def bootstrap_mean(values, games, rng, n=N_BOOT):
    frame = pd.DataFrame({"g": games, "v": values}).groupby("g")["v"].agg(["sum", "size"])
    draws = []
    for _ in range(n):
        s = frame.iloc[rng.integers(0, len(frame), len(frame))]
        draws.append(s["sum"].sum() / s["size"].sum())
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def bin_curves(plays, targets, rng):
    """Target rate, completion, EPA and CPOE by separation bin; overall and by coverage."""
    out = {}
    for cov_label, mask_plays, mask_targets in [("ALL", np.ones(len(plays), bool), np.ones(len(targets), bool))] + [
        (cov, plays["coverage"].eq(cov).to_numpy(), targets["coverage"].eq(cov).to_numpy()) for cov in ("MAN", "ZONE")]:
        rows = []
        for label in SEP_LABELS:
            p = plays.loc[mask_plays & plays["sep_bin"].eq(label)]
            t = targets.loc[mask_targets & targets["sep_bin"].eq(label)]
            row = {"separation_bin": label, "routes": len(p), "targets": len(t)}
            if len(p) >= MIN_CELL:
                row["target_rate"] = float(p["targeted"].mean())
                row["target_rate_ci"] = bootstrap_mean(p["targeted"].to_numpy(), p["game_id"].to_numpy(), rng)
            if len(t) >= MIN_CELL:
                for name, col in (("completion", "completed"), ("epa_per_target", "expected_points_added"), ("cpoe", "cpoe")):
                    vals = t[col].dropna()
                    row[name] = float(vals.mean())
                    row[f"{name}_ci"] = bootstrap_mean(vals.to_numpy(), t.loc[vals.index, "game_id"].to_numpy(), rng)
                row["mean_pass_length"] = float(t["pass_length"].mean())
            rows.append(row)
        out[cov_label] = rows
    return out


def curve_reliability(targets):
    """Odd vs even week completion-by-bin curves, overall and within depth class."""
    out = {}
    for label, frame in [("all_targets", targets)] + [(f"depth_{d}", targets.loc[targets["depth_bin"].eq(d)]) for d in DEPTH_LABELS]:
        if frame.empty or frame["half"].nunique() < 2:
            continue
        table = frame.groupby(["sep_bin", "half"])["completed"].agg(["mean", "size"]).unstack("half").dropna()
        if table.empty or ("size", "odd") not in table or ("size", "even") not in table:
            continue
        table = table.loc[(table[("size", "odd")] >= MIN_CELL) & (table[("size", "even")] >= MIN_CELL)]
        if len(table) >= 3:
            r = float(np.corrcoef(table[("mean", "odd")], table[("mean", "even")])[0, 1])
            out[label] = {"bins": len(table), "odd_even_correlation": r,
                          "max_abs_gap_between_halves": float((table[("mean", "odd")] - table[("mean", "even")]).abs().max()),
                          "curve_odd": table[("mean", "odd")].round(3).to_dict(), "curve_even": table[("mean", "even")].round(3).to_dict()}
    by_season = targets.groupby(["season", "sep_bin"])["completed"].mean().unstack("sep_bin")
    out["completion_by_season"] = by_season.round(3).to_dict(orient="index")
    return out


# ---------- models ----------
def hinge_features(frame):
    sep = frame["separation_at_pass_forward"].to_numpy(dtype=float)
    return np.column_stack([sep, np.maximum(sep - HINGE, 0.0)])


def make_pipeline(kind, numeric, categorical):
    prepare = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ], sparse_threshold=1.0)
    model = LogisticRegression(C=0.5, max_iter=2000) if kind == "logit" else Ridge(alpha=10.0)
    return Pipeline([("prepare", prepare), ("model", model)])


def gbdt_pipeline(numeric, categorical, monotonic):
    """Depth-bounded, monotonic GBDT with in-fold sigmoid calibration (gate-approved for Stage 2)."""
    prepare = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), categorical),
    ])
    cat_mask = [False] * len(numeric) + [True] * len(categorical)
    cst = [monotonic.get(c, 0) for c in numeric] + [0] * len(categorical)
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                           categorical_features=cat_mask, monotonic_cst=cst, random_state=SEED)
    return CalibratedClassifierCV(Pipeline([("prepare", prepare), ("model", model)]), method="sigmoid", cv=3)


def add_model_columns(frame):
    out = frame.copy()
    out["sep"] = out["separation_at_pass_forward"].astype(float)
    out["sep_hinge"] = np.maximum(out["sep"] - HINGE, 0.0)
    out["down"] = out["down"].astype(float).fillna(1.0)
    out["yards_to_go"] = out["yards_to_go"].astype(float).fillna(10.0)
    out["pass_length_f"] = out["pass_length"].astype(float).fillna(out["pass_length"].astype(float).median())
    out["season_label"] = out["season"].astype(str)
    return out


def grouped_oof(frame, kind, numeric, categorical, target):
    y = frame[target].to_numpy()
    out = np.zeros(len(frame))
    for tr, te in GroupKFold(n_splits=5).split(frame, groups=frame["game_id"].to_numpy()):
        model = make_pipeline(kind, numeric, categorical).fit(frame.iloc[tr], y[tr])
        out[te] = model.predict_proba(frame.iloc[te])[:, 1] if kind == "logit" else model.predict(frame.iloc[te])
    return out


def stage_models(plays, targets):
    """Out-of-fold (by game) value of separation for targeting and for outcomes, with QB control."""
    plays, targets = add_model_columns(plays), add_model_columns(targets)
    base_cat = ["route_ran", "coverage", "season_label", "nfl_position"]
    out = {}
    # Stage 1: P(target)
    y = plays["targeted"].to_numpy()
    p_without = grouped_oof(plays, "logit", ["down", "yards_to_go"], base_cat, "targeted")
    p_with = grouped_oof(plays, "logit", ["down", "yards_to_go", "sep", "sep_hinge"], base_cat, "targeted")
    out["target_model"] = {"routes": len(plays), "auc_without_separation": float(roc_auc_score(y, p_without)),
                           "auc_with_separation": float(roc_auc_score(y, p_with))}
    # Stage 2: completion, EPA, CPOE given target
    ctx_num = ["down", "yards_to_go", "pass_length_f", "pressure"]
    ctx_cat = base_cat + ["qb"]
    yc = targets["completed"].to_numpy()
    c_without = grouped_oof(targets, "logit", ctx_num, ctx_cat, "completed")
    c_with = grouped_oof(targets, "logit", ctx_num + ["sep", "sep_hinge"], ctx_cat, "completed")
    out["completion_model"] = {"targets": len(targets), "auc_context_depth_qb": float(roc_auc_score(yc, c_without)),
                               "auc_plus_separation": float(roc_auc_score(yc, c_with))}
    ye = targets["expected_points_added"].to_numpy()
    e_without = grouped_oof(targets, "ridge", ctx_num, ctx_cat, "expected_points_added")
    e_with = grouped_oof(targets, "ridge", ctx_num + ["sep", "sep_hinge"], ctx_cat, "expected_points_added")
    out["epa_model"] = {"rmse_context_depth_qb": float(np.sqrt(np.mean((ye - e_without) ** 2))),
                        "rmse_plus_separation": float(np.sqrt(np.mean((ye - e_with) ** 2)))}
    # Partial effect of separation: refit on all targets, predict on a grid holding context at typical values per depth class
    full = make_pipeline("logit", ctx_num + ["sep", "sep_hinge"], ctx_cat).fit(targets, yc)
    full_epa = make_pipeline("ridge", ctx_num + ["sep", "sep_hinge"], ctx_cat).fit(targets, ye)
    grid_rows = []
    for depth in DEPTH_LABELS:
        subset = targets.loc[targets["depth_bin"].eq(depth)]
        if len(subset) < 100:
            continue
        template = subset.sample(n=min(400, len(subset)), random_state=SEED).copy()
        for sep in (1.0, 2.0, 3.0, 4.0, 5.0, 7.0):
            template["sep"], template["sep_hinge"] = sep, max(sep - HINGE, 0.0)
            grid_rows.append({"depth": depth, "separation": sep, "targets_in_depth": len(subset),
                              "completion_prob": float(full.predict_proba(template)[:, 1].mean()),
                              "epa_per_target": float(full_epa.predict(template).mean())})
    out["partial_effect_by_depth"] = grid_rows
    # Gate-approved calibrated monotonic GBDT (see model_gate_comparison.py): same grid, preferred by the card.
    targets["qb_code"] = targets["qb"].astype(str)
    gb = gbdt_pipeline(ctx_num + ["sep"], base_cat + ["qb_code"], {"sep": 1}).fit(targets, yc)
    gb_rows = []
    for depth in DEPTH_LABELS:
        subset = targets.loc[targets["depth_bin"].eq(depth)]
        if len(subset) < 100:
            continue
        template = subset.sample(n=min(400, len(subset)), random_state=SEED).copy()
        for sep in (1.0, 2.0, 3.0, 4.0, 5.0, 7.0):
            template["sep"] = sep
            gb_rows.append({"depth": depth, "separation": sep, "completion_prob": float(gb.predict_proba(template)[:, 1].mean())})
    out["partial_effect_by_depth_gbdt"] = gb_rows
    out["stage2_model_in_card"] = "calibrated monotonic GBDT (promoted after model_gate_comparison.py); logistic retained for comparison"
    cp = targets[["cpoe", "sep"]].dropna()
    slope, intercept, r, p, se = stats.linregress(cp["sep"], cp["cpoe"])
    out["cpoe_vs_separation"] = {"targets": len(cp), "slope_points_per_yard": float(slope), "se": float(se), "r": float(r)}
    return out


# ---------- bridge: route-pair effects -> outcomes ----------
def bridge_test(plays, targets, cells_path, rng):
    cells = pd.read_csv(cells_path)
    rep = cells.loc[cells["replicated"]]
    pos = set(zip(rep.loc[rep["gamma_mean"] > 0, "route_ran"], rep.loc[rep["gamma_mean"] > 0, "partner_route"]))
    neg = set(zip(rep.loc[rep["gamma_mean"] < 0, "route_ran"], rep.loc[rep["gamma_mean"] < 0, "partner_route"]))
    two = plays.loc[plays.groupby(PLAY_KEY)["nfl_id"].transform("size").eq(2)].copy()
    partner = two[[*PLAY_KEY, "nfl_id", "route_ran"]].rename(columns={"nfl_id": "partner_id", "route_ran": "partner_route"})
    two = two.merge(partner, on=PLAY_KEY).loc[lambda d: d["nfl_id"].ne(d["partner_id"])]
    key = list(zip(two["route_ran"], two["partner_route"]))
    two["cell_sign"] = ["positive" if k in pos else "negative" if k in neg else "other" for k in key]
    two = two.loc[two["cell_sign"].ne("other")]
    t = two.merge(targets[[*PLAY_KEY, "nfl_id", "completed"]], on=[*PLAY_KEY, "nfl_id"])
    out = {"focal_rows_in_replicated_cells": len(two), "targeted_focal_rows": len(t), "by_sign": {}}
    for sign in ("positive", "negative"):
        a, b = two.loc[two["cell_sign"].eq(sign)], t.loc[t["cell_sign"].eq(sign)]
        out["by_sign"][sign] = {"routes": len(a), "targets": len(b), "separation": float(a["separation_at_pass_forward"].mean()),
                                "target_rate": float(a["targeted"].mean()), "completion": float(b["completed"].mean()) if len(b) else None,
                                "epa_per_target": float(b["expected_points_added"].mean()) if len(b) else None,
                                "cpoe": float(b["cpoe"].mean()) if b["cpoe"].notna().any() else None}
    def diff_ci(frame_a, frame_b, col):
        va, vb = frame_a[col].dropna(), frame_b[col].dropna()
        ga, gb = frame_a.loc[va.index, "game_id"].to_numpy(), frame_b.loc[vb.index, "game_id"].to_numpy()
        fa = pd.DataFrame({"g": ga, "v": va.to_numpy()}).groupby("g")["v"].agg(["sum", "size"])
        fb = pd.DataFrame({"g": gb, "v": vb.to_numpy()}).groupby("g")["v"].agg(["sum", "size"])
        draws = []
        for _ in range(N_BOOT):
            sa, sb = fa.iloc[rng.integers(0, len(fa), len(fa))], fb.iloc[rng.integers(0, len(fb), len(fb))]
            draws.append(sa["sum"].sum() / sa["size"].sum() - sb["sum"].sum() / sb["size"].sum())
        return {"difference": float(va.mean() - vb.mean()), "game_bootstrap_95_percent_interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
    pa, na = two.loc[two["cell_sign"].eq("positive")], two.loc[two["cell_sign"].eq("negative")]
    pt, nt = t.loc[t["cell_sign"].eq("positive")], t.loc[t["cell_sign"].eq("negative")]
    out["positive_minus_negative"] = {"separation": diff_ci(pa, na, "separation_at_pass_forward"), "target_rate": diff_ci(pa, na, "targeted"),
                                      "completion": diff_ci(pt, nt, "completed"), "epa_per_target": diff_ci(pt, nt, "expected_points_added"),
                                      "cpoe": diff_ci(pt, nt, "cpoe")}
    out["note"] = ("Raw contrasts; cells differ in route mix and depth, so compare with the separation contrast and the "
                   "completion-per-yard slope rather than reading them as causal.")
    return out


def evaluate(data_dir, nflverse_dir, cells_path, output_dir):
    rng = np.random.default_rng(SEED)
    plays = load_route_plays(data_dir, nflverse_dir)
    targets = targets_frame(plays)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(plays)} route plays, {len(targets)} targets", flush=True)
    report = {
        "description": ("Separation at release -> targeting and outcomes, conditional on route, coverage, depth, situation and QB. "
                        "Stage 2 is conditional on the QB's decision to target; observational throughout."),
        "sample": {"route_plays": len(plays), "targets": len(targets), "receivers": int(plays["nfl_id"].nunique()),
                   "targets_with_cpoe": int(targets["cpoe"].notna().sum()), "targets_with_time_to_throw": int(targets["time_to_throw"].notna().sum())},
        "bins": {"separation": SEP_LABELS, "depth": DEPTH_LABELS},
        "curves": bin_curves(plays, targets, rng),
        "route_depth_class": targets.groupby("route_ran")["pass_length"].median().apply(
            lambda d: DEPTH_LABELS[int(np.digitize(d, DEPTH_BINS[1:-1]))]).to_dict(),
        "route_median_pass_length": targets.groupby("route_ran")["pass_length"].median().round(1).to_dict(),
        "curve_reliability": curve_reliability(targets),
    }
    print("models", flush=True)
    report["models"] = stage_models(plays, targets)
    print("bridge", flush=True)
    report["bridge_route_pairs_to_outcomes"] = bridge_test(plays, targets, cells_path, rng)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--nflverse-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=Path("optionality-output/route_cells.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outcome-context-output"))
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.nflverse_dir, args.cells, args.output_dir)
    print(json.dumps({k: report[k] for k in ("sample", "models", "bridge_route_pairs_to_outcomes")}, indent=2))


if __name__ == "__main__":
    main()
