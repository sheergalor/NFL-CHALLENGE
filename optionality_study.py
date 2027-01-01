"""Do player parameters modulate replicated route x route synergy, and who unlocks the most of it?

1. Replicated cells: own-route x partner-route interactions (both marginals removed)
   estimated on odd and even weeks; a cell replicates when the halves agree in sign
   and are large enough. Each play receives the cell effect from the *other* half
   (cross-fitted), so a play never sees an estimate that used its own outcome.
2. Modulation: residual separation ~ gamma + gamma x own traits + gamma x partner
   traits, with game-cluster bootstrap intervals and a grouped-CV prediction check.
3. Optionality: per receiver, the replicated positive combinations he can access
   through his observed route repertoire, and (if modulation is non-null) through
   his trait-predicted effect sizes; both are related back to Combine parameters.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

from fixed_traits import build_traits, check_validity
from pair_synergy_study import game_bootstrap
from player_outcome_study import rmse
from receiver_pair_audit import PLAY_KEY, read_columns
from route_combination_study import (
    MIN_CELL, OUTCOME, load_focal_rows, out_of_fold, remove_marginals,
)


SEED = 2027
OWN_PARAMETERS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight", "three_cone", "short_shuttle", "slot_share"]
PARTNER_PARAMETERS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight"]
REPLICATION_MIN_EFFECT = 0.15
REPERTOIRE_SHARE = 0.05
REPERTOIRE_MIN_PLAYS = 10
N_BOOTSTRAP = 2000


def cell_effects_by_half(rows, residual):
    """Interaction (marginals removed) per own x partner route cell, separately by half."""
    frame = rows.assign(residual=residual)
    cells = frame.groupby(["route_ran", "partner_route", "half"])["residual"].agg(["mean", "size"]).unstack("half")
    cells.columns = [f"{stat}_{half}" for stat, half in cells.columns]
    cells = cells.dropna()
    cells = cells.loc[cells["size_odd"].ge(MIN_CELL) & cells["size_even"].ge(MIN_CELL)].copy()
    cells["plays"] = cells["size_odd"] + cells["size_even"]
    odd = remove_marginals(cells.reset_index(), "mean_odd").rename("gamma_odd")
    even = remove_marginals(cells.reset_index(), "mean_even").rename("gamma_even")
    out = pd.concat([odd, even], axis=1).dropna()
    out["gamma_mean"] = (out["gamma_odd"] + out["gamma_even"]) / 2
    out["replicated"] = (np.sign(out["gamma_odd"]) == np.sign(out["gamma_even"])) & out["gamma_mean"].abs().ge(REPLICATION_MIN_EFFECT)
    return out.join(cells[["plays"]]).reset_index()


def attach_crossfit_gamma(rows, cells):
    """Each play gets the cell effect estimated on the other half of the season."""
    key = rows["route_ran"].astype(str) + "|" + rows["partner_route"].astype(str)
    lookup_odd = dict(zip(cells["route_ran"] + "|" + cells["partner_route"], cells["gamma_odd"]))
    lookup_even = dict(zip(cells["route_ran"] + "|" + cells["partner_route"], cells["gamma_even"]))
    replicated = set((cells.loc[cells["replicated"], "route_ran"] + "|" + cells.loc[cells["replicated"], "partner_route"]))
    gamma = np.where(rows["half"].eq("odd"), key.map(lookup_even), key.map(lookup_odd)).astype(float)
    out = rows.assign(cell=key, gamma_crossfit=gamma, in_replicated_cell=key.isin(replicated))
    return out.loc[np.isfinite(out["gamma_crossfit"])].copy()


def standardize(values, reference):
    centre, scale = np.nanmedian(reference), np.nanstd(reference)
    return (values - centre) / (scale if scale > 0 else 1.0)


def design(frame, reference, include_modulation=True):
    """Columns: gamma, gamma x z(own param), gamma x z(partner param); missing z -> 0 plus indicator."""
    columns = {"gamma": frame["gamma_crossfit"].to_numpy()}
    if include_modulation:
        for param in OWN_PARAMETERS:
            z = standardize(frame[param].to_numpy(dtype=float), reference[param].to_numpy(dtype=float))
            columns[f"gamma_x_own_{param}"] = columns["gamma"] * np.nan_to_num(z)
            if np.isnan(z).any():
                columns[f"gamma_x_own_{param}_missing"] = columns["gamma"] * np.isnan(z)
        for param in PARTNER_PARAMETERS:
            z = standardize(frame[f"partner_{param}"].to_numpy(dtype=float), reference[f"partner_{param}"].to_numpy(dtype=float))
            columns[f"gamma_x_partner_{param}"] = columns["gamma"] * np.nan_to_num(z)
            if np.isnan(z).any():
                columns[f"gamma_x_partner_{param}_missing"] = columns["gamma"] * np.isnan(z)
    matrix = pd.DataFrame(columns, index=frame.index)
    matrix.insert(0, "intercept", 1.0)
    return matrix


def ols(matrix, target, ridge=1e-6):
    x = matrix.to_numpy(dtype=float)
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ target)


def modulation_regression(frame):
    target = frame["residual"].to_numpy()
    matrix = design(frame, frame)
    coefficients = ols(matrix, target)
    rng = np.random.default_rng(SEED)
    games = frame["game_id"].to_numpy()
    unique_games = np.unique(games)
    index_by_game = {g: np.flatnonzero(games == g) for g in unique_games}
    draws = []
    for _ in range(N_BOOTSTRAP):
        sampled = rng.choice(unique_games, size=len(unique_games), replace=True)
        idx = np.concatenate([index_by_game[g] for g in sampled])
        draws.append(ols(matrix.iloc[idx], target[idx]))
    draws = np.asarray(draws)
    lower, upper = np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
    return {
        name: {"estimate": float(est), "game_bootstrap_95_percent_interval": [float(lo), float(hi)],
               "excludes_zero": bool(lo > 0 or hi < 0)}
        for name, est, lo, hi in zip(matrix.columns, coefficients, lower, upper)
    }


def modulation_prediction_check(frame):
    """Grouped CV by game: does gamma x parameters predict residuals better than gamma alone?"""
    target = frame["residual"].to_numpy()
    groups = frame["game_id"].to_numpy()
    base, full = np.zeros(len(frame)), np.zeros(len(frame))
    for train_idx, test_idx in GroupKFold(n_splits=5).split(frame, groups=groups):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        for include, store in ((False, base), (True, full)):
            coef = ols(design(train, train, include), target[train_idx], ridge=1.0)
            store[test_idx] = design(test, train, include).to_numpy(dtype=float) @ coef
    zero = np.zeros(len(frame))
    return {
        "rmse_no_cell_effect": rmse(target, zero),
        "rmse_gamma_only": rmse(target, base),
        "rmse_gamma_plus_modulation": rmse(target, full),
        "gamma_only_vs_nothing": {"rmse_improvement": rmse(target, zero) - rmse(target, base),
                                   "game_bootstrap_95_percent_interval": game_bootstrap(target, zero, base, groups)},
        "modulation_vs_gamma_only": {"rmse_improvement": rmse(target, base) - rmse(target, full),
                                      "game_bootstrap_95_percent_interval": game_bootstrap(target, base, full, groups)},
    }


def shuffle_parameters(frame, seed=SEED):
    """Permute own and partner parameters across plays; gamma stays attached to the play."""
    rng = np.random.default_rng(seed)
    out = frame.copy()
    own = OWN_PARAMETERS
    partner = [f"partner_{p}" for p in PARTNER_PARAMETERS]
    perm = rng.permutation(len(out))
    out[own] = out[own].to_numpy()[perm]
    out[partner] = out[partner].to_numpy()[rng.permutation(len(out))]
    return out


def route_repertoire(data_dir, traits):
    plays = read_columns(data_dir / "player_play.csv", [*PLAY_KEY, "nfl_id", "team_abbr", "possession_team", "route_ran", "lined_up_position"],
                         dtype="string")
    games = read_columns(data_dir / "games.csv", ["game_id", "season_type", "week"], dtype={"game_id": "string", "season_type": "string"})
    plays = plays.merge(games, on="game_id").loc[lambda d: d["season_type"].eq("REG") & d["team_abbr"].eq(d["possession_team"]) & d["route_ran"].notna()]
    plays = plays.merge(traits[["nfl_id", "nfl_position"]], on="nfl_id").loc[lambda d: d["nfl_position"].isin(("WR", "TE"))]
    plays["half"] = np.where(plays["week"].astype(int) % 2 == 1, "odd", "even")
    totals = plays.groupby("nfl_id").size().rename("route_plays")
    usage = plays.groupby(["nfl_id", "route_ran"]).size().rename("n").reset_index().merge(totals, on="nfl_id")
    usage["share"] = usage["n"] / usage["route_plays"]
    usage["in_repertoire"] = usage["share"].ge(REPERTOIRE_SHARE) & usage["n"].ge(REPERTOIRE_MIN_PLAYS)
    repertoire = usage.loc[usage["in_repertoire"]].groupby("nfl_id")["route_ran"].apply(set)
    half_sizes = {}
    for half, part in plays.groupby("half"):
        t = part.groupby("nfl_id").size()
        u = part.groupby(["nfl_id", "route_ran"]).size().rename("n").reset_index()
        u["share"] = u["n"] / u["nfl_id"].map(t)
        half_sizes[half] = u.loc[u["share"].ge(REPERTOIRE_SHARE) & u["n"].ge(REPERTOIRE_MIN_PLAYS // 2)].groupby("nfl_id").size()
    slot = plays.groupby("nfl_id")["lined_up_position"].apply(lambda s: float(s.eq("SLOT_WR").mean())).rename("slot_share")
    return repertoire, totals, half_sizes, slot


def optionality_scores(frame, cells, repertoire, totals, half_sizes, slot, traits, coefficients):
    replicated = cells.loc[cells["replicated"]]
    positive = replicated.loc[replicated["gamma_mean"].gt(0)]
    lookup = traits.set_index("nfl_id")
    reference = frame
    records = []
    for player, routes in repertoire.items():
        if totals.get(player, 0) < 50:
            continue
        accessible = positive.loc[positive["route_ran"].isin(routes)]
        own = {p: lookup[p].get(player, np.nan) if p != "slot_share" else slot.get(player, np.nan) for p in OWN_PARAMETERS}
        modulated = 0.0
        for cell in accessible.itertuples(index=False):
            multiplier = 1.0
            for param in OWN_PARAMETERS:
                z = standardize(np.array([own[param]], dtype=float), reference[param].to_numpy(dtype=float))[0]
                beta = coefficients.get(f"gamma_x_own_{param}", {}).get("estimate", 0.0)
                multiplier += beta * (0.0 if np.isnan(z) else z)
            modulated += max(cell.gamma_mean * multiplier, 0.0)
        records.append({
            "nfl_id": player, "nfl_position": lookup["nfl_position"].get(player), "route_plays": int(totals[player]),
            "repertoire_size": len(routes), "repertoire_odd": int(half_sizes["odd"].get(player, 0)), "repertoire_even": int(half_sizes["even"].get(player, 0)),
            "accessible_replicated_positive_cells": len(accessible),
            "accessible_positive_magnitude_yards": float(accessible["gamma_mean"].sum()),
            "trait_modulated_magnitude_yards": float(modulated),
            **{p: own[p] for p in OWN_PARAMETERS},
        })
    return pd.DataFrame(records)


def optionality_correlates(scores):
    out = {}
    halves = scores[["repertoire_odd", "repertoire_even"]]
    out["repertoire_size_split_half_reliability"] = float(stats.pearsonr(halves["repertoire_odd"], halves["repertoire_even"])[0]) if len(halves) >= 10 else None
    for metric in ("repertoire_size", "accessible_replicated_positive_cells", "accessible_positive_magnitude_yards", "trait_modulated_magnitude_yards"):
        out[metric] = {"mean": float(scores[metric].mean()), "sd": float(scores[metric].std()), "parameters": {}}
        for param in OWN_PARAMETERS:
            pairs = scores[[metric, param]].dropna()
            if len(pairs) >= 15 and pairs[metric].std() > 0:
                r, p = stats.spearmanr(pairs[metric], pairs[param])
                out[metric]["parameters"][param] = {"n": len(pairs), "spearman": float(r), "p_value": float(p)}
    return out


def evaluate(data_dir, output_dir):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    rows = load_focal_rows(data_dir, traits)
    for param in ("three_cone", "short_shuttle"):
        if param not in rows:
            rows = rows.merge(traits[["nfl_id", param]], on="nfl_id", how="left")
    _, _, _, slot = route_repertoire(data_dir, traits)
    rows["slot_share"] = rows["nfl_id"].map(slot)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("baseline residuals", flush=True)
    baseline = out_of_fold(rows, "ridge", [], [])
    residual = rows[OUTCOME].to_numpy() - baseline
    cells = cell_effects_by_half(rows, residual)
    cells.to_csv(output_dir / "route_cells.csv", index=False)
    frame = attach_crossfit_gamma(rows.assign(residual=residual), cells)
    replicated_frame = frame.loc[frame["in_replicated_cell"]].copy()
    print(f"{len(cells)} cells, {int(cells['replicated'].sum())} replicated; {len(frame)} plays in cells, {len(replicated_frame)} in replicated cells", flush=True)
    report = {
        "description": (
            "Cross-fitted route x route interaction per play; tests whether own/partner parameters scale its "
            "magnitude; scores receivers by accessible replicated positive combinations. Observational."
        ),
        "cells": {"total": len(cells), "replicated": int(cells["replicated"].sum()),
                  "replication_rule": {"same_sign_both_halves": True, "min_abs_effect_yards": REPLICATION_MIN_EFFECT, "min_plays_per_half": MIN_CELL},
                  "replicated_list": cells.loc[cells["replicated"]].sort_values("gamma_mean")[
                      ["route_ran", "partner_route", "gamma_odd", "gamma_even", "gamma_mean", "plays"]].round(3).to_dict("records")},
        "plays": {"in_any_cell": len(frame), "in_replicated_cells": len(replicated_frame), "receivers": int(frame["nfl_id"].nunique())},
    }
    for label, subset in (("all_cells", frame), ("replicated_cells", replicated_frame)):
        print(f"modulation on {label}", flush=True)
        slope = ols(design(subset, subset, include_modulation=False), subset["residual"].to_numpy())
        report[f"modulation_{label}"] = {
            "gamma_slope_sanity_check": {"slope": float(slope[1]), "expected_if_cells_replicate": 1.0},
            "regression": modulation_regression(subset),
            "prediction_check": modulation_prediction_check(subset),
            "shuffle_control_prediction_check": modulation_prediction_check(shuffle_parameters(subset)),
        }
    print("optionality", flush=True)
    repertoire, totals, half_sizes, slot = route_repertoire(data_dir, traits)
    coefficients = report["modulation_replicated_cells"]["regression"]
    scores = optionality_scores(frame, cells, repertoire, totals, half_sizes, slot, traits, coefficients)
    scores.to_csv(output_dir / "optionality_scores.csv", index=False)
    report["optionality"] = {"receivers_scored": len(scores), **optionality_correlates(scores),
                             "top_10_by_accessible_magnitude": scores.sort_values("accessible_positive_magnitude_yards", ascending=False).head(10)[
                                 ["nfl_id", "nfl_position", "route_plays", "repertoire_size", "accessible_replicated_positive_cells",
                                  "accessible_positive_magnitude_yards", "trait_modulated_magnitude_yards"]].round(3).to_dict("records")}
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    summary = {k: v for k, v in report.items() if k.startswith("modulation_") or k in ("cells", "plays")}
    summary["optionality"] = {k: v for k, v in report["optionality"].items() if k != "top_10_by_accessible_magnitude"}
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
