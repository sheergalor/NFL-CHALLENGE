"""Corrected pair study: is pair 'synergy' a stable, measurable quantity?

For each pair of cohort players who share plays, the pair effect is the pair's
mean standardised player-specific outcome on shared plays minus what each
player does on plays without the partner. If synergy is real and stable the
odd-week and even-week pair effects should correlate across pairs. Trait
differences and products are then compared with the pair effects.

Also re-tests the lineup/set-model question with a player-specific outcome:
do measured teammates' traits help predict a receiver's separation beyond the
receiver's own traits, using ridge and a tree ensemble under grouped CV?
"""

import argparse
import json
from itertools import combinations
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

from fixed_traits import ALL_TRAITS, build_traits, check_validity
from player_outcome_study import load_player_plays, rmse
from receiver_pair_audit import PLAY_KEY, assert_unique, read_columns


SEED = 2027
PAIR_TYPES = [("WR", "WR"), ("WR", "TE"), ("G", "T"), ("T", "TE"), ("G", "TE")]
MIN_SHARED = 30
MIN_APART = 30
MIN_HALF = 15
SYNERGY_TRAITS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight", "forty"]
RECEIVERS = ("WR", "TE")
LINEMEN = ("G", "T", "C")


def standardized_outcomes(plays, traits):
    """One row per cohort player-play with a 'better is higher' z-scored outcome."""
    rows = plays.merge(traits[["nfl_id", "nfl_position"]], on="nfl_id", validate="many_to_one")
    receivers = rows.loc[rows["nfl_position"].isin(RECEIVERS) & rows["separation_at_pass_forward"].notna()].copy()
    receivers["raw"] = receivers["separation_at_pass_forward"]
    linemen = rows.loc[rows["nfl_position"].isin(LINEMEN) & rows["pressure_allowed"].notna()].copy()
    linemen["raw"] = -linemen["pressure_allowed"]
    scored = pd.concat([receivers, linemen], ignore_index=True)
    grouped = scored.groupby(["nfl_position", "season"])["raw"]
    scored["z"] = (scored["raw"] - grouped.transform("mean")) / grouped.transform("std")
    return scored[[*PLAY_KEY, "nfl_id", "nfl_position", "season", "week", "z"]]


def find_pairs(plays, traits, role_a, role_b):
    """Plays with exactly one cohort player in each role (two for same-role pairs)."""
    rows = plays.merge(traits[["nfl_id", "nfl_position"]], on="nfl_id", validate="many_to_one")
    rows = rows.loc[rows["nfl_position"].isin([role_a, role_b]), [*PLAY_KEY, "season", "week", "nfl_id", "nfl_position"]]
    pairs = []
    for key, group in rows.groupby(PLAY_KEY + ["season", "week"], sort=False):
        if role_a == role_b:
            if len(group) != 2:
                continue
            a, b = sorted(group["nfl_id"])
        else:
            first = group.loc[group["nfl_position"].eq(role_a), "nfl_id"]
            second = group.loc[group["nfl_position"].eq(role_b), "nfl_id"]
            if len(first) != 1 or len(second) != 1:
                continue
            a, b = first.iloc[0], second.iloc[0]
        pairs.append({"game_id": key[0], "play_id": key[1], "season": key[2], "week": key[3], "player_a": a, "player_b": b})
    return pd.DataFrame(pairs)


def pair_effects(pair_plays, scored):
    """Per pair-season: shared-play mean z minus mean of each player's apart-play z."""
    if pair_plays.empty:
        return pd.DataFrame()
    scored_keys = scored.set_index([*PLAY_KEY, "nfl_id"])["z"]
    by_player_season = {k: g for k, g in scored.groupby(["nfl_id", "season"])}
    records = []
    for (season, a, b), group in pair_plays.groupby(["season", "player_a", "player_b"]):
        shared = set(zip(group["game_id"], group["play_id"]))
        values = {}
        for half_name, week_filter in [("all", None), ("odd", 1), ("even", 0)]:
            observed, expected = [], []
            for player in (a, b):
                own = by_player_season.get((player, season))
                if own is None:
                    break
                if week_filter is not None:
                    own = own.loc[own["week"] % 2 == week_filter]
                in_shared = own.apply(lambda r: (r["game_id"], r["play_id"]) in shared, axis=1) if len(own) else pd.Series(dtype=bool)
                together, apart = own.loc[in_shared, "z"], own.loc[~in_shared, "z"]
                minimum = MIN_SHARED if half_name == "all" else MIN_HALF
                if len(together) < minimum or len(apart) < (MIN_APART if half_name == "all" else MIN_HALF):
                    break
                observed.append(together.mean())
                expected.append(apart.mean())
            else:
                values[half_name] = {
                    "effect": float(np.mean(observed) - np.mean(expected)),
                    "shared_plays": int(len(together)),
                }
        if "all" in values:
            records.append({
                "season": season, "player_a": a, "player_b": b,
                "effect": values["all"]["effect"], "shared_plays_with_outcome": values["all"]["shared_plays"],
                "effect_odd": values.get("odd", {}).get("effect"), "effect_even": values.get("even", {}).get("effect"),
            })
    return pd.DataFrame(records)


def reliability(effects):
    halves = effects[["effect_odd", "effect_even"]].dropna()
    if len(halves) < 8:
        return {"pair_seasons_with_both_halves": len(halves), "odd_even_correlation": None}
    r, p = stats.pearsonr(halves["effect_odd"], halves["effect_even"])
    return {"pair_seasons_with_both_halves": len(halves), "odd_even_correlation": float(r), "p_value": float(p)}


def trait_associations(effects, traits):
    lookup = traits.set_index("nfl_id")
    out = {}
    for trait in SYNERGY_TRAITS:
        a = lookup[trait].reindex(effects["player_a"]).to_numpy()
        b = lookup[trait].reindex(effects["player_b"]).to_numpy()
        for name, value in [("abs_difference", np.abs(a - b)), ("mean", (a + b) / 2)]:
            mask = ~np.isnan(value)
            if mask.sum() >= 10:
                r, p = stats.spearmanr(effects["effect"].to_numpy()[mask], value[mask])
                out[f"{trait}_{name}"] = {"pairs": int(mask.sum()), "spearman": float(r), "p_value": float(p)}
    return out


def qb_receiver_effects(data_dir, nflverse_dir, plays, traits):
    """QB-WR pairs via nflverse: completion rate with this QB versus the WR's other QBs."""
    crosswalk = read_columns(nflverse_dir / "players.csv", ["nfl_id", "gsis_id"], dtype="string").dropna().drop_duplicates()
    crosswalk = crosswalk.loc[crosswalk["nfl_id"].isin(traits["nfl_id"])]
    assert_unique(crosswalk, ["nfl_id"], "crosswalk")
    targets = read_columns(
        data_dir / "player_play.csv", [*PLAY_KEY, "nfl_id", "target", "pass_result"],
        dtype={c: "string" for c in [*PLAY_KEY, "nfl_id", "pass_result"]},
    )
    targets = targets.loc[targets["target"].astype(str).isin(["True", "1", "1.0"]) & targets["pass_result"].notna()]
    targets = targets.merge(plays[[*PLAY_KEY, "nfl_id", "season", "week"]], on=[*PLAY_KEY, "nfl_id"], validate="one_to_one")
    targets = targets.merge(traits.loc[traits["nfl_position"].eq("WR"), ["nfl_id"]], on="nfl_id")
    targets["completed"] = targets["pass_result"].eq("C").astype(float)
    frames = []
    for year in (2023, 2024, 2025):
        frame = pd.read_parquet(nflverse_dir / f"participation_{year}.parquet",
                                columns=["old_game_id", "play_id", "offense_players", "offense_positions"])
        frame["game_id"] = frame["old_game_id"].astype("string")
        frame["play_id"] = frame["play_id"].astype("Int64").astype("string")
        frames.append(frame.drop(columns="old_game_id"))
    participation = pd.concat(frames, ignore_index=True)
    joined = targets.merge(participation, on=PLAY_KEY, how="inner", validate="many_to_one")
    joined = joined.merge(crosswalk, on="nfl_id", validate="many_to_one")
    qbs = []
    for players, positions, wr in zip(joined["offense_players"], joined["offense_positions"], joined["gsis_id"]):
        if not isinstance(players, str) or not isinstance(positions, str):
            qbs.append(None)
            continue
        players, positions = players.split(";"), positions.split(";")
        found = [p for p, pos in zip(players, positions) if pos == "QB"] if len(players) == len(positions) else []
        qbs.append(found[0] if len(found) == 1 and wr in players else None)
    joined["qb"] = qbs
    joined = joined.dropna(subset=["qb"])
    records = []
    for season, season_rows in joined.groupby("season"):
        grand_mean = season_rows["completed"].mean()
        for (wr, qb), group in season_rows.groupby(["nfl_id", "qb"]):
            if len(group) < MIN_HALF:
                continue
            wr_apart = season_rows.loc[season_rows["nfl_id"].eq(wr) & season_rows["qb"].ne(qb)]
            qb_apart = season_rows.loc[season_rows["qb"].eq(qb) & season_rows["nfl_id"].ne(wr)]
            if len(wr_apart) < MIN_HALF:
                continue
            record = {"season": season, "player_a": qb, "player_b": wr, "shared_plays_with_outcome": int(len(group)),
                      "effect": float(group["completed"].mean() - wr_apart["completed"].mean())}
            # Two-way version also removes the QB's rate to other cohort receivers, so a
            # starter-versus-backup quality gap is not mistaken for chemistry.
            two_way_ok = len(qb_apart) >= MIN_HALF
            record["effect_two_way"] = float(
                group["completed"].mean() - wr_apart["completed"].mean() - qb_apart["completed"].mean() + grand_mean
            ) if two_way_ok else None
            for name, parity in [("odd", 1), ("even", 0)]:
                w, wo, qo = (frame.loc[frame["week"] % 2 == parity] for frame in (group, wr_apart, qb_apart))
                record[f"effect_{name}"] = float(w["completed"].mean() - wo["completed"].mean()) if min(len(w), len(wo)) >= 8 else None
                record[f"effect_two_way_{name}"] = float(
                    w["completed"].mean() - wo["completed"].mean() - qo["completed"].mean() + grand_mean
                ) if two_way_ok and min(len(w), len(wo), len(qo)) >= 8 else None
            records.append(record)
    return pd.DataFrame(records), {"targets_joined": len(joined), "wr_seasons_with_multiple_qbs": int(
        joined.groupby(["season", "nfl_id"])["qb"].nunique().ge(2).sum())}


def two_way_reliability(effects):
    if "effect_two_way" not in effects:
        return None
    subset = effects.dropna(subset=["effect_two_way"])
    halves = subset[["effect_two_way_odd", "effect_two_way_even"]].dropna()
    result = {"pair_seasons_with_qb_baseline": len(subset), "pair_seasons_with_both_halves": len(halves)}
    if len(halves) >= 5:
        r, p = stats.pearsonr(halves["effect_two_way_odd"], halves["effect_two_way_even"])
        one_way = subset.loc[halves.index, ["effect_odd", "effect_even"]].dropna()
        result.update({"odd_even_correlation": float(r), "p_value": float(p),
                       "same_pairs_one_way_correlation": float(stats.pearsonr(one_way["effect_odd"], one_way["effect_even"])[0]) if len(one_way) >= 5 else None})
    return result


def teammate_context_rows(plays, traits):
    """Receiver route plays with own traits and the measured teammates on the field."""
    rows = plays.merge(traits, on="nfl_id", validate="many_to_one")
    on_field = rows.groupby(PLAY_KEY)
    receivers = rows.loc[rows["nfl_position"].isin(RECEIVERS) & rows["separation_at_pass_forward"].notna()].copy()
    speed = rows.set_index([*PLAY_KEY, "nfl_id"])["dash_max_speed"]
    teammates_speed, teammates_n, linemen_n = [], [], []
    for key, row in zip(zip(receivers["game_id"], receivers["play_id"]), receivers.itertuples(index=False)):
        group = on_field.get_group(key)
        others = group.loc[group["nfl_id"].ne(row.nfl_id)]
        other_receivers = others.loc[others["nfl_position"].isin(RECEIVERS)]
        teammates_n.append(len(other_receivers))
        teammates_speed.append(other_receivers["dash_max_speed"].mean() if len(other_receivers) else np.nan)
        linemen_n.append(int(others["nfl_position"].isin(LINEMEN).sum()))
    receivers["other_cohort_receivers"] = teammates_n
    receivers["other_receivers_dash_speed"] = teammates_speed
    receivers["cohort_linemen"] = linemen_n
    receivers["slot"] = receivers["lined_up_position"].eq("SLOT_WR").astype(float)
    receivers["season_label"] = receivers["season"].astype(str)
    return receivers


OWN_FEATURES = ["slot", *ALL_TRAITS]
TEAMMATE_FEATURES = ["other_cohort_receivers", "other_receivers_dash_speed", "cohort_linemen"]


def context_model(kind, numeric):
    prepare = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["nfl_position", "season_label"]),
    ])
    if kind == "ridge":
        return Pipeline([("prepare", prepare), ("model", Ridge(alpha=10.0))])
    return Pipeline([("prepare", prepare), ("model", ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=50, random_state=SEED, n_jobs=2))])


def teammate_models(rows):
    target = rows["separation_at_pass_forward"].to_numpy()
    groups = rows["game_id"].to_numpy()
    results, predictions = {}, {}
    for kind in ("ridge", "trees"):
        for label, numeric in [("own_traits", OWN_FEATURES), ("own_plus_teammates", OWN_FEATURES + TEAMMATE_FEATURES)]:
            out = np.zeros(len(rows))
            for train_idx, test_idx in GroupKFold(n_splits=5).split(rows, groups=groups):
                model = context_model(kind, numeric).fit(rows.iloc[train_idx], target[train_idx])
                out[test_idx] = model.predict(rows.iloc[test_idx])
            predictions[f"{kind}_{label}"] = out
            results[f"{kind}_{label}"] = {"rmse": rmse(target, out)}
    results["predict_mean_rmse"] = float(np.std(target))
    for kind in ("ridge", "trees"):
        base, cand = predictions[f"{kind}_own_traits"], predictions[f"{kind}_own_plus_teammates"]
        results[f"{kind}_teammate_improvement"] = {
            "rmse_improvement": rmse(target, base) - rmse(target, cand),
            "game_bootstrap_95_percent_interval": game_bootstrap(target, base, cand, groups),
        }
    return results


def game_bootstrap(actual, base, cand, groups, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    sq = pd.DataFrame({"g": groups, "b": np.square(actual - base), "c": np.square(actual - cand)}).groupby("g").agg(
        b=("b", "sum"), c=("c", "sum"), n=("b", "size"))
    draws = []
    for _ in range(n):
        s = sq.iloc[rng.integers(0, len(sq), len(sq))]
        draws.append(np.sqrt(s["b"].sum() / s["n"].sum()) - np.sqrt(s["c"].sum() / s["n"].sum()))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def evaluate(data_dir, nflverse_dir, output_dir):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    plays = load_player_plays(data_dir)
    scored = standardized_outcomes(plays, traits)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "description": (
            "Corrected pair design: pair effect = shared-play mean standardised player outcome minus "
            "apart-play means; odd/even-week reliability tests whether pair effects are stable. "
            "Observational; apart-play baselines are not randomised."
        ),
        "thresholds": {"min_shared_plays": MIN_SHARED, "min_apart_plays": MIN_APART, "min_per_half": MIN_HALF},
        "pairs": {},
    }
    all_effects = []
    for role_a, role_b in PAIR_TYPES:
        name = f"{role_a}-{role_b}"
        print(f"Pairs {name}", flush=True)
        pair_plays = find_pairs(plays, traits, role_a, role_b)
        effects = pair_effects(pair_plays, scored)
        entry = {"candidate_plays": len(pair_plays), "pair_seasons_evaluated": len(effects)}
        if len(effects):
            effects["pair_type"] = name
            all_effects.append(effects)
            entry.update({
                "effect_sd": float(effects["effect"].std()), "effect_mean": float(effects["effect"].mean()),
                "reliability": reliability(effects), "trait_associations": trait_associations(effects, traits),
            })
        report["pairs"][name] = entry
    print("Pairs QB-WR", flush=True)
    qb_effects, qb_counts = qb_receiver_effects(data_dir, nflverse_dir, plays, traits)
    report["pairs"]["QB-WR"] = {**qb_counts, "pair_seasons_evaluated": len(qb_effects),
                                "outcome": "completion rate on targets, difference from WR's other QBs"}
    if len(qb_effects):
        qb_effects["pair_type"] = "QB-WR"
        all_effects.append(qb_effects)
        report["pairs"]["QB-WR"].update({
            "effect_sd": float(qb_effects["effect"].std()), "reliability_wr_baseline_only": reliability(qb_effects),
            "reliability_two_way": two_way_reliability(qb_effects),
            "caveat": "A receiver's other QBs are often backups; the one-way effect mixes QB quality with chemistry.",
        })
    if all_effects:
        combined = pd.concat(all_effects, ignore_index=True)
        combined.to_csv(output_dir / "pair_effects.csv", index=False)
        cohort = combined.loc[combined["pair_type"].ne("QB-WR")]
        report["pooled_cohort_pairs"] = {"pair_seasons": len(cohort), "reliability": reliability(cohort)}
    print("Teammate context models", flush=True)
    rows = teammate_context_rows(plays, traits)
    report["teammate_context"] = {
        "route_plays": len(rows), "receivers": int(rows["nfl_id"].nunique()),
        "plays_with_other_cohort_receiver": int(rows["other_cohort_receivers"].gt(0).sum()),
        "outcome": "separation_at_pass_forward", "grouped_cv": "5-fold by game",
        **teammate_models(rows),
    }
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--nflverse-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.nflverse_dir, args.output_dir)
    print(json.dumps({k: report[k] for k in ("pairs", "pooled_cohort_pairs", "teammate_context") if k in report}, indent=2))


if __name__ == "__main__":
    main()
