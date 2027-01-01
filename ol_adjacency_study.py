"""Adjacent offensive-line pairs: synergy test and partner-trait test.

Adjacency comes from lateral spacing at the ball snap in game tracking. Pair
effects reuse the corrected pair method (shared adjacent pass-block snaps versus
each lineman's snaps apart from the partner). A play-level model then asks
whether the adjacent partner's Combine traits predict a lineman's pressure
allowed beyond his own identity and the situation.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fixed_traits import build_traits, check_validity
from pair_synergy_study import game_bootstrap, pair_effects, reliability, standardized_outcomes, trait_associations
from player_outcome_study import load_player_plays, rmse
from receiver_pair_audit import PLAY_KEY, read_columns


SEED = 2027
LINEMEN = ("G", "T", "C")
ADJACENT_DY = 2.4
SAME_LINE_DX = 1.5
PARTNER_TRAITS = ["dash_max_speed", "dash_speed_1s", "combine_weight", "combine_height"]
RIDGE_ALPHA = 10.0


def adjacent_pairs(snaps):
    """Pairs of cohort linemen lined up next to each other at the snap."""
    pairs = []
    multi = snaps.groupby(PLAY_KEY).filter(lambda g: len(g) >= 2)
    for (game_id, play_id), group in multi.groupby(PLAY_KEY):
        for a, b in combinations(group.itertuples(index=False), 2):
            dy, dx = abs(a.y - b.y), abs(a.x - b.x)
            if dy <= ADJACENT_DY and dx <= SAME_LINE_DX:
                first, second = sorted([a.nfl_id, b.nfl_id])
                pairs.append({"game_id": game_id, "play_id": play_id, "player_a": first, "player_b": second, "dy": dy})
    return pd.DataFrame(pairs)


def spacing_summary(snaps):
    gaps = []
    for _, group in snaps.groupby(PLAY_KEY):
        if len(group) >= 2:
            for a, b in combinations(group.itertuples(index=False), 2):
                if abs(a.x - b.x) <= SAME_LINE_DX:
                    gaps.append(abs(a.y - b.y))
    gaps = np.asarray(gaps)
    return {"lineman_pairs_on_same_line": int(len(gaps)),
            "share_adjacent": float((gaps <= ADJACENT_DY).mean()),
            "histogram_half_yard_bins": {f"{lo:.1f}": int(((gaps >= lo) & (gaps < lo + 0.5)).sum()) for lo in np.arange(0, 6, 0.5)}}


def pass_block_rows(plays, traits):
    rows = plays.merge(traits, on="nfl_id", validate="many_to_one")
    rows = rows.loc[rows["nfl_position"].isin(LINEMEN) & rows["pressure_allowed"].notna()].copy()
    rows["season_label"] = rows["season"].astype(str)
    return rows


def attach_partner(rows, pairs, traits):
    """For each lineman pass-block snap, the adjacent cohort partner (if exactly one)."""
    long = pd.concat([
        pairs.rename(columns={"player_a": "nfl_id", "player_b": "partner_id"}),
        pairs.rename(columns={"player_b": "nfl_id", "player_a": "partner_id"}),
    ])[[*PLAY_KEY, "nfl_id", "partner_id"]]
    counts = long.groupby([*PLAY_KEY, "nfl_id"]).size()
    long = long.set_index([*PLAY_KEY, "nfl_id"]).loc[counts[counts.eq(1)].index].reset_index()
    lookup = traits.set_index("nfl_id")
    out = rows.merge(long, on=[*PLAY_KEY, "nfl_id"], how="left")
    out["has_adjacent_partner"] = out["partner_id"].notna().astype(float)
    for trait in PARTNER_TRAITS:
        out[f"partner_{trait}"] = out["partner_id"].map(lookup[trait])
    out["partner_position"] = out["partner_id"].map(lookup["nfl_position"]).astype(object).where(out["partner_id"].notna(), "none")
    for column in ["nfl_id", "nfl_position", "season_label", "lined_up_position"]:
        out[column] = out[column].astype(object).where(out[column].notna(), "missing")
    return out


OWN_NUMERIC = ["pass_rushers_encountered"]
OWN_CATEGORICAL = ["nfl_id", "nfl_position", "lined_up_position", "season_label"]


def model(extra_numeric, extra_categorical):
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), OWN_NUMERIC + extra_numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), OWN_CATEGORICAL + extra_categorical),
        ], sparse_threshold=1.0)),
        ("ridge", Ridge(alpha=RIDGE_ALPHA)),
    ])


def out_of_fold(rows, extra_numeric, extra_categorical):
    target = rows["pressure_allowed"].to_numpy()
    out = np.zeros(len(rows))
    for train_idx, test_idx in GroupKFold(n_splits=5).split(rows, groups=rows["game_id"].to_numpy()):
        fitted = model(extra_numeric, extra_categorical).fit(rows.iloc[train_idx], target[train_idx])
        out[test_idx] = fitted.predict(rows.iloc[test_idx])
    return out


def partner_trait_models(rows):
    target = rows["pressure_allowed"].to_numpy()
    groups = rows["game_id"].to_numpy()
    own = out_of_fold(rows, [], [])
    with_presence = out_of_fold(rows, ["has_adjacent_partner"], ["partner_position"])
    with_traits = out_of_fold(rows, ["has_adjacent_partner", *[f"partner_{t}" for t in PARTNER_TRAITS]], ["partner_position"])
    return {
        "predict_mean_rmse": float(np.std(target)),
        "own_identity_and_situation": {"rmse": rmse(target, own)},
        "plus_adjacent_partner_presence": {"rmse": rmse(target, with_presence)},
        "plus_adjacent_partner_traits": {"rmse": rmse(target, with_traits)},
        "presence_improvement": {"rmse_improvement": rmse(target, own) - rmse(target, with_presence),
                                 "game_bootstrap_95_percent_interval": game_bootstrap(target, own, with_presence, groups)},
        "traits_improvement": {"rmse_improvement": rmse(target, with_presence) - rmse(target, with_traits),
                               "game_bootstrap_95_percent_interval": game_bootstrap(target, with_presence, with_traits, groups)},
    }


def shuffle_partner_traits(rows, seed=SEED):
    rng = np.random.default_rng(seed)
    shuffled = rows.copy()
    mask = shuffled["has_adjacent_partner"].eq(1.0).to_numpy()
    idx = np.flatnonzero(mask)
    columns = [f"partner_{t}" for t in PARTNER_TRAITS] + ["partner_position"]
    shuffled.iloc[idx, [shuffled.columns.get_loc(c) for c in columns]] = shuffled.iloc[idx[rng.permutation(len(idx))]][columns].to_numpy()
    return shuffled


def evaluate(data_dir, snap_path, output_dir):
    traits, quality = build_traits(data_dir)
    check_validity(quality)
    plays = load_player_plays(data_dir)
    snaps = read_columns(snap_path, [*PLAY_KEY, "nfl_id", "x", "y"], dtype={k: "string" for k in [*PLAY_KEY, "nfl_id"]})
    pairs = adjacent_pairs(snaps)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "description": (
            "Adjacent offensive-line pairs identified from snap positions. Synergy via the corrected pair "
            "method; partner-trait test via grouped CV by game. Observational."
        ),
        "adjacency_rule": {"max_lateral_gap_yards": ADJACENT_DY, "max_depth_gap_yards": SAME_LINE_DX},
        "spacing": spacing_summary(snaps),
        "adjacent_pair_plays": len(pairs),
    }
    print("pair effects", flush=True)
    pass_rows = pass_block_rows(plays, traits)
    scored = standardized_outcomes(plays, traits)
    scored = scored.loc[scored["nfl_position"].isin(LINEMEN)]
    pair_plays = pairs.merge(plays[[*PLAY_KEY, "season", "week"]].drop_duplicates(PLAY_KEY), on=PLAY_KEY)
    effects = pair_effects(pair_plays, scored)
    report["pair_synergy"] = {
        "adjacent_pair_seasons_any": int(pair_plays.groupby(["season", "player_a", "player_b"]).ngroups),
        "identifiable_pair_seasons": len(effects),
    }
    if len(effects):
        effects.to_csv(output_dir / "adjacent_pair_effects.csv", index=False)
        report["pair_synergy"].update({
            "effect_sd": float(effects["effect"].std()), "reliability": reliability(effects),
            "trait_associations": trait_associations(effects, traits),
            "position_mix": effects.assign(
                mix=lambda e: e["player_a"].map(traits.set_index("nfl_id")["nfl_position"]) + "-"
                + e["player_b"].map(traits.set_index("nfl_id")["nfl_position"])
            )["mix"].value_counts().to_dict(),
        })
    print("partner trait models", flush=True)
    rows = attach_partner(pass_rows, pairs, traits)
    report["partner_trait_test"] = {
        "pass_block_snaps": len(rows), "linemen": int(rows["nfl_id"].nunique()),
        "snaps_with_adjacent_cohort_partner": int(rows["has_adjacent_partner"].sum()),
        "real": partner_trait_models(rows),
        "shuffle_control": partner_trait_models(shuffle_partner_traits(rows)),
    }
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--snap-positions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.snap_positions, args.output_dir)
    print(json.dumps({k: report[k] for k in ("spacing", "adjacent_pair_plays", "pair_synergy", "partner_trait_test")}, indent=2))


if __name__ == "__main__":
    main()
