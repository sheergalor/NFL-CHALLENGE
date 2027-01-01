"""League-wide QB-receiver synergy from nflverse play-by-play.

A pair effect is the pair's mean outcome minus what an additive QB + receiver
model predicts when that model is fitted without the pair's own targets. Pairs
are only evaluated when both players have enough targets with other partners,
otherwise the interaction is not identifiable. Reliability is tested across
odd/even weeks and across consecutive seasons, the true synergy variance is
estimated by subtracting sampling noise, and a shuffle control re-runs the
pipeline with receivers permuted within each QB-season.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import Ridge

from receiver_pair_audit import read_columns


SEASONS = (2023, 2024, 2025)
OUTCOMES = {"cpoe": "completion percentage over expected (points)", "epa": "expected points added per target"}
MIN_PAIR_TARGETS = 15
MIN_OTHER_TARGETS = 15
MIN_HALF_TARGETS = 8
RIDGE_ALPHA = 1.0
SEED = 2027


def load_targets(nflverse_dir):
    frames = []
    for season in SEASONS:
        path = nflverse_dir / f"play_by_play_{season}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing nflverse play-by-play file: {path}")
        frame = pd.read_parquet(path, columns=[
            "game_id", "play_id", "season", "week", "season_type", "posteam", "pass_attempt",
            "passer_player_id", "receiver_player_id", "complete_pass", "cpoe", "epa",
            "qb_spike", "qb_kneel", "two_point_attempt", "sack",
        ])
        frames.append(frame)
    plays = pd.concat(frames, ignore_index=True)
    plays = plays.loc[
        plays["season_type"].eq("REG") & plays["pass_attempt"].eq(1) & plays["sack"].ne(1)
        & plays["qb_spike"].ne(1) & plays["qb_kneel"].ne(1) & plays["two_point_attempt"].ne(1)
        & plays["passer_player_id"].notna() & plays["receiver_player_id"].notna()
    ].copy()
    if plays.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate play keys in play-by-play")
    plays["half"] = np.where(plays["week"] % 2 == 1, "odd", "even")
    return plays.rename(columns={"passer_player_id": "qb", "receiver_player_id": "wr"})


def design_matrix(frame, qb_index, wr_index):
    rows = np.arange(len(frame))
    qb_cols = frame["qb"].map(qb_index).to_numpy()
    wr_cols = frame["wr"].map(wr_index).to_numpy() + len(qb_index)
    data = np.ones(2 * len(frame))
    return sparse.csr_matrix(
        (data, (np.concatenate([rows, rows]), np.concatenate([qb_cols, wr_cols]))),
        shape=(len(frame), len(qb_index) + len(wr_index)),
    )


def additive_fit(frame, outcome, qb_index, wr_index):
    model = Ridge(alpha=RIDGE_ALPHA, solver="sparse_cg")
    model.fit(design_matrix(frame, qb_index, wr_index), frame[outcome].to_numpy())
    return model


def identifiable_pairs(frame, min_pair, min_other):
    """Pairs where the QB has other receivers and the receiver has other QBs."""
    counts = frame.groupby(["qb", "wr"]).size().rename("targets").reset_index()
    qb_totals = frame.groupby("qb").size()
    wr_totals = frame.groupby("wr").size()
    counts["qb_other"] = counts["qb"].map(qb_totals) - counts["targets"]
    counts["wr_other"] = counts["wr"].map(wr_totals) - counts["targets"]
    return counts.loc[
        counts["targets"].ge(min_pair) & counts["qb_other"].ge(min_other) & counts["wr_other"].ge(min_other)
    ].reset_index(drop=True)


def leave_pair_out_effects(frame, outcome, min_pair, min_other):
    """Pair mean minus additive prediction from a model fitted without the pair's targets."""
    pairs = identifiable_pairs(frame, min_pair, min_other)
    if pairs.empty:
        return pd.DataFrame()
    qb_index = {q: i for i, q in enumerate(sorted(frame["qb"].unique()))}
    wr_index = {w: i for i, w in enumerate(sorted(frame["wr"].unique()))}
    y = frame[outcome].to_numpy()
    records = []
    for pair in pairs.itertuples(index=False):
        mask = frame["qb"].eq(pair.qb) & frame["wr"].eq(pair.wr)
        rest = frame.loc[~mask]
        model = additive_fit(rest, outcome, qb_index, wr_index)
        predicted = model.predict(design_matrix(frame.loc[mask], qb_index, wr_index))
        residuals = y[mask.to_numpy()] - predicted
        records.append({
            "qb": pair.qb, "wr": pair.wr, "targets": int(pair.targets),
            "effect": float(residuals.mean()),
            "se": float(residuals.std(ddof=1) / np.sqrt(len(residuals))) if len(residuals) > 1 else np.nan,
        })
    return pd.DataFrame(records)


def season_effects(targets, outcome, season):
    frame = targets.loc[targets["season"].eq(season) & targets[outcome].notna()]
    full = leave_pair_out_effects(frame, outcome, MIN_PAIR_TARGETS, MIN_OTHER_TARGETS)
    if full.empty:
        return full
    full["season"] = season
    for half in ("odd", "even"):
        part = leave_pair_out_effects(frame.loc[frame["half"].eq(half)], outcome, MIN_HALF_TARGETS, MIN_HALF_TARGETS)
        if part.empty:
            full[f"effect_{half}"] = np.nan
            continue
        full = full.merge(
            part[["qb", "wr", "effect"]].rename(columns={"effect": f"effect_{half}"}),
            on=["qb", "wr"], how="left",
        )
    return full


def split_half_reliability(effects):
    halves = effects[["effect_odd", "effect_even"]].dropna()
    if len(halves) < 10:
        return {"pairs_with_both_halves": len(halves), "odd_even_correlation": None}
    r, p = stats.pearsonr(halves["effect_odd"], halves["effect_even"])
    return {"pairs_with_both_halves": len(halves), "odd_even_correlation": float(r), "p_value": float(p),
            "spearman_brown_full_season": float(2 * r / (1 + r)) if r > -1 else None}


def cross_season_reliability(effects):
    first = effects.loc[effects["season"].lt(max(SEASONS))].copy()
    first["season"] += 1
    joined = first.merge(effects, on=["qb", "wr", "season"], suffixes=("_prev", "_next"))
    if len(joined) < 10:
        return {"pairs_in_consecutive_seasons": len(joined), "correlation": None}
    r, p = stats.pearsonr(joined["effect_prev"], joined["effect_next"])
    return {"pairs_in_consecutive_seasons": len(joined), "correlation": float(r), "p_value": float(p)}


def signal_variance(effects):
    """Observed between-pair variance minus mean sampling variance."""
    valid = effects.dropna(subset=["effect", "se"])
    observed = float(valid["effect"].var(ddof=1))
    noise = float((valid["se"] ** 2).mean())
    signal = observed - noise
    return {
        "pairs": len(valid), "observed_sd": float(np.sqrt(observed)), "mean_sampling_sd": float(np.sqrt(noise)),
        "estimated_true_synergy_sd": float(np.sqrt(signal)) if signal > 0 else 0.0,
        "share_of_between_pair_variance_that_is_signal": float(max(signal, 0.0) / observed) if observed > 0 else None,
    }


def shuffle_control(targets, outcome, seed=SEED):
    """Permute receivers within each QB-season; true pairing is destroyed."""
    rng = np.random.default_rng(seed)
    shuffled = targets.copy()
    shuffled["wr"] = shuffled.groupby(["season", "qb"])["wr"].transform(lambda s: rng.permutation(s.to_numpy()))
    effects = pd.concat([season_effects(shuffled, outcome, s) for s in SEASONS], ignore_index=True)
    return {"split_half": split_half_reliability(effects), "signal_variance": signal_variance(effects)}


def cohort_flags(effects, data_dir, nflverse_dir):
    players = read_columns(data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string")
    crosswalk = read_columns(nflverse_dir / "players.csv", ["nfl_id", "gsis_id"], dtype="string").dropna().drop_duplicates()
    crosswalk = crosswalk.loc[crosswalk["nfl_id"].isin(players["nfl_id"])].merge(players, on="nfl_id")
    lookup = crosswalk.set_index("gsis_id")["nfl_id"]
    effects["cohort_receiver_nfl_id"] = effects["wr"].map(lookup)
    return effects


def evaluate(data_dir, nflverse_dir, output_dir):
    targets = load_targets(nflverse_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "description": (
            "League-wide QB-receiver pair effects from nflverse play-by-play. Leave-pair-out additive "
            "baselines; identifiable pairs only. Observational: target selection is not random."
        ),
        "thresholds": {"min_pair_targets": MIN_PAIR_TARGETS, "min_other_partner_targets": MIN_OTHER_TARGETS,
                       "min_half_targets": MIN_HALF_TARGETS, "ridge_alpha": RIDGE_ALPHA},
        "sample": {
            str(s): {"targets": int(targets["season"].eq(s).sum()),
                     "qbs": int(targets.loc[targets["season"].eq(s), "qb"].nunique()),
                     "receivers": int(targets.loc[targets["season"].eq(s), "wr"].nunique()),
                     "pairs_any": int(targets.loc[targets["season"].eq(s)].groupby(["qb", "wr"]).ngroups)}
            for s in SEASONS
        },
        "outcomes": {},
    }
    for outcome, description in OUTCOMES.items():
        print(f"Outcome {outcome}", flush=True)
        effects = pd.concat([season_effects(targets, outcome, s) for s in SEASONS], ignore_index=True)
        effects = cohort_flags(effects, data_dir, nflverse_dir)
        effects.to_csv(output_dir / f"pair_effects_{outcome}.csv", index=False)
        print(f"Shuffle control {outcome}", flush=True)
        report["outcomes"][outcome] = {
            "description": description,
            "identifiable_pair_seasons": len(effects),
            "by_season": {str(k): int(v) for k, v in effects["season"].value_counts().sort_index().items()},
            "pair_seasons_with_cohort_receiver": int(effects["cohort_receiver_nfl_id"].notna().sum()),
            "median_targets_per_pair": float(effects["targets"].median()),
            "split_half": split_half_reliability(effects),
            "cross_season": cross_season_reliability(effects),
            "signal_variance": signal_variance(effects),
            "shuffle_control": shuffle_control(targets, outcome),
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
    print(json.dumps({"sample": report["sample"], "outcomes": report["outcomes"]}, indent=2))


if __name__ == "__main__":
    main()
