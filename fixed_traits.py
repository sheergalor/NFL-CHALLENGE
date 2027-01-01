"""Corrected Combine traits: 40-yard-dash tracking plus conventional measurements.

The earlier studies summarised route and wave drills, whose peak speeds barely
correlated with players' official 40-yard times. The 40-yard-dash tracking
recovers the measured trait, so it is used here and validated on load.
"""

import numpy as np
import pandas as pd

from receiver_pair_audit import assert_unique, read_columns


DASH_DRILL = "FORTY_YARD_DASH"
TRACKING_TRAITS = ["dash_max_speed", "dash_speed_1s"]
CONVENTIONAL_TRAITS = [
    "forty", "ten_yd_split", "combine_height", "combine_weight", "vertical",
    "broad_jump", "three_cone", "short_shuttle",
]
ALL_TRAITS = TRACKING_TRAITS + CONVENTIONAL_TRAITS
OFFENSE_POSITIONS = ("WR", "TE", "G", "T", "C")
MOVEMENT_THRESHOLD = 1.0


def summarize_dash(frames):
    """Return peak speed and speed one second after movement starts."""
    frames = frames.sort_values("time")
    if frames["time"].duplicated().any():
        raise ValueError("A 40-yard-dash attempt has duplicate timestamps")
    if len(frames) < 10:
        return None
    moving = frames.loc[frames["s"].ge(MOVEMENT_THRESHOLD)]
    if moving.empty:
        return None
    start = moving["time"].iloc[0]
    seconds = (frames["time"] - start).dt.total_seconds()
    after = frames.loc[seconds.ge(1.0)]
    if after.empty:
        return None
    return {
        "dash_max_speed": float(frames["s"].max()),
        "dash_speed_1s": float(after["s"].iloc[0]),
    }


def extract_dash_features(data_dir, player_ids):
    columns = ["nfl_id", "entity_type", "event_id", "drill_type", "time", "s"]
    chunks = read_columns(
        data_dir / "combine_tracking.csv", columns,
        dtype={name: "string" for name in columns[:4]}, chunksize=500_000,
    )
    selected = []
    for chunk in chunks:
        rows = chunk.loc[
            chunk["entity_type"].eq("PLAYER") & chunk["drill_type"].eq(DASH_DRILL)
            & chunk["nfl_id"].isin(player_ids)
        ]
        if not rows.empty:
            selected.append(rows)
    if not selected:
        raise ValueError("No 40-yard-dash tracking for the requested players")
    tracking = pd.concat(selected, ignore_index=True)
    if tracking[columns].isna().any().any():
        raise ValueError("Selected dash tracking has missing values")
    tracking["time"] = pd.to_datetime(tracking["time"], format="ISO8601", errors="raise")
    attempts, skipped = [], 0
    for (player, _event), group in tracking.groupby(["nfl_id", "event_id"], sort=False):
        measures = summarize_dash(group)
        if measures is None:
            skipped += 1
        else:
            attempts.append({"nfl_id": player, **measures})
    if not attempts:
        raise ValueError("No 40-yard-dash attempts passed quality checks")
    features = pd.DataFrame(attempts).groupby("nfl_id", as_index=False)[TRACKING_TRAITS].median()
    return features, {"valid_attempts": len(attempts), "skipped_attempts": skipped}


def build_traits(data_dir):
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string"
    )
    assert_unique(players, ["nfl_id"], "players")
    players = players.loc[players["nfl_position"].isin(OFFENSE_POSITIONS)].copy()
    conventional = read_columns(
        data_dir / "combine_results.csv", ["nfl_id", *CONVENTIONAL_TRAITS],
        dtype={"nfl_id": "string"},
    )
    assert_unique(conventional, ["nfl_id"], "combine_results.csv")
    dash, quality = extract_dash_features(data_dir, set(players["nfl_id"]))
    traits = players.merge(dash, on="nfl_id", how="left", validate="one_to_one").merge(
        conventional, on="nfl_id", how="left", validate="one_to_one"
    )
    quality["players"] = len(traits)
    quality["players_with_dash_tracking"] = int(traits["dash_max_speed"].notna().sum())
    quality["convergent_validity"] = convergent_validity(traits)
    return traits, quality


def convergent_validity(traits):
    """Correlate tracked dash speed with the official 40 time by position."""
    result = {}
    for position, group in traits.groupby("nfl_position"):
        pairs = group[["dash_max_speed", "forty"]].dropna()
        if len(pairs) >= 10:
            result[position] = {
                "players": len(pairs),
                "corr_max_speed_vs_forty": float(np.corrcoef(pairs["dash_max_speed"], pairs["forty"])[0, 1]),
            }
    return result


def check_validity(quality, threshold=-0.7):
    weak = {
        position: stats["corr_max_speed_vs_forty"]
        for position, stats in quality["convergent_validity"].items()
        if stats["corr_max_speed_vs_forty"] > threshold
    }
    if weak:
        raise ValueError(f"Dash speed does not track the official 40 time: {weak}")
