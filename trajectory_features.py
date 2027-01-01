"""Kinematic trajectory extraction for Combine drills and NFL routes.

Every trajectory becomes the same fixed-length representation: speed,
acceleration and absolute turn rate resampled to N points over the movement
window, plus duration and path length. Combine and game trajectories can then
be passed through the same encoder.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from receiver_pair_audit import PLAY_KEY, read_columns


N_POINTS = 24
MIN_FRAMES = 8
RECEIVERS = ("WR", "TE")
SEQUENCE_CHANNELS = ("s", "a", "turn")


def kinematic_profile(frames):
    """Fixed-length speed / acceleration / turn-rate curves for one ordered trajectory."""
    frames = frames.sort_values("time")
    if len(frames) < MIN_FRAMES or frames["time"].duplicated().any():
        return None
    seconds = (frames["time"] - frames["time"].iloc[0]).dt.total_seconds().to_numpy()
    if seconds[-1] <= 0:
        return None
    direction = frames["dir"].to_numpy(dtype=float)
    turn = np.abs(((np.diff(direction) + 180) % 360) - 180) / np.maximum(np.diff(seconds), 1e-3)
    turn = np.concatenate([[0.0], turn])
    grid = np.linspace(0, seconds[-1], N_POINTS)
    curves = {
        "s": np.interp(grid, seconds, frames["s"].to_numpy(dtype=float)),
        "a": np.interp(grid, seconds, frames["a"].to_numpy(dtype=float)),
        "turn": np.interp(grid, seconds, turn),
    }
    x, y = frames["x"].to_numpy(dtype=float), frames["y"].to_numpy(dtype=float)
    path = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    return {
        "duration": float(seconds[-1]), "path_length": path,
        "vector": np.concatenate([curves[c] for c in SEQUENCE_CHANNELS]),
    }


def extract_combine(data_dir, player_ids):
    columns = ["nfl_id", "entity_type", "event_id", "drill_type", "drill_name", "time", "x", "y", "s", "a", "dir"]
    chunks = read_columns(data_dir / "combine_tracking.csv", columns,
                          dtype={c: "string" for c in columns[:5]}, chunksize=500_000)
    parts = [c.loc[c["entity_type"].eq("PLAYER") & c["nfl_id"].isin(player_ids)] for c in chunks]
    tracking = pd.concat(parts, ignore_index=True)
    tracking["time"] = pd.to_datetime(tracking["time"], format="ISO8601", errors="raise")
    records, vectors = [], []
    for (player, event, drill_type, drill_name), group in tracking.groupby(["nfl_id", "event_id", "drill_type", "drill_name"], sort=False):
        profile = kinematic_profile(group)
        if profile is None:
            continue
        records.append({"nfl_id": player, "event_id": event, "drill_type": drill_type, "drill_name": drill_name,
                        "duration": profile["duration"], "path_length": profile["path_length"]})
        vectors.append(profile["vector"])
    return pd.DataFrame(records), np.asarray(vectors, dtype=np.float32)


def route_play_keys(data_dir, player_ids):
    plays = read_columns(data_dir / "player_play.csv", [*PLAY_KEY, "nfl_id", "route_ran", "separation_at_pass_forward",
                                                         "team_abbr", "possession_team", "play_nullified_by_penalty"],
                         dtype={c: "string" for c in [*PLAY_KEY, "nfl_id", "route_ran", "team_abbr", "possession_team", "play_nullified_by_penalty"]})
    plays = plays.loc[plays["nfl_id"].isin(player_ids) & plays["route_ran"].notna() & plays["separation_at_pass_forward"].notna()
                      & plays["team_abbr"].eq(plays["possession_team"]) & plays["play_nullified_by_penalty"].eq("N")]
    return plays[[*PLAY_KEY, "nfl_id", "route_ran", "separation_at_pass_forward"]].reset_index(drop=True)


def extract_game(data_dir, keys, seasons=(2023, 2024, 2025)):
    wanted = set(zip(keys["game_id"], keys["play_id"], keys["nfl_id"]))
    columns = ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dir", "event"]
    parts = []
    for season in seasons:
        path = data_dir / f"game_tracking_{season}.csv"
        for chunk in read_columns(path, columns, dtype={c: "string" for c in ["game_id", "play_id", "nfl_id", "event"]},
                                  chunksize=2_000_000):
            mask = pd.Series(list(zip(chunk["game_id"], chunk["play_id"], chunk["nfl_id"])), index=chunk.index).isin(wanted)
            if mask.any():
                parts.append(chunk.loc[mask])
    tracking = pd.concat(parts, ignore_index=True)
    tracking["time"] = pd.to_datetime(tracking["time"], format="ISO8601", errors="raise")
    records, vectors = [], []
    skipped = {"no_snap_or_release": 0, "too_short": 0}
    for key, group in tracking.groupby([*PLAY_KEY, "nfl_id"], sort=False):
        group = group.sort_values("time")
        snap = group.loc[group["event"].eq("ball_snap"), "time"]
        release = group.loc[group["event"].eq("pass_forward"), "time"]
        if snap.empty or release.empty or release.iloc[0] <= snap.iloc[0]:
            skipped["no_snap_or_release"] += 1
            continue
        window = group.loc[(group["time"] >= snap.iloc[0]) & (group["time"] <= release.iloc[0])]
        profile = kinematic_profile(window)
        if profile is None:
            skipped["too_short"] += 1
            continue
        records.append({"game_id": key[0], "play_id": key[1], "nfl_id": key[2],
                        "duration": profile["duration"], "path_length": profile["path_length"]})
        vectors.append(profile["vector"])
    frame = pd.DataFrame(records).merge(keys, on=[*PLAY_KEY, "nfl_id"], validate="one_to_one")
    return frame, np.asarray(vectors, dtype=np.float32), skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    players = read_columns(args.data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string")
    receivers = set(players.loc[players["nfl_position"].isin(RECEIVERS), "nfl_id"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combine_meta, combine_vectors = extract_combine(args.data_dir, receivers)
    combine_meta.to_csv(args.output_dir / "combine_trajectories.csv", index=False)
    np.save(args.output_dir / "combine_vectors.npy", combine_vectors)
    print(f"combine: {len(combine_meta)} attempts, {combine_meta['nfl_id'].nunique()} players", flush=True)
    keys = route_play_keys(args.data_dir, receivers)
    game_meta, game_vectors, skipped = extract_game(args.data_dir, keys)
    game_meta.to_csv(args.output_dir / "game_trajectories.csv", index=False)
    np.save(args.output_dir / "game_vectors.npy", game_vectors)
    print(f"game: {len(game_meta)} routes of {len(keys)} candidates, {game_meta['nfl_id'].nunique()} players, skipped {skipped}")


if __name__ == "__main__":
    main()
