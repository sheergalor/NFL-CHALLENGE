"""Extract cohort player positions at the ball snap from game tracking files."""

import argparse
from pathlib import Path

import pandas as pd

from receiver_pair_audit import read_columns


def extract_snap_positions(data_dir, player_ids, seasons=(2023, 2024, 2025)):
    columns = ["game_id", "play_id", "nfl_id", "x", "y", "event"]
    parts = []
    for season in seasons:
        path = data_dir / f"game_tracking_{season}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing tracking file: {path}")
        for chunk in read_columns(path, columns, dtype={"game_id": "string", "play_id": "string", "nfl_id": "string"},
                                  chunksize=2_000_000):
            rows = chunk.loc[chunk["event"].eq("ball_snap") & chunk["nfl_id"].isin(player_ids)]
            if not rows.empty:
                parts.append(rows.drop(columns="event"))
    if not parts:
        raise ValueError("No ball_snap frames found for the requested players")
    snaps = pd.concat(parts, ignore_index=True)
    # A play can carry more than one ball_snap frame; keep the first per player.
    snaps = snaps.drop_duplicates(["game_id", "play_id", "nfl_id"], keep="first")
    return snaps.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    players = read_columns(args.data_dir / "players.csv", ["nfl_id", "nfl_position"], dtype="string")
    linemen = set(players.loc[players["nfl_position"].isin(["G", "T", "C"]), "nfl_id"])
    snaps = extract_snap_positions(args.data_dir, linemen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snaps.to_csv(args.output, index=False)
    print(f"{len(snaps)} lineman snap positions across {snaps.groupby(['game_id', 'play_id']).ngroups} plays")


if __name__ == "__main__":
    main()
