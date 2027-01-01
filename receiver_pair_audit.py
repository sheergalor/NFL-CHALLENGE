"""Audit whether the competition data supports the receiver-pair study."""

import argparse
import json
from pathlib import Path

import pandas as pd


PLAY_KEY = ["game_id", "play_id"]
COMBINE_COLUMNS = ["ten_yd_split", "forty", "three_cone", "short_shuttle"]


def read_columns(path, columns, **kwargs):
    if not path.is_file():
        raise FileNotFoundError(f"Required competition file not found: {path}")
    try:
        return pd.read_csv(path, usecols=columns, **kwargs)
    except ValueError as exc:
        raise ValueError(f"{path.name} does not match the published schema: {exc}") from exc


def assert_unique(frame, columns, label):
    duplicates = frame.duplicated(columns, keep=False)
    if duplicates.any():
        raise ValueError(
            f"{label} has {int(duplicates.sum())} rows with duplicate keys {columns}"
        )


def tracking_coverage(path, receiver_ids):
    counts = {}
    chunks = read_columns(
        path,
        ["nfl_id", "entity_type", "event_id", "drill_type"],
        dtype="string",
        chunksize=500_000,
    )
    for chunk in chunks:
        rows = chunk.loc[
            chunk["entity_type"].eq("PLAYER")
            & chunk["nfl_id"].isin(receiver_ids),
            ["nfl_id", "event_id", "drill_type"],
        ].drop_duplicates()
        if rows[["nfl_id", "event_id", "drill_type"]].isna().any().any():
            raise ValueError("Receiver PLAYER tracking contains missing drill identifiers")
        for drill, group in rows.groupby("drill_type"):
            counts.setdefault(drill, set()).update(
                zip(group["nfl_id"], group["event_id"])
            )
    return {
        drill: {
            "receivers": len({player for player, _ in attempts}),
            "attempts": len(attempts),
        }
        for drill, attempts in sorted(counts.items())
    }, {player for attempts in counts.values() for player, _ in attempts}


def build_audit(data_dir):
    players = read_columns(
        data_dir / "players.csv", ["nfl_id", "display_name", "nfl_position"], dtype="string"
    )
    if players["nfl_id"].isna().any():
        raise ValueError("players.csv contains missing nfl_id values")
    assert_unique(players, ["nfl_id"], "players.csv")
    receivers = players.loc[players["nfl_position"].eq("WR")].copy()
    receiver_ids = set(receivers["nfl_id"])

    combine = read_columns(
        data_dir / "combine_results.csv",
        ["nfl_id", *COMBINE_COLUMNS],
        dtype={"nfl_id": "string"},
    )
    if combine["nfl_id"].isna().any():
        raise ValueError("combine_results.csv contains missing nfl_id values")
    assert_unique(combine, ["nfl_id"], "combine_results.csv")
    combine = receivers[["nfl_id"]].merge(
        combine, on="nfl_id", how="left", validate="one_to_one"
    )
    drills, tracked_ids = tracking_coverage(
        data_dir / "combine_tracking.csv", receiver_ids
    )

    games = read_columns(
        data_dir / "games.csv",
        ["game_id", "season", "season_type"],
        dtype={"game_id": "string", "season_type": "string"},
    )
    if games["game_id"].isna().any():
        raise ValueError("games.csv contains missing game_id values")
    assert_unique(games, ["game_id"], "games.csv")
    play_columns = [
        *PLAY_KEY,
        "nfl_id",
        "team_abbr",
        "possession_team",
        "offense_formation",
        "expected_points_added",
        "play_nullified_by_penalty",
    ]
    plays = read_columns(
        data_dir / "player_play.csv",
        play_columns,
        dtype={
            "game_id": "string",
            "play_id": "string",
            "nfl_id": "string",
            "team_abbr": "string",
            "possession_team": "string",
            "offense_formation": "string",
            "play_nullified_by_penalty": "string",
        },
    )
    if plays[PLAY_KEY + ["nfl_id", "team_abbr", "possession_team"]].isna().any().any():
        raise ValueError("player_play.csv contains missing play or participant keys")
    assert_unique(plays, PLAY_KEY + ["nfl_id"], "player_play.csv")
    for column in [
        "possession_team", "offense_formation", "expected_points_added",
        "play_nullified_by_penalty",
    ]:
        conflicting = plays.groupby(PLAY_KEY, dropna=False)[column].nunique(dropna=False)
        if conflicting.gt(1).any():
            raise ValueError(f"player_play.csv has inconsistent {column} within a play")

    plays = plays.merge(
        games, on="game_id", how="left", validate="many_to_one", indicator=True
    )
    if plays["_merge"].ne("both").any():
        raise ValueError("player_play.csv contains games missing from games.csv")
    plays = plays.loc[
        plays["season_type"].eq("REG") & plays["season"].isin([2023, 2024, 2025])
    ]
    plays = plays.loc[
        plays["nfl_id"].isin(receiver_ids)
        & plays["team_abbr"].eq(plays["possession_team"])
    ].copy()
    plays["receiver_count"] = plays.groupby(PLAY_KEY)["nfl_id"].transform("size")
    pairs = plays.loc[plays["receiver_count"].eq(2)].copy()
    pairs = pairs.sort_values(PLAY_KEY + ["nfl_id"])
    first = pairs.groupby(PLAY_KEY, sort=False).nth(0).set_index(PLAY_KEY)
    second = pairs.groupby(PLAY_KEY, sort=False).nth(1).set_index(PLAY_KEY)
    pair_plays = first[
        ["nfl_id", "team_abbr", "season", "offense_formation", "expected_points_added",
         "play_nullified_by_penalty"]
    ].rename(columns={"nfl_id": "receiver_1"})
    pair_plays["receiver_2"] = second["nfl_id"]
    pair_plays = pair_plays.reset_index()
    shotgun = pair_plays.loc[pair_plays["offense_formation"].eq("SHOTGUN")].copy()
    usable = shotgun.loc[
        shotgun["expected_points_added"].notna()
        & shotgun["play_nullified_by_penalty"].eq("N")
        & shotgun["receiver_1"].isin(tracked_ids)
        & shotgun["receiver_2"].isin(tracked_ids)
    ].copy()
    pair_counts = (
        usable.groupby(["season", "team_abbr", "receiver_1", "receiver_2"])
        .size()
        .rename("plays")
        .reset_index()
        .sort_values(["season", "plays"], ascending=[True, False])
    )
    names = receivers.set_index("nfl_id")["display_name"]
    pair_counts["receiver_1_name"] = pair_counts["receiver_1"].map(names)
    pair_counts["receiver_2_name"] = pair_counts["receiver_2"].map(names)

    by_season = {}
    prior_pairs = set()
    prior_players = set()
    for season in [2023, 2024, 2025]:
        rows = usable.loc[usable["season"].eq(season)]
        row_pairs = list(zip(rows["receiver_1"], rows["receiver_2"]))
        by_season[str(season)] = {
            "usable_plays": len(rows),
            "pairs": len(set(row_pairs)),
            "teams": int(rows["team_abbr"].nunique()),
            "games": int(rows["game_id"].nunique()),
            "plays_with_previously_seen_pair": sum(pair in prior_pairs for pair in row_pairs),
            "plays_with_at_least_one_unseen_player": sum(
                left not in prior_players or right not in prior_players
                for left, right in row_pairs
            ),
        }
        prior_pairs.update(row_pairs)
        prior_players.update(rows["receiver_1"])
        prior_players.update(rows["receiver_2"])
    summary = {
        "definition": (
            "Regular-season shotgun plays with exactly two roster-position WRs "
            "from the tracked cohort on offense; usable plays also require EPA, "
            "a non-nullified penalty status, and at least one Combine PLAYER "
            "tracking attempt for both receivers."
        ),
        "receiver_count": len(receivers),
        "receivers_with_combine_player_tracking": len(tracked_ids),
        "combine_drill_coverage": drills,
        "combine_result_missing_by_measure": {
            column: int(combine[column].isna().sum()) for column in COMBINE_COLUMNS
        },
        "regular_season_plays_with_exactly_two_cohort_receivers": len(pair_plays),
        "missing_formation_on_those_plays": int(pair_plays["offense_formation"].isna().sum()),
        "shotgun_plays": len(shotgun),
        "shotgun_plays_missing_epa": int(shotgun["expected_points_added"].isna().sum()),
        "shotgun_plays_nullified_by_penalty": int(
            shotgun["play_nullified_by_penalty"].eq("Y").sum()
        ),
        "shotgun_plays_with_missing_or_unknown_penalty_status": int(
            (~shotgun["play_nullified_by_penalty"].isin(["Y", "N"])).sum()
        ),
        "shotgun_plays_missing_receiver_tracking": int(
            (~shotgun["receiver_1"].isin(tracked_ids)
             | ~shotgun["receiver_2"].isin(tracked_ids)).sum()
        ),
        "usable_plays_by_season": by_season,
    }
    return summary, pair_counts, usable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing competition CSVs")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for the audit outputs"
    )
    args = parser.parse_args()
    summary, pair_counts, _ = build_audit(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    pair_counts.to_csv(args.output_dir / "pair_counts.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(f"\nPair counts saved to {args.output_dir / 'pair_counts.csv'}")


if __name__ == "__main__":
    main()
