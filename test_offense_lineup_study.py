import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from offense_lineup_study import (
    GROUP_COUNTS, GROUP_TRAITS, PHYSICAL_TRAITS, add_lineup_features,
    build_lineups, classify_lineups, lineup_model, parse_lineup,
)
from receiver_pair_study import CONTEXT_NUMERIC


def lineup_players(start=0):
    return tuple(f"p{number}" for number in range(start, start + 11))


def example_row(lineup, formation="SHOTGUN"):
    row = {
        "lineup": lineup, "offense_formation": formation,
        "team_abbr": "A", "opponent": "B",
        **{column: 1.0 for column in CONTEXT_NUMERIC},
        **{column: 0 for column in GROUP_COUNTS},
        **{column: np.nan for column in GROUP_TRAITS},
    }
    for role, value in [("WR", 2.0), ("TE", 3.0)]:
        row[f"tracked_{role}_count"] = 1
        for trait in PHYSICAL_TRAITS:
            row[f"{role}_{trait}"] = value
    return row


class OffensiveLineupStudyTests(unittest.TestCase):
    def test_parse_rejects_missing_or_duplicate_players(self):
        lineup = lineup_players()
        self.assertEqual(parse_lineup(";".join(reversed(lineup))), tuple(sorted(lineup)))
        self.assertIsNone(parse_lineup(";".join(lineup[:-1])))
        self.assertIsNone(parse_lineup(";".join(lineup[:-1] + (lineup[0],))))
        self.assertIsNone(parse_lineup(None))

    def test_features_are_order_invariant_and_cross_roles(self):
        lineup = lineup_players()
        plays = add_lineup_features(pd.DataFrame([
            example_row(lineup), example_row(tuple(reversed(lineup))),
        ]))
        self.assertEqual(plays["lineup_key"].nunique(), 1)
        self.assertEqual(plays["player_features"].iloc[0], plays["player_features"].iloc[1])
        self.assertEqual(len(plays["player_features"].iloc[0]), 11)
        self.assertEqual(
            plays["physical_interactions"].iloc[0]["cross_role|WR|TE|speed_p90"], 6.0
        )
        self.assertNotIn(
            "cross_role|WR|OL|speed_p90", plays["physical_interactions"].iloc[0]
        )

    def test_classifies_known_and_new_lineups(self):
        a = lineup_players(0)
        b = lineup_players(1)
        unseen = lineup_players(2)
        history = add_lineup_features(pd.DataFrame([
            example_row(a), example_row(b),
        ]))
        test = add_lineup_features(pd.DataFrame([
            example_row(a), example_row(a, "EMPTY"),
            example_row(a[:-1] + (b[-1],)), example_row(unseen),
        ]))
        self.assertEqual(classify_lineups(history, test), [
            "known_lineup_formation", "known_lineup_new_formation",
            "new_lineup_known_players", "new_lineup_new_player",
        ])

    def test_all_models_handle_unseen_lineups_and_formations(self):
        train = add_lineup_features(pd.DataFrame([
            example_row(lineup_players(0)), example_row(lineup_players(1)),
            example_row(lineup_players(2)),
        ]))
        test = add_lineup_features(pd.DataFrame([
            example_row(lineup_players(20), "EMPTY"),
        ]))
        for kind in ["context", "individual", "individual_traits",
                     "strategy", "traits_interaction", "lineup"]:
            with self.subTest(kind=kind):
                fitted = lineup_model(kind, alpha=100)
                fitted.fit(train, [0.1, 0.2, 0.3])
                self.assertTrue(np.isfinite(fitted.predict(test)).all())

    def test_aggregate_and_lineup_membership_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, nfl = root / "competition", root / "nflverse"
            data.mkdir()
            nfl.mkdir()
            pd.DataFrame([
                {"nfl_id": "1", "nfl_position": "WR"},
                {"nfl_id": "2", "nfl_position": "TE"},
            ]).to_csv(data / "players.csv", index=False)
            pd.DataFrame([
                {"nfl_id": "1", "gsis_id": "p0"},
                {"nfl_id": "2", "gsis_id": "p1"},
            ]).to_csv(nfl / "players.csv", index=False)
            pd.DataFrame([
                {"nfl_id": player, "forty": 4.5, "ten_yd_split": 1.5,
                 "combine_height": height, "combine_weight": 200}
                for player, height in [("1", 72), ("2", 76)]
            ]).to_csv(data / "combine_results.csv", index=False)
            pd.DataFrame([
                {"game_id": f"g{year}", "season": year, "season_type": "REG"}
                for year in [2023, 2024, 2025]
            ]).to_csv(data / "games.csv", index=False)
            all_plays = []
            for year in [2023, 2024, 2025]:
                for player in ["1", "2"]:
                    all_plays.append({
                        "game_id": f"g{year}", "play_id": "1", "nfl_id": player,
                        "team_abbr": "LAR", "possession_team": "LAR",
                        "offense_formation": "SHOTGUN", "expected_points_added": 0.1,
                        "play_nullified_by_penalty": "N",
                    })
                members = lineup_players(0 if year != 2024 else 1)
                pd.DataFrame([{
                    "old_game_id": f"g{year}", "play_id": 1.0,
                    "possession_team": "LA", "offense_players": ";".join(members),
                }]).to_parquet(nfl / f"participation_{year}.parquet")
            pd.DataFrame(all_plays).to_csv(data / "player_play.csv", index=False)
            tracking = pd.DataFrame([
                {"nfl_id": player, "nfl_position": role,
                 "speed_p90": speed, "accel_p90": 2.0,
                 "initial_speed_change": 3.0, "turn_rate_p90": 4.0}
                for player, role, speed in [("1", "WR", 5.0), ("2", "TE", 6.0)]
            ])
            with patch("offense_lineup_study.extract_role_features", return_value=(tracking, {})):
                rows, counts, _ = build_lineups(data, nfl)
            self.assertEqual(counts["candidate_plays"], 3)
            self.assertEqual(counts["cohort_players_missing_from_lineup"], 1)
            self.assertEqual(counts["valid_plays"], 2)
            self.assertEqual(rows["tracked_WR_count"].tolist(), [1, 1])
            self.assertEqual(rows["tracked_TE_count"].tolist(), [1, 1])
            self.assertEqual(rows["WR_speed_p90"].tolist(), [5.0, 5.0])
            self.assertEqual(rows["TE_combine_height"].tolist(), [76, 76])


if __name__ == "__main__":
    unittest.main()
