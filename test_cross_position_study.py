import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cross_position_study import (
    TRAITS,
    attach_role_features,
    load_offensive_plays,
    select_role_pairs,
    test_pair_type as evaluate_pair_type,
)


class CrossPositionStudyTests(unittest.TestCase):
    def test_selects_exactly_one_player_per_requested_position(self):
        plays = pd.DataFrame([
            {"game_id": "g", "play_id": "1", "nfl_id": "w1", "nfl_position": "WR",
             "team_abbr": "A", "season": 2024, "expected_points_added": 0.1},
            {"game_id": "g", "play_id": "1", "nfl_id": "t1", "nfl_position": "TE",
             "team_abbr": "A", "season": 2024, "expected_points_added": 0.1},
            {"game_id": "g", "play_id": "1", "nfl_id": "g1", "nfl_position": "G",
             "team_abbr": "A", "season": 2024, "expected_points_added": 0.1},
            {"game_id": "g", "play_id": "2", "nfl_id": "w1", "nfl_position": "WR",
             "team_abbr": "A", "season": 2024, "expected_points_added": 0.2},
            {"game_id": "g", "play_id": "2", "nfl_id": "w2", "nfl_position": "WR",
             "team_abbr": "A", "season": 2024, "expected_points_added": 0.2},
            {"game_id": "g", "play_id": "2", "nfl_id": "t1", "nfl_position": "TE",
             "team_abbr": "A", "season": 2024, "expected_points_added": 0.2},
        ])
        pairs = select_role_pairs(plays, "WR", "TE")
        self.assertEqual(pairs["play_id"].tolist(), ["1"])
        self.assertEqual(pairs["receiver_1"].tolist(), ["w1"])
        self.assertEqual(pairs["receiver_2"].tolist(), ["t1"])
        with self.assertRaisesRegex(ValueError, "must differ"):
            select_role_pairs(plays, "WR", "WR")

    def test_both_roles_need_selected_tracking(self):
        pairs = pd.DataFrame({"receiver_1": ["w1", "w1"], "receiver_2": ["t1", "t2"]})
        features = pd.DataFrame([
            {"nfl_id": "w1", **{trait: 2.0 for trait in TRAITS}},
            {"nfl_id": "t1", **{trait: 3.0 for trait in TRAITS}},
            {"nfl_id": "t2", **{trait: np.nan for trait in TRAITS}},
        ])
        result = attach_role_features(pairs, features)
        self.assertEqual(len(result), 1)
        self.assertEqual(result["role_1_speed_p90"].iloc[0], 2.0)
        self.assertEqual(result["role_2_speed_p90"].iloc[0], 3.0)
        self.assertEqual(result["interaction_speed_p90"].iloc[0], 6.0)

    def test_filters_defense_postseason_and_nullified_plays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            pd.DataFrame([
                {"nfl_id": "w", "nfl_position": "WR"},
                {"nfl_id": "t", "nfl_position": "TE"},
                {"nfl_id": "d", "nfl_position": "CB"},
            ]).to_csv(path / "players.csv", index=False)
            pd.DataFrame([
                {"game_id": "reg", "season": 2024, "season_type": "REG"},
                {"game_id": "post", "season": 2024, "season_type": "POST"},
            ]).to_csv(path / "games.csv", index=False)
            rows = []
            for game, play, status in [("reg", "1", "N"), ("reg", "2", "Y"), ("post", "3", "N")]:
                for player, team in [("w", "A"), ("t", "A"), ("d", "B")]:
                    rows.append({
                        "game_id": game, "play_id": play, "nfl_id": player,
                        "team_abbr": team, "possession_team": "A",
                        "offense_formation": "SHOTGUN", "expected_points_added": 0.1,
                        "play_nullified_by_penalty": status,
                    })
            pd.DataFrame(rows).to_csv(path / "player_play.csv", index=False)
            _, result = load_offensive_plays(path)
            self.assertEqual(set(result["nfl_id"]), {"w", "t"})
            self.assertEqual(set(result["play_id"]), {"1"})

    def test_full_time_split_and_unseen_pair_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            game_rows, context_rows, play_rows = [], [], []
            for year, player_b in [(2023, "t1"), (2024, "t1"), (2025, "t2")]:
                game = str(year)
                game_rows.append({
                    "game_id": game, "home_team_abbr": "A", "visitor_team_abbr": "B",
                })
                context_rows.append({
                    "game_id": game, "play_id": "1", "quarter": 1, "down": 1,
                    "yards_to_go": 10, "expected_points": 2.0,
                    "pre_snap_home_score": 0, "pre_snap_visitor_score": 0,
                })
                for player, role in [("w1", "WR"), (player_b, "TE")]:
                    play_rows.append({
                        "game_id": game, "play_id": "1", "season": year,
                        "team_abbr": "A", "nfl_id": player, "nfl_position": role,
                        "expected_points_added": 0.1,
                    })
            pd.DataFrame(game_rows).to_csv(path / "games.csv", index=False)
            pd.DataFrame(context_rows).to_csv(path / "player_play.csv", index=False)
            features = pd.DataFrame([
                {"nfl_id": player, **{trait: value for trait in TRAITS}}
                for player, value in [("w1", 1.0), ("t1", 2.0), ("t2", 3.0)]
            ])
            result, predictions = evaluate_pair_type(
                path, pd.DataFrame(play_rows), features, "WR", "TE"
            )
            self.assertEqual(result["sample"]["2023"]["plays"], 1)
            self.assertEqual(result["sample"]["2025"]["plays"], 1)
            self.assertEqual(predictions["pair_group"].tolist(), ["new_player"])
            self.assertTrue(np.isfinite(predictions["pair"]).all())


if __name__ == "__main__":
    unittest.main()
