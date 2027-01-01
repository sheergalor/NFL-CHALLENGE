import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from receiver_pair_study import (
    add_pair_traits,
    cluster_rmse_difference,
    load_play_context,
    make_model,
    summarize_attempt,
)


class ReceiverPairStudyTests(unittest.TestCase):
    def test_pair_features_are_symmetric_and_keep_missing_values(self):
        players = pd.DataFrame({
            "nfl_id": ["1", "2", "3"], "speed": [4.0, 6.0, np.nan],
        })
        plays = pd.DataFrame({
            "receiver_1": ["1", "2", "1"], "receiver_2": ["2", "1", "3"],
        })
        result = add_pair_traits(plays, players, ["speed"])
        self.assertEqual(result["speed_mean"].iloc[:2].tolist(), [5.0, 5.0])
        self.assertEqual(result["speed_difference"].iloc[:2].tolist(), [2.0, 2.0])
        self.assertEqual(result["speed_product"].iloc[:2].tolist(), [24.0, 24.0])
        self.assertTrue(pd.isna(result["speed_mean"].iloc[2]))

    def test_tracking_wraps_direction_at_360_degrees(self):
        frames = pd.DataFrame({
            "time": pd.date_range("2025-01-01", periods=11, freq="100ms"),
            "s": np.arange(11, dtype=float) + 3,
            "a": np.ones(11),
            "dir": [359.0] + [1.0] * 10,
        })
        result = summarize_attempt(frames)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["initial_speed_change"], 10.0)
        self.assertLess(result["turn_rate_p90"], 30.0)
        self.assertIsNone(summarize_attempt(frames.head(9)))

    def test_duplicate_tracking_times_fail_explicitly(self):
        frames = pd.DataFrame({
            "time": [pd.Timestamp("2025-01-01")] * 10,
            "s": [3.0] * 10, "a": [1.0] * 10, "dir": [0.0] * 10,
        })
        with self.assertRaisesRegex(ValueError, "duplicate player timestamps"):
            summarize_attempt(frames)

    def test_pre_snap_score_is_from_offense_perspective(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            pd.DataFrame([
                {"game_id": "g", "play_id": "1", "quarter": 1, "down": 1,
                 "yards_to_go": 10, "expected_points": 2.0,
                 "pre_snap_home_score": 14, "pre_snap_visitor_score": 7},
                {"game_id": "g", "play_id": "2", "quarter": 1, "down": 1,
                 "yards_to_go": 10, "expected_points": 2.0,
                 "pre_snap_home_score": 14, "pre_snap_visitor_score": 7},
            ]).to_csv(data / "player_play.csv", index=False)
            pd.DataFrame([
                {"game_id": "g", "home_team_abbr": "H", "visitor_team_abbr": "A"},
            ]).to_csv(data / "games.csv", index=False)
            plays = pd.DataFrame({
                "game_id": ["g", "g"], "play_id": ["1", "2"], "team_abbr": ["H", "A"],
            })
            result = load_play_context(data, plays)
            self.assertEqual(result["offense_score_difference"].tolist(), [7, -7])
            self.assertEqual(result["opponent"].tolist(), ["A", "H"])

    def test_model_handles_unseen_teams_and_missing_numeric_values(self):
        training = pd.DataFrame({
            "trait": [1.0, np.nan, 3.0],
            "team_abbr": ["A", "A", "B"], "opponent": ["B", "C", "A"],
        })
        model = make_model(["trait"], alpha=10)
        model.fit(training, [0.1, 0.2, 0.3])
        prediction = model.predict(pd.DataFrame({
            "trait": [2.0], "team_abbr": ["new"], "opponent": ["B"],
        }))
        self.assertTrue(np.isfinite(prediction).all())

    def test_cluster_bootstrap_direction_and_reproducibility(self):
        actual = np.array([0.0, 0.0, 0.0, 0.0])
        first = np.array([2.0, 2.0, 2.0, 2.0])
        second = np.ones(4)
        groups = ["a", "a", "b", "b"]
        interval = cluster_rmse_difference(actual, first, second, groups, n_bootstrap=100)
        self.assertEqual(interval, [1.0, 1.0])
        self.assertEqual(
            interval, cluster_rmse_difference(actual, first, second, groups, n_bootstrap=100)
        )


if __name__ == "__main__":
    unittest.main()
