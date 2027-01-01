import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import pandas as pd

from receiver_pair_audit import build_audit


class ReceiverPairAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.data = Path(self.temp.name)
        self.write("players.csv", [
            {"nfl_id": "1", "display_name": "A", "nfl_position": "WR"},
            {"nfl_id": "2", "display_name": "B", "nfl_position": "WR"},
            {"nfl_id": "3", "display_name": "C", "nfl_position": "WR"},
            {"nfl_id": "4", "display_name": "D", "nfl_position": "CB"},
        ])
        self.write("combine_results.csv", [
            {"nfl_id": player, "ten_yd_split": 1.5, "forty": 4.5,
             "three_cone": None, "short_shuttle": None}
            for player in ["1", "2", "3"]
        ])
        self.write("combine_tracking.csv", [
            {"nfl_id": "1", "entity_type": "PLAYER", "event_id": "e1", "drill_type": "DASH"},
            {"nfl_id": "1", "entity_type": "PLAYER", "event_id": "e1", "drill_type": "DASH"},
            {"nfl_id": "2", "entity_type": "PLAYER", "event_id": "e2", "drill_type": "DASH"},
            {"nfl_id": "3", "entity_type": "BALL", "event_id": "e3", "drill_type": "DASH"},
        ])
        self.write("games.csv", [
            {"game_id": "g1", "season": 2024, "season_type": "REG"},
            {"game_id": "g2", "season": 2024, "season_type": "POST"},
        ])
        self.play_rows = []
        self.add_play("g1", "p1", ["1", "2"], "SHOTGUN", 0.3)
        self.add_play("g1", "p2", ["1", "3"], "SHOTGUN", 0.1)
        self.add_play("g1", "p3", ["1", "2", "3"], "SHOTGUN", 0.2)
        self.add_play("g1", "p4", ["1", "2"], "SINGLEBACK", 0.5)
        self.add_play("g1", "p5", ["1", "2"], "SHOTGUN", None)
        self.add_play("g1", "p6", ["1", "2"], "SHOTGUN", 0.3, nullified="Y")
        self.add_play("g2", "p1", ["1", "2"], "SHOTGUN", 0.3)
        self.write("player_play.csv", self.play_rows)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, rows):
        pd.DataFrame(rows).to_csv(self.data / name, index=False)

    def add_play(self, game, play, players, formation, epa, nullified="N"):
        for player in players:
            self.play_rows.append({
                "game_id": game, "play_id": play, "nfl_id": player,
                "team_abbr": "A", "possession_team": "A",
                "offense_formation": formation, "expected_points_added": epa,
                "play_nullified_by_penalty": nullified,
            })

    def test_counts_only_eligible_regular_season_pairs(self):
        summary, pairs, _ = build_audit(self.data)
        self.assertEqual(summary["receiver_count"], 3)
        self.assertEqual(summary["receivers_with_combine_player_tracking"], 2)
        self.assertEqual(summary["combine_drill_coverage"]["DASH"]["attempts"], 2)
        self.assertEqual(summary["regular_season_plays_with_exactly_two_cohort_receivers"], 5)
        self.assertEqual(summary["shotgun_plays"], 4)
        self.assertEqual(summary["shotgun_plays_missing_epa"], 1)
        self.assertEqual(summary["shotgun_plays_nullified_by_penalty"], 1)
        self.assertEqual(summary["shotgun_plays_missing_receiver_tracking"], 1)
        self.assertEqual(summary["usable_plays_by_season"]["2024"]["usable_plays"], 1)
        self.assertEqual(pairs["plays"].tolist(), [1])
        self.assertEqual(pairs["receiver_1_name"].tolist(), ["A"])
        self.assertEqual(pairs["receiver_2_name"].tolist(), ["B"])

    def test_rejects_conflicting_play_context(self):
        self.play_rows[1]["expected_points_added"] = 0.9
        self.write("player_play.csv", self.play_rows)
        with self.assertRaisesRegex(ValueError, "inconsistent expected_points_added"):
            build_audit(self.data)

    def test_rejects_duplicate_player_play(self):
        self.play_rows.append(self.play_rows[0].copy())
        self.write("player_play.csv", self.play_rows)
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            build_audit(self.data)

    def test_handles_no_qualifying_pairs(self):
        self.write("player_play.csv", [
            row for row in self.play_rows if row["play_id"] == "p3"
        ])
        summary, pairs, _ = build_audit(self.data)
        self.assertEqual(summary["shotgun_plays"], 0)
        self.assertTrue(pairs.empty)

    def test_rejects_missing_game_metadata(self):
        self.play_rows[0]["game_id"] = "unknown"
        self.write("player_play.csv", self.play_rows)
        with self.assertRaisesRegex(ValueError, "games missing from games.csv"):
            build_audit(self.data)

    def test_cli_writes_outputs(self):
        output = self.data / "output"
        subprocess.run(
            [sys.executable, "receiver_pair_audit.py", str(self.data),
             "--output-dir", str(output)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertTrue((output / "summary.json").is_file())
        self.assertEqual(pd.read_csv(output / "pair_counts.csv")["plays"].tolist(), [1])


if __name__ == "__main__":
    unittest.main()
