import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from nflverse_qb_wr_study import build_candidate_rows, run_models
from receiver_pair_study import TRACKING_TRAITS


class NflverseQbWrStudyTests(unittest.TestCase):
    def test_join_filters_and_normalizes_team_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, nfl = root / "competition", root / "nflverse"
            data.mkdir()
            nfl.mkdir()
            pd.DataFrame([
                {"nfl_id": "1", "nfl_position": "WR"},
                {"nfl_id": "2", "nfl_position": "WR"},
                {"nfl_id": "3", "nfl_position": "CB"},
            ]).to_csv(data / "players.csv", index=False)
            pd.DataFrame([
                {"nfl_id": "1", "gsis_id": "w1"},
                {"nfl_id": "2", "gsis_id": "w2"},
                {"nfl_id": "3", "gsis_id": "d1"},
            ]).to_csv(nfl / "players.csv", index=False)
            pd.DataFrame([
                {"game_id": f"g{year}", "season": year, "season_type": "REG"}
                for year in [2023, 2024, 2025]
            ]).to_csv(data / "games.csv", index=False)
            rows = []
            participation = {2023: [], 2024: [], 2025: []}

            def add_play(year, play, players, player_list, positions, nfl_team="LAR"):
                for player in players:
                    rows.append({
                        "game_id": f"g{year}", "play_id": play, "nfl_id": player,
                        "team_abbr": "LAR", "possession_team": "LAR",
                        "offense_formation": "SHOTGUN", "expected_points_added": 0.1,
                        "play_nullified_by_penalty": "N",
                    })
                participation[year].append({
                    "old_game_id": f"g{year}", "play_id": float(play),
                    "possession_team": nfl_team, "offense_players": player_list,
                    "offense_positions": positions,
                })

            add_play(2023, "1", ["1"], "q1;w1", "QB;WR")
            add_play(2024, "1", ["1"], "q2;w1", "QB;WR")
            add_play(2025, "1", ["1"], "q3;w1", "QB;WR", nfl_team="LA")
            add_play(2025, "2", ["1"], "q3;w2", "QB;WR", nfl_team="LA")
            add_play(2024, "2", ["1"], "w1", "WR")
            add_play(2025, "3", ["1", "2"], "q3;w1;w2", "QB;WR;WR", nfl_team="LA")
            pd.DataFrame(rows).to_csv(data / "player_play.csv", index=False)
            for year, values in participation.items():
                pd.DataFrame(values).to_parquet(nfl / f"participation_{year}.parquet")
            pairs, _, counts = build_candidate_rows(data, nfl)
            self.assertEqual(len(pairs), 3)
            self.assertEqual(counts["candidate_plays"], 5)
            self.assertEqual(counts["receiver_not_in_offense"], 1)
            self.assertEqual(counts["not_exactly_one_qb"], 1)
            self.assertEqual(counts["possession_mismatch"], 0)
            self.assertEqual(pairs["qb_gsis"].tolist(), ["q1", "q2", "q3"])

    def test_unseen_pair_is_not_labeled_as_known(self):
        rows = []
        for year, qb, wr in [(2023, "q1", "w1"), (2024, "q2", "w1"),
                             (2024, "q1", "w2"), (2025, "q2", "w2")]:
            rows.append({
                "game_id": str(year), "play_id": str(len(rows)),
                "season": year, "team_abbr": "A", "opponent": "B",
                "qb_gsis": qb, "wr_gsis": wr, "pair_id": f"{qb}/{wr}",
                "expected_points_added": 0.1, "quarter": 1, "down": 1,
                "yards_to_go": 10, "expected_points": 2.0, "offense_score_difference": 0,
                **{trait: 1.0 for trait in TRACKING_TRAITS},
            })
        results, groups, _, predictions = run_models(pd.DataFrame(rows))
        self.assertEqual(predictions["pair_group"].tolist(), ["new_pair_known_players"])
        self.assertEqual(groups["new_pair_known_players"]["pairs"], 1)
        self.assertTrue(np.isfinite(results["pair"]["test"]["rmse"]))


if __name__ == "__main__":
    unittest.main()
