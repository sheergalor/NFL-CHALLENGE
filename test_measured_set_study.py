import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from measured_set_study import (
    MeasuredSetNetwork, SetPreprocessor, attach_measured_players, run_models,
)
from offense_lineup_study import PHYSICAL_TRAITS, TARGET
from test_offense_lineup_study import example_row, lineup_players


def player(player_id, position, speed=5.0):
    values = (speed, 2.0, 3.0, 4.0, 4.5, 1.5, 72.0, 200.0)
    return {"id": player_id, "gsis_id": player_id, "position": position, "traits": values}


def sample_plays():
    rows = []
    for year in (2023, 2024, 2025):
        for i in range(8):
            ids = (f"p{i}", f"q{i}") if year != 2025 else (f"p{i}", f"new{i}")
            measured = [player(ids[0], "WR"), player(ids[1], "TE", speed=6.0)]
            row = example_row(lineup_players(i))
            row.update({
                "season": year, "game_id": f"{year}-{i // 2}", "play_id": str(i),
                TARGET: (i - 4) / 5, "measured_players": measured,
                "measured_count": 2, "measured_key": ";".join(sorted(ids)),
                "player_features": {item: 1.0 for item in ids},
            })
            rows.append(row)
    return pd.DataFrame(rows)


class MeasuredSetStudyTests(unittest.TestCase):
    def test_selection_and_lineup_membership(self):
        lineup = lineup_players()
        lineups = pd.DataFrame([
            {**example_row(lineup), "game_id": "g", "play_id": "1"},
            {**example_row(lineup), "game_id": "g", "play_id": "2",
             "tracked_TE_count": 0},
        ])
        rows = []
        for play_id, player_id, position in [("1", "p0", "WR"), ("1", "p1", "TE"), ("2", "p0", "WR")]:
            rows.append({
                "game_id": "g", "play_id": play_id, "nfl_id": player_id,
                "gsis_id": player_id, "nfl_position": position,
                **dict(zip(PHYSICAL_TRAITS, player(player_id, position)["traits"])),
            })
        measured = attach_measured_players(lineups, pd.DataFrame(rows))
        self.assertEqual(measured["play_id"].tolist(), ["1"])
        self.assertEqual(measured["measured_count"].tolist(), [2])
        self.assertEqual(set(measured["player_features"].iloc[0]), {"p0", "p1"})
        rows[1]["gsis_id"] = "not-in-lineup"
        with self.assertRaisesRegex(ValueError, "missing from lineup"):
            attach_measured_players(lineups, pd.DataFrame(rows))

    def test_unknown_player_and_training_only_scaling(self):
        plays = sample_plays()
        train = plays.loc[plays.season == 2023]
        test = plays.loc[plays.season == 2025]
        encoder = SetPreprocessor().fit(train)
        inputs = encoder.transform(test)
        self.assertEqual(inputs[1][0, 1].item(), 1)
        self.assertNotIn("new0", encoder.player_ids)
        self.assertTrue(torch.isfinite(inputs[3]).all())
        np.testing.assert_allclose(encoder.scaler.mean_[0], 5.5)

    def test_permutation_invariance_and_trait_ablation(self):
        plays = sample_plays()
        encoder = SetPreprocessor().fit(plays.loc[plays.season == 2023])
        inputs = encoder.transform(plays.iloc[:2])
        model = MeasuredSetNetwork(len(encoder.player_ids), inputs[0].shape[1], with_traits=False)
        model.eval()
        with torch.no_grad():
            prediction = model(*inputs)
            reverse = [inputs[0]] + [tensor.flip(1) for tensor in inputs[1:]]
            torch.testing.assert_close(prediction, model(*reverse))
            altered = list(inputs)
            altered[3] = altered[3] + 1000
            torch.testing.assert_close(prediction, model(*altered))

    def test_models_use_identical_plays_without_test_label_leakage(self):
        plays = sample_plays()
        torch.set_num_threads(2)
        with patch("measured_set_study.SEEDS", (11,)), \
             patch("measured_set_study.MAX_EPOCHS", 2), \
             patch("measured_set_study.BATCH_SIZE", 4):
            models, comparisons, groups, predictions = run_models(plays)
            changed = plays.copy()
            changed.loc[changed.season == 2025, TARGET] += 100
            _, _, _, changed_predictions = run_models(changed)
        self.assertEqual(len(models), 5)
        self.assertEqual(len(comparisons), 4)
        self.assertEqual(len(predictions), 8)
        self.assertEqual(sum(group["plays"] for group in groups.values()), 8)
        for name in models:
            with self.subTest(model=name):
                self.assertEqual(models[name]["test"]["plays"], 8)
                self.assertTrue(np.isfinite(predictions[name]).all())
                np.testing.assert_allclose(predictions[name], changed_predictions[name])


if __name__ == "__main__":
    unittest.main()
