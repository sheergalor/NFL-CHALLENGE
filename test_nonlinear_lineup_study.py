import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from nonlinear_lineup_study import prepare_features, run_models
from offense_lineup_study import TARGET, add_lineup_features
from test_offense_lineup_study import example_row, lineup_players


def sample_plays():
    rows = []
    for year in (2023, 2024, 2025):
        for i in range(8):
            row = example_row(lineup_players(i + (20 if year == 2025 else 0)))
            row.update({
                "season": year, "game_id": f"{year}-{i // 2}", "play_id": str(i),
                TARGET: (i - 4) / 5,
            })
            rows.append(row)
    return add_lineup_features(pd.DataFrame(rows))


class NonlinearLineupTests(unittest.TestCase):
    def test_feature_ablation_and_unseen_players(self):
        plays = sample_plays()
        train = plays.loc[plays.season == 2023]
        validation = plays.loc[plays.season == 2024]
        test = plays.loc[plays.season == 2025]
        altered = test.copy()
        altered["WR_speed_p90"] = 9999
        history = pd.concat([train, validation])
        for with_traits in (False, True):
            original = prepare_features(train, validation, history, test, with_traits)[3]
            changed = prepare_features(train, validation, history, altered, with_traits)[3]
            difference = (original != changed).nnz
            self.assertEqual(difference > 0, with_traits)
            self.assertTrue(np.isfinite(original.data).all())

    def test_full_comparison_uses_all_test_plays(self):
        plays = sample_plays()
        network = [{"hidden_layer_sizes": (3,), "alpha": 1.0}]
        trees = [{"n_estimators": 2, "max_depth": 2, "min_samples_leaf": 2}]
        with patch("nonlinear_lineup_study.NETWORK_CONFIGS", network), \
             patch("nonlinear_lineup_study.NETWORK_SEEDS", (2027,)), \
             patch("nonlinear_lineup_study.TREE_CONFIGS", trees), \
             patch("nonlinear_lineup_study.MAX_EPOCHS", 2), \
             patch("nonlinear_lineup_study.BATCH_SIZE", 4):
            models, comparisons, groups, predictions = run_models(plays)
            changed = plays.copy()
            changed.loc[changed.season == 2025, TARGET] += 100
            _, _, _, changed_predictions = run_models(changed)
        self.assertEqual(len(models), 7)
        self.assertEqual(len(comparisons), 8)
        self.assertEqual(len(predictions), 8)
        self.assertEqual(sum(group["plays"] for group in groups.values()), 8)
        for name, result in models.items():
            with self.subTest(model=name):
                self.assertEqual(result["test"]["plays"], 8)
                self.assertTrue(np.isfinite(predictions[name]).all())
                np.testing.assert_allclose(predictions[name], changed_predictions[name])
        self.assertIn(models["network_with_traits_seed_2027"]["selected"]["best_epoch"], (1, 2))


if __name__ == "__main__":
    unittest.main()
