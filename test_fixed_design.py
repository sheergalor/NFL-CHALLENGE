import unittest

import numpy as np
import pandas as pd

from fixed_traits import check_validity, summarize_dash
from pair_synergy_study import find_pairs, pair_effects, standardized_outcomes
from player_outcome_study import OUTCOMES, grouped_cv_predictions, player_seasons


def dash_frames(speeds, start="2024-03-01T10:00:00"):
    times = pd.date_range(start, periods=len(speeds), freq="100ms")
    return pd.DataFrame({"time": times, "s": speeds})


class FixedTraitTests(unittest.TestCase):
    def test_dash_summary_measures_peak_and_one_second_burst(self):
        # stationary for 0.5 s, then accelerates 1 yd/s per frame: 1 s after movement starts speed = 11
        speeds = [0.0] * 5 + list(range(1, 25))
        measures = summarize_dash(dash_frames(speeds))
        self.assertEqual(measures["dash_max_speed"], 24.0)
        self.assertEqual(measures["dash_speed_1s"], 11.0)
        self.assertIsNone(summarize_dash(dash_frames([0.0] * 12)))

    def test_validity_check_rejects_weak_speed_measure(self):
        good = {"convergent_validity": {"WR": {"players": 90, "corr_max_speed_vs_forty": -0.85}}}
        weak = {"convergent_validity": {"WR": {"players": 90, "corr_max_speed_vs_forty": -0.05}}}
        check_validity(good)
        with self.assertRaisesRegex(ValueError, "does not track"):
            check_validity(weak)


def synthetic_plays(n_players=12, plays_per_player=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_players):
        for i in range(plays_per_player):
            rows.append({
                "game_id": f"g{i // 10}", "play_id": str(i), "nfl_id": f"P{p}", "season": 2025,
                "week": i // 10 + 1, "lined_up_position": "WR",
                "separation_at_pass_forward": 3.0 + 0.5 * p + rng.normal(0, 0.3),
                "yac_over_expected": np.nan, "pressure_allowed": np.nan,
            })
    plays = pd.DataFrame(rows)
    traits = pd.DataFrame({
        "nfl_id": [f"P{p}" for p in range(n_players)], "nfl_position": "WR",
        "dash_max_speed": [10.0 + 0.1 * p for p in range(n_players)], "dash_speed_1s": 6.0,
        "forty": 4.5, "ten_yd_split": 1.5, "combine_height": 72.0, "combine_weight": 200.0,
        "vertical": 35.0, "broad_jump": 120.0, "three_cone": np.nan, "short_shuttle": np.nan,
    })
    return plays, traits


class PlayerOutcomeTests(unittest.TestCase):
    def test_player_seasons_apply_minimum_and_split_halves(self):
        plays, traits = synthetic_plays()
        frame = player_seasons(plays, traits, "receiver_separation")
        self.assertEqual(len(frame), 12)
        self.assertTrue(frame["plays"].ge(OUTCOMES["receiver_separation"]["min_plays"]).all())
        self.assertTrue(frame[["odd_weeks", "even_weeks"]].notna().all().all())
        short = plays.groupby("nfl_id").head(10)
        self.assertTrue(player_seasons(short, traits, "receiver_separation").empty)

    def test_grouped_cv_never_sees_the_same_player_in_train_and_test(self):
        plays, traits = synthetic_plays()
        frame = player_seasons(plays, traits, "receiver_separation")
        frame = pd.concat([frame, frame.assign(season=2024)], ignore_index=True)
        predictions, alphas = grouped_cv_predictions(frame, with_traits=True, repeats=2)
        self.assertEqual(len(predictions), len(frame))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(set(alphas) <= {0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0})
        # trait perfectly tracks the outcome across players, so held-out predictions should correlate strongly
        self.assertGreater(np.corrcoef(predictions, frame["outcome"])[0, 1], 0.8)


def two_receiver_scenario(seed, synergy=0.0):
    """P0 plays 0-119; P1 shares plays 0-59 with P0 and plays 60-119 alone."""
    plays, traits = synthetic_plays(n_players=2, plays_per_player=120, seed=seed)
    alone = plays["nfl_id"].eq("P1") & plays["play_id"].astype(int).ge(60)
    plays.loc[alone, "play_id"] = "x" + plays.loc[alone, "play_id"]
    shared = pd.to_numeric(plays["play_id"], errors="coerce").lt(60)
    plays.loc[shared, "separation_at_pass_forward"] += synergy
    return plays, traits


class PairSynergyTests(unittest.TestCase):
    def test_pair_effect_near_zero_when_players_are_additive(self):
        plays, traits = two_receiver_scenario(seed=1)
        pairs = find_pairs(plays, traits, "WR", "WR")
        self.assertEqual(len(pairs), 60)
        effects = pair_effects(pairs, standardized_outcomes(plays, traits))
        self.assertEqual(len(effects), 1)
        self.assertLess(abs(effects["effect"].iloc[0]), 0.5)
        self.assertTrue(effects[["effect_odd", "effect_even"]].notna().all().all())

    def test_three_cohort_receivers_are_not_a_pair(self):
        plays, traits = synthetic_plays(n_players=3, plays_per_player=20, seed=3)
        self.assertTrue(find_pairs(plays, traits, "WR", "WR").empty)

    def test_pair_effect_detects_injected_synergy(self):
        plays, traits = two_receiver_scenario(seed=2, synergy=2.0)
        pairs = find_pairs(plays, traits, "WR", "WR")
        effects = pair_effects(pairs, standardized_outcomes(plays, traits))
        self.assertGreater(effects["effect"].iloc[0], 1.0)
        self.assertGreater(effects["effect_odd"].iloc[0], 0.5)
        self.assertGreater(effects["effect_even"].iloc[0], 0.5)


if __name__ == "__main__":
    unittest.main()


class LeagueQbWrTests(unittest.TestCase):
    def _targets(self, synergy_pair=None, n=60, seed=0):
        from itertools import product
        rng = np.random.default_rng(seed)
        qb_skill = {"Q1": 5.0, "Q2": -5.0, "Q3": 2.0, "Q4": -2.0}
        wr_skill = {"W1": 3.0, "W2": 0.0, "W3": -3.0, "W4": 1.5, "W5": -1.5}
        rows = []
        for i, (qb, wr) in enumerate(product(qb_skill, wr_skill)):
            for k in range(n):
                y = qb_skill[qb] + wr_skill[wr] + rng.normal(0, 4)
                if synergy_pair == (qb, wr):
                    y += 10.0
                rows.append({"game_id": f"g{k}", "play_id": str(i * n + k), "season": 2025, "week": k % 17 + 1,
                             "half": "odd" if (k % 17 + 1) % 2 else "even", "qb": qb, "wr": wr, "cpoe": y})
        return pd.DataFrame(rows)

    def test_additive_players_give_near_zero_pair_effects(self):
        from league_qb_wr_synergy import leave_pair_out_effects
        effects = leave_pair_out_effects(self._targets(), "cpoe", 15, 15)
        self.assertEqual(len(effects), 20)
        self.assertLess(effects["effect"].abs().max(), 2.5)

    def test_injected_synergy_is_recovered_for_the_right_pair_only(self):
        from league_qb_wr_synergy import leave_pair_out_effects
        effects = leave_pair_out_effects(self._targets(synergy_pair=("Q1", "W2")), "cpoe", 15, 15)
        hit = effects.set_index(["qb", "wr"]).loc[("Q1", "W2"), "effect"]
        others = effects.loc[~(effects["qb"].eq("Q1") & effects["wr"].eq("W2")), "effect"]
        self.assertGreater(hit, 7.0)
        # neighbours sharing Q1 or W2 absorb some contamination, but far less than the true pair
        self.assertLess(others.abs().max(), hit / 2)

    def test_unidentifiable_pairs_are_excluded(self):
        from league_qb_wr_synergy import identifiable_pairs
        targets = self._targets()
        single_qb = targets.loc[~(targets["wr"].eq("W3") & targets["qb"].eq("Q2"))]
        pairs = identifiable_pairs(single_qb, 15, 15)
        single_qb = single_qb.loc[~(single_qb["wr"].eq("W3") & single_qb["qb"].isin(["Q3", "Q4"]))]
        pairs = identifiable_pairs(single_qb, 15, 15)
        # W3 now only ever has Q1, so (Q1, W3) is not identifiable; the other 16 pairs are
        self.assertNotIn(("Q1", "W3"), set(zip(pairs["qb"], pairs["wr"])))
        self.assertEqual(len(pairs), 16)


class RouteCombinationTests(unittest.TestCase):
    def _cells(self, interaction, seed=0):
        from itertools import product
        rng = np.random.default_rng(seed)
        own_effect = {"A": 0.5, "B": 0.0, "C": -0.5}
        partner_effect = {"A": 0.2, "B": 0.0, "C": -0.2}
        rows = []
        for own, partner in product(own_effect, partner_effect):
            base = own_effect[own] + partner_effect[partner] + interaction.get((own, partner), 0.0)
            rows.append({"route_ran": own, "partner_route": partner, "plays": 100,
                         "mean_odd": base + rng.normal(0, 0.02), "mean_even": base + rng.normal(0, 0.02),
                         "mean_all": base})
        return pd.DataFrame(rows)

    def test_marginal_removal_leaves_only_the_interaction(self):
        from route_combination_study import remove_marginals
        additive = remove_marginals(self._cells({}), "mean_all")
        self.assertLess(additive.abs().max(), 1e-6)
        with_interaction = remove_marginals(self._cells({("A", "C"): 1.0}), "mean_all")
        self.assertGreater(with_interaction[("A", "C")], 0.4)
        self.assertAlmostEqual(with_interaction.sum(), 0.0, places=6)

    def test_interaction_reliability_reports_stability(self):
        from route_combination_study import interaction_reliability
        result = interaction_reliability(self._cells({("A", "C"): 1.0, ("B", "A"): -0.6}))
        self.assertEqual(result["cells"], 9)
        self.assertGreater(result["odd_even_correlation"], 0.9)

    def test_shuffle_keeps_own_features_and_breaks_partner_link(self):
        from route_combination_study import shuffle_partner
        rows = pd.DataFrame({
            "route_ran": ["GO"] * 50 + ["FLAT"] * 50,
            "partner_route": ["POST"] * 25 + ["FLAT"] * 25 + ["GO"] * 25 + ["IN"] * 25,
            "partner_id": [str(i) for i in range(100)], "partner_alignment": "WR",
            "partner_vertical": 0.0, "partner_vertical_x_speed": 0.0,
            "partner_dash_max_speed": np.arange(100.0), "partner_dash_speed_1s": 0.0,
            "partner_combine_height": 0.0, "partner_combine_weight": 0.0,
        })
        shuffled = shuffle_partner(rows, seed=1)
        pd.testing.assert_series_equal(shuffled["route_ran"], rows["route_ran"])
        self.assertEqual(sorted(shuffled.loc[:49, "partner_route"].unique()), ["FLAT", "POST"])
        self.assertFalse(shuffled["partner_dash_max_speed"].equals(rows["partner_dash_max_speed"]))
        self.assertTrue((shuffled["route_pair"] == shuffled["route_ran"] + "|" + shuffled["partner_route"]).all())


class AdjacencyTests(unittest.TestCase):
    def test_adjacent_pairs_use_lateral_gap_on_the_same_line(self):
        from ol_adjacency_study import adjacent_pairs
        snaps = pd.DataFrame({
            "game_id": ["g"] * 4, "play_id": ["1"] * 4, "nfl_id": ["LT", "LG", "C", "WRfar"],
            "x": [30.0, 30.1, 30.0, 29.9], "y": [20.0, 21.6, 23.2, 35.0],
        })
        pairs = adjacent_pairs(snaps)
        found = set(zip(pairs["player_a"], pairs["player_b"]))
        self.assertEqual(found, {("LG", "LT"), ("C", "LG")})
        off_line = snaps.copy()
        off_line.loc[off_line["nfl_id"].eq("LG"), "x"] = 33.0
        self.assertTrue(adjacent_pairs(off_line).empty)


class AssignmentSwapTests(unittest.TestCase):
    def _plays(self):
        rows = []
        for i in range(6):
            rows.append({"game_id": "g", "play_id": f"a{i}", "season": 2025, "player_a": "A", "player_b": "B",
                         "concept": "FLAT|GO", "assignment": "a_first", "observed_total": 7.0, "pred_none": 6.0, "pred_traits": 6.8})
        for i in range(4):
            rows.append({"game_id": "g", "play_id": f"b{i}", "season": 2025, "player_a": "A", "player_b": "B",
                         "concept": "FLAT|GO", "assignment": "b_first", "observed_total": 5.0, "pred_none": 6.0, "pred_traits": 5.5})
        rows.append({"game_id": "g", "play_id": "c0", "season": 2025, "player_a": "A", "player_b": "C",
                     "concept": "FLAT|GO", "assignment": "a_first", "observed_total": 5.0, "pred_none": 5.0, "pred_traits": 5.0})
        return pd.DataFrame(rows)

    def test_swap_groups_require_both_assignments_and_compute_advantage(self):
        from assignment_swap_study import swap_groups
        groups = swap_groups(self._plays(), min_plays=3)
        self.assertEqual(len(groups), 1)
        row = groups.iloc[0]
        self.assertEqual((row["player_a"], row["player_b"], row["concept"]), ("A", "B", "FLAT|GO"))
        self.assertAlmostEqual(row["observed_total"], 2.0)
        self.assertAlmostEqual(row["pred_none"], 0.0)
        self.assertAlmostEqual(row["pred_traits"], 1.3)
        self.assertAlmostEqual(row["weight"], 1 / (1 / 6 + 1 / 4))
        self.assertTrue(swap_groups(self._plays(), min_plays=5).empty)

    def test_recommendation_gain_beats_random_only_when_signs_agree(self):
        from assignment_swap_study import recommendation_gain
        rng = np.random.default_rng(0)
        observed = np.array([2.0, -1.5, 1.0, -2.0, 0.5] * 8)
        weights = np.ones_like(observed)
        aligned = recommendation_gain(observed, observed.copy(), weights, rng)
        opposed = recommendation_gain(observed, -observed, weights, rng)
        self.assertAlmostEqual(aligned["gain_yards"], aligned["oracle_gain_yards"])
        self.assertLess(aligned["permutation_p_value"], 0.01)
        self.assertAlmostEqual(opposed["gain_yards"], -aligned["oracle_gain_yards"])
        self.assertGreater(opposed["permutation_p_value"], 0.9)


class OptionalityTests(unittest.TestCase):
    def _rows(self):
        from itertools import product
        rng = np.random.default_rng(0)
        rows = []
        # Pure interaction block: row and column means are zero, so nothing is absorbed by the marginals.
        pattern = {("FLAT", "GO"): 1.0, ("FLAT", "CORNER"): -1.0, ("HITCH", "GO"): -1.0, ("HITCH", "CORNER"): 1.0}
        for own, partner in product(["FLAT", "HITCH", "OUT"], ["GO", "CORNER", "OUT"]):
            for i in range(80):
                half = "odd" if i % 2 else "even"
                residual = pattern.get((own, partner), 0.0)
                rows.append({"route_ran": own, "partner_route": partner, "half": half, "game_id": f"g{i}",
                             "residual": residual + rng.normal(0, 0.05)})
        return pd.DataFrame(rows)

    def test_replicated_cells_and_crossfit_use_the_other_half(self):
        from optionality_study import attach_crossfit_gamma, cell_effects_by_half
        rows = self._rows()
        cells = cell_effects_by_half(rows, rows["residual"].to_numpy())
        self.assertEqual(len(cells), 9)
        flagged = set(zip(cells.loc[cells["replicated"], "route_ran"], cells.loc[cells["replicated"], "partner_route"]))
        self.assertEqual(flagged, {("FLAT", "GO"), ("FLAT", "CORNER"), ("HITCH", "GO"), ("HITCH", "CORNER")})
        frame = attach_crossfit_gamma(rows, cells)
        odd_rows = frame.loc[frame["half"].eq("odd") & frame["cell"].eq("FLAT|GO"), "gamma_crossfit"].unique()
        even_value = cells.set_index(["route_ran", "partner_route"]).loc[("FLAT", "GO"), "gamma_even"]
        self.assertEqual(len(odd_rows), 1)
        self.assertAlmostEqual(odd_rows[0], even_value)

    def test_optionality_counts_only_accessible_positive_replicated_cells(self):
        from optionality_study import optionality_scores
        cells = pd.DataFrame({
            "route_ran": ["FLAT", "FLAT", "GO", "HITCH"], "partner_route": ["GO", "CORNER", "OUT", "CORNER"],
            "gamma_mean": [0.5, -0.9, 0.2, 0.3], "replicated": [True, True, False, True], "plays": 100,
        })
        traits = pd.DataFrame({"nfl_id": ["P1", "P2"], "nfl_position": ["WR", "TE"],
                               "dash_max_speed": [11.0, 10.0], "dash_speed_1s": 6.0, "combine_height": 72.0,
                               "combine_weight": 200.0, "three_cone": np.nan, "short_shuttle": np.nan})
        repertoire = pd.Series({"P1": {"FLAT", "GO"}, "P2": {"HITCH"}})
        totals = pd.Series({"P1": 200, "P2": 100})
        halves = {"odd": pd.Series({"P1": 2, "P2": 1}), "even": pd.Series({"P1": 2, "P2": 1})}
        slot = pd.Series({"P1": 0.5, "P2": 0.9})
        frame = pd.DataFrame({p: [0.0, 1.0] for p in ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight", "three_cone", "short_shuttle", "slot_share"]})
        scores = optionality_scores(frame, cells, repertoire, totals, halves, slot, traits, coefficients={}).set_index("nfl_id")
        self.assertEqual(scores.loc["P1", "accessible_replicated_positive_cells"], 1)  # FLAT|GO only; GO|OUT not replicated
        self.assertAlmostEqual(scores.loc["P1", "accessible_positive_magnitude_yards"], 0.5)
        self.assertEqual(scores.loc["P2", "accessible_replicated_positive_cells"], 1)
        self.assertAlmostEqual(scores.loc["P2", "accessible_positive_magnitude_yards"], 0.3)


class TrajectoryEmbeddingTests(unittest.TestCase):
    def test_kinematic_profile_is_fixed_length_and_captures_a_turn(self):
        from trajectory_features import N_POINTS, SEQUENCE_CHANNELS, kinematic_profile
        times = pd.date_range("2025-09-01T13:00:00", periods=30, freq="100ms")
        direction = np.concatenate([np.full(15, 90.0), np.full(15, 180.0)])  # sharp 90-degree cut mid-route
        frames = pd.DataFrame({"time": times, "x": np.linspace(0, 10, 30), "y": np.linspace(0, 2, 30),
                               "s": np.linspace(1, 8, 30), "a": 2.0, "dir": direction})
        profile = kinematic_profile(frames)
        self.assertEqual(len(profile["vector"]), N_POINTS * len(SEQUENCE_CHANNELS))
        self.assertAlmostEqual(profile["duration"], 2.9)
        turn = profile["vector"][2 * N_POINTS:]
        self.assertGreater(turn.max(), 500)  # 90 degrees in 0.1 s
        self.assertLess(turn[:5].max(), 1e-6)
        self.assertIsNone(kinematic_profile(frames.head(5)))

    def test_combine_embedding_groups_route_and_dash_drills(self):
        from trajectory_embedding_study import EMBED_DIM, player_combine_embedding
        meta = pd.DataFrame({"nfl_id": ["P", "P", "P", "Q"],
                             "drill_type": ["SKILL_DRILLS_WR", "SKILL_DRILLS_WR", "FORTY_YARD_DASH", "SKILL_DRILLS_TE"]})
        encoded = np.vstack([np.full(EMBED_DIM, 1.0), np.full(EMBED_DIM, 3.0), np.full(EMBED_DIM, 10.0), np.full(EMBED_DIM, 5.0)])
        table = player_combine_embedding(meta, encoded)
        self.assertAlmostEqual(table.loc["P", "combine_route_e0"], 2.0)
        self.assertAlmostEqual(table.loc["P", "combine_dash_e0"], 10.0)
        self.assertAlmostEqual(table.loc["Q", "combine_route_e0"], 5.0)
        self.assertTrue(np.isnan(table.loc["Q", "combine_dash_e0"]))


class ReceiverFitCardTests(unittest.TestCase):
    def _card(self):
        from receiver_fit_card import CARD_TRAITS, ReceiverFitCard
        baseline = {"coef": [0.0, 0.5, 0.2, 0.1, 0.0, -0.02, -0.01], "intercept": 4.0,
                    "medians": {t: 0.0 for t in CARD_TRAITS}, "feature_names": []}
        cells = pd.DataFrame({"route_ran": ["FLAT", "FLAT", "GO"], "partner_route": ["GO", "CORNER", "OUT"],
                              "gamma_odd": [0.3, -0.7, 0.4], "gamma_even": [0.5, -1.1, -0.1], "gamma_mean": [0.4, -0.9, 0.15],
                              "replicated": [True, True, False], "plays": [100, 100, 100]})
        return ReceiverFitCard(baseline, {"FLAT": 1.5, "GO": -0.5}, cells, residual_sd=0.4, sample={}, partner_effects={"GO": 0.1, "CORNER": -0.06})

    def test_projection_is_additive_and_uses_replicated_interaction_only(self):
        card = self._card()
        base = card.project_baseline("WR", combine_height=10.0, combine_weight=20.0, dash_max_speed=1.0, dash_speed_1s=0.0, slot_share=0.5)
        self.assertAlmostEqual(base["projected_separation_yards"], round(4.0 + 0.1 + 0.1 - 0.2 - 0.2, 2))
        self.assertAlmostEqual(base["interval_95"][1] - base["interval_95"][0], 2 * 1.96 * 0.4, places=1)
        flat_go = card.project_in_concept(3.0, "FLAT", "GO")
        self.assertAlmostEqual(flat_go["projected_separation_yards"], 3.0 + 1.5 + 0.1 + 0.4)
        go_out = card.project_in_concept(3.0, "GO", "OUT")
        self.assertFalse(go_out["interaction_replicated"])
        self.assertAlmostEqual(go_out["projected_separation_yards"], 3.0 - 0.5)

    def test_optionality_counts_repertoire_and_suggests_missing_routes(self):
        card = self._card()
        result = card.optionality(["GO"])
        self.assertEqual(result["accessible_replicated_positive_cells"], 0)
        self.assertEqual(result["routes_that_would_unlock_most"], {"FLAT": 0.4})
        result = card.optionality(["FLAT", "GO"])
        self.assertEqual(result["accessible_replicated_positive_cells"], 1)
        self.assertAlmostEqual(result["synergy_unlocked_yards"], 0.4)
        imputed = card.project_baseline("TE", combine_height=10.0, combine_weight=20.0)
        self.assertEqual(set(imputed["imputed"]), {"dash_max_speed", "dash_speed_1s"})


class OutcomeContextTests(unittest.TestCase):
    def _targets(self):
        rng = np.random.default_rng(0)
        n = 1500
        sep = rng.uniform(0.2, 9, n)
        comp = (rng.uniform(size=n) < np.clip(0.3 + 0.07 * sep, 0, 0.95)).astype(int)
        week = rng.integers(1, 18, n)
        return pd.DataFrame({"separation_at_pass_forward": sep, "completed": comp, "week": week,
                             "half": np.where(week % 2 == 1, "odd", "even"), "season": 2025,
                             "sep_bin": pd.cut(sep, [0, 1.5, 3, 4.5, 7, 40], labels=["<1.5", "1.5-3", "3-4.5", "4.5-7", "7+"]).astype(str),
                             "depth_bin": "short", "game_id": [f"g{i % 30}" for i in range(n)]})

    def test_curve_reliability_recovers_a_monotone_curve(self):
        from outcome_context_layer import curve_reliability
        result = curve_reliability(self._targets())
        self.assertEqual(result["all_targets"]["bins"], 5)
        self.assertGreater(result["all_targets"]["odd_even_correlation"], 0.8)
        odd = result["all_targets"]["curve_odd"]
        self.assertLess(odd["<1.5"], odd["7+"])

    def test_card_outcome_layer_uses_bin_and_depth_model(self):
        from receiver_fit_card import ReceiverFitCard
        layer = {"bins": {"separation": ["<1.5", "1.5-3", "3-4.5", "4.5-7", "7+"]},
                 "curves": {"ALL": [{"separation_bin": b, "target_rate": 0.1 * (i + 1), "completion": 0.3 + 0.15 * i,
                                     "completion_ci": [0.3 + 0.15 * i - 0.02, 0.3 + 0.15 * i + 0.02], "epa_per_target": 0.05 * i, "cpoe": 2.0 * i}
                                    for i, b in enumerate(["<1.5", "1.5-3", "3-4.5", "4.5-7", "7+"])]},
                 "route_depth_class": {"FLAT": "short"},
                 "models": {"partial_effect_by_depth": [{"depth": "short", "separation": s, "completion_prob": 0.4 + 0.05 * s, "epa_per_target": 0.1 * s}
                                                        for s in (1.0, 3.0, 7.0)],
                            "partial_effect_by_depth_gbdt": [{"depth": "short", "separation": s, "completion_prob": 0.5 + 0.05 * s}
                                                             for s in (1.0, 3.0, 7.0)]}}
        card = ReceiverFitCard({"coef": [0.0] * 7, "intercept": 3.0, "medians": {}, "feature_names": []}, {}, pd.DataFrame(
            {"route_ran": [], "partner_route": [], "gamma_mean": [], "replicated": [], "plays": []}), 0.4, {}, {}, layer)
        out = card.outcome_context(3.4, "FLAT")
        self.assertEqual(out["separation_bin"], "3-4.5")
        self.assertAlmostEqual(out["completion_when_targeted"], 0.6)
        self.assertEqual(out["stage2_model"], "calibrated monotonic GBDT")
        self.assertAlmostEqual(out["model_completion_at_depth"], 0.5 + 0.05 * 3.4, places=3)
        self.assertAlmostEqual(out["model_completion_at_depth_logistic"], 0.4 + 0.05 * 3.4, places=3)
        band = card.outcome_band([1.0, 8.0])
        np.testing.assert_allclose(band["completion_when_targeted_range"], [0.3, 0.9])


class ShrinkageTests(unittest.TestCase):
    def test_noisy_sparse_cells_shrink_more_than_dense_consistent_cells(self):
        from cell_shrinkage import shrink_cells
        cells = pd.DataFrame({
            "route_ran": ["A", "B", "C", "D"], "partner_route": ["X", "X", "X", "X"],
            "gamma_odd": [0.50, 0.48, 0.90, -0.10], "gamma_even": [0.46, 0.52, -0.30, 0.10],
            "gamma_mean": [0.48, 0.50, 0.30, 0.00], "plays": [400, 300, 40, 60], "replicated": [True, True, False, False],
        })
        out = shrink_cells(cells)
        self.assertTrue((out["shrink_factor"].between(0, 1)).all())
        self.assertGreater(out.loc[0, "shrink_factor"], out.loc[2, "shrink_factor"])
        self.assertLess(abs(out.loc[2, "gamma_shrunk"]), abs(out.loc[2, "gamma_mean"]))
        self.assertAlmostEqual(out.loc[3, "gamma_shrunk"], 0.0)

    def test_card_prefers_shrunk_interaction_when_present(self):
        from receiver_fit_card import ReceiverFitCard
        cells = pd.DataFrame({"route_ran": ["FLAT"], "partner_route": ["GO"], "gamma_odd": [0.3], "gamma_even": [0.5],
                              "gamma_mean": [0.4], "gamma_shrunk": [0.25], "shrink_factor": [0.625], "replicated": [True], "plays": [100]})
        card = ReceiverFitCard({"coef": [0.0] * 7, "intercept": 3.0, "medians": {}, "feature_names": []}, {"FLAT": 1.0}, cells, 0.4, {}, {"GO": 0.1})
        self.assertEqual(card.effect_column, "gamma_shrunk")
        self.assertAlmostEqual(card.project_in_concept(3.0, "FLAT", "GO")["replicated_interaction"], 0.25)
        self.assertAlmostEqual(card.optionality(["FLAT"])["synergy_unlocked_yards"], 0.25)
