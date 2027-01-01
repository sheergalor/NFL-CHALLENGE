"""Receiver Fit Card: a projection tool built only from components that replicated.

Layers
  1. Combine layer   - height, weight, 40-yard-dash tracking (plus position and planned
                       slot share) -> projected baseline separation at pass release, with
                       an interval from player-grouped cross-validation.
  2. Scheme layer    - route main effects and the replicated route x route interactions
                       -> how much a concept adds or subtracts for the focal route.
  3. Deployment layer- a planned route repertoire -> replicated positive synergy unlocked.

The projection is additive: player baseline + route effect + partner-route effect +
replicated interaction. Nothing player-specific enters the scheme layer, because no
Combine parameter was found to modulate it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from fixed_traits import build_traits, check_validity
from player_outcome_study import load_player_plays, player_seasons
from receiver_pair_audit import PLAY_KEY, read_columns


CARD_TRAITS = ["dash_max_speed", "dash_speed_1s", "combine_height", "combine_weight"]
POSITIONS = ("WR", "TE")
ALPHA = 10.0
REPLICATION_MIN_EFFECT = 0.15


def _effect_column(cells):
    """Use empirical-Bayes shrunk interactions when available (promotion-gate item 7)."""
    return "gamma_shrunk" if "gamma_shrunk" in cells.columns else "gamma_mean"


class ReceiverFitCard:
    def __init__(self, baseline, route_effects, cells, residual_sd, sample, partner_effects=None, outcome_layer=None):
        self.outcome_layer = outcome_layer
        self.effect_column = _effect_column(cells)
        self.baseline = baseline
        self.route_effects = route_effects
        self.partner_effects = partner_effects or {}
        self.cells = cells
        self.residual_sd = residual_sd
        self.sample = sample

    # ---------- fitting ----------
    @classmethod
    def fit(cls, data_dir, optionality_dir, player_output_dir, route_output_dir=Path("route-combination-output"),
            outcome_dir=Path("outcome-context-output")):
        traits, quality = build_traits(data_dir)
        check_validity(quality)
        plays = load_player_plays(data_dir)
        seasons = player_seasons(plays, traits, "receiver_separation")
        x, y = cls._design(seasons), seasons["outcome"].to_numpy()
        medians = seasons[CARD_TRAITS].median()
        model = Ridge(alpha=ALPHA).fit(x, y)
        cv = pd.read_csv(player_output_dir / "receiver_separation_player_seasons.csv")
        residual_sd = float(np.std(cv["outcome"] - cv["cv_role_plus_traits"]))
        baseline = {"coef": model.coef_.tolist(), "intercept": float(model.intercept_), "medians": medians.to_dict(),
                    "feature_names": cls._feature_names()}
        routes = read_columns(data_dir / "player_play.csv", [*PLAY_KEY, "nfl_id", "route_ran", "separation_at_pass_forward"],
                              dtype={c: "string" for c in [*PLAY_KEY, "nfl_id", "route_ran"]})
        routes = routes.merge(plays[[*PLAY_KEY, "nfl_id"]], on=[*PLAY_KEY, "nfl_id"]).merge(traits[["nfl_id", "nfl_position"]], on="nfl_id")
        routes = routes.loc[routes["nfl_position"].isin(POSITIONS) & routes["route_ran"].notna() & routes["separation_at_pass_forward"].notna()]
        overall = routes["separation_at_pass_forward"].mean()
        route_effects = (routes.groupby("route_ran")["separation_at_pass_forward"].mean() - overall).round(3).to_dict()
        cells = pd.read_csv(optionality_dir / "route_cells.csv")
        marginals = json.loads((route_output_dir / "results.json").read_text())["partner_route_marginal_yards"]
        partner_effects = {route: float(v["all"]) for route, v in marginals.items()}
        sample = {"player_seasons": len(seasons), "players": int(seasons["nfl_id"].nunique()),
                  "route_plays": len(routes), "replicated_cells": int(cells["replicated"].sum())}
        outcome_layer = json.loads((outcome_dir / "results.json").read_text()) if (outcome_dir / "results.json").is_file() else None
        return cls(baseline, route_effects, cells, residual_sd, sample, partner_effects, outcome_layer)

    @staticmethod
    def _feature_names():
        return [f"is_{p}" for p in POSITIONS] + ["slot_share"] + CARD_TRAITS

    @classmethod
    def _design(cls, frame, medians=None):
        cols = [frame["nfl_position"].eq(p).astype(float).to_numpy() for p in POSITIONS]
        cols.append(frame["slot_share"].astype(float).to_numpy())
        for trait in CARD_TRAITS:
            values = frame[trait].astype(float)
            fill = medians[trait] if medians is not None else values.median()
            cols.append(values.fillna(fill).to_numpy())
        return np.column_stack(cols)

    # ---------- persistence ----------
    def save(self, path):
        payload = {"baseline": self.baseline, "route_effects": self.route_effects, "partner_effects": self.partner_effects, "residual_sd": self.residual_sd,
                   "outcome_layer": self.outcome_layer,
                   "sample": self.sample, "cells": self.cells.to_dict(orient="records")}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        return cls(payload["baseline"], payload["route_effects"], pd.DataFrame(payload["cells"]), payload["residual_sd"], payload["sample"],
                   payload.get("partner_effects"), payload.get("outcome_layer"))

    # ---------- layer 1: Combine -> baseline ----------
    def project_baseline(self, position, combine_height, combine_weight, dash_max_speed=None, dash_speed_1s=None, slot_share=0.3):
        if position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}")
        frame = pd.DataFrame([{"nfl_position": position, "slot_share": slot_share, "combine_height": combine_height,
                               "combine_weight": combine_weight, "dash_max_speed": dash_max_speed, "dash_speed_1s": dash_speed_1s}])
        x = self._design(frame, medians=self.baseline["medians"])
        point = float((x @ np.asarray(self.baseline["coef"]))[0] + self.baseline["intercept"])
        half = 1.96 * self.residual_sd
        return {"projected_separation_yards": round(point, 2), "interval_95": [round(point - half, 2), round(point + half, 2)],
                "imputed": [t for t in CARD_TRAITS if frame[t].isna().iloc[0]]}

    # ---------- layer 2: scheme ----------
    def concept_table(self, focal_route, replicated_only=True):
        cells = self.cells.loc[self.cells["route_ran"].eq(focal_route)]
        if replicated_only:
            cells = cells.loc[cells["replicated"]]
        columns = ["partner_route", "gamma_odd", "gamma_even", "gamma_mean", "plays"] + (["shrink_factor", "gamma_shrunk"] if "gamma_shrunk" in cells else [])
        table = cells[columns].copy()
        table["partner_main_effect_on_focal"] = table["partner_route"].map(self.partner_effects)
        table["pairing_interaction"] = table[self.effect_column]
        table = table.sort_values("pairing_interaction", ascending=False)
        return table.reset_index(drop=True)

    def project_in_concept(self, baseline_yards, focal_route, partner_route):
        cell = self.cells.loc[self.cells["route_ran"].eq(focal_route) & self.cells["partner_route"].eq(partner_route)]
        interaction = float(cell[self.effect_column].iloc[0]) if len(cell) and bool(cell["replicated"].iloc[0]) else 0.0
        route = self.route_effects.get(focal_route, 0.0)
        partner = self.partner_effects.get(partner_route, 0.0)
        return {"focal_route": focal_route, "partner_route": partner_route, "baseline": round(baseline_yards, 2),
                "route_effect": round(route, 2), "partner_main_effect": round(partner, 2), "replicated_interaction": round(interaction, 2),
                "projected_separation_yards": round(baseline_yards + route + partner + interaction, 2),
                "interaction_replicated": bool(interaction != 0.0)}

    # ---------- layer 3: deployment ----------
    def optionality(self, repertoire):
        col = self.effect_column
        positive = self.cells.loc[self.cells["replicated"] & self.cells[col].gt(0)]
        accessible = positive.loc[positive["route_ran"].isin(set(repertoire))]
        missing = positive.loc[~positive["route_ran"].isin(set(repertoire))].groupby("route_ran")[col].sum().sort_values(ascending=False)
        return {"repertoire": sorted(set(repertoire)), "accessible_replicated_positive_cells": len(accessible),
                "synergy_unlocked_yards": round(float(accessible[col].sum()), 2), "effect_estimate": col,
                "routes_that_would_unlock_most": {k: round(float(v), 2) for k, v in missing.head(3).items()},
                "concepts": accessible[["route_ran", "partner_route", col, "plays"]].sort_values(col, ascending=False).round(2).to_dict("records")}

    # ---------- layer 4: outcome context ----------
    def outcome_context(self, separation_yards, focal_route=None, coverage="ALL"):
        """Targets, completions, EPA and CPOE that a level of separation has historically carried.

        Bin rates come from all cohort route plays (targets for stage 2) with game-bootstrap
        intervals; the depth-specific completion probability comes from the stage-2 model
        holding route, coverage, situation and QB at typical values. Stage 2 is conditional
        on the quarterback's decision to target.
        """
        if self.outcome_layer is None:
            raise ValueError("Outcome layer not fitted; run outcome_context_layer.py first")
        layer = self.outcome_layer
        bins = layer["bins"]["separation"]
        edges = [0.0, 1.5, 3.0, 4.5, 7.0, 40.0]
        index = int(np.clip(np.digitize(separation_yards, edges[1:-1]), 0, len(bins) - 1))
        row = next(r for r in layer["curves"].get(coverage, layer["curves"]["ALL"]) if r["separation_bin"] == bins[index])
        result = {"separation_yards": round(float(separation_yards), 2), "separation_bin": bins[index], "coverage": coverage,
                  "target_rate": row.get("target_rate"), "target_rate_ci": row.get("target_rate_ci"),
                  "completion_when_targeted": row.get("completion"), "completion_ci": row.get("completion_ci"),
                  "epa_per_target": row.get("epa_per_target"), "epa_ci": row.get("epa_per_target_ci"),
                  "cpoe_when_targeted": row.get("cpoe"), "cpoe_ci": row.get("cpoe_ci"),
                  "note": "conditional on being targeted; EPA saturates near 3 yd while completion keeps rising"}
        if focal_route and focal_route in layer.get("route_depth_class", {}):
            depth = layer["route_depth_class"][focal_route]
            models = layer["models"]
            source = "partial_effect_by_depth_gbdt" if "partial_effect_by_depth_gbdt" in models else "partial_effect_by_depth"
            grid = [g for g in models[source] if g["depth"] == depth]
            logit_grid = [g for g in models["partial_effect_by_depth"] if g["depth"] == depth]
            if grid:
                xs = [g["separation"] for g in grid]
                result["route_depth_class"] = depth
                result["stage2_model"] = "calibrated monotonic GBDT" if source.endswith("gbdt") else "logistic"
                result["model_completion_at_depth"] = round(float(np.interp(separation_yards, xs, [g["completion_prob"] for g in grid])), 3)
                result["model_completion_at_depth_logistic"] = round(float(np.interp(separation_yards, [g["separation"] for g in logit_grid], [g["completion_prob"] for g in logit_grid])), 3)
                result["model_epa_at_depth"] = round(float(np.interp(separation_yards, [g["separation"] for g in logit_grid], [g["epa_per_target"] for g in logit_grid])), 3)
        return result

    def outcome_band(self, interval_95, focal_route=None, coverage="ALL"):
        low, high = (self.outcome_context(v, focal_route, coverage) for v in interval_95)
        return {"completion_when_targeted_range": [low["completion_when_targeted"], high["completion_when_targeted"]],
                "target_rate_range": [low["target_rate"], high["target_rate"]],
                "epa_per_target_range": [low["epa_per_target"], high["epa_per_target"]],
                "model_completion_at_depth_range": [low.get("model_completion_at_depth"), high.get("model_completion_at_depth")]}

    def card(self, name, position, combine_height, combine_weight, dash_max_speed=None, dash_speed_1s=None, slot_share=0.3, repertoire=()):
        base = self.project_baseline(position, combine_height, combine_weight, dash_max_speed, dash_speed_1s, slot_share)
        return {"name": name, "inputs": {"position": position, "height_in": combine_height, "weight_lb": combine_weight,
                                         "dash_max_speed_yd_s": dash_max_speed, "dash_speed_1s_yd_s": dash_speed_1s, "planned_slot_share": slot_share},
                "combine_layer": base,
                "scheme_layer": {route: self.concept_table(route).head(5).to_dict("records") for route in sorted(set(repertoire)) if route in set(self.cells["route_ran"])},
                "deployment_layer": self.optionality(repertoire) if repertoire else None,
                "outcome_layer": {"at_projection": self.outcome_context(base["projected_separation_yards"]),
                                  "across_band": self.outcome_band(base["interval_95"])} if self.outcome_layer else None,
                "caveats": ["Projection explains a modest share of between-receiver variance; the interval is wide by design (empirical coverage is conservative).",
                            f"Route-pair interactions use {self.effect_column}: empirical-Bayes shrinkage toward zero for sparse cells." if self.effect_column == "gamma_shrunk" else "Route-pair interactions are unshrunk cell means.",
                            "Scheme effects are properties of the route pairing and do not depend on the player's Combine profile.",
                            "Observational, 2023-25, cohort receivers only; pre-registered for 2026 validation."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--optionality-dir", type=Path, default=Path("optionality-output"))
    parser.add_argument("--player-output-dir", type=Path, default=Path("fixed-player-output"))
    parser.add_argument("--save", type=Path, default=Path("receiver_fit_card.json"))
    args = parser.parse_args()
    card = ReceiverFitCard.fit(args.data_dir, args.optionality_dir, args.player_output_dir)
    card.save(args.save)
    example = card.card("Example prospect", "WR", combine_height=70.0, combine_weight=185.0, dash_max_speed=11.3, dash_speed_1s=6.5,
                        slot_share=0.6, repertoire=["FLAT", "HITCH", "OUT", "SLANT", "CROSS"])
    print(json.dumps({"sample": card.sample, "residual_sd": round(card.residual_sd, 3), "example": example}, indent=2))


if __name__ == "__main__":
    main()
