"""Figures for the Kaggle writeup, built from saved study outputs.

Each function returns a matplotlib Figure and optionally saves it. The notebook
calls these; the writeup embeds the saved PNGs.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from route_combination_study import remove_marginals


def _save(fig, output_dir, name):
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / name, dpi=160, bbox_inches="tight")
    return fig


def figure_feature_audit(data_dir, output_dir=None):
    """Peak speed in each drill family vs the official 40 time, by position."""
    players = pd.read_csv(data_dir / "players.csv", usecols=["nfl_id", "nfl_position"])
    forty = pd.read_csv(data_dir / "combine_results.csv", usecols=["nfl_id", "forty"])
    parts = []
    for chunk in pd.read_csv(data_dir / "combine_tracking.csv", usecols=["nfl_id", "entity_type", "drill_type", "event_id", "s"], chunksize=1_000_000):
        chunk = chunk.loc[chunk["entity_type"].eq("PLAYER")]
        parts.append(chunk.groupby(["nfl_id", "drill_type", "event_id"])["s"].max().reset_index())
    peaks = pd.concat(parts).groupby(["nfl_id", "drill_type", "event_id"])["s"].max().reset_index()
    per = peaks.groupby(["nfl_id", "drill_type"])["s"].median().unstack("drill_type").join(forty.set_index("nfl_id")).join(players.set_index("nfl_id"))
    rows = []
    for pos, drill in [("WR", "SKILL_DRILLS_WR"), ("TE", "SKILL_DRILLS_TE"), ("G", "SKILL_DRILLS_OL"), ("T", "SKILL_DRILLS_OL"), ("C", "SKILL_DRILLS_OL")]:
        sub = per.loc[per["nfl_position"].eq(pos)]
        for label, column in (("route / wave drills (used in studies 1-6)", drill), ("40-yard dash tracking (corrected)", "FORTY_YARD_DASH")):
            pair = sub[[column, "forty"]].dropna()
            if len(pair) >= 10:
                rows.append({"position": pos, "drill": label, "r": np.corrcoef(pair[column], pair["forty"])[0, 1], "n": len(pair)})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    positions = ["WR", "TE", "G", "T", "C"]
    width = 0.38
    for i, (label, colour) in enumerate([("route / wave drills (used in studies 1-6)", "#c0504d"), ("40-yard dash tracking (corrected)", "#1f77b4")]):
        vals = [table.loc[table["position"].eq(p) & table["drill"].eq(label), "r"].squeeze() for p in positions]
        ax.bar(np.arange(len(positions)) + (i - 0.5) * width, vals, width, label=label, color=colour)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(positions)), positions)
    ax.set_ylabel("corr(peak tracked speed, official 40 time)")
    ax.set_ylim(-1, 0.2)
    ax.set_title("Does the Combine tracking measure speed? Depends entirely on the drill")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, output_dir, "fig1_feature_audit.png"), table


def figure_separation(player_output_dir, output_dir=None):
    frame = pd.read_csv(player_output_dir / "receiver_separation_player_seasons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    halves = frame[["odd_weeks", "even_weeks"]].dropna()
    r = stats.pearsonr(halves["odd_weeks"], halves["even_weeks"])[0]
    axes[0].scatter(halves["odd_weeks"], halves["even_weeks"], s=18, alpha=0.7)
    lim = [halves.min().min() - 0.2, halves.max().max() + 0.2]
    axes[0].plot(lim, lim, "k--", lw=0.8)
    axes[0].set_xlabel("mean separation, odd weeks (yd)")
    axes[0].set_ylabel("mean separation, even weeks (yd)")
    axes[0].set_title(f"Separation is a stable player attribute\n(odd vs even weeks, r = {r:.2f}, n = {len(halves)} player-seasons)", fontsize=9)
    wr = frame.loc[frame["nfl_position"].eq("WR")].dropna(subset=["combine_weight"])
    rho = stats.spearmanr(wr["combine_weight"], wr["outcome"])[0]
    axes[1].scatter(wr["combine_weight"], wr["outcome"], s=18, alpha=0.7, label="WR player-seasons")
    te = frame.loc[frame["nfl_position"].eq("TE")].dropna(subset=["combine_weight"])
    axes[1].scatter(te["combine_weight"], te["outcome"], s=18, alpha=0.5, marker="^", label="TE player-seasons")
    axes[1].set_xlabel("Combine weight (lb)")
    axes[1].set_ylabel("mean separation at pass release (yd)")
    axes[1].set_title(f"Bigger receivers get less separation\n(within WR, Spearman rho = {rho:.2f}, p < 0.001)", fontsize=9)
    axes[1].legend(fontsize=8)
    return _save(fig, output_dir, "fig2_separation.png")


def figure_route_matrix(route_output_dir, output_dir=None):
    cells = pd.read_csv(route_output_dir / "route_pair_cells.csv")
    results = json.loads((route_output_dir / "results.json").read_text())
    odd = remove_marginals(cells, "mean_odd").rename("odd")
    even = remove_marginals(cells, "mean_even").rename("even")
    joined = pd.concat([odd, even], axis=1).dropna()
    fig = plt.figure(figsize=(12, 4.2))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 0.9], wspace=0.35)
    order = ["FLAT", "HITCH", "SLANT", "OUT", "IN", "CROSS", "CORNER", "POST", "GO"]
    vmax = 0.8
    for k, half in enumerate(("odd", "even")):
        ax = fig.add_subplot(grid[0, k])
        matrix = joined[half].unstack("partner_route").reindex(index=order, columns=order)
        im = ax.imshow(matrix.to_numpy(), cmap="RdBu", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(order)), order, rotation=60, fontsize=7)
        ax.set_yticks(range(len(order)), order, fontsize=7)
        ax.set_xlabel("partner's route", fontsize=8)
        if k == 0:
            ax.set_ylabel("focal receiver's route", fontsize=8)
        ax.set_title(f"route x route interaction, {half} weeks", fontsize=9)
    fig.colorbar(im, ax=fig.axes[:2], fraction=0.02, pad=0.02, label="residual separation (yd), marginals removed")
    ax = fig.add_subplot(grid[0, 2])
    interaction = results["route_interaction_reliability"]
    null = results["shuffle_control_interaction_reliability"]
    xs = np.linspace(-0.6, 0.8, 300)
    ax.plot(xs, stats.norm.pdf(xs, null["null_mean_r"], null["null_sd_r"]), color="grey", label=f"permutation null ({null['permutations']} shuffles)")
    ax.fill_between(xs, 0, stats.norm.pdf(xs, null["null_mean_r"], null["null_sd_r"]), color="grey", alpha=0.25)
    ax.axvline(interaction["odd_even_correlation"], color="#c0504d", lw=2, label=f"observed r = {interaction['odd_even_correlation']:.2f}\npermutation p = {null['permutation_p_value']:.3f}")
    ax.set_xlabel("odd/even r of interaction cells", fontsize=8)
    ax.set_yticks([])
    ax.set_title(f"replicates across halves ({interaction['cells']} cells)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    return _save(fig, output_dir, "fig3_route_matrix.png")


def figure_chemistry_null(league_output_dir, pair_output_dir, output_dir=None):
    qb = pd.read_csv(league_output_dir / "pair_effects_cpoe.csv").dropna(subset=["effect_odd", "effect_even"])
    results = json.loads((league_output_dir / "results.json").read_text())["outcomes"]["cpoe"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    axes[0].scatter(qb["effect_odd"], qb["effect_even"], s=14, alpha=0.6)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].axvline(0, color="k", lw=0.6)
    r = results["split_half"]["odd_even_correlation"]
    axes[0].set_xlabel("QB-receiver pair effect, odd weeks (CPOE points)")
    axes[0].set_ylabel("pair effect, even weeks")
    axes[0].set_title(f"QB-receiver 'chemistry' does not replicate\n{len(qb)} league pairs, r = {r:.2f}; shuffle control r = {results['shuffle_control']['split_half']['odd_even_correlation']:.2f}", fontsize=9)
    cohort = pd.read_csv(pair_output_dir / "pair_effects.csv")
    cohort = cohort.loc[cohort["pair_type"].ne("QB-WR")].dropna(subset=["effect_odd", "effect_even"])
    rc = stats.pearsonr(cohort["effect_odd"], cohort["effect_even"])[0]
    for ptype, group in cohort.groupby("pair_type"):
        axes[1].scatter(group["effect_odd"], group["effect_even"], s=18, alpha=0.7, label=f"{ptype} ({len(group)})")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].axvline(0, color="k", lw=0.6)
    axes[1].set_xlabel("cohort pair effect, odd weeks (z)")
    axes[1].set_ylabel("pair effect, even weeks (z)")
    axes[1].set_title(f"Receiver / line pairs: pooled r = {rc:.2f} (n = {len(cohort)})", fontsize=9)
    axes[1].legend(fontsize=7)
    return _save(fig, output_dir, "fig4_chemistry_null.png")


def figure_optionality(optionality_output_dir, output_dir=None):
    scores = pd.read_csv(optionality_output_dir / "optionality_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for pos, colour in (("WR", "#1f77b4"), ("TE", "#ff7f0e")):
        sub = scores.loc[scores["nfl_position"].eq(pos)]
        axes[0].hist(sub["accessible_positive_magnitude_yards"], bins=np.arange(0, 4.6, 0.3), alpha=0.6, label=f"{pos} (n = {len(sub)})", color=colour)
    axes[0].set_xlabel("replicated positive synergy unlocked by repertoire (yd)")
    axes[0].set_ylabel("receivers")
    axes[0].set_title("Strategic optionality is a role property", fontsize=9)
    axes[0].legend(fontsize=8)
    wr = scores.loc[scores["nfl_position"].eq("WR")]
    for ax_param, param, colour in ((axes[1], "slot_share", "#2ca02c"),):
        rho = stats.spearmanr(wr[param], wr["accessible_positive_magnitude_yards"])[0]
        ax_param.scatter(wr[param], wr["accessible_positive_magnitude_yards"], s=18, alpha=0.7, color=colour, label=f"slot share: rho = {rho:+.2f}")
    sub = wr.dropna(subset=["dash_max_speed"])
    rho_speed = stats.spearmanr(sub["dash_max_speed"], sub["accessible_positive_magnitude_yards"])[0]
    rho_weight = stats.spearmanr(wr["combine_weight"], wr["accessible_positive_magnitude_yards"])[0]
    axes[1].set_xlabel("share of snaps lined up in the slot (WR)")
    axes[1].set_ylabel("synergy unlocked (yd)")
    axes[1].set_title(f"Within WRs: deployment predicts it, the Combine does not\n(dash speed rho = {rho_speed:+.2f}, weight rho = {rho_weight:+.2f})", fontsize=9)
    axes[1].legend(fontsize=8)
    return _save(fig, output_dir, "fig5_optionality.png")


def figure_outcome_context(outcome_dir, output_dir=None):
    results = json.loads((outcome_dir / "results.json").read_text())
    rows = results["curves"]["ALL"]
    labels = [r["separation_bin"] for r in rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title, colour in ((axes[0], "completion", "completion when targeted", "#1f77b4"),
                                   (axes[1], "epa_per_target", "EPA per target", "#2ca02c")):
        y = np.array([r.get(key, np.nan) for r in rows])
        ci = np.array([r.get(f"{key}_ci", [np.nan, np.nan]) for r in rows])
        ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o-", color=colour, capsize=3)
        ax.set_xticks(x, labels)
        ax.set_xlabel("separation at pass release (yd)")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("rate")
    axes[1].axhline(0, color="k", lw=0.6)
    rel = results["curve_reliability"]["all_targets"]
    axes[0].text(0.03, 0.95, f"odd/even curve r = {rel['odd_even_correlation']:.2f}", transform=axes[0].transAxes, fontsize=8, va="top")
    axes[1].text(0.03, 0.95, "saturates near 3 yd", transform=axes[1].transAxes, fontsize=8, va="top")
    grid = pd.DataFrame(results["models"]["partial_effect_by_depth"])
    for depth, colour in (("short", "#9467bd"), ("intermediate", "#ff7f0e"), ("deep", "#d62728")):
        sub = grid.loc[grid["depth"].eq(depth)]
        axes[2].plot(sub["separation"], sub["completion_prob"], "o-", label=f"{depth} throws", color=colour)
    axes[2].set_xlabel("separation at pass release (yd)")
    axes[2].set_ylabel("model completion probability")
    axes[2].set_title("holding route, coverage, situation and QB fixed", fontsize=9)
    axes[2].legend(fontsize=8)
    fig.suptitle("What a yard of separation is worth (targets: 7,838 cohort receiver targets, 2023-25)", fontsize=10)
    return _save(fig, output_dir, "fig6_outcome_context.png")


def all_figures(data_dir, repo_dir, output_dir):
    repo_dir = Path(repo_dir)
    figure_feature_audit(data_dir, output_dir)
    figure_separation(repo_dir / "fixed-player-output", output_dir)
    figure_route_matrix(repo_dir / "route-combination-output", output_dir)
    figure_chemistry_null(repo_dir / "league-qb-wr-output", repo_dir / "fixed-pair-output", output_dir)
    figure_optionality(repo_dir / "optionality-output", output_dir)
    figure_outcome_context(repo_dir / "outcome-context-output", output_dir)


if __name__ == "__main__":
    import argparse
    import matplotlib
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--repo-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    all_figures(args.data_dir, args.repo_dir, args.output_dir)
    print(f"figures written to {args.output_dir}")
