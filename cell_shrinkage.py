"""Empirical-Bayes shrinkage for route x route interaction cells (promotion-gate item 7).

Each cell's interaction estimate is a mean over a limited number of plays; the tail of the
raw matrix is inflated by sampling noise. Cells are shrunk toward zero by
tau^2 / (tau^2 + v_cell), where v_cell is the cell's sampling variance (pooled noise scaled
by 1/plays) and tau^2 is the between-cell signal variance (observed variance minus mean
sampling variance). The odd/even halves provide the noise estimate without refitting.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def shrink_cells(cells):
    """Add sampling variance, shrink factor and shrunk interaction to a route_cells table."""
    out = cells.copy()
    # A half-season estimate differs from the other half by noise only (under stability), so
    # var(half estimate) ~= mean((odd - even)^2) / 2 at the typical half-cell size; the full-cell
    # estimate averages two halves, so its variance is half that. Scale by plays.
    diff_sq = (out["gamma_odd"] - out["gamma_even"]) ** 2
    half_plays = out["plays"] / 2.0
    # pooled constant c such that var_half(cell) = c / half_plays
    c = float(np.average(diff_sq / 2.0 * half_plays, weights=half_plays))
    out["sampling_variance"] = (c / half_plays) / 2.0
    observed_var = float(out["gamma_mean"].var(ddof=1))
    tau_sq = max(observed_var - float(out["sampling_variance"].mean()), 0.0)
    out["shrink_factor"] = tau_sq / (tau_sq + out["sampling_variance"]) if tau_sq > 0 else 0.0
    out["gamma_shrunk"] = out["gamma_mean"] * out["shrink_factor"]
    out.attrs["tau"] = float(np.sqrt(tau_sq))
    out.attrs["pooled_noise_constant"] = c
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, default=Path("optionality-output/route_cells.csv"))
    args = parser.parse_args()
    cells = shrink_cells(pd.read_csv(args.cells))
    cells.to_csv(args.cells, index=False)
    rep = cells.loc[cells["replicated"]].sort_values("gamma_mean")
    print(f"tau (signal SD) = {cells.attrs['tau']:.3f} yd; mean shrink factor {cells['shrink_factor'].mean():.2f} "
          f"(replicated cells {rep['shrink_factor'].mean():.2f})")
    print(rep[["route_ran", "partner_route", "plays", "gamma_mean", "shrink_factor", "gamma_shrunk"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
