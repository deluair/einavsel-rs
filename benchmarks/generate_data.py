#!/usr/bin/env python3
"""Deterministic data generator for einavsel-rs parity and scale benchmarks.

Generates two CSV datasets into benchmarks/data/ using fixed master seed = 42:
  - parity.csv (N = 5,000): moderate size for exact Rust/Python/R/Stata parity (<15s).
  - scale.csv  (N = 100,000): empirical PhD-scale Medicare Part D + EFC benchmark.

Both CSVs use the exact column schema expected by `einavsel`:
  enrolled,price,cost,instrument,spending

where `cost` is blank for non-enrollees (enrolled == 0), matching real insurer claims
data and `einavsel-core::io::CsvTable::column_optional_f64`.

Usage:
  python benchmarks/generate_data.py [--out-dir benchmarks/data] [--seed 42]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

MASTER_SEED = 42
PARITY_N = 5_000
SCALE_N = 100_000

# Medicare Part D Initial Coverage Limit (donut hole) kink benchmark parameters.
PART_D_KINK = 2500.0
PART_D_BIN_WIDTH = 50.0
PART_D_BUNCH_UPPER = 2820.0
PART_D_FRICTION_SHARE = 0.05


def _avoid_half_bin_edges(values: np.ndarray, kink: float, bin_width: float) -> np.ndarray:
    """Nudge values within 1e-4 of a half-bin boundary to eliminate cross-language edge ties."""
    rel = (values - kink) / bin_width
    dist_to_edge = np.abs((rel - 0.5) - np.round(rel - 0.5))
    mask = dist_to_edge < 2e-6  # < 1e-4 dollars at bin_width = 50
    if np.any(mask):
        values = values.copy()
        values[mask] += 0.01
    return values


def simulate_dataset(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate joint EFC (2010) selection + Medicare Part D bunching enrollee dataset.

    EFC (2010) DGP (with price endogeneity instrumented by exogenous shift z):
      z_i ~ Uniform(200, 800)
      u_i ~ Normal(0, 1)                   (unobserved cost/price shock)
      p_i = z_i + 15 * u_i + Normal(0, 10) (endogenous relative premium, PMPM)
      v_i ~ Uniform(0, 1000)               (willingness to pay)
      enrolled_i = 1[v_i >= p_i]
      c_i = 250 + 0.50 * v_i + 40 * u_i + Normal(0, 25)  (observed iff enrolled_i == 1)

      Population structural curves (at E[u_i] = 0):
        D(p)  = 1.0 - 0.001 * p
        AC(p) = 500 + 0.25 * p     (adverse selection: beta_C = +0.25 > 0)
        p_eq  = $666.67, Q_eq = 0.3333, p_eff = $500.00, Q_eff = 0.5000, DW = $6.9444/cap

    Medicare Part D donut-hole bunching DGP (convex kink at z* = $2,500, p1=0.25 -> p2=1.00):
      z0_i ~ LogNormal(mu=7.75, sigma=0.55)
      If z0_i in [2500, 2820] and not friction-constrained (95%):
        spending_i = 2500 + Normal(0, 18)
      Else:
        spending_i = z0_i
    """
    # 1. EFC (2010) demand, endogenous price, instrument, and realized insurer cost.
    instrument = rng.uniform(200.0, 800.0, size=n)
    shock_u = rng.normal(0.0, 1.0, size=n)
    price = instrument + 15.0 * shock_u + rng.normal(0.0, 10.0, size=n)
    wtp = rng.uniform(0.0, 1000.0, size=n)
    enrolled = (wtp >= price).astype(np.int64)
    raw_cost = 250.0 + 0.50 * wtp + 40.0 * shock_u + rng.normal(0.0, 25.0, size=n)
    # Round to 6 decimals before writing so CSV matches parsed f64 values cleanly.
    instrument = np.round(instrument, 6)
    price = np.round(price, 6)
    raw_cost = np.round(raw_cost, 6)
    cost = np.where(enrolled == 1, raw_cost, np.nan)

    # 2. Medicare Part D annual spending with convex donut-hole kink at $2,500.
    z0 = rng.lognormal(mean=7.75, sigma=0.55, size=n)
    in_bunch_band = (z0 >= PART_D_KINK) & (z0 <= PART_D_BUNCH_UPPER)
    has_friction = rng.random(size=n) < PART_D_FRICTION_SHARE
    bunch_spend = PART_D_KINK + rng.normal(0.0, 18.0, size=n)
    spending = np.where(in_bunch_band & (~has_friction), bunch_spend, z0)
    spending = np.maximum(spending, 0.0)
    spending = np.round(spending, 6)
    spending = _avoid_half_bin_edges(spending, PART_D_KINK, PART_D_BIN_WIDTH)

    # Re-verify Part D auto-detection quantiles match CLI `build_bunching_config`.
    q05, q95 = np.quantile(spending, [0.05, 0.95], method="linear")
    if not (q05 <= 1800.0 and 3200.0 <= q95 <= 50_000.0):
        raise ValueError(
            f"Generated spending quantiles (q05={q05:.2f}, q95={q95:.2f}) "
            "fall outside CLI Part D auto-detection band."
        )

    return pd.DataFrame(
        {
            "enrolled": enrolled,
            "price": price,
            "cost": cost,
            "instrument": instrument,
            "spending": spending,
        }
    )


def write_dataset(df: pd.DataFrame, path: Path) -> None:
    """Write CSV with exact 6-decimal numeric formatting and blank missing cost cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", na_rep="")


def summarize_real_data() -> None:
    """Report metadata for matching real CMS files in $REAL_DATA_DIR if present."""
    real_dir = os.environ.get("REAL_DATA_DIR")
    if not real_dir:
        return
    puf_path = Path(real_dir) / "aca_marketplace_puf_real.csv"
    if puf_path.exists():
        puf = pd.read_csv(puf_path, dtype=str, keep_default_na=False)
        n_pairs = puf.groupby(["StateCode", "IssuerId"]).ngroups
        print(
            f"Real CMS ACA PUF detected: {puf_path} "
            f"(rows={len(puf)}, unique_state_issuers={n_pairs})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Output directory for parity.csv and scale.csv",
    )
    parser.add_argument("--seed", type=int, default=MASTER_SEED, help="Master PRNG seed")
    parser.add_argument("--parity-n", type=int, default=PARITY_N, help="Rows in parity.csv")
    parser.add_argument("--scale-n", type=int, default=SCALE_N, help="Rows in scale.csv")
    args = parser.parse_args()

    ss = np.random.SeedSequence(args.seed)
    child_parity, child_scale = ss.spawn(2)

    parity_df = simulate_dataset(args.parity_n, np.random.default_rng(child_parity))
    scale_df = simulate_dataset(args.scale_n, np.random.default_rng(child_scale))

    parity_path = args.out_dir / "parity.csv"
    scale_path = args.out_dir / "scale.csv"
    write_dataset(parity_df, parity_path)
    write_dataset(scale_df, scale_path)

    for label, df, path in [
        ("parity", parity_df, parity_path),
        ("scale", scale_df, scale_path),
    ]:
        enr = int(df["enrolled"].sum())
        q05, q50, q95 = np.quantile(df["spending"], [0.05, 0.50, 0.95], method="linear")
        size_kb = path.stat().st_size / 1024.0
        print(
            f"[{label}] {path}: rows={len(df)}, enrolled={enr} ({100.0 * enr / len(df):.2f}%), "
            f"spending q05={q05:.2f} q50={q50:.2f} q95={q95:.2f}, size={size_kb:.1f} KB"
        )

    summarize_real_data()


if __name__ == "__main__":
    main()
