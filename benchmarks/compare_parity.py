#!/usr/bin/env python3
"""Parity and speedup comparator for einavsel-rs (Rust release CLI vs Python oracle).

Runs:
  1. Rust `--release` CLI (`einavsel parity` on parity.csv, `einavsel bench` on scale.csv,
     and `einavsel estimate --mode aca` on $REAL_DATA_DIR/aca_marketplace_puf_real.csv).
  2. Independent Python oracle (`benchmarks/bench_python.py`).
  3. Exact-stream bootstrap SE parity check (replicating Rust's deterministic
     SplitMix64 + Xoshiro256** bootstrap indices in Python fed into NumPy estimators)
     so bootstrap SEs are verified to <= 1e-9 independently of PRNG algorithm choice,
     while also reporting Monte Carlo agreement against NumPy's PCG64 `default_rng(42)`.

Exits non-zero if any parity check exceeds tolerance (1e-9).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TOLERANCE = 1e-9
MASK64 = (1 << 64) - 1


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


class RustParityRng:
    """Exact replica of einavsel-core::rng::{SplitMix64, Rng} solely for matched-draw bootstrap SE parity."""

    def __init__(self, seed: int, stream_id: int) -> None:
        mixed = (
            ((seed * 0x9E37_79B9_7F4A_7C15) & MASK64)
            ^ _rotl((stream_id + 0xD1B5_4A32_D192_ED03) & MASK64, 27)
        ) & MASK64
        sm = mixed
        state = []
        for _ in range(4):
            sm = (sm + 0x9E37_79B9_7F4A_7C15) & MASK64
            z = sm
            z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
            z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
            state.append((z ^ (z >> 31)) & MASK64)
        if state == [0, 0, 0, 0]:
            state[0] = 0x9E37_79B9_7F4A_7C15
        self.state = state

    def next_u64(self) -> int:
        s = self.state
        result = (_rotl((s[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result

    def gen_range_usize(self, upper: int) -> int:
        threshold = (-upper) % upper
        while True:
            r = self.next_u64()
            if r >= threshold:
                return r % upper


def matched_stream_bootstrap_ses(
    csv_path: Path,
    efc_boot_reps: int = 200,
    bunch_boot_reps: int = 500,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Verify exact bootstrap SE math by feeding Rust's seed=2026 draw indices to NumPy."""
    df = pd.read_csv(csv_path)
    enrolled = df["enrolled"].to_numpy(dtype=np.float64)
    price = df["price"].to_numpy(dtype=np.float64)
    cost = np.where(enrolled == 1.0, df["cost"].to_numpy(dtype=np.float64), 0.0)
    instrument = df["instrument"].to_numpy(dtype=np.float64)
    spending = df["spending"].to_numpy(dtype=np.float64)
    n = len(enrolled)

    # 1. Bunching matched-stream residual bootstrap (only J=61 bins -> ultra fast).
    kink, bw, wmin, wmax, elo, ehi, qdeg = 2500.0, 50.0, 1000.0, 4000.0, 2400.0, 2600.0, 7
    p1, p2 = 0.25, 1.00
    d_min = math.ceil((wmin - kink) / bw - 1e-12)
    d_max = math.floor((wmax - kink) / bw + 1e-12)
    n_bins = d_max - d_min + 1
    centers = kink + np.arange(d_min, d_max + 1, dtype=np.float64) * bw
    d_obs = np.floor((spending - kink) * (1.0 / bw) + 0.5).astype(np.int64)
    counts = np.bincount(d_obs[(d_obs >= d_min) & (d_obs <= d_max)] - d_min, minlength=n_bins).astype(np.float64)
    eps = 1e-9 * bw
    is_excl = (centers >= elo - eps) & (centers <= ehi + eps)
    is_inc = ~is_excl
    u = (centers - kink) / float(np.max(np.abs(centers - kink)))
    x_full = np.vander(u, N=qdeg + 1, increasing=True)
    q_inc, r_inc = np.linalg.qr(x_full[is_inc], mode="reduced")
    proj = x_full @ np.linalg.solve(r_inc, q_inc.T)
    cf0 = proj @ counts[is_inc]
    resids = counts[is_inc] - cf0[is_inc]
    n_inc = int(is_inc.sum())
    df_b = n_inc - (qdeg + 1)
    adj_resids = math.sqrt(n_inc / df_b) * (resids - np.mean(resids))
    y_hi_mask = (centers[is_inc] > ehi + eps).astype(np.float64)
    base = np.where(is_excl, counts, cf0)

    b_idx = np.empty((bunch_boot_reps, n_bins), dtype=np.int64)
    for rep in range(bunch_boot_reps):
        rng = RustParityRng(seed, rep)
        for j in range(n_bins):
            b_idx[rep, j] = rng.gen_range_usize(n_inc)
    synth = base[None, :] + adj_resids[b_idx]
    synth_inc = synth[:, is_inc]
    cf0_b = synth_inc @ proj.T
    b0_b = np.sum(synth[:, is_excl] - cf0_b[:, is_excl], axis=1)
    y_hi_b = synth_inc * y_hi_mask[None, :]
    s_hi_b = np.sum(y_hi_b, axis=1)
    cf_hi_b = y_hi_b @ proj.T
    kappa_b = np.sum(cf_hi_b[:, is_excl], axis=1)
    cf_fin_b = cf0_b + (b0_b / (s_hi_b + kappa_b))[:, None] * cf_hi_b
    b_vals = np.sum(synth[:, is_excl] - cf_fin_b[:, is_excl], axis=1) / np.mean(cf_fin_b[:, is_excl], axis=1)
    dz_vals = b_vals * bw
    eps_lin_vals = (dz_vals / kink) / ((p2 - p1) / p1)
    eps_ex_vals = np.log(1.0 + dz_vals / kink) / math.log(p2 / p1)

    # 2. EFC 2SLS and OLS matched-stream bootstrap.
    efc_idx = np.empty((efc_boot_reps, n), dtype=np.int64)
    for rep in range(efc_boot_reps):
        rng = RustParityRng(seed, rep)
        for i in range(n):
            efc_idx[rep, i] = rng.gen_range_usize(n)

    def efc_boot_from_idx(use_iv: bool) -> dict[str, float]:
        from bench_python import solve_linear_efc_welfare

        ac_s = np.empty(efc_boot_reps, dtype=np.float64)
        peq = np.empty(efc_boot_reps, dtype=np.float64)
        wls = np.empty(efc_boot_reps, dtype=np.float64)
        sopt = np.empty(efc_boot_reps, dtype=np.float64)
        valid = 0
        for r0 in range(0, efc_boot_reps, 25):
            r1 = min(r0 + 25, efc_boot_reps)
            idx = efc_idx[r0:r1]
            y = enrolled[idx]
            p = price[idx]
            c = cost[idx]
            n_enr = y.sum(axis=1, keepdims=True)
            mp_d = p.mean(axis=1, keepdims=True)
            my_d = y.mean(axis=1, keepdims=True)
            mp_c = (p * y).sum(axis=1, keepdims=True) / n_enr
            mc_c = (c * y).sum(axis=1, keepdims=True) / n_enr
            if use_iv:
                z = instrument[idx]
                dz_d = z - z.mean(axis=1, keepdims=True)
                bd = np.sum(dz_d * (y - my_d), axis=1) / np.sum(dz_d * (p - mp_d), axis=1)
                dz_c = (z - (z * y).sum(axis=1, keepdims=True) / n_enr) * y
                bc = np.sum(dz_c * (c - mc_c), axis=1) / np.sum(dz_c * (p - mp_c), axis=1)
            else:
                dp_d = p - mp_d
                bd = np.sum(dp_d * (y - my_d), axis=1) / np.sum(dp_d * dp_d, axis=1)
                dp_c = (p - mp_c) * y
                bc = np.sum(dp_c * (c - mc_c), axis=1) / np.sum(dp_c * dp_c, axis=1)
            ad = my_d[:, 0] - bd * mp_d[:, 0]
            ac = mc_c[:, 0] - bc * mp_c[:, 0]
            for k in range(r1 - r0):
                if bd[k] < 0.0 and np.isfinite(ad[k]) and np.isfinite(ac[k]) and np.isfinite(bc[k]):
                    sol = solve_linear_efc_welfare(float(ad[k]), float(bd[k]), float(ac[k]), float(bc[k]))
                    ac_s[valid] = bc[k]
                    peq[valid] = sol["p_eq"]
                    wls[valid] = sol["welfare_loss"]
                    sopt[valid] = sol["optimal_subsidy"]
                    valid += 1
        return {
            "ac_slope_boot_se": float(np.std(ac_s[:valid], ddof=1)),
            "p_eq_boot_se": float(np.std(peq[:valid], ddof=1)),
            "welfare_loss_boot_se": float(np.std(wls[:valid], ddof=1)),
            "optimal_subsidy_boot_se": float(np.std(sopt[:valid], ddof=1)),
        }

    return {
        "bunching": {
            "se_b": float(np.std(b_vals, ddof=1)),
            "se_elasticity_exact": float(np.std(eps_ex_vals, ddof=1)),
            "se_elasticity_linear": float(np.std(eps_lin_vals, ddof=1)),
        },
        "efc": efc_boot_from_idx(use_iv=True),
        "efc_ols": efc_boot_from_idx(use_iv=False),
    }


def _find_rust_bin(override: str | None) -> Path:
    if override:
        p = Path(override)
        if p.exists():
            return p
        raise FileNotFoundError(f"Rust binary not found at {p}")
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "einavsel")
        candidates.append(Path(target_dir) / "release" / "einavsel-cli")
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "target" / "release" / "einavsel")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find release binary in {candidates}. Build with `cargo build --release`."
    )


def _compare_metric(
    name: str, rust_val: float, py_val: float, tol: float = TOLERANCE
) -> dict[str, Any]:
    abs_diff = abs(float(rust_val) - float(py_val))
    rel_diff = abs_diff / max(1.0, abs(float(py_val)))
    effective = min(abs_diff, rel_diff) if abs(float(py_val)) > 1e3 else abs_diff
    return {
        "metric": name,
        "rust": float(rust_val),
        "python": float(py_val),
        "abs_diff": abs_diff,
        "rel_diff": rel_diff,
        "passed": effective <= tol,
    }


def _compare_dict_section(
    prefix: str, rust_d: dict[str, Any], py_d: dict[str, Any], keys: list[str], out: list[dict[str, Any]]
) -> None:
    for k in keys:
        rv = rust_d.get(k)
        pv = py_d.get(k)
        if rv is None or pv is None:
            out.append(
                {
                    "metric": f"{prefix}.{k}",
                    "rust": rv,
                    "python": pv,
                    "abs_diff": float("inf") if rv != pv else 0.0,
                    "rel_diff": float("inf") if rv != pv else 0.0,
                    "passed": rv == pv,
                }
            )
        elif isinstance(rv, list) and isinstance(pv, list):
            for i, (ri, pi) in enumerate(zip(rv, pv)):
                out.append(_compare_metric(f"{prefix}.{k}[{i}]", ri, pi))
        else:
            out.append(_compare_metric(f"{prefix}.{k}", rv, pv))


def _run_with_peak_rss_mb(cmd: list[str]) -> float:
    """Run subprocess and return child peak RSS in MiB (Linux ru_maxrss in KiB)."""
    proc = subprocess.Popen(cmd)
    _, status, rusage = os.wait4(proc.pid, 0)
    if status != 0:
        raise subprocess.CalledProcessError(status, cmd)
    return float(rusage.ru_maxrss) / 1024.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust-bin", default=None)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--python-json", type=Path, default=Path(__file__).resolve().parent / "python_results.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "parity_summary.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--skip-python-run", action="store_true")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()

    rust_bin = _find_rust_bin(args.rust_bin)
    bench_dir = Path(__file__).resolve().parent
    parity_csv = args.data_dir / "parity.csv"
    scale_csv = args.data_dir / "scale.csv"
    rust_parity_json = bench_dir / "rust_parity.json"
    rust_scale_json = bench_dir / "rust_scale.json"
    rust_aca_json = bench_dir / "rust_real_aca.json"

    # 1. Run Python benchmark oracle (unless reused).
    if not args.skip_python_run or not args.python_json.exists():
        subprocess.run(
            [
                sys.executable,
                str(bench_dir / "bench_python.py"),
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(args.python_json),
                "--scale-runs",
                str(args.runs),
            ],
            check=True,
        )

    # 2. Run Rust release CLI on parity.csv and scale.csv (measuring child peak RSS).
    rust_parity_rss_mb = _run_with_peak_rss_mb(
        [str(rust_bin), "parity", "--input", str(parity_csv), "--output", str(rust_parity_json), "--quiet"]
    )
    rust_scale_rss_mb = _run_with_peak_rss_mb(
        [
            str(rust_bin),
            "bench",
            "--input",
            str(scale_csv),
            "--runs",
            str(args.runs),
            "--output",
            str(rust_scale_json),
            "--quiet",
        ]
    )

    py_res = json.loads(args.python_json.read_text(encoding="utf-8"))
    rs_par = json.loads(rust_parity_json.read_text(encoding="utf-8"))
    rs_scl = json.loads(rust_scale_json.read_text(encoding="utf-8"))

    # 3. Deterministic point-estimate & delta-method parity checks (tol <= 1e-9).
    checks: list[dict[str, Any]] = []
    efc_keys = [
        "demand_intercept",
        "demand_slope",
        "ac_intercept",
        "ac_slope",
        "demand_r2",
        "ac_r2",
        "ac_slope_at_eq",
        "ac_slope_se",
        "p_eq",
        "p_eq_se",
        "q_eq",
        "q_eq_se",
        "p_eff",
        "p_eff_se",
        "q_eff",
        "q_eff_se",
        "mc_at_eq",
        "welfare_loss",
        "welfare_loss_se",
        "optimal_subsidy",
        "optimal_subsidy_se",
        "second_best_subsidy",
    ]
    _compare_dict_section("parity.efc_2sls", rs_par["efc"], py_res["parity"]["efc"], efc_keys + ["first_stage_f", "first_stage_robust_f", "first_stage_p_value"], checks)
    _compare_dict_section("parity.efc_ols", rs_par["efc_ols"], py_res["parity"]["efc_ols"], efc_keys, checks)

    bunch_keys = [
        "total_in_window",
        "r_squared",
        "rmse",
        "poly_coeffs",
        "integration_shift_factor",
        "mass_conservation_error",
        "excess_count",
        "counterfactual_height",
        "excess_mass_b",
        "delta_z",
        "elasticity_exact",
        "elasticity_linear",
        "elasticity_dynamic",
    ]
    _compare_dict_section(
        "parity.bunching",
        rs_par["bunching"],
        py_res["parity"]["bunching"],
        bunch_keys + ["iterative_excess_count", "iterative_shift_factor", "closed_vs_iterative_diff"],
        checks,
    )
    # Cross-check Rust closed-form integration constraint directly against Python iterative Chetty-Kleven.
    checks.append(_compare_metric("parity.bunching.closed_vs_py_iterative_excess_count", rs_par["bunching"]["excess_count"], py_res["parity"]["bunching"]["iterative_excess_count"]))
    checks.append(_compare_metric("parity.bunching.closed_vs_py_iterative_shift_factor", rs_par["bunching"]["integration_shift_factor"], py_res["parity"]["bunching"]["iterative_shift_factor"]))

    # Scale dataset deterministic parity (confirm no drift at N=100,000).
    _compare_dict_section(
        "scale.efc_2sls",
        rs_scl["efc"],
        py_res["scale"]["efc"],
        efc_keys + ["first_stage_f", "first_stage_robust_f", "first_stage_p_value"],
        checks,
    )
    _compare_dict_section("scale.bunching", rs_scl["bunching"], py_res["scale"]["bunching"], bunch_keys, checks)

    # Analytic identities parity.
    rs_ai = rs_par["analytic_identities"]
    py_ai = py_res["parity"]["analytic_identities"]
    _compare_dict_section("analytic.efc_closed_form", rs_ai["efc_closed_form"], py_ai["efc_closed_form"], ["p_eq", "q_eq", "p_eff", "q_eff", "welfare_loss", "optimal_subsidy"], checks)
    _compare_dict_section("analytic.mh_linear_ce", rs_ai["moral_hazard_linear_ce"], py_ai["moral_hazard_linear_ce"], ["actuarial_risk_transfer", "moral_hazard_surplus", "risk_protection_surplus", "net_ce_gain", "behavioral_insurer_cost_jump", "part_d_kink_spending"], checks)
    checks.append(_compare_metric("analytic.notch_structural_elasticity", rs_ai["notch_structural_elasticity"], py_ai["notch_structural_elasticity"]))

    aca_keys = [
        "total_member_months",
        "state_avg_premium",
        "adjusted_premium_base",
        "hcrp_charge_rate",
        "rc_total_collections",
        "rc_total_statutory_payouts",
        "rc_proration_factor",
    ]
    aca_zero_sum_keys = [
        "ra_zero_sum_residual",
        "hcrp_zero_sum_residual",
        "rc_net_fiscal_outlay",
    ]

    def _check_aca_zero_sum(prefix: str, rust_a: dict[str, Any], py_a: dict[str, Any]) -> None:
        pool_scale = float(rust_a["total_member_months"]) * float(rust_a["state_avg_premium"])
        for zk in aca_zero_sum_keys:
            rv = float(rust_a[zk])
            pv = float(py_a[zk])
            abs_d = abs(rv - pv)
            rel_pool = abs_d / max(1.0, pool_scale)
            checks.append(
                {
                    "metric": f"{prefix}.{zk}_rel_pool",
                    "rust": rv,
                    "python": pv,
                    "abs_diff": abs_d,
                    "rel_diff": rel_pool,
                    "passed": (rel_pool <= args.tolerance) and (abs(rv) / max(1.0, pool_scale) <= 1e-12),
                }
            )

    _compare_dict_section("analytic.aca_4plan", rs_ai["aca_four_plan_transfers"], py_ai["aca_four_plan_transfers"], aca_keys, checks)
    _check_aca_zero_sum("analytic.aca_4plan", rs_ai["aca_four_plan_transfers"], py_ai["aca_four_plan_transfers"])
    for rp, pp in zip(rs_ai["aca_four_plan_transfers"]["plan_transfers"], py_ai["aca_four_plan_transfers"]["plan_transfers"]):
        _compare_dict_section(
            f"analytic.aca_4plan.{rp['plan_id']}",
            rp,
            pp,
            ["market_share", "relative_risk_index", "relative_rating_index", "ra_transfer_pmpm", "ra_transfer_total", "hcrp_transfer_total", "rc_cost_ratio", "rc_transfer_realized", "margin_pre_transfer", "margin_post_transfer"],
            checks,
        )

    for reg in ["full_model", "homogeneous_omega", "zero_correlation", "zero_moral_hazard"]:
        _compare_dict_section(
            f"analytic.mh_decomp.{reg}",
            rs_ai["moral_hazard_decomposition"][reg],
            py_ai["moral_hazard_decomposition"][reg],
            ["plan_shares", "plan_avg_costs", "equilibrium_premiums", "mean_total_spending", "mean_certainty_equivalent", "social_welfare"],
            checks,
        )
    _compare_dict_section(
        "analytic.mh_decomp",
        rs_ai["moral_hazard_decomposition"],
        py_ai["moral_hazard_decomposition"],
        ["selection_on_moral_hazard_share", "smh_welfare_loss"],
        checks,
    )

    # Real CMS ACA Marketplace PUF parity check.
    real_dir = os.environ.get("REAL_DATA_DIR")
    real_aca_summary: dict[str, Any] | None = None
    if real_dir and "real_aca_puf" in py_res:
        puf_path = Path(real_dir) / "aca_marketplace_puf_real.csv"
        if puf_path.exists():
            subprocess.run(
                [str(rust_bin), "estimate", "--input", str(puf_path), "--mode", "aca", "--output", str(rust_aca_json), "--quiet"],
                check=True,
            )
            rs_aca = json.loads(rust_aca_json.read_text(encoding="utf-8"))
            py_aca = py_res["real_aca_puf"]
            _compare_dict_section("real_aca_puf", rs_aca["aca"], py_aca["aca"], aca_keys, checks)
            _check_aca_zero_sum("real_aca_puf", rs_aca["aca"], py_aca["aca"])
            for rp, pp in zip(rs_aca["aca"]["plan_transfers"], py_aca["aca"]["plan_transfers"]):
                _compare_dict_section(
                    f"real_aca_puf.{rp['plan_id']}",
                    rp,
                    pp,
                    ["ra_transfer_pmpm", "ra_transfer_total", "hcrp_transfer_total", "rc_transfer_realized"],
                    checks,
                )
            real_aca_summary = {
                "rust_elapsed_ms": rs_aca["elapsed_ms"],
                "python_elapsed_ms": py_aca["elapsed_ms"],
                "n_rows": rs_aca["n_rows"],
                "ra_zero_sum_residual_rust": rs_aca["aca"]["ra_zero_sum_residual"],
            }

    # 4. Matched-stream exact bootstrap SE parity checks (tol <= 1e-9).
    matched_boot = matched_stream_bootstrap_ses(parity_csv, efc_boot_reps=200, bunch_boot_reps=500, seed=2026)
    _compare_dict_section("parity.bunching_boot_exact_stream", rs_par["bunching"], matched_boot["bunching"], ["se_b", "se_elasticity_exact", "se_elasticity_linear"], checks)
    _compare_dict_section("parity.efc_2sls_boot_exact_stream", rs_par["efc"], matched_boot["efc"], ["ac_slope_boot_se", "p_eq_boot_se", "welfare_loss_boot_se", "optimal_subsidy_boot_se"], checks)
    _compare_dict_section("parity.efc_ols_boot_exact_stream", rs_par["efc_ols"], matched_boot["efc_ols"], ["ac_slope_boot_se", "p_eq_boot_se", "welfare_loss_boot_se", "optimal_subsidy_boot_se"], checks)

    # Also report independent PCG64 (default_rng(42)) vs Xoshiro256** (seed=2026) bootstrap SEs for transparency.
    mc_bootstrap_comparison = {
        "note": "Independent RNG streams (Rust Xoshiro256** seed=2026 vs NumPy PCG64 seed=42); expected MC diff ~ SE/sqrt(2B).",
        "parity_bunching_se_b": {
            "rust": rs_par["bunching"]["se_b"],
            "python_pcg64": py_res["parity"]["bunching"]["se_b"],
            "rel_diff": abs(rs_par["bunching"]["se_b"] - py_res["parity"]["bunching"]["se_b"]) / max(1e-12, abs(py_res["parity"]["bunching"]["se_b"])),
        },
        "parity_efc_welfare_loss_boot_se": {
            "rust": rs_par["efc"]["welfare_loss_boot_se"],
            "python_pcg64": py_res["parity"]["efc"]["welfare_loss_boot_se"],
            "rel_diff": abs(rs_par["efc"]["welfare_loss_boot_se"] - py_res["parity"]["efc"]["welfare_loss_boot_se"]) / max(1e-12, abs(py_res["parity"]["efc"]["welfare_loss_boot_se"])),
        },
        "scale_bunching_se_b": {
            "rust": rs_scl["bunching"]["se_b"],
            "python_pcg64": py_res["scale"]["bunching"]["se_b"],
            "rel_diff": abs(rs_scl["bunching"]["se_b"] - py_res["scale"]["bunching"]["se_b"]) / max(1e-12, abs(py_res["scale"]["bunching"]["se_b"])),
        },
        "scale_efc_welfare_loss_boot_se": {
            "rust": rs_scl["efc"]["welfare_loss_boot_se"],
            "python_pcg64": py_res["scale"]["efc"]["welfare_loss_boot_se"],
            "rel_diff": abs(rs_scl["efc"]["welfare_loss_boot_se"] - py_res["scale"]["efc"]["welfare_loss_boot_se"]) / max(1e-12, abs(py_res["scale"]["efc"]["welfare_loss_boot_se"])),
        },
    }

    failed = [c for c in checks if not c["passed"]]
    max_abs = max((c["abs_diff"] for c in checks if math.isfinite(c["abs_diff"])), default=0.0)
    max_rel = max((c["rel_diff"] for c in checks if math.isfinite(c["rel_diff"])), default=0.0)

    rs_scale_med = float(rs_scl["median_ms"])
    rs_scale_comp = float(rs_scl["warm_compute_median_ms"])
    py_scale_med = float(py_res["scale"]["median_ms"])
    py_scale_comp = float(py_res["scale"]["warm_compute_median_ms"])

    summary: dict[str, Any] = {
        "parity_status": "PASS" if not failed else "FAIL",
        "tolerance": args.tolerance,
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed),
        "checks_failed": len(failed),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "speedup": {
            "parity_e2e": {
                "rust_ms": rs_par["elapsed_ms"],
                "python_ms": py_res["parity"]["elapsed_ms"],
                "speedup_x": py_res["parity"]["elapsed_ms"] / rs_par["elapsed_ms"],
            },
            "scale_e2e_median": {
                "n_rows": rs_scl["n_rows"],
                "threads": rs_scl["threads"],
                "rust_ms": rs_scale_med,
                "python_ms": py_scale_med,
                "speedup_x": py_scale_med / rs_scale_med,
            },
            "scale_compute_median": {
                "rust_ms": rs_scale_comp,
                "python_ms": py_scale_comp,
                "speedup_x": py_scale_comp / rs_scale_comp,
            },
            "rust_parity_peak_rss_mb": rust_parity_rss_mb,
            "rust_scale_peak_rss_mb": rust_scale_rss_mb,
            "python_peak_rss_mb": py_res["peak_rss_mb"],
            "memory_ratio_py_over_rust": py_res["peak_rss_mb"] / max(1e-6, rust_scale_rss_mb),
        },
        "real_aca_puf": real_aca_summary,
        "headline_parity": {
            k: next(c for c in checks if c["metric"] == k)
            for k in [
                "parity.efc_2sls.welfare_loss",
                "parity.efc_2sls.p_eq",
                "parity.efc_2sls.optimal_subsidy",
                "parity.efc_2sls_boot_exact_stream.welfare_loss_boot_se",
                "parity.bunching.excess_mass_b",
                "parity.bunching.elasticity_exact",
                "parity.bunching_boot_exact_stream.se_b",
                "scale.efc_2sls.welfare_loss",
                "scale.bunching.excess_mass_b",
            ]
        },
        "mc_bootstrap_comparison": mc_bootstrap_comparison,
        "failures": failed[:20],
    }

    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
