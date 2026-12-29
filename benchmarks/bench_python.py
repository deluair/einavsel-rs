#!/usr/bin/env python3
"""Independent vectorized Python reference & benchmark oracle for einavsel-rs.

Uses NumPy, SciPy, pandas, and statsmodels (no shared code with Rust) to compute:
  1. Einav, Finkelstein & Cullen (2010, QJE) 2SLS/IV & OLS demand D(p), AC(p), MC(p),
     equilibrium/efficient allocations, welfare loss, optimal subsidy, stacked HC1
     influence-function sandwich covariance, delta-method SEs, and vectorized bootstrap.
  2. Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015) polynomial
     counterfactual bunching estimator with exact closed-form & iterative integration
     constraints, static/dynamic elasticities, and vectorized residual bootstrap.
  3. CMS/HHS-HCC ACA Risk-Adjustment (45 CFR § 153.320), HCRP, and Section 1342
     budget-neutral prorated Risk Corridors (both 4-plan analytic benchmark and real
     CMS ACA Marketplace Service Area PUF CSV when available).
  4. Analytic EFRSC (2013, AER) linear coinsurance CE decomposition, 4-arm Medicare
     Part D kink utilization, Kleven & Waseem (2013) structural notch elasticity, and
     4-regime EFRSC (2013) selection-on-moral-hazard Gauss-Hermite decomposition.

Writes structured JSON results to benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize as opt
from scipy import special as sp
from scipy import stats

TIER_AV = {
    "bronze": 0.60,
    "silver": 0.70,
    "gold": 0.80,
    "platinum": 0.90,
    "catastrophic": 0.57,
}
TIER_IDF = {
    "bronze": 1.00,
    "silver": 1.03,
    "gold": 1.08,
    "platinum": 1.15,
    "catastrophic": 1.00,
}


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / 1024.0


# ---------------------------------------------------------------------------
# 1. Einav, Finkelstein & Cullen (2010, QJE)
# ---------------------------------------------------------------------------


def solve_linear_efc_welfare(
    alpha_d: float,
    beta_d: float,
    alpha_c: float,
    beta_c: float,
    admin_load: float = 0.0,
    conduct_param: float = 0.0,
) -> dict[str, Any]:
    """Exact closed-form linear EFC (2010) & Mahoney-Weyl (2017) welfare solution."""
    if beta_d >= 0.0:
        raise ValueError(f"beta_d must be negative, got {beta_d}")
    a_c = alpha_c + admin_load
    p_full = (1.0 - alpha_d) / beta_d
    p_choke = -alpha_d / beta_d

    def ac_at(p: float) -> float:
        return a_c + beta_c * p

    def mc_at(p: float) -> float:
        return (a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p

    def p_of_q(q: float) -> float:
        return (q - alpha_d) / beta_d

    def welfare_at_q(q: float) -> float:
        gap0 = p_of_q(0.0) - mc_at(p_of_q(0.0))
        gapq = p_of_q(q) - mc_at(p_of_q(q))
        return 0.5 * q * (gap0 + gapq)

    one_minus_bc = 1.0 - beta_c
    denom = (1.0 + conduct_param) * one_minus_bc
    if one_minus_bc > 1e-12 and denom > 1e-12:
        p_cand = (a_c - conduct_param * one_minus_bc * (alpha_d / beta_d)) / denom
        q_cand = alpha_d + beta_d * p_cand
        if 0.0 < q_cand < 1.0:
            p_eq, q_eq, eq_regime = p_cand, q_cand, "interior"
        elif q_cand >= 1.0:
            p_eq = ac_at(p_full) if conduct_param == 0.0 else p_full
            q_eq, eq_regime = 1.0, "full_coverage"
        else:
            p_eq, q_eq, eq_regime = p_choke, 0.0, "unravelled"
    else:
        rhs_full = (1.0 - conduct_param) * ac_at(p_full) + conduct_param * (
            mc_at(p_full) - 1.0 / beta_d
        )
        if rhs_full <= p_full:
            p_eq = ac_at(p_full) if conduct_param == 0.0 else p_full
            q_eq, eq_regime = 1.0, "full_coverage"
        else:
            p_eq, q_eq, eq_regime = p_choke, 0.0, "unravelled"

    if 1.0 - 2.0 * beta_c > 1e-12:
        p_cand = (a_c + alpha_d * beta_c / beta_d) / (1.0 - 2.0 * beta_c)
        q_cand = alpha_d + beta_d * p_cand
        if q_cand >= 1.0:
            p_eff, q_eff, eff_regime = p_full, 1.0, "full_coverage"
        elif q_cand <= 0.0:
            p_eff, q_eff, eff_regime = p_choke, 0.0, "unravelled"
        else:
            p_eff, q_eff, eff_regime = p_cand, q_cand, "interior"
    elif welfare_at_q(1.0) > 0.0:
        p_eff, q_eff, eff_regime = p_full, 1.0, "full_coverage"
    else:
        p_eff, q_eff, eff_regime = p_choke, 0.0, "unravelled"

    welfare_loss = max(0.0, welfare_at_q(q_eff) - welfare_at_q(q_eq))
    d_over_dp_eff = (alpha_d + beta_d * p_eff) / beta_d
    optimal_subsidy = (
        (1.0 - conduct_param) * ac_at(p_eff)
        + conduct_param * (mc_at(p_eff) - d_over_dp_eff)
        - p_eff
    )
    if beta_c > 1e-12:
        sel_regime = "adverse"
    elif beta_c < -1e-12:
        sel_regime = "advantageous"
    else:
        sel_regime = "neutral"

    return {
        "p_eq": float(p_eq),
        "q_eq": float(q_eq),
        "p_eff": float(p_eff),
        "q_eff": float(q_eff),
        "mc_at_eq": float(mc_at(p_eq)),
        "welfare_loss": float(welfare_loss),
        "optimal_subsidy": float(optimal_subsidy),
        "selection_regime": sel_regime,
        "eq_regime": eq_regime,
        "eff_regime": eff_regime,
    }


def _fit_ols_qr(w: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    q, r = np.linalg.qr(w, mode="reduced")
    beta = np.linalg.solve(r, q.T @ y)
    r_inv = np.linalg.solve(r, np.eye(r.shape[0]))
    bread = r_inv @ r_inv.T
    fitted = w @ beta
    resid = y - fitted
    scores = w * resid[:, None]
    tss = float(np.sum((y - np.mean(y)) ** 2))
    rss = float(np.sum(resid * resid))
    r2 = 0.0 if tss <= 1e-30 else float(np.clip(1.0 - rss / tss, -1.0, 1.0))
    return beta, bread, scores, r2


def _fit_2sls_qr(
    w: np.ndarray, z: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    qz, _ = np.linalg.qr(z, mode="reduced")
    w_hat = qz @ (qz.T @ w)
    qwh, rwh = np.linalg.qr(w_hat, mode="reduced")
    beta = np.linalg.solve(rwh, qwh.T @ y)
    r_inv = np.linalg.solve(rwh, np.eye(rwh.shape[0]))
    bread = r_inv @ r_inv.T
    # Structural residuals MUST use unprojected regressors W.
    fitted = w @ beta
    resid = y - fitted
    scores = w_hat * resid[:, None]
    tss = float(np.sum((y - np.mean(y)) ** 2))
    rss = float(np.sum(resid * resid))
    r2 = 0.0 if tss <= 1e-30 else float(np.clip(1.0 - rss / tss, -1.0, 1.0))
    return beta, bread, scores, r2


def _first_stage_diagnostics(p: np.ndarray, z_excl: np.ndarray) -> tuple[float, float, float]:
    n = len(p)
    z = np.column_stack([np.ones(n), z_excl])
    l_excl = z_excl.shape[1]
    k_tot = z.shape[1]

    qz, rz = np.linalg.qr(z, mode="reduced")
    b_u = np.linalg.solve(rz, qz.T @ p)
    rz_inv = np.linalg.solve(rz, np.eye(k_tot))
    bread_u = rz_inv @ rz_inv.T
    resid_u = p - z @ b_u
    rss_u = float(np.sum(resid_u * resid_u))
    rss_r = float(np.sum((p - np.mean(p)) ** 2))
    df_denom = float(n - k_tot)
    f_homosk = float("inf") if rss_u <= 1e-30 else ((max(0.0, rss_r - rss_u) / l_excl) / (rss_u / df_denom))

    scale = float(n) / df_denom
    meat = (z.T * (scale * resid_u * resid_u)) @ z
    v_u = bread_u @ meat @ bread_u
    pi_excl = b_u[1 : 1 + l_excl]
    v_excl = v_u[1 : 1 + l_excl, 1 : 1 + l_excl]
    wald = float(pi_excl @ np.linalg.solve(v_excl, pi_excl))
    f_robust = max(0.0, wald) / l_excl
    p_val = float(stats.f.sf(f_robust, l_excl, df_denom))
    return f_homosk, f_robust, p_val


def _efc_linear_delta_ses(
    ad: float,
    bd: float,
    ac: float,
    bc: float,
    vcov: np.ndarray,
    outcomes: dict[str, Any],
) -> dict[str, float]:
    p_eq = outcomes["p_eq"]
    p_eff = outcomes["p_eff"]

    g_bc = np.array([0.0, 0.0, 0.0, 1.0])
    g_p_eq = np.array([0.0, 0.0, 1.0 / (1.0 - bc), ac / ((1.0 - bc) ** 2)])
    g_q_eq = np.array([1.0, p_eq, bd * g_p_eq[2], bd * g_p_eq[3]])

    denom_eff = 1.0 - 2.0 * bc
    g_p_eff = np.array(
        [
            (bc / bd) / denom_eff,
            (-ad * bc / (bd * bd)) / denom_eff,
            1.0 / denom_eff,
            (ad / bd + 2.0 * p_eff) / denom_eff,
        ]
    )
    g_q_eff = np.array(
        [
            1.0 + bd * g_p_eff[0],
            p_eff + bd * g_p_eff[1],
            bd * g_p_eff[2],
            bd * g_p_eff[3],
        ]
    )
    g_s_opt = (bc - 1.0) * g_p_eff
    g_s_opt[2] += 1.0
    g_s_opt[3] += p_eff

    dp = p_eq - p_eff
    g_dw = -bd * denom_eff * dp * (g_p_eq - g_p_eff)
    g_dw[1] += -0.5 * denom_eff * dp * dp
    g_dw[3] += bd * dp * dp

    def se_of(g: np.ndarray) -> float:
        return float(math.sqrt(max(0.0, float(g @ vcov @ g))))

    return {
        "ac_slope_se": se_of(g_bc),
        "p_eq_se": se_of(g_p_eq),
        "q_eq_se": se_of(g_q_eq),
        "p_eff_se": se_of(g_p_eff),
        "q_eff_se": se_of(g_q_eff),
        "welfare_loss_se": se_of(g_dw),
        "optimal_subsidy_se": se_of(g_s_opt),
    }


def _efc_vectorized_bootstrap(
    enrolled: np.ndarray,
    price: np.ndarray,
    cost_flat: np.ndarray,
    instrument: np.ndarray | None,
    n_reps: int,
    seed: int,
    chunk_size: int = 25,
) -> dict[str, float]:
    """Fair, vectorized NumPy bootstrap for linear EFC (OLS or single-instrument 2SLS)."""
    n = len(enrolled)
    rng = np.random.default_rng(seed)
    ac_slopes = np.empty(n_reps, dtype=np.float64)
    p_eqs = np.empty(n_reps, dtype=np.float64)
    wls = np.empty(n_reps, dtype=np.float64)
    s_opts = np.empty(n_reps, dtype=np.float64)
    valid = 0

    for start in range(0, n_reps, chunk_size):
        b = min(chunk_size, n_reps - start)
        idx = rng.integers(0, n, size=(b, n))
        y = enrolled[idx]
        p = price[idx]
        c = cost_flat[idx]
        enr_f = y  # 0.0 / 1.0 mask
        n_enr = enr_f.sum(axis=1)
        enr_ok = (n_enr >= 3.0) & (n_enr < float(n))
        safe_n_enr = np.where(enr_ok, n_enr, 1.0)

        if instrument is None:
            mp_d = p.mean(axis=1, keepdims=True)
            my_d = y.mean(axis=1, keepdims=True)
            dp_d = p - mp_d
            denom_d = np.sum(dp_d * dp_d, axis=1)
            bd = np.sum(dp_d * (y - my_d), axis=1) / np.where(denom_d > 1e-24, denom_d, np.nan)
            ad = my_d[:, 0] - bd * mp_d[:, 0]

            mp_c = (p * enr_f).sum(axis=1, keepdims=True) / safe_n_enr[:, None]
            mc_c = (c * enr_f).sum(axis=1, keepdims=True) / safe_n_enr[:, None]
            dp_c = (p - mp_c) * enr_f
            denom_c = np.sum(dp_c * dp_c, axis=1)
            bc = np.sum(dp_c * (c - mc_c), axis=1) / np.where(denom_c > 1e-24, denom_c, np.nan)
            ac = mc_c[:, 0] - bc * mp_c[:, 0]
        else:
            z = instrument[idx]
            mp_d = p.mean(axis=1, keepdims=True)
            my_d = y.mean(axis=1, keepdims=True)
            mz_d = z.mean(axis=1, keepdims=True)
            dz_d = z - mz_d
            denom_d = np.sum(dz_d * (p - mp_d), axis=1)
            bd = np.sum(dz_d * (y - my_d), axis=1) / np.where(np.abs(denom_d) > 1e-24, denom_d, np.nan)
            ad = my_d[:, 0] - bd * mp_d[:, 0]

            mp_c = (p * enr_f).sum(axis=1, keepdims=True) / safe_n_enr[:, None]
            mc_c = (c * enr_f).sum(axis=1, keepdims=True) / safe_n_enr[:, None]
            mz_c = (z * enr_f).sum(axis=1, keepdims=True) / safe_n_enr[:, None]
            dz_c = (z - mz_c) * enr_f
            denom_c = np.sum(dz_c * (p - mp_c), axis=1)
            bc = np.sum(dz_c * (c - mc_c), axis=1) / np.where(np.abs(denom_c) > 1e-24, denom_c, np.nan)
            ac = mc_c[:, 0] - bc * mp_c[:, 0]

        for k in range(b):
            if enr_ok[k] and bd[k] < 0.0 and np.isfinite(ad[k]) and np.isfinite(ac[k]) and np.isfinite(bc[k]):
                sol = solve_linear_efc_welfare(float(ad[k]), float(bd[k]), float(ac[k]), float(bc[k]))
                ac_slopes[valid] = bc[k]
                p_eqs[valid] = sol["p_eq"]
                wls[valid] = sol["welfare_loss"]
                s_opts[valid] = sol["optimal_subsidy"]
                valid += 1

    return {
        "ac_slope_boot_se": float(np.std(ac_slopes[:valid], ddof=1)),
        "p_eq_boot_se": float(np.std(p_eqs[:valid], ddof=1)),
        "welfare_loss_boot_se": float(np.std(wls[:valid], ddof=1)),
        "optimal_subsidy_boot_se": float(np.std(s_opts[:valid], ddof=1)),
    }


def estimate_efc(
    enrolled: np.ndarray,
    price: np.ndarray,
    cost: np.ndarray,
    instrument: np.ndarray | None = None,
    bootstrap_reps: int = 200,
    seed: int = 42,
    use_statsmodels_crosscheck: bool = False,
) -> dict[str, Any]:
    """Full linear EFC (2010) estimator matching `einavsel` semantics."""
    n = len(enrolled)
    enr_mask = enrolled == 1.0
    n_enr = int(enr_mask.sum())
    w_d = np.column_stack([np.ones(n), price])
    w_c = np.column_stack([np.ones(n_enr), price[enr_mask]])
    y_c = cost[enr_mask]

    if instrument is not None:
        z_excl = instrument[:, None]
        z_d = np.column_stack([np.ones(n), z_excl])
        z_c = np.column_stack([np.ones(n_enr), z_excl[enr_mask]])
        f_h, f_r, f_p = _first_stage_diagnostics(price, z_excl)
        bd_vec, bread_d, sd, r2_d = _fit_2sls_qr(w_d, z_d, enrolled)
        bc_vec, bread_c, sc, r2_c = _fit_2sls_qr(w_c, z_c, y_c)
        used_iv = True
    else:
        f_h = f_r = f_p = None
        bd_vec, bread_d, sd, r2_d = _fit_ols_qr(w_d, enrolled)
        bc_vec, bread_c, sc, r2_c = _fit_ols_qr(w_c, y_c)
        if use_statsmodels_crosscheck:
            sm_d = sm.OLS(enrolled, w_d).fit()
            sm_c = sm.OLS(y_c, w_c).fit()
            assert np.max(np.abs(sm_d.params - bd_vec)) < 1e-10
            assert np.max(np.abs(sm_c.params - bc_vec)) < 1e-10
        used_iv = False

    # Stacked HC1 influence-function sandwich covariance.
    psi = np.zeros((n, 4), dtype=np.float64)
    psi[:, :2] = math.sqrt(n / (n - 2)) * sd
    psi[enr_mask, 2:] = math.sqrt(n_enr / (n_enr - 2)) * sc
    meat = psi.T @ psi
    bread = np.zeros((4, 4), dtype=np.float64)
    bread[:2, :2] = bread_d
    bread[2:, 2:] = bread_c
    vcov = bread @ meat @ bread
    vcov = 0.5 * (vcov + vcov.T)

    ad, bd = float(bd_vec[0]), float(bd_vec[1])
    ac, bc = float(bc_vec[0]), float(bc_vec[1])
    outcomes = solve_linear_efc_welfare(ad, bd, ac, bc)
    ses = _efc_linear_delta_ses(ad, bd, ac, bc, vcov, outcomes)

    wl_se = ses["welfare_loss_se"]
    boot_info: dict[str, float | None] = {
        "ac_slope_boot_se": None,
        "p_eq_boot_se": None,
        "welfare_loss_boot_se": None,
        "optimal_subsidy_boot_se": None,
    }
    if bootstrap_reps > 0:
        cost_flat = np.where(enr_mask, cost, 0.0)
        boot_info = _efc_vectorized_bootstrap(
            enrolled, price, cost_flat, instrument, bootstrap_reps, seed
        )

    active_wl_se = boot_info["welfare_loss_boot_se"] or wl_se
    wl_p_value = (
        float(2.0 * stats.norm.sf(abs(outcomes["welfare_loss"] / active_wl_se)))
        if active_wl_se > 1e-15
        else (1.0 if outcomes["welfare_loss"] == 0.0 else 0.0)
    )

    return {
        "n_obs": n,
        "n_enrolled": n_enr,
        "used_iv": used_iv,
        "demand_intercept": ad,
        "demand_slope": bd,
        "ac_intercept": ac,
        "ac_slope": bc,
        "demand_r2": r2_d,
        "ac_r2": r2_c,
        "first_stage_f": f_h,
        "first_stage_robust_f": f_r,
        "first_stage_p_value": f_p,
        "selection_regime": outcomes["selection_regime"],
        "eq_regime": outcomes["eq_regime"],
        "eff_regime": outcomes["eff_regime"],
        "ac_slope_at_eq": bc,
        "ac_slope_se": ses["ac_slope_se"],
        "ac_slope_boot_se": boot_info["ac_slope_boot_se"],
        "p_eq": outcomes["p_eq"],
        "p_eq_se": ses["p_eq_se"],
        "p_eq_boot_se": boot_info["p_eq_boot_se"],
        "q_eq": outcomes["q_eq"],
        "q_eq_se": ses["q_eq_se"],
        "p_eff": outcomes["p_eff"],
        "p_eff_se": ses["p_eff_se"],
        "q_eff": outcomes["q_eff"],
        "q_eff_se": ses["q_eff_se"],
        "mc_at_eq": outcomes["mc_at_eq"],
        "welfare_loss": outcomes["welfare_loss"],
        "welfare_loss_se": ses["welfare_loss_se"],
        "welfare_loss_boot_se": boot_info["welfare_loss_boot_se"],
        "welfare_loss_p_value": wl_p_value,
        "optimal_subsidy": outcomes["optimal_subsidy"],
        "optimal_subsidy_se": ses["optimal_subsidy_se"],
        "optimal_subsidy_boot_se": boot_info["optimal_subsidy_boot_se"],
        "second_best_subsidy": outcomes["optimal_subsidy"],
    }


# ---------------------------------------------------------------------------
# 2. Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015) Bunching
# ---------------------------------------------------------------------------


def estimate_bunching(
    spending: np.ndarray,
    kink: float = 2500.0,
    bin_width: float = 50.0,
    window_min: float = 1000.0,
    window_max: float = 4000.0,
    excl_lo: float = 2400.0,
    excl_hi: float = 2600.0,
    poly_degree: int = 7,
    p1: float = 0.25,
    p2: float = 1.00,
    bootstrap_reps: int = 500,
    seed: int = 42,
    include_iterative_check: bool = True,
) -> dict[str, Any]:
    """Vectorized Saez/Kleven polynomial counterfactual bunching estimator."""
    # Match centered-on-kink bin construction.
    d_min = math.ceil((window_min - kink) / bin_width - 1e-12)
    d_max = math.floor((window_max - kink) / bin_width + 1e-12)
    n_bins = d_max - d_min + 1
    offsets = np.arange(d_min, d_max + 1, dtype=np.int64)
    centers = kink + offsets.astype(np.float64) * bin_width

    inv_delta = 1.0 / bin_width
    d_obs = np.floor((spending - kink) * inv_delta + 0.5).astype(np.int64)
    in_win = (d_obs >= d_min) & (d_obs <= d_max)
    counts = np.bincount(d_obs[in_win] - d_min, minlength=n_bins).astype(np.float64)

    eps = 1e-9 * bin_width
    is_excl = (centers >= excl_lo - eps) & (centers <= excl_hi + eps)
    is_inc = ~is_excl

    s_z = float(np.max(np.abs(centers - kink)))
    u = (centers - kink) / s_z
    p_cols = poly_degree + 1
    x_full = np.vander(u, N=p_cols, increasing=True)
    x_inc = x_full[is_inc]
    c_inc = counts[is_inc]
    n_inc = int(is_inc.sum())
    n_excl = int(is_excl.sum())
    df = n_inc - p_cols

    # Factor QR once; compute linear operator M = X_full @ R^{-1} @ Q^T.
    q_inc, r_inc = np.linalg.qr(x_inc, mode="reduced")
    r_inv_qt = np.linalg.solve(r_inc, q_inc.T)
    proj_full = x_full @ r_inv_qt  # (J, J_in)

    beta0 = r_inv_qt @ c_inc
    cf0 = x_full @ beta0
    b0 = float(np.sum(counts[is_excl] - cf0[is_excl]))

    y_high_mask = (centers[is_inc] > excl_hi + eps).astype(np.float64)
    y_high = c_inc * y_high_mask
    s_high = float(np.sum(y_high))
    beta_high = r_inv_qt @ y_high
    cf_high = x_full @ beta_high
    kappa = float(np.sum(cf_high[is_excl]))
    phi = b0 / (s_high + kappa)
    beta_star = beta0 + phi * beta_high
    cf_final = x_full @ beta_star

    excess_count = float(np.sum(counts[is_excl] - cf_final[is_excl]))
    h0 = float(np.mean(cf_final[is_excl]))
    b_hat = excess_count / h0
    delta_z = b_hat * bin_width
    ratio = 1.0 + delta_z / kink
    eps_exact = float(math.log(ratio) / math.log(p2 / p1)) if ratio > 0.0 else None
    eps_lin = float((delta_z / kink) / ((p2 - p1) / p1))

    # Dynamic Part D shadow-price elasticity (main.rs default: weight=0.5, eoy_p1=p1, eoy_p2=0.5*(p1+p2)).
    p1_eff = 0.5 * p1 + 0.5 * p1
    p2_eff = 0.5 * p2 + 0.5 * (0.5 * (p1 + p2))
    eps_dyn = float(math.log(ratio) / math.log(p2_eff / p1_eff)) if ratio > 0.0 else None

    resids = counts[is_inc] - cf0[is_inc]
    rss = float(np.sum(resids * resids))
    tss = float(np.sum((c_inc - np.mean(c_inc)) ** 2))
    r2 = float(np.clip(1.0 - rss / tss, 0.0, 1.0)) if tss > 0.0 else 1.0
    rmse = math.sqrt(rss / df)
    total_in_window = float(np.sum(counts))
    mass_err = float(abs(np.sum(cf_final) - total_in_window))

    # Cross-check exact closed-form integration constraint against iterative Chetty-Kleven
    # (enabled in parity mode; skipped on scale benchmark to match Rust `cmd_bench`).
    b_iter: float | None = None
    phi_iter: float | None = None
    iters: int | None = None
    if include_iterative_check:
        b_it = b0
        phi_it = 0.0
        n_it = 0
        for it in range(1, 201):
            n_it = it
            phi_it = b_it / s_high
            y_sh = c_inc * (1.0 + phi_it * y_high_mask)
            cf_it = proj_full @ y_sh
            b_cur = float(np.sum(counts[is_excl] - cf_it[is_excl]))
            if abs(b_cur - b_it) <= 1e-13 * max(1.0, abs(b_cur)):
                b_it = b_cur
                phi_it = b_cur / s_high
                break
            b_it = b_cur
        b_iter = float(b_it)
        phi_iter = float(phi_it)
        iters = n_it

    # Vectorized matrix-multiply residual bootstrap (fair fast NumPy baseline).
    se_b = se_ex = se_lin = t_stat_b = p_val_b = p_val_ex = None
    valid_reps = failed_reps = 0
    if bootstrap_reps > 0:
        rng = np.random.default_rng(seed)
        dof_scale = math.sqrt(n_inc / df)
        adj_resids = dof_scale * (resids - np.mean(resids))
        draws_idx = rng.integers(0, n_inc, size=(bootstrap_reps, n_bins))
        base = np.where(is_excl, counts, cf0)
        synth = base[None, :] + adj_resids[draws_idx]  # (B, J)

        synth_inc = synth[:, is_inc]  # (B, J_in)
        cf0_b = synth_inc @ proj_full.T  # (B, J)
        b0_b = np.sum(synth[:, is_excl] - cf0_b[:, is_excl], axis=1)
        y_hi_b = synth_inc * y_high_mask[None, :]
        s_hi_b = np.sum(y_hi_b, axis=1)
        cf_hi_b = y_hi_b @ proj_full.T
        kappa_b = np.sum(cf_hi_b[:, is_excl], axis=1)
        phi_b = b0_b / (s_hi_b + kappa_b)
        cf_fin_b = cf0_b + phi_b[:, None] * cf_hi_b

        ex_b = np.sum(synth[:, is_excl] - cf_fin_b[:, is_excl], axis=1)
        h0_b = np.mean(cf_fin_b[:, is_excl], axis=1)
        ok = (s_hi_b > 0.0) & (np.abs(s_hi_b + kappa_b) > 1e-12 * np.maximum(s_hi_b, 1.0)) & (h0_b > 0.0)
        b_vals = ex_b[ok] / h0_b[ok]
        dz_vals = b_vals * bin_width
        lin_vals = (dz_vals / kink) / ((p2 - p1) / p1)
        ratios = 1.0 + dz_vals / kink
        ex_vals = np.log(ratios[ratios > 0.0]) / math.log(p2 / p1)
        valid_reps = int(ok.sum())
        failed_reps = bootstrap_reps - valid_reps
        if valid_reps >= 2:
            se_b = float(np.std(b_vals, ddof=1))
            se_lin = float(np.std(lin_vals, ddof=1))
            t_stat_b = b_hat / se_b if se_b > 0.0 else None
            p_val_b = float(2.0 * stats.norm.sf(abs(t_stat_b))) if t_stat_b is not None else None
        if len(ex_vals) >= 2:
            se_ex = float(np.std(ex_vals, ddof=1))
            if eps_exact is not None and se_ex > 0.0:
                p_val_ex = float(2.0 * stats.norm.sf(abs(eps_exact / se_ex)))

    result = {
        "total_in_window": total_in_window,
        "n_bins": n_bins,
        "n_included_bins": n_inc,
        "n_excluded_bins": n_excl,
        "df": df,
        "r_squared": r2,
        "rmse": rmse,
        "poly_coeffs": beta_star.tolist(),
        "integration_shift_factor": float(phi),
        "mass_conservation_error": mass_err,
        "excess_count": excess_count,
        "counterfactual_height": h0,
        "excess_mass_b": float(b_hat),
        "delta_z": float(delta_z),
        "elasticity_exact": eps_exact,
        "elasticity_linear": eps_lin,
        "elasticity_dynamic": eps_dyn,
        "se_b": se_b,
        "se_elasticity_exact": se_ex,
        "se_elasticity_linear": se_lin,
        "t_stat_b": t_stat_b,
        "p_value_b": p_val_b,
        "p_value_elasticity_exact": p_val_ex,
        "bootstrap_valid_reps": valid_reps,
        "bootstrap_failed_reps": failed_reps,
    }
    if b_iter is not None and phi_iter is not None and iters is not None:
        result["iterative_excess_count"] = b_iter
        result["iterative_shift_factor"] = phi_iter
        result["iterative_convergence_iters"] = iters
        result["closed_vs_iterative_diff"] = float(abs(excess_count - b_iter))
    return result


# ---------------------------------------------------------------------------
# 3. ACA Risk Adjustment (45 CFR § 153.320), HCRP & Section 1342 Risk Corridors
# ---------------------------------------------------------------------------


def simulate_aca_transfers(
    plans: list[dict[str, Any]],
    admin_cost_factor: float = 0.86,
    enable_hcrp: bool = True,
    hcrp_coinsurance: float = 0.60,
    inner_band: float = 0.03,
    outer_band: float = 0.08,
    inner_share: float = 0.50,
    outer_share: float = 0.80,
    admin_cap: float = 0.20,
    prorated: bool = True,
) -> dict[str, Any]:
    mm = np.array([p["member_months"] for p in plans], dtype=np.float64)
    prem = np.array([p["premium_pmpm"] for p in plans], dtype=np.float64)
    plrs = np.array([p["plrs"] for p in plans], dtype=np.float64)
    av = np.array([p["av"] for p in plans], dtype=np.float64)
    arf = np.array([p["arf"] for p in plans], dtype=np.float64)
    idf = np.array([p["idf"] for p in plans], dtype=np.float64)
    gcf = np.array([p["gcf"] for p in plans], dtype=np.float64)
    claims = np.array([p["allowable_claims"] for p in plans], dtype=np.float64)
    admin = np.array([p["admin_ratio"] for p in plans], dtype=np.float64)
    hcrp_ex = np.array([p["hcrp_excess_claims"] for p in plans], dtype=np.float64)

    total_mm = float(np.sum(mm))
    shares = mm / total_mm
    state_avg_prem = float(np.sum(shares * prem))
    adj_base = admin_cost_factor * state_avg_prem

    risk_raw = plrs * idf * gcf
    rate_raw = av * arf * idf * gcf
    rel_risk = risk_raw / float(np.sum(shares * risk_raw))
    rel_rate = rate_raw / float(np.sum(shares * rate_raw))
    ra_pmpm = (rel_risk - rel_rate) * adj_base
    ra_total = mm * ra_pmpm

    earned = mm * prem
    total_earned = float(np.sum(earned))
    hcrp_reimb = hcrp_coinsurance * hcrp_ex if enable_hcrp else np.zeros_like(mm)
    hcrp_rate = float(np.sum(hcrp_reimb) / total_earned) if (enable_hcrp and total_earned > 0.0) else 0.0
    hcrp_total = (hcrp_reimb - hcrp_rate * earned) if enable_hcrp else np.zeros_like(mm)

    a_eff = np.minimum(admin, admin_cap)
    target = (1.0 - a_eff) * (earned + ra_total + hcrp_total)
    r = claims / target
    rc_stat = np.where(
        r > 1.0 + outer_band,
        target * (inner_share * (outer_band - inner_band) + outer_share * (r - (1.0 + outer_band))),
        np.where(
            r > 1.0 + inner_band,
            target * inner_share * (r - (1.0 + inner_band)),
            np.where(
                r >= 1.0 - inner_band,
                0.0,
                np.where(
                    r >= 1.0 - outer_band,
                    -target * inner_share * ((1.0 - inner_band) - r),
                    -target * (inner_share * (outer_band - inner_band) + outer_share * ((1.0 - outer_band) - r)),
                ),
            ),
        ),
    )

    rc_in = float(np.sum(-rc_stat[rc_stat < 0.0]))
    rc_out = float(np.sum(rc_stat[rc_stat > 0.0]))
    if prorated and rc_out > rc_in and rc_out > 0.0:
        kappa = float(np.clip(rc_in / rc_out, 0.0, 1.0))
    else:
        kappa = 1.0
    rc_realized = np.where(rc_stat > 0.0, kappa * rc_stat, rc_stat)
    margin_pre = earned * (1.0 - admin) - claims
    margin_post = margin_pre + ra_total + hcrp_total + rc_realized

    plan_transfers = []
    for i, p in enumerate(plans):
        plan_transfers.append(
            {
                "plan_id": p["plan_id"],
                "market_share": float(shares[i]),
                "relative_risk_index": float(rel_risk[i]),
                "relative_rating_index": float(rel_rate[i]),
                "ra_transfer_pmpm": float(ra_pmpm[i]),
                "ra_transfer_total": float(ra_total[i]),
                "hcrp_transfer_total": float(hcrp_total[i]),
                "rc_cost_ratio": float(r[i]),
                "rc_transfer_realized": float(rc_realized[i]),
                "margin_pre_transfer": float(margin_pre[i]),
                "margin_post_transfer": float(margin_post[i]),
            }
        )

    ra_zero_sum_res = float(math.fsum(ra_total.tolist()))
    hcrp_zero_sum_res = float(math.fsum(hcrp_total.tolist()))
    rc_net_outlay = float(math.fsum(rc_realized.tolist()))

    return {
        "n_plans": len(plans),
        "total_member_months": total_mm,
        "state_avg_premium": state_avg_prem,
        "adjusted_premium_base": adj_base,
        "hcrp_charge_rate": hcrp_rate,
        "ra_zero_sum_residual": ra_zero_sum_res,
        "hcrp_zero_sum_residual": hcrp_zero_sum_res,
        "rc_total_collections": rc_in,
        "rc_total_statutory_payouts": rc_out,
        "rc_proration_factor": kappa,
        "rc_net_fiscal_outlay": rc_net_outlay,
        "plan_transfers": plan_transfers,
    }


def run_real_aca_puf(puf_path: Path) -> dict[str, Any]:
    """Run ACA transfer simulation on real CMS ACA Marketplace Service Area PUF CSV."""
    df = pd.read_csv(puf_path, dtype=str, keep_default_na=False)
    st = df["StateCode"].str.strip()
    iss = df["IssuerId"].str.strip()
    area = df["ServiceAreaId"].str.strip()
    valid = (st != "") & (iss != "") & (area != "")
    counts = Counter(zip(st[valid], iss[valid]))
    top_k = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:12]

    tiers = ["bronze", "silver", "gold", "platinum"]
    plans = []
    for idx, ((state_code, issuer_id), footprint) in enumerate(top_k):
        tier = tiers[idx % 4]
        av = TIER_AV[tier]
        idf = TIER_IDF[tier]
        mm = float(footprint) * 120.0
        prem = 300.0 + 450.0 * (av - 0.50)
        plrs = 0.75 + 1.35 * (av - 0.50) + 0.05 * float(idx % 3)
        arf = 1.25 + 0.08 * float(idx % 4)
        claims = mm * prem * (0.76 + 0.04 * float(idx % 5))
        plans.append(
            {
                "plan_id": f"{state_code}-{issuer_id}",
                "member_months": mm,
                "premium_pmpm": prem,
                "plrs": plrs,
                "av": av,
                "arf": arf,
                "idf": idf,
                "gcf": 1.0,
                "allowable_claims": claims,
                "admin_ratio": 0.20,
                "hcrp_excess_claims": 0.01 * claims,
            }
        )
    return simulate_aca_transfers(plans, prorated=True)


# ---------------------------------------------------------------------------
# 4. Analytic Identities (EFC, EFRSC 2013, Part D Kink, Notch Elasticity)
# ---------------------------------------------------------------------------


def _gh_normal(order: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.hermite.hermgauss(order)
    return np.sqrt(2.0) * t, w / math.sqrt(math.pi)


def _eval_efrsc_regime(
    premiums: np.ndarray,
    coinsurance: np.ndarray,
    mu_lambda: float,
    sigma_lambda: float,
    mu_omega: float,
    sigma_omega: float,
    rho: float,
    sigma_shock: float,
    risk_aversion: float,
    choice_scale: float,
    zero_omega: bool,
    lat_nodes: np.ndarray,
    lat_weights: np.ndarray,
    shock_nodes: np.ndarray,
    shock_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Vectorized 4D Gauss-Hermite evaluation for linear-coinsurance EFRSC (2013) menu."""
    za, zb = np.meshgrid(lat_nodes, lat_nodes, indexing="ij")
    wa, wb = np.meshgrid(lat_weights, lat_weights, indexing="ij")
    w_lat = (wa * wb).ravel()
    za_f = za.ravel()
    zb_f = zb.ravel()
    chol_22 = math.sqrt(max(0.0, 1.0 - rho * rho))

    mu_l = np.exp(mu_lambda + sigma_lambda * za_f)  # (G,)
    om = np.zeros_like(mu_l) if zero_omega else np.exp(mu_omega + sigma_omega * (rho * za_f + chol_22 * zb_f))
    log_mu_shift = np.log(mu_l) - 0.5 * sigma_shock * sigma_shock  # (G,)
    lam = np.exp(log_mu_shift[:, None] + sigma_shock * shock_nodes[None, :])  # (G, S)

    j_plans = len(premiums)
    ce_mat = np.empty((len(mu_l), j_plans), dtype=np.float64)
    exp_m = np.empty((len(mu_l), j_plans), dtype=np.float64)
    exp_ins = np.empty((len(mu_l), j_plans), dtype=np.float64)

    for j in range(j_plans):
        alpha = coinsurance[j]
        prem = premiums[j]
        m_star = np.maximum(0.0, lam + om[:, None] * (1.0 - alpha))
        oop = alpha * m_star
        if zero_omega:
            u = -prem - oop
        else:
            diff = m_star - lam
            u = diff - (diff * diff) / (2.0 * om[:, None]) - prem - oop

        if risk_aversion > 0.0:
            scaled_u = -risk_aversion * u
            m_max = np.max(scaled_u, axis=1, keepdims=True)
            lse = m_max[:, 0] + np.log(np.sum(shock_weights[None, :] * np.exp(scaled_u - m_max), axis=1))
            ce_mat[:, j] = -lse / risk_aversion
        else:
            ce_mat[:, j] = np.sum(shock_weights[None, :] * u, axis=1)

        exp_m[:, j] = np.sum(shock_weights[None, :] * m_star, axis=1)
        exp_ins[:, j] = np.sum(shock_weights[None, :] * (m_star - oop), axis=1)

    scaled_ce = ce_mat / choice_scale
    lse_c = sp.logsumexp(scaled_ce, axis=1, keepdims=True)
    probs = np.exp(scaled_ce - lse_c)

    wp = w_lat[:, None] * probs
    shares = wp.sum(axis=0)
    ins_tot = (wp * exp_ins).sum(axis=0)
    avg_costs = np.where(shares > 1e-12, ins_tot / shares, 0.0)
    mean_spending = float((wp * exp_m).sum())
    mean_ce = float((wp * ce_mat).sum())
    social_welfare = float(mean_ce + np.sum(shares * (premiums - avg_costs)))
    return shares, avg_costs, mean_spending, mean_ce, social_welfare


def compute_analytic_identities() -> dict[str, Any]:
    # 1. Exact linear EFC (2010) identity.
    efc_cf = solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.25, 0.0, 0.0)

    # 2. Exact EFRSC (2013) linear coinsurance CE decomposition.
    alpha_h, prem_h = 0.15, 2400.0
    alpha_l, prem_l = 0.45, 1400.0
    mu_l, sig2, om, psi = 3000.0, 600_000.0, 500.0, 2e-4
    actuarial = (alpha_l - alpha_h) * mu_l
    gen_diff = (1.0 - alpha_h) ** 2 - (1.0 - alpha_l) ** 2
    mh_surplus = 0.5 * om * gen_diff
    rp_surplus = 0.5 * psi * (alpha_l**2 - alpha_h**2) * sig2
    net_ce = actuarial + mh_surplus + rp_surplus - (prem_h - prem_l)
    behav_jump = om * gen_diff

    # 3. Exact 4-arm Medicare Part D optimal utilization at lam=2300, om=600.
    kinks = [275.0, 2510.0, 5726.25]
    rates = [1.0, 0.25, 1.0, 0.05]

    def oop_pd(m: float) -> float:
        oop = 0.0
        prev = 0.0
        for k, a in zip(kinks, rates[:-1]):
            if m <= k:
                return oop + a * (m - prev)
            oop += a * (k - prev)
            prev = k
        return oop + rates[-1] * (m - prev)

    best_u = -1e300
    best_m = 0.0
    bounds = [0.0] + kinks + [float("inf")]
    for s, a in enumerate(rates):
        m_c = min(bounds[s + 1], max(bounds[s], 2300.0 + 600.0 * (1.0 - a)))
        diff = m_c - 2300.0
        u = diff - diff * diff / (2.0 * 600.0) - 400.0 - oop_pd(m_c)
        if u > best_u + 1e-13 * (1.0 + abs(best_u)):
            best_u, best_m = u, m_c
    at_kink = any(abs(best_m - k) <= 1e-11 * max(k, 1.0) for k in kinks)

    # 4. Exact Kleven & Waseem (2013) structural notch elasticity.
    z_star, dz, p1, p2, dT = 2500.0, 350.0, 0.25, 0.50, 40.0
    r = z_star / (z_star + dz)
    rho_p = p2 / p1
    dt = dT / (p1 * z_star)
    rhs = r * (dt - rho_p)

    ln_r = math.log(r)
    ln_rho = math.log(rho_p)

    def notch_g(eps: float) -> float:
        if abs(eps - 1.0) < 1e-6:
            h = eps - 1.0
            t_rho = -ln_rho + 0.5 * h * ln_rho**2 - (h**2 / 6.0) * ln_rho**3
            u = ln_r / (1.0 + h)
            eu = u + 0.5 * h * u**2 + (h**2 / 6.0) * u**3 + (h**3 / 24.0) * u**4
            return (t_rho - (1.0 + (1.0 + h) * eu)) - rhs
        t1 = math.exp(-(eps - 1.0) * ln_rho)
        t2 = eps * math.exp((1.0 - 1.0 / eps) * ln_r)
        return ((t1 - t2) / (eps - 1.0)) - rhs

    eps_hi = -ln_r / ln_rho
    eps_lo = min(0.5 * eps_hi, max((-ln_r) / 20.0, (-ln_r) / 500.0))
    while notch_g(eps_lo) <= 0.0:
        eps_lo *= 0.5
    notch_eps = float(opt.brentq(notch_g, eps_lo, eps_hi, xtol=1e-13))

    # 5. Exact 4-plan ACA zero-sum transfer benchmark.
    aca_4 = simulate_aca_transfers(
        [
            {"plan_id": "Bronze", "member_months": 40_000.0, "premium_pmpm": 350.0, "plrs": 0.78, "av": 0.60, "arf": 1.25, "idf": 1.00, "gcf": 1.00, "allowable_claims": 7_500_000.0, "admin_ratio": 0.20, "hcrp_excess_claims": 50_000.0},
            {"plan_id": "Silver", "member_months": 50_000.0, "premium_pmpm": 460.0, "plrs": 1.10, "av": 0.70, "arf": 1.35, "idf": 1.03, "gcf": 1.02, "allowable_claims": 18_300_000.0, "admin_ratio": 0.20, "hcrp_excess_claims": 150_000.0},
            {"plan_id": "Gold", "member_months": 20_000.0, "premium_pmpm": 580.0, "plrs": 1.65, "av": 0.80, "arf": 1.50, "idf": 1.08, "gcf": 1.00, "allowable_claims": 12_500_000.0, "admin_ratio": 0.20, "hcrp_excess_claims": 600_000.0},
            {"plan_id": "Platinum", "member_months": 10_000.0, "premium_pmpm": 720.0, "plrs": 2.10, "av": 0.90, "arf": 1.60, "idf": 1.15, "gcf": 0.98, "allowable_claims": 8_800_000.0, "admin_ratio": 0.20, "hcrp_excess_claims": 400_000.0},
        ],
        prorated=True,
    )

    # 6. EFRSC (2013) 4-regime structural decomposition.
    lat_n, lat_w = _gh_normal(7)
    shk_n, shk_w = _gh_normal(9)
    base_prem = np.array([1500.0, 2600.0], dtype=np.float64)
    coins = np.array([0.45, 0.15], dtype=np.float64)
    mh_cfg = {
        "mu_lambda": 7.8,
        "sigma_lambda": 0.6,
        "mu_omega": 6.8,
        "sigma_omega": 0.7,
        "rho": 0.5,
        "sigma_shock": 0.4,
        "risk_aversion": 2e-4,
        "choice_scale": 400.0,
        "zero_omega": False,
        "lat_nodes": lat_n,
        "lat_weights": lat_w,
        "shock_nodes": shk_n,
        "shock_weights": shk_w,
    }

    def summarize(label: str, **overrides: Any) -> dict[str, Any]:
        kw = {**mh_cfg, **overrides}
        sh, ac, em, ece, sw = _eval_efrsc_regime(base_prem, coins, **kw)
        eq_p = base_prem.copy()
        for _ in range(250):
            sh_e, ac_e, _, _, _ = _eval_efrsc_regime(eq_p, coins, **kw)
            active = sh_e > 1e-6
            diff = np.max(np.abs(ac_e[active] - eq_p[active])) if np.any(active) else 0.0
            eq_p[active] = 0.5 * eq_p[active] + 0.5 * ac_e[active]
            if diff <= 1e-11:
                break
        return {
            "label": label,
            "plan_shares": sh.tolist(),
            "plan_avg_costs": ac.tolist(),
            "equilibrium_premiums": eq_p.tolist(),
            "mean_total_spending": em,
            "mean_certainty_equivalent": ece,
            "social_welfare": sw,
        }

    full = summarize("FullModel")
    homog = summarize("HomogeneousMoralHazard", mu_omega=6.8 + 0.5 * 0.7**2, sigma_omega=0.0, rho=0.0)
    zcorr = summarize("ZeroCorrelation", rho=0.0)
    zmh = summarize("ZeroMoralHazard", zero_omega=True)
    idx_hi = int(np.argmax(full["plan_avg_costs"]))
    idx_lo = int(np.argmin(full["plan_avg_costs"]))
    dac_full = full["plan_avg_costs"][idx_hi] - full["plan_avg_costs"][idx_lo]
    dac_homog = homog["plan_avg_costs"][idx_hi] - homog["plan_avg_costs"][idx_lo]
    smh_share = (dac_full - dac_homog) / dac_full if abs(dac_full) > 1e-12 else 0.0
    smh_wl = homog["social_welfare"] - full["social_welfare"]

    return {
        "efc_closed_form": {
            "p_eq": efc_cf["p_eq"],
            "q_eq": efc_cf["q_eq"],
            "p_eff": efc_cf["p_eff"],
            "q_eff": efc_cf["q_eff"],
            "welfare_loss": efc_cf["welfare_loss"],
            "optimal_subsidy": efc_cf["optimal_subsidy"],
        },
        "moral_hazard_linear_ce": {
            "actuarial_risk_transfer": actuarial,
            "moral_hazard_surplus": mh_surplus,
            "risk_protection_surplus": rp_surplus,
            "net_ce_gain": net_ce,
            "behavioral_insurer_cost_jump": behav_jump,
            "part_d_kink_spending": best_m,
            "part_d_at_kink": at_kink,
        },
        "moral_hazard_decomposition": {
            "full_model": full,
            "homogeneous_omega": homog,
            "zero_correlation": zcorr,
            "zero_moral_hazard": zmh,
            "selection_on_moral_hazard_share": float(smh_share),
            "smh_welfare_loss": float(smh_wl),
        },
        "notch_structural_elasticity": notch_eps,
        "aca_four_plan_transfers": aca_4,
    }


def _run_dataset_once(
    csv_path: Path,
    efc_boot_reps: int = 200,
    bunch_boot_reps: int = 500,
    include_ols_and_analytic: bool = False,
    seed: int = 42,
) -> tuple[dict[str, Any], float, float, float]:
    t0 = time.perf_counter()
    df = pd.read_csv(csv_path)
    enrolled = df["enrolled"].to_numpy(dtype=np.float64)
    price = df["price"].to_numpy(dtype=np.float64)
    cost = df["cost"].to_numpy(dtype=np.float64)
    instrument = df["instrument"].to_numpy(dtype=np.float64) if "instrument" in df.columns else None
    spending = df["spending"].to_numpy(dtype=np.float64)
    io_ms = (time.perf_counter() - t0) * 1000.0

    t_comp = time.perf_counter()
    efc_res = estimate_efc(
        enrolled,
        price,
        cost,
        instrument=instrument,
        bootstrap_reps=efc_boot_reps,
        seed=seed,
        use_statsmodels_crosscheck=False,
    )
    bunch_res = estimate_bunching(
        spending,
        bootstrap_reps=bunch_boot_reps,
        seed=seed,
        include_iterative_check=include_ols_and_analytic,
    )
    out: dict[str, Any] = {
        "n_rows": len(df),
        "efc": efc_res,
        "bunching": bunch_res,
    }
    if include_ols_and_analytic:
        out["efc_ols"] = estimate_efc(
            enrolled,
            price,
            cost,
            instrument=None,
            bootstrap_reps=efc_boot_reps,
            seed=seed,
            use_statsmodels_crosscheck=False,
        )
        out["analytic_identities"] = compute_analytic_identities()
    compute_ms = (time.perf_counter() - t_comp) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    if include_ols_and_analytic:
        # Independent statsmodels OLS sanity check outside timed benchmark window.
        w_d = np.column_stack([np.ones(len(enrolled)), price])
        enr_mask = enrolled == 1.0
        w_c = np.column_stack([np.ones(int(enr_mask.sum())), price[enr_mask]])
        sm_d = sm.OLS(enrolled, w_d).fit()
        sm_c = sm.OLS(cost[enr_mask], w_c).fit()
        assert abs(float(sm_d.params[0]) - out["efc_ols"]["demand_intercept"]) < 1e-10
        assert abs(float(sm_d.params[1]) - out["efc_ols"]["demand_slope"]) < 1e-10
        assert abs(float(sm_c.params[0]) - out["efc_ols"]["ac_intercept"]) < 1e-10
        assert abs(float(sm_c.params[1]) - out["efc_ols"]["ac_slope"]) < 1e-10
    return out, total_ms, io_ms, compute_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "python_results.json",
    )
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--efc-boot", type=int, default=200)
    parser.add_argument("--bunch-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parity_csv = args.data_dir / "parity.csv"
    scale_csv = args.data_dir / "scale.csv"
    if not parity_csv.exists() or not scale_csv.exists():
        raise FileNotFoundError(
            f"Missing benchmark CSVs in {args.data_dir}. Run generate_data.py first."
        )

    parity_out, p_total_ms, p_io_ms, p_comp_ms = _run_dataset_once(
        parity_csv,
        efc_boot_reps=args.efc_boot,
        bunch_boot_reps=args.bunch_boot,
        include_ols_and_analytic=True,
        seed=args.seed,
    )
    parity_out["io_ms"] = p_io_ms
    parity_out["compute_ms"] = p_comp_ms
    parity_out["elapsed_ms"] = p_total_ms

    # Cold + warm runs for scale.csv (matches `einavsel bench --runs 3`).
    scale_out, cold_ms, cold_io_ms, cold_comp_ms = _run_dataset_once(
        scale_csv,
        efc_boot_reps=args.efc_boot,
        bunch_boot_reps=args.bunch_boot,
        include_ols_and_analytic=False,
        seed=args.seed,
    )
    warm_e2e: list[float] = []
    warm_comp: list[float] = []
    for _ in range(args.scale_runs):
        _, tot_ms, _, cmp_ms = _run_dataset_once(
            scale_csv,
            efc_boot_reps=args.efc_boot,
            bunch_boot_reps=args.bunch_boot,
            include_ols_and_analytic=False,
            seed=args.seed,
        )
        warm_e2e.append(tot_ms)
        warm_comp.append(cmp_ms)

    scale_out["cold_ms"] = cold_ms
    scale_out["cold_io_ms"] = cold_io_ms
    scale_out["cold_compute_ms"] = cold_comp_ms
    scale_out["warm_runs_ms"] = warm_e2e
    scale_out["warm_compute_runs_ms"] = warm_comp
    scale_out["median_ms"] = float(np.median(warm_e2e))
    scale_out["warm_compute_median_ms"] = float(np.median(warm_comp))
    scale_out["min_ms"] = float(np.min(warm_e2e))
    scale_out["max_ms"] = float(np.max(warm_e2e))

    results: dict[str, Any] = {
        "engine": "python",
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "statsmodels_version": sm.__version__,
        "peak_rss_mb": peak_rss_mb(),
        "scale_ms_median": float(scale_out["median_ms"]),
        "parity": parity_out,
        "scale": scale_out,
    }

    real_dir = os.environ.get("REAL_DATA_DIR")
    if real_dir:
        puf_path = Path(real_dir) / "aca_marketplace_puf_real.csv"
        if puf_path.exists():
            t_aca = time.perf_counter()
            aca_res = run_real_aca_puf(puf_path)
            aca_ms = (time.perf_counter() - t_aca) * 1000.0
            results["real_aca_puf"] = {
                "input": str(puf_path),
                "elapsed_ms": aca_ms,
                "aca": aca_res,
            }

    results["peak_rss_mb"] = peak_rss_mb()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        f"Python benchmark complete: parity={p_total_ms:.2f} ms, "
        f"scale median={scale_out['median_ms']:.2f} ms (compute={scale_out['warm_compute_median_ms']:.2f} ms), "
        f"peak_rss={results['peak_rss_mb']:.1f} MB -> {args.output}"
    )


if __name__ == "__main__":
    main()
