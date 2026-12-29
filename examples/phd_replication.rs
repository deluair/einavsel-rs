//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Power Study
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! - Part I: Monte Carlo finite-sample size, power, bias, RMSE, and 95% CI empirical coverage
//!   - Experiment 1A: EFC (2010, QJE) 2SLS vs. Naive OLS selection & welfare-loss simulation
//!     (zero-collider-bias endogenous-price DGP across N in {1000, 2500, 10000} and power curve)
//!   - Experiment 1B: Saez (2010) / Chetty et al. (2011) / Kleven (2016) convex-kink bunching
//!     simulation (isoelastic Medicare Part D DGP across N in {5000, 20000, 100000})
//! - Part II: Worked empirical-style health insurance policy replication across all four modules
//!   - Panel A: EFC (2010) & Mahoney-Weyl (2017) (6 specs, N = 25,000, 50 employer clusters)
//!   - Panel B: EFRSC (2013) selection-on-moral-hazard 4-regime decomposition + linear CE identity
//!   - Panel C: Medicare Part D donut-hole bunching (q in {5,7,9}, EFS 2015 dynamic bridge, notch)
//!   - Panel D: ACA HHS-HCC Risk Adjustment, HCRP, Section 1342 Risk Corridors & equilibrium
//! - Part III: Publication-ready LaTeX tables (`booktabs` + `threeparttable`) printed to stdout.

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use einavsel_core::aca::{
    aggregate_enrollees_to_plans, compute_payment_fit, simulate_aca_transfers,
    solve_aca_equilibrium, AcaEnrolleeRecord, AcaEquilibriumConfig, AcaPlanInput, MetalTier,
    RiskAdjustmentConfig, RiskCorridorConfig,
};
use einavsel_core::bunching::{
    estimate_bunching_from_bins, estimate_bunching_from_spending, estimate_notch_bunching,
    BinAlignment, BootstrapMethod, BunchingConfig, DynamicPartDParams, IntegrationConstraint,
    KinkSpec, NormalizationMode, NotchConfig,
};
use einavsel_core::efc::{
    estimate_efc, solve_linear_efc_welfare, AverageCostSpec, CovariateCentering, DemandSpec,
    EfcConfig, EfcDataset, EfcResult, EquilibriumRegime, SelectionRegime,
};
use einavsel_core::error::{EinavselError, Result};
use einavsel_core::linalg::Matrix;
use einavsel_core::moral_hazard::{
    decompose_selection_on_moral_hazard, linear_coinsurance_ce_decomposition, MoralHazardConfig,
    MoralHazardParams, PiecewisePlan,
};
use einavsel_core::rng::Rng;
use einavsel_core::stats::{normal_cdf, Welford};

// ---------------------------------------------------------------------------
// Generic summary helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct McSummary {
    failed: usize,
    mean: f64,
    bias: f64,
    rmse: f64,
    coverage_95: f64,
    reject_rate_5pct: f64,
}

#[derive(Debug, Clone, Copy)]
struct ScalarDraw {
    est: f64,
    covered: bool,
    rejected: bool,
}

fn summarize_draws(truth: f64, draws: &[Option<ScalarDraw>]) -> Result<McSummary> {
    let mut est_w = Welford::new();
    let mut bias_sum = 0.0_f64;
    let mut sq_err_sum = 0.0_f64;
    let mut cov_count = 0usize;
    let mut rej_count = 0usize;
    let mut ok = 0usize;
    let mut failed = 0usize;

    for item in draws {
        match item {
            Some(d) if d.est.is_finite() => {
                ok += 1;
                est_w.push(d.est)?;
                let err = d.est - truth;
                bias_sum += err;
                sq_err_sum += err * err;
                if d.covered {
                    cov_count += 1;
                }
                if d.rejected {
                    rej_count += 1;
                }
            }
            _ => {
                failed += 1;
            }
        }
    }

    if ok == 0 {
        return Err(EinavselError::numerical(
            "summarize_draws",
            "all Monte Carlo replications failed",
        ));
    }
    let ok_f = ok as f64;
    Ok(McSummary {
        failed,
        mean: est_w.mean()?,
        bias: bias_sum / ok_f,
        rmse: (sq_err_sum / ok_f).sqrt(),
        coverage_95: cov_count as f64 / ok_f,
        reject_rate_5pct: rej_count as f64 / ok_f,
    })
}

fn worker_count() -> usize {
    thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .max(1)
}

fn parallel_map<T, F>(n: usize, n_threads: usize, f: &F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let t = n_threads.max(1).min(n.max(1));
    if t <= 1 || n <= 1 {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f(i)?);
        }
        return Ok(out);
    }

    let chunk = n.div_ceil(t);
    let mut chunk_results: Vec<Option<Result<Vec<T>>>> = (0..t).map(|_| None).collect();

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t);
        for tid in 0..t {
            let start = tid * chunk;
            let end = (start + chunk).min(n);
            handles.push((
                tid,
                scope.spawn(move || -> Result<Vec<T>> {
                    let mut local = Vec::with_capacity(end.saturating_sub(start));
                    for i in start..end {
                        local.push(f(i)?);
                    }
                    Ok(local)
                }),
            ));
        }
        for (tid, h) in handles {
            chunk_results[tid] = h.join().ok();
        }
    });

    let mut out = Vec::with_capacity(n);
    for (tid, slot) in chunk_results.into_iter().enumerate() {
        let local = slot.ok_or_else(|| {
            EinavselError::numerical("parallel_map", format!("worker thread {tid} panicked"))
        })??;
        out.extend(local);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Part I — Experiment 1A: EFC (2010) 2SLS vs Naive OLS Monte Carlo Study
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct EfcTruth {
    beta_c: f64,
    p_eq: f64,
    welfare_loss: f64,
    optimal_subsidy: f64,
}

#[derive(Debug, Clone, Copy)]
struct EfcMcRow {
    n: usize,
    use_iv: bool,
    beta_c_true: f64,
    beta_c: McSummary,
    p_eq: McSummary,
    welfare_loss: McSummary,
    optimal_subsidy: McSummary,
}

fn simulate_efc_zero_collider(
    n: usize,
    alpha_0: f64,
    phi: f64,
    rng: &mut Rng,
) -> Result<EfcDataset> {
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut instrument = Vec::with_capacity(n);

    for _ in 0..n {
        let z = rng.next_uniform(200.0, 800.0)?;
        let u = rng.next_standard_normal();
        let eta_p = 10.0 * rng.next_standard_normal();
        let v_tilde = rng.next_uniform(0.0, 1000.0)?;
        let eps_c = 25.0 * rng.next_standard_normal();

        // Zero-collider-bias endogenous-price DGP:
        // p_i = z_i + 40 u_i + eta_p,  v_i = v_tilde + 40 u_i
        // y_i = 1[v_i >= p_i] = 1[v_tilde >= z_i + eta_p] (independent of u_i!)
        // c_i = alpha_0 + phi * v_tilde + 40 u_i + eps_c
        let p = z + 40.0 * u + eta_p;
        let v = v_tilde + 40.0 * u;
        let y = if v >= p { 1.0 } else { 0.0 };
        let c = if y == 1.0 {
            Some(alpha_0 + phi * v_tilde + 40.0 * u + eps_c)
        } else {
            None
        };

        enrolled.push(y);
        price.push(p);
        cost.push(c);
        instrument.push(z);
    }

    Ok(EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(n, 1, instrument)?),
        cluster_ids: None,
    })
}

fn efc_truth_from_dgp(alpha_0: f64, phi: f64) -> Result<EfcTruth> {
    let alpha_d = 1.0;
    let beta_d = -0.001;
    let alpha_c = alpha_0 + 500.0 * phi;
    let beta_c = 0.5 * phi;
    let (p_eq, _q_eq, _p_eff, _q_eff, dw, s_star, _sel, _eq_r, _eff_r) =
        solve_linear_efc_welfare(alpha_d, beta_d, alpha_c, beta_c, 0.0, 0.0)?;
    Ok(EfcTruth {
        beta_c,
        p_eq,
        welfare_loss: dw,
        optimal_subsidy: s_star,
    })
}

#[derive(Debug, Clone, Copy)]
struct EfcRepDraws {
    beta_c: Option<ScalarDraw>,
    p_eq: Option<ScalarDraw>,
    welfare_loss: Option<ScalarDraw>,
    optimal_subsidy: Option<ScalarDraw>,
}

fn run_efc_mc_cell(
    n: usize,
    reps: usize,
    alpha_0: f64,
    phi: f64,
    use_iv: bool,
    base_seed: u64,
    n_threads: usize,
) -> Result<EfcMcRow> {
    let truth = efc_truth_from_dgp(alpha_0, phi)?;
    let cfg = EfcConfig {
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Linear,
        covariate_centering: CovariateCentering::PopulationMean,
        admin_load: 0.0,
        conduct_param: 0.0,
        mcpf: 0.0,
        bootstrap_reps: 0,
        permutation_reps: 0,
        bootstrap_seed: 0,
        confidence_level: 0.95,
        num_threads: 1,
    };

    let per_rep = parallel_map(reps, n_threads, &|r: usize| -> Result<EfcRepDraws> {
        let mut rng = Rng::from_seed_and_stream(base_seed, r as u64);
        let mut ds = simulate_efc_zero_collider(n, alpha_0, phi, &mut rng)?;
        if !use_iv {
            ds.instruments = None;
        }
        match estimate_efc(&ds, &cfg) {
            Ok(res) => {
                let to_draw = |sum: einavsel_core::efc::EstimateSummary, tr: f64| ScalarDraw {
                    est: sum.estimate,
                    covered: sum.ci.lower <= tr && tr <= sum.ci.upper,
                    rejected: sum.p_value < 0.05,
                };
                Ok(EfcRepDraws {
                    beta_c: Some(to_draw(res.ac_slope_at_eq, truth.beta_c)),
                    p_eq: Some(to_draw(res.p_eq, truth.p_eq)),
                    welfare_loss: Some(to_draw(res.welfare_loss, truth.welfare_loss)),
                    optimal_subsidy: Some(to_draw(res.optimal_subsidy, truth.optimal_subsidy)),
                })
            }
            Err(_) => Ok(EfcRepDraws {
                beta_c: None,
                p_eq: None,
                welfare_loss: None,
                optimal_subsidy: None,
            }),
        }
    })?;

    let bc_draws: Vec<_> = per_rep.iter().map(|d| d.beta_c).collect();
    let pe_draws: Vec<_> = per_rep.iter().map(|d| d.p_eq).collect();
    let dw_draws: Vec<_> = per_rep.iter().map(|d| d.welfare_loss).collect();
    let ss_draws: Vec<_> = per_rep.iter().map(|d| d.optimal_subsidy).collect();

    Ok(EfcMcRow {
        n,
        use_iv,
        beta_c_true: truth.beta_c,
        beta_c: summarize_draws(truth.beta_c, &bc_draws)?,
        p_eq: summarize_draws(truth.p_eq, &pe_draws)?,
        welfare_loss: summarize_draws(truth.welfare_loss, &dw_draws)?,
        optimal_subsidy: summarize_draws(truth.optimal_subsidy, &ss_draws)?,
    })
}

// ---------------------------------------------------------------------------
// Part I — Experiment 1B: Bunching Finite-Sample Study (Part D convex kink)
// ---------------------------------------------------------------------------

const PART_D_Z_STAR: f64 = 2500.0;
const PART_D_P1: f64 = 0.25;
const PART_D_P2: f64 = 1.00;
const PART_D_DELTA: f64 = 50.0;
const PART_D_WIN_MIN: f64 = 1000.0;
const PART_D_WIN_MAX: f64 = 4000.0;
const PART_D_EXCL_LO: f64 = 2400.0;
const PART_D_EXCL_HI: f64 = 2600.0;
const PART_D_LOG_MU: f64 = 7.75;
const PART_D_LOG_SIGMA: f64 = 0.55;

fn lognormal_cdf(x: f64, mu: f64, sigma: f64) -> Result<f64> {
    if x <= 0.0 {
        return Ok(0.0);
    }
    normal_cdf((x.ln() - mu) / sigma)
}

fn exact_bunching_truth(eps_0: f64) -> Result<(f64, f64)> {
    if eps_0 <= 0.0 {
        return Ok((0.0, 0.0));
    }
    let ratio = PART_D_P2 / PART_D_P1;
    let delta_z_true = PART_D_Z_STAR * (ratio.powf(eps_0) - 1.0);
    let bunch_prob = lognormal_cdf(
        PART_D_Z_STAR + delta_z_true,
        PART_D_LOG_MU,
        PART_D_LOG_SIGMA,
    )? - lognormal_cdf(PART_D_Z_STAR, PART_D_LOG_MU, PART_D_LOG_SIGMA)?;

    // Excluded window bins centered at z_j = 2400, 2450, 2500, 2550, 2600 (5 bins).
    let half = 0.5 * PART_D_DELTA;
    let mut cf_sum = 0.0_f64;
    let mut n_ex = 0usize;
    let mut offset: i64 = -2;
    while offset <= 2 {
        let center = PART_D_Z_STAR + (offset as f64) * PART_D_DELTA;
        if (PART_D_EXCL_LO..=PART_D_EXCL_HI).contains(&center) {
            let p_bin = lognormal_cdf(center + half, PART_D_LOG_MU, PART_D_LOG_SIGMA)?
                - lognormal_cdf(center - half, PART_D_LOG_MU, PART_D_LOG_SIGMA)?;
            cf_sum += p_bin;
            n_ex += 1;
        }
        offset += 1;
    }
    let h0_avg = cf_sum / (n_ex as f64);
    Ok((bunch_prob / h0_avg, delta_z_true))
}

fn bunching_config(
    method: BootstrapMethod,
    reps: usize,
    seed: u64,
    n_threads: usize,
) -> BunchingConfig {
    BunchingConfig {
        kink: KinkSpec {
            threshold: PART_D_Z_STAR,
            price_below: PART_D_P1,
            price_above: PART_D_P2,
        },
        bin_width: PART_D_DELTA,
        window_min: PART_D_WIN_MIN,
        window_max: PART_D_WIN_MAX,
        excluded_lower: PART_D_EXCL_LO,
        excluded_upper: PART_D_EXCL_HI,
        poly_degree: 7,
        alignment: BinAlignment::CenteredOnKink,
        integration_constraint: IntegrationConstraint::MultiplicativeUpperShift,
        normalization: NormalizationMode::ExcludedWindowAverage,
        bootstrap_method: method,
        bootstrap_reps: reps,
        bootstrap_seed: seed,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: None,
        num_threads: n_threads,
    }
}

fn avoid_half_bin_edge(val: f64, kink: f64, bin_width: f64) -> f64 {
    let rel = (val - kink) / bin_width;
    let dist = ((rel - 0.5) - (rel - 0.5).round()).abs();
    if dist < 2e-6 {
        val + 0.01
    } else {
        val
    }
}

fn simulate_isoelastic_part_d_spending(
    n: usize,
    eps_0: f64,
    friction_share: f64,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    let ratio = PART_D_P2 / PART_D_P1;
    let inv_ratio_pow = (PART_D_P1 / PART_D_P2).powf(eps_0);
    let z_upper = PART_D_Z_STAR * ratio.powf(eps_0);
    let mut out = Vec::with_capacity(n);

    for _ in 0..n {
        let z0 = rng.next_lognormal(PART_D_LOG_MU, PART_D_LOG_SIGMA)?;
        let m = if eps_0 > 0.0 && z0 >= PART_D_Z_STAR && z0 <= z_upper {
            if friction_share > 0.0 && rng.next_f64() < friction_share {
                z0
            } else {
                (PART_D_Z_STAR + 18.0 * rng.next_standard_normal())
                    .clamp(PART_D_EXCL_LO, PART_D_EXCL_HI)
            }
        } else if eps_0 > 0.0 && z0 > z_upper {
            z0 * inv_ratio_pow
        } else {
            z0
        };
        out.push(avoid_half_bin_edge(m.max(0.0), PART_D_Z_STAR, PART_D_DELTA));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct BunchMcRow {
    n: usize,
    eps_0: f64,
    method: &'static str,
    b_true: f64,
    b_pseudo_cov95: f64,
    b: McSummary,
    eps: McSummary,
}

#[derive(Debug, Clone, Copy)]
struct BunchRepDraws {
    b: Option<ScalarDraw>,
    b_pseudo_covered: Option<bool>,
    eps: Option<ScalarDraw>,
}

#[allow(clippy::too_many_arguments)]
fn run_bunching_mc_cell(
    n: usize,
    reps: usize,
    eps_0: f64,
    b_pseudo: f64,
    method: BootstrapMethod,
    boot_reps: usize,
    base_seed: u64,
    n_threads: usize,
) -> Result<BunchMcRow> {
    let (b_true, _dz_true) = exact_bunching_truth(eps_0)?;
    let method_label = match method {
        BootstrapMethod::Residual => "Residual",
        BootstrapMethod::Multinomial => "Multinomial",
    };

    let per_rep = parallel_map(reps, n_threads, &|r: usize| -> Result<BunchRepDraws> {
        let mut rng = Rng::from_seed_and_stream(base_seed, r as u64);
        let spend = simulate_isoelastic_part_d_spending(n, eps_0, 0.0, &mut rng)?;
        let cfg = bunching_config(
            method,
            boot_reps,
            base_seed ^ ((r as u64) << 16 | 0xA5A5),
            1,
        );
        match estimate_bunching_from_spending(&spend, &cfg) {
            Ok(res) => {
                let (b_draw, b_pcov) = match (res.ci_b_percentile, res.p_value_b) {
                    (Some(ci), Some(pv)) => (
                        Some(ScalarDraw {
                            est: res.excess_mass_b,
                            covered: ci.lower <= b_true && b_true <= ci.upper,
                            rejected: pv < 0.05,
                        }),
                        Some(ci.lower <= b_pseudo && b_pseudo <= ci.upper),
                    ),
                    _ => (None, None),
                };
                let eps_draw = match (
                    res.elasticity_exact,
                    res.ci_elasticity_exact_percentile,
                    res.p_value_elasticity_exact,
                ) {
                    (Some(e), Some(ci), Some(pv)) => Some(ScalarDraw {
                        est: e,
                        covered: ci.lower <= eps_0 && eps_0 <= ci.upper,
                        rejected: pv < 0.05,
                    }),
                    _ => None,
                };
                Ok(BunchRepDraws {
                    b: b_draw,
                    b_pseudo_covered: b_pcov,
                    eps: eps_draw,
                })
            }
            Err(_) => Ok(BunchRepDraws {
                b: None,
                b_pseudo_covered: None,
                eps: None,
            }),
        }
    })?;

    let b_draws: Vec<_> = per_rep.iter().map(|d| d.b).collect();
    let e_draws: Vec<_> = per_rep.iter().map(|d| d.eps).collect();
    let pcov_ok: Vec<bool> = per_rep.iter().filter_map(|d| d.b_pseudo_covered).collect();
    let b_pseudo_cov95 = if pcov_ok.is_empty() {
        f64::NAN
    } else {
        pcov_ok.iter().filter(|&&c| c).count() as f64 / (pcov_ok.len() as f64)
    };

    Ok(BunchMcRow {
        n,
        eps_0,
        method: method_label,
        b_true,
        b_pseudo_cov95,
        b: summarize_draws(b_true, &b_draws)?,
        eps: summarize_draws(eps_0, &e_draws)?,
    })
}

/// Evaluate the asymptotic polynomial estimator pseudo-truth directly on exact theoretical
/// bin probabilities under the isoelastic Part D DGP (eliminating finite-sample noise).
fn theoretical_bunching_pseudo_truth(eps_0: f64) -> Result<(f64, Option<f64>)> {
    let ratio = PART_D_P2 / PART_D_P1;
    let z_upper = PART_D_Z_STAR * ratio.powf(eps_0);
    let ratio_pow = ratio.powf(eps_0);
    let half = 0.5 * PART_D_DELTA;

    let mut centers = Vec::new();
    let mut probs = Vec::new();
    let mut offset: i64 = -30;
    while offset <= 30 {
        let c = PART_D_Z_STAR + (offset as f64) * PART_D_DELTA;
        let lo = c - half;
        let hi = c + half;

        // Exact pushforward CDF of m under the isoelastic kink DGP:
        //   F_m(x) = F_z0(x)                 for x < z*
        //   F_m(x) = F_z0(x * (p2/p1)^eps_0) for x >= z* (with point mass at z*)
        let cdf_m = |x: f64| -> Result<f64> {
            if x < PART_D_Z_STAR {
                lognormal_cdf(x, PART_D_LOG_MU, PART_D_LOG_SIGMA)
            } else {
                lognormal_cdf(x * ratio_pow, PART_D_LOG_MU, PART_D_LOG_SIGMA)
            }
        };
        let p_bin = if (lo..hi).contains(&PART_D_Z_STAR) {
            let mass_below = cdf_m(PART_D_Z_STAR - 1e-12)?;
            let mass_bunch = lognormal_cdf(z_upper, PART_D_LOG_MU, PART_D_LOG_SIGMA)? - mass_below;
            let mass_above = cdf_m(hi)? - lognormal_cdf(z_upper, PART_D_LOG_MU, PART_D_LOG_SIGMA)?;
            (mass_below - cdf_m(lo)?) + mass_bunch + mass_above
        } else {
            cdf_m(hi)? - cdf_m(lo)?
        };
        centers.push(c);
        probs.push(p_bin * 1_000_000.0);
        offset += 1;
    }

    let cfg = bunching_config(BootstrapMethod::Residual, 0, 1, 1);
    let res = estimate_bunching_from_bins(&centers, &probs, &cfg)?;
    Ok((res.excess_mass_b, res.elasticity_exact))
}

// ---------------------------------------------------------------------------
// Part II — Worked Empirical-Style Policy Exercise
// ---------------------------------------------------------------------------

struct EmpiricalPanelA {
    specs: Vec<(&'static str, EfcResult)>,
    second_best_subsidy_mcpf20: f64,
}

fn run_empirical_panel_a(n_threads: usize) -> Result<EmpiricalPanelA> {
    let n = 25_000usize;
    let n_firms = 50usize;
    let mut rng = Rng::from_seed_and_stream(0x2026_1229, 101);

    let mut firm_subsidy_shift = Vec::with_capacity(n_firms);
    let mut firm_cost_shock = Vec::with_capacity(n_firms);
    for _ in 0..n_firms {
        // Exogenous employer subsidy-tier variation in PMPM premiums (instrument).
        firm_subsidy_shift.push(rng.next_uniform(220.0, 780.0)?);
        // Unobserved firm-level morbidity/plan-utilization shock.
        firm_cost_shock.push(15.0 * rng.next_standard_normal());
    }

    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut instrument = Vec::with_capacity(n);
    let mut cluster_ids = Vec::with_capacity(n);
    let mut cov_data = Vec::with_capacity(n * 2);

    for _ in 0..n {
        let firm = rng.gen_range_usize(n_firms)?;
        let age_z = rng.next_standard_normal();
        let risk_z = 0.35 * age_z + 0.936_749_7 * rng.next_standard_normal();

        // Individual unobserved price/cost shock (creates endogeneity for Naive OLS).
        let u = rng.next_standard_normal();
        let z = firm_subsidy_shift[firm] + rng.next_uniform(-60.0, 60.0)?;
        let eta_p = 12.0 * rng.next_standard_normal();
        let p = z + 42.0 * u + eta_p;

        // Willingness to pay rises with age and prior risk score; u enters v and p symmetrically
        // so selection equation is free of collider bias with respect to u.
        let v_tilde = rng.next_uniform(0.0, 1000.0)? + 45.0 * age_z + 70.0 * risk_z;
        let v = v_tilde + 42.0 * u;
        let y = if v >= p { 1.0 } else { 0.0 };

        let c = if y == 1.0 {
            Some(
                245.0
                    + 0.48 * v_tilde
                    + 30.0 * age_z
                    + 65.0 * risk_z
                    + firm_cost_shock[firm]
                    + 42.0 * u
                    + 28.0 * rng.next_standard_normal(),
            )
        } else {
            None
        };

        enrolled.push(y);
        price.push(p);
        cost.push(c);
        instrument.push(z);
        cluster_ids.push(firm as u64);
        cov_data.push(age_z);
        cov_data.push(risk_z);
    }

    let z_mat = Matrix::from_vec(n, 1, instrument)?;
    let x_mat = Matrix::from_vec(n, 2, cov_data)?;

    let ds_ols = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    let ds_iv = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: None,
        instruments: Some(z_mat.clone()),
        cluster_ids: None,
    };
    let ds_iv_cl = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: Some(x_mat),
        instruments: Some(z_mat),
        cluster_ids: Some(cluster_ids),
    };

    let base_cfg = EfcConfig {
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Linear,
        covariate_centering: CovariateCentering::PopulationMean,
        admin_load: 25.0,
        conduct_param: 0.0,
        mcpf: 0.0,
        bootstrap_reps: 0,
        permutation_reps: 0,
        bootstrap_seed: 20_261_229,
        confidence_level: 0.95,
        num_threads: n_threads,
    };

    let r1 = estimate_efc(&ds_ols, &base_cfg)?;
    let r2 = estimate_efc(
        &ds_iv,
        &EfcConfig {
            bootstrap_reps: 200,
            permutation_reps: 200,
            ..base_cfg.clone()
        },
    )?;
    let r3 = estimate_efc(
        &ds_iv_cl,
        &EfcConfig {
            bootstrap_reps: 200,
            ..base_cfg.clone()
        },
    )?;
    let r4 = estimate_efc(
        &ds_ols,
        &EfcConfig {
            demand_spec: DemandSpec::Logit,
            cost_spec: AverageCostSpec::Linear,
            ..base_cfg.clone()
        },
    )?;
    let r5 = estimate_efc(
        &ds_iv,
        &EfcConfig {
            conduct_param: 0.25,
            ..base_cfg.clone()
        },
    )?;
    let r6 = estimate_efc(
        &ds_iv,
        &EfcConfig {
            conduct_param: 1.00,
            ..base_cfg.clone()
        },
    )?;
    let r_mcpf = estimate_efc(
        &ds_iv,
        &EfcConfig {
            mcpf: 0.20,
            ..base_cfg
        },
    )?;

    Ok(EmpiricalPanelA {
        specs: vec![
            ("(1) Naive OLS", r1),
            ("(2) 2SLS Baseline", r2),
            ("(3) 2SLS + X + Cl.", r3),
            ("(4) Logit MLE", r4),
            ("(5) Oligop. (0.25)", r5),
            ("(6) Monopoly (1.0)", r6),
        ],
        second_best_subsidy_mcpf20: r_mcpf.second_best_subsidy,
    })
}

struct EmpiricalPanelB {
    ppo_name: &'static str,
    hdhp_name: &'static str,
    decomp: einavsel_core::moral_hazard::SelectionMoralHazardDecomposition,
    linear_ce: einavsel_core::moral_hazard::LinearCeDecomposition,
}

fn run_empirical_panel_b(n_threads: usize) -> Result<EmpiricalPanelB> {
    let ppo = PiecewisePlan::commercial("PPO ($500/$2,500)", 6200.0, 500.0, 0.10, 2500.0)?;
    let hdhp = PiecewisePlan::commercial("HDHP ($2,500/$5,000)", 4100.0, 2500.0, 0.20, 5000.0)?;
    let params = MoralHazardParams {
        mu_lambda: 8.35,
        sigma_lambda: 0.80,
        mu_omega: 6.95,
        sigma_omega: 0.65,
        rho_lambda_omega: 0.45,
        sigma_shock: 0.85,
        zero_spend_prob: 0.08,
        risk_aversion: 0.00025,
        choice_scale: 900.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let mh_cfg = MoralHazardConfig {
        gh_order_latent: 9,
        gh_order_shock: 11,
        num_threads: n_threads,
        ..MoralHazardConfig::default()
    };
    let decomp = decompose_selection_on_moral_hazard(&[ppo, hdhp], &params, &mh_cfg)?;

    // Illustrative linear coinsurance analog showing exact 2x behavioral cost multiplier.
    let linear_ce = linear_coinsurance_ce_decomposition(
        0.10,
        6200.0,
        0.20,
        4100.0,
        6000.0,
        4500.0_f64.powi(2),
        1400.0,
        0.00025,
    )?;

    Ok(EmpiricalPanelB {
        ppo_name: "PPO ($500/$2,500)",
        hdhp_name: "HDHP ($2,500/$5,000)",
        decomp,
        linear_ce,
    })
}

struct EmpiricalPanelC {
    poly_robustness: Vec<(usize, einavsel_core::bunching::BunchingResult)>,
    unconstrained: einavsel_core::bunching::BunchingResult,
    dynamic_bridge: Vec<(f64, einavsel_core::bunching::BunchingResult)>,
    notch: einavsel_core::bunching::NotchResult,
}

fn run_empirical_panel_c(n_threads: usize) -> Result<EmpiricalPanelC> {
    let n = 50_000usize;
    let mut rng = Rng::from_seed_and_stream(0x2026_1229, 303);
    let spending = simulate_isoelastic_part_d_spending(n, 0.08, 0.05, &mut rng)?;

    let mut poly_robustness = Vec::new();
    for q in [5usize, 7usize, 9usize] {
        let mut cfg = bunching_config(
            BootstrapMethod::Residual,
            500,
            20_261_229 + q as u64,
            n_threads,
        );
        cfg.poly_degree = q;
        poly_robustness.push((q, estimate_bunching_from_spending(&spending, &cfg)?));
    }

    let mut unc_cfg = bunching_config(BootstrapMethod::Residual, 500, 20_261_229 + 99, n_threads);
    unc_cfg.integration_constraint = IntegrationConstraint::None;
    let unconstrained = estimate_bunching_from_spending(&spending, &unc_cfg)?;

    // EFS (2015, QJE) dynamic Part D shadow-price bridge: p_eff = (1-beta)*p_spot + beta*p_eoy.
    let mut dynamic_bridge = Vec::new();
    for beta in [0.0_f64, 0.50, 0.85, 1.0] {
        let mut cfg = bunching_config(BootstrapMethod::Residual, 0, 1, n_threads);
        cfg.dynamic_part_d = Some(DynamicPartDParams {
            discount_weight: beta,
            eoy_price_below: 0.35,
            eoy_price_above: 0.75,
        });
        dynamic_bridge.push((beta, estimate_bunching_from_spending(&spending, &cfg)?));
    }

    // Kleven & Waseem (2013, QJE) dominated-region notch with 15% optimization friction.
    let mut nrng = Rng::from_seed_and_stream(0x2026_1229, 404);
    let z_star = 2500.0;
    let delta_t = 350.0;
    let p1 = 0.25;
    let p2 = 0.25; // pure lump-sum notch
    let dz_dom = delta_t / p1; // 1400 -> dominated region (2500, 3900]
    let dz_bunch = 1600.0;
    let friction = 0.15;

    let bin_w = 100.0_f64;
    let win_min = 1000.0_f64;
    let win_max = 6000.0_f64;
    let n_bins = ((win_max - win_min) / bin_w).round() as usize + 1;
    let centers: Vec<f64> = (0..n_bins).map(|i| win_min + (i as f64) * bin_w).collect();
    let mut counts = vec![0.0_f64; n_bins];
    let dz_extra_upper = 2400.0; // Upper-tail notch responders drawn from above dominated region
    for _ in 0..40_000 {
        let z0 = nrng.next_lognormal(7.90, 0.55)?;
        let m = if z0 > z_star && z0 <= z_star + dz_bunch {
            if nrng.next_f64() < friction {
                z0
            } else {
                z_star + 20.0 * nrng.next_standard_normal()
            }
        } else if z0 > z_star + dz_bunch && z0 <= z_star + dz_extra_upper && nrng.next_f64() < 0.25
        {
            z_star + 20.0 * nrng.next_standard_normal()
        } else {
            z0
        };
        if m >= win_min - 0.5 * bin_w && m < win_max + 0.5 * bin_w {
            let idx = ((m - win_min) / bin_w).round() as usize;
            if idx < n_bins {
                counts[idx] += 1.0;
            }
        }
    }

    let notch_cfg = NotchConfig {
        base: BunchingConfig {
            kink: KinkSpec {
                threshold: z_star,
                price_below: p1,
                price_above: p2,
            },
            bin_width: bin_w,
            window_min: win_min,
            window_max: win_max,
            excluded_lower: 2400.0,
            excluded_upper: 4100.0,
            poly_degree: 5,
            alignment: BinAlignment::CenteredOnKink,
            integration_constraint: IntegrationConstraint::None,
            normalization: NormalizationMode::ExcludedWindowAverage,
            bootstrap_method: BootstrapMethod::Residual,
            bootstrap_reps: 0,
            bootstrap_seed: 7,
            residual_dof_adjust: true,
            clamp_bootstrap_nonnegative: false,
            confidence_level: 0.95,
            dynamic_part_d: None,
            num_threads: n_threads,
        },
        discrete_jump: delta_t,
        dominated_upper: z_star + dz_dom,
    };
    let notch = estimate_notch_bunching(&centers, &counts, &notch_cfg)?;

    Ok(EmpiricalPanelC {
        poly_robustness,
        unconstrained,
        dynamic_bridge,
        notch,
    })
}

struct EmpiricalPanelD {
    plans: Vec<AcaPlanInput>,
    transfers: einavsel_core::aca::AcaTransferSummary,
    fit: einavsel_core::aca::PaymentFitMetrics,
    eq: einavsel_core::aca::AcaEquilibriumResult,
    n_catastrophic: usize,
}

fn run_empirical_panel_d() -> Result<EmpiricalPanelD> {
    let templates = vec![
        AcaPlanInput {
            plan_id: "Bronze-60".to_string(),
            tier: MetalTier::Bronze,
            member_months: 1.0,
            premium_pmpm: 360.0,
            plrs: 1.0,
            av: MetalTier::Bronze.canonical_av(),
            arf: 1.0,
            idf: MetalTier::Bronze.default_idf(),
            gcf: 1.00,
            allowable_claims: 0.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 0.0,
        },
        AcaPlanInput {
            plan_id: "Silver-70".to_string(),
            tier: MetalTier::Silver,
            member_months: 1.0,
            premium_pmpm: 495.0,
            plrs: 1.0,
            av: MetalTier::Silver.canonical_av(),
            arf: 1.0,
            idf: MetalTier::Silver.default_idf(),
            gcf: 1.02,
            allowable_claims: 0.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 0.0,
        },
        AcaPlanInput {
            plan_id: "Gold-80".to_string(),
            tier: MetalTier::Gold,
            member_months: 1.0,
            premium_pmpm: 635.0,
            plrs: 1.0,
            av: MetalTier::Gold.canonical_av(),
            arf: 1.0,
            idf: MetalTier::Gold.default_idf(),
            gcf: 1.00,
            allowable_claims: 0.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 0.0,
        },
        AcaPlanInput {
            plan_id: "Platinum-90".to_string(),
            tier: MetalTier::Platinum,
            member_months: 1.0,
            premium_pmpm: 790.0,
            plrs: 1.0,
            av: MetalTier::Platinum.canonical_av(),
            arf: 1.0,
            idf: MetalTier::Platinum.default_idf(),
            gcf: 0.98,
            allowable_claims: 0.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 0.0,
        },
    ];

    let n = 4_000usize;
    let mut rng = Rng::from_seed_and_stream(0x2026_1229, 505);
    let mut enrollees = Vec::with_capacity(n);
    let mut n_catastrophic = 0usize;

    for i in 0..n {
        let u_plan = rng.next_f64();
        let plan_index = if u_plan < 0.35 {
            0
        } else if u_plan < 0.72 {
            1
        } else if u_plan < 0.90 {
            2
        } else {
            3
        };
        let mm = rng.next_uniform(6.0, 12.0)?;
        let tier_risk_shift = match plan_index {
            0 => -0.35,
            1 => 0.0,
            2 => 0.45,
            _ => 0.80,
        };
        let latent_health = tier_risk_shift + 0.85 * rng.next_standard_normal();
        let demo_risk = (0.35 + 0.12 * latent_health.max(-2.0)).max(0.12);
        let hcc_risk = if latent_health > 0.25 {
            (0.9 * (latent_health - 0.1)).exp() - 0.9
        } else {
            0.05 * rng.next_f64()
        };
        let csr_factor = if plan_index == 1 && rng.next_f64() < 0.35 {
            1.12
        } else {
            1.0
        };
        let age_rating_factor =
            (1.35 + 0.45 * latent_health + 0.25 * rng.next_standard_normal()).clamp(1.0, 3.0);

        let risk_score = csr_factor * (demo_risk + hcc_risk);
        let av = templates[plan_index].av;
        let idf = templates[plan_index].idf;
        let base_claims = (mm / 12.0)
            * 5_400.0
            * av
            * idf
            * risk_score
            * (0.55 * rng.next_standard_normal()).exp();

        // Inject 3 catastrophic claims (> $1,000,000) to activate HCRP realistically (~0.08% incidence).
        let plan_paid_claims = if matches!(i, 500 | 1_750 | 3_100) && plan_index >= 1 {
            n_catastrophic += 1;
            1_050_000.0 + rng.next_uniform(0.0, 220_000.0)?
        } else {
            base_claims
        };

        enrollees.push(AcaEnrolleeRecord {
            plan_index,
            member_months: mm,
            demo_risk,
            hcc_risk,
            csr_factor,
            age_rating_factor,
            plan_paid_claims,
        });
    }

    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_cfg = RiskCorridorConfig::default();
    let eq_cfg = AcaEquilibriumConfig {
        price_sensitivity: 0.001,
        damping: 0.35,
        tol: 1e-10,
        max_iter: 1000,
    };

    let plans = aggregate_enrollees_to_plans(&templates, &enrollees, ra_cfg.hcrp_attachment_point)?;
    let transfers = simulate_aca_transfers(&plans, &ra_cfg, &rc_cfg)?;
    let fit = compute_payment_fit(&plans, &enrollees, &ra_cfg)?;
    let eq = solve_aca_equilibrium(&plans, &enrollees, &ra_cfg, &rc_cfg, &eq_cfg)?;

    Ok(EmpiricalPanelD {
        plans,
        transfers,
        fit,
        eq,
        n_catastrophic,
    })
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn regime_short(r: EquilibriumRegime) -> &'static str {
    match r {
        EquilibriumRegime::Interior => "Interior",
        EquilibriumRegime::FullCoverage => "Full",
        EquilibriumRegime::Unravelled => "Unravel.",
    }
}

fn sel_short(r: SelectionRegime) -> &'static str {
    match r {
        SelectionRegime::Adverse => "Adverse",
        SelectionRegime::Advantageous => "Advant.",
        SelectionRegime::Neutral => "Neutral",
    }
}

fn latex_escape(s: &str) -> String {
    s.replace('_', "\\_")
        .replace('%', "\\%")
        .replace('$', "\\$")
}

#[allow(clippy::too_many_arguments)]
fn print_latex_tables(
    efc_h1: &[EfcMcRow],
    efc_h0: &[EfcMcRow],
    efc_power: &[EfcMcRow],
    bunch_mc: &[BunchMcRow],
    panel_a: &EmpiricalPanelA,
    panel_b: &EmpiricalPanelB,
    panel_c: &EmpiricalPanelC,
    panel_d: &EmpiricalPanelD,
) {
    println!("\n===============================================================================");
    println!("PART III — PUBLICATION-READY LaTeX TABLES (booktabs + threeparttable)");
    println!("===============================================================================\n");

    // Table 1: Monte Carlo Finite-Sample Performance
    println!("% --- Table 1: Monte Carlo Finite-Sample Size, Power, Bias, RMSE & Coverage ---");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Monte Carlo Finite-Sample Performance: EFC (2010) Selection \\& Bunching Estimators}}");
    println!("\\label{{tab:mc_finite_sample}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{llrrrrr}}");
    println!("\\toprule");
    println!("DGP / Estimator & $N$ & Bias & RMSE & 95\\% Cov. & Rej. (5\\%) & Target \\\\");
    println!("\\midrule");
    println!("\\multicolumn{{7}}{{l}}{{\\textit{{Panel A: EFC (2010) $\\hat{{\\beta}}_C$ under $H_1$ ($\\beta_C = 0.25$, $\\Delta W = 6.9444$, $R = 300$)}}}} \\\\");
    for row in efc_h1 {
        let label = if row.use_iv {
            "2SLS / IV ($\\beta_C$)"
        } else {
            "Naive OLS ($\\beta_C$)"
        };
        println!(
            "{} & {:>6} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.4} \\\\",
            label,
            row.n,
            row.beta_c.bias,
            row.beta_c.rmse,
            row.beta_c.coverage_95,
            row.beta_c.reject_rate_5pct,
            row.beta_c_true
        );
    }
    println!("\\addlinespace[0.4em]");
    for row in efc_h1.iter().filter(|r| r.use_iv) {
        println!(
            "2SLS / IV ($\\Delta W$) & {:>6} & {:+.4} & {:.4} & {:.3} & {:.3} & 6.9444 \\\\",
            row.n,
            row.welfare_loss.bias,
            row.welfare_loss.rmse,
            row.welfare_loss.coverage_95,
            row.welfare_loss.reject_rate_5pct
        );
    }
    println!("\\addlinespace[0.4em]");
    println!("\\multicolumn{{7}}{{l}}{{\\textit{{Panel B: EFC (2010) Empirical Size under $H_0$ ($\\beta_C = 0.00$, $R = 300$)}}}} \\\\");
    for row in efc_h0 {
        let label = if row.use_iv {
            "2SLS / IV ($\\beta_C$)"
        } else {
            "Naive OLS ($\\beta_C$)"
        };
        println!(
            "{} & {:>6} & {:+.4} & {:.4} & {:.3} & {:.3} & 0.0000 \\\\",
            label,
            row.n,
            row.beta_c.bias,
            row.beta_c.rmse,
            row.beta_c.coverage_95,
            row.beta_c.reject_rate_5pct
        );
    }
    println!("\\addlinespace[0.4em]");
    println!("\\multicolumn{{7}}{{l}}{{\\textit{{Panel C: EFC (2010) 2SLS Power Curve ($N = 2{{,}}500$, $R = 300$)}}}} \\\\");
    for row in efc_power {
        println!(
            "2SLS / IV ($\\beta_C = {:.3}$) & {:>6} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} \\\\",
            row.beta_c_true,
            row.n,
            row.beta_c.bias,
            row.beta_c.rmse,
            row.beta_c.coverage_95,
            row.beta_c.reject_rate_5pct,
            row.beta_c_true
        );
    }
    println!("\\addlinespace[0.4em]");
    println!("\\multicolumn{{7}}{{l}}{{\\textit{{Panel D: Medicare Part D Kink Bunching ($B = 100$, $R = 250$; PCov = CI cov. of Poly-7 pseudo-truth)}}}} \\\\");
    for row in bunch_mc {
        let h_tag = if row.eps_0 == 0.0 { "H_0" } else { "H_1" };
        println!(
            "{} (${}$, $\\hat{{b}}$) & {:>6} & {:+.4} & {:.4} & {:.3} ({:.3}) & {:.3} & {:.4} \\\\",
            row.method,
            h_tag,
            row.n,
            row.b.bias,
            row.b.rmse,
            row.b.coverage_95,
            row.b_pseudo_cov95,
            row.b.reject_rate_5pct,
            row.b_true
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!("\\item \\textit{{Notes:}} Zero-collider-bias EFC (2010) DGP uses $z_i \\sim U(200,800)$, $p_i = z_i + 40u_i + \\eta_{{p,i}}$, $v_i = \\tilde{{v}}_i + 40u_i$, $c_i = \\alpha_0 + \\phi\\tilde{{v}}_i + 40u_i + \\varepsilon_{{c,i}}$. Panel~D uses isoelastic Part~D kink DGP ($z^* = \\$2{{,}}500$, $p_1 = 0.25 \\to p_2 = 1.00$, $q = 7$, multiplicative upper shift). Nominal size is $0.05$; empirical coverage is for two-sided 95\\% CIs (delta method for EFC; percentile bootstrap for bunching).");
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");

    // Table 2: EFC (2010) & Mahoney-Weyl (2017) Empirical Specification Comparison
    println!("% --- Table 2: EFC (2010) & Mahoney-Weyl (2017) Policy Specification Comparison ---");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Health Insurance Selection, Welfare Loss \\& Imperfect Competition ($N = 25{{,}}000$, 50 Firms)}}");
    println!("\\label{{tab:efc_policy}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lcccccc}}");
    println!("\\toprule");
    println!(" & (1) & (2) & (3) & (4) & (5) & (6) \\\\");
    println!(
        " & Naive OLS & 2SLS Base & 2SLS+X+Cl & Logit MLE & $\\theta=0.25$ & $\\theta=1.00$ \\\\"
    );
    println!("\\midrule");

    let row_est = |label: &str, f: &dyn Fn(&EfcResult) -> f64| {
        let vals: Vec<String> = panel_a
            .specs
            .iter()
            .map(|(_, r)| format!("{:.4}", f(r)))
            .collect();
        println!("{} & {} \\\\", label, vals.join(" & "));
    };
    let row_se = |f: &dyn Fn(&EfcResult) -> f64| {
        let vals: Vec<String> = panel_a
            .specs
            .iter()
            .map(|(_, r)| format!("({:.4})", f(r)))
            .collect();
        println!(" & {} \\\\", vals.join(" & "));
    };

    row_est("$AC'(p^{\\text{eq}})$", &|r| r.ac_slope_at_eq.estimate);
    row_se(&|r| r.ac_slope_at_eq.delta_se);
    row_est("$p^{\\text{eq}}$ (\\$ PMPM)", &|r| r.p_eq.estimate);
    row_se(&|r| r.p_eq.delta_se);
    row_est("$Q^{\\text{eq}}$ (share)", &|r| r.q_eq.estimate);
    row_est("$p^{\\text{eff}}$ (\\$ PMPM)", &|r| r.p_eff.estimate);
    row_est("$\\Delta W$ (\\$/cap)", &|r| r.welfare_loss.estimate);
    row_se(&|r| r.welfare_loss.delta_se);
    row_est("$s^*$ (\\$ subsidy)", &|r| r.optimal_subsidy.estimate);
    row_se(&|r| r.optimal_subsidy.delta_se);
    row_est("$p^{\\text{ic}}$ (conduct)", &|r| r.p_imperfect_comp);
    row_est("$\\Delta W^{\\text{ic}}$ (\\$/cap)", &|r| {
        r.welfare_loss_imperfect_comp
    });
    println!("\\addlinespace[0.3em]");

    let f_vals: Vec<String> = panel_a
        .specs
        .iter()
        .map(|(_, r)| {
            r.first_stage_robust_f
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "---".to_string())
        })
        .collect();
    println!("1st-stage robust $F$ & {} \\\\", f_vals.join(" & "));

    let sel_vals: Vec<String> = panel_a
        .specs
        .iter()
        .map(|(_, r)| sel_short(r.selection_regime).to_string())
        .collect();
    println!("Selection regime & {} \\\\", sel_vals.join(" & "));

    let eq_vals: Vec<String> = panel_a
        .specs
        .iter()
        .map(|(_, r)| regime_short(r.eq_regime).to_string())
        .collect();
    println!("Equilibrium regime & {} \\\\", eq_vals.join(" & "));

    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!(
        "\\item \\textit{{Notes:}} All specifications include $\\$25$ PMPM administrative load. Column~(2) adds 200 bootstrap and 200 permutation draws; Column~(3) includes standardized age and risk-score covariates and clusters SEs across 50 firms. Column~(4) estimates Logit demand by MLE (no IV); its unbounded left WTP tail extrapolates $p^{{\\text{{eff}}}} = -\\$2{{,}}292$ under linear $AC(p)$. Columns~(5)–(6) apply Mahoney \\& Weyl (2017, Eq.~5) conduct $\\theta_{{comp}}$. Second-best subsidy at $\\lambda_{{MCPF}} = 0.20$ under competition is \\${:.2} PMPM (a revenue-raising tax dominates the small selection distortion).",
        panel_a.second_best_subsidy_mcpf20
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");

    // Table 3: Structural EFRSC (2013), Part D Bunching / EFS (2015), and ACA Transfers
    println!("% --- Table 3: Structural Moral Hazard, Part D Bunching & ACA Risk Adjustment ---");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Structural Decomposition (EFRSC 2013), Part~D Bunching (EFS 2015) \\& ACA Transfers}}");
    println!("\\label{{tab:structural_partd_aca}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lrrrr}}");
    println!("\\toprule");
    println!("\\multicolumn{{5}}{{l}}{{\\textit{{Panel A: EFRSC (2013) Selection-on-Moral-Hazard Decomposition}}}} \\\\");
    println!("Regime & PPO Share & HDHP Share & $E[m]$ (\\$) & $E[W]$ (\\$) \\\\");
    println!("\\midrule");
    for reg in [
        &panel_b.decomp.full_model,
        &panel_b.decomp.homogeneous_omega,
        &panel_b.decomp.zero_correlation,
        &panel_b.decomp.zero_moral_hazard,
    ] {
        println!(
            "{} & {:.4} & {:.4} & {:.2} & {:.2} \\\\",
            latex_escape(&reg.label),
            reg.plan_shares[0],
            reg.plan_shares[1],
            reg.mean_total_spending,
            reg.social_welfare
        );
    }
    println!(
        "\\multicolumn{{5}}{{l}}{{\\footnotesize SMH share of $\\Delta AC$: {:.3} $\\mid$ SMH welfare loss: \\${:.2}/cap}} \\\\",
        panel_b.decomp.selection_on_moral_hazard_share, panel_b.decomp.smh_welfare_loss
    );
    println!("\\midrule");
    println!("\\multicolumn{{5}}{{l}}{{\\textit{{Panel B: Medicare Part~D Kink Bunching \\& EFS (2015) Dynamic Bridge ($N = 50{{,}}000$)}}}} \\\\");
    println!("Specification & $\\hat{{b}}$ & SE($\\hat{{b}}$) & $\\hat{{\\varepsilon}}$ & Mass err. \\\\");
    println!("\\midrule");
    for (q, br) in &panel_c.poly_robustness {
        println!(
            "Poly $q = {q}$ (mult. shift) & {:.4} & {:.4} & {:.4} & {:.2e} \\\\",
            br.excess_mass_b,
            br.se_b.unwrap_or(0.0),
            br.elasticity_exact.unwrap_or(0.0),
            br.mass_conservation_error
        );
    }
    println!(
        "Poly $q = 7$ (unconstrained) & {:.4} & {:.4} & {:.4} & {:.2e} \\\\",
        panel_c.unconstrained.excess_mass_b,
        panel_c.unconstrained.se_b.unwrap_or(0.0),
        panel_c.unconstrained.elasticity_exact.unwrap_or(0.0),
        panel_c.unconstrained.mass_conservation_error
    );
    for (beta, br) in &panel_c.dynamic_bridge {
        println!(
            "EFS dynamic $\\beta_{{disc}} = {:.2}$ & {:.4} & --- & {:.4} & {:.2e} \\\\",
            beta,
            br.excess_mass_b,
            br.elasticity_dynamic.unwrap_or(0.0),
            br.mass_conservation_error
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{5}}{{l}}{{\\textit{{Panel C: ACA HHS-HCC Risk Adjustment, HCRP \\& Section 1342 Corridors ($N = 4{{,}}000$)}}}} \\\\");
    println!("Plan & Share & PLRS & RA PMPM (\\$) & HCRP (\\$M) \\\\");
    println!("\\midrule");
    for (p, t) in panel_d
        .plans
        .iter()
        .zip(panel_d.transfers.plan_transfers.iter())
    {
        println!(
            "{} & {:.3} & {:.3} & {:+.2} & {:+.3} \\\\",
            latex_escape(&p.plan_id),
            t.market_share,
            p.plrs,
            t.ra_transfer_pmpm,
            t.hcrp_transfer_total / 1e6
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!(
        "\\item \\textit{{Notes:}} Panel~B uses $B = 500$ residual bootstrap draws for polynomial rows. Panel~C zero-sum residuals: RA = {:.2e}, HCRP = {:.2e}; payment fit $R^2_{{pay}}$ rises from {:.4} (no RA) to {:.4} (with RA/HCRP); Layton et~al.\\ (2017) selection-incentive reduction = {:.1}\\%.",
        panel_d.transfers.ra_zero_sum_residual,
        panel_d.transfers.hcrp_zero_sum_residual,
        panel_d.fit.r2_without_ra,
        panel_d.fit.r2_with_ra,
        100.0 * panel_d.fit.layton_selection_reduction_share
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
}

// ---------------------------------------------------------------------------
// Main driver
// ---------------------------------------------------------------------------

fn run() -> Result<()> {
    let t_start = Instant::now();
    let n_threads = worker_count();
    println!("===============================================================================");
    println!("einavsel-rs — Worked PhD Empirical Replication & Monte Carlo Power Study");
    println!("Threads: {n_threads} | Zero external dependencies | Deterministic parallel PRNG");
    println!("===============================================================================\n");

    // -----------------------------------------------------------------------
    // Part I — Experiment 1A: EFC (2010) 2SLS vs Naive OLS
    // -----------------------------------------------------------------------
    let t_1a = Instant::now();
    let efc_reps = 300usize;
    let efc_sizes = [1_000usize, 2_500, 10_000];

    let mut efc_h1_rows = Vec::new();
    for (idx, &n) in efc_sizes.iter().enumerate() {
        let seed = 10_000 + (idx as u64) * 1_000;
        efc_h1_rows.push(run_efc_mc_cell(
            n, efc_reps, 250.0, 0.50, true, seed, n_threads,
        )?);
        efc_h1_rows.push(run_efc_mc_cell(
            n, efc_reps, 250.0, 0.50, false, seed, n_threads,
        )?);
    }

    let mut efc_h0_rows = Vec::new();
    for (idx, &n) in efc_sizes.iter().enumerate() {
        let seed = 20_000 + (idx as u64) * 1_000;
        efc_h0_rows.push(run_efc_mc_cell(
            n, efc_reps, 600.0, 0.00, true, seed, n_threads,
        )?);
        efc_h0_rows.push(run_efc_mc_cell(
            n, efc_reps, 600.0, 0.00, false, seed, n_threads,
        )?);
    }

    let mut efc_power_rows = Vec::new();
    for (idx, &beta_c) in [0.000_f64, 0.030, 0.060, 0.100, 0.150, 0.250]
        .iter()
        .enumerate()
    {
        let phi = 2.0 * beta_c;
        // Center alpha_C = 500 across the power curve so p_eq in [500, 666.67] stays strictly
        // interior and beta_C = 0.25 matches the H1 cell (alpha_0 = 250, phi = 0.50) exactly.
        let alpha_0 = 500.0 - 500.0 * phi;
        let seed = 30_000 + (idx as u64) * 1_000;
        efc_power_rows.push(run_efc_mc_cell(
            2_500, efc_reps, alpha_0, phi, true, seed, n_threads,
        )?);
    }

    let truth_h1 = efc_truth_from_dgp(250.0, 0.50)?;
    println!(
        "PART I.A — EFC (2010) 2SLS vs. Naive OLS Monte Carlo (R = {efc_reps}) [{:.2}s]",
        t_1a.elapsed().as_secs_f64()
    );
    println!(
        "  H1 Truth: beta_C={:.4}, p_eq={:.4}, DW={:.4}, s*={:.4}",
        truth_h1.beta_c, truth_h1.p_eq, truth_h1.welfare_loss, truth_h1.optimal_subsidy
    );
    println!(
        "  {:<10} {:>6} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "Est(H1)", "N", "Bias(bC)", "RMSE", "Cov95", "Pwr(5%)", "Fail"
    );
    for r in &efc_h1_rows {
        let tag = if r.use_iv { "2SLS" } else { "OLS" };
        println!(
            "  {:<10} {:>6} {:>+9.4} {:>8.4} {:>8.3} {:>8.3} {:>8}",
            tag,
            r.n,
            r.beta_c.bias,
            r.beta_c.rmse,
            r.beta_c.coverage_95,
            r.beta_c.reject_rate_5pct,
            r.beta_c.failed
        );
    }
    println!(
        "  {:<10} {:>6} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "2SLS(p_eq)", "N", "Bias", "RMSE", "Cov95", "DW_Bias", "s*_Bias"
    );
    for r in efc_h1_rows.iter().filter(|r| r.use_iv) {
        println!(
            "  {:<10} {:>6} {:>+9.4} {:>8.4} {:>8.3} {:>+8.4} {:>+8.4}",
            "2SLS",
            r.n,
            r.p_eq.bias,
            r.p_eq.rmse,
            r.p_eq.coverage_95,
            r.welfare_loss.bias,
            r.optimal_subsidy.bias
        );
    }
    println!(
        "  {:<10} {:>6} {:>9} {:>8} {:>8} {:>8}",
        "2SLS(DW)", "N", "Bias", "RMSE", "Cov95", "s*_Cov95"
    );
    for r in efc_h1_rows.iter().filter(|r| r.use_iv) {
        println!(
            "  {:<10} {:>6} {:>+9.4} {:>8.4} {:>8.3} {:>8.3}",
            "2SLS",
            r.n,
            r.welfare_loss.bias,
            r.welfare_loss.rmse,
            r.welfare_loss.coverage_95,
            r.optimal_subsidy.coverage_95
        );
    }
    println!("  H0 Size (beta_C = 0.00, alpha_0 = 600.0):");
    for r in &efc_h0_rows {
        let tag = if r.use_iv { "2SLS" } else { "OLS" };
        println!(
            "    {:<5} N={:>5}: bias={:+.4}, RMSE={:.4}, cov95={:.3}, size_5pct={:.3}",
            tag, r.n, r.beta_c.bias, r.beta_c.rmse, r.beta_c.coverage_95, r.beta_c.reject_rate_5pct
        );
    }
    println!("  2SLS Power Curve (N = 2,500, alpha_C = 500.0):");
    for r in &efc_power_rows {
        println!(
            "    beta_C={:.3}: mean={:.4}, bias={:+.4}, RMSE={:.4}, cov95={:.3}, power_5pct={:.3}",
            r.beta_c_true,
            r.beta_c.mean,
            r.beta_c.bias,
            r.beta_c.rmse,
            r.beta_c.coverage_95,
            r.beta_c.reject_rate_5pct
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part I — Experiment 1B: Bunching Finite-Sample Study
    // -----------------------------------------------------------------------
    let t_1b = Instant::now();
    let bunch_reps = 250usize;
    let bunch_boot = 100usize;
    let bunch_sizes = [5_000usize, 20_000, 100_000];
    let (b_h1_true, dz_h1_true) = exact_bunching_truth(0.08)?;
    let (b_pseudo, eps_pseudo) = theoretical_bunching_pseudo_truth(0.08)?;

    let mut bunch_mc_rows = Vec::new();
    for (idx, &n) in bunch_sizes.iter().enumerate() {
        let s0 = 40_000 + (idx as u64) * 1_000;
        let s1 = 50_000 + (idx as u64) * 1_000;
        bunch_mc_rows.push(run_bunching_mc_cell(
            n,
            bunch_reps,
            0.0,
            0.0,
            BootstrapMethod::Multinomial,
            bunch_boot,
            s0,
            n_threads,
        )?);
        bunch_mc_rows.push(run_bunching_mc_cell(
            n,
            bunch_reps,
            0.0,
            0.0,
            BootstrapMethod::Residual,
            bunch_boot,
            s0,
            n_threads,
        )?);
        bunch_mc_rows.push(run_bunching_mc_cell(
            n,
            bunch_reps,
            0.08,
            b_pseudo,
            BootstrapMethod::Multinomial,
            bunch_boot,
            s1,
            n_threads,
        )?);
        bunch_mc_rows.push(run_bunching_mc_cell(
            n,
            bunch_reps,
            0.08,
            b_pseudo,
            BootstrapMethod::Residual,
            bunch_boot,
            s1,
            n_threads,
        )?);
    }

    println!(
        "PART I.B — Part D Kink Bunching Monte Carlo (R = {bunch_reps}, B = {bunch_boot}) [{:.2}s]",
        t_1b.elapsed().as_secs_f64()
    );
    println!(
        "  H1 Truth (eps=0.08): dz*={:.2}, b_analytic={:.4} | Poly-7 pseudo-truth: b={:.4}, eps={:.4}",
        dz_h1_true,
        b_h1_true,
        b_pseudo,
        eps_pseudo.unwrap_or(f64::NAN)
    );
    println!(
        "  {:<12} {:>4} {:>7} {:>9} {:>8} {:>7} {:>8} {:>7} | {:>9} {:>8} {:>7} {:>4}",
        "Method",
        "H",
        "N",
        "Bias(b)",
        "RMSE(b)",
        "Cov95",
        "PCov95",
        "Rej5%",
        "Bias(e)",
        "RMSE(e)",
        "Cov95",
        "Fail"
    );
    for r in &bunch_mc_rows {
        let h_tag = if r.eps_0 == 0.0 { "H0" } else { "H1" };
        println!(
            "  {:<12} {:>4} {:>7} {:>+9.4} {:>8.4} {:>7.3} {:>8.3} {:>7.3} | {:>+9.4} {:>8.4} {:>7.3} {:>4}",
            r.method,
            h_tag,
            r.n,
            r.b.bias,
            r.b.rmse,
            r.b.coverage_95,
            r.b_pseudo_cov95,
            r.b.reject_rate_5pct,
            r.eps.bias,
            r.eps.rmse,
            r.eps.coverage_95,
            r.b.failed
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part II — Worked Empirical-Style Policy Exercise
    // -----------------------------------------------------------------------
    let t_ii = Instant::now();
    let panel_a = run_empirical_panel_a(n_threads)?;
    let panel_b = run_empirical_panel_b(n_threads)?;
    let panel_c = run_empirical_panel_c(n_threads)?;
    let panel_d = run_empirical_panel_d()?;

    println!(
        "PART II — WORKED EMPIRICAL POLICY EXERCISE [{:.2}s]",
        t_ii.elapsed().as_secs_f64()
    );
    println!("  Panel A — EFC (2010) & Mahoney-Weyl (2017) (N = 25,000, 50 firms, admin = $25):");
    for (name, r) in &panel_a.specs {
        println!(
            "    {:<20} AC'={:+.4} (se {:.4}) | p_eq={:.2} Q_eq={:.3} | DW={:.3} s*={:.2} | p_ic={:.2} DW_ic={:.3} | F={}",
            name,
            r.ac_slope_at_eq.estimate,
            r.ac_slope_at_eq.delta_se,
            r.p_eq.estimate,
            r.q_eq.estimate,
            r.welfare_loss.estimate,
            r.optimal_subsidy.estimate,
            r.p_imperfect_comp,
            r.welfare_loss_imperfect_comp,
            r.first_stage_robust_f
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "—".to_string())
        );
    }
    if let Some((_, r2)) = panel_a.specs.get(1) {
        println!(
            "    2SLS boot_se(DW)={:.4}, perm_p(AC')={:.4} | second-best s*(MCPF=0.20)=${:.2}",
            r2.welfare_loss.bootstrap_se.unwrap_or(f64::NAN),
            r2.selection_permutation_p_value.unwrap_or(f64::NAN),
            panel_a.second_best_subsidy_mcpf20
        );
    }

    println!(
        "\n  Panel B — EFRSC (2013) Selection on Moral Hazard ({} vs {}):",
        panel_b.ppo_name, panel_b.hdhp_name
    );
    for reg in [
        &panel_b.decomp.full_model,
        &panel_b.decomp.homogeneous_omega,
        &panel_b.decomp.zero_correlation,
        &panel_b.decomp.zero_moral_hazard,
    ] {
        println!(
            "    {:<24} s=[{:.3}, {:.3}] AC=[${:.0}, ${:.0}] E[m]=${:.0} E[W]=${:.0}",
            reg.label,
            reg.plan_shares[0],
            reg.plan_shares[1],
            reg.plan_avg_costs[0],
            reg.plan_avg_costs[1],
            reg.mean_total_spending,
            reg.social_welfare
        );
    }
    println!(
        "    SMH share={:.3}, SMH welfare loss=${:.2}/cap",
        panel_b.decomp.selection_on_moral_hazard_share, panel_b.decomp.smh_welfare_loss
    );
    println!(
        "    Linear CE analog (alpha 0.10 vs 0.20): risk=${:.2}, MH_priv=${:.2}, risk_prot=${:.2}, net_CE=${:.2}, insurer_MH_jump=${:.2} (ratio={:.1}x)",
        panel_b.linear_ce.actuarial_risk_transfer,
        panel_b.linear_ce.moral_hazard_surplus,
        panel_b.linear_ce.risk_protection_surplus,
        panel_b.linear_ce.net_ce_gain,
        panel_b.linear_ce.behavioral_insurer_cost_jump,
        panel_b.linear_ce.behavioral_insurer_cost_jump / panel_b.linear_ce.moral_hazard_surplus
    );

    println!("\n  Panel C — Medicare Part D Donut-Hole Bunching & Notch (N = 50,000, B = 500):");
    for (q, br) in &panel_c.poly_robustness {
        println!(
            "    Poly q={q} (mult. shift): b={:.4} (se {:.4}), eps_exact={:.4}, eps_lin={:.4}, mass_err={:.2e}",
            br.excess_mass_b,
            br.se_b.unwrap_or(f64::NAN),
            br.elasticity_exact.unwrap_or(f64::NAN),
            br.elasticity_linear,
            br.mass_conservation_error
        );
    }
    println!(
        "    Poly q=7 (unconstr.)  : b={:.4} (se {:.4}), eps_exact={:.4}, mass_err={:.2e}",
        panel_c.unconstrained.excess_mass_b,
        panel_c.unconstrained.se_b.unwrap_or(f64::NAN),
        panel_c.unconstrained.elasticity_exact.unwrap_or(f64::NAN),
        panel_c.unconstrained.mass_conservation_error
    );
    for (beta, br) in &panel_c.dynamic_bridge {
        println!(
            "    EFS dynamic beta={:.2}  : eps_dyn={:.4}",
            beta,
            br.elasticity_dynamic.unwrap_or(f64::NAN)
        );
    }
    println!(
        "    Kleven-Waseem Notch   : a*={:.3} (true 0.150), b_raw={:.3}, b_adj={:.3}, eps_RF={:.4}, eps_struct={:?}",
        panel_c.notch.friction_share,
        panel_c.notch.base.excess_mass_b,
        panel_c.notch.friction_adjusted_b,
        panel_c.notch.elasticity_reduced_form,
        panel_c.notch.elasticity_structural
    );

    println!(
        "\n  Panel D — ACA HHS-HCC Risk Adjustment, HCRP, Corridors & Equilibrium (N = 4,000, {} catastrophic):",
        panel_d.n_catastrophic
    );
    for (p, t) in panel_d
        .plans
        .iter()
        .zip(panel_d.transfers.plan_transfers.iter())
    {
        println!(
            "    {:<12} s={:.3} PLRS={:.3} ARF={:.3} | RA_pmpm={:+.2} HCRP=${:+.0} RC=${:+.0}",
            p.plan_id,
            t.market_share,
            p.plrs,
            p.arf,
            t.ra_transfer_pmpm,
            t.hcrp_transfer_total,
            t.rc_transfer_realized
        );
    }
    println!(
        "    Zero-sum residuals: RA={:.2e}, HCRP={:.2e} | RC proration={:.3}",
        panel_d.transfers.ra_zero_sum_residual,
        panel_d.transfers.hcrp_zero_sum_residual,
        panel_d.transfers.rc_proration_factor
    );
    println!(
        "    Payment Fit: R2 {:.4} -> {:.4} | CPM {:.4} -> {:.4} | power {:.3} -> {:.3} | Layton red. {:.1}%",
        panel_d.fit.r2_without_ra,
        panel_d.fit.r2_with_ra,
        panel_d.fit.cpm_without_ra,
        panel_d.fit.cpm_with_ra,
        panel_d.fit.power_without_ra,
        panel_d.fit.power_with_ra,
        100.0 * panel_d.fit.layton_selection_reduction_share
    );
    println!(
        "    Equilibrium: iters=({}, {}), CS_gain=${:.2} PMPM | P_with_RA=[{}]",
        panel_d.eq.iter_no_ra,
        panel_d.eq.iter_with_ra,
        panel_d.eq.consumer_surplus_gain,
        panel_d
            .eq
            .premiums_with_ra
            .iter()
            .map(|p| format!("${p:.1}"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    print_latex_tables(
        &efc_h1_rows,
        &efc_h0_rows,
        &efc_power_rows,
        &bunch_mc_rows,
        &panel_a,
        &panel_b,
        &panel_c,
        &panel_d,
    );

    println!("\nTotal elapsed: {:.2}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
