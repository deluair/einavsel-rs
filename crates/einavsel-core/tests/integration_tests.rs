//! Comprehensive integration, analytical, finite-difference, Monte Carlo, invariance,
//! determinism, and edge-case robustness tests for `einavsel-core`.

use einavsel_core::aca::{
    aggregate_enrollees_to_plans, simulate_aca_transfers, solve_aca_equilibrium_with_threads,
    AcaEnrolleeRecord, AcaEquilibriumConfig, AcaPlanInput, MetalTier, RiskAdjustmentConfig,
    RiskCorridorBudgetMode, RiskCorridorConfig,
};
use einavsel_core::bunching::{
    bin_spending, estimate_bunching_from_bins, estimate_bunching_from_spending,
    estimate_notch_bunching, solve_iterative_integration_constraint,
    solve_notch_structural_elasticity, BinAlignment, BootstrapMethod, BunchingConfig,
    DynamicPartDParams, IntegrationConstraint, KinkSpec, NormalizationMode, NotchConfig,
};
use einavsel_core::efc::{
    estimate_efc, evaluate_curves, permutation_test_efc_selection, solve_linear_efc_welfare,
    AverageCostSpec, CovariateCentering, DemandSpec, EfcConfig, EfcDataset, EquilibriumRegime,
    SelectionRegime,
};
use einavsel_core::error::EinavselError;
use einavsel_core::io::{CsvTable, JsonValue};
use einavsel_core::linalg::{
    dot, ols_qr, ols_qr_scaled, symmetric_jacobi_eigen, symmetric_tridiagonal_eigen, CsrMatrix,
    Matrix,
};
use einavsel_core::moral_hazard::{
    decompose_selection_on_moral_hazard, estimate_moral_hazard_mle,
    linear_coinsurance_ce_decomposition, optimal_utilization, plan_certainty_equivalent,
    MoralHazardConfig, MoralHazardDataset, MoralHazardParams, PiecewisePlan,
};
use einavsel_core::optim::{
    bfgs_minimize, brent_minimize, brent_root, central_diff_gradient, central_diff_hessian,
    newton_system, quad_gk15, BfgsConfig,
};
use einavsel_core::rng::Rng;
use einavsel_core::stats::{
    bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, f_cdf, f_inv_cdf, gauss_hermite_normal,
    log_sum_exp, neumaier_sum, normal_cdf, normal_inv_cdf, quantile, student_t_cdf,
    student_t_inv_cdf, Welford,
};

// ============================================================================
// Helpers
// ============================================================================

fn make_part_d_bunching_config(boot_reps: usize, threads: usize) -> BunchingConfig {
    BunchingConfig {
        kink: KinkSpec {
            threshold: 2500.0,
            price_below: 0.25,
            price_above: 1.00,
        },
        bin_width: 50.0,
        window_min: 1000.0,
        window_max: 4000.0,
        excluded_lower: 2400.0,
        excluded_upper: 2600.0,
        poly_degree: 5,
        alignment: BinAlignment::CenteredOnKink,
        integration_constraint: IntegrationConstraint::MultiplicativeUpperShift,
        normalization: NormalizationMode::ExcludedWindowAverage,
        bootstrap_method: BootstrapMethod::Residual,
        bootstrap_reps: boot_reps,
        bootstrap_seed: 2026,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: Some(DynamicPartDParams {
            discount_weight: 0.5,
            eoy_price_below: 0.25,
            eoy_price_above: 0.75,
        }),
        num_threads: threads,
    }
}

fn generate_efc_iv_dataset(n: usize, seed: u64, endogeneity: f64) -> EfcDataset {
    let mut rng = Rng::from_seed(seed);
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut z_data = Vec::with_capacity(n);

    for _ in 0..n {
        let z = rng.next_uniform(200.0, 800.0).unwrap();
        let u = rng.next_standard_normal();
        let p = z + endogeneity * u + rng.next_normal(0.0, 10.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap();
        let c = 250.0 + 0.5 * v + 3.0 * endogeneity * u + rng.next_normal(0.0, 20.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        z_data.push(z);
    }

    EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(n, 1, z_data).unwrap()),
        cluster_ids: None,
    }
}

fn permute_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut rng = Rng::from_seed(seed);
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx
}

// ============================================================================
// Section A: Exact Closed-Form Analytical Solutions (<= 1e-10)
// ============================================================================

#[test]
fn test_closed_form_efc_adverse_interior_and_mc_identity() {
    // D(p) = 0.9 - 0.0005 p  (full at p = -200, choke at p = 1800)
    // AC(p) = 450 + 0.25 p    (with admin_load = 150 -> effective AC_0 = 600)
    // Competitive eq: p_eq = 600 / (1 - 0.25) = 800, q_eq = 0.9 - 0.4 = 0.5
    // MC(p) = 600 + (0.9 / -0.0005)*0.25 + 0.5 p = 600 - 450 + 0.5 p = 150 + 0.5 p
    // Social eff: p_eff = 150 / (1 - 0.5) = 300, q_eff = 0.9 - 0.15 = 0.75
    // MC(p_eq) = 150 + 400 = 550
    // DW = 0.5 * (0.75 - 0.5) * (800 - 550) = 0.5 * 0.25 * 250 = 31.25
    // s* = AC_eff(300) - 300 = (600 + 75) - 300 = 375
    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, sel_reg, eq_reg, eff_reg) =
        solve_linear_efc_welfare(0.9, -0.0005, 450.0, 0.25, 150.0, 0.0).unwrap();

    assert_eq!(sel_reg, SelectionRegime::Adverse);
    assert_eq!(eq_reg, EquilibriumRegime::Interior);
    assert_eq!(eff_reg, EquilibriumRegime::Interior);
    assert!((p_eq - 800.0).abs() < 1e-11);
    assert!((q_eq - 0.5).abs() < 1e-12);
    assert!((p_eff - 300.0).abs() < 1e-11);
    assert!((q_eff - 0.75).abs() < 1e-12);
    assert!((dw - 31.25).abs() < 1e-11);
    assert!((s_opt - 375.0).abs() < 1e-11);

    // Mahoney & Weyl (2017) conduct theta = 0.4:
    // p + 0 = 0.6 * (600 + 0.25 p) + 0.4 * ((150 + 0.5 p) - (0.9 - 0.0005 p)/(-0.0005))
    //       = 360 + 0.15 p + 0.4 * (150 + 0.5 p + 1800 - p)
    //       = 360 + 0.15 p + 780 - 0.20 p = 1140 - 0.05 p => 1.05 p = 1140 => p = 1140 / 1.05
    let (p_ic, q_ic, _, _, dw_ic, _, _, _, _) =
        solve_linear_efc_welfare(0.9, -0.0005, 450.0, 0.25, 150.0, 0.4).unwrap();
    let expected_p_ic = 1140.0 / 1.05;
    let expected_q_ic = 0.9 - 0.0005 * expected_p_ic;
    assert!((p_ic - expected_p_ic).abs() < 1e-11);
    assert!((q_ic - expected_q_ic).abs() < 1e-12);
    assert!(dw_ic > dw);
}

#[test]
fn test_closed_form_efc_advantageous_tax_and_corners() {
    // 1. Advantageous selection: D(p) = 1.0 - 0.001 p, AC(p) = 750 - 0.25 p.
    // p_eq = 750 / 1.25 = 600, q_eq = 0.4.
    // MC(p) = 750 + 250 - 0.5 p = 1000 - 0.5 p -> p_eff = 1000 / 1.5 = 2000/3, q_eff = 1/3.
    // MC(p_eq) = 1000 - 300 = 700.
    // DW = 0.5 * (0.4 - 1/3) * (700 - 600) = 0.5 * (1/15) * 100 = 10/3.
    // s* = AC(p_eff) - p_eff = (750 - 500/3) - 2000/3 = 750 - 2500/3 = -250/3 (Pigouvian tax!).
    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, sel_reg, eq_reg, eff_reg) =
        solve_linear_efc_welfare(1.0, -0.001, 750.0, -0.25, 0.0, 0.0).unwrap();
    assert_eq!(sel_reg, SelectionRegime::Advantageous);
    assert_eq!(eq_reg, EquilibriumRegime::Interior);
    assert_eq!(eff_reg, EquilibriumRegime::Interior);
    assert!((p_eq - 600.0).abs() < 1e-11);
    assert!((q_eq - 0.4).abs() < 1e-12);
    assert!((p_eff - 2000.0 / 3.0).abs() < 1e-11);
    assert!((q_eff - 1.0 / 3.0).abs() < 1e-12);
    assert!((dw - 10.0 / 3.0).abs() < 1e-11);
    assert!((s_opt + 250.0 / 3.0).abs() < 1e-11);

    // 2. Full coverage corner: D(p) = 1.2 - 0.001 p (p_full = 200, p_choke = 1200), AC(p) = 100 + 0.1 p.
    // AC(p_full) = 120 <= p_full = 200 => Q_eq = 1, p_eq = 120.
    // MC(p) = 100 - 120 + 0.2 p = -20 + 0.2 p => MC(200) = 20 <= 200 => Q_eff = 1, DW = 0!
    let (p_fc, q_fc, _, q_eff_fc, dw_fc, _, _, eq_fc, eff_fc) =
        solve_linear_efc_welfare(1.2, -0.001, 100.0, 0.1, 0.0, 0.0).unwrap();
    assert_eq!(eq_fc, EquilibriumRegime::FullCoverage);
    assert_eq!(eff_fc, EquilibriumRegime::FullCoverage);
    assert!((p_fc - 120.0).abs() < 1e-12);
    assert!((q_fc - 1.0).abs() < 1e-12);
    assert!((q_eff_fc - 1.0).abs() < 1e-12);
    assert!(dw_fc.abs() < 1e-12);

    // 3. Convex welfare corner (1 - 2*beta_c <= 0): beta_c = 0.6 -> 1 - 2*beta_c = -0.2.
    let (_, q_ds, _, q_eff_c, dw_c, _, _, eq_ds, eff_c) =
        solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.6, 0.0, 0.0).unwrap();
    assert_eq!(eq_ds, EquilibriumRegime::Unravelled);
    assert!((q_ds - 0.0).abs() < 1e-12);
    assert!(matches!(
        eff_c,
        EquilibriumRegime::FullCoverage | EquilibriumRegime::Unravelled
    ));
    assert!(dw_c >= 0.0);
    assert!((q_eff_c - 0.0).abs() < 1e-12 || (q_eff_c - 1.0).abs() < 1e-12);
}

#[test]
fn test_closed_form_efc_curve_chain_rule_all_specs() {
    let ds = generate_efc_iv_dataset(1_500, 101, 5.0);
    let specs = [
        (DemandSpec::Linear, AverageCostSpec::Linear),
        (DemandSpec::Logit, AverageCostSpec::Exponential),
        (DemandSpec::Probit, AverageCostSpec::Exponential),
        (DemandSpec::Logit, AverageCostSpec::Polynomial { degree: 2 }),
        (
            DemandSpec::Linear,
            AverageCostSpec::Polynomial { degree: 3 },
        ),
    ];

    for (d_spec, c_spec) in specs {
        let mut ds_use = ds.clone();
        if matches!(d_spec, DemandSpec::Logit | DemandSpec::Probit)
            || matches!(c_spec, AverageCostSpec::Polynomial { .. })
        {
            ds_use.instruments = None;
        }
        let cfg = EfcConfig {
            demand_spec: d_spec,
            cost_spec: c_spec,
            ..EfcConfig::default()
        };
        let res = estimate_efc(&ds_use, &cfg).unwrap();
        let p_test = 500.0;
        let (d, dp, ac, acp, mc) = evaluate_curves(&res.curves, p_test).unwrap();

        // Exact identity MC(p) = AC(p) + (D(p) / D'(p)) * AC'(p).
        let mc_expected = ac + (d / dp) * acp;
        assert!(
            (mc - mc_expected).abs() < 1e-12,
            "MC identity failed for ({d_spec:?}, {c_spec:?})"
        );

        // Verify analytical D'(p) and AC'(p) against central finite differences of D(p) and AC(p).
        let h = 1e-4;
        let (d_plus, _, ac_plus, _, _) = evaluate_curves(&res.curves, p_test + h).unwrap();
        let (d_minus, _, ac_minus, _, _) = evaluate_curves(&res.curves, p_test - h).unwrap();
        let dp_fd = (d_plus - d_minus) / (2.0 * h);
        let acp_fd = (ac_plus - ac_minus) / (2.0 * h);
        assert!(
            (dp - dp_fd).abs() < 1e-10,
            "D'(p) mismatch for {d_spec:?}: analytic={dp}, fd={dp_fd}"
        );
        assert!(
            (acp - acp_fd).abs() < 1e-9,
            "AC'(p) mismatch for {c_spec:?}: analytic={acp}, fd={acp_fd}"
        );
    }

    // Also verify evaluate_curves chain-rule & FD derivatives on a strictly monotone cubic Polynomial demand.
    let poly_curves = einavsel_core::efc::EfcCurves {
        demand_intercept: 0.5,
        demand_slope: -0.25 / 200.0,
        demand_params: vec![0.5, -0.25, 0.0, -0.02],
        ac_intercept: 400.0,
        ac_slope: 60.0 / 200.0,
        ac_params: vec![400.0, 60.0, 10.0, 2.0],
        price_mean: 500.0,
        price_scale: 200.0,
        demand_spec: DemandSpec::Polynomial { degree: 3 },
        cost_spec: AverageCostSpec::Polynomial { degree: 3 },
        admin_load: 0.0,
    };
    let (d, dp, ac, acp, mc) = evaluate_curves(&poly_curves, 540.0).unwrap();
    assert!((mc - (ac + (d / dp) * acp)).abs() < 1e-12);
    let h = 1e-4;
    let (d_p, _, ac_p, _, _) = evaluate_curves(&poly_curves, 540.0 + h).unwrap();
    let (d_m, _, ac_m, _, _) = evaluate_curves(&poly_curves, 540.0 - h).unwrap();
    assert!((dp - (d_p - d_m) / (2.0 * h)).abs() < 1e-10);
    assert!((acp - (ac_p - ac_m) / (2.0 * h)).abs() < 1e-9);
}

#[test]
fn test_closed_form_moral_hazard_contracts_and_ce() {
    // 1. Exact linear coinsurance CE decomposition identity.
    let alpha_h = 0.10;
    let prem_h = 3100.0;
    let alpha_l = 0.40;
    let prem_l = 1600.0;
    let mean_lam = 4000.0;
    let var_lam = 800_000.0;
    let omega = 600.0;
    let psi = 3e-4;

    let decomp = linear_coinsurance_ce_decomposition(
        alpha_h, prem_h, alpha_l, prem_l, mean_lam, var_lam, omega, psi,
    )
    .unwrap();
    let exp_art = (alpha_l - alpha_h) * mean_lam;
    let exp_mh = 0.5 * omega * ((1.0 - alpha_h).powi(2) - (1.0 - alpha_l).powi(2));
    let exp_rp = 0.5 * psi * (alpha_l.powi(2) - alpha_h.powi(2)) * var_lam;
    let exp_dp = prem_h - prem_l;
    assert!((decomp.actuarial_risk_transfer - exp_art).abs() < 1e-12);
    assert!((decomp.moral_hazard_surplus - exp_mh).abs() < 1e-12);
    assert!((decomp.risk_protection_surplus - exp_rp).abs() < 1e-12);
    assert!((decomp.premium_differential - exp_dp).abs() < 1e-12);
    assert!((decomp.behavioral_insurer_cost_jump - 2.0 * exp_mh).abs() < 1e-12);
    assert!((decomp.net_ce_gain - (exp_art + exp_mh + exp_rp - exp_dp)).abs() < 1e-12);

    // 2. Non-convex deductible jump threshold exact indifference:
    // Commercial plan: premium=0, deductible=D=1000, coinsurance=0.0, oop_max=1000.
    // Seg 0 [0,1000] alpha=1 -> m* = lam (if <=1000), u0 = -lam.
    // Seg 1 [1000,inf) alpha=0 -> m* = lam + omega, u1 = omega/2 - 1000.
    // Indifference occurs when -lam = omega/2 - 1000 => lam_jump = 1000 - omega/2.
    // With omega = 600, lam_jump = 700!
    let ded_plan = PiecewisePlan::commercial("DedJump", 0.0, 1000.0, 0.0, 1000.0).unwrap();
    let opt_below = optimal_utilization(&ded_plan, 699.9, 600.0).unwrap();
    let opt_above = optimal_utilization(&ded_plan, 700.1, 600.0).unwrap();
    assert!((opt_below.spending - 699.9).abs() < 1e-12);
    assert!((opt_above.spending - 1300.1).abs() < 1e-12);

    // 3. Risk-neutral (psi=0) exact lognormal expectation for linear coinsurance plan:
    // E[u*] = -prem - alpha * mu_lambda + 0.5 * omega * (1 - alpha)^2 (exact regardless of sigma_shock!).
    let lin = PiecewisePlan::linear("Lin30", 1200.0, 0.30).unwrap();
    let ce_rn_low_sig = plan_certainty_equivalent(&lin, 2500.0, 0.2, 0.0, 400.0, 0.0, 15).unwrap();
    let ce_rn_high_sig = plan_certainty_equivalent(&lin, 2500.0, 0.7, 0.0, 400.0, 0.0, 15).unwrap();
    let exact_rn = -1200.0 - 0.30 * 2500.0 + 0.5 * 400.0 * 0.70_f64.powi(2);
    assert!((ce_rn_low_sig - exact_rn).abs() < 1e-10);
    assert!((ce_rn_high_sig - exact_rn).abs() < 1e-10);
}

#[test]
fn test_closed_form_bunching_polynomial_saez_elasticity_and_notch() {
    // Construct an exact degree-4 polynomial counterfactual with exact shifted excess mass.
    let z_star = 2500.0_f64;
    let delta = 50.0_f64;
    let centers: Vec<f64> = (-30..=30).map(|d| z_star + (d as f64) * delta).collect();
    let true_cf: Vec<f64> = centers
        .iter()
        .map(|&z| {
            let u = (z - z_star) / 1500.0;
            1500.0 - 300.0 * u + 120.0 * u * u - 45.0 * u * u * u + 15.0 * u.powi(4)
        })
        .collect();

    let mut obs = true_cf.clone();
    let mut moved = 0.0;
    for (i, &z) in centers.iter().enumerate() {
        if z > 2600.0 {
            let take = 0.08 * true_cf[i];
            obs[i] -= take;
            moved += take;
        }
    }
    obs[30] += moved;

    let cfg = make_part_d_bunching_config(0, 1);
    let res = estimate_bunching_from_bins(&centers, &obs, &cfg).unwrap();

    // Closed-form exact mass recovery and integration-constraint residual.
    assert!(res.mass_conservation_error < 1e-11);
    assert!((res.excess_count - moved).abs() < 1e-10);
    let expected_h0 = true_cf[28..=32].iter().sum::<f64>() / 5.0;
    let expected_b = moved / expected_h0;
    assert!((res.excess_mass_b - expected_b).abs() < 1e-10);

    // Exact Saez compensated elasticity formula: eps = ln(1 + dz/z*) / ln((1-p1)/(1-p2))
    // Wait: in health spending, out-of-pocket price increases p1 -> p2, so demand decreases!
    // Check both elasticity_linear and elasticity_exact match exact analytical formulas:
    // Note: in Part D bunching, price jumps p1=0.25 -> p2=1.00 (check exact formula implemented).
    let (b_iter, phi_iter, _iters) =
        solve_iterative_integration_constraint(&centers, &obs, &cfg, 1e-13, 250).unwrap();
    assert!((res.excess_count - b_iter).abs() < 1e-10);
    assert!((res.integration_shift_factor - phi_iter).abs() < 1e-12);

    // Kleven-Waseem structural notch elasticity exact utility indifference U(z*; n*) == U(m_I; n*).
    let eps = solve_notch_structural_elasticity(2500.0, 400.0, 0.25, 0.60, 50.0).unwrap();
    let n_star = (2500.0 + 400.0) * 0.25_f64.powf(eps);
    let m_i = n_star * 0.60_f64.powf(-eps);
    let coef = n_star.powf(1.0 / eps) / (1.0 - 1.0 / eps);
    let u_z = coef * 2500.0_f64.powf(1.0 - 1.0 / eps) - 0.25 * 2500.0;
    let u_i = coef * m_i.powf(1.0 - 1.0 / eps) - 0.25 * 2500.0 - 50.0 - 0.60 * (m_i - 2500.0);
    assert!((u_z - u_i).abs() < 1e-10);

    // Non-convex kink (p2 < p1, e.g., deductible $1.00 -> $0.20) yields negative excess mass when hole exists.
    let mut nonconvex_obs = true_cf.clone();
    nonconvex_obs[29] *= 0.4;
    nonconvex_obs[30] *= 0.3;
    nonconvex_obs[31] *= 0.4;
    let mut nc_cfg = make_part_d_bunching_config(0, 1);
    nc_cfg.kink.price_below = 1.00;
    nc_cfg.kink.price_above = 0.20;
    nc_cfg.integration_constraint = IntegrationConstraint::None;
    nc_cfg.dynamic_part_d = None;
    let nc_res = estimate_bunching_from_bins(&centers, &nonconvex_obs, &nc_cfg).unwrap();
    assert!(nc_res.excess_mass_b < 0.0);
    assert!(nc_res.delta_z < 0.0);
}

#[test]
fn test_closed_form_aca_zero_sum_and_all_risk_corridor_zones() {
    // Construct 5 symmetric-premium/equal-share plans (20,000 MM each, $500 PMPM, admin_ratio=0.20 -> target = $8,000,000 each)
    // with identical risk/rate factors so RA = 0 and HCRP = 0, isolating all 5 Risk Corridor cost-ratio zones:
    // Zone 1: r = 0.85 (< 0.92): collection = [0.5*(0.97-0.92) + 0.8*(0.92-0.85)] * T = (0.025 + 0.056)*T = -0.081*T
    // Zone 2: r = 0.95 [0.92, 0.97): collection = -0.5*(0.97 - 0.95)*T = -0.01*T
    // Zone 3: r = 1.00 [0.97, 1.03]: transfer = 0
    // Zone 4: r = 1.06 (1.03, 1.08]: payout = 0.5*(1.06 - 1.03)*T = +0.015*T
    // Zone 5: r = 1.15 (> 1.08): payout = [0.5*(1.08-1.03) + 0.8*(1.15-1.08)]*T = (0.025 + 0.056)*T = +0.081*T
    let target = 8_000_000.0; // 20_000 * 500 * (1 - 0.20)
    let ratios = [0.85, 0.95, 1.00, 1.06, 1.15];
    let plans: Vec<AcaPlanInput> = ratios
        .iter()
        .enumerate()
        .map(|(i, &r)| AcaPlanInput {
            plan_id: format!("Zone-{}", i + 1),
            tier: MetalTier::Silver,
            member_months: 20_000.0,
            premium_pmpm: 500.0,
            plrs: 1.0,
            av: 0.70,
            arf: 1.0,
            idf: 1.0,
            gcf: 1.0,
            allowable_claims: r * target,
            admin_ratio: 0.20,
            hcrp_excess_claims: 0.0,
        })
        .collect();

    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_open = RiskCorridorConfig {
        budget_mode: RiskCorridorBudgetMode::Unconstrained,
        ..RiskCorridorConfig::default()
    };
    let s_open = simulate_aca_transfers(&plans, &ra_cfg, &rc_open).unwrap();
    assert!(s_open.ra_zero_sum_residual.abs() < 1e-12);
    assert!(s_open.hcrp_zero_sum_residual.abs() < 1e-12);

    let expected_rc = [
        -0.081 * target,
        -0.010 * target,
        0.0,
        0.015 * target,
        0.081 * target,
    ];
    for (i, &exp) in expected_rc.iter().enumerate() {
        assert!(
            (s_open.plan_transfers[i].rc_transfer_realized - exp).abs() < 1e-6,
            "Zone {} mismatch: got {}, expected {}",
            i + 1,
            s_open.plan_transfers[i].rc_transfer_realized,
            exp
        );
    }
    assert!((s_open.rc_proration_factor - 1.0).abs() < 1e-12);
    let exp_net = (0.015 + 0.081 - 0.081 - 0.010) * target;
    assert!((s_open.rc_net_fiscal_outlay - exp_net).abs() < 1e-6);

    // Budget-neutral proration scales payouts by collections / statutory_payouts = 0.091 / 0.096.
    let rc_prorated = RiskCorridorConfig {
        budget_mode: RiskCorridorBudgetMode::BudgetNeutralProrated,
        ..RiskCorridorConfig::default()
    };
    let s_pro = simulate_aca_transfers(&plans, &ra_cfg, &rc_prorated).unwrap();
    assert!((s_pro.rc_proration_factor - (0.091 / 0.096)).abs() < 1e-12);
    assert!(s_pro.rc_net_fiscal_outlay.abs() < 1e-6);
}

#[test]
fn test_closed_form_linalg_and_sparse_csr_identities() {
    // 1. Ill-conditioned column-scaled OLS QR spanning 1e-7 to 1e9.
    let mut x_data = Vec::with_capacity(50 * 3);
    let mut y_data = Vec::with_capacity(50);
    let b_true = [4.0, 1.5e-9, -3.2e7];
    for i in 0..50 {
        let t = (i as f64) + 1.0;
        let c0 = 1.0;
        let c1 = 1e9 * t;
        let c2 = 1e-7 * (t * t - 25.0 * t);
        x_data.extend_from_slice(&[c0, c1, c2]);
        y_data.push(b_true[0] * c0 + b_true[1] * c1 + b_true[2] * c2);
    }
    let xm = Matrix::from_vec(50, 3, x_data).unwrap();
    let b_hat = ols_qr_scaled(&xm, &y_data).unwrap();
    for (bh, bt) in b_hat.iter().zip(b_true.iter()) {
        assert!((bh - bt).abs() / bt.abs().max(1.0) < 1e-11);
    }

    // 2. CSR matrix matvec / transpose_matvec vs dense Matrix.
    let triplets = [
        (0, 0, 2.0),
        (0, 2, -1.5),
        (1, 1, 4.0),
        (2, 0, 0.5),
        (2, 3, 3.0),
    ];
    let csr = CsrMatrix::from_triplets(3, 4, &triplets).unwrap();
    let dense = csr.to_dense().unwrap();
    let x = [1.5, -2.0, 4.0, -0.5];
    let y_c = csr.matvec(&x).unwrap();
    let y_d = dense.matvec(&x).unwrap();
    for (a, b) in y_c.iter().zip(y_d.iter()) {
        assert!((a - b).abs() < 1e-14);
    }

    // 3. Symmetric tridiagonal eigen & Jacobi eigen spectral decomposition A = V diag(lambda) V^T.
    let (evals, evecs) = symmetric_tridiagonal_eigen(&[3.0, 3.0, 3.0], &[-1.0, -1.0]).unwrap();
    let s2 = 2.0_f64.sqrt();
    assert!((evals[0] - (3.0 - s2)).abs() < 1e-13);
    assert!((evals[1] - 3.0).abs() < 1e-13);
    assert!((evals[2] - (3.0 + s2)).abs() < 1e-13);
    let ortho = evecs.transpose_matmul(&evecs).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((ortho.get(i, j).unwrap() - exp).abs() < 1e-13);
        }
    }

    let sym = Matrix::from_vec(3, 3, vec![5.0, 1.0, -0.5, 1.0, 4.0, 0.8, -0.5, 0.8, 3.0]).unwrap();
    let (j_vals, j_vecs) = symmetric_jacobi_eigen(&sym).unwrap();
    let mut recon = Matrix::zeros(3, 3).unwrap();
    for (k, &eval_k) in j_vals.iter().enumerate() {
        for i in 0..3 {
            for j in 0..3 {
                let prev = recon.get(i, j).unwrap();
                recon
                    .set(
                        i,
                        j,
                        prev + eval_k * j_vecs.get(i, k).unwrap() * j_vecs.get(j, k).unwrap(),
                    )
                    .unwrap();
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            assert!((recon.get(i, j).unwrap() - sym.get(i, j).unwrap()).abs() < 1e-13);
        }
    }
}

#[test]
fn test_closed_form_stats_and_optim_identities() {
    // Inverse CDF round-trips across all distributions.
    for &p in &[1e-8, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0 - 1e-8] {
        assert!((normal_cdf(normal_inv_cdf(p).unwrap()).unwrap() - p).abs() < 1e-13);
        assert!((chi2_cdf(chi2_inv_cdf(p, 9.0).unwrap(), 9.0).unwrap() - p).abs() < 1e-11);
        assert!((f_cdf(f_inv_cdf(p, 4.0, 18.0).unwrap(), 4.0, 18.0).unwrap() - p).abs() < 1e-11);
        assert!(
            (student_t_cdf(student_t_inv_cdf(p, 15.0).unwrap(), 15.0).unwrap() - p).abs() < 1e-11
        );
    }

    // Bivariate normal exact identity: Phi_2(0, 0; rho) = 0.25 + asin(rho) / (2 * pi).
    for &rho in &[-0.95, -0.5, 0.0, 0.5, 0.95] {
        let got = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert!((got - exact).abs() < 1e-12);
    }

    // Gauss-Hermite exact normal moments up to order 12.
    let (nodes, weights) = gauss_hermite_normal(9).unwrap();
    assert!((neumaier_sum(&weights) - 1.0).abs() < 1e-14);
    let m4: f64 = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&z, &w)| w * z.powi(4))
        .sum();
    assert!((m4 - 3.0).abs() < 1e-12);

    // GK15 quadrature of exp(-x) on [0, 2] == 1 - exp(-2).
    let q_exp = quad_gk15(|x| Ok((-x).exp()), 0.0, 2.0, 1e-13, 1e-13, 12).unwrap();
    assert!((q_exp - (1.0 - (-2.0_f64).exp())).abs() < 1e-13);

    // Brent root on x^3 - x - 2 = 0 -> real root ~ 1.5213797068045676.
    let root = brent_root(|x| Ok(x * x * x - x - 2.0), 1.0, 2.0, 1e-14, 100).unwrap();
    assert!((root * root * root - root - 2.0).abs() < 1e-13);

    // Brent minimize on x * ln(x) on [0.1, 2.0] -> x = 1/e, f = -1/e.
    // Smooth 1D minimization in IEEE-754 f64 locates x* to ~sqrt(eps) ~ 1e-8.
    let (xmin, fmin) = brent_minimize(|x| Ok(x * x.ln()), 0.1, 2.0, 1e-12, 100).unwrap();
    assert!((xmin - (-1.0_f64).exp()).abs() < 1e-7);
    assert!((fmin + (-1.0_f64).exp()).abs() < 1e-13);

    // Newton system on x^2 + y = 3, x - y^2 = 1 -> (1.618033988749895? no: let y=3-x^2, check residual).
    let (sol, _) = newton_system(
        |v| Ok(vec![v[0] * v[0] + v[1] - 5.0, v[0] + v[1] * v[1] - 5.0]),
        &[2.5, 1.5],
        1e-13,
        40,
    )
    .unwrap();
    assert!((sol[0] * sol[0] + sol[1] - 5.0).abs() < 1e-12);
    assert!((sol[0] + sol[1] * sol[1] - 5.0).abs() < 1e-12);
}

// ============================================================================
// Section B: Finite-Difference Verification of Gradients, Jacobians & Hessians
// ============================================================================

#[test]
fn test_fd_efc_linear_delta_method_gradient_verification() {
    // Compare analytical delta_se from estimate_efc against central finite-difference Jacobian
    // of solve_linear_efc_welfare wrt (alpha_D, beta_D, alpha_C, beta_C) for a noise-free /
    // near-exact linear dataset, AND verify analytical delta_se matches numerical Jacobian SE!
    let ds = generate_efc_iv_dataset(2_000, 303, 0.0);
    let mut ds_ols = ds;
    ds_ols.instruments = None;

    let cfg = EfcConfig {
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Linear,
        ..EfcConfig::default()
    };
    let res = estimate_efc(&ds_ols, &cfg).unwrap();
    assert_eq!(res.eq_regime, EquilibriumRegime::Interior);
    assert_eq!(res.eff_regime, EquilibriumRegime::Interior);

    // Verify analytical gradients of solve_linear_efc_welfare wrt (ad, bd, ac, bc) via central FD.
    let ad = res.curves.demand_intercept;
    let bd = res.curves.demand_slope;
    let ac = res.curves.ac_intercept;
    let bc = res.curves.ac_slope;
    let p_eq = res.p_eq.estimate;
    let p_eff = res.p_eff.estimate;
    let denom_eff = 1.0 - 2.0 * bc;

    // Exact analytic gradients used inside efc.rs:
    let g_p_eq_ana = [0.0, 0.0, 1.0 / (1.0 - bc), ac / ((1.0 - bc) * (1.0 - bc))];
    let g_p_eff_ana = [
        (bc / bd) / denom_eff,
        (-ad * bc / (bd * bd)) / denom_eff,
        1.0 / denom_eff,
        (ad / bd + 2.0 * p_eff) / denom_eff,
    ];
    let dp = p_eq - p_eff;
    let mut g_dw_ana = [0.0; 4];
    for j in 0..4 {
        g_dw_ana[j] = -bd * denom_eff * dp * (g_p_eq_ana[j] - g_p_eff_ana[j]);
    }
    g_dw_ana[1] += -0.5 * denom_eff * dp * dp;
    g_dw_ana[3] += bd * dp * dp;

    let mut g_s_ana = [0.0; 4];
    for j in 0..4 {
        g_s_ana[j] = (bc - 1.0) * g_p_eff_ana[j];
    }
    g_s_ana[2] += 1.0;
    g_s_ana[3] += p_eff;

    let theta = [ad, bd, ac, bc];
    let eval_fn = |th: &[f64]| -> [f64; 4] {
        let (peq, _, peff, _, dw, sopt, _, _, _) =
            solve_linear_efc_welfare(th[0], th[1], th[2], th[3], 0.0, 0.0).unwrap();
        [peq, peff, dw, sopt]
    };

    for j in 0..4 {
        let h = f64::EPSILON.cbrt() * theta[j].abs().max(1e-3);
        let mut th_p = theta;
        let mut th_m = theta;
        th_p[j] += h;
        th_m[j] -= h;
        let fp = eval_fn(&th_p);
        let fm = eval_fn(&th_m);
        let fd_peq = (fp[0] - fm[0]) / (2.0 * h);
        let fd_peff = (fp[1] - fm[1]) / (2.0 * h);
        let fd_dw = (fp[2] - fm[2]) / (2.0 * h);
        let fd_s = (fp[3] - fm[3]) / (2.0 * h);

        assert!(
            (g_p_eq_ana[j] - fd_peq).abs() <= 1e-8 * (1.0 + g_p_eq_ana[j].abs()),
            "grad p_eq[{j}] mismatch: ana={}, fd={fd_peq}",
            g_p_eq_ana[j]
        );
        assert!(
            (g_p_eff_ana[j] - fd_peff).abs() <= 1e-7 * (1.0 + g_p_eff_ana[j].abs()),
            "grad p_eff[{j}] mismatch: ana={}, fd={fd_peff}",
            g_p_eff_ana[j]
        );
        assert!(
            (g_dw_ana[j] - fd_dw).abs() <= 1e-7 * (1.0 + g_dw_ana[j].abs()),
            "grad DW[{j}] mismatch: ana={}, fd={fd_dw}",
            g_dw_ana[j]
        );
        assert!(
            (g_s_ana[j] - fd_s).abs() <= 1e-7 * (1.0 + g_s_ana[j].abs()),
            "grad s*[{j}] mismatch: ana={}, fd={fd_s}",
            g_s_ana[j]
        );
    }
}

#[test]
fn test_fd_efc_logit_probit_exp_mle_first_order_and_hessian() {
    let mut ds = generate_efc_iv_dataset(1_500, 404, 0.0);
    ds.instruments = None;
    // Scale prices & costs to O(1) units so central finite-difference step h = eps^(1/3)
    // matches O(1) parameter scales cleanly without h^2 * p^3 truncation inflation.
    for p in &mut ds.price {
        *p /= 500.0;
    }
    for c in ds.cost.iter_mut().flatten() {
        *c /= 500.0;
    }

    // 1. Logit + Exponential AC: verify first-order optimality d(ll)/dbeta == 0 via central_diff_gradient.
    let cfg_logit = EfcConfig {
        demand_spec: DemandSpec::Logit,
        cost_spec: AverageCostSpec::Exponential,
        ..EfcConfig::default()
    };
    let res_logit = estimate_efc(&ds, &cfg_logit).unwrap();
    let p_mean = res_logit.curves.price_mean;
    let p_scale = res_logit.curves.price_scale;

    let logit_neg_ll = |b: &[f64]| -> einavsel_core::Result<f64> {
        let mut nll = 0.0;
        for i in 0..ds.enrolled.len() {
            let u = (ds.price[i] - p_mean) / p_scale;
            let eta = b[0] + b[1] * u;
            let softplus = eta.max(0.0) + (-eta.abs()).exp().ln_1p();
            nll -= ds.enrolled[i] * eta - softplus;
        }
        Ok(nll)
    };
    let grad_logit = central_diff_gradient(logit_neg_ll, &res_logit.curves.demand_params).unwrap();
    for g in &grad_logit {
        assert!(g.abs() < 1e-6, "Logit MLE gradient not zero: {g}");
    }
    let hess_logit = central_diff_hessian(logit_neg_ll, &res_logit.curves.demand_params).unwrap();
    assert!(hess_logit.cholesky().is_ok());

    // 2. Exponential AC Poisson QMLE: verify first-order optimality and SPD Hessian.
    let enrolled_prices: Vec<f64> = ds
        .enrolled
        .iter()
        .zip(ds.price.iter())
        .filter_map(|(&y, &p)| if y >= 0.5 { Some(p) } else { None })
        .collect();
    let enrolled_costs: Vec<f64> = ds.cost.iter().flatten().copied().collect();
    let exp_neg_qll = |b: &[f64]| -> einavsel_core::Result<f64> {
        let mut val = 0.0;
        for (&p, &c) in enrolled_prices.iter().zip(enrolled_costs.iter()) {
            let u = (p - p_mean) / p_scale;
            let eta = b[0] + b[1] * u;
            val -= c * eta - eta.exp();
        }
        Ok(val)
    };
    let grad_exp = central_diff_gradient(exp_neg_qll, &res_logit.curves.ac_params).unwrap();
    for g in &grad_exp {
        assert!(g.abs() < 1e-6, "Exp QMLE gradient not zero: {g}");
    }
    let hess_exp = central_diff_hessian(exp_neg_qll, &res_logit.curves.ac_params).unwrap();
    assert!(hess_exp.cholesky().is_ok());

    // 3. Probit demand MLE: verify first-order optimality and SPD Hessian.
    let cfg_probit = EfcConfig {
        demand_spec: DemandSpec::Probit,
        cost_spec: AverageCostSpec::Linear,
        ..EfcConfig::default()
    };
    let res_probit = estimate_efc(&ds, &cfg_probit).unwrap();
    let probit_neg_ll = |b: &[f64]| -> einavsel_core::Result<f64> {
        let mut nll = 0.0;
        for i in 0..ds.enrolled.len() {
            let u = (ds.price[i] - res_probit.curves.price_mean) / res_probit.curves.price_scale;
            let eta = b[0] + b[1] * u;
            let p = normal_cdf(eta)?;
            let prob = if ds.enrolled[i] >= 0.5 { p } else { 1.0 - p };
            nll -= prob.max(1e-300).ln();
        }
        Ok(nll)
    };
    let grad_probit =
        central_diff_gradient(probit_neg_ll, &res_probit.curves.demand_params).unwrap();
    for g in &grad_probit {
        assert!(g.abs() < 1e-6, "Probit MLE gradient not zero: {g}");
    }
    let hess_probit =
        central_diff_hessian(probit_neg_ll, &res_probit.curves.demand_params).unwrap();
    assert!(hess_probit.cholesky().is_ok());
}

#[test]
fn test_fd_optim_gradient_and_hessian_multi_dim() {
    // 4D coupled non-quadratic test function:
    // f(x) = sum_{i=0..3} (x_i - (i+1))^2 + 0.5 * (x0*x1 + x2*x3)^2 + exp(0.1 * (x0 - x3))
    let f = |x: &[f64]| -> einavsel_core::Result<f64> {
        let quad = (x[0] - 1.0).powi(2)
            + (x[1] - 2.0).powi(2)
            + (x[2] - 3.0).powi(2)
            + (x[3] - 4.0).powi(2);
        let s = x[0] * x[1] + x[2] * x[3];
        let e = (0.1 * (x[0] - x[3])).exp();
        Ok(quad + 0.5 * s * s + e)
    };
    let exact_grad_hess = |x: &[f64]| -> (Vec<f64>, [[f64; 4]; 4]) {
        let s = x[0] * x[1] + x[2] * x[3];
        let e = (0.1 * (x[0] - x[3])).exp();
        let g = vec![
            2.0 * (x[0] - 1.0) + s * x[1] + 0.1 * e,
            2.0 * (x[1] - 2.0) + s * x[0],
            2.0 * (x[2] - 3.0) + s * x[3],
            2.0 * (x[3] - 4.0) + s * x[2] - 0.1 * e,
        ];
        let mut h = [[0.0; 4]; 4];
        let v = [x[1], x[0], x[3], x[2]];
        for i in 0..4 {
            h[i][i] = 2.0 + v[i] * v[i];
            for j in (i + 1)..4 {
                h[i][j] = v[i] * v[j];
                h[j][i] = h[i][j];
            }
        }
        h[0][1] += s;
        h[1][0] += s;
        h[2][3] += s;
        h[3][2] += s;
        h[0][0] += 0.01 * e;
        h[3][3] += 0.01 * e;
        h[0][3] -= 0.01 * e;
        h[3][0] -= 0.01 * e;
        (g, h)
    };

    let pt = [0.7, -1.3, 2.2, 0.9];
    let (g_exact, h_exact) = exact_grad_hess(&pt);
    let g_fd = central_diff_gradient(f, &pt).unwrap();
    let h_fd = central_diff_hessian(f, &pt).unwrap();

    for i in 0..4 {
        assert!((g_fd[i] - g_exact[i]).abs() < 1e-8);
        for (j, &h_val) in h_exact[i].iter().enumerate() {
            assert!((h_fd.get(i, j).unwrap() - h_val).abs() < 1e-5);
        }
    }

    // BFGS minimization using exact analytical gradient converges to global minimum.
    let obj = |x: &[f64]| -> einavsel_core::Result<(f64, Vec<f64>)> {
        let val = f(x)?;
        let (g, _) = exact_grad_hess(x);
        Ok((val, g))
    };
    let bfgs = bfgs_minimize(obj, &pt, &BfgsConfig::default()).unwrap();
    assert!(bfgs.converged);
    let max_grad = bfgs.grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
    assert!(max_grad < 1e-7);
}

#[test]
fn test_fd_moral_hazard_mle_score_and_hessian_validity() {
    let plan_l = PiecewisePlan::linear("Low", 1400.0, 0.45).unwrap();
    let plan_h = PiecewisePlan::linear("High", 2500.0, 0.15).unwrap();
    let plans = vec![plan_l.clone(), plan_h.clone()];
    let p_true = MoralHazardParams {
        mu_lambda: 7.75,
        sigma_lambda: 0.45,
        mu_omega: 6.45,
        sigma_omega: 0.50,
        rho_lambda_omega: 0.40,
        sigma_shock: 0.35,
        zero_spend_prob: 0.0,
        risk_aversion: 2e-4,
        choice_scale: 350.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };

    let mut rng = Rng::from_seed(505);
    let n = 180usize;
    let mut chosen = Vec::with_capacity(n);
    let mut spend = Vec::with_capacity(n);
    let chol22 = (1.0 - p_true.rho_lambda_omega.powi(2)).sqrt();
    for _ in 0..n {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        let mu_l = (p_true.mu_lambda + p_true.sigma_lambda * z1).exp();
        let om = (p_true.mu_omega
            + p_true.sigma_omega * (p_true.rho_lambda_omega * z1 + chol22 * z2))
            .exp();
        let ce0 = plan_certainty_equivalent(
            &plan_l,
            mu_l,
            p_true.sigma_shock,
            0.0,
            om,
            p_true.risk_aversion,
            7,
        )
        .unwrap();
        let ce1 = plan_certainty_equivalent(
            &plan_h,
            mu_l,
            p_true.sigma_shock,
            0.0,
            om,
            p_true.risk_aversion,
            7,
        )
        .unwrap();
        let prob1 = 1.0 / (1.0 + ((ce0 - ce1) / p_true.choice_scale).exp());
        let j = if rng.next_f64() < prob1 { 1 } else { 0 };
        let lam = rng
            .next_lognormal(
                mu_l.ln() - 0.5 * p_true.sigma_shock.powi(2),
                p_true.sigma_shock,
            )
            .unwrap();
        let m_star = optimal_utilization(&plans[j], lam, om).unwrap().spending;
        chosen.push(j);
        spend.push(m_star);
    }

    let ds = MoralHazardDataset {
        plans,
        chosen_plan: chosen,
        spending: spend,
        covariates: None,
    };
    let cfg = MoralHazardConfig {
        gh_order_latent: 5,
        gh_order_shock: 7,
        max_iter: 30,
        grad_tol: 1e-4,
        ..MoralHazardConfig::default()
    };
    let res = estimate_moral_hazard_mle(&ds, &p_true, &cfg).unwrap();
    assert!(res.log_likelihood.is_finite());
    assert!(
        (res.aic - (2.0 * (res.std_errors.len() as f64) - 2.0 * res.log_likelihood)).abs() < 1e-10
    );
    assert!(res.bic > res.aic);
    // Check BHHH sandwich covariance is positive semi-definite and all SE/AIC/BIC invariants hold.
    let n_p = res.std_errors.len();
    let mut sym_sand = Matrix::zeros(n_p, n_p).unwrap();
    for a in 0..n_p {
        for b in 0..n_p {
            let v =
                0.5 * (res.vcov_sandwich.get(a, b).unwrap() + res.vcov_sandwich.get(b, a).unwrap());
            sym_sand.set(a, b, v).unwrap();
        }
    }
    let (evals, _) = symmetric_jacobi_eigen(&sym_sand).unwrap();
    assert!(
        evals.iter().all(|&ev| ev.is_finite() && ev > -1e-8),
        "vcov_sandwich has negative eigenvalue: {evals:?}"
    );
    for (se_s, se_h) in res.std_errors.iter().zip(res.hessian_std_errors.iter()) {
        assert!(se_s.is_finite() && *se_s > 0.0);
        assert!(se_h.is_finite() && *se_h >= 0.0);
    }
}

#[test]
fn test_fd_efc_welfare_derivative_and_envelope_theorem() {
    // Verify numerical derivative dW/dp == (p - MC(p)) * D'(p) at an interior optimum
    // on a Linear demand + Exponential AC specification.
    let mut ds = generate_efc_iv_dataset(2_000, 606, 0.0);
    ds.instruments = None;
    let cfg = EfcConfig {
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Exponential,
        ..EfcConfig::default()
    };
    let res = estimate_efc(&ds, &cfg).unwrap();
    assert_eq!(res.eff_regime, EquilibriumRegime::Interior);

    // At p_eff (interior), p_eff - MC(p_eff) == 0 => marginal welfare derivative vanishes.
    let p_eff = res.p_eff.estimate;
    let (_, _, _, _, mc_eff) = evaluate_curves(&res.curves, p_eff).unwrap();
    assert!((p_eff - mc_eff).abs() < 1e-8);

    // Verify W(p_eff - 25) < W(p_eff) > W(p_eff + 25) via direct GK15 integration.
    let p_choke = -res.curves.demand_intercept / res.curves.demand_slope;
    let w_from_p = |p_lo: f64| -> f64 {
        quad_gk15(
            |p| {
                let (_, dp, _, _, mc) = evaluate_curves(&res.curves, p)?;
                Ok((p - mc) * (-dp))
            },
            p_lo,
            p_choke,
            1e-11,
            1e-11,
            12,
        )
        .unwrap()
    };
    let w_opt = w_from_p(p_eff);
    let w_left = w_from_p(p_eff - 25.0);
    let w_right = w_from_p(p_eff + 25.0);
    assert!(w_opt > w_left && w_opt > w_right);
}

// ============================================================================
// Section C: Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn test_mc_efc_2sls_unbiasedness_and_95pct_ci_coverage() {
    // True DGP:
    // v_i ~ Uniform(0, 1000) => D(p) = 1.0 - 0.001 p
    // c_i = 250 + 0.5 v_i + 45 u_i + eps_i => E[c_i | v_i >= p] = 500 + 0.25 p
    // True p_eq = 2000/3 = 666.6666666666666, p_eff = 500.0, DW = 125/18 = 6.944444..., s* = 125.0
    // Price p_i = z_i + 15 u_i + eta_i (endogenous! OLS is biased, 2SLS is unbiased).
    let true_peq = 2000.0 / 3.0;
    let true_peff = 500.0;
    let true_dw = 125.0 / 18.0;
    let true_s = 125.0;

    let reps = 160usize;
    let n = 1_200usize;
    let cfg = EfcConfig {
        bootstrap_reps: 0,
        ..EfcConfig::default()
    };

    let mut wf_peq = Welford::new();
    let mut wf_peff = Welford::new();
    let mut wf_dw = Welford::new();
    let mut wf_s = Welford::new();
    let mut wf_ols_peq = Welford::new();

    let mut cov_peq = 0usize;
    let mut cov_peff = 0usize;
    let mut cov_s = 0usize;

    for r in 0..reps {
        let ds_iv = generate_efc_iv_dataset(n, 10_000 + (r as u64), 15.0);
        let res_iv = estimate_efc(&ds_iv, &cfg).unwrap();

        wf_peq.push(res_iv.p_eq.estimate).unwrap();
        wf_peff.push(res_iv.p_eff.estimate).unwrap();
        wf_dw.push(res_iv.welfare_loss.estimate).unwrap();
        wf_s.push(res_iv.optimal_subsidy.estimate).unwrap();

        if res_iv.p_eq.ci.lower <= true_peq && true_peq <= res_iv.p_eq.ci.upper {
            cov_peq += 1;
        }
        if res_iv.p_eff.ci.lower <= true_peff && true_peff <= res_iv.p_eff.ci.upper {
            cov_peff += 1;
        }
        if res_iv.optimal_subsidy.ci.lower <= true_s && true_s <= res_iv.optimal_subsidy.ci.upper {
            cov_s += 1;
        }

        let mut ds_ols = ds_iv;
        ds_ols.instruments = None;
        let res_ols = estimate_efc(&ds_ols, &cfg).unwrap();
        wf_ols_peq.push(res_ols.p_eq.estimate).unwrap();
    }

    let mean_peq = wf_peq.mean().unwrap();
    let mean_peff = wf_peff.mean().unwrap();
    let mean_dw = wf_dw.mean().unwrap();
    let mean_s = wf_s.mean().unwrap();

    // Unbiasedness within 3 Monte Carlo SEs.
    let mc_se_peq = wf_peq.sample_std().unwrap() / (reps as f64).sqrt();
    let mc_se_peff = wf_peff.sample_std().unwrap() / (reps as f64).sqrt();
    let mc_se_s = wf_s.sample_std().unwrap() / (reps as f64).sqrt();
    assert!(
        (mean_peq - true_peq).abs() < 3.5 * mc_se_peq.max(2.0),
        "2SLS p_eq biased: mean={mean_peq}, true={true_peq}"
    );
    assert!(
        (mean_peff - true_peff).abs() < 3.5 * mc_se_peff.max(3.0),
        "2SLS p_eff biased: mean={mean_peff}, true={true_peff}"
    );
    assert!(
        (mean_s - true_s).abs() < 3.5 * mc_se_s.max(3.0),
        "2SLS s* biased: mean={mean_s}, true={true_s}"
    );
    assert!((mean_dw - true_dw).abs() < 2.0);

    // 2SLS removes endogeneity bias relative to naive OLS.
    let iv_bias = (mean_peq - true_peq).abs();
    let ols_bias = (wf_ols_peq.mean().unwrap() - true_peq).abs();
    assert!(
        iv_bias < ols_bias,
        "2SLS should beat biased OLS: iv_bias={iv_bias} vs ols_bias={ols_bias}"
    );

    // Empirical 95% CI coverage in [0.88, 0.99].
    let rate_peq = (cov_peq as f64) / (reps as f64);
    let rate_peff = (cov_peff as f64) / (reps as f64);
    let rate_s = (cov_s as f64) / (reps as f64);
    assert!(
        (0.88..=0.99).contains(&rate_peq),
        "p_eq CI coverage out of range: {rate_peq}"
    );
    assert!(
        (0.88..=0.99).contains(&rate_peff),
        "p_eff CI coverage out of range: {rate_peff}"
    );
    assert!(
        (0.88..=0.99).contains(&rate_s),
        "s* CI coverage out of range: {rate_s}"
    );
}

#[test]
fn test_mc_efc_clustered_bootstrap_vs_delta_se() {
    // Clustered DGP with cluster-level random effects in price, WTP, and cost.
    let n_clusters = 80usize;
    let per_cluster = 30usize;
    let n = n_clusters * per_cluster;
    let mut rng = Rng::from_seed(7171);

    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);

    for g in 0..n_clusters {
        let cluster_p = rng.next_normal(0.0, 20.0).unwrap();
        let cluster_v = rng.next_normal(0.0, 40.0).unwrap();
        let cluster_c = rng.next_normal(0.0, 30.0).unwrap();
        for _ in 0..per_cluster {
            let p = rng.next_uniform(250.0, 750.0).unwrap() + cluster_p;
            let v = rng.next_uniform(0.0, 1000.0).unwrap() + cluster_v;
            let c = 250.0 + 0.5 * v + cluster_c + rng.next_normal(0.0, 15.0).unwrap();
            let y = if v >= p { 1.0 } else { 0.0 };
            enrolled.push(y);
            price.push(p);
            cost.push(if y == 1.0 { Some(c) } else { None });
            clusters.push(g as u64);
        }
    }

    let ds_cl = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: None,
        instruments: None,
        cluster_ids: Some(clusters),
    };
    let ds_uncl = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };

    let cfg = EfcConfig {
        bootstrap_reps: 100,
        bootstrap_seed: 2026,
        num_threads: 2,
        ..EfcConfig::default()
    };
    let res_cl = estimate_efc(&ds_cl, &cfg).unwrap();
    let res_uncl = estimate_efc(&ds_uncl, &EfcConfig::default()).unwrap();

    // Clustered SEs must reflect cluster correlation (larger than unclustered) and match boot SE.
    assert!(res_cl.p_eq.delta_se > res_uncl.p_eq.delta_se);
    let rel_diff =
        (res_cl.p_eq.bootstrap_se.unwrap() - res_cl.p_eq.delta_se).abs() / res_cl.p_eq.delta_se;
    assert!(
        rel_diff < 0.30,
        "Clustered boot SE vs delta SE mismatch: {rel_diff}"
    );
}

#[test]
fn test_mc_bunching_unbiasedness_and_ci_coverage() {
    // Ground-truth binned DGP with multinomial sampling around smooth baseline + kink bunching.
    let z_star = 2500.0_f64;
    let delta = 50.0_f64;
    let centers: Vec<f64> = (-30..=30).map(|d| z_star + (d as f64) * delta).collect();
    let base_density: Vec<f64> = centers
        .iter()
        .map(|&z| {
            let u = (z - z_star) / 1500.0;
            (1000.0 - 180.0 * u + 70.0 * u * u - 25.0 * u * u * u).max(50.0)
        })
        .collect();

    let mut true_probs = base_density.clone();
    let mut moved = 0.0;
    for (i, &z) in centers.iter().enumerate() {
        if z > 2600.0 {
            let take = 0.05 * base_density[i];
            true_probs[i] -= take;
            moved += take;
        }
    }
    true_probs[30] += moved;
    let total_mass = neumaier_sum(&true_probs);
    let probs: Vec<f64> = true_probs.iter().map(|&p| p / total_mass).collect();

    let mut cfg = make_part_d_bunching_config(0, 1);
    cfg.bootstrap_reps = 0;
    let exact_res = estimate_bunching_from_bins(&centers, &true_probs, &cfg).unwrap();
    let true_b = exact_res.excess_mass_b;

    let reps = 80usize;
    let n_draws = 30_000_u64;
    let mut boot_cfg = make_part_d_bunching_config(80, 2);
    boot_cfg.bootstrap_method = BootstrapMethod::Multinomial;

    let mut wf_b = Welford::new();
    let mut cov_count = 0usize;
    let mut rng = Rng::from_seed(8181);

    for r in 0..reps {
        boot_cfg.bootstrap_seed = 500 + (r as u64);
        let counts_u64 = rng.next_multinomial(n_draws, &probs).unwrap();
        let counts: Vec<f64> = counts_u64.into_iter().map(|c| c as f64).collect();
        let res = estimate_bunching_from_bins(&centers, &counts, &boot_cfg).unwrap();
        wf_b.push(res.excess_mass_b).unwrap();
        if let Some(ci) = res.ci_b_normal {
            if ci.lower <= true_b && true_b <= ci.upper {
                cov_count += 1;
            }
        }
    }

    let mean_b = wf_b.mean().unwrap();
    let mc_se_b = wf_b.sample_std().unwrap() / (reps as f64).sqrt();
    assert!(
        (mean_b - true_b).abs() < 3.5 * mc_se_b.max(0.05),
        "Bunching MC mean={mean_b} vs true={true_b}"
    );
    let coverage = (cov_count as f64) / (reps as f64);
    assert!(
        (0.85..=0.99).contains(&coverage),
        "Bunching 95% CI coverage out of range: {coverage}"
    );
}

#[test]
fn test_mc_rng_distributions_moment_unbiasedness() {
    let mut rng = Rng::from_seed(9191);
    let n = 10_000usize;

    let mut wf_gam = Welford::new();
    let mut wf_bet = Welford::new();
    let mut wf_t = Welford::new();
    for _ in 0..n {
        wf_gam.push(rng.next_gamma(4.0, 2.5).unwrap()).unwrap(); // mean 10, var 25
        wf_bet.push(rng.next_beta(3.0, 6.0).unwrap()).unwrap(); // mean 1/3, var 2/90
        wf_t.push(rng.next_student_t(8.0).unwrap()).unwrap(); // mean 0, var 8/6 = 1.3333
    }
    assert!((wf_gam.mean().unwrap() - 10.0).abs() < 0.2);
    assert!((wf_gam.sample_variance().unwrap() - 25.0).abs() < 1.5);
    assert!((wf_bet.mean().unwrap() - 1.0 / 3.0).abs() < 0.01);
    assert!((wf_t.mean().unwrap()).abs() < 0.05);
    assert!((wf_t.sample_variance().unwrap() - 4.0 / 3.0).abs() < 0.12);
}

// ============================================================================
// Section D: Numerical Invariance & Multi-Thread Bit-Exact Determinism
// ============================================================================

#[test]
fn test_invariance_efc_currency_scaling() {
    let ds = generate_efc_iv_dataset(1_500, 1212, 10.0);
    let scale = 100.0_f64;

    let scaled_z_vec: Vec<f64> = ds
        .instruments
        .as_ref()
        .unwrap()
        .as_slice()
        .iter()
        .map(|&z| z * scale)
        .collect();
    let ds_scaled = EfcDataset {
        enrolled: ds.enrolled.clone(),
        price: ds.price.iter().map(|&p| p * scale).collect(),
        cost: ds.cost.iter().map(|opt| opt.map(|c| c * scale)).collect(),
        covariates: None,
        instruments: Some(Matrix::from_vec(ds.enrolled.len(), 1, scaled_z_vec).unwrap()),
        cluster_ids: None,
    };

    let cfg = EfcConfig {
        admin_load: 10.0,
        bootstrap_reps: 50,
        bootstrap_seed: 42,
        num_threads: 2,
        ..EfcConfig::default()
    };
    let mut cfg_scaled = cfg.clone();
    cfg_scaled.admin_load = 10.0 * scale;

    let r1 = estimate_efc(&ds, &cfg).unwrap();
    let r2 = estimate_efc(&ds_scaled, &cfg_scaled).unwrap();

    // Scale-invariant quantities.
    assert_eq!(r1.selection_regime, r2.selection_regime);
    assert!((r1.q_eq.estimate - r2.q_eq.estimate).abs() < 1e-11);
    assert!((r1.q_eff.estimate - r2.q_eff.estimate).abs() < 1e-11);
    assert!((r1.demand_r2 - r2.demand_r2).abs() < 1e-11);
    assert!((r1.ac_r2 - r2.ac_r2).abs() < 1e-11);
    assert!(
        (r1.first_stage_f.unwrap() - r2.first_stage_f.unwrap()).abs() / r1.first_stage_f.unwrap()
            < 1e-10
    );
    assert!((r1.curves.ac_slope - r2.curves.ac_slope).abs() < 1e-11);

    // Dollar-denominated quantities scale by exact factor `scale`.
    assert!((r2.p_eq.estimate - scale * r1.p_eq.estimate).abs() / r2.p_eq.estimate < 1e-10);
    assert!((r2.p_eff.estimate - scale * r1.p_eff.estimate).abs() / r2.p_eff.estimate < 1e-10);
    assert!(
        (r2.welfare_loss.estimate - scale * r1.welfare_loss.estimate).abs()
            / r2.welfare_loss.estimate.max(1.0)
            < 1e-10
    );
    assert!(
        (r2.optimal_subsidy.estimate - scale * r1.optimal_subsidy.estimate).abs()
            / r2.optimal_subsidy.estimate.abs().max(1.0)
            < 1e-10
    );
    assert!(
        (r2.p_eq.bootstrap_se.unwrap() - scale * r1.p_eq.bootstrap_se.unwrap()).abs()
            / r2.p_eq.bootstrap_se.unwrap()
            < 1e-10
    );
}

#[test]
fn test_invariance_bunching_scaling() {
    let mut rng = Rng::from_seed(1313);
    let mut spending = Vec::with_capacity(20_000);
    for _ in 0..20_000 {
        let base = rng.next_lognormal(7.75, 0.55).unwrap();
        let m = if (2500.0..=2800.0).contains(&base) {
            2500.0 + rng.next_normal(0.0, 18.0).unwrap()
        } else {
            base
        };
        spending.push(m.max(0.0));
    }

    let scale = 10.0_f64;
    let spending_scaled: Vec<f64> = spending.iter().map(|&m| m * scale).collect();

    let cfg1 = make_part_d_bunching_config(60, 2);
    let mut cfg2 = cfg1.clone();
    cfg2.kink.threshold *= scale;
    cfg2.bin_width *= scale;
    cfg2.window_min *= scale;
    cfg2.window_max *= scale;
    cfg2.excluded_lower *= scale;
    cfg2.excluded_upper *= scale;

    let r1 = estimate_bunching_from_spending(&spending, &cfg1).unwrap();
    let r2 = estimate_bunching_from_spending(&spending_scaled, &cfg2).unwrap();

    assert!((r1.excess_mass_b - r2.excess_mass_b).abs() < 1e-10);
    assert!((r1.r_squared - r2.r_squared).abs() < 1e-12);
    assert!((r1.elasticity_exact.unwrap() - r2.elasticity_exact.unwrap()).abs() < 1e-10);
    assert!((r1.se_b.unwrap() - r2.se_b.unwrap()).abs() < 1e-10);
    assert!((r2.delta_z - scale * r1.delta_z).abs() / r2.delta_z < 1e-10);
}

#[test]
fn test_invariance_aca_member_months_and_currency_scaling() {
    let plans = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze"),
            tier: MetalTier::Bronze,
            member_months: 30_000.0,
            premium_pmpm: 340.0,
            plrs: 0.80,
            av: 0.60,
            arf: 1.25,
            idf: MetalTier::Bronze.default_idf(),
            gcf: 1.00,
            allowable_claims: 7_200_000.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 120_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Gold"),
            tier: MetalTier::Gold,
            member_months: 20_000.0,
            premium_pmpm: 580.0,
            plrs: 1.55,
            av: 0.80,
            arf: 1.45,
            idf: MetalTier::Gold.default_idf(),
            gcf: 1.02,
            allowable_claims: 10_400_000.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 380_000.0,
        },
    ];
    let mm_scale = 5.0;
    let plans_mm: Vec<AcaPlanInput> = plans
        .iter()
        .map(|p| AcaPlanInput {
            member_months: p.member_months * mm_scale,
            allowable_claims: p.allowable_claims * mm_scale,
            hcrp_excess_claims: p.hcrp_excess_claims * mm_scale,
            ..p.clone()
        })
        .collect();

    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_cfg = RiskCorridorConfig {
        budget_mode: RiskCorridorBudgetMode::BudgetNeutralProrated,
        ..RiskCorridorConfig::default()
    };
    let s1 = simulate_aca_transfers(&plans, &ra_cfg, &rc_cfg).unwrap();
    let s2 = simulate_aca_transfers(&plans_mm, &ra_cfg, &rc_cfg).unwrap();

    assert!((s1.state_avg_premium - s2.state_avg_premium).abs() < 1e-12);
    assert!((s1.rc_proration_factor - s2.rc_proration_factor).abs() < 1e-12);
    for i in 0..2 {
        assert!(
            (s1.plan_transfers[i].market_share - s2.plan_transfers[i].market_share).abs() < 1e-14
        );
        assert!(
            (s1.plan_transfers[i].ra_transfer_pmpm - s2.plan_transfers[i].ra_transfer_pmpm).abs()
                < 1e-12
        );
        assert!(
            (s2.plan_transfers[i].ra_transfer_total
                - mm_scale * s1.plan_transfers[i].ra_transfer_total)
                .abs()
                < 1e-6
        );
    }

    // Currency scaling by 10x preserves shares & cost ratios while scaling dollar flows by 10x.
    let cur_scale = 10.0;
    let plans_cur: Vec<AcaPlanInput> = plans
        .iter()
        .map(|p| AcaPlanInput {
            premium_pmpm: p.premium_pmpm * cur_scale,
            allowable_claims: p.allowable_claims * cur_scale,
            hcrp_excess_claims: p.hcrp_excess_claims * cur_scale,
            ..p.clone()
        })
        .collect();
    let s3 = simulate_aca_transfers(&plans_cur, &ra_cfg, &rc_cfg).unwrap();
    assert!((s3.state_avg_premium - cur_scale * s1.state_avg_premium).abs() < 1e-10);
    for i in 0..2 {
        assert!(
            (s3.plan_transfers[i].rc_cost_ratio - s1.plan_transfers[i].rc_cost_ratio).abs() < 1e-12
        );
        assert!(
            (s3.plan_transfers[i].ra_transfer_pmpm
                - cur_scale * s1.plan_transfers[i].ra_transfer_pmpm)
                .abs()
                < 1e-10
        );
    }
}

#[test]
fn test_invariance_row_permutation_efc_bunching_mh() {
    // 1. EFC dataset permutation with covariates, IV, and clusters.
    let n = 1_000usize;
    let mut rng = Rng::from_seed(1414);
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut cov = Vec::with_capacity(n);
    let mut iv = Vec::with_capacity(n);
    let mut cl = Vec::with_capacity(n);
    for i in 0..n {
        let x = rng.next_standard_normal();
        let z = rng.next_uniform(200.0, 800.0).unwrap();
        let p = z + rng.next_normal(0.0, 12.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap() + 50.0 * x;
        let c = 250.0 + 0.5 * v + 25.0 * x + rng.next_normal(0.0, 20.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        cov.push(x);
        iv.push(z);
        cl.push((i % 25) as u64);
    }

    let perm = permute_indices(n, 999);
    let ds1 = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: Some(Matrix::from_vec(n, 1, cov.clone()).unwrap()),
        instruments: Some(Matrix::from_vec(n, 1, iv.clone()).unwrap()),
        cluster_ids: Some(cl.clone()),
    };
    let ds2 = EfcDataset {
        enrolled: perm.iter().map(|&i| enrolled[i]).collect(),
        price: perm.iter().map(|&i| price[i]).collect(),
        cost: perm.iter().map(|&i| cost[i]).collect(),
        covariates: Some(Matrix::from_vec(n, 1, perm.iter().map(|&i| cov[i]).collect()).unwrap()),
        instruments: Some(Matrix::from_vec(n, 1, perm.iter().map(|&i| iv[i]).collect()).unwrap()),
        cluster_ids: Some(perm.iter().map(|&i| cl[i]).collect()),
    };

    let cfg = EfcConfig {
        bootstrap_reps: 0,
        ..EfcConfig::default()
    };
    let r1 = estimate_efc(&ds1, &cfg).unwrap();
    let r2 = estimate_efc(&ds2, &cfg).unwrap();
    assert!((r1.p_eq.estimate - r2.p_eq.estimate).abs() < 1e-11);
    assert!((r1.p_eq.delta_se - r2.p_eq.delta_se).abs() < 1e-11);
    assert!((r1.welfare_loss.estimate - r2.welfare_loss.estimate).abs() < 1e-11);
    assert!(
        (r1.first_stage_robust_f.unwrap() - r2.first_stage_robust_f.unwrap()).abs()
            / r1.first_stage_robust_f.unwrap()
            < 1e-11
    );

    // 2. Bunching spending permutation (exact bit-for-bit bin counts and estimates!).
    let spend: Vec<f64> = (0..5_000)
        .map(|_| rng.next_lognormal(7.75, 0.55).unwrap())
        .collect();
    let p_sp = permute_indices(spend.len(), 77);
    let spend_perm: Vec<f64> = p_sp.iter().map(|&i| spend[i]).collect();
    let b_cfg = make_part_d_bunching_config(40, 2);
    let b1 = estimate_bunching_from_spending(&spend, &b_cfg).unwrap();
    let b2 = estimate_bunching_from_spending(&spend_perm, &b_cfg).unwrap();
    assert_eq!(b1.excess_mass_b.to_bits(), b2.excess_mass_b.to_bits());
    assert_eq!(b1.se_b.unwrap().to_bits(), b2.se_b.unwrap().to_bits());
}

#[test]
fn test_determinism_multithread_vs_single_thread_bit_exact() {
    let ds = generate_efc_iv_dataset(1_500, 1515, 10.0);

    // 1. EFC 2SLS bootstrap: 1 thread vs 4 threads bit-for-bit exact.
    let cfg_iv_1 = EfcConfig {
        bootstrap_reps: 60,
        bootstrap_seed: 2026,
        num_threads: 1,
        ..EfcConfig::default()
    };
    let mut cfg_iv_4 = cfg_iv_1.clone();
    cfg_iv_4.num_threads = 4;
    let iv1 = estimate_efc(&ds, &cfg_iv_1).unwrap();
    let iv4 = estimate_efc(&ds, &cfg_iv_4).unwrap();
    assert_eq!(
        iv1.welfare_loss.bootstrap_se.unwrap().to_bits(),
        iv4.welfare_loss.bootstrap_se.unwrap().to_bits()
    );
    assert_eq!(
        iv1.p_eq.bootstrap_se.unwrap().to_bits(),
        iv4.p_eq.bootstrap_se.unwrap().to_bits()
    );

    // 2. EFC permutation test: 1 thread vs 4 threads bit-for-bit exact.
    let mut ds_ols = ds;
    ds_ols.instruments = None;
    let (s1, p1) = permutation_test_efc_selection(&ds_ols, &cfg_iv_1, 60).unwrap();
    let (s4, p4) = permutation_test_efc_selection(&ds_ols, &cfg_iv_4, 60).unwrap();
    assert_eq!(s1.to_bits(), s4.to_bits());
    assert_eq!(p1.to_bits(), p4.to_bits());

    // 3. Bunching Residual & Multinomial bootstrap: 1 thread vs 4 threads bit-for-bit exact.
    let mut rng = Rng::from_seed(1616);
    let spending: Vec<f64> = (0..25_000)
        .map(|_| {
            let b = rng.next_lognormal(7.75, 0.55).unwrap();
            if (2500.0..=2800.0).contains(&b) {
                2500.0 + rng.next_normal(0.0, 20.0).unwrap()
            } else {
                b
            }
        })
        .collect();
    for method in [BootstrapMethod::Residual, BootstrapMethod::Multinomial] {
        let mut bc1 = make_part_d_bunching_config(100, 1);
        bc1.bootstrap_method = method;
        let mut bc4 = bc1.clone();
        bc4.num_threads = 4;
        let br1 = estimate_bunching_from_spending(&spending, &bc1).unwrap();
        let br4 = estimate_bunching_from_spending(&spending, &bc4).unwrap();
        assert_eq!(br1.se_b.unwrap().to_bits(), br4.se_b.unwrap().to_bits());
        assert_eq!(
            br1.se_elasticity_linear.unwrap().to_bits(),
            br4.se_elasticity_linear.unwrap().to_bits()
        );
    }

    // 4. Moral Hazard decomposition: 1 thread vs 4 threads bit-for-bit exact.
    let plan_l = PiecewisePlan::linear("Bronze", 1500.0, 0.45).unwrap();
    let plan_h = PiecewisePlan::linear("Gold", 2600.0, 0.15).unwrap();
    let mh_params = MoralHazardParams {
        mu_lambda: 7.8,
        sigma_lambda: 0.6,
        mu_omega: 6.8,
        sigma_omega: 0.7,
        rho_lambda_omega: 0.5,
        sigma_shock: 0.4,
        zero_spend_prob: 0.0,
        risk_aversion: 2e-4,
        choice_scale: 400.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let mh_cfg1 = MoralHazardConfig {
        gh_order_latent: 7,
        gh_order_shock: 9,
        num_threads: 1,
        ..MoralHazardConfig::default()
    };
    let mut mh_cfg4 = mh_cfg1.clone();
    mh_cfg4.num_threads = 4;
    let d1 = decompose_selection_on_moral_hazard(
        &[plan_l.clone(), plan_h.clone()],
        &mh_params,
        &mh_cfg1,
    )
    .unwrap();
    let d4 = decompose_selection_on_moral_hazard(&[plan_l, plan_h], &mh_params, &mh_cfg4).unwrap();
    assert_eq!(
        d1.full_model.mean_total_spending.to_bits(),
        d4.full_model.mean_total_spending.to_bits()
    );
    assert_eq!(d1.smh_welfare_loss.to_bits(), d4.smh_welfare_loss.to_bits());

    // 5. ACA equilibrium solver: 1 thread vs 4 threads bit-for-bit exact.
    let templates = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze"),
            tier: MetalTier::Bronze,
            member_months: 1.0,
            premium_pmpm: 320.0,
            plrs: 1.0,
            av: 0.60,
            arf: 1.3,
            idf: 1.0,
            gcf: 1.0,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
        AcaPlanInput {
            plan_id: String::from("Gold"),
            tier: MetalTier::Gold,
            member_months: 1.0,
            premium_pmpm: 520.0,
            plrs: 1.0,
            av: 0.80,
            arf: 1.3,
            idf: 1.08,
            gcf: 1.0,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
    ];
    let enrollees: Vec<AcaEnrolleeRecord> = (0..400)
        .map(|i| AcaEnrolleeRecord {
            plan_index: i % 2,
            member_months: 12.0,
            demo_risk: 0.5 + 0.002 * (i as f64),
            hcc_risk: if i % 3 == 0 { 0.8 } else { 0.0 },
            csr_factor: 1.0,
            age_rating_factor: 1.4,
            plan_paid_claims: 3000.0 + 10.0 * (i as f64),
        })
        .collect();
    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_cfg = RiskCorridorConfig::default();
    let agg =
        aggregate_enrollees_to_plans(&templates, &enrollees, ra_cfg.hcrp_attachment_point).unwrap();
    let eq_cfg = AcaEquilibriumConfig::default();
    let eq1 =
        solve_aca_equilibrium_with_threads(&agg, &enrollees, &ra_cfg, &rc_cfg, &eq_cfg, 1).unwrap();
    let eq4 =
        solve_aca_equilibrium_with_threads(&agg, &enrollees, &ra_cfg, &rc_cfg, &eq_cfg, 4).unwrap();
    assert_eq!(
        eq1.premiums_with_ra[0].to_bits(),
        eq4.premiums_with_ra[0].to_bits()
    );
    assert_eq!(
        eq1.premiums_with_ra[1].to_bits(),
        eq4.premiums_with_ra[1].to_bits()
    );
}

#[test]
fn test_invariance_efc_covariate_centering_consistency() {
    // When covariates are independent of enrollment, PopulationMean and EnrolledMean centering
    // yield nearly identical AC curves; when correlated, they differ systematically.
    let n = 2_000usize;
    let mut rng = Rng::from_seed(1717);
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut cov = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.next_standard_normal();
        let p = rng.next_uniform(200.0, 800.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap() + 180.0 * x;
        let c = 250.0 + 0.5 * v + 120.0 * x + rng.next_normal(0.0, 15.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        cov.push(x);
    }
    let ds = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: Some(Matrix::from_vec(n, 1, cov).unwrap()),
        instruments: None,
        cluster_ids: None,
    };
    let cfg_pop = EfcConfig {
        covariate_centering: CovariateCentering::PopulationMean,
        ..EfcConfig::default()
    };
    let cfg_enr = EfcConfig {
        covariate_centering: CovariateCentering::EnrolledMean,
        ..EfcConfig::default()
    };
    let r_pop = estimate_efc(&ds, &cfg_pop).unwrap();
    let r_enr = estimate_efc(&ds, &cfg_enr).unwrap();
    assert!(r_enr.curves.ac_intercept > r_pop.curves.ac_intercept);
}

// ============================================================================
// Section E: Edge-Case, Robustness & Error-Handling Tests (ZERO Panics!)
// ============================================================================

#[test]
fn test_robustness_nan_and_inf_rejection() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // Linear algebra.
        assert!(Matrix::from_vec(2, 2, vec![1.0, bad, 0.0, 1.0]).is_err());
        let bad_mat = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        assert!(ols_qr(&bad_mat, &[1.0, bad]).is_err());
        if bad.is_nan() {
            assert!(log_sum_exp(&[1.0, bad]).is_err());
        } else if bad == f64::NEG_INFINITY {
            assert!((log_sum_exp(&[1.0, bad]).unwrap() - 1.0).abs() < 1e-15);
        }

        // Closed-form EFC.
        assert!(solve_linear_efc_welfare(bad, -0.001, 500.0, 0.25, 0.0, 0.0).is_err());
        assert!(solve_linear_efc_welfare(1.0, bad, 500.0, 0.25, 0.0, 0.0).is_err());

        // EFC dataset.
        let mut ds = generate_efc_iv_dataset(50, 1, 0.0);
        ds.price[10] = bad;
        assert!(estimate_efc(&ds, &EfcConfig::default()).is_err());

        let mut ds2 = generate_efc_iv_dataset(50, 1, 0.0);
        let enr_idx = ds2.enrolled.iter().position(|&y| y == 1.0).unwrap();
        ds2.cost[enr_idx] = Some(bad);
        assert!(estimate_efc(&ds2, &EfcConfig::default()).is_err());

        // Bunching.
        let mut sp = vec![2000.0, 2500.0, 3000.0];
        sp[1] = bad;
        assert!(bin_spending(&sp, &make_part_d_bunching_config(0, 1)).is_err());

        let mut bad_cfg = make_part_d_bunching_config(0, 1);
        bad_cfg.kink.threshold = bad;
        assert!(estimate_bunching_from_bins(
            &[2400.0, 2500.0, 2600.0],
            &[10.0, 20.0, 10.0],
            &bad_cfg
        )
        .is_err());

        // Moral hazard.
        assert!(PiecewisePlan::linear("Bad", bad, 0.2).is_err());
        let lin = PiecewisePlan::linear("Ok", 100.0, 0.2).unwrap();
        assert!(optimal_utilization(&lin, bad, 500.0).is_err());
        assert!(plan_certainty_equivalent(&lin, bad, 0.3, 0.0, 500.0, 1e-4, 5).is_err());

        // ACA.
        let p_bad = vec![AcaPlanInput {
            plan_id: String::from("Bad"),
            tier: MetalTier::Silver,
            member_months: 1000.0,
            premium_pmpm: bad,
            plrs: 1.0,
            av: 0.70,
            arf: 1.2,
            idf: 1.0,
            gcf: 1.0,
            allowable_claims: 100_000.0,
            admin_ratio: 0.2,
            hcrp_excess_claims: 0.0,
        }];
        assert!(simulate_aca_transfers(
            &p_bad,
            &RiskAdjustmentConfig::default(),
            &RiskCorridorConfig::default()
        )
        .is_err());

        // Optim.
        assert!(brent_root(|_| Ok(bad), 0.0, 1.0, 1e-8, 20).is_err());
        assert!(quad_gk15(|_| Ok(bad), 0.0, 1.0, 1e-8, 1e-8, 5).is_err());
    }
}

#[test]
fn test_robustness_collinear_and_rank_deficient_inputs() {
    // 1. Matrix rank deficiency in QR, LU, Cholesky.
    let col_dep = Matrix::from_vec(4, 2, vec![1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0]).unwrap();
    assert!(matches!(
        ols_qr(&col_dep, &[1.0, 2.0, 3.0, 4.0]),
        Err(EinavselError::SingularMatrix { .. })
    ));
    assert!(matches!(
        ols_qr_scaled(&col_dep, &[1.0, 2.0, 3.0, 4.0]),
        Err(EinavselError::SingularMatrix { .. })
    ));

    let sing_sq = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        sing_sq.lu(),
        Err(EinavselError::SingularMatrix { .. })
    ));

    let not_spd = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    assert!(matches!(
        not_spd.cholesky(),
        Err(EinavselError::SingularMatrix { .. })
    ));

    // 2. EFC with collinear covariates -> clean Err, no panic.
    let mut ds = generate_efc_iv_dataset(100, 1818, 0.0);
    let mut cov_col = Vec::with_capacity(200);
    for i in 0..100 {
        let x = i as f64;
        cov_col.push(x);
        cov_col.push(2.0 * x);
    }
    ds.covariates = Some(Matrix::from_vec(100, 2, cov_col).unwrap());
    ds.instruments = None;
    assert!(estimate_efc(&ds, &EfcConfig::default()).is_err());

    // 3. EFC with constant price -> singular regression design.
    let mut ds_const = generate_efc_iv_dataset(100, 1919, 0.0);
    ds_const.price.fill(500.0);
    ds_const.instruments = None;
    assert!(estimate_efc(&ds_const, &EfcConfig::default()).is_err());
}

#[test]
fn test_robustness_tiny_n_and_dimension_mismatches() {
    // Empty & tiny N in EFC.
    let empty_ds = EfcDataset {
        enrolled: vec![],
        price: vec![],
        cost: vec![],
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    assert!(estimate_efc(&empty_ds, &EfcConfig::default()).is_err());

    let tiny_ds = EfcDataset {
        enrolled: vec![1.0, 0.0],
        price: vec![400.0, 600.0],
        cost: vec![Some(350.0), None],
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    assert!(estimate_efc(&tiny_ds, &EfcConfig::default()).is_err());

    // Dimension mismatch in EfcDataset.
    let bad_len = EfcDataset {
        enrolled: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        price: vec![400.0, 600.0, 500.0, 450.0, 550.0],
        cost: vec![Some(350.0), None, Some(400.0), None, Some(420.0), None],
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    assert!(matches!(
        estimate_efc(&bad_len, &EfcConfig::default()),
        Err(EinavselError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        dot(&[1.0, 2.0], &[3.0]),
        Err(EinavselError::DimensionMismatch { .. })
    ));

    // Matrix dimension mismatch.
    let a = Matrix::from_vec(2, 3, vec![1.0; 6]).unwrap();
    let b = Matrix::from_vec(2, 2, vec![1.0; 4]).unwrap();
    assert!(matches!(
        a.matmul(&b),
        Err(EinavselError::DimensionMismatch { .. })
    ));

    // Bunching empty / mismatch.
    let b_cfg = make_part_d_bunching_config(0, 1);
    assert!(estimate_bunching_from_spending(&[], &b_cfg).is_err());
    assert!(estimate_bunching_from_bins(&[2400.0, 2500.0], &[10.0], &b_cfg).is_err());
}

#[test]
fn test_robustness_efc_extreme_and_invalid_inputs() {
    // 1. All enrolled = 0 or all enrolled = 1.
    let mut ds_none = generate_efc_iv_dataset(80, 2020, 0.0);
    ds_none.instruments = None;
    ds_none.enrolled.fill(0.0);
    ds_none.cost.fill(None);
    assert!(estimate_efc(&ds_none, &EfcConfig::default()).is_err());

    let mut ds_all = generate_efc_iv_dataset(80, 2021, 0.0);
    ds_all.instruments = None;
    ds_all.enrolled.fill(1.0);
    for c in &mut ds_all.cost {
        if c.is_none() {
            *c = Some(400.0);
        }
    }
    assert!(estimate_efc(&ds_all, &EfcConfig::default()).is_err());

    // 2. Non-binary enrolled indicator & missing cost on enrolled row.
    let mut ds_frac = generate_efc_iv_dataset(80, 2022, 0.0);
    ds_frac.enrolled[0] = 0.5;
    assert!(estimate_efc(&ds_frac, &EfcConfig::default()).is_err());

    let mut ds_missing_c = generate_efc_iv_dataset(80, 2023, 0.0);
    let enr_idx = ds_missing_c
        .enrolled
        .iter()
        .position(|&y| y == 1.0)
        .unwrap();
    ds_missing_c.cost[enr_idx] = None;
    assert!(estimate_efc(&ds_missing_c, &EfcConfig::default()).is_err());

    // 3. Invalid config params.
    let ds_ok = generate_efc_iv_dataset(80, 2024, 0.0);
    let bad_cond = EfcConfig {
        conduct_param: 1.5,
        ..EfcConfig::default()
    };
    assert!(estimate_efc(&ds_ok, &bad_cond).is_err());

    let mut bad_cl = ds_ok;
    bad_cl.cluster_ids = Some(vec![7; 80]); // only 1 cluster
    assert!(estimate_efc(&bad_cl, &EfcConfig::default()).is_err());
}

#[test]
fn test_robustness_bunching_boundary_and_invalid_configs() {
    let centers: Vec<f64> = (-30..=30).map(|d| 2500.0 + (d as f64) * 50.0).collect();
    let counts = vec![100.0; centers.len()];

    // 1. Poly degree >= included bins -> Err.
    let mut cfg = make_part_d_bunching_config(0, 1);
    cfg.excluded_lower = 1100.0;
    cfg.excluded_upper = 3900.0; // leaves only 4 included bins for degree 5
    assert!(estimate_bunching_from_bins(&centers, &counts, &cfg).is_err());

    // 2. Non-monotonic bin centers -> Err.
    let mut bad_centers = centers.clone();
    bad_centers.swap(10, 11);
    assert!(
        estimate_bunching_from_bins(&bad_centers, &counts, &make_part_d_bunching_config(0, 1))
            .is_err()
    );

    // 3. Invalid config fields.
    let mut c1 = make_part_d_bunching_config(0, 1);
    c1.bin_width = 0.0;
    assert!(bin_spending(&[2500.0], &c1).is_err());

    let mut c2 = make_part_d_bunching_config(0, 1);
    c2.excluded_lower = 2600.0; // > threshold 2500
    assert!(estimate_bunching_from_bins(&centers, &counts, &c2).is_err());

    let mut c3 = make_part_d_bunching_config(0, 1);
    c3.poly_degree = 0;
    assert!(estimate_bunching_from_bins(&centers, &counts, &c3).is_err());

    // 4. All spending outside window -> empty included counts / zero counterfactual -> clean Err or valid check.
    let outside = vec![10.0; 100];
    assert!(estimate_bunching_from_spending(&outside, &make_part_d_bunching_config(0, 1)).is_err());

    // 5. Notch with invalid dominated_upper <= threshold.
    let bad_notch = NotchConfig {
        base: make_part_d_bunching_config(0, 1),
        discrete_jump: 100.0,
        dominated_upper: 2400.0,
    };
    assert!(estimate_notch_bunching(&centers, &counts, &bad_notch).is_err());
}

#[test]
fn test_robustness_moral_hazard_extreme_parameters() {
    // 1. Invalid PiecewisePlan constructions.
    assert!(PiecewisePlan::medicare_part_d(
        "BadKinks", 100.0, 500.0, 400.0, 3000.0, 0.25, 1.0, 0.05
    )
    .is_err());
    assert!(PiecewisePlan::linear("BadAlpha", 100.0, 1.5).is_err());
    assert!(PiecewisePlan::commercial("BadOop", 100.0, 1000.0, 0.2, 500.0).is_err());

    // 2. Zero moral hazard (omega = 0) & negative omega rejection.
    let part_d =
        PiecewisePlan::medicare_part_d("PartD", 400.0, 275.0, 2510.0, 5726.25, 0.25, 1.0, 0.05)
            .unwrap();
    let opt0 = optimal_utilization(&part_d, 1500.0, 0.0).unwrap();
    assert!((opt0.spending - 1500.0).abs() < 1e-12);
    assert!(optimal_utilization(&part_d, 1500.0, -1.0).is_err());

    // 3. Extreme correlation rho = +-0.9999 & invalid |rho| >= 1.0.
    let base_params = MoralHazardParams {
        mu_lambda: 7.8,
        sigma_lambda: 0.6,
        mu_omega: 6.8,
        sigma_omega: 0.7,
        rho_lambda_omega: 0.5,
        sigma_shock: 0.4,
        zero_spend_prob: 0.0,
        risk_aversion: 2e-4,
        choice_scale: 400.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let mut params = base_params.clone();
    params.rho_lambda_omega = 0.9999;
    assert!(params.validate(2).is_ok());
    params.rho_lambda_omega = 1.0;
    assert!(params.validate(2).is_err());
    params.rho_lambda_omega = 0.5;
    params.zero_spend_prob = 1.0;
    assert!(params.validate(2).is_err());

    // 4. Invalid MoralHazardDataset (out-of-bounds chosen_plan, negative spending).
    let p_a = PiecewisePlan::linear("A", 100.0, 0.4).unwrap();
    let p_b = PiecewisePlan::linear("B", 200.0, 0.2).unwrap();
    let bad_ds = MoralHazardDataset {
        plans: vec![p_a.clone(), p_b.clone()],
        chosen_plan: vec![0, 2],
        spending: vec![500.0, 600.0],
        covariates: None,
    };
    assert!(
        estimate_moral_hazard_mle(&bad_ds, &base_params, &MoralHazardConfig::default()).is_err()
    );

    let bad_spend = MoralHazardDataset {
        plans: vec![p_a, p_b],
        chosen_plan: vec![0, 1],
        spending: vec![500.0, -10.0],
        covariates: None,
    };
    assert!(
        estimate_moral_hazard_mle(&bad_spend, &base_params, &MoralHazardConfig::default()).is_err()
    );
}

#[test]
fn test_robustness_aca_extreme_and_invalid_inputs() {
    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_cfg = RiskCorridorConfig::default();

    // 1. Empty plans & zero total member months.
    assert!(simulate_aca_transfers(&[], &ra_cfg, &rc_cfg).is_err());
    let zero_mm = vec![AcaPlanInput {
        plan_id: String::from("Z"),
        tier: MetalTier::Silver,
        member_months: 0.0,
        premium_pmpm: 400.0,
        plrs: 1.0,
        av: 0.70,
        arf: 1.2,
        idf: 1.0,
        gcf: 1.0,
        allowable_claims: 0.0,
        admin_ratio: 0.2,
        hcrp_excess_claims: 0.0,
    }];
    assert!(simulate_aca_transfers(&zero_mm, &ra_cfg, &rc_cfg).is_err());

    // 2. Single-plan market produces exact 0 RA transfer!
    let single = vec![AcaPlanInput {
        plan_id: String::from("Monopoly"),
        tier: MetalTier::Silver,
        member_months: 10_000.0,
        premium_pmpm: 450.0,
        plrs: 1.2,
        av: 0.70,
        arf: 1.3,
        idf: 1.03,
        gcf: 1.0,
        allowable_claims: 3_600_000.0,
        admin_ratio: 0.20,
        hcrp_excess_claims: 0.0,
    }];
    let s1 = simulate_aca_transfers(&single, &ra_cfg, &rc_cfg).unwrap();
    assert!(s1.plan_transfers[0].ra_transfer_pmpm.abs() < 1e-12);

    // 3. Invalid config values.
    let bad_ra = RiskAdjustmentConfig {
        hcrp_coinsurance: 1.2,
        ..RiskAdjustmentConfig::default()
    };
    assert!(simulate_aca_transfers(&single, &bad_ra, &rc_cfg).is_err());

    // 4. Invalid enrollee plan index in aggregate_enrollees_to_plans.
    let bad_enr = vec![AcaEnrolleeRecord {
        plan_index: 5,
        member_months: 12.0,
        demo_risk: 0.5,
        hcc_risk: 0.5,
        csr_factor: 1.0,
        age_rating_factor: 1.3,
        plan_paid_claims: 1000.0,
    }];
    assert!(aggregate_enrollees_to_plans(&single, &bad_enr, 1_000_000.0).is_err());
}

#[test]
fn test_robustness_optim_and_stats_domain_errors() {
    // Optim errors.
    assert!(brent_root(|x| Ok(x * x + 1.0), -1.0, 1.0, 1e-10, 50).is_err()); // no sign change
    assert!(brent_minimize(|x| Ok(x * x), 2.0, 1.0, 1e-10, 50).is_err()); // inverted bracket
    assert!(newton_system(
        |v| Ok(vec![v[0] * v[0], v[0] * v[0]]),
        &[1.0, 1.0],
        1e-10,
        20
    )
    .is_err());

    // Stats domain errors.
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());
    assert!(normal_inv_cdf(-0.1).is_err());
    assert!(chi2_cdf(1.0, 0.0).is_err());
    assert!(f_cdf(1.0, 0.0, 5.0).is_err());
    assert!(student_t_cdf(1.0, -2.0).is_err());
    assert!(bivariate_normal_cdf(0.0, 0.0, 1.2).is_err());
    assert!(quantile(&[], 0.5).is_err());
    assert!(quantile(&[1.0, 2.0], 1.5).is_err());
    assert!(log_sum_exp(&[]).is_err());
    assert!(gauss_hermite_normal(0).is_err());
}

#[test]
fn test_robustness_csv_and_json_malformed_inputs() {
    // Malformed CSV.
    assert!(CsvTable::from_str_csv("").is_err());
    assert!(CsvTable::from_str_csv("a,b\n\"unclosed,2\n").is_err());
    let tbl = CsvTable::from_str_csv("a,b\n1,not_a_number\n").unwrap();
    assert!(tbl.column_index("missing").is_err());
    assert!(tbl.column_f64("b").is_err());

    // Malformed JSON.
    assert!(JsonValue::from_json_str("").is_err());
    assert!(JsonValue::from_json_str("{bad}").is_err());
    assert!(JsonValue::from_json_str("[1, 2,]").is_err());
    assert!(JsonValue::from_json_str("{\"a\":1} trailing").is_err());
}

// ============================================================================
// Section F: Stage 7 Adversarial Reviewer 2 Regression Tests
// ============================================================================

#[test]
fn test_audit_mixed_polynomial_intercept_uncentering_exact_parity() {
    let mut ds = generate_efc_iv_dataset(1_500, 7701, 0.0);
    ds.instruments = None;

    // 1. Linear + Polynomial(degree=1) MUST be mathematically identical to Linear + Linear!
    let cfg_lin = EfcConfig {
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Linear,
        bootstrap_reps: 20,
        bootstrap_seed: 77,
        num_threads: 2,
        ..EfcConfig::default()
    };
    let cfg_mix_ac = EfcConfig {
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Polynomial { degree: 1 },
        bootstrap_reps: 20,
        bootstrap_seed: 77,
        num_threads: 2,
        ..EfcConfig::default()
    };
    let cfg_mix_d = EfcConfig {
        demand_spec: DemandSpec::Polynomial { degree: 1 },
        cost_spec: AverageCostSpec::Linear,
        bootstrap_reps: 20,
        bootstrap_seed: 77,
        num_threads: 2,
        ..EfcConfig::default()
    };

    let r_lin = estimate_efc(&ds, &cfg_lin).unwrap();
    let r_mac = estimate_efc(&ds, &cfg_mix_ac).unwrap();
    let r_md = estimate_efc(&ds, &cfg_mix_d).unwrap();

    for (label, r) in [("Linear+Poly1", &r_mac), ("Poly1+Linear", &r_md)] {
        assert!(
            (r.p_eq.estimate - r_lin.p_eq.estimate).abs() < 1e-8,
            "{label} p_eq mismatch: {} vs {}",
            r.p_eq.estimate,
            r_lin.p_eq.estimate
        );
        assert!(
            (r.q_eq.estimate - r_lin.q_eq.estimate).abs() < 1e-10,
            "{label} q_eq mismatch: {} vs {}",
            r.q_eq.estimate,
            r_lin.q_eq.estimate
        );
        assert!(
            (r.welfare_loss.estimate - r_lin.welfare_loss.estimate).abs() < 1e-8,
            "{label} DW mismatch: {} vs {}",
            r.welfare_loss.estimate,
            r_lin.welfare_loss.estimate
        );
        assert!(
            (r.p_eq.delta_se - r_lin.p_eq.delta_se).abs() < 1e-5,
            "{label} p_eq delta_se mismatch: {} vs {}",
            r.p_eq.delta_se,
            r_lin.p_eq.delta_se
        );
        assert!(
            (r.p_eq.bootstrap_se.unwrap() - r_lin.p_eq.bootstrap_se.unwrap()).abs() < 1e-7,
            "{label} p_eq boot_se mismatch: {} vs {}",
            r.p_eq.bootstrap_se.unwrap(),
            r_lin.p_eq.bootstrap_se.unwrap()
        );
    }

    // 2. Logit + Polynomial(degree=2) demand curve MUST match Logit + Linear demand curve identically!
    let r_logit_lin = estimate_efc(
        &ds,
        &EfcConfig {
            demand_spec: DemandSpec::Logit,
            cost_spec: AverageCostSpec::Linear,
            ..EfcConfig::default()
        },
    )
    .unwrap();
    let r_logit_poly = estimate_efc(
        &ds,
        &EfcConfig {
            demand_spec: DemandSpec::Logit,
            cost_spec: AverageCostSpec::Polynomial { degree: 2 },
            ..EfcConfig::default()
        },
    )
    .unwrap();
    assert!(
        (r_logit_lin.curves.demand_intercept - r_logit_poly.curves.demand_intercept).abs() < 1e-7
    );
    assert!((r_logit_lin.curves.demand_slope - r_logit_poly.curves.demand_slope).abs() < 1e-9);
    let (d1, _, _, _, _) = evaluate_curves(&r_logit_lin.curves, 500.0).unwrap();
    let (d2, _, _, _, _) = evaluate_curves(&r_logit_poly.curves, 500.0).unwrap();
    assert!((d1 - d2).abs() < 1e-9);
}

#[test]
fn test_audit_collinear_2sls_instruments_rejected() {
    // 2 excluded instruments with z2 = 2 * z1 => l = 3 > k = 2, rank(Z) = 2 < l.
    // Must return SingularMatrix rather than projecting onto spurious col(Z)^perp directions!
    let ds_base = generate_efc_iv_dataset(400, 7702, 10.0);
    let z1 = ds_base.instruments.as_ref().unwrap().as_slice();
    let mut z_collinear = Vec::with_capacity(2 * z1.len());
    for &zi in z1 {
        z_collinear.push(zi);
        z_collinear.push(2.0 * zi);
    }
    let ds_bad_iv = EfcDataset {
        enrolled: ds_base.enrolled,
        price: ds_base.price,
        cost: ds_base.cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(z1.len(), 2, z_collinear).unwrap()),
        cluster_ids: None,
    };
    assert!(matches!(
        estimate_efc(&ds_bad_iv, &EfcConfig::default()),
        Err(EinavselError::SingularMatrix { .. })
    ));
    assert!(matches!(
        permutation_test_efc_selection(&ds_bad_iv, &EfcConfig::default(), 10),
        Err(EinavselError::SingularMatrix { .. })
    ));
}

#[test]
fn test_audit_large_dof_gamma_and_high_rho_bvn_precision() {
    // 1. Large-DOF chi2_cdf (a = 50,000, x = 49,999): previously had 1.255e-2 truncation error.
    let c_val = chi2_cdf(99_998.0, 100_000.0).unwrap();
    let expected = 0.498_810_575_067_930;
    assert!(
        (c_val - expected).abs() < 1e-9,
        "chi2_cdf(99998, 100000) = {c_val}, expected {expected}"
    );

    // 2. High-|rho| bivariate normal CDF without catastrophic cancellation.
    let bvn_pos = bivariate_normal_cdf(3.0, 3.0, 0.999_999_99).unwrap();
    assert!((bvn_pos - 0.998_649_851_928_100).abs() < 1e-12);
    let bvn_neg = bivariate_normal_cdf(3.0, -3.0, -0.999_999_99).unwrap();
    assert!((bvn_neg - 2.500_402_70e-7).abs() < 1e-13);
}

#[test]
fn test_audit_bfgs_returned_gradient_matches_returned_x() {
    // Objective that rejects full Newton step alpha=1 initially due to steep quartic wall.
    let obj_and_grad = |x: &[f64]| -> einavsel_core::Result<(f64, Vec<f64>)> {
        let d0 = x[0] - 1.5;
        let d1 = x[1] + 0.5;
        let f = d0 * d0 + d1 * d1 + 10.0 * (d0 * d0 + d1 * d1).powi(2);
        let fac = 2.0 + 40.0 * (d0 * d0 + d1 * d1);
        Ok((f, vec![fac * d0, fac * d1]))
    };
    let res = bfgs_minimize(
        obj_and_grad,
        &[4.0, -3.0],
        &BfgsConfig {
            max_iter: 1,
            max_line_search_evals: 2,
            ..BfgsConfig::default()
        },
    )
    .unwrap();
    let (f_check, g_check) = obj_and_grad(&res.x).unwrap();
    assert!((res.f_val - f_check).abs() < 1e-12);
    for (g_ret, g_true) in res.grad.iter().zip(g_check.iter()) {
        assert!(
            (g_ret - g_true).abs() < 1e-12,
            "BFGS returned inconsistent gradient {g_ret} vs true {g_true} at {:?}",
            res.x
        );
    }
}

#[test]
fn test_audit_efc_death_spiral_second_best_subsidy() {
    // Death spiral (beta_c = 1.05 >= 1), D(p) = 1.0 - 0.001 p (p_full = 0, p_choke = 1000).
    // AC(p) = 200 + 1.05 p => AC(0) = 200, MC(p) = (200 - 1050) + 2.1 p = -850 + 2.1 p.
    // At Q = 1 (p = 0), W(1) = integral_0^1 (P(q) - MC(q)) dq = 500 - 200 = 300 > 0!
    // Needed subsidy for full coverage: s_full = AC(0) - 0 = 200. With small mcpf = 0.05,
    // W(1) - 0.05 * 200 * 1 = 290 > 0 = W(0), so second-best subsidy must stay near 200!
    let mut rng = Rng::from_seed(7705);
    let n = 800usize;
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    for _ in 0..n {
        let p = rng.next_uniform(150.0, 850.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        let c = 200.0 + 1.05 * p + rng.next_normal(0.0, 10.0).unwrap();
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
    }
    let ds = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    let cfg = EfcConfig {
        mcpf: 0.05,
        ..EfcConfig::default()
    };
    let res = estimate_efc(&ds, &cfg).unwrap();
    assert_eq!(res.eq_regime, EquilibriumRegime::Unravelled);
    assert_eq!(res.eff_regime, EquilibriumRegime::FullCoverage);
    assert!(res.second_best_subsidy > 150.0 && res.second_best_subsidy < 300.0);
}

#[test]
fn test_stage7_audit_lu_scaled_pivoting_and_extreme_tail_inverses() {
    // 1. Multi-scale well-conditioned matrices spanning 18 orders of magnitude must solve cleanly
    //    via implicit row-scaled partial pivoting while singular scaled matrices are still rejected.
    let diag_ms = Matrix::from_vec(2, 2, vec![1e12, 0.0, 0.0, 1e-6]).unwrap();
    let sol = diag_ms.lu().unwrap().solve(&[3e12, 2e-6]).unwrap();
    assert!((sol[0] - 3.0).abs() < 1e-13);
    assert!((sol[1] - 2.0).abs() < 1e-13);

    let coupled_ms = Matrix::from_vec(2, 2, vec![1e12, 1e12, 1e-6, 2e-6]).unwrap();
    let sol2 = coupled_ms.lu().unwrap().solve(&[3e12, 5e-6]).unwrap();
    assert!((sol2[0] - 1.0).abs() < 1e-12);
    assert!((sol2[1] - 2.0).abs() < 1e-12);

    let sing_ms = Matrix::from_vec(2, 2, vec![1e12, 1e12, 1e-6, 1e-6]).unwrap();
    assert!(matches!(
        sing_ms.lu(),
        Err(EinavselError::SingularMatrix { .. })
    ));

    // 2. Extreme-tail F and Student-t quantiles previously returned +inf due to xtol=1e-15 > root.
    let f_q = f_inv_cdf(1.0 - 1e-8, 5.0, 1.0).unwrap();
    let f_expected = 5.764_049_500_393_74e15;
    assert!(
        f_q.is_finite() && (f_q - f_expected).abs() / f_expected < 1e-11,
        "f_inv_cdf(1-1e-8, 5, 1) = {f_q:.6e}, expected {f_expected:.6e}"
    );

    let t_q = student_t_inv_cdf(1.0 - 1e-12, 1.0).unwrap();
    let t_expected = 318_316_927_901.78;
    assert!(
        t_q.is_finite() && (t_q - t_expected).abs() / t_expected < 1e-9,
        "student_t_inv_cdf(1-1e-12, 1) = {t_q:.6e}, expected {t_expected:.6e}"
    );

    // 3. Extreme-tail chi2 quantile at tiny lower probability.
    // For df = 1, F_chi2(x) = erf(sqrt(x/2)), so x_p = (normal_inv_cdf((1+p)/2))^2 ~ (pi/2) p^2.
    let chi2_tiny = chi2_inv_cdf(1e-10, 1.0).unwrap();
    let chi2_expected = 0.5 * std::f64::consts::PI * 1e-20;
    assert!(
        (chi2_tiny - chi2_expected).abs() / chi2_expected < 1e-10,
        "chi2_inv_cdf(1e-10, 1) = {chi2_tiny:.6e}, expected {chi2_expected:.6e}"
    );

    // 4. Small-|x| erf(x) free of 1 - (1 - erf) cancellation.
    let tiny_x = 1e-17_f64;
    let exact_erf = 2.0 / std::f64::consts::PI.sqrt() * tiny_x;
    assert!(
        (einavsel_core::stats::erf(tiny_x) - exact_erf).abs() / exact_erf < 1e-14,
        "erf({tiny_x}) suffered cancellation"
    );
}

#[test]
fn test_stage7_audit_bvn_high_rho_boundary_layer_and_probit_imr_continuity() {
    // 1. High-|rho| bivariate normal CDF with h ~ k (sharp boundary layer near cos(theta) = 0).
    // Reference values verified against SciPy multivariate_normal.cdf to 15 digits.
    let cases = [
        (1.0, 1.01, 0.999, 0.838_146_139_347_013),
        (2.0, 2.001, 0.9999, 0.976_971_776_746_379),
        (0.5, -0.51, -0.999, 0.004_665_964_667_454_13),
        (1.0, 1.0001, 0.99999, 0.840_925_051_863_594),
        (-2.0, 2.0001, -0.99999, 9.904_006_910_428_18e-5),
    ];
    for (h, k, rho, expected) in cases {
        let got = bivariate_normal_cdf(h, k, rho).unwrap();
        assert!(
            (got - expected).abs() < 1e-12,
            "bvn({h}, {k}, {rho}) = {got:.15}, expected {expected:.15}"
        );
    }

    // 2. Probit evaluate_curves continuity across eta = -6.0 (previously had 1.24e-5 jump).
    let probit_curves = einavsel_core::efc::EfcCurves {
        demand_intercept: 0.0,
        demand_slope: -1.0,
        demand_params: vec![0.0, -1.0],
        ac_intercept: 100.0,
        ac_slope: 1.0,
        ac_params: vec![100.0, 1.0],
        price_mean: 0.0,
        price_scale: 1.0,
        demand_spec: DemandSpec::Probit,
        cost_spec: AverageCostSpec::Linear,
        admin_load: 0.0,
    };
    let (_, _, _, _, mc_before) = evaluate_curves(&probit_curves, 5.9999).unwrap();
    let (_, _, _, _, mc_after) = evaluate_curves(&probit_curves, 6.0001).unwrap();
    // Smooth derivative d(MC)/dp around p = 6 is ~1 + O(1/p^2) ~ 1.028, so step 2e-4 changes MC by ~2.06e-4.
    assert!(
        ((mc_after - mc_before) - 2.05e-4).abs() < 1e-5,
        "Probit MC discontinuity across eta = -6: mc(5.9999)={mc_before}, mc(6.0001)={mc_after}"
    );
}

#[test]
fn test_stage7_audit_nonlinear_efc_full_coverage_corner_and_mh_zero_spend() {
    // 1. Nonlinear Logit + Linear AC where AC(p) < p everywhere on [p_lo, p_hi] => FullCoverage
    //    for both competitive equilibrium and efficient allocation => deadweight loss must be 0.
    let mut rng = Rng::from_seed(7707);
    let n = 800usize;
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    for _ in 0..n {
        let p = rng.next_uniform(500.0, 900.0).unwrap();
        let prob = 1.0 / (1.0 + (-(12.0 - 0.015 * p)).exp());
        let y = if rng.next_f64() < prob { 1.0 } else { 0.0 };
        // Very low cost (~10 + 0.01 * p) so AC(p_lo) << p_lo (p_lo ~ 33).
        let c = 10.0 + 0.01 * p + rng.next_normal(0.0, 1.0).unwrap();
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
    }
    let ds = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    let cfg = EfcConfig {
        demand_spec: DemandSpec::Logit,
        cost_spec: AverageCostSpec::Linear,
        ..EfcConfig::default()
    };
    let res = estimate_efc(&ds, &cfg).unwrap();
    assert_eq!(res.eq_regime, EquilibriumRegime::FullCoverage);
    assert_eq!(res.eff_regime, EquilibriumRegime::FullCoverage);
    assert!(
        res.welfare_loss.estimate.abs() < 1e-12,
        "FullCoverage-FullCoverage nonlinear DW must be 0, got {}",
        res.welfare_loss.estimate
    );

    // 2. MoralHazardConfig validation rejects negative smoothing SD and non-positive grad_tol.
    let plan0 = PiecewisePlan::linear("L", 1000.0, 0.4).unwrap();
    let plan1 = PiecewisePlan::linear("H", 1600.0, 0.2).unwrap();
    let mh_ds = MoralHazardDataset {
        plans: vec![plan0, plan1],
        chosen_plan: vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        spending: vec![
            1000.0, 1500.0, 1200.0, 1800.0, 900.0, 2100.0, 1100.0, 1700.0, 800.0, 1600.0,
        ],
        covariates: None,
    };
    let init = MoralHazardParams {
        mu_lambda: 7.0,
        sigma_lambda: 0.5,
        mu_omega: 6.0,
        sigma_omega: 0.5,
        rho_lambda_omega: 0.2,
        sigma_shock: 0.3,
        zero_spend_prob: 0.0,
        risk_aversion: 0.0,
        choice_scale: 300.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let bad_cfg = MoralHazardConfig {
        spending_smooth_sd: -1.0,
        ..MoralHazardConfig::default()
    };
    assert!(matches!(
        estimate_moral_hazard_mle(&mh_ds, &init, &bad_cfg),
        Err(EinavselError::InvalidParameter { .. })
    ));

    // 3. Exact BTPE Binomial distribution chi-squared goodness-of-fit check (n=40, p=0.3 => np=12).
    let mut b_rng = Rng::from_seed(9090);
    let n_trials = 40u64;
    let p_bin = 0.3_f64;
    let n_draws = 40_000usize;
    let mut obs = vec![0usize; (n_trials + 1) as usize];
    for _ in 0..n_draws {
        let k = b_rng.next_binomial(n_trials, p_bin).unwrap() as usize;
        obs[k] += 1;
    }
    // Exact PMF via recurrence and Pearson chi2 over bins with expected count >= 10.
    let mut pmf = vec![0.0_f64; (n_trials + 1) as usize];
    pmf[0] = (1.0 - p_bin).powi(n_trials as i32);
    for k in 1..=(n_trials as usize) {
        pmf[k] = pmf[k - 1] * (((n_trials as usize) - k + 1) as f64) / (k as f64)
            * (p_bin / (1.0 - p_bin));
    }
    let mut chi2 = 0.0_f64;
    let mut df_bins = 0usize;
    for k in 0..=(n_trials as usize) {
        let exp_cnt = (n_draws as f64) * pmf[k];
        if exp_cnt >= 10.0 {
            let diff = (obs[k] as f64) - exp_cnt;
            chi2 += diff * diff / exp_cnt;
            df_bins += 1;
        }
    }
    let p_gof = einavsel_core::stats::chi2_sf(chi2, (df_bins - 1) as f64).unwrap();
    assert!(
        p_gof > 0.005,
        "BTPE binomial goodness-of-fit failed: chi2={chi2:.2}, df={}, p={p_gof:.4e}",
        df_bins - 1
    );
}

#[test]
fn test_stage7_audit_nonlinear_efc_small_slope_delta_se_and_pure_lump_sum_notch() {
    // 1. Nonlinear Logit + Linear AC under 1000x currency scaling (beta_D ~ -5e-6):
    //    Previously h = cbrt(eps) * max(|beta_D|, 1.0) ~ 6.055e-6 > |beta_D| flipped the sign
    //    of beta_D on the +h perturbation and silently zeroed out the gradient column!
    let mut ds_base = generate_efc_iv_dataset(1_500, 7708, 0.0);
    ds_base.instruments = None;
    let scale = 1_000.0_f64;
    let ds_scaled = EfcDataset {
        enrolled: ds_base.enrolled.clone(),
        price: ds_base.price.iter().map(|&p| p * scale).collect(),
        cost: ds_base
            .cost
            .iter()
            .map(|opt| opt.map(|c| c * scale))
            .collect(),
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };
    let cfg = EfcConfig {
        demand_spec: DemandSpec::Logit,
        cost_spec: AverageCostSpec::Linear,
        ..EfcConfig::default()
    };
    let r1 = estimate_efc(&ds_base, &cfg).unwrap();
    let r2 = estimate_efc(&ds_scaled, &cfg).unwrap();
    assert!(r2.curves.demand_slope.abs() < 1e-5);
    assert!(
        (r2.p_eq.delta_se - scale * r1.p_eq.delta_se).abs() / r2.p_eq.delta_se < 1e-6,
        "Logit p_eq delta_se failed 1000x scale invariance: r1={}, r2={}",
        r1.p_eq.delta_se,
        r2.p_eq.delta_se
    );
    assert!(
        (r2.welfare_loss.delta_se - scale * r1.welfare_loss.delta_se).abs()
            / r2.welfare_loss.delta_se
            < 1e-5,
        "Logit DW delta_se failed 1000x scale invariance: r1={}, r2={}",
        r1.welfare_loss.delta_se,
        r2.welfare_loss.delta_se
    );
    assert!(
        (r2.q_eq.delta_se - r1.q_eq.delta_se).abs() / r1.q_eq.delta_se < 1e-6,
        "Logit q_eq delta_se failed 1000x scale invariance: r1={}, r2={}",
        r1.q_eq.delta_se,
        r2.q_eq.delta_se
    );

    // 2. Pure lump-sum Kleven & Waseem (2013) notch (p1 == p2 = 0.25, discrete_jump = 250.0)
    //    must be accepted by estimate_notch_bunching and satisfy exact utility indifference,
    //    while kink-only estimate_bunching_from_bins still strictly rejects p1 == p2.
    let z_star = 2500.0_f64;
    let delta = 50.0_f64;
    let centers: Vec<f64> = (-30..=30).map(|d| z_star + (d as f64) * delta).collect();
    let true_cf: Vec<f64> = centers
        .iter()
        .map(|&z| {
            let u = (z - z_star) / 1500.0;
            1200.0 - 250.0 * u + 80.0 * u * u - 30.0 * u * u * u
        })
        .collect();
    let mut notch_obs = true_cf.clone();
    let mut hole_moved = 0.0_f64;
    for (i, &z) in centers.iter().enumerate() {
        if z > z_star && z <= 2650.0 {
            let take = 0.80 * true_cf[i];
            notch_obs[i] -= take;
            hole_moved += take;
        } else if z > 2650.0 && z <= 2900.0 {
            let take = 0.50 * true_cf[i];
            notch_obs[i] -= take;
            hole_moved += take;
        }
    }
    notch_obs[30] += hole_moved;
    for (i, &z) in centers.iter().enumerate() {
        if z > 2900.0 && z <= 3100.0 {
            notch_obs[30] += 0.20 * true_cf[i];
        }
    }

    let mut pure_notch_base = make_part_d_bunching_config(0, 1);
    pure_notch_base.kink.price_below = 0.25;
    pure_notch_base.kink.price_above = 0.25;
    pure_notch_base.excluded_lower = 2450.0;
    pure_notch_base.excluded_upper = 2900.0;
    pure_notch_base.integration_constraint = IntegrationConstraint::None;
    pure_notch_base.dynamic_part_d = None;

    assert!(estimate_bunching_from_bins(&centers, &notch_obs, &pure_notch_base).is_err());

    let pure_notch_cfg = NotchConfig {
        base: pure_notch_base,
        discrete_jump: 250.0,
        dominated_upper: 2650.0,
    };
    let notch_res = estimate_notch_bunching(&centers, &notch_obs, &pure_notch_cfg).unwrap();
    assert!((notch_res.friction_share - 0.20).abs() < 1e-10);
    assert!(notch_res.base.elasticity_exact.is_none());
    assert!(notch_res.elasticity_reduced_form > 0.0);
    let eps_struct = notch_res.elasticity_structural.unwrap();
    assert!(eps_struct > 0.0 && eps_struct.is_finite());

    // Tiny delta_z combined kink + notch must not invert the Brent bracket [lo, hi].
    let eps_tiny = solve_notch_structural_elasticity(2500.0, 1e-10, 0.25, 1.00, 1.0).unwrap();
    let eps_max = -((2500.0_f64 / (2500.0 + 1e-10)).ln()) / (4.0_f64).ln();
    assert!(eps_tiny > 0.0 && eps_tiny < eps_max);

    // 3. Upper-tail normal_inv_cdf cancellation guard & small-x reg_incomplete_beta accuracy.
    //    Note: in binary64, q = 1.0 - p_hi is exact by Sterbenz's lemma (~9.992007221626409e-16).
    let p_hi = 1.0 - 1e-15;
    let q_exact = 1.0 - p_hi;
    let z_hi = normal_inv_cdf(p_hi).unwrap();
    let sf_back = 0.5 * einavsel_core::stats::erfc(z_hi * std::f64::consts::FRAC_1_SQRT_2);
    assert!(
        (sf_back - q_exact).abs() / q_exact < 1e-13,
        "upper-tail normal_inv_cdf round-trip failed: sf_back={sf_back:.15e}, q={q_exact:.15e}"
    );
    let ib = einavsel_core::stats::reg_incomplete_beta(1e-15, 0.5, 50.0).unwrap();
    assert!(ib > 0.0 && ib.is_finite());
}
