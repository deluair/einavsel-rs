//! Comprehensive mathematical and numerical verification test suite for `einavsel-core`.

use std::path::Path;

use einavsel_core::aca::{
    aggregate_enrollees_to_plans, compute_payment_fit, simulate_aca_transfers,
    solve_aca_equilibrium, AcaEnrolleeRecord, AcaEquilibriumConfig, AcaPlanInput, MetalTier,
    RiskAdjustmentConfig, RiskCorridorBudgetMode, RiskCorridorConfig,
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
use einavsel_core::io::{CsvStreamReader, CsvTable, JsonValue};
use einavsel_core::linalg::{
    ols_qr, ols_qr_scaled, symmetric_jacobi_eigen, symmetric_tridiagonal_eigen, CsrMatrix, Matrix,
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
    bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, chi2_sf, f_cdf, f_inv_cdf, f_sf,
    gauss_hermite_normal, log_gamma, log_sum_exp, neumaier_sum, normal_cdf, normal_inv_cdf,
    quantile, reg_incomplete_beta, student_t_cdf, student_t_inv_cdf, student_t_two_sided_p,
    Welford, WelfordCov,
};

#[test]
fn test_linalg_qr_lu_cholesky_eigen() {
    // 1. Thin Householder QR on Vandermonde matrix.
    let m = 25usize;
    let n = 5usize;
    let mut data = Vec::with_capacity(m * n);
    let mut y = Vec::with_capacity(m);
    let true_beta = [1.25, -0.75, 0.5, -0.125, 0.0625];
    for i in 0..m {
        let u = -1.0 + 2.0 * (i as f64) / ((m - 1) as f64);
        let mut p = 1.0;
        let mut yi = 0.0;
        for &b in &true_beta {
            data.push(p);
            yi += b * p;
            p *= u;
        }
        y.push(yi);
    }
    let a = Matrix::from_vec(m, n, data).unwrap();
    let qr = a.qr().unwrap();
    assert_eq!(qr.rank, n);

    // Check Q^T Q == I_n and Q R == A to machine precision.
    let qtq = qr.q.transpose_matmul(&qr.q).unwrap();
    for i in 0..n {
        for j in 0..n {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((qtq.get(i, j).unwrap() - expected).abs() < 1e-13);
        }
    }
    let recon = qr.q.matmul(&qr.r).unwrap();
    for i in 0..m {
        for j in 0..n {
            assert!((recon.get(i, j).unwrap() - a.get(i, j).unwrap()).abs() < 1e-13);
        }
    }

    // Check OLS recovery and (A^T A)^{-1}.
    let beta_hat = ols_qr(&a, &y).unwrap();
    for (bh, bt) in beta_hat.iter().zip(true_beta.iter()) {
        assert!((bh - bt).abs() < 1e-12);
    }
    let xtx = a.transpose_matmul(&a).unwrap();
    let xtx_inv = qr.xtx_inverse().unwrap();
    let prod = xtx.matmul(&xtx_inv).unwrap();
    for i in 0..n {
        for j in 0..n {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j).unwrap() - expected).abs() < 1e-11);
        }
    }

    // Rank-deficient matrix detection.
    let rank_def = Matrix::from_vec(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
    let qr_def = rank_def.qr().unwrap();
    assert_eq!(qr_def.rank, 1);
    assert!(matches!(
        qr_def.solve_least_squares(&[1.0, 2.0, 3.0, 4.0]),
        Err(EinavselError::SingularMatrix { .. })
    ));

    // 2. LU with partial pivoting, determinant, and inverse.
    let sq = Matrix::from_vec(3, 3, vec![0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0]).unwrap();
    let lu = sq.lu().unwrap();
    let rhs = vec![-8.0, 0.0, 3.0];
    let x = lu.solve(&rhs).unwrap();
    let check = sq.matvec(&x).unwrap();
    for (c, r) in check.iter().zip(rhs.iter()) {
        assert!((c - r).abs() < 1e-13);
    }
    assert!((lu.determinant() - 1.0).abs() < 1e-13);
    let inv = sq.inverse().unwrap();
    let eye = sq.matmul(&inv).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((eye.get(i, j).unwrap() - exp).abs() < 1e-13);
        }
    }

    // 3. Cholesky on SPD matrix.
    let spd = Matrix::from_vec(3, 3, vec![4.0, 1.2, -0.4, 1.2, 3.0, 0.5, -0.4, 0.5, 2.5]).unwrap();
    let chol = spd.cholesky().unwrap();
    let llt = chol.lower.matmul(&chol.lower.transpose().unwrap()).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!((llt.get(i, j).unwrap() - spd.get(i, j).unwrap()).abs() < 1e-14);
        }
    }
    let sol_c = chol.solve(&[1.0, 2.0, 3.0]).unwrap();
    let sol_lu = spd.lu().unwrap().solve(&[1.0, 2.0, 3.0]).unwrap();
    for (a_v, b_v) in sol_c.iter().zip(sol_lu.iter()) {
        assert!((a_v - b_v).abs() < 1e-13);
    }
    assert!((chol.log_det() - spd.lu().unwrap().determinant().ln()).abs() < 1e-13);

    // 4. Symmetric tridiagonal QL and dense Jacobi eigensolvers.
    let (ev_tri, vec_tri) = symmetric_tridiagonal_eigen(&[2.0, 2.0, 2.0], &[-1.0, -1.0]).unwrap();
    let s2 = 2.0_f64.sqrt();
    let expected_ev = [2.0 - s2, 2.0, 2.0 + s2];
    for (a_v, b_v) in ev_tri.iter().zip(expected_ev.iter()) {
        assert!((a_v - b_v).abs() < 1e-14);
    }
    let vt_v = vec_tri.transpose_matmul(&vec_tri).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((vt_v.get(i, j).unwrap() - exp).abs() < 1e-14);
        }
    }
    let (ev_jac, _) = symmetric_jacobi_eigen(&spd).unwrap();
    assert!(ev_jac[0] > 0.0 && ev_jac[0] < ev_jac[1] && ev_jac[1] < ev_jac[2]);
    let trace_sum: f64 = ev_jac.iter().sum();
    assert!((trace_sum - (4.0 + 3.0 + 2.5)).abs() < 1e-13);
}

#[test]
fn test_stats_special_functions_and_gauss_hermite() {
    // Normal CDF and inverse CDF round-trip across wide probability range.
    assert!((normal_cdf(0.0).unwrap() - 0.5).abs() < 1e-15);
    assert!((normal_cdf(1.959_963_984_540_054).unwrap() - 0.975).abs() < 1e-14);
    for &p in &[
        1e-10,
        1e-6,
        0.001,
        0.025,
        0.25,
        0.5,
        0.75,
        0.975,
        0.999,
        1.0 - 1e-10,
    ] {
        let z = normal_inv_cdf(p).unwrap();
        let p_back = normal_cdf(z).unwrap();
        assert!(
            (p_back - p).abs() < 1e-13,
            "round-trip failed for p={p}: z={z}, p_back={p_back}"
        );
    }

    // Gamma, Beta, Chi2, F, Student-t checks.
    assert!((log_gamma(6.0).unwrap() - 120.0_f64.ln()).abs() < 1e-14);
    assert!((log_gamma(0.5).unwrap() - std::f64::consts::PI.sqrt().ln()).abs() < 1e-14);
    assert!((reg_incomplete_beta(0.5, 2.0, 2.0).unwrap() - 0.5).abs() < 1e-14);
    // Chi2(df=2) survival function is exact exp(-x/2).
    assert!((chi2_sf(4.0, 2.0).unwrap() - (-2.0_f64).exp()).abs() < 1e-14);
    // Student-t(df=1) is Cauchy: two-sided p at t=1 is 0.5.
    assert!((student_t_two_sided_p(1.0, 1.0).unwrap() - 0.5).abs() < 1e-13);
    // F(1, 1) at x=1 has survival probability 0.5.
    assert!((f_sf(1.0, 1.0, 1.0).unwrap() - 0.5).abs() < 1e-13);

    // Bivariate normal exact identity: Phi_2(0, 0; rho) = 0.25 + asin(rho) / (2 * pi).
    for &rho in &[-0.98, -0.7, -0.3, 0.0, 0.4, 0.85, 0.96] {
        let val = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert!(
            (val - exact).abs() < 1e-12,
            "bvn(0,0,{rho}) = {val}, expected {exact}"
        );
    }

    // Gauss-Hermite exact normal moments up to degree 2*M - 1 for M = 11.
    let (nodes, weights) = gauss_hermite_normal(11).unwrap();
    assert!((neumaier_sum(&weights) - 1.0).abs() < 1e-14);
    // Odd moments == 0, even moments == (2k - 1)!!
    let mut double_fact = 1.0_f64;
    for deg in 1..=14 {
        let mom: f64 = nodes
            .iter()
            .zip(weights.iter())
            .map(|(&z, &w)| w * z.powi(deg))
            .sum();
        if deg % 2 == 1 {
            assert!(mom.abs() < 1e-12, "odd moment {deg} = {mom}");
        } else {
            double_fact *= (deg - 1) as f64;
            let rel_err = (mom - double_fact).abs() / double_fact;
            assert!(
                rel_err < 1e-12,
                "even moment {deg}: got {mom}, expected {double_fact}"
            );
        }
    }

    // Quantile (Hyndman-Fan Type 7) & log_sum_exp.
    assert!((quantile(&[10.0, 20.0, 30.0, 40.0], 0.5).unwrap() - 25.0).abs() < 1e-15);
    assert!((log_sum_exp(&[1000.0, 1000.0]).unwrap() - (1000.0 + 2.0_f64.ln())).abs() < 1e-13);
}

#[test]
fn test_rng_distributions_and_determinism() {
    let mut r1 = Rng::from_seed_and_stream(42, 7);
    let mut r2 = Rng::from_seed_and_stream(42, 7);
    for _ in 0..20 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    // Binomial BINV (small np) and BTPE (large n = 100_000, p = 0.25).
    let mut rng = Rng::from_seed(12345);
    let mut wf_small = Welford::new();
    for _ in 0..5_000 {
        wf_small
            .push(rng.next_binomial(20, 0.2).unwrap() as f64)
            .unwrap();
    }
    assert!((wf_small.mean().unwrap() - 4.0).abs() < 0.12);

    let mut wf_large = Welford::new();
    for _ in 0..4_000 {
        wf_large
            .push(rng.next_binomial(100_000, 0.25).unwrap() as f64)
            .unwrap();
    }
    assert!((wf_large.mean().unwrap() - 25_000.0).abs() < 12.0);
    let expected_sd = (100_000.0 * 0.25 * 0.75_f64).sqrt();
    assert!((wf_large.sample_std().unwrap() - expected_sd).abs() < 8.0);

    // Multinomial exact sum conservation for N = 100_000.
    let probs = [0.10, 0.25, 0.35, 0.20, 0.10];
    let counts = rng.next_multinomial(100_000, &probs).unwrap();
    let sum: u64 = counts.iter().sum();
    assert_eq!(sum, 100_000);

    // Gamma, Beta, Dirichlet, Student-t sanity moments.
    let mut wf_g = Welford::new();
    let mut wf_b = Welford::new();
    for _ in 0..4_000 {
        wf_g.push(rng.next_gamma(3.5, 2.0).unwrap()).unwrap();
        wf_b.push(rng.next_beta(2.0, 5.0).unwrap()).unwrap();
    }
    assert!((wf_g.mean().unwrap() - 7.0).abs() < 0.25);
    assert!((wf_b.mean().unwrap() - 2.0 / 7.0).abs() < 0.02);

    let dir = rng.next_dirichlet(&[1.0, 2.0, 3.0]).unwrap();
    assert!((neumaier_sum(&dir) - 1.0).abs() < 1e-14);
    assert!(rng.next_student_t(5.0).unwrap().is_finite());
}

#[test]
fn test_optim_root_minimize_quad_bfgs_newton() {
    // Brent root: cos(x) = x -> Dottie number ~ 0.7390851332151607.
    let root = brent_root(|x| Ok(x.cos() - x), 0.0, 1.0, 1e-14, 100).unwrap();
    assert!((root - 0.739_085_133_215_160_7).abs() < 1e-13);

    // Brent minimize: (x - 2.3)^2 + 1.
    let (xmin, fmin) =
        brent_minimize(|x| Ok((x - 2.3).powi(2) + 1.0), -5.0, 10.0, 1e-12, 100).unwrap();
    assert!((xmin - 2.3).abs() < 1e-10);
    assert!((fmin - 1.0).abs() < 1e-13);

    // Adaptive G7-K15 quadrature.
    let i_sin = quad_gk15(|x| Ok(x.sin()), 0.0, std::f64::consts::PI, 1e-14, 1e-14, 12).unwrap();
    assert!((i_sin - 2.0).abs() < 1e-14);
    let i_poly = quad_gk15(|x| Ok(x.powi(10)), 0.0, 1.0, 1e-14, 1e-14, 12).unwrap();
    assert!((i_poly - 1.0 / 11.0).abs() < 1e-14);

    // BFGS on 2D Rosenbrock function: min at (1, 1), f = 0.
    let rosen = |x: &[f64]| -> einavsel_core::Result<(f64, Vec<f64>)> {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        let f = a * a + 100.0 * b * b;
        let g0 = -2.0 * a - 400.0 * x[0] * b;
        let g1 = 200.0 * b;
        Ok((f, vec![g0, g1]))
    };
    let res = bfgs_minimize(rosen, &[-1.2, 1.0], &BfgsConfig::default()).unwrap();
    assert!(res.converged);
    assert!((res.x[0] - 1.0).abs() < 1e-7);
    assert!((res.x[1] - 1.0).abs() < 1e-7);
    assert!(res.f_val < 1e-14);

    // Central diff gradient & Hessian on f(x,y) = x^3 + 2 x y + 3 y^2.
    let f = |x: &[f64]| Ok(x[0].powi(3) + 2.0 * x[0] * x[1] + 3.0 * x[1].powi(2));
    let g = central_diff_gradient(f, &[2.0, -1.0]).unwrap();
    assert!((g[0] - (12.0 - 2.0)).abs() < 1e-9);
    assert!((g[1] - (4.0 - 6.0)).abs() < 1e-9);
    let h = central_diff_hessian(f, &[2.0, -1.0]).unwrap();
    assert!((h.get(0, 0).unwrap() - 12.0).abs() < 1e-6);
    assert!((h.get(0, 1).unwrap() - 2.0).abs() < 1e-6);
    assert!((h.get(1, 1).unwrap() - 6.0).abs() < 1e-6);

    // Newton system: x^2 + y^2 = 5, x - y = 1 -> (2, 1).
    let (sol, _) = newton_system(
        |v| Ok(vec![v[0] * v[0] + v[1] * v[1] - 5.0, v[0] - v[1] - 1.0]),
        &[3.0, 0.5],
        1e-12,
        50,
    )
    .unwrap();
    assert!((sol[0] - 2.0).abs() < 1e-11);
    assert!((sol[1] - 1.0).abs() < 1e-11);
}

#[test]
fn test_io_csv_and_json_and_real_cms_files() {
    let csv_src = "id,label,val,opt\n1,\"hello, \"\"world\"\"\",3.25,1.5\n2,café,4.5,\n";
    let table = CsvTable::from_str_csv(csv_src).unwrap();
    assert_eq!(table.num_rows(), 2);
    assert_eq!(table.column_i64("id").unwrap(), vec![1, 2]);
    assert_eq!(
        table.column_str("label").unwrap(),
        vec!["hello, \"world\"", "café"]
    );
    assert_eq!(table.column_f64("val").unwrap(), vec![3.25, 4.5]);
    assert_eq!(
        table.column_optional_f64("opt").unwrap(),
        vec![Some(1.5), None]
    );

    let mut out = Vec::new();
    table.write_csv(&mut out).unwrap();
    let roundtrip = CsvTable::from_str_csv(&String::from_utf8(out).unwrap()).unwrap();
    assert_eq!(
        roundtrip.column_str("label").unwrap(),
        table.column_str("label").unwrap()
    );

    let jv = JsonValue::Object(vec![
        (String::from("ok"), JsonValue::Bool(true)),
        (String::from("x"), JsonValue::Number(1.25)),
    ]);
    assert_eq!(jv.to_json_string(), "{\"ok\":true,\"x\":1.25}");

    // Sanity-read real CMS ACA PUF CSV if present in REAL_DATA_DIR.
    let puf_path = Path::new("/tmp/rust-econ-fleet/real_data/aca_marketplace_puf_real.csv");
    if puf_path.exists() {
        let mut stream = CsvStreamReader::from_path(puf_path).unwrap();
        let state_col = stream.column_index("StateCode").unwrap();
        let mut count = 0usize;
        while let Some(rec) = stream.next_record().unwrap() {
            assert!(!rec[state_col].is_empty());
            count += 1;
            if count >= 200 {
                break;
            }
        }
        assert_eq!(count, 200);
    }
}

#[test]
fn test_efc_closed_form_adverse_advantageous_and_corners() {
    // 1. Adverse selection benchmark: D(p) = 1.0 - 0.001 p, AC(p) = 300 + 0.4 p.
    // p_eq = 300 / 0.6 = 500, q_eq = 0.5.
    // MC(p) = (300 + 1.0 * 0.4 / (-0.001)) + 0.8 p = -100 + 0.8 p.
    // p_eff = -100 / (1 - 0.8) = -500 -> q_cand_eff = 1.5 -> FullCoverage corner!
    // Let's choose an interior efficient point: D(p) = 1.2 - 0.001 p, AC(p) = 400 + 0.3 p.
    // p_eq = 400 / 0.7 = 571.4285714285714, q_eq = 1.2 - 0.5714285714285714 = 0.6285714285714286.
    // MC(p) = 400 - 360 + 0.6 p = 40 + 0.6 p -> p_eff = 40 / 0.4 = 100? Wait q(100) = 1.1 -> corner.
    // Use AC(p) = 500 + 0.25 p, D(p) = 1.0 - 0.001 p:
    // p_eq = 500 / 0.75 = 666.6666666666666, q_eq = 1/3.
    // MC(p) = 500 - 250 + 0.5 p = 250 + 0.5 p -> p_eff = 250 / 0.5 = 500, q_eff = 0.5 (interior!).
    // MC(p_eq) = 250 + 333.3333333333333 = 583.3333333333333.
    // DW = 0.5 * (0.5 - 1/3) * (666.6666666666666 - 583.3333333333333) = 0.5 * (1/6) * (250/3) = 125/18.
    // s* = AC(500) - 500 = 625 - 500 = 125.
    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, sel_reg, eq_reg, eff_reg) =
        solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.25, 0.0, 0.0).unwrap();
    assert_eq!(sel_reg, SelectionRegime::Adverse);
    assert_eq!(eq_reg, EquilibriumRegime::Interior);
    assert_eq!(eff_reg, EquilibriumRegime::Interior);
    assert!((p_eq - 2000.0 / 3.0).abs() < 1e-12);
    assert!((q_eq - 1.0 / 3.0).abs() < 1e-12);
    assert!((p_eff - 500.0).abs() < 1e-12);
    assert!((q_eff - 0.5).abs() < 1e-12);
    assert!((dw - 125.0 / 18.0).abs() < 1e-12);
    assert!((s_opt - 125.0).abs() < 1e-12);

    // 2. Advantageous selection: D(p) = 1.0 - 0.001 p, AC(p) = 600 - 0.25 p.
    // p_eq = 600 / 1.25 = 480, q_eq = 0.52.
    // MC(p) = (600 + 250) - 0.5 p = 850 - 0.5 p -> p_eff = 850 / 1.5 = 566.6666666666666, q_eff = 13/30.
    // s* = AC(p_eff) - p_eff < 0 (optimal tax!).
    let (p_eq_a, q_eq_a, p_eff_a, q_eff_a, dw_a, s_opt_a, sel_a, _, _) =
        solve_linear_efc_welfare(1.0, -0.001, 600.0, -0.25, 0.0, 0.0).unwrap();
    assert_eq!(sel_a, SelectionRegime::Advantageous);
    assert!(p_eq_a < p_eff_a && q_eq_a > q_eff_a);
    assert!(dw_a > 0.0);
    assert!(s_opt_a < 0.0);

    // 3. Death spiral (beta_c >= 1): complete unravelling corner.
    let (_, q_ds, _, _, dw_ds, _, _, eq_ds, _) =
        solve_linear_efc_welfare(1.0, -0.001, 300.0, 1.1, 0.0, 0.0).unwrap();
    assert_eq!(eq_ds, EquilibriumRegime::Unravelled);
    assert_eq!(q_ds, 0.0);
    assert!(dw_ds >= 0.0);

    // 4. Mahoney & Weyl (2017) imperfect competition raises price under adverse selection.
    let (p_mon, q_mon, _, _, dw_mon, _, _, _, _) =
        solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.25, 0.0, 1.0).unwrap();
    assert!(p_mon > p_eq && q_mon < q_eq && dw_mon > dw);
}

#[test]
fn test_efc_estimation_ols_2sls_bootstrap_and_nonlinear() {
    // Generate N = 5,000 EFC dataset with true adverse selection:
    // v_i ~ Uniform(0, 1000) => D(p) = 1.0 - 0.001 p
    // c_i = 250 + 0.5 v_i + eps_i => E[c_i | v_i >= p] = 250 + 0.5 * (p + 1000)/2 = 500 + 0.25 p!
    let n = 5_000usize;
    let mut rng = Rng::from_seed(2026);
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut z_data = Vec::with_capacity(n);

    for _ in 0..n {
        let z = rng.next_uniform(200.0, 800.0).unwrap();
        let p = z + rng.next_normal(0.0, 15.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap();
        let c = 250.0 + 0.5 * v + rng.next_normal(0.0, 20.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        z_data.push(z);
    }

    let ds_ols = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: None,
        instruments: None,
        cluster_ids: None,
    };

    // Compare 1-thread vs 4-thread bootstrap determinism.
    let mut cfg1 = EfcConfig {
        bootstrap_reps: 80,
        bootstrap_seed: 99,
        num_threads: 1,
        ..EfcConfig::default()
    };
    let res1 = estimate_efc(&ds_ols, &cfg1).unwrap();
    cfg1.num_threads = 4;
    let res4 = estimate_efc(&ds_ols, &cfg1).unwrap();

    assert_eq!(res1.selection_regime, SelectionRegime::Adverse);
    assert!((res1.p_eq.estimate - 2000.0 / 3.0).abs() < 15.0);
    assert!((res1.p_eff.estimate - 500.0).abs() < 25.0);
    assert!((res1.welfare_loss.estimate - 125.0 / 18.0).abs() < 3.0);
    assert!(res1.welfare_loss.delta_se > 0.0);
    assert_eq!(
        res1.welfare_loss.bootstrap_se.unwrap().to_bits(),
        res4.welfare_loss.bootstrap_se.unwrap().to_bits()
    );

    // 2SLS/IV estimation with strong instrument z.
    let ds_iv = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(n, 1, z_data).unwrap()),
        cluster_ids: None,
    };
    let res_iv = estimate_efc(&ds_iv, &EfcConfig::default()).unwrap();
    assert!(res_iv.used_iv);
    assert!(res_iv.first_stage_f.unwrap() > 1000.0);
    assert!((res_iv.p_eq.estimate - 2000.0 / 3.0).abs() < 15.0);

    // Nonlinear Logit demand + Exponential AC path.
    let nl_cfg = EfcConfig {
        demand_spec: DemandSpec::Logit,
        cost_spec: AverageCostSpec::Exponential,
        ..EfcConfig::default()
    };
    let res_nl = estimate_efc(&ds_ols, &nl_cfg).unwrap();
    assert!(res_nl.welfare_loss.estimate > 0.0);
    let (d_mid, dp_mid, ac_mid, acp_mid, mc_mid) =
        evaluate_curves(&res_nl.curves, res_nl.p_eq.estimate).unwrap();
    assert!(d_mid > 0.0 && d_mid < 1.0 && dp_mid < 0.0 && acp_mid > 0.0 && mc_mid < ac_mid);
}

#[test]
fn test_bunching_exact_recovery_mass_conservation_and_bootstrap_determinism() {
    // Medicare Part D ICL convex kink at z* = 2500, p1 = 0.25 -> p2 = 1.00.
    // Smooth cubic baseline counts + exact excess mass shifted from upper bins!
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

    // Shift 10% of upper tail mass into the excluded window [2400, 2600] (5 bins).
    let mut obs = true_cf.clone();
    let mut moved_mass = 0.0_f64;
    for (i, &z) in centers.iter().enumerate() {
        if z > 2600.0 {
            let take = 0.05 * true_cf[i];
            obs[i] -= take;
            moved_mass += take;
        }
    }
    // Distribute moved_mass across excluded bins (concentrated at kink).
    let kink_idx = 30usize;
    obs[kink_idx - 1] += 0.2 * moved_mass;
    obs[kink_idx] += 0.6 * moved_mass;
    obs[kink_idx + 1] += 0.2 * moved_mass;

    let cfg = BunchingConfig {
        kink: KinkSpec {
            threshold: z_star,
            price_below: 0.25,
            price_above: 1.00,
        },
        bin_width: delta,
        window_min: 1000.0,
        window_max: 4000.0,
        excluded_lower: 2400.0,
        excluded_upper: 2600.0,
        poly_degree: 5,
        alignment: BinAlignment::CenteredOnKink,
        integration_constraint: IntegrationConstraint::MultiplicativeUpperShift,
        normalization: NormalizationMode::ExcludedWindowAverage,
        bootstrap_method: BootstrapMethod::Residual,
        bootstrap_reps: 0,
        bootstrap_seed: 2026,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: Some(DynamicPartDParams {
            discount_weight: 0.5,
            eoy_price_below: 0.25,
            eoy_price_above: 0.75,
        }),
        num_threads: 1,
    };

    let res = estimate_bunching_from_bins(&centers, &obs, &cfg).unwrap();
    // Exact recovery of counterfactual and excess mass to < 1e-10!
    assert!(res.mass_conservation_error < 1e-10);
    assert!((res.excess_count - moved_mass).abs() < 1e-9);
    let expected_h0: f64 = true_cf[28..=32].iter().sum::<f64>() / 5.0;
    let expected_b = moved_mass / expected_h0;
    assert!((res.excess_mass_b - expected_b).abs() < 1e-10);
    assert!(res.elasticity_exact.unwrap() > 0.0);
    assert!(res.elasticity_dynamic.unwrap() > res.elasticity_exact.unwrap());

    // Raw spending binning & parallel multinomial bootstrap on N = 100,000 synthetic Part D draws.
    let mut rng = Rng::from_seed(777);
    let mut spending = Vec::with_capacity(100_000);
    for _ in 0..100_000 {
        let base = rng.next_lognormal(7.75, 0.55).unwrap();
        // Bunch enrollees with base in [2500, 2800] near z* = 2500.
        let m = if (2500.0..=2800.0).contains(&base) {
            2500.0 + rng.next_normal(0.0, 20.0).unwrap()
        } else {
            base
        };
        spending.push(m.max(0.0));
    }
    let binned = bin_spending(&spending, &cfg).unwrap();
    assert_eq!(binned.len(), 61);

    let mut boot_cfg = cfg.clone();
    boot_cfg.bootstrap_method = BootstrapMethod::Multinomial;
    boot_cfg.bootstrap_reps = 200;
    boot_cfg.num_threads = 1;
    let b1 = estimate_bunching_from_spending(&spending, &boot_cfg).unwrap();
    boot_cfg.num_threads = 4;
    let b4 = estimate_bunching_from_spending(&spending, &boot_cfg).unwrap();

    assert!(b1.excess_mass_b > 2.0);
    assert!(b1.se_b.unwrap() > 0.0);
    assert!(b1.p_value_b.unwrap() < 1e-6);
    assert_eq!(b1.se_b.unwrap().to_bits(), b4.se_b.unwrap().to_bits());
    assert_eq!(b1.bootstrap_valid_reps, 200);

    // Notch friction adjustment test: construct genuine Kleven-Waseem notch where 80% of mass
    // in strictly dominated region (2500, 2650] and 50% in (2650, 2900] bunch at z* = 2500.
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
    notch_obs[kink_idx] += hole_moved;

    let mut notch_base = cfg;
    notch_base.excluded_lower = 2450.0;
    notch_base.excluded_upper = 2500.0;
    // Note: use only unmanipulated bins (< 2450 and > 2900) via wider upper bound for notch counterfactual.
    notch_base.excluded_upper = 2900.0;
    notch_base.integration_constraint = IntegrationConstraint::None;
    // Add extra upper-tail bunchers from z > 2900 so net excess mass in excluded window is > 0.
    for (i, &z) in centers.iter().enumerate() {
        if z > 2900.0 && z <= 3100.0 {
            let take = 0.20 * true_cf[i];
            notch_obs[kink_idx] += take;
        }
    }
    let notch_cfg = NotchConfig {
        base: notch_base,
        discrete_jump: 250.0,
        dominated_upper: 2650.0,
    };
    let notch_res = estimate_notch_bunching(&centers, &notch_obs, &notch_cfg).unwrap();
    assert!((notch_res.friction_share - 0.20).abs() < 1e-10);
    assert!(notch_res.friction_adjusted_b > notch_res.base.excess_mass_b);
}

#[test]
fn test_moral_hazard_utilization_ce_mle_and_decomposition() {
    // 1. Exact linear coinsurance closed-form identity.
    let plan_lin = PiecewisePlan::linear("Linear20", 1200.0, 0.20).unwrap();
    let opt = optimal_utilization(&plan_lin, 3000.0, 500.0).unwrap();
    assert!((opt.spending - (3000.0 + 500.0 * 0.80)).abs() < 1e-12);
    let expected_u = -1200.0 - 0.20 * 3000.0 + 0.5 * 500.0 * 0.80 * 0.80;
    assert!((opt.utility_net_wealth - expected_u).abs() < 1e-12);

    // 2. Non-convex deductible jump check: deductible = 1000, coins = 0.0, oop_max = 1000.
    // For lambda = 600, omega = 1000:
    // Segment 0 [0, 1000] (alpha = 1): m = 600, u = -p - 600.
    // Segment 1 [1000, inf) (alpha = 0): m = 600 + 1000 = 1600,
    // u = 1000 - 1000^2 / 2000 - p - 1000 = -p - 500 > -p - 600! Global max jumps to 1600!
    let plan_ded = PiecewisePlan::commercial("Ded1000", 500.0, 1000.0, 0.0, 1000.0).unwrap();
    let opt_ded = optimal_utilization(&plan_ded, 600.0, 1000.0).unwrap();
    assert!((opt_ded.spending - 1600.0).abs() < 1e-12);

    // 3. Medicare Part D convex kink bunching at ICL = 2510 (alpha1=0.25 -> alpha2=1.0).
    let part_d =
        PiecewisePlan::medicare_part_d("PartD", 400.0, 275.0, 2510.0, 5726.25, 0.25, 1.0, 0.05)
            .unwrap();
    let opt_bunch = optimal_utilization(&part_d, 2300.0, 600.0).unwrap();
    assert!((opt_bunch.spending - 2510.0).abs() < 1e-12);
    assert!(opt_bunch.at_kink);

    // 4. CARA certainty equivalent risk-neutral limit & concavity.
    let ce_rn = plan_certainty_equivalent(&plan_lin, 2500.0, 0.5, 0.0, 400.0, 0.0, 11).unwrap();
    let ce_tiny = plan_certainty_equivalent(&plan_lin, 2500.0, 0.5, 0.0, 400.0, 1e-12, 11).unwrap();
    let ce_ra = plan_certainty_equivalent(&plan_lin, 2500.0, 0.5, 0.0, 400.0, 5e-4, 11).unwrap();
    assert!((ce_rn - ce_tiny).abs() < 1e-8);
    assert!(ce_ra < ce_rn);

    // 5. 4-regime EFRSC (2013) decomposition on 2 plans.
    let plan_h = PiecewisePlan::linear("Gold", 2600.0, 0.15).unwrap();
    let plan_l = PiecewisePlan::linear("Bronze", 1500.0, 0.45).unwrap();
    let plans = vec![plan_l.clone(), plan_h.clone()];
    let true_params = MoralHazardParams {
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
    let mh_cfg = MoralHazardConfig {
        gh_order_latent: 7,
        gh_order_shock: 9,
        max_iter: 40,
        grad_tol: 1e-4,
        ..MoralHazardConfig::default()
    };
    let decomp = decompose_selection_on_moral_hazard(&plans, &true_params, &mh_cfg).unwrap();
    assert!(decomp.full_model.mean_total_spending > decomp.zero_moral_hazard.mean_total_spending);
    assert!(decomp.selection_on_moral_hazard_share > 0.0);

    // 6. Structural MLE recovery on simulated N = 250 sample.
    let mut rng = Rng::from_seed(555);
    let mut chosen = Vec::with_capacity(250);
    let mut spend = Vec::with_capacity(250);
    let chol22 = (1.0 - true_params.rho_lambda_omega.powi(2)).sqrt();
    for _ in 0..250 {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        let mu_l = (true_params.mu_lambda + true_params.sigma_lambda * z1).exp();
        let om = (true_params.mu_omega
            + true_params.sigma_omega * (true_params.rho_lambda_omega * z1 + chol22 * z2))
            .exp();
        let ce0 = plan_certainty_equivalent(
            &plan_l,
            mu_l,
            true_params.sigma_shock,
            0.0,
            om,
            true_params.risk_aversion,
            9,
        )
        .unwrap();
        let ce1 = plan_certainty_equivalent(
            &plan_h,
            mu_l,
            true_params.sigma_shock,
            0.0,
            om,
            true_params.risk_aversion,
            9,
        )
        .unwrap();
        let p1 = 1.0 / (1.0 + ((ce0 - ce1) / true_params.choice_scale).exp());
        let j = if rng.next_f64() < p1 { 1 } else { 0 };
        let shock_log_mu = mu_l.ln() - 0.5 * true_params.sigma_shock.powi(2);
        let lam = rng
            .next_lognormal(shock_log_mu, true_params.sigma_shock)
            .unwrap();
        let m_star = optimal_utilization(&plans[j], lam, om).unwrap().spending;
        chosen.push(j);
        spend.push(m_star);
    }

    let ds_mh = MoralHazardDataset {
        plans,
        chosen_plan: chosen,
        spending: spend,
        covariates: None,
    };
    let mut init = true_params.clone();
    init.mu_lambda = 7.6;
    init.mu_omega = 6.5;
    let mle = estimate_moral_hazard_mle(&ds_mh, &init, &mh_cfg).unwrap();
    assert!(mle.log_likelihood.is_finite());
    assert!((mle.params.mu_lambda - true_params.mu_lambda).abs() < 0.35);
    assert!(mle.std_errors.iter().all(|&se| se.is_finite() && se >= 0.0));
}

#[test]
fn test_aca_zero_sum_transfers_corridors_fit_and_equilibrium() {
    // 1. Statutory Risk Adjustment, HCRP, and Risk Corridors across 4 plans spanning all 5 RC zones.
    let plans = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze-Healthy"),
            tier: MetalTier::Bronze,
            member_months: 40_000.0,
            premium_pmpm: 350.0,
            plrs: 0.78,
            av: 0.60,
            arf: 1.25,
            idf: MetalTier::Bronze.default_idf(),
            gcf: 1.00,
            allowable_claims: 7_500_000.0, // low cost ratio -> RC charge
            admin_ratio: 0.20,
            hcrp_excess_claims: 50_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Silver-Mid"),
            tier: MetalTier::Silver,
            member_months: 50_000.0,
            premium_pmpm: 460.0,
            plrs: 1.10,
            av: 0.70,
            arf: 1.35,
            idf: MetalTier::Silver.default_idf(),
            gcf: 1.02,
            allowable_claims: 18_300_000.0, // near 1.0 -> deadband
            admin_ratio: 0.20,
            hcrp_excess_claims: 150_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Gold-Sick"),
            tier: MetalTier::Gold,
            member_months: 20_000.0,
            premium_pmpm: 580.0,
            plrs: 1.65,
            av: 0.80,
            arf: 1.50,
            idf: MetalTier::Gold.default_idf(),
            gcf: 1.00,
            allowable_claims: 12_500_000.0, // high cost ratio -> RC payout
            admin_ratio: 0.20,
            hcrp_excess_claims: 600_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Platinum-HighRisk"),
            tier: MetalTier::Platinum,
            member_months: 10_000.0,
            premium_pmpm: 720.0,
            plrs: 2.10,
            av: 0.90,
            arf: 1.60,
            idf: MetalTier::Platinum.default_idf(),
            gcf: 0.98,
            allowable_claims: 8_800_000.0, // outer band > 1.08 -> RC payout
            admin_ratio: 0.20,
            hcrp_excess_claims: 400_000.0,
        },
    ];

    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_prorated = RiskCorridorConfig {
        budget_mode: RiskCorridorBudgetMode::BudgetNeutralProrated,
        ..RiskCorridorConfig::default()
    };
    let summary = simulate_aca_transfers(&plans, &ra_cfg, &rc_prorated).unwrap();

    // Exact zero-sum conservation to machine precision!
    let total_prem = summary.total_member_months * summary.state_avg_premium;
    assert!(summary.ra_zero_sum_residual.abs() < 1e-12 * total_prem);
    assert!(summary.hcrp_zero_sum_residual.abs() < 1e-12 * total_prem);

    // Bronze pays into pool (< 0); Gold and Platinum receive transfers (> 0).
    assert!(summary.plan_transfers[0].ra_transfer_pmpm < 0.0);
    assert!(summary.plan_transfers[2].ra_transfer_pmpm > 0.0);
    assert!(summary.plan_transfers[3].ra_transfer_pmpm > 0.0);

    // Budget-neutral proration yields exact zero net fiscal outlay when payouts > collections.
    if summary.rc_total_statutory_payouts > summary.rc_total_collections {
        assert!(summary.rc_proration_factor < 1.0);
        assert!(summary.rc_net_fiscal_outlay.abs() < 1e-9 * total_prem);
    }

    // 2. Enrollee aggregation, Geruso-McGuire payment-system fit, and multi-plan equilibrium.
    let mut rng = Rng::from_seed(31415);
    let mut enrollees = Vec::with_capacity(1_000);
    let templates = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze"),
            tier: MetalTier::Bronze,
            member_months: 1.0,
            premium_pmpm: 320.0,
            plrs: 1.0,
            av: 0.60,
            arf: 1.3,
            idf: 1.00,
            gcf: 1.00,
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
            gcf: 1.00,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
    ];

    for _ in 0..1_000 {
        let age_f = rng.next_uniform(1.0, 2.8).unwrap();
        let demo = 0.45 * age_f;
        let hcc = if rng.next_f64() < 0.35 {
            rng.next_gamma(2.0, 0.8).unwrap()
        } else {
            0.0
        };
        let risk = demo + hcc;
        // Higher-risk enrollees sort into Gold (index 1).
        let plan_idx = if risk > 1.35 { 1 } else { 0 };
        let av = templates[plan_idx].av;
        let idf = templates[plan_idx].idf;
        let annual_claims =
            (risk * 4200.0 * av * idf * rng.next_lognormal(0.0, 0.25).unwrap()).max(50.0);
        // Metal-level HHS-HCC Plan Liability Risk Score scales with plan AV.
        enrollees.push(AcaEnrolleeRecord {
            plan_index: plan_idx,
            member_months: 12.0,
            demo_risk: demo * av,
            hcc_risk: hcc * av,
            csr_factor: 1.0,
            age_rating_factor: age_f,
            plan_paid_claims: annual_claims,
        });
    }

    let agg_plans = aggregate_enrollees_to_plans(&templates, &enrollees, 1_000_000.0).unwrap();
    assert!(agg_plans[1].plrs > agg_plans[0].plrs);

    let fit = compute_payment_fit(&agg_plans, &enrollees, &ra_cfg).unwrap();
    assert!(
        fit.r2_with_ra > fit.r2_without_ra,
        "RA must improve Geruso-McGuire R^2: with={} vs without={}",
        fit.r2_with_ra,
        fit.r2_without_ra
    );
    assert_eq!(fit.decile_pr_with_ra.len(), 10);

    // Multi-plan competitive equilibrium solver.
    let eq_cfg = AcaEquilibriumConfig {
        price_sensitivity: 0.004,
        damping: 0.4,
        tol: 1e-10,
        max_iter: 400,
    };
    let eq = solve_aca_equilibrium(&agg_plans, &enrollees, &ra_cfg, &rc_prorated, &eq_cfg).unwrap();
    let spread_no_ra = eq.premiums_no_ra[1] - eq.premiums_no_ra[0];
    let spread_with_ra = eq.premiums_with_ra[1] - eq.premiums_with_ra[0];
    assert!(
        spread_with_ra < spread_no_ra,
        "RA should compress Gold-Bronze adverse-selection premium spread: with={spread_with_ra} vs without={spread_no_ra}"
    );
    assert!(eq.shares_with_ra[1] > eq.shares_no_ra[1]);
    assert!(eq.equilibrium_transfers.ra_zero_sum_residual.abs() < 1e-8);
}

#[test]
fn test_extended_primitives_csr_scaled_qr_inv_cdfs_json_parser() {
    // 1. CsrMatrix matvec & transpose_matvec exact agreement with dense Matrix.
    let triplets = vec![
        (0, 0, 2.5),
        (0, 2, -1.0),
        (1, 1, 3.0),
        (2, 0, 0.5),
        (2, 3, 4.0),
        (0, 2, 0.25), // duplicate entry should sum to -0.75
    ];
    let csr = CsrMatrix::from_triplets(3, 4, &triplets).unwrap();
    let dense = csr.to_dense().unwrap();
    let x = [1.0, -2.0, 3.0, 0.5];
    let y_csr = csr.matvec(&x).unwrap();
    let y_dense = dense.matvec(&x).unwrap();
    for (a, b) in y_csr.iter().zip(y_dense.iter()) {
        assert!((a - b).abs() < 1e-14);
    }
    let y3 = [2.0, -1.0, 0.5];
    let yt_csr = csr.transpose_matvec(&y3).unwrap();
    let yt_dense = dense.transpose().unwrap().matvec(&y3).unwrap();
    for (a, b) in yt_csr.iter().zip(yt_dense.iter()) {
        assert!((a - b).abs() < 1e-14);
    }

    // 2. Column-equilibrated ols_qr_scaled on wildly different column scales (1 vs 1e8 vs 1e-6).
    let mut x_data = Vec::new();
    let mut y_data = Vec::new();
    let true_b = [3.0, 2.5e-8, -4.0e6];
    for i in 0..40 {
        let t = (i as f64) + 1.0;
        let c1 = 1.0;
        let c2 = 1e8 * t;
        let c3 = 1e-6 * (t * t - 20.0 * t);
        x_data.extend_from_slice(&[c1, c2, c3]);
        y_data.push(true_b[0] * c1 + true_b[1] * c2 + true_b[2] * c3);
    }
    let xm = Matrix::from_vec(40, 3, x_data).unwrap();
    let b_hat = ols_qr_scaled(&xm, &y_data).unwrap();
    for (bh, bt) in b_hat.iter().zip(true_b.iter()) {
        assert!((bh - bt).abs() / bt.abs().max(1.0) < 1e-11);
    }

    // 3. Scale-invariant Jacobi eigensolver on 1e-10 scaled symmetric matrix.
    let tiny = Matrix::from_vec(2, 2, vec![3e-10, 1e-10, 1e-10, 3e-10]).unwrap();
    let (ev_tiny, _) = symmetric_jacobi_eigen(&tiny).unwrap();
    assert!((ev_tiny[0] - 2e-10).abs() < 1e-22);
    assert!((ev_tiny[1] - 4e-10).abs() < 1e-22);

    // 4. WelfordCov & exact inverse CDFs (Student-t, Chi2, F).
    let mut wc = WelfordCov::new();
    for i in 0..100 {
        let xv = i as f64;
        wc.push(xv, 2.0 * xv + 5.0).unwrap();
    }
    assert!((wc.pearson_correlation().unwrap() - 1.0).abs() < 1e-14);

    for &p in &[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99] {
        let tq = student_t_inv_cdf(p, 12.0).unwrap();
        assert!((student_t_cdf(tq, 12.0).unwrap() - p).abs() < 1e-11);

        let cq = chi2_inv_cdf(p, 7.0).unwrap();
        assert!((chi2_cdf(cq, 7.0).unwrap() - p).abs() < 1e-11);

        let fq = f_inv_cdf(p, 5.0, 20.0).unwrap();
        assert!((f_cdf(fq, 5.0, 20.0).unwrap() - p).abs() < 1e-11);
    }

    // 5. RFC-8259 JSON parser round-trip with nested structures and escapes.
    let raw = r#"{"name":"einavsel \"core\"","values":[1,2.5,-3e-4,true,false,null],"nested":{"ok":true}}"#;
    let parsed = JsonValue::from_json_str(raw).unwrap();
    let reparsed = JsonValue::from_json_str(&parsed.to_json_pretty()).unwrap();
    assert_eq!(parsed.to_json_string(), reparsed.to_json_string());
}

#[test]
fn test_efc_probit_covariates_mahoney_weyl_and_permutation() {
    let n = 3_000usize;
    let mut rng = Rng::from_seed(4242);
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut cov_data = Vec::with_capacity(n);
    let mut z_data = Vec::with_capacity(n);
    let mut cluster_ids = Vec::with_capacity(n);

    for i in 0..n {
        let x = rng.next_standard_normal();
        let z = rng.next_uniform(250.0, 750.0).unwrap();
        let p = z + rng.next_normal(0.0, 12.0).unwrap();
        let v = 500.0 + 90.0 * x + rng.next_normal(0.0, 180.0).unwrap();
        let c = 260.0 + 0.45 * v + 40.0 * x + rng.next_normal(0.0, 25.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        cov_data.push(x);
        z_data.push(z);
        cluster_ids.push((i % 50) as u64);
    }

    let ds = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: Some(Matrix::from_vec(n, 1, cov_data.clone()).unwrap()),
        instruments: None,
        cluster_ids: Some(cluster_ids.clone()),
    };

    // Probit demand + covariate centering options + continuous Mahoney-Weyl conduct theta = 0.5.
    let cfg_probit = EfcConfig {
        demand_spec: DemandSpec::Probit,
        cost_spec: AverageCostSpec::Linear,
        covariate_centering: CovariateCentering::PopulationMean,
        conduct_param: 0.5,
        ..EfcConfig::default()
    };
    let res_probit = estimate_efc(&ds, &cfg_probit).unwrap();
    assert_eq!(res_probit.selection_regime, SelectionRegime::Adverse);
    assert!(res_probit.welfare_loss.estimate > 0.0);
    assert!(res_probit.demand_r2 > 0.0);
    assert!(res_probit.ac_r2 > 0.0);

    // Robust first-stage F and p-value under clustered 2SLS.
    let ds_iv = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: Some(Matrix::from_vec(n, 1, cov_data).unwrap()),
        instruments: Some(Matrix::from_vec(n, 1, z_data).unwrap()),
        cluster_ids: Some(cluster_ids),
    };
    let res_iv = estimate_efc(&ds_iv, &EfcConfig::default()).unwrap();
    assert!(res_iv.first_stage_robust_f.unwrap() > 500.0);
    assert!(res_iv.first_stage_p_value.unwrap() < 1e-10);

    // Parallel deterministic permutation test under strong adverse selection.
    let mut cfg_perm1 = EfcConfig {
        bootstrap_seed: 77,
        num_threads: 1,
        ..EfcConfig::default()
    };
    let (obs_slope1, pval1) = permutation_test_efc_selection(&ds, &cfg_perm1, 80).unwrap();
    cfg_perm1.num_threads = 4;
    let (obs_slope4, pval4) = permutation_test_efc_selection(&ds, &cfg_perm1, 80).unwrap();
    assert!(obs_slope1 > 0.0);
    assert!(pval1 < 0.05);
    assert_eq!(obs_slope1.to_bits(), obs_slope4.to_bits());
    assert_eq!(pval1.to_bits(), pval4.to_bits());
}

#[test]
fn test_moral_hazard_linear_ce_and_covariate_mle() {
    // 1. Exact closed-form EFRSC (2013) linear coinsurance CE decomposition.
    let ce = linear_coinsurance_ce_decomposition(
        0.15, 2400.0, 0.45, 1400.0, 3000.0, 600_000.0, 500.0, 2e-4,
    )
    .unwrap();
    assert!((ce.actuarial_risk_transfer - 0.30 * 3000.0).abs() < 1e-12);
    let expected_mh = 0.5 * 500.0 * (0.85_f64.powi(2) - 0.55_f64.powi(2));
    assert!((ce.moral_hazard_surplus - expected_mh).abs() < 1e-12);
    assert!((ce.behavioral_insurer_cost_jump - 2.0 * expected_mh).abs() < 1e-12);
    assert!(
        (ce.net_ce_gain
            - (ce.actuarial_risk_transfer + ce.moral_hazard_surplus + ce.risk_protection_surplus
                - ce.premium_differential))
            .abs()
            < 1e-12
    );

    // 2. Covariate-indexed MLE returns finite beta_lambda, beta_omega, AIC, BIC, z-stats, p-values.
    let plan_l = PiecewisePlan::linear("Low", 1400.0, 0.45).unwrap();
    let plan_h = PiecewisePlan::linear("High", 2500.0, 0.15).unwrap();
    let plans = vec![plan_l.clone(), plan_h.clone()];
    let true_p = MoralHazardParams {
        mu_lambda: 7.7,
        sigma_lambda: 0.45,
        mu_omega: 6.5,
        sigma_omega: 0.5,
        rho_lambda_omega: 0.4,
        sigma_shock: 0.35,
        zero_spend_prob: 0.0,
        risk_aversion: 2e-4,
        choice_scale: 350.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let mut rng = Rng::from_seed(909);
    let n = 160usize;
    let mut chosen = Vec::with_capacity(n);
    let mut spend = Vec::with_capacity(n);
    let mut covs = Vec::with_capacity(n);
    let chol22 = (1.0 - true_p.rho_lambda_omega.powi(2)).sqrt();
    for _ in 0..n {
        let x = rng.next_standard_normal();
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        let mu_l = (true_p.mu_lambda + 0.35 * x + true_p.sigma_lambda * z1).exp();
        let om = (true_p.mu_omega
            + 0.25 * x
            + true_p.sigma_omega * (true_p.rho_lambda_omega * z1 + chol22 * z2))
            .exp();
        let ce0 = plan_certainty_equivalent(
            &plan_l,
            mu_l,
            true_p.sigma_shock,
            0.0,
            om,
            true_p.risk_aversion,
            7,
        )
        .unwrap();
        let ce1 = plan_certainty_equivalent(
            &plan_h,
            mu_l,
            true_p.sigma_shock,
            0.0,
            om,
            true_p.risk_aversion,
            7,
        )
        .unwrap();
        let p1 = 1.0 / (1.0 + ((ce0 - ce1) / true_p.choice_scale).exp());
        let j = if rng.next_f64() < p1 { 1 } else { 0 };
        let lam = rng
            .next_lognormal(
                mu_l.ln() - 0.5 * true_p.sigma_shock.powi(2),
                true_p.sigma_shock,
            )
            .unwrap();
        let m_star = optimal_utilization(&plans[j], lam, om).unwrap().spending;
        chosen.push(j);
        spend.push(m_star);
        covs.push(x);
    }
    let ds = MoralHazardDataset {
        plans,
        chosen_plan: chosen,
        spending: spend,
        covariates: Some(Matrix::from_vec(n, 1, covs).unwrap()),
    };
    let cfg = MoralHazardConfig {
        gh_order_latent: 5,
        gh_order_shock: 7,
        max_iter: 25,
        grad_tol: 1e-3,
        ..MoralHazardConfig::default()
    };
    let mle = estimate_moral_hazard_mle(&ds, &true_p, &cfg).unwrap();
    assert_eq!(mle.beta_lambda.len(), 1);
    assert_eq!(mle.beta_omega.len(), 1);
    assert!(mle.beta_lambda[0] > 0.15);
    assert!(mle.aic.is_finite() && mle.bic > mle.aic);
    assert_eq!(mle.z_stats.len(), mle.std_errors.len());
    assert_eq!(mle.p_values.len(), mle.std_errors.len());
}

#[test]
fn test_bunching_diagnostics_iterative_equivalence_and_notch_structural_elasticity() {
    // 1. Exact agreement between closed-form and iterative Chetty-Kleven integration constraint.
    let z_star = 2500.0_f64;
    let delta = 50.0_f64;
    let centers: Vec<f64> = (-30..=30).map(|d| z_star + (d as f64) * delta).collect();
    let true_cf: Vec<f64> = centers
        .iter()
        .map(|&z| {
            let u = (z - z_star) / 1500.0;
            1000.0 - 200.0 * u + 60.0 * u * u - 20.0 * u * u * u
        })
        .collect();
    let mut obs = true_cf.clone();
    let mut moved = 0.0_f64;
    for (i, &z) in centers.iter().enumerate() {
        if z > 2600.0 {
            let take = 0.06 * true_cf[i];
            obs[i] -= take;
            moved += take;
        }
    }
    obs[30] += moved;

    let cfg = BunchingConfig {
        kink: KinkSpec {
            threshold: z_star,
            price_below: 0.25,
            price_above: 1.00,
        },
        bin_width: delta,
        window_min: 1000.0,
        window_max: 4000.0,
        excluded_lower: 2400.0,
        excluded_upper: 2600.0,
        poly_degree: 5,
        alignment: BinAlignment::CenteredOnKink,
        integration_constraint: IntegrationConstraint::MultiplicativeUpperShift,
        normalization: NormalizationMode::ExcludedWindowAverage,
        bootstrap_method: BootstrapMethod::Residual,
        bootstrap_reps: 60,
        bootstrap_seed: 2026,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: None,
        num_threads: 2,
    };

    let res = estimate_bunching_from_bins(&centers, &obs, &cfg).unwrap();
    let (b_iter, phi_iter, _iters) =
        solve_iterative_integration_constraint(&centers, &obs, &cfg, 1e-13, 200).unwrap();
    assert!((res.excess_count - b_iter).abs() < 1e-10);
    assert!((res.integration_shift_factor - phi_iter).abs() < 1e-12);
    assert!(res.r_squared > 0.99 && res.r_squared <= 1.0);
    assert!(res.rmse.is_finite() && res.rmse > 0.0);
    assert!(res.t_stat_b.unwrap() > 10.0);
    assert!(res.ci_elasticity_exact_percentile.is_some());
    assert!(res.ci_elasticity_linear_percentile.is_some());
    assert!(res.p_value_elasticity_exact.unwrap() < 1e-6);

    // Exact polynomial on included bins -> R^2 == 1.0 and RMSE == 0.0 to machine precision.
    let mut exact_poly_obs = true_cf.clone();
    exact_poly_obs[30] += 500.0;
    let mut cfg_none = cfg.clone();
    cfg_none.integration_constraint = IntegrationConstraint::None;
    cfg_none.bootstrap_reps = 0;
    let res_exact = estimate_bunching_from_bins(&centers, &exact_poly_obs, &cfg_none).unwrap();
    assert!((res_exact.r_squared - 1.0).abs() < 1e-12);
    assert!(res_exact.rmse < 1e-10);

    // 2. Kleven & Waseem (2013) exact structural notch elasticity solver:
    // Verify exact marginal-buncher utility indifference U(z*; n*) == U(m_I; n*) for:
    // (a) pure lump-sum notch (p1 == p2), (b) combined kink + notch (p2 > p1), (c) eps near 1.0.
    for &(z, dz, p1, p2, dt) in &[
        (2500.0, 220.0, 0.25, 0.25, 25.0),
        (2500.0, 350.0, 0.25, 0.50, 40.0),
        (2500.0, 800.0, 0.25, 0.25, 110.0), // near eps ~ 1.0
    ] {
        let eps = solve_notch_structural_elasticity(z, dz, p1, p2, dt).unwrap();
        assert!(eps > 0.0 && eps.is_finite());
        let n_star = (z + dz) * p1.powf(eps);
        let m_i = n_star * p2.powf(-eps);
        assert!(m_i > z);
        let (u_z, u_i) = if (eps - 1.0).abs() < 1e-8 {
            (
                n_star * z.ln() - p1 * z,
                n_star * m_i.ln() - p1 * z - dt - p2 * (m_i - z),
            )
        } else {
            let coef = n_star.powf(1.0 / eps) / (1.0 - 1.0 / eps);
            (
                coef * z.powf(1.0 - 1.0 / eps) - p1 * z,
                coef * m_i.powf(1.0 - 1.0 / eps) - p1 * z - dt - p2 * (m_i - z),
            )
        };
        assert!(
            (u_z - u_i).abs() < 1e-9,
            "indifference failed for ({z}, {dz}, {p1}, {p2}, {dt}): eps={eps}, diff={}",
            u_z - u_i
        );
    }

    // Small-notch asymptotic convergence to reduced-form Kleven-Waseem Eq. 5: eps_R = 0.5*(dz/z)^2 / (dt/(p1*z)).
    let dz_small = 25.0;
    let dt_small = 0.25 * 2500.0 * 0.0001; // rel_dz = 0.01, rel_dt = 0.0001 => eps_R = 0.5
    let eps_small =
        solve_notch_structural_elasticity(2500.0, dz_small, 0.25, 0.25, dt_small).unwrap();
    let eps_rf = 0.5 * (dz_small / 2500.0_f64).powi(2) / (dt_small / (0.25 * 2500.0));
    assert!((eps_small - eps_rf).abs() / eps_rf < 0.02);
}

#[test]
fn test_aca_layton_payment_fit_and_real_cms_hrrp_slice() {
    // Verify Layton et al. (2017) & Geruso-McGuire (2016) payment-fit metrics including HCRP power.
    let mut rng = Rng::from_seed(8080);
    let templates = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze"),
            tier: MetalTier::Bronze,
            member_months: 1.0,
            premium_pmpm: 350.0,
            plrs: 1.0,
            av: 0.60,
            arf: 1.3,
            idf: 1.00,
            gcf: 1.00,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
        AcaPlanInput {
            plan_id: String::from("Gold"),
            tier: MetalTier::Gold,
            member_months: 1.0,
            premium_pmpm: 550.0,
            plrs: 1.0,
            av: 0.80,
            arf: 1.3,
            idf: 1.08,
            gcf: 1.00,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
    ];
    let mut enrollees = Vec::with_capacity(800);
    for idx in 0..800 {
        let age_f = rng.next_uniform(1.0, 2.8).unwrap();
        let demo = 0.45 * age_f;
        let hcc = if rng.next_f64() < 0.4 {
            rng.next_gamma(2.2, 0.9).unwrap()
        } else {
            0.0
        };
        let risk = demo + hcc;
        let plan_idx = if risk > 1.5 { 1 } else { 0 };
        let av = templates[plan_idx].av;
        let idf = templates[plan_idx].idf;
        let mut claims =
            (risk * 4000.0 * av * idf * rng.next_lognormal(0.0, 0.20).unwrap()).max(50.0);
        // Inject 4 catastrophic claims above $1M HCRP attachment point.
        if idx < 4 {
            claims = 1_400_000.0;
        }
        enrollees.push(AcaEnrolleeRecord {
            plan_index: plan_idx,
            member_months: 12.0,
            demo_risk: demo * av,
            hcc_risk: hcc * av,
            csr_factor: 1.0,
            age_rating_factor: age_f,
            plan_paid_claims: claims,
        });
    }

    let ra_cfg = RiskAdjustmentConfig::default();
    let plans =
        aggregate_enrollees_to_plans(&templates, &enrollees, ra_cfg.hcrp_attachment_point).unwrap();
    let fit = compute_payment_fit(&plans, &enrollees, &ra_cfg).unwrap();

    assert!(fit.r2_with_ra > fit.r2_without_ra);
    assert!(fit.cpm_with_ra > fit.cpm_without_ra);
    assert!((fit.power_without_ra - 1.0).abs() < 1e-15);
    // Exactly 4 of 800 enrollees trigger 60% HCRP coinsurance -> power = 1 - 0.6 * (4/800) = 0.997.
    assert!((fit.power_with_ra - (1.0 - 0.60 * (4.0 / 800.0))).abs() < 1e-12);
    assert!(fit.mean_abs_decile_pr_dev_with_ra < fit.mean_abs_decile_pr_dev_without_ra);
    assert!(fit.layton_selection_incentive_with_ra < fit.layton_selection_incentive_without_ra);
    assert!(fit.layton_selection_reduction_share > 0.0);
    assert!(fit.budget_balance_ratio_with_ra.is_finite() && fit.budget_balance_ratio_with_ra > 0.0);

    // Real CMS HRRP empirical file sanity check if present in $REAL_DATA_DIR.
    let hrrp_path = Path::new("/tmp/rust-econ-fleet/real_data/cms_hrrp_real.csv");
    if hrrp_path.exists() {
        let mut reader = CsvStreamReader::from_path(hrrp_path).unwrap();
        let risk_col = reader.column_index("bene_avg_risk_scre").unwrap();
        let pay_col = reader.column_index("tot_mdcr_pymt_amt").unwrap();
        let mut wc = WelfordCov::new();
        while let Some(rec) = reader.next_record().unwrap() {
            if let (Ok(r), Ok(p)) = (rec[risk_col].parse::<f64>(), rec[pay_col].parse::<f64>()) {
                if r.is_finite() && p.is_finite() && r > 0.0 && p > 0.0 {
                    wc.push(r, p).unwrap();
                }
            }
            if wc.count() >= 500 {
                break;
            }
        }
        assert!(wc.count() >= 100);
        assert!(wc.pearson_correlation().unwrap().is_finite());
    }
}

#[test]
fn test_efc_2sls_fast_and_workspace_bootstrap_determinism() {
    let n = 4_000usize;
    let mut rng = Rng::from_seed(9091);
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);
    let mut cov = Vec::with_capacity(n);

    for _ in 0..n {
        let x = rng.next_standard_normal();
        let zi1 = rng.next_uniform(200.0, 800.0).unwrap();
        let zi2 = rng.next_standard_normal();
        let p = zi1 + 25.0 * zi2 + 15.0 * x + rng.next_normal(0.0, 12.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap() + 40.0 * x;
        let c = 250.0 + 0.5 * v + 20.0 * x + rng.next_normal(0.0, 20.0).unwrap();
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        z1.push(zi1);
        z2.push(zi2);
        cov.push(x);
    }

    // 1. Single-instrument Linear 2SLS fast path: 1 thread vs 4 threads bit-for-bit identical.
    let ds_iv1 = EfcDataset {
        enrolled: enrolled.clone(),
        price: price.clone(),
        cost: cost.clone(),
        covariates: None,
        instruments: Some(Matrix::from_vec(n, 1, z1.clone()).unwrap()),
        cluster_ids: None,
    };
    let mut cfg = EfcConfig {
        bootstrap_reps: 100,
        bootstrap_seed: 314,
        num_threads: 1,
        ..EfcConfig::default()
    };
    let r1 = estimate_efc(&ds_iv1, &cfg).unwrap();
    cfg.num_threads = 4;
    let r4 = estimate_efc(&ds_iv1, &cfg).unwrap();
    assert_eq!(
        r1.welfare_loss.bootstrap_se.unwrap().to_bits(),
        r4.welfare_loss.bootstrap_se.unwrap().to_bits()
    );
    assert_eq!(
        r1.p_eq.bootstrap_se.unwrap().to_bits(),
        r4.p_eq.bootstrap_se.unwrap().to_bits()
    );
    // Bootstrap SE should agree closely with analytic delta-method SE.
    let rel_diff_1 = (r1.p_eq.bootstrap_se.unwrap() - r1.p_eq.delta_se).abs() / r1.p_eq.delta_se;
    assert!(
        rel_diff_1 < 0.25,
        "IV1 p_eq boot SE vs delta SE diff: {rel_diff_1}"
    );

    // 2. Multi-instrument + covariate 2SLS workspace path: 1 thread vs 4 threads bit-for-bit identical.
    let mut z_two = Vec::with_capacity(2 * n);
    for i in 0..n {
        z_two.push(z1[i]);
        z_two.push(z2[i]);
    }
    let ds_iv2 = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: Some(Matrix::from_vec(n, 1, cov).unwrap()),
        instruments: Some(Matrix::from_vec(n, 2, z_two).unwrap()),
        cluster_ids: None,
    };
    cfg.num_threads = 1;
    let m1 = estimate_efc(&ds_iv2, &cfg).unwrap();
    cfg.num_threads = 4;
    let m4 = estimate_efc(&ds_iv2, &cfg).unwrap();
    assert_eq!(
        m1.welfare_loss.bootstrap_se.unwrap().to_bits(),
        m4.welfare_loss.bootstrap_se.unwrap().to_bits()
    );
    assert_eq!(
        m1.p_eq.bootstrap_se.unwrap().to_bits(),
        m4.p_eq.bootstrap_se.unwrap().to_bits()
    );
    let rel_diff_2 = (m1.p_eq.bootstrap_se.unwrap() - m1.p_eq.delta_se).abs() / m1.p_eq.delta_se;
    assert!(
        rel_diff_2 < 0.25,
        "IV2 p_eq boot SE vs delta SE diff: {rel_diff_2}"
    );
}

#[test]
fn test_blocked_linalg_over_64x64_parity() {
    let mut rng = Rng::from_seed(20_261_229);

    // 1. Blocked GEMM (99x83 * 83x77) vs naive dot-product definition (non-multiple of 32 tiles).
    let (m, p, n) = (99usize, 83usize, 77usize);
    let a_vec: Vec<f64> = (0..m * p)
        .map(|_| rng.next_uniform(-2.0, 2.0).unwrap())
        .collect();
    let b_vec: Vec<f64> = (0..p * n)
        .map(|_| rng.next_uniform(-2.0, 2.0).unwrap())
        .collect();
    let a = Matrix::from_vec(m, p, a_vec.clone()).unwrap();
    let b = Matrix::from_vec(p, n, b_vec.clone()).unwrap();
    let c = a.matmul(&b).unwrap();
    for i in 0..m {
        for j in 0..n {
            let mut exact = 0.0_f64;
            for k in 0..p {
                exact += a_vec[i * p + k] * b_vec[k * n + j];
            }
            assert!(
                (c.get(i, j).unwrap() - exact).abs() <= 1e-12,
                "blocked matmul mismatch at ({i},{j})"
            );
        }
    }

    // 2. Panel-blocked transpose_matmul (150x75^T * 150x69) vs explicit transpose().matmul().
    let (mr, pc, nc) = (150usize, 75usize, 69usize);
    let x_mat = Matrix::from_vec(
        mr,
        pc,
        (0..mr * pc)
            .map(|_| rng.next_uniform(-1.5, 1.5).unwrap())
            .collect(),
    )
    .unwrap();
    let y_mat = Matrix::from_vec(
        mr,
        nc,
        (0..mr * nc)
            .map(|_| rng.next_uniform(-1.5, 1.5).unwrap())
            .collect(),
    )
    .unwrap();
    let xty_blocked = x_mat.transpose_matmul(&y_mat).unwrap();
    let xty_ref = x_mat.transpose().unwrap().matmul(&y_mat).unwrap();
    for i in 0..pc {
        for j in 0..nc {
            assert!(
                (xty_blocked.get(i, j).unwrap() - xty_ref.get(i, j).unwrap()).abs() < 1e-11,
                "blocked transpose_matmul mismatch at ({i},{j})"
            );
        }
    }

    // 3. Panel-blocked Cholesky (97x97 SPD: S = M^T M + 5 I).
    let dim_c = 97usize;
    let m_spd = Matrix::from_vec(
        dim_c + 20,
        dim_c,
        (0..(dim_c + 20) * dim_c)
            .map(|_| rng.next_uniform(-1.0, 1.0).unwrap())
            .collect(),
    )
    .unwrap();
    let mut spd = m_spd.transpose_matmul(&m_spd).unwrap();
    for i in 0..dim_c {
        let d = spd.get(i, i).unwrap();
        spd.set(i, i, d + 5.0).unwrap();
    }
    let chol = spd.cholesky().unwrap();
    let recon_spd = chol.lower.matmul(&chol.lower.transpose().unwrap()).unwrap();
    for i in 0..dim_c {
        for j in 0..dim_c {
            assert!(
                (recon_spd.get(i, j).unwrap() - spd.get(i, j).unwrap()).abs() < 1e-11,
                "blocked Cholesky L L^T mismatch at ({i},{j})"
            );
        }
    }
    let rhs_c: Vec<f64> = (0..dim_c)
        .map(|_| rng.next_uniform(-3.0, 3.0).unwrap())
        .collect();
    let sol_chol = chol.solve(&rhs_c).unwrap();
    let sol_lu = spd.lu().unwrap().solve(&rhs_c).unwrap();
    for i in 0..dim_c {
        assert!(
            (sol_chol[i] - sol_lu[i]).abs() < 1e-11,
            "blocked Cholesky solve vs LU mismatch at {i}"
        );
    }

    // 4. Compact-WY blocked Householder QR (165x73) orthogonality, reconstruction, and OLS recovery.
    let (mq, nq) = (165usize, 73usize);
    let q_in = Matrix::from_vec(
        mq,
        nq,
        (0..mq * nq).map(|_| rng.next_standard_normal()).collect(),
    )
    .unwrap();
    let qr = q_in.qr().unwrap();
    assert_eq!(qr.rank, nq);
    let qtq = qr.q.transpose_matmul(&qr.q).unwrap();
    for i in 0..nq {
        for j in 0..nq {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!(
                (qtq.get(i, j).unwrap() - exp).abs() < 1e-12,
                "Compact-WY Q^T Q mismatch at ({i},{j}): {}",
                qtq.get(i, j).unwrap()
            );
        }
    }
    let qr_recon = qr.q.matmul(&qr.r).unwrap();
    for i in 0..mq {
        for j in 0..nq {
            assert!(
                (qr_recon.get(i, j).unwrap() - q_in.get(i, j).unwrap()).abs() < 1e-11,
                "Compact-WY Q*R reconstruction mismatch at ({i},{j})"
            );
        }
    }
    let true_b: Vec<f64> = (0..nq).map(|k| ((k as f64) * 0.13).sin()).collect();
    let y_exact = q_in.matvec(&true_b).unwrap();
    let b_hat = qr.solve_least_squares(&y_exact).unwrap();
    for k in 0..nq {
        assert!(
            (b_hat[k] - true_b[k]).abs() < 1e-11,
            "Compact-WY OLS recovery mismatch at {k}"
        );
    }
}
