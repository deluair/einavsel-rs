//! Einav, Finkelstein & Cullen (2010, QJE) insurance selection estimator, welfare loss
//! calculator, optimal subsidy solver, and Mahoney & Weyl (2017) imperfect-competition
//! extension.
//!
//! See `docs/MATH_SPEC.md` Section 1 for exact equations, 2SLS QR projections, stacked
//! influence-function covariance, and analytic/quadrature deadweight-loss derivations.

use std::collections::HashMap;
use std::thread;

use crate::error::{EinavselError, Result};
use crate::linalg::{
    dot_unrolled4_raw, lu_solve_in_place_no_alloc, qr_2sls_in_place_no_alloc,
    qr_solve_in_place_no_alloc, Matrix, QrFactorization,
};
use crate::optim::{brent_minimize, brent_root, quad_gk15};
use crate::rng::Rng;
use crate::stats::{
    f_sf, neumaier_sum, normal_cdf, normal_inv_cdf, normal_pdf, normal_two_sided_p, quantile,
    ConfidenceInterval, Welford,
};

/// Functional specification for insurance demand $D(p)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemandSpec {
    /// Linear probability demand $D(p) = \alpha_D + \beta_D p$.
    Linear,
    /// Logit demand $D(p) = \Lambda(\alpha_D + \beta_D p)$ estimated by IRLS/MLE.
    Logit,
    /// Probit demand $D(p) = \Phi(\alpha_D + \beta_D p)$ estimated by Fisher-scoring MLE.
    Probit,
    /// Polynomial demand of degree `degree` ($d_D \ge 1$) in centered/scaled price.
    Polynomial {
        /// Polynomial degree $d_D$.
        degree: usize,
    },
}

/// Centering convention for optional covariates $\mathbf{x}_i$ in the average-cost equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovariateCentering {
    /// Center covariates at the full population sample mean $\bar{\mathbf{x}}_{\text{all}}$ (EFC default).
    PopulationMean,
    /// Center covariates in the AC equation at the enrolled-sample mean $\bar{\mathbf{x}}_1$.
    EnrolledMean,
}

/// Functional specification for insurer average cost $AC(p)$ among enrollees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AverageCostSpec {
    /// Linear average cost $AC(p) = \alpha_C + \beta_C p$.
    Linear,
    /// Exponential / log-linear average cost $AC(p) = \exp(\alpha_C + \beta_C p)$.
    Exponential,
    /// Polynomial average cost of degree `degree` ($d_C \ge 1$) in centered/scaled price.
    Polynomial {
        /// Polynomial degree $d_C$.
        degree: usize,
    },
}

/// Selection direction inferred from the sign of $AC'(p)$ (equivalently $AC(p) - MC(p)$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionRegime {
    /// Adverse selection: $AC'(p) > 0$ and $MC(p) < AC(p)$ (under-insurance in competition).
    Adverse,
    /// Advantageous selection: $AC'(p) < 0$ and $MC(p) > AC(p)$ (over-insurance in competition).
    Advantageous,
    /// No selection: $|AC'(p)| \le \text{tol}$ ($MC(p) \approx AC(p)$).
    Neutral,
}

/// Classification of competitive or efficient equilibrium corner vs. interior solutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EquilibriumRegime {
    /// Interior equilibrium with enrollment share $Q \in (0, 1)$.
    Interior,
    /// Full coverage corner equilibrium ($Q = 1$).
    FullCoverage,
    /// Complete market unravelling / death-spiral corner ($Q = 0$).
    Unravelled,
}

/// Individual-level dataset for Einav, Finkelstein & Cullen (2010) estimation.
#[derive(Debug, Clone)]
pub struct EfcDataset {
    /// Binary plan purchase indicators $y_i \in \{0.0, 1.0\}$ (length $N$).
    pub enrolled: Vec<f64>,
    /// Exogenous or instrumented incremental contract price $p_i$ (length $N$).
    pub price: Vec<f64>,
    /// Observed insurer cost $c_i$ (`Some(cost)` required for all enrolled rows; `None` allowed when `y_i == 0`).
    pub cost: Vec<Option<f64>>,
    /// Optional exogenous covariate matrix $X \in \mathbb{R}^{N \times K}$ (demeaned internally at full-sample mean).
    pub covariates: Option<Matrix>,
    /// Optional excluded instrument matrix $Z_{\text{excl}} \in \mathbb{R}^{N \times L}$ ($L \ge 1$) for 2SLS/IV.
    pub instruments: Option<Matrix>,
    /// Optional integer cluster identifiers (length $N$) for cluster-robust / cluster-bootstrap SEs.
    pub cluster_ids: Option<Vec<u64>>,
}

impl EfcDataset {
    /// Validate dimensions, binary indicators, finite values, and enrolled cost completeness.
    pub fn validate(&self) -> Result<(usize, usize)> {
        let n = self.enrolled.len();
        if n < 4 {
            return Err(EinavselError::insufficient_data("EfcDataset", 4, n));
        }
        if self.price.len() != n || self.cost.len() != n {
            return Err(EinavselError::dim_mismatch(
                format!("length {n} for enrolled, price, cost"),
                format!("price={}, cost={}", self.price.len(), self.cost.len()),
            ));
        }
        let mut n_enrolled = 0usize;
        for i in 0..n {
            let y = self.enrolled[i];
            if y != 0.0 && y != 1.0 {
                return Err(EinavselError::invalid_param(
                    "enrolled",
                    format!("row {i} has non-binary indicator {y}"),
                ));
            }
            if !self.price[i].is_finite() {
                return Err(EinavselError::non_finite(format!("EfcDataset::price[{i}]")));
            }
            if y == 1.0 {
                n_enrolled += 1;
                match self.cost[i] {
                    Some(c) if c.is_finite() => {}
                    Some(_) => {
                        return Err(EinavselError::non_finite(format!("EfcDataset::cost[{i}]")));
                    }
                    None => {
                        return Err(EinavselError::invalid_param(
                            "cost",
                            format!("enrolled row {i} is missing insurer cost"),
                        ));
                    }
                }
            }
        }
        if n_enrolled < 3 || n_enrolled == n {
            return Err(EinavselError::insufficient_data(
                "EfcDataset enrolled subset",
                3,
                n_enrolled,
            ));
        }
        if let Some(ref x) = self.covariates {
            if x.rows() != n {
                return Err(EinavselError::dim_mismatch(
                    format!("covariates rows == {n}"),
                    format!("covariates rows == {}", x.rows()),
                ));
            }
        }
        if let Some(ref z) = self.instruments {
            if z.rows() != n || z.cols() == 0 {
                return Err(EinavselError::dim_mismatch(
                    format!("instruments {n} x L (L >= 1)"),
                    format!("{} x {}", z.rows(), z.cols()),
                ));
            }
        }
        if let Some(ref cid) = self.cluster_ids {
            if cid.len() != n {
                return Err(EinavselError::dim_mismatch(
                    format!("cluster_ids length {n}"),
                    format!("cluster_ids length {}", cid.len()),
                ));
            }
        }
        Ok((n, n_enrolled))
    }
}

/// Configuration for Einav, Finkelstein & Cullen (2010) estimation and inference.
#[derive(Debug, Clone)]
pub struct EfcConfig {
    /// Functional form for demand $D(p)$.
    pub demand_spec: DemandSpec,
    /// Functional form for average cost $AC(p)$.
    pub cost_spec: AverageCostSpec,
    /// Covariate centering convention for evaluating $AC(p)$ when covariates are supplied.
    pub covariate_centering: CovariateCentering,
    /// Fixed per-enrollee administrative load $\ell_{\text{adm}} \ge 0$ added to insurer cost.
    pub admin_load: f64,
    /// Market conduct parameter $\theta_{\text{comp}} \in [0, 1]$ (`0.0` = perfect competition, `1.0` = monopoly).
    pub conduct_param: f64,
    /// Optional marginal cost of public funds $\lambda_{\text{MCPF}} \ge 0$ for second-best subsidy.
    pub mcpf: f64,
    /// Number of parallel nonparametric bootstrap replicates (`0` skips bootstrap and uses delta method only).
    pub bootstrap_reps: usize,
    /// Number of parallel permutation replicates testing sharp null of no selection $AC'(p) = 0$ (`0` skips).
    pub permutation_reps: usize,
    /// Deterministic PRNG seed for bootstrap and permutation resampling.
    pub bootstrap_seed: u64,
    /// Nominal confidence level (default `0.95`).
    pub confidence_level: f64,
    /// Number of worker threads for parallel bootstrap/permutation (`0` = auto-detect available parallelism).
    pub num_threads: usize,
}

impl Default for EfcConfig {
    fn default() -> Self {
        Self {
            demand_spec: DemandSpec::Linear,
            cost_spec: AverageCostSpec::Linear,
            covariate_centering: CovariateCentering::PopulationMean,
            admin_load: 0.0,
            conduct_param: 0.0,
            mcpf: 0.0,
            bootstrap_reps: 0,
            permutation_reps: 0,
            bootstrap_seed: 20_260_101,
            confidence_level: 0.95,
            num_threads: 0,
        }
    }
}

impl EfcConfig {
    fn validate(&self) -> Result<()> {
        if !self.admin_load.is_finite() || self.admin_load < 0.0 {
            return Err(EinavselError::invalid_param(
                "admin_load",
                "admin_load must be finite and >= 0",
            ));
        }
        if !self.conduct_param.is_finite() || !(0.0..=1.0).contains(&self.conduct_param) {
            return Err(EinavselError::invalid_param(
                "conduct_param",
                "conduct_param must lie in [0, 1]",
            ));
        }
        if !self.mcpf.is_finite() || self.mcpf < 0.0 {
            return Err(EinavselError::invalid_param(
                "mcpf",
                "mcpf must be finite and >= 0",
            ));
        }
        if !self.confidence_level.is_finite()
            || self.confidence_level <= 0.0
            || self.confidence_level >= 1.0
        {
            return Err(EinavselError::invalid_param(
                "confidence_level",
                "confidence_level must lie strictly in (0, 1)",
            ));
        }
        if let DemandSpec::Polynomial { degree } = self.demand_spec {
            if degree == 0 {
                return Err(EinavselError::invalid_param(
                    "demand_spec",
                    "polynomial demand degree must be >= 1",
                ));
            }
        }
        if let AverageCostSpec::Polynomial { degree } = self.cost_spec {
            if degree == 0 {
                return Err(EinavselError::invalid_param(
                    "cost_spec",
                    "polynomial average cost degree must be >= 1",
                ));
            }
        }
        Ok(())
    }
}

/// Closed-form or parameterized EFC curves $(D(p), AC(p), MC(p))$ ready for equilibrium and
/// welfare evaluation without re-running regressions.
#[derive(Debug, Clone)]
pub struct EfcCurves {
    /// Demand intercept $\hat{\alpha}_D$ (or leading constant in centered polynomial).
    pub demand_intercept: f64,
    /// Demand price slope $\hat{\beta}_D < 0$ (or linear coefficient).
    pub demand_slope: f64,
    /// Full demand parameter vector (including polynomial/covariate terms).
    pub demand_params: Vec<f64>,
    /// Average cost intercept $\hat{\alpha}_C$.
    pub ac_intercept: f64,
    /// Average cost price slope $\hat{\beta}_C$.
    pub ac_slope: f64,
    /// Full average cost parameter vector.
    pub ac_params: Vec<f64>,
    /// Price centering mean $\bar{p}$ (0.0 for uncentered linear spec).
    pub price_mean: f64,
    /// Price scaling factor $s_p$ (1.0 for unscaled linear spec).
    pub price_scale: f64,
    /// Demand specification used.
    pub demand_spec: DemandSpec,
    /// Average cost specification used.
    pub cost_spec: AverageCostSpec,
    /// Fixed administrative load $\ell_{\text{adm}}$.
    pub admin_load: f64,
}

/// Point estimate plus delta-method, optional bootstrap, $z$-statistic, and two-sided $p$-value.
#[derive(Debug, Clone, Copy)]
pub struct EstimateSummary {
    /// Point estimate.
    pub estimate: f64,
    /// Analytic / stacked influence-function delta-method standard error.
    pub delta_se: f64,
    /// Optional nonparametric bootstrap standard error.
    pub bootstrap_se: Option<f64>,
    /// Test statistic $z = \hat{\theta} / \widehat{\mathrm{SE}}(\hat{\theta})$ against zero.
    pub z_stat: f64,
    /// Two-sided asymptotic normal $p$-value testing $H_0 : \theta = 0$.
    pub p_value: f64,
    /// Confidence interval (delta-method or bootstrap percentile).
    pub ci: ConfidenceInterval,
}

/// Complete EFC (2010) estimation, equilibrium, welfare-loss, and optimal-subsidy output.
#[derive(Debug, Clone)]
pub struct EfcResult {
    /// Total observations $N$ used in demand estimation.
    pub n_obs: usize,
    /// Enrolled observations $N_1$ used in average cost estimation.
    pub n_enrolled: usize,
    /// Whether 2SLS/IV estimation was used.
    pub used_iv: bool,
    /// Homoskedastic first-stage partial $F$-statistic for excluded instruments (when `used_iv == true`).
    pub first_stage_f: Option<f64>,
    /// Heteroskedasticity / cluster-robust Kleibergen-Paap / Wald first-stage $F$-statistic.
    pub first_stage_robust_f: Option<f64>,
    /// First-stage excluded-instruments $p$-value.
    pub first_stage_p_value: Option<f64>,
    /// Goodness-of-fit $R^2$ (or McFadden pseudo-$R^2$ for Logit/Probit) of the demand equation.
    pub demand_r2: f64,
    /// Goodness-of-fit $R^2$ of the average-cost equation on the enrolled sample.
    pub ac_r2: f64,
    /// Estimated parametric demand and cost curves.
    pub curves: EfcCurves,
    /// Stacked joint HC1 / cluster-robust covariance matrix $\widehat{\mathbf{V}}_{\hat{\theta}}$.
    pub joint_vcov: Matrix,
    /// Inferred selection regime (Adverse / Advantageous / Neutral) at equilibrium.
    pub selection_regime: SelectionRegime,
    /// Slope $AC'(p^{\text{eq}})$ with standard error (selection test statistic).
    pub ac_slope_at_eq: EstimateSummary,
    /// Optional randomization / permutation standard error of $AC'(p^{\text{eq}})$ under $H_0 : c \perp p \mid y = 1$.
    pub selection_permutation_se: Option<f64>,
    /// Optional exact finite-sample two-sided permutation $p$-value for $H_0 : AC'(p^{\text{eq}}) = 0$.
    pub selection_permutation_p_value: Option<f64>,
    /// Competitive equilibrium regime (Interior / FullCoverage / Unravelled).
    pub eq_regime: EquilibriumRegime,
    /// Socially efficient allocation regime (Interior / FullCoverage / Unravelled).
    pub eff_regime: EquilibriumRegime,
    /// Competitive equilibrium price $p^{\text{eq}}$.
    pub p_eq: EstimateSummary,
    /// Competitive equilibrium market share $Q^{\text{eq}} = D(p^{\text{eq}})$.
    pub q_eq: EstimateSummary,
    /// Socially efficient price $p^{\text{eff}}$.
    pub p_eff: EstimateSummary,
    /// Socially efficient market share $Q^{\text{eff}} = D(p^{\text{eff}})$.
    pub q_eff: EstimateSummary,
    /// Marginal cost evaluated at competitive equilibrium $MC(p^{\text{eq}})$.
    pub mc_at_eq: f64,
    /// Exact per-capita deadweight welfare loss $\Delta W \ge 0$.
    pub welfare_loss: EstimateSummary,
    /// Optimal per-enrollee subsidy $s^*$ (negative = optimal tax under advantageous selection).
    pub optimal_subsidy: EstimateSummary,
    /// Second-best subsidy when `mcpf > 0` (equals `optimal_subsidy.estimate` when `mcpf == 0`).
    pub second_best_subsidy: f64,
    /// Imperfect-competition equilibrium price $p^{\text{ic}}$ under `conduct_param` (equals `p_eq` when `conduct_param == 0`).
    pub p_imperfect_comp: f64,
    /// Imperfect-competition equilibrium share $Q^{\text{ic}}$.
    pub q_imperfect_comp: f64,
    /// Imperfect-competition deadweight welfare loss $\Delta W^{\text{ic}}$.
    pub welfare_loss_imperfect_comp: f64,
}

fn logistic(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// Cancellation-safe standard normal inverse Mills ratio $\lambda(\eta) = \phi(\eta) / \Phi(\eta) > 0$.
fn inv_mills_ratio(eta: f64) -> Result<f64> {
    if !eta.is_finite() {
        return Err(EinavselError::non_finite("efc::inv_mills_ratio"));
    }
    if eta >= -6.0 {
        let cdf = normal_cdf(eta)?;
        let pdf = normal_pdf(eta);
        if cdf > 1e-300 {
            return Ok(pdf / cdf);
        }
    }
    // Exact Laplace continued fraction for eta < -6 (z = -eta > 6):
    // Phi(-z) / phi(z) = 1 / (z + 1/(z + 2/(z + 3/(z + ...))))
    // => phi(z) / Phi(-z) = z + 1/(z + 2/(z + 3/(z + ...))).
    // 40 terms achieve < 1e-14 relative accuracy smoothly across eta = -6 and all deeper tails.
    let z = -eta;
    let mut cf = 0.0_f64;
    for k in (1..=40).rev() {
        cf = (k as f64) / (z + cf);
    }
    Ok(z + cf)
}

/// Numerically stable $\ln \Phi(\eta)$ avoiding underflow in deep negative tails.
fn log_normal_cdf(eta: f64) -> Result<f64> {
    if eta >= -6.0 {
        let c = normal_cdf(eta)?;
        if c > 0.0 {
            return Ok(c.ln());
        }
    }
    // ln Phi(-z) = ln phi(z) - ln(inv_mills_ratio(-z)).
    let log_phi = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * eta * eta;
    let imr = inv_mills_ratio(eta)?;
    Ok(log_phi - imr.ln())
}

/// Evaluate $D(p)$, $D'(p)$, $AC(p)$, $AC'(p)$, and $MC(p)$ from fitted [`EfcCurves`].
pub fn evaluate_curves(curves: &EfcCurves, price: f64) -> Result<(f64, f64, f64, f64, f64)> {
    if !price.is_finite() {
        return Err(EinavselError::non_finite("efc::evaluate_curves::price"));
    }

    let (d, d_prime, d_over_dprime) = match curves.demand_spec {
        DemandSpec::Linear => {
            let d = curves.demand_intercept + curves.demand_slope * price;
            let dp = curves.demand_slope;
            if dp.abs() <= 1e-15 {
                return Err(EinavselError::numerical(
                    "efc::evaluate_curves",
                    "zero linear demand derivative",
                ));
            }
            (d, dp, d / dp)
        }
        DemandSpec::Logit => {
            let eta = curves.demand_intercept + curves.demand_slope * price;
            let d = logistic(eta);
            let one_minus_d = logistic(-eta);
            let dp = curves.demand_slope * d * one_minus_d;
            if curves.demand_slope.abs() <= 1e-15 || one_minus_d <= 1e-15 {
                return Err(EinavselError::numerical(
                    "efc::evaluate_curves",
                    "degenerate logit demand derivative",
                ));
            }
            // Exact cancellation-free identity: D / D' = 1 / (beta_D * (1 - D)).
            let ratio = 1.0 / (curves.demand_slope * one_minus_d);
            (d, dp, ratio)
        }
        DemandSpec::Probit => {
            if curves.demand_slope.abs() <= 1e-15 {
                return Err(EinavselError::numerical(
                    "efc::evaluate_curves",
                    "zero probit demand slope",
                ));
            }
            let eta = curves.demand_intercept + curves.demand_slope * price;
            let d = normal_cdf(eta)?;
            let pdf = normal_pdf(eta);
            let dp = curves.demand_slope * pdf;
            let imr = inv_mills_ratio(eta)?;
            if imr <= 1e-15 || !imr.is_finite() {
                return Err(EinavselError::numerical(
                    "efc::evaluate_curves",
                    "degenerate probit Mills ratio",
                ));
            }
            // Exact tail-safe identity: D / D' = Phi(eta) / (beta_D * phi(eta)) = 1 / (beta_D * imr(eta)).
            let ratio = 1.0 / (curves.demand_slope * imr);
            (d, dp, ratio)
        }
        DemandSpec::Polynomial { degree } => {
            if curves.demand_params.len() <= degree || curves.price_scale <= 0.0 {
                return Err(EinavselError::invalid_param(
                    "demand_params",
                    "polynomial demand parameters do not match degree",
                ));
            }
            let u = (price - curves.price_mean) / curves.price_scale;
            let mut d = curves.demand_params[degree];
            let mut du = 0.0_f64;
            for r in (0..degree).rev() {
                du = du * u + d;
                d = d * u + curves.demand_params[r];
            }
            let dp = du / curves.price_scale;
            if dp.abs() <= 1e-15 {
                return Err(EinavselError::numerical(
                    "efc::evaluate_curves",
                    "zero polynomial demand derivative",
                ));
            }
            (d, dp, d / dp)
        }
    };

    let (ac, ac_prime) = match curves.cost_spec {
        AverageCostSpec::Linear => (
            curves.ac_intercept + curves.ac_slope * price + curves.admin_load,
            curves.ac_slope,
        ),
        AverageCostSpec::Exponential => {
            let claims = (curves.ac_intercept + curves.ac_slope * price).exp();
            if !claims.is_finite() {
                return Err(EinavselError::non_finite("efc::evaluate_curves::exp_ac"));
            }
            (claims + curves.admin_load, curves.ac_slope * claims)
        }
        AverageCostSpec::Polynomial { degree } => {
            if curves.ac_params.len() <= degree || curves.price_scale <= 0.0 {
                return Err(EinavselError::invalid_param(
                    "ac_params",
                    "polynomial AC parameters do not match degree",
                ));
            }
            let u = (price - curves.price_mean) / curves.price_scale;
            let mut val = curves.ac_params[degree];
            let mut du = 0.0_f64;
            for r in (0..degree).rev() {
                du = du * u + val;
                val = val * u + curves.ac_params[r];
            }
            (val + curves.admin_load, du / curves.price_scale)
        }
    };

    let mc = ac + d_over_dprime * ac_prime;
    if !mc.is_finite() {
        return Err(EinavselError::non_finite("efc::evaluate_curves::mc"));
    }

    Ok((d, d_prime, ac, ac_prime, mc))
}

/// Return tuple of [`solve_linear_efc_welfare`]:
/// `(p_eq, q_eq, p_eff, q_eff, welfare_loss, optimal_subsidy, selection_regime, eq_regime, eff_regime)`.
pub type LinearEfcWelfareSolution = (
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    SelectionRegime,
    EquilibriumRegime,
    EquilibriumRegime,
);

/// Compute exact equilibrium, socially efficient allocation, deadweight welfare loss, and
/// optimal subsidy directly from known linear EFC parameters $(\alpha_D, \beta_D, \alpha_C, \beta_C)$.
///
/// Returns `(p_eq, q_eq, p_eff, q_eff, welfare_loss, optimal_subsidy, selection_regime, eq_regime, eff_regime)`.
pub fn solve_linear_efc_welfare(
    alpha_d: f64,
    beta_d: f64,
    alpha_c: f64,
    beta_c: f64,
    admin_load: f64,
    conduct_param: f64,
) -> Result<LinearEfcWelfareSolution> {
    if !alpha_d.is_finite()
        || !beta_d.is_finite()
        || !alpha_c.is_finite()
        || !beta_c.is_finite()
        || !admin_load.is_finite()
        || !conduct_param.is_finite()
    {
        return Err(EinavselError::non_finite("efc::solve_linear_efc_welfare"));
    }
    if beta_d >= 0.0 {
        return Err(EinavselError::invalid_model(
            "efc::solve_linear_efc_welfare",
            format!("demand slope beta_d must be strictly negative, found {beta_d}"),
        ));
    }
    if admin_load < 0.0 {
        return Err(EinavselError::invalid_param(
            "admin_load",
            "admin_load must be >= 0",
        ));
    }
    if !(0.0..=1.0).contains(&conduct_param) {
        return Err(EinavselError::invalid_param(
            "conduct_param",
            "conduct_param must lie in [0, 1]",
        ));
    }

    let a_c = alpha_c + admin_load;
    let p_full = (1.0 - alpha_d) / beta_d;
    let p_choke = -alpha_d / beta_d;
    let ac_at = |p: f64| a_c + beta_c * p;
    let mc_at = |p: f64| (a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p;
    let p_of_q = |q: f64| (q - alpha_d) / beta_d;
    let mc_of_q = |q: f64| mc_at(p_of_q(q));

    // Exact social welfare W(q) = integral_0^q (P(u) - MC(u)) du.
    let welfare_at_q = |q: f64| -> f64 {
        let gap0 = p_of_q(0.0) - mc_of_q(0.0);
        let gapq = p_of_q(q) - mc_of_q(q);
        0.5 * q * (gap0 + gapq)
    };

    // 1. Equilibrium (perfect competition when conduct_param == 0, Mahoney & Weyl 2017 Eq. 5 when > 0).
    // Mahoney & Weyl (2017, REStat Eq. 5):
    //   p + s = (1 - theta) * AC(p) + theta * (MC(p) - D(p) / D'(p)).
    // For linear D(p) = alpha_d + beta_d p and AC(p) = a_c + beta_c p (with s = 0):
    //   (1 + theta)*(1 - beta_c) * p = a_c - theta*(1 - beta_c)*(alpha_d / beta_d).
    // Notice this smoothly interpolates from p_eq = a_c / (1 - beta_c) at theta = 0
    // to p_mon = 0.5 * (p_eq + p_choke) at theta = 1.
    let (p_eq, q_eq, eq_regime) = {
        let one_minus_bc = 1.0 - beta_c;
        let denom = (1.0 + conduct_param) * one_minus_bc;
        if one_minus_bc > 1e-12 && denom > 1e-12 {
            let p_cand = (a_c - conduct_param * one_minus_bc * (alpha_d / beta_d)) / denom;
            let q_cand = alpha_d + beta_d * p_cand;
            if q_cand > 0.0 && q_cand < 1.0 {
                (p_cand, q_cand, EquilibriumRegime::Interior)
            } else if q_cand >= 1.0 {
                let p_corner = if conduct_param == 0.0 {
                    ac_at(p_full)
                } else {
                    p_full
                };
                (p_corner, 1.0, EquilibriumRegime::FullCoverage)
            } else {
                (p_choke, 0.0, EquilibriumRegime::Unravelled)
            }
        } else {
            let rhs_full = (1.0 - conduct_param) * ac_at(p_full)
                + conduct_param * (mc_at(p_full) - 1.0 / beta_d);
            if rhs_full <= p_full {
                let p_corner = if conduct_param == 0.0 {
                    ac_at(p_full)
                } else {
                    p_full
                };
                (p_corner, 1.0, EquilibriumRegime::FullCoverage)
            } else {
                (p_choke, 0.0, EquilibriumRegime::Unravelled)
            }
        }
    };

    // 2. Socially efficient allocation maximizing W(q).
    let (p_eff, q_eff, eff_regime) = if 1.0 - 2.0 * beta_c > 1e-12 {
        let p_cand = (a_c + alpha_d * beta_c / beta_d) / (1.0 - 2.0 * beta_c);
        let q_cand = alpha_d + beta_d * p_cand;
        if q_cand >= 1.0 {
            (p_full, 1.0, EquilibriumRegime::FullCoverage)
        } else if q_cand <= 0.0 {
            (p_choke, 0.0, EquilibriumRegime::Unravelled)
        } else {
            (p_cand, q_cand, EquilibriumRegime::Interior)
        }
    } else if welfare_at_q(1.0) > 0.0 {
        (p_full, 1.0, EquilibriumRegime::FullCoverage)
    } else {
        (p_choke, 0.0, EquilibriumRegime::Unravelled)
    };

    // 3. Exact deadweight welfare loss (trapezoid in quantity space — exact for interior and corners).
    let welfare_loss = (welfare_at_q(q_eff) - welfare_at_q(q_eq)).max(0.0);

    // 4. Optimal per-enrollee subsidy implementing p_eff under conduct_param in [0, 1].
    let d_over_dp_eff = (alpha_d + beta_d * p_eff) / beta_d;
    let optimal_subsidy = (1.0 - conduct_param) * ac_at(p_eff)
        + conduct_param * (mc_at(p_eff) - d_over_dp_eff)
        - p_eff;

    // 5. Selection regime classification.
    let selection_regime = if beta_c > 1e-12 {
        SelectionRegime::Adverse
    } else if beta_c < -1e-12 {
        SelectionRegime::Advantageous
    } else {
        SelectionRegime::Neutral
    };

    Ok((
        p_eq,
        q_eq,
        p_eff,
        q_eff,
        welfare_loss,
        optimal_subsidy,
        selection_regime,
        eq_regime,
        eff_regime,
    ))
}

#[derive(Debug, Clone)]
struct CurveOutcomes {
    p_eq: f64,
    q_eq: f64,
    eq_regime: EquilibriumRegime,
    p_eff: f64,
    q_eff: f64,
    eff_regime: EquilibriumRegime,
    mc_at_eq: f64,
    ac_slope_at_eq: f64,
    welfare_loss: f64,
    optimal_subsidy: f64,
    second_best_subsidy: f64,
    p_imperfect_comp: f64,
    q_imperfect_comp: f64,
    welfare_loss_imperfect_comp: f64,
    selection_regime: SelectionRegime,
}

fn solve_curve_outcomes(curves: &EfcCurves, config: &EfcConfig) -> Result<CurveOutcomes> {
    // Fast exact closed-form path for Linear Demand + Linear Average Cost.
    if curves.demand_spec == DemandSpec::Linear && curves.cost_spec == AverageCostSpec::Linear {
        let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, sel_reg, eq_reg, eff_reg) =
            solve_linear_efc_welfare(
                curves.demand_intercept,
                curves.demand_slope,
                curves.ac_intercept,
                curves.ac_slope,
                curves.admin_load,
                0.0,
            )?;

        let mc_at_eq = (curves.ac_intercept
            + curves.admin_load
            + curves.demand_intercept * curves.ac_slope / curves.demand_slope)
            + 2.0 * curves.ac_slope * p_eq;

        let (p_ic, q_ic, dw_ic) = if config.conduct_param == 0.0 {
            (p_eq, q_eq, dw)
        } else {
            let (pic, qic, _, _, dwic, _, _, _, _) = solve_linear_efc_welfare(
                curves.demand_intercept,
                curves.demand_slope,
                curves.ac_intercept,
                curves.ac_slope,
                curves.admin_load,
                config.conduct_param,
            )?;
            (pic, qic, dwic)
        };

        let second_best_subsidy = if config.mcpf == 0.0 {
            s_opt
        } else {
            solve_second_best_subsidy_linear(curves, config.mcpf, s_opt)?
        };

        return Ok(CurveOutcomes {
            p_eq,
            q_eq,
            eq_regime: eq_reg,
            p_eff,
            q_eff,
            eff_regime: eff_reg,
            mc_at_eq,
            ac_slope_at_eq: curves.ac_slope,
            welfare_loss: dw,
            optimal_subsidy: s_opt,
            second_best_subsidy,
            p_imperfect_comp: p_ic,
            q_imperfect_comp: q_ic,
            welfare_loss_imperfect_comp: dw_ic,
            selection_regime: sel_reg,
        });
    }

    // General nonlinear path (Logit, Exponential AC, Polynomials).
    let (p_lo, p_hi) = find_demand_support(curves)?;
    let (_, d_prime_mid, _, _, _) = evaluate_curves(curves, 0.5 * (p_lo + p_hi))?;
    if d_prime_mid >= 0.0 {
        return Err(EinavselError::invalid_model(
            "efc::solve_curve_outcomes",
            format!("demand curve is not downward sloping at midpoint (D' = {d_prime_mid:.4e})"),
        ));
    }

    // 1. Competitive equilibrium: solve g_eq(p) = p - AC(p) = 0 on [p_lo, p_hi].
    let g_eq = |p: f64| -> Result<f64> {
        let (_, _, ac, _, _) = evaluate_curves(curves, p)?;
        Ok(p - ac)
    };
    let (p_eq, q_eq, eq_regime) = solve_equilibrium_on_grid(curves, g_eq, p_lo, p_hi, true)?;

    // 2. Socially efficient allocation: maximize W(p) = integral_p^{p_hi} (u - MC(u))(-D'(u)) du.
    let g_eff = |p: f64| -> Result<f64> {
        let (_, _, _, _, mc) = evaluate_curves(curves, p)?;
        Ok(p - mc)
    };
    let welfare_between = |p_a: f64, p_b: f64| -> Result<f64> {
        if (p_a - p_b).abs() <= 1e-14 {
            return Ok(0.0);
        }
        quad_gk15(
            |u| {
                let (_, dp, _, _, mc) = evaluate_curves(curves, u)?;
                Ok((u - mc) * (-dp))
            },
            p_a,
            p_b,
            1e-11,
            1e-11,
            14,
        )
    };

    let eff_roots = find_all_roots(&g_eff, p_lo, p_hi, 512)?;
    let mut best_p_eff = p_hi;
    let mut best_w = 0.0_f64;
    let mut best_eff_reg = EquilibriumRegime::Unravelled;

    let w_full = welfare_between(p_lo, p_hi)?;
    if w_full > best_w {
        best_w = w_full;
        best_p_eff = p_lo;
        best_eff_reg = EquilibriumRegime::FullCoverage;
    }
    for r in eff_roots {
        let wr = welfare_between(r, p_hi)?;
        if wr > best_w {
            best_w = wr;
            best_p_eff = r;
            best_eff_reg = EquilibriumRegime::Interior;
        }
    }
    let (q_eff_raw, _, ac_at_eff, _, _) = evaluate_curves(curves, best_p_eff)?;
    let q_eff = q_eff_raw.clamp(0.0, 1.0);
    let p_eff = best_p_eff;

    // At a FullCoverage corner, competitive break-even price is AC(p_lo) <= p_lo while the
    // marginal enrollee's WTP (and total welfare integration lower limit) is p_lo.
    let p_eq_welfare = if eq_regime == EquilibriumRegime::FullCoverage {
        p_lo
    } else {
        p_eq
    };
    let w_eq = welfare_between(p_eq_welfare, p_hi)?;
    let welfare_loss = (best_w - w_eq).max(0.0);

    let (_, _, _, ac_slope_at_eq, mc_at_eq) = evaluate_curves(curves, p_eq_welfare)?;
    let optimal_subsidy = ac_at_eff - p_eff;

    let selection_regime = if ac_slope_at_eq > 1e-12 {
        SelectionRegime::Adverse
    } else if ac_slope_at_eq < -1e-12 {
        SelectionRegime::Advantageous
    } else {
        SelectionRegime::Neutral
    };

    // Imperfect competition (Mahoney & Weyl 2017, REStat Eq. 5):
    // p = (1 - theta) * AC(p) + theta * (MC(p) - D(p) / D'(p)).
    let (p_ic, q_ic, dw_ic) = if config.conduct_param == 0.0 {
        (p_eq, q_eq, welfare_loss)
    } else {
        let theta = config.conduct_param;
        let g_ic = |p: f64| -> Result<f64> {
            let (d, dp, ac, _, mc) = evaluate_curves(curves, p)?;
            let rhs = (1.0 - theta) * ac + theta * (mc - d / dp);
            Ok(p - rhs)
        };
        let (pic, qic, ic_reg) = solve_equilibrium_on_grid(curves, g_ic, p_lo, p_hi, false)?;
        let p_ic_welfare = if ic_reg == EquilibriumRegime::FullCoverage {
            p_lo
        } else {
            pic
        };
        let w_ic = welfare_between(p_ic_welfare, p_hi)?;
        (pic, qic, (best_w - w_ic).max(0.0))
    };

    let second_best_subsidy = if config.mcpf == 0.0 {
        optimal_subsidy
    } else {
        solve_second_best_subsidy_general(curves, config.mcpf, optimal_subsidy, p_lo, p_hi)?
    };

    Ok(CurveOutcomes {
        p_eq,
        q_eq,
        eq_regime,
        p_eff,
        q_eff,
        eff_regime: best_eff_reg,
        mc_at_eq,
        ac_slope_at_eq,
        welfare_loss,
        optimal_subsidy,
        second_best_subsidy,
        p_imperfect_comp: p_ic,
        q_imperfect_comp: q_ic,
        welfare_loss_imperfect_comp: dw_ic,
        selection_regime,
    })
}

fn find_demand_support(curves: &EfcCurves) -> Result<(f64, f64)> {
    match curves.demand_spec {
        DemandSpec::Linear => {
            if curves.demand_slope >= 0.0 {
                return Err(EinavselError::invalid_model(
                    "efc::find_demand_support",
                    "linear demand slope must be negative",
                ));
            }
            let p_full = (1.0 - curves.demand_intercept) / curves.demand_slope;
            let p_choke = -curves.demand_intercept / curves.demand_slope;
            Ok((p_full, p_choke))
        }
        DemandSpec::Logit => {
            if curves.demand_slope >= 0.0 {
                return Err(EinavselError::invalid_model(
                    "efc::find_demand_support",
                    "logit demand slope must be negative",
                ));
            }
            // Support covering D(p) in [1e-5, 1 - 1e-5] (logit +/- 11.5129).
            let logit_hi = 11.5129;
            let p_lo = (logit_hi - curves.demand_intercept) / curves.demand_slope;
            let p_hi = (-logit_hi - curves.demand_intercept) / curves.demand_slope;
            Ok((p_lo.min(p_hi), p_lo.max(p_hi)))
        }
        DemandSpec::Probit => {
            if curves.demand_slope >= 0.0 {
                return Err(EinavselError::invalid_model(
                    "efc::find_demand_support",
                    "probit demand slope must be negative",
                ));
            }
            // Support covering D(p) in [1e-5, 1 - 1e-5] (z = +/- 4.264890793922825).
            let z_hi = 4.264_890_793_922_825;
            let p_lo = (z_hi - curves.demand_intercept) / curves.demand_slope;
            let p_hi = (-z_hi - curves.demand_intercept) / curves.demand_slope;
            Ok((p_lo.min(p_hi), p_lo.max(p_hi)))
        }
        DemandSpec::Polynomial { .. } => {
            // Search around price_mean +/- 6 * price_scale for D(p) = 1 and D(p) = 0 crossings.
            let span = 6.0 * curves.price_scale.max(1.0);
            let p_min_scan = curves.price_mean - span;
            let p_max_scan = curves.price_mean + span;
            let f_one = |p: f64| -> Result<f64> {
                let (d, _, _, _, _) = evaluate_curves(curves, p)?;
                Ok(d - 1.0)
            };
            let f_zero = |p: f64| -> Result<f64> {
                let (d, _, _, _, _) = evaluate_curves(curves, p)?;
                Ok(d)
            };
            let p_full = find_all_roots(&f_one, p_min_scan, p_max_scan, 512)?
                .into_iter()
                .min_by(|a, b| {
                    (a - curves.price_mean)
                        .abs()
                        .total_cmp(&(b - curves.price_mean).abs())
                })
                .unwrap_or(p_min_scan);
            let p_choke = find_all_roots(&f_zero, p_min_scan, p_max_scan, 512)?
                .into_iter()
                .filter(|&p| p > p_full)
                .min_by(|a, b| {
                    (a - curves.price_mean)
                        .abs()
                        .total_cmp(&(b - curves.price_mean).abs())
                })
                .unwrap_or(p_max_scan);
            if p_choke <= p_full {
                return Err(EinavselError::invalid_model(
                    "efc::find_demand_support",
                    "could not bracket valid downward-sloping polynomial demand support",
                ));
            }
            Ok((p_full, p_choke))
        }
    }
}

fn find_all_roots<F>(f: &F, a: f64, b: f64, grid: usize) -> Result<Vec<f64>>
where
    F: Fn(f64) -> Result<f64>,
{
    let mut roots = Vec::new();
    let step = (b - a) / (grid as f64);
    let mut x_prev = a;
    let mut f_prev = f(x_prev)?;
    for i in 1..=grid {
        let x_cur = if i == grid { b } else { a + (i as f64) * step };
        let f_cur = f(x_cur)?;
        if f_cur == 0.0 {
            roots.push(x_cur);
        } else if (f_prev < 0.0 && f_cur > 0.0) || (f_prev > 0.0 && f_cur < 0.0) {
            let r = brent_root(f, x_prev, x_cur, 1e-13, 200)?;
            roots.push(r);
        }
        x_prev = x_cur;
        f_prev = f_cur;
    }
    Ok(roots)
}

fn solve_equilibrium_on_grid<F>(
    curves: &EfcCurves,
    g: F,
    p_lo: f64,
    p_hi: f64,
    use_ac_corner_price: bool,
) -> Result<(f64, f64, EquilibriumRegime)>
where
    F: Fn(f64) -> Result<f64>,
{
    let roots = find_all_roots(&g, p_lo, p_hi, 512)?;
    // Prefer stable crossing with g'(p) > 0 (1 - AC'(p) > 0).
    let eps = 1e-6 * (p_hi - p_lo).max(1.0);
    for &r in &roots {
        let x_hi = (r + eps).min(p_hi);
        let x_lo = (r - eps).max(p_lo);
        let denom = x_hi - x_lo;
        if denom > 0.0 {
            let gp = (g(x_hi)? - g(x_lo)?) / denom;
            if gp > 0.0 {
                let (q, _, _, _, _) = evaluate_curves(curves, r)?;
                return Ok((r, q.clamp(0.0, 1.0), EquilibriumRegime::Interior));
            }
        }
    }
    if let Some(&r) = roots.first() {
        let (q, _, _, _, _) = evaluate_curves(curves, r)?;
        return Ok((r, q.clamp(0.0, 1.0), EquilibriumRegime::Interior));
    }

    if g(p_lo)? >= 0.0 {
        let (_, _, ac_lo, _, _) = evaluate_curves(curves, p_lo)?;
        let p_corner = if use_ac_corner_price { ac_lo } else { p_lo };
        Ok((p_corner, 1.0, EquilibriumRegime::FullCoverage))
    } else {
        Ok((p_hi, 0.0, EquilibriumRegime::Unravelled))
    }
}

fn solve_second_best_subsidy_linear(
    curves: &EfcCurves,
    mcpf: f64,
    s_first_best: f64,
) -> Result<f64> {
    let a_c = curves.ac_intercept + curves.admin_load;
    let beta_c = curves.ac_slope;
    let alpha_d = curves.demand_intercept;
    let beta_d = curves.demand_slope;
    let p_full = (1.0 - alpha_d) / beta_d;
    let p_choke = -alpha_d / beta_d;
    let p_of_q = |q: f64| (q - alpha_d) / beta_d;
    let mc_of_q = |q: f64| (a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p_of_q(q);
    let welfare_at_q = |q: f64| {
        let gap0 = p_of_q(0.0) - mc_of_q(0.0);
        let gapq = p_of_q(q) - mc_of_q(q);
        0.5 * q * (gap0 + gapq)
    };

    let neg_obj = |s: f64| -> Result<f64> {
        let p = if (1.0 - beta_c) > 1e-12 {
            ((a_c - s) / (1.0 - beta_c)).clamp(p_full, p_choke)
        } else if a_c + beta_c * p_full - s <= p_full {
            p_full
        } else {
            p_choke
        };
        let q = (alpha_d + beta_d * p).clamp(0.0, 1.0);
        let net_w = welfare_at_q(q) - mcpf * s * q;
        Ok(-net_w)
    };
    let span = s_first_best.abs().max(p_choke - p_full) * 2.0 + 1.0;
    let (s_star, _) = brent_minimize(
        neg_obj,
        s_first_best - span,
        s_first_best + span,
        1e-11,
        200,
    )?;
    Ok(s_star)
}

fn solve_second_best_subsidy_general(
    curves: &EfcCurves,
    mcpf: f64,
    s_first_best: f64,
    p_lo: f64,
    p_hi: f64,
) -> Result<f64> {
    let neg_obj = |s: f64| -> Result<f64> {
        let g = |p: f64| -> Result<f64> {
            let (_, _, ac, _, _) = evaluate_curves(curves, p)?;
            Ok(p - (ac - s))
        };
        let (p_s, q_s, _) = solve_equilibrium_on_grid(curves, g, p_lo, p_hi, false)?;
        let w = quad_gk15(
            |u| {
                let (_, dp, _, _, mc) = evaluate_curves(curves, u)?;
                Ok((u - mc) * (-dp))
            },
            p_s,
            p_hi,
            1e-9,
            1e-9,
            12,
        )?;
        Ok(-(w - mcpf * s * q_s))
    };
    let span = s_first_best.abs().max(p_hi - p_lo) * 1.5 + 1.0;
    let (s_star, _) = brent_minimize(neg_obj, s_first_best - span, s_first_best + span, 1e-9, 120)?;
    Ok(s_star)
}

/// Demean optional covariate matrix over `mean_indices` so evaluated curves sit at $\bar{\mathbf{x}}_{\text{ref}} = \mathbf{0}$.
fn demean_covariates_at(cov: &Option<Matrix>, mean_indices: &[usize]) -> Result<Option<Matrix>> {
    let Some(x) = cov else {
        return Ok(None);
    };
    let n = x.rows();
    let k = x.cols();
    if k == 0 {
        return Ok(None);
    }
    if mean_indices.is_empty() {
        return Err(EinavselError::insufficient_data(
            "efc::demean_covariates_at",
            1,
            0,
        ));
    }
    let mut out = Matrix::zeros(n, k)?;
    let mut ref_buf = Vec::with_capacity(mean_indices.len());
    for c in 0..k {
        ref_buf.clear();
        for &r in mean_indices {
            ref_buf.push(x.get(r, c)?);
        }
        let mean = neumaier_sum(&ref_buf) / (mean_indices.len() as f64);
        for r in 0..n {
            out.set(r, c, x.get(r, c)? - mean)?;
        }
    }
    Ok(Some(out))
}

/// Build structural design matrix `[1, price_basis..., covariates...]` over row indices.
fn build_design_matrix(
    prices: &[f64],
    indices: &[usize],
    poly_degree: usize,
    price_mean: f64,
    price_scale: f64,
    demeaned_cov: &Option<Matrix>,
) -> Result<Matrix> {
    let n = indices.len();
    let k_cov = demeaned_cov.as_ref().map_or(0, Matrix::cols);
    let cols = 1 + poly_degree + k_cov;
    let mut mat = Matrix::zeros(n, cols)?;

    for (row_out, &orig_idx) in indices.iter().enumerate() {
        mat.set(row_out, 0, 1.0)?;
        let u = (prices[orig_idx] - price_mean) / price_scale;
        let mut pow = u;
        for deg in 1..=poly_degree {
            mat.set(row_out, deg, pow)?;
            pow *= u;
        }
        if let Some(ref x) = demeaned_cov {
            for c in 0..k_cov {
                mat.set(row_out, 1 + poly_degree + c, x.get(orig_idx, c)?)?;
            }
        }
    }
    Ok(mat)
}

/// Build instrument matrix `[1, Z_excl, covariates...]` over row indices.
fn build_instrument_matrix(
    instruments: &Matrix,
    indices: &[usize],
    demeaned_cov: &Option<Matrix>,
) -> Result<Matrix> {
    let n = indices.len();
    let l_excl = instruments.cols();
    let k_cov = demeaned_cov.as_ref().map_or(0, Matrix::cols);
    let cols = 1 + l_excl + k_cov;
    let mut mat = Matrix::zeros(n, cols)?;
    for (row_out, &orig_idx) in indices.iter().enumerate() {
        mat.set(row_out, 0, 1.0)?;
        for j in 0..l_excl {
            mat.set(row_out, 1 + j, instruments.get(orig_idx, j)?)?;
        }
        if let Some(ref x) = demeaned_cov {
            for c in 0..k_cov {
                mat.set(row_out, 1 + l_excl + c, x.get(orig_idx, c)?)?;
            }
        }
    }
    Ok(mat)
}

struct RegressionFit {
    params: Vec<f64>,
    bread: Matrix,
    /// Matrix of per-row score vectors (n_obs x k_params) before scaling by bread.
    scores: Matrix,
    /// Goodness-of-fit R^2 (or McFadden pseudo-R^2 for binary MLE).
    r2: f64,
}

fn compute_linear_r2(y: &[f64], fitted: &[f64]) -> f64 {
    let n = y.len();
    if n < 2 {
        return 0.0;
    }
    let y_mean = neumaier_sum(y) / (n as f64);
    let n4 = n & !3;
    let (mut t0, mut t1, mut t2, mut t3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut r0, mut r1, mut r2, mut r3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut i = 0usize;
    while i < n4 {
        let dy0 = y[i] - y_mean;
        let dy1 = y[i + 1] - y_mean;
        let dy2 = y[i + 2] - y_mean;
        let dy3 = y[i + 3] - y_mean;
        t0 += dy0 * dy0;
        t1 += dy1 * dy1;
        t2 += dy2 * dy2;
        t3 += dy3 * dy3;

        let e0 = y[i] - fitted[i];
        let e1 = y[i + 1] - fitted[i + 1];
        let e2 = y[i + 2] - fitted[i + 2];
        let e3 = y[i + 3] - fitted[i + 3];
        r0 += e0 * e0;
        r1 += e1 * e1;
        r2 += e2 * e2;
        r3 += e3 * e3;
        i += 4;
    }
    let mut tss = (t0 + t1) + (t2 + t3);
    let mut rss = (r0 + r1) + (r2 + r3);
    while i < n {
        let dy = y[i] - y_mean;
        let e = y[i] - fitted[i];
        tss += dy * dy;
        rss += e * e;
        i += 1;
    }
    if tss <= 1e-30 {
        return 0.0;
    }
    (1.0 - rss / tss).clamp(-1.0, 1.0)
}

fn fit_ols_qr(w: &Matrix, y: &[f64]) -> Result<RegressionFit> {
    let n = w.rows();
    let k = w.cols();
    if n <= k {
        return Err(EinavselError::insufficient_data(
            "efc::fit_ols_qr",
            k + 1,
            n,
        ));
    }
    let qr: QrFactorization = w.qr()?;
    let params = qr.solve_least_squares(y)?;
    let bread = qr.xtx_inverse()?;
    let fitted = w.matvec(&params)?;
    let r2 = compute_linear_r2(y, &fitted);

    let mut scores = Matrix::zeros(n, k)?;
    let w_data = w.as_slice();
    let s_data = scores.as_mut_slice();
    for i in 0..n {
        let resid = y[i] - fitted[i];
        let w_row = &w_data[i * k..(i + 1) * k];
        let s_row = &mut s_data[i * k..(i + 1) * k];
        for j in 0..k {
            s_row[j] = w_row[j] * resid;
        }
    }

    Ok(RegressionFit {
        params,
        bread,
        scores,
        r2,
    })
}

fn fit_2sls_qr(w: &Matrix, z: &Matrix, y: &[f64]) -> Result<RegressionFit> {
    let n = w.rows();
    let k = w.cols();
    let l = z.cols();
    if l < k {
        return Err(EinavselError::invalid_param(
            "instruments",
            format!("underidentified 2SLS: {l} total instruments < {k} regressors"),
        ));
    }
    if n <= l {
        return Err(EinavselError::insufficient_data(
            "efc::fit_2sls_qr",
            l + 1,
            n,
        ));
    }
    // Step 1: thin QR of Z = Q_Z R_Z. Require full column rank so collinear instruments
    // never project W onto spurious directions in col(Z)^perp.
    let qr_z = z.qr()?;
    if qr_z.rank < l {
        return Err(EinavselError::singular(
            "efc::fit_2sls_qr",
            format!("rank-deficient instrument matrix: rank {} < {l}", qr_z.rank),
        ));
    }
    // Step 2: project W and y onto col(Z): M = Q_Z^T W (l x k), qz_t_y = Q_Z^T y (l).
    // Because Q_Z has orthonormal columns, factoring tiny l x k matrix M = Q_M R_M yields
    // the exact R factor, bread (W_hat^T W_hat)^{-1} = R_M^{-1} R_M^{-T}, and 2SLS estimate
    // without a second O(N k^2) QR pass (improving both speed and numerical accuracy).
    let qz_t_w = qr_z.q.transpose_matmul(w)?;
    let qz_t_y = qr_z.q.transpose_matvec(y)?;
    let qr_m = qz_t_w.qr()?;
    let params = qr_m.solve_least_squares(&qz_t_y)?;
    let bread = qr_m.xtx_inverse()?;

    // Step 3: materialize W_hat = Q_Z M for influence scores and evaluate structural residuals
    // using UNPROJECTED regressors W.
    let w_hat = qr_z.q.matmul(&qz_t_w)?;
    let fitted = w.matvec(&params)?;
    let r2 = compute_linear_r2(y, &fitted);
    let mut scores = Matrix::zeros(n, k)?;
    let wh_data = w_hat.as_slice();
    let s_data = scores.as_mut_slice();
    for i in 0..n {
        let resid = y[i] - fitted[i];
        let wh_row = &wh_data[i * k..(i + 1) * k];
        let s_row = &mut s_data[i * k..(i + 1) * k];
        for j in 0..k {
            s_row[j] = wh_row[j] * resid;
        }
    }

    Ok(RegressionFit {
        params,
        bread,
        scores,
        r2,
    })
}

/// Compute homoskedastic first-stage partial $F$, heteroskedasticity/cluster-robust first-stage
/// Wald $F$, and first-stage $p$-value for excluded instruments on endogenous price $p$.
fn compute_first_stage_diagnostics(
    prices: &[f64],
    instruments: &Matrix,
    demeaned_cov: &Option<Matrix>,
    cluster_ids: &Option<Vec<u64>>,
) -> Result<(f64, f64, f64)> {
    let n = prices.len();
    let indices: Vec<usize> = (0..n).collect();
    let z_full = build_instrument_matrix(instruments, &indices, demeaned_cov)?;
    let l_excl = instruments.cols();
    let k_cov = demeaned_cov.as_ref().map_or(0, Matrix::cols);
    let total_cols = z_full.cols();
    if n <= total_cols {
        return Err(EinavselError::insufficient_data(
            "efc::compute_first_stage_diagnostics",
            total_cols + 1,
            n,
        ));
    }

    // Unrestricted regression: p on [1, Z_excl, X].
    let qr_u = z_full.qr()?;
    let b_u = qr_u.solve_least_squares(prices)?;
    let bread_u = qr_u.xtx_inverse()?;
    let fit_u = z_full.matvec(&b_u)?;
    let mut rss_u = 0.0_f64;
    let mut rss_u_comp = 0.0_f64;
    for (&p, &pf) in prices.iter().zip(fit_u.iter()) {
        let sq = (p - pf) * (p - pf);
        let t = rss_u + sq;
        if rss_u.abs() >= sq.abs() {
            rss_u_comp += (rss_u - t) + sq;
        } else {
            rss_u_comp += (sq - t) + rss_u;
        }
        rss_u = t;
    }
    rss_u += rss_u_comp;

    // Restricted regression: p on [1, X].
    let mut z_res = Matrix::zeros(n, 1 + k_cov)?;
    for i in 0..n {
        z_res.set(i, 0, 1.0)?;
        if let Some(ref x) = demeaned_cov {
            for c in 0..k_cov {
                z_res.set(i, 1 + c, x.get(i, c)?)?;
            }
        }
    }
    let qr_r = z_res.qr()?;
    let b_r = qr_r.solve_least_squares(prices)?;
    let fit_r = z_res.matvec(&b_r)?;
    let mut rss_r = 0.0_f64;
    let mut rss_r_comp = 0.0_f64;
    for (&p, &pf) in prices.iter().zip(fit_r.iter()) {
        let sq = (p - pf) * (p - pf);
        let t = rss_r + sq;
        if rss_r.abs() >= sq.abs() {
            rss_r_comp += (rss_r - t) + sq;
        } else {
            rss_r_comp += (sq - t) + rss_r;
        }
        rss_r = t;
    }
    rss_r += rss_r_comp;

    let df_denom = (n - total_cols) as f64;
    let f_homosk = if rss_u <= 1e-30 {
        f64::INFINITY
    } else {
        (((rss_r - rss_u).max(0.0)) / (l_excl as f64)) / (rss_u / df_denom)
    };

    // Heteroskedasticity-robust (HC1) or cluster-robust Wald F on pi_excl = b_u[1..=l_excl].
    let mut meat = Matrix::zeros(total_cols, total_cols)?;
    let mut p_df_denom = df_denom;
    if let Some(ref cids) = cluster_ids {
        let mut c_map: HashMap<u64, Vec<f64>> = HashMap::new();
        for i in 0..n {
            let resid = prices[i] - fit_u[i];
            let entry = c_map
                .entry(cids[i])
                .or_insert_with(|| vec![0.0; total_cols]);
            for (j, slot) in entry.iter_mut().enumerate().take(total_cols) {
                *slot += z_full.get(i, j)? * resid;
            }
        }
        let g = c_map.len();
        if g < 2 {
            return Err(EinavselError::insufficient_data(
                "efc::compute_first_stage_diagnostics clusters",
                2,
                g,
            ));
        }
        p_df_denom = (g - 1) as f64;
        let scale = ((g as f64) / ((g - 1) as f64)) * (((n - 1) as f64) / df_denom);
        for psi in c_map.values() {
            for a in 0..total_cols {
                for b in a..total_cols {
                    let prev = meat.get(a, b)?;
                    meat.set(a, b, prev + scale * psi[a] * psi[b])?;
                }
            }
        }
    } else {
        let scale = (n as f64) / df_denom;
        for i in 0..n {
            let resid = prices[i] - fit_u[i];
            let r2_s = scale * resid * resid;
            for a in 0..total_cols {
                let za = z_full.get(i, a)?;
                for b in a..total_cols {
                    let prev = meat.get(a, b)?;
                    meat.set(a, b, prev + r2_s * za * z_full.get(i, b)?)?;
                }
            }
        }
    }
    for a in 0..total_cols {
        for b in (a + 1)..total_cols {
            let v = meat.get(a, b)?;
            meat.set(b, a, v)?;
        }
    }

    let v_u = bread_u.matmul(&meat)?.matmul(&bread_u)?;
    let mut v_excl = Matrix::zeros(l_excl, l_excl)?;
    let mut pi_excl = Vec::with_capacity(l_excl);
    for a in 0..l_excl {
        pi_excl.push(b_u[1 + a]);
        for b in 0..l_excl {
            v_excl.set(a, b, v_u.get(1 + a, 1 + b)?)?;
        }
    }
    let f_robust = if let Ok(lu_v) = v_excl.lu() {
        if let Ok(v_inv_pi) = lu_v.solve(&pi_excl) {
            let wald: f64 = pi_excl
                .iter()
                .zip(v_inv_pi.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            (wald.max(0.0)) / (l_excl as f64)
        } else {
            f_homosk
        }
    } else {
        f_homosk
    };

    let p_val = if !f_robust.is_finite() {
        0.0
    } else {
        f_sf(f_robust, l_excl as f64, p_df_denom)?
    };

    Ok((f_homosk, f_robust, p_val))
}

/// Fit binary logit via damped Newton-Raphson (IRLS) with reusable flat buffers
/// (zero allocations inside IRLS iterations), returning MLE params, inverse Fisher info,
/// and per-observation score matrix $x_i (y_i - \hat{p}_i)$.
fn fit_logit_mle(w: &Matrix, y: &[f64]) -> Result<RegressionFit> {
    let n = w.rows();
    let k = w.cols();
    if n <= k {
        return Err(EinavselError::insufficient_data(
            "efc::fit_logit_mle",
            k + 1,
            n,
        ));
    }

    let y_bar_raw = neumaier_sum(y) / (n as f64);
    let y_bar = y_bar_raw.clamp(1e-4, 1.0 - 1e-4);
    let mut beta = vec![0.0; k];
    beta[0] = (y_bar / (1.0 - y_bar)).ln();

    let w_data = w.as_slice();
    let mut eta = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; k];
    let mut info_buf = vec![0.0_f64; k * k];
    let mut lu_buf = vec![0.0_f64; k * k];
    let mut pivot_buf = vec![0usize; k];
    let mut step = vec![0.0_f64; k];
    let mut cand = vec![0.0_f64; k];

    let eval_ll = |b: &[f64], eta_buf: &mut [f64]| -> Result<f64> {
        w.matvec_into(b, eta_buf)?;
        let mut ll = 0.0_f64;
        for i in 0..n {
            let e = eta_buf[i];
            let softplus = e.max(0.0) + (-e.abs()).exp().ln_1p();
            ll += y[i] * e - softplus;
        }
        Ok(ll)
    };

    let mut cur_ll = eval_ll(&beta, &mut eta)?;
    let mut converged = false;

    for _iter in 0..80 {
        grad.fill(0.0);
        info_buf.fill(0.0);

        for i in 0..n {
            let p = logistic(eta[i]);
            let resid = y[i] - p;
            let wt = (p * (1.0 - p)).max(1e-12);
            let w_row = &w_data[i * k..(i + 1) * k];
            for c in 0..k {
                let wic = w_row[c];
                grad[c] += wic * resid;
                let wt_wic = wt * wic;
                for d in c..k {
                    info_buf[c * k + d] += wt_wic * w_row[d];
                }
            }
        }
        for c in 0..k {
            for d in (c + 1)..k {
                info_buf[d * k + c] = info_buf[c * k + d];
            }
        }

        lu_solve_in_place_no_alloc(k, &info_buf, &grad, &mut lu_buf, &mut pivot_buf, &mut step)?;
        let step_norm = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let grad_norm = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            for c in 0..k {
                cand[c] = beta[c] + alpha * step[c];
            }
            let cand_ll = eval_ll(&cand, &mut eta)?;
            if cand_ll.is_finite() && cand_ll >= cur_ll - 1e-12 * (1.0 + cur_ll.abs()) {
                beta.copy_from_slice(&cand);
                cur_ll = cand_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            w.matvec_into(&beta, &mut eta)?;
            if grad_norm <= 1e-6 * (1.0 + cur_ll.abs().sqrt()) {
                converged = true;
            }
            break;
        }
        if step_norm <= 1e-11 {
            converged = true;
            break;
        }
    }

    if !converged {
        let last_grad = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        return Err(EinavselError::ConvergenceFailure {
            solver: String::from("efc::fit_logit_mle"),
            iterations: 80,
            residual: last_grad,
        });
    }

    w.matvec_into(&beta, &mut eta)?;
    info_buf.fill(0.0);
    let mut scores = Matrix::zeros(n, k)?;
    let s_data = scores.as_mut_slice();
    for i in 0..n {
        let p = logistic(eta[i]);
        let resid = y[i] - p;
        let wt = (p * (1.0 - p)).max(1e-12);
        let w_row = &w_data[i * k..(i + 1) * k];
        let s_row = &mut s_data[i * k..(i + 1) * k];
        for c in 0..k {
            let wic = w_row[c];
            s_row[c] = wic * resid;
            let wt_wic = wt * wic;
            for d in c..k {
                info_buf[c * k + d] += wt_wic * w_row[d];
            }
        }
    }
    for c in 0..k {
        for d in (c + 1)..k {
            info_buf[d * k + c] = info_buf[c * k + d];
        }
    }
    let bread = Matrix::from_vec(k, k, info_buf)?.inverse()?;
    let y_null = y_bar_raw.clamp(1e-15, 1.0 - 1e-15);
    let null_ll = (n as f64) * (y_null * y_null.ln() + (1.0 - y_null) * (1.0 - y_null).ln());
    let r2 = if null_ll.abs() > 1e-30 {
        (1.0 - cur_ll / null_ll).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(RegressionFit {
        params: beta,
        bread,
        scores,
        r2,
    })
}

/// Fit binary probit via damped Fisher-scoring MLE with reusable flat buffers
/// and tail-safe inverse Mills ratios.
fn fit_probit_mle(w: &Matrix, y: &[f64]) -> Result<RegressionFit> {
    let n = w.rows();
    let k = w.cols();
    if n <= k {
        return Err(EinavselError::insufficient_data(
            "efc::fit_probit_mle",
            k + 1,
            n,
        ));
    }

    let y_bar_raw = neumaier_sum(y) / (n as f64);
    let y_bar = y_bar_raw.clamp(1e-4, 1.0 - 1e-4);
    let mut beta = vec![0.0; k];
    beta[0] = normal_inv_cdf(y_bar)?;

    let w_data = w.as_slice();
    let mut eta = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; k];
    let mut info_buf = vec![0.0_f64; k * k];
    let mut lu_buf = vec![0.0_f64; k * k];
    let mut pivot_buf = vec![0usize; k];
    let mut step = vec![0.0_f64; k];
    let mut cand = vec![0.0_f64; k];

    let eval_ll = |b: &[f64], eta_buf: &mut [f64]| -> Result<f64> {
        w.matvec_into(b, eta_buf)?;
        let mut ll = 0.0_f64;
        for i in 0..n {
            if y[i] >= 0.5 {
                ll += log_normal_cdf(eta_buf[i])?;
            } else {
                ll += log_normal_cdf(-eta_buf[i])?;
            }
        }
        Ok(ll)
    };

    let mut cur_ll = eval_ll(&beta, &mut eta)?;
    let mut converged = false;

    for _iter in 0..80 {
        grad.fill(0.0);
        info_buf.fill(0.0);

        for i in 0..n {
            let imr_pos = inv_mills_ratio(eta[i])?;
            let imr_neg = inv_mills_ratio(-eta[i])?;
            let score_r = if y[i] >= 0.5 { imr_pos } else { -imr_neg };
            let wt = (imr_pos * imr_neg).max(1e-12);
            let w_row = &w_data[i * k..(i + 1) * k];
            for c in 0..k {
                let wic = w_row[c];
                grad[c] += wic * score_r;
                let wt_wic = wt * wic;
                for d in c..k {
                    info_buf[c * k + d] += wt_wic * w_row[d];
                }
            }
        }
        for c in 0..k {
            for d in (c + 1)..k {
                info_buf[d * k + c] = info_buf[c * k + d];
            }
        }

        lu_solve_in_place_no_alloc(k, &info_buf, &grad, &mut lu_buf, &mut pivot_buf, &mut step)?;
        let step_norm = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let grad_norm = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            for c in 0..k {
                cand[c] = beta[c] + alpha * step[c];
            }
            let cand_ll = eval_ll(&cand, &mut eta)?;
            if cand_ll.is_finite() && cand_ll >= cur_ll - 1e-12 * (1.0 + cur_ll.abs()) {
                beta.copy_from_slice(&cand);
                cur_ll = cand_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            w.matvec_into(&beta, &mut eta)?;
            if grad_norm <= 1e-6 * (1.0 + cur_ll.abs().sqrt()) {
                converged = true;
            }
            break;
        }
        if step_norm <= 1e-11 {
            converged = true;
            break;
        }
    }

    if !converged {
        let last_grad = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        return Err(EinavselError::ConvergenceFailure {
            solver: String::from("efc::fit_probit_mle"),
            iterations: 80,
            residual: last_grad,
        });
    }

    w.matvec_into(&beta, &mut eta)?;
    info_buf.fill(0.0);
    let mut scores = Matrix::zeros(n, k)?;
    let s_data = scores.as_mut_slice();
    for i in 0..n {
        let imr_pos = inv_mills_ratio(eta[i])?;
        let imr_neg = inv_mills_ratio(-eta[i])?;
        // Exact observed negative Hessian weight -d^2 l_i / d eta_i^2 for Huber-White QMLE sandwich:
        // lambda(eta) * (lambda(eta) + eta) when y_i == 1, lambda(-eta) * (lambda(-eta) - eta) when y_i == 0.
        let (score_r, wt) = if y[i] >= 0.5 {
            (imr_pos, (imr_pos * (imr_pos + eta[i])).max(1e-12))
        } else {
            (-imr_neg, (imr_neg * (imr_neg - eta[i])).max(1e-12))
        };
        let w_row = &w_data[i * k..(i + 1) * k];
        let s_row = &mut s_data[i * k..(i + 1) * k];
        for c in 0..k {
            let wic = w_row[c];
            s_row[c] = wic * score_r;
            let wt_wic = wt * wic;
            for d in c..k {
                info_buf[c * k + d] += wt_wic * w_row[d];
            }
        }
    }
    for c in 0..k {
        for d in (c + 1)..k {
            info_buf[d * k + c] = info_buf[c * k + d];
        }
    }
    let bread = Matrix::from_vec(k, k, info_buf)?.inverse()?;
    let y_null = y_bar_raw.clamp(1e-15, 1.0 - 1e-15);
    let null_ll = (n as f64) * (y_null * y_null.ln() + (1.0 - y_null) * (1.0 - y_null).ln());
    let r2 = if null_ll.abs() > 1e-30 {
        (1.0 - cur_ll / null_ll).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(RegressionFit {
        params: beta,
        bread,
        scores,
        r2,
    })
}

/// Fit exponential average cost $AC(p) = \exp(w^\top \theta)$ via Poisson QMLE (exact log-link
/// IRLS with reusable flat buffers, handles zero claims cleanly without log-smearing bias).
fn fit_exponential_ac_qmle(w: &Matrix, costs: &[f64]) -> Result<RegressionFit> {
    let n = w.rows();
    let k = w.cols();
    if n <= k {
        return Err(EinavselError::insufficient_data(
            "efc::fit_exponential_ac_qmle",
            k + 1,
            n,
        ));
    }
    if costs.iter().any(|&c| c < 0.0) {
        return Err(EinavselError::invalid_param(
            "cost",
            "exponential average cost specification requires non-negative insurer costs",
        ));
    }
    let c_mean = (neumaier_sum(costs) / (n as f64)).max(1e-6);
    let mut beta = vec![0.0; k];
    beta[0] = c_mean.ln();

    let w_data = w.as_slice();
    let mut eta = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; k];
    let mut info_buf = vec![0.0_f64; k * k];
    let mut lu_buf = vec![0.0_f64; k * k];
    let mut pivot_buf = vec![0usize; k];
    let mut step = vec![0.0_f64; k];
    let mut cand = vec![0.0_f64; k];

    let eval_obj = |b: &[f64], eta_buf: &mut [f64]| -> Result<f64> {
        w.matvec_into(b, eta_buf)?;
        let mut val = 0.0_f64;
        for i in 0..n {
            let e = eta_buf[i].clamp(-50.0, 50.0);
            val += costs[i] * e - e.exp();
        }
        Ok(val)
    };

    let mut cur_obj = eval_obj(&beta, &mut eta)?;
    let mut converged = false;
    for _iter in 0..80 {
        grad.fill(0.0);
        info_buf.fill(0.0);
        for i in 0..n {
            let mu = eta[i].clamp(-50.0, 50.0).exp();
            let resid = costs[i] - mu;
            let w_row = &w_data[i * k..(i + 1) * k];
            for c in 0..k {
                let wic = w_row[c];
                grad[c] += wic * resid;
                let mu_wic = mu * wic;
                for d in c..k {
                    info_buf[c * k + d] += mu_wic * w_row[d];
                }
            }
        }
        for c in 0..k {
            for d in (c + 1)..k {
                info_buf[d * k + c] = info_buf[c * k + d];
            }
        }

        lu_solve_in_place_no_alloc(k, &info_buf, &grad, &mut lu_buf, &mut pivot_buf, &mut step)?;
        let step_norm = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let grad_norm = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            for c in 0..k {
                cand[c] = beta[c] + alpha * step[c];
            }
            let cand_obj = eval_obj(&cand, &mut eta)?;
            if cand_obj.is_finite() && cand_obj >= cur_obj - 1e-10 * (1.0 + cur_obj.abs()) {
                beta.copy_from_slice(&cand);
                cur_obj = cand_obj;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            w.matvec_into(&beta, &mut eta)?;
            if grad_norm <= 1e-4 * (1.0 + cur_obj.abs()) {
                converged = true;
            }
            break;
        }
        if step_norm <= 1e-11 {
            converged = true;
            break;
        }
    }

    if !converged {
        let last_grad = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        return Err(EinavselError::ConvergenceFailure {
            solver: String::from("efc::fit_exponential_ac_qmle"),
            iterations: 80,
            residual: last_grad,
        });
    }

    w.matvec_into(&beta, &mut eta)?;
    info_buf.fill(0.0);
    let mut scores = Matrix::zeros(n, k)?;
    let s_data = scores.as_mut_slice();
    for i in 0..n {
        let mu = eta[i].clamp(-50.0, 50.0).exp();
        let resid = costs[i] - mu;
        let w_row = &w_data[i * k..(i + 1) * k];
        let s_row = &mut s_data[i * k..(i + 1) * k];
        for c in 0..k {
            let wic = w_row[c];
            s_row[c] = wic * resid;
            let mu_wic = mu * wic;
            for d in c..k {
                info_buf[c * k + d] += mu_wic * w_row[d];
            }
        }
    }
    for c in 0..k {
        for d in (c + 1)..k {
            info_buf[d * k + c] = info_buf[c * k + d];
        }
    }
    let bread = Matrix::from_vec(k, k, info_buf)?.inverse()?;
    for e in &mut eta {
        *e = e.clamp(-50.0, 50.0).exp();
    }
    let r2 = compute_linear_r2(costs, &eta);

    Ok(RegressionFit {
        params: beta,
        bread,
        scores,
        r2,
    })
}

struct EfcCoreFit {
    curves: EfcCurves,
    joint_vcov: Matrix,
    outcomes: CurveOutcomes,
    used_iv: bool,
    first_stage_f: Option<f64>,
    first_stage_robust_f: Option<f64>,
    first_stage_p_value: Option<f64>,
    demand_r2: f64,
    ac_r2: f64,
}

/// Core point estimation (returns fitted curves, joint stacked sandwich vcov, outcomes, and IV/fit diagnostics).
fn fit_efc_core(data: &EfcDataset, config: &EfcConfig) -> Result<EfcCoreFit> {
    let (n, n_enrolled) = data.validate()?;

    let all_idx: Vec<usize> = (0..n).collect();
    let enrolled_idx: Vec<usize> = (0..n).filter(|&i| data.enrolled[i] == 1.0).collect();
    let enrolled_costs: Vec<f64> = enrolled_idx
        .iter()
        .map(|&i| data.cost[i].unwrap_or(0.0))
        .collect();

    let demeaned_cov_d = demean_covariates_at(&data.covariates, &all_idx)?;
    let demeaned_cov_c = match config.covariate_centering {
        CovariateCentering::PopulationMean => demeaned_cov_d.clone(),
        CovariateCentering::EnrolledMean => demean_covariates_at(&data.covariates, &enrolled_idx)?,
    };

    // Price centering/scaling only for polynomial specs (0.0 / 1.0 for uncentered linear/logit/probit/exp).
    let needs_scaling = matches!(config.demand_spec, DemandSpec::Polynomial { .. })
        || matches!(config.cost_spec, AverageCostSpec::Polynomial { .. });
    let (price_mean, price_scale) = if needs_scaling {
        let mut wf = Welford::new();
        for &p in &data.price {
            wf.push(p)?;
        }
        let mean = wf.mean()?;
        let sd = wf.sample_std()?;
        if sd <= 1e-15 {
            return Err(EinavselError::invalid_param(
                "price",
                "zero price variation across observations",
            ));
        }
        (mean, sd)
    } else {
        (0.0, 1.0)
    };

    let d_poly_deg = match config.demand_spec {
        DemandSpec::Linear | DemandSpec::Logit | DemandSpec::Probit => 1,
        DemandSpec::Polynomial { degree } => degree,
    };
    let c_poly_deg = match config.cost_spec {
        AverageCostSpec::Linear | AverageCostSpec::Exponential => 1,
        AverageCostSpec::Polynomial { degree } => degree,
    };

    let w_d = build_design_matrix(
        &data.price,
        &all_idx,
        d_poly_deg,
        price_mean,
        price_scale,
        &demeaned_cov_d,
    )?;
    let w_c = build_design_matrix(
        &data.price,
        &enrolled_idx,
        c_poly_deg,
        price_mean,
        price_scale,
        &demeaned_cov_c,
    )?;

    let used_iv = data.instruments.is_some();
    let (first_stage_f, first_stage_robust_f, first_stage_p_value) = if let Some(ref z) =
        data.instruments
    {
        let (f_h, f_r, pv) =
            compute_first_stage_diagnostics(&data.price, z, &demeaned_cov_d, &data.cluster_ids)?;
        (Some(f_h), Some(f_r), Some(pv))
    } else {
        (None, None, None)
    };

    let fit_d = match (config.demand_spec, &data.instruments) {
        (DemandSpec::Linear | DemandSpec::Polynomial { .. }, None) => {
            fit_ols_qr(&w_d, &data.enrolled)?
        }
        (DemandSpec::Linear | DemandSpec::Polynomial { .. }, Some(z)) => {
            let z_d = build_instrument_matrix(z, &all_idx, &demeaned_cov_d)?;
            fit_2sls_qr(&w_d, &z_d, &data.enrolled)?
        }
        (DemandSpec::Logit, None) => fit_logit_mle(&w_d, &data.enrolled)?,
        (DemandSpec::Probit, None) => fit_probit_mle(&w_d, &data.enrolled)?,
        (DemandSpec::Logit | DemandSpec::Probit, Some(_)) => {
            return Err(EinavselError::invalid_param(
                "demand_spec",
                "2SLS/IV is supported for Linear and Polynomial demand specifications",
            ));
        }
    };

    let fit_c = match (config.cost_spec, &data.instruments) {
        (AverageCostSpec::Linear | AverageCostSpec::Polynomial { .. }, None) => {
            fit_ols_qr(&w_c, &enrolled_costs)?
        }
        (AverageCostSpec::Linear | AverageCostSpec::Polynomial { .. }, Some(z)) => {
            let z_c = build_instrument_matrix(z, &enrolled_idx, &demeaned_cov_c)?;
            fit_2sls_qr(&w_c, &z_c, &enrolled_costs)?
        }
        (AverageCostSpec::Exponential, None) => fit_exponential_ac_qmle(&w_c, &enrolled_costs)?,
        (AverageCostSpec::Exponential, Some(z)) => {
            if enrolled_costs.iter().any(|&c| c <= 0.0) {
                return Err(EinavselError::invalid_param(
                    "cost",
                    "IV exponential AC requires strictly positive enrolled costs",
                ));
            }
            let log_costs: Vec<f64> = enrolled_costs.iter().map(|&c| c.ln()).collect();
            let z_c = build_instrument_matrix(z, &enrolled_idx, &demeaned_cov_c)?;
            fit_2sls_qr(&w_c, &z_c, &log_costs)?
        }
    };

    let demand_slope = fit_d.params[1] / price_scale;
    let demand_intercept = if matches!(config.demand_spec, DemandSpec::Polynomial { .. }) {
        fit_d.params[0]
    } else {
        fit_d.params[0] - demand_slope * price_mean
    };
    let ac_slope = fit_c.params[1] / price_scale;
    let ac_intercept = if matches!(config.cost_spec, AverageCostSpec::Polynomial { .. }) {
        fit_c.params[0]
    } else {
        fit_c.params[0] - ac_slope * price_mean
    };

    let curves = EfcCurves {
        demand_intercept,
        demand_slope,
        demand_params: fit_d.params.clone(),
        ac_intercept,
        ac_slope,
        ac_params: fit_c.params.clone(),
        price_mean,
        price_scale,
        demand_spec: config.demand_spec,
        cost_spec: config.cost_spec,
        admin_load: config.admin_load,
    };

    // Stacked joint HC1 or cluster-robust sandwich covariance.
    let k_d = fit_d.params.len();
    let k_c = fit_c.params.len();
    let k_tot = k_d + k_c;

    // Map enrolled row index to its position in fit_c.scores.
    let mut enrolled_pos = vec![None; n];
    for (pos, &orig_idx) in enrolled_idx.iter().enumerate() {
        enrolled_pos[orig_idx] = Some(pos);
    }

    let c_d_scale = ((n as f64) / ((n - k_d) as f64)).sqrt();
    let c_c_scale = ((n_enrolled as f64) / ((n_enrolled - k_c) as f64)).sqrt();

    let mut meat = Matrix::zeros(k_tot, k_tot)?;
    let sd_slice = fit_d.scores.as_slice();
    let sc_slice = fit_c.scores.as_slice();
    let meat_data = meat.as_mut_slice();
    if let Some(ref cids) = data.cluster_ids {
        let mut cluster_sums: HashMap<u64, Vec<f64>> = HashMap::new();
        for i in 0..n {
            let entry = cluster_sums
                .entry(cids[i])
                .or_insert_with(|| vec![0.0; k_tot]);
            let sd_row = &sd_slice[i * k_d..(i + 1) * k_d];
            for j in 0..k_d {
                entry[j] += sd_row[j];
            }
            if let Some(ep) = enrolled_pos[i] {
                let sc_row = &sc_slice[ep * k_c..(ep + 1) * k_c];
                for j in 0..k_c {
                    entry[k_d + j] += sc_row[j];
                }
            }
        }
        let g = cluster_sums.len();
        if g < 2 {
            return Err(EinavselError::insufficient_data(
                "EfcDataset clusters",
                2,
                g,
            ));
        }
        let g_factor_d = ((g as f64) / ((g - 1) as f64)) * (((n - 1) as f64) / ((n - k_d) as f64));
        let g_factor_c = ((g as f64) / ((g - 1) as f64))
            * (((n_enrolled - 1) as f64) / ((n_enrolled - k_c) as f64));
        let scale_d = g_factor_d.sqrt();
        let scale_c = g_factor_c.sqrt();

        for psi in cluster_sums.values() {
            for a in 0..k_tot {
                let sa = psi[a] * if a < k_d { scale_d } else { scale_c };
                for b in a..k_tot {
                    let sb = psi[b] * if b < k_d { scale_d } else { scale_c };
                    meat_data[a * k_tot + b] += sa * sb;
                }
            }
        }
    } else {
        let mut psi = vec![0.0; k_tot];
        for (i, &enr_pos) in enrolled_pos.iter().enumerate() {
            let sd_row = &sd_slice[i * k_d..(i + 1) * k_d];
            for j in 0..k_d {
                psi[j] = c_d_scale * sd_row[j];
            }
            if let Some(ep) = enr_pos {
                let sc_row = &sc_slice[ep * k_c..(ep + 1) * k_c];
                for j in 0..k_c {
                    psi[k_d + j] = c_c_scale * sc_row[j];
                }
            } else {
                psi[k_d..k_tot].fill(0.0);
            }
            for a in 0..k_tot {
                let pa = psi[a];
                if pa == 0.0 {
                    continue;
                }
                for b in a..k_tot {
                    meat_data[a * k_tot + b] += pa * psi[b];
                }
            }
        }
    }
    for a in 0..k_tot {
        for b in (a + 1)..k_tot {
            meat_data[b * k_tot + a] = meat_data[a * k_tot + b];
        }
    }

    // Block-diagonal bread B = diag(B_D, B_C).
    let mut bread = Matrix::zeros(k_tot, k_tot)?;
    for a in 0..k_d {
        for b in 0..k_d {
            bread.set(a, b, fit_d.bread.get(a, b)?)?;
        }
    }
    for a in 0..k_c {
        for b in 0..k_c {
            bread.set(k_d + a, k_d + b, fit_c.bread.get(a, b)?)?;
        }
    }

    let bm = bread.matmul(&meat)?;
    let mut joint_vcov = bm.matmul(&bread)?;
    // Enforce exact symmetry.
    for a in 0..k_tot {
        for b in (a + 1)..k_tot {
            let avg = 0.5 * (joint_vcov.get(a, b)? + joint_vcov.get(b, a)?);
            joint_vcov.set(a, b, avg)?;
            joint_vcov.set(b, a, avg)?;
        }
    }

    let outcomes = solve_curve_outcomes(&curves, config)?;
    Ok(EfcCoreFit {
        curves,
        joint_vcov,
        outcomes,
        used_iv,
        first_stage_f,
        first_stage_robust_f,
        first_stage_p_value,
        demand_r2: fit_d.r2,
        ac_r2: fit_c.r2,
    })
}

fn delta_se_for_grad(grad: &[f64], vcov: &Matrix) -> Result<f64> {
    let vg = vcov.matvec(grad)?;
    let var = dot_unrolled4_raw(grad, &vg);
    Ok(var.max(0.0).sqrt())
}

fn curves_from_joint_theta(base: &EfcCurves, theta: &[f64]) -> EfcCurves {
    let k_d = base.demand_params.len();
    let d_params = theta[..k_d].to_vec();
    let c_params = theta[k_d..].to_vec();
    let demand_slope = d_params[1] / base.price_scale;
    let demand_intercept = if matches!(base.demand_spec, DemandSpec::Polynomial { .. }) {
        d_params[0]
    } else {
        d_params[0] - demand_slope * base.price_mean
    };
    let ac_slope = c_params[1] / base.price_scale;
    let ac_intercept = if matches!(base.cost_spec, AverageCostSpec::Polynomial { .. }) {
        c_params[0]
    } else {
        c_params[0] - ac_slope * base.price_mean
    };
    EfcCurves {
        demand_intercept,
        demand_slope,
        demand_params: d_params,
        ac_intercept,
        ac_slope,
        ac_params: c_params,
        price_mean: base.price_mean,
        price_scale: base.price_scale,
        demand_spec: base.demand_spec,
        cost_spec: base.cost_spec,
        admin_load: base.admin_load,
    }
}

/// Compute delta-method SEs for the 7 headline EFC scalars:
/// `[ac_slope_at_eq, p_eq, q_eq, p_eff, q_eff, welfare_loss, optimal_subsidy]`.
fn compute_delta_ses(
    curves: &EfcCurves,
    vcov: &Matrix,
    outcomes: &CurveOutcomes,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let k_d = curves.demand_params.len();
    let k_c = curves.ac_params.len();
    let k_tot = k_d + k_c;

    // Exact analytic gradients for Linear-Linear interior equilibrium and interior efficiency.
    if curves.demand_spec == DemandSpec::Linear
        && curves.cost_spec == AverageCostSpec::Linear
        && outcomes.eq_regime == EquilibriumRegime::Interior
        && outcomes.eff_regime == EquilibriumRegime::Interior
    {
        let ad = curves.demand_intercept;
        let bd = curves.demand_slope;
        let ac = curves.ac_intercept + curves.admin_load;
        let bc = curves.ac_slope;
        let p_eq = outcomes.p_eq;
        let p_eff = outcomes.p_eff;

        let mut g_ac_slope = vec![0.0; k_tot];
        g_ac_slope[k_d + 1] = 1.0;

        // p_eq = ac / (1 - bc).
        let mut g_p_eq = vec![0.0; k_tot];
        g_p_eq[k_d] = 1.0 / (1.0 - bc);
        g_p_eq[k_d + 1] = ac / ((1.0 - bc) * (1.0 - bc));

        // q_eq = ad + bd * p_eq.
        let mut g_q_eq = vec![0.0; k_tot];
        g_q_eq[0] = 1.0;
        g_q_eq[1] = p_eq;
        g_q_eq[k_d] = bd * g_p_eq[k_d];
        g_q_eq[k_d + 1] = bd * g_p_eq[k_d + 1];

        // p_eff = (ac + ad * bc / bd) / (1 - 2 * bc).
        let denom_eff = 1.0 - 2.0 * bc;
        let mut g_p_eff = vec![0.0; k_tot];
        g_p_eff[0] = (bc / bd) / denom_eff;
        g_p_eff[1] = (-ad * bc / (bd * bd)) / denom_eff;
        g_p_eff[k_d] = 1.0 / denom_eff;
        g_p_eff[k_d + 1] = (ad / bd + 2.0 * p_eff) / denom_eff;

        // q_eff = ad + bd * p_eff.
        let mut g_q_eff = vec![0.0; k_tot];
        g_q_eff[0] = 1.0 + bd * g_p_eff[0];
        g_q_eff[1] = p_eff + bd * g_p_eff[1];
        g_q_eff[k_d] = bd * g_p_eff[k_d];
        g_q_eff[k_d + 1] = bd * g_p_eff[k_d + 1];

        // s* = AC(p_eff) - p_eff = ac + (bc - 1) * p_eff.
        let mut g_s_opt = vec![0.0; k_tot];
        for j in 0..k_tot {
            g_s_opt[j] = (bc - 1.0) * g_p_eff[j];
        }
        g_s_opt[k_d] += 1.0;
        g_s_opt[k_d + 1] += p_eff;

        // DW = -0.5 * bd * (1 - 2*bc) * (p_eq - p_eff)^2.
        let dp = p_eq - p_eff;
        let mut g_dw = vec![0.0; k_tot];
        for j in 0..k_tot {
            g_dw[j] = -bd * denom_eff * dp * (g_p_eq[j] - g_p_eff[j]);
        }
        g_dw[1] += -0.5 * denom_eff * dp * dp;
        g_dw[k_d + 1] += bd * dp * dp;

        return Ok([
            delta_se_for_grad(&g_ac_slope, vcov)?,
            delta_se_for_grad(&g_p_eq, vcov)?,
            delta_se_for_grad(&g_q_eq, vcov)?,
            delta_se_for_grad(&g_p_eff, vcov)?,
            delta_se_for_grad(&g_q_eff, vcov)?,
            delta_se_for_grad(&g_dw, vcov)?,
            delta_se_for_grad(&g_s_opt, vcov)?,
        ]);
    }

    // General central finite-difference Jacobian over active curve parameters (indices 0..=deg).
    let mut theta0 = Vec::with_capacity(k_tot);
    theta0.extend_from_slice(&curves.demand_params);
    theta0.extend_from_slice(&curves.ac_params);

    let d_active = match curves.demand_spec {
        DemandSpec::Linear | DemandSpec::Logit | DemandSpec::Probit => 2,
        DemandSpec::Polynomial { degree } => degree + 1,
    };
    let c_active = match curves.cost_spec {
        AverageCostSpec::Linear | AverageCostSpec::Exponential => 2,
        AverageCostSpec::Polynomial { degree } => degree + 1,
    };

    let mut grads = vec![vec![0.0; k_tot]; 7];
    let cbrt_eps = f64::EPSILON.cbrt();
    let mut work = theta0.clone();

    let active_indices: Vec<usize> = (0..d_active).chain(k_d..(k_d + c_active)).collect();
    for idx in active_indices {
        // Scale perturbation to the actual parameter magnitude (never clamping small slopes
        // such as beta_D ~ -1e-5 up to 1.0, which would flip the sign of beta_D and silently
        // zero out the gradient column). Retry with shrinking step if near a domain boundary.
        let param_scale = if theta0[idx].abs() > 1e-12 {
            theta0[idx].abs()
        } else {
            1.0
        };
        let mut h = cbrt_eps * param_scale;
        for _attempt in 0..5 {
            work[idx] = theta0[idx] + h;
            let c_plus = curves_from_joint_theta(curves, &work);
            let o_plus = solve_curve_outcomes(&c_plus, config);

            work[idx] = theta0[idx] - h;
            let c_minus = curves_from_joint_theta(curves, &work);
            let o_minus = solve_curve_outcomes(&c_minus, config);
            work[idx] = theta0[idx];

            if let (Ok(op), Ok(om)) = (o_plus, o_minus) {
                let vp = [
                    op.ac_slope_at_eq,
                    op.p_eq,
                    op.q_eq,
                    op.p_eff,
                    op.q_eff,
                    op.welfare_loss,
                    op.optimal_subsidy,
                ];
                let vm = [
                    om.ac_slope_at_eq,
                    om.p_eq,
                    om.q_eq,
                    om.p_eff,
                    om.q_eff,
                    om.welfare_loss,
                    om.optimal_subsidy,
                ];
                for m in 0..7 {
                    grads[m][idx] = (vp[m] - vm[m]) / (2.0 * h);
                }
                break;
            }
            h *= 0.1;
        }
    }

    Ok([
        delta_se_for_grad(&grads[0], vcov)?,
        delta_se_for_grad(&grads[1], vcov)?,
        delta_se_for_grad(&grads[2], vcov)?,
        delta_se_for_grad(&grads[3], vcov)?,
        delta_se_for_grad(&grads[4], vcov)?,
        delta_se_for_grad(&grads[5], vcov)?,
        delta_se_for_grad(&grads[6], vcov)?,
    ])
}

fn resample_dataset(data: &EfcDataset, row_indices: &[usize]) -> Result<EfcDataset> {
    let n = row_indices.len();
    let mut enrolled = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);

    for &idx in row_indices {
        enrolled.push(data.enrolled[idx]);
        price.push(data.price[idx]);
        cost.push(data.cost[idx]);
    }

    let covariates = if let Some(ref x) = data.covariates {
        let k = x.cols();
        let mut mat = Matrix::zeros(n, k)?;
        for (r_out, &orig) in row_indices.iter().enumerate() {
            for c in 0..k {
                mat.set(r_out, c, x.get(orig, c)?)?;
            }
        }
        Some(mat)
    } else {
        None
    };

    let instruments = if let Some(ref z) = data.instruments {
        let l = z.cols();
        let mut mat = Matrix::zeros(n, l)?;
        for (r_out, &orig) in row_indices.iter().enumerate() {
            for c in 0..l {
                mat.set(r_out, c, z.get(orig, c)?)?;
            }
        }
        Some(mat)
    } else {
        None
    };

    Ok(EfcDataset {
        enrolled,
        price,
        cost,
        covariates,
        instruments,
        cluster_ids: None,
    })
}

/// Reusable per-thread flat workspace for zero-allocation general OLS/2SLS/Polynomial bootstrap replicates.
struct EfcBootWorkspace {
    work_d: Vec<f64>,
    rhs_d: Vec<f64>,
    z_work_d: Vec<f64>,
    work_c: Vec<f64>,
    rhs_c: Vec<f64>,
    z_work_c: Vec<f64>,
    v_buf: Vec<f64>,
    proj_buf: Vec<f64>,
    beta_d: Vec<f64>,
    beta_c: Vec<f64>,
    cov_means_d: Vec<f64>,
    cov_means_c: Vec<f64>,
}

impl EfcBootWorkspace {
    fn new(cap_n: usize, k_d: usize, k_c: usize, l_tot: usize, k_cov: usize) -> Self {
        let p_max = k_d.max(k_c).max(l_tot);
        Self {
            work_d: Vec::with_capacity(cap_n * k_d),
            rhs_d: Vec::with_capacity(cap_n),
            z_work_d: Vec::with_capacity(cap_n * l_tot),
            work_c: Vec::with_capacity(cap_n * k_c),
            rhs_c: Vec::with_capacity(cap_n),
            z_work_c: Vec::with_capacity(cap_n * l_tot),
            v_buf: vec![0.0; cap_n],
            proj_buf: vec![0.0; p_max],
            beta_d: vec![0.0; k_d],
            beta_c: vec![0.0; k_c],
            cov_means_d: vec![0.0; k_cov],
            cov_means_c: vec![0.0; k_cov],
        }
    }

    fn ensure_capacity(&mut self, m: usize, k_d: usize, k_c: usize, l_tot: usize) {
        if self.v_buf.len() < m {
            self.v_buf.resize(m, 0.0);
        }
        if self.work_d.len() < m * k_d {
            self.work_d.resize(m * k_d, 0.0);
        }
        if self.rhs_d.len() < m {
            self.rhs_d.resize(m, 0.0);
        }
        if l_tot > 0 && self.z_work_d.len() < m * l_tot {
            self.z_work_d.resize(m * l_tot, 0.0);
        }
        if self.work_c.len() < m * k_c {
            self.work_c.resize(m * k_c, 0.0);
        }
        if self.rhs_c.len() < m {
            self.rhs_c.resize(m, 0.0);
        }
        if l_tot > 0 && self.z_work_c.len() < m * l_tot {
            self.z_work_c.resize(m * l_tot, 0.0);
        }
    }
}

/// Fast 4x-unrolled two-pass centered single-instrument 2SLS (Wald/IV) for Linear-Linear EFC
/// without covariates. Algebraically identical to Householder QR 2SLS to machine precision
/// with zero heap allocations.
fn fit_efc_linear_iv_fast(
    enrolled: &[f64],
    price: &[f64],
    cost_flat: &[f64],
    z_flat: &[f64],
    indices: &[usize],
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let m = indices.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_iv_fast", 4, m));
    }

    // Pass 1: means of p, y, z over all m rows and p, c, z over enrolled rows.
    let m4 = m & !3;
    let (mut sp0, mut sp1, mut sp2, mut sp3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut sy0, mut sy1, mut sy2, mut sy3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut sz0, mut sz1, mut sz2, mut sz3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut sum_p_c = 0.0_f64;
    let mut sum_c_c = 0.0_f64;
    let mut sum_z_c = 0.0_f64;
    let mut n_enr = 0usize;

    let mut i = 0usize;
    while i < m4 {
        let i0 = indices[i];
        let i1 = indices[i + 1];
        let i2 = indices[i + 2];
        let i3 = indices[i + 3];

        let p0 = price[i0];
        let p1 = price[i1];
        let p2 = price[i2];
        let p3 = price[i3];
        let y0 = enrolled[i0];
        let y1 = enrolled[i1];
        let y2 = enrolled[i2];
        let y3 = enrolled[i3];
        let z0 = z_flat[i0];
        let z1 = z_flat[i1];
        let z2 = z_flat[i2];
        let z3 = z_flat[i3];

        sp0 += p0;
        sp1 += p1;
        sp2 += p2;
        sp3 += p3;
        sy0 += y0;
        sy1 += y1;
        sy2 += y2;
        sy3 += y3;
        sz0 += z0;
        sz1 += z1;
        sz2 += z2;
        sz3 += z3;

        if y0 == 1.0 {
            n_enr += 1;
            sum_p_c += p0;
            sum_c_c += cost_flat[i0];
            sum_z_c += z0;
        }
        if y1 == 1.0 {
            n_enr += 1;
            sum_p_c += p1;
            sum_c_c += cost_flat[i1];
            sum_z_c += z1;
        }
        if y2 == 1.0 {
            n_enr += 1;
            sum_p_c += p2;
            sum_c_c += cost_flat[i2];
            sum_z_c += z2;
        }
        if y3 == 1.0 {
            n_enr += 1;
            sum_p_c += p3;
            sum_c_c += cost_flat[i3];
            sum_z_c += z3;
        }
        i += 4;
    }
    let mut sum_p_d = (sp0 + sp1) + (sp2 + sp3);
    let mut sum_y_d = (sy0 + sy1) + (sy2 + sy3);
    let mut sum_z_d = (sz0 + sz1) + (sz2 + sz3);
    while i < m {
        let idx = indices[i];
        let p = price[idx];
        let y = enrolled[idx];
        let z = z_flat[idx];
        sum_p_d += p;
        sum_y_d += y;
        sum_z_d += z;
        if y == 1.0 {
            n_enr += 1;
            sum_p_c += p;
            sum_c_c += cost_flat[idx];
            sum_z_c += z;
        }
        i += 1;
    }

    if n_enr < 3 || n_enr == m {
        return Err(EinavselError::insufficient_data(
            "efc::boot_iv_fast enrolled",
            3,
            n_enr,
        ));
    }

    let inv_m = 1.0 / (m as f64);
    let inv_e = 1.0 / (n_enr as f64);
    let mean_p_d = sum_p_d * inv_m;
    let mean_y_d = sum_y_d * inv_m;
    let mean_z_d = sum_z_d * inv_m;
    let mean_p_c = sum_p_c * inv_e;
    let mean_c_c = sum_c_c * inv_e;
    let mean_z_c = sum_z_c * inv_e;

    // Pass 2: 4x-unrolled centered IV cross-products Cov(z, p), Cov(z, y), Cov_e(z, p), Cov_e(z, c).
    let (mut zp0, mut zp1, mut zp2, mut zp3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut zy0, mut zy1, mut zy2, mut zy3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut szp_c = 0.0_f64;
    let mut szc_c = 0.0_f64;

    i = 0;
    while i < m4 {
        let i0 = indices[i];
        let i1 = indices[i + 1];
        let i2 = indices[i + 2];
        let i3 = indices[i + 3];

        let p0 = price[i0];
        let p1 = price[i1];
        let p2 = price[i2];
        let p3 = price[i3];
        let y0 = enrolled[i0];
        let y1 = enrolled[i1];
        let y2 = enrolled[i2];
        let y3 = enrolled[i3];
        let z0 = z_flat[i0];
        let z1 = z_flat[i1];
        let z2 = z_flat[i2];
        let z3 = z_flat[i3];

        let dz0 = z0 - mean_z_d;
        let dz1 = z1 - mean_z_d;
        let dz2 = z2 - mean_z_d;
        let dz3 = z3 - mean_z_d;

        zp0 += dz0 * (p0 - mean_p_d);
        zp1 += dz1 * (p1 - mean_p_d);
        zp2 += dz2 * (p2 - mean_p_d);
        zp3 += dz3 * (p3 - mean_p_d);
        zy0 += dz0 * (y0 - mean_y_d);
        zy1 += dz1 * (y1 - mean_y_d);
        zy2 += dz2 * (y2 - mean_y_d);
        zy3 += dz3 * (y3 - mean_y_d);

        if y0 == 1.0 {
            let dzc = z0 - mean_z_c;
            szp_c += dzc * (p0 - mean_p_c);
            szc_c += dzc * (cost_flat[i0] - mean_c_c);
        }
        if y1 == 1.0 {
            let dzc = z1 - mean_z_c;
            szp_c += dzc * (p1 - mean_p_c);
            szc_c += dzc * (cost_flat[i1] - mean_c_c);
        }
        if y2 == 1.0 {
            let dzc = z2 - mean_z_c;
            szp_c += dzc * (p2 - mean_p_c);
            szc_c += dzc * (cost_flat[i2] - mean_c_c);
        }
        if y3 == 1.0 {
            let dzc = z3 - mean_z_c;
            szp_c += dzc * (p3 - mean_p_c);
            szc_c += dzc * (cost_flat[i3] - mean_c_c);
        }
        i += 4;
    }
    let mut szp_d = (zp0 + zp1) + (zp2 + zp3);
    let mut szy_d = (zy0 + zy1) + (zy2 + zy3);
    while i < m {
        let idx = indices[i];
        let p = price[idx];
        let y = enrolled[idx];
        let z = z_flat[idx];
        let dz = z - mean_z_d;
        szp_d += dz * (p - mean_p_d);
        szy_d += dz * (y - mean_y_d);
        if y == 1.0 {
            let dzc = z - mean_z_c;
            szp_c += dzc * (p - mean_p_c);
            szc_c += dzc * (cost_flat[idx] - mean_c_c);
        }
        i += 1;
    }

    if szp_d.abs() <= 1e-24 || szp_c.abs() <= 1e-24 {
        return Err(EinavselError::singular(
            "efc::boot_iv_fast",
            "zero first-stage covariance in bootstrap sample",
        ));
    }

    let beta_d = szy_d / szp_d;
    let alpha_d = mean_y_d - beta_d * mean_p_d;
    let beta_c = szc_c / szp_c;
    let alpha_c = mean_c_c - beta_c * mean_p_c;

    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) =
        solve_linear_efc_welfare(alpha_d, beta_d, alpha_c, beta_c, config.admin_load, 0.0)?;

    Ok([beta_c, p_eq, q_eq, p_eff, q_eff, dw, s_opt])
}

/// Fast 4x-unrolled two-pass centered OLS for Linear-Linear EFC without covariates or IV.
/// Algebraically identical to Householder QR to machine precision with zero heap allocations.
fn fit_efc_linear_ols_fast(
    enrolled: &[f64],
    price: &[f64],
    cost_flat: &[f64],
    indices: &[usize],
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let m = indices.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_fast", 4, m));
    }

    // Pass 1: means for demand (all m rows) and average cost (enrolled subset).
    let m4 = m & !3;
    let (mut sp0, mut sp1, mut sp2, mut sp3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut sy0, mut sy1, mut sy2, mut sy3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut sum_p_c = 0.0_f64;
    let mut sum_c_c = 0.0_f64;
    let mut n_enr = 0usize;

    let mut i = 0usize;
    while i < m4 {
        let i0 = indices[i];
        let i1 = indices[i + 1];
        let i2 = indices[i + 2];
        let i3 = indices[i + 3];
        let p0 = price[i0];
        let p1 = price[i1];
        let p2 = price[i2];
        let p3 = price[i3];
        let y0 = enrolled[i0];
        let y1 = enrolled[i1];
        let y2 = enrolled[i2];
        let y3 = enrolled[i3];
        sp0 += p0;
        sp1 += p1;
        sp2 += p2;
        sp3 += p3;
        sy0 += y0;
        sy1 += y1;
        sy2 += y2;
        sy3 += y3;
        if y0 == 1.0 {
            n_enr += 1;
            sum_p_c += p0;
            sum_c_c += cost_flat[i0];
        }
        if y1 == 1.0 {
            n_enr += 1;
            sum_p_c += p1;
            sum_c_c += cost_flat[i1];
        }
        if y2 == 1.0 {
            n_enr += 1;
            sum_p_c += p2;
            sum_c_c += cost_flat[i2];
        }
        if y3 == 1.0 {
            n_enr += 1;
            sum_p_c += p3;
            sum_c_c += cost_flat[i3];
        }
        i += 4;
    }
    let mut sum_p_d = (sp0 + sp1) + (sp2 + sp3);
    let mut sum_y_d = (sy0 + sy1) + (sy2 + sy3);
    while i < m {
        let idx = indices[i];
        let p = price[idx];
        let y = enrolled[idx];
        sum_p_d += p;
        sum_y_d += y;
        if y == 1.0 {
            n_enr += 1;
            sum_p_c += p;
            sum_c_c += cost_flat[idx];
        }
        i += 1;
    }

    if n_enr < 3 || n_enr == m {
        return Err(EinavselError::insufficient_data(
            "efc::boot_fast enrolled",
            3,
            n_enr,
        ));
    }

    let mean_p_d = sum_p_d / (m as f64);
    let mean_y_d = sum_y_d / (m as f64);
    let mean_p_c = sum_p_c / (n_enr as f64);
    let mean_c_c = sum_c_c / (n_enr as f64);

    // Pass 2: 4x-unrolled centered sums of squares and cross-products.
    let (mut pp0, mut pp1, mut pp2, mut pp3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut py0, mut py1, mut py2, mut py3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut spp_c = 0.0_f64;
    let mut spc_c = 0.0_f64;

    i = 0;
    while i < m4 {
        let i0 = indices[i];
        let i1 = indices[i + 1];
        let i2 = indices[i + 2];
        let i3 = indices[i + 3];

        let p0 = price[i0];
        let p1 = price[i1];
        let p2 = price[i2];
        let p3 = price[i3];
        let y0 = enrolled[i0];
        let y1 = enrolled[i1];
        let y2 = enrolled[i2];
        let y3 = enrolled[i3];

        let dp0 = p0 - mean_p_d;
        let dp1 = p1 - mean_p_d;
        let dp2 = p2 - mean_p_d;
        let dp3 = p3 - mean_p_d;
        pp0 += dp0 * dp0;
        pp1 += dp1 * dp1;
        pp2 += dp2 * dp2;
        pp3 += dp3 * dp3;
        py0 += dp0 * (y0 - mean_y_d);
        py1 += dp1 * (y1 - mean_y_d);
        py2 += dp2 * (y2 - mean_y_d);
        py3 += dp3 * (y3 - mean_y_d);

        if y0 == 1.0 {
            let dpc = p0 - mean_p_c;
            spp_c += dpc * dpc;
            spc_c += dpc * (cost_flat[i0] - mean_c_c);
        }
        if y1 == 1.0 {
            let dpc = p1 - mean_p_c;
            spp_c += dpc * dpc;
            spc_c += dpc * (cost_flat[i1] - mean_c_c);
        }
        if y2 == 1.0 {
            let dpc = p2 - mean_p_c;
            spp_c += dpc * dpc;
            spc_c += dpc * (cost_flat[i2] - mean_c_c);
        }
        if y3 == 1.0 {
            let dpc = p3 - mean_p_c;
            spp_c += dpc * dpc;
            spc_c += dpc * (cost_flat[i3] - mean_c_c);
        }
        i += 4;
    }
    let mut spp_d = (pp0 + pp1) + (pp2 + pp3);
    let mut spy_d = (py0 + py1) + (py2 + py3);
    while i < m {
        let idx = indices[i];
        let p = price[idx];
        let y = enrolled[idx];
        let dp = p - mean_p_d;
        spp_d += dp * dp;
        spy_d += dp * (y - mean_y_d);
        if y == 1.0 {
            let dpc = p - mean_p_c;
            spp_c += dpc * dpc;
            spc_c += dpc * (cost_flat[idx] - mean_c_c);
        }
        i += 1;
    }

    if spp_d <= 1e-24 || spp_c <= 1e-24 {
        return Err(EinavselError::singular(
            "efc::boot_fast",
            "zero price variance in bootstrap sample",
        ));
    }

    let beta_d = spy_d / spp_d;
    let alpha_d = mean_y_d - beta_d * mean_p_d;
    let beta_c = spc_c / spp_c;
    let alpha_c = mean_c_c - beta_c * mean_p_c;

    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) =
        solve_linear_efc_welfare(alpha_d, beta_d, alpha_c, beta_c, config.admin_load, 0.0)?;

    Ok([beta_c, p_eq, q_eq, p_eff, q_eff, dw, s_opt])
}

/// Zero-allocation general OLS / Polynomial bootstrap replicate using `qr_solve_in_place_no_alloc`.
fn fit_efc_ols_qr_ws(
    data: &EfcDataset,
    cost_flat: &[f64],
    indices: &[usize],
    config: &EfcConfig,
    ws: &mut EfcBootWorkspace,
) -> Result<[f64; 7]> {
    let m = indices.len();
    let d_poly_deg = match config.demand_spec {
        DemandSpec::Linear => 1,
        DemandSpec::Polynomial { degree } => degree,
        other => {
            return Err(EinavselError::invalid_param(
                "demand_spec",
                format!("unsupported demand_spec {other:?} in OLS QR workspace"),
            ))
        }
    };
    let c_poly_deg = match config.cost_spec {
        AverageCostSpec::Linear => 1,
        AverageCostSpec::Polynomial { degree } => degree,
        other => {
            return Err(EinavselError::invalid_param(
                "cost_spec",
                format!("unsupported cost_spec {other:?} in OLS QR workspace"),
            ))
        }
    };
    let k_cov = data.covariates.as_ref().map_or(0, Matrix::cols);
    let k_d = 1 + d_poly_deg + k_cov;
    let k_c = 1 + c_poly_deg + k_cov;
    if m <= k_d {
        return Err(EinavselError::insufficient_data("efc::boot_ws", k_d + 1, m));
    }

    ws.ensure_capacity(m, k_d, k_c, 0);

    // Optional price scaling for polynomial specs.
    let needs_scaling = matches!(config.demand_spec, DemandSpec::Polynomial { .. })
        || matches!(config.cost_spec, AverageCostSpec::Polynomial { .. });
    let (price_mean, price_scale) = if needs_scaling {
        let mut wf = Welford::new();
        for &idx in indices {
            wf.push(data.price[idx])?;
        }
        let sd = wf.sample_std()?;
        if sd <= 1e-15 {
            return Err(EinavselError::singular("efc::boot_ws", "zero price sd"));
        }
        (wf.mean()?, sd)
    } else {
        (0.0, 1.0)
    };

    // Count enrolled and compute covariate reference means if covariates exist.
    let mut n_enr = 0usize;
    ws.cov_means_d.fill(0.0);
    ws.cov_means_c.fill(0.0);
    if let Some(ref cov) = data.covariates {
        let x_data = cov.as_slice();
        for &idx in indices {
            let x_row = &x_data[idx * k_cov..(idx + 1) * k_cov];
            for c in 0..k_cov {
                ws.cov_means_d[c] += x_row[c];
            }
            if data.enrolled[idx] == 1.0 {
                n_enr += 1;
                if config.covariate_centering == CovariateCentering::EnrolledMean {
                    for c in 0..k_cov {
                        ws.cov_means_c[c] += x_row[c];
                    }
                }
            }
        }
        let inv_m = 1.0 / (m as f64);
        for v in &mut ws.cov_means_d {
            *v *= inv_m;
        }
        if config.covariate_centering == CovariateCentering::EnrolledMean && n_enr > 0 {
            let inv_e = 1.0 / (n_enr as f64);
            for v in &mut ws.cov_means_c {
                *v *= inv_e;
            }
        } else {
            ws.cov_means_c.copy_from_slice(&ws.cov_means_d);
        }
    } else {
        for &idx in indices {
            if data.enrolled[idx] == 1.0 {
                n_enr += 1;
            }
        }
    }

    if n_enr <= k_c || n_enr == m {
        return Err(EinavselError::insufficient_data(
            "efc::boot_ws enrolled",
            k_c + 1,
            n_enr,
        ));
    }

    // Populate flat design & rhs buffers for demand and enrolled average cost in one pass.
    let inv_scale = 1.0 / price_scale;
    let cov_slice = data.covariates.as_ref().map(Matrix::as_slice);
    let mut enr_row = 0usize;
    for (row_d, &idx) in indices.iter().enumerate() {
        let p = data.price[idx];
        let y = data.enrolled[idx];
        let u = (p - price_mean) * inv_scale;

        let d_off = row_d * k_d;
        ws.work_d[d_off] = 1.0;
        let mut pow_d = u;
        for deg in 1..=d_poly_deg {
            ws.work_d[d_off + deg] = pow_d;
            pow_d *= u;
        }
        if let Some(x_data) = cov_slice {
            let x_row = &x_data[idx * k_cov..(idx + 1) * k_cov];
            for c in 0..k_cov {
                ws.work_d[d_off + 1 + d_poly_deg + c] = x_row[c] - ws.cov_means_d[c];
            }
        }
        ws.rhs_d[row_d] = y;

        if y == 1.0 {
            let c_off = enr_row * k_c;
            ws.work_c[c_off] = 1.0;
            let mut pow_c = u;
            for deg in 1..=c_poly_deg {
                ws.work_c[c_off + deg] = pow_c;
                pow_c *= u;
            }
            if let Some(x_data) = cov_slice {
                let x_row = &x_data[idx * k_cov..(idx + 1) * k_cov];
                for c in 0..k_cov {
                    ws.work_c[c_off + 1 + c_poly_deg + c] = x_row[c] - ws.cov_means_c[c];
                }
            }
            ws.rhs_c[enr_row] = cost_flat[idx];
            enr_row += 1;
        }
    }

    qr_solve_in_place_no_alloc(
        m,
        k_d,
        &mut ws.work_d,
        &mut ws.rhs_d,
        &mut ws.v_buf,
        &mut ws.proj_buf,
        &mut ws.beta_d,
    )?;
    qr_solve_in_place_no_alloc(
        n_enr,
        k_c,
        &mut ws.work_c,
        &mut ws.rhs_c,
        &mut ws.v_buf,
        &mut ws.proj_buf,
        &mut ws.beta_c,
    )?;

    let demand_slope = ws.beta_d[1] * inv_scale;
    let demand_intercept = if matches!(config.demand_spec, DemandSpec::Polynomial { .. }) {
        ws.beta_d[0]
    } else {
        ws.beta_d[0] - demand_slope * price_mean
    };
    let ac_slope = ws.beta_c[1] * inv_scale;
    let ac_intercept = if matches!(config.cost_spec, AverageCostSpec::Polynomial { .. }) {
        ws.beta_c[0]
    } else {
        ws.beta_c[0] - ac_slope * price_mean
    };
    let curves = EfcCurves {
        demand_intercept,
        demand_slope,
        demand_params: ws.beta_d.clone(),
        ac_intercept,
        ac_slope,
        ac_params: ws.beta_c.clone(),
        price_mean,
        price_scale,
        demand_spec: config.demand_spec,
        cost_spec: config.cost_spec,
        admin_load: config.admin_load,
    };

    let out = solve_curve_outcomes(&curves, config)?;
    Ok([
        out.ac_slope_at_eq,
        out.p_eq,
        out.q_eq,
        out.p_eff,
        out.q_eff,
        out.welfare_loss,
        out.optimal_subsidy,
    ])
}

/// Zero-allocation general 2SLS / Polynomial / Covariate bootstrap replicate using
/// `qr_2sls_in_place_no_alloc` (without materializing $Q_Z$, $\hat{W}$, scores, or vcov).
fn fit_efc_2sls_qr_ws(
    data: &EfcDataset,
    cost_flat: &[f64],
    z_mat: &Matrix,
    indices: &[usize],
    config: &EfcConfig,
    ws: &mut EfcBootWorkspace,
) -> Result<[f64; 7]> {
    let m = indices.len();
    let d_poly_deg = match config.demand_spec {
        DemandSpec::Linear => 1,
        DemandSpec::Polynomial { degree } => degree,
        other => {
            return Err(EinavselError::invalid_param(
                "demand_spec",
                format!("unsupported demand_spec {other:?} in 2SLS QR workspace"),
            ))
        }
    };
    let c_poly_deg = match config.cost_spec {
        AverageCostSpec::Linear | AverageCostSpec::Exponential => 1,
        AverageCostSpec::Polynomial { degree } => degree,
    };
    let k_cov = data.covariates.as_ref().map_or(0, Matrix::cols);
    let l_excl = z_mat.cols();
    let k_d = 1 + d_poly_deg + k_cov;
    let k_c = 1 + c_poly_deg + k_cov;
    let l_tot = 1 + l_excl + k_cov;
    if m <= l_tot || l_tot < k_d || l_tot < k_c {
        return Err(EinavselError::insufficient_data(
            "efc::boot_2sls_ws",
            l_tot + 1,
            m,
        ));
    }

    ws.ensure_capacity(m, k_d, k_c, l_tot);

    let needs_scaling = matches!(config.demand_spec, DemandSpec::Polynomial { .. })
        || matches!(config.cost_spec, AverageCostSpec::Polynomial { .. });
    let (price_mean, price_scale) = if needs_scaling {
        let mut wf = Welford::new();
        for &idx in indices {
            wf.push(data.price[idx])?;
        }
        let sd = wf.sample_std()?;
        if sd <= 1e-15 {
            return Err(EinavselError::singular(
                "efc::boot_2sls_ws",
                "zero price sd",
            ));
        }
        (wf.mean()?, sd)
    } else {
        (0.0, 1.0)
    };

    let mut n_enr = 0usize;
    ws.cov_means_d.fill(0.0);
    ws.cov_means_c.fill(0.0);
    if let Some(ref cov) = data.covariates {
        let x_data = cov.as_slice();
        for &idx in indices {
            let x_row = &x_data[idx * k_cov..(idx + 1) * k_cov];
            for c in 0..k_cov {
                ws.cov_means_d[c] += x_row[c];
            }
            if data.enrolled[idx] == 1.0 {
                n_enr += 1;
                if config.covariate_centering == CovariateCentering::EnrolledMean {
                    for c in 0..k_cov {
                        ws.cov_means_c[c] += x_row[c];
                    }
                }
            }
        }
        let inv_m = 1.0 / (m as f64);
        for v in &mut ws.cov_means_d {
            *v *= inv_m;
        }
        if config.covariate_centering == CovariateCentering::EnrolledMean && n_enr > 0 {
            let inv_e = 1.0 / (n_enr as f64);
            for v in &mut ws.cov_means_c {
                *v *= inv_e;
            }
        } else {
            ws.cov_means_c.copy_from_slice(&ws.cov_means_d);
        }
    } else {
        for &idx in indices {
            if data.enrolled[idx] == 1.0 {
                n_enr += 1;
            }
        }
    }

    if n_enr <= l_tot || n_enr == m {
        return Err(EinavselError::insufficient_data(
            "efc::boot_2sls_ws enrolled",
            l_tot + 1,
            n_enr,
        ));
    }

    let inv_scale = 1.0 / price_scale;
    let cov_slice = data.covariates.as_ref().map(Matrix::as_slice);
    let z_slice = z_mat.as_slice();
    let is_exp_cost = config.cost_spec == AverageCostSpec::Exponential;
    let mut enr_row = 0usize;

    for (row_d, &idx) in indices.iter().enumerate() {
        let p = data.price[idx];
        let y = data.enrolled[idx];
        let u = (p - price_mean) * inv_scale;

        let d_off = row_d * k_d;
        ws.work_d[d_off] = 1.0;
        let mut pow_d = u;
        for deg in 1..=d_poly_deg {
            ws.work_d[d_off + deg] = pow_d;
            pow_d *= u;
        }
        let zd_off = row_d * l_tot;
        ws.z_work_d[zd_off] = 1.0;
        let z_row = &z_slice[idx * l_excl..(idx + 1) * l_excl];
        ws.z_work_d[zd_off + 1..zd_off + 1 + l_excl].copy_from_slice(z_row);

        if let Some(x_data) = cov_slice {
            let x_row = &x_data[idx * k_cov..(idx + 1) * k_cov];
            for c in 0..k_cov {
                let xc = x_row[c] - ws.cov_means_d[c];
                ws.work_d[d_off + 1 + d_poly_deg + c] = xc;
                ws.z_work_d[zd_off + 1 + l_excl + c] = xc;
            }
        }
        ws.rhs_d[row_d] = y;

        if y == 1.0 {
            let c_val = cost_flat[idx];
            if is_exp_cost && c_val <= 0.0 {
                return Err(EinavselError::invalid_param(
                    "cost",
                    "IV exponential AC requires strictly positive enrolled costs",
                ));
            }
            let c_off = enr_row * k_c;
            ws.work_c[c_off] = 1.0;
            let mut pow_c = u;
            for deg in 1..=c_poly_deg {
                ws.work_c[c_off + deg] = pow_c;
                pow_c *= u;
            }
            let zc_off = enr_row * l_tot;
            ws.z_work_c[zc_off] = 1.0;
            ws.z_work_c[zc_off + 1..zc_off + 1 + l_excl].copy_from_slice(z_row);

            if let Some(x_data) = cov_slice {
                let x_row = &x_data[idx * k_cov..(idx + 1) * k_cov];
                for c in 0..k_cov {
                    let xc = x_row[c] - ws.cov_means_c[c];
                    ws.work_c[c_off + 1 + c_poly_deg + c] = xc;
                    ws.z_work_c[zc_off + 1 + l_excl + c] = xc;
                }
            }
            ws.rhs_c[enr_row] = if is_exp_cost { c_val.ln() } else { c_val };
            enr_row += 1;
        }
    }

    qr_2sls_in_place_no_alloc(
        m,
        k_d,
        l_tot,
        &mut ws.z_work_d,
        &mut ws.work_d,
        &mut ws.rhs_d,
        &mut ws.v_buf,
        &mut ws.proj_buf,
        &mut ws.beta_d,
    )?;
    qr_2sls_in_place_no_alloc(
        n_enr,
        k_c,
        l_tot,
        &mut ws.z_work_c,
        &mut ws.work_c,
        &mut ws.rhs_c,
        &mut ws.v_buf,
        &mut ws.proj_buf,
        &mut ws.beta_c,
    )?;

    let demand_slope = ws.beta_d[1] * inv_scale;
    let demand_intercept = if matches!(config.demand_spec, DemandSpec::Polynomial { .. }) {
        ws.beta_d[0]
    } else {
        ws.beta_d[0] - demand_slope * price_mean
    };
    let ac_slope = ws.beta_c[1] * inv_scale;
    let ac_intercept = if matches!(config.cost_spec, AverageCostSpec::Polynomial { .. }) {
        ws.beta_c[0]
    } else {
        ws.beta_c[0] - ac_slope * price_mean
    };
    let curves = EfcCurves {
        demand_intercept,
        demand_slope,
        demand_params: ws.beta_d.clone(),
        ac_intercept,
        ac_slope,
        ac_params: ws.beta_c.clone(),
        price_mean,
        price_scale,
        demand_spec: config.demand_spec,
        cost_spec: config.cost_spec,
        admin_load: config.admin_load,
    };

    let out = solve_curve_outcomes(&curves, config)?;
    Ok([
        out.ac_slope_at_eq,
        out.p_eq,
        out.q_eq,
        out.p_eff,
        out.q_eff,
        out.welfare_loss,
        out.optimal_subsidy,
    ])
}

type BootstrapSummary = ([Option<f64>; 7], [Option<ConfidenceInterval>; 7]);

fn run_efc_bootstrap(data: &EfcDataset, config: &EfcConfig) -> Result<BootstrapSummary> {
    let b = config.bootstrap_reps;
    if b == 0 {
        return Ok(([None; 7], [None; 7]));
    }
    let n = data.enrolled.len();

    // Pre-extract flat cost vector once so inner loops avoid Option unwrapping.
    let cost_flat: Vec<f64> = data.cost.iter().map(|c| c.unwrap_or(0.0)).collect();

    // Group row indices by cluster if cluster_ids are supplied.
    let clusters: Option<Vec<Vec<usize>>> = if let Some(ref cids) = data.cluster_ids {
        let mut map: HashMap<u64, Vec<usize>> = HashMap::new();
        for (i, &cid) in cids.iter().enumerate() {
            map.entry(cid).or_default().push(i);
        }
        let mut keys: Vec<u64> = map.keys().copied().collect();
        keys.sort_unstable();
        Some(keys.into_iter().filter_map(|k| map.remove(&k)).collect())
    } else {
        None
    };

    let n_threads = if config.num_threads == 0 {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(b)
    } else {
        config.num_threads.min(b)
    }
    .max(1);

    let chunk_size = b.div_ceil(n_threads);
    let mut all_draws: Vec<Option<[f64; 7]>> = vec![None; b];

    let mut boot_cfg = config.clone();
    boot_cfg.bootstrap_reps = 0;

    let no_iv = data.instruments.is_none();
    let k_cov = data.covariates.as_ref().map_or(0, Matrix::cols);
    let l_excl = data.instruments.as_ref().map_or(0, Matrix::cols);
    let l_tot = if l_excl > 0 { 1 + l_excl + k_cov } else { 0 };

    let use_fast_linear_ols = no_iv
        && k_cov == 0
        && config.demand_spec == DemandSpec::Linear
        && config.cost_spec == AverageCostSpec::Linear;
    let use_fast_linear_iv = l_excl == 1
        && k_cov == 0
        && config.demand_spec == DemandSpec::Linear
        && config.cost_spec == AverageCostSpec::Linear;
    let use_ws_ols = no_iv
        && !use_fast_linear_ols
        && matches!(
            config.demand_spec,
            DemandSpec::Linear | DemandSpec::Polynomial { .. }
        )
        && matches!(
            config.cost_spec,
            AverageCostSpec::Linear | AverageCostSpec::Polynomial { .. }
        );
    let use_ws_2sls = l_excl > 0
        && !use_fast_linear_iv
        && matches!(
            config.demand_spec,
            DemandSpec::Linear | DemandSpec::Polynomial { .. }
        )
        && matches!(
            config.cost_spec,
            AverageCostSpec::Linear
                | AverageCostSpec::Polynomial { .. }
                | AverageCostSpec::Exponential
        );

    let d_poly_deg = match config.demand_spec {
        DemandSpec::Linear | DemandSpec::Logit | DemandSpec::Probit => 1,
        DemandSpec::Polynomial { degree } => degree,
    };
    let c_poly_deg = match config.cost_spec {
        AverageCostSpec::Linear | AverageCostSpec::Exponential => 1,
        AverageCostSpec::Polynomial { degree } => degree,
    };
    let k_d = 1 + d_poly_deg + k_cov;
    let k_c = 1 + c_poly_deg + k_cov;

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (t_idx, chunk) in all_draws.chunks_mut(chunk_size).enumerate() {
            let start_rep = t_idx * chunk_size;
            let clusters_ref = &clusters;
            let cfg_ref = &boot_cfg;
            let cost_flat_ref = &cost_flat;
            let z_ref = data.instruments.as_ref();
            handles.push(scope.spawn(move || {
                let mut indices = Vec::with_capacity(n);
                let mut ws = if use_ws_ols || use_ws_2sls {
                    Some(EfcBootWorkspace::new(n, k_d, k_c, l_tot, k_cov))
                } else {
                    None
                };
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let rep = start_rep + offset;
                    let mut rng = Rng::from_seed_and_stream(cfg_ref.bootstrap_seed, rep as u64);
                    indices.clear();
                    if let Some(cl) = clusters_ref {
                        let g = cl.len();
                        for _ in 0..g {
                            if let Ok(pick) = rng.gen_range_usize(g) {
                                indices.extend_from_slice(&cl[pick]);
                            }
                        }
                    } else {
                        for _ in 0..n {
                            if let Ok(pick) = rng.gen_range_usize(n) {
                                indices.push(pick);
                            }
                        }
                    }

                    if use_fast_linear_ols {
                        if let Ok(vals) = fit_efc_linear_ols_fast(
                            &data.enrolled,
                            &data.price,
                            cost_flat_ref,
                            &indices,
                            cfg_ref,
                        ) {
                            *slot = Some(vals);
                        }
                    } else if use_fast_linear_iv {
                        if let Some(zm) = z_ref {
                            if let Ok(vals) = fit_efc_linear_iv_fast(
                                &data.enrolled,
                                &data.price,
                                cost_flat_ref,
                                zm.as_slice(),
                                &indices,
                                cfg_ref,
                            ) {
                                *slot = Some(vals);
                            }
                        }
                    } else if use_ws_ols {
                        if let Some(ref mut boot_ws) = ws {
                            if let Ok(vals) =
                                fit_efc_ols_qr_ws(data, cost_flat_ref, &indices, cfg_ref, boot_ws)
                            {
                                *slot = Some(vals);
                            }
                        }
                    } else if use_ws_2sls {
                        if let (Some(zm), Some(ref mut boot_ws)) = (z_ref, &mut ws) {
                            if let Ok(vals) = fit_efc_2sls_qr_ws(
                                data,
                                cost_flat_ref,
                                zm,
                                &indices,
                                cfg_ref,
                                boot_ws,
                            ) {
                                *slot = Some(vals);
                            }
                        }
                    } else if let Ok(sub) = resample_dataset(data, &indices) {
                        if let Ok(core) = fit_efc_core(&sub, cfg_ref) {
                            let out = core.outcomes;
                            *slot = Some([
                                out.ac_slope_at_eq,
                                out.p_eq,
                                out.q_eq,
                                out.p_eff,
                                out.q_eff,
                                out.welfare_loss,
                                out.optimal_subsidy,
                            ]);
                        }
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let alpha = 1.0 - config.confidence_level;
    let mut ses = [None; 7];
    let mut cis = [None; 7];
    for m in 0..7 {
        let mut wf = Welford::new();
        let mut vals = Vec::new();
        for draw in all_draws.iter().flatten() {
            if draw[m].is_finite() {
                wf.push(draw[m])?;
                vals.push(draw[m]);
            }
        }
        if vals.len() >= 2 {
            ses[m] = Some(wf.sample_std()?);
            let lo = quantile(&vals, 0.5 * alpha)?;
            let hi = quantile(&vals, 1.0 - 0.5 * alpha)?;
            cis[m] = Some(ConfidenceInterval {
                lower: lo,
                upper: hi,
                level: config.confidence_level,
            });
        }
    }

    Ok((ses, cis))
}

/// Exact finite-sample randomization / permutation test of the EFC (2010) no-selection sharp null
/// $H_0 : c_i \perp p_i \mid y_i = 1$ ($AC'(p^{\text{eq}}) = 0$).
///
/// Permutes realized insurer costs across enrolled individuals in parallel via `std::thread::scope`
/// with deterministic per-replicate streams, reusing the invariant AC QR factorization across all
/// permutations (zero re-factorizations and zero demand refits).
/// Returns `(permutation_se, two_sided_p_value)`.
pub fn permutation_test_efc_selection(
    data: &EfcDataset,
    config: &EfcConfig,
    reps: usize,
) -> Result<(f64, f64)> {
    config.validate()?;
    if reps < 2 {
        return Err(EinavselError::invalid_param(
            "reps",
            "permutation_test_efc_selection requires at least 2 replications",
        ));
    }
    let (n, _) = data.validate()?;
    let base_core = fit_efc_core(data, config)?;
    let obs_slope = base_core.outcomes.ac_slope_at_eq;
    let p_eq_obs = base_core.outcomes.p_eq;
    let price_mean = base_core.curves.price_mean;
    let price_scale = base_core.curves.price_scale;

    let all_idx: Vec<usize> = (0..n).collect();
    let enrolled_idx: Vec<usize> = (0..n).filter(|&i| data.enrolled[i] == 1.0).collect();
    let enrolled_costs: Vec<f64> = enrolled_idx
        .iter()
        .map(|&i| data.cost[i].unwrap_or(0.0))
        .collect();

    let demeaned_cov_c = match config.covariate_centering {
        CovariateCentering::PopulationMean => demean_covariates_at(&data.covariates, &all_idx)?,
        CovariateCentering::EnrolledMean => demean_covariates_at(&data.covariates, &enrolled_idx)?,
    };
    let c_poly_deg = match config.cost_spec {
        AverageCostSpec::Linear | AverageCostSpec::Exponential => 1,
        AverageCostSpec::Polynomial { degree } => degree,
    };
    let w_c = build_design_matrix(
        &data.price,
        &enrolled_idx,
        c_poly_deg,
        price_mean,
        price_scale,
        &demeaned_cov_c,
    )?;

    // Precompute the invariant AC QR factorization once (for OLS, Polynomial, and 2SLS).
    let cached_qr: Option<(QrFactorization, bool)> = match (config.cost_spec, &data.instruments) {
        (AverageCostSpec::Linear | AverageCostSpec::Polynomial { .. }, None) => {
            Some((w_c.qr()?, false))
        }
        (AverageCostSpec::Linear | AverageCostSpec::Polynomial { .. }, Some(z)) => {
            let z_c = build_instrument_matrix(z, &enrolled_idx, &demeaned_cov_c)?;
            let qr_z = z_c.qr()?;
            if qr_z.rank < z_c.cols() {
                return Err(EinavselError::singular(
                    "efc::permutation_test_efc_selection",
                    format!(
                        "rank-deficient instrument matrix: rank {} < {}",
                        qr_z.rank,
                        z_c.cols()
                    ),
                ));
            }
            let qz_t_w = qr_z.q.transpose_matmul(&w_c)?;
            let w_hat = qr_z.q.matmul(&qz_t_w)?;
            Some((w_hat.qr()?, false))
        }
        (AverageCostSpec::Exponential, Some(z)) => {
            let z_c = build_instrument_matrix(z, &enrolled_idx, &demeaned_cov_c)?;
            let qr_z = z_c.qr()?;
            if qr_z.rank < z_c.cols() {
                return Err(EinavselError::singular(
                    "efc::permutation_test_efc_selection",
                    format!(
                        "rank-deficient instrument matrix: rank {} < {}",
                        qr_z.rank,
                        z_c.cols()
                    ),
                ));
            }
            let qz_t_w = qr_z.q.transpose_matmul(&w_c)?;
            let w_hat = qr_z.q.matmul(&qz_t_w)?;
            Some((w_hat.qr()?, true))
        }
        (AverageCostSpec::Exponential, None) => None,
    };

    let n_threads = if config.num_threads == 0 {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(reps)
    } else {
        config.num_threads.min(reps)
    }
    .max(1);

    let chunk_size = reps.div_ceil(n_threads);
    let mut perm_slopes: Vec<Option<f64>> = vec![None; reps];
    let k_c = w_c.cols();

    let eval_ac_slope = |beta_c: &[f64]| -> f64 {
        match config.cost_spec {
            AverageCostSpec::Linear => beta_c[1] / price_scale,
            AverageCostSpec::Exponential => {
                let slope_raw = beta_c[1] / price_scale;
                let int_raw = beta_c[0] - slope_raw * price_mean;
                let claims = (int_raw + slope_raw * p_eq_obs).exp();
                slope_raw * claims
            }
            AverageCostSpec::Polynomial { degree } => {
                let u = (p_eq_obs - price_mean) / price_scale;
                let mut val = beta_c[degree];
                let mut du = 0.0_f64;
                for r in (0..degree).rev() {
                    du = du * u + val;
                    val = val * u + beta_c[r];
                }
                du / price_scale
            }
        }
    };

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let enr_costs_ref = &enrolled_costs;
        let qr_ref = &cached_qr;
        let wc_ref = &w_c;
        let base_seed = config.bootstrap_seed ^ 0x5045_524D_5345_4C31;

        for (t_idx, chunk) in perm_slopes.chunks_mut(chunk_size).enumerate() {
            let start_rep = t_idx * chunk_size;
            handles.push(scope.spawn(move || {
                let mut shuffled_costs = enr_costs_ref.clone();
                let mut qtb = vec![0.0_f64; k_c];
                let mut comp = vec![0.0_f64; k_c];
                let mut beta_c = vec![0.0_f64; k_c];
                let mut log_costs_buf = vec![0.0_f64; shuffled_costs.len()];

                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let rep = start_rep + offset;
                    let mut rng = Rng::from_seed_and_stream(base_seed, rep as u64);
                    shuffled_costs.copy_from_slice(enr_costs_ref);
                    if rng.shuffle(&mut shuffled_costs).is_err() {
                        continue;
                    }

                    if let Some((ref qr_c, use_log)) = qr_ref {
                        let rhs: &[f64] = if *use_log {
                            let mut ok = true;
                            for (dst, &c) in log_costs_buf.iter_mut().zip(shuffled_costs.iter()) {
                                if c <= 0.0 {
                                    ok = false;
                                    break;
                                }
                                *dst = c.ln();
                            }
                            if !ok {
                                continue;
                            }
                            &log_costs_buf
                        } else {
                            &shuffled_costs
                        };
                        if qr_c
                            .solve_least_squares_into(rhs, &mut qtb, &mut comp, &mut beta_c)
                            .is_ok()
                        {
                            let slope = eval_ac_slope(&beta_c);
                            if slope.is_finite() {
                                *slot = Some(slope);
                            }
                        }
                    } else if let Ok(fit_c) = fit_exponential_ac_qmle(wc_ref, &shuffled_costs) {
                        let slope = eval_ac_slope(&fit_c.params);
                        if slope.is_finite() {
                            *slot = Some(slope);
                        }
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut wf = Welford::new();
    let mut valid = 0usize;
    let mut extreme = 0usize;
    let obs_abs = obs_slope.abs();
    for s in perm_slopes.into_iter().flatten() {
        wf.push(s)?;
        valid += 1;
        if s.abs() + 1e-15 >= obs_abs {
            extreme += 1;
        }
    }
    if valid < 2 {
        return Err(EinavselError::insufficient_data(
            "efc::permutation_test_efc_selection",
            2,
            valid,
        ));
    }
    let perm_se = wf.sample_std()?;
    let perm_p = ((1 + extreme) as f64) / ((1 + valid) as f64);
    Ok((perm_se, perm_p))
}

fn make_summary(
    estimate: f64,
    delta_se: f64,
    boot_se: Option<f64>,
    boot_ci: Option<ConfidenceInterval>,
    z_crit: f64,
    level: f64,
) -> Result<EstimateSummary> {
    let ci = boot_ci.unwrap_or(ConfidenceInterval {
        lower: estimate - z_crit * delta_se,
        upper: estimate + z_crit * delta_se,
        level,
    });
    let active_se = boot_se.unwrap_or(delta_se);
    let (z_stat, p_value) = if active_se > 1e-15 && active_se.is_finite() {
        let z = estimate / active_se;
        (z, normal_two_sided_p(z)?)
    } else if estimate == 0.0 {
        (0.0, 1.0)
    } else {
        (estimate.signum() * f64::INFINITY, 0.0)
    };
    Ok(EstimateSummary {
        estimate,
        delta_se,
        bootstrap_se: boot_se,
        z_stat,
        p_value,
        ci,
    })
}

/// Estimate the full Einav, Finkelstein & Cullen (2010, QJE) demand, average cost, marginal
/// cost, welfare loss, optimal subsidy, and standard errors from individual-level data.
pub fn estimate_efc(data: &EfcDataset, config: &EfcConfig) -> Result<EfcResult> {
    config.validate()?;
    let (n_obs, n_enrolled) = data.validate()?;
    let core = fit_efc_core(data, config)?;
    let delta_ses = compute_delta_ses(&core.curves, &core.joint_vcov, &core.outcomes, config)?;
    let (boot_ses, boot_cis) = run_efc_bootstrap(data, config)?;
    let (selection_permutation_se, selection_permutation_p_value) = if config.permutation_reps >= 2
    {
        let (pse, ppv) = permutation_test_efc_selection(data, config, config.permutation_reps)?;
        (Some(pse), Some(ppv))
    } else {
        (None, None)
    };

    let z_crit = normal_inv_cdf(1.0 - 0.5 * (1.0 - config.confidence_level))?;
    let lvl = config.confidence_level;
    let outcomes = &core.outcomes;

    Ok(EfcResult {
        n_obs,
        n_enrolled,
        used_iv: core.used_iv,
        first_stage_f: core.first_stage_f,
        first_stage_robust_f: core.first_stage_robust_f,
        first_stage_p_value: core.first_stage_p_value,
        demand_r2: core.demand_r2,
        ac_r2: core.ac_r2,
        curves: core.curves,
        joint_vcov: core.joint_vcov,
        selection_regime: outcomes.selection_regime,
        ac_slope_at_eq: make_summary(
            outcomes.ac_slope_at_eq,
            delta_ses[0],
            boot_ses[0],
            boot_cis[0],
            z_crit,
            lvl,
        )?,
        selection_permutation_se,
        selection_permutation_p_value,
        eq_regime: outcomes.eq_regime,
        eff_regime: outcomes.eff_regime,
        p_eq: make_summary(
            outcomes.p_eq,
            delta_ses[1],
            boot_ses[1],
            boot_cis[1],
            z_crit,
            lvl,
        )?,
        q_eq: make_summary(
            outcomes.q_eq,
            delta_ses[2],
            boot_ses[2],
            boot_cis[2],
            z_crit,
            lvl,
        )?,
        p_eff: make_summary(
            outcomes.p_eff,
            delta_ses[3],
            boot_ses[3],
            boot_cis[3],
            z_crit,
            lvl,
        )?,
        q_eff: make_summary(
            outcomes.q_eff,
            delta_ses[4],
            boot_ses[4],
            boot_cis[4],
            z_crit,
            lvl,
        )?,
        mc_at_eq: outcomes.mc_at_eq,
        welfare_loss: make_summary(
            outcomes.welfare_loss,
            delta_ses[5],
            boot_ses[5],
            boot_cis[5],
            z_crit,
            lvl,
        )?,
        optimal_subsidy: make_summary(
            outcomes.optimal_subsidy,
            delta_ses[6],
            boot_ses[6],
            boot_cis[6],
            z_crit,
            lvl,
        )?,
        second_best_subsidy: outcomes.second_best_subsidy,
        p_imperfect_comp: outcomes.p_imperfect_comp,
        q_imperfect_comp: outcomes.q_imperfect_comp,
        welfare_loss_imperfect_comp: outcomes.welfare_loss_imperfect_comp,
    })
}
