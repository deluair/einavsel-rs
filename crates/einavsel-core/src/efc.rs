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
use crate::rng::{FastUniformRange, Rng};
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

/// Demean optional covariate matrix over `mean_indices` (`None` = full population `0..n`)
/// so evaluated curves sit at $\bar{\mathbf{x}}_{\text{ref}} = \mathbf{0}$.
fn demean_covariates_at(
    cov: &Option<Matrix>,
    mean_indices: Option<&[usize]>,
) -> Result<Option<Matrix>> {
    let Some(x) = cov else {
        return Ok(None);
    };
    let n = x.rows();
    let k = x.cols();
    if k == 0 {
        return Ok(None);
    }
    let x_data = x.as_slice();
    let mut out = Matrix::zeros(n, k)?;
    let out_data = out.as_mut_slice();
    let mut means = vec![0.0_f64; k];
    match mean_indices {
        None => {
            if n == 0 {
                return Err(EinavselError::insufficient_data(
                    "efc::demean_covariates_at",
                    1,
                    0,
                ));
            }
            let mut comps = vec![0.0_f64; k];
            for r in 0..n {
                let row = &x_data[r * k..(r + 1) * k];
                for c in 0..k {
                    let v = row[c];
                    let s = means[c];
                    let t = s + v;
                    if s.abs() >= v.abs() {
                        comps[c] += (s - t) + v;
                    } else {
                        comps[c] += (v - t) + s;
                    }
                    means[c] = t;
                }
            }
            let inv_n = 1.0 / (n as f64);
            for c in 0..k {
                means[c] = (means[c] + comps[c]) * inv_n;
            }
        }
        Some(indices) => {
            if indices.is_empty() {
                return Err(EinavselError::insufficient_data(
                    "efc::demean_covariates_at",
                    1,
                    0,
                ));
            }
            let mut comps = vec![0.0_f64; k];
            for &r in indices {
                let row = &x_data[r * k..(r + 1) * k];
                for c in 0..k {
                    let v = row[c];
                    let s = means[c];
                    let t = s + v;
                    if s.abs() >= v.abs() {
                        comps[c] += (s - t) + v;
                    } else {
                        comps[c] += (v - t) + s;
                    }
                    means[c] = t;
                }
            }
            let inv_m = 1.0 / (indices.len() as f64);
            for c in 0..k {
                means[c] = (means[c] + comps[c]) * inv_m;
            }
        }
    }
    for r in 0..n {
        let src = &x_data[r * k..(r + 1) * k];
        let dst = &mut out_data[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] = src[c] - means[c];
        }
    }
    Ok(Some(out))
}

/// Build structural design matrix `[1, price_basis..., covariates...]` over row indices
/// (`None` = all rows `0..prices.len()`) directly on flat backing slices.
fn build_design_matrix(
    prices: &[f64],
    indices: Option<&[usize]>,
    poly_degree: usize,
    price_mean: f64,
    price_scale: f64,
    demeaned_cov: &Option<Matrix>,
) -> Result<Matrix> {
    let n = indices.map_or(prices.len(), <[usize]>::len);
    let k_cov = demeaned_cov.as_ref().map_or(0, Matrix::cols);
    let cols = 1 + poly_degree + k_cov;
    let mut mat = Matrix::zeros(n, cols)?;
    let data = mat.as_mut_slice();
    let inv_scale = 1.0 / price_scale;
    let cov_slice = demeaned_cov.as_ref().map(Matrix::as_slice);

    if poly_degree == 1 && price_mean == 0.0 && price_scale == 1.0 && k_cov == 0 {
        match indices {
            None => {
                for (r, &p) in prices.iter().enumerate() {
                    let off = r * 2;
                    data[off] = 1.0;
                    data[off + 1] = p;
                }
            }
            Some(idx_slice) => {
                for (r, &orig) in idx_slice.iter().enumerate() {
                    let off = r * 2;
                    data[off] = 1.0;
                    data[off + 1] = prices[orig];
                }
            }
        }
        return Ok(mat);
    }

    match indices {
        None => {
            for (r, &p) in prices.iter().enumerate() {
                let off = r * cols;
                data[off] = 1.0;
                let u = (p - price_mean) * inv_scale;
                let mut pow = u;
                for deg in 1..=poly_degree {
                    data[off + deg] = pow;
                    pow *= u;
                }
                if let Some(x) = cov_slice {
                    data[off + 1 + poly_degree..off + cols]
                        .copy_from_slice(&x[r * k_cov..(r + 1) * k_cov]);
                }
            }
        }
        Some(idx_slice) => {
            for (r, &orig) in idx_slice.iter().enumerate() {
                let off = r * cols;
                data[off] = 1.0;
                let u = (prices[orig] - price_mean) * inv_scale;
                let mut pow = u;
                for deg in 1..=poly_degree {
                    data[off + deg] = pow;
                    pow *= u;
                }
                if let Some(x) = cov_slice {
                    data[off + 1 + poly_degree..off + cols]
                        .copy_from_slice(&x[orig * k_cov..(orig + 1) * k_cov]);
                }
            }
        }
    }
    Ok(mat)
}

/// Build instrument matrix `[1, Z_excl, covariates...]` over row indices
/// (`None` = all rows `0..instruments.rows()`) directly on flat backing slices.
fn build_instrument_matrix(
    instruments: &Matrix,
    indices: Option<&[usize]>,
    demeaned_cov: &Option<Matrix>,
) -> Result<Matrix> {
    let n = indices.map_or(instruments.rows(), <[usize]>::len);
    let l_excl = instruments.cols();
    let k_cov = demeaned_cov.as_ref().map_or(0, Matrix::cols);
    let cols = 1 + l_excl + k_cov;
    let mut mat = Matrix::zeros(n, cols)?;
    let data = mat.as_mut_slice();
    let z_slice = instruments.as_slice();
    let cov_slice = demeaned_cov.as_ref().map(Matrix::as_slice);

    if l_excl == 1 && k_cov == 0 {
        match indices {
            None => {
                for (r, &zv) in z_slice.iter().enumerate() {
                    let off = r * 2;
                    data[off] = 1.0;
                    data[off + 1] = zv;
                }
            }
            Some(idx_slice) => {
                for (r, &orig) in idx_slice.iter().enumerate() {
                    let off = r * 2;
                    data[off] = 1.0;
                    data[off + 1] = z_slice[orig];
                }
            }
        }
        return Ok(mat);
    }

    match indices {
        None => {
            for r in 0..n {
                let off = r * cols;
                data[off] = 1.0;
                data[off + 1..off + 1 + l_excl]
                    .copy_from_slice(&z_slice[r * l_excl..(r + 1) * l_excl]);
                if let Some(x) = cov_slice {
                    data[off + 1 + l_excl..off + cols]
                        .copy_from_slice(&x[r * k_cov..(r + 1) * k_cov]);
                }
            }
        }
        Some(idx_slice) => {
            for (r, &orig) in idx_slice.iter().enumerate() {
                let off = r * cols;
                data[off] = 1.0;
                data[off + 1..off + 1 + l_excl]
                    .copy_from_slice(&z_slice[orig * l_excl..(orig + 1) * l_excl]);
                if let Some(x) = cov_slice {
                    data[off + 1 + l_excl..off + cols]
                        .copy_from_slice(&x[orig * k_cov..(orig + 1) * k_cov]);
                }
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

fn fit_2sls_qr_with_qr(
    w: &Matrix,
    qr_z: &QrFactorization,
    l: usize,
    y: &[f64],
) -> Result<RegressionFit> {
    let n = w.rows();
    let k = w.cols();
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
    if qr_z.rank < l {
        return Err(EinavselError::singular(
            "efc::fit_2sls_qr",
            format!("rank-deficient instrument matrix: rank {} < {l}", qr_z.rank),
        ));
    }
    // Step 2: project W and y onto col(Z): M = Q_Z^T W (l x k), qz_t_y = Q_Z^T y (l).
    let qz_t_w = qr_z.q.transpose_matmul(w)?;
    let qz_t_y = qr_z.q.transpose_matvec(y)?;
    let qr_m = qz_t_w.qr()?;
    let params = qr_m.solve_least_squares(&qz_t_y)?;
    let bread = qr_m.xtx_inverse()?;

    // Step 3: fuse W_hat[i, :] = Q_Z[i, :] * M, structural residual y[i] - W[i, :] * params,
    // R^2, and influence scores into a single pass without materializing an N x k W_hat matrix.
    let q_data = qr_z.q.as_slice();
    let m_data = qz_t_w.as_slice();
    let w_data = w.as_slice();
    let mut scores = Matrix::zeros(n, k)?;
    let s_data = scores.as_mut_slice();

    let y_mean = neumaier_sum(y) / (n as f64);
    let mut tss = 0.0_f64;
    let mut rss = 0.0_f64;

    if l == 2 && k == 2 {
        let m00 = m_data[0];
        let m01 = m_data[1];
        let m10 = m_data[2];
        let m11 = m_data[3];
        let b0 = params[0];
        let b1 = params[1];
        for i in 0..n {
            let yi = y[i];
            let dy = yi - y_mean;
            tss += dy * dy;
            let w0 = w_data[i * 2];
            let w1 = w_data[i * 2 + 1];
            let resid = yi - (b0 * w0 + b1 * w1);
            rss += resid * resid;
            let q0 = q_data[i * 2];
            let q1 = q_data[i * 2 + 1];
            s_data[i * 2] = (q0 * m00 + q1 * m10) * resid;
            s_data[i * 2 + 1] = (q0 * m01 + q1 * m11) * resid;
        }
    } else {
        for i in 0..n {
            let yi = y[i];
            let dy = yi - y_mean;
            tss += dy * dy;
            let w_row = &w_data[i * k..(i + 1) * k];
            let resid = yi - dot_unrolled4_raw(w_row, &params);
            rss += resid * resid;
            let q_row = &q_data[i * l..(i + 1) * l];
            let s_row = &mut s_data[i * k..(i + 1) * k];
            for (c, &qc) in q_row.iter().enumerate() {
                if qc != 0.0 {
                    let m_row = &m_data[c * k..(c + 1) * k];
                    for j in 0..k {
                        s_row[j] += qc * m_row[j];
                    }
                }
            }
            for sv in s_row.iter_mut() {
                *sv *= resid;
            }
        }
    }
    let r2 = if n < 2 || tss <= 1e-30 {
        0.0
    } else {
        (1.0 - rss / tss).clamp(-1.0, 1.0)
    };

    Ok(RegressionFit {
        params,
        bread,
        scores,
        r2,
    })
}

fn fit_2sls_qr(w: &Matrix, z: &Matrix, y: &[f64]) -> Result<RegressionFit> {
    let l = z.cols();
    let qr_z = z.qr()?;
    fit_2sls_qr_with_qr(w, &qr_z, l, y)
}

/// Compute homoskedastic first-stage partial $F$, heteroskedasticity/cluster-robust first-stage
/// Wald $F$, and first-stage $p$-value for excluded instruments on endogenous price $p$,
/// reusing the precomputed full-sample instrument matrix `z_full` and its QR factorization `qr_u`.
fn compute_first_stage_diagnostics_with_qr(
    prices: &[f64],
    z_full: &Matrix,
    qr_u: &QrFactorization,
    l_excl: usize,
    demeaned_cov: &Option<Matrix>,
    cluster_ids: &Option<Vec<u64>>,
) -> Result<(f64, f64, f64)> {
    let n = prices.len();
    let k_cov = demeaned_cov.as_ref().map_or(0, Matrix::cols);
    let total_cols = z_full.cols();
    if n <= total_cols {
        return Err(EinavselError::insufficient_data(
            "efc::compute_first_stage_diagnostics",
            total_cols + 1,
            n,
        ));
    }

    // Unrestricted regression: p on [1, Z_excl, X] reusing precomputed qr_u.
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

    // Restricted regression: p on [1, X]. When k_cov == 0, intercept-only projection is
    // analytically mean(p), avoiding an O(N) matrix allocation and QR factorization.
    let rss_r = if k_cov == 0 {
        let p_mean = neumaier_sum(prices) / (n as f64);
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        for &p in prices {
            let d = p - p_mean;
            let sq = d * d;
            let t = s + sq;
            if s.abs() >= sq.abs() {
                c += (s - t) + sq;
            } else {
                c += (sq - t) + s;
            }
            s = t;
        }
        s + c
    } else {
        let mut z_res = Matrix::zeros(n, 1 + k_cov)?;
        let zr_data = z_res.as_mut_slice();
        let x_data = demeaned_cov.as_ref().map(Matrix::as_slice);
        let rc = 1 + k_cov;
        for i in 0..n {
            zr_data[i * rc] = 1.0;
            if let Some(xs) = x_data {
                zr_data[i * rc + 1..i * rc + rc].copy_from_slice(&xs[i * k_cov..(i + 1) * k_cov]);
            }
        }
        let qr_r = z_res.qr()?;
        let b_r = qr_r.solve_least_squares(prices)?;
        let fit_r = z_res.matvec(&b_r)?;
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        for (&p, &pf) in prices.iter().zip(fit_r.iter()) {
            let sq = (p - pf) * (p - pf);
            let t = s + sq;
            if s.abs() >= sq.abs() {
                c += (s - t) + sq;
            } else {
                c += (sq - t) + s;
            }
            s = t;
        }
        s + c
    };

    let df_denom = (n - total_cols) as f64;
    let f_homosk = if rss_u <= 1e-30 {
        f64::INFINITY
    } else {
        (((rss_r - rss_u).max(0.0)) / (l_excl as f64)) / (rss_u / df_denom)
    };

    // Heteroskedasticity-robust (HC1) or cluster-robust Wald F on pi_excl = b_u[1..=l_excl].
    let mut meat = Matrix::zeros(total_cols, total_cols)?;
    let meat_data = meat.as_mut_slice();
    let z_data = z_full.as_slice();
    let mut p_df_denom = df_denom;
    if let Some(ref cids) = cluster_ids {
        let mut c_map: HashMap<u64, Vec<f64>> = HashMap::new();
        for i in 0..n {
            let resid = prices[i] - fit_u[i];
            let entry = c_map
                .entry(cids[i])
                .or_insert_with(|| vec![0.0; total_cols]);
            let z_row = &z_data[i * total_cols..(i + 1) * total_cols];
            for j in 0..total_cols {
                entry[j] += z_row[j] * resid;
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
                let sa = scale * psi[a];
                for b in a..total_cols {
                    meat_data[a * total_cols + b] += sa * psi[b];
                }
            }
        }
    } else {
        let scale = (n as f64) / df_denom;
        if total_cols == 2 {
            let (mut m00, mut m01, mut m11) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..n {
                let resid = prices[i] - fit_u[i];
                let r2_s = scale * resid * resid;
                let z0 = z_data[i * 2];
                let z1 = z_data[i * 2 + 1];
                m00 += r2_s * z0 * z0;
                m01 += r2_s * z0 * z1;
                m11 += r2_s * z1 * z1;
            }
            meat_data[0] = m00;
            meat_data[1] = m01;
            meat_data[3] = m11;
        } else {
            for i in 0..n {
                let resid = prices[i] - fit_u[i];
                let r2_s = scale * resid * resid;
                let z_row = &z_data[i * total_cols..(i + 1) * total_cols];
                for a in 0..total_cols {
                    let sza = r2_s * z_row[a];
                    for b in a..total_cols {
                        meat_data[a * total_cols + b] += sza * z_row[b];
                    }
                }
            }
        }
    }
    for a in 0..total_cols {
        for b in (a + 1)..total_cols {
            meat_data[b * total_cols + a] = meat_data[a * total_cols + b];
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

#[inline]
fn neumaier_push(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Exact centered-coordinate 2-column Linear-Linear OLS / single-IV 2SLS core fit.
///
/// Computes demand $D(p) = \alpha_D + \beta_D p$, average cost $AC(p) = \alpha_C + \beta_C p$,
/// first-stage $F$-diagnostics (when IV), and stacked HC1 sandwich covariance in 3 contiguous
/// streaming passes with zero $N \times k$ matrix allocations (QR/Q/Householder/scores avoided).
/// Returns `Ok(None)` when the design is near-collinear so the caller falls back to Householder QR.
fn try_fit_efc_core_linear2(
    data: &EfcDataset,
    config: &EfcConfig,
    n: usize,
    n_enrolled: usize,
) -> Result<Option<EfcCoreFit>> {
    if config.demand_spec != DemandSpec::Linear
        || config.cost_spec != AverageCostSpec::Linear
        || data.covariates.is_some()
        || data.cluster_ids.is_some()
    {
        return Ok(None);
    }
    let z_opt = match &data.instruments {
        None => None,
        Some(z) if z.cols() == 1 => Some(z.as_slice()),
        Some(_) => return Ok(None),
    };
    if n <= 2 || n_enrolled <= 2 {
        return Ok(None);
    }

    let enrolled = &data.enrolled;
    let price = &data.price;
    let cost = &data.cost;

    // Pass 1: 64-row panel-compensated sample means (eliminates 63/64 Neumaier branches).
    const PANEL: usize = 64;
    let (mut p_sum, mut p_comp) = (0.0_f64, 0.0_f64);
    let (mut z_sum, mut z_comp) = (0.0_f64, 0.0_f64);
    let (mut pc_sum, mut pc_comp) = (0.0_f64, 0.0_f64);
    let (mut zc_sum, mut zc_comp) = (0.0_f64, 0.0_f64);
    let (mut cc_sum, mut cc_comp) = (0.0_f64, 0.0_f64);

    if let Some(z_slice) = z_opt {
        for r0 in (0..n).step_by(PANEL) {
            let r_end = (r0 + PANEL).min(n);
            let (mut lp, mut lz, mut lpc, mut lzc, mut lcc) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for i in r0..r_end {
                let p = price[i];
                let z = z_slice[i];
                let y = enrolled[i];
                let c = cost[i].unwrap_or(0.0);
                lp += p;
                lz += z;
                lpc += y * p;
                lzc += y * z;
                lcc += y * c;
            }
            neumaier_push(&mut p_sum, &mut p_comp, lp);
            neumaier_push(&mut z_sum, &mut z_comp, lz);
            neumaier_push(&mut pc_sum, &mut pc_comp, lpc);
            neumaier_push(&mut zc_sum, &mut zc_comp, lzc);
            neumaier_push(&mut cc_sum, &mut cc_comp, lcc);
        }
    } else {
        for r0 in (0..n).step_by(PANEL) {
            let r_end = (r0 + PANEL).min(n);
            let (mut lp, mut lpc, mut lcc) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in r0..r_end {
                let p = price[i];
                let y = enrolled[i];
                let c = cost[i].unwrap_or(0.0);
                lp += p;
                lpc += y * p;
                lcc += y * c;
            }
            neumaier_push(&mut p_sum, &mut p_comp, lp);
            neumaier_push(&mut pc_sum, &mut pc_comp, lpc);
            neumaier_push(&mut cc_sum, &mut cc_comp, lcc);
        }
    }

    let n_f = n as f64;
    let ne_f = n_enrolled as f64;
    let p_bar = (p_sum + p_comp) / n_f;
    let y_bar = ne_f / n_f;
    let z_bar = (z_sum + z_comp) / n_f;
    let pc_bar = (pc_sum + pc_comp) / ne_f;
    let zc_bar = (zc_sum + zc_comp) / ne_f;
    let cc_bar = (cc_sum + cc_comp) / ne_f;

    // Pass 2: branchless 64-row panel-compensated centered Gram moments.
    let (mut spp_d, mut spp_d_c) = (0.0_f64, 0.0_f64);
    let (mut spy_d, mut spy_d_c) = (0.0_f64, 0.0_f64);
    let (mut szz_d, mut szz_d_c) = (0.0_f64, 0.0_f64);
    let (mut szp_d, mut szp_d_c) = (0.0_f64, 0.0_f64);
    let (mut szy_d, mut szy_d_c) = (0.0_f64, 0.0_f64);
    let (mut spp_c, mut spp_c_comp) = (0.0_f64, 0.0_f64);
    let (mut spc_c, mut spc_c_comp) = (0.0_f64, 0.0_f64);
    let (mut scc_c, mut scc_c_comp) = (0.0_f64, 0.0_f64);
    let (mut szz_c, mut szz_c_comp) = (0.0_f64, 0.0_f64);
    let (mut szp_c, mut szp_c_comp) = (0.0_f64, 0.0_f64);
    let (mut szc_c, mut szc_c_comp) = (0.0_f64, 0.0_f64);

    if let Some(z_slice) = z_opt {
        for r0 in (0..n).step_by(PANEL) {
            let r_end = (r0 + PANEL).min(n);
            let (mut lpp_d, mut lzz_d, mut lzp_d, mut lzy_d) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut lpp_c, mut lcc_c, mut lzz_c, mut lzp_c, mut lzc_c) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for i in r0..r_end {
                let p = price[i];
                let z = z_slice[i];
                let y = enrolled[i];
                let c = cost[i].unwrap_or(0.0);
                let dp = p - p_bar;
                let dz = z - z_bar;
                let dy = y - y_bar;
                lpp_d += dp * dp;
                lzz_d += dz * dz;
                lzp_d += dz * dp;
                lzy_d += dz * dy;

                let dpc = p - pc_bar;
                let dzc = z - zc_bar;
                let dcc = c - cc_bar;
                let ydpc = y * dpc;
                let ydzc = y * dzc;
                lpp_c += ydpc * dpc;
                lcc_c += y * dcc * dcc;
                lzz_c += ydzc * dzc;
                lzp_c += ydzc * dpc;
                lzc_c += ydzc * dcc;
            }
            neumaier_push(&mut spp_d, &mut spp_d_c, lpp_d);
            neumaier_push(&mut szz_d, &mut szz_d_c, lzz_d);
            neumaier_push(&mut szp_d, &mut szp_d_c, lzp_d);
            neumaier_push(&mut szy_d, &mut szy_d_c, lzy_d);
            neumaier_push(&mut spp_c, &mut spp_c_comp, lpp_c);
            neumaier_push(&mut scc_c, &mut scc_c_comp, lcc_c);
            neumaier_push(&mut szz_c, &mut szz_c_comp, lzz_c);
            neumaier_push(&mut szp_c, &mut szp_c_comp, lzp_c);
            neumaier_push(&mut szc_c, &mut szc_c_comp, lzc_c);
        }
    } else {
        for r0 in (0..n).step_by(PANEL) {
            let r_end = (r0 + PANEL).min(n);
            let (mut lpp_d, mut lpy_d) = (0.0_f64, 0.0_f64);
            let (mut lpp_c, mut lpc_c, mut lcc_c) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in r0..r_end {
                let p = price[i];
                let y = enrolled[i];
                let c = cost[i].unwrap_or(0.0);
                let dp = p - p_bar;
                let dy = y - y_bar;
                lpp_d += dp * dp;
                lpy_d += dp * dy;

                let dpc = p - pc_bar;
                let dcc = c - cc_bar;
                let ydpc = y * dpc;
                lpp_c += ydpc * dpc;
                lpc_c += ydpc * dcc;
                lcc_c += y * dcc * dcc;
            }
            neumaier_push(&mut spp_d, &mut spp_d_c, lpp_d);
            neumaier_push(&mut spy_d, &mut spy_d_c, lpy_d);
            neumaier_push(&mut spp_c, &mut spp_c_comp, lpp_c);
            neumaier_push(&mut spc_c, &mut spc_c_comp, lpc_c);
            neumaier_push(&mut scc_c, &mut scc_c_comp, lcc_c);
        }
    }

    let spp_d = spp_d + spp_d_c;
    let spy_d = spy_d + spy_d_c;
    let szz_d = szz_d + szz_d_c;
    let szp_d = szp_d + szp_d_c;
    let szy_d = szy_d + szy_d_c;
    let spp_c = spp_c + spp_c_comp;
    let spc_c = spc_c + spc_c_comp;
    let scc_c = scc_c + scc_c_comp;
    let szz_c = szz_c + szz_c_comp;
    let szp_c = szp_c + szp_c_comp;
    let szc_c = szc_c + szc_c_comp;
    let tss_d = n_f * y_bar * (1.0 - y_bar);

    let (beta_d, alpha_d, beta_c, alpha_c, pi1_d, pi1_c, s_pp_hat_d, s_pp_hat_c) =
        if z_opt.is_some() {
            if szz_d <= 1e-24
                || spp_d <= 1e-24
                || szz_c <= 1e-24
                || spp_c <= 1e-24
                || szp_d * szp_d <= 1e-18 * szz_d * spp_d
                || szp_c * szp_c <= 1e-18 * szz_c * spp_c
            {
                return Ok(None);
            }
            let bd = szy_d / szp_d;
            let ad = y_bar - bd * p_bar;
            let bc = szc_c / szp_c;
            let ac = cc_bar - bc * pc_bar;
            let pi_d = szp_d / szz_d;
            let pi_c = szp_c / szz_c;
            let sp_hat_d = (szp_d * szp_d) / szz_d;
            let sp_hat_c = (szp_c * szp_c) / szz_c;
            (bd, ad, bc, ac, pi_d, pi_c, sp_hat_d, sp_hat_c)
        } else {
            if spp_d <= 1e-24 || spp_c <= 1e-24 {
                return Ok(None);
            }
            let bd = spy_d / spp_d;
            let ad = y_bar - bd * p_bar;
            let bc = spc_c / spp_c;
            let ac = cc_bar - bc * pc_bar;
            (bd, ad, bc, ac, 1.0, 1.0, spp_d, spp_c)
        };

    if !alpha_d.is_finite()
        || !beta_d.is_finite()
        || !alpha_c.is_finite()
        || !beta_c.is_finite()
        || s_pp_hat_d <= 1e-24
        || s_pp_hat_c <= 1e-24
    {
        return Ok(None);
    }

    // Pass 3: branchless 64-row panel-compensated residuals, R^2, first-stage F, and HC1 meat.
    let c_d_scale = (n_f / (n_f - 2.0)).sqrt();
    let c_c_scale = (ne_f / (ne_f - 2.0)).sqrt();
    let scale_u = n_f / (n_f - 2.0);

    let (mut rss_d, mut rss_d_comp) = (0.0_f64, 0.0_f64);
    let (mut rss_c, mut rss_c_comp) = (0.0_f64, 0.0_f64);
    let (mut rss_u, mut rss_u_comp) = (0.0_f64, 0.0_f64);
    let (mut mu11, mut mu11_comp) = (0.0_f64, 0.0_f64);

    let (mut m00, mut m01, mut m02, mut m03, mut m11) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut m12, mut m13, mut m22, mut m23, mut m33) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut m00_c, mut m01_c, mut m02_c, mut m03_c, mut m11_c) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut m12_c, mut m13_c, mut m22_c, mut m23_c, mut m33_c) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    if let Some(z_slice) = z_opt {
        for r0 in (0..n).step_by(PANEL) {
            let r_end = (r0 + PANEL).min(n);
            let (mut lrd, mut lrc, mut lru, mut lmu) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut lm00, mut lm01, mut lm02, mut lm03, mut lm11) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut lm12, mut lm13, mut lm22, mut lm23, mut lm33) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for i in r0..r_end {
                let p = price[i];
                let z = z_slice[i];
                let y = enrolled[i];
                let c = cost[i].unwrap_or(0.0);
                let dp = p - p_bar;
                let dz = z - z_bar;
                let ed = (y - y_bar) - beta_d * dp;
                let ep = dp - pi1_d * dz;
                let ep2 = ep * ep;
                lrd += ed * ed;
                lru += ep2;
                lmu += scale_u * ep2 * dz * dz;

                let ph_t = pi1_d * dz;
                let psi0 = c_d_scale * ed;
                let psi1 = psi0 * ph_t;
                lm00 += psi0 * psi0;
                lm01 += psi0 * psi1;
                lm11 += psi1 * psi1;

                let ec = (c - cc_bar) - beta_c * (p - pc_bar);
                let yec = y * ec;
                lrc += yec * ec;
                let psi2 = c_c_scale * yec;
                let psi3 = psi2 * (pi1_c * (z - zc_bar));
                lm02 += psi0 * psi2;
                lm03 += psi0 * psi3;
                lm12 += psi1 * psi2;
                lm13 += psi1 * psi3;
                lm22 += psi2 * psi2;
                lm23 += psi2 * psi3;
                lm33 += psi3 * psi3;
            }
            neumaier_push(&mut rss_d, &mut rss_d_comp, lrd);
            neumaier_push(&mut rss_c, &mut rss_c_comp, lrc);
            neumaier_push(&mut rss_u, &mut rss_u_comp, lru);
            neumaier_push(&mut mu11, &mut mu11_comp, lmu);
            neumaier_push(&mut m00, &mut m00_c, lm00);
            neumaier_push(&mut m01, &mut m01_c, lm01);
            neumaier_push(&mut m02, &mut m02_c, lm02);
            neumaier_push(&mut m03, &mut m03_c, lm03);
            neumaier_push(&mut m11, &mut m11_c, lm11);
            neumaier_push(&mut m12, &mut m12_c, lm12);
            neumaier_push(&mut m13, &mut m13_c, lm13);
            neumaier_push(&mut m22, &mut m22_c, lm22);
            neumaier_push(&mut m23, &mut m23_c, lm23);
            neumaier_push(&mut m33, &mut m33_c, lm33);
        }
    } else {
        for r0 in (0..n).step_by(PANEL) {
            let r_end = (r0 + PANEL).min(n);
            let (mut lrd, mut lrc) = (0.0_f64, 0.0_f64);
            let (mut lm00, mut lm01, mut lm02, mut lm03, mut lm11) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut lm12, mut lm13, mut lm22, mut lm23, mut lm33) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for i in r0..r_end {
                let p = price[i];
                let y = enrolled[i];
                let c = cost[i].unwrap_or(0.0);
                let dp = p - p_bar;
                let ed = (y - y_bar) - beta_d * dp;
                lrd += ed * ed;
                let psi0 = c_d_scale * ed;
                let psi1 = psi0 * dp;
                lm00 += psi0 * psi0;
                lm01 += psi0 * psi1;
                lm11 += psi1 * psi1;

                let dpc = p - pc_bar;
                let ec = (c - cc_bar) - beta_c * dpc;
                let yec = y * ec;
                lrc += yec * ec;
                let psi2 = c_c_scale * yec;
                let psi3 = psi2 * dpc;
                lm02 += psi0 * psi2;
                lm03 += psi0 * psi3;
                lm12 += psi1 * psi2;
                lm13 += psi1 * psi3;
                lm22 += psi2 * psi2;
                lm23 += psi2 * psi3;
                lm33 += psi3 * psi3;
            }
            neumaier_push(&mut rss_d, &mut rss_d_comp, lrd);
            neumaier_push(&mut rss_c, &mut rss_c_comp, lrc);
            neumaier_push(&mut m00, &mut m00_c, lm00);
            neumaier_push(&mut m01, &mut m01_c, lm01);
            neumaier_push(&mut m02, &mut m02_c, lm02);
            neumaier_push(&mut m03, &mut m03_c, lm03);
            neumaier_push(&mut m11, &mut m11_c, lm11);
            neumaier_push(&mut m12, &mut m12_c, lm12);
            neumaier_push(&mut m13, &mut m13_c, lm13);
            neumaier_push(&mut m22, &mut m22_c, lm22);
            neumaier_push(&mut m23, &mut m23_c, lm23);
            neumaier_push(&mut m33, &mut m33_c, lm33);
        }
    }

    let rss_d = rss_d + rss_d_comp;
    let rss_c_tot = rss_c + rss_c_comp;
    let demand_r2 = if tss_d <= 1e-30 {
        0.0
    } else {
        (1.0 - rss_d / tss_d).clamp(-1.0, 1.0)
    };
    let ac_r2 = if scc_c <= 1e-30 {
        0.0
    } else {
        (1.0 - rss_c_tot / scc_c).clamp(-1.0, 1.0)
    };

    // Diagonal bread in centered coordinates -> exact vcov_tilde -> affine transform T * V_tilde * T^T.
    let b0 = 1.0 / n_f;
    let b1 = 1.0 / s_pp_hat_d;
    let b2 = 1.0 / ne_f;
    let b3 = 1.0 / s_pp_hat_c;

    let vt = [
        [
            (m00 + m00_c) * b0 * b0,
            (m01 + m01_c) * b0 * b1,
            (m02 + m02_c) * b0 * b2,
            (m03 + m03_c) * b0 * b3,
        ],
        [
            (m01 + m01_c) * b1 * b0,
            (m11 + m11_c) * b1 * b1,
            (m12 + m12_c) * b1 * b2,
            (m13 + m13_c) * b1 * b3,
        ],
        [
            (m02 + m02_c) * b2 * b0,
            (m12 + m12_c) * b2 * b1,
            (m22 + m22_c) * b2 * b2,
            (m23 + m23_c) * b2 * b3,
        ],
        [
            (m03 + m03_c) * b3 * b0,
            (m13 + m13_c) * b3 * b1,
            (m23 + m23_c) * b3 * b2,
            (m33 + m33_c) * b3 * b3,
        ],
    ];

    // Affine Jacobian T maps centered (alpha_d_t, beta_d, alpha_c_t, beta_c) -> (alpha_d, beta_d, alpha_c, beta_c):
    // alpha_d = alpha_d_t - p_bar * beta_d, alpha_c = alpha_c_t - pc_bar * beta_c.
    let mut tv = [[0.0_f64; 4]; 4];
    for j in 0..4 {
        tv[0][j] = vt[0][j] - p_bar * vt[1][j];
        tv[1][j] = vt[1][j];
        tv[2][j] = vt[2][j] - pc_bar * vt[3][j];
        tv[3][j] = vt[3][j];
    }
    let mut v_data = vec![0.0_f64; 16];
    for a in 0..4 {
        v_data[a * 4] = tv[a][0] - p_bar * tv[a][1];
        v_data[a * 4 + 1] = tv[a][1];
        v_data[a * 4 + 2] = tv[a][2] - pc_bar * tv[a][3];
        v_data[a * 4 + 3] = tv[a][3];
    }
    // Enforce exact symmetry.
    for a in 0..4 {
        for b in (a + 1)..4 {
            let avg = 0.5 * (v_data[a * 4 + b] + v_data[b * 4 + a]);
            v_data[a * 4 + b] = avg;
            v_data[b * 4 + a] = avg;
        }
    }
    let joint_vcov = Matrix::from_vec(4, 4, v_data)?;

    let (used_iv, first_stage_f, first_stage_robust_f, first_stage_p_value) = if z_opt.is_some() {
        let rss_u_tot = rss_u + rss_u_comp;
        let df_denom = n_f - 2.0;
        let f_homosk = if rss_u_tot <= 1e-30 {
            f64::INFINITY
        } else {
            (spp_d - rss_u_tot).max(0.0) / (rss_u_tot / df_denom)
        };
        let mu11_tot = mu11 + mu11_comp;
        let f_robust = if mu11_tot <= 1e-30 {
            f_homosk
        } else {
            ((szp_d * szp_d) / mu11_tot).max(0.0)
        };
        let p_val = if !f_robust.is_finite() {
            0.0
        } else {
            f_sf(f_robust, 1.0, df_denom)?
        };
        (true, Some(f_homosk), Some(f_robust), Some(p_val))
    } else {
        (false, None, None, None)
    };

    let curves = EfcCurves {
        demand_intercept: alpha_d,
        demand_slope: beta_d,
        demand_params: vec![alpha_d, beta_d],
        ac_intercept: alpha_c,
        ac_slope: beta_c,
        ac_params: vec![alpha_c, beta_c],
        price_mean: 0.0,
        price_scale: 1.0,
        demand_spec: DemandSpec::Linear,
        cost_spec: AverageCostSpec::Linear,
        admin_load: config.admin_load,
    };
    let outcomes = solve_curve_outcomes(&curves, config)?;

    Ok(Some(EfcCoreFit {
        curves,
        joint_vcov,
        outcomes,
        used_iv,
        first_stage_f,
        first_stage_robust_f,
        first_stage_p_value,
        demand_r2,
        ac_r2,
    }))
}

/// Core point estimation (returns fitted curves, joint stacked sandwich vcov, outcomes, and IV/fit diagnostics).
fn fit_efc_core(data: &EfcDataset, config: &EfcConfig) -> Result<EfcCoreFit> {
    let (n, n_enrolled) = data.validate()?;
    fit_efc_core_validated(data, config, n, n_enrolled)
}

fn fit_efc_core_validated(
    data: &EfcDataset,
    config: &EfcConfig,
    n: usize,
    n_enrolled: usize,
) -> Result<EfcCoreFit> {
    if let Some(fast) = try_fit_efc_core_linear2(data, config, n, n_enrolled)? {
        return Ok(fast);
    }

    let mut enrolled_idx = Vec::with_capacity(n_enrolled);
    let mut enrolled_costs = Vec::with_capacity(n_enrolled);
    for i in 0..n {
        if data.enrolled[i] == 1.0 {
            enrolled_idx.push(i);
            enrolled_costs.push(data.cost[i].unwrap_or(0.0));
        }
    }

    let demeaned_cov_d = demean_covariates_at(&data.covariates, None)?;
    let demeaned_cov_c = match config.covariate_centering {
        CovariateCentering::PopulationMean => demeaned_cov_d.clone(),
        CovariateCentering::EnrolledMean => {
            demean_covariates_at(&data.covariates, Some(&enrolled_idx))?
        }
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
        None,
        d_poly_deg,
        price_mean,
        price_scale,
        &demeaned_cov_d,
    )?;
    let w_c = build_design_matrix(
        &data.price,
        Some(&enrolled_idx),
        c_poly_deg,
        price_mean,
        price_scale,
        &demeaned_cov_c,
    )?;

    let used_iv = data.instruments.is_some();
    // Build and QR-factor the full-sample instrument matrix Z_d once, reusing it for both
    // first-stage diagnostics and demand 2SLS estimation.
    let shared_z_d = if let Some(ref z) = data.instruments {
        let z_d = build_instrument_matrix(z, None, &demeaned_cov_d)?;
        let qr_z = z_d.qr()?;
        Some((z_d, qr_z, z.cols()))
    } else {
        None
    };

    let (first_stage_f, first_stage_robust_f, first_stage_p_value) =
        if let Some((ref z_d, ref qr_z, l_excl)) = shared_z_d {
            let (f_h, f_r, pv) = compute_first_stage_diagnostics_with_qr(
                &data.price,
                z_d,
                qr_z,
                l_excl,
                &demeaned_cov_d,
                &data.cluster_ids,
            )?;
            (Some(f_h), Some(f_r), Some(pv))
        } else {
            (None, None, None)
        };

    let fit_d = match (config.demand_spec, &shared_z_d) {
        (DemandSpec::Linear | DemandSpec::Polynomial { .. }, None) => {
            fit_ols_qr(&w_d, &data.enrolled)?
        }
        (DemandSpec::Linear | DemandSpec::Polynomial { .. }, Some((z_d, qr_z, _))) => {
            fit_2sls_qr_with_qr(&w_d, qr_z, z_d.cols(), &data.enrolled)?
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
            let z_c = build_instrument_matrix(z, Some(&enrolled_idx), &demeaned_cov_c)?;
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
            let z_c = build_instrument_matrix(z, Some(&enrolled_idx), &demeaned_cov_c)?;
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

    let c_d_scale = ((n as f64) / ((n - k_d) as f64)).sqrt();
    let c_c_scale = ((n_enrolled as f64) / ((n_enrolled - k_c) as f64)).sqrt();

    let mut meat = Matrix::zeros(k_tot, k_tot)?;
    let sd_slice = fit_d.scores.as_slice();
    let sc_slice = fit_c.scores.as_slice();
    let meat_data = meat.as_mut_slice();
    if let Some(ref cids) = data.cluster_ids {
        let mut cluster_sums: HashMap<u64, Vec<f64>> = HashMap::new();
        let mut enr_cursor = 0usize;
        for i in 0..n {
            let entry = cluster_sums
                .entry(cids[i])
                .or_insert_with(|| vec![0.0; k_tot]);
            let sd_row = &sd_slice[i * k_d..(i + 1) * k_d];
            for j in 0..k_d {
                entry[j] += sd_row[j];
            }
            if data.enrolled[i] == 1.0 {
                let sc_row = &sc_slice[enr_cursor * k_c..(enr_cursor + 1) * k_c];
                for j in 0..k_c {
                    entry[k_d + j] += sc_row[j];
                }
                enr_cursor += 1;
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
        let mut enr_cursor = 0usize;
        for i in 0..n {
            let sd_row = &sd_slice[i * k_d..(i + 1) * k_d];
            for j in 0..k_d {
                psi[j] = c_d_scale * sd_row[j];
            }
            if data.enrolled[i] == 1.0 {
                let sc_row = &sc_slice[enr_cursor * k_c..(enr_cursor + 1) * k_c];
                for j in 0..k_c {
                    psi[k_d + j] = c_c_scale * sc_row[j];
                }
                enr_cursor += 1;
                for a in 0..k_tot {
                    let pa = psi[a];
                    for b in a..k_tot {
                        meat_data[a * k_tot + b] += pa * psi[b];
                    }
                }
            } else {
                for a in 0..k_d {
                    let pa = psi[a];
                    for b in a..k_d {
                        meat_data[a * k_tot + b] += pa * psi[b];
                    }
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

/// Structure-of-arrays pre-centered observations for L2-resident multiplicity-histogram
/// Linear-Linear 2SLS bootstrap replicates (sequential AVX2-friendly sweep).
struct PackedIvSoA {
    dp: Vec<f64>,
    dz: Vec<f64>,
    y: Vec<f64>,
    dc: Vec<f64>,
    p0: f64,
    c0_enr: f64,
}

impl PackedIvSoA {
    fn build(enrolled: &[f64], price: &[f64], cost_flat: &[f64], z_flat: &[f64]) -> Self {
        let n = enrolled.len();
        let p0 = neumaier_sum(price) / (n as f64);
        let z0 = neumaier_sum(z_flat) / (n as f64);
        let mut c_sum = 0.0_f64;
        let mut c_comp = 0.0_f64;
        let mut n_enr = 0usize;
        for i in 0..n {
            if enrolled[i] == 1.0 {
                neumaier_push(&mut c_sum, &mut c_comp, cost_flat[i]);
                n_enr += 1;
            }
        }
        let c0_enr = if n_enr > 0 {
            (c_sum + c_comp) / (n_enr as f64)
        } else {
            0.0
        };
        let mut dp = Vec::with_capacity(n);
        let mut dz = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut dc = Vec::with_capacity(n);
        for i in 0..n {
            let yi = enrolled[i];
            dp.push(price[i] - p0);
            dz.push(z_flat[i] - z0);
            y.push(yi);
            dc.push(if yi == 1.0 {
                cost_flat[i] - c0_enr
            } else {
                0.0
            });
        }
        Self {
            dp,
            dz,
            y,
            dc,
            p0,
            c0_enr,
        }
    }
}

/// Structure-of-arrays pre-centered observations for L2-resident multiplicity-histogram
/// Linear-Linear OLS bootstrap replicates (sequential AVX2-friendly sweep).
struct PackedOlsSoA {
    dp: Vec<f64>,
    y: Vec<f64>,
    dc: Vec<f64>,
    p0: f64,
    c0_enr: f64,
}

impl PackedOlsSoA {
    fn build(enrolled: &[f64], price: &[f64], cost_flat: &[f64]) -> Self {
        let n = enrolled.len();
        let p0 = neumaier_sum(price) / (n as f64);
        let mut c_sum = 0.0_f64;
        let mut c_comp = 0.0_f64;
        let mut n_enr = 0usize;
        for i in 0..n {
            if enrolled[i] == 1.0 {
                neumaier_push(&mut c_sum, &mut c_comp, cost_flat[i]);
                n_enr += 1;
            }
        }
        let c0_enr = if n_enr > 0 {
            (c_sum + c_comp) / (n_enr as f64)
        } else {
            0.0
        };
        let mut dp = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut dc = Vec::with_capacity(n);
        for i in 0..n {
            let yi = enrolled[i];
            dp.push(price[i] - p0);
            y.push(yi);
            dc.push(if yi == 1.0 {
                cost_flat[i] - c0_enr
            } else {
                0.0
            });
        }
        Self {
            dp,
            y,
            dc,
            p0,
            c0_enr,
        }
    }
}

/// Exact-draw L2-resident multiplicity-histogram Linear-Linear 2SLS bootstrap replicate.
///
/// Draws the exact same `m` indices as `fit_efc_linear_iv_stream` into a compact `u8`
/// histogram (`100 KiB` for `N = 100,000`, fitting inside per-core L2 cache), then sweeps
/// the pre-centered SoA arrays sequentially with 4x-unrolled auto-vectorizable accumulators.
fn fit_efc_linear_iv_hist(
    soa: &PackedIvSoA,
    sampler: &FastUniformRange,
    rng: &mut Rng,
    weights: &mut [u8],
    overflow: &mut Vec<usize>,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let m = soa.dp.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_iv_fast", 4, m));
    }
    overflow.clear();
    let m4 = m & !3;
    let mut k = 0usize;
    while k < m4 {
        let i0 = sampler.sample(rng);
        let i1 = sampler.sample(rng);
        let i2 = sampler.sample(rng);
        let i3 = sampler.sample(rng);
        let w0 = weights[i0];
        if w0 == u8::MAX {
            overflow.push(i0);
        } else {
            weights[i0] = w0 + 1;
        }
        let w1 = weights[i1];
        if w1 == u8::MAX {
            overflow.push(i1);
        } else {
            weights[i1] = w1 + 1;
        }
        let w2 = weights[i2];
        if w2 == u8::MAX {
            overflow.push(i2);
        } else {
            weights[i2] = w2 + 1;
        }
        let w3 = weights[i3];
        if w3 == u8::MAX {
            overflow.push(i3);
        } else {
            weights[i3] = w3 + 1;
        }
        k += 4;
    }
    while k < m {
        let idx = sampler.sample(rng);
        let w = weights[idx];
        if w == u8::MAX {
            overflow.push(idx);
        } else {
            weights[idx] = w + 1;
        }
        k += 1;
    }

    let (mut sp, mut sz, mut sy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut zp, mut zy) = (0.0_f64, 0.0_f64);
    let (mut spc, mut scc) = (0.0_f64, 0.0_f64);
    let (mut zpc, mut zcc) = (0.0_f64, 0.0_f64);

    let dp_s = &soa.dp[..m];
    let dz_s = &soa.dz[..m];
    let y_s = &soa.y[..m];
    let dc_s = &soa.dc[..m];
    let w_s = &mut weights[..m];

    // Bounds-check-free contiguous slice sweep (AVX2/NEON auto-vectorizable).
    for i in 0..m {
        let wi = w_s[i] as f64;
        w_s[i] = 0;
        let dp = dp_s[i];
        let dz = dz_s[i];
        let y = y_s[i];
        let dc = dc_s[i];
        let wy = wi * y;
        let zp_v = dz * dp;
        sp += wi * dp;
        sz += wi * dz;
        sy += wy;
        zp += wi * zp_v;
        zy += wy * dz;
        spc += wy * dp;
        scc += wi * dc;
        zpc += wy * zp_v;
        zcc += wi * dz * dc;
    }
    for &idx in overflow.iter() {
        let dp = dp_s[idx];
        let dz = dz_s[idx];
        let y = y_s[idx];
        let dc = dc_s[idx];
        let zp_v = dz * dp;
        sp += dp;
        sz += dz;
        sy += y;
        zp += zp_v;
        zy += y * dz;
        spc += y * dp;
        scc += dc;
        zpc += y * zp_v;
        zcc += dz * dc;
    }

    finalize_packed_iv(
        m, sy, soa.p0, soa.c0_enr, sp, sz, zp, zy, spc, zy, scc, zpc, zcc, config,
    )
}

/// Exact-draw L2-resident multiplicity-histogram Linear-Linear OLS bootstrap replicate.
fn fit_efc_linear_ols_hist(
    soa: &PackedOlsSoA,
    sampler: &FastUniformRange,
    rng: &mut Rng,
    weights: &mut [u8],
    overflow: &mut Vec<usize>,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let m = soa.dp.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_fast", 4, m));
    }
    overflow.clear();
    let m4 = m & !3;
    let mut k = 0usize;
    while k < m4 {
        let i0 = sampler.sample(rng);
        let i1 = sampler.sample(rng);
        let i2 = sampler.sample(rng);
        let i3 = sampler.sample(rng);
        let w0 = weights[i0];
        if w0 == u8::MAX {
            overflow.push(i0);
        } else {
            weights[i0] = w0 + 1;
        }
        let w1 = weights[i1];
        if w1 == u8::MAX {
            overflow.push(i1);
        } else {
            weights[i1] = w1 + 1;
        }
        let w2 = weights[i2];
        if w2 == u8::MAX {
            overflow.push(i2);
        } else {
            weights[i2] = w2 + 1;
        }
        let w3 = weights[i3];
        if w3 == u8::MAX {
            overflow.push(i3);
        } else {
            weights[i3] = w3 + 1;
        }
        k += 4;
    }
    while k < m {
        let idx = sampler.sample(rng);
        let w = weights[idx];
        if w == u8::MAX {
            overflow.push(idx);
        } else {
            weights[idx] = w + 1;
        }
        k += 1;
    }

    let (mut sp, mut sy) = (0.0_f64, 0.0_f64);
    let (mut pp, mut py) = (0.0_f64, 0.0_f64);
    let (mut scc, mut ppc, mut pcc) = (0.0_f64, 0.0_f64, 0.0_f64);

    let dp_s = &soa.dp[..m];
    let y_s = &soa.y[..m];
    let dc_s = &soa.dc[..m];
    let w_s = &mut weights[..m];

    for i in 0..m {
        let wi = w_s[i] as f64;
        w_s[i] = 0;
        let dp = dp_s[i];
        let y = y_s[i];
        let dc = dc_s[i];
        let wy = wi * y;
        let pp_v = dp * dp;
        sp += wi * dp;
        sy += wy;
        pp += wi * pp_v;
        py += wy * dp;
        scc += wi * dc;
        ppc += wy * pp_v;
        pcc += wi * dp * dc;
    }
    for &idx in overflow.iter() {
        let dp = dp_s[idx];
        let y = y_s[idx];
        let dc = dc_s[idx];
        let pp_v = dp * dp;
        sp += dp;
        sy += y;
        pp += pp_v;
        py += y * dp;
        scc += dc;
        ppc += y * pp_v;
        pcc += dp * dc;
    }

    finalize_packed_ols(m, sy, soa.p0, soa.c0_enr, sp, pp, py, scc, ppc, pcc, config)
}

/// Cache-line-packed (32-byte) pre-centered observation row for single-pass branchless
/// Linear-Linear single-instrument 2SLS bootstrap replicates.
#[repr(C)]
#[derive(Clone, Copy)]
struct EfcIvRow {
    dp: f64,
    dz: f64,
    y: f64,
    dc: f64,
}

/// Cache-line-packed (24-byte) pre-centered observation row for single-pass branchless
/// Linear-Linear OLS bootstrap replicates.
#[repr(C)]
#[derive(Clone, Copy)]
struct EfcOlsRow {
    dp: f64,
    y: f64,
    dc: f64,
}

struct PackedIvData {
    rows: Vec<EfcIvRow>,
    p0: f64,
    c0_enr: f64,
}

impl PackedIvData {
    fn build(enrolled: &[f64], price: &[f64], cost_flat: &[f64], z_flat: &[f64]) -> Self {
        let n = enrolled.len();
        let p0 = neumaier_sum(price) / (n as f64);
        let z0 = neumaier_sum(z_flat) / (n as f64);
        let mut c_sum = 0.0_f64;
        let mut n_enr = 0usize;
        for i in 0..n {
            if enrolled[i] == 1.0 {
                c_sum += cost_flat[i];
                n_enr += 1;
            }
        }
        let c0_enr = if n_enr > 0 {
            c_sum / (n_enr as f64)
        } else {
            0.0
        };
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let y = enrolled[i];
            rows.push(EfcIvRow {
                dp: price[i] - p0,
                dz: z_flat[i] - z0,
                y,
                dc: if y == 1.0 { cost_flat[i] - c0_enr } else { 0.0 },
            });
        }
        Self { rows, p0, c0_enr }
    }
}

struct PackedOlsData {
    rows: Vec<EfcOlsRow>,
    p0: f64,
    c0_enr: f64,
}

impl PackedOlsData {
    fn build(enrolled: &[f64], price: &[f64], cost_flat: &[f64]) -> Self {
        let n = enrolled.len();
        let p0 = neumaier_sum(price) / (n as f64);
        let mut c_sum = 0.0_f64;
        let mut n_enr = 0usize;
        for i in 0..n {
            if enrolled[i] == 1.0 {
                c_sum += cost_flat[i];
                n_enr += 1;
            }
        }
        let c0_enr = if n_enr > 0 {
            c_sum / (n_enr as f64)
        } else {
            0.0
        };
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let y = enrolled[i];
            rows.push(EfcOlsRow {
                dp: price[i] - p0,
                y,
                dc: if y == 1.0 { cost_flat[i] - c0_enr } else { 0.0 },
            });
        }
        Self { rows, p0, c0_enr }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finalize_packed_iv(
    m: usize,
    n_enr_f: f64,
    p0: f64,
    c0_enr: f64,
    sum_dp_d: f64,
    sum_dz_d: f64,
    sum_dzp_d: f64,
    sum_dzy_d: f64,
    sum_dp_c: f64,
    sum_dz_c: f64,
    sum_dc_c: f64,
    sum_dzp_c: f64,
    sum_dzc_c: f64,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let n_enr = n_enr_f as usize;
    if n_enr < 3 || n_enr == m {
        return Err(EinavselError::insufficient_data(
            "efc::boot_iv_fast enrolled",
            3,
            n_enr,
        ));
    }
    let m_f = m as f64;
    let inv_m = 1.0 / m_f;
    let inv_e = 1.0 / n_enr_f;

    let mean_dp_d = sum_dp_d * inv_m;
    let mean_y_d = n_enr_f * inv_m;
    let mean_dz_d = sum_dz_d * inv_m;

    let szp_d = sum_dzp_d - m_f * mean_dz_d * mean_dp_d;
    let szy_d = sum_dzy_d - m_f * mean_dz_d * mean_y_d;

    let mean_dp_c = sum_dp_c * inv_e;
    let mean_dz_c = sum_dz_c * inv_e;
    let mean_dc_c = sum_dc_c * inv_e;

    let szp_c = sum_dzp_c - n_enr_f * mean_dz_c * mean_dp_c;
    let szc_c = sum_dzc_c - n_enr_f * mean_dz_c * mean_dc_c;

    if szp_d.abs() <= 1e-24 || szp_c.abs() <= 1e-24 {
        return Err(EinavselError::singular(
            "efc::boot_iv_fast",
            "zero first-stage covariance in bootstrap sample",
        ));
    }

    let beta_d = szy_d / szp_d;
    let alpha_d = mean_y_d - beta_d * (p0 + mean_dp_d);
    let beta_c = szc_c / szp_c;
    let alpha_c = (c0_enr + mean_dc_c) - beta_c * (p0 + mean_dp_c);

    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) =
        solve_linear_efc_welfare(alpha_d, beta_d, alpha_c, beta_c, config.admin_load, 0.0)?;

    Ok([beta_c, p_eq, q_eq, p_eff, q_eff, dw, s_opt])
}

/// Zero-allocation, single-pass, branchless 4x-unrolled Linear-Linear 2SLS bootstrap
/// streaming directly from `FastUniformRange` (no index buffer, 1 cache-line fetch per draw).
fn fit_efc_linear_iv_stream(
    packed: &PackedIvData,
    sampler: &FastUniformRange,
    rng: &mut Rng,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let rows = &packed.rows;
    let m = rows.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_iv_fast", 4, m));
    }

    let (mut sp0, mut sp1) = (0.0_f64, 0.0_f64);
    let (mut sz0, mut sz1) = (0.0_f64, 0.0_f64);
    let (mut sy0, mut sy1) = (0.0_f64, 0.0_f64);
    let (mut zp0, mut zp1) = (0.0_f64, 0.0_f64);
    let (mut zy0, mut zy1) = (0.0_f64, 0.0_f64);
    let (mut spc0, mut spc1) = (0.0_f64, 0.0_f64);
    let (mut szc0, mut szc1) = (0.0_f64, 0.0_f64);
    let (mut scc0, mut scc1) = (0.0_f64, 0.0_f64);
    let (mut zpc0, mut zpc1) = (0.0_f64, 0.0_f64);
    let (mut zcc0, mut zcc1) = (0.0_f64, 0.0_f64);

    let m4 = m & !3;
    let mut i = 0usize;
    while i < m4 {
        let r0 = rows[sampler.sample(rng)];
        let r1 = rows[sampler.sample(rng)];
        let r2 = rows[sampler.sample(rng)];
        let r3 = rows[sampler.sample(rng)];

        sp0 += r0.dp + r2.dp;
        sp1 += r1.dp + r3.dp;
        sz0 += r0.dz + r2.dz;
        sz1 += r1.dz + r3.dz;
        sy0 += r0.y + r2.y;
        sy1 += r1.y + r3.y;

        let zp_a = r0.dz * r0.dp;
        let zp_b = r1.dz * r1.dp;
        let zp_c = r2.dz * r2.dp;
        let zp_d = r3.dz * r3.dp;
        zp0 += zp_a + zp_c;
        zp1 += zp_b + zp_d;

        let zy_a = r0.dz * r0.y;
        let zy_b = r1.dz * r1.y;
        let zy_c = r2.dz * r2.y;
        let zy_d = r3.dz * r3.y;
        zy0 += zy_a + zy_c;
        zy1 += zy_b + zy_d;

        spc0 += r0.y * r0.dp + r2.y * r2.dp;
        spc1 += r1.y * r1.dp + r3.y * r3.dp;
        szc0 += zy_a + zy_c;
        szc1 += zy_b + zy_d;
        scc0 += r0.dc + r2.dc;
        scc1 += r1.dc + r3.dc;
        zpc0 += r0.y * zp_a + r2.y * zp_c;
        zpc1 += r1.y * zp_b + r3.y * zp_d;
        zcc0 += r0.dz * r0.dc + r2.dz * r2.dc;
        zcc1 += r1.dz * r1.dc + r3.dz * r3.dc;
        i += 4;
    }
    while i < m {
        let r = rows[sampler.sample(rng)];
        sp0 += r.dp;
        sz0 += r.dz;
        sy0 += r.y;
        let zp = r.dz * r.dp;
        let zy = r.dz * r.y;
        zp0 += zp;
        zy0 += zy;
        spc0 += r.y * r.dp;
        szc0 += zy;
        scc0 += r.dc;
        zpc0 += r.y * zp;
        zcc0 += r.dz * r.dc;
        i += 1;
    }

    finalize_packed_iv(
        m,
        sy0 + sy1,
        packed.p0,
        packed.c0_enr,
        sp0 + sp1,
        sz0 + sz1,
        zp0 + zp1,
        zy0 + zy1,
        spc0 + spc1,
        szc0 + szc1,
        scc0 + scc1,
        zpc0 + zpc1,
        zcc0 + zcc1,
        config,
    )
}

/// Zero-allocation, single-pass, branchless 4x-unrolled Linear-Linear 2SLS bootstrap
/// over explicit clustered row indices.
fn fit_efc_linear_iv_indexed(
    packed: &PackedIvData,
    indices: &[usize],
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let rows = &packed.rows;
    let m = indices.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_iv_fast", 4, m));
    }

    let (mut sp0, mut sp1) = (0.0_f64, 0.0_f64);
    let (mut sz0, mut sz1) = (0.0_f64, 0.0_f64);
    let (mut sy0, mut sy1) = (0.0_f64, 0.0_f64);
    let (mut zp0, mut zp1) = (0.0_f64, 0.0_f64);
    let (mut zy0, mut zy1) = (0.0_f64, 0.0_f64);
    let (mut spc0, mut spc1) = (0.0_f64, 0.0_f64);
    let (mut szc0, mut szc1) = (0.0_f64, 0.0_f64);
    let (mut scc0, mut scc1) = (0.0_f64, 0.0_f64);
    let (mut zpc0, mut zpc1) = (0.0_f64, 0.0_f64);
    let (mut zcc0, mut zcc1) = (0.0_f64, 0.0_f64);

    let m4 = m & !3;
    let mut i = 0usize;
    while i < m4 {
        let r0 = rows[indices[i]];
        let r1 = rows[indices[i + 1]];
        let r2 = rows[indices[i + 2]];
        let r3 = rows[indices[i + 3]];

        sp0 += r0.dp + r2.dp;
        sp1 += r1.dp + r3.dp;
        sz0 += r0.dz + r2.dz;
        sz1 += r1.dz + r3.dz;
        sy0 += r0.y + r2.y;
        sy1 += r1.y + r3.y;

        let zp_a = r0.dz * r0.dp;
        let zp_b = r1.dz * r1.dp;
        let zp_c = r2.dz * r2.dp;
        let zp_d = r3.dz * r3.dp;
        zp0 += zp_a + zp_c;
        zp1 += zp_b + zp_d;

        let zy_a = r0.dz * r0.y;
        let zy_b = r1.dz * r1.y;
        let zy_c = r2.dz * r2.y;
        let zy_d = r3.dz * r3.y;
        zy0 += zy_a + zy_c;
        zy1 += zy_b + zy_d;

        spc0 += r0.y * r0.dp + r2.y * r2.dp;
        spc1 += r1.y * r1.dp + r3.y * r3.dp;
        szc0 += zy_a + zy_c;
        szc1 += zy_b + zy_d;
        scc0 += r0.dc + r2.dc;
        scc1 += r1.dc + r3.dc;
        zpc0 += r0.y * zp_a + r2.y * zp_c;
        zpc1 += r1.y * zp_b + r3.y * zp_d;
        zcc0 += r0.dz * r0.dc + r2.dz * r2.dc;
        zcc1 += r1.dz * r1.dc + r3.dz * r3.dc;
        i += 4;
    }
    while i < m {
        let r = rows[indices[i]];
        sp0 += r.dp;
        sz0 += r.dz;
        sy0 += r.y;
        let zp = r.dz * r.dp;
        let zy = r.dz * r.y;
        zp0 += zp;
        zy0 += zy;
        spc0 += r.y * r.dp;
        szc0 += zy;
        scc0 += r.dc;
        zpc0 += r.y * zp;
        zcc0 += r.dz * r.dc;
        i += 1;
    }

    finalize_packed_iv(
        m,
        sy0 + sy1,
        packed.p0,
        packed.c0_enr,
        sp0 + sp1,
        sz0 + sz1,
        zp0 + zp1,
        zy0 + zy1,
        spc0 + spc1,
        szc0 + szc1,
        scc0 + scc1,
        zpc0 + zpc1,
        zcc0 + zcc1,
        config,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finalize_packed_ols(
    m: usize,
    n_enr_f: f64,
    p0: f64,
    c0_enr: f64,
    sum_dp_d: f64,
    sum_dpp_d: f64,
    sum_dpy_d: f64,
    sum_dc_c: f64,
    sum_dpp_c: f64,
    sum_dpc_c: f64,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let n_enr = n_enr_f as usize;
    if n_enr < 3 || n_enr == m {
        return Err(EinavselError::insufficient_data(
            "efc::boot_fast enrolled",
            3,
            n_enr,
        ));
    }
    let m_f = m as f64;
    let inv_m = 1.0 / m_f;
    let inv_e = 1.0 / n_enr_f;

    let mean_dp_d = sum_dp_d * inv_m;
    let mean_y_d = n_enr_f * inv_m;
    let spp_d = sum_dpp_d - m_f * mean_dp_d * mean_dp_d;
    let spy_d = sum_dpy_d - m_f * mean_dp_d * mean_y_d;

    // Notice sum_dp_c == sum_dpy_d because y is binary {0.0, 1.0}!
    let mean_dp_c = sum_dpy_d * inv_e;
    let mean_dc_c = sum_dc_c * inv_e;
    let spp_c = sum_dpp_c - n_enr_f * mean_dp_c * mean_dp_c;
    let spc_c = sum_dpc_c - n_enr_f * mean_dp_c * mean_dc_c;

    if spp_d <= 1e-24 || spp_c <= 1e-24 {
        return Err(EinavselError::singular(
            "efc::boot_fast",
            "zero price variance in bootstrap sample",
        ));
    }

    let beta_d = spy_d / spp_d;
    let alpha_d = mean_y_d - beta_d * (p0 + mean_dp_d);
    let beta_c = spc_c / spp_c;
    let alpha_c = (c0_enr + mean_dc_c) - beta_c * (p0 + mean_dp_c);

    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) =
        solve_linear_efc_welfare(alpha_d, beta_d, alpha_c, beta_c, config.admin_load, 0.0)?;

    Ok([beta_c, p_eq, q_eq, p_eff, q_eff, dw, s_opt])
}

/// Zero-allocation, single-pass, branchless 4x-unrolled Linear-Linear OLS bootstrap
/// streaming directly from `FastUniformRange` (no index buffer, 1 cache-line fetch per draw).
fn fit_efc_linear_ols_stream(
    packed: &PackedOlsData,
    sampler: &FastUniformRange,
    rng: &mut Rng,
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let rows = &packed.rows;
    let m = rows.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_fast", 4, m));
    }

    let (mut sp0, mut sp1) = (0.0_f64, 0.0_f64);
    let (mut sy0, mut sy1) = (0.0_f64, 0.0_f64);
    let (mut pp0, mut pp1) = (0.0_f64, 0.0_f64);
    let (mut py0, mut py1) = (0.0_f64, 0.0_f64);
    let (mut scc0, mut scc1) = (0.0_f64, 0.0_f64);
    let (mut ppc0, mut ppc1) = (0.0_f64, 0.0_f64);
    let (mut pcc0, mut pcc1) = (0.0_f64, 0.0_f64);

    let m4 = m & !3;
    let mut i = 0usize;
    while i < m4 {
        let r0 = rows[sampler.sample(rng)];
        let r1 = rows[sampler.sample(rng)];
        let r2 = rows[sampler.sample(rng)];
        let r3 = rows[sampler.sample(rng)];

        sp0 += r0.dp + r2.dp;
        sp1 += r1.dp + r3.dp;
        sy0 += r0.y + r2.y;
        sy1 += r1.y + r3.y;

        let pp_a = r0.dp * r0.dp;
        let pp_b = r1.dp * r1.dp;
        let pp_c = r2.dp * r2.dp;
        let pp_d = r3.dp * r3.dp;
        pp0 += pp_a + pp_c;
        pp1 += pp_b + pp_d;

        py0 += r0.dp * r0.y + r2.dp * r2.y;
        py1 += r1.dp * r1.y + r3.dp * r3.y;

        scc0 += r0.dc + r2.dc;
        scc1 += r1.dc + r3.dc;
        ppc0 += r0.y * pp_a + r2.y * pp_c;
        ppc1 += r1.y * pp_b + r3.y * pp_d;
        pcc0 += r0.dp * r0.dc + r2.dp * r2.dc;
        pcc1 += r1.dp * r1.dc + r3.dp * r3.dc;
        i += 4;
    }
    while i < m {
        let r = rows[sampler.sample(rng)];
        sp0 += r.dp;
        sy0 += r.y;
        let pp = r.dp * r.dp;
        pp0 += pp;
        py0 += r.dp * r.y;
        scc0 += r.dc;
        ppc0 += r.y * pp;
        pcc0 += r.dp * r.dc;
        i += 1;
    }

    finalize_packed_ols(
        m,
        sy0 + sy1,
        packed.p0,
        packed.c0_enr,
        sp0 + sp1,
        pp0 + pp1,
        py0 + py1,
        scc0 + scc1,
        ppc0 + ppc1,
        pcc0 + pcc1,
        config,
    )
}

/// Zero-allocation, single-pass, branchless 4x-unrolled Linear-Linear OLS bootstrap
/// over explicit clustered row indices.
fn fit_efc_linear_ols_indexed(
    packed: &PackedOlsData,
    indices: &[usize],
    config: &EfcConfig,
) -> Result<[f64; 7]> {
    let rows = &packed.rows;
    let m = indices.len();
    if m < 4 {
        return Err(EinavselError::insufficient_data("efc::boot_fast", 4, m));
    }

    let (mut sp0, mut sp1) = (0.0_f64, 0.0_f64);
    let (mut sy0, mut sy1) = (0.0_f64, 0.0_f64);
    let (mut pp0, mut pp1) = (0.0_f64, 0.0_f64);
    let (mut py0, mut py1) = (0.0_f64, 0.0_f64);
    let (mut scc0, mut scc1) = (0.0_f64, 0.0_f64);
    let (mut ppc0, mut ppc1) = (0.0_f64, 0.0_f64);
    let (mut pcc0, mut pcc1) = (0.0_f64, 0.0_f64);

    let m4 = m & !3;
    let mut i = 0usize;
    while i < m4 {
        let r0 = rows[indices[i]];
        let r1 = rows[indices[i + 1]];
        let r2 = rows[indices[i + 2]];
        let r3 = rows[indices[i + 3]];

        sp0 += r0.dp + r2.dp;
        sp1 += r1.dp + r3.dp;
        sy0 += r0.y + r2.y;
        sy1 += r1.y + r3.y;

        let pp_a = r0.dp * r0.dp;
        let pp_b = r1.dp * r1.dp;
        let pp_c = r2.dp * r2.dp;
        let pp_d = r3.dp * r3.dp;
        pp0 += pp_a + pp_c;
        pp1 += pp_b + pp_d;

        py0 += r0.dp * r0.y + r2.dp * r2.y;
        py1 += r1.dp * r1.y + r3.dp * r3.y;

        scc0 += r0.dc + r2.dc;
        scc1 += r1.dc + r3.dc;
        ppc0 += r0.y * pp_a + r2.y * pp_c;
        ppc1 += r1.y * pp_b + r3.y * pp_d;
        pcc0 += r0.dp * r0.dc + r2.dp * r2.dc;
        pcc1 += r1.dp * r1.dc + r3.dp * r3.dc;
        i += 4;
    }
    while i < m {
        let r = rows[indices[i]];
        sp0 += r.dp;
        sy0 += r.y;
        let pp = r.dp * r.dp;
        pp0 += pp;
        py0 += r.dp * r.y;
        scc0 += r.dc;
        ppc0 += r.y * pp;
        pcc0 += r.dp * r.dc;
        i += 1;
    }

    finalize_packed_ols(
        m,
        sy0 + sy1,
        packed.p0,
        packed.c0_enr,
        sp0 + sp1,
        pp0 + pp1,
        py0 + py1,
        scc0 + scc1,
        ppc0 + ppc1,
        pcc0 + pcc1,
        config,
    )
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
    if config.demand_spec == DemandSpec::Linear && config.cost_spec == AverageCostSpec::Linear {
        let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) = solve_linear_efc_welfare(
            demand_intercept,
            demand_slope,
            ac_intercept,
            ac_slope,
            config.admin_load,
            0.0,
        )?;
        return Ok([ac_slope, p_eq, q_eq, p_eff, q_eff, dw, s_opt]);
    }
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
    if config.demand_spec == DemandSpec::Linear && config.cost_spec == AverageCostSpec::Linear {
        let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) = solve_linear_efc_welfare(
            demand_intercept,
            demand_slope,
            ac_intercept,
            ac_slope,
            config.admin_load,
            0.0,
        )?;
        return Ok([ac_slope, p_eq, q_eq, p_eff, q_eff, dw, s_opt]);
    }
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

    const HIST_BOOTSTRAP_MAX_N: usize = 512_000;
    let use_hist_fast = clusters.is_none() && n <= HIST_BOOTSTRAP_MAX_N;

    // Precompute cache-packed observation rows (or L2-resident SoA arrays for the histogram path)
    // and invariant-divisor RNG sampler once before spawning worker threads.
    let packed_iv_soa = if use_fast_linear_iv && use_hist_fast {
        data.instruments
            .as_ref()
            .map(|zm| PackedIvSoA::build(&data.enrolled, &data.price, &cost_flat, zm.as_slice()))
    } else {
        None
    };
    let packed_ols_soa = if use_fast_linear_ols && use_hist_fast {
        Some(PackedOlsSoA::build(&data.enrolled, &data.price, &cost_flat))
    } else {
        None
    };
    let packed_iv = if use_fast_linear_iv && !use_hist_fast {
        data.instruments
            .as_ref()
            .map(|zm| PackedIvData::build(&data.enrolled, &data.price, &cost_flat, zm.as_slice()))
    } else {
        None
    };
    let packed_ols = if use_fast_linear_ols && !use_hist_fast {
        Some(PackedOlsData::build(
            &data.enrolled,
            &data.price,
            &cost_flat,
        ))
    } else {
        None
    };
    let row_sampler = FastUniformRange::new(n)?;
    let cluster_sampler = if let Some(ref cl) = clusters {
        Some(FastUniformRange::new(cl.len())?)
    } else {
        None
    };

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (t_idx, chunk) in all_draws.chunks_mut(chunk_size).enumerate() {
            let start_rep = t_idx * chunk_size;
            let clusters_ref = &clusters;
            let cfg_ref = &boot_cfg;
            let cost_flat_ref = &cost_flat;
            let z_ref = data.instruments.as_ref();
            let packed_iv_soa_ref = packed_iv_soa.as_ref();
            let packed_ols_soa_ref = packed_ols_soa.as_ref();
            let packed_iv_ref = packed_iv.as_ref();
            let packed_ols_ref = packed_ols.as_ref();
            let cl_sampler = cluster_sampler;
            handles.push(scope.spawn(move || {
                let needs_indices =
                    clusters_ref.is_some() || !(use_fast_linear_ols || use_fast_linear_iv);
                let mut indices = if needs_indices {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                };
                let mut hist_weights =
                    if use_hist_fast && (use_fast_linear_iv || use_fast_linear_ols) {
                        vec![0u8; n]
                    } else {
                        Vec::new()
                    };
                let mut hist_overflow = Vec::new();
                let mut ws = if use_ws_ols || use_ws_2sls {
                    Some(EfcBootWorkspace::new(n, k_d, k_c, l_tot, k_cov))
                } else {
                    None
                };
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let rep = start_rep + offset;
                    let mut rng = Rng::from_seed_and_stream(cfg_ref.bootstrap_seed, rep as u64);

                    if !needs_indices {
                        if let Some(soa_iv) = packed_iv_soa_ref {
                            if let Ok(vals) = fit_efc_linear_iv_hist(
                                soa_iv,
                                &row_sampler,
                                &mut rng,
                                &mut hist_weights,
                                &mut hist_overflow,
                                cfg_ref,
                            ) {
                                *slot = Some(vals);
                            }
                        } else if let Some(soa_ols) = packed_ols_soa_ref {
                            if let Ok(vals) = fit_efc_linear_ols_hist(
                                soa_ols,
                                &row_sampler,
                                &mut rng,
                                &mut hist_weights,
                                &mut hist_overflow,
                                cfg_ref,
                            ) {
                                *slot = Some(vals);
                            }
                        } else if let Some(p_iv) = packed_iv_ref {
                            if let Ok(vals) =
                                fit_efc_linear_iv_stream(p_iv, &row_sampler, &mut rng, cfg_ref)
                            {
                                *slot = Some(vals);
                            }
                        } else if let Some(p_ols) = packed_ols_ref {
                            if let Ok(vals) =
                                fit_efc_linear_ols_stream(p_ols, &row_sampler, &mut rng, cfg_ref)
                            {
                                *slot = Some(vals);
                            }
                        }
                        continue;
                    }

                    indices.clear();
                    if let (Some(cl), Some(cs)) = (clusters_ref, cl_sampler) {
                        let g = cl.len();
                        for _ in 0..g {
                            let pick = cs.sample(&mut rng);
                            indices.extend_from_slice(&cl[pick]);
                        }
                    } else {
                        for _ in 0..n {
                            indices.push(row_sampler.sample(&mut rng));
                        }
                    }

                    if let Some(p_ols) = packed_ols_ref {
                        if let Ok(vals) = fit_efc_linear_ols_indexed(p_ols, &indices, cfg_ref) {
                            *slot = Some(vals);
                        }
                    } else if let Some(p_iv) = packed_iv_ref {
                        if let Ok(vals) = fit_efc_linear_iv_indexed(p_iv, &indices, cfg_ref) {
                            *slot = Some(vals);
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

    let enrolled_idx: Vec<usize> = (0..n).filter(|&i| data.enrolled[i] == 1.0).collect();
    let enrolled_costs: Vec<f64> = enrolled_idx
        .iter()
        .map(|&i| data.cost[i].unwrap_or(0.0))
        .collect();

    let demeaned_cov_c = match config.covariate_centering {
        CovariateCentering::PopulationMean => demean_covariates_at(&data.covariates, None)?,
        CovariateCentering::EnrolledMean => {
            demean_covariates_at(&data.covariates, Some(&enrolled_idx))?
        }
    };
    let c_poly_deg = match config.cost_spec {
        AverageCostSpec::Linear | AverageCostSpec::Exponential => 1,
        AverageCostSpec::Polynomial { degree } => degree,
    };
    let w_c = build_design_matrix(
        &data.price,
        Some(&enrolled_idx),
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
            let z_c = build_instrument_matrix(z, Some(&enrolled_idx), &demeaned_cov_c)?;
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
            let z_c = build_instrument_matrix(z, Some(&enrolled_idx), &demeaned_cov_c)?;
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
    let core = fit_efc_core_validated(data, config, n_obs, n_enrolled)?;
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
