//! Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, AER) structural selection-on-moral-hazard
//! model over exact piecewise-linear insurance contracts.
//!
//! See `docs/MATH_SPEC.md` Section 2 for exact quadratic utilization utility, non-convex
//! multi-segment maximization, CARA certainty-equivalent quadrature, bivariate lognormal
//! Gauss-Hermite MLE/SMLE, and counterfactual welfare decomposition.

use std::thread;

use crate::error::{EinavselError, Result};
use crate::linalg::{dot_unrolled4_raw, Matrix};
use crate::optim::{
    bfgs_minimize_into, central_diff_gradient_into, central_diff_hessian_mut, BfgsConfig,
};
use crate::stats::{
    gauss_hermite_normal, log_sum_exp, neumaier_sum, normal_cdf, normal_two_sided_p,
};

/// Continuous piecewise-linear insurance contract defined by spending kink thresholds and
/// marginal coinsurance rates.
///
/// Covers linear coinsurance plans, commercial deductible / coinsurance / stop-loss plans,
/// and 4-arm Medicare Part D schedules (deductible, initial coverage, donut hole, catastrophic).
#[derive(Debug, Clone)]
pub struct PiecewisePlan {
    /// Human-readable plan identifier (e.g., `"Bronze"`, `"Silver"`, `"PartD-2008"`).
    pub name: String,
    /// Annual enrollee premium $p_j$.
    pub premium: f64,
    /// Strictly increasing interior spending kink thresholds $\tau_1 < \tau_2 < \dots < \tau_{S-1}$
    /// (`len == coinsurance.len() - 1`). Segment $0$ starts at $0$; last segment runs to $+\infty$.
    pub kinks: Vec<f64>,
    /// Marginal out-of-pocket coinsurance rate $\alpha_s \in [0, 1]$ on each segment $s \in \{0, \dots, S-1\}$.
    pub coinsurance: Vec<f64>,
}

impl PiecewisePlan {
    /// Construct a linear coinsurance plan with single rate $\alpha \in [0, 1]$.
    pub fn linear(name: impl Into<String>, premium: f64, coinsurance: f64) -> Result<Self> {
        let plan = Self {
            name: name.into(),
            premium,
            kinks: Vec::new(),
            coinsurance: vec![coinsurance],
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Construct a standard 3-arm commercial health plan (deductible $D$, coinsurance $\alpha$,
    /// out-of-pocket maximum $\bar{C}$).
    pub fn commercial(
        name: impl Into<String>,
        premium: f64,
        deductible: f64,
        coinsurance: f64,
        oop_max: f64,
    ) -> Result<Self> {
        if !deductible.is_finite()
            || !coinsurance.is_finite()
            || !oop_max.is_finite()
            || deductible < 0.0
            || oop_max < deductible
            || !(0.0..=1.0).contains(&coinsurance)
        {
            return Err(EinavselError::invalid_param(
                "commercial_plan",
                "require 0 <= deductible <= oop_max and coinsurance in [0, 1]",
            ));
        }
        let mut kinks = Vec::new();
        let mut rates = Vec::new();
        if deductible > 0.0 {
            rates.push(1.0);
            kinks.push(deductible);
        }
        if coinsurance > 0.0 && oop_max > deductible {
            rates.push(coinsurance);
            let stop_loss_spend = deductible + (oop_max - deductible) / coinsurance;
            kinks.push(stop_loss_spend);
            rates.push(0.0);
        } else {
            rates.push(0.0);
        }
        let plan = Self {
            name: name.into(),
            premium,
            kinks,
            coinsurance: rates,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Construct a 4-arm Medicare Part D standard benefit contract
    /// (deductible $D$, initial coverage limit $ICL$, catastrophic threshold $CAT$).
    #[allow(clippy::too_many_arguments)]
    pub fn medicare_part_d(
        name: impl Into<String>,
        premium: f64,
        deductible: f64,
        icl: f64,
        catastrophic: f64,
        ic_coinsurance: f64,
        gap_coinsurance: f64,
        cat_coinsurance: f64,
    ) -> Result<Self> {
        let plan = Self {
            name: name.into(),
            premium,
            kinks: vec![deductible, icl, catastrophic],
            coinsurance: vec![1.0, ic_coinsurance, gap_coinsurance, cat_coinsurance],
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Validate that thresholds are strictly increasing, finite, and coinsurance rates lie in `[0, 1]`.
    pub fn validate(&self) -> Result<()> {
        if !self.premium.is_finite() {
            return Err(EinavselError::non_finite("PiecewisePlan::premium"));
        }
        if self.coinsurance.is_empty() || self.kinks.len() + 1 != self.coinsurance.len() {
            return Err(EinavselError::dim_mismatch(
                "kinks.len() + 1 == coinsurance.len() >= 1",
                format!(
                    "kinks={}, coinsurance={}",
                    self.kinks.len(),
                    self.coinsurance.len()
                ),
            ));
        }
        let mut prev = 0.0_f64;
        for (idx, &k) in self.kinks.iter().enumerate() {
            if !k.is_finite() || k <= prev {
                return Err(EinavselError::invalid_param(
                    "kinks",
                    format!("kink[{idx}]={k} must be strictly greater than {prev}"),
                ));
            }
            prev = k;
        }
        for (idx, &a) in self.coinsurance.iter().enumerate() {
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(EinavselError::invalid_param(
                    "coinsurance",
                    format!("coinsurance[{idx}]={a} must lie in [0, 1]"),
                ));
            }
        }
        Ok(())
    }

    /// Evaluate exact out-of-pocket cost $c_j(m)$ for total medical spending $m \ge 0$.
    pub fn out_of_pocket(&self, spending: f64) -> Result<f64> {
        if !spending.is_finite() || spending < 0.0 {
            return Err(EinavselError::invalid_param(
                "spending",
                "medical spending must be finite and non-negative",
            ));
        }
        let mut oop = 0.0_f64;
        let mut prev_kink = 0.0_f64;
        for (idx, &kink) in self.kinks.iter().enumerate() {
            if spending <= kink {
                oop += self.coinsurance[idx] * (spending - prev_kink);
                return Ok(oop);
            }
            oop += self.coinsurance[idx] * (kink - prev_kink);
            prev_kink = kink;
        }
        let last_rate = self.coinsurance[self.coinsurance.len() - 1];
        oop += last_rate * (spending - prev_kink);
        Ok(oop)
    }

    fn segment_index(&self, spending: f64) -> usize {
        for (idx, &kink) in self.kinks.iter().enumerate() {
            if spending <= kink {
                return idx;
            }
        }
        self.coinsurance.len() - 1
    }
}

/// Exact ex-post utilization optimum under a [`PiecewisePlan`] given $(\lambda, \omega)$.
#[derive(Debug, Clone, Copy)]
pub struct UtilizationOptimum {
    /// Optimal total medical spending $m^*(j; \lambda, \omega) \ge 0$.
    pub spending: f64,
    /// Enrollee out-of-pocket payment $c_j(m^*)$.
    pub oop_cost: f64,
    /// Insurer claim payment $m^* - c_j(m^*)$.
    pub insurer_cost: f64,
    /// Realized money-metric utility net of baseline wealth $y_i$.
    pub utility_net_wealth: f64,
    /// Active segment index $s \in \{0, \dots, S-1\}$.
    pub segment: usize,
    /// True if $m^*$ lies strictly at an interior kink threshold $\tau_s$.
    pub at_kink: bool,
}

/// Structural parameter vector $\boldsymbol{\Theta}$ of the EFRSC (2013, AER) bivariate
/// selection-on-moral-hazard model.
#[derive(Debug, Clone)]
pub struct MoralHazardParams {
    /// Mean log health risk intercept $\mu_\lambda$.
    pub mu_lambda: f64,
    /// Standard deviation of persistent log health risk $\sigma_\lambda > 0$.
    pub sigma_lambda: f64,
    /// Mean log moral hazard parameter $\mu_\omega$.
    pub mu_omega: f64,
    /// Standard deviation of log moral hazard $\sigma_\omega > 0$.
    pub sigma_omega: f64,
    /// Correlation $\rho_{\lambda\omega} \in (-1, 1)$ between $\ln \mu_{\lambda,i}$ and $\ln \omega_i$.
    pub rho_lambda_omega: f64,
    /// Ex-post realized health-shock dispersion $\sigma_{\epsilon,\lambda} > 0$.
    pub sigma_shock: f64,
    /// Zero-spending probability mass $p_0 \in [0, 1)$.
    pub zero_spend_prob: f64,
    /// Coefficient of absolute risk aversion (CARA) $\psi \ge 0$.
    pub risk_aversion: f64,
    /// Logit choice preference-shock scale $\sigma_\epsilon > 0$.
    pub choice_scale: f64,
    /// Plan-specific non-pecuniary fixed effects $\xi_j$ (length $J$, with $\xi_0 = 0$).
    pub plan_fixed_effects: Vec<f64>,
}

impl MoralHazardParams {
    /// Validate finiteness and parameter domain bounds.
    pub fn validate(&self, n_plans: usize) -> Result<()> {
        if !self.mu_lambda.is_finite()
            || !self.sigma_lambda.is_finite()
            || !self.mu_omega.is_finite()
            || !self.sigma_omega.is_finite()
            || !self.rho_lambda_omega.is_finite()
            || !self.sigma_shock.is_finite()
            || !self.zero_spend_prob.is_finite()
            || !self.risk_aversion.is_finite()
            || !self.choice_scale.is_finite()
        {
            return Err(EinavselError::non_finite("MoralHazardParams"));
        }
        if self.sigma_lambda < 0.0 || self.sigma_omega < 0.0 || self.sigma_shock < 0.0 {
            return Err(EinavselError::invalid_param(
                "sigma",
                "dispersion parameters must be >= 0",
            ));
        }
        if self.rho_lambda_omega.abs() >= 1.0 {
            return Err(EinavselError::invalid_param(
                "rho_lambda_omega",
                "correlation must lie strictly in (-1, 1)",
            ));
        }
        if !(0.0..1.0).contains(&self.zero_spend_prob) {
            return Err(EinavselError::invalid_param(
                "zero_spend_prob",
                "zero_spend_prob must lie in [0, 1)",
            ));
        }
        if self.risk_aversion < 0.0 || self.choice_scale <= 0.0 {
            return Err(EinavselError::invalid_param(
                "risk_aversion/choice_scale",
                "require risk_aversion >= 0 and choice_scale > 0",
            ));
        }
        if self.plan_fixed_effects.len() != n_plans {
            return Err(EinavselError::dim_mismatch(
                format!("plan_fixed_effects length {n_plans}"),
                format!(
                    "plan_fixed_effects length {}",
                    self.plan_fixed_effects.len()
                ),
            ));
        }
        if self.plan_fixed_effects.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite(
                "MoralHazardParams::plan_fixed_effects",
            ));
        }
        Ok(())
    }
}

/// Individual-level choice and realized medical spending dataset for structural MLE/SMLE.
#[derive(Debug, Clone)]
pub struct MoralHazardDataset {
    /// Available contract menu (length $J \ge 2$).
    pub plans: Vec<PiecewisePlan>,
    /// Chosen plan index $j_i \in \{0, \dots, J-1\}$ for each enrollee (length $N$).
    pub chosen_plan: Vec<usize>,
    /// Realized annual total medical spending $m_i \ge 0$ for each enrollee (length $N$).
    pub spending: Vec<f64>,
    /// Optional enrollee covariates $X \in \mathbb{R}^{N \times K}$.
    pub covariates: Option<Matrix>,
}

impl MoralHazardDataset {
    /// Validate plan definitions, plan index bounds, and finite non-negative spending.
    pub fn validate(&self) -> Result<(usize, usize)> {
        let j = self.plans.len();
        if j < 2 {
            return Err(EinavselError::invalid_param(
                "plans",
                "structural moral hazard model requires at least 2 plans",
            ));
        }
        for plan in &self.plans {
            plan.validate()?;
        }
        let n = self.chosen_plan.len();
        if n < 10 {
            return Err(EinavselError::insufficient_data(
                "MoralHazardDataset",
                10,
                n,
            ));
        }
        if self.spending.len() != n {
            return Err(EinavselError::dim_mismatch(
                format!("spending length {n}"),
                format!("spending length {}", self.spending.len()),
            ));
        }
        for i in 0..n {
            if self.chosen_plan[i] >= j {
                return Err(EinavselError::invalid_param(
                    "chosen_plan",
                    format!("row {i} references plan {} >= {j}", self.chosen_plan[i]),
                ));
            }
            let m = self.spending[i];
            if !m.is_finite() || m < 0.0 {
                return Err(EinavselError::invalid_param(
                    "spending",
                    format!("row {i} has invalid spending {m}"),
                ));
            }
        }
        if let Some(ref x) = self.covariates {
            if x.rows() != n {
                return Err(EinavselError::dim_mismatch(
                    format!("covariates rows == {n}"),
                    format!("covariates rows == {}", x.rows()),
                ));
            }
        }
        Ok((n, j))
    }
}

/// Configuration for structural MLE / Gauss-Hermite quadrature and counterfactuals.
#[derive(Debug, Clone)]
pub struct MoralHazardConfig {
    /// Gauss-Hermite quadrature order per latent dimension ($M \times M$ tensor product, default `9`).
    pub gh_order_latent: usize,
    /// Gauss-Hermite quadrature order for ex-post health-shock integration in $CE_j$ (default `11`).
    pub gh_order_shock: usize,
    /// Optional measurement-error standard deviation $\sigma_m$ for smooth spending density (`0.0` = exact).
    pub spending_smooth_sd: f64,
    /// Maximum BFGS iterations for MLE.
    pub max_iter: usize,
    /// Gradient convergence tolerance.
    pub grad_tol: f64,
    /// Number of threads for parallel log-likelihood evaluation (`0` = auto).
    pub num_threads: usize,
}

impl Default for MoralHazardConfig {
    fn default() -> Self {
        Self {
            gh_order_latent: 9,
            gh_order_shock: 11,
            spending_smooth_sd: 0.0,
            max_iter: 200,
            grad_tol: 1e-6,
            num_threads: 0,
        }
    }
}

/// Structural MLE estimation output including asymptotic sandwich covariance and diagnostics.
#[derive(Debug, Clone)]
pub struct MoralHazardMleResult {
    /// Estimated structural parameters $\hat{\boldsymbol{\Theta}}$ (at population covariate means).
    pub params: MoralHazardParams,
    /// Estimated covariate slopes $\hat{\boldsymbol{\beta}}_\lambda \in \mathbb{R}^K$ on $\ln \mu_{\lambda,i}$.
    pub beta_lambda: Vec<f64>,
    /// Estimated covariate slopes $\hat{\boldsymbol{\beta}}_\omega \in \mathbb{R}^K$ on $\ln \omega_i$.
    pub beta_omega: Vec<f64>,
    /// Maximized marginal log-likelihood $\mathcal{L}(\hat{\boldsymbol{\Theta}})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\mathrm{AIC} = 2 k - 2 \mathcal{L}$.
    pub aic: f64,
    /// Bayesian Information Criterion $\mathrm{BIC} = k \ln N - 2 \mathcal{L}$.
    pub bic: f64,
    /// Standard errors from Huber-White sandwich covariance.
    pub std_errors: Vec<f64>,
    /// Standard errors from inverse negative Hessian $(-\widehat{\mathbf{H}})^{-1}$.
    pub hessian_std_errors: Vec<f64>,
    /// Robust sandwich $z$-statistics testing each estimated parameter against zero.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal $p$-values corresponding to `z_stats`.
    pub p_values: Vec<f64>,
    /// Huber-White robust asymptotic covariance matrix $\widehat{\mathbf{V}}_{\text{sand}}$.
    pub vcov_sandwich: Matrix,
    /// Inverse negative Hessian covariance matrix $(-\widehat{\mathbf{H}})^{-1}$.
    pub vcov_hessian: Matrix,
    /// Number of optimizer iterations completed.
    pub iterations: usize,
    /// Whether the MLE optimization converged.
    pub converged: bool,
}

/// Exact closed-form EFRSC (2013, Section II.B) willingness-to-pay and insurer cost decomposition
/// between two linear coinsurance contracts $H$ ($\alpha_H < \alpha_L$) and $L$.
#[derive(Debug, Clone, Copy)]
pub struct LinearCeDecomposition {
    /// Actuarial baseline risk transfer $(\alpha_L - \alpha_H) \mu_\lambda$.
    pub actuarial_risk_transfer: f64,
    /// Private moral-hazard utilization surplus $\frac{1}{2}\omega[(1 - \alpha_H)^2 - (1 - \alpha_L)^2]$.
    pub moral_hazard_surplus: f64,
    /// CARA Gaussian risk-protection surplus $\frac{1}{2}\psi(\alpha_L^2 - \alpha_H^2)\sigma_\lambda^2$.
    pub risk_protection_surplus: f64,
    /// Incremental premium $p_H - p_L$.
    pub premium_differential: f64,
    /// Net certainty-equivalent gain $\Delta CE = CE_H - CE_L$.
    pub net_ce_gain: f64,
    /// Behavioral insurer cost jump from moral hazard $\omega[(1 - \alpha_H)^2 - (1 - \alpha_L)^2]$ ($2\times$ private MH surplus).
    pub behavioral_insurer_cost_jump: f64,
}

/// Compute the exact closed-form EFRSC (2013) certainty-equivalent and behavioral cost decomposition
/// between a more generous linear coinsurance contract `alpha_h` and baseline `alpha_l`.
#[allow(clippy::too_many_arguments)]
pub fn linear_coinsurance_ce_decomposition(
    alpha_h: f64,
    premium_h: f64,
    alpha_l: f64,
    premium_l: f64,
    mu_lambda: f64,
    sigma_lambda_sq: f64,
    omega: f64,
    risk_aversion: f64,
) -> Result<LinearCeDecomposition> {
    if !alpha_h.is_finite()
        || !alpha_l.is_finite()
        || !premium_h.is_finite()
        || !premium_l.is_finite()
        || !mu_lambda.is_finite()
        || !sigma_lambda_sq.is_finite()
        || !omega.is_finite()
        || !risk_aversion.is_finite()
        || !(0.0..=1.0).contains(&alpha_h)
        || !(0.0..=1.0).contains(&alpha_l)
        || sigma_lambda_sq < 0.0
        || omega < 0.0
        || risk_aversion < 0.0
    {
        return Err(EinavselError::invalid_param(
            "linear_coinsurance_ce_decomposition",
            "require finite parameters with coinsurance in [0, 1] and sigma_lambda_sq, omega, risk_aversion >= 0",
        ));
    }
    let actuarial_risk_transfer = (alpha_l - alpha_h) * mu_lambda;
    let gen_diff_sq = (1.0 - alpha_h).powi(2) - (1.0 - alpha_l).powi(2);
    let moral_hazard_surplus = 0.5 * omega * gen_diff_sq;
    let risk_protection_surplus =
        0.5 * risk_aversion * (alpha_l * alpha_l - alpha_h * alpha_h) * sigma_lambda_sq;
    let premium_differential = premium_h - premium_l;
    let net_ce_gain = actuarial_risk_transfer + moral_hazard_surplus + risk_protection_surplus
        - premium_differential;
    let behavioral_insurer_cost_jump = omega * gen_diff_sq;

    Ok(LinearCeDecomposition {
        actuarial_risk_transfer,
        moral_hazard_surplus,
        risk_protection_surplus,
        premium_differential,
        net_ce_gain,
        behavioral_insurer_cost_jump,
    })
}

/// Summary metrics for one counterfactual regime in the EFRSC (2013) decomposition.
#[derive(Debug, Clone)]
pub struct CounterfactualRegimeSummary {
    /// Regime label (e.g. `"FullModel"`, `"HomogeneousMoralHazard"`, `"ZeroCorrelation"`, `"ZeroMoralHazard"`).
    pub label: String,
    /// Enrollment share $s_j$ in each plan.
    pub plan_shares: Vec<f64>,
    /// Mean insurer cost $AC_j$ in each plan.
    pub plan_avg_costs: Vec<f64>,
    /// Competitive equilibrium premiums $P_j^{\text{eq}}$ (if equilibrium solved).
    pub equilibrium_premiums: Vec<f64>,
    /// Population mean total medical spending `E[m]`.
    pub mean_total_spending: f64,
    /// Population mean consumer certainty equivalent `E[CE]`.
    pub mean_certainty_equivalent: f64,
    /// Per-capita social welfare `E[W]`.
    pub social_welfare: f64,
}

/// Complete EFRSC (2013, AER) selection-on-moral-hazard structural decomposition.
#[derive(Debug, Clone)]
pub struct SelectionMoralHazardDecomposition {
    /// Baseline full-model regime.
    pub full_model: CounterfactualRegimeSummary,
    /// Counterfactual shutting down heterogeneity in $\omega_i$ ($\omega_i \equiv \mathbb{E}[\omega_i]$).
    pub homogeneous_omega: CounterfactualRegimeSummary,
    /// Counterfactual shutting down $\rho_{\lambda\omega} = 0$ while retaining $\sigma_\omega > 0$.
    pub zero_correlation: CounterfactualRegimeSummary,
    /// Counterfactual shutting down moral hazard completely ($\omega_i \equiv 0$).
    pub zero_moral_hazard: CounterfactualRegimeSummary,
    /// Share of total adverse selection cost differential attributable to selection on moral hazard.
    pub selection_on_moral_hazard_share: f64,
    /// Incremental welfare loss from selection on moral hazard relative to homogeneous $\omega$.
    pub smh_welfare_loss: f64,
}

/// Solve exact ex-post optimal medical spending $m^*(j; \lambda, \omega)$ across all segments
/// of a potentially non-convex [`PiecewisePlan`].
pub fn optimal_utilization(
    plan: &PiecewisePlan,
    lambda: f64,
    omega: f64,
) -> Result<UtilizationOptimum> {
    plan.validate()?;
    if !lambda.is_finite() || !omega.is_finite() || omega < 0.0 {
        return Err(EinavselError::invalid_param(
            "lambda/omega",
            "lambda must be finite and omega must be finite and >= 0",
        ));
    }

    if omega <= 1e-15 {
        let m_star = lambda.max(0.0);
        let oop = plan.out_of_pocket(m_star)?;
        let seg = plan.segment_index(m_star);
        let at_kink = plan
            .kinks
            .iter()
            .any(|&k| (m_star - k).abs() <= 1e-11 * k.max(1.0));
        return Ok(UtilizationOptimum {
            spending: m_star,
            oop_cost: oop,
            insurer_cost: m_star - oop,
            utility_net_wealth: -plan.premium - oop,
            segment: seg,
            at_kink,
        });
    }

    let n_seg = plan.coinsurance.len();
    let mut best_u = f64::NEG_INFINITY;
    let mut best_m = 0.0_f64;
    let mut best_oop = 0.0_f64;
    let mut best_seg = 0usize;

    for s in 0..n_seg {
        let lo = if s == 0 { 0.0 } else { plan.kinks[s - 1] };
        let hi = if s + 1 < n_seg {
            plan.kinks[s]
        } else {
            f64::INFINITY
        };
        let alpha = plan.coinsurance[s];
        let m_unc = lambda + omega * (1.0 - alpha);
        let m_cand = m_unc.clamp(lo, hi);
        let oop = plan.out_of_pocket(m_cand)?;
        let diff = m_cand - lambda;
        let u = diff - (diff * diff) / (2.0 * omega) - plan.premium - oop;

        // Break ties in favor of smaller spending m.
        if s == 0 {
            best_u = u;
            best_m = m_cand;
            best_oop = oop;
            best_seg = s;
        } else {
            let tie_tol = 1e-13 * (1.0 + best_u.abs());
            if u > best_u + tie_tol || (u >= best_u - tie_tol && m_cand < best_m) {
                best_u = u;
                best_m = m_cand;
                best_oop = oop;
                best_seg = s;
            }
        }
    }

    let at_kink = plan
        .kinks
        .iter()
        .any(|&k| (best_m - k).abs() <= 1e-11 * k.max(1.0));

    Ok(UtilizationOptimum {
        spending: best_m,
        oop_cost: best_oop,
        insurer_cost: best_m - best_oop,
        utility_net_wealth: best_u,
        segment: best_seg,
        at_kink,
    })
}

/// Evaluate exact CARA certainty equivalent $CE_j(\mu_\lambda, \omega, \psi)$ via stabilized
/// Gauss-Hermite quadrature.
///
/// Here `mu_lambda > 0` is the positive conditional mean health shock $\mathbb{E}[\lambda \mid \lambda > 0]$
/// ($\ln \lambda \sim \mathcal{N}(\ln \mu_\lambda - \frac{1}{2}\sigma_{\text{shock}}^2, \sigma_{\text{shock}}^2)$),
/// with discrete zero-spending probability mass `zero_spend_prob`.
pub fn plan_certainty_equivalent(
    plan: &PiecewisePlan,
    mu_lambda: f64,
    sigma_shock: f64,
    zero_spend_prob: f64,
    omega: f64,
    risk_aversion: f64,
    gh_order: usize,
) -> Result<f64> {
    plan.validate()?;
    if !mu_lambda.is_finite()
        || mu_lambda <= 0.0
        || !sigma_shock.is_finite()
        || sigma_shock < 0.0
        || !zero_spend_prob.is_finite()
        || !(0.0..1.0).contains(&zero_spend_prob)
        || !omega.is_finite()
        || omega < 0.0
        || !risk_aversion.is_finite()
        || risk_aversion < 0.0
    {
        return Err(EinavselError::invalid_param(
            "plan_certainty_equivalent",
            "invalid domain for mu_lambda, sigma_shock, zero_spend_prob, omega, or risk_aversion",
        ));
    }
    let (z_nodes, z_weights) = gauss_hermite_normal(gh_order)?;
    plan_ce_with_nodes(
        plan,
        mu_lambda,
        sigma_shock,
        zero_spend_prob,
        omega,
        risk_aversion,
        &z_nodes,
        &z_weights,
    )
}

/// Precomputed flat representation of a validated [`PiecewisePlan`] with cumulative OOP
/// costs at every kink, eliminating validation and O(S) kink scans inside hot MLE/quadrature loops.
struct CompiledPlan {
    premium: f64,
    kinks: Vec<f64>,
    coinsurance: Vec<f64>,
    /// Cumulative out-of-pocket cost at the left endpoint of each segment (`kink_oop[0] == 0.0`).
    kink_oop: Vec<f64>,
}

impl CompiledPlan {
    fn from_plan(plan: &PiecewisePlan) -> Self {
        let n_seg = plan.coinsurance.len();
        let mut kink_oop = Vec::with_capacity(n_seg);
        kink_oop.push(0.0);
        let mut oop = 0.0_f64;
        let mut prev = 0.0_f64;
        for (idx, &kink) in plan.kinks.iter().enumerate() {
            oop += plan.coinsurance[idx] * (kink - prev);
            kink_oop.push(oop);
            prev = kink;
        }
        Self {
            premium: plan.premium,
            kinks: plan.kinks.clone(),
            coinsurance: plan.coinsurance.clone(),
            kink_oop,
        }
    }

    #[inline]
    fn segment_index(&self, spending: f64) -> usize {
        for (idx, &kink) in self.kinks.iter().enumerate() {
            if spending <= kink {
                return idx;
            }
        }
        self.coinsurance.len() - 1
    }

    #[inline]
    fn out_of_pocket_fast(&self, spending: f64) -> f64 {
        let s = self.segment_index(spending);
        let lo = if s == 0 { 0.0 } else { self.kinks[s - 1] };
        self.kink_oop[s] + self.coinsurance[s] * (spending - lo)
    }

    /// Zero-validation, zero-allocation optimal utilization returning `(spending, oop_cost, utility_net_wealth)`.
    #[inline]
    fn optimal_utilization_fast(&self, lambda: f64, omega: f64) -> (f64, f64, f64) {
        if omega <= 1e-15 {
            let m_star = lambda.max(0.0);
            let oop = self.out_of_pocket_fast(m_star);
            return (m_star, oop, -self.premium - oop);
        }

        let n_seg = self.coinsurance.len();
        if n_seg == 1 {
            let alpha = self.coinsurance[0];
            let m_cand = (lambda + omega * (1.0 - alpha)).max(0.0);
            let oop = alpha * m_cand;
            let diff = m_cand - lambda;
            let u = diff - (diff * diff) / (2.0 * omega) - self.premium - oop;
            return (m_cand, oop, u);
        }

        let inv_2omega = 0.5 / omega;
        let mut best_u = f64::NEG_INFINITY;
        let mut best_m = 0.0_f64;
        let mut best_oop = 0.0_f64;

        for s in 0..n_seg {
            let lo = if s == 0 { 0.0 } else { self.kinks[s - 1] };
            let hi = if s + 1 < n_seg {
                self.kinks[s]
            } else {
                f64::INFINITY
            };
            let alpha = self.coinsurance[s];
            let m_cand = (lambda + omega * (1.0 - alpha)).clamp(lo, hi);
            let oop = self.kink_oop[s] + alpha * (m_cand - lo);
            let diff = m_cand - lambda;
            let u = diff - (diff * diff) * inv_2omega - self.premium - oop;

            if s == 0 {
                best_u = u;
                best_m = m_cand;
                best_oop = oop;
            } else {
                let tie_tol = 1e-13 * (1.0 + best_u.abs());
                if u > best_u + tie_tol || (u >= best_u - tie_tol && m_cand < best_m) {
                    best_u = u;
                    best_m = m_cand;
                    best_oop = oop;
                }
            }
        }
        (best_m, best_oop, best_u)
    }
}

/// Reusable scratch buffers for zero-allocation CARA certainty-equivalent quadrature.
struct CeWorkspace {
    utils: Vec<f64>,
    probs: Vec<f64>,
    log_terms: Vec<f64>,
}

impl CeWorkspace {
    fn new(shock_order: usize) -> Self {
        Self {
            utils: Vec::with_capacity(shock_order + 1),
            probs: Vec::with_capacity(shock_order + 1),
            log_terms: Vec::with_capacity(shock_order + 1),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_ce_compiled_ws(
    plan: &CompiledPlan,
    mu_lambda: f64,
    sigma_shock: f64,
    zero_spend_prob: f64,
    omega: f64,
    risk_aversion: f64,
    z_nodes: &[f64],
    z_weights: &[f64],
    ws: &mut CeWorkspace,
) -> Result<f64> {
    ws.utils.clear();
    ws.probs.clear();

    if zero_spend_prob > 0.0 {
        let (_, _, u0) = plan.optimal_utilization_fast(0.0, omega);
        ws.utils.push(u0);
        ws.probs.push(zero_spend_prob);
    }

    let pos_mass = 1.0 - zero_spend_prob;
    let log_mu_shift = mu_lambda.ln() - 0.5 * sigma_shock * sigma_shock;
    for (&z, &w) in z_nodes.iter().zip(z_weights.iter()) {
        let lam = (log_mu_shift + sigma_shock * z).exp();
        let (_, _, u) = plan.optimal_utilization_fast(lam, omega);
        ws.utils.push(u);
        ws.probs.push(pos_mass * w);
    }

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    for &u in &ws.utils {
        if u < u_min {
            u_min = u;
        }
        if u > u_max {
            u_max = u;
        }
    }

    if risk_aversion == 0.0 || risk_aversion * (u_max - u_min) < 1e-7 {
        return Ok(dot_unrolled4_raw(&ws.probs, &ws.utils));
    }

    ws.log_terms.clear();
    for (&p, &u) in ws.probs.iter().zip(ws.utils.iter()) {
        if p > 0.0 {
            ws.log_terms.push(p.ln() - risk_aversion * u);
        }
    }
    let lse = log_sum_exp(&ws.log_terms)?;
    Ok(-lse / risk_aversion)
}

#[allow(clippy::too_many_arguments)]
fn plan_ce_with_nodes(
    plan: &PiecewisePlan,
    mu_lambda: f64,
    sigma_shock: f64,
    zero_spend_prob: f64,
    omega: f64,
    risk_aversion: f64,
    z_nodes: &[f64],
    z_weights: &[f64],
) -> Result<f64> {
    let compiled = CompiledPlan::from_plan(plan);
    let mut ws = CeWorkspace::new(z_nodes.len());
    plan_ce_compiled_ws(
        &compiled,
        mu_lambda,
        sigma_shock,
        zero_spend_prob,
        omega,
        risk_aversion,
        z_nodes,
        z_weights,
        &mut ws,
    )
}

/// Evaluate conditional spending log-density/mass $\ln f(m \mid j, \mu_\lambda, \omega)$
/// with precomputed plan and zero heap allocations in the inner quadrature loop.
#[allow(clippy::too_many_arguments)]
fn log_spending_likelihood_compiled(
    plan: &CompiledPlan,
    spending: f64,
    log_mu_shift: f64,
    sigma_shock: f64,
    inv_sig: f64,
    log_pos_over_sig: f64,
    zero_spend_prob: f64,
    omega: f64,
    smooth_sd: f64,
    z_nodes: &[f64],
    z_weights: &[f64],
    smooth_terms: &mut Vec<f64>,
) -> Result<f64> {
    if smooth_sd > 0.0 {
        let inv_sd = 1.0 / smooth_sd;
        let log_norm = -smooth_sd.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
        smooth_terms.clear();
        if zero_spend_prob > 0.0 {
            let (m0, _, _) = plan.optimal_utilization_fast(0.0, omega);
            let z = (spending - m0) * inv_sd;
            smooth_terms.push(zero_spend_prob.ln() + log_norm - 0.5 * z * z);
        }
        let pos_mass = 1.0 - zero_spend_prob;
        for (&zn, &w) in z_nodes.iter().zip(z_weights.iter()) {
            let lam = (log_mu_shift + sigma_shock * zn).exp();
            let (m_opt, _, _) = plan.optimal_utilization_fast(lam, omega);
            let z = (spending - m_opt) * inv_sd;
            smooth_terms.push((pos_mass * w).ln() + log_norm - 0.5 * z * z);
        }
        return log_sum_exp(smooth_terms);
    }

    let pos_mass = 1.0 - zero_spend_prob;

    let cdf_lambda = |lam: f64| -> Result<f64> {
        if lam < 0.0 {
            return Ok(0.0);
        }
        if lam == 0.0 {
            return Ok(zero_spend_prob);
        }
        let z = (lam.ln() - log_mu_shift) * inv_sig;
        Ok(zero_spend_prob + pos_mass * normal_cdf(z)?)
    };

    // Strict left-limit F_lambda(lam^-) = Pr(lambda < lam) so point mass p_0 at lambda = 0
    // is included whenever a convex kink's bunching interval [lam_lo, lam_hi] contains 0.
    let cdf_lambda_left = |lam: f64| -> Result<f64> {
        if lam <= 0.0 {
            return Ok(0.0);
        }
        let z = (lam.ln() - log_mu_shift) * inv_sig;
        Ok(zero_spend_prob + pos_mass * normal_cdf(z)?)
    };

    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
    let log_pdf_lambda = |lam: f64| -> f64 {
        let ln_lam = lam.ln();
        let z = (ln_lam - log_mu_shift) * inv_sig;
        log_pos_over_sig - ln_lam - HALF_LN_2PI - 0.5 * z * z
    };

    if spending <= 1e-10 {
        let (m0, _, _) = plan.optimal_utilization_fast(0.0, omega);
        if m0 <= 1e-10 {
            let p_zero = zero_spend_prob.max(1e-300);
            return Ok(p_zero.ln());
        }
        // Zero spending is unreachable at (plan, omega) when optimal_utilization(0, omega) > 0.
        let scale = m0.max(1.0);
        let p_zero = zero_spend_prob.max(1e-300);
        return Ok(p_zero.ln() - 50.0 * (m0 / scale).powi(2));
    }

    for (k_idx, &kink) in plan.kinks.iter().enumerate() {
        if (spending - kink).abs() <= 1e-6 * kink.max(1.0) {
            let a_lo = plan.coinsurance[k_idx];
            let a_hi = plan.coinsurance[k_idx + 1];
            if a_hi > a_lo + 1e-12 {
                let lam_lo = kink - omega * (1.0 - a_lo);
                let lam_hi = kink - omega * (1.0 - a_hi);
                let mass = (cdf_lambda(lam_hi)? - cdf_lambda_left(lam_lo)?).max(1e-300);
                return Ok(mass.ln());
            }
        }
    }

    let seg = plan.segment_index(spending);
    let alpha = plan.coinsurance[seg];
    let lam = spending - omega * (1.0 - alpha);
    let scale = spending.max(1.0);
    if lam > 1e-9 {
        let (m_opt, _, _) = plan.optimal_utilization_fast(lam, omega);
        let gap = (m_opt - spending).abs();
        if gap <= 1e-6 * scale {
            Ok(log_pdf_lambda(lam))
        } else {
            Ok(log_pdf_lambda(lam) - 50.0 * (gap / scale).powi(2))
        }
    } else {
        let lam_floor = 1e-3 * scale;
        Ok(log_pdf_lambda(lam_floor) - ((lam_floor - lam) / scale).powi(2) * 50.0)
    }
}

/// Mapping between unconstrained optimization vector `u` and structured [`MoralHazardParams`]
/// plus optional covariate slope vectors `beta_lambda` and `beta_omega`.
struct ParamMapping {
    n_plans: usize,
    n_cov: usize,
    estimate_zero_prob: bool,
    estimate_risk_aversion: bool,
    fixed_zero_prob: f64,
    fixed_risk_aversion: f64,
}

impl ParamMapping {
    fn from_initial(initial: &MoralHazardParams, data: &MoralHazardDataset) -> Self {
        let has_zeros = data.spending.iter().any(|&m| m <= 1e-10);
        let estimate_zero_prob = has_zeros || initial.zero_spend_prob > 0.0;
        let estimate_risk_aversion = initial.risk_aversion > 0.0;
        let n_cov = data.covariates.as_ref().map_or(0, Matrix::cols);
        Self {
            n_plans: data.plans.len(),
            n_cov,
            estimate_zero_prob,
            estimate_risk_aversion,
            fixed_zero_prob: initial.zero_spend_prob,
            fixed_risk_aversion: initial.risk_aversion,
        }
    }

    fn pack(&self, p: &MoralHazardParams) -> Vec<f64> {
        let mut u = Vec::with_capacity(8 + self.n_plans + 2 * self.n_cov);
        u.push(p.mu_lambda);
        u.push(p.sigma_lambda.max(1e-4).ln());
        u.push(p.mu_omega);
        u.push(p.sigma_omega.max(1e-4).ln());
        u.push((p.rho_lambda_omega / 0.9999).clamp(-0.999, 0.999).atanh());
        u.push(p.sigma_shock.max(1e-4).ln());
        if self.estimate_zero_prob {
            let zp = p.zero_spend_prob.clamp(1e-5, 1.0 - 1e-5);
            u.push((zp / (1.0 - zp)).ln());
        }
        if self.estimate_risk_aversion {
            u.push(p.risk_aversion.max(1e-7).ln());
        }
        u.push(p.choice_scale.max(1e-4).ln());
        u.extend_from_slice(&p.plan_fixed_effects[1..self.n_plans]);
        // Initialize optional demeaned covariate slopes (beta_lambda, beta_omega) at 0.0.
        u.extend(std::iter::repeat_n(0.0, 2 * self.n_cov));
        u
    }

    /// Unpack unconstrained vector `u` into preallocated `params`, `beta_lambda`, `beta_omega`
    /// without allocating any heap vectors.
    fn unpack_into(
        &self,
        u: &[f64],
        params: &mut MoralHazardParams,
        beta_lambda: &mut [f64],
        beta_omega: &mut [f64],
    ) {
        let mut idx = 0usize;
        params.mu_lambda = u[idx];
        idx += 1;
        params.sigma_lambda = u[idx].clamp(-12.0, 4.0).exp();
        idx += 1;
        params.mu_omega = u[idx];
        idx += 1;
        params.sigma_omega = u[idx].clamp(-12.0, 4.0).exp();
        idx += 1;
        params.rho_lambda_omega = 0.9999 * u[idx].clamp(-8.0, 8.0).tanh();
        idx += 1;
        params.sigma_shock = u[idx].clamp(-12.0, 4.0).exp();
        idx += 1;
        params.zero_spend_prob = if self.estimate_zero_prob {
            let v = u[idx].clamp(-18.0, 18.0);
            idx += 1;
            if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let e = v.exp();
                e / (1.0 + e)
            }
        } else {
            self.fixed_zero_prob
        };
        params.risk_aversion = if self.estimate_risk_aversion {
            let v = u[idx].clamp(-20.0, 4.0).exp();
            idx += 1;
            v
        } else {
            self.fixed_risk_aversion
        };
        params.choice_scale = u[idx].clamp(-10.0, 12.0).exp();
        idx += 1;
        params.plan_fixed_effects[0] = 0.0;
        for slot in &mut params.plan_fixed_effects[1..self.n_plans] {
            *slot = u[idx];
            idx += 1;
        }
        for slot in beta_lambda.iter_mut().take(self.n_cov) {
            *slot = u[idx].clamp(-10.0, 10.0);
            idx += 1;
        }
        for slot in beta_omega.iter_mut().take(self.n_cov) {
            *slot = u[idx].clamp(-10.0, 10.0);
            idx += 1;
        }
    }

    fn unpack_all(&self, u: &[f64]) -> (MoralHazardParams, Vec<f64>, Vec<f64>) {
        let mut params = MoralHazardParams {
            mu_lambda: 0.0,
            sigma_lambda: 1.0,
            mu_omega: 0.0,
            sigma_omega: 1.0,
            rho_lambda_omega: 0.0,
            sigma_shock: 1.0,
            zero_spend_prob: self.fixed_zero_prob,
            risk_aversion: self.fixed_risk_aversion,
            choice_scale: 1.0,
            plan_fixed_effects: vec![0.0; self.n_plans],
        };
        let mut beta_lambda = vec![0.0; self.n_cov];
        let mut beta_omega = vec![0.0; self.n_cov];
        self.unpack_into(u, &mut params, &mut beta_lambda, &mut beta_omega);
        (params, beta_lambda, beta_omega)
    }

    /// Structural parameter values in the exact order corresponding to `u` and `std_errors`.
    fn structural_vector(&self, u: &[f64]) -> Vec<f64> {
        let (p, bl, bo) = self.unpack_all(u);
        let mut out = Vec::with_capacity(u.len());
        out.push(p.mu_lambda);
        out.push(p.sigma_lambda);
        out.push(p.mu_omega);
        out.push(p.sigma_omega);
        out.push(p.rho_lambda_omega);
        out.push(p.sigma_shock);
        if self.estimate_zero_prob {
            out.push(p.zero_spend_prob);
        }
        if self.estimate_risk_aversion {
            out.push(p.risk_aversion);
        }
        out.push(p.choice_scale);
        out.extend_from_slice(&p.plan_fixed_effects[1..self.n_plans]);
        out.extend_from_slice(&bl);
        out.extend_from_slice(&bo);
        out
    }

    /// Diagonal transformation derivatives $\partial \Theta_k / \partial u_k$.
    fn jacobian_diag(&self, u: &[f64]) -> Vec<f64> {
        let (p, _, _) = self.unpack_all(u);
        let mut d = Vec::with_capacity(u.len());
        d.push(1.0); // mu_lambda
        d.push(p.sigma_lambda); // exp
        d.push(1.0); // mu_omega
        d.push(p.sigma_omega); // exp
        let th = u[4].clamp(-8.0, 8.0).tanh();
        d.push(0.9999 * (1.0 - th * th)); // 0.9999 * sech^2
        d.push(p.sigma_shock); // exp
        if self.estimate_zero_prob {
            d.push(p.zero_spend_prob * (1.0 - p.zero_spend_prob));
        }
        if self.estimate_risk_aversion {
            d.push(p.risk_aversion);
        }
        d.push(p.choice_scale); // exp
        d.extend(std::iter::repeat_n(1.0, self.n_plans.saturating_sub(1)));
        d.extend(std::iter::repeat_n(1.0, 2 * self.n_cov));
        d
    }
}

fn demean_mh_covariates(cov: &Option<Matrix>) -> Result<Option<Matrix>> {
    let Some(x) = cov else {
        return Ok(None);
    };
    let n = x.rows();
    let k = x.cols();
    if k == 0 {
        return Ok(None);
    }
    let mut out = Matrix::zeros(n, k)?;
    let mut col = vec![0.0; n];
    for c in 0..k {
        for (r, slot) in col.iter_mut().enumerate() {
            *slot = x.get(r, c)?;
        }
        let mean = neumaier_sum(&col) / (n as f64);
        for (r, &val) in col.iter().enumerate() {
            out.set(r, c, val - mean)?;
        }
    }
    Ok(Some(out))
}

/// Reusable scratch buffers for zero-allocation structural MLE log-likelihood evaluation.
struct MleEvalScratch {
    params: MoralHazardParams,
    beta_lambda: Vec<f64>,
    beta_omega: Vec<f64>,
    grid_log_mu_shift: Vec<f64>,
    grid_omega: Vec<f64>,
    grid_log_w: Vec<f64>,
    grid_log_pchoice: Vec<f64>,
    ce_buf: Vec<f64>,
    ce_ws: CeWorkspace,
    shift_lam: Vec<f64>,
    shift_om: Vec<f64>,
    ll_vec: Vec<f64>,
    terms: Vec<f64>,
    smooth_terms: Vec<f64>,
    grad_work: Vec<f64>,
}

impl MleEvalScratch {
    fn new(
        n: usize,
        j_plans: usize,
        n_cov: usize,
        dim: usize,
        lat_order: usize,
        shock_order: usize,
    ) -> Self {
        let m2 = lat_order * lat_order;
        Self {
            params: MoralHazardParams {
                mu_lambda: 0.0,
                sigma_lambda: 1.0,
                mu_omega: 0.0,
                sigma_omega: 1.0,
                rho_lambda_omega: 0.0,
                sigma_shock: 1.0,
                zero_spend_prob: 0.0,
                risk_aversion: 0.0,
                choice_scale: 1.0,
                plan_fixed_effects: vec![0.0; j_plans],
            },
            beta_lambda: vec![0.0; n_cov],
            beta_omega: vec![0.0; n_cov],
            grid_log_mu_shift: vec![0.0; m2],
            grid_omega: vec![0.0; m2],
            grid_log_w: vec![0.0; m2],
            grid_log_pchoice: vec![0.0; m2 * j_plans],
            ce_buf: vec![0.0; j_plans],
            ce_ws: CeWorkspace::new(shock_order),
            shift_lam: if n_cov > 0 { vec![0.0; n] } else { Vec::new() },
            shift_om: if n_cov > 0 { vec![0.0; n] } else { Vec::new() },
            ll_vec: vec![0.0; n],
            terms: vec![0.0; m2],
            smooth_terms: Vec::with_capacity(shock_order + 1),
            grad_work: vec![0.0; dim],
        }
    }
}

/// Evaluate per-enrollee marginal log-likelihood vector into `scratch.ll_vec`
/// using precompiled plans and `MleEvalScratch` (eliminating per-evaluation heap allocations).
#[allow(clippy::too_many_arguments)]
fn eval_individual_log_likelihoods_into(
    data: &MoralHazardDataset,
    compiled_plans: &[CompiledPlan],
    demeaned_cov: &Option<Matrix>,
    config: &MoralHazardConfig,
    lat_nodes: &[f64],
    lat_weights: &[f64],
    shock_nodes: &[f64],
    shock_weights: &[f64],
    scratch: &mut MleEvalScratch,
) -> Result<()> {
    let m = lat_nodes.len();
    let m2 = m * m;
    let j_plans = compiled_plans.len();
    let n = data.chosen_plan.len();
    let params = &scratch.params;

    let chol_22 = (1.0 - params.rho_lambda_omega * params.rho_lambda_omega)
        .max(1e-12)
        .sqrt();
    let sig = params.sigma_shock.max(1e-6);
    let inv_sig = 1.0 / sig;
    let half_sig2 = 0.5 * sig * sig;
    let pos_mass = 1.0 - params.zero_spend_prob;
    let log_pos_over_sig = pos_mass.ln() - sig.ln();

    // Covariate-shifted individual path when K > 0 covariates are supplied.
    if let Some(ref x_mat) = demeaned_cov {
        let k_cov = x_mat.cols();
        if k_cov > 0 {
            let x_data = x_mat.as_slice();
            for i in 0..n {
                let x_row = &x_data[i * k_cov..(i + 1) * k_cov];
                scratch.shift_lam[i] = dot_unrolled4_raw(x_row, &scratch.beta_lambda);
                scratch.shift_om[i] = dot_unrolled4_raw(x_row, &scratch.beta_omega);
            }

            let eval_one = |i: usize,
                            shift_l: f64,
                            shift_o: f64,
                            terms: &mut [f64],
                            ce_buf: &mut [f64],
                            ce_ws: &mut CeWorkspace,
                            smooth_terms: &mut Vec<f64>|
             -> Result<f64> {
                let plan_idx = data.chosen_plan[i];
                let plan = &compiled_plans[plan_idx];
                let spend = data.spending[i];
                let base_l = params.mu_lambda + shift_l;
                let base_o = params.mu_omega + shift_o;
                for a in 0..m {
                    let za = lat_nodes[a];
                    let wa = lat_weights[a];
                    for b in 0..m {
                        let zb = lat_nodes[b];
                        let wb = lat_weights[b];
                        let g_idx = a * m + b;
                        let log_mu_l = (base_l + params.sigma_lambda * za).clamp(-15.0, 20.0);
                        let mu_l = log_mu_l.exp();
                        let om = (base_o
                            + params.sigma_omega * (params.rho_lambda_omega * za + chol_22 * zb))
                            .clamp(-15.0, 20.0)
                            .exp();
                        for j in 0..j_plans {
                            let ce = plan_ce_compiled_ws(
                                &compiled_plans[j],
                                mu_l,
                                params.sigma_shock,
                                params.zero_spend_prob,
                                om,
                                params.risk_aversion,
                                shock_nodes,
                                shock_weights,
                                ce_ws,
                            )?;
                            ce_buf[j] = (ce + params.plan_fixed_effects[j]) / params.choice_scale;
                        }
                        let denom = log_sum_exp(ce_buf)?;
                        let lp_choice = ce_buf[plan_idx] - denom;
                        let lp_spend = log_spending_likelihood_compiled(
                            plan,
                            spend,
                            log_mu_l - half_sig2,
                            params.sigma_shock,
                            inv_sig,
                            log_pos_over_sig,
                            params.zero_spend_prob,
                            om,
                            config.spending_smooth_sd,
                            shock_nodes,
                            shock_weights,
                            smooth_terms,
                        )?;
                        terms[g_idx] = (wa * wb).ln() + lp_choice + lp_spend;
                    }
                }
                log_sum_exp(terms)
            };

            let n_threads = if config.num_threads == 0 {
                thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1)
                    .min(n.div_ceil(16).max(1))
            } else {
                config.num_threads.min(n).max(1)
            };

            if n_threads <= 1 || n < 32 {
                for i in 0..n {
                    scratch.ll_vec[i] = eval_one(
                        i,
                        scratch.shift_lam[i],
                        scratch.shift_om[i],
                        &mut scratch.terms,
                        &mut scratch.ce_buf,
                        &mut scratch.ce_ws,
                        &mut scratch.smooth_terms,
                    )?;
                }
                return Ok(());
            }

            let chunk_size = n.div_ceil(n_threads);
            let mut err_flag: Option<String> = None;
            let shift_lam_ref = &scratch.shift_lam;
            let shift_om_ref = &scratch.shift_om;
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads);
                for (t_idx, chunk) in scratch.ll_vec.chunks_mut(chunk_size).enumerate() {
                    let start = t_idx * chunk_size;
                    handles.push(scope.spawn(move || -> Result<()> {
                        let mut terms = vec![0.0_f64; m2];
                        let mut ce_buf = vec![0.0_f64; j_plans];
                        let mut ce_ws = CeWorkspace::new(shock_nodes.len());
                        let mut smooth_terms = Vec::with_capacity(shock_nodes.len() + 1);
                        for (off, slot) in chunk.iter_mut().enumerate() {
                            let idx = start + off;
                            *slot = eval_one(
                                idx,
                                shift_lam_ref[idx],
                                shift_om_ref[idx],
                                &mut terms,
                                &mut ce_buf,
                                &mut ce_ws,
                                &mut smooth_terms,
                            )?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if err_flag.is_none() {
                                err_flag = Some(e.to_string());
                            }
                        }
                        Err(_) => {
                            if err_flag.is_none() {
                                err_flag = Some(String::from("worker thread panicked"));
                            }
                        }
                    }
                }
            });
            if let Some(msg) = err_flag {
                return Err(EinavselError::numerical(
                    "moral_hazard::eval_individual_log_likelihoods::cov",
                    msg,
                ));
            }
            return Ok(());
        }
    }

    // Precompute latent grid into preallocated scratch slices (zero allocations).
    for a in 0..m {
        let za = lat_nodes[a];
        let wa = lat_weights[a];
        for b in 0..m {
            let zb = lat_nodes[b];
            let wb = lat_weights[b];
            let g_idx = a * m + b;

            let log_mu_l = (params.mu_lambda + params.sigma_lambda * za).clamp(-15.0, 20.0);
            let log_om = (params.mu_omega
                + params.sigma_omega * (params.rho_lambda_omega * za + chol_22 * zb))
                .clamp(-15.0, 20.0);
            let mu_l = log_mu_l.exp();
            let om = log_om.exp();

            scratch.grid_log_mu_shift[g_idx] = log_mu_l - half_sig2;
            scratch.grid_omega[g_idx] = om;
            scratch.grid_log_w[g_idx] = (wa * wb).ln();

            for j in 0..j_plans {
                let ce = plan_ce_compiled_ws(
                    &compiled_plans[j],
                    mu_l,
                    params.sigma_shock,
                    params.zero_spend_prob,
                    om,
                    params.risk_aversion,
                    shock_nodes,
                    shock_weights,
                    &mut scratch.ce_ws,
                )?;
                scratch.ce_buf[j] = (ce + params.plan_fixed_effects[j]) / params.choice_scale;
            }
            let denom = log_sum_exp(&scratch.ce_buf)?;
            for j in 0..j_plans {
                scratch.grid_log_pchoice[g_idx * j_plans + j] = scratch.ce_buf[j] - denom;
            }
        }
    }

    let n_threads = if config.num_threads == 0 {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n.div_ceil(64).max(1))
    } else {
        config.num_threads.min(n).max(1)
    };

    if n_threads <= 1 || n < 128 {
        for i in 0..n {
            let plan_idx = data.chosen_plan[i];
            let plan = &compiled_plans[plan_idx];
            let spend = data.spending[i];
            for g in 0..m2 {
                let lp_choice = scratch.grid_log_pchoice[g * j_plans + plan_idx];
                let lp_spend = log_spending_likelihood_compiled(
                    plan,
                    spend,
                    scratch.grid_log_mu_shift[g],
                    params.sigma_shock,
                    inv_sig,
                    log_pos_over_sig,
                    params.zero_spend_prob,
                    scratch.grid_omega[g],
                    config.spending_smooth_sd,
                    shock_nodes,
                    shock_weights,
                    &mut scratch.smooth_terms,
                )?;
                scratch.terms[g] = scratch.grid_log_w[g] + lp_choice + lp_spend;
            }
            scratch.ll_vec[i] = log_sum_exp(&scratch.terms)?;
        }
        return Ok(());
    }

    let chunk_size = n.div_ceil(n_threads);
    let mut err_flag: Option<String> = None;

    let g_lms = &scratch.grid_log_mu_shift;
    let g_om = &scratch.grid_omega;
    let g_lw = &scratch.grid_log_w;
    let g_lp = &scratch.grid_log_pchoice;
    let sigma_shock = params.sigma_shock;
    let zero_spend_prob = params.zero_spend_prob;

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let chosen_ref = &data.chosen_plan;
        let spend_ref = &data.spending;

        for (t_idx, chunk) in scratch.ll_vec.chunks_mut(chunk_size).enumerate() {
            let start = t_idx * chunk_size;
            handles.push(scope.spawn(move || -> Result<()> {
                let mut terms = vec![0.0_f64; m2];
                let mut smooth_terms = Vec::with_capacity(shock_nodes.len() + 1);
                for (off, slot) in chunk.iter_mut().enumerate() {
                    let i = start + off;
                    let plan_idx = chosen_ref[i];
                    let plan = &compiled_plans[plan_idx];
                    let spend = spend_ref[i];
                    for g in 0..m2 {
                        let lp_choice = g_lp[g * j_plans + plan_idx];
                        let lp_spend = log_spending_likelihood_compiled(
                            plan,
                            spend,
                            g_lms[g],
                            sigma_shock,
                            inv_sig,
                            log_pos_over_sig,
                            zero_spend_prob,
                            g_om[g],
                            config.spending_smooth_sd,
                            shock_nodes,
                            shock_weights,
                            &mut smooth_terms,
                        )?;
                        terms[g] = g_lw[g] + lp_choice + lp_spend;
                    }
                    *slot = log_sum_exp(&terms)?;
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if err_flag.is_none() {
                        err_flag = Some(e.to_string());
                    }
                }
                Err(_) => {
                    if err_flag.is_none() {
                        err_flag = Some(String::from("worker thread panicked"));
                    }
                }
            }
        }
    });

    if let Some(msg) = err_flag {
        return Err(EinavselError::numerical(
            "moral_hazard::eval_individual_log_likelihoods",
            msg,
        ));
    }
    Ok(())
}

/// Estimate the EFRSC (2013, AER) structural selection-on-moral-hazard model by bivariate
/// Gauss-Hermite maximum likelihood.
pub fn estimate_moral_hazard_mle(
    data: &MoralHazardDataset,
    initial: &MoralHazardParams,
    config: &MoralHazardConfig,
) -> Result<MoralHazardMleResult> {
    let (n, j_plans) = data.validate()?;
    initial.validate(j_plans)?;
    if config.gh_order_latent == 0 || config.gh_order_shock == 0 {
        return Err(EinavselError::invalid_param(
            "gh_order",
            "Gauss-Hermite orders must be >= 1",
        ));
    }
    if !config.spending_smooth_sd.is_finite() || config.spending_smooth_sd < 0.0 {
        return Err(EinavselError::invalid_param(
            "spending_smooth_sd",
            "spending_smooth_sd must be finite and >= 0",
        ));
    }
    if config.max_iter == 0 || !config.grad_tol.is_finite() || config.grad_tol <= 0.0 {
        return Err(EinavselError::invalid_param(
            "max_iter/grad_tol",
            "require max_iter >= 1 and finite grad_tol > 0",
        ));
    }

    let (lat_nodes, lat_weights) = gauss_hermite_normal(config.gh_order_latent)?;
    let (shock_nodes, shock_weights) = gauss_hermite_normal(config.gh_order_shock)?;
    let demeaned_cov = demean_mh_covariates(&data.covariates)?;
    let compiled_plans: Vec<CompiledPlan> =
        data.plans.iter().map(CompiledPlan::from_plan).collect();

    let mapping = ParamMapping::from_initial(initial, data);
    let u0 = mapping.pack(initial);
    let dim = u0.len();

    let mut scratch = MleEvalScratch::new(
        n,
        j_plans,
        mapping.n_cov,
        dim,
        lat_nodes.len(),
        shock_nodes.len(),
    );

    let eval_neg_ll = |u: &[f64], sc: &mut MleEvalScratch| -> Result<f64> {
        mapping.unpack_into(u, &mut sc.params, &mut sc.beta_lambda, &mut sc.beta_omega);
        eval_individual_log_likelihoods_into(
            data,
            &compiled_plans,
            &demeaned_cov,
            config,
            &lat_nodes,
            &lat_weights,
            &shock_nodes,
            &shock_weights,
            sc,
        )?;
        Ok(-neumaier_sum(&sc.ll_vec))
    };

    let bfgs_cfg = BfgsConfig {
        max_iter: config.max_iter,
        grad_tol: config.grad_tol,
        f_rel_tol: 1e-11,
        ..BfgsConfig::default()
    };

    let opt = bfgs_minimize_into(
        |u, g_out| {
            let f = eval_neg_ll(u, &mut scratch)?;
            let mut work_buf = std::mem::take(&mut scratch.grad_work);
            let res = central_diff_gradient_into(
                |x_try| eval_neg_ll(x_try, &mut scratch),
                u,
                &mut work_buf,
                g_out,
            );
            scratch.grad_work = work_buf;
            res?;
            Ok(f)
        },
        &u0,
        &bfgs_cfg,
    )?;
    let u_hat = opt.x;
    let (params_hat, beta_lambda, beta_omega) = mapping.unpack_all(&u_hat);
    let log_likelihood = -opt.f_val;
    let aic = 2.0 * (dim as f64) - 2.0 * log_likelihood;
    let bic = (dim as f64) * (n as f64).ln() - 2.0 * log_likelihood;

    // Negative Hessian of log-likelihood = Hessian of negative log-likelihood (reuses `scratch`).
    let neg_hess = central_diff_hessian_mut(|u| eval_neg_ll(u, &mut scratch), &u_hat)?;
    let vcov_hess_u = invert_hessian_with_ridge(&neg_hess)?;

    // Flat contiguous per-enrollee score buffer (dim x n) for BHHH outer product J = sum_i g_i g_i^T.
    let cbrt_eps = f64::EPSILON.cbrt();
    let mut scores_flat = vec![0.0_f64; dim * n];
    let mut work = u_hat.clone();
    let mut lp_buf = vec![0.0_f64; n];
    for k in 0..dim {
        let h = cbrt_eps * u_hat[k].abs().max(1.0);
        let inv_2h = 0.5 / h;
        work[k] = u_hat[k] + h;
        mapping.unpack_into(
            &work,
            &mut scratch.params,
            &mut scratch.beta_lambda,
            &mut scratch.beta_omega,
        );
        eval_individual_log_likelihoods_into(
            data,
            &compiled_plans,
            &demeaned_cov,
            config,
            &lat_nodes,
            &lat_weights,
            &shock_nodes,
            &shock_weights,
            &mut scratch,
        )?;
        lp_buf.copy_from_slice(&scratch.ll_vec);
        work[k] = u_hat[k] - h;
        mapping.unpack_into(
            &work,
            &mut scratch.params,
            &mut scratch.beta_lambda,
            &mut scratch.beta_omega,
        );
        eval_individual_log_likelihoods_into(
            data,
            &compiled_plans,
            &demeaned_cov,
            config,
            &lat_nodes,
            &lat_weights,
            &shock_nodes,
            &shock_weights,
            &mut scratch,
        )?;
        work[k] = u_hat[k];
        let row = &mut scores_flat[k * n..(k + 1) * n];
        for i in 0..n {
            row[i] = (lp_buf[i] - scratch.ll_vec[i]) * inv_2h;
        }
    }

    let mut bhhh = Matrix::zeros(dim, dim)?;
    for a in 0..dim {
        let ra = &scores_flat[a * n..(a + 1) * n];
        for b in a..dim {
            let rb = &scores_flat[b * n..(b + 1) * n];
            let sum = dot_unrolled4_raw(ra, rb);
            bhhh.set(a, b, sum)?;
            bhhh.set(b, a, sum)?;
        }
    }

    let vcov_sand_u = vcov_hess_u.matmul(&bhhh)?.matmul(&vcov_hess_u)?;

    // Transform covariance matrices from unconstrained u to structural Theta via diagonal Jacobian.
    let d_jac = mapping.jacobian_diag(&u_hat);
    let theta_vec = mapping.structural_vector(&u_hat);
    let mut vcov_hessian = Matrix::zeros(dim, dim)?;
    let mut vcov_sandwich = Matrix::zeros(dim, dim)?;
    for a in 0..dim {
        for b in 0..dim {
            let scale = d_jac[a] * d_jac[b];
            vcov_hessian.set(a, b, vcov_hess_u.get(a, b)? * scale)?;
            vcov_sandwich.set(a, b, vcov_sand_u.get(a, b)? * scale)?;
        }
    }

    let mut std_errors = Vec::with_capacity(dim);
    let mut hessian_std_errors = Vec::with_capacity(dim);
    let mut z_stats = Vec::with_capacity(dim);
    let mut p_values = Vec::with_capacity(dim);
    for (k, &theta_k) in theta_vec.iter().enumerate() {
        let se_sand = vcov_sandwich.get(k, k)?.max(0.0).sqrt();
        let se_hess = vcov_hessian.get(k, k)?.max(0.0).sqrt();
        let (z, pv) = if se_sand > 1e-15 {
            let z_val = theta_k / se_sand;
            (z_val, normal_two_sided_p(z_val)?)
        } else {
            (0.0, 1.0)
        };
        std_errors.push(se_sand);
        hessian_std_errors.push(se_hess);
        z_stats.push(z);
        p_values.push(pv);
    }

    Ok(MoralHazardMleResult {
        params: params_hat,
        beta_lambda,
        beta_omega,
        log_likelihood,
        aic,
        bic,
        std_errors,
        hessian_std_errors,
        z_stats,
        p_values,
        vcov_sandwich,
        vcov_hessian,
        iterations: opt.iterations,
        converged: opt.converged,
    })
}

fn invert_hessian_with_ridge(hess: &Matrix) -> Result<Matrix> {
    if let Ok(inv) = hess.inverse() {
        return Ok(inv);
    }
    let n = hess.rows();
    let mut reg = hess.clone();
    let mut ridge = 1e-6;
    for _ in 0..8 {
        for i in 0..n {
            let d = hess.get(i, i)?;
            reg.set(i, i, d + ridge)?;
        }
        if let Ok(inv) = reg.inverse() {
            return Ok(inv);
        }
        ridge *= 10.0;
    }
    Err(EinavselError::singular(
        "moral_hazard::invert_hessian_with_ridge",
        "Hessian remained singular even after ridge regularization",
    ))
}

/// Precomputed premium-invariant bivariate Gauss-Hermite grid for a counterfactual regime.
///
/// Under quasilinear quadratic utilization + CARA utility, optimal ex-post utilization $m^*$,
/// expected insurer claims $\mathbb{E}[m^* - c_j(m^*)]$, and zero-premium certainty equivalent
/// $CE_j^{(0)}$ are exact invariants of annual premium $p_j$, with $CE_j(p_j) = CE_j^{(0)} - p_j$.
/// Caching this grid once reduces the 250-iteration competitive equilibrium loop to pure
/// zero-allocation logit softmax evaluations.
struct RegimeGridCache {
    n_grid: usize,
    j_plans: usize,
    w_ab: Vec<f64>,
    ce_zero_prem: Vec<f64>,
    exp_spend: Vec<f64>,
    exp_ins: Vec<f64>,
}

/// Reusable scratch buffers for zero-allocation regime fixed-point iterations.
struct RegimeEvalScratch {
    shares: Vec<f64>,
    total_ins_cost: Vec<f64>,
    avg_costs: Vec<f64>,
    scaled_buf: Vec<f64>,
}

impl RegimeEvalScratch {
    fn new(j_plans: usize) -> Self {
        Self {
            shares: vec![0.0_f64; j_plans],
            total_ins_cost: vec![0.0_f64; j_plans],
            avg_costs: vec![0.0_f64; j_plans],
            scaled_buf: vec![0.0_f64; j_plans],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_regime_grid_cache(
    plans: &[PiecewisePlan],
    params: &MoralHazardParams,
    zero_omega: bool,
    lat_nodes: &[f64],
    lat_weights: &[f64],
    shock_nodes: &[f64],
    shock_weights: &[f64],
) -> Result<RegimeGridCache> {
    let m = lat_nodes.len();
    let n_grid = m * m;
    let j_plans = plans.len();
    let compiled_zero: Vec<CompiledPlan> = plans
        .iter()
        .map(|p| {
            let mut cp = CompiledPlan::from_plan(p);
            cp.premium = 0.0;
            cp
        })
        .collect();

    let chol_22 = (1.0 - params.rho_lambda_omega * params.rho_lambda_omega)
        .max(0.0)
        .sqrt();
    let pos_mass = 1.0 - params.zero_spend_prob;

    let mut w_ab = Vec::with_capacity(n_grid);
    let mut ce_zero_prem = vec![0.0_f64; n_grid * j_plans];
    let mut exp_spend = vec![0.0_f64; n_grid * j_plans];
    let mut exp_ins = vec![0.0_f64; n_grid * j_plans];
    let mut ce_ws = CeWorkspace::new(shock_nodes.len());

    for a in 0..m {
        let za = lat_nodes[a];
        let wa = lat_weights[a];
        for b in 0..m {
            let zb = lat_nodes[b];
            let wb = lat_weights[b];
            let g = a * m + b;
            w_ab.push(wa * wb);

            let mu_l = (params.mu_lambda + params.sigma_lambda * za).exp();
            let om = if zero_omega {
                0.0
            } else {
                (params.mu_omega
                    + params.sigma_omega * (params.rho_lambda_omega * za + chol_22 * zb))
                    .exp()
            };
            let log_mu_shift = mu_l.ln() - 0.5 * params.sigma_shock * params.sigma_shock;

            for j in 0..j_plans {
                let cp = &compiled_zero[j];
                let ce0 = plan_ce_compiled_ws(
                    cp,
                    mu_l,
                    params.sigma_shock,
                    params.zero_spend_prob,
                    om,
                    params.risk_aversion,
                    shock_nodes,
                    shock_weights,
                    &mut ce_ws,
                )?;
                ce_zero_prem[g * j_plans + j] = ce0;

                let mut e_m = 0.0_f64;
                let mut e_ins = 0.0_f64;
                if params.zero_spend_prob > 0.0 {
                    let (m0, oop0, _) = cp.optimal_utilization_fast(0.0, om);
                    e_m += params.zero_spend_prob * m0;
                    e_ins += params.zero_spend_prob * (m0 - oop0);
                }
                for (&zn, &wn) in shock_nodes.iter().zip(shock_weights.iter()) {
                    let lam = (log_mu_shift + params.sigma_shock * zn).exp();
                    let (m_opt, oop_opt, _) = cp.optimal_utilization_fast(lam, om);
                    e_m += pos_mass * wn * m_opt;
                    e_ins += pos_mass * wn * (m_opt - oop_opt);
                }
                exp_spend[g * j_plans + j] = e_m;
                exp_ins[g * j_plans + j] = e_ins;
            }
        }
    }

    Ok(RegimeGridCache {
        n_grid,
        j_plans,
        w_ab,
        ce_zero_prem,
        exp_spend,
        exp_ins,
    })
}

/// Evaluate shares, average insurer costs, total spending, CE, and social welfare at `premiums`
/// from a precomputed [`RegimeGridCache`] into `ws` (zero heap allocations).
fn evaluate_regime_cached_ws(
    cache: &RegimeGridCache,
    premiums: &[f64],
    params: &MoralHazardParams,
    ws: &mut RegimeEvalScratch,
) -> Result<(f64, f64, f64)> {
    let j_plans = cache.j_plans;
    let inv_scale = 1.0 / params.choice_scale;
    ws.shares.fill(0.0);
    ws.total_ins_cost.fill(0.0);
    let mut mean_spending = 0.0_f64;
    let mut mean_ce = 0.0_f64;

    for g in 0..cache.n_grid {
        let w = cache.w_ab[g];
        let base = g * j_plans;
        for j in 0..j_plans {
            let ce = cache.ce_zero_prem[base + j] - premiums[j];
            ws.scaled_buf[j] = (ce + params.plan_fixed_effects[j]) * inv_scale;
        }
        let lse = log_sum_exp(&ws.scaled_buf)?;
        for j in 0..j_plans {
            let p_j = (ws.scaled_buf[j] - lse).exp();
            let w_p = w * p_j;
            ws.shares[j] += w_p;
            ws.total_ins_cost[j] += w_p * cache.exp_ins[base + j];
            mean_spending += w_p * cache.exp_spend[base + j];
            mean_ce += w_p * (cache.ce_zero_prem[base + j] - premiums[j]);
        }
    }

    let mut insurer_profit = 0.0_f64;
    for j in 0..j_plans {
        ws.avg_costs[j] = if ws.shares[j] > 1e-12 {
            ws.total_ins_cost[j] / ws.shares[j]
        } else {
            0.0
        };
        insurer_profit += ws.shares[j] * (premiums[j] - ws.avg_costs[j]);
    }
    let social_welfare = mean_ce + insurer_profit;
    Ok((mean_spending, mean_ce, social_welfare))
}

#[allow(clippy::too_many_arguments)]
fn summarize_regime(
    label: &str,
    plans: &[PiecewisePlan],
    params: &MoralHazardParams,
    zero_omega: bool,
    lat_nodes: &[f64],
    lat_weights: &[f64],
    shock_nodes: &[f64],
    shock_weights: &[f64],
) -> Result<CounterfactualRegimeSummary> {
    let cache = build_regime_grid_cache(
        plans,
        params,
        zero_omega,
        lat_nodes,
        lat_weights,
        shock_nodes,
        shock_weights,
    )?;
    let mut ws = RegimeEvalScratch::new(plans.len());
    let mut eq_premiums: Vec<f64> = plans.iter().map(|p| p.premium).collect();

    // Baseline metrics at given premiums.
    let (mean_total_spending, mean_certainty_equivalent, social_welfare) =
        evaluate_regime_cached_ws(&cache, &eq_premiums, params, &mut ws)?;
    let plan_shares = ws.shares.clone();
    let plan_avg_costs = ws.avg_costs.clone();

    // Competitive equilibrium premiums P_j = AC_j(P) via damped fixed-point iteration (zero allocs).
    for _iter in 0..250 {
        let _ = evaluate_regime_cached_ws(&cache, &eq_premiums, params, &mut ws)?;
        let mut max_diff = 0.0_f64;
        for j in 0..eq_premiums.len() {
            if ws.shares[j] > 1e-6 {
                let target = ws.avg_costs[j];
                let diff = (target - eq_premiums[j]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                eq_premiums[j] = 0.5 * eq_premiums[j] + 0.5 * target;
            }
        }
        if max_diff <= 1e-11 {
            break;
        }
    }

    Ok(CounterfactualRegimeSummary {
        label: String::from(label),
        plan_shares,
        plan_avg_costs,
        equilibrium_premiums: eq_premiums,
        mean_total_spending,
        mean_certainty_equivalent,
        social_welfare,
    })
}

/// Compute the 4-regime EFRSC (2013, AER) structural decomposition separating selection on
/// baseline health risk ($\lambda$) from selection on moral hazard ($\omega$).
pub fn decompose_selection_on_moral_hazard(
    plans: &[PiecewisePlan],
    params: &MoralHazardParams,
    config: &MoralHazardConfig,
) -> Result<SelectionMoralHazardDecomposition> {
    if plans.len() < 2 {
        return Err(EinavselError::invalid_param(
            "plans",
            "decomposition requires at least 2 plans",
        ));
    }
    for plan in plans {
        plan.validate()?;
    }
    params.validate(plans.len())?;
    if config.gh_order_latent == 0 || config.gh_order_shock == 0 {
        return Err(EinavselError::invalid_param(
            "gh_order",
            "Gauss-Hermite orders must be >= 1",
        ));
    }

    let (lat_nodes, lat_weights) = gauss_hermite_normal(config.gh_order_latent)?;
    let (shock_nodes, shock_weights) = gauss_hermite_normal(config.gh_order_shock)?;

    let mut homog_params = params.clone();
    homog_params.mu_omega = params.mu_omega + 0.5 * params.sigma_omega * params.sigma_omega;
    homog_params.sigma_omega = 0.0;
    homog_params.rho_lambda_omega = 0.0;

    let mut zero_corr_params = params.clone();
    zero_corr_params.rho_lambda_omega = 0.0;

    let n_threads = if config.num_threads == 0 {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        config.num_threads
    };

    // Evaluate all 4 independent counterfactual regimes concurrently when >= 2 threads available.
    let (full_model, homogeneous_omega, zero_correlation, zero_moral_hazard) = if n_threads >= 2 {
        let mut r0: Option<Result<CounterfactualRegimeSummary>> = None;
        let mut r1: Option<Result<CounterfactualRegimeSummary>> = None;
        let mut r2: Option<Result<CounterfactualRegimeSummary>> = None;
        let mut r3: Option<Result<CounterfactualRegimeSummary>> = None;
        thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                summarize_regime(
                    "FullModel",
                    plans,
                    params,
                    false,
                    &lat_nodes,
                    &lat_weights,
                    &shock_nodes,
                    &shock_weights,
                )
            });
            let h1 = scope.spawn(|| {
                summarize_regime(
                    "HomogeneousMoralHazard",
                    plans,
                    &homog_params,
                    false,
                    &lat_nodes,
                    &lat_weights,
                    &shock_nodes,
                    &shock_weights,
                )
            });
            let h2 = scope.spawn(|| {
                summarize_regime(
                    "ZeroCorrelation",
                    plans,
                    &zero_corr_params,
                    false,
                    &lat_nodes,
                    &lat_weights,
                    &shock_nodes,
                    &shock_weights,
                )
            });
            let h3 = scope.spawn(|| {
                summarize_regime(
                    "ZeroMoralHazard",
                    plans,
                    params,
                    true,
                    &lat_nodes,
                    &lat_weights,
                    &shock_nodes,
                    &shock_weights,
                )
            });
            r0 = h0.join().ok();
            r1 = h1.join().ok();
            r2 = h2.join().ok();
            r3 = h3.join().ok();
        });
        let err = || {
            EinavselError::numerical(
                "moral_hazard::decompose_selection_on_moral_hazard",
                "regime worker panicked",
            )
        };
        (
            r0.ok_or_else(err)??,
            r1.ok_or_else(err)??,
            r2.ok_or_else(err)??,
            r3.ok_or_else(err)??,
        )
    } else {
        (
            summarize_regime(
                "FullModel",
                plans,
                params,
                false,
                &lat_nodes,
                &lat_weights,
                &shock_nodes,
                &shock_weights,
            )?,
            summarize_regime(
                "HomogeneousMoralHazard",
                plans,
                &homog_params,
                false,
                &lat_nodes,
                &lat_weights,
                &shock_nodes,
                &shock_weights,
            )?,
            summarize_regime(
                "ZeroCorrelation",
                plans,
                &zero_corr_params,
                false,
                &lat_nodes,
                &lat_weights,
                &shock_nodes,
                &shock_weights,
            )?,
            summarize_regime(
                "ZeroMoralHazard",
                plans,
                params,
                true,
                &lat_nodes,
                &lat_weights,
                &shock_nodes,
                &shock_weights,
            )?,
        )
    };

    // Identify highest-AC and lowest-AC plan indices from baseline full model.
    let mut idx_hi = 0usize;
    let mut idx_lo = 0usize;
    for j in 1..plans.len() {
        if full_model.plan_avg_costs[j] > full_model.plan_avg_costs[idx_hi] {
            idx_hi = j;
        }
        if full_model.plan_avg_costs[j] < full_model.plan_avg_costs[idx_lo] {
            idx_lo = j;
        }
    }

    let delta_ac_full = full_model.plan_avg_costs[idx_hi] - full_model.plan_avg_costs[idx_lo];
    let delta_ac_homog =
        homogeneous_omega.plan_avg_costs[idx_hi] - homogeneous_omega.plan_avg_costs[idx_lo];
    let selection_on_moral_hazard_share = if delta_ac_full.abs() > 1e-12 {
        (delta_ac_full - delta_ac_homog) / delta_ac_full
    } else {
        0.0
    };
    let smh_welfare_loss = homogeneous_omega.social_welfare - full_model.social_welfare;

    Ok(SelectionMoralHazardDecomposition {
        full_model,
        homogeneous_omega,
        zero_correlation,
        zero_moral_hazard,
        selection_on_moral_hazard_share,
        smh_welfare_loss,
    })
}
