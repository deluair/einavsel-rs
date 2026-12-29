//! CMS/HHS-HCC ACA Risk-Adjustment & Section 1342 Risk-Corridor zero-sum transfer simulator,
//! Geruso & McGuire (2016) payment-system fit diagnostics, and multi-plan competitive
//! equilibrium solver.
//!
//! See `docs/MATH_SPEC.md` Section 4 for exact statutory transfer formulas (45 CFR § 153.320,
//! 45 CFR § 153.500), zero-sum conservation theorems, HCRP pooling, and equilibrium conditions.

use std::thread;

use crate::error::{EinavselError, Result};
use crate::linalg::dot_unrolled4_raw;
use crate::optim::newton_system_into;
use crate::stats::neumaier_sum;

#[inline]
fn neumaier_push(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// ACA metallic tier with statutory CMS Actuarial Value (AV) and Induced Demand Factor (IDF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalTier {
    /// Bronze tier (canonical AV 0.60, IDF 1.00).
    Bronze,
    /// Silver tier (canonical AV 0.70, IDF 1.03).
    Silver,
    /// Gold tier (canonical AV 0.80, IDF 1.08).
    Gold,
    /// Platinum tier (canonical AV 0.90, IDF 1.15).
    Platinum,
    /// Catastrophic tier (canonical AV 0.57, IDF 1.00).
    Catastrophic,
}

impl MetalTier {
    /// Statutory CMS default Induced Demand Factor (IDF) for the metallic tier.
    pub fn default_idf(self) -> f64 {
        match self {
            Self::Bronze | Self::Catastrophic => 1.00,
            Self::Silver => 1.03,
            Self::Gold => 1.08,
            Self::Platinum => 1.15,
        }
    }

    /// Canonical Actuarial Value (AV) midpoint for the metallic tier.
    pub fn canonical_av(self) -> f64 {
        match self {
            Self::Catastrophic => 0.57,
            Self::Bronze => 0.60,
            Self::Silver => 0.70,
            Self::Gold => 0.80,
            Self::Platinum => 0.90,
        }
    }
}

/// Plan-level aggregate record entering the CMS/HHS state-market risk-adjustment transfer formula.
#[derive(Debug, Clone)]
pub struct AcaPlanInput {
    /// Unique issuer/plan identifier.
    pub plan_id: String,
    /// Metallic tier classification.
    pub tier: MetalTier,
    /// Billable member months $M_i > 0$.
    pub member_months: f64,
    /// Average monthly plan premium $P_i > 0$.
    pub premium_pmpm: f64,
    /// Plan Liability Risk Score $PLRS_i > 0$.
    pub plrs: f64,
    /// Plan Actuarial Value $AV_i \in (0, 1]$.
    pub av: f64,
    /// Plan Allowable Rating Factor $ARF_i > 0$ (3:1 ACA age curve mean).
    pub arf: f64,
    /// Plan Induced Demand Factor $IDF_i > 0$.
    pub idf: f64,
    /// Plan Geographic Cost Factor $GCF_i > 0$.
    pub gcf: f64,
    /// Total allowable claims cost $C_i^{\text{allow}} \ge 0$ (for Risk Corridors & profit accounting).
    pub allowable_claims: f64,
    /// Allowable administrative cost ratio $a_i \in [0, 0.20]$ (default `0.20`).
    pub admin_ratio: f64,
    /// Optional total high-cost claim excess $\sum_{n \in i} \max(0, c_n - A_{\text{HCRP}})$ above attachment point.
    pub hcrp_excess_claims: f64,
}

impl AcaPlanInput {
    /// Validate positivity, finiteness, and statutory bounds of plan-level inputs.
    pub fn validate(&self) -> Result<()> {
        let vals = [
            ("member_months", self.member_months),
            ("premium_pmpm", self.premium_pmpm),
            ("plrs", self.plrs),
            ("av", self.av),
            ("arf", self.arf),
            ("idf", self.idf),
            ("gcf", self.gcf),
        ];
        for (name, v) in vals {
            if !v.is_finite() || v <= 0.0 {
                return Err(EinavselError::invalid_param(
                    name,
                    format!(
                        "plan `{}` requires finite {name} > 0, found {v}",
                        self.plan_id
                    ),
                ));
            }
        }
        if self.av > 1.0 {
            return Err(EinavselError::invalid_param(
                "av",
                format!("plan `{}` AV {} exceeds 1.0", self.plan_id, self.av),
            ));
        }
        if !self.allowable_claims.is_finite() || self.allowable_claims < 0.0 {
            return Err(EinavselError::invalid_param(
                "allowable_claims",
                "allowable_claims must be finite and >= 0",
            ));
        }
        if !self.admin_ratio.is_finite() || !(0.0..1.0).contains(&self.admin_ratio) {
            return Err(EinavselError::invalid_param(
                "admin_ratio",
                "admin_ratio must lie in [0, 1)",
            ));
        }
        if !self.hcrp_excess_claims.is_finite() || self.hcrp_excess_claims < 0.0 {
            return Err(EinavselError::invalid_param(
                "hcrp_excess_claims",
                "hcrp_excess_claims must be finite and >= 0",
            ));
        }
        Ok(())
    }
}

/// Enrollee-level record for aggregating PLRS/ARF and evaluating Geruso & McGuire (2016)
/// payment-system fit $R^2$ and decile predictive ratios.
#[derive(Debug, Clone, Copy)]
pub struct AcaEnrolleeRecord {
    /// Plan index $i(n) \in \{0, \dots, I-1\}$.
    pub plan_index: usize,
    /// Enrollee enrollment duration in member months $m_n > 0$.
    pub member_months: f64,
    /// Demographic HHS-HCC base risk weight $r_n^{\text{demo}} \ge 0$.
    pub demo_risk: f64,
    /// Clinical HCC additive risk score $r_n^{\text{HCC}} \ge 0$.
    pub hcc_risk: f64,
    /// CSR induced-utilization multiplier $\phi_{\text{CSR}, n} \ge 1.0$.
    pub csr_factor: f64,
    /// ACA 3:1 age rating factor $a_n \in [1.0, 3.0]$.
    pub age_rating_factor: f64,
    /// Realized annual plan-paid insurer claims $c_n^{\text{plan}} \ge 0$.
    pub plan_paid_claims: f64,
}

impl AcaEnrolleeRecord {
    /// Combined individual HHS-HCC risk score $r_n = \phi_{\text{CSR}, n}(r_n^{\text{demo}} + r_n^{\text{HCC}})$.
    pub fn risk_score(&self) -> f64 {
        self.csr_factor * (self.demo_risk + self.hcc_risk)
    }

    fn validate(&self, n_plans: usize, idx: usize) -> Result<()> {
        if self.plan_index >= n_plans {
            return Err(EinavselError::invalid_param(
                "plan_index",
                format!(
                    "enrollee {idx} references plan {} >= {n_plans}",
                    self.plan_index
                ),
            ));
        }
        if !self.member_months.is_finite() || self.member_months <= 0.0 {
            return Err(EinavselError::invalid_param(
                "member_months",
                format!("enrollee {idx} member_months must be finite and > 0"),
            ));
        }
        if !self.demo_risk.is_finite()
            || self.demo_risk < 0.0
            || !self.hcc_risk.is_finite()
            || self.hcc_risk < 0.0
            || !self.csr_factor.is_finite()
            || self.csr_factor <= 0.0
            || !self.age_rating_factor.is_finite()
            || self.age_rating_factor <= 0.0
            || !self.plan_paid_claims.is_finite()
            || self.plan_paid_claims < 0.0
        {
            return Err(EinavselError::invalid_param(
                "AcaEnrolleeRecord",
                format!("enrollee {idx} has invalid or non-finite numeric fields"),
            ));
        }
        Ok(())
    }
}

/// Configuration for the CMS/HHS-HCC Risk-Adjustment and HCRP overlay.
#[derive(Debug, Clone, Copy)]
pub struct RiskAdjustmentConfig {
    /// Administrative-cost adjustment factor $\lambda_{\text{admin}} \in (0, 1]$ on $\bar{P}_s$
    /// (`0.86` for CMS Benefit Year 2018+; `1.00` for 2014–2017).
    pub admin_cost_factor: f64,
    /// Whether to apply the zero-sum High-Cost Risk Pool (HCRP) reinsurance overlay.
    pub enable_hcrp: bool,
    /// HCRP attachment point $A_{\text{HCRP}}$ (CMS statutory `$1,000,000.0`).
    pub hcrp_attachment_point: f64,
    /// HCRP coinsurance reimbursement rate $\gamma_{\text{HCRP}}$ (CMS statutory `0.60`).
    pub hcrp_coinsurance: f64,
}

impl Default for RiskAdjustmentConfig {
    fn default() -> Self {
        Self {
            admin_cost_factor: 0.86,
            enable_hcrp: true,
            hcrp_attachment_point: 1_000_000.0,
            hcrp_coinsurance: 0.60,
        }
    }
}

impl RiskAdjustmentConfig {
    fn validate(&self) -> Result<()> {
        if !self.admin_cost_factor.is_finite()
            || self.admin_cost_factor <= 0.0
            || self.admin_cost_factor > 1.0
        {
            return Err(EinavselError::invalid_param(
                "admin_cost_factor",
                "admin_cost_factor must lie in (0, 1]",
            ));
        }
        if !self.hcrp_attachment_point.is_finite() || self.hcrp_attachment_point < 0.0 {
            return Err(EinavselError::invalid_param(
                "hcrp_attachment_point",
                "hcrp_attachment_point must be finite and >= 0",
            ));
        }
        if !self.hcrp_coinsurance.is_finite() || !(0.0..=1.0).contains(&self.hcrp_coinsurance) {
            return Err(EinavselError::invalid_param(
                "hcrp_coinsurance",
                "hcrp_coinsurance must lie in [0, 1]",
            ));
        }
        Ok(())
    }
}

/// Budget-neutrality mode for ACA Section 1342 Risk Corridors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskCorridorBudgetMode {
    /// Statutory unconstrained federal corridor payments (nonzero net fiscal outlay possible).
    Unconstrained,
    /// CMS 2014–2016 budget-neutral proration scaling positive receipts by $\kappa = \min(1, P_{\text{in}} / P_{\text{out}})$.
    BudgetNeutralProrated,
}

/// Configuration for ACA Section 1342 Risk Corridors (45 CFR § 153.500).
#[derive(Debug, Clone, Copy)]
pub struct RiskCorridorConfig {
    /// Inner deadband half-width $\delta_1$ (statutory `0.03`, i.e., `[0.97, 1.03]`).
    pub inner_band: f64,
    /// Outer sharing threshold $\delta_2 > \delta_1$ (statutory `0.08`, i.e., `[0.92, 1.08]`).
    pub outer_band: f64,
    /// Inner corridor sharing rate $\eta_1$ (statutory `0.50`).
    pub inner_share: f64,
    /// Outer corridor sharing rate $\eta_2$ (statutory `0.80`).
    pub outer_share: f64,
    /// Statutory administrative cost ratio cap $\bar{a}$ (statutory `0.20`).
    pub admin_cap: f64,
    /// Budget-neutrality proration policy.
    pub budget_mode: RiskCorridorBudgetMode,
}

impl Default for RiskCorridorConfig {
    fn default() -> Self {
        Self {
            inner_band: 0.03,
            outer_band: 0.08,
            inner_share: 0.50,
            outer_share: 0.80,
            admin_cap: 0.20,
            budget_mode: RiskCorridorBudgetMode::BudgetNeutralProrated,
        }
    }
}

impl RiskCorridorConfig {
    fn validate(&self) -> Result<()> {
        if !self.inner_band.is_finite()
            || !self.outer_band.is_finite()
            || self.inner_band < 0.0
            || self.outer_band <= self.inner_band
        {
            return Err(EinavselError::invalid_param(
                "inner_band/outer_band",
                "require 0 <= inner_band < outer_band",
            ));
        }
        if !self.inner_share.is_finite()
            || !self.outer_share.is_finite()
            || !(0.0..=1.0).contains(&self.inner_share)
            || !(0.0..=1.0).contains(&self.outer_share)
        {
            return Err(EinavselError::invalid_param(
                "inner_share/outer_share",
                "corridor sharing rates must lie in [0, 1]",
            ));
        }
        if !self.admin_cap.is_finite() || !(0.0..1.0).contains(&self.admin_cap) {
            return Err(EinavselError::invalid_param(
                "admin_cap",
                "admin_cap must lie in [0, 1)",
            ));
        }
        Ok(())
    }
}

/// Plan-level transfer and financial accounting output.
#[derive(Debug, Clone)]
pub struct AcaPlanTransfer {
    /// Plan identifier.
    pub plan_id: String,
    /// Billable member-month share $s_i \in (0, 1]$.
    pub market_share: f64,
    /// Normalized risk-liability ratio $(PLRS_i \cdot IDF_i \cdot GCF_i) / \overline{PLRS \cdot IDF \cdot GCF}$.
    pub relative_risk_index: f64,
    /// Normalized allowable-rating ratio $(AV_i \cdot ARF_i \cdot IDF_i \cdot GCF_i) / \overline{AV \cdot ARF \cdot IDF \cdot GCF}$.
    pub relative_rating_index: f64,
    /// Risk-adjustment transfer PMPM $T_i$ (positive = receipt, negative = charge).
    pub ra_transfer_pmpm: f64,
    /// Total risk-adjustment dollar transfer $\mathcal{T}_i^{\text{RA}} = M_i T_i$.
    pub ra_transfer_total: f64,
    /// Net High-Cost Risk Pool dollar transfer $H_i$.
    pub hcrp_transfer_total: f64,
    /// Risk-corridor target amount $A_i^{\text{target}}$.
    pub rc_target_amount: f64,
    /// Allowable cost ratio $R_i = C_i^{\text{allow}} / A_i^{\text{target}}$.
    pub rc_cost_ratio: f64,
    /// Statutory unconstrained risk-corridor transfer $\mathcal{T}_i^{\text{RC, stat}}$.
    pub rc_transfer_statutory: f64,
    /// Realized risk-corridor transfer $\mathcal{T}_i^{\text{RC}}$ after budget-neutral proration.
    pub rc_transfer_realized: f64,
    /// Pre-transfer insurer net margin (earned premiums minus claims and admin).
    pub margin_pre_transfer: f64,
    /// Post-transfer insurer net margin (including RA, HCRP, and Risk Corridors).
    pub margin_post_transfer: f64,
}

/// Market-level summary of the combined ACA Risk-Adjustment, HCRP, and Risk-Corridor simulation.
#[derive(Debug, Clone)]
pub struct AcaTransferSummary {
    /// Total billable member months $\sum_i M_i$.
    pub total_member_months: f64,
    /// Enrollment-weighted statewide average premium $\bar{P}_s$.
    pub state_avg_premium: f64,
    /// Administrative-adjusted transfer base $\bar{P}_s^{\text{adj}} = \lambda_{\text{admin}} \bar{P}_s$.
    pub adjusted_premium_base: f64,
    /// Uniform HCRP percent-of-premium assessment rate $\tau_{\text{HCRP}}$.
    pub hcrp_charge_rate: f64,
    /// Sum of all RA transfers $\sum_i \mathcal{T}_i^{\text{RA}}$ (verifies zero-sum identity to machine precision).
    pub ra_zero_sum_residual: f64,
    /// Sum of all HCRP transfers $\sum_i H_i$ (verifies zero-sum identity to machine precision).
    pub hcrp_zero_sum_residual: f64,
    /// Total statutory Risk-Corridor collections $P_{\text{in}}$.
    pub rc_total_collections: f64,
    /// Total statutory Risk-Corridor payouts $P_{\text{out}}$.
    pub rc_total_statutory_payouts: f64,
    /// Realized Risk-Corridor proration factor $\kappa \in [0, 1]$.
    pub rc_proration_factor: f64,
    /// Net Risk-Corridor fiscal outlay $\sum_i \mathcal{T}_i^{\text{RC}}$.
    pub rc_net_fiscal_outlay: f64,
    /// Per-plan breakdown.
    pub plan_transfers: Vec<AcaPlanTransfer>,
}

/// Geruso & McGuire (2016) and Layton, Ellis, McGuire & van Kleef (2017) payment-system
/// fit, power, balance, and risk-selection incentive diagnostics.
#[derive(Debug, Clone)]
pub struct PaymentFitMetrics {
    /// Payment system $R_{\text{pay}}^2$ without risk adjustment (age-rated premiums only).
    pub r2_without_ra: f64,
    /// Payment system $R_{\text{pay}}^2$ with HHS-HCC risk adjustment (and HCRP if enabled).
    pub r2_with_ra: f64,
    /// Cumming's Prediction Measure $\mathrm{CPM} = 1 - \sum|c_n - \hat{R}_n| / \sum|c_n - \bar{c}|$ without RA.
    pub cpm_without_ra: f64,
    /// Cumming's Prediction Measure $\mathrm{CPM}$ with RA (and HCRP if enabled).
    pub cpm_with_ra: f64,
    /// Geruso & McGuire (2016) marginal cost-control power without RA/HCRP (`1.0`).
    pub power_without_ra: f64,
    /// Geruso & McGuire (2016) marginal cost-control power with RA/HCRP
    /// ($1 - \gamma_{\text{HCRP}} \Pr(c_n > A_{\text{HCRP}})$ when HCRP is active).
    pub power_with_ra: f64,
    /// Predictive ratios $PR_d = \sum_{n \in d} \hat{R}_n / \sum_{n \in d} c_n$ across risk deciles without RA.
    pub decile_pr_without_ra: Vec<f64>,
    /// Predictive ratios across risk deciles with RA.
    pub decile_pr_with_ra: Vec<f64>,
    /// Mean absolute decile predictive-ratio deviation $\frac{1}{10}\sum_d |PR_d - 1|$ without RA.
    pub mean_abs_decile_pr_dev_without_ra: f64,
    /// Mean absolute decile predictive-ratio deviation $\frac{1}{10}\sum_d |PR_d - 1|$ with RA.
    pub mean_abs_decile_pr_dev_with_ra: f64,
    /// Layton et al. (2017) predictable risk-selection incentive index
    /// (mean squared decile per-enrollee residual profit $\frac{1}{10}\sum_d (\bar{R}_d - \bar{c}_d)^2$) without RA.
    pub layton_selection_incentive_without_ra: f64,
    /// Layton et al. (2017) predictable risk-selection incentive index with RA.
    pub layton_selection_incentive_with_ra: f64,
    /// Fractional reduction in predictable risk-selection incentives $1 - I_{\text{RA}} / I_{\text{no RA}}$.
    pub layton_selection_reduction_share: f64,
    /// System-wide payment balance ratio $\sum_n \hat{R}_n / \sum_n c_n$ without RA.
    pub budget_balance_ratio_without_ra: f64,
    /// System-wide payment balance ratio $\sum_n \hat{R}_n / \sum_n c_n$ with RA.
    pub budget_balance_ratio_with_ra: f64,
}

/// Configuration for the multi-plan competitive premium fixed-point equilibrium simulator.
#[derive(Debug, Clone, Copy)]
pub struct AcaEquilibriumConfig {
    /// Logit price sensitivity $\alpha_p > 0$ in enrollee plan choice.
    pub price_sensitivity: f64,
    /// Damping weight $\eta \in (0, 1]$ for fixed-point updates.
    pub damping: f64,
    /// Infinity-norm premium convergence tolerance (default `1e-10`).
    pub tol: f64,
    /// Maximum fixed-point iterations.
    pub max_iter: usize,
}

impl Default for AcaEquilibriumConfig {
    fn default() -> Self {
        Self {
            price_sensitivity: 0.005,
            damping: 0.5,
            tol: 1e-10,
            max_iter: 500,
        }
    }
}

/// Comparison of multi-plan competitive equilibrium premiums and shares without vs. with ACA RA.
#[derive(Debug, Clone)]
pub struct AcaEquilibriumResult {
    /// Equilibrium PMPM premiums without risk adjustment.
    pub premiums_no_ra: Vec<f64>,
    /// Equilibrium enrollment shares without risk adjustment.
    pub shares_no_ra: Vec<f64>,
    /// Equilibrium PMPM premiums with risk adjustment.
    pub premiums_with_ra: Vec<f64>,
    /// Equilibrium enrollment shares with risk adjustment.
    pub shares_with_ra: Vec<f64>,
    /// Risk-adjustment transfers at the post-RA competitive equilibrium.
    pub equilibrium_transfers: AcaTransferSummary,
    /// Iterations required without RA.
    pub iter_no_ra: usize,
    /// Iterations required with RA.
    pub iter_with_ra: usize,
    /// Consumer surplus gain per enrollee from risk adjustment.
    pub consumer_surplus_gain: f64,
}

/// Compute exact CMS/HHS-HCC state-market zero-sum Risk Adjustment, HCRP overlay, and
/// ACA Section 1342 Risk-Corridor transfers across plans.
pub fn simulate_aca_transfers(
    plans: &[AcaPlanInput],
    ra_config: &RiskAdjustmentConfig,
    rc_config: &RiskCorridorConfig,
) -> Result<AcaTransferSummary> {
    if plans.is_empty() {
        return Err(EinavselError::insufficient_data(
            "aca::simulate_aca_transfers",
            1,
            0,
        ));
    }
    ra_config.validate()?;
    rc_config.validate()?;
    for plan in plans {
        plan.validate()?;
    }

    let n_plans = plans.len();
    let mut mm_s = 0.0_f64;
    let mut mm_c = 0.0_f64;
    for p in plans {
        neumaier_push(&mut mm_s, &mut mm_c, p.member_months);
    }
    let total_member_months = mm_s + mm_c;
    if total_member_months <= 0.0 {
        return Err(EinavselError::invalid_param(
            "member_months",
            "total billable member months must be strictly positive",
        ));
    }

    let inv_total_mm = 1.0 / total_member_months;
    let mut shares = Vec::with_capacity(n_plans);
    let mut risk_raw = Vec::with_capacity(n_plans);
    let mut rate_raw = Vec::with_capacity(n_plans);
    let mut earned_prems = Vec::with_capacity(n_plans);
    let mut hcrp_reimb = Vec::with_capacity(n_plans);

    let (mut sap_s, mut sap_c) = (0.0_f64, 0.0_f64);
    let (mut dr_s, mut dr_c) = (0.0_f64, 0.0_f64);
    let (mut drt_s, mut drt_c) = (0.0_f64, 0.0_f64);
    let (mut tep_s, mut tep_c) = (0.0_f64, 0.0_f64);
    let (mut hcrp_s, mut hcrp_c) = (0.0_f64, 0.0_f64);

    for p in plans {
        let s = p.member_months * inv_total_mm;
        let rr = p.plrs * p.idf * p.gcf;
        let rrt = p.av * p.arf * p.idf * p.gcf;
        let ep = p.member_months * p.premium_pmpm;
        let hr = if ra_config.enable_hcrp {
            ra_config.hcrp_coinsurance * p.hcrp_excess_claims
        } else {
            0.0
        };
        shares.push(s);
        risk_raw.push(rr);
        rate_raw.push(rrt);
        earned_prems.push(ep);
        hcrp_reimb.push(hr);

        neumaier_push(&mut sap_s, &mut sap_c, s * p.premium_pmpm);
        neumaier_push(&mut dr_s, &mut dr_c, s * rr);
        neumaier_push(&mut drt_s, &mut drt_c, s * rrt);
        neumaier_push(&mut tep_s, &mut tep_c, ep);
        neumaier_push(&mut hcrp_s, &mut hcrp_c, hr);
    }

    let state_avg_premium = sap_s + sap_c;
    let adjusted_premium_base = ra_config.admin_cost_factor * state_avg_premium;
    let denom_risk = dr_s + dr_c;
    let denom_rate = drt_s + drt_c;
    if denom_risk <= 0.0 || denom_rate <= 0.0 {
        return Err(EinavselError::invalid_param(
            "plans",
            "risk-adjustment denominator must be strictly positive",
        ));
    }

    let total_earned_premium = tep_s + tep_c;
    let total_hcrp_reimb = hcrp_s + hcrp_c;
    let hcrp_charge_rate = if ra_config.enable_hcrp && total_earned_premium > 0.0 {
        total_hcrp_reimb / total_earned_premium
    } else {
        0.0
    };

    // Pass 1: RA, HCRP, and statutory Risk Corridors.
    let mut ra_totals = Vec::with_capacity(n_plans);
    let mut hcrp_totals = Vec::with_capacity(n_plans);
    let mut rc_stat_vec = Vec::with_capacity(n_plans);
    let mut rc_targets = Vec::with_capacity(n_plans);
    let mut rc_ratios = Vec::with_capacity(n_plans);
    let mut rel_risks = Vec::with_capacity(n_plans);
    let mut rel_rates = Vec::with_capacity(n_plans);
    let mut ra_pms = Vec::with_capacity(n_plans);

    let d1 = rc_config.inner_band;
    let d2 = rc_config.outer_band;
    let eta1 = rc_config.inner_share;
    let eta2 = rc_config.outer_share;

    for i in 0..n_plans {
        let rel_risk = risk_raw[i] / denom_risk;
        let rel_rate = rate_raw[i] / denom_rate;
        let t_pmpm = (rel_risk - rel_rate) * adjusted_premium_base;
        let t_total = plans[i].member_months * t_pmpm;
        let h_total = if ra_config.enable_hcrp {
            hcrp_reimb[i] - hcrp_charge_rate * earned_prems[i]
        } else {
            0.0
        };

        let a_eff = plans[i].admin_ratio.min(rc_config.admin_cap);
        let target = (1.0 - a_eff) * (earned_prems[i] + t_total + h_total);
        if !target.is_finite() || target <= 0.0 {
            return Err(EinavselError::invalid_model(
                "aca::simulate_aca_transfers",
                format!(
                    "plan `{}` has non-positive risk-corridor target amount {target:.4e}",
                    plans[i].plan_id
                ),
            ));
        }

        let r = plans[i].allowable_claims / target;
        let rc_stat = if r > 1.0 + d2 {
            target * (eta1 * (d2 - d1) + eta2 * (r - (1.0 + d2)))
        } else if r > 1.0 + d1 {
            target * eta1 * (r - (1.0 + d1))
        } else if r >= 1.0 - d1 {
            0.0
        } else if r >= 1.0 - d2 {
            -target * eta1 * ((1.0 - d1) - r)
        } else {
            -target * (eta1 * (d2 - d1) + eta2 * ((1.0 - d2) - r))
        };

        rel_risks.push(rel_risk);
        rel_rates.push(rel_rate);
        ra_pms.push(t_pmpm);
        ra_totals.push(t_total);
        hcrp_totals.push(h_total);
        rc_targets.push(target);
        rc_ratios.push(r);
        rc_stat_vec.push(rc_stat);
    }

    let ra_zero_sum_residual = neumaier_sum(&ra_totals);
    let hcrp_zero_sum_residual = neumaier_sum(&hcrp_totals);

    let (mut rc_in_s, mut rc_in_c) = (0.0_f64, 0.0_f64);
    let (mut rc_out_s, mut rc_out_c) = (0.0_f64, 0.0_f64);
    for &v in &rc_stat_vec {
        if v < 0.0 {
            neumaier_push(&mut rc_in_s, &mut rc_in_c, -v);
        } else if v > 0.0 {
            neumaier_push(&mut rc_out_s, &mut rc_out_c, v);
        }
    }
    let rc_total_collections = rc_in_s + rc_in_c;
    let rc_total_statutory_payouts = rc_out_s + rc_out_c;

    let rc_proration_factor = match rc_config.budget_mode {
        RiskCorridorBudgetMode::Unconstrained => 1.0,
        RiskCorridorBudgetMode::BudgetNeutralProrated => {
            if rc_total_statutory_payouts > rc_total_collections && rc_total_statutory_payouts > 0.0
            {
                (rc_total_collections / rc_total_statutory_payouts).clamp(0.0, 1.0)
            } else {
                1.0
            }
        }
    };

    let (mut rc_net_s, mut rc_net_c) = (0.0_f64, 0.0_f64);
    let mut plan_transfers = Vec::with_capacity(n_plans);
    for i in 0..n_plans {
        let rc_realized = if rc_stat_vec[i] > 0.0 {
            rc_proration_factor * rc_stat_vec[i]
        } else {
            rc_stat_vec[i]
        };
        neumaier_push(&mut rc_net_s, &mut rc_net_c, rc_realized);

        let margin_pre = earned_prems[i] * (1.0 - plans[i].admin_ratio) - plans[i].allowable_claims;
        let margin_post = margin_pre + ra_totals[i] + hcrp_totals[i] + rc_realized;

        plan_transfers.push(AcaPlanTransfer {
            plan_id: plans[i].plan_id.clone(),
            market_share: shares[i],
            relative_risk_index: rel_risks[i],
            relative_rating_index: rel_rates[i],
            ra_transfer_pmpm: ra_pms[i],
            ra_transfer_total: ra_totals[i],
            hcrp_transfer_total: hcrp_totals[i],
            rc_target_amount: rc_targets[i],
            rc_cost_ratio: rc_ratios[i],
            rc_transfer_statutory: rc_stat_vec[i],
            rc_transfer_realized: rc_realized,
            margin_pre_transfer: margin_pre,
            margin_post_transfer: margin_post,
        });
    }

    let rc_net_fiscal_outlay = rc_net_s + rc_net_c;

    Ok(AcaTransferSummary {
        total_member_months,
        state_avg_premium,
        adjusted_premium_base,
        hcrp_charge_rate,
        ra_zero_sum_residual,
        hcrp_zero_sum_residual,
        rc_total_collections,
        rc_total_statutory_payouts,
        rc_proration_factor,
        rc_net_fiscal_outlay,
        plan_transfers,
    })
}

/// Aggregate enrollee-level HHS-HCC records into plan-level `PLRS`, `ARF`, billable member
/// months, allowable claims, and HCRP excess claims, returning updated [`AcaPlanInput`] structs.
pub fn aggregate_enrollees_to_plans(
    plan_templates: &[AcaPlanInput],
    enrollees: &[AcaEnrolleeRecord],
    hcrp_attachment_point: f64,
) -> Result<Vec<AcaPlanInput>> {
    if plan_templates.is_empty() || enrollees.is_empty() {
        return Err(EinavselError::insufficient_data(
            "aca::aggregate_enrollees_to_plans",
            1,
            0,
        ));
    }
    if !hcrp_attachment_point.is_finite() || hcrp_attachment_point < 0.0 {
        return Err(EinavselError::invalid_param(
            "hcrp_attachment_point",
            "hcrp_attachment_point must be finite and >= 0",
        ));
    }

    let n_plans = plan_templates.len();
    for (idx, e) in enrollees.iter().enumerate() {
        e.validate(n_plans, idx)?;
    }

    let mut mm = vec![0.0_f64; n_plans];
    let mut risk_mm = vec![0.0_f64; n_plans];
    let mut arf_mm = vec![0.0_f64; n_plans];
    let mut claims = vec![0.0_f64; n_plans];
    let mut hcrp_ex = vec![0.0_f64; n_plans];

    for e in enrollees {
        let p = e.plan_index;
        mm[p] += e.member_months;
        risk_mm[p] += e.member_months * e.risk_score();
        arf_mm[p] += e.member_months * e.age_rating_factor;
        claims[p] += e.plan_paid_claims;
        if e.plan_paid_claims > hcrp_attachment_point {
            hcrp_ex[p] += e.plan_paid_claims - hcrp_attachment_point;
        }
    }

    let mut out = Vec::with_capacity(n_plans);
    for (i, tmpl) in plan_templates.iter().enumerate() {
        if mm[i] <= 0.0 {
            return Err(EinavselError::insufficient_data(
                format!("plan `{}` enrollees", tmpl.plan_id),
                1,
                0,
            ));
        }
        let mut plan = tmpl.clone();
        plan.member_months = mm[i];
        plan.plrs = risk_mm[i] / mm[i];
        plan.arf = arf_mm[i] / mm[i];
        plan.allowable_claims = claims[i];
        plan.hcrp_excess_claims = hcrp_ex[i];
        plan.validate()?;
        out.push(plan);
    }

    Ok(out)
}

/// Compute Geruso & McGuire (2016) and Layton, Ellis, McGuire & van Kleef (2017) payment-system
/// fit ($R^2$, CPM, power, decile predictive ratios, predictable selection-incentive reduction,
/// and budget balance) from enrollee-level risk scores, claims, and plan transfers.
pub fn compute_payment_fit(
    plans: &[AcaPlanInput],
    enrollees: &[AcaEnrolleeRecord],
    ra_config: &RiskAdjustmentConfig,
) -> Result<PaymentFitMetrics> {
    if plans.is_empty() || enrollees.len() < 10 {
        return Err(EinavselError::insufficient_data(
            "aca::compute_payment_fit",
            10,
            enrollees.len(),
        ));
    }
    ra_config.validate()?;
    for plan in plans {
        plan.validate()?;
    }
    for (idx, e) in enrollees.iter().enumerate() {
        e.validate(plans.len(), idx)?;
    }

    let mut total_mm = 0.0_f64;
    let mut mm_comp = 0.0_f64;
    for p in plans {
        neumaier_push(&mut total_mm, &mut mm_comp, p.member_months);
    }
    total_mm += mm_comp;
    let shares: Vec<f64> = plans.iter().map(|p| p.member_months / total_mm).collect();

    let mut sap_sum = 0.0_f64;
    let mut sap_comp = 0.0_f64;
    let mut dr_sum = 0.0_f64;
    let mut dr_comp = 0.0_f64;
    let mut drt_sum = 0.0_f64;
    let mut drt_comp = 0.0_f64;
    for (p, &s) in plans.iter().zip(shares.iter()) {
        neumaier_push(&mut sap_sum, &mut sap_comp, s * p.premium_pmpm);
        neumaier_push(&mut dr_sum, &mut dr_comp, s * p.plrs * p.idf * p.gcf);
        neumaier_push(
            &mut drt_sum,
            &mut drt_comp,
            s * p.av * p.arf * p.idf * p.gcf,
        );
    }
    let state_avg_prem = sap_sum + sap_comp;
    let adj_base = ra_config.admin_cost_factor * state_avg_prem;
    let denom_risk = dr_sum + dr_comp;
    let denom_rate = drt_sum + drt_comp;

    let mut tep_sum = 0.0_f64;
    let mut tep_comp = 0.0_f64;
    let mut hcrp_sum = 0.0_f64;
    let mut hcrp_comp = 0.0_f64;
    for e in enrollees {
        let p = &plans[e.plan_index];
        neumaier_push(
            &mut tep_sum,
            &mut tep_comp,
            e.member_months * p.premium_pmpm * (e.age_rating_factor / p.arf),
        );
        if ra_config.enable_hcrp && e.plan_paid_claims > ra_config.hcrp_attachment_point {
            neumaier_push(
                &mut hcrp_sum,
                &mut hcrp_comp,
                ra_config.hcrp_coinsurance * (e.plan_paid_claims - ra_config.hcrp_attachment_point),
            );
        }
    }
    let total_earned_prem = tep_sum + tep_comp;
    let total_hcrp_reimb = hcrp_sum + hcrp_comp;
    let tau_hcrp = if ra_config.enable_hcrp && total_earned_prem > 0.0 {
        total_hcrp_reimb / total_earned_prem
    } else {
        0.0
    };

    let n = enrollees.len();
    let mut claims_vec = Vec::with_capacity(n);
    let mut rev_no_ra = Vec::with_capacity(n);
    let mut rev_with_ra = Vec::with_capacity(n);
    let mut risk_scores = Vec::with_capacity(n);
    let mut hcrp_triggered_count = 0usize;

    for e in enrollees {
        let p = &plans[e.plan_index];
        let r_n = e.risk_score();
        let a_n = e.age_rating_factor;
        let prem_age_pmpm = p.premium_pmpm * (a_n / p.arf);
        let t_ind_pmpm = ((r_n * p.idf * p.gcf) / denom_risk
            - (p.av * a_n * p.idf * p.gcf) / denom_rate)
            * adj_base;
        let r0 = e.member_months * prem_age_pmpm;
        let hcrp_net = if ra_config.enable_hcrp {
            let excess = (e.plan_paid_claims - ra_config.hcrp_attachment_point).max(0.0);
            if excess > 0.0 {
                hcrp_triggered_count += 1;
            }
            ra_config.hcrp_coinsurance * excess - tau_hcrp * r0
        } else {
            0.0
        };
        let r1 = e.member_months * (prem_age_pmpm + t_ind_pmpm) + hcrp_net;

        claims_vec.push(e.plan_paid_claims);
        rev_no_ra.push(r0);
        rev_with_ra.push(r1);
        risk_scores.push(r_n);
    }

    let total_claims = neumaier_sum(&claims_vec);
    let mean_c = total_claims / (n as f64);
    let mut tss_sum = 0.0_f64;
    let mut tss_comp = 0.0_f64;
    let mut mad_sum = 0.0_f64;
    let mut mad_comp = 0.0_f64;
    let mut sse0_sum = 0.0_f64;
    let mut sse0_comp = 0.0_f64;
    let mut sse1_sum = 0.0_f64;
    let mut sse1_comp = 0.0_f64;
    let mut sae0_sum = 0.0_f64;
    let mut sae0_comp = 0.0_f64;
    let mut sae1_sum = 0.0_f64;
    let mut sae1_comp = 0.0_f64;

    for i in 0..n {
        let c = claims_vec[i];
        let dc = c - mean_c;
        neumaier_push(&mut tss_sum, &mut tss_comp, dc * dc);
        neumaier_push(&mut mad_sum, &mut mad_comp, dc.abs());

        let e0 = c - rev_no_ra[i];
        neumaier_push(&mut sse0_sum, &mut sse0_comp, e0 * e0);
        neumaier_push(&mut sae0_sum, &mut sae0_comp, e0.abs());

        let e1 = c - rev_with_ra[i];
        neumaier_push(&mut sse1_sum, &mut sse1_comp, e1 * e1);
        neumaier_push(&mut sae1_sum, &mut sae1_comp, e1.abs());
    }
    let tss = tss_sum + tss_comp;
    if tss <= 0.0 {
        return Err(EinavselError::invalid_param(
            "enrollees",
            "zero variance in plan_paid_claims prevents R^2 computation",
        ));
    }

    let r2_without_ra = 1.0 - (sse0_sum + sse0_comp) / tss;
    let r2_with_ra = 1.0 - (sse1_sum + sse1_comp) / tss;
    let mad_total = mad_sum + mad_comp;
    let cpm_without_ra = if mad_total > 0.0 {
        1.0 - (sae0_sum + sae0_comp) / mad_total
    } else {
        1.0
    };
    let cpm_with_ra = if mad_total > 0.0 {
        1.0 - (sae1_sum + sae1_comp) / mad_total
    } else {
        1.0
    };

    let power_without_ra = 1.0;
    let power_with_ra = if ra_config.enable_hcrp {
        1.0 - ra_config.hcrp_coinsurance * (hcrp_triggered_count as f64) / (n as f64)
    } else {
        1.0
    };

    let budget_balance_ratio_without_ra = if total_claims > 0.0 {
        neumaier_sum(&rev_no_ra) / total_claims
    } else {
        1.0
    };
    let budget_balance_ratio_with_ra = if total_claims > 0.0 {
        neumaier_sum(&rev_with_ra) / total_claims
    } else {
        1.0
    };

    // Partition enrollees into 10 deciles sorted by predicted risk score r_n.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| risk_scores[a].total_cmp(&risk_scores[b]));

    let mut decile_pr_without_ra = Vec::with_capacity(10);
    let mut decile_pr_with_ra = Vec::with_capacity(10);
    let mut pr_dev0 = 0.0_f64;
    let mut pr_dev1 = 0.0_f64;
    let mut sq_profit0 = 0.0_f64;
    let mut sq_profit1 = 0.0_f64;

    for d in 0..10 {
        let start = (d * n) / 10;
        let end = ((d + 1) * n) / 10;
        let nd = (end - start) as f64;
        let mut cd_s = 0.0_f64;
        let mut cd_c = 0.0_f64;
        let mut r0_s = 0.0_f64;
        let mut r0_c = 0.0_f64;
        let mut r1_s = 0.0_f64;
        let mut r1_c = 0.0_f64;
        for &idx in &order[start..end] {
            neumaier_push(&mut cd_s, &mut cd_c, claims_vec[idx]);
            neumaier_push(&mut r0_s, &mut r0_c, rev_no_ra[idx]);
            neumaier_push(&mut r1_s, &mut r1_c, rev_with_ra[idx]);
        }
        let cd = cd_s + cd_c;
        let r0d = r0_s + r0_c;
        let r1d = r1_s + r1_c;
        let (pr0, pr1) = if cd > 0.0 {
            (r0d / cd, r1d / cd)
        } else {
            (1.0, 1.0)
        };
        decile_pr_without_ra.push(pr0);
        decile_pr_with_ra.push(pr1);
        pr_dev0 += (pr0 - 1.0).abs();
        pr_dev1 += (pr1 - 1.0).abs();
        if nd > 0.0 {
            let p0 = (r0d - cd) / nd;
            let p1 = (r1d - cd) / nd;
            sq_profit0 += p0 * p0;
            sq_profit1 += p1 * p1;
        }
    }

    let mean_abs_decile_pr_dev_without_ra = pr_dev0 / 10.0;
    let mean_abs_decile_pr_dev_with_ra = pr_dev1 / 10.0;
    let layton_selection_incentive_without_ra = sq_profit0 / 10.0;
    let layton_selection_incentive_with_ra = sq_profit1 / 10.0;
    let layton_selection_reduction_share = if layton_selection_incentive_without_ra > 0.0 {
        1.0 - layton_selection_incentive_with_ra / layton_selection_incentive_without_ra
    } else {
        0.0
    };

    Ok(PaymentFitMetrics {
        r2_without_ra,
        r2_with_ra,
        cpm_without_ra,
        cpm_with_ra,
        power_without_ra,
        power_with_ra,
        decile_pr_without_ra,
        decile_pr_with_ra,
        mean_abs_decile_pr_dev_without_ra,
        mean_abs_decile_pr_dev_with_ra,
        layton_selection_incentive_without_ra,
        layton_selection_incentive_with_ra,
        layton_selection_reduction_share,
        budget_balance_ratio_without_ra,
        budget_balance_ratio_with_ra,
    })
}

/// Flat precomputed enrollee arrays for SIMD/cache-friendly fixed-point equilibrium iterations.
struct PrecomputedEnrolleeData {
    member_months: Vec<f64>,
    age_rating_factor: Vec<f64>,
    age_rel: Vec<f64>,
    base_tot_spend: Vec<f64>,
    tot_spend_pmpm: Vec<f64>,
    base_unit_risk: Vec<f64>,
    plan_av_idf: Vec<f64>,
    plan_av: Vec<f64>,
}

/// Per-thread preallocated accumulator chunk for zero-allocation parallel equilibrium steps.
struct EquilibriumChunkAccum {
    mm: Vec<f64>,
    risk_mm: Vec<f64>,
    arf_mm: Vec<f64>,
    claims: Vec<f64>,
    hcrp_ex: Vec<f64>,
    u_buf: Vec<f64>,
    p_buf: Vec<f64>,
    cs: f64,
}

impl EquilibriumChunkAccum {
    fn new(n_plans: usize) -> Self {
        Self {
            mm: vec![0.0_f64; n_plans],
            risk_mm: vec![0.0_f64; n_plans],
            arf_mm: vec![0.0_f64; n_plans],
            claims: vec![0.0_f64; n_plans],
            hcrp_ex: vec![0.0_f64; n_plans],
            u_buf: vec![0.0_f64; n_plans],
            p_buf: vec![0.0_f64; n_plans],
            cs: 0.0,
        }
    }

    fn reset(&mut self) {
        self.mm.fill(0.0);
        self.risk_mm.fill(0.0);
        self.arf_mm.fill(0.0);
        self.claims.fill(0.0);
        self.hcrp_ex.fill(0.0);
        self.cs = 0.0;
    }
}

/// Reusable flat workspace buffers for zero-allocation multi-plan equilibrium steps.
struct EquilibriumStepWorkspace {
    mm: Vec<f64>,
    risk_mm: Vec<f64>,
    arf_mm: Vec<f64>,
    claims: Vec<f64>,
    hcrp_ex: Vec<f64>,
    util_buf: Vec<f64>,
    probs_buf: Vec<f64>,
    shares: Vec<f64>,
    transfer_pmpm: Vec<f64>,
    target_premiums: Vec<f64>,
    hcrp_reimb: Vec<f64>,
    partials: Vec<EquilibriumChunkAccum>,
    mean_cs: f64,
}

impl EquilibriumStepWorkspace {
    fn new(n_plans: usize, max_threads: usize) -> Self {
        let partials = if max_threads > 1 {
            (0..max_threads)
                .map(|_| EquilibriumChunkAccum::new(n_plans))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            mm: vec![0.0_f64; n_plans],
            risk_mm: vec![0.0_f64; n_plans],
            arf_mm: vec![0.0_f64; n_plans],
            claims: vec![0.0_f64; n_plans],
            hcrp_ex: vec![0.0_f64; n_plans],
            util_buf: vec![0.0_f64; n_plans],
            probs_buf: vec![0.0_f64; n_plans],
            shares: vec![0.0_f64; n_plans],
            transfer_pmpm: vec![0.0_f64; n_plans],
            target_premiums: vec![0.0_f64; n_plans],
            hcrp_reimb: vec![0.0_f64; n_plans],
            partials,
            mean_cs: 0.0,
        }
    }
}

/// Output of a single-regime multi-plan equilibrium solve.
struct SingleEquilibriumOutput {
    premiums: Vec<f64>,
    shares: Vec<f64>,
    plans_cur: Vec<AcaPlanInput>,
    mean_cs: f64,
    iters: usize,
}

/// Evaluate market shares, plan-level AC/PLRS/ARF, implied zero-profit premiums, and mean
/// consumer surplus into preallocated `ws` (zero heap allocations in the inner enrollee loop,
/// with optional `std::thread::scope` chunk parallelism for large enrollee populations).
#[allow(clippy::too_many_arguments)]
fn eval_equilibrium_step_ws(
    templates: &[AcaPlanInput],
    pre: &PrecomputedEnrolleeData,
    premiums: &[f64],
    ra_config: &RiskAdjustmentConfig,
    eq_config: &AcaEquilibriumConfig,
    enable_ra: bool,
    step_threads: usize,
    ws: &mut EquilibriumStepWorkspace,
) -> Result<()> {
    let n_plans = templates.len();
    let n_enr = pre.member_months.len();
    let alpha_p = eq_config.price_sensitivity;
    let inv_alpha_p = 1.0 / alpha_p;

    ws.mm.fill(0.0);
    ws.risk_mm.fill(0.0);
    ws.arf_mm.fill(0.0);
    ws.claims.fill(0.0);
    ws.hcrp_ex.fill(0.0);

    let mut cs_sum = 0.0_f64;
    let mut cs_comp = 0.0_f64;

    if step_threads > 1 && n_enr >= 4096 {
        let n_t = step_threads.min(n_enr / 1024).max(1);
        let chunk_size = n_enr.div_ceil(n_t);
        if ws.partials.len() < n_t {
            ws.partials
                .resize_with(n_t, || EquilibriumChunkAccum::new(n_plans));
        }
        for part in &mut ws.partials[..n_t] {
            part.reset();
        }

        let hcrp_att = ra_config.hcrp_attachment_point;
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_t);
            for (t_idx, part) in ws.partials[..n_t].iter_mut().enumerate() {
                let start = t_idx * chunk_size;
                let end = (start + chunk_size).min(n_enr);
                handles.push(scope.spawn(move || {
                    let mut loc_cs_s = 0.0_f64;
                    let mut loc_cs_c = 0.0_f64;
                    for idx in start..end {
                        let age_rel = pre.age_rel[idx];
                        let tot_spend_pmpm = pre.tot_spend_pmpm[idx];
                        let tot_spend = pre.base_tot_spend[idx];
                        let r_base = pre.base_unit_risk[idx];
                        let mm_n = pre.member_months[idx];
                        let age_f = pre.age_rating_factor[idx];

                        let mut max_u = f64::NEG_INFINITY;
                        for i in 0..n_plans {
                            let u = alpha_p
                                * (tot_spend_pmpm * pre.plan_av_idf[i] - premiums[i] * age_rel);
                            part.u_buf[i] = u;
                            if u > max_u {
                                max_u = u;
                            }
                        }
                        let mut exp_sum = 0.0_f64;
                        for i in 0..n_plans {
                            let e = (part.u_buf[i] - max_u).exp();
                            part.p_buf[i] = e;
                            exp_sum += e;
                        }
                        let lse = max_u + exp_sum.ln();
                        neumaier_push(&mut loc_cs_s, &mut loc_cs_c, lse * inv_alpha_p);
                        let inv_exp_sum = 1.0 / exp_sum;

                        for i in 0..n_plans {
                            let prob = part.p_buf[i] * inv_exp_sum;
                            let w_mm = prob * mm_n;
                            let plan_claim = tot_spend * pre.plan_av_idf[i];
                            let plrs_ni = r_base * pre.plan_av[i];
                            part.mm[i] += w_mm;
                            part.risk_mm[i] += w_mm * plrs_ni;
                            part.arf_mm[i] += w_mm * age_f;
                            part.claims[i] += prob * plan_claim;
                            if plan_claim > hcrp_att {
                                part.hcrp_ex[i] += prob * (plan_claim - hcrp_att);
                            }
                        }
                    }
                    part.cs = loc_cs_s + loc_cs_c;
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        for part in &ws.partials[..n_t] {
            neumaier_push(&mut cs_sum, &mut cs_comp, part.cs);
            for i in 0..n_plans {
                ws.mm[i] += part.mm[i];
                ws.risk_mm[i] += part.risk_mm[i];
                ws.arf_mm[i] += part.arf_mm[i];
                ws.claims[i] += part.claims[i];
                ws.hcrp_ex[i] += part.hcrp_ex[i];
            }
        }
    } else {
        for idx in 0..n_enr {
            let age_rel = pre.age_rel[idx];
            let tot_spend_pmpm = pre.tot_spend_pmpm[idx];
            let tot_spend = pre.base_tot_spend[idx];
            let r_base = pre.base_unit_risk[idx];
            let mm_n = pre.member_months[idx];
            let age_f = pre.age_rating_factor[idx];

            let mut max_u = f64::NEG_INFINITY;
            for i in 0..n_plans {
                let u = alpha_p * (tot_spend_pmpm * pre.plan_av_idf[i] - premiums[i] * age_rel);
                ws.util_buf[i] = u;
                if u > max_u {
                    max_u = u;
                }
            }
            let mut exp_sum = 0.0_f64;
            for i in 0..n_plans {
                let e = (ws.util_buf[i] - max_u).exp();
                ws.probs_buf[i] = e;
                exp_sum += e;
            }
            let lse = max_u + exp_sum.ln();
            neumaier_push(&mut cs_sum, &mut cs_comp, lse * inv_alpha_p);
            let inv_exp_sum = 1.0 / exp_sum;

            for i in 0..n_plans {
                let prob = ws.probs_buf[i] * inv_exp_sum;
                let w_mm = prob * mm_n;
                let plan_claim = tot_spend * pre.plan_av_idf[i];
                let plrs_ni = r_base * pre.plan_av[i];
                ws.mm[i] += w_mm;
                ws.risk_mm[i] += w_mm * plrs_ni;
                ws.arf_mm[i] += w_mm * age_f;
                ws.claims[i] += prob * plan_claim;
                if plan_claim > ra_config.hcrp_attachment_point {
                    ws.hcrp_ex[i] += prob * (plan_claim - ra_config.hcrp_attachment_point);
                }
            }
        }
    }

    let total_mm = neumaier_sum(&ws.mm);
    for i in 0..n_plans {
        ws.shares[i] = ws.mm[i] / total_mm;
    }
    ws.mean_cs = (cs_sum + cs_comp) / (n_enr as f64);

    // Compute RA + HCRP PMPM transfers if enabled.
    ws.transfer_pmpm.fill(0.0);
    if enable_ra {
        let state_avg_p = dot_unrolled4_raw(&ws.shares, premiums);
        let adj_base = ra_config.admin_cost_factor * state_avg_p;
        let mut denom_risk = 0.0_f64;
        let mut denom_rate = 0.0_f64;
        let mut earned_tot = 0.0_f64;
        let mut hcrp_tot = 0.0_f64;

        for i in 0..n_plans {
            let p_cur = premiums[i].max(1.0);
            let (mm_i, plrs_i, arf_i, hcrp_i) = if ws.mm[i] > 1e-9 {
                (
                    ws.mm[i],
                    (ws.risk_mm[i] / ws.mm[i]).max(1e-6),
                    (ws.arf_mm[i] / ws.mm[i]).max(1e-6),
                    ws.hcrp_ex[i],
                )
            } else {
                // An unravelled plan earns zero premium and zero HCRP claims.
                (0.0, templates[i].plrs, templates[i].arf, 0.0)
            };
            let ig = templates[i].idf * templates[i].gcf;
            denom_risk += ws.shares[i] * plrs_i * ig;
            denom_rate += ws.shares[i] * templates[i].av * arf_i * ig;
            earned_tot += mm_i * p_cur;
            ws.hcrp_reimb[i] = if ra_config.enable_hcrp {
                ra_config.hcrp_coinsurance * hcrp_i
            } else {
                0.0
            };
            hcrp_tot += ws.hcrp_reimb[i];
        }

        let tau_hcrp = if ra_config.enable_hcrp && earned_tot > 0.0 {
            hcrp_tot / earned_tot
        } else {
            0.0
        };

        for i in 0..n_plans {
            let p_cur = premiums[i].max(1.0);
            let (mm_i, plrs_i, arf_i) = if ws.mm[i] > 1e-9 {
                (
                    ws.mm[i],
                    (ws.risk_mm[i] / ws.mm[i]).max(1e-6),
                    (ws.arf_mm[i] / ws.mm[i]).max(1e-6),
                )
            } else {
                (0.0, templates[i].plrs, templates[i].arf)
            };
            let ig = templates[i].idf * templates[i].gcf;
            let t_ra = ((plrs_i * ig) / denom_risk - (templates[i].av * arf_i * ig) / denom_rate)
                * adj_base;
            let t_hcrp = if ra_config.enable_hcrp && mm_i > 1e-9 {
                ws.hcrp_reimb[i] / mm_i - tau_hcrp * p_cur
            } else {
                0.0
            };
            ws.transfer_pmpm[i] = t_ra + t_hcrp;
        }
    }

    for i in 0..n_plans {
        let ac_pmpm = if ws.mm[i] > 1e-9 {
            ws.claims[i] / ws.mm[i]
        } else {
            premiums[i] * (1.0 - templates[i].admin_ratio)
        };
        let net_cost = (ac_pmpm - ws.transfer_pmpm[i]).max(1.0);
        ws.target_premiums[i] = net_cost / (1.0 - templates[i].admin_ratio);
    }

    Ok(())
}

fn materialize_plans_from_ws(
    templates: &[AcaPlanInput],
    premiums: &[f64],
    ws: &EquilibriumStepWorkspace,
) -> Vec<AcaPlanInput> {
    let mut plans_cur = Vec::with_capacity(templates.len());
    for (i, tmpl) in templates.iter().enumerate() {
        let mut p = tmpl.clone();
        p.premium_pmpm = premiums[i].max(1.0);
        if ws.mm[i] > 1e-9 {
            p.member_months = ws.mm[i];
            p.plrs = (ws.risk_mm[i] / ws.mm[i]).max(1e-6);
            p.arf = (ws.arf_mm[i] / ws.mm[i]).max(1e-6);
            p.allowable_claims = ws.claims[i];
            p.hcrp_excess_claims = ws.hcrp_ex[i];
        }
        plans_cur.push(p);
    }
    plans_cur
}

fn solve_single_equilibrium(
    templates: &[AcaPlanInput],
    pre: &PrecomputedEnrolleeData,
    ra_config: &RiskAdjustmentConfig,
    eq_config: &AcaEquilibriumConfig,
    enable_ra: bool,
    step_threads: usize,
) -> Result<SingleEquilibriumOutput> {
    let n_plans = templates.len();
    let mut p: Vec<f64> = templates.iter().map(|t| t.premium_pmpm).collect();
    let mut ws = EquilibriumStepWorkspace::new(n_plans, step_threads);
    let mut iters = 0usize;
    let eta = eq_config.damping;

    for iter in 1..=eq_config.max_iter {
        iters = iter;
        eval_equilibrium_step_ws(
            templates,
            pre,
            &p,
            ra_config,
            eq_config,
            enable_ra,
            step_threads,
            &mut ws,
        )?;
        let mut max_res = 0.0_f64;
        for i in 0..n_plans {
            let res = (p[i] - ws.target_premiums[i]).abs();
            if res > max_res {
                max_res = res;
            }
            p[i] = ((1.0 - eta) * p[i] + eta * ws.target_premiums[i]).max(1.0);
        }
        if max_res <= eq_config.tol {
            eval_equilibrium_step_ws(
                templates,
                pre,
                &p,
                ra_config,
                eq_config,
                enable_ra,
                step_threads,
                &mut ws,
            )?;
            let plans_cur = materialize_plans_from_ws(templates, &p, &ws);
            return Ok(SingleEquilibriumOutput {
                premiums: p,
                shares: ws.shares,
                plans_cur,
                mean_cs: ws.mean_cs,
                iters,
            });
        }
    }

    // Polish with zero-allocation damped Newton-Raphson reusing `ws`.
    let newton_res = newton_system_into(
        |x, out| {
            eval_equilibrium_step_ws(
                templates,
                pre,
                x,
                ra_config,
                eq_config,
                enable_ra,
                step_threads,
                &mut ws,
            )?;
            for i in 0..n_plans {
                out[i] = x[i] - ws.target_premiums[i];
            }
            Ok(())
        },
        &p,
        eq_config.tol,
        40,
    );

    if let Ok((p_polished, n_iters)) = newton_res {
        eval_equilibrium_step_ws(
            templates,
            pre,
            &p_polished,
            ra_config,
            eq_config,
            enable_ra,
            step_threads,
            &mut ws,
        )?;
        let plans_cur = materialize_plans_from_ws(templates, &p_polished, &ws);
        return Ok(SingleEquilibriumOutput {
            premiums: p_polished,
            shares: ws.shares,
            plans_cur,
            mean_cs: ws.mean_cs,
            iters: iters + n_iters,
        });
    }

    eval_equilibrium_step_ws(
        templates,
        pre,
        &p,
        ra_config,
        eq_config,
        enable_ra,
        step_threads,
        &mut ws,
    )?;
    let max_res = p
        .iter()
        .zip(ws.target_premiums.iter())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    if max_res <= eq_config.tol * 1e3 {
        let plans_cur = materialize_plans_from_ws(templates, &p, &ws);
        return Ok(SingleEquilibriumOutput {
            premiums: p,
            shares: ws.shares,
            plans_cur,
            mean_cs: ws.mean_cs,
            iters,
        });
    }

    Err(EinavselError::ConvergenceFailure {
        solver: String::from("aca::solve_aca_equilibrium"),
        iterations: iters,
        residual: max_res,
    })
}

/// Solve multi-plan zero-profit competitive premium equilibrium without and with CMS/HHS
/// zero-sum risk adjustment (auto-detects available parallelism).
pub fn solve_aca_equilibrium(
    initial_plans: &[AcaPlanInput],
    enrollees: &[AcaEnrolleeRecord],
    ra_config: &RiskAdjustmentConfig,
    rc_config: &RiskCorridorConfig,
    eq_config: &AcaEquilibriumConfig,
) -> Result<AcaEquilibriumResult> {
    solve_aca_equilibrium_with_threads(initial_plans, enrollees, ra_config, rc_config, eq_config, 0)
}

/// Solve multi-plan zero-profit competitive premium equilibrium without and with CMS/HHS
/// zero-sum risk adjustment using up to `num_threads` worker threads (`0` = auto-detect).
pub fn solve_aca_equilibrium_with_threads(
    initial_plans: &[AcaPlanInput],
    enrollees: &[AcaEnrolleeRecord],
    ra_config: &RiskAdjustmentConfig,
    rc_config: &RiskCorridorConfig,
    eq_config: &AcaEquilibriumConfig,
    num_threads: usize,
) -> Result<AcaEquilibriumResult> {
    if initial_plans.len() < 2 || enrollees.is_empty() {
        return Err(EinavselError::insufficient_data(
            "aca::solve_aca_equilibrium",
            2,
            initial_plans.len(),
        ));
    }
    ra_config.validate()?;
    rc_config.validate()?;
    if !eq_config.price_sensitivity.is_finite()
        || eq_config.price_sensitivity <= 0.0
        || !eq_config.damping.is_finite()
        || eq_config.damping <= 0.0
        || eq_config.damping > 1.0
        || !eq_config.tol.is_finite()
        || eq_config.tol <= 0.0
        || eq_config.max_iter == 0
    {
        return Err(EinavselError::invalid_param(
            "AcaEquilibriumConfig",
            "invalid equilibrium solver configuration",
        ));
    }
    for plan in initial_plans {
        plan.validate()?;
    }
    for (idx, e) in enrollees.iter().enumerate() {
        e.validate(initial_plans.len(), idx)?;
    }

    let n_enr = enrollees.len();
    let mut member_months = Vec::with_capacity(n_enr);
    let mut age_rating_factor = Vec::with_capacity(n_enr);
    let mut base_tot_spend = Vec::with_capacity(n_enr);
    let mut tot_spend_pmpm = Vec::with_capacity(n_enr);
    let mut base_unit_risk = Vec::with_capacity(n_enr);
    let mut age_mm_s = 0.0_f64;
    let mut age_mm_c = 0.0_f64;
    let mut mm_s = 0.0_f64;
    let mut mm_c = 0.0_f64;

    for e in enrollees {
        let orig_plan = &initial_plans[e.plan_index];
        let denom = (orig_plan.av * orig_plan.idf).max(1e-6);
        let ts = e.plan_paid_claims / denom;
        member_months.push(e.member_months);
        age_rating_factor.push(e.age_rating_factor);
        base_tot_spend.push(ts);
        tot_spend_pmpm.push(ts / e.member_months);
        base_unit_risk.push(e.risk_score() / orig_plan.av.max(1e-6));
        neumaier_push(
            &mut age_mm_s,
            &mut age_mm_c,
            e.member_months * e.age_rating_factor,
        );
        neumaier_push(&mut mm_s, &mut mm_c, e.member_months);
    }
    let mean_age_factor = (age_mm_s + age_mm_c) / (mm_s + mm_c);
    let age_rel: Vec<f64> = age_rating_factor
        .iter()
        .map(|&a| a / mean_age_factor)
        .collect();
    let plan_av_idf: Vec<f64> = initial_plans.iter().map(|p| p.av * p.idf).collect();
    let plan_av: Vec<f64> = initial_plans.iter().map(|p| p.av).collect();

    let pre = PrecomputedEnrolleeData {
        member_months,
        age_rating_factor,
        age_rel,
        base_tot_spend,
        tot_spend_pmpm,
        base_unit_risk,
        plan_av_idf,
        plan_av,
    };

    let total_threads = if num_threads == 0 {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    // Solve both no-RA and with-RA multi-plan equilibria concurrently via std::thread::scope,
    // splitting any remaining thread budget across inner enrollee-chunk reductions.
    let (eq_no_ra, eq_with_ra) = if total_threads >= 2 && n_enr >= 128 {
        let inner_threads = (total_threads / 2).max(1);
        let mut r_no: Option<Result<SingleEquilibriumOutput>> = None;
        let mut r_ra: Option<Result<SingleEquilibriumOutput>> = None;
        thread::scope(|scope| {
            let h_no = scope.spawn(|| {
                solve_single_equilibrium(
                    initial_plans,
                    &pre,
                    ra_config,
                    eq_config,
                    false,
                    inner_threads,
                )
            });
            let h_ra = scope.spawn(|| {
                solve_single_equilibrium(
                    initial_plans,
                    &pre,
                    ra_config,
                    eq_config,
                    true,
                    inner_threads,
                )
            });
            r_no = h_no.join().ok();
            r_ra = h_ra.join().ok();
        });
        let no_ra = r_no.ok_or_else(|| {
            EinavselError::numerical("aca::solve_aca_equilibrium", "no-RA worker panicked")
        })??;
        let with_ra = r_ra.ok_or_else(|| {
            EinavselError::numerical("aca::solve_aca_equilibrium", "with-RA worker panicked")
        })??;
        (no_ra, with_ra)
    } else {
        let no_ra = solve_single_equilibrium(initial_plans, &pre, ra_config, eq_config, false, 1)?;
        let with_ra = solve_single_equilibrium(initial_plans, &pre, ra_config, eq_config, true, 1)?;
        (no_ra, with_ra)
    };

    let equilibrium_transfers =
        simulate_aca_transfers(&eq_with_ra.plans_cur, ra_config, rc_config)?;
    let consumer_surplus_gain = eq_with_ra.mean_cs - eq_no_ra.mean_cs;

    Ok(AcaEquilibriumResult {
        premiums_no_ra: eq_no_ra.premiums,
        shares_no_ra: eq_no_ra.shares,
        premiums_with_ra: eq_with_ra.premiums,
        shares_with_ra: eq_with_ra.shares,
        equilibrium_transfers,
        iter_no_ra: eq_no_ra.iters,
        iter_with_ra: eq_with_ra.iters,
        consumer_surplus_gain,
    })
}
