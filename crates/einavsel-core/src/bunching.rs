//! Saez (2010), Chetty et al. (2011), Kleven (2016) & Einav, Finkelstein & Schrimpf (2015, QJE)
//! polynomial counterfactual bunching estimator for nonlinear budget-set kinks and notches.
//!
//! Supports Medicare Part D Initial Coverage Limit (donut hole) convex kinks, deductible
//! non-convex kinks, exact closed-form & iterative integration constraints, static and dynamic
//! spending elasticities, and deterministic parallel bootstrap standard errors.
//!
//! See `docs/MATH_SPEC.md` Section 3 for proofs, exact FWL reduction, and DOF formulas.

use std::thread;

use crate::error::{EinavselError, Result};
use crate::linalg::{dot_unrolled4_raw, Matrix, QrFactorization};
use crate::optim::brent_root;
use crate::rng::{FastUniformRange, Rng};
use crate::stats::{
    neumaier_sum, normal_inv_cdf, normal_two_sided_p, quantile, ConfidenceInterval, Welford,
};

/// Alignment of histogram bins relative to the kink threshold $z^*$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinAlignment {
    /// Kink bin $j^*$ is centered directly on $z^*$: $[z^* - \delta/2, z^* + \delta/2)$.
    CenteredOnKink,
    /// Kink bin $j^*$ starts at $z^*$: $[z^*, z^* + \delta)$.
    LeftEdgeAtKink,
}

/// Mass-conservation integration constraint applied above the excluded window $z_U$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrationConstraint {
    /// Unshifted polynomial counterfactual (no integration adjustment).
    None,
    /// Chetty et al. (2011) / Kleven (2016) proportional upward shift of upper counts ($j > j_U$),
    /// solved via exact closed-form fixed-point equivalence.
    MultiplicativeUpperShift,
    /// Uniform additive shift across upper bins ($j > j_U$).
    AdditiveUpperShift,
}

/// Counterfactual density height $\hat{h}_0$ used to normalize excess bunching mass $\hat{b} = \hat{B}/\hat{h}_0$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizationMode {
    /// Mean counterfactual count across the excluded window $[z_L, z_U]$ (Chetty et al. 2011 / Kleven 2016 default).
    ExcludedWindowAverage,
    /// Counterfactual count at the single kink bin $z^*$ (Saez 2010).
    KinkBin,
}

/// Bootstrap resampling scheme for bunching standard errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootstrapMethod {
    /// Chetty et al. (2011) / Kleven (2016) parametric residual bootstrap over bins.
    Residual,
    /// Exact nonparametric multinomial resampling of total window count $N_{\text{win}}$ across bins.
    Multinomial,
}

/// Budget-set kink price parameters at threshold $z^*$.
#[derive(Debug, Clone, Copy)]
pub struct KinkSpec {
    /// Kink spending threshold $z^* > 0$ (e.g., Medicare Part D ICL or plan deductible).
    pub threshold: f64,
    /// Marginal out-of-pocket price (coinsurance rate) $p_1 > 0$ immediately below $z^*$.
    pub price_below: f64,
    /// Marginal out-of-pocket price (coinsurance rate) $p_2 > 0$ immediately above $z^*$.
    pub price_above: f64,
}

impl KinkSpec {
    /// Validate positive threshold and strictly positive, distinct marginal prices.
    pub fn validate(&self) -> Result<()> {
        self.validate_inner(false)
    }

    fn validate_inner(&self, allow_equal_prices: bool) -> Result<()> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 {
            return Err(EinavselError::invalid_param(
                "threshold",
                "kink threshold z* must be finite and strictly positive",
            ));
        }
        if !self.price_below.is_finite()
            || !self.price_above.is_finite()
            || self.price_below <= 0.0
            || self.price_above <= 0.0
            || (!allow_equal_prices && (self.price_above - self.price_below).abs() <= f64::EPSILON)
        {
            return Err(EinavselError::invalid_param(
                "price_below/price_above",
                if allow_equal_prices {
                    "require finite positive marginal prices across the notch"
                } else {
                    "require finite positive and distinct marginal prices across the kink"
                },
            ));
        }
        Ok(())
    }

    /// True if the kink is convex ($p_2 > p_1$, e.g., Medicare Part D donut hole).
    pub fn is_convex(&self) -> bool {
        self.price_above > self.price_below
    }
}

/// Optional Einav, Finkelstein & Schrimpf (2015, QJE) dynamic Part D shadow-price parameters.
#[derive(Debug, Clone, Copy)]
pub struct DynamicPartDParams {
    /// Forward-looking discount weight $\beta_{\text{disc}} \in [0, 1]$ on expected end-of-year price.
    pub discount_weight: f64,
    /// Expected end-of-year marginal price below kink $p_1^{\text{EOY}} > 0$.
    pub eoy_price_below: f64,
    /// Expected end-of-year marginal price above kink $p_2^{\text{EOY}} > 0$.
    pub eoy_price_above: f64,
}

/// Configuration for the Saez (2010) / Kleven (2016) polynomial counterfactual bunching estimator.
#[derive(Debug, Clone)]
pub struct BunchingConfig {
    /// Kink threshold and marginal price parameters.
    pub kink: KinkSpec,
    /// Equal bin width $\delta > 0$.
    pub bin_width: f64,
    /// Lower estimation window bound $z_{\min} < z_L$.
    pub window_min: f64,
    /// Upper estimation window bound $z_{\max} > z_U$.
    pub window_max: f64,
    /// Lower excluded manipulation window bound $z_L \le z^*$.
    pub excluded_lower: f64,
    /// Upper excluded manipulation window bound $z_U \ge z^*$.
    pub excluded_upper: f64,
    /// Polynomial degree $q \ge 1$ (typical Kleven/Chetty default `7`).
    pub poly_degree: usize,
    /// Bin alignment convention relative to $z^*$.
    pub alignment: BinAlignment,
    /// Integration constraint enforcing total mass conservation.
    pub integration_constraint: IntegrationConstraint,
    /// Counterfactual height normalization convention for $\hat{b}$.
    pub normalization: NormalizationMode,
    /// Bootstrap method (`Residual` or `Multinomial`).
    pub bootstrap_method: BootstrapMethod,
    /// Number of parallel deterministic bootstrap replications (default `500`; `0` disables bootstrap).
    pub bootstrap_reps: usize,
    /// Deterministic base PRNG seed for bootstrap streams.
    pub bootstrap_seed: u64,
    /// Apply exact small-sample residual DOF inflation $\sqrt{J_{\text{in}} / (J_{\text{in}} - q - 1)}$.
    pub residual_dof_adjust: bool,
    /// Whether to clamp synthetic bootstrap bin counts at 0 (`false` matches canonical Chetty-Kleven).
    pub clamp_bootstrap_nonnegative: bool,
    /// Nominal confidence interval level (default `0.95`).
    pub confidence_level: f64,
    /// Optional EFS (2015) dynamic shadow-price adjustment parameters.
    pub dynamic_part_d: Option<DynamicPartDParams>,
    /// Number of worker threads for `std::thread::scope` bootstrap (`0` = auto).
    pub num_threads: usize,
}

impl BunchingConfig {
    /// Validate window bounds, excluded interval, polynomial degree, and kink parameters.
    pub fn validate(&self) -> Result<()> {
        self.validate_inner(false)
    }

    fn validate_inner(&self, allow_equal_prices: bool) -> Result<()> {
        self.kink.validate_inner(allow_equal_prices)?;
        if !self.bin_width.is_finite() || self.bin_width <= 0.0 {
            return Err(EinavselError::invalid_param(
                "bin_width",
                "bin_width must be finite and strictly positive",
            ));
        }
        if !(self.window_min < self.excluded_lower
            && self.excluded_lower <= self.kink.threshold
            && self.kink.threshold <= self.excluded_upper
            && self.excluded_upper < self.window_max)
        {
            return Err(EinavselError::invalid_param(
                "window",
                "require window_min < excluded_lower <= threshold <= excluded_upper < window_max",
            ));
        }
        if self.poly_degree == 0 {
            return Err(EinavselError::invalid_param(
                "poly_degree",
                "polynomial degree q must be >= 1",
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
        if let Some(dp) = self.dynamic_part_d {
            if !dp.discount_weight.is_finite()
                || !(0.0..=1.0).contains(&dp.discount_weight)
                || !dp.eoy_price_below.is_finite()
                || !dp.eoy_price_above.is_finite()
                || dp.eoy_price_below <= 0.0
                || dp.eoy_price_above <= 0.0
            {
                return Err(EinavselError::invalid_param(
                    "dynamic_part_d",
                    "invalid dynamic Part D shadow-price parameters",
                ));
            }
        }
        Ok(())
    }
}

/// Per-bin observed count, fitted counterfactual, and residual diagnostic.
#[derive(Debug, Clone, Copy)]
pub struct BunchingBin {
    /// Integer bin offset $d_j = j - j^*$ relative to the kink bin.
    pub offset: i64,
    /// Bin midpoint coordinate $z_j$.
    pub center: f64,
    /// Observed count $C_j$.
    pub observed: f64,
    /// Unshifted counterfactual count $\hat{C}_j^{(0)}$.
    pub counterfactual_unshifted: f64,
    /// Integration-constrained counterfactual count $\hat{C}_j^*$.
    pub counterfactual: f64,
    /// Regression residual $\hat{\nu}_j = C_j - \hat{C}_j^{(0)}$ (`0.0` inside excluded window).
    pub residual: f64,
    /// True if bin $j$ lies inside the excluded manipulation window $[z_L, z_U]$.
    pub is_excluded: bool,
}

/// Complete output of the Saez (2010) / Kleven (2016) bunching estimator.
#[derive(Debug, Clone)]
pub struct BunchingResult {
    /// Per-bin observed counts and fitted counterfactuals (length $J$).
    pub bins: Vec<BunchingBin>,
    /// Total observed observations falling inside $[z_{\min}, z_{\max}]$.
    pub total_in_window: f64,
    /// Number of included (non-excluded) bins $J_{\text{in}}$.
    pub n_included_bins: usize,
    /// Number of excluded bins $J_{\text{ex}}$.
    pub n_excluded_bins: usize,
    /// Regression degrees of freedom $df = J_{\text{in}} - (q + 1)$.
    pub df: usize,
    /// Counterfactual polynomial goodness-of-fit $R^2$ on the included bins $\mathcal{I}$.
    pub r_squared: f64,
    /// Unbiased residual standard error $\hat{\sigma}_\nu = \sqrt{\mathrm{RSS} / df}$ on $\mathcal{I}$.
    pub rmse: f64,
    /// Fitted polynomial coefficients $\hat{\boldsymbol{\beta}}^*$ in standardized coordinates $u_j$.
    pub poly_coeffs: Vec<f64>,
    /// Upper-tail shift factor $\phi^*$ enforcing mass conservation (`0.0` when unconstrained).
    pub integration_shift_factor: f64,
    /// Mass conservation discrepancy $|\sum_j \hat{C}_j^* - \sum_j C_j|$ (machine zero under constraint).
    pub mass_conservation_error: f64,
    /// Raw excess bunching count $\hat{B}^* = \sum_{j \in \mathcal{E}} (C_j - \hat{C}_j^*)$.
    pub excess_count: f64,
    /// Counterfactual density height $\hat{h}_0$ at the kink.
    pub counterfactual_height: f64,
    /// Normalized excess bunching mass $\hat{b} = \hat{B}^* / \hat{h}_0$.
    pub excess_mass_b: f64,
    /// Implied marginal buncher spending response $\Delta \hat{z}^* = \hat{b} \cdot \delta$.
    pub delta_z: f64,
    /// Exact isoelastic static spending elasticity $\hat{\varepsilon}_{\text{exact}}$ (`None` if $1 + \Delta z^*/z^* \le 0$).
    pub elasticity_exact: Option<f64>,
    /// Small-kink linear elasticity approximation $\hat{\varepsilon}_{\text{linear}}$.
    pub elasticity_linear: f64,
    /// Optional EFS (2015) dynamic shadow-price elasticity.
    pub elasticity_dynamic: Option<f64>,
    /// Bootstrap standard error $\widehat{\mathrm{SE}}(\hat{b})$.
    pub se_b: Option<f64>,
    /// Bootstrap standard error $\widehat{\mathrm{SE}}(\hat{\varepsilon}_{\text{exact}})$.
    pub se_elasticity_exact: Option<f64>,
    /// Bootstrap standard error $\widehat{\mathrm{SE}}(\hat{\varepsilon}_{\text{linear}})$.
    pub se_elasticity_linear: Option<f64>,
    /// Percentile confidence interval for $\hat{b}$.
    pub ci_b_percentile: Option<ConfidenceInterval>,
    /// Normal-approximation confidence interval for $\hat{b}$.
    pub ci_b_normal: Option<ConfidenceInterval>,
    /// Percentile confidence interval for $\hat{\varepsilon}_{\text{exact}}$.
    pub ci_elasticity_exact_percentile: Option<ConfidenceInterval>,
    /// Percentile confidence interval for $\hat{\varepsilon}_{\text{linear}}$.
    pub ci_elasticity_linear_percentile: Option<ConfidenceInterval>,
    /// Two-sided Wald $z$-statistic $\hat{b} / \widehat{\mathrm{SE}}(\hat{b})$.
    pub t_stat_b: Option<f64>,
    /// Two-sided $p$-value testing $H_0 : b = 0$.
    pub p_value_b: Option<f64>,
    /// Two-sided $p$-value testing $H_0 : \varepsilon_{\text{exact}} = 0$.
    pub p_value_elasticity_exact: Option<f64>,
    /// Number of valid bootstrap replications completed.
    pub bootstrap_valid_reps: usize,
    /// Number of failed/degenerate bootstrap replications skipped.
    pub bootstrap_failed_reps: usize,
}

/// Configuration for the Kleven & Waseem (2013, QJE) dominated-region notch extension.
#[derive(Debug, Clone)]
pub struct NotchConfig {
    /// Underlying bunching polynomial configuration.
    pub base: BunchingConfig,
    /// Discrete lump-sum out-of-pocket jump $\Delta T > 0$ at $z^*$.
    pub discrete_jump: f64,
    /// Upper boundary $z^* + \Delta z^D$ of the strictly dominated spending region.
    pub dominated_upper: f64,
}

/// Output of the Kleven & Waseem (2013) notch bunching adjustment and structural elasticity solver.
#[derive(Debug, Clone)]
pub struct NotchResult {
    /// Base polynomial bunching result.
    pub base: BunchingResult,
    /// Observed mass remaining in the strictly dominated region.
    pub dominated_observed: f64,
    /// Counterfactual mass predicted in the strictly dominated region.
    pub dominated_counterfactual: f64,
    /// Optimization-friction share $a^* = \text{obs}_{\mathcal{D}} / \text{cf}_{\mathcal{D}}$.
    pub friction_share: f64,
    /// Friction-adjusted excess mass $\hat{b}_{\text{adj}} = \hat{b} / (1 - a^*)$.
    pub friction_adjusted_b: f64,
    /// Friction-adjusted marginal buncher spending response $\Delta \hat{z}^*_{\text{adj}} = \hat{b}_{\text{adj}} \cdot \delta$.
    pub friction_adjusted_delta_z: f64,
    /// Kleven & Waseem (2013, QJE Eq. 5) reduced-form notch elasticity approximation
    /// $\hat{\varepsilon}_R = \frac{1}{2} \frac{(\Delta \hat{z}^*_{\text{adj}} / z^*)^2}{\Delta T / (p_1 z^*)}$.
    pub elasticity_reduced_form: f64,
    /// Exact Kleven & Waseem (2013) structural isoelastic spending elasticity solving the
    /// marginal buncher's exact indifference condition between $z^*$ and the interior optimum above $z^*$.
    pub elasticity_structural: Option<f64>,
}

/// Bin raw individual annual spending observations $\{m_i\}_{i=1}^N$ into histogram counts
/// aligned to `config`, returning `(offset, bin_center, count)` tuples.
pub fn bin_spending(spending: &[f64], config: &BunchingConfig) -> Result<Vec<(i64, f64, f64)>> {
    config.validate()?;
    if spending.is_empty() {
        return Err(EinavselError::insufficient_data(
            "bunching::bin_spending",
            1,
            0,
        ));
    }

    let z_star = config.kink.threshold;
    let delta = config.bin_width;

    let (d_min, d_max) = match config.alignment {
        BinAlignment::CenteredOnKink => {
            let lo = ((config.window_min - z_star) / delta - 1e-12).ceil() as i64;
            let hi = ((config.window_max - z_star) / delta + 1e-12).floor() as i64;
            (lo, hi)
        }
        BinAlignment::LeftEdgeAtKink => {
            let lo = ((config.window_min - z_star) / delta + 1e-12).floor() as i64;
            let hi = ((config.window_max - z_star) / delta - 1e-12).ceil() as i64 - 1;
            (lo, hi)
        }
    };

    if d_max <= d_min {
        return Err(EinavselError::invalid_param(
            "window/bin_width",
            "estimation window contains too few bins",
        ));
    }
    let n_bins = (d_max - d_min + 1) as usize;
    let mut counts = vec![0.0_f64; n_bins];

    let inv_delta = 1.0 / delta;
    match config.alignment {
        BinAlignment::CenteredOnKink => {
            for (i, &m) in spending.iter().enumerate() {
                if !m.is_finite() {
                    return Err(EinavselError::non_finite(format!(
                        "bunching::bin_spending[{i}]"
                    )));
                }
                let d = ((m - z_star) * inv_delta + 0.5).floor() as i64;
                if d >= d_min && d <= d_max {
                    counts[(d - d_min) as usize] += 1.0;
                }
            }
        }
        BinAlignment::LeftEdgeAtKink => {
            for (i, &m) in spending.iter().enumerate() {
                if !m.is_finite() {
                    return Err(EinavselError::non_finite(format!(
                        "bunching::bin_spending[{i}]"
                    )));
                }
                let d = ((m - z_star) * inv_delta).floor() as i64;
                if d >= d_min && d <= d_max {
                    counts[(d - d_min) as usize] += 1.0;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n_bins);
    for (idx, &count) in counts.iter().enumerate() {
        let d = d_min + (idx as i64);
        let center = match config.alignment {
            BinAlignment::CenteredOnKink => z_star + (d as f64) * delta,
            BinAlignment::LeftEdgeAtKink => z_star + ((d as f64) + 0.5) * delta,
        };
        out.push((d, center, count));
    }
    Ok(out)
}

/// Precomputed bin geometry & QR factorization shared across main fit and all bootstrap replicates.
struct BunchingDesign {
    x_full: Matrix,
    qr_included: QrFactorization,
    included_idx: Vec<usize>,
    excluded_idx: Vec<usize>,
    is_upper_included: Vec<bool>,
    is_excluded_mask: Vec<bool>,
    kink_bin_idx: usize,
    n_upper: usize,
    /// Precomputed least-squares response & excluded sum for `AdditiveUpperShift` (invariant to counts).
    beta_add: Vec<f64>,
    kappa_add: f64,
    /// Precomputed excluded-bin projection operator $P_{\text{ex}} = X_{\text{ex}} R^{-1} Q_{\text{in}}^\top$
    /// (`excluded_idx.len() x included_idx.len()` row-major), L1d-resident for fast bootstrap replicates.
    proj_excl: Vec<f64>,
    /// Position of `kink_bin_idx` within `excluded_idx` (if inside the excluded window).
    kink_excl_pos: Option<usize>,
}

/// Reusable flat workspace buffers for zero-allocation bunching bootstrap replicates.
struct BunchingWorkspace {
    synth: Vec<f64>,
    multinom_counts: Vec<u64>,
    c_inc: Vec<f64>,
    qtb: Vec<f64>,
    comp: Vec<f64>,
    beta0: Vec<f64>,
    cf_unshifted: Vec<f64>,
    y_high: Vec<f64>,
    beta_high: Vec<f64>,
    cf_high: Vec<f64>,
    beta_star: Vec<f64>,
    cf_final: Vec<f64>,
}

impl BunchingWorkspace {
    fn new(n_bins: usize, n_inc: usize, p_cols: usize) -> Self {
        Self {
            synth: vec![0.0_f64; n_bins],
            multinom_counts: vec![0u64; n_bins],
            c_inc: vec![0.0_f64; n_inc],
            qtb: vec![0.0_f64; p_cols],
            comp: vec![0.0_f64; p_cols],
            beta0: vec![0.0_f64; p_cols],
            cf_unshifted: vec![0.0_f64; n_bins],
            y_high: vec![0.0_f64; n_inc],
            beta_high: vec![0.0_f64; p_cols],
            cf_high: vec![0.0_f64; n_bins],
            beta_star: vec![0.0_f64; p_cols],
            cf_final: vec![0.0_f64; n_bins],
        }
    }
}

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

struct SingleBunchingFit {
    poly_coeffs: Vec<f64>,
    cf_unshifted: Vec<f64>,
    cf_final: Vec<f64>,
    shift_factor: f64,
    mass_error: f64,
    excess_count: f64,
    counterfactual_height: f64,
    excess_mass_b: f64,
    delta_z: f64,
    elasticity_exact: Option<f64>,
    elasticity_linear: f64,
    elasticity_dynamic: Option<f64>,
}

fn prepare_bunching_design(bin_centers: &[f64], config: &BunchingConfig) -> Result<BunchingDesign> {
    let j = bin_centers.len();
    for i in 0..j {
        if !bin_centers[i].is_finite() {
            return Err(EinavselError::non_finite(format!(
                "bunching::bin_centers[{i}]"
            )));
        }
        if i > 0 && bin_centers[i] <= bin_centers[i - 1] {
            return Err(EinavselError::invalid_param(
                "bin_centers",
                "bin centers must be strictly increasing",
            ));
        }
    }

    let eps = 1e-9 * config.bin_width;
    let mut included_idx = Vec::new();
    let mut excluded_idx = Vec::new();
    let mut is_upper_included = Vec::new();
    let mut is_excluded_mask = vec![false; j];
    let mut n_lower = 0usize;
    let mut n_upper = 0usize;

    let mut kink_bin_idx = 0usize;
    let mut min_kink_dist = f64::INFINITY;

    for (idx, &z) in bin_centers.iter().enumerate() {
        let dist = (z - config.kink.threshold).abs();
        if dist < min_kink_dist {
            min_kink_dist = dist;
            kink_bin_idx = idx;
        }
        if z >= config.excluded_lower - eps && z <= config.excluded_upper + eps {
            excluded_idx.push(idx);
            is_excluded_mask[idx] = true;
        } else {
            included_idx.push(idx);
            if z > config.excluded_upper + eps {
                is_upper_included.push(true);
                n_upper += 1;
            } else {
                is_upper_included.push(false);
                n_lower += 1;
            }
        }
    }

    let q = config.poly_degree;
    if excluded_idx.is_empty() {
        return Err(EinavselError::invalid_param(
            "excluded_window",
            "excluded window contains zero bins",
        ));
    }
    if n_lower == 0 || n_upper == 0 {
        return Err(EinavselError::invalid_param(
            "window",
            "require at least one included bin below excluded_lower and above excluded_upper",
        ));
    }
    if included_idx.len() <= q + 1 {
        return Err(EinavselError::insufficient_data(
            "bunching included bins",
            q + 2,
            included_idx.len(),
        ));
    }

    // Standardize coordinates u_j = (z_j - z*) / S_z in [-1, 1] for Vandermonde conditioning.
    let s_z = bin_centers.iter().fold(0.0_f64, |acc, &z| {
        acc.max((z - config.kink.threshold).abs())
    });
    if s_z <= 0.0 {
        return Err(EinavselError::invalid_param(
            "bin_centers",
            "degenerate bin span",
        ));
    }

    let p_cols = q + 1;
    let mut x_full = Matrix::zeros(j, p_cols)?;
    let mut x_inc = Matrix::zeros(included_idx.len(), p_cols)?;

    for (idx, &z) in bin_centers.iter().enumerate() {
        let u = (z - config.kink.threshold) / s_z;
        let mut pow = 1.0_f64;
        for r in 0..p_cols {
            x_full.set(idx, r, pow)?;
            pow *= u;
        }
    }
    for (row_inc, &orig_idx) in included_idx.iter().enumerate() {
        for r in 0..p_cols {
            x_inc.set(row_inc, r, x_full.get(orig_idx, r)?)?;
        }
    }

    let qr_included = x_inc.qr()?;
    if qr_included.rank < p_cols {
        return Err(EinavselError::singular(
            "bunching::prepare_bunching_design",
            format!(
                "polynomial design rank {} < {} (try lower poly_degree)",
                qr_included.rank, p_cols
            ),
        ));
    }

    // Precompute invariant AdditiveUpperShift projection once.
    let inv_upper = 1.0 / (n_upper as f64);
    let mut y_add = vec![0.0_f64; included_idx.len()];
    for (pos, &is_up) in is_upper_included.iter().enumerate() {
        if is_up {
            y_add[pos] = inv_upper;
        }
    }
    let beta_add = qr_included.solve_least_squares(&y_add)?;
    let cf_add = x_full.matvec(&beta_add)?;
    let mut ka_sum = 0.0_f64;
    let mut ka_comp = 0.0_f64;
    for &idx in &excluded_idx {
        neumaier_push(&mut ka_sum, &mut ka_comp, cf_add[idx]);
    }
    let kappa_add = ka_sum + ka_comp;

    // Precompute compact excluded-row projection operator P_ex = X_ex * R^{-1} * Q_in^T
    // (row-major: n_excluded x n_included). Since R^T v = x_ex^T => v^T Q^T = x_ex R^{-1} Q^T.
    let n_inc = included_idx.len();
    let n_ex = excluded_idx.len();
    let mut proj_excl = vec![0.0_f64; n_ex * n_inc];
    let mut v_row = vec![0.0_f64; p_cols];
    for (e_pos, &ex_idx) in excluded_idx.iter().enumerate() {
        for r in 0..p_cols {
            let mut sum = x_full.get(ex_idx, r)?;
            for (k, &vk) in v_row.iter().enumerate().take(r) {
                sum -= qr_included.r.get(k, r)? * vk;
            }
            v_row[r] = sum / qr_included.r.get(r, r)?;
        }
        qr_included
            .q
            .matvec_into(&v_row, &mut proj_excl[e_pos * n_inc..(e_pos + 1) * n_inc])?;
    }
    let kink_excl_pos = excluded_idx.iter().position(|&idx| idx == kink_bin_idx);

    Ok(BunchingDesign {
        x_full,
        qr_included,
        included_idx,
        excluded_idx,
        is_upper_included,
        is_excluded_mask,
        kink_bin_idx,
        n_upper,
        beta_add,
        kappa_add,
        proj_excl,
        kink_excl_pos,
    })
}

/// Fast zero-allocation bootstrap bunching evaluator using the L1d-resident excluded-row
/// projection operator $P_{\text{ex}} = X_{\text{ex}} R^{-1} Q_{\text{in}}^\top$ (skips `R`
/// back-substitution and non-excluded counterfactual rows).
fn fit_bunching_boot_fast(
    counts: &[f64],
    design: &BunchingDesign,
    config: &BunchingConfig,
    ws: &mut BunchingWorkspace,
) -> Result<(f64, Option<f64>, f64)> {
    let n_inc = design.included_idx.len();
    let n_ex = design.excluded_idx.len();
    for (pos, &orig_idx) in design.included_idx.iter().enumerate() {
        ws.c_inc[pos] = counts[orig_idx];
    }

    let mut b0_sum = 0.0_f64;
    let mut b0_comp = 0.0_f64;
    for (e_pos, &ex_idx) in design.excluded_idx.iter().enumerate() {
        let p_row = &design.proj_excl[e_pos * n_inc..(e_pos + 1) * n_inc];
        let cf0_e = dot_unrolled4_raw(p_row, &ws.c_inc);
        ws.cf_unshifted[e_pos] = cf0_e;
        neumaier_push(&mut b0_sum, &mut b0_comp, counts[ex_idx] - cf0_e);
    }
    let b0 = b0_sum + b0_comp;

    let mut ex_sum = 0.0_f64;
    let mut ex_comp = 0.0_f64;
    let mut h_sum = 0.0_f64;
    let mut h_comp = 0.0_f64;
    let mut kink_cf = 0.0_f64;

    match config.integration_constraint {
        IntegrationConstraint::None => {
            for (e_pos, &ex_idx) in design.excluded_idx.iter().enumerate() {
                let cf = ws.cf_unshifted[e_pos];
                neumaier_push(&mut ex_sum, &mut ex_comp, counts[ex_idx] - cf);
                neumaier_push(&mut h_sum, &mut h_comp, cf);
                if design.kink_excl_pos == Some(e_pos) {
                    kink_cf = cf;
                }
            }
        }
        IntegrationConstraint::MultiplicativeUpperShift => {
            let mut sh_sum = 0.0_f64;
            let mut sh_comp = 0.0_f64;
            for (pos, &orig_idx) in design.included_idx.iter().enumerate() {
                if design.is_upper_included[pos] {
                    let c = counts[orig_idx];
                    ws.y_high[pos] = c;
                    neumaier_push(&mut sh_sum, &mut sh_comp, c);
                } else {
                    ws.y_high[pos] = 0.0;
                }
            }
            let s_high = sh_sum + sh_comp;
            if s_high <= 0.0 {
                return Err(EinavselError::invalid_param(
                    "bin_counts",
                    "upper tail above excluded_upper has non-positive total count",
                ));
            }
            let mut kp_sum = 0.0_f64;
            let mut kp_comp = 0.0_f64;
            for e_pos in 0..n_ex {
                let p_row = &design.proj_excl[e_pos * n_inc..(e_pos + 1) * n_inc];
                let cf_h = dot_unrolled4_raw(p_row, &ws.y_high);
                ws.cf_high[e_pos] = cf_h;
                neumaier_push(&mut kp_sum, &mut kp_comp, cf_h);
            }
            let kappa = kp_sum + kp_comp;
            let denom = s_high + kappa;
            if denom.abs() <= 1e-12 * s_high.max(1.0) {
                return Err(EinavselError::ConvergenceFailure {
                    solver: String::from("bunching::integration_constraint"),
                    iterations: 1,
                    residual: denom.abs(),
                });
            }
            let phi = b0 / denom;
            for (e_pos, &ex_idx) in design.excluded_idx.iter().enumerate() {
                let cf = ws.cf_unshifted[e_pos] + phi * ws.cf_high[e_pos];
                neumaier_push(&mut ex_sum, &mut ex_comp, counts[ex_idx] - cf);
                neumaier_push(&mut h_sum, &mut h_comp, cf);
                if design.kink_excl_pos == Some(e_pos) {
                    kink_cf = cf;
                }
            }
        }
        IntegrationConstraint::AdditiveUpperShift => {
            let (b_val, eps_ex, eps_lin, _, _, _, _, _) =
                fit_single_bunching_ws(counts, design, config, ws, false)?;
            return Ok((b_val, eps_ex, eps_lin));
        }
    }

    let excess_count = ex_sum + ex_comp;
    let counterfactual_height = match config.normalization {
        NormalizationMode::ExcludedWindowAverage => (h_sum + h_comp) / (n_ex as f64),
        NormalizationMode::KinkBin => {
            if design.kink_excl_pos.is_some() {
                kink_cf
            } else {
                let (b_val, eps_ex, eps_lin, _, _, _, _, _) =
                    fit_single_bunching_ws(counts, design, config, ws, false)?;
                return Ok((b_val, eps_ex, eps_lin));
            }
        }
    };
    if !counterfactual_height.is_finite() || counterfactual_height <= 0.0 {
        return Err(EinavselError::numerical(
            "bunching::fit_bunching_boot_fast",
            "non-positive counterfactual height",
        ));
    }
    let excess_mass_b = excess_count / counterfactual_height;
    let delta_z = excess_mass_b * config.bin_width;
    let z_star = config.kink.threshold;
    let p1 = config.kink.price_below;
    let p2 = config.kink.price_above;
    let ratio = 1.0 + delta_z / z_star;
    let is_distinct_kink = (p2 - p1).abs() > f64::EPSILON;
    let elasticity_exact = if is_distinct_kink && ratio > 0.0 {
        Some(ratio.ln() / (p2 / p1).ln())
    } else {
        None
    };
    let elasticity_linear = if is_distinct_kink {
        (delta_z / z_star) / ((p2 - p1) / p1)
    } else {
        0.0
    };
    Ok((excess_mass_b, elasticity_exact, elasticity_linear))
}

/// Zero-allocation inner bunching solver returning `(excess_mass_b, elasticity_exact, elasticity_linear, elasticity_dynamic, shift_factor, mass_error, excess_count, counterfactual_height)`
/// while leaving `ws.beta_star`, `ws.cf_unshifted`, and `ws.cf_final` populated.
#[allow(clippy::type_complexity)]
fn fit_single_bunching_ws(
    counts: &[f64],
    design: &BunchingDesign,
    config: &BunchingConfig,
    ws: &mut BunchingWorkspace,
    compute_mass_error: bool,
) -> Result<(f64, Option<f64>, f64, Option<f64>, f64, f64, f64, f64)> {
    for (pos, &orig_idx) in design.included_idx.iter().enumerate() {
        ws.c_inc[pos] = counts[orig_idx];
    }

    design.qr_included.solve_least_squares_into(
        &ws.c_inc,
        &mut ws.qtb,
        &mut ws.comp,
        &mut ws.beta0,
    )?;
    design.x_full.matvec_into(&ws.beta0, &mut ws.cf_unshifted)?;

    let mut b0_sum = 0.0_f64;
    let mut b0_comp = 0.0_f64;
    for &idx in &design.excluded_idx {
        neumaier_push(
            &mut b0_sum,
            &mut b0_comp,
            counts[idx] - ws.cf_unshifted[idx],
        );
    }
    let b0 = b0_sum + b0_comp;

    let p_cols = ws.beta0.len();
    let shift_factor = match config.integration_constraint {
        IntegrationConstraint::None => {
            ws.beta_star.copy_from_slice(&ws.beta0);
            ws.cf_final.copy_from_slice(&ws.cf_unshifted);
            0.0
        }
        IntegrationConstraint::MultiplicativeUpperShift => {
            let mut sh_sum = 0.0_f64;
            let mut sh_comp = 0.0_f64;
            for (pos, &orig_idx) in design.included_idx.iter().enumerate() {
                if design.is_upper_included[pos] {
                    let c = counts[orig_idx];
                    ws.y_high[pos] = c;
                    neumaier_push(&mut sh_sum, &mut sh_comp, c);
                } else {
                    ws.y_high[pos] = 0.0;
                }
            }
            let s_high = sh_sum + sh_comp;
            if s_high <= 0.0 {
                return Err(EinavselError::invalid_param(
                    "bin_counts",
                    "upper tail above excluded_upper has non-positive total count",
                ));
            }
            design.qr_included.solve_least_squares_into(
                &ws.y_high,
                &mut ws.qtb,
                &mut ws.comp,
                &mut ws.beta_high,
            )?;
            design.x_full.matvec_into(&ws.beta_high, &mut ws.cf_high)?;
            let mut kp_sum = 0.0_f64;
            let mut kp_comp = 0.0_f64;
            for &idx in &design.excluded_idx {
                neumaier_push(&mut kp_sum, &mut kp_comp, ws.cf_high[idx]);
            }
            let kappa = kp_sum + kp_comp;
            let denom = s_high + kappa;
            if denom.abs() <= 1e-12 * s_high.max(1.0) {
                return Err(EinavselError::ConvergenceFailure {
                    solver: String::from("bunching::integration_constraint"),
                    iterations: 1,
                    residual: denom.abs(),
                });
            }
            let phi = b0 / denom;
            for c in 0..p_cols {
                ws.beta_star[c] = ws.beta0[c] + phi * ws.beta_high[c];
            }
            // Exact algebraic linearity: X * (beta0 + phi * beta_high) == cf_unshifted + phi * cf_high,
            // eliminating a redundant O(J * p) matvec per bootstrap replicate.
            for idx in 0..ws.cf_final.len() {
                ws.cf_final[idx] = ws.cf_unshifted[idx] + phi * ws.cf_high[idx];
            }
            phi
        }
        IntegrationConstraint::AdditiveUpperShift => {
            let denom = 1.0 + design.kappa_add;
            if denom.abs() <= 1e-12 {
                return Err(EinavselError::ConvergenceFailure {
                    solver: String::from("bunching::additive_integration_constraint"),
                    iterations: 1,
                    residual: denom.abs(),
                });
            }
            let b_star = b0 / denom;
            for c in 0..p_cols {
                ws.beta_star[c] = ws.beta0[c] + b_star * design.beta_add[c];
            }
            design.x_full.matvec_into(&ws.beta_star, &mut ws.cf_final)?;
            b_star / (design.n_upper as f64)
        }
    };

    let mut ex_sum = 0.0_f64;
    let mut ex_comp = 0.0_f64;
    for &idx in &design.excluded_idx {
        neumaier_push(&mut ex_sum, &mut ex_comp, counts[idx] - ws.cf_final[idx]);
    }
    let excess_count = ex_sum + ex_comp;

    let mass_error = if compute_mass_error {
        let total_obs = neumaier_sum(counts);
        let total_cf = neumaier_sum(&ws.cf_final);
        (total_cf - total_obs).abs()
    } else {
        0.0
    };

    let counterfactual_height = match config.normalization {
        NormalizationMode::ExcludedWindowAverage => {
            let mut h_sum = 0.0_f64;
            let mut h_comp = 0.0_f64;
            for &idx in &design.excluded_idx {
                neumaier_push(&mut h_sum, &mut h_comp, ws.cf_final[idx]);
            }
            (h_sum + h_comp) / (design.excluded_idx.len() as f64)
        }
        NormalizationMode::KinkBin => ws.cf_final[design.kink_bin_idx],
    };

    if !counterfactual_height.is_finite() || counterfactual_height <= 0.0 {
        return Err(EinavselError::numerical(
            "bunching::fit_single_bunching",
            format!(
                "non-positive counterfactual density height h0 = {counterfactual_height:.4e} at kink"
            ),
        ));
    }

    let excess_mass_b = excess_count / counterfactual_height;
    let delta_z = excess_mass_b * config.bin_width;
    let z_star = config.kink.threshold;
    let p1 = config.kink.price_below;
    let p2 = config.kink.price_above;

    let ratio = 1.0 + delta_z / z_star;
    let is_distinct_kink = (p2 - p1).abs() > f64::EPSILON;
    let elasticity_exact = if is_distinct_kink && ratio > 0.0 {
        Some(ratio.ln() / (p2 / p1).ln())
    } else {
        None
    };
    let elasticity_linear = if is_distinct_kink {
        (delta_z / z_star) / ((p2 - p1) / p1)
    } else {
        0.0
    };

    let elasticity_dynamic = if let Some(dp) = config.dynamic_part_d {
        let p1_eff = (1.0 - dp.discount_weight) * p1 + dp.discount_weight * dp.eoy_price_below;
        let p2_eff = (1.0 - dp.discount_weight) * p2 + dp.discount_weight * dp.eoy_price_above;
        if ratio > 0.0 && p1_eff > 0.0 && p2_eff > 0.0 && (p2_eff - p1_eff).abs() > 1e-14 {
            Some(ratio.ln() / (p2_eff / p1_eff).ln())
        } else {
            None
        }
    } else {
        None
    };

    Ok((
        excess_mass_b,
        elasticity_exact,
        elasticity_linear,
        elasticity_dynamic,
        shift_factor,
        mass_error,
        excess_count,
        counterfactual_height,
    ))
}

fn fit_single_bunching(
    counts: &[f64],
    design: &BunchingDesign,
    config: &BunchingConfig,
) -> Result<SingleBunchingFit> {
    let mut ws = BunchingWorkspace::new(
        counts.len(),
        design.included_idx.len(),
        config.poly_degree + 1,
    );
    let (
        excess_mass_b,
        elasticity_exact,
        elasticity_linear,
        elasticity_dynamic,
        shift_factor,
        mass_error,
        excess_count,
        counterfactual_height,
    ) = fit_single_bunching_ws(counts, design, config, &mut ws, true)?;

    Ok(SingleBunchingFit {
        poly_coeffs: ws.beta_star,
        cf_unshifted: ws.cf_unshifted,
        cf_final: ws.cf_final,
        shift_factor,
        mass_error,
        excess_count,
        counterfactual_height,
        excess_mass_b,
        delta_z: excess_mass_b * config.bin_width,
        elasticity_exact,
        elasticity_linear,
        elasticity_dynamic,
    })
}

/// Run the Saez (2010) / Kleven (2016) polynomial counterfactual bunching estimator directly
/// on raw individual annual spending observations (with deterministic parallel bootstrap).
pub fn estimate_bunching_from_spending(
    spending: &[f64],
    config: &BunchingConfig,
) -> Result<BunchingResult> {
    let binned = bin_spending(spending, config)?;
    let centers: Vec<f64> = binned.iter().map(|&(_, c, _)| c).collect();
    let counts: Vec<f64> = binned.iter().map(|&(_, _, cnt)| cnt).collect();
    estimate_bunching_from_bins(&centers, &counts, config)
}

/// Run the Saez (2010) / Kleven (2016) polynomial counterfactual bunching estimator on
/// pre-aggregated bin centers and bin counts.
pub fn estimate_bunching_from_bins(
    bin_centers: &[f64],
    bin_counts: &[f64],
    config: &BunchingConfig,
) -> Result<BunchingResult> {
    estimate_bunching_from_bins_inner(bin_centers, bin_counts, config, false)
}

fn estimate_bunching_from_bins_inner(
    bin_centers: &[f64],
    bin_counts: &[f64],
    config: &BunchingConfig,
    allow_equal_prices: bool,
) -> Result<BunchingResult> {
    config.validate_inner(allow_equal_prices)?;
    if bin_centers.len() != bin_counts.len() || bin_centers.is_empty() {
        return Err(EinavselError::dim_mismatch(
            "non-empty equal-length bin_centers and bin_counts",
            format!("centers={}, counts={}", bin_centers.len(), bin_counts.len()),
        ));
    }
    for (i, &c) in bin_counts.iter().enumerate() {
        if !c.is_finite() || c < 0.0 {
            return Err(EinavselError::invalid_param(
                "bin_counts",
                format!("bin {i} has invalid count {c}"),
            ));
        }
    }

    let design = prepare_bunching_design(bin_centers, config)?;
    let main_fit = fit_single_bunching(bin_counts, &design, config)?;

    let j = bin_centers.len();
    let n_included = design.included_idx.len();
    let n_excluded = design.excluded_idx.len();
    let df = n_included - (config.poly_degree + 1);
    let total_in_window = neumaier_sum(bin_counts);

    let mut bins = Vec::with_capacity(j);
    let mut raw_inc_resids = Vec::with_capacity(n_included);
    let mut inc_obs = Vec::with_capacity(n_included);
    for idx in 0..j {
        let is_ex = design.is_excluded_mask[idx];
        let resid = if is_ex {
            0.0
        } else {
            let r = bin_counts[idx] - main_fit.cf_unshifted[idx];
            raw_inc_resids.push(r);
            inc_obs.push(bin_counts[idx]);
            r
        };
        let offset = (idx as i64) - (design.kink_bin_idx as i64);
        bins.push(BunchingBin {
            offset,
            center: bin_centers[idx],
            observed: bin_counts[idx],
            counterfactual_unshifted: main_fit.cf_unshifted[idx],
            counterfactual: main_fit.cf_final[idx],
            residual: resid,
            is_excluded: is_ex,
        });
    }

    let mut rss_sum = 0.0_f64;
    let mut rss_comp = 0.0_f64;
    for &r in &raw_inc_resids {
        neumaier_push(&mut rss_sum, &mut rss_comp, r * r);
    }
    let rss = rss_sum + rss_comp;
    let mean_inc = neumaier_sum(&inc_obs) / (n_included as f64);
    let mut tss_sum = 0.0_f64;
    let mut tss_comp = 0.0_f64;
    for &c in &inc_obs {
        let d = c - mean_inc;
        neumaier_push(&mut tss_sum, &mut tss_comp, d * d);
    }
    let tss = tss_sum + tss_comp;
    let r_squared = if tss > 0.0 {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let rmse = (rss / (df as f64)).sqrt();

    // Parallel deterministic bootstrap using cached QR factorization.
    let mut se_b = None;
    let mut se_elasticity_exact = None;
    let mut se_elasticity_linear = None;
    let mut ci_b_percentile = None;
    let mut ci_b_normal = None;
    let mut ci_elasticity_exact_percentile = None;
    let mut ci_elasticity_linear_percentile = None;
    let mut t_stat_b = None;
    let mut p_value_b = None;
    let mut p_value_elasticity_exact = None;
    let mut bootstrap_valid_reps = 0usize;
    let mut bootstrap_failed_reps = 0usize;

    if config.bootstrap_reps > 0 {
        let b_reps = config.bootstrap_reps;
        let resid_mean = neumaier_sum(&raw_inc_resids) / (n_included as f64);
        let dof_scale = if config.residual_dof_adjust {
            ((n_included as f64) / (df as f64)).sqrt()
        } else {
            1.0
        };
        let adj_resids: Vec<f64> = raw_inc_resids
            .iter()
            .map(|&r| dof_scale * (r - resid_mean))
            .collect();

        let multinom_n = total_in_window.round().max(1.0) as u64;
        let multinom_probs: Vec<f64> = if total_in_window > 0.0 {
            bin_counts.iter().map(|&c| c / total_in_window).collect()
        } else {
            vec![1.0 / (j as f64); j]
        };

        let n_threads = if config.num_threads == 0 {
            thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .min(b_reps)
        } else {
            config.num_threads.min(b_reps)
        }
        .max(1);

        let chunk_size = b_reps.div_ceil(n_threads);
        let mut draws: Vec<Option<(f64, Option<f64>, f64)>> = vec![None; b_reps];

        let p_cols = config.poly_degree + 1;
        let inc_sampler = FastUniformRange::new(n_included)?;
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            let design_ref = &design;
            let cf_unshifted_ref = &main_fit.cf_unshifted;
            let adj_resids_ref = &adj_resids;
            let probs_ref = &multinom_probs;
            for (t_idx, chunk) in draws.chunks_mut(chunk_size).enumerate() {
                let start_rep = t_idx * chunk_size;
                handles.push(scope.spawn(move || {
                    let mut ws = BunchingWorkspace::new(j, n_included, p_cols);
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        let rep = start_rep + offset;
                        let mut rng = Rng::from_seed_and_stream(config.bootstrap_seed, rep as u64);
                        match config.bootstrap_method {
                            BootstrapMethod::Residual => {
                                for idx in 0..j {
                                    let pick = inc_sampler.sample(&mut rng);
                                    let base = if design_ref.is_excluded_mask[idx] {
                                        bin_counts[idx]
                                    } else {
                                        cf_unshifted_ref[idx]
                                    };
                                    let val = base + adj_resids_ref[pick];
                                    ws.synth[idx] = if config.clamp_bootstrap_nonnegative {
                                        val.max(0.0)
                                    } else {
                                        val
                                    };
                                }
                            }
                            BootstrapMethod::Multinomial => {
                                if rng
                                    .next_multinomial_into(
                                        multinom_n,
                                        probs_ref,
                                        &mut ws.multinom_counts,
                                    )
                                    .is_ok()
                                {
                                    for idx in 0..j {
                                        ws.synth[idx] = ws.multinom_counts[idx] as f64;
                                    }
                                } else {
                                    continue;
                                }
                            }
                        }
                        // Swap synth slice temporarily via local reference inside ws:
                        // Note fit_single_bunching_ws reads `counts` and writes to `ws.*` (never modifying `ws.synth`).
                        // Split borrow cleanly by destructuring or copying pointer-free via temporary take.
                        let synth_buf = std::mem::take(&mut ws.synth);
                        let res = fit_bunching_boot_fast(&synth_buf, design_ref, config, &mut ws);
                        ws.synth = synth_buf;
                        if let Ok((b_val, eps_ex, eps_lin)) = res {
                            *slot = Some((b_val, eps_ex, eps_lin));
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        let mut wf_b = Welford::new();
        let mut wf_eps_exact = Welford::new();
        let mut wf_eps_lin = Welford::new();
        let mut b_vals = Vec::with_capacity(b_reps);
        let mut eps_exact_vals = Vec::with_capacity(b_reps);
        let mut eps_lin_vals = Vec::with_capacity(b_reps);

        for slot in draws {
            if let Some((b_val, eps_ex, eps_lin)) = slot {
                if b_val.is_finite() && eps_lin.is_finite() {
                    bootstrap_valid_reps += 1;
                    wf_b.push(b_val)?;
                    wf_eps_lin.push(eps_lin)?;
                    b_vals.push(b_val);
                    eps_lin_vals.push(eps_lin);
                    if let Some(ex) = eps_ex {
                        if ex.is_finite() {
                            wf_eps_exact.push(ex)?;
                            eps_exact_vals.push(ex);
                        }
                    }
                } else {
                    bootstrap_failed_reps += 1;
                }
            } else {
                bootstrap_failed_reps += 1;
            }
        }

        let alpha = 1.0 - config.confidence_level;
        if wf_b.count() >= 2 {
            let sd_b = wf_b.sample_std()?;
            se_b = Some(sd_b);
            let lo = quantile(&b_vals, 0.5 * alpha)?;
            let hi = quantile(&b_vals, 1.0 - 0.5 * alpha)?;
            ci_b_percentile = Some(ConfidenceInterval {
                lower: lo,
                upper: hi,
                level: config.confidence_level,
            });
            let z_crit = normal_inv_cdf(1.0 - 0.5 * alpha)?;
            ci_b_normal = Some(ConfidenceInterval {
                lower: main_fit.excess_mass_b - z_crit * sd_b,
                upper: main_fit.excess_mass_b + z_crit * sd_b,
                level: config.confidence_level,
            });
            if sd_b > 0.0 {
                let z = main_fit.excess_mass_b / sd_b;
                t_stat_b = Some(z);
                p_value_b = Some(normal_two_sided_p(z)?);
            }
        }
        if wf_eps_exact.count() >= 2 {
            let sd_ex = wf_eps_exact.sample_std()?;
            se_elasticity_exact = Some(sd_ex);
            ci_elasticity_exact_percentile = Some(ConfidenceInterval {
                lower: quantile(&eps_exact_vals, 0.5 * alpha)?,
                upper: quantile(&eps_exact_vals, 1.0 - 0.5 * alpha)?,
                level: config.confidence_level,
            });
            if let Some(ex_hat) = main_fit.elasticity_exact {
                if sd_ex > 0.0 {
                    p_value_elasticity_exact = Some(normal_two_sided_p(ex_hat / sd_ex)?);
                }
            }
        }
        if wf_eps_lin.count() >= 2 {
            se_elasticity_linear = Some(wf_eps_lin.sample_std()?);
            ci_elasticity_linear_percentile = Some(ConfidenceInterval {
                lower: quantile(&eps_lin_vals, 0.5 * alpha)?,
                upper: quantile(&eps_lin_vals, 1.0 - 0.5 * alpha)?,
                level: config.confidence_level,
            });
        }
    }

    Ok(BunchingResult {
        bins,
        total_in_window,
        n_included_bins: n_included,
        n_excluded_bins: n_excluded,
        df,
        r_squared,
        rmse,
        poly_coeffs: main_fit.poly_coeffs,
        integration_shift_factor: main_fit.shift_factor,
        mass_conservation_error: main_fit.mass_error,
        excess_count: main_fit.excess_count,
        counterfactual_height: main_fit.counterfactual_height,
        excess_mass_b: main_fit.excess_mass_b,
        delta_z: main_fit.delta_z,
        elasticity_exact: main_fit.elasticity_exact,
        elasticity_linear: main_fit.elasticity_linear,
        elasticity_dynamic: main_fit.elasticity_dynamic,
        se_b,
        se_elasticity_exact,
        se_elasticity_linear,
        ci_b_percentile,
        ci_b_normal,
        ci_elasticity_exact_percentile,
        ci_elasticity_linear_percentile,
        t_stat_b,
        p_value_b,
        p_value_elasticity_exact,
        bootstrap_valid_reps,
        bootstrap_failed_reps,
    })
}

/// Cross-check the exact closed-form multiplicative upper-shift integration constraint against
/// iterative fixed-point Chetty et al. (2011) / Kleven (2016) refitting.
///
/// Returns `(excess_count_iter, shift_factor_iter, iterations)` for numerical parity checks.
pub fn solve_iterative_integration_constraint(
    bin_centers: &[f64],
    bin_counts: &[f64],
    config: &BunchingConfig,
    tol: f64,
    max_iter: usize,
) -> Result<(f64, f64, usize)> {
    config.validate()?;
    if !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(EinavselError::invalid_param(
            "tol/max_iter",
            "require finite tol > 0 and max_iter >= 1",
        ));
    }
    let design = prepare_bunching_design(bin_centers, config)?;
    let j_in = design.included_idx.len();
    let p_cols = config.poly_degree + 1;
    let mut ws = BunchingWorkspace::new(bin_centers.len(), j_in, p_cols);
    let mut sh_s = 0.0_f64;
    let mut sh_c = 0.0_f64;
    for (pos, &orig_idx) in design.included_idx.iter().enumerate() {
        let c = bin_counts[orig_idx];
        ws.c_inc[pos] = c;
        if design.is_upper_included[pos] {
            neumaier_push(&mut sh_s, &mut sh_c, c);
        }
    }
    let s_high = sh_s + sh_c;
    if s_high <= 0.0 {
        return Err(EinavselError::invalid_param(
            "bin_counts",
            "upper tail above excluded_upper has non-positive total count",
        ));
    }

    design.qr_included.solve_least_squares_into(
        &ws.c_inc,
        &mut ws.qtb,
        &mut ws.comp,
        &mut ws.beta0,
    )?;
    design.x_full.matvec_into(&ws.beta0, &mut ws.cf_final)?;
    let mut b_prev_s = 0.0_f64;
    let mut b_prev_c = 0.0_f64;
    for &idx in &design.excluded_idx {
        neumaier_push(
            &mut b_prev_s,
            &mut b_prev_c,
            bin_counts[idx] - ws.cf_final[idx],
        );
    }
    let mut b_prev = b_prev_s + b_prev_c;

    // Zero-allocation fixed-point loop reusing `ws.y_high`, `ws.qtb`, `ws.comp`, `ws.beta_star`, `ws.cf_final`.
    for iter in 1..=max_iter {
        let phi = b_prev / s_high;
        for pos in 0..j_in {
            ws.y_high[pos] = if design.is_upper_included[pos] {
                ws.c_inc[pos] * (1.0 + phi)
            } else {
                ws.c_inc[pos]
            };
        }
        design.qr_included.solve_least_squares_into(
            &ws.y_high,
            &mut ws.qtb,
            &mut ws.comp,
            &mut ws.beta_star,
        )?;
        design.x_full.matvec_into(&ws.beta_star, &mut ws.cf_final)?;
        let mut b_cur_s = 0.0_f64;
        let mut b_cur_c = 0.0_f64;
        for &idx in &design.excluded_idx {
            neumaier_push(
                &mut b_cur_s,
                &mut b_cur_c,
                bin_counts[idx] - ws.cf_final[idx],
            );
        }
        let b_cur = b_cur_s + b_cur_c;
        if (b_cur - b_prev).abs() <= tol * b_cur.abs().max(1.0) {
            return Ok((b_cur, b_cur / s_high, iter));
        }
        b_prev = b_cur;
    }

    Err(EinavselError::ConvergenceFailure {
        solver: String::from("bunching::solve_iterative_integration_constraint"),
        iterations: max_iter,
        residual: b_prev,
    })
}

/// Exact Kleven & Waseem (2013, QJE) structural isoelastic spending elasticity solver for a
/// discrete out-of-pocket notch $\Delta T > 0$ at threshold $z^*$ with marginal price $p_1$
/// below $z^*$ and $p_2 \ge p_1$ above $z^*$.
///
/// Under quasilinear isoelastic spending utility $U(m; n) = \frac{n^{1/\varepsilon}}{1 - 1/\varepsilon} m^{1 - 1/\varepsilon} - C(m)$
/// (generating demand $m(p) = n p^{-\varepsilon}$), the marginal buncher with counterfactual spending
/// $z^* + \Delta z^*$ is indifferent between bunching at $z^*$ and choosing the interior optimum
/// $m_I = (z^* + \Delta z^*)(p_1 / p_2)^\varepsilon > z^*$ above the notch, satisfying:
///
/// $$g(\varepsilon) = \frac{1}{\varepsilon - 1}\!\left[\rho_p^{1 - \varepsilon} - \varepsilon r^{1 - 1/\varepsilon}\right] - r(\delta_T - \rho_p) = 0$$
///
/// where $r = \frac{z^*}{z^* + \Delta z^*} \in (0, 1)$, $\rho_p = \frac{p_2}{p_1} \ge 1$, and
/// $\delta_T = \frac{\Delta T}{p_1 z^*} > 0$, with exact L'Hôpital limit
/// $g(1) = -\ln(\rho_p) - \ln(r) - 1 - r(\delta_T - \rho_p)$ as $\varepsilon \to 1$.
pub fn solve_notch_structural_elasticity(
    z_star: f64,
    delta_z: f64,
    price_below: f64,
    price_above: f64,
    discrete_jump: f64,
) -> Result<f64> {
    if !z_star.is_finite() || z_star <= 0.0 {
        return Err(EinavselError::invalid_param(
            "z_star",
            "notch threshold z* must be finite and > 0",
        ));
    }
    if !delta_z.is_finite() || delta_z <= 0.0 {
        return Err(EinavselError::invalid_param(
            "delta_z",
            "notch spending response delta_z must be finite and > 0",
        ));
    }
    if !price_below.is_finite()
        || !price_above.is_finite()
        || price_below <= 0.0
        || price_above < price_below
    {
        return Err(EinavselError::invalid_param(
            "price_below/price_above",
            "require 0 < price_below <= price_above for convex notch elasticity",
        ));
    }
    if !discrete_jump.is_finite() || discrete_jump <= 0.0 {
        return Err(EinavselError::invalid_param(
            "discrete_jump",
            "discrete_jump must be finite and > 0",
        ));
    }

    let r = z_star / (z_star + delta_z);
    let rho_p = price_above / price_below;
    let delta_t = discrete_jump / (price_below * z_star);
    // Exact cancellation-free ln(z* / (z* + dz)) = -ln(1 + dz / z*) for small dz / z*.
    let ln_r = -(delta_z / z_star).ln_1p();
    let ln_rho = rho_p.ln();
    let rhs = r * (delta_t - rho_p);

    let g = |eps: f64| -> Result<f64> {
        let lhs = if (eps - 1.0).abs() < 1e-6 {
            // Smooth Taylor expansion around the exact L'Hôpital limit eps = 1:
            // f(eps) = (rho_p^(1-eps) - eps * r^(1 - 1/eps)) / (eps - 1).
            // Let h = eps - 1. Then:
            // rho_p^(-h) = 1 - h ln(rho) + h^2/2 ln(rho)^2 - h^3/6 ln(rho)^3
            // 1 - 1/eps = h / (1 + h) = h - h^2 + h^3 - h^4
            // eps * r^(h/(1+h)) = (1 + h) * exp(ln_r * h / (1 + h)).
            let h = eps - 1.0;
            let t_rho = -ln_rho + 0.5 * h * ln_rho * ln_rho - (h * h / 6.0) * ln_rho.powi(3);
            let u = ln_r / (1.0 + h);
            let exp_u_minus_1_over_h =
                u + 0.5 * h * u * u + (h * h / 6.0) * u * u * u + (h * h * h / 24.0) * u.powi(4);
            let t_r = 1.0 + (1.0 + h) * exp_u_minus_1_over_h;
            t_rho - t_r
        } else {
            let term1 = (-(eps - 1.0) * ln_rho).exp();
            let term2 = eps * ((1.0 - 1.0 / eps) * ln_r).exp();
            (term1 - term2) / (eps - 1.0)
        };
        let val = lhs - rhs;
        if !val.is_finite() {
            return Err(EinavselError::non_finite(
                "bunching::solve_notch_structural_elasticity",
            ));
        }
        Ok(val)
    };

    // Overflow-safe lower bracket: (1 - 1/eps) * ln_r <= 500 keeps exp() well below f64::MAX,
    // while guaranteeing lo < eps_max even when delta_z / z_star is very small.
    let (mut lo, eps_floor) = if rho_p > 1.0 + 1e-14 {
        let eps_max = (-ln_r) / ln_rho;
        let floor = ((-ln_r) / 500.0).min(0.25 * eps_max).max(f64::MIN_POSITIVE);
        let init = ((-ln_r) / 20.0).min(0.5 * eps_max).max(floor);
        (init, floor)
    } else {
        let floor = ((-ln_r) / 500.0).max(1e-12);
        (((-ln_r) / 20.0).max(floor), floor)
    };
    let mut g_lo = g(lo)?;
    for _ in 0..40 {
        if g_lo > 0.0 {
            break;
        }
        let next_lo = (0.5 * lo).max(eps_floor);
        if (next_lo - lo).abs() <= f64::EPSILON * lo {
            break;
        }
        lo = next_lo;
        g_lo = g(lo)?;
    }
    if g_lo <= 0.0 {
        return Err(EinavselError::numerical(
            "bunching::solve_notch_structural_elasticity",
            "unable to bracket positive root from below",
        ));
    }

    // Upper bracket:
    // If rho_p > 1 (combined kink + notch), the interior optimum hits z* at eps_max = ln(1/r)/ln(rho_p),
    // where g(eps_max) = -r * delta_t < 0 identically!
    // If rho_p == 1 (pure lump-sum notch), g(eps) -> -r * delta_t < 0 as eps -> +infty.
    let hi = if rho_p > 1.0 + 1e-14 {
        (-ln_r) / ln_rho
    } else {
        let mut h = (0.5 * (delta_z / z_star).powi(2) / delta_t)
            .max(lo * 2.0)
            .max(0.5);
        let mut found = false;
        for _ in 0..60 {
            if g(h)? < 0.0 {
                found = true;
                break;
            }
            h *= 2.0;
        }
        if !found {
            return Err(EinavselError::ConvergenceFailure {
                solver: String::from("bunching::solve_notch_structural_elasticity"),
                iterations: 60,
                residual: g(h)?,
            });
        }
        h
    };

    // Use relative-precision Brent tolerance (1e-300 floor) so tiny-delta_z roots << 1e-13
    // still converge to full IEEE-754 relative accuracy rather than snapping to `hi`.
    brent_root(g, lo, hi, 1e-300, 300)
}

/// Estimate friction-adjusted bunching and exact structural elasticity at a discrete
/// budget-set notch (Kleven & Waseem 2013, QJE).
pub fn estimate_notch_bunching(
    bin_centers: &[f64],
    bin_counts: &[f64],
    config: &NotchConfig,
) -> Result<NotchResult> {
    // Pure lump-sum notches (p2 == p1) as well as combined kink+notches (p2 > p1) are valid
    // under Kleven & Waseem (2013, QJE).
    config.base.validate_inner(true)?;
    if !config.discrete_jump.is_finite()
        || config.discrete_jump <= 0.0
        || !config.dominated_upper.is_finite()
        || config.dominated_upper <= config.base.kink.threshold
    {
        return Err(EinavselError::invalid_param(
            "NotchConfig",
            "discrete_jump must be > 0 and dominated_upper > threshold",
        ));
    }

    let base = estimate_bunching_from_bins_inner(bin_centers, bin_counts, &config.base, true)?;
    let z_star = config.base.kink.threshold;
    let eps = 1e-9 * config.base.bin_width;

    let mut dom_obs = Vec::new();
    let mut dom_cf = Vec::new();
    for bin in &base.bins {
        if bin.center > z_star + eps && bin.center <= config.dominated_upper + eps {
            dom_obs.push(bin.observed);
            dom_cf.push(bin.counterfactual);
        }
    }
    if dom_obs.is_empty() {
        return Err(EinavselError::invalid_param(
            "dominated_upper",
            "strictly dominated region (threshold, dominated_upper] contains zero bins",
        ));
    }

    let dominated_observed = neumaier_sum(&dom_obs);
    let dominated_counterfactual = neumaier_sum(&dom_cf);
    if dominated_counterfactual <= 0.0 {
        return Err(EinavselError::numerical(
            "bunching::estimate_notch_bunching",
            "non-positive counterfactual mass in strictly dominated region",
        ));
    }

    let friction_share = (dominated_observed / dominated_counterfactual).clamp(0.0, 1.0);
    if 1.0 - friction_share <= 1e-12 {
        return Err(EinavselError::numerical(
            "bunching::estimate_notch_bunching",
            "friction share a* >= 1 prevents friction-adjusted excess mass calculation",
        ));
    }
    let friction_adjusted_b = base.excess_mass_b / (1.0 - friction_share);
    let friction_adjusted_delta_z = friction_adjusted_b * config.base.bin_width;

    let p1 = config.base.kink.price_below;
    let p2 = config.base.kink.price_above;
    let rel_dz = friction_adjusted_delta_z / z_star;
    let rel_dt = config.discrete_jump / (p1 * z_star);
    let elasticity_reduced_form = 0.5 * rel_dz * rel_dz / rel_dt;

    let elasticity_structural = if friction_adjusted_delta_z > 0.0 && p2 >= p1 {
        solve_notch_structural_elasticity(
            z_star,
            friction_adjusted_delta_z,
            p1,
            p2,
            config.discrete_jump,
        )
        .ok()
    } else {
        None
    };

    Ok(NotchResult {
        base,
        dominated_observed,
        dominated_counterfactual,
        friction_share,
        friction_adjusted_b,
        friction_adjusted_delta_z,
        elasticity_reduced_form,
        elasticity_structural,
    })
}
