//! Numerical statistical primitives, compensated summation, special functions, and
//! Gauss-Hermite quadrature in pure base Rust.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{EinavselError, Result};
use crate::linalg::symmetric_tridiagonal_eigen;
use crate::optim::{brent_root, quad_gk15};

/// Neumaier compensated summation using 4 independent accumulator lanes for ILP/SIMD
/// throughput while preserving full compensated floating-point precision on long series.
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 16 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for &x in values {
            let t = sum + x;
            if sum.abs() >= x.abs() {
                comp += (sum - t) + x;
            } else {
                comp += (x - t) + sum;
            }
            sum = t;
        }
        return sum + comp;
    }

    let n4 = n & !3;
    let (mut s0, mut c0) = (0.0_f64, 0.0_f64);
    let (mut s1, mut c1) = (0.0_f64, 0.0_f64);
    let (mut s2, mut c2) = (0.0_f64, 0.0_f64);
    let (mut s3, mut c3) = (0.0_f64, 0.0_f64);

    let mut i = 0usize;
    while i < n4 {
        let x0 = values[i];
        let t0 = s0 + x0;
        c0 += if s0.abs() >= x0.abs() {
            (s0 - t0) + x0
        } else {
            (x0 - t0) + s0
        };
        s0 = t0;

        let x1 = values[i + 1];
        let t1 = s1 + x1;
        c1 += if s1.abs() >= x1.abs() {
            (s1 - t1) + x1
        } else {
            (x1 - t1) + s1
        };
        s1 = t1;

        let x2 = values[i + 2];
        let t2 = s2 + x2;
        c2 += if s2.abs() >= x2.abs() {
            (s2 - t2) + x2
        } else {
            (x2 - t2) + s2
        };
        s2 = t2;

        let x3 = values[i + 3];
        let t3 = s3 + x3;
        c3 += if s3.abs() >= x3.abs() {
            (s3 - t3) + x3
        } else {
            (x3 - t3) + s3
        };
        s3 = t3;

        i += 4;
    }

    while i < n {
        let x = values[i];
        let t = s0 + x;
        c0 += if s0.abs() >= x.abs() {
            (s0 - t) + x
        } else {
            (x - t) + s0
        };
        s0 = t;
        i += 1;
    }

    // Compensated reduction of the 4 lane sums + compensations.
    let parts = [s0, s1, s2, s3, c0, c1, c2, c3];
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in &parts {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Numerically stable $\ln \sum_i \exp(x_i)$ via max-shift.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(EinavselError::invalid_param(
            "values",
            "log_sum_exp requires at least one element",
        ));
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(EinavselError::non_finite("stats::log_sum_exp"));
        }
        if v > max_val {
            max_val = v;
        }
    }
    if max_val.is_infinite() {
        return Ok(max_val);
    }
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &v in values {
        let e = (v - max_val).exp();
        let t = sum + e;
        if sum.abs() >= e.abs() {
            comp += (sum - t) + e;
        } else {
            comp += (e - t) + sum;
        }
        sum = t;
    }
    Ok(max_val + (sum + comp).ln())
}

/// Single-pass Welford accumulator for exact online mean and sample variance.
#[derive(Debug, Clone, Copy, Default)]
pub struct Welford {
    count: usize,
    mean: f64,
    m2: f64,
}

impl Welford {
    /// Construct an empty Welford accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one finite observation into the accumulator.
    pub fn push(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(EinavselError::non_finite("Welford::push"));
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Number of observations accumulated.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Sample mean (requires `count >= 1`).
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(EinavselError::insufficient_data("Welford::mean", 1, 0));
        }
        Ok(self.mean)
    }

    /// Unbiased sample variance with denominator `count - 1` (requires `count >= 2`).
    pub fn sample_variance(&self) -> Result<f64> {
        if self.count < 2 {
            return Err(EinavselError::insufficient_data(
                "Welford::sample_variance",
                2,
                self.count,
            ));
        }
        Ok((self.m2 / ((self.count - 1) as f64)).max(0.0))
    }

    /// Unbiased sample standard deviation with denominator `count - 1` (requires `count >= 2`).
    pub fn sample_std(&self) -> Result<f64> {
        Ok(self.sample_variance()?.sqrt())
    }
}

/// Single-pass online Welford accumulator for paired means, sample covariance, and Pearson correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordCov {
    count: usize,
    mean_x: f64,
    mean_y: f64,
    m2_x: f64,
    m2_y: f64,
    c_xy: f64,
}

impl WelfordCov {
    /// Construct an empty paired covariance accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one finite `(x, y)` pair into the accumulator.
    pub fn push(&mut self, x: f64, y: f64) -> Result<()> {
        if !x.is_finite() || !y.is_finite() {
            return Err(EinavselError::non_finite("WelfordCov::push"));
        }
        self.count += 1;
        let n = self.count as f64;
        let dx = x - self.mean_x;
        self.mean_x += dx / n;
        let dx2 = x - self.mean_x;
        self.m2_x += dx * dx2;

        let dy_old = y - self.mean_y;
        self.mean_y += dy_old / n;
        let dy_new = y - self.mean_y;
        self.m2_y += dy_old * dy_new;

        self.c_xy += dx * dy_new;
        Ok(())
    }

    /// Number of paired observations accumulated.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Sample mean of `x`.
    pub fn mean_x(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(EinavselError::insufficient_data("WelfordCov::mean_x", 1, 0));
        }
        Ok(self.mean_x)
    }

    /// Sample mean of `y`.
    pub fn mean_y(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(EinavselError::insufficient_data("WelfordCov::mean_y", 1, 0));
        }
        Ok(self.mean_y)
    }

    /// Unbiased sample covariance with denominator `count - 1` (requires `count >= 2`).
    pub fn sample_covariance(&self) -> Result<f64> {
        if self.count < 2 {
            return Err(EinavselError::insufficient_data(
                "WelfordCov::sample_covariance",
                2,
                self.count,
            ));
        }
        Ok(self.c_xy / ((self.count - 1) as f64))
    }

    /// Sample Pearson correlation coefficient $r \in [-1, 1]$ (requires positive variances).
    pub fn pearson_correlation(&self) -> Result<f64> {
        if self.count < 2 {
            return Err(EinavselError::insufficient_data(
                "WelfordCov::pearson_correlation",
                2,
                self.count,
            ));
        }
        let denom = (self.m2_x * self.m2_y).sqrt();
        if denom <= 0.0 || !denom.is_finite() {
            return Err(EinavselError::numerical(
                "WelfordCov::pearson_correlation",
                "zero variance in x or y",
            ));
        }
        Ok((self.c_xy / denom).clamp(-1.0, 1.0))
    }
}

/// Confidence interval summary at nominal level $1 - \alpha$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceInterval {
    /// Lower interval endpoint.
    pub lower: f64,
    /// Upper interval endpoint.
    pub upper: f64,
    /// Nominal coverage probability (e.g. `0.95`).
    pub level: f64,
}

/// Complementary error function $\mathrm{erfc}(x)$ via W. J. Cody's rational Chebyshev
/// approximation (full IEEE-754 double precision across all real $x$).
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y <= 0.46875 {
        #[allow(clippy::excessive_precision)]
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_020_2e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        #[allow(clippy::excessive_precision)]
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_170_6e3,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf_val
    } else if y <= 4.0 {
        #[allow(clippy::excessive_precision)]
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-1,
            8.883_149_794_388_375_9e0,
            6.611_919_063_714_163_0e1,
            2.986_351_381_974_001_3e2,
            8.819_522_212_417_690_9e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_3e3,
            2.153_115_354_744_038_5e-8,
        ];
        #[allow(clippy::excessive_precision)]
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125_0e2,
            5.371_811_018_620_098_6e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247_2e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else if y < 27.3 {
        #[allow(clippy::excessive_precision)]
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378_0e-4,
            1.631_538_713_730_209_8e-2,
        ];
        #[allow(clippy::excessive_precision)]
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e0,
            1.872_952_849_923_460_5e0,
            5.279_051_029_514_284_1e-1,
            6.051_834_131_244_131_9e-2,
            2.335_204_976_268_691_9e-3,
        ];
        const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (INV_SQRT_PI - res) / y;
        let y_trunc = (y * 16.0).trunc() / 16.0;
        let del = (y - y_trunc) * (y + y_trunc);
        res *= (-y_trunc * y_trunc).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else if x < 0.0 {
        2.0
    } else {
        0.0
    }
}

/// Error function $\mathrm{erf}(x)$ accurate to full IEEE-754 precision across all $x$,
/// evaluating Cody's small-$|x|$ rational Chebyshev form directly to avoid $1 - (1 - \mathrm{erf}(x))$
/// cancellation near $x = 0$.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y <= 0.46875 {
        #[allow(clippy::excessive_precision)]
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_020_2e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        #[allow(clippy::excessive_precision)]
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_170_6e3,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        x * (xnum + A[3]) / (xden + B[3])
    } else if x >= 0.0 {
        1.0 - erfc(x)
    } else {
        erfc(-x) - 1.0
    }
}

/// Standard normal probability density function $\phi(z)$.
pub fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function $\Phi(z)$ to full IEEE-754 precision.
pub fn normal_cdf(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(EinavselError::non_finite("stats::normal_cdf"));
    }
    Ok(0.5 * erfc(-z * FRAC_1_SQRT_2))
}

/// Standard normal inverse CDF (quantile function) $\Phi^{-1}(p)$ for $p \in (0, 1)$,
/// using Acklam's rational approximation refined with Halley's method to $< 10^{-15}$.
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(EinavselError::invalid_param(
            "p",
            "probability must be strictly inside (0, 1)",
        ));
    }

    #[allow(clippy::excessive_precision)]
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps achieve full IEEE-754 double precision;
    // evaluate upper-tail residual as (1 - p) - Phi(-x) for p > 0.5 to avoid 1 - 1 cancellation.
    for _ in 0..2 {
        let err = if p <= 0.5 {
            0.5 * erfc(-x * FRAC_1_SQRT_2) - p
        } else {
            (1.0 - p) - 0.5 * erfc(x * FRAC_1_SQRT_2)
        };
        let pdf = normal_pdf(x);
        if pdf <= 0.0 {
            break;
        }
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }

    Ok(x)
}

/// Two-sided $p$-value from the standard normal distribution: $2(1 - \Phi(|z|))$.
pub fn normal_two_sided_p(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(EinavselError::non_finite("stats::normal_two_sided_p"));
    }
    Ok(erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0))
}

/// Natural logarithm of the Gamma function $\ln \Gamma(x)$ for $x > 0$ via Lanczos
/// approximation ($g = 7, N = 9$, accurate to $< 10^{-15}$).
pub fn log_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(EinavselError::invalid_param(
            "x",
            "log_gamma requires finite x > 0",
        ));
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        if sin_pi_x <= 0.0 {
            return Err(EinavselError::numerical(
                "stats::log_gamma",
                "reflection singularity",
            ));
        }
        return Ok(PI.ln() - sin_pi_x.ln() - log_gamma(1.0 - x)?);
    }

    let z = x - 1.0;
    let mut ag = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        ag += c / (z + (i as f64));
    }
    let t = z + 7.5;
    Ok(LN_SQRT_2PI + (z + 0.5) * t.ln() - t + ag.ln())
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a+b)$.
pub fn log_beta(a: f64, b: f64) -> Result<f64> {
    Ok(log_gamma(a)? + log_gamma(b)? - log_gamma(a + b)?)
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t} dt$.
pub fn reg_lower_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return Err(EinavselError::invalid_param(
            "a/x",
            "reg_lower_gamma requires finite a > 0 and x >= 0",
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lg_a = log_gamma(a)?;
    let log_pref = a * x.ln() - x - lg_a;

    if x < a + 1.0 {
        // Power series representation (scale budget for large degrees of freedom up to a ~ 1e6).
        const MAX_SERIES_ITER: usize = 20_000;
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..MAX_SERIES_ITER {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                return Ok((sum * log_pref.exp()).clamp(0.0, 1.0));
            }
        }
        Err(EinavselError::ConvergenceFailure {
            solver: String::from("stats::reg_lower_gamma::series"),
            iterations: MAX_SERIES_ITER,
            residual: term.abs() / sum.abs().max(1e-300),
        })
    } else {
        Ok((1.0 - reg_upper_gamma_cf(a, x, log_pref)?).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$.
pub fn reg_upper_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return Err(EinavselError::invalid_param(
            "a/x",
            "reg_upper_gamma requires finite a > 0 and x >= 0",
        ));
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok((1.0 - reg_lower_gamma(a, x)?).clamp(0.0, 1.0))
    } else {
        let lg_a = log_gamma(a)?;
        let log_pref = a * x.ln() - x - lg_a;
        Ok(reg_upper_gamma_cf(a, x, log_pref)?.clamp(0.0, 1.0))
    }
}

fn reg_upper_gamma_cf(a: f64, x: f64, log_pref: f64) -> Result<f64> {
    const TINY: f64 = 1e-300;
    const MAX_CF_ITER: usize = 5_000;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut last_err = f64::INFINITY;
    for i in 1..=MAX_CF_ITER {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_err = (del - 1.0).abs();
        if last_err <= 1e-15 {
            return Ok(log_pref.exp() * h);
        }
    }
    Err(EinavselError::ConvergenceFailure {
        solver: String::from("stats::reg_upper_gamma_cf"),
        iterations: MAX_CF_ITER,
        residual: last_err,
    })
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1]$ and $a, b > 0$
/// via modified Lentz continued fraction.
pub fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite()
        || !a.is_finite()
        || !b.is_finite()
        || !(0.0..=1.0).contains(&x)
        || a <= 0.0
        || b <= 0.0
    {
        return Err(EinavselError::invalid_param(
            "reg_incomplete_beta",
            "require x in [0, 1] and a, b > 0",
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let log_bt = a * x.ln() + b * (-x).ln_1p() - log_beta(a, b)?;
    let bt = log_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(x, a, b)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(1.0 - x, b, a)? / b).clamp(0.0, 1.0))
    }
}

fn betacf(x: f64, a: f64, b: f64) -> Result<f64> {
    const TINY: f64 = 1e-300;
    const MAX_CF_ITER: usize = 5_000;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut last_err = f64::INFINITY;

    for m in 1..=MAX_CF_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step.
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_err = (del - 1.0).abs();
        if last_err <= 1e-15 {
            return Ok(h);
        }
    }
    Err(EinavselError::ConvergenceFailure {
        solver: String::from("stats::betacf"),
        iterations: MAX_CF_ITER,
        residual: last_err,
    })
}

/// Chi-squared CDF $F_{\chi^2}(x; \text{df})$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 || !x.is_finite() {
        return Err(EinavselError::invalid_param(
            "chi2_cdf",
            "require finite x and df > 0",
        ));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    reg_lower_gamma(0.5 * df, 0.5 * x)
}

/// Chi-squared upper-tail survival function $1 - F_{\chi^2}(x; \text{df})$.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 || !x.is_finite() {
        return Err(EinavselError::invalid_param(
            "chi2_sf",
            "require finite x and df > 0",
        ));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    reg_upper_gamma(0.5 * df, 0.5 * x)
}

/// Chi-squared inverse CDF (quantile function) $F_{\chi^2}^{-1}(p; \text{df})$ for $p \in (0, 1)$
/// accurate to $< 10^{-13}$ via Wilson-Hilferty initialization, bracketed Brent root-finding,
/// and damped Newton polish.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(EinavselError::invalid_param(
            "chi2_inv_cdf",
            "require p strictly in (0, 1) and finite df > 0",
        ));
    }

    // Solve in tail-accurate representation: lower CDF for p <= 0.5, upper SF for p > 0.5.
    let target_upper = 1.0 - p;
    let obj = |x: f64| -> Result<f64> {
        if p <= 0.5 {
            Ok(chi2_cdf(x, df)? - p)
        } else {
            Ok(target_upper - chi2_sf(x, df)?)
        }
    };

    let z = normal_inv_cdf(p)?;
    let wh_term = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    let x_guess = if wh_term > 0.1 {
        df * wh_term * wh_term * wh_term
    } else {
        let lg = log_gamma(0.5 * df + 1.0)?;
        (2.0 * ((p.ln() + lg) * (2.0 / df)).exp()).max(1e-12)
    };

    let mut lo = (0.5 * x_guess).max(1e-300);
    let mut hi = (2.0 * x_guess).max(1.0);
    for _ in 0..120 {
        if obj(lo)? <= 0.0 {
            break;
        }
        hi = lo;
        lo *= 0.1;
        if lo == 0.0 {
            break;
        }
    }
    for _ in 0..120 {
        if obj(hi)? >= 0.0 {
            break;
        }
        lo = hi;
        hi = hi * 2.0 + 1.0;
    }

    let mut x = brent_root(obj, lo, hi, 1e-300, 500)?;

    // Two Newton polish steps clamped inside [lo, hi].
    let half_df = 0.5 * df;
    let lg_half = log_gamma(half_df)?;
    for _ in 0..2 {
        if x <= 0.0 {
            break;
        }
        let err = obj(x)?;
        let log_pdf = (half_df - 1.0) * (0.5 * x).ln() - 0.5 * x - (2.0_f64).ln() - lg_half;
        let pdf = log_pdf.exp();
        if !pdf.is_finite() || pdf <= 1e-300 {
            break;
        }
        let cand = x - err / pdf;
        if cand > lo && cand < hi {
            x = cand;
        }
    }
    Ok(x)
}

/// Snedecor $F$-distribution CDF $F_{d_1, d_2}(x)$ for $x \in \mathbb{R}$.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(EinavselError::invalid_param(
            "f_cdf",
            "require finite x and df1, df2 > 0",
        ));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let u = (df1 * x) / (df1 * x + df2);
    reg_incomplete_beta(u, 0.5 * df1, 0.5 * df2)
}

/// Snedecor $F$-distribution upper-tail survival function $\Pr(F_{d_1, d_2} \ge x)$.
pub fn f_sf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(EinavselError::invalid_param(
            "f_sf",
            "require finite x and df1, df2 > 0",
        ));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    let arg = df2 / (df2 + df1 * x);
    reg_incomplete_beta(arg, 0.5 * df2, 0.5 * df1)
}

/// Snedecor $F$-distribution inverse CDF (quantile function) $F_{d_1, d_2}^{-1}(p)$ for $p \in (0, 1)$,
/// solved on the bounded Beta coordinate $u = d_1 x / (d_1 x + d_2) \in (0, 1)$ to $< 10^{-13}$.
pub fn f_inv_cdf(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite()
        || p <= 0.0
        || p >= 1.0
        || !df1.is_finite()
        || !df2.is_finite()
        || df1 <= 0.0
        || df2 <= 0.0
    {
        return Err(EinavselError::invalid_param(
            "f_inv_cdf",
            "require p strictly in (0, 1) and finite df1, df2 > 0",
        ));
    }
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    if p <= 0.5 {
        let u = brent_root(
            |u| Ok(reg_incomplete_beta(u, a, b)? - p),
            0.0,
            1.0,
            1e-300,
            500,
        )?;
        let denom = df1 * (1.0 - u);
        if denom <= 0.0 {
            return Err(EinavselError::numerical(
                "stats::f_inv_cdf",
                "quantile exceeded finite f64 range",
            ));
        }
        Ok((df2 * u) / denom)
    } else {
        // Solve for v = 1 - u in (0, 1) so I_v(b, a) = 1 - p without upper-tail cancellation.
        let q = 1.0 - p;
        let v = brent_root(
            |v| Ok(reg_incomplete_beta(v, b, a)? - q),
            0.0,
            1.0,
            1e-300,
            500,
        )?;
        let denom = df1 * v;
        if denom <= 0.0 {
            return Err(EinavselError::numerical(
                "stats::f_inv_cdf",
                "upper-tail quantile exceeded finite f64 range",
            ));
        }
        Ok((df2 * (1.0 - v)) / denom)
    }
}

/// Student-$t$ CDF $F_t(t; \text{df})$.
pub fn student_t_cdf(t_stat: f64, df: f64) -> Result<f64> {
    let p_two = student_t_two_sided_p(t_stat, df)?;
    if t_stat >= 0.0 {
        Ok(1.0 - 0.5 * p_two)
    } else {
        Ok(0.5 * p_two)
    }
}

/// Student-$t$ inverse CDF (quantile function) $F_t^{-1}(p; \text{df})$ for $p \in (0, 1)$
/// accurate to $< 10^{-13}$ across all degrees of freedom.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(EinavselError::invalid_param(
            "student_t_inv_cdf",
            "require p strictly in (0, 1) and finite df > 0",
        ));
    }
    if (p - 0.5).abs() <= f64::EPSILON {
        return Ok(0.0);
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let two_tail = 2.0 * p.min(1.0 - p); // in (0, 1)
                                         // Recall two_tail = I_{u}(df/2, 1/2) where u = df / (df + t^2) in (0, 1).
    let u = brent_root(
        |u_val| Ok(reg_incomplete_beta(u_val, 0.5 * df, 0.5)? - two_tail),
        0.0,
        1.0,
        1e-300,
        500,
    )?;
    if u <= 0.0 {
        return Err(EinavselError::numerical(
            "stats::student_t_inv_cdf",
            "extreme-tail quantile exceeded finite f64 range",
        ));
    }
    let t_mag = (df * (1.0 - u) / u).max(0.0).sqrt();
    Ok(sign * t_mag)
}

/// Two-sided $p$-value from the Student-$t$ distribution with `df` degrees of freedom.
pub fn student_t_two_sided_p(t_stat: f64, df: f64) -> Result<f64> {
    if !t_stat.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(EinavselError::invalid_param(
            "t_stat/df",
            "t_stat must be finite and df must be strictly positive",
        ));
    }
    let x = df / (df + t_stat * t_stat);
    reg_incomplete_beta(x, 0.5 * df, 0.5)
}

/// Bivariate standard normal CDF $\Phi_2(h, k; \rho) = \Pr(X \le h, Y \le k)$ for
/// $|\rho| \le 1$, evaluated via 20-point Gauss-Legendre quadrature over the correlation
/// integral (Drezner & Wesolowsky 1990 / Genz 2004).
pub fn bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> Result<f64> {
    if !h.is_finite() || !k.is_finite() || !rho.is_finite() || rho.abs() > 1.0 {
        return Err(EinavselError::invalid_param(
            "bivariate_normal_cdf",
            "require finite h, k and |rho| <= 1",
        ));
    }
    if rho == 0.0 {
        return Ok(normal_cdf(h)? * normal_cdf(k)?);
    }
    if rho == 1.0 {
        return normal_cdf(h.min(k));
    }
    if rho == -1.0 {
        return Ok((normal_cdf(h)? + normal_cdf(k)? - 1.0).max(0.0));
    }

    // 10-point symmetric half-interval Gauss-Legendre abscissae and weights on [0, 1]
    // (equivalent to 20-point rule on [-1, 1], exact for polynomials up to degree 39).
    #[allow(clippy::excessive_precision)]
    const X_GL: [f64; 10] = [
        0.076_526_521_133_497_33,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_56,
        0.510_867_001_950_827_10,
        0.636_053_680_726_515_03,
        0.746_331_906_460_150_79,
        0.839_116_971_822_218_82,
        0.912_234_428_251_325_91,
        0.963_971_927_277_913_79,
        0.993_128_599_185_094_92,
    ];
    const W_GL: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_06,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_12,
    ];

    // Integrate dPhi_2 / d(theta) = (1/(2pi)) exp(-(h^2 + k^2 - 2hk sin(theta))/(2 cos^2(theta)))
    // from theta = 0 to asin(rho) when |rho| < 0.925, or from asin(rho) to +/- pi/2 when |rho| >= 0.925.
    let theta_r = rho.asin();
    if rho.abs() < 0.925 {
        let half = 0.5 * theta_r;
        let mut integral = 0.0_f64;
        for i in 0..10 {
            for sign in [-1.0_f64, 1.0_f64] {
                let theta = half * (1.0 + sign * X_GL[i]);
                let sn = theta.sin();
                let cs2 = 1.0 - sn * sn;
                let exponent = -(h * h + k * k - 2.0 * h * k * sn) / (2.0 * cs2);
                integral += W_GL[i] * exponent.exp();
            }
        }
        let base = normal_cdf(h)? * normal_cdf(k)?;
        Ok((base + half * integral / (2.0 * PI)).clamp(0.0, 1.0))
    } else {
        // High-|rho| formulation from Genz (2004): integrate from theta_r to sign(rho)*pi/2
        // using adaptive Gauss-Kronrod G7-K15 to resolve narrow boundary layers when
        // |h - k| (rho > 0) or |h + k| (rho < 0) is small as cos(theta) -> 0.
        let sgn = rho.signum();
        let a = theta_r;
        let b = sgn * 0.5 * PI;
        let integral = quad_gk15(
            |theta| {
                let sn = theta.sin();
                let cs = theta.cos();
                let cs2 = cs * cs;
                let (d_hk, smooth_term) = if sn >= 0.0 {
                    (h - k, -(h * k) / (1.0 + sn))
                } else {
                    (h + k, (h * k) / (1.0 - sn))
                };
                if d_hk == 0.0 {
                    Ok(smooth_term.exp())
                } else if cs2 <= 1e-300 {
                    Ok(0.0)
                } else {
                    let exponent = -(d_hk * d_hk) / (2.0 * cs2) + smooth_term;
                    Ok(if exponent < -745.0 {
                        0.0
                    } else {
                        exponent.exp()
                    })
                }
            },
            a,
            b,
            1e-15,
            1e-14,
            16,
        )?;
        let endpoint = if sgn > 0.0 {
            normal_cdf(h.min(k))?
        } else {
            (normal_cdf(h)? + normal_cdf(k)? - 1.0).max(0.0)
        };
        Ok((endpoint - integral / (2.0 * PI)).clamp(0.0, 1.0))
    }
}

/// Exact Hyndman-Fan Type 7 linear-interpolation quantile of a non-empty finite slice.
pub fn quantile(values: &[f64], prob: f64) -> Result<f64> {
    if values.is_empty() {
        return Err(EinavselError::insufficient_data("stats::quantile", 1, 0));
    }
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(EinavselError::invalid_param(
            "prob",
            "quantile probability must lie in [0, 1]",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("stats::quantile"));
    }

    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    if n == 1 || prob == 0.0 {
        return Ok(sorted[0]);
    }
    if prob == 1.0 {
        return Ok(sorted[n - 1]);
    }

    let h = prob * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - (lo as f64);
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Probabilist's Gauss-Hermite quadrature rule for $\mathbb{E}_{Z \sim \mathcal{N}(0, 1)}[g(Z)]$.
///
/// Uses the Golub-Welsch (1969) tridiagonal eigendecomposition of the probabilist's Hermite
/// Jacobi matrix ($a_k = 0$, $b_k = \sqrt{k}$ for $k = 1, \dots, M-1$). Returns `(nodes, weights)`
/// where $\sum_{r=1}^M w_r = 1$ and $\sum_r w_r z_r^k = \mathbb{E}[Z^k]$ exactly for all
/// polynomials up to degree $2M - 1$.
pub fn gauss_hermite_normal(order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if order == 0 {
        return Err(EinavselError::invalid_param(
            "order",
            "Gauss-Hermite quadrature order must be >= 1",
        ));
    }
    if order == 1 {
        return Ok((vec![0.0], vec![1.0]));
    }

    let diag = vec![0.0; order];
    let mut subdiag = Vec::with_capacity(order - 1);
    for k in 1..order {
        subdiag.push((k as f64).sqrt());
    }

    let (mut nodes, eigvecs) = symmetric_tridiagonal_eigen(&diag, &subdiag)?;
    let mut weights = Vec::with_capacity(order);
    for r in 0..order {
        let v0 = eigvecs.get(0, r)?;
        weights.push(v0 * v0);
    }
    // Enforce exact Hermite symmetry: z_{M-1-r} = -z_r, w_{M-1-r} = w_r, and z_mid = 0 for odd M.
    for r in 0..(order / 2) {
        let opp = order - 1 - r;
        let z_mag = 0.5 * (nodes[opp] - nodes[r]);
        nodes[r] = -z_mag;
        nodes[opp] = z_mag;
        let w_avg = 0.5 * (weights[r] + weights[opp]);
        weights[r] = w_avg;
        weights[opp] = w_avg;
    }
    if order % 2 == 1 {
        nodes[order / 2] = 0.0;
    }
    let w_sum = neumaier_sum(&weights);
    for w in &mut weights {
        *w /= w_sum;
    }

    Ok((nodes, weights))
}
