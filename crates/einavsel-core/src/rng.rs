//! Deterministic zero-dependency pseudo-random number generation.
//!
//! Uses SplitMix64 for seed expansion and stream keying, paired with Xoshiro256\*\* for
//! high-quality 64-bit uniform, standard normal, lognormal, gamma, beta, Dirichlet,
//! Student-$t$, binomial (exact BINV + BTPE), and multinomial sampling. Independent stream
//! derivation via [`Rng::from_seed_and_stream`] ensures bit-for-bit identical bootstrap and
//! simulation draws across single-threaded and `std::thread::scope` parallel executions.

use crate::error::{EinavselError, Result};
use crate::stats::log_gamma;

/// SplitMix64 mixer used to expand a 64-bit seed and stream index into a non-zero
/// 256-bit Xoshiro256\*\* state.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new SplitMix64 generator from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance the state and return the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xoshiro256\*\* deterministic pseudorandom number generator with cached Marsaglia polar spare.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

/// Precomputed invariant-divisor uniform index sampler (`[0, upper)`) using exact
/// Granlund-Montgomery (1994) reciprocal multiplication.
///
/// Produces the **exact bit-for-bit identical** draw sequence as [`Rng::gen_range_usize`]
/// while eliminating both per-call `u64` divisions (`threshold` and `r % bound`) inside hot
/// bootstrap loops.
#[derive(Debug, Clone, Copy)]
pub struct FastUniformRange {
    bound: u64,
    threshold: u64,
    /// Power-of-two mask if `bound.is_power_of_two()`, otherwise `0`.
    pow2_mask: u64,
    /// Granlund-Montgomery reduced multiplier `m' = floor(2^64 * (2^l - d) / d) + 1`.
    m_prime: u64,
    /// Final right shift `l - 1` (`0` when `bound == 1` or power of two).
    shift: u32,
}

impl FastUniformRange {
    /// Precompute fast division constants for uniform sampling in `[0, upper)`.
    pub fn new(upper: usize) -> Result<Self> {
        if upper == 0 {
            return Err(EinavselError::invalid_param(
                "upper",
                "upper bound must be strictly positive",
            ));
        }
        let bound = upper as u64;
        if bound == 1 {
            return Ok(Self {
                bound: 1,
                threshold: 0,
                pow2_mask: 0,
                m_prime: 0,
                shift: 0,
            });
        }
        if bound.is_power_of_two() {
            return Ok(Self {
                bound,
                threshold: 0,
                pow2_mask: bound - 1,
                m_prime: 0,
                shift: 0,
            });
        }
        let threshold = bound.wrapping_neg() % bound;
        let l = 64 - bound.leading_zeros();
        let two_l_minus_d = (1u128 << l) - (bound as u128);
        let m_prime = ((two_l_minus_d << 64) / (bound as u128) + 1) as u64;
        Ok(Self {
            bound,
            threshold,
            pow2_mask: 0,
            m_prime,
            shift: l - 1,
        })
    }

    /// Sample one uniform index in `[0, upper)` from `rng`, bit-for-bit identical to
    /// `rng.gen_range_usize(upper)`.
    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> usize {
        if self.bound == 1 {
            let _ = rng.next_u64();
            return 0;
        }
        if self.pow2_mask != 0 {
            return (rng.next_u64() & self.pow2_mask) as usize;
        }
        loop {
            let r = rng.next_u64();
            if r >= self.threshold {
                let t1 = (((r as u128) * (self.m_prime as u128)) >> 64) as u64;
                let q = (t1 + ((r - t1) >> 1)) >> self.shift;
                return (r - q * self.bound) as usize;
            }
        }
    }
}

impl Rng {
    /// Construct a generator seeded deterministically from `seed`.
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_and_stream(seed, 0)
    }

    /// Construct an independent deterministic stream keyed by `(seed, stream_id)`.
    ///
    /// Designed for `std::thread::scope` parallel loops where replicate `r` constructs
    /// `Rng::from_seed_and_stream(base_seed, r as u64)` so parallel and serial runs yield
    /// identical floating-point sequences.
    pub fn from_seed_and_stream(seed: u64, stream_id: u64) -> Self {
        let mixed_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ stream_id
                .wrapping_add(0xD1B5_4A32_D192_ED03)
                .rotate_left(27);
        let mut sm = SplitMix64::new(mixed_seed);
        let mut state = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if state == [0, 0, 0, 0] {
            state[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Return the next 64-bit unsigned integer from Xoshiro256\*\*.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0.0, 1.0)` using the top 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform `f64` strictly inside `(0.0, 1.0)`.
    pub fn next_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Uniform `f64` in `[low, high)`.
    pub fn next_uniform(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() || high <= low {
            return Err(EinavselError::invalid_param(
                "low/high",
                "require finite low < high",
            ));
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// Uniform `usize` in `[0, upper)` via rejection sampling (unbiased).
    pub fn gen_range_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(EinavselError::invalid_param(
                "upper",
                "upper bound must be strictly positive",
            ));
        }
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % bound) as usize);
            }
        }
    }

    /// In-place unbiased Fisher-Yates shuffle of any slice (used for permutation inference).
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> Result<()> {
        let len = slice.len();
        for i in (1..len).rev() {
            let j = self.gen_range_usize(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }

    /// Standard normal `N(0, 1)` variate via Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(u2 * factor);
                return u1 * factor;
            }
        }
    }

    /// Normal `N(mean, std_dev^2)` variate.
    pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(EinavselError::invalid_param(
                "mean/std_dev",
                "require finite mean and std_dev >= 0",
            ));
        }
        Ok(mean + std_dev * self.next_standard_normal())
    }

    /// Lognormal variate $\exp(\mu + \sigma Z)$.
    pub fn next_lognormal(&mut self, mu: f64, sigma: f64) -> Result<f64> {
        Ok(self.next_normal(mu, sigma)?.exp())
    }

    /// Gamma(`shape`, `scale`) variate via Marsaglia & Tsang (2000) rejection method.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(EinavselError::invalid_param(
                "shape/scale",
                "Gamma requires finite shape > 0 and scale > 0",
            ));
        }
        if shape < 1.0 {
            // Ahrens-Dieter boost: Gamma(a) = Gamma(a + 1) * U^(1/a).
            let g1 = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            return Ok(scale * g1 * u.powf(1.0 / shape));
        }

        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Beta(`alpha`, `beta`) variate derived from two independent Gamma variates.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
            return Err(EinavselError::invalid_param(
                "alpha/beta",
                "Beta requires finite alpha > 0 and beta > 0",
            ));
        }
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom == 0.0 {
            return Ok(alpha / (alpha + beta));
        }
        Ok(x / denom)
    }

    /// Dirichlet(`alphas`) simplex draw derived from independent Gamma(`alpha_k`, 1) variates.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(EinavselError::invalid_param(
                "alphas",
                "Dirichlet concentration slice must not be empty",
            ));
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(EinavselError::numerical(
                "Rng::next_dirichlet",
                "degenerate Gamma sum",
            ));
        }
        for d in &mut draws {
            *d /= sum;
        }
        Ok(draws)
    }

    /// Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(EinavselError::invalid_param(
                "df",
                "Student-t requires finite df > 0",
            ));
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Sample from an exact binomial distribution `Binomial(n, p)` in $O(1)$ expected time.
    ///
    /// Uses inverse-CDF (BINV) for $\min(p, 1-p) \cdot n < 10$ and the exact
    /// Kachitvichyanukul & Schmeiser (1988) BTPE rejection algorithm for larger $n p$.
    pub fn next_binomial(&mut self, n: u64, p: f64) -> Result<u64> {
        if !(0.0..=1.0).contains(&p) || !p.is_finite() {
            return Err(EinavselError::invalid_param(
                "p",
                "binomial probability must be finite and in [0, 1]",
            ));
        }
        if n == 0 || p == 0.0 {
            return Ok(0);
        }
        if p == 1.0 {
            return Ok(n);
        }
        if p > 0.5 {
            return Ok(n - self.next_binomial(n, 1.0 - p)?);
        }

        let nf = n as f64;
        let q = 1.0 - p;
        let np = nf * p;

        if np < 10.0 {
            // Exact BINV algorithm (ln_1p avoids cancellation in (1-p)^n for tiny p).
            let s = p / q;
            let a = (nf + 1.0) * s;
            let mut r = (nf * (-p).ln_1p()).exp();
            let mut u = self.next_f64();
            let mut x = 0u64;
            while u > r && x < n {
                u -= r;
                x += 1;
                r *= a / (x as f64) - s;
                if r <= 0.0 {
                    break;
                }
            }
            return Ok(x);
        }

        // Exact Kachitvichyanukul & Schmeiser (1988) BTPE algorithm.
        let pq = p * q;
        let fm = np + p;
        let m = fm.floor() as i64;
        let mf = m as f64;
        let p1 = (2.195 * (nf * pq).sqrt() - 4.6 * q).floor() + 0.5;
        let xm = mf + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + mf);
        let a_l = (fm - xl) / (fm - xl * p);
        let lambda_l = a_l * (1.0 + 0.5 * a_l);
        let a_r = (xr - fm) / (xr * q);
        let lambda_r = a_r * (1.0 + 0.5 * a_r);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / lambda_l;
        let p4 = p3 + c / lambda_r;

        let ln_p_over_q = (p / q).ln();
        let lg_m1 = log_gamma(mf + 1.0)?;
        let lg_nm1 = log_gamma(nf - mf + 1.0)?;

        loop {
            let u = self.next_f64() * p4;
            let mut v = self.next_open01();
            let y: i64;

            if u <= p1 {
                // Region 1: triangular core (always accepted).
                y = (xm - p1 * v + u).floor() as i64;
                return Ok(y.clamp(0, n as i64) as u64);
            } else if u <= p2 {
                // Region 2: parallelogram.
                let x_cand = xl + (u - p1) / c;
                v = v * c + 1.0 - (mf - x_cand + 0.5).abs() / p1;
                if v > 1.0 {
                    continue;
                }
                y = x_cand.floor() as i64;
            } else if u <= p3 {
                // Region 3: left exponential tail.
                y = (xl + v.ln() / lambda_l).floor() as i64;
                if y < 0 {
                    continue;
                }
                v *= (u - p2) * lambda_l;
            } else {
                // Region 4: right exponential tail.
                y = (xr - v.ln() / lambda_r).floor() as i64;
                if y > (n as i64) {
                    continue;
                }
                v *= (u - p3) * lambda_r;
            }

            if y < 0 || y > (n as i64) {
                continue;
            }

            let yf = y as f64;
            let log_accept = lg_m1 + lg_nm1 - log_gamma(yf + 1.0)? - log_gamma(nf - yf + 1.0)?
                + (yf - mf) * ln_p_over_q;
            if v.ln() <= log_accept {
                return Ok(y as u64);
            }
        }
    }

    /// Sample a multinomial count vector of total size `n` into a preallocated `counts_out`
    /// slice in exact $O(K)$ time (zero heap allocations).
    pub fn next_multinomial_into(
        &mut self,
        n: u64,
        probs: &[f64],
        counts_out: &mut [u64],
    ) -> Result<()> {
        if probs.is_empty() {
            return Err(EinavselError::invalid_param(
                "probs",
                "multinomial probability slice must not be empty",
            ));
        }
        if counts_out.len() != probs.len() {
            return Err(EinavselError::dim_mismatch(
                format!("counts_out length {}", probs.len()),
                format!("counts_out length {}", counts_out.len()),
            ));
        }
        let mut total_prob = 0.0_f64;
        for (i, &p) in probs.iter().enumerate() {
            if !p.is_finite() || p < 0.0 {
                return Err(EinavselError::invalid_param(
                    "probs",
                    format!("probability at index {i} is invalid: {p}"),
                ));
            }
            total_prob += p;
        }
        if total_prob <= 0.0 {
            return Err(EinavselError::invalid_param(
                "probs",
                "multinomial probabilities must sum to a strictly positive value",
            ));
        }

        let k = probs.len();
        counts_out.fill(0);
        let mut remaining = n;
        let mut rem_prob = total_prob;

        for i in 0..(k - 1) {
            if remaining == 0 {
                break;
            }
            let pi = probs[i];
            if pi <= 0.0 || rem_prob <= 0.0 {
                continue;
            }
            let cond_p = (pi / rem_prob).clamp(0.0, 1.0);
            let draw = self.next_binomial(remaining, cond_p)?;
            counts_out[i] = draw;
            remaining -= draw;
            rem_prob = (rem_prob - pi).max(0.0);
        }
        counts_out[k - 1] = remaining;
        Ok(())
    }

    /// Sample a multinomial count vector of total size `n` with non-negative weights/probabilities `probs`
    /// in exact $O(K)$ time (independent of `n`) via sequential conditional binomial draws.
    pub fn next_multinomial(&mut self, n: u64, probs: &[f64]) -> Result<Vec<u64>> {
        let mut counts = vec![0u64; probs.len()];
        self.next_multinomial_into(n, probs, &mut counts)?;
        Ok(counts)
    }
}
