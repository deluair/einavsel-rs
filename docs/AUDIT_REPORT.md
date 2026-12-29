# Stage 7 Adversarial Numerical, Econometric & Fairness Audit Report — `einavsel-rs`

**Scope:** Complete line-by-line PhD Reviewer 2 audit of `docs/MATH_SPEC.md`, `crates/einavsel-core/src/*.rs` (11 modules), `crates/einavsel-cli/src/main.rs`, `Cargo.toml` / `Cargo.lock`, `scripts/verify.sh`, `benchmarks/generate_data.py`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

**Verdict:** **PASS**. All 62 workspace tests (5 CLI, 16 core verification, 41 integration tests including dedicated Stage 7 adversarial regression suites), `cargo fmt --check`, `cargo clippy -- -D warnings`, and all **287 / 287** Rust-vs-Python parity checks pass (`tol = 1e-9`, `max_rel_diff = 5.82e-11`).

---

## 1. Zero-Dependency, Safety & CI Hygiene Audit

| Check | Result | Evidence |
|---|---|---|
| `crates/einavsel-core/Cargo.toml` external deps | **PASS** | `[dependencies]` completely empty; pure Rust `std` only. |
| `crates/einavsel-cli/Cargo.toml` external deps | **PASS** | Depends solely on `einavsel-core` (`Cargo.lock` contains only `einavsel-core` and `einavsel-cli`). |
| `#![forbid(unsafe_code)]` | **PASS** | Enforced in both `crates/einavsel-core/src/lib.rs` and `crates/einavsel-cli/src/main.rs`. |
| Zero `unwrap()` / `expect()` / `panic!()` / `unreachable!()` / `todo!()` | **PASS** | Verified 0 occurrences across `crates/einavsel-core/src/` and `crates/einavsel-cli/src/`; all fallible library paths return `Result<T, EinavselError>`. |
| Local CI only (zero `.github/workflows/`) | **PASS** | Verified via `scripts/verify.sh` step 1. |
| Real empirical data provenance & file sizes | **PASS** | `docs/DATA_PROVENANCE.md` documents `$REAL_DATA_DIR` CMS files; `benchmarks/data/` is gitignored; no committed files > 2 MB. |

---

## 2. Mathematical, Econometric & Numerical Findings and Fixes

### 2.1 Nonlinear EFC Delta-Method Finite-Difference Sign Flip & Silent Zero Gradient (`efc.rs`)
- **Finding:** In `compute_delta_ses` (the general finite-difference branch used for Logit, Probit, Exponential AC, Polynomial, and corner-regime EFC specs), step size was computed as `h = cbrt_eps * theta0[idx].abs().max(1.0) ≈ 6.055e-6`. For realistic annual-premium or high-denomination currency scales where `beta_D` is small (`~ -1e-5` to `-4e-6`), `h > |beta_D|` flipped the sign of `beta_D + h` to positive, causing `solve_curve_outcomes` to return `Err(InvalidModelState)` and `if let (Ok(op), Ok(om))` to **silently leave the entire gradient column at `0.0`**, severely understating or zeroing out delta-method SEs.
- **Fix:** Scaled perturbation step to the actual parameter magnitude (`h = cbrt_eps * |theta0[idx]|` whenever `|theta0[idx]| > 1e-12`, else `cbrt_eps`) with shrinking-step retry (`h *= 0.1`, up to 5 attempts) near regime boundaries. Verified exact `1000x` currency-scaling invariance of Logit + Linear AC delta-method SEs (`p_eq`, `q_eq`, `welfare_loss`) when `|beta_D| < 1e-5`.

### 2.2 Pure Lump-Sum Kleven & Waseem (2013) Notch Support & Tiny-$\Delta z$ Bracket/Tolerance Bugs (`bunching.rs`)
- **Finding 1:** `estimate_notch_bunching` called `config.base.validate()` / `estimate_bunching_from_bins`, which invoked `KinkSpec::validate()` and rejected `price_above == price_below`. This blocked the canonical Kleven & Waseem (2013, QJE) pure lump-sum notch (`p2 == p1, discrete_jump > 0`), even though `solve_notch_structural_elasticity` explicitly supports `p2 == p1`.
- **Finding 2:** In `solve_notch_structural_elasticity`, (a) `ln_r = (z_star / (z_star + delta_z)).ln()` suffered cancellation for small `delta_z / z_star`, (b) `eps_floor = ((-ln_r) / 500.0).max(1e-12)` could exceed `hi = (-ln_r) / ln_rho` when `delta_z / z_star < 1e-12 * ln_rho`, inverting the bracket `[lo, hi]`, and (c) passing absolute `tol = 1e-13` to `brent_root` caused roots `< 1e-13` to terminate immediately at `hi = eps_max`.
- **Fix:** Added internal `validate_inner(allow_equal_prices)` and `estimate_bunching_from_bins_inner(..., allow_equal_prices)` so `estimate_notch_bunching` supports both pure lump-sum notches (`p2 == p1`, returning `base.elasticity_exact = None`, `base.elasticity_linear = 0.0`, and exact `NotchResult` reduced-form & structural elasticities) and combined kink+notches (`p2 > p1`), while kink-only entry points (`estimate_bunching_from_bins`, `estimate_bunching_from_spending`) continue to require `p2 != p1`. In `solve_notch_structural_elasticity`, switched to cancellation-free `ln_r = -(delta_z / z_star).ln_1p()`, guaranteed `eps_floor <= 0.25 * eps_max < hi`, and set `brent_root(..., 1e-300, 300)` so relative precision governs down to arbitrarily small `delta_z`.

### 2.3 Upper-Tail `normal_inv_cdf` Cancellation, Small-`x` `reg_incomplete_beta`, McFadden `null_ll`, and First-Stage Compensated RSS (`stats.rs`, `efc.rs`)
- **Finding:**
  1. `normal_inv_cdf` Halley refinement evaluated `0.5 * erfc(-x / sqrt(2)) - p`, suffering `1.0 - 1.0` cancellation for `p` near `1.0`.
  2. `reg_incomplete_beta` evaluated `b * (1.0 - x).ln()`, losing precision for tiny `x`.
  3. `fit_logit_mle` and `fit_probit_mle` computed McFadden's `null_ll` using the initialization-clamped `y_bar` (`[1e-4, 1 - 1e-4]`) instead of the actual sample mean, and `compute_first_stage_diagnostics` accumulated `rss_u` and `rss_r` with uncompensated scalar `.sum()`.
- **Fix:** Evaluated upper-tail Halley residual as `(1.0 - p) - 0.5 * erfc(x * FRAC_1_SQRT_2)` for `p > 0.5` (exact by Sterbenz's lemma, verified `< 1e-13` relative error at `p = 1 - 1e-15`), replaced `(1.0 - x).ln()` with `(-x).ln_1p()` in `reg_incomplete_beta`, used exact `y_bar_raw` in McFadden `null_ll`, and upgraded `rss_u` / `rss_r` in `compute_first_stage_diagnostics` to Neumaier compensated summation.

### 2.4 Prior Numerical & Econometric Fixes Re-Verified
- **Tall-Matrix QR & 2SLS (`linalg.rs`, `efc.rs`):** Neumaier-compensated Householder QR + direct $\ell \times k$ factorization of $M = Q_Z^\top W$ in `fit_2sls_qr` verified accurate to `<= 1 ULP` on `scale.csv` ($N = 100{,}000$).
- **Row-Scaled LU Partial Pivoting (`linalg.rs`):** Verified multi-scale matrices spanning 18 orders of magnitude solve cleanly while singular scaled matrices are rejected.
- **Nonlinear EFC `FullCoverage` Corner (`efc.rs`) & Probit IMR (`efc.rs`):** Verified `FullCoverage`-`FullCoverage` deadweight loss equals `0` and 40-term Laplace continued fraction gives smooth continuity across $\eta = -6$.
- **Extreme-Tail Inverse CDFs & High-$|\rho|$ BVN (`stats.rs`):** Verified `f_inv_cdf`, `student_t_inv_cdf`, `chi2_inv_cdf`, small-$|x|$ `erf`, and adaptive G7-K15 `bivariate_normal_cdf` for $|\rho| \ge 0.99999$.
- **Moral Hazard Zero-Spend Mass & Kink Left-Limit (`moral_hazard.rs`, `optim.rs`):** Verified zero-spending reachability guard, strict left-limit $F_\lambda(\lambda_{\text{lo}}^-)$, and config validation.
- **Audited & Confirmed Exact (No Remaining Defects):** EFC (2010) algebra, Mahoney & Weyl (2017, REStat Eq. 5), HC1 ($\frac{N}{N-k_D}, \frac{N_1}{N_1-k_C}$) and cluster-robust ($\frac{G}{G-1}\frac{N-1}{N-k}$) stacked sandwich covariance, Saez/Chetty/Kleven/EFS bunching FWL reduction and exact multiplicative/additive integration constraints, ACA 45 CFR § 153.320 zero-sum Risk Adjustment, HCRP, 5-zone Section 1342 Risk Corridors, Geruso & McGuire (2016) / Layton et al. (2017) payment fit, and SplitMix64/Xoshiro256\*\*/BTPE PRNG streams.

---

## 3. Benchmark Fairness Audit & Fixes

| Area | Finding | Fix Applied |
|---|---|---|
| `benchmarks/bench_python.py` | Vectorized bootstrap divided by `denom_d` / `denom_c` directly without guarding zero-variance degenerate draws. | Guarded bootstrap denominators with `np.where(denom > 1e-24, denom, np.nan)` (OLS) and `np.where(np.abs(denom) > 1e-24, denom, np.nan)` (2SLS), matching Rust's `1e-24` guard without RuntimeWarnings. |
| `benchmarks/bench_stata.do` | Cold `scale.csv` run did not reset `set seed 42` after `parity.csv` (unlike warm scale runs, Rust, Python, and R), and previously ran the iterative bunching check on `scale.csv`. | Added `set seed 42` before the cold `scale.csv` run; confirmed `include_iter_check` is `1` on `parity.csv` and `0` on `scale.csv`, and `n_enr_r < 3 | n_enr_r == n` guard matches Rust/Python/R. |
| `benchmarks/bench_r.R` | Audited statically (Rscript not installed on this host). | Verified identical `parity.csv` ($N = 5{,}000$) and `scale.csv` ($N = 100{,}000$) problem setup, QR/2SLS formulas, stacked HC1 sandwich, `B = 200` EFC bootstrap, `B = 500` bunching bootstrap, `include_iterative_check = FALSE` on `scale.csv`, and all 6 analytic identities. |
| `crates/einavsel-cli/src/main.rs` | Audited `cmd_parity` and `cmd_bench` fairness. | Confirmed Rust solves the exact same problem on the exact same CSVs (and even performs extra quantile auto-detection sorting on `spending` during `bench`, so no unfair shortcuts exist). |

---

## 4. Post-Fix Verification & Parity Results

- **`scripts/verify.sh`:** **PASS**
  - Zero `.github/workflows` files
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
  - `cargo test --workspace --release`: **62 passed, 0 failed** (5 `cli_tests`, 16 `core_verification`, 41 `integration_tests`)
- **`benchmarks/compare_parity.py`:** **PASS (`287 / 287` checks within `1e-9`, `max_rel_diff = 5.82e-11`)**

| Headline Metric | Rust Release | Vectorized Python | `abs_diff` | `rel_diff` |
|---|---:|---:|---:|---:|
| `parity.efc_2sls.welfare_loss` | `7.5693233723976405` | `7.5693233723977045` | `6.39e-14` | `8.45e-15` |
| `parity.efc_2sls.p_eq` | `661.8692604198048` | `661.8692604198037` | `1.14e-12` | `1.72e-15` |
| `parity.efc_2sls.optimal_subsidy` | `129.94623480232093` | `129.94623480232144` | `5.12e-13` | `3.94e-15` |
| `parity.efc_2sls_boot_exact_stream.welfare_loss_boot_se` | `1.1022590098970275` | `1.1022590098970262` | `1.33e-15` | `1.21e-15` |
| `parity.bunching.excess_mass_b` | `6.418550817596241` | `6.418550817596248` | `7.11e-15` | `1.11e-15` |
| `parity.bunching.elasticity_exact` | `0.08712075702534096` | `0.0871207570253411` | `1.39e-16` | `1.39e-16` |
| `parity.bunching_boot_exact_stream.se_b` | `1.2940537546388602` | `1.2940537546388635` | `3.33e-15` | `2.57e-15` |
| `scale.efc_2sls.welfare_loss` ($N = 100{,}000$) | `6.860771296957225` | `6.860771296959328` | `2.10e-12` | `3.07e-13` |
| `scale.bunching.excess_mass_b` ($N = 100{,}000$) | `6.914169244669789` | `6.9141692446698055` | `1.69e-14` | `2.44e-15` |

- **Runtime & Memory (`16` threads, median of 3 warm runs):**
  - `parity.csv` ($N = 5{,}000$) e2e: **11.43 ms** (Rust) vs. **108.65 ms** (Python) — **9.50× faster**
  - `scale.csv` ($N = 100{,}000$) e2e median: **150.84 ms** (Rust) vs. **541.14 ms** (Python) — **3.59× faster** (**4.46× faster** compute-only: `118.24 ms` vs. `527.72 ms`)
  - Real CMS ACA PUF (20,000 rows): **24.80 ms** (Rust) vs. **28.03 ms** (Python); RA zero-sum residual `-1.19e-9`
  - Peak RSS (`scale.csv`): **103.24 MB** (Rust) vs. **360.16 MB** (Python) — **3.49× lower memory**
