# einavsel-rs

**Health Insurance Selection, Moral Hazard, Nonlinear Budget-Set Bunching & ACA Risk-Adjustment in Pure Base Rust**

`einavsel-rs` compiles four core frameworks of empirical health economics and public finance into a single zero-dependency Rust library (`einavsel-core`) and command-line binary (`einavsel`):

1. **Einav, Finkelstein & Cullen (2010, *QJE*)** — Demand $D(p)$, average cost $AC(p)$, and marginal cost $MC(p)$ estimation (OLS and 2SLS/IV), adverse vs. advantageous selection diagnostics, competitive/efficient/corner equilibria, exact deadweight welfare loss $\Delta W$, optimal subsidy/tax $s^*$, and Mahoney & Weyl (2017, *REStat*) imperfect-competition conduct equilibrium.
2. **Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, *AER*)** — Structural selection-on-moral-hazard model over continuous piecewise-linear contracts (linear, 3-arm commercial deductible/coinsurance/stop-loss, and 4-arm Medicare Part D schedules), exact global multi-segment utilization optimization, CARA certainty equivalents, bivariate lognormal Gauss-Hermite MLE/SMLE, and 4-regime counterfactual welfare decomposition.
3. **Saez (2010), Chetty et al. (2011), Kleven & Waseem (2013), Einav, Finkelstein & Schrimpf (2015, *QJE*) & Kleven (2016, *Annu. Rev. Econ.*)** — Polynomial counterfactual bunching estimator for convex kinks (Medicare Part D donut hole / ICL), non-convex kinks (deductibles, catastrophic thresholds), and discrete notches, with exact closed-form integration-constraint mass conservation, static and dynamic shadow-price elasticities, and parallel deterministic bootstrap SEs.
4. **CMS/HHS-HCC ACA Risk Adjustment & Section 1342 Risk Corridors (45 CFR §§ 153.320 & 153.500)** — Zero-sum state-market risk-adjustment transfer formula (Pope et al. 2014), High-Cost Risk Pool (HCRP) reinsurance overlay, 5-zone prorated or unconstrained Risk Corridors, Geruso & McGuire (2016) payment-system fit $R^2$ and decile predictive ratios, and multi-plan competitive equilibrium solver.

## Why Pure Base Rust (Zero External Dependencies)?

Empirical health-insurance pipelines typically split across incompatible tools: Stata or R for reduced-form 2SLS and bootstrap SEs, ad hoc scripts for Chetty-Kleven bunching iterations, and separate optimization code for nonlinear Part D contracts. BLAS/LAPACK backend differences, package upgrades, and non-deterministic parallel RNG streams routinely break replication across machines.

`einavsel-rs` eliminates those failure modes by design:

- **Zero external crates:** `crates/einavsel-core/Cargo.toml` has an empty `[dependencies]` table. `crates/einavsel-cli/Cargo.toml` depends exclusively on `einavsel-core` (`Cargo.lock` contains only those two workspace crates). No `clap`, `serde`, `rand`, `ndarray`, or C/Fortran FFI libraries.
- **Strict safety invariants:** `#![forbid(unsafe_code)]` across both crates and zero `unwrap()`, `expect()`, or `panic!()` calls in library or CLI source. Every fallible numerical, I/O, or specification path returns `Result<T, EinavselError>`.
- **Self-contained IEEE-754 `f64` numerical core:** Built solely on Rust `std`, implementing Neumaier-compensated Householder QR (avoiding normal-equation $\kappa^2$ condition squaring), row-scaled LU with partial pivoting, Cholesky $LL^\top$, Golub-Welsch Gauss-Hermite quadrature, adaptive G7-K15 quadrature, Brent root-finding/minimization, BFGS with strong Wolfe line search, log-sum-exp stabilization, and Welford variance accumulation.
- **Deterministic cross-architecture parallelism:** Uses `std::thread::scope` with independent replicate-indexed SplitMix64/Xoshiro256\*\* PRNG streams. Results are bit-for-bit identical across 1 vs. $T$ threads and across x86_64 Linux and arm64 macOS hosts.
- **Hermetic offline builds & local CI:** Compiles cleanly from source with zero network access and zero `.github/workflows/` files (`scripts/verify.sh` runs all verification gates locally).

---

## Live Measured Benchmarks

All primary timings below come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured at `2026-12-29T17:15:02Z`). Each engine solves the exact same estimation problem on identical CSV inputs generated deterministically by [`benchmarks/generate_data.py`](benchmarks/generate_data.py) (master seed `42`):

- **`scale.csv` ($N = 100{,}000$):** EFC (2010) 2SLS demand/AC estimation + stacked HC1 sandwich SEs + $B = 200$ bootstrap replicates, plus Medicare Part D donut-hole ($z^* = \$2{,}500$, $p_1 = 0.25 \to p_2 = 1.00$) degree-7 bunching with exact multiplicative integration constraint + $B = 500$ residual bootstrap replicates.
- **`parity.csv` ($N = 5{,}000$):** Full parity suite running EFC 2SLS, EFC OLS, bunching (closed-form and iterative convergence check), and 102 analytic identity checks (closed-form EFC, EFRSC linear CE & 4-regime decomposition, Kleven-Waseem notch elasticity, and 4-plan ACA transfers).
- **`aca_marketplace_puf_real.csv` ($20{,}000$ rows):** Real CMS ACA Marketplace Service Area PUF aggregated into a 12-plan state-issuer pool under 45 CFR § 153.320 Risk Adjustment, HCRP, and prorated Section 1342 Risk Corridors.

### Table 1 — Scale Benchmark ($N = 100{,}000$, Median of 3 Warm Runs)

Speedups compare engines measured on the **exact same host** using exact unrounded values from [`benchmarks/results.json`](benchmarks/results.json).

| Host | Engine (Version / Threads) | Cold (ms) | Warm E2E Median (ms) | Warm E2E Min–Max (ms) | Warm Compute Median (ms) | Same-Host Speedup (E2E / Compute) |
|---|---|---:|---:|---:|---:|---:|
| **`m4`** (Apple M4) | **Rust `einavsel`** (`10` threads) | 29.03 | **22.61** | 21.30–22.70 | **19.25** | — |
| **`m4`** (Apple M4) | Python (NumPy `2.6.0`, pandas `3.1.2`, statsmodels `0.15.0`) | 213.88 | 201.83 | 200.71–209.16 | 195.15 | **8.93×** / **10.14×** |
| **`m5`** (Apple M5) | **Rust `einavsel`** (`10` threads) | 21.84 | **19.92** | 19.63–20.37 | **17.51** | — |
| **`m5`** (Apple M5) | R (`4.6.2`, `2026-10-29`) | 641.00 | 642.00 | 640.00–642.00 | 640.00 | **32.24×** / **36.56×** |
| **`mm4`** (Mac Mini M4) | **Rust `einavsel`** (`10` threads) | 24.55 | **25.22** | 24.43–28.43 | **22.30** | — |
| **`mm4`** (Mac Mini M4) | StataNow (`19.5 SE`, born `08 Apr 2025`) | 2,204.00 | 2,138.00 | 2,098.00–2,148.00 | 2,068.00 | **84.79×** / **92.74×** |
| **`ms5`** | **Rust `einavsel`** (`18` threads) | 14.73 | **14.37** | 14.09–15.61 | **11.96** | Reference only (no other engine run on `ms5`) |
| **`b3`** (Ryzen 7 6800H) | Python (NumPy `2.6.0`, pandas `3.1.2`, statsmodels `0.15.0`) | 669.64 | 532.00 | 531.21–564.61 | 518.63 | See note below (`rust_b3` is `null` in `results.json`) |

> **Honest reporting note on `b3`:** In `benchmarks/results.json`, `engines.rust_b3` is `null` (not embedded in the aggregated JSON). The standalone `b3` Rust scale benchmark saved in [`benchmarks/rust_scale.json`](benchmarks/rust_scale.json) and summarized in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) (`16` threads, same Ryzen 7 6800H Linux host) measured `44.25 ms` cold, **`41.13 ms`** warm E2E median (`39.33–41.23 ms`), **`31.25 ms`** warm compute median, and **`67.53 MB`** peak RSS — **`12.94×` faster E2E**, **`16.59×` faster compute**, and **`5.33×` lower peak RSS** than `python_b3` (`360.23 MB` peak RSS).

### Table 2 — `parity.csv` ($N = 5{,}000$) & Real CMS ACA Service Area PUF ($20{,}000$ rows)

| Dataset | Host | Engine | E2E (ms) | I/O (ms) | Compute (ms) | Notes |
|---|---|---|---:|---:|---:|---|
| `parity.csv` ($N = 5{,}000$) | `b3` | **Rust `einavsel`** (`16` threads) | **5.12** | — | — | **17.37×** faster than `python_b3` on same host |
| `parity.csv` ($N = 5{,}000$) | `b3` | Python (`python_b3`) | 88.99 | 2.09 | 86.90 | `engines.python_b3.parity` |
| `parity.csv` ($N = 5{,}000$) | `m4` | Python (`python_m4`) | 34.89 | 1.45 | 33.44 | `engines.python_m4.parity` |
| `parity.csv` ($N = 5{,}000$) | `m5` | R `4.6.2` (`r_m5`) | 291.00 | 7.00 | 284.00 | `engines.r_m5.parity_ms` |
| `parity.csv` ($N = 5{,}000$) | `mm4` | StataNow `19.5 SE` (`stata_mm4`) | 398.00 | 190.00 | 208.00 | `engines.stata_mm4.parity_ms` |
| CMS ACA PUF ($20{,}000$ rows) | `m4` | Python (`python_m4`) | 19.97 | — | — | 12-plan state-issuer pool |
| CMS ACA PUF ($20{,}000$ rows) | `m5` | R `4.6.2` (`r_m5`) | 27.00 | — | — | 12-plan state-issuer pool |
| CMS ACA PUF ($20{,}000$ rows) | `b3` | Python (`python_b3`) | 28.23 | — | — | 12-plan state-issuer pool |
| CMS ACA PUF ($20{,}000$ rows) | `mm4` | StataNow `19.5 SE` (`stata_mm4`) | 127.00 | — | — | 12-plan state-issuer pool |

Companion standalone Rust timing in [`benchmarks/rust_real_aca.json`](benchmarks/rust_real_aca.json) on `b3` (`16` threads): **`9.86 ms`** (`9.859 ms` E2E: `5.60 ms` I/O, `4.26 ms` compute) for the 20,000-row CMS ACA PUF aggregation and transfer simulation.

**Cross-Architecture Bitwise Determinism:** Across all five Rust fleet runs (`b3` x86_64 16t in `rust_scale.json`, `m4` arm64 10t, `mm4` arm64 10t, `m5` arm64 10t, `ms5` arm64 18t), `scale.csv` outputs match bit-for-bit (`abs_diff = 0.00e+00`):
- `efc.welfare_loss` = `6.860771296957218`
- `efc.p_eq` = `664.1762596682836`
- `bunching.excess_mass_b` = `6.914169244669805`
- `bunching.se_b` = `1.222781980124831`

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge-case guards, and complexity bounds live in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md); practitioner diagnostics and worked Monte Carlo replication notes live in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md).

### 1. Einav, Finkelstein & Cullen (2010, *QJE*) & Mahoney & Weyl (2017, *REStat*)

For individuals with willingness to pay $v_i$ and incremental insurer cost $c_i$ when enrolled in contract $H$ over baseline $L$ at relative price $p$:

$$D(p) = \Pr(v_i \ge p), \qquad AC(p) = \mathbb{E}[c_i \mid v_i \ge p], \qquad MC(p) = AC(p) + \frac{D(p)}{D'(p)} AC'(p)$$

- **Selection Regime:** $AC'(p) > 0 \iff MC(p) < AC(p)$ (adverse selection, under-insurance in competition); $AC'(p) < 0 \iff MC(p) > AC(p)$ (advantageous selection, over-insurance in competition).
- **Equilibria & Corner Handling:** Competitive zero-profit equilibrium satisfies $p^{\text{eq}} = AC(p^{\text{eq}}) + \ell_{\text{adm}}$; socially efficient allocation satisfies $p^{\text{eff}} = MC(p^{\text{eff}})$. Interior, full-coverage ($Q = 1$), and complete-unravelling / death-spiral ($Q = 0$) regimes are classified explicitly.
- **Deadweight Welfare Loss & Optimal Subsidy:**

$$\Delta W = \int_{Q^{\text{eq}}}^{Q^{\text{eff}}} \big(P(q) - MC(q)\big)\,dq \ge 0, \qquad s^* = AC(p^{\text{eff}}) - p^{\text{eff}}$$

  Exact trapezoid/triangle formula in the linear specification; adaptive G7-K15 Gauss-Kronrod quadrature in nonlinear specifications (Logit/Probit demand, Exponential AC, Polynomial demand/AC). Supports optional marginal cost of public funds ($\lambda_{\text{MCPF}} \ge 0$) for second-best subsidy optimization.
- **Imperfect Competition (Mahoney & Weyl 2017, Eq. 5):** For conduct parameter $\theta_{\text{comp}} \in [0, 1]$ (`0` = perfect competition, `1` = monopoly):

$$p^{\text{ic}} + s = (1 - \theta_{\text{comp}}) AC(p^{\text{ic}}) + \theta_{\text{comp}} \left[MC(p^{\text{ic}}) - \frac{D(p^{\text{ic}})}{D'(p^{\text{ic}})}\right]$$

- **Estimation & Inference:** Thin Householder-QR OLS and 2SLS/IV (no normal-equation inversion), homoskedastic and heteroskedasticity/cluster-robust first-stage $F$-statistics, stacked HC1 / cluster-robust influence-function sandwich covariance across demand and enrolled cost samples, delta-method SEs, parallel nonparametric bootstrap SEs, and randomization permutation tests for $H_0 : AC'(p^{\text{eq}}) = 0$.

### 2. Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, *AER*) — Selection on Moral Hazard

Over continuous piecewise-linear out-of-pocket schedules $c_j(m)$ (linear coinsurance, 3-arm commercial deductible/coinsurance/stop-loss, and 4-arm Medicare Part D contracts), ex-post money-metric utility given health shock $\lambda$ and moral hazard parameter $\omega \ge 0$ is:

$$u_j(m; \lambda, \omega) = (m - \lambda) - \frac{1}{2\omega}(m - \lambda)^2 + \big(y_i - p_j - c_j(m)\big)$$

- **Exact Global Utilization:** Evaluates the unique clamped maximizer on each segment $s \in \{1, \dots, S_j\}$ in $O(S_j)$ operations, avoiding local-FOC traps across non-convex deductibles and stop-losses.
- **Linear Coinsurance CE Decomposition:**

$$\Delta CE_i = (\alpha_L - \alpha_H)\mu_{\lambda,i} + \frac{1}{2}\omega_i\big[(1 - \alpha_H)^2 - (1 - \alpha_L)^2\big] + \frac{\psi_i}{2}(\alpha_L^2 - \alpha_H^2)\sigma_{\lambda,i}^2 - (p_H - p_L)$$

- **Structural MLE/SMLE & Decomposition:** Tensor-product Golub-Welsch Gauss-Hermite quadrature over bivariate lognormal $(\lambda_i, \omega_i)$ with log-sum-exp CARA certainty equivalents (exact $\psi \to 0^+$ limit), parallelized log-likelihood via `std::thread::scope`, BFGS with strong Wolfe line search, Huber-White sandwich covariance, and 4-regime counterfactual welfare decomposition (`FullModel`, `HomogeneousMoralHazard`, `ZeroCorrelation`, `ZeroMoralHazard`) reporting $\text{Share}_{\text{SMH}}$.

### 3. Saez (2010), Chetty et al. (2011), Kleven & Waseem (2013), EFS (2015, *QJE*) & Kleven (2016, *Annu. Rev. Econ.*) — Bunching

Given histogram bin counts $C_j$ on standardized relative coordinates $u_j = (z_j - z^*)/S_z \in [-1, 1]$ with excluded manipulation window $\mathcal{E} = \{j : z_L \le z_j \le z_U\}$ and included bins $\mathcal{I}$:

$$C_j = \sum_{r=0}^{q} \beta_r u_j^r + \sum_{k \in \mathcal{E}} \gamma_k \mathbf{1}[j = k] + \nu_j$$

By exact Frisch-Waugh-Lovell reduction, $\hat{\boldsymbol{\beta}}^{(0)}$ equals the QR OLS fit on $\mathcal{I}$ alone.

- **Exact Closed-Form Integration Constraint:** Let $S_{\text{high}} = \sum_{j \in \mathcal{I}_+} C_j$ and $\kappa = \sum_{j \in \mathcal{E}} \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}_{\text{high}}$. The multiplicative upper-shift fixed point has exact closed form:

$$\phi^* = \frac{\hat{B}^{(0)}}{S_{\text{high}} + \kappa}, \qquad \hat{B}^* = \frac{S_{\text{high}}}{S_{\text{high}} + \kappa}\hat{B}^{(0)}, \qquad \sum_{j=1}^{J} \hat{C}_j^* = \sum_{j=1}^{J} C_j$$

  Agreeing with the iterative Chetty-Kleven algorithm to `2.842e-13` on `parity.csv` (`10` iterations) while requiring only a single cached QR factorization across all bootstrap replicates.
- **Excess Mass, Elasticities & Notches:**

$$\hat{b} = \frac{\hat{B}^*}{\hat{h}_0}, \qquad \Delta \hat{z}^* = \hat{b} \cdot \delta, \qquad \hat{\varepsilon}_{\text{exact}} = \frac{\ln(1 + \Delta \hat{z}^*/z^*)}{\ln(p_2 / p_1)}, \qquad \hat{\varepsilon}_{\text{linear}} = \frac{\Delta \hat{z}^*/z^*}{(p_2 - p_1)/p_1}$$

  Includes Einav, Finkelstein & Schrimpf (2015) dynamic Part D shadow-price adjustment $p_k^{\text{eff}} = (1 - \beta_{\text{disc}}) p_k^{\text{spot}} + \beta_{\text{disc}} p_k^{\text{EOY}}$, Kleven & Waseem (2013) dominated-region notch solver (both pure lump-sum $p_2 = p_1$ and combined kink+notch $p_2 > p_1$), and parallel residual (with exact finite-sample DOF scaling $\sqrt{J_{\text{in}} / (J_{\text{in}} - q - 1)}$) or multinomial bin bootstrap SEs.

### 4. ACA Risk Adjustment, HCRP & Section 1342 Risk Corridors

- **CMS/HHS-HCC Risk-Adjustment Transfer (45 CFR § 153.320; Pope et al. 2014):**

$$T_i = \left[\frac{PLRS_i \cdot IDF_i \cdot GCF_i}{\sum_{k=1}^{I} s_k \cdot PLRS_k \cdot IDF_k \cdot GCF_k} - \frac{AV_i \cdot ARF_i \cdot IDF_i \cdot GCF_i}{\sum_{k=1}^{I} s_k \cdot AV_k \cdot ARF_k \cdot IDF_k \cdot GCF_k}\right] \bar{P}_s^{\text{adj}}, \qquad \sum_{i=1}^{I} M_i T_i = 0$$

- **Overlays & Equilibrium:** Zero-sum High-Cost Risk Pool (HCRP) reinsurance, 5-zone ACA Section 1342 Risk Corridors (45 CFR § 153.500, unconstrained and budget-neutral prorated modes), Geruso & McGuire (2016) payment-system fit $R^2_{\text{pay}}$ and decile predictive ratios, Layton et al. (2017) selection-reduction metric, and damped fixed-point + Newton multi-plan competitive premium equilibrium solver.

### Key Academic References

- **Einav, L., Finkelstein, A., & Cullen, M. R. (2010).** "Estimating Welfare in Insurance Markets Using Variation in Prices." *The Quarterly Journal of Economics*, 125(3), 877–921.
- **Einav, L., Finkelstein, A., Ryan, S. P., Schrimpf, P., & Cullen, M. R. (2013).** "Selection on Moral Hazard in Health Insurance." *American Economic Review*, 103(1), 178–219.
- **Einav, L., Finkelstein, A., & Schrimpf, P. (2015).** "The Response of Drug Expenditure to Non-Linear Contract Design: Evidence from Medicare Part D." *The Quarterly Journal of Economics*, 130(2), 841–899.
- **Kleven, H. J. (2016).** "Bunching." *Annual Review of Economics*, 8, 435–464.
- **Saez, E. (2010).** "Do Taxpayers Bunch at Kink Points?" *American Economic Journal: Economic Policy*, 2(3), 180–212.
- **Chetty, R., Friedman, J. N., Olsen, T., & Pistaferri, L. (2011).** "Adjustment Costs, Firm Responses, and Micro vs. Macro Labor Supply Elasticities: Evidence from Danish Tax Records." *The Quarterly Journal of Economics*, 126(2), 749–804.
- **Kleven, H. J., & Waseem, M. (2013).** "Using Notches to Uncover Optimization Frictions and Structural Elasticities: Theory and Evidence from Pakistan." *The Quarterly Journal of Economics*, 128(2), 669–723.
- **Pope, G. C., Bachofer, H., Pearlman, A., Kautter, J., Hunter, E., Miller, D., & Keenan, P. (2014).** "Risk Transfer Formula for Individual and Small Group Markets Under the Affordable Care Act." *Medicare & Medicaid Research Review*, 4(3), E1–E23.
- **Geruso, M., & McGuire, T. G. (2016).** "Tradeoffs in the Design of Health Plan Payment Systems: Fit, Power and Balance." *Journal of Health Economics*, 47, 1–19.
- **Mahoney, N., & Weyl, E. G. (2017).** "Imperfect Competition in Selection Markets." *The Review of Economics and Statistics*, 99(4), 637–651.
- **Layton, T. J., Ellis, R. P., McGuire, T. G., & van Kleef, R. C. (2017).** "Measuring Efficiency of Health Plan Payment Systems in Managed Competition Health Insurance Markets." *Journal of Health Economics*, 56, 237–255.

---

## Quick Start

### Build From Source (Zero External Dependencies)

```bash
cargo build --release
```

### Generate Deterministic Benchmark Datasets

`benchmarks/data/` is gitignored; regenerate `parity.csv` ($N = 5{,}000$) and `scale.csv` ($N = 100{,}000$) with master seed `42`:

```bash
python3 benchmarks/generate_data.py
```

### CLI Commands

```bash
# Self-contained synthetic demonstration across all 4 frameworks
./target/release/einavsel demo

# Estimate on CSV (modes: auto | efc | bunching | aca | moral-hazard | all)
./target/release/einavsel estimate \
  --input benchmarks/data/parity.csv \
  --mode all \
  --output out.json \
  --threads 0

# Real CMS ACA Marketplace Service Area PUF (20,000 rows -> 12-plan pool)
./target/release/einavsel estimate \
  --input /path/to/aca_marketplace_puf_real.csv \
  --mode aca \
  --output aca.json

# Full numerical parity suite (EFC 2SLS/OLS, bunching, 102 analytic identities)
./target/release/einavsel parity \
  --input benchmarks/data/parity.csv \
  --output parity.json \
  --threads 0

# Cold + warm multi-run timing benchmark
./target/release/einavsel bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --threads 0 \
  --output bench.json
```

Convenience aliases `efc`, `bunching`, `aca`, and `moral-hazard` map directly to `estimate --mode <mode>`. Run `./target/release/einavsel --help` for all flags (`--kink`, `--bin-width`, `--window-min`, `--window-max`, `--excl-lo`, `--excl-hi`, `--poly-degree`, `--p1`, `--p2`, `--bootstrap-reps`, `--bootstrap-method`, `--demand-spec`, `--cost-spec`, `--admin-load`, `--conduct`, `--seed`, `--quiet`).

### Rust Library API Example

```rust
use einavsel_core::bunching::{
    estimate_bunching_from_spending, BinAlignment, BootstrapMethod, BunchingConfig,
    IntegrationConstraint, KinkSpec, NormalizationMode,
};
use einavsel_core::efc::{estimate_efc, EfcConfig, EfcDataset};
use einavsel_core::linalg::Matrix;
use einavsel_core::Result;

fn run_analysis(
    enrolled: Vec<f64>,
    price: Vec<f64>,
    cost: Vec<Option<f64>>,
    instrument: Vec<f64>,
    spending: &[f64],
) -> Result<()> {
    let n = enrolled.len();
    let dataset = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(n, 1, instrument)?),
        cluster_ids: None,
    };
    let efc_cfg = EfcConfig {
        bootstrap_reps: 200,
        bootstrap_seed: 2026,
        ..EfcConfig::default()
    };
    let res = estimate_efc(&dataset, &efc_cfg)?;
    println!(
        "p_eq={:.4}, welfare_loss={:.4}, optimal_subsidy={:.4}",
        res.p_eq.estimate, res.welfare_loss.estimate, res.optimal_subsidy.estimate
    );

    let bunch_cfg = BunchingConfig {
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
        poly_degree: 7,
        alignment: BinAlignment::CenteredOnKink,
        integration_constraint: IntegrationConstraint::MultiplicativeUpperShift,
        normalization: NormalizationMode::ExcludedWindowAverage,
        bootstrap_method: BootstrapMethod::Residual,
        bootstrap_reps: 500,
        bootstrap_seed: 2026,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: None,
        num_threads: 0,
    };
    let bres = estimate_bunching_from_spending(spending, &bunch_cfg)?;
    println!(
        "b={:.4}, elasticity_exact={:?}, se_b={:?}",
        bres.excess_mass_b, bres.elasticity_exact, bres.se_b
    );
    Ok(())
}
```

For a complete worked Monte Carlo and policy replication across all four frameworks, run `cargo run --release --example phd_replication`.

---

## Foreign-Language Wrappers (Python, R & Stata)

Call the compiled zero-dependency Rust binary (`einavsel`, crate `einavsel-cli`) directly from Python, R, or Stata with no extra Rust crates, no PyO3/extendr/C-FFI build toolchains, and no third-party JSON packages.

Build the binary once (`cargo build --release`). Each wrapper auto-discovers `einavsel` from an explicit `bin_path`/`bin(...)` argument, `EINAVSEL_BIN`, `CARGO_TARGET_DIR`, repo-local `target/{release,debug}/`, or `PATH`.

### Python (`wrappers/python/einavsel_py.py`)

Marshals NumPy arrays, pandas/polars DataFrames, column dicts, or CSV paths to temporary RFC-4180 CSVs and returns an `EinavselResult` with `numpy.ndarray` vector/column fields (`demand_params`, `ac_params`, `poly_coeffs`, `plan_arrays`).

```python
import sys
sys.path.insert(0, "wrappers/python")
import einavsel_py as es

# EFC (2010) 2SLS + bootstrap SEs directly from NumPy arrays or a CSV/DataFrame
efc = es.estimate_efc(enrolled, price, cost, instrument=z, bootstrap_reps=200, seed=2026)
print(efc.p_eq, efc.welfare_loss, efc.optimal_subsidy, efc.demand_params)  # np.ndarray

# Medicare Part D kink bunching (individual spending or pre-binned)
bunch = es.estimate_bunching(spending, kink=2500.0, bin_width=50.0, bootstrap_reps=500)
print(bunch.excess_mass_b, bunch.elasticity_exact, bunch.poly_coeffs)    # np.ndarray

# CMS/HHS-HCC ACA Risk Adjustment + Section 1342 Risk Corridors
aca = es.simulate_aca(plans_df)
print(aca.state_avg_premium, aca.plan_arrays["ra_transfer_pmpm"])        # np.ndarray
```

Run the bundled doctests or self-contained example:

```bash
python3 -m doctest -v wrappers/python/einavsel_py.py
python3 wrappers/python/einavsel_py.py
```

### R (`wrappers/r/einavsel.R`)

Uses `data.table::fwrite(..., na = "")` for high-speed CSV marshaling and a built-in pure-base-R RFC-8259 JSON parser (zero external JSON packages), returning a tidy S3 `einavsel_result` list with `data.frame` tables (`efc$summary`, `bunch$summary`, `aca$plan_transfers`, `mh$regimes`).

```r
source("wrappers/r/einavsel.R")

efc <- einavsel_efc(df, bootstrap_reps = 200L, seed = 2026L)
efc$summary            # tidy data.frame of estimates, delta SEs & bootstrap SEs

bunch <- einavsel_bunching(df$spending, kink = 2500, bin_width = 50, bootstrap_reps = 500L)
bunch$summary          # excess_mass_b, delta_z, static & dynamic elasticities

aca <- einavsel_aca(plans_df)
aca$plan_transfers     # tidy per-plan data.frame (RA, HCRP, Risk Corridors, margins)
```

Run the standalone R example with `Rscript wrappers/r/einavsel.R`.

### Stata (`wrappers/stata/einavsel.ado`)

Exports the active sample (`if`/`in`) to a temporary full-precision CSV via `export delimited`, runs `einavsel` via `shell`, parses JSON in built-in Mata (zero SSC packages), displays a standard Stata estimation table (`ereturn display`), and stores all scalars/matrices in both `e()` and `r()`.

```stata
adopath ++ wrappers/stata

* 1. EFC (2010) 2SLS with optional controls and clustered SEs
einavsel enrolled price cost if !missing(price), iv(instrument) controls(x1 x2) cluster(firm_id) reps(200) seed(2026)
di e(p_eq) _skip(4) e(welfare_loss) _skip(4) r(optimal_subsidy) _skip(4) _b[welfare_loss]

* 2. Saez / Chetty / Kleven / EFS (2015) kink bunching
einavsel spending, mode(bunching) kink(2500) binwidth(50) reps(500) seed(2026)
di e(excess_mass_b) _skip(4) e(elasticity_exact) _skip(4) r(se_b)

* 3. CMS/HHS-HCC ACA Risk Adjustment & Risk Corridors (plan table in memory)
einavsel, mode(aca)
matrix list e(plan_transfers)
```

---

## Numerical Parity & Verification

Target tolerance: **`1e-9`** on EFC welfare loss, equilibrium price, optimal subsidy, excess bunching mass $\hat{b}$, and exact-stream bootstrap SEs.

### Cross-Engine Deterministic Parity (`benchmarks/results.json`)

| Dataset & Metric | Rust Reference | vs. Python `abs_diff` | vs. R `4.6.2` `abs_diff` | vs. StataNow `19.5 SE` `abs_diff` |
|---|---:|---:|---:|---:|
| `parity.efc_2sls.welfare_loss` | `7.5693233723976405` | `6.395e-14` | `1.705e-13` | `1.044e-12` |
| `parity.efc_2sls.p_eq` | `661.869260419805` | `1.251e-12` | `1.705e-12` | `4.547e-13` |
| `parity.efc_2sls.optimal_subsidy` | `129.9462348023207` | `7.390e-13` | `1.705e-12` | `8.583e-12` |
| `parity.bunching.excess_mass_b` | `6.418550817596241` | `7.105e-15` | `7.105e-15` | `9.770e-15` |
| `parity.bunching.elasticity_exact` | `0.08712075702534096` | `1.388e-16` | `1.388e-16` | `0.000e+00` |
| `scale.efc_2sls.welfare_loss` ($N = 100{,}000$) | `6.860771296957218` | `2.110e-12` | `2.096e-12` | `3.491e-11` |
| `scale.efc_2sls.p_eq` ($N = 100{,}000$) | `664.1762596682836` | `5.798e-12` | `2.274e-12` | `5.224e-10` |
| `scale.bunching.excess_mass_b` ($N = 100{,}000$) | `6.914169244669805` | `8.882e-16` | `6.217e-15` | `2.220e-14` |
| Analytic identities (`102` scalars max) | — | `8.382e-09` | `8.382e-09` | `8.382e-09` |

Additional checks from [`benchmarks/results.json`](benchmarks/results.json) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json):

- **StataNow native command checks (`stata_builtin_checks`):** `ivregress_vs_mata_max_diff = 6.461e-09`, `regress_ols_vs_mata_max_diff = 1.478e-12`, `regress_bunching_vs_mata_max_diff = 1.776e-15`.
- **Real CMS ACA Service Area PUF ($20{,}000$ rows):** `state_avg_premium = 410.3978916907813`, `adjusted_premium_base = 352.9421868540719`, and `hcrp_charge_rate = 0.004968172429684135` agree with `0.000e+00` diff across Rust, Python, R `4.6.2`, and StataNow `19.5 SE`. Risk-adjustment zero-sum residual is `4.031e-08` (Rust & Python) vs. `-1.190e-09` (R `4.6.2` & StataNow `19.5 SE`).
- **Exact-stream bootstrap SE parity** ([`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), **`287 / 287`** checks passing within `1e-9` relative/absolute gate, overall `max_abs_diff = 2.533e-07` on `first_stage_f` $\approx 9.2 \times 10^6$, overall `max_rel_diff = 2.910e-11`):
  - `parity.efc_2sls_boot_exact_stream.welfare_loss_boot_se`: `1.102259009897037` (Rust) vs. `1.1022590098970262` (Python, `abs_diff = 1.088e-14`, `rel_diff = 9.871e-15`).
  - `parity.bunching_boot_exact_stream.se_b`: `1.2940537546388624` (Rust) vs. `1.2940537546388635` (Python, `abs_diff = 1.110e-15`, `rel_diff = 8.579e-16`).
- **Independent native PRNG stream bootstrap SEs** (expected $O(1/\sqrt{2B})$ Monte Carlo variation across Xoshiro256\*\*, PCG64, Mersenne-Twister, and MT64):
  - `parity.csv` bunching `se_b` ($B = 500$): `1.2941` (Rust), `1.1877` (Python), `1.3012` (R `4.6.2`), `1.2586` (StataNow `19.5 SE`).
  - `scale.csv` bunching `se_b` ($B = 500$): `1.2228` (Rust), `1.1842` (Python), `1.2829` (R `4.6.2`), `1.2035` (StataNow `19.5 SE`).

### Run Local Verification

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` enforces four sequential gates:
1. Zero `.github/workflows/` files exist (CI is 100% local).
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` (63 tests: 5 CLI, 17 core verification, 41 integration including adversarial Stage 7 regressions).

See [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) for the full numerical/econometric audit log and [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) for dataset provenance.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where margins narrow:** Speedups are largest against interpreted/scripted econometrics stacks — **`84.79×–92.74×`** vs. StataNow `19.5 SE` and **`32.24×–36.56×`** vs. R `4.6.2` at $N = 100{,}000$, and **`17.37×`** vs. Python on `parity.csv` ($N = 5{,}000$). Against vectorized NumPy at $N = 100{,}000$, the margin is **`8.93×–10.14×`** (`m4`) / **`12.94×–16.59×`** (`b3` companion) because NumPy dispatches dense matrix kernels to C/BLAS; Rust still leads via zero-allocation cached QR reuse, parallel bootstrap loops, and **`5.33×` lower peak RSS** (`67.53 MB` vs. `360.23 MB` on `b3`).
- **CSV-bound workloads:** On the 20,000-row real CMS ACA Service Area PUF (`real_aca_puf`), Rust (`9.86 ms` on `b3`, including `5.60 ms` CSV I/O) is roughly **`2.0×–2.9×`** faster than Python/R (`19.97–28.23 ms`) and **`12.9×`** faster than StataNow `19.5 SE` (`127.00 ms`), bounded largely by sequential CSV parsing.
- **Single-core vs. multi-core scaling:** Bootstrap/permutation replicates, structural MLE log-likelihood sums, and ACA equilibrium iterations parallelize cleanly across `std::thread::scope`. At $N = 100{,}000$, measured multi-thread scaling across hosts is **`2.40×–3.83×`** E2E (**`2.57×–4.42×`** compute) going from 1 thread (`55.08–98.87 ms` E2E) to 10–18 threads (`14.37–41.13 ms` E2E), because CSV parsing, histogram binning, and single-pass QR remain single-threaded.
- **Real CMS ACA file scope:** `aca_marketplace_puf_real.csv` is CMS's Service Area PUF (county/issuer footprint records, without individual enrollee premiums, claims, or HHS-HCC PLRS scores). `estimate --mode aca` constructs a deterministic 12-plan state-issuer pool weighted by real county/service-area footprints; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
- **Structural MLE cost:** Bivariate Gauss-Hermite MLE in `moral_hazard` scales as $O\big(\frac{N}{T} M^2 J S M_\lambda\big)$ per BFGS likelihood evaluation and is substantially heavier than the closed-form EFC/bunching benchmarks.
- **Guarded edge cases:** `einavsel-core` returns explicit `EinavselError` values (never silent NaNs or zeros) on upward-sloping demand ($\hat{\beta}_D \ge 0$), rank-deficient instruments, zero/full enrollment, non-positive counterfactual density $\hat{h}_0 \le 0$, fixed-point singularity ($S_{\text{high}} + \kappa \le 0$), and extreme non-convex holes where $1 + \Delta \hat{z}^*/z^* \le 0$.
- **Benchmark JSON quirks:** `engines.rust_b3` is `null` in `benchmarks/results.json` (companion `b3` runs reside in [`benchmarks/rust_scale.json`](benchmarks/rust_scale.json) and [`benchmarks/rust_real_aca.json`](benchmarks/rust_real_aca.json)). In `engines.python_m4`, `peak_rss_mb` reads `387232.0` because macOS `ru_maxrss` reports bytes rather than KiB (`378.16 MiB` when divided by $1024$).

---

## Repository Structure

```text
einavsel-rs/
├── Cargo.toml                  # Workspace manifest (opt-level=3, fat LTO, codegen-units=1)
├── Cargo.lock                  # Only einavsel-core and einavsel-cli
├── crates/
│   ├── einavsel-core/          # Zero-dependency library (#![forbid(unsafe_code)])
│   │   ├── src/
│   │   │   ├── aca.rs          # CMS/HHS-HCC RA, HCRP, Section 1342 RC, equilibrium solver
│   │   │   ├── bunching.rs     # Saez/Chetty/Kleven/EFS kink & notch bunching estimator
│   │   │   ├── efc.rs          # EFC (2010) OLS/2SLS, welfare loss, Mahoney-Weyl (2017)
│   │   │   ├── moral_hazard.rs # EFRSC (2013) piecewise-linear utility, MLE, decomposition
│   │   │   ├── linalg.rs       # Householder QR, row-scaled LU, Cholesky
│   │   │   ├── stats.rs        # Golub-Welsch GH, normal/t/F/chi2 CDFs, Welford, Neumaier
│   │   │   ├── optim.rs        # Brent root/min, BFGS (strong Wolfe), adaptive G7-K15 quad
│   │   │   ├── rng.rs          # SplitMix64 + Xoshiro256** parallel deterministic streams
│   │   │   ├── io.rs           # Zero-dependency RFC-4180 CSV & JSON parser/writer
│   │   │   └── error.rs        # EinavselError & Result<T>
│   │   └── tests/              # core_verification.rs & integration_tests.rs
│   └── einavsel-cli/           # Zero-dependency CLI binary (`einavsel`)
│       ├── src/main.rs
│       └── tests/cli_tests.rs
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical derivations & edge cases
│   ├── PHD_GUIDE.md            # Practitioner guide, identification assumptions & diagnostics
│   ├── AUDIT_REPORT.md         # Stage 7 adversarial numerical & fairness audit
│   └── DATA_PROVENANCE.md      # $REAL_DATA_DIR & synthetic DGP documentation
├── examples/
│   └── phd_replication.rs      # Worked Monte Carlo & policy replication across all 4 frameworks
├── wrappers/
│   ├── python/einavsel_py.py   # Zero-extra-crate Python + NumPy wrapper & doctests
│   ├── r/einavsel.R            # R wrapper (`data.table::fwrite` + base-R JSON parser)
│   └── stata/einavsel.ado      # Stata `.ado` + Mata JSON parser posting `e()` & `r()`
├── benchmarks/                 # Python, R 4.6.2, StataNow 19.5 SE harnesses & results.json
└── scripts/verify.sh           # Local 4-gate CI verification script
```

## License

MIT License — see [`LICENSE`](LICENSE).
