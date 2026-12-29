//! # `einavsel-core`
//!
//! Pure base Rust library (zero external dependencies) for empirical health economics and
//! selection market welfare analysis:
//!
//! - [`efc`]: Einav, Finkelstein & Cullen (2010, QJE) demand $D(p)$, average cost $AC(p)$,
//!   marginal cost $MC(p)$ estimation (OLS and 2SLS/IV), adverse vs. advantageous selection
//!   diagnostics, deadweight welfare loss, optimal subsidy, Mahoney & Weyl (2017) imperfect
//!   competition, and stacked delta-method / parallel bootstrap standard errors.
//! - [`moral_hazard`]: Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, AER) structural
//!   selection-on-moral-hazard model over exact piecewise-linear insurance contracts, CARA
//!   risk aversion, bivariate Gauss-Hermite quadrature MLE/SMLE, and counterfactual welfare
//!   decomposition.
//! - [`bunching`]: Saez (2010), Chetty et al. (2011), Kleven (2016), and Einav, Finkelstein
//!   & Schrimpf (2015, QJE) polynomial counterfactual bunching estimator for Medicare Part D
//!   donut-hole and deductible kinks, exact integration-constraint fixed point, static and
//!   dynamic elasticities, and parallel deterministic bootstrap standard errors.
//! - [`aca`]: CMS/HHS-HCC ACA state-market zero-sum Risk Adjustment (45 CFR § 153.320),
//!   High-Cost Risk Pool (HCRP), ACA Section 1342 Risk Corridors (45 CFR § 153.500),
//!   Geruso & McGuire (2016) payment-system fit metrics, and multi-plan competitive
//!   equilibrium simulation.
//! - [`linalg`], [`stats`], [`optim`], [`rng`], [`io`]: Zero-dependency IEEE-754 numerical
//!   linear algebra, statistical primitives, optimization/quadrature, deterministic parallel
//!   PRNG streams, and RFC-4180 CSV / JSON I/O utilities.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod aca;
pub mod bunching;
pub mod efc;
pub mod error;
pub mod io;
pub mod linalg;
pub mod moral_hazard;
pub mod optim;
pub mod rng;
pub mod stats;

pub use error::{EinavselError, Result};
