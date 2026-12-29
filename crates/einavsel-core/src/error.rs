//! Unified error types for `einavsel-core`.
//!
//! Every fallible function in `einavsel-core` returns [`Result<T>`] rather than panicking.

use std::fmt;
use std::io;

/// Convenient result alias using [`EinavselError`].
pub type Result<T> = std::result::Result<T, EinavselError>;

/// Error type covering validation, linear algebra, numerical convergence, I/O, and
/// model specification failures across all `einavsel-core` estimators.
#[derive(Debug)]
pub enum EinavselError {
    /// An input argument or configuration parameter violated domain constraints.
    InvalidParameter {
        /// Parameter or field name.
        name: String,
        /// Human-readable reason the value is invalid.
        message: String,
    },
    /// Input vectors or matrices had incompatible shapes.
    DimensionMismatch {
        /// Description of expected dimensions.
        expected: String,
        /// Description of observed dimensions.
        found: String,
    },
    /// Sample size, enrolled count, or bin count was too small for identification or DOF.
    InsufficientData {
        /// Context where insufficient data occurred.
        context: String,
        /// Minimum required observation count.
        required: usize,
        /// Actual observation count supplied.
        found: usize,
    },
    /// Non-finite (`NaN` or `±inf`) floating-point value encountered in input or intermediate state.
    NonFiniteValue {
        /// Location or variable name.
        context: String,
    },
    /// Matrix is singular, rank-deficient, or not positive definite.
    SingularMatrix {
        /// Operation or factorization where singularity occurred.
        context: String,
        /// Pivot index or rank diagnostic.
        detail: String,
    },
    /// Numerical failure (division by zero, domain error in `ln`/`sqrt`, invalid counterfactual height).
    NumericalError {
        /// Operation or estimator stage.
        context: String,
        /// Detailed explanation of the numerical fault.
        message: String,
    },
    /// Iterative root-finder, optimizer, fixed-point solver, or integration constraint failed to converge.
    ConvergenceFailure {
        /// Solver name.
        solver: String,
        /// Iterations performed before termination.
        iterations: usize,
        /// Final residual or gradient norm.
        residual: f64,
    },
    /// Estimated parameters violate required economic regularity (e.g., non-negative demand slope).
    InvalidModelState {
        /// Estimator or equilibrium model name.
        model: String,
        /// Economic regularity violation description.
        message: String,
    },
    /// CSV, JSON, or tabular parsing failure.
    ParseError {
        /// 1-indexed line or record identifier (0 if not line-scoped).
        line: usize,
        /// Column name or field description.
        field: String,
        /// Detailed parse failure message.
        message: String,
    },
    /// Underlying filesystem or stream I/O error.
    Io(io::Error),
    /// Placeholder error for scaffolded Stage 1 entry points awaiting Stage 2 implementation.
    NotImplemented {
        /// Fully qualified module and function identifier.
        feature: &'static str,
    },
}

impl EinavselError {
    /// Construct an [`EinavselError::InvalidParameter`] error.
    pub fn invalid_param(name: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name: name.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EinavselError::DimensionMismatch`] error.
    pub fn dim_mismatch(expected: impl Into<String>, found: impl Into<String>) -> Self {
        Self::DimensionMismatch {
            expected: expected.into(),
            found: found.into(),
        }
    }

    /// Construct an [`EinavselError::InsufficientData`] error.
    pub fn insufficient_data(context: impl Into<String>, required: usize, found: usize) -> Self {
        Self::InsufficientData {
            context: context.into(),
            required,
            found,
        }
    }

    /// Construct an [`EinavselError::NonFiniteValue`] error.
    pub fn non_finite(context: impl Into<String>) -> Self {
        Self::NonFiniteValue {
            context: context.into(),
        }
    }

    /// Construct an [`EinavselError::SingularMatrix`] error.
    pub fn singular(context: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::SingularMatrix {
            context: context.into(),
            detail: detail.into(),
        }
    }

    /// Construct an [`EinavselError::NumericalError`] error.
    pub fn numerical(context: impl Into<String>, message: impl Into<String>) -> Self {
        Self::NumericalError {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EinavselError::InvalidModelState`] error.
    pub fn invalid_model(model: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidModelState {
            model: model.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for EinavselError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, message } => {
                write!(f, "invalid parameter `{name}`: {message}")
            }
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Self::InsufficientData {
                context,
                required,
                found,
            } => write!(
                f,
                "insufficient data in {context}: required at least {required}, found {found}"
            ),
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::SingularMatrix { context, detail } => {
                write!(f, "singular or non-SPD matrix in {context}: {detail}")
            }
            Self::NumericalError { context, message } => {
                write!(f, "numerical error in {context}: {message}")
            }
            Self::ConvergenceFailure {
                solver,
                iterations,
                residual,
            } => write!(
                f,
                "convergence failure in {solver} after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::InvalidModelState { model, message } => {
                write!(f, "invalid model state in {model}: {message}")
            }
            Self::ParseError {
                line,
                field,
                message,
            } => write!(f, "parse error at line {line} field `{field}`: {message}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { feature } => {
                write!(f, "feature `{feature}` is scaffolded and not yet implemented")
            }
        }
    }
}

impl std::error::Error for EinavselError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for EinavselError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
