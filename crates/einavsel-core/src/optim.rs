//! Zero-dependency numerical optimization, root finding, differentiation, and quadrature.
//!
//! Includes Brent's bracketed 1D root finder and minimizer, multi-dimensional BFGS with
//! strong Wolfe line search, damped Newton-Raphson nonlinear system solver, central-difference
//! gradients and Hessians, and adaptive 15-point Gauss-Kronrod quadrature (G7-K15).

use crate::error::{EinavselError, Result};
use crate::linalg::{dot_unrolled4_raw, lu_solve_in_place_no_alloc, sum_sq_unrolled4_raw, Matrix};

/// Configuration for the BFGS quasi-Newton minimizer.
#[derive(Debug, Clone, Copy)]
pub struct BfgsConfig {
    /// Maximum outer quasi-Newton iterations.
    pub max_iter: usize,
    /// Infinity-norm gradient convergence tolerance $\|\nabla f(x)\|_\infty \le \text{grad\_tol}$.
    pub grad_tol: f64,
    /// Relative objective change tolerance.
    pub f_rel_tol: f64,
    /// Armijo sufficient-decrease constant $c_1 \in (0, 1)$ (default `1e-4`).
    pub wolfe_c1: f64,
    /// Strong Wolfe curvature constant $c_2 \in (c_1, 1)$ (default `0.9`).
    pub wolfe_c2: f64,
    /// Maximum line-search function evaluations per iteration.
    pub max_line_search_evals: usize,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            max_iter: 250,
            grad_tol: 1e-8,
            f_rel_tol: 1e-12,
            wolfe_c1: 1e-4,
            wolfe_c2: 0.9,
            max_line_search_evals: 40,
        }
    }
}

/// Output of a multi-dimensional BFGS minimization run.
#[derive(Debug, Clone)]
pub struct BfgsResult {
    /// Minimizing parameter vector $x^*$.
    pub x: Vec<f64>,
    /// Objective value $f(x^*)$.
    pub f_val: f64,
    /// Gradient vector $\nabla f(x^*)$.
    pub grad: Vec<f64>,
    /// Number of outer iterations completed.
    pub iterations: usize,
    /// Total objective evaluations performed.
    pub func_evals: usize,
    /// Whether the convergence criteria were satisfied.
    pub converged: bool,
}

/// Bracketed 1D Brent root finder solving $f(x) = 0$ on $[a, b]$ with $f(a) f(b) \le 0$.
pub fn brent_root<F>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: Fn(f64) -> Result<f64>,
{
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(EinavselError::invalid_param(
            "brent_root",
            "bracket endpoints and positive tolerance must be finite and max_iter >= 1",
        ));
    }

    let mut xa = a;
    let mut xb = b;
    let mut fa = f(xa)?;
    let mut fb = f(xb)?;
    if !fa.is_finite() || !fb.is_finite() {
        return Err(EinavselError::non_finite("optim::brent_root"));
    }
    if fa == 0.0 {
        return Ok(xa);
    }
    if fb == 0.0 {
        return Ok(xb);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(EinavselError::invalid_param(
            "brent_root",
            format!("root is not bracketed: f({xa})={fa:.3e}, f({xb})={fb:.3e}"),
        ));
    }

    let mut xc = xb;
    let mut fc = fb;
    let mut d = xb - xa;
    let mut e = d;

    for _iter in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            xc = xa;
            fc = fa;
            d = xb - xa;
            e = d;
        }
        if fc.abs() < fb.abs() {
            xa = xb;
            xb = xc;
            xc = xa;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * xb.abs() + 0.5 * tol;
        let xm = 0.5 * (xc - xb);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(xb);
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if xa == xc {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r0) - (xb - xa) * (r0 - 1.0)),
                    (q0 - 1.0) * (r0 - 1.0) * (s - 1.0),
                )
            };
            let (p_adj, q_adj) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q_adj - (tol1 * q_adj).abs();
            let min2 = (e * q_adj).abs();
            if 2.0 * p_adj < min1.min(min2) {
                e = d;
                d = p_adj / q_adj;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        xa = xb;
        fa = fb;
        if d.abs() > tol1 {
            xb += d;
        } else {
            xb += tol1.copysign(xm);
        }
        fb = f(xb)?;
        if !fb.is_finite() {
            return Err(EinavselError::non_finite("optim::brent_root::iter"));
        }
    }

    Err(EinavselError::ConvergenceFailure {
        solver: String::from("optim::brent_root"),
        iterations: max_iter,
        residual: fb.abs(),
    })
}

/// 1D Brent golden-section / parabolic minimizer of $f(x)$ on $[a, b]$.
pub fn brent_minimize<F>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> Result<(f64, f64)>
where
    F: Fn(f64) -> Result<f64>,
{
    if !a.is_finite() || !b.is_finite() || a >= b || !tol.is_finite() || tol <= 0.0 || max_iter == 0
    {
        return Err(EinavselError::invalid_param(
            "brent_minimize",
            "require finite a < b, tol > 0, and max_iter >= 1",
        ));
    }

    const CGOLD: f64 = 0.381_966_011_250_105_1; // (3 - sqrt(5)) / 2
    let mut xa = a;
    let mut xb = b;
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x)?;
    if !fx.is_finite() {
        return Err(EinavselError::non_finite("optim::brent_minimize"));
    }
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _iter in 0..max_iter {
        let xm = 0.5 * (xa + xb);
        let tol1 = tol * x.abs() + tol.min(1e-12);
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (xb - xa) {
            return Ok((x, fx));
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (xa - x) && p < q * (xb - x) {
                d = p / q;
                let u_try = x + d;
                if (u_try - xa) < tol2 || (xb - u_try) < tol2 {
                    d = tol1.copysign(xm - x);
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { xa - x } else { xb - x };
            d = CGOLD * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = f(u)?;
        if !fu.is_finite() {
            return Err(EinavselError::non_finite("optim::brent_minimize::iter"));
        }

        if fu <= fx {
            if u >= x {
                xa = x;
            } else {
                xb = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                xa = u;
            } else {
                xb = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    Ok((x, fx))
}

/// Adaptive 15-point Gauss-Kronrod quadrature (G7-K15) of $\int_a^b f(x)\,dx$.
pub fn quad_gk15<F>(
    f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_depth: usize,
) -> Result<f64>
where
    F: Fn(f64) -> Result<f64>,
{
    if !a.is_finite() || !b.is_finite() || abs_tol < 0.0 || rel_tol < 0.0 {
        return Err(EinavselError::invalid_param(
            "quad_gk15",
            "integration limits must be finite and tolerances non-negative",
        ));
    }
    if a == b {
        return Ok(0.0);
    }
    if a > b {
        return Ok(-quad_gk15(f, b, a, abs_tol, rel_tol, max_depth)?);
    }
    gk15_recursive(&f, a, b, abs_tol, rel_tol, max_depth)
}

fn gk15_panel<F>(f: &F, a: f64, b: f64) -> Result<(f64, f64)>
where
    F: Fn(f64) -> Result<f64>,
{
    // Exact QUADPACK G7-K15 nodes and weights on [-1, 1] (symmetric positive half).
    const XGK: [f64; 8] = [
        0.991_455_371_120_812_6,
        0.949_107_912_342_758_5,
        0.864_864_423_359_769_1,
        0.741_531_185_599_394_5,
        0.586_087_235_467_691_1,
        0.405_845_151_377_397_2,
        0.207_784_955_007_898_5,
        0.0,
    ];
    const WGK: [f64; 8] = [
        0.022_935_322_010_529_224,
        0.063_092_092_629_978_56,
        0.104_790_010_322_250_18,
        0.140_653_259_715_525_92,
        0.169_004_726_639_267_9,
        0.190_350_578_064_785_42,
        0.204_432_940_075_298_9,
        0.209_482_141_084_727_82,
    ];
    #[allow(clippy::excessive_precision)]
    const WG: [f64; 4] = [
        0.129_484_966_168_869_7,
        0.279_705_391_489_276_64,
        0.381_830_050_505_118_94,
        0.417_959_183_673_469_4,
    ];

    let center = 0.5 * (a + b);
    let half_len = 0.5 * (b - a);
    let fc = f(center)?;
    if !fc.is_finite() {
        return Err(EinavselError::non_finite("optim::quad_gk15"));
    }

    let mut res_k = WGK[7] * fc;
    let mut res_g = WG[3] * fc;

    for j in 0..7 {
        let abscissa = half_len * XGK[j];
        let f1 = f(center - abscissa)?;
        let f2 = f(center + abscissa)?;
        if !f1.is_finite() || !f2.is_finite() {
            return Err(EinavselError::non_finite("optim::quad_gk15"));
        }
        let fsum = f1 + f2;
        res_k += WGK[j] * fsum;
        if j % 2 == 1 {
            res_g += WG[j / 2] * fsum;
        }
    }

    let val_k = res_k * half_len;
    let val_g = res_g * half_len;
    Ok((val_k, (val_k - val_g).abs()))
}

fn gk15_recursive<F>(f: &F, a: f64, b: f64, abs_tol: f64, rel_tol: f64, depth: usize) -> Result<f64>
where
    F: Fn(f64) -> Result<f64>,
{
    let (val, err) = gk15_panel(f, a, b)?;
    let tol = abs_tol.max(rel_tol * val.abs());
    if err <= tol || depth == 0 || (b - a).abs() <= 1e-14 * (1.0 + a.abs() + b.abs()) {
        return Ok(val);
    }
    let mid = 0.5 * (a + b);
    let left = gk15_recursive(f, a, mid, 0.5 * abs_tol, rel_tol, depth - 1)?;
    let right = gk15_recursive(f, mid, b, 0.5 * abs_tol, rel_tol, depth - 1)?;
    Ok(left + right)
}

/// Reusable workspace buffers for BFGS + strong Wolfe line search (zero per-iteration allocations).
struct BfgsWorkspace {
    p: Vec<f64>,
    s: Vec<f64>,
    y: Vec<f64>,
    hy: Vec<f64>,
    x_new: Vec<f64>,
    grad_new: Vec<f64>,
    xt: Vec<f64>,
    best_x: Vec<f64>,
    best_g: Vec<f64>,
}

impl BfgsWorkspace {
    fn new(n: usize) -> Self {
        Self {
            p: vec![0.0; n],
            s: vec![0.0; n],
            y: vec![0.0; n],
            hy: vec![0.0; n],
            x_new: vec![0.0; n],
            grad_new: vec![0.0; n],
            xt: vec![0.0; n],
            best_x: vec![0.0; n],
            best_g: vec![0.0; n],
        }
    }
}

/// Zero-allocation BFGS minimizer writing gradients into a preallocated `&mut [f64]` slice.
pub fn bfgs_minimize_into<F>(
    mut objective_and_grad: F,
    x0: &[f64],
    config: &BfgsConfig,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64>,
{
    let n = x0.len();
    if n == 0 {
        return Err(EinavselError::invalid_param(
            "x0",
            "initial parameter vector must be non-empty",
        ));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("optim::bfgs_minimize::x0"));
    }
    if config.max_iter == 0
        || config.max_line_search_evals == 0
        || !config.grad_tol.is_finite()
        || config.grad_tol <= 0.0
        || !config.f_rel_tol.is_finite()
        || config.f_rel_tol < 0.0
        || !config.wolfe_c1.is_finite()
        || !config.wolfe_c2.is_finite()
        || !(0.0 < config.wolfe_c1 && config.wolfe_c1 < config.wolfe_c2 && config.wolfe_c2 < 1.0)
    {
        return Err(EinavselError::invalid_param(
                "BfgsConfig",
                "require max_iter >= 1, max_line_search_evals >= 1, grad_tol > 0, f_rel_tol >= 0, and 0 < wolfe_c1 < wolfe_c2 < 1",
            ));
    }

    let mut x = x0.to_vec();
    let mut grad = vec![0.0_f64; n];
    let mut f_val = objective_and_grad(&x, &mut grad)?;
    if !f_val.is_finite() || grad.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("optim::bfgs_minimize::init"));
    }
    let mut func_evals = 1usize;

    let mut h_inv = vec![0.0; n * n];
    for i in 0..n {
        h_inv[i * n + i] = 1.0;
    }

    let grad_inf_norm = |g: &[f64]| g.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    if grad_inf_norm(&grad) <= config.grad_tol {
        return Ok(BfgsResult {
            x,
            f_val,
            grad,
            iterations: 0,
            func_evals,
            converged: true,
        });
    }

    let mut ws = BfgsWorkspace::new(n);
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 1..=config.max_iter {
        iterations = iter;

        for i in 0..n {
            ws.p[i] = -dot_unrolled4_raw(&h_inv[i * n..(i + 1) * n], &grad);
        }

        let mut reset_to_sd = false;
        let mut dir_deriv = dot_unrolled4_raw(&grad, &ws.p);
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            h_inv.fill(0.0);
            for i in 0..n {
                h_inv[i * n + i] = 1.0;
                ws.p[i] = -grad[i];
            }
            reset_to_sd = true;
            dir_deriv = dot_unrolled4_raw(&grad, &ws.p);
            if dir_deriv >= 0.0 {
                break;
            }
        }

        let (mut alpha, mut f_new, evals) = strong_wolfe_line_search_into(
            &mut objective_and_grad,
            &x,
            f_val,
            &grad,
            dir_deriv,
            config.wolfe_c1,
            config.wolfe_c2,
            config.max_line_search_evals,
            &mut ws,
        )?;
        func_evals += evals;

        if alpha == 0.0 && !reset_to_sd {
            h_inv.fill(0.0);
            for i in 0..n {
                h_inv[i * n + i] = 1.0;
                ws.p[i] = -grad[i];
            }
            let sd_deriv = dot_unrolled4_raw(&grad, &ws.p);
            if sd_deriv < 0.0 && sd_deriv.is_finite() {
                let (a2, f2, e2) = strong_wolfe_line_search_into(
                    &mut objective_and_grad,
                    &x,
                    f_val,
                    &grad,
                    sd_deriv,
                    config.wolfe_c1,
                    config.wolfe_c2,
                    config.max_line_search_evals,
                    &mut ws,
                )?;
                alpha = a2;
                f_new = f2;
                func_evals += e2;
            }
        }

        for i in 0..n {
            ws.s[i] = ws.x_new[i] - x[i];
            ws.y[i] = ws.grad_new[i] - grad[i];
        }

        let f_change = (f_val - f_new).abs();
        let f_scale = 1.0 + f_val.abs();

        x.copy_from_slice(&ws.x_new);
        f_val = f_new;
        grad.copy_from_slice(&ws.grad_new);

        if grad_inf_norm(&grad) <= config.grad_tol {
            converged = true;
            break;
        }
        if alpha == 0.0
            || (f_change <= config.f_rel_tol * f_scale
                && grad_inf_norm(&grad) <= 10.0 * config.grad_tol)
        {
            converged = grad_inf_norm(&grad) <= 10.0 * config.grad_tol;
            break;
        }

        let sy = dot_unrolled4_raw(&ws.s, &ws.y);
        let s_norm = sum_sq_unrolled4_raw(&ws.s).sqrt();
        let yy = sum_sq_unrolled4_raw(&ws.y);
        let y_norm = yy.sqrt();
        if sy > 1e-12 * s_norm * y_norm {
            let rho = 1.0 / sy;
            if iter == 1 && yy > 0.0 {
                let gamma = sy / yy;
                h_inv.fill(0.0);
                for i in 0..n {
                    h_inv[i * n + i] = gamma;
                }
            }

            for i in 0..n {
                ws.hy[i] = dot_unrolled4_raw(&h_inv[i * n..(i + 1) * n], &ws.y);
            }
            let yhy = dot_unrolled4_raw(&ws.y, &ws.hy);
            let factor = rho * (1.0 + rho * yhy);

            for i in 0..n {
                let si = ws.s[i];
                let hyi = ws.hy[i];
                for j in i..n {
                    let updated = h_inv[i * n + j] - rho * (si * ws.hy[j] + hyi * ws.s[j])
                        + factor * si * ws.s[j];
                    h_inv[i * n + j] = updated;
                    h_inv[j * n + i] = updated;
                }
            }
        }
    }

    Ok(BfgsResult {
        x,
        f_val,
        grad,
        iterations,
        func_evals,
        converged,
    })
}

/// Multi-dimensional BFGS minimizer with strong Wolfe line search (Nocedal & Wright).
pub fn bfgs_minimize<F>(
    objective_and_grad: F,
    x0: &[f64],
    config: &BfgsConfig,
) -> Result<BfgsResult>
where
    F: Fn(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    bfgs_minimize_into(
        |x, g_out| {
            let (f, g) = objective_and_grad(x)?;
            if g.len() != g_out.len() {
                return Err(EinavselError::dim_mismatch(
                    format!("gradient length {}", g_out.len()),
                    format!("gradient length {}", g.len()),
                ));
            }
            g_out.copy_from_slice(&g);
            Ok(f)
        },
        x0,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
fn strong_wolfe_line_search_into<F>(
    f_and_g: &mut F,
    x: &[f64],
    f0: f64,
    grad0: &[f64],
    g0: f64,
    c1: f64,
    c2: f64,
    max_evals: usize,
    ws: &mut BfgsWorkspace,
) -> Result<(f64, f64, usize)>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64>,
{
    let n = x.len();
    let mut evals = 0usize;
    let mut alpha_prev = 0.0_f64;
    let mut f_prev = f0;
    let mut alpha = 1.0_f64;
    let mut best_alpha = 0.0_f64;
    ws.best_x.copy_from_slice(x);
    ws.best_g.copy_from_slice(grad0);
    let mut best_f = f0;

    for step in 0..max_evals {
        for i in 0..n {
            ws.xt[i] = x[i] + alpha * ws.p[i];
        }
        let eval_res = f_and_g(&ws.xt, &mut ws.grad_new);
        evals += 1;
        let (ft, dgt) = match eval_res {
            Ok(ft) if ft.is_finite() => {
                let dgt = dot_unrolled4_raw(&ws.grad_new, &ws.p);
                if dgt.is_finite() {
                    (ft, dgt)
                } else {
                    alpha *= 0.25;
                    if alpha < 1e-14 {
                        break;
                    }
                    continue;
                }
            }
            _ => {
                alpha *= 0.25;
                if alpha < 1e-14 {
                    break;
                }
                continue;
            }
        };

        if ft < best_f {
            best_alpha = alpha;
            ws.best_x.copy_from_slice(&ws.xt);
            best_f = ft;
            ws.best_g.copy_from_slice(&ws.grad_new);
        }

        if ft > f0 + c1 * alpha * g0 || (step > 0 && ft >= f_prev) {
            return zoom_into(
                f_and_g,
                x,
                alpha_prev,
                f_prev,
                alpha,
                f0,
                g0,
                c1,
                c2,
                max_evals.saturating_sub(evals),
                evals,
                best_alpha,
                best_f,
                ws,
            );
        }

        if dgt.abs() <= -c2 * g0 {
            ws.x_new.copy_from_slice(&ws.xt);
            return Ok((alpha, ft, evals));
        }

        if dgt >= 0.0 {
            return zoom_into(
                f_and_g,
                x,
                alpha,
                ft,
                alpha_prev,
                f0,
                g0,
                c1,
                c2,
                max_evals.saturating_sub(evals),
                evals,
                best_alpha,
                best_f,
                ws,
            );
        }

        alpha_prev = alpha;
        f_prev = ft;
        alpha = (2.0 * alpha).min(64.0);
    }

    ws.x_new.copy_from_slice(&ws.best_x);
    ws.grad_new.copy_from_slice(&ws.best_g);
    Ok((best_alpha, best_f, evals))
}

#[allow(clippy::too_many_arguments)]
fn zoom_into<F>(
    f_and_g: &mut F,
    x: &[f64],
    mut a_lo: f64,
    mut f_lo: f64,
    mut a_hi: f64,
    f0: f64,
    g0: f64,
    c1: f64,
    c2: f64,
    budget: usize,
    mut evals: usize,
    mut best_alpha: f64,
    mut best_f: f64,
    ws: &mut BfgsWorkspace,
) -> Result<(f64, f64, usize)>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64>,
{
    let n = x.len();
    for _ in 0..budget.max(1) {
        let a_j = 0.5 * (a_lo + a_hi);
        if (a_hi - a_lo).abs() <= 1e-14 * (1.0 + a_lo.abs()) {
            break;
        }
        for i in 0..n {
            ws.xt[i] = x[i] + a_j * ws.p[i];
        }
        evals += 1;
        let (ft, dgt) = match f_and_g(&ws.xt, &mut ws.grad_new) {
            Ok(ft) if ft.is_finite() => {
                let dgt = dot_unrolled4_raw(&ws.grad_new, &ws.p);
                if dgt.is_finite() {
                    (ft, dgt)
                } else {
                    a_hi = a_j;
                    continue;
                }
            }
            _ => {
                a_hi = a_j;
                continue;
            }
        };

        if ft < best_f {
            best_alpha = a_j;
            best_f = ft;
            ws.best_x.copy_from_slice(&ws.xt);
            ws.best_g.copy_from_slice(&ws.grad_new);
        }

        if ft > f0 + c1 * a_j * g0 || ft >= f_lo {
            a_hi = a_j;
        } else {
            if dgt.abs() <= -c2 * g0 {
                ws.x_new.copy_from_slice(&ws.xt);
                return Ok((a_j, ft, evals));
            }
            if dgt * (a_hi - a_lo) >= 0.0 {
                a_hi = a_lo;
            }
            a_lo = a_j;
            f_lo = ft;
        }
    }

    ws.x_new.copy_from_slice(&ws.best_x);
    ws.grad_new.copy_from_slice(&ws.best_g);
    Ok((best_alpha, best_f, evals))
}

/// Zero-allocation central finite-difference gradient writing into preallocated `grad_out`
/// using preallocated `work` slice.
pub fn central_diff_gradient_into<F>(
    mut f: F,
    x: &[f64],
    work: &mut [f64],
    grad_out: &mut [f64],
) -> Result<()>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let n = x.len();
    if n == 0 || work.len() != n || grad_out.len() != n {
        return Err(EinavselError::invalid_param(
            "x",
            "parameter vector and scratch buffers must be non-empty and equal length",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("optim::central_diff_gradient"));
    }

    let cbrt_eps = f64::EPSILON.cbrt();
    work.copy_from_slice(x);

    for k in 0..n {
        let h = cbrt_eps * x[k].abs().max(1.0);
        let xk = x[k];
        work[k] = xk + h;
        let fp = f(work)?;
        work[k] = xk - h;
        let fm = f(work)?;
        work[k] = xk;
        let d = (fp - fm) / (2.0 * h);
        if !d.is_finite() {
            return Err(EinavselError::non_finite("optim::central_diff_gradient"));
        }
        grad_out[k] = d;
    }

    Ok(())
}

/// Central finite-difference gradient $\nabla f(x)$ using step $h_k = \epsilon^{1/3}\max(1, |x_k|)$.
pub fn central_diff_gradient<F>(f: F, x: &[f64]) -> Result<Vec<f64>>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut work = vec![0.0; n];
    central_diff_gradient_into(f, x, &mut work, &mut grad)?;
    Ok(grad)
}

/// Central finite-difference Hessian $\nabla^2 f(x)$ using 4-point cross-differences,
/// accepting a mutable closure so callers can reuse scratch workspaces with zero inner allocations.
pub(crate) fn central_diff_hessian_mut<F>(mut f: F, x: &[f64]) -> Result<Matrix>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let n = x.len();
    if n == 0 {
        return Err(EinavselError::invalid_param(
            "x",
            "parameter vector must be non-empty",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("optim::central_diff_hessian"));
    }

    let step_scale = f64::EPSILON.powf(0.25);
    let h: Vec<f64> = x.iter().map(|&xk| step_scale * xk.abs().max(1.0)).collect();
    let f0 = f(x)?;
    if !f0.is_finite() {
        return Err(EinavselError::non_finite("optim::central_diff_hessian::f0"));
    }

    let mut hess = Matrix::zeros(n, n)?;
    let mut work = x.to_vec();

    // Diagonal terms.
    for i in 0..n {
        let xi = x[i];
        work[i] = xi + h[i];
        let fp = f(&work)?;
        work[i] = xi - h[i];
        let fm = f(&work)?;
        work[i] = xi;
        let d2 = (fp - 2.0 * f0 + fm) / (h[i] * h[i]);
        hess.set(i, i, d2)?;
    }

    // Off-diagonal 4-point cross differences.
    for i in 0..n {
        for j in (i + 1)..n {
            let xi = x[i];
            let xj = x[j];

            work[i] = xi + h[i];
            work[j] = xj + h[j];
            let fpp = f(&work)?;

            work[j] = xj - h[j];
            let fpm = f(&work)?;

            work[i] = xi - h[i];
            work[j] = xj + h[j];
            let fmp = f(&work)?;

            work[j] = xj - h[j];
            let fmm = f(&work)?;

            work[i] = xi;
            work[j] = xj;

            let cross = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j]);
            hess.set(i, j, cross)?;
            hess.set(j, i, cross)?;
        }
    }

    Ok(hess)
}

/// Central finite-difference Hessian $\nabla^2 f(x)$ using 4-point cross-differences.
pub fn central_diff_hessian<F>(f: F, x: &[f64]) -> Result<Matrix>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    central_diff_hessian_mut(f, x)
}

/// Zero-allocation damped Newton-Raphson nonlinear system solver writing residuals into
/// preallocated `&mut [f64]` scratch slices (zero heap allocations inside solver iterations).
pub fn newton_system_into<F>(
    mut f_into: F,
    x0: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize)>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let n = x0.len();
    if n == 0 || !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(EinavselError::invalid_param(
            "newton_system",
            "require non-empty x0, tol > 0, and max_iter >= 1",
        ));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("optim::newton_system::x0"));
    }

    let mut x = x0.to_vec();
    let mut fx = vec![0.0_f64; n];
    f_into(&x, &mut fx)?;
    if fx.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("optim::newton_system::init"));
    }
    let inf_norm = |v: &[f64]| v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));

    if inf_norm(&fx) <= tol {
        return Ok((x, 0));
    }

    let cbrt_eps = f64::EPSILON.cbrt();
    let mut jac_buf = vec![0.0_f64; n * n];
    let mut lu_buf = vec![0.0_f64; n * n];
    let mut pivot_buf = vec![0usize; n];
    let mut work = x.clone();
    let mut fp_buf = vec![0.0_f64; n];
    let mut fm_buf = vec![0.0_f64; n];
    let mut f_cand = vec![0.0_f64; n];
    let mut neg_fx = vec![0.0_f64; n];
    let mut step = vec![0.0_f64; n];
    let mut x_cand = vec![0.0_f64; n];

    for iter in 1..=max_iter {
        work.copy_from_slice(&x);
        for j in 0..n {
            let h = cbrt_eps * x[j].abs().max(1.0);
            let inv_2h = 1.0 / (2.0 * h);
            let xj = x[j];
            work[j] = xj + h;
            f_into(&work, &mut fp_buf)?;
            work[j] = xj - h;
            f_into(&work, &mut fm_buf)?;
            work[j] = xj;
            for i in 0..n {
                let d = (fp_buf[i] - fm_buf[i]) * inv_2h;
                if !d.is_finite() {
                    return Err(EinavselError::non_finite("optim::newton_system::jac"));
                }
                jac_buf[i * n + j] = d;
            }
        }

        for i in 0..n {
            neg_fx[i] = -fx[i];
        }
        lu_solve_in_place_no_alloc(n, &jac_buf, &neg_fx, &mut lu_buf, &mut pivot_buf, &mut step)?;

        let cur_merit = sum_sq_unrolled4_raw(&fx);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..25 {
            for i in 0..n {
                x_cand[i] = x[i] + alpha * step[i];
            }
            if f_into(&x_cand, &mut f_cand).is_ok() {
                let cand_merit = sum_sq_unrolled4_raw(&f_cand);
                if cand_merit.is_finite()
                    && (inf_norm(&f_cand) <= tol || cand_merit < cur_merit * (1.0 - 1e-4 * alpha))
                {
                    x.copy_from_slice(&x_cand);
                    fx.copy_from_slice(&f_cand);
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(EinavselError::ConvergenceFailure {
                solver: String::from("optim::newton_system"),
                iterations: iter,
                residual: inf_norm(&fx),
            });
        }
        if inf_norm(&fx) <= tol {
            return Ok((x, iter));
        }
    }

    Err(EinavselError::ConvergenceFailure {
        solver: String::from("optim::newton_system"),
        iterations: max_iter,
        residual: inf_norm(&fx),
    })
}

/// Solve a smooth $n$-dimensional nonlinear system $F(x) = 0$ via damped Newton-Raphson with
/// central-difference Jacobian and Armijo backtracking on $\|F(x)\|_2^2$.
pub fn newton_system<F>(f: F, x0: &[f64], tol: f64, max_iter: usize) -> Result<(Vec<f64>, usize)>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    newton_system_into(
        |x, out| {
            let v = f(x)?;
            if v.len() != out.len() {
                return Err(EinavselError::dim_mismatch(
                    format!("residual length {}", out.len()),
                    format!("residual length {}", v.len()),
                ));
            }
            out.copy_from_slice(&v);
            Ok(())
        },
        x0,
        tol,
        max_iter,
    )
}
