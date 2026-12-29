* Independent StataNow 19.5 SE reference oracle & benchmark for einavsel-rs.
*
* Implements the exact econometric estimators and structural simulations from
* docs/MATH_SPEC.md (matching benchmarks/bench_python.py and einavsel-core)
* using ONLY built-in Stata commands (import delimited, regress, ivregress,
* collapse, gsort, timer, file) and built-in Mata (zero SSC packages):
*   1. Einav, Finkelstein & Cullen (2010, QJE) 2SLS/IV & OLS demand D(p),
*      average cost AC(p), marginal cost MC(p), equilibria, welfare loss dW,
*      optimal subsidy s*, stacked HC1 joint influence-function sandwich VCE,
*      analytic delta-method SEs, and nonparametric bootstrap (B = 200).
*   2. Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015)
*      polynomial counterfactual bunching estimator on Medicare Part D
*      donut-hole spending (z* = $2,500), exact closed-form & iterative
*      integration constraints, static/dynamic elasticities, and DOF-adjusted
*      residual bootstrap (B = 500).
*   3. Analytic identities: EFC closed-form, EFRSC (2013, AER) linear CE &
*      4-regime Gauss-Hermite selection-on-moral-hazard decomposition, 4-arm
*      Medicare Part D kink utilization, Kleven-Waseem (2013) notch elasticity,
*      and CMS/HHS-HCC ACA Risk-Adjustment (45 CFR 153.320) + HCRP + Section
*      1342 prorated Risk-Corridor zero-sum transfer simulator.
*   4. Optional empirical validation on $REAL_DATA_DIR/aca_marketplace_puf_real.csv.
*
* Usage (from repository root):
*   stata-se -b -q do benchmarks/bench_stata.do
*
* Outputs: benchmarks/stata_results.json

clear all
set more off
set seed 42
timer clear
set type double

// ---------------------------------------------------------------------------
// Mata Reference Kernels & JSON Serialization Helpers
// ---------------------------------------------------------------------------
mata:
mata clear
mata set matastrict on

// ---- JSON formatting helpers ----
string scalar es_jnum(real scalar x)
{
    string scalar s
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    s = strtrim(strofreal(x, "%25.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    return(s)
}

string scalar es_jint(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%24.0f")))
}

string scalar es_jstr(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(`"""' + out + `"""')
}

string scalar es_jbool(real scalar b)
{
    return(b ? "true" : "false")
}

string scalar es_jnum_list(real vector v)
{
    string scalar s
    real scalar idx, n
    n = length(v)
    s = "["
    for (idx = 1; idx <= n; idx++) {
        if (idx > 1) s = s + ", "
        s = s + es_jnum(v[idx])
    }
    return(s + "]")
}

real scalar es_median_vec(real colvector v)
{
    real colvector s
    real scalar n, mid
    s = sort(v, 1)
    n = rows(s)
    mid = floor(n / 2)
    if (mod(n, 2) == 1) return(s[mid + 1])
    return(0.5 * (s[mid] + s[mid + 1]))
}

real colvector es_max0_vec(real colvector v)
{
    return((v :> 0.0) :* v)
}

real matrix es_max0_mat(real matrix m)
{
    return((m :> 0.0) :* m)
}

// ---------------------------------------------------------------------------
// 1. Einav, Finkelstein & Cullen (2010, QJE)
// ---------------------------------------------------------------------------
struct ESEfcWelfare {
    real scalar p_eq
    real scalar q_eq
    real scalar p_eff
    real scalar q_eff
    real scalar mc_at_eq
    real scalar welfare_loss
    real scalar optimal_subsidy
    string scalar selection_regime
    string scalar eq_regime
    string scalar eff_regime
}

struct ESEfcWelfare scalar es_solve_linear_efc_welfare(
    real scalar alpha_d,
    real scalar beta_d,
    real scalar alpha_c,
    real scalar beta_c,
    real scalar admin_load,
    real scalar conduct_param
)
{
    struct ESEfcWelfare scalar out
    real scalar a_c, p_full, p_choke, one_minus_bc, denom, p_cand, q_cand
    real scalar rhs_full, gap0, gap1, gap_eff, gap_eq, w_eff, w_eq, d_over_dp_eff

    if (beta_d >= 0.0) {
        errprintf("beta_d must be negative, got %g\n", beta_d)
        _error(498)
    }
    a_c = alpha_c + admin_load
    p_full = (1.0 - alpha_d) / beta_d
    p_choke = -alpha_d / beta_d

    one_minus_bc = 1.0 - beta_c
    denom = (1.0 + conduct_param) * one_minus_bc
    if (one_minus_bc > 1e-12 & denom > 1e-12) {
        p_cand = (a_c - conduct_param * one_minus_bc * (alpha_d / beta_d)) / denom
        q_cand = alpha_d + beta_d * p_cand
        if (q_cand > 0.0 & q_cand < 1.0) {
            out.p_eq = p_cand
            out.q_eq = q_cand
            out.eq_regime = "interior"
        }
        else if (q_cand >= 1.0) {
            out.p_eq = (conduct_param == 0.0 ? (a_c + beta_c * p_full) : p_full)
            out.q_eq = 1.0
            out.eq_regime = "full_coverage"
        }
        else {
            out.p_eq = p_choke
            out.q_eq = 0.0
            out.eq_regime = "unravelled"
        }
    }
    else {
        rhs_full = (1.0 - conduct_param) * (a_c + beta_c * p_full) + ///
            conduct_param * (((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p_full) - 1.0 / beta_d)
        if (rhs_full <= p_full) {
            out.p_eq = (conduct_param == 0.0 ? (a_c + beta_c * p_full) : p_full)
            out.q_eq = 1.0
            out.eq_regime = "full_coverage"
        }
        else {
            out.p_eq = p_choke
            out.q_eq = 0.0
            out.eq_regime = "unravelled"
        }
    }

    if (1.0 - 2.0 * beta_c > 1e-12) {
        p_cand = (a_c + alpha_d * beta_c / beta_d) / (1.0 - 2.0 * beta_c)
        q_cand = alpha_d + beta_d * p_cand
        if (q_cand >= 1.0) {
            out.p_eff = p_full
            out.q_eff = 1.0
            out.eff_regime = "full_coverage"
        }
        else if (q_cand <= 0.0) {
            out.p_eff = p_choke
            out.q_eff = 0.0
            out.eff_regime = "unravelled"
        }
        else {
            out.p_eff = p_cand
            out.q_eff = q_cand
            out.eff_regime = "interior"
        }
    }
    else {
        gap0 = p_choke - ((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p_choke)
        gap1 = p_full - ((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p_full)
        if (0.5 * (gap0 + gap1) > 0.0) {
            out.p_eff = p_full
            out.q_eff = 1.0
            out.eff_regime = "full_coverage"
        }
        else {
            out.p_eff = p_choke
            out.q_eff = 0.0
            out.eff_regime = "unravelled"
        }
    }

    gap0 = p_choke - ((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p_choke)
    gap_eff = ((out.q_eff - alpha_d) / beta_d) - ///
        ((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * ((out.q_eff - alpha_d) / beta_d))
    gap_eq = ((out.q_eq - alpha_d) / beta_d) - ///
        ((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * ((out.q_eq - alpha_d) / beta_d))
    w_eff = 0.5 * out.q_eff * (gap0 + gap_eff)
    w_eq  = 0.5 * out.q_eq  * (gap0 + gap_eq)

    out.welfare_loss = max((0.0, w_eff - w_eq))
    out.mc_at_eq = (a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * out.p_eq
    d_over_dp_eff = (alpha_d + beta_d * out.p_eff) / beta_d
    out.optimal_subsidy = (1.0 - conduct_param) * (a_c + beta_c * out.p_eff) + ///
        conduct_param * ( ///
            ((a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * out.p_eff) - d_over_dp_eff ///
        ) - out.p_eff

    if (beta_c > 1e-12) {
        out.selection_regime = "adverse"
    }
    else if (beta_c < -1e-12) {
        out.selection_regime = "advantageous"
    }
    else {
        out.selection_regime = "neutral"
    }
    return(out)
}

struct ESEfcQrFit {
    real colvector beta
    real matrix bread
    real matrix scores
    real scalar r2
}

struct ESEfcQrFit scalar es_fit_ols_qr(real matrix w, real colvector y)
{
    struct ESEfcQrFit scalar out
    real matrix hw, r, q1, r_inv
    real rowvector tau
    real colvector qtb, resid, dy
    real scalar tss, rss

    hqrd(w, hw=., tau=., r=.)
    q1 = hqrdq1(hw, tau)
    qtb = q1' * y
    out.beta = lusolve(r, qtb)
    r_inv = lusolve(r, I(cols(r)))
    out.bread = r_inv * r_inv'
    resid = y - w * out.beta
    out.scores = w :* resid
    dy = y :- mean(y)
    tss = quadcross(dy, dy)
    rss = quadcross(resid, resid)
    out.r2 = (tss <= 1e-30 ? 0.0 : max((-1.0, min((1.0, 1.0 - rss / tss)))))
    return(out)
}

struct ESEfcQrFit scalar es_fit_2sls_qr(real matrix w, real matrix z, real colvector y)
{
    struct ESEfcQrFit scalar out
    real matrix hz, rz, qz, w_hat, hwh, rwh, qwh, r_inv
    real rowvector tauz, tauw
    real colvector resid, dy
    real scalar tss, rss

    hqrd(z, hz=., tauz=., rz=.)
    qz = hqrdq1(hz, tauz)
    w_hat = qz * (qz' * w)
    hqrd(w_hat, hwh=., tauw=., rwh=.)
    qwh = hqrdq1(hwh, tauw)
    out.beta = lusolve(rwh, qwh' * y)
    r_inv = lusolve(rwh, I(cols(rwh)))
    out.bread = r_inv * r_inv'
    // Structural residuals MUST use unprojected regressors W.
    resid = y - w * out.beta
    out.scores = w_hat :* resid
    dy = y :- mean(y)
    tss = quadcross(dy, dy)
    rss = quadcross(resid, resid)
    out.r2 = (tss <= 1e-30 ? 0.0 : max((-1.0, min((1.0, 1.0 - rss / tss)))))
    return(out)
}

struct ESEfcFirstStage {
    real scalar f_homosk
    real scalar f_robust
    real scalar p_val
}

struct ESEfcFirstStage scalar es_first_stage_diag(real colvector p, real matrix z_excl)
{
    struct ESEfcFirstStage scalar out
    real scalar n, l_excl, k_tot, rss_u, rss_r, df_denom, scale_hc1, wald
    real matrix z, hz, rz, qz, r_inv, bread_u, meat, v_u, v_excl
    real rowvector tauz
    real colvector b_u, resid_u, dp_r, pi_excl

    n = rows(p)
    l_excl = cols(z_excl)
    z = (J(n, 1, 1.0), z_excl)
    k_tot = cols(z)

    hqrd(z, hz=., tauz=., rz=.)
    qz = hqrdq1(hz, tauz)
    b_u = lusolve(rz, qz' * p)
    r_inv = lusolve(rz, I(k_tot))
    bread_u = r_inv * r_inv'
    resid_u = p - z * b_u
    rss_u = quadcross(resid_u, resid_u)
    dp_r = p :- mean(p)
    rss_r = quadcross(dp_r, dp_r)
    df_denom = n - k_tot
    out.f_homosk = (rss_u <= 1e-30 ? . : ((max((0.0, rss_r - rss_u)) / l_excl) / (rss_u / df_denom)))

    scale_hc1 = n / df_denom
    meat = quadcross(z :* (sqrt(scale_hc1) :* resid_u), z :* (sqrt(scale_hc1) :* resid_u))
    v_u = bread_u * meat * bread_u
    pi_excl = b_u[2::(1 + l_excl)]
    v_excl = v_u[2::(1 + l_excl), 2::(1 + l_excl)]
    wald = quadcross(pi_excl, lusolve(v_excl, pi_excl))
    out.f_robust = max((0.0, wald)) / l_excl
    out.p_val = Ftail(l_excl, df_denom, out.f_robust)
    return(out)
}

struct ESEfcOut {
    real scalar n_obs
    real scalar n_enrolled
    real scalar used_iv
    real scalar demand_intercept
    real scalar demand_slope
    real scalar ac_intercept
    real scalar ac_slope
    real scalar demand_r2
    real scalar ac_r2
    real scalar first_stage_f
    real scalar first_stage_robust_f
    real scalar first_stage_p_value
    string scalar selection_regime
    string scalar eq_regime
    string scalar eff_regime
    real scalar ac_slope_at_eq
    real scalar ac_slope_se
    real scalar ac_slope_boot_se
    real scalar p_eq
    real scalar p_eq_se
    real scalar p_eq_boot_se
    real scalar q_eq
    real scalar q_eq_se
    real scalar p_eff
    real scalar p_eff_se
    real scalar q_eff
    real scalar q_eff_se
    real scalar mc_at_eq
    real scalar welfare_loss
    real scalar welfare_loss_se
    real scalar welfare_loss_boot_se
    real scalar welfare_loss_p_value
    real scalar optimal_subsidy
    real scalar optimal_subsidy_se
    real scalar optimal_subsidy_boot_se
    real scalar second_best_subsidy
}

real scalar es_quadform_se(real colvector g, real matrix vcov)
{
    return(sqrt(max((0.0, quadcross(g, vcov * g)))))
}

struct ESEfcOut scalar es_estimate_efc(
    real colvector enrolled,
    real colvector price,
    real colvector cost,
    real scalar has_iv,
    real colvector instrument,
    real scalar boot_reps
)
{
    struct ESEfcOut scalar out
    struct ESEfcQrFit scalar fd, fc
    struct ESEfcFirstStage scalar fs
    struct ESEfcWelfare scalar outcomes
    real scalar n, n_enr, ad, bd, ac, bc, denom_eff, dp, active_wl_se
    real scalar valid, rep, n_enr_r, mp_d, my_d, mz_d, mp_c, mc_c, mz_c
    real scalar bd_r, ad_r, bc_r, ac_r, denom_d, denom_c
    real colvector enr_idx, y_c, g_bc, g_peq, g_qeq, g_peff, g_qeff, g_sopt, g_dw
    real colvector cost_flat, ac_slopes, p_eqs, wls, s_opts, idx, y_r, p_r, c_r, z_r
    real colvector enr_r_idx, pe, ce, ze, dp_d, dy_d, dz_d, dp_c, dc_c, dz_c
    real matrix w_d, w_c, z_d, z_c, psi, meat, bread, vcov
    struct ESEfcWelfare scalar sol

    n = rows(enrolled)
    enr_idx = selectindex(enrolled :== 1.0)
    n_enr = rows(enr_idx)
    w_d = (J(n, 1, 1.0), price)
    w_c = (J(n_enr, 1, 1.0), price[enr_idx])
    y_c = cost[enr_idx]

    if (has_iv) {
        fs = es_first_stage_diag(price, instrument)
        out.first_stage_f = fs.f_homosk
        out.first_stage_robust_f = fs.f_robust
        out.first_stage_p_value = fs.p_val
        z_d = (J(n, 1, 1.0), instrument)
        z_c = (J(n_enr, 1, 1.0), instrument[enr_idx])
        fd = es_fit_2sls_qr(w_d, z_d, enrolled)
        fc = es_fit_2sls_qr(w_c, z_c, y_c)
        out.used_iv = 1
    }
    else {
        out.first_stage_f = .
        out.first_stage_robust_f = .
        out.first_stage_p_value = .
        fd = es_fit_ols_qr(w_d, enrolled)
        fc = es_fit_ols_qr(w_c, y_c)
        out.used_iv = 0
    }

    // Stacked HC1 influence-function sandwich covariance
    psi = J(n, 4, 0.0)
    psi[, 1..2] = sqrt(n / (n - 2.0)) :* fd.scores
    psi[enr_idx, 3..4] = sqrt(n_enr / (n_enr - 2.0)) :* fc.scores
    meat = quadcross(psi, psi)
    bread = J(4, 4, 0.0)
    bread[1..2, 1..2] = fd.bread
    bread[3..4, 3..4] = fc.bread
    vcov = bread * meat * bread
    vcov = 0.5 * (vcov + vcov')

    ad = fd.beta[1]
    bd = fd.beta[2]
    ac = fc.beta[1]
    bc = fc.beta[2]
    outcomes = es_solve_linear_efc_welfare(ad, bd, ac, bc, 0.0, 0.0)

    // Exact analytic delta-method gradients matching bench_python.py
    g_bc   = (0.0 \ 0.0 \ 0.0 \ 1.0)
    g_peq  = (0.0 \ 0.0 \ 1.0 / (1.0 - bc) \ ac / ((1.0 - bc) ^ 2))
    g_qeq  = (1.0 \ outcomes.p_eq \ bd * g_peq[3] \ bd * g_peq[4])
    denom_eff = 1.0 - 2.0 * bc
    g_peff = (
        (bc / bd) / denom_eff \
        (-ad * bc / (bd * bd)) / denom_eff \
        1.0 / denom_eff \
        (ad / bd + 2.0 * outcomes.p_eff) / denom_eff
    )
    g_qeff = (
        1.0 + bd * g_peff[1] \
        outcomes.p_eff + bd * g_peff[2] \
        bd * g_peff[3] \
        bd * g_peff[4]
    )
    g_sopt = (bc - 1.0) :* g_peff
    g_sopt[3] = g_sopt[3] + 1.0
    g_sopt[4] = g_sopt[4] + outcomes.p_eff

    dp = outcomes.p_eq - outcomes.p_eff
    g_dw = -bd * denom_eff * dp :* (g_peq - g_peff)
    g_dw[2] = g_dw[2] - 0.5 * denom_eff * dp * dp
    g_dw[4] = g_dw[4] + bd * dp * dp

    out.n_obs = n
    out.n_enrolled = n_enr
    out.demand_intercept = ad
    out.demand_slope = bd
    out.ac_intercept = ac
    out.ac_slope = bc
    out.demand_r2 = fd.r2
    out.ac_r2 = fc.r2
    out.selection_regime = outcomes.selection_regime
    out.eq_regime = outcomes.eq_regime
    out.eff_regime = outcomes.eff_regime
    out.ac_slope_at_eq = bc
    out.ac_slope_se = es_quadform_se(g_bc, vcov)
    out.p_eq = outcomes.p_eq
    out.p_eq_se = es_quadform_se(g_peq, vcov)
    out.q_eq = outcomes.q_eq
    out.q_eq_se = es_quadform_se(g_qeq, vcov)
    out.p_eff = outcomes.p_eff
    out.p_eff_se = es_quadform_se(g_peff, vcov)
    out.q_eff = outcomes.q_eff
    out.q_eff_se = es_quadform_se(g_qeff, vcov)
    out.mc_at_eq = outcomes.mc_at_eq
    out.welfare_loss = outcomes.welfare_loss
    out.welfare_loss_se = es_quadform_se(g_dw, vcov)
    out.optimal_subsidy = outcomes.optimal_subsidy
    out.optimal_subsidy_se = es_quadform_se(g_sopt, vcov)
    out.second_best_subsidy = outcomes.optimal_subsidy

    out.ac_slope_boot_se = .
    out.p_eq_boot_se = .
    out.welfare_loss_boot_se = .
    out.optimal_subsidy_boot_se = .

    if (boot_reps > 0) {
        cost_flat = editmissing(cost, 0.0)
        ac_slopes = J(boot_reps, 1, .)
        p_eqs     = J(boot_reps, 1, .)
        wls       = J(boot_reps, 1, .)
        s_opts    = J(boot_reps, 1, .)
        valid = 0
        for (rep = 1; rep <= boot_reps; rep++) {
            idx = runiformint(n, 1, 1, n)
            y_r = enrolled[idx]
            p_r = price[idx]
            c_r = cost_flat[idx]
            enr_r_idx = selectindex(y_r :== 1.0)
            n_enr_r = rows(enr_r_idx)
            if (n_enr_r < 3 | n_enr_r == n) continue
            pe = p_r[enr_r_idx]
            ce = c_r[enr_r_idx]
            mp_d = mean(p_r)
            my_d = mean(y_r)
            mp_c = mean(pe)
            mc_c = mean(ce)
            if (!has_iv) {
                dp_d = p_r :- mp_d
                dy_d = y_r :- my_d
                denom_d = quadcross(dp_d, dp_d)
                if (denom_d <= 1e-30) continue
                bd_r = quadcross(dp_d, dy_d) / denom_d
                ad_r = my_d - bd_r * mp_d

                dp_c = pe :- mp_c
                dc_c = ce :- mc_c
                denom_c = quadcross(dp_c, dp_c)
                if (denom_c <= 1e-30) continue
                bc_r = quadcross(dp_c, dc_c) / denom_c
                ac_r = mc_c - bc_r * mp_c
            }
            else {
                z_r = instrument[idx]
                ze  = z_r[enr_r_idx]
                mz_d = mean(z_r)
                mz_c = mean(ze)
                dz_d = z_r :- mz_d
                denom_d = quadcross(dz_d, p_r :- mp_d)
                if (abs(denom_d) <= 1e-30) continue
                bd_r = quadcross(dz_d, y_r :- my_d) / denom_d
                ad_r = my_d - bd_r * mp_d

                dz_c = ze :- mz_c
                denom_c = quadcross(dz_c, pe :- mp_c)
                if (abs(denom_c) <= 1e-30) continue
                bc_r = quadcross(dz_c, ce :- mc_c) / denom_c
                ac_r = mc_c - bc_r * mp_c
            }
            if (bd_r < 0.0 & !missing(ad_r) & !missing(ac_r) & !missing(bc_r)) {
                sol = es_solve_linear_efc_welfare(ad_r, bd_r, ac_r, bc_r, 0.0, 0.0)
                valid = valid + 1
                ac_slopes[valid] = bc_r
                p_eqs[valid]     = sol.p_eq
                wls[valid]       = sol.welfare_loss
                s_opts[valid]    = sol.optimal_subsidy
            }
        }
        if (valid >= 2) {
            out.ac_slope_boot_se        = sqrt(variance(ac_slopes[1::valid]))
            out.p_eq_boot_se            = sqrt(variance(p_eqs[1::valid]))
            out.welfare_loss_boot_se    = sqrt(variance(wls[1::valid]))
            out.optimal_subsidy_boot_se = sqrt(variance(s_opts[1::valid]))
        }
    }

    active_wl_se = (missing(out.welfare_loss_boot_se) ? out.welfare_loss_se : out.welfare_loss_boot_se)
    if (active_wl_se > 1e-15) {
        out.welfare_loss_p_value = 2.0 * normal(-abs(out.welfare_loss / active_wl_se))
    }
    else {
        out.welfare_loss_p_value = (out.welfare_loss == 0.0 ? 1.0 : 0.0)
    }
    return(out)
}

// ---------------------------------------------------------------------------
// 2. Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015) Bunching
// ---------------------------------------------------------------------------
struct ESBunchOut {
    real scalar total_in_window
    real scalar n_bins
    real scalar n_included_bins
    real scalar n_excluded_bins
    real scalar df
    real scalar r_squared
    real scalar rmse
    real colvector poly_coeffs
    real scalar integration_shift_factor
    real scalar mass_conservation_error
    real scalar excess_count
    real scalar counterfactual_height
    real scalar excess_mass_b
    real scalar delta_z
    real scalar elasticity_exact
    real scalar elasticity_linear
    real scalar elasticity_dynamic
    real scalar se_b
    real scalar se_elasticity_exact
    real scalar se_elasticity_linear
    real scalar t_stat_b
    real scalar p_value_b
    real scalar p_value_elasticity_exact
    real scalar bootstrap_valid_reps
    real scalar bootstrap_failed_reps
    real scalar iterative_excess_count
    real scalar iterative_shift_factor
    real scalar iterative_convergence_iters
    real scalar closed_vs_iterative_diff
    real colvector bin_centers
    real colvector bin_counts
    real colvector bin_u
    real colvector bin_is_excl
}

struct ESBunchOut scalar es_estimate_bunching(
    real colvector spending,
    real scalar kink,
    real scalar bin_width,
    real scalar window_min,
    real scalar window_max,
    real scalar excl_lo,
    real scalar excl_hi,
    real scalar poly_degree,
    real scalar p1,
    real scalar p2,
    real scalar boot_reps,
    real scalar include_iter_check
)
{
    struct ESBunchOut scalar out
    real scalar d_min, d_max, n_bins, inv_delta, n_obs, idx, b_idx, eps
    real scalar n_inc, n_excl, p_cols, df, s_z, r_deg, b0, s_high, kappa, phi
    real scalar excess_count, h0, b_hat, delta_z, ratio, p1_eff, p2_eff
    real scalar rss, tss, total_in_win, b_iter, phi_iter, it, iters, b_cur
    real scalar dof_scale, rep, valid_reps, failed_reps, s_hi_b, kap_b, phi_b, ex_b, h0_b, bv, dzv, rat_v, ex_idx, b0_b
    real colvector offsets, centers, d_obs, counts, is_excl, is_inc, excl_idx, inc_idx
    real colvector u, c_inc, beta0, cf0, y_hi_mask, y_high, beta_high, cf_high, beta_star, cf_final
    real colvector resids, dc_inc, y_sh, cf_it, adj_resids, base_vec, b_vals, lin_vals, ex_vals
    real colvector draws, synth, synth_inc, cf0_b, y_hi_b, cf_hi_b, cf_fin_b
    real matrix x_full, x_inc, hi, ri, qi, r_inv_qt, proj_full
    real rowvector tau_i

    d_min = ceil((window_min - kink) / bin_width - 1e-12)
    d_max = floor((window_max - kink) / bin_width + 1e-12)
    n_bins = d_max - d_min + 1
    offsets = (d_min::d_max)
    centers = kink :+ offsets :* bin_width

    inv_delta = 1.0 / bin_width
    d_obs = floor((spending :- kink) :* inv_delta :+ 0.5)
    counts = J(n_bins, 1, 0.0)
    n_obs = rows(d_obs)
    for (idx = 1; idx <= n_obs; idx++) {
        b_idx = d_obs[idx] - d_min + 1
        if (b_idx >= 1 & b_idx <= n_bins) {
            counts[b_idx] = counts[b_idx] + 1.0
        }
    }

    eps = 1e-9 * bin_width
    is_excl = (centers :>= excl_lo - eps) :& (centers :<= excl_hi + eps)
    is_inc  = !is_excl
    excl_idx = selectindex(is_excl)
    inc_idx  = selectindex(is_inc)
    n_excl = rows(excl_idx)
    n_inc  = rows(inc_idx)
    p_cols = poly_degree + 1
    df = n_inc - p_cols

    s_z = max(abs(centers :- kink))
    u = (centers :- kink) :/ s_z
    x_full = J(n_bins, p_cols, 1.0)
    for (r_deg = 2; r_deg <= p_cols; r_deg++) {
        x_full[, r_deg] = x_full[, r_deg - 1] :* u
    }
    x_inc = x_full[inc_idx, ]
    c_inc = counts[inc_idx]

    hqrd(x_inc, hi=., tau_i=., ri=.)
    qi = hqrdq1(hi, tau_i)
    r_inv_qt = lusolve(ri, qi')
    proj_full = x_full * r_inv_qt

    beta0 = r_inv_qt * c_inc
    cf0 = x_full * beta0
    b0 = quadsum(counts[excl_idx] - cf0[excl_idx])

    y_hi_mask = (centers[inc_idx] :> excl_hi + eps)
    y_high = c_inc :* y_hi_mask
    s_high = quadsum(y_high)
    beta_high = r_inv_qt * y_high
    cf_high = x_full * beta_high
    kappa = quadsum(cf_high[excl_idx])
    phi = b0 / (s_high + kappa)
    beta_star = beta0 + phi :* beta_high
    cf_final = x_full * beta_star

    excess_count = quadsum(counts[excl_idx] - cf_final[excl_idx])
    h0 = mean(cf_final[excl_idx])
    b_hat = excess_count / h0
    delta_z = b_hat * bin_width
    ratio = 1.0 + delta_z / kink
    out.elasticity_exact   = (ratio > 0.0 ? ln(ratio) / ln(p2 / p1) : .)
    out.elasticity_linear  = (delta_z / kink) / ((p2 - p1) / p1)
    p1_eff = 0.5 * p1 + 0.5 * p1
    p2_eff = 0.5 * p2 + 0.5 * (0.5 * (p1 + p2))
    out.elasticity_dynamic = (ratio > 0.0 ? ln(ratio) / ln(p2_eff / p1_eff) : .)

    resids = c_inc - cf0[inc_idx]
    rss = quadcross(resids, resids)
    dc_inc = c_inc :- mean(c_inc)
    tss = quadcross(dc_inc, dc_inc)
    out.r_squared = (tss > 0.0 ? max((0.0, min((1.0, 1.0 - rss / tss)))) : 1.0)
    out.rmse = sqrt(rss / df)
    total_in_win = quadsum(counts)
    out.mass_conservation_error = abs(quadsum(cf_final) - total_in_win)

    // Cross-check closed-form integration constraint vs iterative Chetty-Kleven
    // (enabled on parity.csv; skipped on scale.csv for exact benchmark fairness with Rust/Python/R).
    b_iter = .
    phi_iter = .
    iters = .
    if (include_iter_check) {
        b_iter = b0
        phi_iter = 0.0
        iters = 0
        for (it = 1; it <= 200; it++) {
            iters = it
            phi_iter = b_iter / s_high
            y_sh = c_inc :* (1.0 :+ phi_iter :* y_hi_mask)
            cf_it = proj_full * y_sh
            b_cur = quadsum(counts[excl_idx] - cf_it[excl_idx])
            if (abs(b_cur - b_iter) <= 1e-13 * max((1.0, abs(b_cur)))) {
                b_iter = b_cur
                phi_iter = b_cur / s_high
                break
            }
            b_iter = b_cur
        }
    }

    out.se_b = .
    out.se_elasticity_exact = .
    out.se_elasticity_linear = .
    out.t_stat_b = .
    out.p_value_b = .
    out.p_value_elasticity_exact = .
    valid_reps = 0
    failed_reps = 0
    if (boot_reps > 0) {
        dof_scale = sqrt(n_inc / df)
        adj_resids = dof_scale :* (resids :- mean(resids))
        base_vec = is_excl :* counts :+ is_inc :* cf0
        b_vals   = J(boot_reps, 1, .)
        lin_vals = J(boot_reps, 1, .)
        ex_vals  = J(boot_reps, 1, .)
        ex_idx = 0
        for (rep = 1; rep <= boot_reps; rep++) {
            draws = runiformint(n_bins, 1, 1, n_inc)
            synth = base_vec + adj_resids[draws]
            synth_inc = synth[inc_idx]
            cf0_b = proj_full * synth_inc
            b0_b = quadsum(synth[excl_idx] - cf0_b[excl_idx])
            y_hi_b = synth_inc :* y_hi_mask
            s_hi_b = quadsum(y_hi_b)
            cf_hi_b = proj_full * y_hi_b
            kap_b = quadsum(cf_hi_b[excl_idx])
            if (s_hi_b <= 0.0 | abs(s_hi_b + kap_b) <= 1e-12 * max((s_hi_b, 1.0))) {
                failed_reps = failed_reps + 1
                continue
            }
            phi_b = b0_b / (s_hi_b + kap_b)
            cf_fin_b = cf0_b + phi_b :* cf_hi_b
            ex_b = quadsum(synth[excl_idx] - cf_fin_b[excl_idx])
            h0_b = mean(cf_fin_b[excl_idx])
            if (h0_b <= 0.0) {
                failed_reps = failed_reps + 1
                continue
            }
            valid_reps = valid_reps + 1
            bv = ex_b / h0_b
            dzv = bv * bin_width
            b_vals[valid_reps] = bv
            lin_vals[valid_reps] = (dzv / kink) / ((p2 - p1) / p1)
            rat_v = 1.0 + dzv / kink
            if (rat_v > 0.0) {
                ex_idx = ex_idx + 1
                ex_vals[ex_idx] = ln(rat_v) / ln(p2 / p1)
            }
        }
        if (valid_reps >= 2) {
            out.se_b = sqrt(variance(b_vals[1::valid_reps]))
            out.se_elasticity_linear = sqrt(variance(lin_vals[1::valid_reps]))
            if (out.se_b > 0.0) {
                out.t_stat_b = b_hat / out.se_b
                out.p_value_b = 2.0 * normal(-abs(out.t_stat_b))
            }
        }
        if (ex_idx >= 2) {
            out.se_elasticity_exact = sqrt(variance(ex_vals[1::ex_idx]))
            if (!missing(out.elasticity_exact) & out.se_elasticity_exact > 0.0) {
                out.p_value_elasticity_exact = 2.0 * normal(-abs(out.elasticity_exact / out.se_elasticity_exact))
            }
        }
    }

    out.total_in_window             = total_in_win
    out.n_bins                      = n_bins
    out.n_included_bins             = n_inc
    out.n_excluded_bins             = n_excl
    out.df                          = df
    out.poly_coeffs                 = beta_star
    out.integration_shift_factor    = phi
    out.excess_count                = excess_count
    out.counterfactual_height       = h0
    out.excess_mass_b               = b_hat
    out.delta_z                     = delta_z
    out.bootstrap_valid_reps        = valid_reps
    out.bootstrap_failed_reps       = failed_reps
    out.iterative_excess_count      = b_iter
    out.iterative_shift_factor      = phi_iter
    out.iterative_convergence_iters = iters
    out.closed_vs_iterative_diff    = (missing(b_iter) ? . : abs(excess_count - b_iter))
    out.bin_centers                 = centers
    out.bin_counts                  = counts
    out.bin_u                       = u
    out.bin_is_excl                 = is_excl
    return(out)
}

// ---------------------------------------------------------------------------
// 3. ACA Risk Adjustment (45 CFR 153.320), HCRP & Section 1342 Risk Corridors
// ---------------------------------------------------------------------------
struct ESAcaPlanInput {
    string scalar plan_id
    real scalar member_months
    real scalar premium_pmpm
    real scalar plrs
    real scalar av
    real scalar arf
    real scalar idf
    real scalar gcf
    real scalar allowable_claims
    real scalar admin_ratio
    real scalar hcrp_excess_claims
}

struct ESAcaPlanOut {
    string scalar plan_id
    real scalar market_share
    real scalar relative_risk_index
    real scalar relative_rating_index
    real scalar ra_transfer_pmpm
    real scalar ra_transfer_total
    real scalar hcrp_transfer_total
    real scalar rc_cost_ratio
    real scalar rc_transfer_realized
    real scalar margin_pre_transfer
    real scalar margin_post_transfer
}

struct ESAcaSummary {
    real scalar n_plans
    real scalar total_member_months
    real scalar state_avg_premium
    real scalar adjusted_premium_base
    real scalar hcrp_charge_rate
    real scalar ra_zero_sum_residual
    real scalar hcrp_zero_sum_residual
    real scalar rc_total_collections
    real scalar rc_total_statutory_payouts
    real scalar rc_proration_factor
    real scalar rc_net_fiscal_outlay
    struct ESAcaPlanOut colvector plans
}

struct ESAcaSummary scalar es_simulate_aca_transfers(
    struct ESAcaPlanInput colvector plans,
    real scalar admin_cost_factor,
    real scalar enable_hcrp,
    real scalar hcrp_coinsurance,
    real scalar inner_band,
    real scalar outer_band,
    real scalar inner_share,
    real scalar outer_share,
    real scalar admin_cap,
    real scalar prorated
)
{
    struct ESAcaSummary scalar out
    real scalar np, idx, total_mm, state_avg_prem, adj_base, total_earned, hcrp_rate
    real scalar denom_risk, denom_rate, rc_in, rc_out, kappa, ri
    real colvector mm, prem, plrs, av, arf, idf, gcf, claims, admin, hcrp_ex
    real colvector shares, risk_raw, rate_raw, rel_risk, rel_rate, ra_pmpm, ra_total
    real colvector earned, hcrp_reimb, hcrp_total, a_eff, target, r_ratio, rc_stat, rc_real
    real colvector margin_pre, margin_post

    np = rows(plans)
    mm      = J(np, 1, 0.0)
    prem    = J(np, 1, 0.0)
    plrs    = J(np, 1, 0.0)
    av      = J(np, 1, 0.0)
    arf     = J(np, 1, 0.0)
    idf     = J(np, 1, 0.0)
    gcf     = J(np, 1, 0.0)
    claims  = J(np, 1, 0.0)
    admin   = J(np, 1, 0.0)
    hcrp_ex = J(np, 1, 0.0)

    for (idx = 1; idx <= np; idx++) {
        mm[idx]      = plans[idx].member_months
        prem[idx]    = plans[idx].premium_pmpm
        plrs[idx]    = plans[idx].plrs
        av[idx]      = plans[idx].av
        arf[idx]     = plans[idx].arf
        idf[idx]     = plans[idx].idf
        gcf[idx]     = plans[idx].gcf
        claims[idx]  = plans[idx].allowable_claims
        admin[idx]   = plans[idx].admin_ratio
        hcrp_ex[idx] = plans[idx].hcrp_excess_claims
    }

    total_mm = quadsum(mm)
    shares = mm :/ total_mm
    state_avg_prem = quadsum(shares :* prem)
    adj_base = admin_cost_factor * state_avg_prem

    risk_raw = plrs :* idf :* gcf
    rate_raw = av :* arf :* idf :* gcf
    denom_risk = quadsum(shares :* risk_raw)
    denom_rate = quadsum(shares :* rate_raw)
    rel_risk = risk_raw :/ denom_risk
    rel_rate = rate_raw :/ denom_rate
    ra_pmpm  = (rel_risk - rel_rate) :* adj_base
    ra_total = mm :* ra_pmpm

    earned = mm :* prem
    total_earned = quadsum(earned)
    if (enable_hcrp) {
        hcrp_reimb = hcrp_coinsurance :* hcrp_ex
        hcrp_rate  = (total_earned > 0.0 ? quadsum(hcrp_reimb) / total_earned : 0.0)
        hcrp_total = hcrp_reimb - hcrp_rate :* earned
    }
    else {
        hcrp_rate  = 0.0
        hcrp_total = J(np, 1, 0.0)
    }

    a_eff = rowmin((admin, J(np, 1, admin_cap)))
    target = (1.0 :- a_eff) :* (earned + ra_total + hcrp_total)
    r_ratio = claims :/ target
    rc_stat = J(np, 1, 0.0)
    for (idx = 1; idx <= np; idx++) {
        ri = r_ratio[idx]
        if (ri > 1.0 + outer_band) {
            rc_stat[idx] = target[idx] * (inner_share * (outer_band - inner_band) + outer_share * (ri - (1.0 + outer_band)))
        }
        else if (ri > 1.0 + inner_band) {
            rc_stat[idx] = target[idx] * inner_share * (ri - (1.0 + inner_band))
        }
        else if (ri >= 1.0 - inner_band) {
            rc_stat[idx] = 0.0
        }
        else if (ri >= 1.0 - outer_band) {
            rc_stat[idx] = -target[idx] * inner_share * ((1.0 - inner_band) - ri)
        }
        else {
            rc_stat[idx] = -target[idx] * (inner_share * (outer_band - inner_band) + outer_share * ((1.0 - outer_band) - ri))
        }
    }

    rc_in  = quadsum((rc_stat :< 0.0) :* (-rc_stat))
    rc_out = quadsum((rc_stat :> 0.0) :* rc_stat)
    kappa = (prorated & rc_out > rc_in & rc_out > 0.0 ? max((0.0, min((1.0, rc_in / rc_out)))) : 1.0)
    rc_real = ((rc_stat :> 0.0) :* (kappa :* rc_stat)) + ((rc_stat :<= 0.0) :* rc_stat)
    margin_pre  = earned :* (1.0 :- admin) - claims
    margin_post = margin_pre + ra_total + hcrp_total + rc_real

    out.n_plans                    = np
    out.total_member_months        = total_mm
    out.state_avg_premium          = state_avg_prem
    out.adjusted_premium_base      = adj_base
    out.hcrp_charge_rate           = hcrp_rate
    out.ra_zero_sum_residual       = quadsum(ra_total)
    out.hcrp_zero_sum_residual     = quadsum(hcrp_total)
    out.rc_total_collections       = rc_in
    out.rc_total_statutory_payouts = rc_out
    out.rc_proration_factor        = kappa
    out.rc_net_fiscal_outlay       = quadsum(rc_real)
    out.plans = ESAcaPlanOut(np, 1)
    for (idx = 1; idx <= np; idx++) {
        out.plans[idx].plan_id               = plans[idx].plan_id
        out.plans[idx].market_share          = shares[idx]
        out.plans[idx].relative_risk_index   = rel_risk[idx]
        out.plans[idx].relative_rating_index = rel_rate[idx]
        out.plans[idx].ra_transfer_pmpm      = ra_pmpm[idx]
        out.plans[idx].ra_transfer_total     = ra_total[idx]
        out.plans[idx].hcrp_transfer_total   = hcrp_total[idx]
        out.plans[idx].rc_cost_ratio         = r_ratio[idx]
        out.plans[idx].rc_transfer_realized  = rc_real[idx]
        out.plans[idx].margin_pre_transfer   = margin_pre[idx]
        out.plans[idx].margin_post_transfer  = margin_post[idx]
    }
    return(out)
}

// ---------------------------------------------------------------------------
// 4. Analytic Identities: EFRSC (2013), Part D Kink & Notch Elasticity
// ---------------------------------------------------------------------------
struct ESGhQuad {
    real rowvector nodes
    real rowvector weights
}

struct ESGhQuad scalar es_gh_normal(real scalar m_order)
{
    struct ESGhQuad scalar q
    real matrix jm, v
    real rowvector lam
    real colvector ord_idx
    real scalar k

    jm = J(m_order, m_order, 0.0)
    for (k = 1; k <= m_order - 1; k++) {
        jm[k, k + 1] = sqrt(k / 2.0)
        jm[k + 1, k] = jm[k, k + 1]
    }
    symeigensystem(jm, v=., lam=.)
    ord_idx = order(lam', 1)
    q.nodes   = sqrt(2.0) :* lam[1, ord_idx]
    q.weights = v[1, ord_idx] :^ 2
    return(q)
}

struct ESMhRegime {
    string scalar label
    real rowvector plan_shares
    real rowvector plan_avg_costs
    real rowvector equilibrium_premiums
    real scalar mean_total_spending
    real scalar mean_certainty_equivalent
    real scalar social_welfare
}

void es_eval_efrsc_regime(
    real rowvector premiums,
    real rowvector coinsurance,
    real scalar mu_lambda,
    real scalar sigma_lambda,
    real scalar mu_omega,
    real scalar sigma_omega,
    real scalar rho,
    real scalar sigma_shock,
    real scalar risk_aversion,
    real scalar choice_scale,
    real scalar zero_omega,
    real rowvector lat_nodes,
    real rowvector lat_weights,
    real rowvector shock_nodes,
    real rowvector shock_weights,
    real rowvector shares_out,
    real rowvector avg_costs_out,
    real scalar mean_spending_out,
    real scalar mean_ce_out,
    real scalar social_welfare_out
)
{
    real scalar n_lat, n_shk, n_g, n_p, a_idx, b_idx, pos, j, chol_22, prem, alpha
    real colvector za_f, zb_f, w_lat, mu_l, om, log_mu_shift, m_max, lse, m_ce, lse_c
    real matrix lam, om_mat, m_star, oop, u, diff, scaled_u, ce_mat, exp_m, exp_ins
    real matrix scaled_ce, probs, wp
    real rowvector ins_tot

    n_lat = cols(lat_nodes)
    n_shk = cols(shock_nodes)
    n_g   = n_lat * n_lat
    n_p   = cols(premiums)

    za_f  = J(n_g, 1, 0.0)
    zb_f  = J(n_g, 1, 0.0)
    w_lat = J(n_g, 1, 0.0)
    pos = 0
    for (a_idx = 1; a_idx <= n_lat; a_idx++) {
        for (b_idx = 1; b_idx <= n_lat; b_idx++) {
            pos = pos + 1
            za_f[pos]  = lat_nodes[a_idx]
            zb_f[pos]  = lat_nodes[b_idx]
            w_lat[pos] = lat_weights[a_idx] * lat_weights[b_idx]
        }
    }

    chol_22 = sqrt(max((0.0, 1.0 - rho * rho)))
    mu_l = exp(mu_lambda :+ sigma_lambda :* za_f)
    if (zero_omega) {
        om = J(n_g, 1, 0.0)
    }
    else {
        om = exp(mu_omega :+ sigma_omega :* (rho :* za_f :+ chol_22 :* zb_f))
    }
    log_mu_shift = ln(mu_l) :- 0.5 * sigma_shock * sigma_shock
    lam = exp(J(1, n_shk, log_mu_shift) + J(n_g, 1, sigma_shock :* shock_nodes))
    om_mat = J(1, n_shk, om)

    ce_mat  = J(n_g, n_p, 0.0)
    exp_m   = J(n_g, n_p, 0.0)
    exp_ins = J(n_g, n_p, 0.0)

    for (j = 1; j <= n_p; j++) {
        alpha = coinsurance[j]
        prem  = premiums[j]
        m_star = es_max0_mat(lam + om_mat :* (1.0 - alpha))
        oop = alpha :* m_star
        if (zero_omega) {
            u = (-prem) :- oop
        }
        else {
            diff = m_star - lam
            u = diff - (diff :* diff) :/ (2.0 :* om_mat) :- prem :- oop
        }
        if (risk_aversion > 0.0) {
            scaled_u = (-risk_aversion) :* u
            m_max = rowmax(scaled_u)
            lse = m_max + ln(exp(scaled_u - J(1, n_shk, m_max)) * shock_weights')
            ce_mat[, j] = -lse :/ risk_aversion
        }
        else {
            ce_mat[, j] = u * shock_weights'
        }
        exp_m[, j]   = m_star * shock_weights'
        exp_ins[, j] = (m_star - oop) * shock_weights'
    }

    scaled_ce = ce_mat :/ choice_scale
    m_ce = rowmax(scaled_ce)
    lse_c = m_ce + ln(rowsum(exp(scaled_ce - J(1, n_p, m_ce))))
    probs = exp(scaled_ce - J(1, n_p, lse_c))

    wp = J(1, n_p, w_lat) :* probs
    shares_out = colsum(wp)
    ins_tot    = colsum(wp :* exp_ins)
    avg_costs_out = J(1, n_p, 0.0)
    for (j = 1; j <= n_p; j++) {
        if (shares_out[j] > 1e-12) {
            avg_costs_out[j] = ins_tot[j] / shares_out[j]
        }
    }
    mean_spending_out  = quadsum(wp :* exp_m)
    mean_ce_out        = quadsum(wp :* ce_mat)
    social_welfare_out = mean_ce_out + quadsum(shares_out :* (premiums - avg_costs_out))
}

struct ESMhRegime scalar es_summarize_efrsc(
    string scalar label,
    real rowvector base_prem,
    real rowvector coins,
    real scalar mu_lambda,
    real scalar sigma_lambda,
    real scalar mu_omega,
    real scalar sigma_omega,
    real scalar rho,
    real scalar sigma_shock,
    real scalar risk_aversion,
    real scalar choice_scale,
    real scalar zero_omega,
    real rowvector lat_nodes,
    real rowvector lat_weights,
    real rowvector shock_nodes,
    real rowvector shock_weights
)
{
    struct ESMhRegime scalar res
    real rowvector sh, ac, eq_p, sh_e, ac_e, act_idx
    real scalar em, ece, sw, it, diff, em_e, ece_e, sw_e

    sh = J(1, cols(base_prem), 0.0)
    ac = J(1, cols(base_prem), 0.0)
    em = 0.0
    ece = 0.0
    sw = 0.0
    es_eval_efrsc_regime(
        base_prem, coins, mu_lambda, sigma_lambda, mu_omega, sigma_omega, rho,
        sigma_shock, risk_aversion, choice_scale, zero_omega,
        lat_nodes, lat_weights, shock_nodes, shock_weights,
        sh, ac, em, ece, sw
    )

    eq_p = base_prem
    sh_e = sh
    ac_e = ac
    em_e = 0.0
    ece_e = 0.0
    sw_e = 0.0
    for (it = 1; it <= 250; it++) {
        es_eval_efrsc_regime(
            eq_p, coins, mu_lambda, sigma_lambda, mu_omega, sigma_omega, rho,
            sigma_shock, risk_aversion, choice_scale, zero_omega,
            lat_nodes, lat_weights, shock_nodes, shock_weights,
            sh_e, ac_e, em_e, ece_e, sw_e
        )
        act_idx = selectindex(sh_e :> 1e-6)
        if (cols(act_idx) > 0) {
            diff = max(abs(ac_e[act_idx] - eq_p[act_idx]))
            eq_p[act_idx] = 0.5 :* eq_p[act_idx] + 0.5 :* ac_e[act_idx]
        }
        else {
            diff = 0.0
        }
        if (diff <= 1e-11) break
    }

    res.label                     = label
    res.plan_shares               = sh
    res.plan_avg_costs            = ac
    res.equilibrium_premiums      = eq_p
    res.mean_total_spending       = em
    res.mean_certainty_equivalent = ece
    res.social_welfare            = sw
    return(res)
}

real scalar es_notch_g(real scalar eps, real scalar ln_r, real scalar ln_rho, real scalar rhs)
{
    real scalar h, t_rho, u, eu, t1, t2
    if (abs(eps - 1.0) < 1e-6) {
        h = eps - 1.0
        t_rho = -ln_rho + 0.5 * h * (ln_rho ^ 2) - ((h ^ 2) / 6.0) * (ln_rho ^ 3)
        u = ln_r / (1.0 + h)
        eu = u + 0.5 * h * (u ^ 2) + ((h ^ 2) / 6.0) * (u ^ 3) + ((h ^ 3) / 24.0) * (u ^ 4)
        return((t_rho - (1.0 + (1.0 + h) * eu)) - rhs)
    }
    t1 = exp(-(eps - 1.0) * ln_rho)
    t2 = eps * exp((1.0 - 1.0 / eps) * ln_r)
    return(((t1 - t2) / (eps - 1.0)) - rhs)
}

real scalar es_solve_notch_brent(
    real scalar z_star,
    real scalar dz,
    real scalar p1,
    real scalar p2,
    real scalar dT
)
{
    real scalar r, rho_p, dt, rhs, ln_r, ln_rho, a, b, fa, fb, c, fc, d, e, tol, m, p, q, r_b, s
    real scalar iter, eps_mach

    r = z_star / (z_star + dz)
    rho_p = p2 / p1
    dt = dT / (p1 * z_star)
    rhs = r * (dt - rho_p)
    ln_r = ln(r)
    ln_rho = ln(rho_p)

    b = -ln_r / ln_rho
    a = min((0.5 * b, max((-ln_r / 20.0, -ln_r / 500.0))))
    while (es_notch_g(a, ln_r, ln_rho, rhs) <= 0.0) {
        a = 0.5 * a
    }

    fa = es_notch_g(a, ln_r, ln_rho, rhs)
    fb = es_notch_g(b, ln_r, ln_rho, rhs)
    c = a
    fc = fa
    d = b - a
    e = d
    eps_mach = 2.220446049250313e-16

    for (iter = 1; iter <= 200; iter++) {
        if ((fb > 0.0 & fc > 0.0) | (fb < 0.0 & fc < 0.0)) {
            c = a
            fc = fa
            d = b - a
            e = d
        }
        if (abs(fc) < abs(fb)) {
            a = b; b = c; c = a
            fa = fb; fb = fc; fc = fa
        }
        tol = 2.0 * eps_mach * abs(b) + 0.5 * 1e-13
        m = 0.5 * (c - b)
        if (abs(m) <= tol | fb == 0.0) {
            return(b)
        }
        if (abs(e) >= tol & abs(fa) > abs(fb)) {
            s = fb / fa
            if (a == c) {
                p = 2.0 * m * s
                q = 1.0 - s
            }
            else {
                q = fa / fc
                r_b = fb / fc
                p = s * (2.0 * m * q * (q - r_b) - (b - a) * (r_b - 1.0))
                q = (q - 1.0) * (r_b - 1.0) * (s - 1.0)
            }
            if (p > 0.0) q = -q
            else p = -p
            if (2.0 * p < min((3.0 * m * q - abs(tol * q), abs(e * q)))) {
                e = d
                d = p / q
            }
            else {
                d = m
                e = d
            }
        }
        else {
            d = m
            e = d
        }
        a = b
        fa = fb
        if (abs(d) > tol) b = b + d
        else b = b + (m > 0.0 ? tol : -tol)
        fb = es_notch_g(b, ln_r, ln_rho, rhs)
    }
    return(b)
}

struct ESAnalyticOut {
    struct ESEfcWelfare scalar efc_cf
    real scalar actuarial_risk_transfer
    real scalar moral_hazard_surplus
    real scalar risk_protection_surplus
    real scalar net_ce_gain
    real scalar behavioral_insurer_cost_jump
    real scalar part_d_kink_spending
    real scalar part_d_at_kink
    struct ESMhRegime scalar mh_full
    struct ESMhRegime scalar mh_homog
    struct ESMhRegime scalar mh_zcorr
    struct ESMhRegime scalar mh_zmh
    real scalar smh_share
    real scalar smh_welfare_loss
    real scalar notch_structural_elasticity
    struct ESAcaSummary scalar aca_4
}

real scalar es_part_d_oop(real scalar m, real rowvector kinks, real rowvector rates)
{
    real scalar oop, prev, s
    oop = 0.0
    prev = 0.0
    for (s = 1; s <= cols(kinks); s++) {
        if (m <= kinks[s]) {
            return(oop + rates[s] * (m - prev))
        }
        oop = oop + rates[s] * (kinks[s] - prev)
        prev = kinks[s]
    }
    return(oop + rates[cols(rates)] * (m - prev))
}

struct ESAnalyticOut scalar es_compute_analytic_identities()
{
    struct ESAnalyticOut scalar out
    real scalar alpha_h, prem_h, alpha_l, prem_l, mu_l, sig2, om, psi, gen_diff
    real scalar best_u, best_m, s, lo_b, hi_b, m_c, diff, u_val
    real scalar idx_hi, idx_lo, dac_full, dac_homog
    real rowvector kinks, rates, bounds, base_prem, coins
    struct ESGhQuad scalar lat_q, shk_q
    struct ESAcaPlanInput colvector aca_p

    // 1. Exact linear EFC (2010) identity
    out.efc_cf = es_solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.25, 0.0, 0.0)

    // 2. Exact EFRSC (2013) linear coinsurance CE decomposition
    alpha_h = 0.15; prem_h = 2400.0
    alpha_l = 0.45; prem_l = 1400.0
    mu_l = 3000.0; sig2 = 600000.0; om = 500.0; psi = 2e-4
    out.actuarial_risk_transfer = (alpha_l - alpha_h) * mu_l
    gen_diff = (1.0 - alpha_h) ^ 2 - (1.0 - alpha_l) ^ 2
    out.moral_hazard_surplus = 0.5 * om * gen_diff
    out.risk_protection_surplus = 0.5 * psi * (alpha_l ^ 2 - alpha_h ^ 2) * sig2
    out.net_ce_gain = out.actuarial_risk_transfer + out.moral_hazard_surplus + ///
        out.risk_protection_surplus - (prem_h - prem_l)
    out.behavioral_insurer_cost_jump = om * gen_diff

    // 3. Exact 4-arm Medicare Part D optimal utilization at lam = 2300, om = 600
    kinks  = (275.0, 2510.0, 5726.25)
    rates  = (1.0, 0.25, 1.0, 0.05)
    bounds = (0.0, kinks, .)
    best_u = -1e300
    best_m = 0.0
    for (s = 1; s <= 4; s++) {
        lo_b = bounds[s]
        hi_b = bounds[s + 1]
        m_c = max((lo_b, 2300.0 + 600.0 * (1.0 - rates[s])))
        if (!missing(hi_b)) m_c = min((hi_b, m_c))
        diff = m_c - 2300.0
        u_val = diff - diff * diff / (2.0 * 600.0) - 400.0 - es_part_d_oop(m_c, kinks, rates)
        if (u_val > best_u + 1e-13 * (1.0 + abs(best_u))) {
            best_u = u_val
            best_m = m_c
        }
    }
    out.part_d_kink_spending = best_m
    out.part_d_at_kink = any(abs(best_m :- kinks) :<= 1e-11 :* rowmax((kinks', J(3, 1, 1.0)))')

    // 4. Exact Kleven & Waseem (2013) structural notch elasticity
    out.notch_structural_elasticity = es_solve_notch_brent(2500.0, 350.0, 0.25, 0.50, 40.0)

    // 5. Exact 4-plan ACA zero-sum transfer benchmark
    aca_p = ESAcaPlanInput(4, 1)
    aca_p[1].plan_id = "Bronze";   aca_p[1].member_months = 40000; aca_p[1].premium_pmpm = 350; aca_p[1].plrs = 0.78; aca_p[1].av = 0.60; aca_p[1].arf = 1.25; aca_p[1].idf = 1.00; aca_p[1].gcf = 1.00; aca_p[1].allowable_claims = 7500000;  aca_p[1].admin_ratio = 0.20; aca_p[1].hcrp_excess_claims = 50000
    aca_p[2].plan_id = "Silver";   aca_p[2].member_months = 50000; aca_p[2].premium_pmpm = 460; aca_p[2].plrs = 1.10; aca_p[2].av = 0.70; aca_p[2].arf = 1.35; aca_p[2].idf = 1.03; aca_p[2].gcf = 1.02; aca_p[2].allowable_claims = 18300000; aca_p[2].admin_ratio = 0.20; aca_p[2].hcrp_excess_claims = 150000
    aca_p[3].plan_id = "Gold";     aca_p[3].member_months = 20000; aca_p[3].premium_pmpm = 580; aca_p[3].plrs = 1.65; aca_p[3].av = 0.80; aca_p[3].arf = 1.50; aca_p[3].idf = 1.08; aca_p[3].gcf = 1.00; aca_p[3].allowable_claims = 12500000; aca_p[3].admin_ratio = 0.20; aca_p[3].hcrp_excess_claims = 600000
    aca_p[4].plan_id = "Platinum"; aca_p[4].member_months = 10000; aca_p[4].premium_pmpm = 720; aca_p[4].plrs = 2.10; aca_p[4].av = 0.90; aca_p[4].arf = 1.60; aca_p[4].idf = 1.15; aca_p[4].gcf = 0.98; aca_p[4].allowable_claims = 8800000;  aca_p[4].admin_ratio = 0.20; aca_p[4].hcrp_excess_claims = 400000
    out.aca_4 = es_simulate_aca_transfers(aca_p, 0.86, 1, 0.60, 0.03, 0.08, 0.50, 0.80, 0.20, 1)

    // 6. EFRSC (2013) 4-regime structural decomposition
    lat_q = es_gh_normal(7)
    shk_q = es_gh_normal(9)
    base_prem = (1500.0, 2600.0)
    coins     = (0.45, 0.15)
    out.mh_full  = es_summarize_efrsc("FullModel", base_prem, coins, 7.8, 0.6, 6.8, 0.7, 0.5, 0.4, 2e-4, 400.0, 0, lat_q.nodes, lat_q.weights, shk_q.nodes, shk_q.weights)
    out.mh_homog = es_summarize_efrsc("HomogeneousMoralHazard", base_prem, coins, 7.8, 0.6, 6.8 + 0.5 * 0.7 * 0.7, 0.0, 0.0, 0.4, 2e-4, 400.0, 0, lat_q.nodes, lat_q.weights, shk_q.nodes, shk_q.weights)
    out.mh_zcorr = es_summarize_efrsc("ZeroCorrelation", base_prem, coins, 7.8, 0.6, 6.8, 0.7, 0.0, 0.4, 2e-4, 400.0, 0, lat_q.nodes, lat_q.weights, shk_q.nodes, shk_q.weights)
    out.mh_zmh   = es_summarize_efrsc("ZeroMoralHazard", base_prem, coins, 7.8, 0.6, 6.8, 0.7, 0.5, 0.4, 2e-4, 400.0, 1, lat_q.nodes, lat_q.weights, shk_q.nodes, shk_q.weights)

    idx_hi = (out.mh_full.plan_avg_costs[2] >= out.mh_full.plan_avg_costs[1] ? 2 : 1)
    idx_lo = (idx_hi == 2 ? 1 : 2)
    dac_full  = out.mh_full.plan_avg_costs[idx_hi] - out.mh_full.plan_avg_costs[idx_lo]
    dac_homog = out.mh_homog.plan_avg_costs[idx_hi] - out.mh_homog.plan_avg_costs[idx_lo]
    out.smh_share = (abs(dac_full) > 1e-12 ? (dac_full - dac_homog) / dac_full : 0.0)
    out.smh_welfare_loss = out.mh_homog.social_welfare - out.mh_full.social_welfare
    return(out)
}

// ---------------------------------------------------------------------------
// 5. Dataset Orchestration & JSON File Writers
// ---------------------------------------------------------------------------
struct ESDatasetRun {
    real scalar n_rows
    struct ESEfcOut scalar efc
    struct ESBunchOut scalar bunching
    struct ESEfcOut scalar efc_ols
    real scalar has_ols
}

struct ESDatasetRun scalar es_run_dataset_mata(real scalar include_ols)
{
    struct ESDatasetRun scalar res
    real colvector enrolled, price, cost, instrument, spending

    enrolled   = st_data(., "enrolled")
    price      = st_data(., "price")
    cost       = st_data(., "cost")
    instrument = st_data(., "instrument")
    spending   = st_data(., "spending")

    res.n_rows   = rows(enrolled)
    res.efc      = es_estimate_efc(enrolled, price, cost, 1, instrument, 200)
    res.bunching = es_estimate_bunching(spending, 2500.0, 50.0, 1000.0, 4000.0, 2400.0, 2600.0, 7, 0.25, 1.00, 500, include_ols)
    res.has_ols  = include_ols
    if (include_ols) {
        res.efc_ols = es_estimate_efc(enrolled, price, cost, 0, J(0, 1, 0.0), 200)
    }
    return(res)
}

void es_push_bunching_check_vars(struct ESBunchOut scalar b)
{
    real scalar nb, k
    string scalar vname
    nb = rows(b.bin_centers)
    (void) st_addobs(nb)
    (void) st_addvar("double", "_es_b_count")
    (void) st_addvar("byte", "_es_b_excl")
    st_store(., "_es_b_count", b.bin_counts)
    st_store(., "_es_b_excl", b.bin_is_excl)
    for (k = 1; k <= 7; k++) {
        vname = "_es_b_u" + strofreal(k)
        (void) st_addvar("double", vname)
        st_store(., vname, b.bin_u :^ k)
    }
}

struct ESAcaSummary scalar es_run_real_aca_from_stata()
{
    real scalar n_p, idx, av_v, idf_v, mm_v, prem_v, plrs_v, arf_v, claims_v
    string colvector st_c, iss_c
    real colvector fp_c
    real rowvector avs, idfs
    struct ESAcaPlanInput colvector plans

    st_c  = st_sdata(., "statecode")
    iss_c = st_sdata(., "issuerid")
    fp_c  = st_data(., "_footprint")
    n_p   = rows(fp_c)
    avs   = (0.60, 0.70, 0.80, 0.90)
    idfs  = (1.00, 1.03, 1.08, 1.15)
    plans = ESAcaPlanInput(n_p, 1)
    for (idx = 1; idx <= n_p; idx++) {
        av_v     = avs[mod(idx - 1, 4) + 1]
        idf_v    = idfs[mod(idx - 1, 4) + 1]
        mm_v     = fp_c[idx] * 120.0
        prem_v   = 300.0 + 450.0 * (av_v - 0.50)
        plrs_v   = 0.75 + 1.35 * (av_v - 0.50) + 0.05 * mod(idx - 1, 3)
        arf_v    = 1.25 + 0.08 * mod(idx - 1, 4)
        claims_v = mm_v * prem_v * (0.76 + 0.04 * mod(idx - 1, 5))

        plans[idx].plan_id            = st_c[idx] + "-" + iss_c[idx]
        plans[idx].member_months      = mm_v
        plans[idx].premium_pmpm       = prem_v
        plans[idx].plrs               = plrs_v
        plans[idx].av                 = av_v
        plans[idx].arf                = arf_v
        plans[idx].idf                = idf_v
        plans[idx].gcf                = 1.0
        plans[idx].allowable_claims   = claims_v
        plans[idx].admin_ratio        = 0.20
        plans[idx].hcrp_excess_claims = 0.01 * claims_v
    }
    return(es_simulate_aca_transfers(plans, 0.86, 1, 0.60, 0.03, 0.08, 0.50, 0.80, 0.20, 1))
}

end

// ---------------------------------------------------------------------------
// 1. Parity Dataset Benchmark & Built-in Stata Cross-Checks (N = 5,000)
// ---------------------------------------------------------------------------
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        cd ..
    }
}

timer on 1
timer on 3
import delimited using "benchmarks/data/parity.csv", clear
timer off 3

timer on 4
mata:
p_run = es_run_dataset_mata(1)
p_ana = es_compute_analytic_identities()
end
timer off 4
timer off 1

quietly timer list 1
local p_total_ms = r(t1) * 1000.0
quietly timer list 3
local p_io_ms = r(t3) * 1000.0
quietly timer list 4
local p_comp_ms = r(t4) * 1000.0

// Built-in Stata cross-checks (outside timed benchmark window for fairness with Rust/Python/R)
quietly regress price instrument
local st_fs_f = e(F)
quietly regress price instrument, vce(robust)
local st_fs_rob_f = e(F)

quietly ivregress 2sls enrolled (price = instrument), vce(robust) small
local st_iv_ad    = _b[_cons]
local st_iv_bd    = _b[price]
local st_iv_bd_se = _se[price]
local st_iv_d_r2  = e(r2)

quietly ivregress 2sls cost (price = instrument) if enrolled == 1, vce(robust) small
local st_iv_ac    = _b[_cons]
local st_iv_bc    = _b[price]
local st_iv_bc_se = _se[price]
local st_iv_c_r2  = e(r2)

quietly regress enrolled price, vce(robust)
local st_ols_ad   = _b[_cons]
local st_ols_bd   = _b[price]
local st_ols_d_r2 = e(r2)

quietly regress cost price if enrolled == 1, vce(robust)
local st_ols_ac    = _b[_cons]
local st_ols_bc    = _b[price]
local st_ols_bc_se = _se[price]
local st_ols_c_r2  = e(r2)

// Built-in Stata cross-check on binned bunching polynomial OLS (outside timed run)
preserve
clear
mata: es_push_bunching_check_vars(p_run.bunching)
quietly regress _es_b_count _es_b_u1 _es_b_u2 _es_b_u3 _es_b_u4 _es_b_u5 _es_b_u6 _es_b_u7 if _es_b_excl == 0
local st_b_r2   = e(r2)
local st_b_rmse = e(rmse)
local st_b_df   = e(df_r)
restore

// Compute max discrepancy between Stata built-in `ivregress`/`regress` and Mata QR/2SLS
mata:
chk_iv_diff = max((
    abs(`st_iv_ad' - p_run.efc.demand_intercept),
    abs(`st_iv_bd' - p_run.efc.demand_slope),
    abs(`st_iv_ac' - p_run.efc.ac_intercept),
    abs(`st_iv_bc' - p_run.efc.ac_slope),
    abs(`st_iv_bc_se' - p_run.efc.ac_slope_se),
    abs(`st_iv_d_r2' - p_run.efc.demand_r2),
    abs(`st_iv_c_r2' - p_run.efc.ac_r2),
    abs(`st_fs_f' - p_run.efc.first_stage_f),
    abs(`st_fs_rob_f' - p_run.efc.first_stage_robust_f)
))
chk_ols_diff = max((
    abs(`st_ols_ad' - p_run.efc_ols.demand_intercept),
    abs(`st_ols_bd' - p_run.efc_ols.demand_slope),
    abs(`st_ols_ac' - p_run.efc_ols.ac_intercept),
    abs(`st_ols_bc' - p_run.efc_ols.ac_slope),
    abs(`st_ols_bc_se' - p_run.efc_ols.ac_slope_se),
    abs(`st_ols_d_r2' - p_run.efc_ols.demand_r2),
    abs(`st_ols_c_r2' - p_run.efc_ols.ac_r2)
))
chk_bunch_diff = max((
    abs(`st_b_r2' - p_run.bunching.r_squared),
    abs(`st_b_rmse' - p_run.bunching.rmse),
    abs(`st_b_df' - p_run.bunching.df)
))
end

// ---------------------------------------------------------------------------
// 2. Scale Dataset Benchmark (N = 100,000: cold + up to 3 warm runs)
// ---------------------------------------------------------------------------
timer clear 2
timer clear 5
timer clear 6
set seed 42

timer on 2
timer on 5
import delimited using "benchmarks/data/scale.csv", clear
timer off 5
timer on 6
mata:
s_run = es_run_dataset_mata(0)
end
timer off 6
timer off 2

quietly timer list 2
local s_cold_ms = r(t2) * 1000.0
quietly timer list 5
local s_cold_io_ms = r(t5) * 1000.0
quietly timer list 6
local s_cold_comp_ms = r(t6) * 1000.0

local max_warm = 3
local warm_e2e_list ""
local warm_comp_list ""
local total_scale_ms = `s_cold_ms'
local n_warm = 0
local scale_note ""

forvalues r = 1/`max_warm' {
    if `r' > 1 {
        if (`total_scale_ms' + `s_cold_ms' > 50000.0) {
            local scale_note "Capped warm scale repetitions to `n_warm' of `max_warm' (full 100,000 rows processed) to stay cleanly within 60s Stata SE timeout"
            continue, break
        }
    }
    timer clear 7
    timer clear 8
    set seed 42
    timer on 7
    import delimited using "benchmarks/data/scale.csv", clear
    timer on 8
    mata: s_warm_tmp = es_run_dataset_mata(0)
    timer off 8
    timer off 7
    quietly timer list 7
    local w_e2e = r(t7) * 1000.0
    quietly timer list 8
    local w_cmp = r(t8) * 1000.0
    local total_scale_ms = `total_scale_ms' + `w_e2e'
    local n_warm = `r'
    local warm_e2e_list "`warm_e2e_list' `w_e2e'"
    local warm_comp_list "`warm_comp_list' `w_cmp'"
}

mata:
w_e2e_v  = strtoreal(tokens(st_local("warm_e2e_list")))'
w_comp_v = strtoreal(tokens(st_local("warm_comp_list")))'
s_med_ms      = es_median_vec(w_e2e_v)
s_comp_med_ms = es_median_vec(w_comp_v)
s_min_ms      = min(w_e2e_v)
s_max_ms      = max(w_e2e_v)
end

// ---------------------------------------------------------------------------
// 3. Optional Real CMS ACA Marketplace PUF Check ($REAL_DATA_DIR)
// ---------------------------------------------------------------------------
local has_real_aca = 0
local real_aca_path ""
local real_dir : env REAL_DATA_DIR
if `"`real_dir'"' != "" {
    local cand "`real_dir'/aca_marketplace_puf_real.csv"
    capture confirm file "`cand'"
    if _rc == 0 {
        local has_real_aca = 1
        local real_aca_path "`cand'"
    }
}
if `has_real_aca' == 0 {
    foreach fallback_puf in "/tmp/rust-econ-fleet/real_data/aca_marketplace_puf_real.csv" "/Volumes/mm4ssd/rust-econ-fleet/real_data/aca_marketplace_puf_real.csv" {
        capture confirm file "`fallback_puf'"
        if _rc == 0 {
            local has_real_aca = 1
            local real_aca_path "`fallback_puf'"
            continue, break
        }
    }
}

if `has_real_aca' == 1 {
    timer clear 9
    timer on 9
    import delimited using "`real_aca_path'", stringcols(_all) clear
    quietly replace statecode = strtrim(statecode)
    quietly replace issuerid = strtrim(issuerid)
    quietly replace serviceareaid = strtrim(serviceareaid)
    quietly keep if statecode != "" & issuerid != "" & serviceareaid != ""
    gen long _one = 1
    collapse (sum) _footprint = _one, by(statecode issuerid)
    gsort -_footprint statecode issuerid
    if _N > 12 keep in 1/12
    mata: real_aca = es_run_real_aca_from_stata()
    timer off 9
    quietly timer list 9
    local real_aca_ms = r(t9) * 1000.0
}

// ---------------------------------------------------------------------------
// 4. Write Valid RFC-8259 JSON via Stata `file open` / `file write`
// ---------------------------------------------------------------------------
local stata_ver = c(stata_version)
local stata_born "`c(born_date)'"

mata:
st_local("ES_stata_ver", es_jstr("`stata_ver'"))
st_local("ES_stata_born", es_jstr("`stata_born'"))
st_local("ES_parity_ms", es_jnum(`p_total_ms'))
st_local("ES_parity_io_ms", es_jnum(`p_io_ms'))
st_local("ES_parity_comp_ms", es_jnum(`p_comp_ms'))
st_local("ES_scale_ms_med", es_jnum(s_med_ms))
st_local("ES_scale_comp_med", es_jnum(s_comp_med_ms))
st_local("ES_scale_cold_ms", es_jnum(`s_cold_ms'))
st_local("ES_scale_cold_io", es_jnum(`s_cold_io_ms'))
st_local("ES_scale_cold_cmp", es_jnum(`s_cold_comp_ms'))
st_local("ES_scale_min_ms", es_jnum(s_min_ms))
st_local("ES_scale_max_ms", es_jnum(s_max_ms))
st_local("ES_scale_warm_json", es_jnum_list(w_e2e_v))
st_local("ES_scale_wcmp_json", es_jnum_list(w_comp_v))
st_local("ES_scale_n", es_jint(s_run.n_rows))
st_local("ES_scale_note", es_jstr(st_local("scale_note")))

st_local("ES_chk_iv_diff", es_jnum(chk_iv_diff))
st_local("ES_chk_ols_diff", es_jnum(chk_ols_diff))
st_local("ES_chk_bunch_diff", es_jnum(chk_bunch_diff))
st_local("ES_chk_fs_f", es_jnum(`st_fs_f'))
st_local("ES_chk_fs_rob_f", es_jnum(`st_fs_rob_f'))
st_local("ES_chk_iv_bc", es_jnum(`st_iv_bc'))
st_local("ES_chk_iv_bc_se", es_jnum(`st_iv_bc_se'))
st_local("ES_chk_ols_bc", es_jnum(`st_ols_bc'))
st_local("ES_chk_ols_bc_se", es_jnum(`st_ols_bc_se'))
st_local("ES_chk_b_r2", es_jnum(`st_b_r2'))
st_local("ES_chk_b_rmse", es_jnum(`st_b_rmse'))
st_local("ES_chk_b_df", es_jint(`st_b_df'))
end

if `has_real_aca' == 1 {
    mata: st_local("ES_real_aca_input", es_jstr("`real_aca_path'"))
    mata: st_local("ES_real_aca_ms", es_jnum(`real_aca_ms'))
}

// Helper program to emit EFC object using Stata `file write`
capture program drop es_emit_efc
program define es_emit_efc
    args fh indent prefix
    file write `fh' `"`indent'"n_obs": ${`prefix'_n_obs},"' _n
    file write `fh' `"`indent'"n_enrolled": ${`prefix'_n_enr},"' _n
    file write `fh' `"`indent'"used_iv": ${`prefix'_used_iv},"' _n
    file write `fh' `"`indent'"demand_intercept": ${`prefix'_d_int},"' _n
    file write `fh' `"`indent'"demand_slope": ${`prefix'_d_slp},"' _n
    file write `fh' `"`indent'"ac_intercept": ${`prefix'_c_int},"' _n
    file write `fh' `"`indent'"ac_slope": ${`prefix'_c_slp},"' _n
    file write `fh' `"`indent'"demand_r2": ${`prefix'_d_r2},"' _n
    file write `fh' `"`indent'"ac_r2": ${`prefix'_c_r2},"' _n
    file write `fh' `"`indent'"first_stage_f": ${`prefix'_fs_f},"' _n
    file write `fh' `"`indent'"first_stage_robust_f": ${`prefix'_fs_rf},"' _n
    file write `fh' `"`indent'"first_stage_p_value": ${`prefix'_fs_p},"' _n
    file write `fh' `"`indent'"selection_regime": ${`prefix'_sel_r},"' _n
    file write `fh' `"`indent'"eq_regime": ${`prefix'_eq_r},"' _n
    file write `fh' `"`indent'"eff_regime": ${`prefix'_eff_r},"' _n
    file write `fh' `"`indent'"ac_slope_at_eq": ${`prefix'_c_seq},"' _n
    file write `fh' `"`indent'"ac_slope_se": ${`prefix'_c_se},"' _n
    file write `fh' `"`indent'"ac_slope_boot_se": ${`prefix'_c_bse},"' _n
    file write `fh' `"`indent'"p_eq": ${`prefix'_p_eq},"' _n
    file write `fh' `"`indent'"p_eq_se": ${`prefix'_p_eq_se},"' _n
    file write `fh' `"`indent'"p_eq_boot_se": ${`prefix'_peq_bse},"' _n
    file write `fh' `"`indent'"q_eq": ${`prefix'_q_eq},"' _n
    file write `fh' `"`indent'"q_eq_se": ${`prefix'_q_eq_se},"' _n
    file write `fh' `"`indent'"p_eff": ${`prefix'_p_eff},"' _n
    file write `fh' `"`indent'"p_eff_se": ${`prefix'_peff_se},"' _n
    file write `fh' `"`indent'"q_eff": ${`prefix'_q_eff},"' _n
    file write `fh' `"`indent'"q_eff_se": ${`prefix'_qeff_se},"' _n
    file write `fh' `"`indent'"mc_at_eq": ${`prefix'_mc_eq},"' _n
    file write `fh' `"`indent'"welfare_loss": ${`prefix'_wl},"' _n
    file write `fh' `"`indent'"welfare_loss_se": ${`prefix'_wl_se},"' _n
    file write `fh' `"`indent'"welfare_loss_boot_se": ${`prefix'_wl_bse},"' _n
    file write `fh' `"`indent'"welfare_loss_p_value": ${`prefix'_wl_p},"' _n
    file write `fh' `"`indent'"optimal_subsidy": ${`prefix'_sopt},"' _n
    file write `fh' `"`indent'"optimal_subsidy_se": ${`prefix'_sopt_se},"' _n
    file write `fh' `"`indent'"optimal_subsidy_boot_se": ${`prefix'_sopt_bse},"' _n
    file write `fh' `"`indent'"second_best_subsidy": ${`prefix'_sb_sub}"' _n
end

capture program drop es_emit_bunching
program define es_emit_bunching
    args fh indent prefix
    file write `fh' `"`indent'"total_in_window": ${`prefix'_tot_w},"' _n
    file write `fh' `"`indent'"n_bins": ${`prefix'_n_bins},"' _n
    file write `fh' `"`indent'"n_included_bins": ${`prefix'_n_inc},"' _n
    file write `fh' `"`indent'"n_excluded_bins": ${`prefix'_n_exc},"' _n
    file write `fh' `"`indent'"df": ${`prefix'_df},"' _n
    file write `fh' `"`indent'"r_squared": ${`prefix'_r2},"' _n
    file write `fh' `"`indent'"rmse": ${`prefix'_rmse},"' _n
    file write `fh' `"`indent'"poly_coeffs": ${`prefix'_poly},"' _n
    file write `fh' `"`indent'"integration_shift_factor": ${`prefix'_ishift},"' _n
    file write `fh' `"`indent'"mass_conservation_error": ${`prefix'_merr},"' _n
    file write `fh' `"`indent'"excess_count": ${`prefix'_ex_cnt},"' _n
    file write `fh' `"`indent'"counterfactual_height": ${`prefix'_cf_h0},"' _n
    file write `fh' `"`indent'"excess_mass_b": ${`prefix'_b_hat},"' _n
    file write `fh' `"`indent'"delta_z": ${`prefix'_dz},"' _n
    file write `fh' `"`indent'"elasticity_exact": ${`prefix'_el_ex},"' _n
    file write `fh' `"`indent'"elasticity_linear": ${`prefix'_el_lin},"' _n
    file write `fh' `"`indent'"elasticity_dynamic": ${`prefix'_el_dyn},"' _n
    file write `fh' `"`indent'"se_b": ${`prefix'_se_b},"' _n
    file write `fh' `"`indent'"se_elasticity_exact": ${`prefix'_se_ex},"' _n
    file write `fh' `"`indent'"se_elasticity_linear": ${`prefix'_se_lin},"' _n
    file write `fh' `"`indent'"t_stat_b": ${`prefix'_t_b},"' _n
    file write `fh' `"`indent'"p_value_b": ${`prefix'_p_b},"' _n
    file write `fh' `"`indent'"p_value_elasticity_exact": ${`prefix'_p_ex},"' _n
    file write `fh' `"`indent'"bootstrap_valid_reps": ${`prefix'_b_ok},"' _n
    file write `fh' `"`indent'"bootstrap_failed_reps": ${`prefix'_b_fail},"' _n
    file write `fh' `"`indent'"iterative_excess_count": ${`prefix'_it_ex},"' _n
    file write `fh' `"`indent'"iterative_shift_factor": ${`prefix'_it_sh},"' _n
    file write `fh' `"`indent'"iterative_convergence_iters": ${`prefix'_it_n},"' _n
    file write `fh' `"`indent'"closed_vs_iterative_diff": ${`prefix'_it_dif}"' _n
end

capture program drop es_emit_mh_regime
program define es_emit_mh_regime
    args fh indent prefix
    file write `fh' `"`indent'"label": ${`prefix'_lbl},"' _n
    file write `fh' `"`indent'"plan_shares": ${`prefix'_sh},"' _n
    file write `fh' `"`indent'"plan_avg_costs": ${`prefix'_ac},"' _n
    file write `fh' `"`indent'"equilibrium_premiums": ${`prefix'_eqp},"' _n
    file write `fh' `"`indent'"mean_total_spending": ${`prefix'_msp},"' _n
    file write `fh' `"`indent'"mean_certainty_equivalent": ${`prefix'_mce},"' _n
    file write `fh' `"`indent'"social_welfare": ${`prefix'_sw}"' _n
end

capture program drop es_emit_aca
program define es_emit_aca
    args fh indent prefix
    local np = ${`prefix'_np}
    file write `fh' `"`indent'"n_plans": ${`prefix'_np},"' _n
    file write `fh' `"`indent'"total_member_months": ${`prefix'_tmm},"' _n
    file write `fh' `"`indent'"state_avg_premium": ${`prefix'_sap},"' _n
    file write `fh' `"`indent'"adjusted_premium_base": ${`prefix'_apb},"' _n
    file write `fh' `"`indent'"hcrp_charge_rate": ${`prefix'_hcr},"' _n
    file write `fh' `"`indent'"ra_zero_sum_residual": ${`prefix'_raz},"' _n
    file write `fh' `"`indent'"hcrp_zero_sum_residual": ${`prefix'_hcz},"' _n
    file write `fh' `"`indent'"rc_total_collections": ${`prefix'_rcc},"' _n
    file write `fh' `"`indent'"rc_total_statutory_payouts": ${`prefix'_rcp},"' _n
    file write `fh' `"`indent'"rc_proration_factor": ${`prefix'_rck},"' _n
    file write `fh' `"`indent'"rc_net_fiscal_outlay": ${`prefix'_rcn},"' _n
    file write `fh' `"`indent'"plan_transfers": ["' _n
    forvalues i = 1/`np' {
        local comma ","
        if `i' == `np' local comma ""
        file write `fh' `"`indent'  {"' _n
        file write `fh' `"`indent'    "plan_id": ${`prefix'_p`i'_id},"' _n
        file write `fh' `"`indent'    "market_share": ${`prefix'_p`i'_sh},"' _n
        file write `fh' `"`indent'    "relative_risk_index": ${`prefix'_p`i'_rrk},"' _n
        file write `fh' `"`indent'    "relative_rating_index": ${`prefix'_p`i'_rrt},"' _n
        file write `fh' `"`indent'    "ra_transfer_pmpm": ${`prefix'_p`i'_rap},"' _n
        file write `fh' `"`indent'    "ra_transfer_total": ${`prefix'_p`i'_rat},"' _n
        file write `fh' `"`indent'    "hcrp_transfer_total": ${`prefix'_p`i'_hct},"' _n
        file write `fh' `"`indent'    "rc_cost_ratio": ${`prefix'_p`i'_rcr},"' _n
        file write `fh' `"`indent'    "rc_transfer_realized": ${`prefix'_p`i'_rcx},"' _n
        file write `fh' `"`indent'    "margin_pre_transfer": ${`prefix'_p`i'_m0},"' _n
        file write `fh' `"`indent'    "margin_post_transfer": ${`prefix'_p`i'_m1}"' _n
        file write `fh' `"`indent'  }`comma'"' _n
    }
    file write `fh' `"`indent']"' _n
end

// Export Mata structs to short E_* globals (all <= 16 chars, well under Stata's 32-char limit)
mata:
void es_export_efc_globals(string scalar prefix, struct ESEfcOut scalar e)
{
    st_global(prefix + "_n_obs",    es_jint(e.n_obs))
    st_global(prefix + "_n_enr",    es_jint(e.n_enrolled))
    st_global(prefix + "_used_iv",  es_jbool(e.used_iv))
    st_global(prefix + "_d_int",    es_jnum(e.demand_intercept))
    st_global(prefix + "_d_slp",    es_jnum(e.demand_slope))
    st_global(prefix + "_c_int",    es_jnum(e.ac_intercept))
    st_global(prefix + "_c_slp",    es_jnum(e.ac_slope))
    st_global(prefix + "_d_r2",     es_jnum(e.demand_r2))
    st_global(prefix + "_c_r2",     es_jnum(e.ac_r2))
    st_global(prefix + "_fs_f",     es_jnum(e.first_stage_f))
    st_global(prefix + "_fs_rf",    es_jnum(e.first_stage_robust_f))
    st_global(prefix + "_fs_p",     es_jnum(e.first_stage_p_value))
    st_global(prefix + "_sel_r",    es_jstr(e.selection_regime))
    st_global(prefix + "_eq_r",     es_jstr(e.eq_regime))
    st_global(prefix + "_eff_r",    es_jstr(e.eff_regime))
    st_global(prefix + "_c_seq",    es_jnum(e.ac_slope_at_eq))
    st_global(prefix + "_c_se",     es_jnum(e.ac_slope_se))
    st_global(prefix + "_c_bse",    es_jnum(e.ac_slope_boot_se))
    st_global(prefix + "_p_eq",     es_jnum(e.p_eq))
    st_global(prefix + "_p_eq_se",  es_jnum(e.p_eq_se))
    st_global(prefix + "_peq_bse",  es_jnum(e.p_eq_boot_se))
    st_global(prefix + "_q_eq",     es_jnum(e.q_eq))
    st_global(prefix + "_q_eq_se",  es_jnum(e.q_eq_se))
    st_global(prefix + "_p_eff",    es_jnum(e.p_eff))
    st_global(prefix + "_peff_se",  es_jnum(e.p_eff_se))
    st_global(prefix + "_q_eff",    es_jnum(e.q_eff))
    st_global(prefix + "_qeff_se",  es_jnum(e.q_eff_se))
    st_global(prefix + "_mc_eq",    es_jnum(e.mc_at_eq))
    st_global(prefix + "_wl",       es_jnum(e.welfare_loss))
    st_global(prefix + "_wl_se",    es_jnum(e.welfare_loss_se))
    st_global(prefix + "_wl_bse",   es_jnum(e.welfare_loss_boot_se))
    st_global(prefix + "_wl_p",     es_jnum(e.welfare_loss_p_value))
    st_global(prefix + "_sopt",     es_jnum(e.optimal_subsidy))
    st_global(prefix + "_sopt_se",  es_jnum(e.optimal_subsidy_se))
    st_global(prefix + "_sopt_bse", es_jnum(e.optimal_subsidy_boot_se))
    st_global(prefix + "_sb_sub",   es_jnum(e.second_best_subsidy))
}

void es_export_bunching_globals(string scalar prefix, struct ESBunchOut scalar b)
{
    st_global(prefix + "_tot_w",  es_jnum(b.total_in_window))
    st_global(prefix + "_n_bins", es_jint(b.n_bins))
    st_global(prefix + "_n_inc",  es_jint(b.n_included_bins))
    st_global(prefix + "_n_exc",  es_jint(b.n_excluded_bins))
    st_global(prefix + "_df",     es_jint(b.df))
    st_global(prefix + "_r2",     es_jnum(b.r_squared))
    st_global(prefix + "_rmse",   es_jnum(b.rmse))
    st_global(prefix + "_poly",   es_jnum_list(b.poly_coeffs))
    st_global(prefix + "_ishift", es_jnum(b.integration_shift_factor))
    st_global(prefix + "_merr",   es_jnum(b.mass_conservation_error))
    st_global(prefix + "_ex_cnt", es_jnum(b.excess_count))
    st_global(prefix + "_cf_h0",  es_jnum(b.counterfactual_height))
    st_global(prefix + "_b_hat",  es_jnum(b.excess_mass_b))
    st_global(prefix + "_dz",     es_jnum(b.delta_z))
    st_global(prefix + "_el_ex",  es_jnum(b.elasticity_exact))
    st_global(prefix + "_el_lin", es_jnum(b.elasticity_linear))
    st_global(prefix + "_el_dyn", es_jnum(b.elasticity_dynamic))
    st_global(prefix + "_se_b",   es_jnum(b.se_b))
    st_global(prefix + "_se_ex",  es_jnum(b.se_elasticity_exact))
    st_global(prefix + "_se_lin", es_jnum(b.se_elasticity_linear))
    st_global(prefix + "_t_b",    es_jnum(b.t_stat_b))
    st_global(prefix + "_p_b",    es_jnum(b.p_value_b))
    st_global(prefix + "_p_ex",   es_jnum(b.p_value_elasticity_exact))
    st_global(prefix + "_b_ok",   es_jint(b.bootstrap_valid_reps))
    st_global(prefix + "_b_fail", es_jint(b.bootstrap_failed_reps))
    st_global(prefix + "_it_ex",  es_jnum(b.iterative_excess_count))
    st_global(prefix + "_it_sh",  es_jnum(b.iterative_shift_factor))
    st_global(prefix + "_it_n",   es_jint(b.iterative_convergence_iters))
    st_global(prefix + "_it_dif", es_jnum(b.closed_vs_iterative_diff))
}

void es_export_mh_globals(string scalar prefix, struct ESMhRegime scalar r)
{
    st_global(prefix + "_lbl", es_jstr(r.label))
    st_global(prefix + "_sh",  es_jnum_list(r.plan_shares))
    st_global(prefix + "_ac",  es_jnum_list(r.plan_avg_costs))
    st_global(prefix + "_eqp", es_jnum_list(r.equilibrium_premiums))
    st_global(prefix + "_msp", es_jnum(r.mean_total_spending))
    st_global(prefix + "_mce", es_jnum(r.mean_certainty_equivalent))
    st_global(prefix + "_sw",  es_jnum(r.social_welfare))
}

void es_export_aca_globals(string scalar prefix, struct ESAcaSummary scalar a)
{
    real scalar idx, np
    string scalar pstr
    np = rows(a.plans)
    st_global(prefix + "_np",   es_jint(a.n_plans))
    st_global(prefix + "_tmm",  es_jnum(a.total_member_months))
    st_global(prefix + "_sap",  es_jnum(a.state_avg_premium))
    st_global(prefix + "_apb",  es_jnum(a.adjusted_premium_base))
    st_global(prefix + "_hcr",  es_jnum(a.hcrp_charge_rate))
    st_global(prefix + "_raz",  es_jnum(a.ra_zero_sum_residual))
    st_global(prefix + "_hcz",  es_jnum(a.hcrp_zero_sum_residual))
    st_global(prefix + "_rcc",  es_jnum(a.rc_total_collections))
    st_global(prefix + "_rcp",  es_jnum(a.rc_total_statutory_payouts))
    st_global(prefix + "_rck",  es_jnum(a.rc_proration_factor))
    st_global(prefix + "_rcn",  es_jnum(a.rc_net_fiscal_outlay))
    for (idx = 1; idx <= np; idx++) {
        pstr = prefix + "_p" + strofreal(idx)
        st_global(pstr + "_id",  es_jstr(a.plans[idx].plan_id))
        st_global(pstr + "_sh",  es_jnum(a.plans[idx].market_share))
        st_global(pstr + "_rrk", es_jnum(a.plans[idx].relative_risk_index))
        st_global(pstr + "_rrt", es_jnum(a.plans[idx].relative_rating_index))
        st_global(pstr + "_rap", es_jnum(a.plans[idx].ra_transfer_pmpm))
        st_global(pstr + "_rat", es_jnum(a.plans[idx].ra_transfer_total))
        st_global(pstr + "_hct", es_jnum(a.plans[idx].hcrp_transfer_total))
        st_global(pstr + "_rcr", es_jnum(a.plans[idx].rc_cost_ratio))
        st_global(pstr + "_rcx", es_jnum(a.plans[idx].rc_transfer_realized))
        st_global(pstr + "_m0",  es_jnum(a.plans[idx].margin_pre_transfer))
        st_global(pstr + "_m1",  es_jnum(a.plans[idx].margin_post_transfer))
    }
}

st_global("E_p_nrows", es_jint(p_run.n_rows))
es_export_efc_globals("E_pe", p_run.efc)
es_export_bunching_globals("E_pb", p_run.bunching)
es_export_efc_globals("E_po", p_run.efc_ols)

st_global("E_cf_peq",  es_jnum(p_ana.efc_cf.p_eq))
st_global("E_cf_qeq",  es_jnum(p_ana.efc_cf.q_eq))
st_global("E_cf_peff", es_jnum(p_ana.efc_cf.p_eff))
st_global("E_cf_qeff", es_jnum(p_ana.efc_cf.q_eff))
st_global("E_cf_dw",   es_jnum(p_ana.efc_cf.welfare_loss))
st_global("E_cf_sopt", es_jnum(p_ana.efc_cf.optimal_subsidy))

st_global("E_mh_art",   es_jnum(p_ana.actuarial_risk_transfer))
st_global("E_mh_mhs",   es_jnum(p_ana.moral_hazard_surplus))
st_global("E_mh_rps",   es_jnum(p_ana.risk_protection_surplus))
st_global("E_mh_nce",   es_jnum(p_ana.net_ce_gain))
st_global("E_mh_bcj",   es_jnum(p_ana.behavioral_insurer_cost_jump))
st_global("E_mh_pdk",   es_jnum(p_ana.part_d_kink_spending))
st_global("E_mh_pdatk", es_jbool(p_ana.part_d_at_kink))

es_export_mh_globals("E_mf", p_ana.mh_full)
es_export_mh_globals("E_mh", p_ana.mh_homog)
es_export_mh_globals("E_mz", p_ana.mh_zcorr)
es_export_mh_globals("E_mm", p_ana.mh_zmh)
st_global("E_smh_sh", es_jnum(p_ana.smh_share))
st_global("E_smh_wl", es_jnum(p_ana.smh_welfare_loss))
st_global("E_notch",  es_jnum(p_ana.notch_structural_elasticity))
es_export_aca_globals("E_a4", p_ana.aca_4)

st_global("E_s_nrows", es_jint(s_run.n_rows))
es_export_efc_globals("E_se", s_run.efc)
es_export_bunching_globals("E_sb", s_run.bunching)
end

if `has_real_aca' == 1 {
    mata: es_export_aca_globals("E_ra", real_aca)
}

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
file write fh `"{"' _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": `ES_stata_ver',"' _n
file write fh `"  "stata_born_date": `ES_stata_born',"' _n
file write fh `"  "seed": 42,"' _n
file write fh `"  "parity_ms": `ES_parity_ms',"' _n
file write fh `"  "parity_io_ms": `ES_parity_io_ms',"' _n
file write fh `"  "parity_compute_ms": `ES_parity_comp_ms',"' _n
file write fh `"  "scale_ms_median": `ES_scale_ms_med',"' _n
file write fh `"  "scale_compute_ms_median": `ES_scale_comp_med',"' _n
file write fh `"  "scale_cold_ms": `ES_scale_cold_ms',"' _n
file write fh `"  "scale_runs": `n_warm',"' _n
file write fh `"  "scale_runs_ms": `ES_scale_warm_json',"' _n
file write fh `"  "scale_n": `ES_scale_n',"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": `ES_scale_note',"' _n
}
file write fh `"  "parity_metrics": {"' _n
file write fh `"    "n_rows": ${E_p_nrows},"' _n
file write fh `"    "efc": {"' _n
es_emit_efc fh "      " "E_pe"
file write fh `"    },"' _n
file write fh `"    "bunching": {"' _n
es_emit_bunching fh "      " "E_pb"
file write fh `"    },"' _n
file write fh `"    "efc_ols": {"' _n
es_emit_efc fh "      " "E_po"
file write fh `"    },"' _n
file write fh `"    "analytic_identities": {"' _n
file write fh `"      "efc_closed_form": {"' _n
file write fh `"        "p_eq": ${E_cf_peq},"' _n
file write fh `"        "q_eq": ${E_cf_qeq},"' _n
file write fh `"        "p_eff": ${E_cf_peff},"' _n
file write fh `"        "q_eff": ${E_cf_qeff},"' _n
file write fh `"        "welfare_loss": ${E_cf_dw},"' _n
file write fh `"        "optimal_subsidy": ${E_cf_sopt}"' _n
file write fh `"      },"' _n
file write fh `"      "moral_hazard_linear_ce": {"' _n
file write fh `"        "actuarial_risk_transfer": ${E_mh_art},"' _n
file write fh `"        "moral_hazard_surplus": ${E_mh_mhs},"' _n
file write fh `"        "risk_protection_surplus": ${E_mh_rps},"' _n
file write fh `"        "net_ce_gain": ${E_mh_nce},"' _n
file write fh `"        "behavioral_insurer_cost_jump": ${E_mh_bcj},"' _n
file write fh `"        "part_d_kink_spending": ${E_mh_pdk},"' _n
file write fh `"        "part_d_at_kink": ${E_mh_pdatk}"' _n
file write fh `"      },"' _n
file write fh `"      "moral_hazard_decomposition": {"' _n
file write fh `"        "full_model": {"' _n
es_emit_mh_regime fh "          " "E_mf"
file write fh `"        },"' _n
file write fh `"        "homogeneous_omega": {"' _n
es_emit_mh_regime fh "          " "E_mh"
file write fh `"        },"' _n
file write fh `"        "zero_correlation": {"' _n
es_emit_mh_regime fh "          " "E_mz"
file write fh `"        },"' _n
file write fh `"        "zero_moral_hazard": {"' _n
es_emit_mh_regime fh "          " "E_mm"
file write fh `"        },"' _n
file write fh `"        "selection_on_moral_hazard_share": ${E_smh_sh},"' _n
file write fh `"        "smh_welfare_loss": ${E_smh_wl}"' _n
file write fh `"      },"' _n
file write fh `"      "notch_structural_elasticity": ${E_notch},"' _n
file write fh `"      "aca_four_plan_transfers": {"' _n
es_emit_aca fh "        " "E_a4"
file write fh `"      }"' _n
file write fh `"    },"' _n
file write fh `"    "io_ms": `ES_parity_io_ms',"' _n
file write fh `"    "compute_ms": `ES_parity_comp_ms',"' _n
file write fh `"    "elapsed_ms": `ES_parity_ms'"' _n
file write fh `"  },"' _n

file write fh `"  "scale_metrics": {"' _n
file write fh `"    "n_rows": ${E_s_nrows},"' _n
file write fh `"    "efc": {"' _n
es_emit_efc fh "      " "E_se"
file write fh `"    },"' _n
file write fh `"    "bunching": {"' _n
es_emit_bunching fh "      " "E_sb"
file write fh `"    },"' _n
file write fh `"    "cold_ms": `ES_scale_cold_ms',"' _n
file write fh `"    "cold_io_ms": `ES_scale_cold_io',"' _n
file write fh `"    "cold_compute_ms": `ES_scale_cold_cmp',"' _n
file write fh `"    "warm_runs_ms": `ES_scale_warm_json',"' _n
file write fh `"    "warm_compute_runs_ms": `ES_scale_wcmp_json',"' _n
file write fh `"    "median_ms": `ES_scale_ms_med',"' _n
file write fh `"    "warm_compute_median_ms": `ES_scale_comp_med',"' _n
file write fh `"    "min_ms": `ES_scale_min_ms',"' _n
file write fh `"    "max_ms": `ES_scale_max_ms'"' _n
file write fh `"  },"' _n

if `has_real_aca' == 1 {
    file write fh `"  "real_aca_puf": {"' _n
    file write fh `"    "input": `ES_real_aca_input',"' _n
    file write fh `"    "elapsed_ms": `ES_real_aca_ms',"' _n
    file write fh `"    "aca": {"' _n
    es_emit_aca fh "      " "E_ra"
    file write fh `"    }"' _n
    file write fh `"  },"' _n
}

file write fh `"  "stata_builtin_checks": {"' _n
file write fh `"    "ivregress_vs_mata_max_diff": `ES_chk_iv_diff',"' _n
file write fh `"    "regress_ols_vs_mata_max_diff": `ES_chk_ols_diff',"' _n
file write fh `"    "regress_bunching_vs_mata_max_diff": `ES_chk_bunch_diff',"' _n
file write fh `"    "first_stage_f_regress": `ES_chk_fs_f',"' _n
file write fh `"    "first_stage_robust_f_regress": `ES_chk_fs_rob_f',"' _n
file write fh `"    "ivregress_ac_slope": `ES_chk_iv_bc',"' _n
file write fh `"    "ivregress_ac_slope_se": `ES_chk_iv_bc_se',"' _n
file write fh `"    "regress_ols_ac_slope": `ES_chk_ols_bc',"' _n
file write fh `"    "regress_ols_ac_slope_se": `ES_chk_ols_bc_se',"' _n
file write fh `"    "regress_bunching_r2": `ES_chk_b_r2',"' _n
file write fh `"    "regress_bunching_rmse": `ES_chk_b_rmse',"' _n
file write fh `"    "regress_bunching_df": `ES_chk_b_df'"' _n
file write fh `"  }"' _n
file write fh `"}"' _n
file close fh

display "STATA_DONE parity_ms=`ES_parity_ms' scale_ms_median=`ES_scale_ms_med' scale_runs=`n_warm' chk_iv_diff=`ES_chk_iv_diff' chk_ols_diff=`ES_chk_ols_diff' chk_bunch_diff=`ES_chk_bunch_diff'"
macro drop E_* ES_*
exit, clear
