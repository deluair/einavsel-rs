#!/usr/bin/env Rscript
# Independent R reference & benchmark oracle for einavsel-rs.
#
# Uses ONLY base R + pre-installed packages (stats, utils, data.table).
# Zero install.packages() calls and zero external JSON libraries.
#
# Implements exact counterparts to docs/MATH_SPEC.md and benchmarks/bench_python.py:
#   1. Einav, Finkelstein & Cullen (2010, QJE) 2SLS/IV & OLS demand D(p), AC(p), MC(p),
#      equilibria, welfare loss, optimal subsidy, stacked HC1 sandwich covariance,
#      analytic delta-method SEs, and frequency-weighted nonparametric bootstrap.
#   2. Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015) polynomial
#      counterfactual bunching estimator with pivot-safe Householder QR, exact
#      closed-form & iterative integration constraints, static/dynamic elasticities,
#      and vectorized matrix-multiply residual bootstrap.
#   3. CMS/HHS-HCC ACA Risk-Adjustment (45 CFR 153.320), HCRP, and Section 1342
#      budget-neutral prorated Risk Corridors (4-plan analytic benchmark and real
#      CMS ACA Marketplace Service Area PUF CSV when REAL_DATA_DIR is set).
#   4. Analytic EFRSC (2013, AER) linear coinsurance CE decomposition, 4-arm Medicare
#      Part D kink utilization, Kleven & Waseem (2013) structural notch elasticity,
#      and 4-regime EFRSC (2013) Golub-Welsch Gauss-Hermite decomposition.
#
# Writes structured JSON to benchmarks/r_results.json.

suppressPackageStartupMessages({
  library(stats)
  library(utils)
  library(data.table)
})

TIER_AV <- c(
  bronze = 0.60,
  silver = 0.70,
  gold = 0.80,
  platinum = 0.90,
  catastrophic = 0.57
)

TIER_IDF <- c(
  bronze = 1.00,
  silver = 1.03,
  gold = 1.08,
  platinum = 1.15,
  catastrophic = 1.00
)

# ---------------------------------------------------------------------------
# 0. Helpers: compensated summation, JSON serializer (base R only)
# ---------------------------------------------------------------------------

neumaier_sum <- function(x) {
  s <- 0.0
  c_comp <- 0.0
  for (v in x) {
    t_val <- s + v
    if (abs(s) >= abs(v)) {
      c_comp <- c_comp + ((s - t_val) + v)
    } else {
      c_comp <- c_comp + ((v - t_val) + s)
    }
    s <- t_val
  }
  s + c_comp
}

as_json_array <- function(x) {
  structure(unname(x), json_force_array = TRUE)
}

json_escape_str <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_format_scalar <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (!is.finite(x)) return("null")
    if (x == 0.0) x <- 0.0
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_str(x))
  }
  stop(sprintf("Unsupported JSON scalar type: %s", typeof(x)))
}

to_json <- function(x, indent = 0L) {
  if (is.null(x)) {
    return("null")
  }
  force_arr <- isTRUE(attr(x, "json_force_array"))
  pad <- paste(rep("  ", indent), collapse = "")
  pad_in <- paste(rep("  ", indent + 1L), collapse = "")

  if (is.list(x)) {
    nms <- names(x)
    if (length(x) == 0L) {
      return(if (!is.null(nms) && !force_arr) "{}" else "[]")
    }
    if (!is.null(nms) && !force_arr) {
      parts <- character(length(x))
      for (i in seq_along(x)) {
        key_str <- json_escape_str(nms[i])
        val_str <- to_json(x[[i]], indent + 1L)
        parts[i] <- paste0(pad_in, key_str, ": ", val_str)
      }
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad, "}"))
    }
    parts <- character(length(x))
    for (i in seq_along(x)) {
      parts[i] <- paste0(pad_in, to_json(x[[i]], indent + 1L))
    }
    return(paste0("[\n", paste(parts, collapse = ",\n"), "\n", pad, "]"))
  }

  if (is.atomic(x)) {
    if (force_arr || length(x) > 1L) {
      if (length(x) == 0L) return("[]")
      elems <- vapply(seq_along(x), function(i) json_format_scalar(x[i]), character(1L))
      return(paste0("[", paste(elems, collapse = ", "), "]"))
    }
    if (length(x) == 0L) return("[]")
    return(json_format_scalar(x[1L]))
  }

  stop(sprintf("Unsupported JSON object class: %s", paste(class(x), collapse = ",")))
}

read_csv_fast <- function(path, col_classes = NULL) {
  if (is.null(col_classes)) {
    as.data.frame(data.table::fread(path, showProgress = FALSE))
  } else {
    as.data.frame(data.table::fread(
      path,
      colClasses = col_classes,
      na.strings = character(0L),
      showProgress = FALSE
    ))
  }
}

# ---------------------------------------------------------------------------
# 1. Einav, Finkelstein & Cullen (2010, QJE)
# ---------------------------------------------------------------------------

solve_linear_efc_welfare <- function(
  alpha_d,
  beta_d,
  alpha_c,
  beta_c,
  admin_load = 0.0,
  conduct_param = 0.0
) {
  if (beta_d >= 0.0) {
    stop(sprintf("beta_d must be negative, got %.17g", beta_d))
  }
  a_c <- alpha_c + admin_load
  p_full <- (1.0 - alpha_d) / beta_d
  p_choke <- -alpha_d / beta_d

  ac_at <- function(p) a_c + beta_c * p
  mc_at <- function(p) (a_c + alpha_d * beta_c / beta_d) + 2.0 * beta_c * p
  p_of_q <- function(q) (q - alpha_d) / beta_d
  welfare_at_q <- function(q) {
    p0 <- p_of_q(0.0)
    pq <- p_of_q(q)
    0.5 * q * ((p0 - mc_at(p0)) + (pq - mc_at(pq)))
  }

  one_minus_bc <- 1.0 - beta_c
  denom <- (1.0 + conduct_param) * one_minus_bc
  if (one_minus_bc > 1e-12 && denom > 1e-12) {
    p_cand <- (a_c - conduct_param * one_minus_bc * (alpha_d / beta_d)) / denom
    q_cand <- alpha_d + beta_d * p_cand
    if (q_cand > 0.0 && q_cand < 1.0) {
      p_eq <- p_cand
      q_eq <- q_cand
      eq_regime <- "interior"
    } else if (q_cand >= 1.0) {
      p_eq <- if (conduct_param == 0.0) ac_at(p_full) else p_full
      q_eq <- 1.0
      eq_regime <- "full_coverage"
    } else {
      p_eq <- p_choke
      q_eq <- 0.0
      eq_regime <- "unravelled"
    }
  } else {
    rhs_full <- (1.0 - conduct_param) * ac_at(p_full) +
      conduct_param * (mc_at(p_full) - 1.0 / beta_d)
    if (rhs_full <= p_full) {
      p_eq <- if (conduct_param == 0.0) ac_at(p_full) else p_full
      q_eq <- 1.0
      eq_regime <- "full_coverage"
    } else {
      p_eq <- p_choke
      q_eq <- 0.0
      eq_regime <- "unravelled"
    }
  }

  if (1.0 - 2.0 * beta_c > 1e-12) {
    p_cand <- (a_c + alpha_d * beta_c / beta_d) / (1.0 - 2.0 * beta_c)
    q_cand <- alpha_d + beta_d * p_cand
    if (q_cand >= 1.0) {
      p_eff <- p_full
      q_eff <- 1.0
      eff_regime <- "full_coverage"
    } else if (q_cand <= 0.0) {
      p_eff <- p_choke
      q_eff <- 0.0
      eff_regime <- "unravelled"
    } else {
      p_eff <- p_cand
      q_eff <- q_cand
      eff_regime <- "interior"
    }
  } else if (welfare_at_q(1.0) > 0.0) {
    p_eff <- p_full
    q_eff <- 1.0
    eff_regime <- "full_coverage"
  } else {
    p_eff <- p_choke
    q_eff <- 0.0
    eff_regime <- "unravelled"
  }

  welfare_loss <- max(0.0, welfare_at_q(q_eff) - welfare_at_q(q_eq))
  d_over_dp_eff <- (alpha_d + beta_d * p_eff) / beta_d
  optimal_subsidy <- (1.0 - conduct_param) * ac_at(p_eff) +
    conduct_param * (mc_at(p_eff) - d_over_dp_eff) - p_eff

  sel_regime <- if (beta_c > 1e-12) {
    "adverse"
  } else if (beta_c < -1e-12) {
    "advantageous"
  } else {
    "neutral"
  }

  list(
    p_eq = as.double(p_eq),
    q_eq = as.double(q_eq),
    p_eff = as.double(p_eff),
    q_eff = as.double(q_eff),
    mc_at_eq = as.double(mc_at(p_eq)),
    welfare_loss = as.double(welfare_loss),
    optimal_subsidy = as.double(optimal_subsidy),
    selection_regime = sel_regime,
    eq_regime = eq_regime,
    eff_regime = eff_regime
  )
}

qr_solve_with_bread <- function(w, y) {
  qr_w <- qr(w)
  piv <- qr_w$pivot
  inv_piv <- order(piv)
  q_w <- qr.Q(qr_w)
  r_w <- qr.R(qr_w)
  p <- ncol(w)
  if (qr_w$rank < p) {
    stop("Rank-deficient design matrix in QR solve")
  }
  r_inv_piv <- backsolve(r_w, diag(p))
  beta <- drop(r_inv_piv %*% crossprod(q_w, y))[inv_piv]
  bread_piv <- tcrossprod(r_inv_piv)
  bread <- bread_piv[inv_piv, inv_piv, drop = FALSE]
  list(beta = beta, bread = bread)
}

fit_ols_qr <- function(w, y) {
  sol <- qr_solve_with_bread(w, y)
  beta <- sol$beta
  resid <- y - drop(w %*% beta)
  scores <- w * resid
  tss <- sum((y - mean(y))^2)
  rss <- sum(resid * resid)
  r2 <- if (tss <= 1e-30) 0.0 else min(1.0, max(-1.0, 1.0 - rss / tss))
  list(beta = beta, bread = sol$bread, scores = scores, r2 = as.double(r2))
}

fit_2sls_qr <- function(w, z, y) {
  qr_z <- qr(z)
  q_z <- qr.Q(qr_z)
  w_hat <- q_z %*% crossprod(q_z, w)
  sol <- qr_solve_with_bread(w_hat, y)
  beta <- sol$beta
  # Structural residuals MUST use unprojected regressors W.
  resid <- y - drop(w %*% beta)
  scores <- w_hat * resid
  tss <- sum((y - mean(y))^2)
  rss <- sum(resid * resid)
  r2 <- if (tss <= 1e-30) 0.0 else min(1.0, max(-1.0, 1.0 - rss / tss))
  list(beta = beta, bread = sol$bread, scores = scores, r2 = as.double(r2))
}

first_stage_diagnostics <- function(p, z_excl) {
  n <- length(p)
  z <- cbind(1.0, z_excl)
  l_excl <- ncol(z_excl)
  k_tot <- ncol(z)
  sol <- qr_solve_with_bread(z, p)
  b_u <- sol$beta
  bread_u <- sol$bread
  resid_u <- p - drop(z %*% b_u)
  rss_u <- sum(resid_u * resid_u)
  rss_r <- sum((p - mean(p))^2)
  df_denom <- as.double(n - k_tot)
  f_homosk <- if (rss_u <= 1e-30) {
    Inf
  } else {
    (max(0.0, rss_r - rss_u) / l_excl) / (rss_u / df_denom)
  }

  scale_hc1 <- as.double(n) / df_denom
  meat <- crossprod(z * (scale_hc1 * resid_u * resid_u), z)
  v_u <- bread_u %*% meat %*% bread_u
  idx_excl <- seq.int(2L, 1L + l_excl)
  pi_excl <- b_u[idx_excl]
  v_excl <- v_u[idx_excl, idx_excl, drop = FALSE]
  wald <- drop(crossprod(pi_excl, solve(v_excl, pi_excl)))
  f_robust <- max(0.0, wald) / l_excl
  p_val <- stats::pf(f_robust, l_excl, df_denom, lower.tail = FALSE)
  list(f_homosk = as.double(f_homosk), f_robust = as.double(f_robust), p_val = as.double(p_val))
}

efc_linear_delta_ses <- function(ad, bd, ac, bc, vcov, outcomes) {
  p_eq <- outcomes$p_eq
  p_eff <- outcomes$p_eff

  g_bc <- c(0.0, 0.0, 0.0, 1.0)
  g_p_eq <- c(0.0, 0.0, 1.0 / (1.0 - bc), ac / ((1.0 - bc)^2))
  g_q_eq <- c(1.0, p_eq, bd * g_p_eq[3L], bd * g_p_eq[4L])

  denom_eff <- 1.0 - 2.0 * bc
  g_p_eff <- c(
    (bc / bd) / denom_eff,
    (-ad * bc / (bd * bd)) / denom_eff,
    1.0 / denom_eff,
    (ad / bd + 2.0 * p_eff) / denom_eff
  )
  g_q_eff <- c(
    1.0 + bd * g_p_eff[1L],
    p_eff + bd * g_p_eff[2L],
    bd * g_p_eff[3L],
    bd * g_p_eff[4L]
  )
  g_s_opt <- (bc - 1.0) * g_p_eff
  g_s_opt[3L] <- g_s_opt[3L] + 1.0
  g_s_opt[4L] <- g_s_opt[4L] + p_eff

  dp <- p_eq - p_eff
  g_dw <- -bd * denom_eff * dp * (g_p_eq - g_p_eff)
  g_dw[2L] <- g_dw[2L] - 0.5 * denom_eff * dp * dp
  g_dw[4L] <- g_dw[4L] + bd * dp * dp

  se_of <- function(g) {
    v <- drop(crossprod(g, vcov %*% g))
    sqrt(max(0.0, v))
  }

  list(
    ac_slope_se = se_of(g_bc),
    p_eq_se = se_of(g_p_eq),
    q_eq_se = se_of(g_q_eq),
    p_eff_se = se_of(g_p_eff),
    q_eff_se = se_of(g_q_eff),
    welfare_loss_se = se_of(g_dw),
    optimal_subsidy_se = se_of(g_s_opt)
  )
}

efc_weighted_bootstrap <- function(
  enrolled,
  price,
  cost_flat,
  enr_mask,
  instrument,
  n_reps,
  seed
) {
  n <- length(enrolled)
  enr_f <- as.double(enr_mask)
  # Shift inputs by sample means to eliminate cancellation in weighted sums.
  mp_d0 <- mean(price)
  my_d0 <- mean(enrolled)
  p_cd <- price - mp_d0
  y_cd <- enrolled - my_d0

  mp_c0 <- mean(price[enr_mask])
  mc_c0 <- mean(cost_flat[enr_mask])
  p_cc <- price - mp_c0
  c_cc <- cost_flat - mc_c0

  use_iv <- !is.null(instrument)
  if (use_iv) {
    mz_d0 <- mean(instrument)
    z_cd <- instrument - mz_d0
    mz_c0 <- mean(instrument[enr_mask])
    z_cc <- instrument - mz_c0
  }

  set.seed(seed)
  ac_slopes <- numeric(n_reps)
  p_eqs <- numeric(n_reps)
  wls <- numeric(n_reps)
  s_opts <- numeric(n_reps)
  valid <- 0L
  sw_d <- as.double(n)

  for (r in seq_len(n_reps)) {
    w <- as.double(tabulate(sample.int(n, n, replace = TRUE), nbins = n))
    we <- w * enr_f
    swe <- sum(we)
    if (swe <= 2.0 || swe >= sw_d) next

    dmp_d <- sum(w * p_cd) / sw_d
    dmy_d <- sum(w * y_cd) / sw_d
    dmp_c <- sum(we * p_cc) / swe
    dmc_c <- sum(we * c_cc) / swe

    if (!use_iv) {
      s_pp_d <- sum(w * p_cd * p_cd) - sw_d * dmp_d * dmp_d
      s_py_d <- sum(w * p_cd * y_cd) - sw_d * dmp_d * dmy_d
      bd <- s_py_d / s_pp_d

      s_pp_c <- sum(we * p_cc * p_cc) - swe * dmp_c * dmp_c
      s_pc_c <- sum(we * p_cc * c_cc) - swe * dmp_c * dmc_c
      bc <- s_pc_c / s_pp_c
    } else {
      dmz_d <- sum(w * z_cd) / sw_d
      s_zp_d <- sum(w * z_cd * p_cd) - sw_d * dmz_d * dmp_d
      s_zy_d <- sum(w * z_cd * y_cd) - sw_d * dmz_d * dmy_d
      bd <- s_zy_d / s_zp_d

      dmz_c <- sum(we * z_cc) / swe
      s_zp_c <- sum(we * z_cc * p_cc) - swe * dmz_c * dmp_c
      s_zc_c <- sum(we * z_cc * c_cc) - swe * dmz_c * dmc_c
      bc <- s_zc_c / s_zp_c
    }

    ad <- (my_d0 + dmy_d) - bd * (mp_d0 + dmp_d)
    ac <- (mc_c0 + dmc_c) - bc * (mp_c0 + dmp_c)

    if (is.finite(bd) && bd < 0.0 && is.finite(ad) && is.finite(ac) && is.finite(bc)) {
      sol <- solve_linear_efc_welfare(ad, bd, ac, bc)
      valid <- valid + 1L
      ac_slopes[valid] <- bc
      p_eqs[valid] <- sol$p_eq
      wls[valid] <- sol$welfare_loss
      s_opts[valid] <- sol$optimal_subsidy
    }
  }

  idx_v <- seq_len(valid)
  list(
    ac_slope_boot_se = stats::sd(ac_slopes[idx_v]),
    p_eq_boot_se = stats::sd(p_eqs[idx_v]),
    welfare_loss_boot_se = stats::sd(wls[idx_v]),
    optimal_subsidy_boot_se = stats::sd(s_opts[idx_v])
  )
}

estimate_efc <- function(
  enrolled,
  price,
  cost,
  instrument = NULL,
  bootstrap_reps = 200L,
  seed = 42L,
  use_lm_crosscheck = FALSE
) {
  n <- length(enrolled)
  enr_mask <- !is.na(enrolled) & (enrolled == 1.0)
  n_enr <- as.integer(sum(enr_mask))
  w_d <- cbind(1.0, price)
  w_c <- cbind(1.0, price[enr_mask])
  y_c <- cost[enr_mask]

  if (!is.null(instrument)) {
    z_excl <- matrix(instrument, ncol = 1L)
    z_d <- cbind(1.0, z_excl)
    z_c <- cbind(1.0, z_excl[enr_mask, , drop = FALSE])
    fs <- first_stage_diagnostics(price, z_excl)
    f_h <- fs$f_homosk
    f_r <- fs$f_robust
    f_p <- fs$p_val
    fit_d <- fit_2sls_qr(w_d, z_d, enrolled)
    fit_c <- fit_2sls_qr(w_c, z_c, y_c)
    used_iv <- TRUE
  } else {
    f_h <- NULL
    f_r <- NULL
    f_p <- NULL
    fit_d <- fit_ols_qr(w_d, enrolled)
    fit_c <- fit_ols_qr(w_c, y_c)
    if (use_lm_crosscheck) {
      lm_d <- stats::lm.fit(w_d, enrolled)
      lm_c <- stats::lm.fit(w_c, y_c)
      stopifnot(max(abs(unname(lm_d$coefficients) - fit_d$beta)) < 1e-10)
      stopifnot(max(abs(unname(lm_c$coefficients) - fit_c$beta)) < 1e-10)
    }
    used_iv <- FALSE
  }

  # Stacked HC1 influence-function sandwich covariance.
  psi <- matrix(0.0, nrow = n, ncol = 4L)
  psi[, 1L:2L] <- sqrt(n / (n - 2.0)) * fit_d$scores
  psi[enr_mask, 3L:4L] <- sqrt(n_enr / (n_enr - 2.0)) * fit_c$scores
  meat <- crossprod(psi)
  bread <- matrix(0.0, nrow = 4L, ncol = 4L)
  bread[1L:2L, 1L:2L] <- fit_d$bread
  bread[3L:4L, 3L:4L] <- fit_c$bread
  vcov <- bread %*% meat %*% bread
  vcov <- 0.5 * (vcov + t(vcov))

  ad <- as.double(fit_d$beta[1L])
  bd <- as.double(fit_d$beta[2L])
  ac <- as.double(fit_c$beta[1L])
  bc <- as.double(fit_c$beta[2L])
  outcomes <- solve_linear_efc_welfare(ad, bd, ac, bc)
  ses <- efc_linear_delta_ses(ad, bd, ac, bc, vcov, outcomes)

  boot_info <- list(
    ac_slope_boot_se = NULL,
    p_eq_boot_se = NULL,
    welfare_loss_boot_se = NULL,
    optimal_subsidy_boot_se = NULL
  )
  if (bootstrap_reps > 0L) {
    cost_flat <- cost
    cost_flat[!enr_mask] <- 0.0
    boot_info <- efc_weighted_bootstrap(
      enrolled, price, cost_flat, enr_mask, instrument, bootstrap_reps, seed
    )
  }

  active_wl_se <- if (!is.null(boot_info$welfare_loss_boot_se) &&
                      is.finite(boot_info$welfare_loss_boot_se) &&
                      boot_info$welfare_loss_boot_se > 0.0) {
    boot_info$welfare_loss_boot_se
  } else {
    ses$welfare_loss_se
  }
  wl_p_value <- if (active_wl_se > 1e-15) {
    2.0 * stats::pnorm(abs(outcomes$welfare_loss / active_wl_se), lower.tail = FALSE)
  } else if (outcomes$welfare_loss == 0.0) {
    1.0
  } else {
    0.0
  }

  list(
    n_obs = as.integer(n),
    n_enrolled = as.integer(n_enr),
    used_iv = used_iv,
    demand_intercept = ad,
    demand_slope = bd,
    ac_intercept = ac,
    ac_slope = bc,
    demand_r2 = fit_d$r2,
    ac_r2 = fit_c$r2,
    first_stage_f = f_h,
    first_stage_robust_f = f_r,
    first_stage_p_value = f_p,
    selection_regime = outcomes$selection_regime,
    eq_regime = outcomes$eq_regime,
    eff_regime = outcomes$eff_regime,
    ac_slope_at_eq = bc,
    ac_slope_se = ses$ac_slope_se,
    ac_slope_boot_se = boot_info$ac_slope_boot_se,
    p_eq = outcomes$p_eq,
    p_eq_se = ses$p_eq_se,
    p_eq_boot_se = boot_info$p_eq_boot_se,
    q_eq = outcomes$q_eq,
    q_eq_se = ses$q_eq_se,
    p_eff = outcomes$p_eff,
    p_eff_se = ses$p_eff_se,
    q_eff = outcomes$q_eff,
    q_eff_se = ses$q_eff_se,
    mc_at_eq = outcomes$mc_at_eq,
    welfare_loss = outcomes$welfare_loss,
    welfare_loss_se = ses$welfare_loss_se,
    welfare_loss_boot_se = boot_info$welfare_loss_boot_se,
    welfare_loss_p_value = as.double(wl_p_value),
    optimal_subsidy = outcomes$optimal_subsidy,
    optimal_subsidy_se = ses$optimal_subsidy_se,
    optimal_subsidy_boot_se = boot_info$optimal_subsidy_boot_se,
    second_best_subsidy = outcomes$optimal_subsidy
  )
}

# ---------------------------------------------------------------------------
# 2. Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015) Bunching
# ---------------------------------------------------------------------------

estimate_bunching <- function(
  spending,
  kink = 2500.0,
  bin_width = 50.0,
  window_min = 1000.0,
  window_max = 4000.0,
  excl_lo = 2400.0,
  excl_hi = 2600.0,
  poly_degree = 7L,
  p1 = 0.25,
  p2 = 1.00,
  bootstrap_reps = 500L,
  seed = 42L,
  include_iterative_check = TRUE
) {
  d_min <- as.integer(ceiling((window_min - kink) / bin_width - 1e-12))
  d_max <- as.integer(floor((window_max - kink) / bin_width + 1e-12))
  n_bins <- d_max - d_min + 1L
  offsets <- seq.int(d_min, d_max)
  centers <- kink + as.double(offsets) * bin_width

  d_obs <- floor((spending - kink) / bin_width + 0.5)
  in_win <- !is.na(d_obs) & (d_obs >= d_min) & (d_obs <= d_max)
  counts <- as.double(tabulate(as.integer(d_obs[in_win] - d_min) + 1L, nbins = n_bins))

  eps <- 1e-9 * bin_width
  is_excl <- (centers >= excl_lo - eps) & (centers <= excl_hi + eps)
  is_inc <- !is_excl

  s_z <- max(abs(centers - kink))
  u <- (centers - kink) / s_z
  x_full <- outer(u, seq.int(0L, poly_degree), `^`)
  x_inc <- x_full[is_inc, , drop = FALSE]
  c_inc <- counts[is_inc]
  n_inc <- as.integer(sum(is_inc))
  n_excl <- as.integer(sum(is_excl))
  p_cols <- poly_degree + 1L
  df <- n_inc - p_cols

  # Pivot-safe thin Householder QR factored once.
  qr_inc <- qr(x_inc)
  if (qr_inc$rank < p_cols) {
    stop("Rank-deficient polynomial design matrix in bunching regression")
  }
  piv <- qr_inc$pivot
  inv_piv <- order(piv)
  q_inc <- qr.Q(qr_inc)
  r_inc <- qr.R(qr_inc)
  r_inv_qt_piv <- backsolve(r_inc, t(q_inc))
  r_inv_qt <- r_inv_qt_piv[inv_piv, , drop = FALSE]
  proj_full <- x_full %*% r_inv_qt  # (J, J_in)

  beta0 <- drop(r_inv_qt %*% c_inc)
  cf0 <- drop(x_full %*% beta0)
  b0 <- sum(counts[is_excl] - cf0[is_excl])

  y_high_mask <- as.double(centers[is_inc] > excl_hi + eps)
  y_high <- c_inc * y_high_mask
  s_high <- sum(y_high)
  beta_high <- drop(r_inv_qt %*% y_high)
  cf_high <- drop(x_full %*% beta_high)
  kappa <- sum(cf_high[is_excl])
  phi <- b0 / (s_high + kappa)
  beta_star <- beta0 + phi * beta_high
  cf_final <- drop(x_full %*% beta_star)

  excess_count <- sum(counts[is_excl] - cf_final[is_excl])
  h0 <- mean(cf_final[is_excl])
  b_hat <- excess_count / h0
  delta_z <- b_hat * bin_width
  ratio <- 1.0 + delta_z / kink
  eps_exact <- if (ratio > 0.0) log(ratio) / log(p2 / p1) else NULL
  eps_lin <- (delta_z / kink) / ((p2 - p1) / p1)

  # Dynamic Part D shadow-price elasticity (weight=0.5, eoy_p1=p1, eoy_p2=0.5*(p1+p2)).
  p1_eff <- 0.5 * p1 + 0.5 * p1
  p2_eff <- 0.5 * p2 + 0.5 * (0.5 * (p1 + p2))
  eps_dyn <- if (ratio > 0.0) log(ratio) / log(p2_eff / p1_eff) else NULL

  resids <- counts[is_inc] - cf0[is_inc]
  rss <- sum(resids * resids)
  tss <- sum((c_inc - mean(c_inc))^2)
  r2 <- if (tss > 0.0) min(1.0, max(0.0, 1.0 - rss / tss)) else 1.0
  rmse <- sqrt(rss / df)
  total_in_window <- sum(counts)
  mass_err <- abs(sum(cf_final) - total_in_window)

  # Cross-check exact closed-form integration constraint against iterative Chetty-Kleven
  # (enabled in parity mode; skipped on scale benchmark to match Rust `cmd_bench`).
  b_iter <- NULL
  phi_iter <- NULL
  iters <- NULL
  if (include_iterative_check) {
    b_it <- b0
    phi_it <- 0.0
    n_it <- 0L
    for (it in seq_len(200L)) {
      n_it <- it
      phi_it <- b_it / s_high
      y_sh <- c_inc * (1.0 + phi_it * y_high_mask)
      cf_it <- drop(proj_full %*% y_sh)
      b_cur <- sum(counts[is_excl] - cf_it[is_excl])
      if (abs(b_cur - b_it) <= 1e-13 * max(1.0, abs(b_cur))) {
        b_it <- b_cur
        phi_it <- b_cur / s_high
        break
      }
      b_it <- b_cur
    }
    b_iter <- as.double(b_it)
    phi_iter <- as.double(phi_it)
    iters <- as.integer(n_it)
  }

  # Vectorized matrix-multiply residual bootstrap.
  se_b <- NULL
  se_ex <- NULL
  se_lin <- NULL
  t_stat_b <- NULL
  p_val_b <- NULL
  p_val_ex <- NULL
  valid_reps <- 0L
  failed_reps <- 0L

  if (bootstrap_reps > 0L) {
    set.seed(seed)
    dof_scale <- sqrt(n_inc / df)
    adj_resids <- dof_scale * (resids - mean(resids))
    draws_idx <- sample.int(n_inc, size = bootstrap_reps * n_bins, replace = TRUE)
    base <- ifelse(is_excl, counts, cf0)
    synth <- matrix(base, nrow = bootstrap_reps, ncol = n_bins, byrow = TRUE) +
      matrix(adj_resids[draws_idx], nrow = bootstrap_reps, ncol = n_bins)

    synth_inc <- synth[, is_inc, drop = FALSE]
    cf0_b <- tcrossprod(synth_inc, proj_full)  # (B, J)
    b0_b <- rowSums(synth[, is_excl, drop = FALSE] - cf0_b[, is_excl, drop = FALSE])
    y_hi_b <- sweep(synth_inc, 2L, y_high_mask, `*`)
    s_hi_b <- rowSums(y_hi_b)
    cf_hi_b <- tcrossprod(y_hi_b, proj_full)  # (B, J)
    kappa_b <- rowSums(cf_hi_b[, is_excl, drop = FALSE])
    phi_b <- b0_b / (s_hi_b + kappa_b)
    cf_fin_b <- cf0_b + cf_hi_b * phi_b  # row-wise scaling by length-B phi_b

    ex_b <- rowSums(synth[, is_excl, drop = FALSE] - cf_fin_b[, is_excl, drop = FALSE])
    h0_b <- rowMeans(cf_fin_b[, is_excl, drop = FALSE])
    ok <- (s_hi_b > 0.0) &
      (abs(s_hi_b + kappa_b) > 1e-12 * pmax(s_hi_b, 1.0)) &
      (h0_b > 0.0)
    b_vals <- ex_b[ok] / h0_b[ok]
    dz_vals <- b_vals * bin_width
    lin_vals <- (dz_vals / kink) / ((p2 - p1) / p1)
    ratios <- 1.0 + dz_vals / kink
    ex_vals <- log(ratios[ratios > 0.0]) / log(p2 / p1)
    valid_reps <- as.integer(sum(ok))
    failed_reps <- as.integer(bootstrap_reps - valid_reps)

    if (valid_reps >= 2L) {
      se_b <- as.double(stats::sd(b_vals))
      se_lin <- as.double(stats::sd(lin_vals))
      if (se_b > 0.0) {
        t_stat_b <- as.double(b_hat / se_b)
        p_val_b <- as.double(2.0 * stats::pnorm(abs(t_stat_b), lower.tail = FALSE))
      }
    }
    if (length(ex_vals) >= 2L) {
      se_ex <- as.double(stats::sd(ex_vals))
      if (!is.null(eps_exact) && se_ex > 0.0) {
        p_val_ex <- as.double(2.0 * stats::pnorm(abs(eps_exact / se_ex), lower.tail = FALSE))
      }
    }
  }

  res <- list(
    total_in_window = as.double(total_in_window),
    n_bins = as.integer(n_bins),
    n_included_bins = as.integer(n_inc),
    n_excluded_bins = as.integer(n_excl),
    df = as.integer(df),
    r_squared = as.double(r2),
    rmse = as.double(rmse),
    poly_coeffs = as_json_array(as.double(beta_star)),
    integration_shift_factor = as.double(phi),
    mass_conservation_error = as.double(mass_err),
    excess_count = as.double(excess_count),
    counterfactual_height = as.double(h0),
    excess_mass_b = as.double(b_hat),
    delta_z = as.double(delta_z),
    elasticity_exact = eps_exact,
    elasticity_linear = as.double(eps_lin),
    elasticity_dynamic = eps_dyn,
    se_b = se_b,
    se_elasticity_exact = se_ex,
    se_elasticity_linear = se_lin,
    t_stat_b = t_stat_b,
    p_value_b = p_val_b,
    p_value_elasticity_exact = p_val_ex,
    bootstrap_valid_reps = as.integer(valid_reps),
    bootstrap_failed_reps = as.integer(failed_reps)
  )
  if (!is.null(b_iter)) {
    res$iterative_excess_count <- b_iter
    res$iterative_shift_factor <- phi_iter
    res$iterative_convergence_iters <- iters
    res$closed_vs_iterative_diff <- as.double(abs(excess_count - b_iter))
  }
  res
}

# ---------------------------------------------------------------------------
# 3. ACA Risk Adjustment (45 CFR 153.320), HCRP & Section 1342 Risk Corridors
# ---------------------------------------------------------------------------

simulate_aca_transfers <- function(
  plans,
  admin_cost_factor = 0.86,
  enable_hcrp = TRUE,
  hcrp_coinsurance = 0.60,
  inner_band = 0.03,
  outer_band = 0.08,
  inner_share = 0.50,
  outer_share = 0.80,
  admin_cap = 0.20,
  prorated = TRUE
) {
  n_p <- length(plans)
  mm <- vapply(plans, function(p) as.double(p$member_months), numeric(1L))
  prem <- vapply(plans, function(p) as.double(p$premium_pmpm), numeric(1L))
  plrs <- vapply(plans, function(p) as.double(p$plrs), numeric(1L))
  av <- vapply(plans, function(p) as.double(p$av), numeric(1L))
  arf <- vapply(plans, function(p) as.double(p$arf), numeric(1L))
  idf <- vapply(plans, function(p) as.double(p$idf), numeric(1L))
  gcf <- vapply(plans, function(p) as.double(p$gcf), numeric(1L))
  claims <- vapply(plans, function(p) as.double(p$allowable_claims), numeric(1L))
  admin <- vapply(plans, function(p) as.double(p$admin_ratio), numeric(1L))
  hcrp_ex <- vapply(plans, function(p) as.double(p$hcrp_excess_claims), numeric(1L))

  total_mm <- sum(mm)
  shares <- mm / total_mm
  state_avg_prem <- sum(shares * prem)
  adj_base <- admin_cost_factor * state_avg_prem

  risk_raw <- plrs * idf * gcf
  rate_raw <- av * arf * idf * gcf
  rel_risk <- risk_raw / sum(shares * risk_raw)
  rel_rate <- rate_raw / sum(shares * rate_raw)
  ra_pmpm <- (rel_risk - rel_rate) * adj_base
  ra_total <- mm * ra_pmpm

  earned <- mm * prem
  total_earned <- sum(earned)
  hcrp_reimb <- if (enable_hcrp) hcrp_coinsurance * hcrp_ex else numeric(n_p)
  hcrp_rate <- if (enable_hcrp && total_earned > 0.0) sum(hcrp_reimb) / total_earned else 0.0
  hcrp_total <- if (enable_hcrp) hcrp_reimb - hcrp_rate * earned else numeric(n_p)

  a_eff <- pmin(admin, admin_cap)
  target <- (1.0 - a_eff) * (earned + ra_total + hcrp_total)
  r <- claims / target
  rc_stat <- numeric(n_p)
  for (i in seq_len(n_p)) {
    if (r[i] > 1.0 + outer_band) {
      rc_stat[i] <- target[i] * (
        inner_share * (outer_band - inner_band) +
        outer_share * (r[i] - (1.0 + outer_band))
      )
    } else if (r[i] > 1.0 + inner_band) {
      rc_stat[i] <- target[i] * inner_share * (r[i] - (1.0 + inner_band))
    } else if (r[i] >= 1.0 - inner_band) {
      rc_stat[i] <- 0.0
    } else if (r[i] >= 1.0 - outer_band) {
      rc_stat[i] <- -target[i] * inner_share * ((1.0 - inner_band) - r[i])
    } else {
      rc_stat[i] <- -target[i] * (
        inner_share * (outer_band - inner_band) +
        outer_share * ((1.0 - outer_band) - r[i])
      )
    }
  }

  rc_in <- sum(-rc_stat[rc_stat < 0.0])
  rc_out <- sum(rc_stat[rc_stat > 0.0])
  kappa <- if (prorated && rc_out > rc_in && rc_out > 0.0) {
    min(1.0, max(0.0, rc_in / rc_out))
  } else {
    1.0
  }
  rc_realized <- ifelse(rc_stat > 0.0, kappa * rc_stat, rc_stat)
  margin_pre <- earned * (1.0 - admin) - claims
  margin_post <- margin_pre + ra_total + hcrp_total + rc_realized

  plan_transfers <- vector("list", n_p)
  for (i in seq_len(n_p)) {
    plan_transfers[[i]] <- list(
      plan_id = plans[[i]]$plan_id,
      market_share = as.double(shares[i]),
      relative_risk_index = as.double(rel_risk[i]),
      relative_rating_index = as.double(rel_rate[i]),
      ra_transfer_pmpm = as.double(ra_pmpm[i]),
      ra_transfer_total = as.double(ra_total[i]),
      hcrp_transfer_total = as.double(hcrp_total[i]),
      rc_cost_ratio = as.double(r[i]),
      rc_transfer_realized = as.double(rc_realized[i]),
      margin_pre_transfer = as.double(margin_pre[i]),
      margin_post_transfer = as.double(margin_post[i])
    )
  }

  list(
    n_plans = as.integer(n_p),
    total_member_months = as.double(total_mm),
    state_avg_premium = as.double(state_avg_prem),
    adjusted_premium_base = as.double(adj_base),
    hcrp_charge_rate = as.double(hcrp_rate),
    ra_zero_sum_residual = as.double(neumaier_sum(ra_total)),
    hcrp_zero_sum_residual = as.double(neumaier_sum(hcrp_total)),
    rc_total_collections = as.double(rc_in),
    rc_total_statutory_payouts = as.double(rc_out),
    rc_proration_factor = as.double(kappa),
    rc_net_fiscal_outlay = as.double(neumaier_sum(rc_realized)),
    plan_transfers = as_json_array(plan_transfers)
  )
}

run_real_aca_puf <- function(puf_path) {
  df_puf <- data.table::fread(
    puf_path,
    colClasses = "character",
    na.strings = character(0L),
    showProgress = FALSE
  )
  st <- trimws(df_puf[["StateCode"]])
  iss <- trimws(df_puf[["IssuerId"]])
  area <- trimws(df_puf[["ServiceAreaId"]])
  valid <- (st != "") & (iss != "") & (area != "")
  dt_v <- data.table::data.table(state = st[valid], issuer = iss[valid])
  cnt <- dt_v[, list(footprint = .N), by = list(state, issuer)]
  data.table::setorder(cnt, -footprint, state, issuer)
  k_top <- min(12L, nrow(cnt))
  top_k <- cnt[seq_len(k_top)]

  tiers <- c("bronze", "silver", "gold", "platinum")
  plans <- vector("list", k_top)
  for (i in seq_len(k_top)) {
    idx0 <- i - 1L
    state_code <- top_k[["state"]][i]
    issuer_id <- top_k[["issuer"]][i]
    footprint <- as.double(top_k[["footprint"]][i])
    tier <- tiers[(idx0 %% 4L) + 1L]
    av <- unname(TIER_AV[tier])
    idf <- unname(TIER_IDF[tier])
    mm <- footprint * 120.0
    prem <- 300.0 + 450.0 * (av - 0.50)
    plrs <- 0.75 + 1.35 * (av - 0.50) + 0.05 * as.double(idx0 %% 3L)
    arf <- 1.25 + 0.08 * as.double(idx0 %% 4L)
    claims <- mm * prem * (0.76 + 0.04 * as.double(idx0 %% 5L))
    plans[[i]] <- list(
      plan_id = paste0(state_code, "-", issuer_id),
      member_months = mm,
      premium_pmpm = prem,
      plrs = plrs,
      av = av,
      arf = arf,
      idf = idf,
      gcf = 1.0,
      allowable_claims = claims,
      admin_ratio = 0.20,
      hcrp_excess_claims = 0.01 * claims
    )
  }
  simulate_aca_transfers(plans, prorated = TRUE)
}

# ---------------------------------------------------------------------------
# 4. Analytic Identities (EFC, EFRSC 2013, Part D Kink, Notch Elasticity)
# ---------------------------------------------------------------------------

gh_normal <- function(order) {
  # Golub-Welsch symmetric tridiagonal Jacobi matrix for physicist's Hermite.
  j_mat <- matrix(0.0, nrow = order, ncol = order)
  for (k in seq_len(order - 1L)) {
    off <- sqrt(as.double(k) / 2.0)
    j_mat[k, k + 1L] <- off
    j_mat[k + 1L, k] <- off
  }
  ev <- eigen(j_mat, symmetric = TRUE)
  nodes <- sqrt(2.0) * ev$values
  weights <- (ev$vectors[1L, ])^2
  list(nodes = nodes, weights = weights)
}

eval_efrsc_regime <- function(
  premiums,
  coinsurance,
  mu_lambda,
  sigma_lambda,
  mu_omega,
  sigma_omega,
  rho,
  sigma_shock,
  risk_aversion,
  choice_scale,
  zero_omega,
  lat_nodes,
  lat_weights,
  shock_nodes,
  shock_weights
) {
  grid <- expand.grid(a = seq_along(lat_nodes), b = seq_along(lat_nodes))
  za_f <- lat_nodes[grid$a]
  zb_f <- lat_nodes[grid$b]
  w_lat <- lat_weights[grid$a] * lat_weights[grid$b]
  chol_22 <- sqrt(max(0.0, 1.0 - rho * rho))

  mu_l <- exp(mu_lambda + sigma_lambda * za_f)
  om <- if (zero_omega) {
    numeric(length(mu_l))
  } else {
    exp(mu_omega + sigma_omega * (rho * za_f + chol_22 * zb_f))
  }
  log_mu_shift <- log(mu_l) - 0.5 * sigma_shock * sigma_shock
  lam <- exp(outer(log_mu_shift, sigma_shock * shock_nodes, `+`))  # (G, S)

  n_g <- length(mu_l)
  n_s <- length(shock_nodes)
  j_plans <- length(premiums)
  ce_mat <- matrix(0.0, nrow = n_g, ncol = j_plans)
  exp_m <- matrix(0.0, nrow = n_g, ncol = j_plans)
  exp_ins <- matrix(0.0, nrow = n_g, ncol = j_plans)

  for (j in seq_len(j_plans)) {
    alpha <- coinsurance[j]
    prem <- premiums[j]
    m_star <- lam + om * (1.0 - alpha)
    m_star <- pmax(m_star, 0.0)
    dim(m_star) <- c(n_g, n_s)
    oop <- alpha * m_star
    if (zero_omega) {
      u <- -prem - oop
    } else {
      diff_m <- m_star - lam
      u <- diff_m - (diff_m * diff_m) / (2.0 * om) - prem - oop
    }

    if (risk_aversion > 0.0) {
      scaled_u <- -risk_aversion * u
      m_max <- apply(scaled_u, 1L, max)
      lse <- m_max + log(rowSums(sweep(exp(scaled_u - m_max), 2L, shock_weights, `*`)))
      ce_mat[, j] <- -lse / risk_aversion
    } else {
      ce_mat[, j] <- drop(u %*% shock_weights)
    }

    exp_m[, j] <- drop(m_star %*% shock_weights)
    exp_ins[, j] <- drop((m_star - oop) %*% shock_weights)
  }

  scaled_ce <- ce_mat / choice_scale
  m_max_c <- apply(scaled_ce, 1L, max)
  lse_c <- m_max_c + log(rowSums(exp(scaled_ce - m_max_c)))
  probs <- exp(scaled_ce - lse_c)

  wp <- probs * w_lat
  shares <- colSums(wp)
  ins_tot <- colSums(wp * exp_ins)
  avg_costs <- ifelse(shares > 1e-12, ins_tot / shares, 0.0)
  mean_spending <- sum(wp * exp_m)
  mean_ce <- sum(wp * ce_mat)
  social_welfare <- mean_ce + sum(shares * (premiums - avg_costs))

  list(
    shares = as.double(shares),
    avg_costs = as.double(avg_costs),
    mean_spending = as.double(mean_spending),
    mean_ce = as.double(mean_ce),
    social_welfare = as.double(social_welfare)
  )
}

compute_analytic_identities <- function() {
  # 1. Exact linear EFC (2010) identity.
  efc_cf <- solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.25, 0.0, 0.0)

  # 2. Exact EFRSC (2013) linear coinsurance CE decomposition.
  alpha_h <- 0.15
  prem_h <- 2400.0
  alpha_l <- 0.45
  prem_l <- 1400.0
  mu_l <- 3000.0
  sig2 <- 600000.0
  om <- 500.0
  psi <- 2e-4
  actuarial <- (alpha_l - alpha_h) * mu_l
  gen_diff <- (1.0 - alpha_h)^2 - (1.0 - alpha_l)^2
  mh_surplus <- 0.5 * om * gen_diff
  rp_surplus <- 0.5 * psi * (alpha_l^2 - alpha_h^2) * sig2
  net_ce <- actuarial + mh_surplus + rp_surplus - (prem_h - prem_l)
  behav_jump <- om * gen_diff

  # 3. Exact 4-arm Medicare Part D optimal utilization at lam=2300, om=600.
  kinks <- c(275.0, 2510.0, 5726.25)
  rates <- c(1.0, 0.25, 1.0, 0.05)

  oop_pd <- function(m) {
    oop <- 0.0
    prev <- 0.0
    for (s in seq_along(kinks)) {
      k <- kinks[s]
      a <- rates[s]
      if (m <= k) return(oop + a * (m - prev))
      oop <- oop + a * (k - prev)
      prev <- k
    }
    oop + rates[length(rates)] * (m - prev)
  }

  best_u <- -1e300
  best_m <- 0.0
  bounds <- c(0.0, kinks, Inf)
  for (s in seq_along(rates)) {
    a <- rates[s]
    m_c <- min(bounds[s + 1L], max(bounds[s], 2300.0 + 600.0 * (1.0 - a)))
    diff_m <- m_c - 2300.0
    u <- diff_m - diff_m * diff_m / (2.0 * 600.0) - 400.0 - oop_pd(m_c)
    if (u > best_u + 1e-13 * (1.0 + abs(best_u))) {
      best_u <- u
      best_m <- m_c
    }
  }
  at_kink <- any(abs(best_m - kinks) <= 1e-11 * pmax(kinks, 1.0))

  # 4. Exact Kleven & Waseem (2013) structural notch elasticity.
  z_star <- 2500.0
  dz <- 350.0
  p1 <- 0.25
  p2 <- 0.50
  dT <- 40.0
  r_val <- z_star / (z_star + dz)
  rho_p <- p2 / p1
  dt <- dT / (p1 * z_star)
  rhs <- r_val * (dt - rho_p)
  ln_r <- log(r_val)
  ln_rho <- log(rho_p)

  notch_g <- function(eps) {
    if (abs(eps - 1.0) < 1e-6) {
      h <- eps - 1.0
      t_rho <- -ln_rho + 0.5 * h * ln_rho^2 - (h^2 / 6.0) * ln_rho^3
      u <- ln_r / (1.0 + h)
      eu <- u + 0.5 * h * u^2 + (h^2 / 6.0) * u^3 + (h^3 / 24.0) * u^4
      return((t_rho - (1.0 + (1.0 + h) * eu)) - rhs)
    }
    t1 <- exp(-(eps - 1.0) * ln_rho)
    t2 <- eps * exp((1.0 - 1.0 / eps) * ln_r)
    ((t1 - t2) / (eps - 1.0)) - rhs
  }

  eps_hi <- -ln_r / ln_rho
  eps_lo <- min(0.5 * eps_hi, max((-ln_r) / 20.0, (-ln_r) / 500.0))
  while (notch_g(eps_lo) <= 0.0) {
    eps_lo <- eps_lo * 0.5
  }
  notch_eps <- stats::uniroot(notch_g, interval = c(eps_lo, eps_hi), tol = 1e-13)$root

  # 5. Exact 4-plan ACA zero-sum transfer benchmark.
  aca_4 <- simulate_aca_transfers(
    list(
      list(plan_id = "Bronze", member_months = 40000.0, premium_pmpm = 350.0, plrs = 0.78, av = 0.60, arf = 1.25, idf = 1.00, gcf = 1.00, allowable_claims = 7500000.0, admin_ratio = 0.20, hcrp_excess_claims = 50000.0),
      list(plan_id = "Silver", member_months = 50000.0, premium_pmpm = 460.0, plrs = 1.10, av = 0.70, arf = 1.35, idf = 1.03, gcf = 1.02, allowable_claims = 18300000.0, admin_ratio = 0.20, hcrp_excess_claims = 150000.0),
      list(plan_id = "Gold", member_months = 20000.0, premium_pmpm = 580.0, plrs = 1.65, av = 0.80, arf = 1.50, idf = 1.08, gcf = 1.00, allowable_claims = 12500000.0, admin_ratio = 0.20, hcrp_excess_claims = 600000.0),
      list(plan_id = "Platinum", member_months = 10000.0, premium_pmpm = 720.0, plrs = 2.10, av = 0.90, arf = 1.60, idf = 1.15, gcf = 0.98, allowable_claims = 8800000.0, admin_ratio = 0.20, hcrp_excess_claims = 400000.0)
    ),
    prorated = TRUE
  )

  # 6. EFRSC (2013) 4-regime structural decomposition.
  lat_gh <- gh_normal(7L)
  shk_gh <- gh_normal(9L)
  base_prem <- c(1500.0, 2600.0)
  coins <- c(0.45, 0.15)
  base_cfg <- list(
    mu_lambda = 7.8,
    sigma_lambda = 0.6,
    mu_omega = 6.8,
    sigma_omega = 0.7,
    rho = 0.5,
    sigma_shock = 0.4,
    risk_aversion = 2e-4,
    choice_scale = 400.0,
    zero_omega = FALSE
  )

  summarize_regime <- function(label, overrides = list()) {
    cfg <- utils::modifyList(base_cfg, overrides)
    ev0 <- eval_efrsc_regime(
      base_prem, coins,
      cfg$mu_lambda, cfg$sigma_lambda, cfg$mu_omega, cfg$sigma_omega, cfg$rho,
      cfg$sigma_shock, cfg$risk_aversion, cfg$choice_scale, cfg$zero_omega,
      lat_gh$nodes, lat_gh$weights, shk_gh$nodes, shk_gh$weights
    )
    eq_p <- base_prem
    for (it in seq_len(250L)) {
      ev_e <- eval_efrsc_regime(
        eq_p, coins,
        cfg$mu_lambda, cfg$sigma_lambda, cfg$mu_omega, cfg$sigma_omega, cfg$rho,
        cfg$sigma_shock, cfg$risk_aversion, cfg$choice_scale, cfg$zero_omega,
        lat_gh$nodes, lat_gh$weights, shk_gh$nodes, shk_gh$weights
      )
      active <- ev_e$shares > 1e-6
      diff_val <- if (any(active)) max(abs(ev_e$avg_costs[active] - eq_p[active])) else 0.0
      eq_p[active] <- 0.5 * eq_p[active] + 0.5 * ev_e$avg_costs[active]
      if (diff_val <= 1e-11) break
    }
    list(
      label = label,
      plan_shares = as_json_array(ev0$shares),
      plan_avg_costs = as_json_array(ev0$avg_costs),
      equilibrium_premiums = as_json_array(as.double(eq_p)),
      mean_total_spending = ev0$mean_spending,
      mean_certainty_equivalent = ev0$mean_ce,
      social_welfare = ev0$social_welfare
    )
  }

  full <- summarize_regime("FullModel")
  homog <- summarize_regime(
    "HomogeneousMoralHazard",
    list(mu_omega = 6.8 + 0.5 * 0.7^2, sigma_omega = 0.0, rho = 0.0)
  )
  zcorr <- summarize_regime("ZeroCorrelation", list(rho = 0.0))
  zmh <- summarize_regime("ZeroMoralHazard", list(zero_omega = TRUE))

  idx_hi <- which.max(full$plan_avg_costs)
  idx_lo <- which.min(full$plan_avg_costs)
  dac_full <- full$plan_avg_costs[idx_hi] - full$plan_avg_costs[idx_lo]
  dac_homog <- homog$plan_avg_costs[idx_hi] - homog$plan_avg_costs[idx_lo]
  smh_share <- if (abs(dac_full) > 1e-12) (dac_full - dac_homog) / dac_full else 0.0
  smh_wl <- homog$social_welfare - full$social_welfare

  list(
    efc_closed_form = list(
      p_eq = efc_cf$p_eq,
      q_eq = efc_cf$q_eq,
      p_eff = efc_cf$p_eff,
      q_eff = efc_cf$q_eff,
      welfare_loss = efc_cf$welfare_loss,
      optimal_subsidy = efc_cf$optimal_subsidy
    ),
    moral_hazard_linear_ce = list(
      actuarial_risk_transfer = as.double(actuarial),
      moral_hazard_surplus = as.double(mh_surplus),
      risk_protection_surplus = as.double(rp_surplus),
      net_ce_gain = as.double(net_ce),
      behavioral_insurer_cost_jump = as.double(behav_jump),
      part_d_kink_spending = as.double(best_m),
      part_d_at_kink = isTRUE(at_kink)
    ),
    moral_hazard_decomposition = list(
      full_model = full,
      homogeneous_omega = homog,
      zero_correlation = zcorr,
      zero_moral_hazard = zmh,
      selection_on_moral_hazard_share = as.double(smh_share),
      smh_welfare_loss = as.double(smh_wl)
    ),
    notch_structural_elasticity = as.double(notch_eps),
    aca_four_plan_transfers = aca_4
  )
}

# ---------------------------------------------------------------------------
# 5. Runner & Benchmark Driver
# ---------------------------------------------------------------------------

run_dataset_once <- function(
  csv_path,
  efc_boot_reps = 200L,
  bunch_boot_reps = 500L,
  include_ols_and_analytic = FALSE,
  seed = 42L
) {
  t0 <- proc.time()[["elapsed"]]
  df <- read_csv_fast(csv_path)
  enrolled <- as.double(df[["enrolled"]])
  price <- as.double(df[["price"]])
  cost <- as.double(df[["cost"]])
  instrument <- if ("instrument" %in% names(df)) as.double(df[["instrument"]]) else NULL
  spending <- as.double(df[["spending"]])
  t_io <- proc.time()[["elapsed"]]
  io_ms <- max(0.0, (t_io - t0) * 1000.0)

  t_comp0 <- proc.time()[["elapsed"]]
  efc_res <- estimate_efc(
    enrolled, price, cost,
    instrument = instrument,
    bootstrap_reps = efc_boot_reps,
    seed = seed,
    use_lm_crosscheck = FALSE
  )
  bunch_res <- estimate_bunching(
    spending,
    bootstrap_reps = bunch_boot_reps,
    seed = seed,
    include_iterative_check = include_ols_and_analytic
  )
  out <- list(
    n_rows = as.integer(nrow(df)),
    efc = efc_res,
    bunching = bunch_res
  )
  if (include_ols_and_analytic) {
    out$efc_ols <- estimate_efc(
      enrolled, price, cost,
      instrument = NULL,
      bootstrap_reps = efc_boot_reps,
      seed = seed,
      use_lm_crosscheck = FALSE
    )
    out$analytic_identities <- compute_analytic_identities()
  }
  t_end <- proc.time()[["elapsed"]]
  compute_ms <- max(0.0, (t_end - t_comp0) * 1000.0)
  total_ms <- max(0.0, (t_end - t0) * 1000.0)

  if (include_ols_and_analytic) {
    # Independent stats::lm.fit cross-check outside timed benchmark window.
    enr_mask <- !is.na(enrolled) & (enrolled == 1.0)
    lm_d <- stats::lm.fit(cbind(1.0, price), enrolled)
    lm_c <- stats::lm.fit(cbind(1.0, price[enr_mask]), cost[enr_mask])
    stopifnot(abs(unname(lm_d$coefficients[1L]) - out$efc_ols$demand_intercept) < 1e-10)
    stopifnot(abs(unname(lm_d$coefficients[2L]) - out$efc_ols$demand_slope) < 1e-10)
    stopifnot(abs(unname(lm_c$coefficients[1L]) - out$efc_ols$ac_intercept) < 1e-10)
    stopifnot(abs(unname(lm_c$coefficients[2L]) - out$efc_ols$ac_slope) < 1e-10)
  }

  list(out = out, total_ms = total_ms, io_ms = io_ms, compute_ms = compute_ms)
}

main <- function() {
  if (dir.exists("benchmarks/data")) {
    data_dir <- "benchmarks/data"
    out_path <- "benchmarks/r_results.json"
  } else if (dir.exists("data")) {
    data_dir <- "data"
    out_path <- "r_results.json"
  } else {
    stop("Cannot locate benchmarks/data directory relative to working directory.")
  }

  parity_csv <- file.path(data_dir, "parity.csv")
  scale_csv <- file.path(data_dir, "scale.csv")
  if (!file.exists(parity_csv) || !file.exists(scale_csv)) {
    stop(sprintf("Missing benchmark CSVs in %s. Run generate_data.py first.", data_dir))
  }

  t_wall0 <- proc.time()[["elapsed"]]

  # 1. Parity run on parity.csv (N = 5,000)
  parity_run <- run_dataset_once(
    parity_csv,
    efc_boot_reps = 200L,
    bunch_boot_reps = 500L,
    include_ols_and_analytic = TRUE,
    seed = 42L
  )
  parity_metrics <- parity_run$out
  parity_metrics$io_ms <- parity_run$io_ms
  parity_metrics$compute_ms <- parity_run$compute_ms
  parity_metrics$elapsed_ms <- parity_run$total_ms

  # 2. Cold + up to 3 warm timed runs on scale.csv (matches Rust `cmd_bench --runs 3` and Python)
  first_scale <- run_dataset_once(
    scale_csv,
    efc_boot_reps = 200L,
    bunch_boot_reps = 500L,
    include_ols_and_analytic = FALSE,
    seed = 42L
  )
  warm_runs_ms <- numeric(0L)
  warm_comp_ms <- numeric(0L)

  if (first_scale$total_ms <= 15000.0) {
    for (rep_i in seq_len(3L)) {
      elapsed_total_ms <- (proc.time()[["elapsed"]] - t_wall0) * 1000.0
      if (rep_i > 1L && elapsed_total_ms + first_scale$total_ms > 55000.0) break
      r_i <- run_dataset_once(
        scale_csv,
        efc_boot_reps = 200L,
        bunch_boot_reps = 500L,
        include_ols_and_analytic = FALSE,
        seed = 42L
      )
      warm_runs_ms <- c(warm_runs_ms, r_i$total_ms)
      warm_comp_ms <- c(warm_comp_ms, r_i$compute_ms)
    }
  }
  if (length(warm_runs_ms) == 0L) {
    warm_runs_ms <- c(first_scale$total_ms)
    warm_comp_ms <- c(first_scale$compute_ms)
  }

  scale_ms_median <- as.double(stats::median(warm_runs_ms))
  scale_comp_median <- as.double(stats::median(warm_comp_ms))
  scale_out <- first_scale$out
  scale_out$cold_ms <- first_scale$total_ms
  scale_out$cold_io_ms <- first_scale$io_ms
  scale_out$cold_compute_ms <- first_scale$compute_ms
  scale_out$warm_runs_ms <- as_json_array(warm_runs_ms)
  scale_out$warm_compute_runs_ms <- as_json_array(warm_comp_ms)
  scale_out$median_ms <- scale_ms_median
  scale_out$warm_compute_median_ms <- scale_comp_median
  scale_out$min_ms <- as.double(min(warm_runs_ms))
  scale_out$max_ms <- as.double(max(warm_runs_ms))

  results <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_metrics,
    parity_ms = as.double(parity_run$total_ms),
    scale_ms_median = scale_ms_median,
    scale_runs_ms = as_json_array(warm_runs_ms),
    scale_n = as.integer(first_scale$out$n_rows),
    scale = scale_out
  )

  # 3. Optional real CMS ACA Marketplace PUF check (matches bench_python.py)
  real_dir <- Sys.getenv("REAL_DATA_DIR", unset = "")
  puf_candidates <- character(0L)
  if (nzchar(real_dir)) {
    puf_candidates <- c(puf_candidates, file.path(real_dir, "aca_marketplace_puf_real.csv"))
  }
  puf_candidates <- c(
    puf_candidates,
    "/tmp/rust-econ-fleet/real_data/aca_marketplace_puf_real.csv",
    "/Users/ratna/scratch/rust-econ-fleet/real_data/aca_marketplace_puf_real.csv"
  )
  puf_existing <- puf_candidates[file.exists(puf_candidates)]
  if (length(puf_existing) > 0L) {
    puf_path <- puf_existing[1L]
    t_aca0 <- proc.time()[["elapsed"]]
    aca_res <- run_real_aca_puf(puf_path)
    aca_ms <- max(0.0, (proc.time()[["elapsed"]] - t_aca0) * 1000.0)
    results$real_aca_puf <- list(
      input = puf_path,
      elapsed_ms = aca_ms,
      aca = aca_res
    )
  }

  dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
  writeLines(to_json(results), con = out_path, useBytes = TRUE)

  cat(sprintf(
    "R benchmark complete (%s): parity=%.2f ms, scale median=%.2f ms (%d warm run(s), N=%d) -> %s\n",
    R.version.string,
    parity_run$total_ms,
    scale_ms_median,
    length(warm_runs_ms),
    first_scale$out$n_rows,
    out_path
  ))
}

main()
