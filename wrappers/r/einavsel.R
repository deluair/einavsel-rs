# Zero-extra-crate R wrapper for the compiled Rust `einavsel` (`einavsel-cli`) binary.
#
# Uses `data.table::fwrite` for fast zero-loss RFC-4180 CSV marshaling and a built-in
# pure-base-R RFC-8259 JSON parser (zero JSON package dependencies required).
#
# Quickstart:
#   source("wrappers/r/einavsel.R")
#   efc <- einavsel_efc(df, bootstrap_reps = 200L)
#   bunch <- einavsel_bunching(df$spending, kink = 2500, bin_width = 50)
#   aca <- einavsel_aca(plans_df)
#   aca$plan_transfers   # tidy data.frame

.einavsel_detect_script_dir <- function() {
  # Detect wrapper directory when loaded via source() or invoked via Rscript.
  frames <- sys.frames()
  for (i in rev(seq_along(frames))) {
    ofile <- frames[[i]]$ofile
    if (!is.null(ofile) && is.character(ofile) && nzchar(ofile)) {
      return(dirname(normalizePath(ofile, mustWork = FALSE)))
    }
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)))
  }
  normalizePath(getwd(), mustWork = FALSE)
}

.einavsel_wrapper_dir <- .einavsel_detect_script_dir()

# ---------------------------------------------------------------------------
# 1. Pure Base-R RFC-8259 JSON Parser (Zero External Dependencies)
# ---------------------------------------------------------------------------

.einavsel_parse_json <- function(text) {
  raw_str <- paste(text, collapse = "\n")
  chars <- strsplit(raw_str, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  pos <- 1L

  skip_ws <- function() {
    while (pos <= n && chars[pos] %in% c(" ", "\t", "\r", "\n")) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening quote
    out <- character(0L)
    buf_start <- pos
    flush_plain <- function(end_idx) {
      if (end_idx >= buf_start) {
        out <<- c(out, paste(chars[buf_start:end_idx], collapse = ""))
      }
    }
    while (pos <= n) {
      ch <- chars[pos]
      if (ch == "\"") {
        flush_plain(pos - 1L)
        pos <<- pos + 1L
        return(paste(out, collapse = ""))
      }
      if (ch == "\\") {
        flush_plain(pos - 1L)
        pos <<- pos + 1L
        if (pos > n) stop("Unterminated escape sequence in JSON string.")
        esc <- chars[pos]
        if (esc == "\"") {
          out <- c(out, "\"")
        } else if (esc == "\\") {
          out <- c(out, "\\")
        } else if (esc == "/") {
          out <- c(out, "/")
        } else if (esc == "b") {
          out <- c(out, "\b")
        } else if (esc == "f") {
          out <- c(out, "\f")
        } else if (esc == "n") {
          out <- c(out, "\n")
        } else if (esc == "r") {
          out <- c(out, "\r")
        } else if (esc == "t") {
          out <- c(out, "\t")
        } else if (esc == "u") {
          if (pos + 4L > n) stop("Truncated \\uXXXX escape in JSON string.")
          hex <- paste(chars[(pos + 1L):(pos + 4L)], collapse = "")
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
          pos <<- pos + 4L
        } else {
          stop(sprintf("Invalid JSON escape sequence: \\%s", esc))
        }
        pos <<- pos + 1L
        buf_start <- pos
      } else {
        pos <<- pos + 1L
      }
    }
    stop("Unterminated JSON string.")
  }

  parse_number <- function() {
    start <- pos
    if (pos <= n && chars[pos] == "-") pos <<- pos + 1L
    while (pos <= n && grepl("^[0-9]$", chars[pos])) pos <<- pos + 1L
    is_float <- FALSE
    if (pos <= n && chars[pos] == ".") {
      is_float <- TRUE
      pos <<- pos + 1L
      while (pos <= n && grepl("^[0-9]$", chars[pos])) pos <<- pos + 1L
    }
    if (pos <= n && chars[pos] %in% c("e", "E")) {
      is_float <- TRUE
      pos <<- pos + 1L
      if (pos <= n && chars[pos] %in% c("+", "-")) pos <<- pos + 1L
      while (pos <= n && grepl("^[0-9]$", chars[pos])) pos <<- pos + 1L
    }
    tok <- paste(chars[start:(pos - 1L)], collapse = "")
    val <- as.numeric(tok)
    if (!is_float && !is.na(val) && abs(val) <= 2147483647 && val == floor(val)) {
      return(as.integer(val))
    }
    val
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    items <- list()
    if (pos <= n && chars[pos] == "]") {
      pos <<- pos + 1L
      return(items)
    }
    idx <- 1L
    repeat {
      skip_ws()
      items[[idx]] <- parse_value()
      idx <- idx + 1L
      skip_ws()
      if (pos > n) stop("Unterminated JSON array.")
      if (chars[pos] == "]") {
        pos <<- pos + 1L
        break
      }
      if (chars[pos] != ",") stop(sprintf("Expected ',' or ']' in JSON array at pos %d", pos))
      pos <<- pos + 1L
    }
    # Simplify homogeneous atomic arrays to tidy R vectors.
    if (length(items) > 0L) {
      all_num <- all(vapply(items, function(x) is.numeric(x) && length(x) == 1L, logical(1L)))
      if (all_num) return(as.numeric(unlist(items, use.names = FALSE)))
      all_chr <- all(vapply(items, function(x) is.character(x) && length(x) == 1L, logical(1L)))
      if (all_chr) return(as.character(unlist(items, use.names = FALSE)))
      all_lgl <- all(vapply(items, function(x) is.logical(x) && length(x) == 1L, logical(1L)))
      if (all_lgl) return(as.logical(unlist(items, use.names = FALSE)))
    }
    items
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    obj <- list()
    if (pos <= n && chars[pos] == "}") {
      pos <<- pos + 1L
      return(obj)
    }
    repeat {
      skip_ws()
      if (pos > n || chars[pos] != "\"") {
        stop(sprintf("Expected string key in JSON object at pos %d", pos))
      }
      key <- parse_string()
      skip_ws()
      if (pos > n || chars[pos] != ":") {
        stop(sprintf("Expected ':' after key '%s' in JSON object", key))
      }
      pos <<- pos + 1L
      skip_ws()
      obj[[key]] <- parse_value()
      skip_ws()
      if (pos > n) stop("Unterminated JSON object.")
      if (chars[pos] == "}") {
        pos <<- pos + 1L
        break
      }
      if (chars[pos] != ",") stop(sprintf("Expected ',' or '}' in JSON object at pos %d", pos))
      pos <<- pos + 1L
    }
    obj
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) stop("Unexpected end of JSON input.")
    ch <- chars[pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      if (paste(chars[pos:min(n, pos + 3L)], collapse = "") != "true") stop("Invalid token.")
      pos <<- pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      if (paste(chars[pos:min(n, pos + 4L)], collapse = "") != "false") stop("Invalid token.")
      pos <<- pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      if (paste(chars[pos:min(n, pos + 3L)], collapse = "") != "null") stop("Invalid token.")
      pos <<- pos + 4L
      return(NA_real_)
    }
    if (ch == "-" || grepl("^[0-9]$", ch)) return(parse_number())
    stop(sprintf("Unexpected JSON character '%s' at pos %d", ch, pos))
  }

  val <- parse_value()
  skip_ws()
  if (pos <= n) stop(sprintf("Trailing characters in JSON at pos %d", pos))
  val
}

# ---------------------------------------------------------------------------
# 2. Binary Discovery & Tidying Helpers
# ---------------------------------------------------------------------------

einavsel_find_bin <- function(bin_path = NULL) {
  is_exec <- function(p) {
    is.character(p) && length(p) == 1L && nzchar(p) && file.exists(p) && !dir.exists(p)
  }

  if (!is.null(bin_path)) {
    p <- normalizePath(path.expand(bin_path), mustWork = FALSE)
    if (is_exec(p)) return(p)
    stop(sprintf("Specified einavsel binary does not exist: %s", p), call. = FALSE)
  }

  env_bin <- Sys.getenv("EINAVSEL_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- normalizePath(path.expand(env_bin), mustWork = FALSE)
    if (is_exec(p)) return(p)
    stop(sprintf("EINAVSEL_BIN does not exist: %s", p), call. = FALSE)
  }

  bin_names <- if (.Platform$OS.type == "windows") {
    c("einavsel.exe", "einavsel-cli.exe", "einavsel", "einavsel-cli")
  } else {
    c("einavsel", "einavsel-cli")
  }

  repo_root <- normalizePath(file.path(.einavsel_wrapper_dir, "..", ".."), mustWork = FALSE)
  target_dirs <- character(0L)
  cargo_td <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_td)) target_dirs <- c(target_dirs, path.expand(cargo_td))
  target_dirs <- c(
    target_dirs,
    file.path(repo_root, "target"),
    normalizePath(file.path(repo_root, "..", "..", "target"), mustWork = FALSE),
    file.path(getwd(), "target")
  )

  for (td in unique(target_dirs)) {
    for (prof in c("release", "debug")) {
      for (bn in bin_names) {
        cand <- file.path(td, prof, bn)
        if (is_exec(cand)) return(normalizePath(cand, mustWork = TRUE))
      }
    }
  }

  for (bn in bin_names) {
    found <- unname(Sys.which(bn))
    if (nzchar(found) && is_exec(found)) return(found)
  }

  stop(
    paste0(
      "Could not locate the compiled `einavsel` binary (crate `einavsel-cli`). ",
      "Build it with `cargo build --release` from the repository root, ",
      "add it to PATH, or set EINAVSEL_BIN=/path/to/einavsel."
    ),
    call. = FALSE
  )
}

.einavsel_write_csv <- function(data, tmp_csv) {
  if (is.character(data) && length(data) == 1L) {
    p <- normalizePath(path.expand(data), mustWork = FALSE)
    if (!file.exists(p)) stop(sprintf("Input CSV file does not exist: %s", p), call. = FALSE)
    return(list(path = p, cleanup = FALSE))
  }

  df <- if (is.data.frame(data)) {
    data
  } else if (is.list(data)) {
    as.data.frame(data, stringsAsFactors = FALSE)
  } else {
    stop("`data` must be a CSV path, data.frame/data.table, or named list of vectors.", call. = FALSE)
  }

  # Ensure integer-typed cluster columns serialize without decimal points for Rust i64 parser.
  int_cols <- intersect(names(df), c("cluster_id", "cluster", "firm_id", "market_id"))
  for (cname in int_cols) {
    df[[cname]] <- as.integer(df[[cname]])
  }

  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = tmp_csv, na = "", quote = "auto")
  } else {
    utils::write.csv(df, file = tmp_csv, row.names = FALSE, na = "")
  }
  list(path = tmp_csv, cleanup = TRUE)
}

.einavsel_rows_to_df <- function(rows) {
  if (!is.list(rows) || length(rows) == 0L || !is.list(rows[[1L]])) {
    return(rows)
  }
  cols <- names(rows[[1L]])
  out <- vector("list", length(cols))
  names(out) <- cols
  for (cn in cols) {
    vals <- lapply(rows, function(r) r[[cn]])
    if (all(vapply(vals, function(v) is.numeric(v) && length(v) == 1L, logical(1L)))) {
      out[[cn]] <- as.numeric(unlist(vals, use.names = FALSE))
    } else if (all(vapply(vals, function(v) is.character(v) && length(v) == 1L, logical(1L)))) {
      out[[cn]] <- as.character(unlist(vals, use.names = FALSE))
    } else {
      out[[cn]] <- unlist(vals, use.names = FALSE)
    }
  }
  as.data.frame(out, stringsAsFactors = FALSE)
}

.einavsel_tidy_efc <- function(efc) {
  efc$summary <- data.frame(
    term = c(
      "ac_slope_at_eq", "p_eq", "q_eq", "p_eff", "q_eff",
      "welfare_loss", "optimal_subsidy"
    ),
    estimate = c(
      efc$ac_slope_at_eq, efc$p_eq, efc$q_eq, efc$p_eff, efc$q_eff,
      efc$welfare_loss, efc$optimal_subsidy
    ),
    se = c(
      efc$ac_slope_se, efc$p_eq_se, efc$q_eq_se, efc$p_eff_se, efc$q_eff_se,
      efc$welfare_loss_se, efc$optimal_subsidy_se
    ),
    boot_se = c(
      efc$ac_slope_boot_se, efc$p_eq_boot_se, NA_real_, NA_real_, NA_real_,
      efc$welfare_loss_boot_se, efc$optimal_subsidy_boot_se
    ),
    stringsAsFactors = FALSE
  )
  efc
}

.einavsel_tidy_bunching <- function(bunch) {
  bunch$summary <- data.frame(
    term = c(
      "excess_mass_b", "delta_z", "elasticity_exact",
      "elasticity_linear", "elasticity_dynamic"
    ),
    estimate = c(
      bunch$excess_mass_b, bunch$delta_z, bunch$elasticity_exact,
      bunch$elasticity_linear, bunch$elasticity_dynamic
    ),
    se = c(
      bunch$se_b, NA_real_, bunch$se_elasticity_exact,
      bunch$se_elasticity_linear, NA_real_
    ),
    p_value = c(
      bunch$p_value_b, NA_real_, bunch$p_value_elasticity_exact,
      NA_real_, NA_real_
    ),
    stringsAsFactors = FALSE
  )
  bunch
}

.einavsel_tidy_aca <- function(aca) {
  if (!is.null(aca$plan_transfers)) {
    aca$plan_transfers <- .einavsel_rows_to_df(aca$plan_transfers)
  }
  aca
}

.einavsel_tidy_mh <- function(mh) {
  regime_keys <- c("full_model", "homogeneous_omega", "zero_correlation", "zero_moral_hazard")
  if (all(regime_keys %in% names(mh))) {
    mh$regimes <- data.frame(
      regime = vapply(regime_keys, function(k) as.character(mh[[k]]$label), character(1L)),
      mean_total_spending = vapply(regime_keys, function(k) as.numeric(mh[[k]]$mean_total_spending), numeric(1L)),
      mean_certainty_equivalent = vapply(regime_keys, function(k) as.numeric(mh[[k]]$mean_certainty_equivalent), numeric(1L)),
      social_welfare = vapply(regime_keys, function(k) as.numeric(mh[[k]]$social_welfare), numeric(1L)),
      stringsAsFactors = FALSE
    )
    rownames(mh$regimes) <- NULL
  }
  mh
}

.einavsel_run_cli <- function(subcommand, args, bin_path = NULL, use_output_file = TRUE) {
  bin <- einavsel_find_bin(bin_path)
  tmp_json <- tempfile(pattern = "einavsel_out_", fileext = ".json")
  on.exit(if (file.exists(tmp_json)) unlink(tmp_json), add = TRUE)

  cli_args <- c(subcommand, args)
  if (use_output_file) {
    cli_args <- c(cli_args, "--output", tmp_json, "--quiet")
  }

  out <- suppressWarnings(system2(bin, args = cli_args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop(
      sprintf(
        "einavsel `%s` failed (exit %d): %s",
        subcommand,
        as.integer(status),
        paste(out, collapse = "\n")
      ),
      call. = FALSE
    )
  }

  json_lines <- if (use_output_file) readLines(tmp_json, warn = FALSE, encoding = "UTF-8") else out
  parsed <- .einavsel_parse_json(json_lines)
  if (!is.null(parsed$efc)) parsed$efc <- .einavsel_tidy_efc(parsed$efc)
  if (!is.null(parsed$efc_ols)) parsed$efc_ols <- .einavsel_tidy_efc(parsed$efc_ols)
  if (!is.null(parsed$bunching)) parsed$bunching <- .einavsel_tidy_bunching(parsed$bunching)
  if (!is.null(parsed$aca)) parsed$aca <- .einavsel_tidy_aca(parsed$aca)
  if (!is.null(parsed$moral_hazard)) parsed$moral_hazard <- .einavsel_tidy_mh(parsed$moral_hazard)
  class(parsed) <- c("einavsel_result", "list")
  parsed
}

# ---------------------------------------------------------------------------
# 3. Public R API
# ---------------------------------------------------------------------------

einavsel_info <- function(bin_path = NULL) {
  .einavsel_run_cli("info", character(0L), bin_path = bin_path, use_output_file = FALSE)
}

einavsel_demo <- function(bootstrap_reps = 200L, seed = 2026L, threads = 0L, bin_path = NULL) {
  args <- c(
    "--json",
    "--bootstrap-reps", as.character(as.integer(bootstrap_reps)),
    "--seed", as.character(as.integer(seed)),
    "--threads", as.character(as.integer(threads))
  )
  .einavsel_run_cli("demo", args, bin_path = bin_path, use_output_file = TRUE)
}

einavsel_estimate <- function(
  data,
  mode = "auto",
  threads = 0L,
  bootstrap_reps = NULL,
  bootstrap_method = "residual",
  seed = 2026L,
  kink = NULL,
  bin_width = NULL,
  window_min = NULL,
  window_max = NULL,
  excl_lo = NULL,
  excl_hi = NULL,
  poly_degree = NULL,
  p1 = 0.25,
  p2 = 1.00,
  demand_spec = "linear",
  cost_spec = "linear",
  admin_load = 0.0,
  conduct = 0.0,
  bin_path = NULL
) {
  tmp_csv <- tempfile(pattern = "einavsel_in_", fileext = ".csv")
  marshaled <- .einavsel_write_csv(data, tmp_csv)
  if (isTRUE(marshaled$cleanup)) {
    on.exit(if (file.exists(tmp_csv)) unlink(tmp_csv), add = TRUE)
  }

  fmt_num <- function(x) sprintf("%.17g", as.numeric(x))
  args <- c(
    "--input", marshaled$path,
    "--mode", as.character(mode),
    "--threads", as.character(as.integer(threads)),
    "--seed", as.character(as.integer(seed)),
    "--bootstrap-method", as.character(bootstrap_method),
    "--p1", fmt_num(p1),
    "--p2", fmt_num(p2),
    "--demand-spec", as.character(demand_spec),
    "--cost-spec", as.character(cost_spec),
    "--admin-load", fmt_num(admin_load),
    "--conduct", fmt_num(conduct)
  )
  if (!is.null(bootstrap_reps)) args <- c(args, "--bootstrap-reps", as.character(as.integer(bootstrap_reps)))
  if (!is.null(kink)) args <- c(args, "--kink", fmt_num(kink))
  if (!is.null(bin_width)) args <- c(args, "--bin-width", fmt_num(bin_width))
  if (!is.null(window_min)) args <- c(args, "--window-min", fmt_num(window_min))
  if (!is.null(window_max)) args <- c(args, "--window-max", fmt_num(window_max))
  if (!is.null(excl_lo)) args <- c(args, "--excl-lo", fmt_num(excl_lo))
  if (!is.null(excl_hi)) args <- c(args, "--excl-hi", fmt_num(excl_hi))
  if (!is.null(poly_degree)) args <- c(args, "--poly-degree", as.character(as.integer(poly_degree)))

  .einavsel_run_cli("estimate", args, bin_path = bin_path, use_output_file = TRUE)
}

.einavsel_attach_meta <- function(sub, full) {
  for (k in c("n_rows", "threads", "io_ms", "compute_ms", "elapsed_ms")) {
    if (!is.null(full[[k]]) && is.null(sub[[k]])) sub[[k]] <- full[[k]]
  }
  sub$raw <- full
  class(sub) <- c("einavsel_result", "list")
  sub
}

einavsel_efc <- function(
  data = NULL,
  enrolled = NULL,
  price = NULL,
  cost = NULL,
  instrument = NULL,
  covariates = NULL,
  cluster_id = NULL,
  demand_spec = "linear",
  cost_spec = "linear",
  admin_load = 0.0,
  conduct = 0.0,
  bootstrap_reps = 0L,
  seed = 2026L,
  threads = 0L,
  bin_path = NULL
) {
  payload <- if (!is.null(data)) {
    if (is.data.frame(data) && (!is.null(enrolled) || !is.null(price) || !is.null(cost))) {
      # Allow column-name mapping on a data.frame, e.g. einavsel_efc(df, enrolled="buy", ...).
      tbl <- list(
        enrolled = data[[if (is.null(enrolled)) "enrolled" else enrolled]],
        price = data[[if (is.null(price)) "price" else price]],
        cost = data[[if (is.null(cost)) "cost" else cost]]
      )
      if (!is.null(instrument)) tbl$instrument <- data[[instrument]]
      if (!is.null(cluster_id)) tbl$cluster_id <- data[[cluster_id]]
      if (!is.null(covariates)) {
        for (i in seq_along(covariates)) {
          tbl[[paste0("x_", i)]] <- data[[covariates[[i]]]]
        }
      }
      as.data.frame(tbl, stringsAsFactors = FALSE)
    } else {
      data
    }
  } else {
    if (is.null(enrolled) || is.null(price) || is.null(cost)) {
      stop("Provide either `data` or all three vectors `(enrolled, price, cost)`.", call. = FALSE)
    }
    tbl <- list(enrolled = enrolled, price = price, cost = cost)
    if (!is.null(instrument)) tbl$instrument <- instrument
    if (!is.null(cluster_id)) tbl$cluster_id <- cluster_id
    if (!is.null(covariates)) {
      cov_mat <- as.matrix(covariates)
      for (j in seq_len(ncol(cov_mat))) {
        tbl[[paste0("x_", j)]] <- as.numeric(cov_mat[, j])
      }
    }
    as.data.frame(tbl, stringsAsFactors = FALSE)
  }

  full <- einavsel_estimate(
    data = payload,
    mode = "efc",
    demand_spec = demand_spec,
    cost_spec = cost_spec,
    admin_load = admin_load,
    conduct = conduct,
    bootstrap_reps = bootstrap_reps,
    seed = seed,
    threads = threads,
    bin_path = bin_path
  )
  .einavsel_attach_meta(full$efc, full)
}

einavsel_bunching <- function(
  data = NULL,
  spending = NULL,
  bin_center = NULL,
  bin_count = NULL,
  kink = NULL,
  bin_width = NULL,
  window_min = NULL,
  window_max = NULL,
  excl_lo = NULL,
  excl_hi = NULL,
  poly_degree = NULL,
  p1 = 0.25,
  p2 = 1.00,
  bootstrap_reps = 500L,
  bootstrap_method = "residual",
  seed = 2026L,
  threads = 0L,
  bin_path = NULL
) {
  payload <- if (!is.null(data)) {
    if (is.numeric(data) && is.null(dim(data))) {
      data.frame(spending = as.numeric(data))
    } else {
      data
    }
  } else if (!is.null(bin_center) && !is.null(bin_count)) {
    data.frame(bin_center = as.numeric(bin_center), bin_count = as.numeric(bin_count))
  } else if (!is.null(spending)) {
    data.frame(spending = as.numeric(spending))
  } else {
    stop("Provide a spending vector, `(bin_center, bin_count)`, or `data`.", call. = FALSE)
  }

  full <- einavsel_estimate(
    data = payload,
    mode = "bunching",
    kink = kink,
    bin_width = bin_width,
    window_min = window_min,
    window_max = window_max,
    excl_lo = excl_lo,
    excl_hi = excl_hi,
    poly_degree = poly_degree,
    p1 = p1,
    p2 = p2,
    bootstrap_reps = bootstrap_reps,
    bootstrap_method = bootstrap_method,
    seed = seed,
    threads = threads,
    bin_path = bin_path
  )
  .einavsel_attach_meta(full$bunching, full)
}

einavsel_aca <- function(data, threads = 0L, bin_path = NULL) {
  full <- einavsel_estimate(data = data, mode = "aca", threads = threads, bin_path = bin_path)
  .einavsel_attach_meta(full$aca, full)
}

einavsel_moral_hazard <- function(data = NULL, threads = 0L, bin_path = NULL) {
  payload <- if (is.null(data)) data.frame(placeholder = 0.0) else data
  full <- einavsel_estimate(data = payload, mode = "moral-hazard", threads = threads, bin_path = bin_path)
  .einavsel_attach_meta(full$moral_hazard, full)
}

print.einavsel_result <- function(x, ...) {
  cat("<einavsel_result>\n")
  if (!is.null(x$selection_regime) && !is.null(x$summary)) {
    cat(sprintf(
      "  EFC (2010): N=%s, enrolled=%s, IV=%s, regime=%s (%.2f ms)\n",
      x$n_obs, x$n_enrolled, x$used_iv, x$selection_regime, x$elapsed_ms
    ))
    print(x$summary, row.names = FALSE)
  } else if (!is.null(x$excess_mass_b) && !is.null(x$summary)) {
    cat(sprintf(
      "  Bunching: in_window=%.0f, bins=%d, R^2=%.4f (%.2f ms)\n",
      x$total_in_window, x$n_bins, x$r_squared, x$elapsed_ms
    ))
    print(x$summary, row.names = FALSE)
  } else if (!is.null(x$plan_transfers) && is.data.frame(x$plan_transfers)) {
    cat(sprintf(
      "  ACA Risk Adjustment: %d plans, state_avg_prem=%.2f, zero_sum=%.2e (%.2f ms)\n",
      x$n_plans, x$state_avg_premium, x$ra_zero_sum_residual, x$elapsed_ms
    ))
    print(x$plan_transfers[, c("plan_id", "market_share", "ra_transfer_pmpm", "rc_transfer_realized")], row.names = FALSE)
  } else if (!is.null(x$regimes) && is.data.frame(x$regimes)) {
    cat(sprintf(
      "  Selection-on-Moral-Hazard: SMH share=%.2f%%, welfare loss=%.2f (%.2f ms)\n",
      100 * x$selection_on_moral_hazard_share, x$smh_welfare_loss, x$elapsed_ms
    ))
    print(x$regimes, row.names = FALSE)
  } else {
    cat("  Fields:", paste(names(x), collapse = ", "), "\n")
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# 4. Runnable Example when Executed Directly via `Rscript wrappers/r/einavsel.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  set.seed(42L)
  n <- 3000L
  z <- runif(n, 200, 800)
  u <- rnorm(n)
  p <- z + 15 * u + rnorm(n, 0, 10)
  v <- runif(n, 0, 1000)
  y <- as.numeric(v >= p)
  c_cost <- ifelse(y == 1, 250 + 0.5 * v + 40 * u + rnorm(n, 0, 20), NA_real_)
  df_efc <- data.frame(enrolled = y, price = p, cost = c_cost, instrument = z)

  efc_res <- einavsel_efc(df_efc, bootstrap_reps = 100L, seed = 42L)
  print(efc_res)

  base_s <- rlnorm(10000L, meanlog = 7.75, sdlog = 0.55)
  spend <- ifelse(base_s >= 2500 & base_s <= 2820, 2500 + rnorm(10000L, 0, 18), base_s)
  bunch_res <- einavsel_bunching(pmax(spend, 0), bootstrap_reps = 200L, seed = 42L)
  print(bunch_res)

  plans <- data.frame(
    plan_id = c("Bronze", "Silver", "Gold", "Platinum"),
    tier = c("Bronze", "Silver", "Gold", "Platinum"),
    member_months = c(40000, 50000, 20000, 10000),
    premium_pmpm = c(350, 460, 580, 720),
    plrs = c(0.78, 1.10, 1.65, 2.10),
    av = c(0.60, 0.70, 0.80, 0.90),
    arf = c(1.25, 1.35, 1.50, 1.60),
    idf = c(1.00, 1.03, 1.08, 1.15),
    gcf = c(1.00, 1.02, 1.00, 0.98),
    allowable_claims = c(7500000, 18300000, 12500000, 8800000),
    admin_ratio = rep(0.20, 4L),
    hcrp_excess_claims = c(50000, 150000, 600000, 400000),
    stringsAsFactors = FALSE
  )
  aca_res <- einavsel_aca(plans)
  print(aca_res)
}
