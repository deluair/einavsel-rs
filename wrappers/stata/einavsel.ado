*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the compiled Rust `einavsel` (`einavsel-cli`) binary.
*! Marshals in-memory data to a temporary CSV, calls `einavsel` via `shell`,
*! parses JSON output in built-in Mata (zero SSC packages), and stores results
*! in both `e()` (estimation class) and `r()` scalars/matrices.
*!
*! Usage:
*!   adopath ++ wrappers/stata
*!
*!   * 1. Einav, Finkelstein & Cullen (2010, QJE) OLS or 2SLS
*!   einavsel enrolled price cost [if] [in], [iv(z) controls(x1 x2) cluster(firm) ///
*!       demand(linear|logit|probit) costspec(linear|exponential) adminload(0) ///
*!       conduct(0) reps(200) seed(2026) threads(0) bin("/path/to/einavsel")]
*!
*!   * 2. Saez / Chetty / Kleven / EFS (2015) Bunching (individual spending or pre-binned)
*!   einavsel spending [if] [in], mode(bunching) [kink(2500) binwidth(50) ///
*!       windowmin(1000) windowmax(4000) excllo(2400) exclhi(2600) poly(7) ///
*!       p1(0.25) p2(1.0) bootmethod(residual|multinomial) reps(500) seed(2026)]
*!   einavsel bin_center bin_count [if] [in], mode(bunching) [kink(2500) ...]
*!
*!   * 3. CMS/HHS-HCC ACA Risk Adjustment & Section 1342 Risk Corridors
*!   einavsel [varlist] [if] [in], mode(aca) [threads(0) bin("/path/to/einavsel")]
*!
*!   * 4. EFRSC (2013, AER) Selection-on-Moral-Hazard 4-regime decomposition
*!   einavsel, mode(moral-hazard) [threads(0) bin("/path/to/einavsel")]

program define einavsel, eclass
    version 16.0

    syntax [varlist(default=none)] [if] [in] [, ///
        Mode(string) ///
        IV(varname numeric) ///
        CONTrols(varlist numeric) ///
        CLuster(varname numeric) ///
        Demand(string) ///
        COSTspec(string) ///
        ADMINload(real 0) ///
        CONDuct(real 0) ///
        Kink(string) ///
        BINWidth(string) ///
        WINDOWMin(string) ///
        WINDOWMax(string) ///
        EXcllo(string) ///
        EXclhi(string) ///
        Poly(string) ///
        P1(real 0.25) ///
        P2(real 1.0) ///
        BOOTMethod(string) ///
        Reps(string) ///
        Seed(integer 2026) ///
        Threads(integer 0) ///
        BIN(string) ///
        noHeader ///
    ]

    if `"`mode'"' == "" {
        local nvars : word count `varlist'
        if `nvars' == 3 {
            local mode "efc"
        }
        else if `nvars' == 1 | `nvars' == 2 {
            local mode "bunching"
        }
        else {
            local mode "auto"
        }
    }
    local mode = lower(trim(`"`mode'"'))
    if "`mode'" == "moral_hazard" | "`mode'" == "mh" {
        local mode "moral-hazard"
    }
    if !inlist("`mode'", "auto", "efc", "bunching", "aca", "moral-hazard", "all") {
        di as err "invalid mode(`mode'): expected auto, efc, bunching, aca, moral-hazard, or all"
        exit 198
    }

    if `"`demand'"' == "" local demand "linear"
    if `"`costspec'"' == "" local costspec "linear"
    if `"`bootmethod'"' == "" local bootmethod "residual"

    // Resolve compiled Rust `einavsel` binary path.
    local env_bin  : environment EINAVSEL_BIN
    local cargo_td : environment CARGO_TARGET_DIR
    local path_env : environment PATH
    local bin_resolved ""
    mata: _es_resolve_bin(`"`bin'"', `"`env_bin'"', `"`cargo_td'"', `"`path_env'"')
    if `"`bin_resolved'"' == "" {
        di as err "Could not locate compiled `einavsel` binary (crate `einavsel-cli`)."
        di as err "Build with `cargo build --release`, add to PATH, set EINAVSEL_BIN, or pass bin(/path/to/einavsel)."
        exit 601
    }

    // Prepare temporary files for CSV marshaling, JSON results, and stderr capture.
    tempfile tmp_csv tmp_json tmp_err

    // Validate sample and export CSV inside preserve/restore so user data is untouched.
    local is_mh_empty = ("`mode'" == "moral-hazard" & _N == 0)
    if !`is_mh_empty' {
        marksample touse, novarlist
        qui count if `touse'
        local n_sample = r(N)
        if `n_sample' == 0 & "`mode'" != "moral-hazard" {
            error 2000
        }
    }
    else {
        local n_sample = 0
    }

    local depvar_name ""
    preserve
        if `is_mh_empty' | ("`mode'" == "moral-hazard" & "`varlist'" == "" & `n_sample' == 0) {
            clear
            qui set obs 1
            qui gen double placeholder = 0
            qui export delimited using `"`tmp_csv'"', replace
        }
        else {
            qui keep if `touse'
            local nvars : word count `varlist'

            if "`mode'" == "efc" & `nvars' > 0 {
                if `nvars' != 3 {
                    restore
                    di as err "mode(efc) with a varlist expects exactly 3 variables: enrolled price cost"
                    exit 198
                }
                tokenize `varlist'
                local v_enr "`1'"
                local v_prc "`2'"
                local v_cst "`3'"
                local depvar_name "`v_enr'"

                tempvar _enr _prc _cst
                qui gen double `_enr' = `v_enr'
                qui gen double `_prc' = `v_prc'
                qui gen double `_cst' = `v_cst'

                local keep_list "`_enr' `_prc' `_cst'"
                local has_iv = ("`iv'" != "")
                if `has_iv' {
                    tempvar _iv
                    qui gen double `_iv' = `iv'
                    local keep_list "`keep_list' `_iv'"
                }
                local has_cl = ("`cluster'" != "")
                if `has_cl' {
                    tempvar _cl
                    qui gen long `_cl' = round(`cluster')
                    local keep_list "`keep_list' `_cl'"
                }
                local n_cov = 0
                if "`controls'" != "" {
                    foreach cv of varlist `controls' {
                        local ++n_cov
                        tempvar _x`n_cov'
                        qui gen double `_x`n_cov'' = `cv'
                        local keep_list "`keep_list' `_x`n_cov''"
                    }
                }
                keep `keep_list'
                rename `_enr' enrolled
                rename `_prc' price
                rename `_cst' cost
                if `has_iv' rename `_iv' instrument
                if `has_cl' rename `_cl' cluster_id
                forvalues j = 1/`n_cov' {
                    rename `_x`j'' x_`j'
                }
                qui drop if missing(enrolled) | missing(price)
                if `has_iv' qui drop if missing(instrument)
                if `has_cl' qui drop if missing(cluster_id)
                forvalues j = 1/`n_cov' {
                    qui drop if missing(x_`j')
                }
                qui count
                local n_sample = r(N)
                if `n_sample' == 0 {
                    restore
                    error 2000
                }
            }
            else if "`mode'" == "bunching" & `nvars' > 0 {
                if `nvars' == 1 {
                    local v_sp "`varlist'"
                    local depvar_name "`v_sp'"
                    tempvar _sp
                    qui gen double `_sp' = `v_sp'
                    keep `_sp'
                    rename `_sp' spending
                    qui drop if missing(spending)
                }
                else if `nvars' == 2 {
                    tokenize `varlist'
                    local depvar_name "`2'"
                    tempvar _bc _bn
                    qui gen double `_bc' = `1'
                    qui gen double `_bn' = `2'
                    keep `_bc' `_bn'
                    rename `_bc' bin_center
                    rename `_bn' bin_count
                    qui drop if missing(bin_center) | missing(bin_count)
                }
                else {
                    restore
                    di as err "mode(bunching) expects 1 variable (spending) or 2 variables (bin_center bin_count)"
                    exit 198
                }
                qui count
                local n_sample = r(N)
                if `n_sample' == 0 {
                    restore
                    error 2000
                }
            }
            else if "`varlist'" != "" {
                keep `varlist'
            }

            // Use full IEEE-754 precision on numeric variables before CSV export.
            foreach v of varlist _all {
                capture confirm numeric variable `v'
                if _rc == 0 {
                    if "`v'" == "cluster_id" | "`v'" == "cluster" | "`v'" == "firm_id" | "`v'" == "market_id" {
                        format `v' %20.0f
                    }
                    else {
                        format `v' %24.17g
                    }
                }
            }
            qui export delimited using `"`tmp_csv'"', replace nolabel
        }
    restore

    // Assemble CLI invocation for `einavsel estimate`.
    local cli_args `"estimate --input "`tmp_csv'" --output "`tmp_json'" --quiet"'
    local cli_args `"`cli_args' --mode `mode' --threads `threads' --seed `seed'"'
    local cli_args `"`cli_args' --demand-spec `demand' --cost-spec `costspec'"'
    local cli_args `"`cli_args' --admin-load `adminload' --conduct `conduct'"'
    local cli_args `"`cli_args' --p1 `p1' --p2 `p2' --bootstrap-method `bootmethod'"'

    if `"`reps'"' != ""      local cli_args `"`cli_args' --bootstrap-reps `reps'"'
    if `"`kink'"' != ""      local cli_args `"`cli_args' --kink `kink'"'
    if `"`binwidth'"' != ""  local cli_args `"`cli_args' --bin-width `binwidth'"'
    if `"`windowmin'"' != "" local cli_args `"`cli_args' --window-min `windowmin'"'
    if `"`windowmax'"' != "" local cli_args `"`cli_args' --window-max `windowmax'"'
    if `"`excllo'"' != ""    local cli_args `"`cli_args' --excl-lo `excllo'"'
    if `"`exclhi'"' != ""    local cli_args `"`cli_args' --excl-hi `exclhi'"'
    if `"`poly'"' != ""      local cli_args `"`cli_args' --poly-degree `poly'"'

    // Execute compiled Rust binary via `shell` with stderr captured to temp file.
    local sh_cmd `""`bin_resolved'" `cli_args' 2>"`tmp_err'""'
    qui shell `sh_cmd'

    // Verify JSON output file was created and non-empty.
    capture confirm file `"`tmp_json'"'
    if _rc != 0 {
        di as err "einavsel CLI failed to produce output JSON:"
        capture confirm file `"`tmp_err'"'
        if _rc == 0 {
            type `"`tmp_err'"'
        }
        capture erase `"`tmp_csv'"'
        capture erase `"`tmp_err'"'
        exit 198
    }

    // Parse JSON in Mata and populate Stata matrices & locals for e() / r() posting.
    local es_scalar_names ""
    local es_local_names ""
    local es_n_locals = 0
    local es_has_b = 0
    local es_has_efc = 0
    local es_has_bunch = 0
    local es_has_aca = 0
    local es_has_mh = 0
    local es_has_demand_p = 0
    local es_has_ac_p = 0
    local es_has_poly = 0
    local es_has_plans = 0

    tempname _es_b _es_V _es_dp _es_ap _es_poly _es_plans _es_svals

    capture noisily mata: _es_load_json_to_stata( ///
        `"`tmp_json'"', ///
        "`_es_b'", "`_es_V'", "`_es_dp'", "`_es_ap'", "`_es_poly'", "`_es_plans'", "`_es_svals'" ///
    )
    local parse_rc = _rc

    capture erase `"`tmp_csv'"'
    capture erase `"`tmp_json'"'
    capture erase `"`tmp_err'"'

    if `parse_rc' != 0 {
        exit `parse_rc'
    }

    // Post e() estimation results (b, V when EFC or bunching ran; clear ereturn otherwise).
    if `es_has_b' == 1 {
        if `"`depvar_name'"' != "" {
            ereturn post `_es_b' `_es_V', obs(`n_sample') depname(`depvar_name')
        }
        else {
            ereturn post `_es_b' `_es_V', obs(`n_sample')
        }
    }
    else {
        ereturn clear
        ereturn scalar N = `n_sample'
    }

    ereturn local cmd "einavsel"
    ereturn local mode "`mode'"
    ereturn local bin `"`bin_resolved'"'

    local _idx = 0
    foreach sname of local es_scalar_names {
        local ++_idx
        ereturn scalar `sname' = `_es_svals'[`_idx', 1]
    }
    forvalues _j = 1/`es_n_locals' {
        ereturn local `_el_k`_j'' `"`_el_v`_j''"'
    }
    if `es_has_demand_p' == 1 ereturn matrix demand_params = `_es_dp'
    if `es_has_ac_p' == 1     ereturn matrix ac_params = `_es_ap'
    if `es_has_poly' == 1     ereturn matrix poly_coeffs = `_es_poly'
    if `es_has_plans' == 1    ereturn matrix plan_transfers = `_es_plans'

    // Display concise Stata-style results table unless `noheader` is requested.
    if "`header'" == "" {
        di as text ""
        di as text "{hline 72}"
        di as result "einavsel" as text " (Pure Base Rust Engine)   mode = " ///
            as result "`mode'" as text "   elapsed = " ///
            as result %7.2f e(elapsed_ms) as text " ms"
        di as text "{hline 72}"
        if `es_has_b' == 1 {
            ereturn display
        }
        if `es_has_efc' == 1 {
            di as text "  Selection regime : " as result "`e(selection_regime)'" ///
                as text "   (IV = " as result e(used_iv) as text ", N_enrolled = " ///
                as result e(n_enrolled) as text ")"
            if !missing(e(first_stage_f)) {
                di as text "  First-stage F    : " as result %10.2f e(first_stage_f) ///
                    as text "   (robust F = " as result %10.2f e(first_stage_robust_f) as text ")"
            }
        }
        if `es_has_bunch' == 1 {
            di as text "  Bunching window  : " as result e(n_bins) as text " bins (" ///
                as result e(n_excluded_bins) as text " excluded), R^2 = " ///
                as result %6.4f e(r_squared) as text ", mass_err = " ///
                as result %9.2e e(mass_conservation_error)
        }
        if `es_has_aca' == 1 {
            di as text "  ACA Risk Adjust  : " as result e(n_plans) as text " plans, state_avg_prem = $" ///
                as result %8.2f e(state_avg_premium) as text ", zero_sum = " ///
                as result %9.2e e(ra_zero_sum_residual)
            di as text "  Risk Corridors   : proration = " as result %6.4f e(rc_proration_factor) ///
                as text ", net fiscal outlay = " as result %10.2f e(rc_net_fiscal_outlay)
        }
        if `es_has_mh' == 1 {
            di as text "  Selection on MH  : SMH share = " ///
                as result %6.2f (100 * e(smh_share)) as text "%, incremental welfare loss = $" ///
                as result %8.2f e(smh_welfare_loss)
        }
        di as text "{hline 72}"
    }

    // Mirror all e() scalars and string locals into r() so callers can read either e() or r().
    _einavsel_mirror_r, scalars(`es_scalar_names') locals(`es_local_names')
end

program define _einavsel_mirror_r, rclass
    syntax [, SCAlars(string) LOCals(string)]
    foreach s of local scalars {
        if !missing(e(`s')) {
            return scalar `s' = e(`s')
        }
    }
    foreach l of local locals {
        return local `l' `"`e(`l')'"'
    }
    return local cmd "`e(cmd)'"
    return local mode "`e(mode)'"
end

// ===========================================================================
// Built-in Mata Helpers: Binary Discovery & Pure-Mata JSON Parser
// ===========================================================================
mata:
mata set matastrict on

void _es_resolve_bin(
    string scalar user_bin,
    string scalar env_bin,
    string scalar cargo_td,
    string scalar path_env
)
{
    string vector names, cands
    string scalar ado_dir, root, p, sep, dir
    string vector path_dirs
    real scalar i, j, k

    if (strlen(strtrim(user_bin)) > 0) {
        if (fileexists(user_bin)) {
            st_local("bin_resolved", user_bin)
            return
        }
        return
    }

    if (strlen(strtrim(env_bin)) > 0 && fileexists(env_bin)) {
        st_local("bin_resolved", env_bin)
        return
    }

    if (c("os") == "Windows") {
        names = ("einavsel.exe", "einavsel-cli.exe", "einavsel", "einavsel-cli")
        sep = ";"
    }
    else {
        names = ("einavsel", "einavsel-cli")
        sep = ":"
    }

    // Candidate target directories: CARGO_TARGET_DIR, cwd/target, ../target, ../../target.
    cands = J(1, 0, "")
    if (strlen(strtrim(cargo_td)) > 0) {
        cands = (cands, cargo_td)
    }
    cands = (cands, "target", "../target", "../../target", "../../../target")

    // Also inspect location of einavsel.ado via `findfile` if available.
    if (stata("capture findfile einavsel.ado", 1) == 0) {
        ado_dir = st_global("r(fn)")
        k = strrpos(ado_dir, "/")
        if (k == 0) k = strrpos(ado_dir, "\")
        if (k > 0) {
            root = substr(ado_dir, 1, k - 1)
            cands = (cands, root + "/../../target", root + "/../../../../target")
        }
    }

    for (i = 1; i <= cols(cands); i++) {
        for (j = 1; j <= cols(names); j++) {
            p = cands[i] + "/release/" + names[j]
            if (fileexists(p)) {
                st_local("bin_resolved", p)
                return
            }
            p = cands[i] + "/debug/" + names[j]
            if (fileexists(p)) {
                st_local("bin_resolved", p)
                return
            }
        }
    }

    // Fall back to searching system PATH.
    if (strlen(path_env) > 0) {
        path_dirs = tokens(path_env, sep)
        for (i = 1; i <= cols(path_dirs); i++) {
            dir = path_dirs[i]
            if (dir == sep || strlen(dir) == 0) continue
            for (j = 1; j <= cols(names); j++) {
                p = dir + "/" + names[j]
                if (fileexists(p)) {
                    st_local("bin_resolved", p)
                    return
                }
            }
        }
    }
}

// ---- Minimal Recursive-Descent JSON AST in Mata ----

struct _es_jval {
    string scalar kind            // "null" | "bool" | "num" | "str" | "arr" | "obj"
    real scalar num_val
    string scalar str_val
    string colvector keys
    pointer(struct _es_jval scalar) colvector children
}

struct _es_jparser {
    string scalar src
    real scalar pos
    real scalar len
}

void _es_skip_ws(struct _es_jparser scalar p)
{
    string scalar ch
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (ch == " " || ch == char(9) || ch == char(10) || ch == char(13)) {
            p.pos = p.pos + 1
        }
        else {
            break
        }
    }
}

string scalar _es_parse_str(struct _es_jparser scalar p)
{
    string scalar out, ch, esc
    p.pos = p.pos + 1
    out = ""
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (ch == `"""') {
            p.pos = p.pos + 1
            return(out)
        }
        if (ch == "\") {
            p.pos = p.pos + 1
            esc = substr(p.src, p.pos, 1)
            if (esc == `"""' || esc == "\" || esc == "/") out = out + esc
            else if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u") {
                p.pos = p.pos + 4
            }
            p.pos = p.pos + 1
        }
        else {
            out = out + ch
            p.pos = p.pos + 1
        }
    }
    _error(3498, "Unterminated JSON string")
}

pointer(struct _es_jval scalar) _es_new_jval()
{
    struct _es_jval scalar v
    return(&v)
}

pointer(struct _es_jval scalar) _es_parse_val(struct _es_jparser scalar p)
{
    pointer(struct _es_jval scalar) node, child
    string scalar ch, tok, key
    real scalar start

    _es_skip_ws(p)
    node = _es_new_jval()
    ch = substr(p.src, p.pos, 1)

    if (ch == "{") {
        node->kind = "obj"
        node->keys = J(0, 1, "")
        node->children = J(0, 1, NULL)
        p.pos = p.pos + 1
        _es_skip_ws(p)
        if (substr(p.src, p.pos, 1) == "}") {
            p.pos = p.pos + 1
            return(node)
        }
        while (1) {
            _es_skip_ws(p)
            key = _es_parse_str(p)
            _es_skip_ws(p)
            if (substr(p.src, p.pos, 1) != ":") _error(3498, "Expected ':' in JSON object")
            p.pos = p.pos + 1
            child = _es_parse_val(p)
            node->keys = (node->keys \ key)
            node->children = (node->children \ child)
            _es_skip_ws(p)
            ch = substr(p.src, p.pos, 1)
            if (ch == "}") {
                p.pos = p.pos + 1
                break
            }
            if (ch != ",") _error(3498, "Expected ',' or '}' in JSON object")
            p.pos = p.pos + 1
        }
        return(node)
    }

    if (ch == "[") {
        node->kind = "arr"
        node->children = J(0, 1, NULL)
        p.pos = p.pos + 1
        _es_skip_ws(p)
        if (substr(p.src, p.pos, 1) == "]") {
            p.pos = p.pos + 1
            return(node)
        }
        while (1) {
            child = _es_parse_val(p)
            node->children = (node->children \ child)
            _es_skip_ws(p)
            ch = substr(p.src, p.pos, 1)
            if (ch == "]") {
                p.pos = p.pos + 1
                break
            }
            if (ch != ",") _error(3498, "Expected ',' or ']' in JSON array")
            p.pos = p.pos + 1
        }
        return(node)
    }

    if (ch == `"""') {
        node->kind = "str"
        node->str_val = _es_parse_str(p)
        return(node)
    }

    if (ch == "t") {
        node->kind = "bool"
        node->num_val = 1
        p.pos = p.pos + 4
        return(node)
    }
    if (ch == "f") {
        node->kind = "bool"
        node->num_val = 0
        p.pos = p.pos + 5
        return(node)
    }
    if (ch == "n") {
        node->kind = "null"
        node->num_val = .
        p.pos = p.pos + 4
        return(node)
    }

    start = p.pos
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (strpos("0123456789+-eE.", ch) > 0) {
            p.pos = p.pos + 1
        }
        else {
            break
        }
    }
    tok = substr(p.src, start, p.pos - start)
    node->kind = "num"
    node->num_val = strtoreal(tok)
    return(node)
}

real scalar _es_is_kind(pointer(struct _es_jval scalar) v, string scalar k)
{
    if (v == NULL) return(0)
    return(v->kind == k)
}

pointer(struct _es_jval scalar) _es_obj_get(
    pointer(struct _es_jval scalar) obj,
    string scalar key
)
{
    real scalar i
    if (!_es_is_kind(obj, "obj")) return(NULL)
    for (i = 1; i <= rows(obj->keys); i++) {
        if (obj->keys[i] == key) return(obj->children[i])
    }
    return(NULL)
}

real scalar _es_get_num(pointer(struct _es_jval scalar) obj, string scalar key)
{
    pointer(struct _es_jval scalar) v
    v = _es_obj_get(obj, key)
    if (v == NULL) return(.)
    if (v->kind == "num" || v->kind == "bool") return(v->num_val)
    return(.)
}

string scalar _es_get_str(pointer(struct _es_jval scalar) obj, string scalar key)
{
    pointer(struct _es_jval scalar) v
    v = _es_obj_get(obj, key)
    if (!_es_is_kind(v, "str")) return("")
    return(v->str_val)
}

real rowvector _es_get_num_vec(pointer(struct _es_jval scalar) obj, string scalar key)
{
    pointer(struct _es_jval scalar) v, elem
    real rowvector out
    real scalar i, n
    v = _es_obj_get(obj, key)
    if (!_es_is_kind(v, "arr")) return(J(1, 0, .))
    n = rows(v->children)
    out = J(1, n, .)
    for (i = 1; i <= n; i++) {
        elem = v->children[i]
        if (elem != NULL) {
            if (elem->kind == "num" || elem->kind == "bool") {
                out[i] = elem->num_val
            }
        }
    }
    return(out)
}

void _es_emit_scalar(
    string scalar name,
    real scalar val,
    string scalar list_ref,
    real colvector svals
)
{
    string scalar cur
    if (missing(val)) return
    svals = (svals \ val)
    cur = st_local(list_ref)
    if (strlen(cur) == 0) st_local(list_ref, name)
    else st_local(list_ref, cur + " " + name)
}

void _es_emit_local(string scalar name, string scalar val, string scalar list_ref)
{
    string scalar cur
    real scalar idx
    if (strlen(val) == 0) return
    idx = strtoreal(st_local("es_n_locals")) + 1
    st_local("es_n_locals", strofreal(idx))
    st_local("_el_k" + strofreal(idx), name)
    st_local("_el_v" + strofreal(idx), val)
    cur = st_local(list_ref)
    if (strlen(cur) == 0) st_local(list_ref, name)
    else st_local(list_ref, cur + " " + name)
}

void _es_copy_obj_scalars(
    pointer(struct _es_jval scalar) obj,
    string rowvector keys,
    string scalar prefix,
    real colvector svals
)
{
    real scalar i
    string scalar k, target
    for (i = 1; i <= cols(keys); i++) {
        k = keys[i]
        target = prefix + k
        _es_emit_scalar(target, _es_get_num(obj, k), "es_scalar_names", svals)
    }
}

void _es_load_json_to_stata(
    string scalar json_path,
    string scalar b_name,
    string scalar V_name,
    string scalar dp_name,
    string scalar ap_name,
    string scalar poly_name,
    string scalar plans_name,
    string scalar svals_name
)
{
    real scalar fh, i, n_plans, e_ex
    string scalar line, full_text, pid
    struct _es_jparser scalar parser
    pointer(struct _es_jval scalar) root, efc, bunch, aca, fit, mh, pt_arr, pt_row, reg
    real rowvector b_vec, se_vec, dp_vec, ap_vec, poly_vec
    real colvector svals
    real matrix V_mat, pt_mat
    string matrix cstripe, rstripe

    svals = J(0, 1, .)
    fh = fopen(json_path, "r")
    full_text = ""
    while ((line = fget(fh)) != J(0, 0, "")) {
        full_text = full_text + line + char(10)
    }
    fclose(fh)

    parser.src = full_text
    parser.pos = 1
    parser.len = strlen(full_text)
    root = _es_parse_val(parser)

    // Top-level runtime metadata scalars.
    _es_copy_obj_scalars(root, ("n_rows", "threads", "io_ms", "compute_ms", "elapsed_ms"), "", svals)

    // 1. EFC (2010) & Mahoney-Weyl (2017)
    efc = _es_obj_get(root, "efc")
    if (_es_is_kind(efc, "obj")) {
        st_local("es_has_efc", "1")
        _es_copy_obj_scalars(efc, (
            "n_obs", "n_enrolled", "used_iv",
            "demand_intercept", "demand_slope", "ac_intercept", "ac_slope",
            "demand_r2", "ac_r2", "first_stage_f", "first_stage_robust_f",
            "first_stage_p_value", "ac_slope_at_eq", "ac_slope_se",
            "ac_slope_boot_se", "p_eq", "p_eq_se", "p_eq_boot_se",
            "q_eq", "q_eq_se", "p_eff", "p_eff_se", "q_eff", "q_eff_se",
            "mc_at_eq", "welfare_loss", "welfare_loss_se",
            "welfare_loss_boot_se", "welfare_loss_p_value",
            "optimal_subsidy", "optimal_subsidy_se", "optimal_subsidy_boot_se",
            "second_best_subsidy", "p_imperfect_comp", "q_imperfect_comp",
            "welfare_loss_imperfect_comp"
        ), "", svals)
        _es_emit_local("selection_regime", _es_get_str(efc, "selection_regime"), "es_local_names")
        _es_emit_local("eq_regime", _es_get_str(efc, "eq_regime"), "es_local_names")
        _es_emit_local("eff_regime", _es_get_str(efc, "eff_regime"), "es_local_names")

        dp_vec = _es_get_num_vec(efc, "demand_params")
        if (cols(dp_vec) > 0) {
            st_matrix(dp_name, dp_vec)
            st_local("es_has_demand_p", "1")
        }
        ap_vec = _es_get_num_vec(efc, "ac_params")
        if (cols(ap_vec) > 0) {
            st_matrix(ap_name, ap_vec)
            st_local("es_has_ac_p", "1")
        }

        // Build e(b) and diagonal e(V) for `ereturn display`.
        b_vec = (
            _es_get_num(efc, "p_eq"),
            _es_get_num(efc, "q_eq"),
            _es_get_num(efc, "p_eff"),
            _es_get_num(efc, "q_eff"),
            _es_get_num(efc, "welfare_loss"),
            _es_get_num(efc, "optimal_subsidy"),
            _es_get_num(efc, "ac_slope_at_eq")
        )
        se_vec = (
            _es_get_num(efc, "p_eq_se"),
            _es_get_num(efc, "q_eq_se"),
            _es_get_num(efc, "p_eff_se"),
            _es_get_num(efc, "q_eff_se"),
            _es_get_num(efc, "welfare_loss_se"),
            _es_get_num(efc, "optimal_subsidy_se"),
            _es_get_num(efc, "ac_slope_se")
        )
        for (i = 1; i <= cols(se_vec); i++) {
            if (missing(se_vec[i])) se_vec[i] = 0
        }
        V_mat = diag(se_vec :^ 2)
        cstripe = (
            "", "p_eq" \
            "", "q_eq" \
            "", "p_eff" \
            "", "q_eff" \
            "", "welfare_loss" \
            "", "optimal_subsidy" \
            "", "ac_slope_at_eq"
        )
        st_matrix(b_name, b_vec)
        st_matrixcolstripe(b_name, cstripe)
        st_matrix(V_name, V_mat)
        st_matrixrowstripe(V_name, cstripe)
        st_matrixcolstripe(V_name, cstripe)
        st_local("es_has_b", "1")
    }

    // 2. Bunching (Saez / Chetty / Kleven / EFS)
    bunch = _es_obj_get(root, "bunching")
    if (_es_is_kind(bunch, "obj")) {
        st_local("es_has_bunch", "1")
        _es_copy_obj_scalars(bunch, (
            "total_in_window", "n_bins", "n_included_bins", "n_excluded_bins",
            "df", "r_squared", "rmse", "integration_shift_factor",
            "mass_conservation_error", "excess_count", "counterfactual_height",
            "excess_mass_b", "delta_z", "elasticity_exact",
            "elasticity_linear", "elasticity_dynamic", "se_b",
            "se_elasticity_exact", "se_elasticity_linear", "t_stat_b",
            "p_value_b", "p_value_elasticity_exact",
            "bootstrap_valid_reps", "bootstrap_failed_reps"
        ), "", svals)

        poly_vec = _es_get_num_vec(bunch, "poly_coeffs")
        if (cols(poly_vec) > 0) {
            st_matrix(poly_name, poly_vec)
            st_local("es_has_poly", "1")
        }

        // If EFC did not post e(b), post bunching estimates into e(b)/e(V).
        if (st_local("es_has_b") != "1") {
            e_ex = _es_get_num(bunch, "elasticity_exact")
            if (!missing(e_ex)) {
                b_vec = (
                    _es_get_num(bunch, "excess_mass_b"),
                    _es_get_num(bunch, "delta_z"),
                    e_ex,
                    _es_get_num(bunch, "elasticity_linear")
                )
                se_vec = (
                    _es_get_num(bunch, "se_b"),
                    0,
                    _es_get_num(bunch, "se_elasticity_exact"),
                    _es_get_num(bunch, "se_elasticity_linear")
                )
                cstripe = (
                    "", "excess_mass_b" \
                    "", "delta_z" \
                    "", "elasticity_exact" \
                    "", "elasticity_linear"
                )
            }
            else {
                b_vec = (
                    _es_get_num(bunch, "excess_mass_b"),
                    _es_get_num(bunch, "delta_z"),
                    _es_get_num(bunch, "elasticity_linear")
                )
                se_vec = (
                    _es_get_num(bunch, "se_b"),
                    0,
                    _es_get_num(bunch, "se_elasticity_linear")
                )
                cstripe = (
                    "", "excess_mass_b" \
                    "", "delta_z" \
                    "", "elasticity_linear"
                )
            }
            for (i = 1; i <= cols(se_vec); i++) {
                if (missing(se_vec[i])) se_vec[i] = 0
            }
            V_mat = diag(se_vec :^ 2)
            st_matrix(b_name, b_vec)
            st_matrixcolstripe(b_name, cstripe)
            st_matrix(V_name, V_mat)
            st_matrixrowstripe(V_name, cstripe)
            st_matrixcolstripe(V_name, cstripe)
            st_local("es_has_b", "1")
        }
    }

    // 3. ACA Risk Adjustment, HCRP & Risk Corridors
    aca = _es_obj_get(root, "aca")
    if (_es_is_kind(aca, "obj")) {
        st_local("es_has_aca", "1")
        _es_copy_obj_scalars(aca, (
            "n_plans", "total_member_months", "state_avg_premium",
            "adjusted_premium_base", "hcrp_charge_rate",
            "ra_zero_sum_residual", "hcrp_zero_sum_residual",
            "rc_total_collections", "rc_total_statutory_payouts",
            "rc_proration_factor", "rc_net_fiscal_outlay"
        ), "", svals)

        fit = _es_obj_get(aca, "payment_fit")
        if (_es_is_kind(fit, "obj")) {
            _es_emit_scalar("fit_r2_no_ra", _es_get_num(fit, "r2_without_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_r2_ra", _es_get_num(fit, "r2_with_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_cpm_no_ra", _es_get_num(fit, "cpm_without_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_cpm_ra", _es_get_num(fit, "cpm_with_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_power_ra", _es_get_num(fit, "power_with_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_pr_dev_no_ra", _es_get_num(fit, "mean_abs_decile_pr_dev_without_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_pr_dev_ra", _es_get_num(fit, "mean_abs_decile_pr_dev_with_ra"), "es_scalar_names", svals)
            _es_emit_scalar("fit_layton_red", _es_get_num(fit, "layton_selection_reduction_share"), "es_scalar_names", svals)
        }

        pt_arr = _es_obj_get(aca, "plan_transfers")
        if (_es_is_kind(pt_arr, "arr")) {
            n_plans = rows(pt_arr->children)
            if (n_plans > 0) {
            pt_mat = J(n_plans, 10, .)
            rstripe = J(n_plans, 2, "")
            for (i = 1; i <= n_plans; i++) {
                pt_row = pt_arr->children[i]
                pid = _es_get_str(pt_row, "plan_id")
                // Sanitize plan_id into a valid Stata matrix row name (<= 32 chars).
                pid = subinstr(pid, "-", "_", .)
                pid = subinstr(pid, " ", "_", .)
                pid = subinstr(pid, ".", "_", .)
                if (strlen(pid) == 0 || strpos("0123456789", substr(pid, 1, 1)) > 0) {
                    pid = "p_" + pid
                }
                if (strlen(pid) > 32) pid = substr(pid, 1, 32)
                rstripe[i, 2] = pid
                pt_mat[i, 1]  = _es_get_num(pt_row, "market_share")
                pt_mat[i, 2]  = _es_get_num(pt_row, "relative_risk_index")
                pt_mat[i, 3]  = _es_get_num(pt_row, "relative_rating_index")
                pt_mat[i, 4]  = _es_get_num(pt_row, "ra_transfer_pmpm")
                pt_mat[i, 5]  = _es_get_num(pt_row, "ra_transfer_total")
                pt_mat[i, 6]  = _es_get_num(pt_row, "hcrp_transfer_total")
                pt_mat[i, 7]  = _es_get_num(pt_row, "rc_cost_ratio")
                pt_mat[i, 8]  = _es_get_num(pt_row, "rc_transfer_realized")
                pt_mat[i, 9]  = _es_get_num(pt_row, "margin_pre_transfer")
                pt_mat[i, 10] = _es_get_num(pt_row, "margin_post_transfer")
            }
            cstripe = (
                "", "market_share" \
                "", "rel_risk_idx" \
                "", "rel_rating_idx" \
                "", "ra_pmpm" \
                "", "ra_total" \
                "", "hcrp_total" \
                "", "rc_cost_ratio" \
                "", "rc_realized" \
                "", "margin_pre" \
                "", "margin_post"
            )
            st_matrix(plans_name, pt_mat)
            st_matrixrowstripe(plans_name, rstripe)
            st_matrixcolstripe(plans_name, cstripe)
            st_local("es_has_plans", "1")
            }
        }
    }

    // 4. Selection on Moral Hazard (EFRSC 2013)
    mh = _es_obj_get(root, "moral_hazard")
    if (_es_is_kind(mh, "obj")) {
        st_local("es_has_mh", "1")
        _es_emit_scalar("smh_share", _es_get_num(mh, "selection_on_moral_hazard_share"), "es_scalar_names", svals)
        _es_emit_scalar("smh_welfare_loss", _es_get_num(mh, "smh_welfare_loss"), "es_scalar_names", svals)

        reg = _es_obj_get(mh, "full_model")
        if (reg != NULL) {
            _es_emit_scalar("mh_full_spending", _es_get_num(reg, "mean_total_spending"), "es_scalar_names", svals)
            _es_emit_scalar("mh_full_ce", _es_get_num(reg, "mean_certainty_equivalent"), "es_scalar_names", svals)
            _es_emit_scalar("mh_full_welfare", _es_get_num(reg, "social_welfare"), "es_scalar_names", svals)
        }
        reg = _es_obj_get(mh, "homogeneous_omega")
        if (reg != NULL) {
            _es_emit_scalar("mh_homog_spending", _es_get_num(reg, "mean_total_spending"), "es_scalar_names", svals)
            _es_emit_scalar("mh_homog_welfare", _es_get_num(reg, "social_welfare"), "es_scalar_names", svals)
        }
        reg = _es_obj_get(mh, "zero_correlation")
        if (reg != NULL) {
            _es_emit_scalar("mh_zerocorr_spending", _es_get_num(reg, "mean_total_spending"), "es_scalar_names", svals)
            _es_emit_scalar("mh_zerocorr_welfare", _es_get_num(reg, "social_welfare"), "es_scalar_names", svals)
        }
        reg = _es_obj_get(mh, "zero_moral_hazard")
        if (reg != NULL) {
            _es_emit_scalar("mh_zeromh_spending", _es_get_num(reg, "mean_total_spending"), "es_scalar_names", svals)
            _es_emit_scalar("mh_zeromh_welfare", _es_get_num(reg, "social_welfare"), "es_scalar_names", svals)
        }
    }

    if (rows(svals) > 0) {
        st_matrix(svals_name, svals)
    }
}
end
