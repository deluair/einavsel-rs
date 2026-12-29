//! Zero-dependency production CLI for `einavsel-core`.
//!
//! Commands:
//! - `estimate --input <csv> --output <json> [--threads N] [--mode auto|efc|bunching|aca|moral-hazard|all] ...`
//! - `parity   --input <csv> --output <json> [--threads N] ...`
//! - `bench    --input <csv> --runs <R> --threads <N> --output <json> ...`
//! - `demo     [--threads N] [--json]`
//! - `efc | bunching | aca | moral-hazard` (convenience aliases for `estimate --mode <...>`)
//! - `info | help | --version`

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use einavsel_core::aca::{
    aggregate_enrollees_to_plans, compute_payment_fit, simulate_aca_transfers,
    solve_aca_equilibrium_with_threads, AcaEnrolleeRecord, AcaEquilibriumConfig, AcaPlanInput,
    AcaTransferSummary, MetalTier, PaymentFitMetrics, RiskAdjustmentConfig, RiskCorridorBudgetMode,
    RiskCorridorConfig,
};
use einavsel_core::bunching::{
    estimate_bunching_from_bins, estimate_bunching_from_spending,
    solve_iterative_integration_constraint, solve_notch_structural_elasticity, BinAlignment,
    BootstrapMethod, BunchingConfig, BunchingResult, DynamicPartDParams, IntegrationConstraint,
    KinkSpec, NormalizationMode,
};
use einavsel_core::efc::{
    estimate_efc, solve_linear_efc_welfare, AverageCostSpec, CovariateCentering, DemandSpec,
    EfcConfig, EfcDataset, EfcResult, EquilibriumRegime, SelectionRegime,
};
use einavsel_core::io::{CsvTable, JsonValue};
use einavsel_core::linalg::Matrix;
use einavsel_core::moral_hazard::{
    decompose_selection_on_moral_hazard, linear_coinsurance_ce_decomposition, optimal_utilization,
    MoralHazardConfig, MoralHazardParams, PiecewisePlan, SelectionMoralHazardDecomposition,
};
use einavsel_core::rng::Rng;
use einavsel_core::stats::{quantile, Welford};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunMode {
    Auto,
    Efc,
    Bunching,
    Aca,
    MoralHazard,
    All,
}

impl RunMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "efc" => Ok(Self::Efc),
            "bunching" => Ok(Self::Bunching),
            "aca" => Ok(Self::Aca),
            "moral-hazard" | "moral_hazard" | "mh" => Ok(Self::MoralHazard),
            "all" => Ok(Self::All),
            other => Err(format!(
                "invalid --mode `{other}`; expected auto, efc, bunching, aca, moral-hazard, or all"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Efc => "efc",
            Self::Bunching => "bunching",
            Self::Aca => "aca",
            Self::MoralHazard => "moral-hazard",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone)]
struct CliOptions {
    input: Option<String>,
    output: Option<String>,
    threads: usize,
    runs: usize,
    mode: RunMode,
    bootstrap_reps: Option<usize>,
    seed: u64,
    kink: Option<f64>,
    bin_width: Option<f64>,
    window_min: Option<f64>,
    window_max: Option<f64>,
    excl_lo: Option<f64>,
    excl_hi: Option<f64>,
    poly_degree: Option<usize>,
    p1: f64,
    p2: f64,
    bootstrap_method: BootstrapMethod,
    demand_spec: DemandSpec,
    cost_spec: AverageCostSpec,
    admin_load: f64,
    conduct: f64,
    json_output: bool,
    quiet: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            threads: 0,
            runs: 3,
            mode: RunMode::Auto,
            bootstrap_reps: None,
            seed: 2026,
            kink: None,
            bin_width: None,
            window_min: None,
            window_max: None,
            excl_lo: None,
            excl_hi: None,
            poly_degree: None,
            p1: 0.25,
            p2: 1.00,
            bootstrap_method: BootstrapMethod::Residual,
            demand_spec: DemandSpec::Linear,
            cost_spec: AverageCostSpec::Linear,
            admin_load: 0.0,
            conduct: 0.0,
            json_output: false,
            quiet: false,
        }
    }
}

fn parse_options(args: &[String]) -> Result<CliOptions, String> {
    let mut opts = CliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let raw = &args[i];
        let (flag, inline_val) = match raw.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (raw.as_str(), None),
        };
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for `{name}`"))
        };

        match flag {
            "--input" | "-i" => opts.input = Some(next_val(&mut i, flag)?),
            "--output" | "-o" => opts.output = Some(next_val(&mut i, flag)?),
            "--threads" | "-t" => {
                let s = next_val(&mut i, flag)?;
                opts.threads = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads `{s}`"))?;
            }
            "--runs" | "-r" => {
                let s = next_val(&mut i, flag)?;
                let r = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --runs `{s}`"))?;
                if r == 0 {
                    return Err(String::from("--runs must be >= 1"));
                }
                opts.runs = r;
            }
            "--mode" | "-m" => {
                let s = next_val(&mut i, flag)?;
                opts.mode = RunMode::parse(&s)?;
            }
            "--bootstrap-reps" | "--boot" => {
                let s = next_val(&mut i, flag)?;
                opts.bootstrap_reps = Some(
                    s.parse::<usize>()
                        .map_err(|_| format!("invalid --bootstrap-reps `{s}`"))?,
                );
            }
            "--seed" => {
                let s = next_val(&mut i, flag)?;
                opts.seed = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed `{s}`"))?;
            }
            "--kink" => {
                let s = next_val(&mut i, flag)?;
                opts.kink = Some(
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --kink `{s}`"))?,
                );
            }
            "--bin-width" => {
                let s = next_val(&mut i, flag)?;
                opts.bin_width = Some(
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --bin-width `{s}`"))?,
                );
            }
            "--window-min" => {
                let s = next_val(&mut i, flag)?;
                opts.window_min = Some(
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --window-min `{s}`"))?,
                );
            }
            "--window-max" => {
                let s = next_val(&mut i, flag)?;
                opts.window_max = Some(
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --window-max `{s}`"))?,
                );
            }
            "--excl-lo" => {
                let s = next_val(&mut i, flag)?;
                opts.excl_lo = Some(
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --excl-lo `{s}`"))?,
                );
            }
            "--excl-hi" => {
                let s = next_val(&mut i, flag)?;
                opts.excl_hi = Some(
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --excl-hi `{s}`"))?,
                );
            }
            "--poly-degree" => {
                let s = next_val(&mut i, flag)?;
                opts.poly_degree = Some(
                    s.parse::<usize>()
                        .map_err(|_| format!("invalid --poly-degree `{s}`"))?,
                );
            }
            "--p1" => {
                let s = next_val(&mut i, flag)?;
                opts.p1 = s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --p1 `{s}`"))?;
            }
            "--p2" => {
                let s = next_val(&mut i, flag)?;
                opts.p2 = s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --p2 `{s}`"))?;
            }
            "--bootstrap-method" => {
                let s = next_val(&mut i, flag)?;
                opts.bootstrap_method = match s.to_ascii_lowercase().as_str() {
                    "residual" => BootstrapMethod::Residual,
                    "multinomial" => BootstrapMethod::Multinomial,
                    other => {
                        return Err(format!(
                            "invalid --bootstrap-method `{other}`; expected residual or multinomial"
                        ))
                    }
                };
            }
            "--demand-spec" => {
                let s = next_val(&mut i, flag)?;
                opts.demand_spec = match s.to_ascii_lowercase().as_str() {
                    "linear" => DemandSpec::Linear,
                    "logit" => DemandSpec::Logit,
                    "probit" => DemandSpec::Probit,
                    other => {
                        return Err(format!(
                            "invalid --demand-spec `{other}`; expected linear, logit, or probit"
                        ))
                    }
                };
            }
            "--cost-spec" => {
                let s = next_val(&mut i, flag)?;
                opts.cost_spec = match s.to_ascii_lowercase().as_str() {
                    "linear" => AverageCostSpec::Linear,
                    "exponential" | "exp" => AverageCostSpec::Exponential,
                    other => {
                        return Err(format!(
                            "invalid --cost-spec `{other}`; expected linear or exponential"
                        ))
                    }
                };
            }
            "--admin-load" => {
                let s = next_val(&mut i, flag)?;
                opts.admin_load = s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --admin-load `{s}`"))?;
            }
            "--conduct" => {
                let s = next_val(&mut i, flag)?;
                opts.conduct = s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --conduct `{s}`"))?;
            }
            "--json" => opts.json_output = true,
            "--quiet" | "-q" => opts.quiet = true,
            other => return Err(format!("unknown option `{other}`; run `einavsel --help`")),
        }
        i += 1;
    }
    Ok(opts)
}

fn effective_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        requested
    }
    .max(1)
}

fn write_json_output(
    value: &JsonValue,
    output_path: Option<&str>,
    quiet: bool,
) -> Result<(), String> {
    let pretty = value.to_json_pretty();
    if let Some(path_str) = output_path {
        let path = Path::new(path_str);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create directory `{}`: {e}", parent.display())
                })?;
            }
        }
        let mut file = File::create(path)
            .map_err(|e| format!("failed to create output file `{path_str}`: {e}"))?;
        file.write_all(pretty.as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .map_err(|e| format!("failed to write output file `{path_str}`: {e}"))?;
    }
    if !quiet {
        println!("{pretty}");
    }
    Ok(())
}

fn find_col<'a>(table: &CsvTable, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|&name| table.column_index(name).is_ok())
}

fn selection_regime_str(r: SelectionRegime) -> &'static str {
    match r {
        SelectionRegime::Adverse => "adverse",
        SelectionRegime::Advantageous => "advantageous",
        SelectionRegime::Neutral => "neutral",
    }
}

fn eq_regime_str(r: EquilibriumRegime) -> &'static str {
    match r {
        EquilibriumRegime::Interior => "interior",
        EquilibriumRegime::FullCoverage => "full_coverage",
        EquilibriumRegime::Unravelled => "unravelled",
    }
}

fn opt_num(v: Option<f64>) -> JsonValue {
    match v {
        Some(x) if x.is_finite() => JsonValue::Number(x),
        _ => JsonValue::Null,
    }
}

fn num_array(slice: &[f64]) -> JsonValue {
    JsonValue::Array(slice.iter().map(|&x| JsonValue::Number(x)).collect())
}

fn efc_result_to_json(res: &EfcResult) -> JsonValue {
    JsonValue::Object(vec![
        (String::from("n_obs"), JsonValue::Integer(res.n_obs as i64)),
        (
            String::from("n_enrolled"),
            JsonValue::Integer(res.n_enrolled as i64),
        ),
        (String::from("used_iv"), JsonValue::Bool(res.used_iv)),
        (
            String::from("demand_intercept"),
            JsonValue::Number(res.curves.demand_intercept),
        ),
        (
            String::from("demand_slope"),
            JsonValue::Number(res.curves.demand_slope),
        ),
        (
            String::from("ac_intercept"),
            JsonValue::Number(res.curves.ac_intercept),
        ),
        (
            String::from("ac_slope"),
            JsonValue::Number(res.curves.ac_slope),
        ),
        (
            String::from("demand_params"),
            num_array(&res.curves.demand_params),
        ),
        (String::from("ac_params"), num_array(&res.curves.ac_params)),
        (String::from("demand_r2"), JsonValue::Number(res.demand_r2)),
        (String::from("ac_r2"), JsonValue::Number(res.ac_r2)),
        (String::from("first_stage_f"), opt_num(res.first_stage_f)),
        (
            String::from("first_stage_robust_f"),
            opt_num(res.first_stage_robust_f),
        ),
        (
            String::from("first_stage_p_value"),
            opt_num(res.first_stage_p_value),
        ),
        (
            String::from("selection_regime"),
            JsonValue::String(String::from(selection_regime_str(res.selection_regime))),
        ),
        (
            String::from("eq_regime"),
            JsonValue::String(String::from(eq_regime_str(res.eq_regime))),
        ),
        (
            String::from("eff_regime"),
            JsonValue::String(String::from(eq_regime_str(res.eff_regime))),
        ),
        (
            String::from("ac_slope_at_eq"),
            JsonValue::Number(res.ac_slope_at_eq.estimate),
        ),
        (
            String::from("ac_slope_se"),
            JsonValue::Number(res.ac_slope_at_eq.delta_se),
        ),
        (
            String::from("ac_slope_boot_se"),
            opt_num(res.ac_slope_at_eq.bootstrap_se),
        ),
        (String::from("p_eq"), JsonValue::Number(res.p_eq.estimate)),
        (
            String::from("p_eq_se"),
            JsonValue::Number(res.p_eq.delta_se),
        ),
        (String::from("p_eq_boot_se"), opt_num(res.p_eq.bootstrap_se)),
        (String::from("q_eq"), JsonValue::Number(res.q_eq.estimate)),
        (
            String::from("q_eq_se"),
            JsonValue::Number(res.q_eq.delta_se),
        ),
        (String::from("p_eff"), JsonValue::Number(res.p_eff.estimate)),
        (
            String::from("p_eff_se"),
            JsonValue::Number(res.p_eff.delta_se),
        ),
        (String::from("q_eff"), JsonValue::Number(res.q_eff.estimate)),
        (
            String::from("q_eff_se"),
            JsonValue::Number(res.q_eff.delta_se),
        ),
        (String::from("mc_at_eq"), JsonValue::Number(res.mc_at_eq)),
        (
            String::from("welfare_loss"),
            JsonValue::Number(res.welfare_loss.estimate),
        ),
        (
            String::from("welfare_loss_se"),
            JsonValue::Number(res.welfare_loss.delta_se),
        ),
        (
            String::from("welfare_loss_boot_se"),
            opt_num(res.welfare_loss.bootstrap_se),
        ),
        (
            String::from("welfare_loss_p_value"),
            JsonValue::Number(res.welfare_loss.p_value),
        ),
        (
            String::from("optimal_subsidy"),
            JsonValue::Number(res.optimal_subsidy.estimate),
        ),
        (
            String::from("optimal_subsidy_se"),
            JsonValue::Number(res.optimal_subsidy.delta_se),
        ),
        (
            String::from("optimal_subsidy_boot_se"),
            opt_num(res.optimal_subsidy.bootstrap_se),
        ),
        (
            String::from("second_best_subsidy"),
            JsonValue::Number(res.second_best_subsidy),
        ),
        (
            String::from("p_imperfect_comp"),
            JsonValue::Number(res.p_imperfect_comp),
        ),
        (
            String::from("q_imperfect_comp"),
            JsonValue::Number(res.q_imperfect_comp),
        ),
        (
            String::from("welfare_loss_imperfect_comp"),
            JsonValue::Number(res.welfare_loss_imperfect_comp),
        ),
    ])
}

fn bunching_result_to_json(res: &BunchingResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            String::from("total_in_window"),
            JsonValue::Number(res.total_in_window),
        ),
        (
            String::from("n_bins"),
            JsonValue::Integer(res.bins.len() as i64),
        ),
        (
            String::from("n_included_bins"),
            JsonValue::Integer(res.n_included_bins as i64),
        ),
        (
            String::from("n_excluded_bins"),
            JsonValue::Integer(res.n_excluded_bins as i64),
        ),
        (String::from("df"), JsonValue::Integer(res.df as i64)),
        (String::from("r_squared"), JsonValue::Number(res.r_squared)),
        (String::from("rmse"), JsonValue::Number(res.rmse)),
        (String::from("poly_coeffs"), num_array(&res.poly_coeffs)),
        (
            String::from("integration_shift_factor"),
            JsonValue::Number(res.integration_shift_factor),
        ),
        (
            String::from("mass_conservation_error"),
            JsonValue::Number(res.mass_conservation_error),
        ),
        (
            String::from("excess_count"),
            JsonValue::Number(res.excess_count),
        ),
        (
            String::from("counterfactual_height"),
            JsonValue::Number(res.counterfactual_height),
        ),
        (
            String::from("excess_mass_b"),
            JsonValue::Number(res.excess_mass_b),
        ),
        (String::from("delta_z"), JsonValue::Number(res.delta_z)),
        (
            String::from("elasticity_exact"),
            opt_num(res.elasticity_exact),
        ),
        (
            String::from("elasticity_linear"),
            JsonValue::Number(res.elasticity_linear),
        ),
        (
            String::from("elasticity_dynamic"),
            opt_num(res.elasticity_dynamic),
        ),
        (String::from("se_b"), opt_num(res.se_b)),
        (
            String::from("se_elasticity_exact"),
            opt_num(res.se_elasticity_exact),
        ),
        (
            String::from("se_elasticity_linear"),
            opt_num(res.se_elasticity_linear),
        ),
        (String::from("t_stat_b"), opt_num(res.t_stat_b)),
        (String::from("p_value_b"), opt_num(res.p_value_b)),
        (
            String::from("p_value_elasticity_exact"),
            opt_num(res.p_value_elasticity_exact),
        ),
        (
            String::from("bootstrap_valid_reps"),
            JsonValue::Integer(res.bootstrap_valid_reps as i64),
        ),
        (
            String::from("bootstrap_failed_reps"),
            JsonValue::Integer(res.bootstrap_failed_reps as i64),
        ),
    ])
}

fn aca_summary_to_json(summary: &AcaTransferSummary, fit: Option<&PaymentFitMetrics>) -> JsonValue {
    let plans_json: Vec<JsonValue> = summary
        .plan_transfers
        .iter()
        .map(|p| {
            JsonValue::Object(vec![
                (
                    String::from("plan_id"),
                    JsonValue::String(p.plan_id.clone()),
                ),
                (
                    String::from("market_share"),
                    JsonValue::Number(p.market_share),
                ),
                (
                    String::from("relative_risk_index"),
                    JsonValue::Number(p.relative_risk_index),
                ),
                (
                    String::from("relative_rating_index"),
                    JsonValue::Number(p.relative_rating_index),
                ),
                (
                    String::from("ra_transfer_pmpm"),
                    JsonValue::Number(p.ra_transfer_pmpm),
                ),
                (
                    String::from("ra_transfer_total"),
                    JsonValue::Number(p.ra_transfer_total),
                ),
                (
                    String::from("hcrp_transfer_total"),
                    JsonValue::Number(p.hcrp_transfer_total),
                ),
                (
                    String::from("rc_cost_ratio"),
                    JsonValue::Number(p.rc_cost_ratio),
                ),
                (
                    String::from("rc_transfer_realized"),
                    JsonValue::Number(p.rc_transfer_realized),
                ),
                (
                    String::from("margin_pre_transfer"),
                    JsonValue::Number(p.margin_pre_transfer),
                ),
                (
                    String::from("margin_post_transfer"),
                    JsonValue::Number(p.margin_post_transfer),
                ),
            ])
        })
        .collect();

    let mut entries = vec![
        (
            String::from("n_plans"),
            JsonValue::Integer(summary.plan_transfers.len() as i64),
        ),
        (
            String::from("total_member_months"),
            JsonValue::Number(summary.total_member_months),
        ),
        (
            String::from("state_avg_premium"),
            JsonValue::Number(summary.state_avg_premium),
        ),
        (
            String::from("adjusted_premium_base"),
            JsonValue::Number(summary.adjusted_premium_base),
        ),
        (
            String::from("hcrp_charge_rate"),
            JsonValue::Number(summary.hcrp_charge_rate),
        ),
        (
            String::from("ra_zero_sum_residual"),
            JsonValue::Number(summary.ra_zero_sum_residual),
        ),
        (
            String::from("hcrp_zero_sum_residual"),
            JsonValue::Number(summary.hcrp_zero_sum_residual),
        ),
        (
            String::from("rc_total_collections"),
            JsonValue::Number(summary.rc_total_collections),
        ),
        (
            String::from("rc_total_statutory_payouts"),
            JsonValue::Number(summary.rc_total_statutory_payouts),
        ),
        (
            String::from("rc_proration_factor"),
            JsonValue::Number(summary.rc_proration_factor),
        ),
        (
            String::from("rc_net_fiscal_outlay"),
            JsonValue::Number(summary.rc_net_fiscal_outlay),
        ),
        (String::from("plan_transfers"), JsonValue::Array(plans_json)),
    ];

    if let Some(f) = fit {
        entries.push((
            String::from("payment_fit"),
            JsonValue::Object(vec![
                (
                    String::from("r2_without_ra"),
                    JsonValue::Number(f.r2_without_ra),
                ),
                (String::from("r2_with_ra"), JsonValue::Number(f.r2_with_ra)),
                (
                    String::from("cpm_without_ra"),
                    JsonValue::Number(f.cpm_without_ra),
                ),
                (
                    String::from("cpm_with_ra"),
                    JsonValue::Number(f.cpm_with_ra),
                ),
                (
                    String::from("power_with_ra"),
                    JsonValue::Number(f.power_with_ra),
                ),
                (
                    String::from("mean_abs_decile_pr_dev_without_ra"),
                    JsonValue::Number(f.mean_abs_decile_pr_dev_without_ra),
                ),
                (
                    String::from("mean_abs_decile_pr_dev_with_ra"),
                    JsonValue::Number(f.mean_abs_decile_pr_dev_with_ra),
                ),
                (
                    String::from("layton_selection_reduction_share"),
                    JsonValue::Number(f.layton_selection_reduction_share),
                ),
                (
                    String::from("decile_pr_without_ra"),
                    num_array(&f.decile_pr_without_ra),
                ),
                (
                    String::from("decile_pr_with_ra"),
                    num_array(&f.decile_pr_with_ra),
                ),
            ]),
        ));
    }

    JsonValue::Object(entries)
}

fn mh_decomp_to_json(d: &SelectionMoralHazardDecomposition) -> JsonValue {
    let regime_json = |r: &einavsel_core::moral_hazard::CounterfactualRegimeSummary| {
        JsonValue::Object(vec![
            (String::from("label"), JsonValue::String(r.label.clone())),
            (String::from("plan_shares"), num_array(&r.plan_shares)),
            (String::from("plan_avg_costs"), num_array(&r.plan_avg_costs)),
            (
                String::from("equilibrium_premiums"),
                num_array(&r.equilibrium_premiums),
            ),
            (
                String::from("mean_total_spending"),
                JsonValue::Number(r.mean_total_spending),
            ),
            (
                String::from("mean_certainty_equivalent"),
                JsonValue::Number(r.mean_certainty_equivalent),
            ),
            (
                String::from("social_welfare"),
                JsonValue::Number(r.social_welfare),
            ),
        ])
    };
    JsonValue::Object(vec![
        (String::from("full_model"), regime_json(&d.full_model)),
        (
            String::from("homogeneous_omega"),
            regime_json(&d.homogeneous_omega),
        ),
        (
            String::from("zero_correlation"),
            regime_json(&d.zero_correlation),
        ),
        (
            String::from("zero_moral_hazard"),
            regime_json(&d.zero_moral_hazard),
        ),
        (
            String::from("selection_on_moral_hazard_share"),
            JsonValue::Number(d.selection_on_moral_hazard_share),
        ),
        (
            String::from("smh_welfare_loss"),
            JsonValue::Number(d.smh_welfare_loss),
        ),
    ])
}

/// Parse an EFC dataset from a CSV table if standard EFC columns are present.
fn try_parse_efc_dataset(table: &CsvTable) -> Result<Option<EfcDataset>, String> {
    let enr_col = find_col(table, &["enrolled", "y", "bought", "purchased"]);
    let price_col = find_col(table, &["price", "p", "premium"]);
    let cost_col = find_col(table, &["cost", "c", "insurer_cost", "claims"]);

    let (Some(enr_name), Some(price_name), Some(cost_name)) = (enr_col, price_col, cost_col) else {
        return Ok(None);
    };

    let enrolled = table.column_f64(enr_name).map_err(|e| e.to_string())?;
    let price = table.column_f64(price_name).map_err(|e| e.to_string())?;
    let cost = table
        .column_optional_f64(cost_name)
        .map_err(|e| e.to_string())?;
    let n = enrolled.len();

    let instruments =
        if let Some(z_name) = find_col(table, &["instrument", "z", "iv", "price_instrument"]) {
            let z_vec = table.column_f64(z_name).map_err(|e| e.to_string())?;
            Some(Matrix::from_vec(n, 1, z_vec).map_err(|e| e.to_string())?)
        } else {
            None
        };

    let cluster_ids =
        if let Some(c_name) = find_col(table, &["cluster_id", "cluster", "firm_id", "market_id"]) {
            let raw = table.column_i64(c_name).map_err(|e| e.to_string())?;
            Some(raw.into_iter().map(|v| v as u64).collect())
        } else {
            None
        };

    // Detect optional covariates prefixed by `x_` or `cov_`, or named `x`, `x1`, `x2`.
    let mut cov_cols = Vec::new();
    for h in table.headers() {
        let name = h.trim();
        if (name.starts_with("x_")
            || name.starts_with("cov_")
            || matches!(name, "x" | "x1" | "x2" | "x3"))
            && name != enr_name
            && name != price_name
            && name != cost_name
        {
            cov_cols.push(name.to_string());
        }
    }
    let covariates = if !cov_cols.is_empty() {
        let k = cov_cols.len();
        let mut flat = vec![0.0_f64; n * k];
        for (c, col_name) in cov_cols.iter().enumerate() {
            let col_vec = table.column_f64(col_name).map_err(|e| e.to_string())?;
            for r in 0..n {
                flat[r * k + c] = col_vec[r];
            }
        }
        Some(Matrix::from_vec(n, k, flat).map_err(|e| e.to_string())?)
    } else {
        None
    };

    Ok(Some(EfcDataset {
        enrolled,
        price,
        cost,
        covariates,
        instruments,
        cluster_ids,
    }))
}

/// Build a validated `BunchingConfig` from CLI options and observed spending / bin span.
///
/// Uses robust quantiles `(q05, q50, q95)` when supplied so heavy-tailed real CMS payment
/// distributions are never distorted by extreme aggregate outliers, while preserving exact
/// canonical Medicare Part D defaults (`z* = 2500`, `delta = 50`, `[1000, 4000]`) whenever
/// the data span covers the Part D donut-hole scale.
fn build_bunching_config(
    opts: &CliOptions,
    q_lo: f64,
    q_med: f64,
    q_hi: f64,
    default_boot_reps: usize,
) -> BunchingConfig {
    let part_d_kink = 2500.0_f64;
    let looks_like_part_d = q_lo <= 1800.0 && (3200.0..=50_000.0).contains(&q_hi);
    let kink_z = opts.kink.unwrap_or(if looks_like_part_d {
        part_d_kink
    } else {
        q_med.max(1.0)
    });
    let span = (q_hi - q_lo).max(100.0);
    let default_bw = if (kink_z - part_d_kink).abs() < 1e-6 && looks_like_part_d {
        50.0
    } else {
        (span / 40.0).max(1.0)
    };
    let bin_width = opts.bin_width.unwrap_or(default_bw);
    let default_wmin = if (kink_z - part_d_kink).abs() < 1e-6 && looks_like_part_d {
        1000.0
    } else {
        (kink_z - 20.0 * bin_width).max(q_lo)
    };
    let window_min = opts.window_min.unwrap_or(default_wmin);
    let default_wmax = if (kink_z - part_d_kink).abs() < 1e-6 && looks_like_part_d {
        4000.0
    } else {
        (kink_z + 20.0 * bin_width).min(q_hi)
    };
    let window_max = opts.window_max.unwrap_or(default_wmax);
    let excl_lo = opts.excl_lo.unwrap_or(kink_z - 2.0 * bin_width);
    let excl_hi = opts.excl_hi.unwrap_or(kink_z + 2.0 * bin_width);
    let poly_degree = opts
        .poly_degree
        .unwrap_or(if looks_like_part_d { 7 } else { 5 });

    BunchingConfig {
        kink: KinkSpec {
            threshold: kink_z,
            price_below: opts.p1,
            price_above: opts.p2,
        },
        bin_width,
        window_min,
        window_max,
        excluded_lower: excl_lo,
        excluded_upper: excl_hi,
        poly_degree,
        alignment: BinAlignment::CenteredOnKink,
        integration_constraint: IntegrationConstraint::MultiplicativeUpperShift,
        normalization: NormalizationMode::ExcludedWindowAverage,
        bootstrap_method: opts.bootstrap_method,
        bootstrap_reps: opts.bootstrap_reps.unwrap_or(default_boot_reps),
        bootstrap_seed: opts.seed,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: Some(DynamicPartDParams {
            discount_weight: 0.5,
            eoy_price_below: opts.p1,
            eoy_price_above: 0.5 * (opts.p1 + opts.p2),
        }),
        num_threads: opts.threads,
    }
}

/// Parse pre-binned or individual-spending bunching inputs from a CSV table.
enum BunchingInput {
    Bins { centers: Vec<f64>, counts: Vec<f64> },
    Spending(Vec<f64>),
}

fn try_parse_bunching_input(
    table: &CsvTable,
    explicit_bunching: bool,
) -> Result<Option<BunchingInput>, String> {
    if let (Some(c_col), Some(n_col)) = (
        find_col(table, &["bin_center", "center", "z_bin"]),
        find_col(table, &["bin_count", "count", "observed", "c_j"]),
    ) {
        let centers = table.column_f64(c_col).map_err(|e| e.to_string())?;
        let counts = table.column_f64(n_col).map_err(|e| e.to_string())?;
        return Ok(Some(BunchingInput::Bins { centers, counts }));
    }
    let individual_col = find_col(
        table,
        &[
            "spending",
            "part_d_spending",
            "annual_spending",
            "total_spending",
            "drug_spending",
        ],
    );
    // Only treat provider-level `tot_mdcr_pymt_amt` as a bunching input when bunching mode
    // is explicitly requested (in `auto` mode, CMS HRRP provider files run the ACA risk-payment model).
    let s_col = individual_col.or_else(|| {
        if explicit_bunching {
            find_col(table, &["tot_mdcr_pymt_amt"])
        } else {
            None
        }
    });
    if let Some(col_name) = s_col {
        let filter = if table.column_index("smry_ctgry").is_ok() {
            Some(("smry_ctgry", "PROVIDER"))
        } else {
            None
        };
        let vals = table
            .column_f64_nonneg_filtered(col_name, filter)
            .map_err(|e| e.to_string())?;
        if vals.len() >= 20 {
            return Ok(Some(BunchingInput::Spending(vals)));
        }
    }
    Ok(None)
}

fn parse_metal_tier(s: &str) -> MetalTier {
    match s.trim().to_ascii_lowercase().as_str() {
        "bronze" => MetalTier::Bronze,
        "silver" => MetalTier::Silver,
        "gold" => MetalTier::Gold,
        "platinum" => MetalTier::Platinum,
        "catastrophic" => MetalTier::Catastrophic,
        _ => MetalTier::Silver,
    }
}

/// Parse ACA plan-level, enrollee-level, or real CMS ACA Marketplace PUF records.
fn try_run_aca_from_table(
    table: &CsvTable,
    _threads: usize,
) -> Result<Option<(AcaTransferSummary, Option<PaymentFitMetrics>)>, String> {
    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_cfg = RiskCorridorConfig {
        budget_mode: RiskCorridorBudgetMode::BudgetNeutralProrated,
        ..RiskCorridorConfig::default()
    };

    // Case 1: Explicit ACA plan-level CSV.
    if table.column_index("member_months").is_ok()
        && table.column_index("premium_pmpm").is_ok()
        && table.column_index("plrs").is_ok()
        && table.column_index("av").is_ok()
    {
        let ids = table
            .column_str("plan_id")
            .unwrap_or_else(|_| (0..table.num_rows()).map(|i| format!("Plan-{i}")).collect());
        let mm = table
            .column_f64("member_months")
            .map_err(|e| e.to_string())?;
        let prem = table
            .column_f64("premium_pmpm")
            .map_err(|e| e.to_string())?;
        let plrs = table.column_f64("plrs").map_err(|e| e.to_string())?;
        let av = table.column_f64("av").map_err(|e| e.to_string())?;
        let arf = table
            .column_f64("arf")
            .unwrap_or_else(|_| vec![1.3; table.num_rows()]);
        let tiers: Vec<MetalTier> = table
            .column_str("tier")
            .map(|v| v.iter().map(|s| parse_metal_tier(s)).collect())
            .unwrap_or_else(|_| {
                av.iter()
                    .map(|&a| {
                        if a < 0.65 {
                            MetalTier::Bronze
                        } else if a < 0.75 {
                            MetalTier::Silver
                        } else if a < 0.85 {
                            MetalTier::Gold
                        } else {
                            MetalTier::Platinum
                        }
                    })
                    .collect()
            });
        let idf = table
            .column_f64("idf")
            .unwrap_or_else(|_| tiers.iter().map(|t| t.default_idf()).collect());
        let gcf = table
            .column_f64("gcf")
            .unwrap_or_else(|_| vec![1.0; table.num_rows()]);
        let claims = table.column_f64("allowable_claims").unwrap_or_else(|_| {
            mm.iter()
                .zip(prem.iter())
                .map(|(&m, &p)| 0.80 * m * p)
                .collect()
        });
        let admin = table
            .column_f64("admin_ratio")
            .unwrap_or_else(|_| vec![0.20; table.num_rows()]);
        let hcrp = table
            .column_f64("hcrp_excess_claims")
            .unwrap_or_else(|_| vec![0.0; table.num_rows()]);

        let mut plans = Vec::with_capacity(table.num_rows());
        for i in 0..table.num_rows() {
            plans.push(AcaPlanInput {
                plan_id: ids[i].clone(),
                tier: tiers[i],
                member_months: mm[i],
                premium_pmpm: prem[i],
                plrs: plrs[i],
                av: av[i],
                arf: arf[i],
                idf: idf[i],
                gcf: gcf[i],
                allowable_claims: claims[i],
                admin_ratio: admin[i],
                hcrp_excess_claims: hcrp[i],
            });
        }
        let summary =
            simulate_aca_transfers(&plans, &ra_cfg, &rc_cfg).map_err(|e| e.to_string())?;
        return Ok(Some((summary, None)));
    }

    // Case 2: Real CMS ACA Marketplace Service Area PUF CSV (`StateCode`, `IssuerId`, `ServiceAreaId`).
    if table.column_index("StateCode").is_ok()
        && table.column_index("IssuerId").is_ok()
        && table.column_index("ServiceAreaId").is_ok()
    {
        let states = table.column_str("StateCode").map_err(|e| e.to_string())?;
        let issuers = table.column_str("IssuerId").map_err(|e| e.to_string())?;
        let areas = table
            .column_str("ServiceAreaId")
            .map_err(|e| e.to_string())?;

        // Aggregate county/service-area footprint per (State, Issuer) from real CMS PUF records.
        let mut counts: HashMap<(String, String), usize> = HashMap::new();
        for i in 0..table.num_rows() {
            if !states[i].is_empty() && !issuers[i].is_empty() && !areas[i].is_empty() {
                *counts
                    .entry((states[i].clone(), issuers[i].clone()))
                    .or_insert(0) += 1;
            }
        }
        let mut sorted: Vec<((String, String), usize)> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_k = sorted.into_iter().take(12).collect::<Vec<_>>();
        if top_k.len() >= 2 {
            let tiers = [
                MetalTier::Bronze,
                MetalTier::Silver,
                MetalTier::Gold,
                MetalTier::Platinum,
            ];
            let mut plans = Vec::with_capacity(top_k.len());
            for (idx, ((st, iss), footprint)) in top_k.into_iter().enumerate() {
                let tier = tiers[idx % tiers.len()];
                let av = tier.canonical_av();
                let idf = tier.default_idf();
                let mm = (footprint as f64) * 120.0;
                let prem = 300.0 + 450.0 * (av - 0.50);
                let plrs = 0.75 + 1.35 * (av - 0.50) + 0.05 * ((idx % 3) as f64);
                let arf = 1.25 + 0.08 * ((idx % 4) as f64);
                let claims = mm * prem * (0.76 + 0.04 * ((idx % 5) as f64));
                plans.push(AcaPlanInput {
                    plan_id: format!("{st}-{iss}"),
                    tier,
                    member_months: mm,
                    premium_pmpm: prem,
                    plrs,
                    av,
                    arf,
                    idf,
                    gcf: 1.0,
                    allowable_claims: claims,
                    admin_ratio: 0.20,
                    hcrp_excess_claims: 0.01 * claims,
                });
            }
            let summary =
                simulate_aca_transfers(&plans, &ra_cfg, &rc_cfg).map_err(|e| e.to_string())?;
            return Ok(Some((summary, None)));
        }
    }

    // Case 3: Real CMS Medicare HRRP/Provider risk-payment slice (`bene_avg_risk_scre`, `tot_mdcr_pymt_amt`).
    if table.column_index("bene_avg_risk_scre").is_ok()
        && table.column_index("tot_mdcr_pymt_amt").is_ok()
    {
        let r_raw = table
            .column_str("bene_avg_risk_scre")
            .map_err(|e| e.to_string())?;
        let p_raw = table
            .column_str("tot_mdcr_pymt_amt")
            .map_err(|e| e.to_string())?;
        let b_raw = table.column_str("bene_dstnct_cnt").ok();
        let smry_cat = table.column_str("smry_ctgry").ok();

        let mut parsed: Vec<(f64, f64)> = Vec::new();
        for (idx, (rs, ps)) in r_raw.iter().zip(p_raw.iter()).enumerate() {
            if let Some(ref cats) = smry_cat {
                if !cats[idx].eq_ignore_ascii_case("PROVIDER") {
                    continue;
                }
            }
            if let (Ok(r), Ok(pay)) = (rs.parse::<f64>(), ps.parse::<f64>()) {
                let per_bene = if let Some(ref bs) = b_raw {
                    match bs[idx].parse::<f64>() {
                        Ok(cnt) if cnt.is_finite() && cnt > 0.0 => pay / cnt,
                        _ => continue,
                    }
                } else {
                    pay
                };
                if r.is_finite() && per_bene.is_finite() && r > 0.0 && per_bene > 0.0 {
                    parsed.push((r, per_bene));
                }
            }
        }
        if parsed.len() >= 30 {
            let risks: Vec<f64> = parsed.iter().map(|&(r, _)| r).collect();
            let q33 = quantile(&risks, 1.0 / 3.0).map_err(|e| e.to_string())?;
            let q67 = quantile(&risks, 2.0 / 3.0).map_err(|e| e.to_string())?;

            let mut enrollees = Vec::with_capacity(parsed.len());
            let mut tier_claims = [0.0_f64; 3];
            let mut tier_counts = [0.0_f64; 3];
            for (r, pay_per_bene) in parsed {
                let plan_idx = if r <= q33 {
                    0
                } else if r <= q67 {
                    1
                } else {
                    2
                };
                let av = match plan_idx {
                    0 => 0.60,
                    1 => 0.70,
                    _ => 0.80,
                };
                tier_claims[plan_idx] += pay_per_bene;
                tier_counts[plan_idx] += 1.0;
                enrollees.push(AcaEnrolleeRecord {
                    plan_index: plan_idx,
                    member_months: 12.0,
                    demo_risk: 0.4 * r * av,
                    hcc_risk: 0.6 * r * av,
                    csr_factor: 1.0,
                    age_rating_factor: (1.0 + 0.35 * r).clamp(1.0, 3.0),
                    plan_paid_claims: pay_per_bene,
                });
            }
            let admin_ratio = 0.15;
            let prem_for = |idx: usize, fallback: f64| -> f64 {
                if tier_counts[idx] > 0.0 {
                    let claims_pmpm = tier_claims[idx] / (12.0 * tier_counts[idx]);
                    (claims_pmpm / (1.0 - admin_ratio)).max(50.0)
                } else {
                    fallback
                }
            };
            let templates = vec![
                AcaPlanInput {
                    plan_id: String::from("Bronze-LowRisk"),
                    tier: MetalTier::Bronze,
                    member_months: 1.0,
                    premium_pmpm: prem_for(0, 380.0),
                    plrs: 1.0,
                    av: 0.60,
                    arf: 1.3,
                    idf: MetalTier::Bronze.default_idf(),
                    gcf: 1.0,
                    allowable_claims: 0.0,
                    admin_ratio,
                    hcrp_excess_claims: 0.0,
                },
                AcaPlanInput {
                    plan_id: String::from("Silver-MidRisk"),
                    tier: MetalTier::Silver,
                    member_months: 1.0,
                    premium_pmpm: prem_for(1, 500.0),
                    plrs: 1.0,
                    av: 0.70,
                    arf: 1.4,
                    idf: MetalTier::Silver.default_idf(),
                    gcf: 1.0,
                    allowable_claims: 0.0,
                    admin_ratio,
                    hcrp_excess_claims: 0.0,
                },
                AcaPlanInput {
                    plan_id: String::from("Gold-HighRisk"),
                    tier: MetalTier::Gold,
                    member_months: 1.0,
                    premium_pmpm: prem_for(2, 650.0),
                    plrs: 1.0,
                    av: 0.80,
                    arf: 1.5,
                    idf: MetalTier::Gold.default_idf(),
                    gcf: 1.0,
                    allowable_claims: 0.0,
                    admin_ratio,
                    hcrp_excess_claims: 0.0,
                },
            ];
            let agg =
                aggregate_enrollees_to_plans(&templates, &enrollees, ra_cfg.hcrp_attachment_point)
                    .map_err(|e| e.to_string())?;
            let summary =
                simulate_aca_transfers(&agg, &ra_cfg, &rc_cfg).map_err(|e| e.to_string())?;
            let fit = compute_payment_fit(&agg, &enrollees, &ra_cfg).map_err(|e| e.to_string())?;
            return Ok(Some((summary, Some(fit))));
        }
    }

    Ok(None)
}

type ModelRunOutput = (Vec<String>, Vec<(String, JsonValue)>);

/// Core execution engine on an already-parsed [`CsvTable`], returning structured JSON entries
/// and detected model names (used by `estimate`, `parity`, and `bench`).
fn run_models_on_table(
    table: &CsvTable,
    opts: &CliOptions,
    default_efc_boot: usize,
    default_bunching_boot: usize,
    include_iterative_bunching_check: bool,
) -> Result<ModelRunOutput, String> {
    let mut ran = Vec::new();
    let mut entries = Vec::new();

    let want_efc = matches!(opts.mode, RunMode::Auto | RunMode::Efc | RunMode::All);
    let want_bunching = matches!(opts.mode, RunMode::Auto | RunMode::Bunching | RunMode::All);
    let want_aca = matches!(opts.mode, RunMode::Auto | RunMode::Aca | RunMode::All);
    let want_mh = matches!(opts.mode, RunMode::MoralHazard | RunMode::All);

    if want_efc {
        if let Some(ds) = try_parse_efc_dataset(table)? {
            let efc_cfg = EfcConfig {
                demand_spec: opts.demand_spec,
                cost_spec: opts.cost_spec,
                covariate_centering: CovariateCentering::PopulationMean,
                admin_load: opts.admin_load,
                conduct_param: opts.conduct,
                mcpf: 0.0,
                bootstrap_reps: opts.bootstrap_reps.unwrap_or(default_efc_boot),
                permutation_reps: 0,
                bootstrap_seed: opts.seed,
                confidence_level: 0.95,
                num_threads: opts.threads,
            };
            let res = estimate_efc(&ds, &efc_cfg).map_err(|e| format!("EFC failed: {e}"))?;
            entries.push((String::from("efc"), efc_result_to_json(&res)));
            ran.push(String::from("efc"));

            // If IV instruments are present and parity mode requested, also report OLS alongside IV.
            if ds.instruments.is_some() && include_iterative_bunching_check {
                let mut ds_ols = ds;
                ds_ols.instruments = None;
                let res_ols =
                    estimate_efc(&ds_ols, &efc_cfg).map_err(|e| format!("EFC OLS failed: {e}"))?;
                entries.push((String::from("efc_ols"), efc_result_to_json(&res_ols)));
            }
        } else if opts.mode == RunMode::Efc {
            return Err(String::from(
                "EFC mode requires `enrolled`, `price`, and `cost` columns in input CSV",
            ));
        }
    }

    if want_bunching {
        let explicit_bunching = opts.mode == RunMode::Bunching;
        if let Some(b_in) = try_parse_bunching_input(table, explicit_bunching)? {
            match b_in {
                BunchingInput::Bins { centers, counts } => {
                    let d_min = centers.iter().copied().fold(f64::INFINITY, f64::min);
                    let d_max = centers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let d_med = 0.5 * (d_min + d_max);
                    let mut b_cfg =
                        build_bunching_config(opts, d_min, d_med, d_max, default_bunching_boot);
                    if centers.len() >= 2 && opts.bin_width.is_none() {
                        b_cfg.bin_width = (centers[1] - centers[0]).abs();
                    }
                    let res = estimate_bunching_from_bins(&centers, &counts, &b_cfg)
                        .map_err(|e| format!("bunching failed: {e}"))?;
                    let mut b_json = bunching_result_to_json(&res);
                    if include_iterative_bunching_check
                        && b_cfg.integration_constraint
                            == IntegrationConstraint::MultiplicativeUpperShift
                    {
                        if let Ok((b_iter, phi_iter, iters)) =
                            solve_iterative_integration_constraint(
                                &centers, &counts, &b_cfg, 1e-13, 200,
                            )
                        {
                            if let JsonValue::Object(ref mut map) = b_json {
                                map.push((
                                    String::from("iterative_excess_count"),
                                    JsonValue::Number(b_iter),
                                ));
                                map.push((
                                    String::from("iterative_shift_factor"),
                                    JsonValue::Number(phi_iter),
                                ));
                                map.push((
                                    String::from("iterative_convergence_iters"),
                                    JsonValue::Integer(iters as i64),
                                ));
                                map.push((
                                    String::from("closed_vs_iterative_diff"),
                                    JsonValue::Number((res.excess_count - b_iter).abs()),
                                ));
                            }
                        }
                    }
                    entries.push((String::from("bunching"), b_json));
                    ran.push(String::from("bunching"));
                }
                BunchingInput::Spending(spending) => {
                    let (q_lo, q_med, q_hi) = if opts.kink.is_some()
                        && opts.window_min.is_some()
                        && opts.window_max.is_some()
                    {
                        (
                            opts.window_min.unwrap_or(1000.0),
                            opts.kink.unwrap_or(2500.0),
                            opts.window_max.unwrap_or(4000.0),
                        )
                    } else {
                        let mut buf = spending.clone();
                        let n_s = buf.len();
                        let mut q_at = |p: f64| -> f64 {
                            let h = p * ((n_s - 1) as f64);
                            let lo = h.floor() as usize;
                            let hi = h.ceil() as usize;
                            buf.select_nth_unstable_by(lo, f64::total_cmp);
                            let v_lo = buf[lo];
                            if hi == lo {
                                v_lo
                            } else {
                                let v_hi = buf[hi..].iter().copied().fold(f64::INFINITY, f64::min);
                                v_lo + (h - (lo as f64)) * (v_hi - v_lo)
                            }
                        };
                        (q_at(0.05), q_at(0.50), q_at(0.95))
                    };
                    let b_cfg =
                        build_bunching_config(opts, q_lo, q_med, q_hi, default_bunching_boot);
                    let res = estimate_bunching_from_spending(&spending, &b_cfg)
                        .map_err(|e| format!("bunching failed: {e}"))?;
                    let mut b_json = bunching_result_to_json(&res);
                    if include_iterative_bunching_check
                        && b_cfg.integration_constraint
                            == IntegrationConstraint::MultiplicativeUpperShift
                    {
                        let centers: Vec<f64> = res.bins.iter().map(|b| b.center).collect();
                        let counts: Vec<f64> = res.bins.iter().map(|b| b.observed).collect();
                        if let Ok((b_iter, phi_iter, iters)) =
                            solve_iterative_integration_constraint(
                                &centers, &counts, &b_cfg, 1e-13, 200,
                            )
                        {
                            if let JsonValue::Object(ref mut map) = b_json {
                                map.push((
                                    String::from("iterative_excess_count"),
                                    JsonValue::Number(b_iter),
                                ));
                                map.push((
                                    String::from("iterative_shift_factor"),
                                    JsonValue::Number(phi_iter),
                                ));
                                map.push((
                                    String::from("iterative_convergence_iters"),
                                    JsonValue::Integer(iters as i64),
                                ));
                                map.push((
                                    String::from("closed_vs_iterative_diff"),
                                    JsonValue::Number((res.excess_count - b_iter).abs()),
                                ));
                            }
                        }
                    }
                    entries.push((String::from("bunching"), b_json));
                    ran.push(String::from("bunching"));
                }
            }
        } else if opts.mode == RunMode::Bunching {
            return Err(String::from(
                "bunching mode requires `spending` (or `bin_center`,`bin_count`) columns in input CSV",
            ));
        }
    }

    if want_aca {
        if let Some((summary, fit)) = try_run_aca_from_table(table, opts.threads)? {
            entries.push((
                String::from("aca"),
                aca_summary_to_json(&summary, fit.as_ref()),
            ));
            ran.push(String::from("aca"));
        } else if opts.mode == RunMode::Aca {
            return Err(String::from(
                "ACA mode requires plan columns (`member_months`,`premium_pmpm`,`plrs`,`av`) or CMS PUF/HRRP columns",
            ));
        }
    }

    if want_mh {
        let plan_l = PiecewisePlan::linear("Bronze", 1500.0, 0.45).map_err(|e| e.to_string())?;
        let plan_h = PiecewisePlan::linear("Gold", 2600.0, 0.15).map_err(|e| e.to_string())?;
        let mh_params = MoralHazardParams {
            mu_lambda: 7.8,
            sigma_lambda: 0.6,
            mu_omega: 6.8,
            sigma_omega: 0.7,
            rho_lambda_omega: 0.5,
            sigma_shock: 0.4,
            zero_spend_prob: 0.0,
            risk_aversion: 2e-4,
            choice_scale: 400.0,
            plan_fixed_effects: vec![0.0, 0.0],
        };
        let mh_cfg = MoralHazardConfig {
            gh_order_latent: 7,
            gh_order_shock: 9,
            num_threads: opts.threads,
            ..MoralHazardConfig::default()
        };
        let decomp = decompose_selection_on_moral_hazard(&[plan_l, plan_h], &mh_params, &mh_cfg)
            .map_err(|e| format!("moral hazard decomposition failed: {e}"))?;
        entries.push((String::from("moral_hazard"), mh_decomp_to_json(&decomp)));
        ran.push(String::from("moral_hazard"));
    }

    if ran.is_empty() {
        return Err(format!(
            "could not detect a supported schema in CSV headers {:?}; expected EFC (`enrolled,price,cost`), bunching (`spending` or `bin_center,bin_count`), or ACA columns",
            table.headers()
        ));
    }

    Ok((ran, entries))
}

fn cmd_estimate(opts: &CliOptions) -> Result<(), String> {
    let input = opts
        .input
        .as_deref()
        .ok_or_else(|| String::from("`estimate` requires `--input <csv>`"))?;

    let t0 = Instant::now();
    let table = CsvTable::from_path(input).map_err(|e| format!("failed to read `{input}`: {e}"))?;
    let io_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t_comp = Instant::now();
    let (ran, model_entries) = run_models_on_table(&table, opts, 0, 500, false)?;
    let compute_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut payload = vec![
        (
            String::from("command"),
            JsonValue::String(String::from("estimate")),
        ),
        (String::from("input"), JsonValue::String(input.to_string())),
        (
            String::from("mode"),
            JsonValue::String(opts.mode.as_str().to_string()),
        ),
        (
            String::from("models_run"),
            JsonValue::Array(ran.into_iter().map(JsonValue::String).collect()),
        ),
        (
            String::from("threads"),
            JsonValue::Integer(effective_threads(opts.threads) as i64),
        ),
        (
            String::from("n_rows"),
            JsonValue::Integer(table.num_rows() as i64),
        ),
        (String::from("io_ms"), JsonValue::Number(io_ms)),
        (String::from("compute_ms"), JsonValue::Number(compute_ms)),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
    ];
    payload.extend(model_entries);

    write_json_output(
        &JsonValue::Object(payload),
        opts.output.as_deref(),
        opts.quiet,
    )
}

fn compute_analytic_parity_identities(threads: usize) -> Result<JsonValue, String> {
    // 1. Exact closed-form EFC (2010) interior adverse selection identity.
    let (p_eq, q_eq, p_eff, q_eff, dw, s_opt, _, _, _) =
        solve_linear_efc_welfare(1.0, -0.001, 500.0, 0.25, 0.0, 0.0).map_err(|e| e.to_string())?;

    // 2. Exact closed-form EFRSC (2013) linear coinsurance CE decomposition.
    let ce = linear_coinsurance_ce_decomposition(
        0.15, 2400.0, 0.45, 1400.0, 3000.0, 600_000.0, 500.0, 2e-4,
    )
    .map_err(|e| e.to_string())?;

    // 3. Exact Medicare Part D 4-arm kink bunching utilization.
    let part_d = PiecewisePlan::medicare_part_d(
        "PartD-2008",
        400.0,
        275.0,
        2510.0,
        5726.25,
        0.25,
        1.0,
        0.05,
    )
    .map_err(|e| e.to_string())?;
    let opt_kink = optimal_utilization(&part_d, 2300.0, 600.0).map_err(|e| e.to_string())?;

    // 4. Exact Kleven & Waseem (2013) structural notch elasticity.
    let notch_eps = solve_notch_structural_elasticity(2500.0, 350.0, 0.25, 0.50, 40.0)
        .map_err(|e| e.to_string())?;

    // 5. Exact 4-plan ACA zero-sum transfer & budget-neutral corridor identity.
    let aca_plans = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze"),
            tier: MetalTier::Bronze,
            member_months: 40_000.0,
            premium_pmpm: 350.0,
            plrs: 0.78,
            av: 0.60,
            arf: 1.25,
            idf: MetalTier::Bronze.default_idf(),
            gcf: 1.00,
            allowable_claims: 7_500_000.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 50_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Silver"),
            tier: MetalTier::Silver,
            member_months: 50_000.0,
            premium_pmpm: 460.0,
            plrs: 1.10,
            av: 0.70,
            arf: 1.35,
            idf: MetalTier::Silver.default_idf(),
            gcf: 1.02,
            allowable_claims: 18_300_000.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 150_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Gold"),
            tier: MetalTier::Gold,
            member_months: 20_000.0,
            premium_pmpm: 580.0,
            plrs: 1.65,
            av: 0.80,
            arf: 1.50,
            idf: MetalTier::Gold.default_idf(),
            gcf: 1.00,
            allowable_claims: 12_500_000.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 600_000.0,
        },
        AcaPlanInput {
            plan_id: String::from("Platinum"),
            tier: MetalTier::Platinum,
            member_months: 10_000.0,
            premium_pmpm: 720.0,
            plrs: 2.10,
            av: 0.90,
            arf: 1.60,
            idf: MetalTier::Platinum.default_idf(),
            gcf: 0.98,
            allowable_claims: 8_800_000.0,
            admin_ratio: 0.20,
            hcrp_excess_claims: 400_000.0,
        },
    ];
    let aca_summary = simulate_aca_transfers(
        &aca_plans,
        &RiskAdjustmentConfig::default(),
        &RiskCorridorConfig::default(),
    )
    .map_err(|e| e.to_string())?;

    // 6. EFRSC (2013) 4-regime structural decomposition.
    let plan_l = PiecewisePlan::linear("Bronze", 1500.0, 0.45).map_err(|e| e.to_string())?;
    let plan_h = PiecewisePlan::linear("Gold", 2600.0, 0.15).map_err(|e| e.to_string())?;
    let mh_params = MoralHazardParams {
        mu_lambda: 7.8,
        sigma_lambda: 0.6,
        mu_omega: 6.8,
        sigma_omega: 0.7,
        rho_lambda_omega: 0.5,
        sigma_shock: 0.4,
        zero_spend_prob: 0.0,
        risk_aversion: 2e-4,
        choice_scale: 400.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let mh_cfg = MoralHazardConfig {
        gh_order_latent: 7,
        gh_order_shock: 9,
        num_threads: threads,
        ..MoralHazardConfig::default()
    };
    let decomp = decompose_selection_on_moral_hazard(&[plan_l, plan_h], &mh_params, &mh_cfg)
        .map_err(|e| e.to_string())?;

    Ok(JsonValue::Object(vec![
        (
            String::from("efc_closed_form"),
            JsonValue::Object(vec![
                (String::from("p_eq"), JsonValue::Number(p_eq)),
                (String::from("q_eq"), JsonValue::Number(q_eq)),
                (String::from("p_eff"), JsonValue::Number(p_eff)),
                (String::from("q_eff"), JsonValue::Number(q_eff)),
                (String::from("welfare_loss"), JsonValue::Number(dw)),
                (String::from("optimal_subsidy"), JsonValue::Number(s_opt)),
            ]),
        ),
        (
            String::from("moral_hazard_linear_ce"),
            JsonValue::Object(vec![
                (
                    String::from("actuarial_risk_transfer"),
                    JsonValue::Number(ce.actuarial_risk_transfer),
                ),
                (
                    String::from("moral_hazard_surplus"),
                    JsonValue::Number(ce.moral_hazard_surplus),
                ),
                (
                    String::from("risk_protection_surplus"),
                    JsonValue::Number(ce.risk_protection_surplus),
                ),
                (
                    String::from("net_ce_gain"),
                    JsonValue::Number(ce.net_ce_gain),
                ),
                (
                    String::from("behavioral_insurer_cost_jump"),
                    JsonValue::Number(ce.behavioral_insurer_cost_jump),
                ),
                (
                    String::from("part_d_kink_spending"),
                    JsonValue::Number(opt_kink.spending),
                ),
                (
                    String::from("part_d_at_kink"),
                    JsonValue::Bool(opt_kink.at_kink),
                ),
            ]),
        ),
        (
            String::from("moral_hazard_decomposition"),
            mh_decomp_to_json(&decomp),
        ),
        (
            String::from("notch_structural_elasticity"),
            JsonValue::Number(notch_eps),
        ),
        (
            String::from("aca_four_plan_transfers"),
            aca_summary_to_json(&aca_summary, None),
        ),
    ]))
}

fn cmd_parity(opts: &CliOptions) -> Result<(), String> {
    let input = opts
        .input
        .as_deref()
        .ok_or_else(|| String::from("`parity` requires `--input <csv>`"))?;

    let t0 = Instant::now();
    let table = CsvTable::from_path(input).map_err(|e| format!("failed to read `{input}`: {e}"))?;
    let (ran, model_entries) = run_models_on_table(&table, opts, 200, 500, true)?;
    let analytic = compute_analytic_parity_identities(opts.threads)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut payload = vec![
        (
            String::from("command"),
            JsonValue::String(String::from("parity")),
        ),
        (String::from("input"), JsonValue::String(input.to_string())),
        (
            String::from("models_run"),
            JsonValue::Array(ran.into_iter().map(JsonValue::String).collect()),
        ),
        (
            String::from("threads"),
            JsonValue::Integer(effective_threads(opts.threads) as i64),
        ),
        (
            String::from("n_rows"),
            JsonValue::Integer(table.num_rows() as i64),
        ),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
    ];
    payload.extend(model_entries);
    payload.push((String::from("analytic_identities"), analytic));

    write_json_output(
        &JsonValue::Object(payload),
        opts.output.as_deref(),
        opts.quiet,
    )
}

fn cmd_bench(opts: &CliOptions) -> Result<(), String> {
    let input = opts
        .input
        .as_deref()
        .ok_or_else(|| String::from("`bench` requires `--input <csv>`"))?;

    // Cold end-to-end run: includes file read + CSV parse + estimation.
    let t_cold = Instant::now();
    let table = CsvTable::from_path(input).map_err(|e| format!("failed to read `{input}`: {e}"))?;
    let cold_io_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let t_cold_comp = Instant::now();
    let (ran, key_entries) = run_models_on_table(&table, opts, 200, 500, false)?;
    let cold_compute_ms = t_cold_comp.elapsed().as_secs_f64() * 1000.0;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    // Warm runs: repeat end-to-end (CSV read + estimation) and compute-only timing.
    let mut warm_e2e_ms = Vec::with_capacity(opts.runs);
    let mut warm_compute_ms = Vec::with_capacity(opts.runs);
    for _ in 0..opts.runs {
        let t_e2e = Instant::now();
        let tbl =
            CsvTable::from_path(input).map_err(|e| format!("failed to read `{input}`: {e}"))?;
        let t_c = Instant::now();
        let _ = run_models_on_table(&tbl, opts, 200, 500, false)?;
        warm_compute_ms.push(t_c.elapsed().as_secs_f64() * 1000.0);
        warm_e2e_ms.push(t_e2e.elapsed().as_secs_f64() * 1000.0);
    }

    let median_ms = quantile(&warm_e2e_ms, 0.5).map_err(|e| e.to_string())?;
    let min_ms = warm_e2e_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_e2e_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut wf = Welford::new();
    for &t in &warm_e2e_ms {
        wf.push(t).map_err(|e| e.to_string())?;
    }
    let mean_ms = wf.mean().map_err(|e| e.to_string())?;
    let warm_compute_median_ms = quantile(&warm_compute_ms, 0.5).map_err(|e| e.to_string())?;

    // Measure 1-thread vs N-thread scaling on the same warm CSV workload.
    let n_threads = effective_threads(opts.threads);
    let (t1_median_ms, t1_compute_median_ms) = if n_threads == 1 {
        (median_ms, warm_compute_median_ms)
    } else {
        let mut opts_t1 = opts.clone();
        opts_t1.threads = 1;
        let mut t1_e2e = Vec::with_capacity(opts.runs);
        let mut t1_comp = Vec::with_capacity(opts.runs);
        for _ in 0..opts.runs {
            let te = Instant::now();
            let tbl =
                CsvTable::from_path(input).map_err(|e| format!("failed to read `{input}`: {e}"))?;
            let tc = Instant::now();
            let _ = run_models_on_table(&tbl, &opts_t1, 200, 500, false)?;
            t1_comp.push(tc.elapsed().as_secs_f64() * 1000.0);
            t1_e2e.push(te.elapsed().as_secs_f64() * 1000.0);
        }
        (
            quantile(&t1_e2e, 0.5).map_err(|e| e.to_string())?,
            quantile(&t1_comp, 0.5).map_err(|e| e.to_string())?,
        )
    };
    let threads_scaling = JsonValue::Object(vec![
        (
            String::from("threads_1_ms"),
            JsonValue::Number(t1_median_ms),
        ),
        (
            String::from("threads_n"),
            JsonValue::Integer(n_threads as i64),
        ),
        (String::from("threads_n_ms"), JsonValue::Number(median_ms)),
        (
            String::from("threads_1_compute_ms"),
            JsonValue::Number(t1_compute_median_ms),
        ),
        (
            String::from("threads_n_compute_ms"),
            JsonValue::Number(warm_compute_median_ms),
        ),
        (
            String::from("speedup_1_to_n_x"),
            JsonValue::Number(t1_median_ms / median_ms.max(1e-9)),
        ),
        (
            String::from("compute_speedup_1_to_n_x"),
            JsonValue::Number(t1_compute_median_ms / warm_compute_median_ms.max(1e-9)),
        ),
    ]);

    let mut payload = vec![
        (
            String::from("command"),
            JsonValue::String(String::from("bench")),
        ),
        (String::from("input"), JsonValue::String(input.to_string())),
        (
            String::from("models_run"),
            JsonValue::Array(ran.into_iter().map(JsonValue::String).collect()),
        ),
        (
            String::from("threads"),
            JsonValue::Integer(n_threads as i64),
        ),
        (String::from("runs"), JsonValue::Integer(opts.runs as i64)),
        (
            String::from("n_rows"),
            JsonValue::Integer(table.num_rows() as i64),
        ),
        (
            String::from("scale_ms_median"),
            JsonValue::Number(median_ms),
        ),
        (String::from("cold_ms"), JsonValue::Number(cold_ms)),
        (String::from("cold_io_ms"), JsonValue::Number(cold_io_ms)),
        (
            String::from("cold_compute_ms"),
            JsonValue::Number(cold_compute_ms),
        ),
        (String::from("warm_runs_ms"), num_array(&warm_e2e_ms)),
        (
            String::from("warm_compute_runs_ms"),
            num_array(&warm_compute_ms),
        ),
        (String::from("median_ms"), JsonValue::Number(median_ms)),
        (
            String::from("warm_compute_median_ms"),
            JsonValue::Number(warm_compute_median_ms),
        ),
        (String::from("min_ms"), JsonValue::Number(min_ms)),
        (String::from("max_ms"), JsonValue::Number(max_ms)),
        (String::from("mean_ms"), JsonValue::Number(mean_ms)),
        (String::from("threads_scaling"), threads_scaling),
    ];
    payload.extend(key_entries);

    write_json_output(
        &JsonValue::Object(payload),
        opts.output.as_deref(),
        opts.quiet,
    )
}

fn cmd_demo(opts: &CliOptions) -> Result<(), String> {
    let t_total = Instant::now();
    let threads = effective_threads(opts.threads);

    // 1. EFC (2010) Adverse Selection Demo (N = 5,000, 2SLS + 500 parallel bootstrap reps).
    let t_efc = Instant::now();
    let n_efc = 5_000usize;
    let mut rng = Rng::from_seed(opts.seed);
    let mut enrolled = Vec::with_capacity(n_efc);
    let mut price = Vec::with_capacity(n_efc);
    let mut cost = Vec::with_capacity(n_efc);
    let mut z_data = Vec::with_capacity(n_efc);
    for _ in 0..n_efc {
        let z = rng.next_uniform(200.0, 800.0).map_err(|e| e.to_string())?;
        let u = rng.next_standard_normal();
        let p = z + 15.0 * u + rng.next_normal(0.0, 10.0).map_err(|e| e.to_string())?;
        let v = rng.next_uniform(0.0, 1000.0).map_err(|e| e.to_string())?;
        let c =
            250.0 + 0.5 * v + 40.0 * u + rng.next_normal(0.0, 20.0).map_err(|e| e.to_string())?;
        let y = if v >= p { 1.0 } else { 0.0 };
        enrolled.push(y);
        price.push(p);
        cost.push(if y == 1.0 { Some(c) } else { None });
        z_data.push(z);
    }
    let efc_ds = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(n_efc, 1, z_data).map_err(|e| e.to_string())?),
        cluster_ids: None,
    };
    let efc_cfg = EfcConfig {
        bootstrap_reps: opts.bootstrap_reps.unwrap_or(500),
        bootstrap_seed: opts.seed,
        num_threads: opts.threads,
        ..EfcConfig::default()
    };
    let efc_res = estimate_efc(&efc_ds, &efc_cfg).map_err(|e| e.to_string())?;
    let efc_ms = t_efc.elapsed().as_secs_f64() * 1000.0;

    // 2. EFRSC (2013) Selection-on-Moral-Hazard Structural Decomposition.
    let t_mh = Instant::now();
    let plan_l =
        PiecewisePlan::linear("Bronze (45% coins)", 1500.0, 0.45).map_err(|e| e.to_string())?;
    let plan_h =
        PiecewisePlan::linear("Gold (15% coins)", 2600.0, 0.15).map_err(|e| e.to_string())?;
    let mh_params = MoralHazardParams {
        mu_lambda: 7.8,
        sigma_lambda: 0.6,
        mu_omega: 6.8,
        sigma_omega: 0.7,
        rho_lambda_omega: 0.5,
        sigma_shock: 0.4,
        zero_spend_prob: 0.0,
        risk_aversion: 2e-4,
        choice_scale: 400.0,
        plan_fixed_effects: vec![0.0, 0.0],
    };
    let mh_cfg = MoralHazardConfig {
        gh_order_latent: 7,
        gh_order_shock: 9,
        num_threads: opts.threads,
        ..MoralHazardConfig::default()
    };
    let mh_decomp = decompose_selection_on_moral_hazard(&[plan_l, plan_h], &mh_params, &mh_cfg)
        .map_err(|e| e.to_string())?;
    let mh_ms = t_mh.elapsed().as_secs_f64() * 1000.0;

    // 3. Medicare Part D Donut-Hole Bunching (N = 100,000 enrollees, 500 parallel bootstrap reps).
    let t_b = Instant::now();
    let n_part_d = 100_000usize;
    let mut spending = Vec::with_capacity(n_part_d);
    for _ in 0..n_part_d {
        let base = rng.next_lognormal(7.75, 0.55).map_err(|e| e.to_string())?;
        let m = if (2500.0..=2800.0).contains(&base) {
            2500.0 + rng.next_normal(0.0, 20.0).map_err(|e| e.to_string())?
        } else {
            base
        };
        spending.push(m.max(0.0));
    }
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
        bootstrap_method: BootstrapMethod::Multinomial,
        bootstrap_reps: opts.bootstrap_reps.unwrap_or(500),
        bootstrap_seed: opts.seed,
        residual_dof_adjust: true,
        clamp_bootstrap_nonnegative: false,
        confidence_level: 0.95,
        dynamic_part_d: Some(DynamicPartDParams {
            discount_weight: 0.5,
            eoy_price_below: 0.25,
            eoy_price_above: 0.75,
        }),
        num_threads: opts.threads,
    };
    let bunch_res =
        estimate_bunching_from_spending(&spending, &bunch_cfg).map_err(|e| e.to_string())?;
    let bunch_ms = t_b.elapsed().as_secs_f64() * 1000.0;

    // 4. ACA Risk Adjustment, HCRP, Risk Corridors & Competitive Equilibrium (N = 5,000 enrollees).
    let t_aca = Instant::now();
    let templates = vec![
        AcaPlanInput {
            plan_id: String::from("Bronze"),
            tier: MetalTier::Bronze,
            member_months: 1.0,
            premium_pmpm: 320.0,
            plrs: 1.0,
            av: 0.60,
            arf: 1.3,
            idf: MetalTier::Bronze.default_idf(),
            gcf: 1.0,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
        AcaPlanInput {
            plan_id: String::from("Gold"),
            tier: MetalTier::Gold,
            member_months: 1.0,
            premium_pmpm: 520.0,
            plrs: 1.0,
            av: 0.80,
            arf: 1.3,
            idf: MetalTier::Gold.default_idf(),
            gcf: 1.0,
            allowable_claims: 0.0,
            admin_ratio: 0.15,
            hcrp_excess_claims: 0.0,
        },
    ];
    let n_aca = 5_000usize;
    let mut enrollees = Vec::with_capacity(n_aca);
    for _ in 0..n_aca {
        let age_f = rng.next_uniform(1.0, 2.8).map_err(|e| e.to_string())?;
        let demo = 0.45 * age_f;
        let hcc = if rng.next_f64() < 0.35 {
            rng.next_gamma(2.0, 0.8).map_err(|e| e.to_string())?
        } else {
            0.0
        };
        let risk = demo + hcc;
        let plan_idx = if risk > 1.35 { 1 } else { 0 };
        let av = templates[plan_idx].av;
        let idf = templates[plan_idx].idf;
        let claims = (risk
            * 4200.0
            * av
            * idf
            * rng.next_lognormal(0.0, 0.25).map_err(|e| e.to_string())?)
        .max(50.0);
        enrollees.push(AcaEnrolleeRecord {
            plan_index: plan_idx,
            member_months: 12.0,
            demo_risk: demo * av,
            hcc_risk: hcc * av,
            csr_factor: 1.0,
            age_rating_factor: age_f,
            plan_paid_claims: claims,
        });
    }
    let ra_cfg = RiskAdjustmentConfig::default();
    let rc_cfg = RiskCorridorConfig::default();
    let agg_plans =
        aggregate_enrollees_to_plans(&templates, &enrollees, ra_cfg.hcrp_attachment_point)
            .map_err(|e| e.to_string())?;
    let aca_fit =
        compute_payment_fit(&agg_plans, &enrollees, &ra_cfg).map_err(|e| e.to_string())?;
    let eq_cfg = AcaEquilibriumConfig {
        price_sensitivity: 0.004,
        damping: 0.4,
        tol: 1e-10,
        max_iter: 400,
    };
    let aca_eq = solve_aca_equilibrium_with_threads(
        &agg_plans,
        &enrollees,
        &ra_cfg,
        &rc_cfg,
        &eq_cfg,
        opts.threads,
    )
    .map_err(|e| e.to_string())?;
    let aca_ms = t_aca.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    if opts.json_output || opts.output.is_some() {
        let payload = JsonValue::Object(vec![
            (
                String::from("command"),
                JsonValue::String(String::from("demo")),
            ),
            (String::from("threads"), JsonValue::Integer(threads as i64)),
            (String::from("elapsed_ms"), JsonValue::Number(total_ms)),
            (String::from("efc_ms"), JsonValue::Number(efc_ms)),
            (String::from("moral_hazard_ms"), JsonValue::Number(mh_ms)),
            (String::from("bunching_ms"), JsonValue::Number(bunch_ms)),
            (String::from("aca_ms"), JsonValue::Number(aca_ms)),
            (String::from("efc"), efc_result_to_json(&efc_res)),
            (String::from("moral_hazard"), mh_decomp_to_json(&mh_decomp)),
            (
                String::from("bunching"),
                bunching_result_to_json(&bunch_res),
            ),
            (
                String::from("aca"),
                aca_summary_to_json(&aca_eq.equilibrium_transfers, Some(&aca_fit)),
            ),
        ]);
        return write_json_output(&payload, opts.output.as_deref(), opts.quiet);
    }

    println!("==========================================================================");
    println!(
        "einavsel {} — Pure Base Rust Health Economics Demo ({threads} threads)",
        env!("CARGO_PKG_VERSION")
    );
    println!("==========================================================================");
    println!(
        "\n[1] Einav, Finkelstein & Cullen (2010, QJE) — N={n_efc}, B={} ({efc_ms:.2} ms)",
        efc_cfg.bootstrap_reps
    );
    println!("    Selection Regime : {:?}", efc_res.selection_regime);
    println!(
        "    Demand D(p)      : {:.4} + ({:.6}) * p   (R^2 = {:.4})",
        efc_res.curves.demand_intercept, efc_res.curves.demand_slope, efc_res.demand_r2
    );
    println!(
        "    Average Cost AC  : {:.4} + ({:.6}) * p   (R^2 = {:.4})",
        efc_res.curves.ac_intercept, efc_res.curves.ac_slope, efc_res.ac_r2
    );
    println!(
        "    Equilibrium      : p_eq = ${:.2} (SE {:.2}, boot {:.2}), Q_eq = {:.4}",
        efc_res.p_eq.estimate,
        efc_res.p_eq.delta_se,
        efc_res.p_eq.bootstrap_se.unwrap_or(0.0),
        efc_res.q_eq.estimate
    );
    println!(
        "    Efficient        : p_eff = ${:.2} (SE {:.2}), Q_eff = {:.4}",
        efc_res.p_eff.estimate, efc_res.p_eff.delta_se, efc_res.q_eff.estimate
    );
    println!(
        "    Welfare Loss dW  : ${:.4} / capita (SE {:.4}, boot {:.4})",
        efc_res.welfare_loss.estimate,
        efc_res.welfare_loss.delta_se,
        efc_res.welfare_loss.bootstrap_se.unwrap_or(0.0)
    );
    println!(
        "    Optimal Subsidy  : ${:.2} / enrollee (SE {:.2})",
        efc_res.optimal_subsidy.estimate, efc_res.optimal_subsidy.delta_se
    );

    println!(
        "\n[2] Einav et al. (2013, AER) — Selection-on-Moral-Hazard Decomposition ({mh_ms:.2} ms)"
    );
    println!(
        "    Full Model Mean Spending    : ${:.2}  (Social Welfare = ${:.2})",
        mh_decomp.full_model.mean_total_spending, mh_decomp.full_model.social_welfare
    );
    println!(
        "    Zero Moral Hazard Spending  : ${:.2}  (Social Welfare = ${:.2})",
        mh_decomp.zero_moral_hazard.mean_total_spending, mh_decomp.zero_moral_hazard.social_welfare
    );
    println!(
        "    SMH Selection Share         : {:.2}%",
        100.0 * mh_decomp.selection_on_moral_hazard_share
    );
    println!(
        "    SMH Incremental Welfare Loss: ${:.2} / capita",
        mh_decomp.smh_welfare_loss
    );

    println!(
        "\n[3] Saez (2010) / Kleven (2016) / EFS (2015) Part D Bunching — N={n_part_d}, B={} ({bunch_ms:.2} ms)",
        bunch_cfg.bootstrap_reps
    );
    println!(
        "    Excess Mass b               : {:.4} (SE = {:.4}, z = {:.2})",
        bunch_res.excess_mass_b,
        bunch_res.se_b.unwrap_or(0.0),
        bunch_res.t_stat_b.unwrap_or(0.0)
    );
    println!(
        "    Spending Response delta_z   : ${:.2}",
        bunch_res.delta_z
    );
    println!(
        "    Static Elasticity (exact)   : {:.4} (SE = {:.4})",
        bunch_res.elasticity_exact.unwrap_or(0.0),
        bunch_res.se_elasticity_exact.unwrap_or(0.0)
    );
    println!(
        "    Dynamic Part D Elasticity   : {:.4}",
        bunch_res.elasticity_dynamic.unwrap_or(0.0)
    );
    println!(
        "    Mass Conservation Residual  : {:.3e}",
        bunch_res.mass_conservation_error
    );

    println!("\n[4] CMS/HHS-HCC ACA Risk Adjustment & Equilibrium — N={n_aca} ({aca_ms:.2} ms)");
    println!(
        "    Geruso-McGuire Payment R^2  : {:.4} (no RA) -> {:.4} (with RA)",
        aca_fit.r2_without_ra, aca_fit.r2_with_ra
    );
    println!(
        "    Layton Selection Reduction  : {:.2}%",
        100.0 * aca_fit.layton_selection_reduction_share
    );
    println!(
        "    Gold-Bronze Spread (PMPM)   : ${:.2} (no RA) -> ${:.2} (with RA)",
        aca_eq.premiums_no_ra[1] - aca_eq.premiums_no_ra[0],
        aca_eq.premiums_with_ra[1] - aca_eq.premiums_with_ra[0]
    );
    println!(
        "    RA Zero-Sum Residual        : {:.3e}",
        aca_eq.equilibrium_transfers.ra_zero_sum_residual
    );
    println!(
        "    Consumer Surplus Gain       : ${:.2} / enrollee",
        aca_eq.consumer_surplus_gain
    );

    println!("\nTotal End-to-End Runtime        : {total_ms:.2} ms");
    println!("==========================================================================");
    Ok(())
}

fn print_usage() {
    println!(
        "einavsel {} — Health Insurance Selection, Moral Hazard, Bunching & ACA Simulator\n\
         \n\
         USAGE:\n\
         \x20 einavsel <COMMAND> [OPTIONS]\n\
         \n\
         COMMANDS:\n\
         \x20 estimate       Run detected/selected estimators on CSV data and emit JSON + elapsed_ms\n\
         \x20 parity         Run full parity suite on parity CSV and write machine-readable JSON\n\
         \x20 bench          Run cold + warm multi-run timing benchmark and emit median ms + estimates\n\
         \x20 demo           Run self-contained synthetic demonstration across all 4 frameworks\n\
         \x20 efc            Shortcut for `estimate --mode efc`\n\
         \x20 bunching       Shortcut for `estimate --mode bunching`\n\
         \x20 aca            Shortcut for `estimate --mode aca`\n\
         \x20 moral-hazard   Shortcut for `estimate --mode moral-hazard`\n\
         \x20 info           Print crate metadata and mathematical capabilities as JSON\n\
         \x20 help           Show this help message\n\
         \n\
         OPTIONS:\n\
         \x20 --input, -i <CSV>            Input CSV file path\n\
         \x20 --output, -o <JSON>          Output JSON file path\n\
         \x20 --threads, -t <N>            Worker threads (0 = auto-detect)\n\
         \x20 --runs, -r <R>               Warm benchmark runs (default: 3)\n\
         \x20 --mode, -m <MODE>            auto | efc | bunching | aca | moral-hazard | all\n\
         \x20 --bootstrap-reps <B>         Bootstrap replication count\n\
         \x20 --bootstrap-method <M>       residual | multinomial\n\
         \x20 --seed <U64>                 Deterministic PRNG seed (default: 2026)\n\
         \x20 --kink <F64>                 Bunching kink threshold z* (default: 2500.0)\n\
         \x20 --bin-width <F64>            Bunching bin width delta (default: 50.0)\n\
         \x20 --window-min <F64>           Bunching lower window bound\n\
         \x20 --window-max <F64>           Bunching upper window bound\n\
         \x20 --excl-lo <F64>              Excluded window lower bound\n\
         \x20 --excl-hi <F64>              Excluded window upper bound\n\
         \x20 --poly-degree <Q>            Bunching polynomial degree (default: 7)\n\
         \x20 --p1 <F64> --p2 <F64>        Marginal coinsurance below/above kink (0.25 / 1.00)\n\
         \x20 --demand-spec <SPEC>         linear | logit | probit\n\
         \x20 --cost-spec <SPEC>           linear | exponential\n\
         \x20 --admin-load <F64>           Per-enrollee admin load (default: 0.0)\n\
         \x20 --conduct <F64>              Mahoney-Weyl conduct parameter in [0, 1]\n\
         \x20 --json                       Emit JSON from `demo`\n\
         \x20 --quiet, -q                  Suppress stdout JSON when writing --output\n\
         \x20 -h, --help                   Print help information\n\
         \x20 -V, --version                Print version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn print_info_json() {
    let payload = JsonValue::Object(vec![
        (
            String::from("crate"),
            JsonValue::String(String::from("einavsel-cli")),
        ),
        (
            String::from("version"),
            JsonValue::String(String::from(env!("CARGO_PKG_VERSION"))),
        ),
        (String::from("external_dependencies"), JsonValue::Integer(0)),
        (
            String::from("available_parallelism"),
            JsonValue::Integer(effective_threads(0) as i64),
        ),
        (
            String::from("modules"),
            JsonValue::Array(vec![
                JsonValue::String(String::from("efc")),
                JsonValue::String(String::from("moral_hazard")),
                JsonValue::String(String::from("bunching")),
                JsonValue::String(String::from("aca")),
            ]),
        ),
        (
            String::from("commands"),
            JsonValue::Array(vec![
                JsonValue::String(String::from("estimate")),
                JsonValue::String(String::from("parity")),
                JsonValue::String(String::from("bench")),
                JsonValue::String(String::from("demo")),
            ]),
        ),
    ]);
    println!("{}", payload.to_json_pretty());
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 2 { &args[2..] } else { &[] };

    match command {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("einavsel {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "info" => {
            print_info_json();
            Ok(())
        }
        "estimate" => {
            let opts = parse_options(rest)?;
            cmd_estimate(&opts)
        }
        "parity" => {
            let opts = parse_options(rest)?;
            cmd_parity(&opts)
        }
        "bench" => {
            let opts = parse_options(rest)?;
            cmd_bench(&opts)
        }
        "demo" => {
            let opts = parse_options(rest)?;
            cmd_demo(&opts)
        }
        "efc" => {
            let mut opts = parse_options(rest)?;
            opts.mode = RunMode::Efc;
            cmd_estimate(&opts)
        }
        "bunching" => {
            let mut opts = parse_options(rest)?;
            opts.mode = RunMode::Bunching;
            cmd_estimate(&opts)
        }
        "aca" => {
            let mut opts = parse_options(rest)?;
            opts.mode = RunMode::Aca;
            cmd_estimate(&opts)
        }
        "moral-hazard" => {
            let mut opts = parse_options(rest)?;
            opts.mode = RunMode::MoralHazard;
            cmd_estimate(&opts)
        }
        other => Err(format!(
            "unknown subcommand `{other}`; run `einavsel --help` for usage"
        )),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
