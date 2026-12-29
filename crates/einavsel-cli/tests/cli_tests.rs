//! Integration tests for the `einavsel` CLI binary (`crates/einavsel-cli`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use einavsel_core::io::JsonValue;
use einavsel_core::rng::Rng;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_einavsel")
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "einavsel_cli_test_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_synthetic_efc_bunching_csv(path: &std::path::Path, n: usize) {
    let mut rng = Rng::from_seed(202604);
    let mut csv = String::from("enrolled,price,cost,instrument,spending\n");
    for _ in 0..n {
        let z = rng.next_uniform(200.0, 800.0).unwrap();
        let u = rng.next_standard_normal();
        let p = z + 15.0 * u + rng.next_normal(0.0, 10.0).unwrap();
        let v = rng.next_uniform(0.0, 1000.0).unwrap();
        let y = if v >= p { 1 } else { 0 };
        let cost_str = if y == 1 {
            let c = 250.0 + 0.5 * v + 40.0 * u + rng.next_normal(0.0, 20.0).unwrap();
            format!("{c:.4}")
        } else {
            String::new()
        };
        let base_s = rng.next_lognormal(7.75, 0.55).unwrap();
        let s = if (2500.0..=2820.0).contains(&base_s) {
            2500.0 + rng.next_normal(0.0, 18.0).unwrap()
        } else {
            base_s
        };
        csv.push_str(&format!("{y},{p:.4},{cost_str},{z:.4},{:.4}\n", s.max(0.0)));
    }
    fs::write(path, csv).unwrap();
}

fn write_synthetic_aca_csv(path: &std::path::Path) {
    let csv = "\
plan_id,tier,member_months,premium_pmpm,plrs,av,arf,idf,gcf,allowable_claims,admin_ratio,hcrp_excess_claims
Bronze-A,Bronze,40000,350,0.78,0.60,1.25,1.00,1.00,7500000,0.20,50000
Silver-B,Silver,50000,460,1.10,0.70,1.35,1.03,1.02,18300000,0.20,150000
Gold-C,Gold,20000,580,1.65,0.80,1.50,1.08,1.00,12500000,0.20,600000
Platinum-D,Platinum,10000,720,2.10,0.90,1.60,1.15,0.98,8800000,0.20,400000
";
    fs::write(path, csv).unwrap();
}

fn get_obj_field<'a>(val: &'a JsonValue, key: &str) -> &'a JsonValue {
    match val {
        JsonValue::Object(entries) => entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing JSON key `{key}`")),
        other => panic!("expected JSON object, got {other:?}"),
    }
}

fn as_f64(val: &JsonValue) -> f64 {
    match val {
        JsonValue::Number(x) => *x,
        JsonValue::Integer(i) => *i as f64,
        other => panic!("expected numeric JSON value, got {other:?}"),
    }
}

fn as_str(val: &JsonValue) -> &str {
    match val {
        JsonValue::String(s) => s.as_str(),
        other => panic!("expected JSON string, got {other:?}"),
    }
}

#[test]
fn cli_help_version_and_info() {
    let help = Command::new(bin_path()).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("estimate"));
    assert!(help_out.contains("parity"));
    assert!(help_out.contains("bench"));
    assert!(help_out.contains("demo"));

    let ver = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("einavsel"));

    let info = Command::new(bin_path()).arg("info").output().unwrap();
    assert!(info.status.success());
    let info_json = JsonValue::from_json_str(&String::from_utf8_lossy(&info.stdout)).unwrap();
    assert_eq!(as_str(get_obj_field(&info_json, "crate")), "einavsel-cli");
    assert_eq!(
        as_f64(get_obj_field(&info_json, "external_dependencies")),
        0.0
    );
}

#[test]
fn cli_demo_text_and_json() {
    let dir = temp_dir("demo");
    let json_out = dir.join("demo.json");

    // Text mode with small bootstrap reps for fast execution.
    let text_run = Command::new(bin_path())
        .args(["demo", "--bootstrap-reps", "20", "--threads", "2"])
        .output()
        .unwrap();
    assert!(
        text_run.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&text_run.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_run.stdout);
    assert!(stdout.contains("Einav, Finkelstein & Cullen"));
    assert!(stdout.contains("Selection-on-Moral-Hazard"));
    assert!(stdout.contains("Part D Bunching"));
    assert!(stdout.contains("ACA Risk Adjustment"));

    // JSON output mode.
    let json_run = Command::new(bin_path())
        .args([
            "demo",
            "--json",
            "--quiet",
            "--bootstrap-reps",
            "20",
            "--threads",
            "2",
            "--output",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(json_run.status.success());
    assert!(json_run.stdout.is_empty());

    let parsed = JsonValue::from_json_str(&fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(as_str(get_obj_field(&parsed, "command")), "demo");
    let efc = get_obj_field(&parsed, "efc");
    assert_eq!(as_str(get_obj_field(efc, "selection_regime")), "adverse");
    assert!(as_f64(get_obj_field(efc, "welfare_loss")) > 0.0);
    let bunch = get_obj_field(&parsed, "bunching");
    assert!(as_f64(get_obj_field(bunch, "excess_mass_b")) > 1.0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_estimate_efc_bunching_aca_and_moral_hazard() {
    let dir = temp_dir("estimate");
    let efc_csv = dir.join("efc_bunch.csv");
    let efc_ols_csv = dir.join("efc_ols.csv");
    let aca_csv = dir.join("aca.csv");
    let out_efc = dir.join("out_efc.json");
    let out_aca = dir.join("out_aca.json");
    let out_mh = dir.join("out_mh.json");

    write_synthetic_efc_bunching_csv(&efc_csv, 1_500);
    // Create an OLS-only EFC CSV (no `instrument` column) for Logit/Probit + Exponential specs.
    let efc_ols_body: String = fs::read_to_string(&efc_csv)
        .unwrap()
        .lines()
        .map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            format!("{},{},{}\n", cols[0], cols[1], cols[2])
        })
        .collect();
    fs::write(&efc_ols_csv, efc_ols_body).unwrap();
    write_synthetic_aca_csv(&aca_csv);

    // 1. Auto-detect EFC + bunching on combined CSV.
    let est_auto = Command::new(bin_path())
        .args([
            "estimate",
            "--input",
            efc_csv.to_str().unwrap(),
            "--output",
            out_efc.to_str().unwrap(),
            "--bootstrap-reps",
            "25",
            "--threads",
            "2",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        est_auto.status.success(),
        "estimate failed: {}",
        String::from_utf8_lossy(&est_auto.stderr)
    );
    let parsed_efc = JsonValue::from_json_str(&fs::read_to_string(&out_efc).unwrap()).unwrap();
    assert_eq!(as_str(get_obj_field(&parsed_efc, "command")), "estimate");
    let efc_obj = get_obj_field(&parsed_efc, "efc");
    assert_eq!(
        as_str(get_obj_field(efc_obj, "selection_regime")),
        "adverse"
    );
    assert!(as_f64(get_obj_field(efc_obj, "first_stage_f")) > 100.0);
    let bunch_obj = get_obj_field(&parsed_efc, "bunching");
    assert!(as_f64(get_obj_field(bunch_obj, "excess_mass_b")) > 0.5);

    // 2. Shortcut `efc` with logit + exponential options (on OLS CSV without instrument).
    let est_logit = Command::new(bin_path())
        .args([
            "efc",
            "--input",
            efc_ols_csv.to_str().unwrap(),
            "--demand-spec",
            "logit",
            "--cost-spec",
            "exponential",
        ])
        .output()
        .unwrap();
    assert!(
        est_logit.status.success(),
        "efc logit failed: {}",
        String::from_utf8_lossy(&est_logit.stderr)
    );

    // 2b. Shortcut `bunching` explicitly on spending CSV.
    let est_bunch = Command::new(bin_path())
        .args([
            "bunching",
            "--input",
            efc_csv.to_str().unwrap(),
            "--bootstrap-reps",
            "20",
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        est_bunch.status.success(),
        "bunching failed: {}",
        String::from_utf8_lossy(&est_bunch.stderr)
    );

    // 3. ACA plan-level CSV via `aca` shortcut.
    let est_aca = Command::new(bin_path())
        .args([
            "aca",
            "--input",
            aca_csv.to_str().unwrap(),
            "--output",
            out_aca.to_str().unwrap(),
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        est_aca.status.success(),
        "aca failed: {}",
        String::from_utf8_lossy(&est_aca.stderr)
    );
    let parsed_aca = JsonValue::from_json_str(&fs::read_to_string(&out_aca).unwrap()).unwrap();
    let aca_obj = get_obj_field(&parsed_aca, "aca");
    assert_eq!(as_f64(get_obj_field(aca_obj, "n_plans")), 4.0);
    assert!(as_f64(get_obj_field(aca_obj, "ra_zero_sum_residual")).abs() < 1e-8);
    assert!(as_f64(get_obj_field(aca_obj, "rc_net_fiscal_outlay")).abs() < 1e-5);

    // 4. Moral hazard decomposition shortcut.
    let est_mh = Command::new(bin_path())
        .args([
            "moral-hazard",
            "--input",
            aca_csv.to_str().unwrap(),
            "--output",
            out_mh.to_str().unwrap(),
            "--threads",
            "2",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(est_mh.status.success());
    let parsed_mh = JsonValue::from_json_str(&fs::read_to_string(&out_mh).unwrap()).unwrap();
    let mh_obj = get_obj_field(&parsed_mh, "moral_hazard");
    assert!(as_f64(get_obj_field(mh_obj, "selection_on_moral_hazard_share")) > 0.0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_parity_and_bench_commands() {
    let dir = temp_dir("parity_bench");
    let data_csv = dir.join("parity_input.csv");
    let parity_json = dir.join("parity.json");
    let bench_json = dir.join("bench.json");

    write_synthetic_efc_bunching_csv(&data_csv, 1_500);

    // 1. `parity` command.
    let parity_run = Command::new(bin_path())
        .args([
            "parity",
            "--input",
            data_csv.to_str().unwrap(),
            "--output",
            parity_json.to_str().unwrap(),
            "--bootstrap-reps",
            "20",
            "--threads",
            "2",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        parity_run.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&parity_run.stderr)
    );
    let parsed_parity =
        JsonValue::from_json_str(&fs::read_to_string(&parity_json).unwrap()).unwrap();
    assert_eq!(as_str(get_obj_field(&parsed_parity, "command")), "parity");
    let analytic = get_obj_field(&parsed_parity, "analytic_identities");
    let efc_cf = get_obj_field(analytic, "efc_closed_form");
    assert!((as_f64(get_obj_field(efc_cf, "p_eq")) - 2000.0 / 3.0).abs() < 1e-10);
    assert!((as_f64(get_obj_field(efc_cf, "welfare_loss")) - 125.0 / 18.0).abs() < 1e-10);
    assert!((as_f64(get_obj_field(efc_cf, "optimal_subsidy")) - 125.0).abs() < 1e-10);
    let _ = get_obj_field(&parsed_parity, "efc_ols");

    // 2. `bench` command.
    let bench_run = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            data_csv.to_str().unwrap(),
            "--runs",
            "2",
            "--threads",
            "2",
            "--bootstrap-reps",
            "15",
            "--output",
            bench_json.to_str().unwrap(),
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        bench_run.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench_run.stderr)
    );
    let parsed_bench = JsonValue::from_json_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(as_str(get_obj_field(&parsed_bench, "command")), "bench");
    assert!(as_f64(get_obj_field(&parsed_bench, "cold_ms")) > 0.0);
    assert!(as_f64(get_obj_field(&parsed_bench, "median_ms")) > 0.0);
    assert!(as_f64(get_obj_field(&parsed_bench, "scale_ms_median")) > 0.0);
    assert!(as_f64(get_obj_field(&parsed_bench, "mean_ms")) > 0.0);
    let ts = get_obj_field(&parsed_bench, "threads_scaling");
    assert!(as_f64(get_obj_field(ts, "threads_1_ms")) > 0.0);
    assert!(as_f64(get_obj_field(ts, "threads_n_ms")) > 0.0);
    assert!(as_f64(get_obj_field(ts, "threads_n")) == 2.0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_invalid_arguments_and_errors_return_nonzero_exit() {
    let dir = temp_dir("errors");
    let aca_csv = dir.join("aca.csv");
    write_synthetic_aca_csv(&aca_csv);
    let bad_csv = dir.join("bad.csv");
    fs::write(&bad_csv, "col_a,col_b\n1,2\n3,4\n").unwrap();

    let invalid_cases: Vec<Vec<&str>> = vec![
        vec!["unknown_subcommand"],
        vec!["estimate", "--unknown-flag"],
        vec!["estimate"], // missing --input
        vec!["parity"],   // missing --input
        vec!["bench"],    // missing --input
        vec![
            "estimate",
            "--input",
            "/nonexistent/path/does_not_exist.csv",
        ],
        vec!["bench", "--input", aca_csv.to_str().unwrap(), "--runs", "0"],
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--mode",
            "invalid_mode",
        ],
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--demand-spec",
            "cubic",
        ],
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--cost-spec",
            "quartic",
        ],
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--bootstrap-method",
            "jackknife",
        ],
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--threads",
            "not_int",
        ],
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--mode",
            "efc",
        ], // wrong schema for mode
        vec![
            "estimate",
            "--input",
            aca_csv.to_str().unwrap(),
            "--mode",
            "bunching",
        ], // wrong schema
        vec!["estimate", "--input", bad_csv.to_str().unwrap()], // undetected schema
    ];

    for args in invalid_cases {
        let out = Command::new(bin_path()).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected failure for args {args:?}, got success"
        );
        assert!(
            !out.stderr.is_empty(),
            "expected diagnostic message on stderr for args {args:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
