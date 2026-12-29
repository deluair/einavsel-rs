# Empirical Data Provenance — `einavsel-rs`

No dataset larger than 2 MB is committed to this repository; `benchmarks/data/*.csv` is gitignored and regenerated deterministically via `benchmarks/generate_data.py` (master seed `42`).

## 1. Real Public Health Datasets Inspected in `$REAL_DATA_DIR`

| Local File (`$REAL_DATA_DIR`) | Actual Agency Dataset / Content | Rows | Cols | Key Numeric/Categorical Columns | Usage in `einavsel-rs` |
|---|---|---:|---:|---|---|
| `aca_marketplace_puf_real.csv` | CMS ACA Marketplace Service Area Public Use File (PY 2024–2025; Individual & SHOP; medical + dental) | 20,000 | 14 | `BusinessYear`, `StateCode`, `IssuerId`, `ServiceAreaId`, `County`, `MarketCoverage`, `DentalOnlyPlan` | Direct empirical validation of `einavsel estimate --mode aca` (aggregates county/service-area footprint across top 12 `(StateCode, IssuerId)` pairs; 438 unique pairs total; 2024: 12,753 rows, 2025: 7,247 rows). Cross-checked Rust vs. Python to `< 1e-12` relative diff. |
| `cms_hrrp_real.csv` | CMS Medicare Post-Acute Care / Skilled Nursing Facility (SNF) Provider Public Use File (FY 2024) | 13,837 (13,784 `PROVIDER`) | 20 | `bene_dstnct_cnt`, `tot_alowd_amt`, `tot_mdcr_pymt_amt`, `bene_avg_age`, `bene_avg_risk_scre` (mean 2.80, range 0.98–10.28) | Supported by `einavsel estimate --mode aca` Case 3 (`aggregate_enrollees_to_plans`, `simulate_aca_transfers`, `compute_payment_fit`) and explicit `--mode bunching`. |
| `cms_medicaid_sdud_real.csv` | CMS Medicaid State Drug Utilization Data (SDUD, 2026 Q2) | 20,000 | 15 | `state`, `ndc`, `product_name`, `prescriptions`, `total_amount_reimbursed`, `medicaid_amount_reimbursed`, `non_medicaid_amount_reimbursed` | Available for prescription-level reimbursement scale inspection (not yet wired as a CLI auto-schema). |
| `cms_drug_spend_real.csv` | **Note on filename:** Actual contents are CMS Provider of Services (POS) hospital annual snapshots (2019–2022+, `prvdr_num`, `bed_cnt`, `ownership_group`, `rural_urban`), **not** Medicare Part D drug spending. | 15,000 | 33 | `snapshot_year`, `prvdr_num`, `state_cd`, `bed_cnt`, `crtfd_bed_cnt` | Excluded from Part D spending bunching because it contains hospital facility snapshots rather than enrollee drug claims. |

## 2. Deterministic Benchmark & Parity Datasets (`benchmarks/generate_data.py`)

Because the local CMS ACA Marketplace file is the **Service Area PUF** (no individual enrollee premiums, claims, or Part D enrollee annual drug expenditure microdata), individual-level econometric parity and scale benchmarks are generated deterministically from fixed master seed `42`:

| File | Rows (`N`) | Columns | Purpose |
|---|---:|---|---|
| `benchmarks/data/parity.csv` | 5,000 | `enrolled,price,cost,instrument,spending` | Fast exact parity suite across Rust, Python, R, and StataNow (`EFC 2010` 2SLS & OLS with adverse selection `beta_C ≈ +0.25` + `Medicare Part D` donut-hole kink at `$2,500`, `B = 200` EFC bootstrap, `B = 500` bunching bootstrap). Missing `cost` cells when `enrolled == 0`. |
| `benchmarks/data/scale.csv` | 100,000 | `enrolled,price,cost,instrument,spending` | PhD empirical-scale benchmark (`N = 100,000` enrollees, `B = 200` EFC bootstrap, `B = 500` bunching bootstrap) comparing cold/warm wall-clock runtime and peak RSS across Rust and Python. |

### Exact DGP Parameters
- **EFC (2010) Selection with Endogenous Price:**
  - `z_i ~ Uniform(200, 800)` (exogenous price instrument, PMPM dollars)
  - `u_i ~ Normal(0, 1)` (unobserved demand/cost shock)
  - `p_i = z_i + 15 u_i + Normal(0, 10)`
  - `v_i ~ Uniform(0, 1000)` (willingness to pay)
  - `enrolled_i = 1[v_i >= p_i]`
  - `cost_i = 250 + 0.50 v_i + 40 u_i + Normal(0, 25)` (blank when `enrolled_i == 0`)
- **Medicare Part D Donut-Hole Kink (`z* = $2,500`, `p1 = 0.25 -> p2 = 1.00`):**
  - Counterfactual `z0_i ~ LogNormal(mu = 7.75, sigma = 0.55)`
  - 95% of enrollees with `z0_i in [2500, 2820]` bunch to `2500 + Normal(0, 18)`; 5% remain at `z0_i` (optimization friction).
  - Values within `1e-4` of a half-bin edge `2500 + (k + 0.5) * 50` are shifted by `+0.01` to avoid cross-language rounding ties.
- **Real CMS ACA Marketplace PUF Overlay:**
  - Note: Because `aca_marketplace_puf_real.csv` provides service-area footprint records (`StateCode`, `IssuerId`, `ServiceAreaId`) without statutory premium/PLRS/claims fields, `einavsel estimate --mode aca` constructs a deterministic 12-plan state-issuer pool weighted by real county/service-area footprints (`mm = footprint * 120`) and applies the exact statutory 45 CFR § 153.320 Risk-Adjustment, HCRP, and prorated Section 1342 Risk-Corridor formulas.
