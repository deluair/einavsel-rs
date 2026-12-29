# Empirical Public-Data Replication & Provenance — `einavsel-rs`

Every estimate, sample count, correlation, and transfer figure in this document was produced directly by executing the compiled pure-Rust `einavsel` CLI binary (zero external crate dependencies, `#![forbid(unsafe_code)]`) on real public federal healthcare datasets via [`examples/real_data_analysis.py`](../examples/real_data_analysis.py). No figure is fabricated, interpolated, or hand-edited.

- **Replication script:** `python3 examples/real_data_analysis.py`
- **Execution timestamp (UTC):** `2026-12-29T17:23:14Z`
- **Compiled CLI version:** `einavsel-cli v0.1.0` (`external_dependencies = 0`)
- **Hardware concurrency:** `16` logical threads

## 1. Primary Agency Data Provenance

All 23 public datasets in `$REAL_DATA_DIR` were inspected prior to estimation. Two federal Centers for Medicare & Medicaid Services (CMS) Public Use Files match `einavsel-rs`'s health-insurance risk-adjustment, payment-fit, and nonlinear-budget-set frameworks:

| Local File (`$REAL_DATA_DIR`) | Federal Agency & Official Dataset | Vintage / Coverage | Rows × Cols | File Size (SHA-256 prefix) | Empirical Role |
|---|---|---|---:|---|---|
| `cms_hrrp_real.csv` | **CMS** — Medicare Post-Acute Care & Hospice: Skilled Nursing Facility (SNF) Utilization and Payment PUF | **FY 2024** (`1` national, `52` state/territory, `13,784` provider rows; `$25.45B` national Medicare spending) | `13,837 × 20` | `2,080,213 B` (`7f5a905abbe8998c`) | Provider-level CMS-HCC risk-tercile ACA transfers & Geruso-McGuire fit; 50-state+DC observed SNF risk pool; Day-20 coinsurance kink bunching & attenuation diagnostics |
| `aca_marketplace_puf_real.csv` | **CMS CCIIO** — Affordable Care Act (ACA) Marketplace Service Area Public Use File | **Plan Years 2024–2025** (`2024`: `12,753`, `2025`: `7,247`; `32` states, `438` unique `(StateCode, IssuerId)` pairs; HIOS import `2023-05-17` to `2025-06-13`) | `20,000 × 14` | `2,047,808 B` (`72407e19ae5c6ad2`) | Direct `einavsel --mode aca` validation on full PUF and PY 2024 vs. PY 2025 Individual Medical market slices |

### Methodological Honesty & Dataset Scope Notes

1. **CMS SNF PUF (`cms_hrrp_real.csv`) contains real observed clinical risk scores and Medicare payments.** Every provider row reports CMS-HCC average risk score (`bene_avg_risk_scre`), distinct Medicare beneficiaries (`bene_dstnct_cnt`), covered stays (`tot_epsd_stay_cnt`), service days (`tot_srvc_days`), allowed amounts (`tot_alowd_amt`), Medicare paid claims (`tot_mdcr_pymt_amt`), and geographic-standardized Medicare payments (`tot_mdcr_stdzd_pymt_amt`).
2. **CMS ACA Service Area PUF (`aca_marketplace_puf_real.csv`) reports geographic service-area footprints, not enrollee claims.** When invoked directly on this file, `einavsel --mode aca` aggregates real observed county/service-area record counts per `(StateCode, IssuerId)` into enrollment weights (`member_months = footprint × 120`) and overlays deterministic statutory 45 CFR § 153.320 risk/premium parameters to verify exact transfer mechanics.
3. **Excluded file (`cms_drug_spend_real.csv`) & EFC (2010) microdata boundary.** As documented in [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md), `cms_drug_spend_real.csv` actually holds 15,000 CMS Provider of Services (POS) hospital facility snapshots (`prvdr_num`, `bed_cnt`, `ownership_group`), not Medicare Part D enrollee drug spending, so it is excluded from Part D bunching. Likewise, because public CMS aggregate PUFs lack individual-level plan-choice take-up decisions paired with exogenous premium instruments, we do **not** fabricate a forced Einav-Finkelstein-Cullen (2010) binary choice regression on aggregate provider files; individual EFC 2SLS/OLS parity and Monte Carlo verification remain documented in [`docs/PHD_GUIDE.md`](PHD_GUIDE.md) and [`benchmarks/compare_parity.py`](../benchmarks/compare_parity.py).

## 2. Empirical Study A — CMS Medicare FY 2024 SNF Risk Adjustment & Payment Fit (`cms_hrrp_real.csv`)

### 2.1 Observed Provider Sample Summary ($N = 13{,}784$ U.S. SNF Facilities)

Across all `13,784` FY 2024 `PROVIDER` rows (`1,314,614` provider-level distinct beneficiaries; deduplicated `NATION` total `1,171,990` beneficiaries, `1,586,658` stays, `44,861,806` service days, `$30,713,408,719` allowed amounts, `$25,451,696,743` Medicare payments, national Medicare actuarial value `82.87%`):

| Provider Metric (FY 2024, $N = 13{,}784$) | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| CMS-HCC Average Risk Score (`bene_avg_risk_scre`) | `0.980` | `2.670` | `2.801` | `10.280` |
| Medicare Payment per Beneficiary (`tot_mdcr_pymt_amt / bene_dstnct_cnt`) | `$3,048.60` | `$16,643.09` | `$18,324.20` | `$99,540.35` |
| Total Allowed Amount per Beneficiary (`tot_alowd_amt / bene_dstnct_cnt`) | — | `$20,674.55` | `$22,522.00` | — |
| Implied Beneficiary Cost-Sharing per Beneficiary (`Allowed − Medicare Paid`) | — | `$3,862.07` | `$4,197.80` | — |
| Facility Average Length of Stay (`tot_srvc_days / tot_epsd_stay_cnt`, days) | `4.57` | `27.10` | `28.10` | `71.31` |

**Key Cross-Facility Empirical Correlations ($N = 13{,}784$, Dual-Eligible Subsample $N = 9,573$):**

- `corr(bene_avg_risk_scre, Medicare Payment / Beneficiary)` = **`+0.3159`** (standardized payment: **`+0.3476`**)
- `corr(ALOS, Implied Cost-Sharing / Beneficiary)` = **`+0.9310`** (direct statistical footprint of the CY 2024 Medicare Part A `$204/day` SNF coinsurance starting on Day 21)
- `corr(ALOS, Medicare Payment / Beneficiary)` = **`+0.7150`** | `corr(bene_avg_risk_scre, ALOS)` = **`+0.1696`**
- `corr(bene_dual_pct, Medicare Payment / Beneficiary)` = **`+0.4806`** | `corr(bene_dual_pct, bene_avg_risk_scre)` = **`+0.4637`**

### 2.2 Observed CMS-HCC Risk Terciles vs. `einavsel --mode aca` Transfers

Running `einavsel estimate --input $REAL_DATA_DIR/cms_hrrp_real.csv --mode aca` (elapsed **`16.28 ms`**: `7.68 ms` I/O, `8.60 ms` compute) stratifies all `13,784` facilities at exact empirical risk-score tercile cutpoints (`q33 = 2.440`, `q67 = 2.950`) into `165,408` facility-months with baseline zero-profit premiums (`admin_ratio = 0.15`, state average premium `$1,796.49 PMPM`, adjusted premium base `$1,544.98 PMPM`):

| Risk Tercile Plan | Facilities | Mean CMS-HCC Risk | Mean Paid/Bene | Mean ALOS (d) | Share | Rel. Risk Index | Rel. Rating Index | RA Transfer (PMPM) | RA Transfer Total | RC Cost Ratio | RC Transfer Realized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Bronze-LowRisk` | `4,690` | `2.152` | `$15,710.38` | `26.59` | `34.02%` | `0.6145` | `0.7199` | `-162.74` | `-$9.16M` | `1.1181` | `+$3.66M` |
| `Silver-MidRisk` | `4,509` | `2.681` | `$18,021.39` | `27.69` | `32.71%` | `0.9199` | `0.9564` | `-56.27` | `-$3.04M` | `1.0329` | `+$0.11M` |
| `Gold-HighRisk` | `4,585` | `3.582` | `$21,295.67` | `30.03` | `33.26%` | `1.4730` | `1.3295` | `+221.80` | `+$12.20M` | `0.9040` | `-$4.09M` |

### 2.3 Empirical Diagnostic: Sub-Proportional SNF Risk Gradient & Geruso-McGuire Over-Adjustment

| Diagnostic Metric | Observed Value | Economic Interpretation |
|---|---:|---|
| 45 CFR § 153.320 RA Zero-Sum Residual | `-8.382e-09` | Exact machine-precision market budget balance across `$12.20M` gross transfers |
| Section 1342 Risk Corridor Collections / Payouts | `$4,085,816.28` / `$3,771,958.53` | Full funding (`proration_factor = 1.0000`), net fiscal surplus `$313,857.75` |
| Tercile 3 vs. Tercile 1 Risk Jump / Spending Jump | `+66.5%` / `+35.6%` | Empirical SNF spending-to-HCC arc elasticity = **`0.597`** (sub-proportional) |
| Geruso-McGuire Payment-System $R^2$ (No RA $\to$ With RA) | `-0.0945` $\to$ `-0.2887` | Uncalibrated linear HCC risk weights over-transfer to high-HCC SNFs (top-decile PR jumps `1.2370` $\to$ `1.4917`) |
| Mean $|\text{Decile Predictive Ratio} - 1|$ (No RA $\to$ With RA) | `0.1765` $\to$ `0.1639` | Average decile predictive-ratio error narrows by `7.1%`, concentrated in Deciles 1–6 |

> **Key Empirical Takeaway (Geruso & McGuire 2016; Layton 2017):** Applying an uncalibrated linear proportional-to-HCC transfer formula to Medicare SNF spending (where the observed spending-to-HCC elasticity is `0.597` rather than `1.000`, reflecting Medicare PDPM case-mix pricing and hospital-readmission truncation among the highest-HCC patients) over-compensates the top risk tier (`+$221.80 PMPM`, driving Gold's post-RA cost ratio down to `0.9040`). Section 1342 Risk Corridors automatically stabilize this miscalibration by clawing back `$4,085,816.28` from Gold and redistributing `$3,771,958.53` to Bronze and Silver.

## 3. Empirical Study B — 50-State + DC CMS FY 2024 SNF Risk Pool (100% CMS-Observed Inputs)

Using the 51 U.S. jurisdiction `STATE` rows (50 States + DC) from `cms_hrrp_real.csv`, we populate every field of `einavsel`'s explicit Case 1 ACA plan schema strictly from observed CMS FY 2024 statistics: `member_months = bene_dstnct_cnt × 12`, `premium_pmpm = tot_alowd_amt / member_months`, `plrs = bene_avg_risk_scre / 2.72`, `av = tot_mdcr_pymt_amt / tot_alowd_amt`, `arf = bene_avg_age / 80.0`, `gcf = tot_mdcr_pymt_amt / tot_mdcr_stdzd_pymt_amt`, `allowable_claims = tot_mdcr_pymt_amt`, and uniform national cost-sharing baseline `admin_ratio = 0.171316` (`1 − national AV`).

- **Pool scale & runtime:** `51` states/DC, `14,148,780` member-months, enrollment-weighted allowed PMPM `$2,170.71`, adjusted base `$1,866.81`, executed by `einavsel` in **`0.16 ms`**.
- **Transfer accounting:** RA zero-sum residual = **`7.411e-07`**; Section 1342 Risk Corridor collections = `$326,031,248.46`, statutory payouts = `$404,713,025.73`, budget-neutral proration factor = **`0.8056`**, net fiscal outlay = `5.646e-09`.
- **Statutory boundary validation (`PR`):** Including Puerto Rico (`120` SNF beneficiaries, allowed PMPM `$395.83`, CMS-HCC risk `1.20`, `GCF = 0.518`) inside a single national pool triggers `einavsel`'s strict `Result` domain guard (``error: invalid model state in aca::simulate_aca_transfers: plan `PR` has non-positive risk-corridor target amount -2.6162e5``), confirming both mathematical safety and why ACA Title I risk adjustment operates within the 50-state + DC statutory scope.

### Top 6 Net Risk-Adjustment Recipients & Top 6 Net Payers (50 States + DC)

| State | Role | Beneficiaries | CMS-HCC Risk | Observed AV | Observed GCF | Allowed PMPM | Rel. Risk | Rel. Rating | RA Transfer (PMPM) | RA Total ($M) | RC Realized ($M) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FL` | Recipient | `101,907` | `3.04` | `0.7955` | `0.8631` | `$1,973.96` | `0.9810` | `0.8480` | `+248.29` | `+$303.63M` | `-$177.48M` |
| `TX` | Recipient | `65,148` | `2.91` | `0.8088` | `0.8953` | `$2,010.60` | `0.9741` | `0.8831` | `+169.84` | `+$132.77M` | `-$57.96M` |
| `NY` | Recipient | `97,858` | `2.87` | `0.8364` | `1.2194` | `$3,292.18` | `1.3085` | `1.2597` | `+91.20` | `+$107.10M` | `$0.00M` |
| `CA` | Recipient | `121,161` | `2.87` | `0.8559` | `1.3170` | `$3,525.14` | `1.4133` | `1.3748` | `+71.81` | `+$104.41M` | `$0.00M` |
| `NJ` | Recipient | `52,734` | `2.86` | `0.8381` | `1.0884` | `$2,645.12` | `1.1639` | `1.1266` | `+69.53` | `+$44.00M` | `$0.00M` |
| `LA` | Recipient | `14,393` | `2.84` | `0.7475` | `0.7676` | `$2,057.04` | `0.8151` | `0.6910` | `+231.75` | `+$40.03M` | `-$36.83M` |
| `MA` | Payer | `40,494` | `2.54` | `0.8589` | `1.0261` | `$1,819.50` | `0.9745` | `1.1021` | `-238.25` | `-$115.77M` | `+$59.05M` |
| `WA` | Payer | `20,472` | `2.39` | `0.8577` | `1.0852` | `$2,024.31` | `0.9697` | `1.1495` | `-335.65` | `-$82.46M` | `+$42.53M` |
| `VA` | Payer | `33,274` | `2.53` | `0.8276` | `0.8937` | `$1,802.50` | `0.8454` | `0.9250` | `-148.47` | `-$59.28M` | `+$13.97M` |
| `MN` | Payer | `17,071` | `2.48` | `0.8524` | `0.9922` | `$1,546.59` | `0.9201` | `1.0446` | `-232.40` | `-$47.61M` | `+$23.25M` |
| `IA` | Payer | `13,705` | `2.30` | `0.8227` | `0.8475` | `$1,451.71` | `0.7288` | `0.8827` | `-287.27` | `-$47.24M` | `+$19.33M` |
| `PA` | Payer | `52,990` | `2.66` | `0.8390` | `0.9313` | `$1,705.97` | `0.9262` | `0.9651` | `-72.50` | `-$46.10M` | `+$9.51M` |

## 4. Empirical Study C — CMS ACA Marketplace Service Area PUF (PY 2024–2025, `aca_marketplace_puf_real.csv`)

Across `20,000` real CMS CCIIO Service Area PUF rows (`32` states, `438` unique `(StateCode, IssuerId)` pairs; `18,088` Individual vs. `1,912` SHOP; `13,383` medical vs. `6,617` dental-only), we execute `einavsel estimate --mode aca` on the full file and separately on the PY 2024 and PY 2025 Individual Medical market slices:

| Empirical Slice (`aca_marketplace_puf_real.csv`) | Input Rows | Top-12 Pool Member-Months | State Avg Premium (PMPM) | HCRP Charge Rate | RA Zero-Sum Residual | RC Collections | RC Statutory Payouts | RC Proration | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full PUF (PY 2024–2025, All Markets) | `20,000` | `580,560` | `$410.40` | `0.4968%` | `4.03e-08` | `$1,766,728.20` | `$5,919,596.61` | `0.2985` | `14.38` |
| PY 2024 Individual Medical Only | `8,390` | `320,040` | `$404.66` | `0.4969%` | `-2.80e-09` | `$981,982.94` | `$3,369,917.45` | `0.2914` | `6.28` |
| PY 2025 Individual Medical Only | `4,803` | `203,400` | `$406.73` | `0.4962%` | `-8.54e-09` | `$598,914.11` | `$2,028,368.00` | `0.2953` | `3.75` |

### Top 12 `(StateCode, IssuerId)` Footprint Pool — Full CMS ACA Service Area PUF

| Plan (`State-IssuerId`) | PUF Area Rows | Share | Rel. Risk | Rel. Rating | RA Transfer (PMPM) | RA Total | HCRP Total | RC Cost Ratio | RC Realized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MI-98185` | `532` | `11.00%` | `0.7322` | `0.6786` | `+18.89` | `$1,206,068.43` | `-$8,989.92` | `0.9010` | `-$746,401.24` |
| `TX-12846` | `489` | `10.11%` | `0.9118` | `0.8677` | `+15.56` | `$913,023.42` | `-$3,848.66` | `0.9618` | `-$78,137.41` |
| `TX-23891` | `476` | `9.84%` | `1.1213` | `1.1023` | `+6.71` | `$383,124.09` | `$1,784.71` | `1.0340` | `$11,996.42` |
| `MI-15560` | `466` | `9.63%` | `1.2273` | `1.3954` | `-59.33` | `-$3,317,897.70` | `$8,369.95` | `1.2547` | `$925,733.01` |
| `TX-40220` | `412` | `8.52%` | `0.7735` | `0.6786` | `+33.49` | `$1,655,829.00` | `$9,412.41` | `1.0477` | `$39,589.03` |
| `FL-30252` | `403` | `8.33%` | `0.9544` | `0.8677` | `+30.60` | `$1,479,670.42` | `-$7,698.30` | `0.8812` | `-$911,224.95` |
| `IA-93078` | `374` | `7.73%` | `1.0320` | `1.1023` | `-24.83` | `-$1,114,274.47` | `-$3,283.20` | `1.0607` | `$67,498.44` |
| `IN-59560` | `356` | `7.36%` | `1.2749` | `1.3954` | `-42.54` | `-$1,817,451.97` | `$1,472.87` | `1.1520` | `$368,677.33` |
| `NC-11512` | `339` | `7.01%` | `0.8149` | `0.6786` | `+48.09` | `$1,956,355.07` | `$4,376.38` | `0.9652` | `-$30,964.60` |
| `GA-49046` | `334` | `6.90%` | `0.8692` | `0.8677` | `+0.52` | `$20,911.20` | `$8,625.73` | `1.1478` | `$296,387.83` |
| `MO-32753` | `332` | `6.86%` | `1.0767` | `1.1023` | `-9.06` | `-$360,960.52` | `-$7,073.79` | `0.9706` | `$0.00` |
| `OH-68158` | `325` | `6.72%` | `1.3225` | `1.3954` | `-25.75` | `-$1,004,396.96` | `-$3,148.19` | `1.0569` | `$56,846.15` |

## 5. Empirical Study D — Medicare Part A SNF Day-20 Coinsurance Kink Bunching & Aggregation-Attenuation Test

Under Traditional Medicare Part A, Skilled Nursing Facility coverage features a sharp convex coinsurance kink at **Day 20**: beneficiaries pay **`$0/day`** for Days 1–20 and **`$204.00/day`** (CY 2024 statutory rate) for Days 21–100. In `cms_hrrp_real.csv`, this statutory schedule manifests directly as a **`r = +0.9310`** correlation between facility average length of stay (ALOS) and implied per-beneficiary out-of-pocket cost-sharing (`Allowed − Medicare Paid`). We run `einavsel estimate --mode bunching` (`B = 500` residual bootstrap replicates, deterministic seed `42`, degree-5 counterfactual polynomial with exact closed-form multiplicative upper-shift integration constraint) on three empirical specifications:

| Bunching Specification (Real FY 2024 CMS SNF Providers) | Threshold $z^*$ | Window / Excl. | $N$ in Window | Poly $R^2$ | Mass Conserv. Err | Excess Mass $\hat{b}$ (SE) | $t$-stat ($p$-value) | Static $\hat{\varepsilon}$ | Elapsed (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Facility ALOS at Statutory Day-20 Kink** (`days / stays`) | `20.0` d | `[12, 36]` / `[19, 21]` | `11,800` | `0.9889` | `1.82e-12` | `-0.1623` (`0.1270`) | `-1.28` (`p = 0.2010`) | `-0.0023` | `3.15` |
| **Facility ALOS Placebo Threshold** (`days / stays`) | `28.0` d | `[18, 38]` / `[27, 29]` | `11,719` | `0.9829` | `1.82e-12` | `+0.0609` (`0.0810`) | `+0.75` (`p = 0.4526`) | `+0.0006` | `2.39` |
| **Native Provider Total Medicare Payments** (`tot_mdcr_pymt_amt`, auto median) | Auto (`q50`) | Auto `[q05, q95]` | `11,192` | `0.9961` | `3.64e-12` | `-0.3933` (`0.1033`) | `-3.81` (`p = 0.0001`) | `-0.0390` | `16.99` |

> **Econometric Interpretation (Aggregation Attenuation):** At the facility-average level (where each SNF averages `115.1` Medicare stays per year), excess mass at Day 20 is statistically indistinguishable from zero (`b = -0.1623`, `SE = 0.1270`, `p = 0.2010`), matching the Day-28 placebo (`p = 0.4526`). This empirically illustrates a foundational identification principle in Chetty et al. (2011) and Einav, Finkelstein & Mahoney (2018): averaging ~115 heterogeneous patient stays within a provider convolves the stay-level spike at Day 20 into a smooth unimodal density (`poly R² = 0.9889`, median ALOS `27.10` days), confirming that micro-level episode claims—not facility aggregates—are required to recover structural discharge elasticities.

## 6. Exact Reproducibility & Verification Commands

```bash
# 1. Build pure-Rust release binary (zero external crates)
cargo build --release --bin einavsel

# 2. Reproduce every empirical table and regenerate docs/EMPIRICAL_RESULTS.md
python3 examples/real_data_analysis.py

# 3. Run full local verification suite (fmt, clippy -D warnings, release tests, no GH Actions)
bash scripts/verify.sh
```
