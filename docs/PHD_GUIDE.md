# PhD Econometrics & Migration Guide — `einavsel-rs`

A rigorous practitioner's guide to the four health-economics frameworks in `einavsel-rs`: exact equations, identification assumptions, common empirical pitfalls, diagnostic interpretation, migration from Stata/R/Python replication pipelines, and the worked Monte Carlo & policy replication in [`examples/phd_replication.rs`](../examples/phd_replication.rs). For full proofs and edge-case tolerances, see [`docs/MATH_SPEC.md`](MATH_SPEC.md).

---

## 1. Framework-to-API Quick Reference

| Framework / Reference | Core Rust Entry Points (`einavsel_core`) | CLI Mode | Wrappers (Python / R / Stata) |
|---|---|---|---|
| **EFC (2010, *QJE*)** & **Mahoney & Weyl (2017, *REStat*)** | `efc::estimate_efc`, `efc::solve_linear_efc_welfare`, `efc::evaluate_curves`, `efc::permutation_test_efc_selection` | `einavsel efc` / `--mode efc` | `es.estimate_efc` / `einavsel_efc` / `einavsel y p c, iv(z)` |
| **EFRSC (2013, *AER*)** — Selection on Moral Hazard | `moral_hazard::PiecewisePlan`, `optimal_utilization`, `plan_certainty_equivalent`, `linear_coinsurance_ce_decomposition`, `estimate_moral_hazard_mle`, `decompose_selection_on_moral_hazard` | `einavsel moral-hazard` | `es.moral_hazard_decomposition` / `einavsel_moral_hazard` / `einavsel, mode(moral-hazard)` |
| **Saez (2010)**, **Chetty et al. (2011)**, **Kleven & Waseem (2013)**, **EFS (2015, *QJE*)**, **Kleven (2016)** | `bunching::bin_spending`, `estimate_bunching_from_spending`, `estimate_bunching_from_bins`, `solve_iterative_integration_constraint`, `estimate_notch_bunching`, `solve_notch_structural_elasticity` | `einavsel bunching` | `es.estimate_bunching` / `einavsel_bunching` / `einavsel m, mode(bunching)` |
| **CMS/HHS-HCC ACA Risk Adjustment (45 CFR § 153.320)**, **§ 1342 Risk Corridors**, **Geruso & McGuire (2016)**, **Layton et al. (2017)** | `aca::aggregate_enrollees_to_plans`, `simulate_aca_transfers`, `compute_payment_fit`, `solve_aca_equilibrium`, `solve_aca_equilibrium_with_threads` | `einavsel aca` | `es.simulate_aca` / `einavsel_aca` / `einavsel, mode(aca)` |

---

## 2. Exact Equations

### 2.1 Einav, Finkelstein & Cullen (2010, *QJE*) & Mahoney & Weyl (2017, *REStat*)

For willingness to pay $v_i$, incremental insurer cost $c_i$, and relative premium $p = p_H - p_L$:

$$D(p) = \Pr(v_i \ge p), \qquad AC(p) = \mathbb{E}[c_i \mid v_i \ge p], \qquad MC(p) = AC(p) + \frac{D(p)}{D'(p)} AC'(p)$$

In the linear benchmark ($D(p) = \alpha_D + \beta_D p$ with $\beta_D < 0$; $AC(p) = \alpha_C + \beta_C p$ including optional administrative load $\ell_{\text{adm}}$):

$$MC(p) = \left(\alpha_C + \frac{\alpha_D \beta_C}{\beta_D}\right) + 2\beta_C p, \qquad p^{\text{eq}} = \frac{\alpha_C}{1 - \beta_C}, \qquad p^{\text{eff}} = \frac{\alpha_C + \alpha_D\beta_C/\beta_D}{1 - 2\beta_C}$$

- **Selection sign:** $AC'(p) > 0 \iff MC(p) < AC(p)$ (adverse selection); $AC'(p) < 0 \iff MC(p) > AC(p)$ (advantageous selection).
- **Deadweight welfare loss & optimal subsidy:**

$$\Delta W = \int_{Q^{\text{eq}}}^{Q^{\text{eff}}} \big(P(q) - MC(q)\big)\,dq \ge 0, \qquad s^* = AC(p^{\text{eff}}) - p^{\text{eff}}$$

  Exact trapezoid formula handles interior triangles and corner regimes ($Q \in \{0, 1\}$); adaptive G7-K15 quadrature handles Logit/Probit demand, Exponential AC, and Polynomial specifications. Optional marginal cost of public funds $\lambda_{\text{MCPF}} \ge 0$ maximizes $W(p(s)) - \lambda_{\text{MCPF}}\, s\, D(p(s))$.
- **Imperfect competition (Mahoney & Weyl 2017, Eq. 5)** with conduct parameter $\theta_{\text{comp}} \in [0, 1]$ (`0` = perfect competition, `1` = monopoly):

$$p^{\text{ic}} + s = (1 - \theta_{\text{comp}}) AC(p^{\text{ic}}) + \theta_{\text{comp}}\left[MC(p^{\text{ic}}) - \frac{D(p^{\text{ic}})}{D'(p^{\text{ic}})}\right]$$

- **Joint covariance:** Stacked influence functions $\hat{\psi}_i = \big(\sqrt{c_D}\,\widehat{w}_{D,i}\hat{e}_{D,i},\; y_i\sqrt{c_C}\,\widehat{w}_{C,i}\hat{e}_{C,i}\big)^\top$ account for $\mathcal{I}_1 \subset \{1, \dots, N\}$ cross-equation correlation, with HC1 factors $c_D = \frac{N}{N-k_D}, c_C = \frac{N_1}{N_1-k_C}$ or cluster-robust $\frac{G}{G-1}\frac{N-1}{N-k}$.

### 2.2 Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, *AER*)

Over continuous piecewise-linear OOP schedule $c_j(m)$ with kink thresholds $0 = \tau_{j,0} < \dots < \tau_{j,S_j} = \infty$ and marginal coinsurance rates $\alpha_{j,s} \in [0, 1]$:

$$u_j(m; \lambda, \omega) = (m - \lambda) - \frac{1}{2\omega}(m - \lambda)^2 + \big(y_i - p_j - c_j(m)\big)$$

Global optimum $m^*(j; \lambda, \omega)$ maximizes $u_j$ over segment-clamped candidates $m^*_{j,s} = \min(\tau_{j,s}, \max(\tau_{j,s-1}, \lambda + \omega(1 - \alpha_{j,s})))$ in $O(S_j)$ time. For linear coinsurance contracts ($\alpha_H < \alpha_L$):

$$\Delta CE_i = \underbrace{(\alpha_L - \alpha_H)\mu_{\lambda,i}}_{\text{Risk transfer}} + \underbrace{\frac{1}{2}\omega_i\big[(1 - \alpha_H)^2 - (1 - \alpha_L)^2\big]}_{\text{Private MH surplus}} + \underbrace{\frac{\psi_i}{2}(\alpha_L^2 - \alpha_H^2)\sigma_{\lambda,i}^2}_{\text{Risk protection}} - (p_H - p_L)$$

The insurer's behavioral cost jump is $\omega_i\big[(1 - \alpha_H)^2 - (1 - \alpha_L)^2\big]$ — **exactly $2\times$** the enrollee's private moral-hazard surplus. The structural model draws $(\ln \mu_{\lambda,i}, \ln \omega_i)$ bivariate normal with correlation $\rho_{\lambda\omega}$ and integrates via tensor-product Gauss-Hermite quadrature.

### 2.3 Bunching Estimators (Saez 2010; Chetty et al. 2011; Kleven & Waseem 2013; EFS 2015)

On standardized bin coordinates $u_j = (z_j - z^*)/S_z \in [-1, 1]$ with excluded manipulation window $\mathcal{E} = \{j : z_L \le z_j \le z_U\}$ and included bins $\mathcal{I}$:

$$C_j = \sum_{r=0}^{q} \beta_r u_j^r + \sum_{k \in \mathcal{E}} \gamma_k \mathbf{1}[j = k] + \nu_j$$

By exact Frisch-Waugh-Lovell reduction, $\hat{\boldsymbol{\beta}}^{(0)}$ equals the QR OLS fit on $\mathcal{I}$ alone. The multiplicative upper-shift integration constraint has exact closed form (with $S_{\text{high}} = \sum_{j \in \mathcal{I}_+} C_j$ and $\kappa = \sum_{j \in \mathcal{E}} \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}_{\text{high}}$):

$$\phi^* = \frac{\hat{B}^{(0)}}{S_{\text{high}} + \kappa}, \qquad \hat{B}^* = \frac{S_{\text{high}}}{S_{\text{high}} + \kappa}\hat{B}^{(0)}, \qquad \sum_{j=1}^J \hat{C}_j^* = \sum_{j=1}^J C_j$$

Normalized excess mass, spending response, and isoelastic/linear/dynamic elasticities:

$$\hat{b} = \frac{\hat{B}^*}{\hat{h}_0}, \qquad \Delta \hat{z}^* = \hat{b}\cdot \delta, \qquad \hat{\varepsilon}_{\text{exact}} = \frac{\ln(1 + \Delta \hat{z}^*/z^*)}{\ln(p_2 / p_1)}, \qquad \hat{\varepsilon}_{\text{linear}} = \frac{\Delta \hat{z}^*/z^*}{(p_2 - p_1)/p_1}$$

$$p_k^{\text{eff}} = (1 - \beta_{\text{disc}}) p_k^{\text{spot}} + \beta_{\text{disc}} p_k^{\text{EOY}} \quad (\text{EFS 2015 dynamic shadow price})$$

For discrete notches with lump-sum jump $\Delta T > 0$ and dominated region $(z^*, z^* + \Delta z^D]$, optimization friction share $a^* = \text{obs}_{\mathcal{D}} / \text{cf}_{\mathcal{D}}$ scales excess mass $\hat{b}_{\text{adj}} = \hat{b}/(1 - a^*)$ and yields Kleven & Waseem (2013, Eq. 5) reduced-form elasticity $\hat{\varepsilon}_R = \frac{1}{2}\frac{(\Delta\hat{z}^*_{\text{adj}}/z^*)^2}{\Delta T/(p_1 z^*)}$ plus the exact indifference-condition structural elasticity.

### 2.4 ACA Risk Adjustment, HCRP & Section 1342 Risk Corridors

$$T_i = \left[\frac{PLRS_i \cdot IDF_i \cdot GCF_i}{\sum_k s_k \cdot PLRS_k \cdot IDF_k \cdot GCF_k} - \frac{AV_i \cdot ARF_i \cdot IDF_i \cdot GCF_i}{\sum_k s_k \cdot AV_k \cdot ARF_k \cdot IDF_k \cdot GCF_k}\right] \lambda_{\text{admin}} \bar{P}_s, \qquad \sum_i M_i T_i = 0$$

Paired with zero-sum HCRP reinsurance (statutory attachment `$1,000,000`, `60%` coinsurance), 5-zone Section 1342 Risk Corridors (deadband `±3%`, outer band `±8%`, sharing `50%`/`80%`, unconstrained or budget-neutral prorated), and Geruso & McGuire (2016) / Layton et al. (2017) payment fit metrics ($R^2_{\text{pay}}$, CPM, power, decile predictive ratios, and predictable selection-incentive reduction).

---

## 3. Identification Assumptions

| Framework | Key Identification Assumptions | Source of Variation | Testable Implication / Diagnostic |
|---|---|---|---|
| **EFC (2010)** | (1) Instrument exogeneity: $Z \perp (v_i, c_i, u_i) \mid X$ (exclusion restriction: $Z$ shifts $p_i$ without directly shifting WTP or claims); (2) First-stage relevance; (3) Monotonicity / no unmodelled collider bias in $y_i = \mathbf{1}[v_i \ge p_i]$; (4) No plan-menu re-optimization or moral hazard changes when pricing shifts; (5) Correct functional-form extrapolation between $p^{\text{eq}}$ and $p^{\text{eff}}$. | Exogenous firm/subsidy-tier price shifts, open-enrollment menu resets, regulated pricing discontinuities. | `first_stage_robust_f` $\gg 10$; `ac_slope_at_eq.p_value` and `selection_permutation_p_value`; covariate balance across $Z$; OLS vs. 2SLS gap; functional-form sensitivity (`Linear` vs. `Polynomial` vs. `Logit`). |
| **EFRSC (2013)** | (1) Ex-post quadratic utility with separable $(\lambda_i, \omega_i)$; (2) Exclusion restriction separating persistent risk $\mu_\lambda$ from price sensitivity $\omega_i$ (observed choices across contracts with different coinsurance slopes + realized spending across kinks); (3) Distributional specification (bivariate lognormal $(\ln \mu_\lambda, \ln \omega)$ + logit choice shocks); (4) Known/calibrated CARA risk aversion $\psi$ or variation in risk variance. | Multi-plan menus combining deductible/coinsurance trade-offs and spending responses across nonlinear kinks. | Log-likelihood / AIC / BIC comparisons; congruence of predicted plan shares & average costs with observed cells; `vcov_sandwich` vs. `vcov_hessian` agreement (large ratio signals misspecification). |
| **Bunching (Saez / Chetty / Kleven / EFS)** | (1) Smoothness of counterfactual density $h_0(z)$ across $z^*$; (2) Sharp, isolated manipulation window $[z_L, z_U]$ with uncontaminated included bins $\mathcal{I}$; (3) Constant/isoelastic structural response across types (no extensive-margin exit); (4) For EFS (2015), correct specification of forward-looking discount weight $\beta_{\text{disc}}$ and end-of-year price expectations; (5) For notches, dominated region genuinely provides strictly lower utility for all friction-free enrollees. | Sharp institutional kinks (Part D ICL `$2,500`, deductibles) or discrete notches in spending/earnings schedules. | `r_squared` on $\mathcal{I}$; stability across $q \in \{5, 7, 9\}$ and $[z_L, z_U]$ widths; `mass_conservation_error` $\approx 0$; placebo tests at non-kink thresholds; `friction_share` $a^* \in [0, 1)$. |
| **ACA Risk Adjustment** | (1) Accurate coding of HHS-HCC diagnoses (no differential upcoding across plans); (2) Exogenous statutory factors ($AV, IDF, GCF, ARF$); (3) Static risk scores in transfer accounting; logit price sensitivity $\alpha_p$ calibrated from choice data for `solve_aca_equilibrium`. | Administrative enrollee-level claims, member months, risk scores, and state-market plan premiums. | `ra_zero_sum_residual` and `hcrp_zero_sum_residual` $\approx 0$; decile predictive ratios `decile_pr_with_ra` near `1.0`; `layton_selection_reduction_share` and `budget_balance_ratio_with_ra`. |

---

## 4. Common Pitfalls & Structural Safeguards

1. **Naive OLS endogeneity bias in EFC (2010):** Unobserved morbidity/plan-quality shocks $u_i$ that raise both premiums $p_i$ and claims $c_i$ inflate $\hat{\beta}_C^{\text{OLS}}$. In our Monte Carlo under $H_0 : \beta_C = 0$ (Table 1, Panel B), Naive OLS rejects at **99.7%–100.0%** (nominal 5%) while 2SLS maintains **4.7%–6.0%**. Always instrument price with exogenous variation (`EfcDataset::instruments = Some(...)`).
2. **Selected-sample collider bias in 2SLS:** Because $c_i$ is observed only for enrollees ($y_i = 1$), an unobserved shock that enters $p_i$ and $c_i$ *without* entering $v_i$ symmetrically induces collider bias through enrollment selection. Verify your instrument shifts $p_i$ cleanly and compare `CovariateCentering::PopulationMean` vs. `EnrolledMean` when covariates predict enrollment.
3. **Ignoring cross-equation covariance:** Running `regress` / `ivregress` separately on $y_i$ and $c_i$ and plugging SEs into independent delta-method formulas drops $\mathrm{Cov}(\hat{\boldsymbol{\theta}}_D, \hat{\boldsymbol{\theta}}_C)$ (enrolled rows belong to both equations). `einavsel-core` computes the exact stacked influence-function matrix `joint_vcov`.
4. **Unbounded WTP extrapolation in Logit/Probit EFC welfare integrals:** Logit demand satisfies $D(p) \in (0, 1)$ for all $p \in (-\infty, +\infty)$. Pairing Logit demand with Linear $AC(p)$ allows $MC(p) = AC(p) + AC'(p) D(p)/D'(p)$ to diverge in the left tail; in Part II Panel A Column (4), this produces an extrapolated $p^{\text{eff}} = -\$2{,}292$ and $\Delta W = \$656.75$ vs. `\$6.54` under linear 2SLS. Always inspect `p_eff` and `q_eff` relative to the empirical price support before trusting nonlinear welfare triangles. Note also that `DemandSpec::Logit` / `Probit` are estimated by IRLS/MLE and reject `instruments: Some(...)`.
5. **Forgetting corner regimes & second-best MCPF effects:** Applying the interior triangle $\frac{1}{2}(Q^{\text{eff}} - Q^{\text{eq}})(p^{\text{eq}} - MC(p^{\text{eq}}))$ when the market hits full coverage ($Q = 1$) or unravels ($Q = 0$) misstates $\Delta W$. Inspect `eq_regime` and `eff_regime` explicitly. Under positive `mcpf` (e.g., $\lambda_{\text{MCPF}} = 0.20$), a revenue-raising tax (`second_best_subsidy = -$931.26` in Panel A) can dominate subsidizing a small selection distortion (`DW = $6.54`).
6. **Non-convex deductible local-FOC traps (EFRSC 2013):** Marginal coinsurance *drops* at deductibles and stop-losses, creating multiple local optima in ex-post utility. Gradient descent on $m$ fails silently. `optimal_utilization` evaluates every segment boundary/interior candidate globally in $O(S_j)$ time.
7. **Unscaled Vandermonde matrices & omitted integration constraint in bunching:** Fitting raw $z_j^7$ at $z^* \approx 2{,}500$ destroys condition numbers; `einavsel-core` standardizes $u_j \in [-1, 1]$ and uses Householder QR. Omitting mass conservation (`IntegrationConstraint::None`) leaves huge residuals (`mass_conservation_error = 3.70e3` on $N = 50{,}000$ in Panel C) and overstates $\hat{b}$ (`5.2245` vs. `4.0569`). Note also the **horizontal-shift approximation gap** documented in Experiment 1B: when the upper tail shifts multiplicatively left, Poly-7 + multiplicative upper shift converges to `b_pseudo = 4.3858` (`PCov95 = 0.940`) rather than analytic `b = 5.4352` ($\varepsilon_0 = 0.08$), matching the Blomquist et al. (2021) / Kleven (2016) critique.
8. **Static vs. EFS (2015) dynamic Part D shadow prices:** Treating the Medicare Part D donut-hole jump ($0.25 \to 1.00$) as a myopic static price change understates forward-looking elasticities. In Panel C, moving $\beta_{\text{disc}}$ from `0.00` to `1.00` raises $\hat{\varepsilon}_{\text{dyn}}$ from `0.0563` to `0.1024`. Report the static-to-dynamic bridge alongside `elasticity_exact`.
9. **Notch excluded-window trap (`estimate_notch_bunching`):** Because `estimate_notch_bunching` sums `base.excess_mass_b` across `[excluded_lower, excluded_upper]`, placing the *entire* missing-mass hole of a zero-sum notch inside `[excluded_lower, excluded_upper]` cancels the spike against the hole (`b_raw` $\approx 0$). In real pure-hole notches without upper-tail inflow above `excluded_upper`, sum excess counts strictly over the spike bins using `notch.base.bins` and pass the spike-only $\Delta\hat{z}^*_{\text{adj}}$ directly to `solve_notch_structural_elasticity`.
10. **Residual vs. multinomial bootstrap under heteroskedastic bin counts:** Histogram counts follow Poisson/Multinomial variance ($\mathrm{Var}(C_j) \approx C_j$), which varies substantially across spending windows. In Experiment 1B under $H_0$, `BootstrapMethod::Multinomial` stays closer to nominal 95% coverage (`0.920–0.940`) and 5% size (`0.052–0.064`) than homoskedastic `BootstrapMethod::Residual` (`0.900–0.920`, size `0.068–0.076`).

---

## 5. Diagnostic Interpretation Cheat-Sheet

| Struct / Field | What It Measures | Healthy Range / Target | Red Flag & Action |
|---|---|---|---|
| `EfcResult::first_stage_robust_f` | Heteroskedasticity/cluster-robust excluded-IV first-stage $F$ | $\ge 10$ (Stock-Yogo), ideally $\gg 100$ | $< 10$: weak instrument; check `bootstrap_se` vs. `delta_se` and inspect IV variation |
| `EfcResult::ac_slope_at_eq` | Marginal selection test $AC'(p^{\text{eq}})$ | Matches sign of `selection_regime`; check `selection_permutation_p_value` | Opposite sign of prior or huge gap between OLS and 2SLS indicates endogeneity/misspecification |
| `EfcResult::eq_regime` / `eff_regime` | `Interior`, `FullCoverage`, or `Unravelled` | `Interior` for triangle interpretation | Corner regimes: report exact trapezoid $\Delta W$ and avoid quoting interior $p^{\text{eq}}$ formulas |
| `EfcResult::welfare_loss` | Per-capita deadweight loss $\Delta W$ | $\ge 0$; compare `delta_se` vs. `bootstrap_se` | Divergent `p_eff` under Logit/Probit (check price support) |
| `MoralHazardMleResult::converged`, `vcov_sandwich` vs. `vcov_hessian` | BFGS convergence & information-matrix equality | `converged == true`; SE ratios near `1.0` | Non-convergence or sandwich/Hessian SE ratio $> 2$: increase `gh_order_latent` or revisit functional form |
| `BunchingResult::mass_conservation_error` | $\left|\sum_j \hat{C}_j^* - \sum_j C_j\right|$ | $< 10^{-11} \cdot N_{\text{win}}$ (exact `0.00` typical) | Large value confirms `IntegrationConstraint::None` |
| `BunchingResult::r_squared` / `rmse` | Counterfactual polynomial fit on included bins $\mathcal{I}$ | High $R^2$ (typically $> 0.98$); smooth residuals | Low $R^2$ or patterned residuals: adjust window/degree $q$ or check for nearby secondary kinks |
| `BunchingResult::bootstrap_failed_reps` | Degenerate bootstrap draws skipped | `0` | $> 0$: widen excluded window, increase $N$ or reduce $q$ |
| `NotchResult::friction_share` | $a^* = \text{obs}_{\mathcal{D}} / \text{cf}_{\mathcal{D}}$ | $[0, 1)$, typically `0.05–0.50` | Near `1.0`: dominated region unresponded (attenuation explodes) |
| `AcaTransferSummary::ra_zero_sum_residual` / `hcrp_zero_sum_residual` | $\sum_i M_i T_i$ and $\sum_i H_i$ | $\approx 0$ ($< 10^{-7}$ relative to total pool) | Non-zero indicates corrupted weights/inputs |
| `PaymentFitMetrics::r2_with_ra`, `decile_pr_with_ra`, `layton_selection_reduction_share` | Fit, balance across risk deciles, predictable selection-incentive drop | $R^2$ jumps sharply; `decile_pr_with_ra` near `1.0`; Layton reduction $> 70\%$ | Extreme decile PR $< 0.8$ or $> 1.2$ signals systematic under/over-compensation |

---

## 6. Migrating Existing Stata, R, and Python Replication Code

Build the zero-dependency Rust binary once:

```bash
cargo build --release
```

### 6.1 Stata (`wrappers/stata/einavsel.ado`)

**Before (manual Stata `ivregress` + separate `nlcom` / ad hoc bootstrap):**
```stata
ivregress 2sls enrolled (price = instrument) x1 x2, vce(cluster firm_id)
* ... separate regression on enrolled == 1, manual covariance stacking, bootstrap program ...
```

**After (`einavsel.ado` — built-in Mata JSON parser, posts standard `e()` & `r()`):**
```stata
adopath ++ wrappers/stata

* EFC (2010) 2SLS with controls, clustering, and parallel deterministic bootstrap
einavsel enrolled price cost if !missing(price), iv(instrument) controls(x1 x2) ///
    cluster(firm_id) adminload(25) reps(200) seed(2026)
di "p_eq=" e(p_eq) " DW=" e(welfare_loss) " s*=" r(optimal_subsidy)
matrix list e(b)

* Medicare Part D convex-kink bunching (individual spending or pre-binned)
einavsel spending, mode(bunching) kink(2500) binwidth(50) ///
    windowmin(1000) windowmax(4000) excllo(2400) exclhi(2600) poly(7) ///
    p1(0.25) p2(1.0) bootmethod(multinomial) reps(500) seed(2026)
di "b=" e(excess_mass_b) " eps=" e(elasticity_exact) " se_b=" r(se_b)

* ACA Risk Adjustment & Section 1342 Risk Corridors (plan table in memory)
einavsel, mode(aca)
matrix list e(plan_transfers)
```

### 6.2 R (`wrappers/r/einavsel.R`)

**Before (manual `ivreg` + `sandwich` + `boot` loop):**
```r
# Separate OLS/IV calls, hand-coded Chetty-Kleven integration loop, slow R bootstrap
```

**After (`einavsel.R` — `data.table::fwrite` + pure base-R JSON parser, tidy `data.frame` outputs):**
```r
source("wrappers/r/einavsel.R")

efc <- einavsel_efc(df, admin_load = 25, bootstrap_reps = 200L, seed = 2026L)
efc$summary            # data.frame of estimates, delta SEs, bootstrap SEs, CIs, p-values

bunch <- einavsel_bunching(
  df$spending,
  kink = 2500, bin_width = 50,
  window_min = 1000, window_max = 4000,
  excl_lo = 2400, excl_hi = 2600,
  poly_degree = 7L, p1 = 0.25, p2 = 1.00,
  bootstrap_method = "multinomial", bootstrap_reps = 500L, seed = 2026L
)
bunch$summary          # excess_mass_b, delta_z, elasticity_exact, elasticity_dynamic

aca <- einavsel_aca(plans_df)
aca$plan_transfers     # per-plan RA, HCRP, Risk Corridors, pre/post margins
```

### 6.3 Python (`wrappers/python/einavsel_py.py`)

**Before (`statsmodels` + custom NumPy bootstrap):**
```python
# Separate 2SLS stages, custom bunching polynomial loop, high peak RSS at N = 100,000
```

**After (`einavsel_py.py` — accepts NumPy arrays, pandas/polars DataFrames, dicts, or CSV paths):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import einavsel_py as es

efc = es.estimate_efc(
    enrolled, price, cost, instrument=z,
    admin_load=25.0, bootstrap_reps=200, seed=2026,
)
print(efc.p_eq, efc.welfare_loss, efc.optimal_subsidy, efc.demand_params)

bunch = es.estimate_bunching(
    spending, kink=2500.0, bin_width=50.0,
    bootstrap_method="multinomial", bootstrap_reps=500, seed=2026,
)
print(bunch.excess_mass_b, bunch.elasticity_exact, bunch.se_b, bunch.poly_coeffs)

aca = es.simulate_aca(plans_df)
print(aca.state_avg_premium, aca.ra_zero_sum_residual, aca.plan_arrays["ra_transfer_pmpm"])
```

### 6.4 CLI & Native Rust (`einavsel-core`)

For batch pipelines, invoke the compiled binary directly (`./target/release/einavsel estimate --input data.csv --mode all --output out.json --threads 0`), or embed `einavsel_core` directly in Rust replication binaries (zero external crates, bit-for-bit identical across thread counts and architectures):

```rust
use einavsel_core::efc::{estimate_efc, EfcConfig, EfcDataset};
use einavsel_core::linalg::Matrix;
use einavsel_core::Result;

fn replicate(enrolled: Vec<f64>, price: Vec<f64>, cost: Vec<Option<f64>>, z: Vec<f64>) -> Result<()> {
    let n = enrolled.len();
    let ds = EfcDataset {
        enrolled,
        price,
        cost,
        covariates: None,
        instruments: Some(Matrix::from_vec(n, 1, z)?),
        cluster_ids: None,
    };
    let res = estimate_efc(&ds, &EfcConfig { bootstrap_reps: 200, ..EfcConfig::default() })?;
    println!("p_eq={:.4} DW={:.4} s*={:.4}", res.p_eq.estimate, res.welfare_loss.estimate, res.optimal_subsidy.estimate);
    Ok(())
}
```

---

## 7. Running & Interpreting the Worked PhD Replication & Monte Carlo Study

Run the entire deterministic study (completes in **~3.1 s** on 16 threads in release mode):

```bash
cargo run --release --example phd_replication
```

### Verified Headline Results

1. **Part I.A — EFC (2010) 2SLS vs. Naive OLS ($R = 300$, zero-collider-bias endogenous-price DGP, `0.98–1.21 s`):**
   - Under $H_1$ ($\beta_C = 0.25, p^{\text{eq}} = 666.67, \Delta W = 6.9444, s^* = 125.00$):
     - **2SLS:** $\hat{\beta}_C$ bias `+0.0005` ($N=1{,}000$), `+0.0010` ($2{,}500$), `+0.0004` ($10{,}000$); RMSE shrinks at $O(N^{-1/2})$ (`0.0251 -> 0.0147 -> 0.0070`); 95% CI coverage `0.950`, `0.957`, `0.967` (`DW` coverage `0.923`, `0.950`, `0.937`; `s*` coverage `0.947`, `0.957`, `0.937`).
     - **Naive OLS:** persistent upward bias `+0.0430` to `+0.0436`; 95% CI coverage collapses `0.520 -> 0.133 -> 0.000`.
   - Under $H_0$ ($\beta_C = 0.00, \alpha_0 = 600$): **2SLS** empirical 5% size is `0.053`, `0.060`, `0.047`; **Naive OLS** rejects `0.997`, `1.000`, `1.000` (bias `+0.057`).
   - Power curve ($N = 2{,}500, \alpha_C = 500$): `0.037` ($\beta_C=0.000$) $\to$ `0.957` (`0.030`) $\to$ `1.000` ($\ge 0.060$).

2. **Part I.B — Medicare Part D Convex-Kink Bunching ($R = 250, B = 100$, exact isoelastic DGP, `1.10 s`):**
   - Under $H_0$ ($\varepsilon_0 = 0$): **Multinomial** bootstrap achieves size `0.052–0.064` (coverage `0.920–0.940`), outperforming homoskedastic **Residual** bootstrap (size `0.068–0.076`, coverage `0.900–0.920`).
   - Under $H_1$ ($\varepsilon_0 = 0.08$, $\Delta z^* = 293.22$, analytic $b = 5.4352$): the Poly-7 + multiplicative-shift estimator converges cleanly to its asymptotic pseudo-truth **`b_pseudo = 4.3858`** ($\varepsilon = 0.0607$), with Multinomial `PCov95` = `0.908 -> 0.924 -> 0.940` (vs. Residual `0.868 -> 0.864 -> 0.900`). Coverage of the unadjusted structural truth collapses (`0.352 -> 0.004 -> 0.000`) because the horizontal upper-tail shift induces a `-1.05` (`-19%`) polynomial approximation bias.

3. **Part II — Worked 4-Panel Policy Replication (`0.29 s`):**
   - **Panel A (EFC & Mahoney-Weyl, $N = 25{,}000$, 50 firms, `$25` admin load):** 2SLS baseline $AC' = +0.2746$ (`SE 0.0074`, `perm_p = 0.0050`, `boot_se(DW) = 0.5687`, `F = 408,797.4`), $\Delta W = \$6.54$/cap, $s^* = \$123.52$. Adding firm clustering & covariates gives $AC' = +0.2250$ (`SE 0.0119`, $\Delta W = \$4.89$). Market power raises equilibrium price and welfare loss: $\theta = 0.25 \implies p^{\text{ic}} = \$773.15, \Delta W^{\text{ic}} = \$11.55$; monopoly $\theta = 1.00 \implies p^{\text{ic}} = \$857.00, \Delta W^{\text{ic}} = \$21.70$.
   - **Panel B (EFRSC 2013, PPO vs. HDHP):** `SMH share = 0.054`, `SMH welfare loss = $34.78`/cap; linear coinsurance analog verifies exact `2.0x` insurer behavioral cost jump (`$238.00` vs. `$119.00` private MH surplus).
   - **Panel C (Part D Bunching & Notch, $N = 50{,}000, B = 500$):** Robust across $q \in \{5, 7, 9\}$ (`b = 4.1658, 4.0569, 3.9420`; `mass_err = 0.00e0`); EFS dynamic bridge scales $\hat{\varepsilon}_{\text{dyn}}$ from `0.0563` ($\beta_{\text{disc}} = 0$) to `0.1024` (`1.00`); Kleven-Waseem notch recovers $a^* = 0.179$ (true `0.150`), $b_{\text{raw}} = 2.553$, $b_{\text{adj}} = 3.109$, $\hat{\varepsilon}_{\text{RF}} = 0.0138$, $\hat{\varepsilon}_{\text{struct}} = 0.0414$.
   - **Panel D (ACA Transfers & Equilibrium, $N = 4{,}000$, 2 catastrophic claims $> \$1\text{M}$):** Exact zero-sum residuals (`RA = -1.28e-9`, `HCRP = -4.37e-11`); $R^2_{\text{pay}}$ jumps `0.0210 -> 0.2384`; CPM `0.1747 -> 0.4740`; Layton selection-incentive reduction **`91.8%`**; multi-plan equilibrium converges in `(161, 136)` iterations with `$22.56` PMPM consumer surplus gain.

### Embedding the Generated LaTeX Tables

`examples/phd_replication.rs` writes three standalone `booktabs` + `threeparttable` LaTeX environments (`tab:mc_finite_sample`, `tab:efc_policy`, `tab:structural_partd_aca`) to stdout:

```bash
cargo run --release --example phd_replication | sed -n '/% --- Table 1:/,$p' > tables.tex
```

Include `\usepackage{booktabs,threeparttable}` in your manuscript preamble and `\input{tables.tex}` directly in the empirical appendix or main paper.
