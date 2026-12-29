# Mathematical Specification — `einavsel-rs`

**Health Insurance Selection, Moral Hazard, Nonlinear Budget-Set Bunching & ACA Risk-Adjustment Transfers in Pure Base Rust**

---

## 0. Scope, Notation & Numerical Contract

### 0.1 Core Estimation & Simulation Modules

`einavsel-rs` implements four tightly coupled frameworks from empirical health economics and public finance in zero-dependency standard Rust (`std` only, `#![forbid(unsafe_code)]`, IEEE-754 binary64 `f64`):

1. **Einav, Finkelstein & Cullen (2010, QJE)** — Reduced-form and IV/2SLS estimation of insurance demand $D(p)$, average cost $AC(p)$, and marginal cost $MC(p)$; adverse vs. advantageous selection diagnostics; competitive, socially efficient, and imperfectly competitive (Mahoney & Weyl 2017) equilibria; exact deadweight welfare loss $\Delta W$; optimal per-enrollee subsidy/tax $s^*$; stacked influence-function delta-method and parallel bootstrap standard errors.
2. **Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, AER)** — Structural selection-on-moral-hazard model with quadratic utilization utility over exact piecewise-linear nonlinear insurance contracts (deductibles, coinsurance, stop-losses, and 4-arm Medicare Part D schedules), CARA risk aversion, bivariate latent heterogeneity $(\lambda_i, \omega_i)$, exact Gauss-Hermite quadrature MLE/SMLE, and counterfactual decomposition separating selection on risk level ($\lambda$) from selection on moral hazard ($\omega$).
3. **Saez (2010, AEJ:EP), Chetty et al. (2011, QJE), Kleven (2016, Annu. Rev. Econ.) & Einav, Finkelstein & Schrimpf (2015, QJE)** — Polynomial counterfactual bunching estimator for convex kinks (Medicare Part D Initial Coverage Limit / donut hole), non-convex kinks (deductibles, catastrophic thresholds), and discrete notches; exact closed-form and iterative integration-constraint equivalence; static and dynamic spending elasticities; parallel deterministic residual and multinomial bootstrap standard errors with exact degrees-of-freedom adjustments.
4. **ACA Risk-Adjustment & Risk-Corridor Zero-Sum Transfer Simulator** — Statutory CMS/HHS-HCC state-market risk-adjustment transfer formula (45 CFR § 153.320; Pope et al. 2014), High-Cost Risk Pool (HCRP) reinsurance overlay, ACA Section 1342 symmetric/prorated Risk Corridors (45 CFR § 153.500), Geruso & McGuire (2016) payment-system fit $R^2$ and decile predictive ratios, and multi-plan competitive premium equilibrium solver under risk adjustment.

### 0.2 Precision, Stability & Parallel Determinism

| Requirement | Specification |
|---|---|
| Scalar precision | IEEE-754 `f64` ($\epsilon_{\text{mach}} = 2^{-52} \approx 2.220446049250313 \times 10^{-16}$) |
| Parity tolerance target | $\max\!\big(|\hat{\theta} - \theta_{\text{ref}}|,\; |\hat{\theta} - \theta_{\text{ref}}| / \max(1, |\theta_{\text{ref}}|)\big) \le 10^{-9}$ on EFC $\Delta W$, $p^{\text{eq}}$, $p^{\text{eff}}$, $s^*$, bunching $\hat{b}$, and bootstrap $\widehat{\mathrm{SE}}(\hat{b})$ |
| Linear solves | Householder QR (tall OLS/2SLS systems, avoiding normal-equation condition squaring $\kappa^2$), LU with partial pivoting (square systems), Cholesky $LL^\top$ (SPD covariance/Hessian matrices) |
| Summation & moments | Neumaier compensated summation for long accumulations; Welford single-pass variance/covariance |
| Log-space stability | Log-sum-exp shift $\ln \sum_k e^{x_k} = m + \ln \sum_k e^{x_k - m}$ ($m = \max_k x_k$) in logit choice and CARA certainty equivalents |
| Parallelism | `std::thread::scope` with independent per-replicate SplitMix64-keyed Xoshiro256\*\* PRNG streams $\implies$ bit-for-bit identical results across 1 vs. $T$ threads |
| Library error safety | Zero `unwrap()` / `expect()` / `panic!()` in `einavsel-core`; every fallible path returns `Result<T, EinavselError>` |

---

## 1. Einav, Finkelstein & Cullen (2010, QJE): Demand, Cost Curves, Welfare Loss & Optimal Subsidy

### 1.1 Economic Environment & Core Identities

Consider a population of measure $N$ choosing between a more generous insurance contract $H$ at incremental relative price $p = p_H - p_L \in \mathbb{R}$ and a baseline contract $L$ (which may be uninsurance or a lower-tier plan). Each individual $i$ is indexed by type $\zeta_i$ with:
- Willingness to pay $v_i = v(\zeta_i)$ for contract $H$ over $L$,
- Expected incremental insurer cost $c_i = c(\zeta_i) = \mathbb{E}[c_H(m_H(\zeta_i)) - c_L(m_L(\zeta_i))]$ when covered by $H$ instead of $L$.

Individual $i$ purchases $H$ if and only if $v_i \ge p$. Let $F_v(\cdot)$ be the population CDF of $v_i$ with density $f_v(\cdot)$ where differentiable.

1. **Demand curve** (enrollment share $q \in [0, 1]$):
   $$D(p) = \Pr(v_i \ge p) = 1 - F_v(p), \qquad D'(p) = -f_v(p) < 0$$
   Aggregate enrollment is $Q_{\text{agg}}(p) = N \cdot D(p)$, and inverse demand is $P(q) = D^{-1}(q)$ for $q \in (0, 1)$.

2. **Average cost curve** of enrollees at price $p$:
   $$AC(p) = \mathbb{E}[c_i \mid v_i \ge p] = \frac{1}{D(p)} \int_p^{\infty} \mathbb{E}[c_i \mid v_i = \tilde{p}] \, f_v(\tilde{p}) \, d\tilde{p}$$

3. **Total expected insurer cost per capita**:
   $$TC(p) = D(p) \cdot AC(p)$$

4. **Marginal cost curve** (Einav, Finkelstein & Cullen 2010, Eq. 3):
   Differentiating $TC(p)$ with respect to $p$ gives $TC'(p) = D'(p) AC(p) + D(p) AC'(p)$. By the chain rule:
   $$MC(p) = \frac{\partial TC}{\partial D} = \frac{TC'(p)}{D'(p)} = AC(p) + \frac{D(p)}{D'(p)} AC'(p) = \mathbb{E}[c_i \mid v_i = p]$$
   In quantity space $q = D(p)$, equivalently:
   $$MC(q) = \frac{d}{dq}\big[q \cdot AC(P(q))\big] = AC(P(q)) + q \cdot AC'(P(q)) P'(q)$$

5. **Selection Regime Classification**:
   Because $D'(p) < 0$ and $D(p) > 0$ on the interior:
   - **Adverse selection**: $AC'(p) > 0 \iff MC(p) < AC(p) \iff \frac{d}{dq} MC(q) < 0$ (marginal enrollees drawn in by lower prices are lower-cost than inframarginal enrollees; $\mathrm{Cov}(v_i, c_i) > 0$).
   - **Advantageous selection**: $AC'(p) < 0 \iff MC(p) > AC(p) \iff \frac{d}{dq} MC(q) > 0$ (marginal enrollees are higher-cost than inframarginal enrollees; $\mathrm{Cov}(v_i, c_i) < 0$).
   - **No selection**: $AC'(p) = 0 \iff MC(p) = AC(p)$ everywhere.

### 1.2 Functional-Form Specifications & Estimation (OLS and 2SLS/IV)

Given individual observations $\{(y_i, c_i, p_i, \mathbf{x}_i, \mathbf{z}_i)\}_{i=1}^N$ with plan purchase indicator $y_i \in \{0, 1\}$, price $p_i$, optional demeaned covariates $\mathbf{x}_i \in \mathbb{R}^K$ ($\frac{1}{N}\sum_i \mathbf{x}_i = \mathbf{0}$), optional excluded instruments $\mathbf{z}_i \in \mathbb{R}^L$ ($L \ge 1$), and observed insurer cost $c_i$ on the enrolled sample $\mathcal{I}_1 = \{i : y_i = 1\}$ of size $N_1 = |\mathcal{I}_1|$:

#### Specification A: Linear Demand and Linear Average Cost (EFC 2010 Benchmark)

- **Demand equation** (all $N$ observations):
  $$y_i = \alpha_D + \beta_D p_i + \mathbf{x}_i^\top \boldsymbol{\gamma}_D + \epsilon_{D,i}, \qquad \beta_D < 0$$
  Evaluated at sample covariate means ($\bar{\mathbf{x}} = \mathbf{0}$):
  $$D(p) = \alpha_D + \beta_D p, \qquad D'(p) = \beta_D$$
  Support boundaries where $D(p) \in [0, 1]$:
  $$p_{\text{full}} = \frac{1 - \alpha_D}{\beta_D}, \qquad p_{\text{choke}} = -\frac{\alpha_D}{\beta_D} \qquad (p_{\text{full}} < p_{\text{choke}} \text{ since } \beta_D < 0)$$

- **Average cost equation** (enrolled sample $\mathcal{I}_1$, size $N_1$):
  $$c_i = \alpha_C + \beta_C p_i + \mathbf{x}_i^\top \boldsymbol{\gamma}_C + \epsilon_{C,i}$$
  Evaluated at the overall population covariate mean (or enrolled mean when unadjusted; configurable via `CovariateCentering`):
  $$AC(p) = \alpha_C + \beta_C p, \qquad AC'(p) = \beta_C$$

- **Exact implied Marginal Cost**:
  $$MC(p) = (\alpha_C + \beta_C p) + \frac{\alpha_D + \beta_D p}{\beta_D} \beta_C = \left(\alpha_C + \frac{\alpha_D \beta_C}{\beta_D}\right) + 2\beta_C p$$
  In quantity space $q \in [0, 1]$ ($p = (q - \alpha_D)/\beta_D$):
  $$P(q) = \frac{q - \alpha_D}{\beta_D}, \qquad AC(q) = \left(\alpha_C - \frac{\alpha_D \beta_C}{\beta_D}\right) + \frac{\beta_C}{\beta_D} q, \qquad MC(q) = \left(\alpha_C - \frac{\alpha_D \beta_C}{\beta_D}\right) + \frac{2\beta_C}{\beta_D} q$$

#### Specification B: Flexible Nonlinear Specifications (EFC 2010 Robustness)

To relax linearity while preserving exact $MC(p)$ identities, `einavsel-core` supports:
1. **Log-linear (exponential) AC with Linear or Logit/Probit Demand**:
   - Logit demand: $D(p) = \Lambda(\alpha_D + \beta_D p) = \frac{1}{1 + e^{-(\alpha_D + \beta_D p)}}$, $D'(p) = \beta_D D(p)(1 - D(p))$,
     so $\frac{D(p)}{D'(p)} = \frac{1}{\beta_D (1 - D(p))}$.
   - Probit demand: $D(p) = \Phi(\alpha_D + \beta_D p)$, $D'(p) = \beta_D \phi(\alpha_D + \beta_D p)$.
   - Exponential AC: $AC(p) = \exp(\alpha_C + \beta_C p)$, $AC'(p) = \beta_C AC(p)$, yielding:
     $$MC(p) = AC(p) \left[1 + \beta_C \frac{D(p)}{D'(p)}\right]$$
2. **Polynomial Demand and Polynomial AC** of degrees $(d_D, d_C)$ (centered on $\bar{p}$ and scaled by $s_p$ for QR conditioning):
   $$D(p) = \sum_{r=0}^{d_D} \theta_{D,r} \left(\frac{p - \bar{p}}{s_p}\right)^r, \qquad AC(p) = \sum_{r=0}^{d_C} \theta_{C,r} \left(\frac{p - \bar{p}}{s_p}\right)^r$$
   with analytic derivatives $D'(p), AC'(p)$ plugged directly into $MC(p) = AC(p) + \frac{D(p)}{D'(p)} AC'(p)$.

#### Exact OLS and 2SLS/IV Linear Algebra

Let $W \in \mathbb{R}^{n \times k}$ be the structural design matrix $[1, p, X]$ (with $k = 2 + K$) and $Z \in \mathbb{R}^{n \times \ell}$ be the instrument matrix $[1, Z_{\text{excl}}, X]$ ($\ell = 1 + L + K \ge k$).
- **OLS** ($\hat{\theta} = \arg\min_\theta \|y - W\theta\|_2^2$):
  Compute thin Householder QR factorization $W = Q R$ ($Q \in \mathbb{R}^{n \times k}$, $R \in \mathbb{R}^{k \times k}$ upper triangular). Solve $R \hat{\theta} = Q^\top y$ by back-substitution.
- **2SLS / IV**:
  1. Compute thin Householder QR of the instrument matrix $Z = Q_Z R_Z$ ($Q_Z \in \mathbb{R}^{n \times \ell}$).
  2. Project structural regressors onto $\mathrm{col}(Z)$: $\widehat{W} = Q_Z (Q_Z^\top W) \in \mathbb{R}^{n \times k}$ (never forming $(Z^\top Z)^{-1}$ explicitly).
  3. Compute thin Householder QR of $\widehat{W} = Q_{\widehat{W}} R_{\widehat{W}}$ and solve $R_{\widehat{W}} \hat{\theta}_{2\text{SLS}} = Q_{\widehat{W}}^\top y$.
  4. Structural residuals MUST use unprojected regressors: $\hat{e} = y - W \hat{\theta}_{2\text{SLS}}$.
  5. First-stage diagnostics: partial $F$-statistic for excluded instruments on $p$ ($F_{\text{1st}} = \frac{(\mathrm{RSS}_r - \mathrm{RSS}_u)/L}{\mathrm{RSS}_u / (n - \ell)}$; heteroskedasticity-robust Kleibergen-Paap / Montiel-Olea-Pflueger $F_{\text{eff}}$ reported alongside).

### 1.3 Equilibria, Deadweight Loss & Optimal Subsidy

#### Competitive Zero-Profit Equilibrium $(p^{\text{eq}}, Q^{\text{eq}})$

Under perfect competition with zero loading (or fixed administrative load $\ell_{\text{adm}} \ge 0$ added to $AC(p)$), equilibrium satisfies $p^{\text{eq}} = AC(p^{\text{eq}}) + \ell_{\text{adm}}$ on the interior $p^{\text{eq}} \in (p_{\text{full}}, p_{\text{choke}})$.
- **Linear closed form** ($\ell_{\text{adm}}$ absorbed into $\alpha_C$):
  - If $\beta_C < 1$, candidate interior price is $p^* = \frac{\alpha_C}{1 - \beta_C}$, $q^* = \alpha_D + \beta_D p^*$.
  - **Corner checks** (all three regimes handled explicitly):
    1. If $q^* \in (0, 1)$ and $\beta_C < 1$: interior competitive equilibrium $(p^{\text{eq}}, Q^{\text{eq}}) = (p^*, q^*)$.
    2. If $AC(p_{\text{full}}) \le p_{\text{full}}$ (everyone's WTP exceeds the pooled population average cost $\bar{c} = AC(p_{\text{full}})$): full-coverage corner equilibrium $Q^{\text{eq}} = 1$, $p^{\text{eq}} = AC(p_{\text{full}})$ (lowest sustainable price clearing full market; WTP of marginal enrollee is $p_{\text{full}}$).
    3. If $AC(p) > p$ for all $p \in [p_{\text{full}}, p_{\text{choke}})$ (including death-spiral instability $\beta_C \ge 1$ when $AC(p_{\text{choke}}) > p_{\text{choke}}$): complete unravelling corner equilibrium $Q^{\text{eq}} = 0$, $p^{\text{eq}} = p_{\text{choke}}$.
- **Nonlinear root finding**:
  Solve $g_{\text{eq}}(p) = p - AC(p) = 0$ on $[p_{\text{full}}, p_{\text{choke}}]$ via bracketed Brent's method (tolerance $10^{-13}$). If multiple crossings exist (possible under non-monotone $AC(p)$), bracket all sign changes on a dense grid ($G = 512$) and select the stable crossing with $g_{\text{eq}}'(p^{\text{eq}}) = 1 - AC'(p^{\text{eq}}) > 0$ (or report all equilibria).

#### Socially Efficient Allocation $(p^{\text{eff}}, Q^{\text{eff}})$

Social welfare as a function of price $p$ (per capita) is:
$$W(p) = \int_p^{p_{\text{choke}}} \big(\tilde{p} - MC(\tilde{p})\big)\big(-D'(\tilde{p})\big)\,d\tilde{p} = \int_0^{D(p)} \big(P(q) - MC(q)\big)\,dq$$
First-order condition $\frac{dW}{dp} = (p - MC(p)) D'(p) = 0$ yields $p^{\text{eff}} = MC(p^{\text{eff}})$ on the interior, with second-order condition $\frac{d^2 W}{dp^2}\big|_{p^{\text{eff}}} = (1 - MC'(p^{\text{eff}})) D'(p^{\text{eff}}) < 0 \iff MC'(p^{\text{eff}}) < 1$.
- **Linear closed form**:
  - $MC'(p) = 2\beta_C$. Provided $1 - 2\beta_C > 0$, interior candidate is:
    $$p_{\text{cand}}^{\text{eff}} = \frac{\alpha_C + \alpha_D \beta_C / \beta_D}{1 - 2\beta_C}, \qquad q_{\text{cand}}^{\text{eff}} = \alpha_D + \beta_D p_{\text{cand}}^{\text{eff}}$$
  - Corner checks:
    1. If $q_{\text{cand}}^{\text{eff}} \ge 1$ (or $p_{\text{full}} \ge MC(p_{\text{full}})$ when $1 - 2\beta_C > 0$): efficient full coverage $Q^{\text{eff}} = 1$, $p^{\text{eff}} = p_{\text{full}}$.
    2. If $q_{\text{cand}}^{\text{eff}} \le 0$ (or $p_{\text{choke}} \le MC(p_{\text{choke}})$): efficient zero coverage $Q^{\text{eff}} = 0$, $p^{\text{eff}} = p_{\text{choke}}$.
    3. If $1 - 2\beta_C \le 0$ (convex welfare over $q$, i.e., $MC$ steeper than demand): optimal allocation is a corner — compare $W(Q = 1)$ vs. $W(Q = 0) = 0$ directly!
- **Nonlinear optimization**:
  Maximize $W(p)$ via Brent root-finding on $p - MC(p) = 0$ across all interior stationary points plus boundary comparison at $Q \in \{0, 1\}$.

#### Exact Deadweight Welfare Loss $\Delta W$

Per-capita deadweight loss of competitive selection relative to the first-best allocation is:
$$\Delta W = W(p^{\text{eff}}) - W(p^{\text{eq}}) = \int_{Q^{\text{eq}}}^{Q^{\text{eff}}} \big(P(q) - MC(q)\big)\,dq = \int_{p^{\text{eff}}}^{p^{\text{eq}}} \big(p - MC(p)\big)\big(-D'(p)\big)\,dp \ge 0$$
- **Exact Linear Formula (both interior triangle and corner trapezoid)**:
  Because $P(q) - MC(q)$ is affine in $q$, the trapezoidal rule is **exact**:
  $$\Delta W_{\text{linear}} = \frac{1}{2} \left(Q^{\text{eff}} - Q^{\text{eq}}\right) \Big[\big(P(Q^{\text{eq}}) - MC(Q^{\text{eq}})\big) + \big(P(Q^{\text{eff}}) - MC(Q^{\text{eff}})\big)\Big]$$
  When both $Q^{\text{eq}}$ and $Q^{\text{eff}}$ are interior ($P(Q^{\text{eff}}) = MC(Q^{\text{eff}})$), this reduces to the classic EFC (2010) welfare triangle:
  $$\Delta W_{\text{triangle}} = \frac{1}{2} \left(Q^{\text{eff}} - Q^{\text{eq}}\right) \left(p^{\text{eq}} - MC(p^{\text{eq}})\right) = -\frac{\beta_D}{2} \left(p^{\text{eq}} - p^{\text{eff}}\right) \left(p^{\text{eq}} - MC(p^{\text{eq}})\right)$$
  Note that $\Delta W \ge 0$ under both adverse selection ($Q^{\text{eff}} > Q^{\text{eq}}$, $p^{\text{eq}} > MC(p^{\text{eq}})$) and advantageous selection ($Q^{\text{eff}} < Q^{\text{eq}}$, $p^{\text{eq}} < MC(p^{\text{eq}})$).
- **Nonlinear Integration**:
  Adaptive 15-point Gauss-Kronrod quadrature (G7-K15) on $[p^{\text{eff}}, p^{\text{eq}}]$ to absolute/relative tolerance $10^{-13}$.

#### Optimal Subsidy / Tax $s^*$ and Imperfect Competition (Mahoney & Weyl 2017)

1. **Competitive Market Optimal Subsidy**:
   With a per-enrollee subsidy $s$ (tax if $s < 0$), insurers break even at $p(s) = AC(p(s)) - s$. Implementing consumer price $p^{\text{eff}}$ requires:
   $$s^* = AC(p^{\text{eff}}) - p^{\text{eff}}$$
   For an interior $p^{\text{eff}} = MC(p^{\text{eff}})$, $s^* = AC(p^{\text{eff}}) - MC(p^{\text{eff}})$, which is strictly positive under adverse selection (subsidy) and strictly negative under advantageous selection (tax).
   If a marginal cost of public funds $\lambda_{\text{MCPF}} > 0$ is specified, the second-best subsidy maximizes $W(p(s)) - \lambda_{\text{MCPF}} \cdot s \cdot D(p(s))$ via 1D Brent maximization.

2. **Imperfect Competition (Mahoney & Weyl 2017, REStat Eq. 5)**:
   With market conduct parameter $\theta_{\text{comp}} \in [0, 1]$ ($\theta_{\text{comp}} = 0$ perfect competition, $\theta_{\text{comp}} = 1$ monopoly, $\theta_{\text{comp}} = 1/M$ symmetric Cournot/differentiated oligopoly), equilibrium pricing with subsidy $s$ satisfies:
   $$p^{\text{ic}} + s = (1 - \theta_{\text{comp}}) AC(p^{\text{ic}}) + \theta_{\text{comp}} \left[MC(p^{\text{ic}}) - \frac{D(p^{\text{ic}})}{D'(p^{\text{ic}})}\right]$$
   Notice that this interpolates continuously between competitive EFC selection ($\theta_{\text{comp}} = 0 \implies p + s = AC(p)$) and monopoly ($\theta_{\text{comp}} = 1 \implies p + s - MC(p) = -D(p)/D'(p)$). Under adverse selection, market power (raising $p$) and adverse selection reinforce under-insurance, whereas under advantageous selection, market power can partially offset over-insurance! Implementing $p^{\text{eff}}$ under conduct $\theta_{\text{comp}} \in [0, 1]$ requires $s^*_{\text{ic}}(\theta_{\text{comp}}) = (1 - \theta_{\text{comp}}) AC(p^{\text{eff}}) + \theta_{\text{comp}}\big[MC(p^{\text{eff}}) - D(p^{\text{eff}})/D'(p^{\text{eff}})\big] - p^{\text{eff}}$.

### 1.4 Stacked Joint Covariance, Delta-Method SEs & Parallel Bootstrap

Let $\hat{\boldsymbol{\theta}} = (\hat{\alpha}_D, \hat{\beta}_D, \hat{\boldsymbol{\gamma}}_D^\top, \hat{\alpha}_C, \hat{\beta}_C, \hat{\boldsymbol{\gamma}}_C^\top)^\top \in \mathbb{R}^{k_D + k_C}$. Because the enrolled sample $\mathcal{I}_1$ is a subset of the full sample $\{1, \dots, N\}$, $\hat{\boldsymbol{\theta}}_D$ and $\hat{\boldsymbol{\theta}}_C$ are correlated. We compute the joint heteroskedasticity-robust (or cluster-robust) sandwich covariance via stacked influence functions:
$$\hat{\psi}_i = \begin{pmatrix} \sqrt{c_D}\, \widehat{w}_{D,i} \hat{e}_{D,i} \\ y_i \sqrt{c_C}\, \widehat{w}_{C,i} \hat{e}_{C,i} \end{pmatrix}, \qquad \widehat{\mathbf{V}}_{\hat{\theta}} = \begin{pmatrix} (\widehat{W}_D^\top \widehat{W}_D)^{-1} & 0 \\ 0 & (\widehat{W}_C^\top \widehat{W}_C)^{-1} \end{pmatrix} \left(\sum_{i=1}^N \hat{\psi}_i \hat{\psi}_i^\top\right) \begin{pmatrix} (\widehat{W}_D^\top \widehat{W}_D)^{-1} & 0 \\ 0 & (\widehat{W}_C^\top \widehat{W}_C)^{-1} \end{pmatrix}$$
with exact finite-sample HC1 degrees-of-freedom adjustments $c_D = \frac{N}{N - k_D}$, $c_C = \frac{N_1}{N_1 - k_C}$ (for clustered data with $G$ clusters, sum $\hat{\psi}_i$ within cluster $g$ first and apply $\frac{G}{G-1}\frac{N-1}{N-k}$).

For any scalar welfare/equilibrium functional $\phi(\boldsymbol{\theta}) \in \{p^{\text{eq}}, Q^{\text{eq}}, p^{\text{eff}}, Q^{\text{eff}}, \Delta W, s^*\}$, the delta-method variance is:
$$\widehat{\mathrm{Var}}_{\text{delta}}(\hat{\phi}) = \nabla_{\theta}\phi(\hat{\boldsymbol{\theta}})^\top \, \widehat{\mathbf{V}}_{\hat{\theta}} \, \nabla_{\theta}\phi(\hat{\boldsymbol{\theta}})$$
For the linear interior case, the exact analytic gradient with respect to $(\alpha_D, \beta_D, \alpha_C, \beta_C)$ is:
- $\nabla p^{\text{eq}} = \left(0,\; 0,\; \frac{1}{1-\beta_C},\; \frac{\alpha_C}{(1-\beta_C)^2}\right)^\top$
- $\nabla p^{\text{eff}} = \frac{1}{1 - 2\beta_C}\left(\frac{\beta_C}{\beta_D},\; -\frac{\alpha_D \beta_C}{\beta_D^2},\; 1,\; \frac{\alpha_D}{\beta_D} + 2 p^{\text{eff}}\right)^\top$
- For $\Delta W$ and nonlinear cases, we use exact chain rule where interior and central finite differences with step $h_k = \epsilon_{\text{mach}}^{1/3} \max(1, |\hat{\theta}_k|)$ where boundary/quadrature functionals apply, cross-checked against nonparametric individual/cluster bootstrap ($B$ replicates via `std::thread::scope`).

---

## 2. Einav, Finkelstein, Ryan, Schrimpf & Cullen (2013, AER): Selection on Moral Hazard

### 2.1 Structural Utility & Exact Piecewise-Linear Contract Optimization

Following EFRSC (2013, Section II), individual $i$ chooses among $J \ge 2$ insurance contracts $j \in \{1, \dots, J\}$ with annual premiums $p_j$ and continuous piecewise-linear out-of-pocket (OOP) cost functions $c_j : \mathbb{R}_{\ge 0} \to \mathbb{R}_{\ge 0}$.

#### Piecewise-Linear Contract Schedule

Plan $j$ is defined by $S_j \ge 1$ spending brackets with strictly increasing kink thresholds $0 = \tau_{j,0} < \tau_{j,1} < \dots < \tau_{j,S_j-1} < \tau_{j,S_j} = +\infty$ and marginal coinsurance rates $\alpha_{j,1}, \dots, \alpha_{j,S_j} \in [0, 1]$:
$$c_j(m) = c_j(\tau_{j,s-1}) + \alpha_{j,s}(m - \tau_{j,s-1}) \quad \text{for } m \in [\tau_{j,s-1}, \tau_{j,s}], \qquad c_j(0) = 0$$
Important special cases:
1. **Linear coinsurance plan** $(S=1)$: $\tau = (0, \infty)$, $\alpha = (\alpha_j)$.
2. **Standard commercial plan** $(D_j, \alpha_j, \bar{C}_j)$ with deductible $D_j \ge 0$, coinsurance $\alpha_j \in (0, 1]$, stop-loss OOP maximum $\bar{C}_j \ge D_j$:
   - Segment 1 (deductible): $[0, D_j]$, $\alpha = 1.0$.
   - Segment 2 (coinsurance): $[D_j, \tau_{\text{SL}}]$, $\alpha = \alpha_j$, where $\tau_{\text{SL}} = D_j + (\bar{C}_j - D_j)/\alpha_j$.
   - Segment 3 (stop-loss): $[\tau_{\text{SL}}, \infty)$, $\alpha = 0.0$, $c_j(m) = \bar{C}_j$.
3. **Medicare Part D 4-arm contract** $(D, ICL, CAT, \alpha_1, \alpha_2, \alpha_3)$:
   - $[0, D]$ at $\alpha = 1.0$, $[D, ICL]$ at $\alpha_1$, $[ICL, CAT]$ at $\alpha_2$ (donut hole), $[CAT, \infty)$ at $\alpha_3$ (catastrophic).

#### Ex-Post Optimal Utilization $m^*(j; \lambda, \omega)$

Conditional on realized health shock $\lambda \in \mathbb{R}$ and moral hazard parameter $\omega \ge 0$, ex-post money-metric utility from total medical spending $m \ge 0$ in plan $j$ is (EFRSC 2013, Eq. 1):
$$u_j(m; \lambda, \omega) = (m - \lambda) - \frac{1}{2\omega}(m - \lambda)^2 + \left(y_i - p_j - c_j(m)\right)$$
For $\omega = 0$, utility degenerates to zero moral hazard: $m^*(j; \lambda, 0) = \max(0, \lambda)$, with non-wealth payoff $-p_j - c_j(\max(0, \lambda))$.

For $\omega > 0$, because $c_j(m)$ can be **non-convex** (marginal coinsurance drops across a deductible or stop-loss) as well as **convex** (marginal coinsurance jumps across the Part D donut hole), local FOCs can admit multiple local optima. On each segment $s \in \{1, \dots, S_j\}$, the concave quadratic $(m - \lambda) - \frac{1}{2\omega}(m - \lambda)^2 - \alpha_{j,s} m$ is maximized on $[\tau_{j,s-1}, \tau_{j,s}]$ at the unique clamped point:
$$m_{j,s}^* = \min\!\Big(\tau_{j,s},\; \max\!\big(\tau_{j,s-1},\; \lambda + \omega(1 - \alpha_{j,s})\big)\Big)$$
The **exact global optimum** over $m \in [0, \infty)$ is guaranteed to lie in the finite candidate set $\{m_{j,1}^*, \dots, m_{j,S_j}^*\}$:
$$m^*(j; \lambda, \omega) = \arg\max_{m \in \{m_{j,1}^*, \dots, m_{j,S_j}^*\}} \left[(m - \lambda) - \frac{1}{2\omega}(m - \lambda)^2 - c_j(m)\right]$$
(ties broken in favor of smaller $m$, exact in $O(S_j)$ operations).

#### Closed-Form Linear Coinsurance Identity & Selection Decomposition

For a linear coinsurance contract ($\alpha_j$, $\lambda \ge 0$), $m^*(j; \lambda, \omega) = \lambda + \omega(1 - \alpha_j)$, insurer cost is $(1 - \alpha_j)[\lambda + \omega(1 - \alpha_j)]$, and realized utility (net of wealth $y_i$) simplifies identically to:
$$u_j^*(\lambda, \omega) = -p_j - \alpha_j \lambda + \frac{1}{2}\omega(1 - \alpha_j)^2$$
Thus for two linear plans $H$ ($\alpha_H < \alpha_L$) and $L$ with ex-ante uncertain $\lambda \sim (\mu_\lambda, \sigma_\lambda^2)$ under CARA risk aversion $\psi_i \ge 0$ (Gaussian approximation or exact log-sum-exp quadrature):
$$\Delta CE_i = CE_H - CE_L = \underbrace{(\alpha_L - \alpha_H)\mu_{\lambda,i}}_{\text{Actuarial risk transfer } (\lambda)} + \underbrace{\frac{1}{2}\omega_i\big[(1 - \alpha_H)^2 - (1 - \alpha_L)^2\big]}_{\text{Moral hazard surplus } (\omega)} + \underbrace{\frac{\psi_i}{2}(\alpha_L^2 - \alpha_H^2)\sigma_{\lambda,i}^2}_{\text{Risk protection } (\psi)} - (p_H - p_L)$$
This equation makes **selection on moral hazard** transparent: even controlling for baseline health risk $\mu_{\lambda,i}$, individuals with larger price sensitivity $\omega_i$ have higher willingness to pay for lower coinsurance AND generate higher incremental insurer cost $\omega_i[(1 - \alpha_H)^2 - (1 - \alpha_L)^2]$ (total behavioral cost jump $\omega_i[(1 - \alpha_H)^2 - (1 - \alpha_L)^2]$ exceeds their own private surplus $\frac{1}{2}\omega_i[(1 - \alpha_H)^2 - (1 - \alpha_L)^2]$ by a factor of $2$!).

For **general nonlinear contracts** with CARA risk aversion $\psi_i > 0$ and realized health shock distribution $F_\lambda(\cdot \mid \mu_{\lambda,i}, \sigma_{\epsilon,\lambda})$ (discrete zero-spending mass $p_0(\mu_{\lambda,i})$ plus positive lognormal $\ln \lambda \sim \mathcal{N}(\tilde{\mu}_{\lambda,i}, \sigma_{\epsilon,\lambda}^2)$, or shifted normal), exact expected utility is computed via $M_\lambda$-point Gauss-Hermite quadrature:
$$CE_j(\mu_{\lambda,i}, \omega_i, \psi_i) = -\frac{1}{\psi_i} \ln\left(\sum_{r=1}^{M_\lambda} w_r \exp\big(-\psi_i \, u_j^*(\lambda_r, \omega_i)\big)\right)$$
evaluated with log-sum-exp shift $m_{\max} = \max_r (-\psi_i u_j^*(\lambda_r, \omega_i))$:
$$CE_j = -\frac{1}{\psi_i}\left[m_{\max} + \ln\left(\sum_{r=1}^{M_\lambda} w_r \exp\big(-\psi_i u_j^*(\lambda_r, \omega_i) - m_{\max}\big)\right)\right]$$
As $\psi_i \to 0^+$ (specifically when $\psi_i \cdot \mathrm{range}(u_j^*) < 10^{-7}$), we evaluate the exact risk-neutral limit $\sum_r w_r u_j^*(\lambda_r, \omega_i)$ to eliminate $0/0$ cancellation.

### 2.2 Latent Heterogeneity Distribution & Structural Likelihood (MLE / SMLE)

Individual $i$ with observable covariates $\mathbf{x}_i \in \mathbb{R}^K$ has latent persistent parameters drawn from a bivariate lognormal distribution:
$$\begin{pmatrix} \ln \mu_{\lambda,i} \\ \ln \omega_i \end{pmatrix} = \begin{pmatrix} \mathbf{x}_i^\top \boldsymbol{\beta}_\lambda \\ \mathbf{x}_i^\top \boldsymbol{\beta}_\omega \end{pmatrix} + \begin{pmatrix} \eta_{\lambda,i} \\ \eta_{\omega,i} \end{pmatrix}, \qquad \begin{pmatrix} \eta_{\lambda,i} \\ \eta_{\omega,i} \end{pmatrix} \sim \mathcal{N}\!\left(\mathbf{0},\; \boldsymbol{\Sigma}\right), \qquad \boldsymbol{\Sigma} = \begin{pmatrix} \sigma_\lambda^2 & \rho_{\lambda\omega}\sigma_\lambda\sigma_\omega \\ \rho_{\lambda\omega}\sigma_\lambda\sigma_\omega & \sigma_\omega^2 \end{pmatrix}$$
Factoring $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ via lower-triangular Cholesky:
$$\mathbf{L} = \begin{pmatrix} \sigma_\lambda & 0 \\ \rho_{\lambda\omega}\sigma_\omega & \sigma_\omega\sqrt{1 - \rho_{\lambda\omega}^2} \end{pmatrix}$$
maps independent standard normal draws $\mathbf{z} = (z_1, z_2)^\top \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ to $(\eta_\lambda, \eta_\omega)^\top = \mathbf{L}\mathbf{z}$.

#### Choice Probability & Conditional Spending Likelihood

1. **Plan Choice Probability**: Adding an i.i.d. Type-I Extreme Value preference shock $\epsilon_{ij}$ with scale $\sigma_\epsilon > 0$ (and optional plan-specific fixed effects $\xi_j$ with $\xi_1 = 0$):
   $$\Pr(j_i = j \mid \mu_{\lambda,i}, \omega_i, \mathbf{x}_i) = \frac{\exp\!\big((CE_j(\mu_{\lambda,i}, \omega_i, \psi_i) + \xi_j)/\sigma_\epsilon\big)}{\sum_{k=1}^J \exp\!\big((CE_k(\mu_{\lambda,i}, \omega_i, \psi_i) + \xi_k)/\sigma_\epsilon\big)}$$
2. **Realized Spending Likelihood $f(m_i \mid j_i, \mu_{\lambda,i}, \omega_i)$**:
   - Let $F_\lambda(\cdot)$ and $f_\lambda(\cdot)$ denote the conditional CDF and PDF of realized health shock $\lambda_i$ given $\mu_{\lambda,i}$ (with optional mass point $p_0 \in [0, 1)$ at $\lambda = 0$).
   - **Zero spending ($m_i = 0$)**: Exact probability mass $P(m^* = 0 \mid j_i, \mu_\lambda, \omega) = F_\lambda(\lambda_0^*(j_i, \omega))$, where $\lambda_0^*$ is the supremum $\lambda$ for which $m^*(j_i; \lambda, \omega) = 0$.
   - **Positive interior spending** ($m_i \in (\tau_{j,s-1}, \tau_{j,s})$): Invert $m_i = \lambda + \omega(1 - \alpha_{j,s}) \implies \lambda = m_i - \omega(1 - \alpha_{j,s})$ with unit Jacobian $|\partial \lambda/\partial m| = 1$, verified to be globally optimal ($m^*(j_i; \lambda, \omega) = m_i$, ensuring non-convex jump gaps carry exact zero likelihood or measurement-error smoothing $\sigma_m$ if configured).
   - **Convex kink bunching point** ($m_i = \tau_{j,s}$ with $\alpha_{j,s+1} > \alpha_{j,s}$): Exact probability mass:
     $$\Pr(m^* = \tau_{j,s} \mid j_i, \mu_\lambda, \omega) = F_\lambda\!\big(\tau_{j,s} - \omega(1 - \alpha_{j,s+1})\big) - F_\lambda\!\big(\tau_{j,s} - \omega(1 - \alpha_{j,s})\big)$$
3. **Marginal Log-Likelihood via Tensor-Product Gauss-Hermite Quadrature**:
   With $M$-point physicist's Gauss-Hermite nodes/weights $\{(t_a, \tilde{w}_a)\}_{a=1}^M$ (transformed to standard normal nodes $z_a = \sqrt{2}\, t_a$ and probabilities $w_a = \tilde{w}_a / \sqrt{\pi}$):
   $$\ell_i(\boldsymbol{\Theta}) = \ln \sum_{a=1}^{M} \sum_{b=1}^{M} w_a w_b \, \Pr\!\big(j_i \mid \mu_{\lambda}(z_a, z_b), \omega(z_a, z_b)\big) \cdot f\!\big(m_i \mid j_i, \mu_{\lambda}(z_a, z_b), \omega(z_a, z_b)\big)$$
   evaluated stably in log-space via log-sum-exp! Total log-likelihood is $\mathcal{L}(\boldsymbol{\Theta}) = \sum_{i=1}^N \ell_i(\boldsymbol{\Theta})$, parallelized across enrollees via `std::thread::scope` with deterministic ordered Neumaier reduction.

#### Unconstrained Parameterization, Optimization & Asymptotic Variance

- Positive parameters ($\sigma_\lambda, \sigma_\omega, \sigma_{\epsilon,\lambda}, \psi, \sigma_\epsilon$) optimized on $\mathbb{R}$ via $\exp(\cdot)$; correlation $\rho_{\lambda\omega} \in (-1, 1)$ optimized via $\tanh(\cdot)$ (clamped to $|\rho| \le 0.9999$ for Cholesky stability).
- Maximized via BFGS with strong Wolfe line search (with optional L-BFGS and finite-difference damped Newton polish).
- Asymptotic covariance at $\hat{\boldsymbol{\Theta}}$:
  - Inverse Hessian: $\widehat{\mathbf{V}}_{\text{H}} = (-\widehat{\mathbf{H}})^{-1}$ where $\widehat{\mathbf{H}}_{uv} = \frac{\partial^2 \mathcal{L}}{\partial \Theta_u \partial \Theta_v}$ via 4-point central finite differences.
  - Outer product of scores (BHHH): $\widehat{\mathbf{J}} = \sum_{i=1}^N \hat{\mathbf{g}}_i \hat{\mathbf{g}}_i^\top$, $\hat{\mathbf{g}}_i = \nabla_{\Theta} \ell_i(\hat{\boldsymbol{\Theta}})$.
  - Huber-White robust sandwich covariance: $\widehat{\mathbf{V}}_{\text{sand}} = (-\widehat{\mathbf{H}})^{-1} \widehat{\mathbf{J}} (-\widehat{\mathbf{H}})^{-1}$ (mapped back to structural parameters via exact transformation Jacobian $\mathbf{D}_\tau$).

### 2.3 Structural Counterfactual Welfare Decomposition

Using the estimated parameters $\hat{\boldsymbol{\Theta}}$, `einavsel-core` computes four exact counterfactual regimes over a fixed deterministic population/quadrature grid:
1. **Baseline Full Model**: $(\hat{\mu}_\lambda, \hat{\sigma}_\lambda, \hat{\mu}_\omega, \hat{\sigma}_\omega, \hat{\rho}_{\lambda\omega}, \hat{\psi})$.
2. **No Selection on Moral Hazard** (homogeneous moral hazard): set $\omega_i \equiv \bar{\omega} = \mathbb{E}[\omega_i] = \exp(\mu_\omega + \frac{1}{2}\sigma_\omega^2)$ (so $\sigma_\omega = 0, \rho_{\lambda\omega} = 0$) while preserving mean aggregate moral hazard.
3. **Zero Correlation Channel**: set $\rho_{\lambda\omega} = 0$ while keeping $\hat{\sigma}_\omega > 0$ (separates variance of $\omega_i$ from covariance $\mathrm{Cov}(\lambda_i, \omega_i)$).
4. **Zero Moral Hazard Benchmark**: set $\omega_i \equiv 0$ (isolates pure adverse selection on health risk $\lambda_i$).

For each regime, compute:
- Enrollment shares $s_j$, average insurer costs $AC_j$, competitive equilibrium premiums $P_j^{\text{eq}}$ (solving $P_j = AC_j(\mathbf{P})$),
- Mean total medical spending $\mathbb{E}[m]$, mean consumer certainty equivalent $\mathbb{E}[CE]$, total social welfare $\mathbb{E}[W] = \mathbb{E}[CE] + \sum_j s_j (P_j - AC_j)$,
- **Selection-on-moral-hazard share**:
  $$\text{Share}_{\text{SMH}} = \frac{\Delta AC_{\text{full}} - \Delta AC_{\text{homog }\omega}}{\Delta AC_{\text{full}}}, \qquad \Delta AC = AC_H - AC_L$$
  and the analogous welfare-loss decomposition $\Delta W_{\text{SMH}} / \Delta W_{\text{total}}$.

---

## 3. Saez (2010), Kleven (2016) & Einav, Finkelstein & Schrimpf (2015, QJE): Nonlinear Budget-Set Bunching Estimator

### 3.1 Budget-Set Kinks in Health Insurance (Medicare Part D & Deductibles)

Consider an enrollee facing a piecewise-linear spending budget constraint with a kink at threshold $z^* > 0$, where the marginal out-of-pocket price changes discontinuously from $p_1$ below $z^*$ to $p_2$ above $z^*$:
- **Convex kink ($p_2 > p_1$)**: e.g., Medicare Part D **Initial Coverage Limit (ICL / Donut Hole)** where coinsurance jumps from $p_1 = 0.25$ to $p_2 = 1.00$ (pre-ACA EFS 2015 baseline; configurable for post-ACA gap rates). Under smooth baseline heterogeneity in spending $z_0 \sim h_0(z)$, individuals with counterfactual spending $z_0 \in [z^*, z^* + \Delta z^*]$ bunch at $z^*$, producing excess mass $B = \int_{z^*}^{z^* + \Delta z^*} h_0(z)\,dz \approx h_0(z^*) \Delta z^*$.
- **Non-convex kink ($p_2 < p_1$)**: e.g., health plan **deductible** ($p_1 = 1.00 \to p_2 = 0.20$) or Part D **catastrophic threshold** ($p_1 = 1.00 \to p_2 = 0.05$). Induces a jump across $z^*$ and a dip/hole in density around $z^*$ (negative excess mass $\hat{b} < 0$).

### 3.2 Histogram Binning & Conditioned Polynomial Regression

Given individual annual spending $\{m_i\}_{i=1}^N$ (or pre-aggregated bin counts $\{C_j\}_{j=1}^J$), kink threshold $z^*$, bin width $\delta > 0$, estimation window $[z_{\min}, z_{\max}]$, excluded manipulation window $[z_L, z_U]$ with $z_{\min} < z_L \le z^* \le z_U < z_{\max}$, and polynomial degree $q \ge 1$:

1. **Bin construction**:
   Construct $J$ equal-width bins indexed by integer offset $d_j = j - j^* \in \{-J_-, \dots, 0, \dots, J_+\}$ with bin centers $z_j = z^* + d_j \delta$ and half-open intervals $[z_j - \delta/2, z_j + \delta/2)$ (kink bin $j^*$ is centered directly on $z^*$, or optionally left-edge aligned $[z^*, z^* + \delta)$ via `BinAlignment`).
   Let $\mathcal{E} = \{j : z_L \le z_j \le z_U\}$ be the $J_{\text{ex}} = |\mathcal{E}|$ excluded bins, and $\mathcal{I} = \{1, \dots, J\} \setminus \mathcal{E}$ be the $J_{\text{in}} = J - J_{\text{ex}}$ included bins, split into lower $\mathcal{I}_- = \{j < j_L\}$ and upper $\mathcal{I}_+ = \{j > j_U\}$. Require $J_{\text{in}} > q + 1$, $|\mathcal{I}_-| \ge 1$, $|\mathcal{I}_+| \ge 1$.

2. **Standardized Polynomial Basis (Conditioning Guard)**:
   To prevent catastrophic Vandermonde ill-conditioning when $z^* \sim 10^3\text{--}10^4$ and $q \in [5, 9]$, normalize relative bin coordinates to $[-1, 1]$:
   $$u_j = \frac{z_j - z^*}{S_z}, \qquad S_z = \max\big(|z_{\max} - z^*|,\; |z^* - z_{\min}|\big)$$
   Design matrix $\mathbf{X} \in \mathbb{R}^{J \times (q+1)}$ has entries $X_{j,r} = u_j^r$ for $r = 0, \dots, q$.

3. **Counterfactual Regression & FWL Equivalence**:
   The Chetty et al. (2011) / Kleven (2016, Eq. 5) regression is:
   $$C_j = \sum_{r=0}^{q} \beta_r u_j^r + \sum_{k \in \mathcal{E}} \gamma_k \mathbf{1}[j = k] + \nu_j, \qquad j = 1, \dots, J$$
   **Theorem (Exact Frisch-Waugh-Lovell Reduction)**: Because the $J_{\text{ex}}$ indicator columns span the coordinate subspace of $\mathcal{E}$ completely, the OLS estimate $\hat{\boldsymbol{\beta}}^{(0)} \in \mathbb{R}^{q+1}$ from the full $J \times (q + 1 + J_{\text{ex}})$ regression is **algebraically identical** to the OLS estimate obtained by regressing $\mathbf{C}_{\mathcal{I}}$ on $\mathbf{X}_{\mathcal{I}} \in \mathbb{R}^{J_{\text{in}} \times (q+1)}$ alone:
   $$\hat{\boldsymbol{\beta}}^{(0)} = \arg\min_{\boldsymbol{\beta} \in \mathbb{R}^{q+1}} \left\|\mathbf{C}_{\mathcal{I}} - \mathbf{X}_{\mathcal{I}} \boldsymbol{\beta}\right\|_2^2$$
   solved via thin Householder QR $\mathbf{X}_{\mathcal{I}} = \mathbf{Q}_{\mathcal{I}} \mathbf{R}_{\mathcal{I}}$, with excluded dummies $\hat{\gamma}_k = C_k - \mathbf{x}_k^\top \hat{\boldsymbol{\beta}}^{(0)}$ and residuals $\hat{\nu}_j = C_j - \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}^{(0)}$ for $j \in \mathcal{I}$ ($\hat{\nu}_k \equiv 0$ for $k \in \mathcal{E}$).
   The unshifted counterfactual counts are $\hat{C}_j^{(0)} = \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}^{(0)}$ for all $j = 1, \dots, J$, and unshifted excess mass is $\hat{B}^{(0)} = \sum_{j \in \mathcal{E}} (C_j - \hat{C}_j^{(0)})$.

### 3.3 Exact Integration Constraint (Mass Conservation)

Because bunchers in $\mathcal{E}$ originate from the distribution strictly above $z_U$, the unshifted counterfactual $\hat{C}_j^{(0)}$ under-predicts total mass above $z_U$, violating $\sum_{j=1}^J \hat{C}_j = \sum_{j=1}^J C_j$.

#### Multiplicative Upper Shift (Chetty et al. 2011 / Kleven 2016)

Define $S_{\text{high}} = \sum_{j \in \mathcal{I}_+} C_j > 0$, $S_{\text{ex}} = \sum_{j \in \mathcal{E}} C_j$, and vector $\mathbf{y}_{\text{high}} \in \mathbb{R}^{J_{\text{in}}}$ with entries $C_j$ for $j \in \mathcal{I}_+$ and $0$ for $j \in \mathcal{I}_-$.

- **Iterative Formulation**: Initialize $\hat{B}^{(0)}$, and for $t = 0, 1, 2, \dots$:
  1. Shift upper observed counts: $\mathbf{y}_{\mathcal{I}}^{(t+1)} = \mathbf{C}_{\mathcal{I}} + \frac{\hat{B}^{(t)}}{S_{\text{high}}} \mathbf{y}_{\text{high}}$.
  2. Refit $\hat{\boldsymbol{\beta}}^{(t+1)} = \mathbf{R}_{\mathcal{I}}^{-1} \mathbf{Q}_{\mathcal{I}}^\top \mathbf{y}_{\mathcal{I}}^{(t+1)}$ and $\hat{C}_j^{(t+1)} = \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}^{(t+1)}$.
  3. Update $\hat{B}^{(t+1)} = \sum_{j \in \mathcal{E}} (C_j - \hat{C}_j^{(t+1)})$ until $|\hat{B}^{(t+1)} - \hat{B}^{(t)}| \le 10^{-12} \max(1, |\hat{B}^{(t)}|)$.

- **Exact Closed-Form Fixed-Point Theorem**:
  Because $\hat{\boldsymbol{\beta}}(\phi) = \hat{\boldsymbol{\beta}}^{(0)} + \phi \hat{\boldsymbol{\beta}}_{\text{high}}$ is affine in the shift ratio $\phi = \hat{B} / S_{\text{high}}$, where $\hat{\boldsymbol{\beta}}_{\text{high}} = \mathbf{R}_{\mathcal{I}}^{-1} \mathbf{Q}_{\mathcal{I}}^\top \mathbf{y}_{\text{high}}$, let:
  $$\kappa = \sum_{j \in \mathcal{E}} \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}_{\text{high}}$$
  Then $\hat{B}(\phi) = \hat{B}^{(0)} - \phi \kappa$, and the fixed-point condition $\phi S_{\text{high}} = \hat{B}(\phi)$ has the **unique exact closed-form solution** (provided $S_{\text{high}} + \kappa \neq 0$):
  $$\phi^* = \frac{\hat{B}^{(0)}}{S_{\text{high}} + \kappa}, \qquad \hat{B}^* = \frac{S_{\text{high}}}{S_{\text{high}} + \kappa} \hat{B}^{(0)}, \qquad \hat{\boldsymbol{\beta}}^* = \hat{\boldsymbol{\beta}}^{(0)} + \phi^* \hat{\boldsymbol{\beta}}_{\text{high}}, \qquad \hat{C}_j^* = \mathbf{x}_j^\top \hat{\boldsymbol{\beta}}^*$$
  **Exact Mass Conservation Proof**: Since the intercept column $\mathbf{1} \in \mathrm{col}(\mathbf{X}_{\mathcal{I}})$, $\sum_{j \in \mathcal{I}} \hat{C}_j^* = \sum_{j \in \mathcal{I}} C_j + \phi^* S_{\text{high}} = (N_{\text{win}} - S_{\text{ex}}) + \hat{B}^*$. Adding $\sum_{j \in \mathcal{E}} \hat{C}_j^* = S_{\text{ex}} - \hat{B}^*$ yields:
  $$\sum_{j=1}^{J} \hat{C}_j^* = N_{\text{win}} = \sum_{j=1}^{J} C_j \quad \text{identically to machine precision } (< 10^{-13} N_{\text{win}}).$$
  Furthermore, during bootstrap, the QR factorization $(\mathbf{Q}_{\mathcal{I}}, \mathbf{R}_{\mathcal{I}})$ depends ONLY on bin geometry $\mathbf{X}_{\mathcal{I}}$ and is factored **once** in $O(J_{\text{in}} q^2)$, reducing each bootstrap replicate to two matrix-vector products in $O(J q)$ while agreeing with the iterative Chetty-Kleven algorithm to $< 10^{-14}$!

`einavsel-core` also supports `IntegrationConstraint::None` (unshifted polynomial counterfactual) and `IntegrationConstraint::AdditiveUpperShift` (uniform additive shift across $j \in \mathcal{I}_+$).

### 3.4 Normalized Excess Mass $\hat{b}$ & Spending Elasticities

1. **Normalized Excess Mass**:
   $$\hat{b} = \frac{\hat{B}^*}{\hat{h}_0}$$
   with configurable counterfactual height denominator $\hat{h}_0 > 0$:
   - `ExcludedWindowAverage` (Chetty et al. 2011 / Kleven 2016 default): $\hat{h}_0 = \frac{1}{J_{\text{ex}}} \sum_{j \in \mathcal{E}} \hat{C}_j^*$.
   - `KinkBin` (Saez 2010): $\hat{h}_0 = \hat{C}_{j^*}^*$.
   Implied marginal buncher spending response:
   $$\Delta \hat{z}^* = \hat{b} \cdot \delta$$

2. **Static Spending Elasticity** (for marginal OOP price change $p_1 \to p_2$, with $p_1 > 0, p_2 > 0, p_2 \neq p_1$):
   - **Exact isoelastic spending elasticity** (positive magnitude for normal downward-sloping demand $m(p) = m_0 p^{-\varepsilon}$):
     $$\hat{\varepsilon}_{\text{exact}} = \frac{\ln\!\big(1 + \Delta \hat{z}^* / z^*\big)}{\ln(p_2 / p_1)}$$
     (valid whenever $1 + \Delta \hat{z}^* / z^* > 0$; returns `Err(NumericalError)` if $\Delta \hat{z}^* \le -z^*$).
   - **Small-kink linear approximation** (Kleven 2016, Eq. 4):
     $$\hat{\varepsilon}_{\text{linear}} = \frac{\Delta \hat{z}^* / z^*}{(p_2 - p_1) / p_1}$$
   - **Tax-kink parameterization** ($t_1 \to t_2$): equivalent via $p_2 / p_1 \equiv (1 - t_1)/(1 - t_2)$.

3. **Medicare Part D Dynamic Shadow-Price Adjustment (Einav, Finkelstein & Schrimpf 2015, QJE)**:
   Because Medicare Part D resets annually, forward-looking enrollees with discount factor $\beta_{\text{disc}} \in [0, 1]$ respond to a convex combination of current spot coinsurance $p_s$ and expected end-of-year marginal coinsurance $\mathbb{E}[p_{\text{EOY}} \mid m_t]$:
   $$p^{\text{eff}}_k = (1 - \beta_{\text{disc}}) p_k^{\text{spot}} + \beta_{\text{disc}} p_k^{\text{EOY}}, \qquad k \in \{1, 2\}$$
   Evaluating $\hat{\varepsilon}$ at $(p^{\text{eff}}_1, p^{\text{eff}}_2)$ yields the EFS (2015) dynamic elasticity bridge (collapsing to static spot elasticity at $\beta_{\text{disc}} = 0$ and fully forward-looking end-of-year elasticity at $\beta_{\text{disc}} = 1$).

4. **Discrete Notch Extension (Kleven & Waseem 2013, QJE)**:
   When crossing $z^*$ triggers a discrete lump-sum jump $\Delta T > 0$ (or average-price notch), the dominated region $[z^*, z^* + \Delta z^D]$ yields exact upper-bound structural elasticity and friction attenuation share $a^* = \frac{\sum_{j \in \mathcal{D}} C_j}{\sum_{j \in \mathcal{D}} \hat{C}_j^*}$, adjusting $\hat{b}_{\text{adj}} = \hat{b} / (1 - a^*)$.

### 3.5 Bootstrap Standard Errors & Exact DOF Corrections

`einavsel-core` implements two parallel deterministic bootstrap procedures ($B$ replications, default $B = 500$, partitioned across worker threads via `std::thread::scope` with replicate-indexed SplitMix64/Xoshiro256\*\* PRNG streams):

1. **Parametric Residual Bootstrap** (Chetty et al. 2011 / Kleven 2016 standard):
   - Compute fitted residuals $\hat{\nu}_j = C_j - \hat{C}_j^{(0)}$ for $j \in \mathcal{I}$ ($J_{\text{in}}$ observations).
   - Degrees of freedom: $df = J_{\text{in}} - (q + 1)$.
   - Optional exact finite-sample DOF residual inflation (configurable `dof_adjust: bool`, default `true`):
     $$\tilde{\nu}_j = \sqrt{\frac{J_{\text{in}}}{df}} \left(\hat{\nu}_j - \bar{\nu}_{\mathcal{I}}\right)$$
     ensuring the empirical variance of resampled residuals equals the unbiased OLS residual variance $\hat{\sigma}_\nu^2 = \frac{1}{df}\sum_{j \in \mathcal{I}} \hat{\nu}_j^2$.
   - In replicate $r \in \{0, \dots, B-1\}$: draw $J$ residuals $\{\nu_j^{*(r)}\}_{j=1}^J$ uniformly with replacement from $\{\tilde{\nu}_k\}_{k \in \mathcal{I}}$; form synthetic counts:
     $$C_j^{*(r)} = \begin{cases} \max(0,\; \hat{C}_j^{(0)} + \nu_j^{*(r)}) & j \in \mathcal{I} \\ \max(0,\; C_j + \nu_j^{*(r)}) & j \in \mathcal{E} \end{cases}$$
     (Wait: note that clamping at $0$ is optional and only active when non-negativity is enforced; standard Chetty-Kleven allows raw $\hat{C}_j^{(0)} + \nu_j^{*(r)}$ to avoid positive truncation bias in sparse tail bins — we make `clamp_nonnegative: bool` explicit with `false` as the canonical Chetty-Kleven parity default!).
   - Re-estimate $(\hat{B}^{*(r)}, \hat{b}^{*(r)}, \hat{\varepsilon}^{*(r)})$ using the exact pre-factored QR and closed-form integration constraint.

2. **Nonparametric Multinomial Bin Bootstrap** (exact enrollee-level resampling):
   - Draw $(C_1^{*(r)}, \dots, C_J^{*(r)}) \sim \mathrm{Multinomial}(N_{\text{win}},\, \hat{\boldsymbol{\pi}})$ where $\hat{\pi}_j = C_j / N_{\text{win}}$, using exact conditional binomial sequential sampling (exact $O(J)$ per replicate, independent of $N = 100{,}000$!).

3. **Standard Errors & Confidence Intervals**:
   Across valid replicates $B_{\text{ok}}$ (with failure count explicitly reported):
   $$\widehat{\mathrm{SE}}(\hat{\theta}) = \sqrt{\frac{1}{B_{\text{ok}} - 1} \sum_{r=1}^{B_{\text{ok}}} \left(\hat{\theta}^{*(r)} - \bar{\theta}^*\right)^2}$$
   computed via Welford's algorithm, alongside exact percentile CI $[q_{\alpha/2}, q_{1-\alpha/2}]$ (linear interpolation, Hyndman-Fan Type 7) and normal-theory CI $\hat{\theta} \pm z_{1-\alpha/2} \widehat{\mathrm{SE}}(\hat{\theta})$, plus two-sided $t$-test / $z$-test $p$-value for $H_0 : b = 0$.

---

## 4. ACA Risk-Adjustment & Risk-Corridor Zero-Sum Transfer Simulator

### 4.1 CMS/HHS-HCC Risk-Adjustment Transfer Formula (45 CFR § 153.320)

Consider a state-market risk pool (Individual or Small Group) with $I \ge 2$ plans. Plan $i \in \{1, \dots, I\}$ has:
- Billable member months $M_i > 0$, market share $s_i = M_i / \sum_{k=1}^I M_k$ ($\sum_i s_i = 1$),
- Average monthly premium $P_i > 0$,
- Plan Liability Risk Score $PLRS_i > 0$,
- Actuarial Value $AV_i \in (0, 1]$ (Bronze $\approx 0.60$, Silver $\approx 0.70$, Gold $\approx 0.80$, Platinum $\approx 0.90$),
- Allowable Rating Factor $ARF_i > 0$ (3:1 ACA age-rating curve average across enrollees in plan $i$),
- Induced Demand Factor $IDF_i > 0$ (CMS statutory defaults: Bronze $1.00$, Silver $1.03$, Gold $1.08$, Platinum $1.15$),
- Geographic Cost Factor $GCF_i > 0$ (normalized around $1.00$ across rating areas).

Define the enrollment-weighted statewide average premium $\bar{P}_s = \sum_{k=1}^I s_k P_k$ and administrative-cost-adjusted premium base $\bar{P}_s^{\text{adj}} = \lambda_{\text{admin}} \bar{P}_s$ (CMS default $\lambda_{\text{admin}} = 0.86$ for 2018+ recognizing 14% fixed administrative cost; $\lambda_{\text{admin}} = 1.00$ for 2014–2017).

The exact **CMS/HHS per-member-per-month (PMPM) risk-adjustment transfer** is (Pope et al. 2014, Eq. 1):
$$T_i = \left[ \frac{PLRS_i \cdot IDF_i \cdot GCF_i}{\sum_{k=1}^{I} s_k \cdot PLRS_k \cdot IDF_k \cdot GCF_k} - \frac{AV_i \cdot ARF_i \cdot IDF_i \cdot GCF_i}{\sum_{k=1}^{I} s_k \cdot AV_k \cdot ARF_k \cdot IDF_k \cdot GCF_k} \right] \bar{P}_s^{\text{adj}}$$
Total plan transfer is $\mathcal{T}_i^{\text{RA}} = M_i \cdot T_i$ (positive = net receipt from pool; negative = net charge to pool).

**Theorem (Exact Zero-Sum Conservation)**:
$$\sum_{i=1}^{I} s_i T_i = \bar{P}_s^{\text{adj}} \left(1 - 1\right) = 0, \qquad \sum_{i=1}^{I} \mathcal{T}_i^{\text{RA}} = 0$$
In IEEE-754 arithmetic using Neumaier summation, we verify $\left|\sum_{i=1}^I \mathcal{T}_i^{\text{RA}}\right| \le 10^{-12} \sum_{i=1}^I M_i P_i$.

#### Enrollee-Level HHS-HCC PLRS Aggregation

Given $N$ enrollees with plan assignment $i(n)$, member months $m_n > 0$, demographic risk score $r_n^{\text{demo}} \ge 0$, hierarchical condition category (HCC) additive score $r_n^{\text{HCC}} \ge 0$, CSR induced-utilization multiplier $\phi_{\text{CSR}, n} \ge 1.0$, and ACA age rating factor $a_n \in [1.0, 3.0]$:
$$r_n = \phi_{\text{CSR}, n} \left(r_n^{\text{demo}} + r_n^{\text{HCC}}\right), \qquad PLRS_i = \frac{\sum_{n: i(n)=i} m_n r_n}{\sum_{n: i(n)=i} m_n}, \qquad ARF_i = \frac{\sum_{n: i(n)=i} m_n a_n}{\sum_{n: i(n)=i} m_n}$$

#### High-Cost Risk Pool (HCRP) Zero-Sum Reinsurance Overlay

With attachment point $A_{\text{HCRP}} > 0$ (CMS $\$1{,}000{,}000$) and coinsurance $\gamma_{\text{HCRP}} \in [0, 1]$ (CMS $0.60$):
$$R_i^{\text{HCRP}} = \sum_{n: i(n)=i} \gamma_{\text{HCRP}} \max\!\left(0,\; c_n^{\text{paid}} - A_{\text{HCRP}}\right), \qquad \tau_{\text{HCRP}} = \frac{\sum_{k=1}^I R_k^{\text{HCRP}}}{\sum_{k=1}^I M_k P_k}$$
$$H_i = R_i^{\text{HCRP}} - \tau_{\text{HCRP}} M_i P_i, \qquad \sum_{i=1}^I H_i = 0 \text{ identically.}$$

### 4.2 ACA Section 1342 Risk Corridors (45 CFR § 153.500)

For each plan $i$ with total earned premium $E_i = M_i P_i$, net risk-adjustment transfer $\mathcal{T}_i^{\text{RA}}$, net HCRP transfer $H_i$, allowable claims $C_i^{\text{allow}} \ge 0$, and allowable administrative cost ratio $a_i \in [0, \bar{a}]$ (statutory cap $\bar{a} = 0.20$):
1. **Target amount**:
   $$A_i^{\text{target}} = (1 - a_i) \left(E_i + \mathcal{T}_i^{\text{RA}} + H_i\right)$$
   (must satisfy $A_i^{\text{target}} > 0$).
2. **Allowable cost ratio**:
   $$R_i = \frac{C_i^{\text{allow}}}{A_i^{\text{target}}}$$
3. **Piecewise-linear statutory corridor transfer** with symmetric deadband $\delta_1 = 0.03$, outer threshold $\delta_2 = 0.08$, inner sharing rate $\eta_1 = 0.50$, and outer sharing rate $\eta_2 = 0.80$:
   $$\mathcal{T}_i^{\text{RC, stat}} = A_i^{\text{target}} \cdot \begin{cases}
   \eta_1(\delta_2 - \delta_1) + \eta_2 \big(R_i - (1 + \delta_2)\big), & R_i > 1 + \delta_2 \\
   \eta_1 \big(R_i - (1 + \delta_1)\big), & 1 + \delta_1 < R_i \le 1 + \delta_2 \\
   0, & 1 - \delta_1 \le R_i \le 1 + \delta_1 \\
   -\eta_1 \big((1 - \delta_1) - R_i\big), & 1 - \delta_2 \le R_i < 1 - \delta_1 \\
   -\Big[\eta_1(\delta_2 - \delta_1) + \eta_2 \big((1 - \delta_2) - R_i\big)\Big], & R_i < 1 - \delta_2
   \end{cases}$$
4. **Budget-Neutrality Proration Mode**:
   Let $P_{\text{in}} = \sum_{i : \mathcal{T}_i^{\text{RC, stat}} < 0} |\mathcal{T}_i^{\text{RC, stat}}|$ and $P_{\text{out}} = \sum_{i : \mathcal{T}_i^{\text{RC, stat}} > 0} \mathcal{T}_i^{\text{RC, stat}}$.
   - `Unconstrained`: $\mathcal{T}_i^{\text{RC}} = \mathcal{T}_i^{\text{RC, stat}}$ (net fiscal outlay $P_{\text{out}} - P_{\text{in}}$).
   - `BudgetNeutralProrated`: if $P_{\text{out}} > P_{\text{in}}$, payout proration factor $\kappa = P_{\text{in}} / P_{\text{out}} \in [0, 1]$ scales all positive receipts $\mathcal{T}_i^{\text{RC}} = \kappa \mathcal{T}_i^{\text{RC, stat}}$ so $\sum_i \mathcal{T}_i^{\text{RC}} = 0$ identically whenever the pool is in deficit!

### 4.3 Payment-System Fit Metrics & Risk-Adjusted Competitive Equilibrium

1. **Geruso & McGuire (2016) Payment-System Fit $R^2$**:
   For each enrollee $n$ in plan $i(n)$, let individual plan revenue be $\hat{R}_n = m_n \big(P_{i(n)}^{\text{age}}(a_n) + T_{i(n)}^{\text{ind}}(r_n, a_n)\big)$ where the individual implied transfer contribution is:
   $$T_{i}^{\text{ind}}(r_n, a_n) = \left[\frac{r_n \cdot IDF_i \cdot GCF_i}{\overline{PLRS \cdot IDF \cdot GCF}} - \frac{AV_i \cdot a_n \cdot IDF_i \cdot GCF_i}{\overline{AV \cdot ARF \cdot IDF \cdot GCF}}\right] \bar{P}_s^{\text{adj}}$$
   (which averages exactly to $T_i$ within each plan!). Then:
   $$R_{\text{pay}}^2 = 1 - \frac{\sum_{n=1}^N (c_n^{\text{plan}} - \hat{R}_n)^2}{\sum_{n=1}^N (c_n^{\text{plan}} - \bar{c}^{\text{plan}})^2}$$
   and **Decile Predictive Ratios** (partitioning enrollees into $D = 10$ deciles of predicted risk $r_n$):
   $$PR_d = \frac{\sum_{n \in d} \hat{R}_n}{\sum_{n \in d} c_n^{\text{plan}}}, \qquad d = 1, \dots, 10$$

2. **Multi-Plan Competitive Premium Equilibrium Solver**:
   Coupling enrollee multinomial-logit plan choice $s_{ni}(\mathbf{P})$ with plan-level cost pooling $AC_i(\mathbf{P})$ and risk-adjustment transfers $T_i(\mathbf{P})$, zero-profit equilibrium solves the $I$-dimensional fixed-point system:
   $$F_i(\mathbf{P}) = P_i - \frac{AC_i(\mathbf{P}) - T_i(\mathbf{P})}{1 - a_i} = 0, \qquad i = 1, \dots, I$$
   Solved via damped fixed-point iteration $\mathbf{P}^{(t+1)} = (1 - \eta)\mathbf{P}^{(t)} + \eta \, \Phi(\mathbf{P}^{(t)})$ with adaptive damping and Newton-Raphson polish until $\|\mathbf{F}(\mathbf{P}^*)\|_\infty \le 10^{-10}$, comparing equilibrium enrollment, average premiums, metal-tier unravelling, and consumer surplus with and without risk adjustment!

---

## 5. Numerical Primitives, Edge Cases & Algorithmic Complexity

### 5.1 Core Zero-Dependency Numerical Primitives

| Module | Algorithm | Precision / Guard | Complexity |
|---|---|---|---|
| `linalg.rs` | Householder QR factorization ($m \times n$, $m \ge n$) | Column scaling + explicit rank check $|R_{ii}| \le \epsilon_{\text{mach}} \max(m, n) \|R\|_\infty$ | $O(m n^2)$ time, $O(m n)$ space |
| `linalg.rs` | LU with partial pivoting | Exact singular pivot check $|U_{ii}| \le \text{tol}$ | $O(n^3)$ time, $O(n^2)$ space |
| `linalg.rs` | Cholesky $LL^\top$ | Strict positive-definite check $d_i > 0$ | $O(n^3 / 3)$ time, $O(n^2)$ space |
| `stats.rs` | Golub-Welsch Gauss-Hermite nodes/weights | Symmetric tridiagonal Jacobi/QL eigenvalue solver ($\beta_k = \sqrt{k/2}$) | $O(M^2)$ time, exact for deg $\le 2M-1$ |
| `stats.rs` | Normal CDF/PDF & Acklam inverse CDF | Max relative error $< 1.15 \times 10^{-9}$ (refined by 1 Halley step to $< 10^{-15}$) | $O(1)$ |
| `stats.rs` | Regularized incomplete beta $I_x(a, b)$ & gamma $P(a, x)$ | Lentz continued fraction + series expansion (Student-$t$, $F$, $\chi^2$ $p$-values) | $O(1)$ ($\le 200$ iter) |
| `optim.rs` | 1D Brent root-finder & Brent minimizer | Guaranteed bracketed superlinear convergence, tol $10^{-13}$ | $O(\log(1/\text{tol}))$ evals |
| `optim.rs` | BFGS with strong Wolfe line search | Curvature safeguard $s_k^\top y_k > 10^{-12}\|s_k\|\|y_k\|$, positive-definite $H_k$ reset | $O(p^2)$ per iter |
| `optim.rs` | Adaptive Gauss-Kronrod G7-K15 quadrature | Exact to degree 23 per panel, max depth 16 | $O(\text{panels} \cdot 15)$ |
| `rng.rs` | SplitMix64 + Xoshiro256\*\* + Box-Muller / Marsaglia | Deterministic stream keyed by `(seed, stream_id)` for `std::thread::scope` | $O(1)$ per draw |

### 5.2 Edge Cases Explicitly Handled

1. **EFC (2010)**:
   - Upward-sloping estimated demand ($\hat{\beta}_D \ge 0$): return `Err(EinavselError::InvalidModelState)` rather than silently computing negative welfare triangles.
   - Death spiral ($\hat{\beta}_C \ge 1$ or $AC(p) > p$ everywhere): report `EquilibriumRegime::Unravelled` ($Q^{\text{eq}} = 0$, $p^{\text{eq}} = p_{\text{choke}}$) and compute exact trapezoid deadweight loss against $Q^{\text{eff}}$.
   - Corner efficient coverage ($Q^{\text{eff}} \in \{0, 1\}$): use exact trapezoid formula, never the interior-only triangle approximation.
   - Zero enrollees ($N_1 = 0$) or full enrollment ($N_1 = N$): return `Err(EinavselError::InsufficientData)`.
   - Weak/collinear instruments in 2SLS: detect rank deficiency in $Q_Z$ or $\widehat{W}$ and return `Err(EinavselError::SingularMatrix)`.
2. **EFRSC (2013) Selection on Moral Hazard**:
   - $\omega = 0$ limit handled analytically without division by zero.
   - $\psi \to 0^+$ risk-neutral limit handled analytically without $0/0$ cancellation in $-\frac{1}{\psi}\ln \mathbb{E}[e^{-\psi u}]$.
   - Non-convex kinks (deductible, stop-loss) solved via global multi-segment maximization rather than local FOCs.
   - Extreme CARA exponents stabilized via log-sum-exp.
3. **Saez-Kleven Bunching**:
   - Insufficient included bins ($J_{\text{in}} \le q + 1$) or empty upper/lower tails ($S_{\text{high}} \le 0$): return `Err(EinavselError::InvalidParameter)`.
   - Zero or negative counterfactual height $\hat{h}_0 \le 0$ at kink (possible if polynomial overfits with high $q$): return `Err(EinavselError::NumericalError)` in main fit, and track/report failed bootstrap draws separately without poisoning Welford variance.
   - $1 + \Delta \hat{z}^* / z^* \le 0$ for extreme non-convex hole: return `None` / `Err` for log-elasticity while preserving exact $\hat{b}$ and linear elasticity.
   - Fixed-point singularity $S_{\text{high}} + \kappa \le 0$: detect explicitly and return `Err(EinavselError::ConvergenceFailure)`.
4. **ACA Risk Adjustment & Risk Corridors**:
   - Zero total member months or non-positive denominator $\sum s_k PLRS_k IDF_k GCF_k \le 0$: return `Err(EinavselError::InvalidParameter)`.
   - Single-plan pool ($I = 1$): exact zero transfer $T_1 = 0$.
   - Risk corridor with $P_{\text{out}} = 0$ (no plans in deficit) or $P_{\text{in}} = 0$ (no collections): proration factor $\kappa = 1.0$ if $P_{\text{out}} = 0$, $\kappa = 0.0$ if $P_{\text{out}} > 0$ and $P_{\text{in}} = 0$.

### 5.3 Overall Algorithmic Complexity

| Workflow | Time Complexity | Space Complexity |
|---|---|---|
| EFC OLS / 2SLS + Delta-Method SE | $O(N k^2 + N \ell^2)$ | $O(N(k + \ell))$ |
| EFC Bootstrap ($B$ reps, $T$ threads) | $O\big(\frac{B}{T} N k^2\big)$ | $O(N k + B)$ |
| EFRSC Structural MLE (per log-lik eval, $M^2$ GH nodes, $J$ plans, $S$ arms) | $O\big(\frac{N}{T} M^2 J S M_\lambda\big)$ | $O(N + M^2)$ |
| Bunching Fit + Exact Integration Constraint | $O(J_{\text{in}} q^2)$ | $O(J q)$ |
| Bunching Residual/Multinomial Bootstrap ($B$ reps, $T$ threads, cached QR) | $O\big(J_{\text{in}} q^2 + \frac{B}{T} J q\big)$ | $O(J q + B)$ |
| ACA Risk Adjustment + HCRP + Risk Corridors ($N$ enrollees, $I$ plans) | $O(N + I)$ | $O(N + I)$ |
| ACA Multi-Plan Equilibrium Fixed Point ($K_{\text{it}}$ iters) | $O\big(K_{\text{it}} (N I / T + I^3)\big)$ | $O(N + I^2)$ |

---

## 6. Empirical Fleet Data Provenance Mapping

Real public health datasets verified in `$REAL_DATA_DIR`:
- `aca_marketplace_puf_real.csv` (20,000 rows): CMS ACA Marketplace Service Area Public Use File (`BusinessYear`, `StateCode`, `IssuerId`, `ServiceAreaId`, `CoverEntireState`, `County`, `MarketCoverage`, `DentalOnlyPlan`) — used to extract real state-market issuer counts and plan structures for empirical ACA risk-pool calibration.
- `cms_hrrp_real.csv` (CMS Medicare Post-Acute Care & Hospice PUF): contains real beneficiary counts (`bene_dstnct_cnt`), total allowed/Medicare spending (`tot_alowd_amt`, `tot_mdcr_pymt_amt`), mean age (`bene_avg_age`), and mean CMS-HCC risk scores (`bene_avg_risk_scre`) — provides real empirical risk-score and cost distributions for EFC & ACA validation.
- `cms_medicaid_sdud_real.csv` (CMS Medicaid State Drug Utilization Data): contains real prescription volume (`prescriptions`) and reimbursement distributions (`total_amount_reimbursed`, `medicaid_amount_reimbursed`, `non_medicaid_amount_reimbursed`) — provides real prescription drug spending distributions for bunching/cost benchmarks alongside deterministic $N=5{,}000$ parity and $N=100{,}000$ Medicare Part D scale benchmarks.

---

## 7. Academic References

1. **Einav, L., Finkelstein, A., & Cullen, M. R. (2010).** "Estimating Welfare in Insurance Markets Using Variation in Prices." *The Quarterly Journal of Economics*, 125(3), 877–921.
2. **Einav, L., Finkelstein, A., Ryan, S. P., Schrimpf, P., & Cullen, M. R. (2013).** "Selection on Moral Hazard in Health Insurance." *American Economic Review*, 103(1), 178–219.
3. **Einav, L., Finkelstein, A., & Schrimpf, P. (2015).** "The Response of Drug Expenditure to Non-Linear Contract Design: Evidence from Medicare Part D." *The Quarterly Journal of Economics*, 130(2), 841–899.
4. **Kleven, H. J. (2016).** "Bunching." *Annual Review of Economics*, 8, 435–464.
5. **Saez, E. (2010).** "Do Taxpayers Bunch at Kink Points?" *American Economic Journal: Economic Policy*, 2(3), 180–212.
6. **Chetty, R., Friedman, J. N., Olsen, T., & Pistaferri, L. (2011).** "Adjustment Costs, Firm Responses, and Micro vs. Macro Labor Supply Elasticities: Evidence from Danish Tax Records." *The Quarterly Journal of Economics*, 126(2), 749–804.
7. **Kleven, H. J., & Waseem, M. (2013).** "Using Notches to Uncover Optimization Frictions and Structural Elasticities: Theory and Evidence from Pakistan." *The Quarterly Journal of Economics*, 128(2), 669–723.
8. **Pope, G. C., Bachofer, H., Pearlman, A., Kautter, J., Hunter, E., Miller, D., & Keenan, P. (2014).** "Risk Transfer Formula for Individual and Small Group Markets Under the Affordable Care Act." *Medicare & Medicaid Research Review*, 4(3), E1–E23.
9. **Geruso, M., & McGuire, T. G. (2016).** "Tradeoffs in the Design of Health Plan Payment Systems: Fit, Power and Balance." *Journal of Health Economics*, 47, 1–19.
10. **Mahoney, N., & Weyl, E. G. (2017).** "Imperfect Competition in Selection Markets." *The Review of Economics and Statistics*, 99(4), 637–651.
11. **Layton, T. J., Ellis, R. P., McGuire, T. G., & van Kleef, R. C. (2017).** "Measuring Efficiency of Health Plan Payment Systems in Managed Competition Health Insurance Markets." *Journal of Health Economics*, 56, 237–255.
12. **Golub, G. H., & Welsch, J. H. (1969).** "Calculation of Gauss Quadrature Rules." *Mathematics of Computation*, 23(106), 221–230.
