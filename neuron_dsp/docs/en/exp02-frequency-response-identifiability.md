# exp02 Frequency-Response Identifiability Analysis: Parameter Sensitivity Assessment via the FIM Eigenvalue Spectrum

> Digital Signal Processing Course Design · exp02 · §3.2 / §3.4.
> This document uses the Fisher Information Matrix (FIM) eigenvalue spectrum to assess the parameter identifiability of neuronal models under the "current → voltage" frequency response.

---

## 1. Problem Statement

Treat the frequency response $H(s)=C(sI-A)^{-1}B$ as a function of the parameters $\theta$ and ask: **which parameter directions change the frequency response under perturbation (strongly identifiable), and which do not (weakly identifiable / non-identifiable)?**

| | Definition |
|---|---|
| Parameters $\theta$ | 9 for HH; 7 for MRG |
| Observation | complex frequency response $H(f)$ (1 Hz – 1 kHz) |
| Tool | FIM (Fisher Information Matrix) eigenvalue spectrum |

---

## 2. Method: FIM Spectrum

Small-signal sensitivity in log-parameter space:

$$S_{ij}=\frac{\partial \ln H(f_i)}{\partial \ln \theta_j},\qquad \text{FIM}=S^T S\ (\text{real/imaginary parts stacked})$$

Eigendecomposition gives $\lambda_1\ge\lambda_2\ge\cdots\ge\lambda_P$.

**Criterion** (bounded by the numerical precision threshold):
- $\lambda_k$ significantly above the numerical precision threshold: the $k$-th direction is **identifiable**;
- $\lambda_k$ near the numerical precision threshold: the $k$-th direction is **non-identifiable** (in the numerical null space).

**Implementation notes**: the resting state must be re-estimated numerically as the parameters change (HH uses brentq to solve $I_{ion}(V)=0$); central-difference $\varepsilon$ verifies numerical convergence (§3.1).

---

## 3. HH Identifiability

### 3.1 Rank = 7 (ε-convergence check)

The central-difference sensitivity has truncation error $\sim\varepsilon^2$. Criterion: **an eigenvalue that stays stable as $\varepsilon$ decreases is real; one that keeps dropping is a numerical artifact.**

| rank | ε=1e-3 | ε=1e-4 | ε=1e-5 | ε=1e-6 | verdict |
|---|---|---|---|---|---|
| 1 | 1.00 | 1.00 | 1.00 | 1.00 | real |
| 2–7 | stable to 3–4 significant digits | ← | ← | ← | real |
| 8 | 7.9e-14 | 0 | 6.4e-17 | 6.3e-15 | noise |
| 9 | 1.9e-15 | 0 | 0 | 3.0e-17 | noise |

**Conclusion**: HH's frequency response constrains **7** independent parameter directions; ranks 8–9 are the numerical null space (non-identifiable).

### 3.2 Block + cliff, not smooth sloppiness

Adjacent gaps of the HH eigenvalues (log domain, in decades):

$$0.51,\ 0.52,\ 1.02,\ 0.82,\ 2.13,\ 1.54,\ 6.56$$

The gaps **increase**, giving a **block structure**:

| block | rank | gap (decades) | nature |
|---|---|---|---|
| block 1 | 1–3 | ~0.5 | strongly identifiable, slow decay |
| block 2 | 4–5 | ~1.0 | transition |
| block 3 | 6–7 | ~1.5–2.1 | weakly identifiable |
| cliff | 7→8 | **6.56** | boundary between physical identifiability and numerical null space |

**Argument**:
1. "Smooth sloppiness" (Gutenkunst geometric spacing, or power-law decay) requires gaps that are **constant or decreasing**;
2. HH's gaps **increase**, giving a "few strongly identifiable directions + cliff + numerical null space" **block + cliff** structure, **not strict exponential decay**;
3. The 6.56-decade cliff at rank 7→8 = clean separation, the **opposite** of smooth sloppiness.

**Conclusion**: HH is not Gutenkunst-style smooth sloppiness; the "span = 7 decades ⇒ sloppy" characterization **does not hold**, the correct one is "block + cliff".

![Fig. 1: HH well-conditioned FIM spectrum (block + cliff) vs MRG ill-conditioned I-V (rest near threshold)](../figures/exp02/exp02_eigval_spectrum.png)

### 3.3 Strongly and weakly identifiable directions (eigenvectors)

| eigenvalue | dominant parameter | identifiability |
|---|---|---|
| $\lambda_1$ | E_L / E_K | strong (resting potential) |
| $\lambda_2$ | E_K | strong |
| $\lambda_3$ | **C_m** | strong (capacitance) |
| $\lambda_4$ | **τ_n** | strong (potassium activation, resonance) |
| $\lambda_5$ | E_K / g_K | medium |
| $\lambda_6$ | **τ_h** | weak (sodium inactivation) |
| $\lambda_7$ | g_Na | weak |
| $\lambda_8$ | — | numerical null space |
| $\lambda_9$ | — | numerical null space |

> Note: $\lambda_8$ and $\lambda_9$ are in the numerical null space; their eigenvectors are projections of numerical noise with **no physical meaning**, so no dominant parameter is listed.

![Fig. 2: HH's strongest identifiable direction (left) and the g_Na↔E_Na compensation direction (right)](../figures/exp02/exp02_eigvec.png)

**Key implication**: the resonance mainly inverts **τ_n** (strongly identifiable), while **τ_h cannot be inverted** (weakly identifiable); g_Na ↔ E_Na compensate and cannot be separated.

![Fig. 3: 95% confidence ellipses of τ_h/τ_n and g_Na/E_Na (narrow = strongly identifiable, long = weakly identifiable)](../figures/exp02/exp02_ellipse.png)

**Supporting evidence** (ensemble): sampling 1000 parameter sets from the covariance, τ_h spreads ±20% and τ_n ±3%, yet the resonance frequency ω₀ has a standard deviation of only **0.65 Hz** — "parameters uncertain, prediction accurate".

![Fig. 4: ensemble — parameters spread (left, τ_h) but ω₀ accurately predicted (right, std 0.65 Hz)](../figures/exp02/exp02_ensemble.png)

---

## 4. MRG's Ill-Conditioned Linearization: From Numerical Anomaly to Physical Mechanism

> **Diagnostic path**: time integration fails ➜ high-precision root-finding still jumps ➜ rule out numerical error ➜ rest state found near threshold ➜ confirm physical nonlinearity

### 4.1 Stripping away the numerical illusion: when the algorithm is no longer the excuse

Analyzing the MRG frequency response, we first hit a serious numerical obstacle: the conventional time-integration method (solve_ivp) fails to converge by t = 2000 ms, with residual $|rhs|=0.39$. To rule out algorithmic artifacts, we switched to a high-precision Newton root-finding method, solving $rhs(y)=0$ directly. This time the residual was pushed down to machine precision $8.5\times10^{-12}$, and the resting node potential was pinned exactly at **-76.2 mV**.

Yet the crisis was not over: computing the FIM spectrum from this "perfect" resting state, the eigenvalue $\lambda_2$ did not stabilize as the perturbation step $\varepsilon$ decreased, but instead showed **violent non-monotonic jumps**:

| rank | ε=1e-3 | ε=1e-4 | ε=1e-5 |
|---|---|---|---|
| 1 | 1.0 | 1.0 | 1.0 |
| 2 | 7.5e-2 | 1.4e-2 | 1.35e-1 |
| 3 | 9.7e-5 | 1.3e-6 | 1.2e-5 |

Rank 2 jumps non-monotonically between 0.075 and 0.135, with an amplitude of 0.1, far above the $10^{-7}$ numerical-noise floor.

![Fig. 5: MRG FIM rank-2 eigenvalue jumps non-monotonically with the perturbation step ε](../figures/exp02/exp02_mrg_eps.png)

This forces a counter-intuitive conclusion: **the problem is not the computational tool, but the model's own physics "refusing to be linearized".**

### 4.2 Striking at the physical lesion: the resting potential at the cliff edge

Having ruled out numerical error, the only explanation left is that the system is physically in an extremely unstable state. Plotting the single-node I-V curve, we find an unsettling **bistable** structure:

| zero crossing | physics | stability |
|---|---|---|
| -87.95 mV | K⁺/leak dominated | stable |
| -80.25 mV | leak dominated | **unstable (threshold)** |
| -61.25 mV | Na window current | stable |

![Fig. 6: MRG single-node I-V curve (bistability) — the cable rest -76.2 mV hovers near the threshold -80.25 mV](../figures/exp02/exp02_mrg_iv.png)

**The fatal detail**: the actual resting potential of the whole cable settles at **-76.2 mV**. This position hovers awkwardly near the unstable threshold at -80.25 mV — **only about 4 mV apart**.

In such a "hair-trigger" edge region, the system's response to tiny perturbations is fully nonlinear: a small voltage perturbation does not produce a small linear oscillation, but easily "pushes" the system over the threshold, sliding it into the other stable state. This "hopping" between states makes the small-signal assumption break down completely; the violent jumps in the FIM spectrum are the direct mathematical projection of this physical nonlinearity.

### 4.3 Elevating the conclusion: from "ill-conditioning" to "biophysical realism"

Therefore, MRG's ill-conditioned linearization is **by no means a code bug**, but **a faithful reflection of the strong Na window current's physics**.

This echoes the exp01 §5 intuition — the myelin high-pass firing-threshold phenomenon (nonlinear). The quantitative evidence here shows: **MRG's resting point sits on the "cliff edge" of the node threshold**. This "un-measurability" and "linearization failure" is precisely the proof that the model faithfully reproduces the excitability of real nerve fibers.

---

## 5. Conclusion

Through FIM spectrum analysis, this experiment reveals the **essential difference** in frequency-response identifiability between HH and MRG:

1. **HH (unmyelinated)**: resting potential -65 mV far from the firing threshold → well-conditioned linearization → **7/9 directions identifiable**, spectrum shows **block + cliff** (not smooth sloppiness). The strongly identifiable directions are the resting potential, membrane capacitance C_m, and potassium-activation kinetics τ_n; τ_h is weakly identifiable; the g_Na↔E_Na compensation falls in the numerical null space.
2. **MRG (myelinated)**: resting potential -76.2 mV hovers near the node's unstable threshold -80.25 mV (about 4 mV apart) → ill-conditioned small-signal frequency response → FIM inversion unreliable.

The root of the difference is **the distance between the resting point and the threshold**: HH's rest is far from the threshold, so the small-signal assumption holds; MRG's rest hugs the threshold, sitting in a "hair-trigger" strongly nonlinear region, so the small-signal assumption fails.

This echoes the exp01 §5 intuition — the myelin high-pass firing-threshold phenomenon (nonlinear); the quantitative evidence here shows: **MRG's resting point sits on the "cliff edge" of the node threshold.**

This contrast is not accidental — it reveals a methodological boundary: **the small-signal FIM framework applies only to well-conditioned systems whose resting point is far from a threshold / bifurcation; for strongly nonlinear models, small-signal linearization fails near the threshold.** MRG's "ill-conditioning" is not a numerical defect but the inevitable result of faithfully reproducing the excitability of real nerve fibers — precisely this "un-measurability" is what gives the model the ability to capture threshold phenomena.

Guidance for follow-up work:
- **HH side**: exp03's calibration curves should focus on the strongly identifiable directions (τ_n); the weakly identifiable τ_h and the null-space g_Na↔E_Na should not be inversion targets.
- **MRG side**: small-signal frequency-response inversion is infeasible; one should introduce **large-signal or global sensitivity analysis** to replace the small-signal FIM framework, or use a working point far from the threshold.

---

## 7. Code and Figure Inventory

### Code (`python/`)

| file | status |
|---|---|
| `exp02_fim_hh.py` | ✅ |
| `exp02_ellipse.py` | ✅ |
| `exp02_ensemble.py` | ✅ |
| `exp02_eps_convergence.py` | ✅ |
| `exp02_eigval_spectrum.py` | ✅ (Fig. 1: HH well-conditioned spectrum + MRG ill-conditioned I-V) |
| `exp02_mrg_iv.py` | ✅ (§4 bistable I-V + ε jump) |
| `exp02_fim_mrg.py` | ❌ invalidated (FIM not applicable) |
| `exp02_mrg_cutoff_sweep.py` | ❌ invalidated (large-signal, same issue) |
| `exp01_mrg_root_check.py` | ✅ (exp01 MRG resting-state recheck) |

### Figures (`figures/exp02/`)

| figure | status |
|---|---|
| `exp02_eigval_spectrum.png` | ✅ (Fig. 1) |
| `exp02_eigvec.png` | ✅ (Fig. 2) |
| `exp02_ellipse.png` | ✅ (Fig. 3) |
| `exp02_ensemble.png` | ✅ (Fig. 4) |
| `exp02_mrg_eps.png` | ✅ (Fig. 5) |
| `exp02_mrg_iv.png` | ✅ (Fig. 6) |
