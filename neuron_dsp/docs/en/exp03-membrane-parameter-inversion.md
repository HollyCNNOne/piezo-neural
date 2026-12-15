# exp03 HH membrane parameter inversion: calibration curve

> DSP course design · exp03 · §3.5 (parameter inversion)
> Problem: given a "measured" HH frequency response, recover the membrane parameters.
> Conclusion: τ_n, C_m inversion error < 1% (only the directions exp02 proved identifiable); the 10× gap η=66 vs 6.6 = parameter coupling ~5× × scalar feature ~2×, joint inversion η=0.6.

---

## 1. Problem definition

exp01 did the "forward" system identification (what kind of filter H(s) is), exp02 did the "identifiability" analysis (which parameters can be inverted). exp03 is the "inverse" step: **given a "measured" frequency response H(f), recover the membrane parameters**.

| | Definition |
|---|---|
| Input | "Measured" frequency response H(f) (optionally noisy) |
| Output | Membrane-parameter estimates: τ_n, C_m |
| Constraint | **Invert only the directions exp02 proved identifiable** (τ_n, C_m), not τ_h (weak), g_Na↔E_Na (null space) |

**Why only τ_n and C_m**: exp02's FIM spectrum shows that only strongly identifiable directions (λ well above the numerical threshold) are worth inverting; weakly identifiable and null-space directions are noise-dominated — inverting them is meaningless.

---

## 2. Method: calibration-curve inversion

The "feature → parameter" inverse map, in three steps:

1. **Forward calibration**: linearize pointwise on a parameter grid $p_i$, extract the frequency-domain feature $f_i$, giving the forward map $f = F(p)$.
2. **Inversion**: given the "measured" feature $f_{meas}$, interpolate back on the calibration curve to get $p = F^{-1}(f_{meas})$.
3. **Validation**: hold-out (true value not on the grid) + noise robustness.

**Feature selection** (one feature per strongly identifiable parameter):

| Parameter | Frequency feature | Physical basis |
|---|---|---|
| τ_n | Resonance frequency ω₀ (peak of \|H(f)\|) | Resonance set by potassium activation kinetics |
| C_m | High-frequency magnitude \|H(f_high)\| | High-frequency capacitive region \|H\| ≈ 1/(2πf·C_m) |

Both features are **monotonic** in their parameter (τ_n ↑ → ω₀ ↓; C_m ↑ → \|H\| ↓), so the calibration curves are invertible and unambiguous.

---

## 3. Results

### 3.1 Calibration curves

![Fig. 1: calibration curves (ω₀ → τ_n; \|H\|(1 kHz) → C_m)](../../figures/exp03/exp03_calibration.png)

Both curves decrease monotonically, so inversion is unambiguous; red stars are the "measured" features, black squares the inverted points.

### 3.2 Hold-out validation

The true values lie off the calibration grid (τ_n=1.370, C_m=1.230), so inversion uses interpolation:

| Parameter | True | Inverted | Relative error |
|---|---|---|---|
| τ_n | 1.370 | 1.375 | **0.36%** |
| C_m | 1.230 | 1.230 | **0.04%** |

Both are far below the 5% threshold, **confirming exp02's prediction**: only strongly identifiable directions invert accurately.

### 3.3 Noise robustness

![Fig. 2: inversion error rises monotonically with noise level](../../figures/exp03/exp03_noise.png)

Inversion error rises **monotonically** with feature noise (0.1%–10%), with no step/jump or divergence — the inversion is numerically well-conditioned.

### 3.4 Calibration curve vs FIM lower bound (CRLB comparison)

Using exp02's FIM we compute the theoretical lower bound (CRLB = σ_data / √λ, σ_data = 1%) and compare it with the actual calibration-curve error. Noise is added uniformly on the raw H(f) (complex Gaussian, through the full chain H → noise → feature → inversion), 300 Monte-Carlo trials, reported as median + 95% quantile:

| Parameter | CRLB (lower bound) | Actual error (median) | 95% quantile | Efficiency η |
|---|---|---|---|---|
| τ_n | 0.35% | 22.9% | 37.0% | **66** |
| C_m | 0.11% | 0.71% | 2.0% | 6.6 |

![Fig. 3: calibration curve vs CRLB (efficiency η)](../../figures/exp03/exp03_crlb.png)

**η is far above 1, and τ_n is an order of magnitude worse than C_m (66 vs 6.6)**. Note this is **single-parameter inversion**: inverting τ_n via ω₀ fixes C_m at its nominal value (1.0), and inverting C_m via \|H\|(1 kHz) fixes τ_n at its nominal value (1.0). Hence the 22.9% contains both noise and a systematic bias from "the other parameter deviating from nominal". §3.6 separates the two quantitatively — **the dominant factor is parameter coupling (τ_n↔C_m), not noise, nor resonance peak width**.

### 3.5 Feature-extraction methods compared: an information-utilization ladder

On the same noisy H(f), six feature extractors invert τ_n:

| Method | Information used | τ_n error |
|---|---|---|
| A argmax | peak location, 1 scalar | 24.1% |
| B parabolic fit | local curvature at peak | 23.6% |
| C Gaussian fit | peak shape | 23.7% |
| D additive complex LSQ | magnitude+phase (additive noise) | 25.1% |
| **E log\|H\| LSQ** | **full magnitude curve** | **15.8%** |
| F complex lnH LSQ | magnitude+phase (log noise) | 26.7% |

![Fig. 4: feature-extraction methods compared (τ_n error vs CRLB)](../../figures/exp03/exp03_methods.png)

**Normalized feature slope** (|df/dp · p/f|, larger = more sensitive; central difference d=0.05 at the nominal point τ_n=1.0, C_m=1.0): ω₀(τ_n) = 0.435, \|H\|(C_m) = 0.968 — **C_m's feature sensitivity is 2.2× that of τ_n**.

**Two findings**:
1. The peak-finders (A/B/C) all sit at ~24% (nearly identical), so **the bottleneck is not the peak-finding algorithm** — switching to parabolic/Gaussian fitting does not help. §3.6 proves the bulk of this ~24% is a +24% systematic bias from parameter coupling, independent of the feature method.
2. F (complex lnH LSQ) is worst (26.7%), rooted in **log-transform noise reweighting**: complex Gaussian noise in low-\|H\| frequency bands (the valleys away from resonance) becomes a huge relative error after log, dominating the LSQ residual and drowning out the informative resonance region. E (log\|H\| LSQ) also uses log but the resonance region has large \|H\| and is less contaminated, so it still beats the peak-finders.

**2.2× slope vs 10× η gap**: the slope is a first-order sensitivity (how much the feature moves per parameter change) and explains only ~2× of the gap; the rest of the 10× comes from parameter coupling (~5×) and scalar-feature information loss (~2×) — see the quantitative decomposition in §3.6.

### 3.6 Error attribution: quantitative decomposition of η

§3.4's η differs by 10× (66 vs 6.6). This section decomposes it into two independently measurable factors, closing the loop on "why single-parameter inversion is hard".

**Step 1: feature measurement noise (not the driver)**

With parameters frozen at the true values (τ_n=1.37, C_m=1.23), adding only complex Gaussian noise (σ_data=1%, MC=300), we measure the relative precision of the two features:

| Feature | True | Std | Relative precision |
|---|---|---|---|
| ω₀ (resonance peak) | 52.45 Hz | 1.40 Hz | 2.67% |
| \|H\|(1 kHz) | 0.1261 | 0.0013 | 1.04% |

> Note: experiment A is measured at the true point (τ_n=1.37, C_m=1.23); ω₀=52.45 Hz already includes the effect of C_m deviating from nominal. §3.5's slope is computed at the nominal point (τ_n=1.0, C_m=1.0) — the two operating points differ.

![Fig. 5: feature measurement-noise distributions](../../figures/exp03/exp03_fnoise.png)

The two differ by only 2.6× (R_f=2.57), nowhere near the 10×. Moreover the ω₀ estimate is **essentially unbiased** (argmax mean deviates from truth by only 0.3%), so the intuition "wide peak → large peak-location noise" does not hold — peak-location noise is only 2.67%.

To directly test the "peak width → peak-location error" causal chain, we scan τ_n so FWHM varies ~1.45× (81–118 Hz), adding noise 300× per width and measuring σ_ω0/ω0 (Fig. 6): σ_ω0/ω0 barely moves with FWHM (α≈−0.3), whereas explaining the 10× gap via peak width would require α≈6 — peak width is not the driver, pointing to the parameter coupling of Step 2.

![Fig. 6: peak width vs peak-location error — falsifying "peak width is the driver"](../../figures/exp03/exp03_peakwidth.png)

**Step 2: clean inversion exposes parameter coupling (the driver)**

Turning off noise (zero noise) and inverting directly gives the **clean-inversion bias**:

| Parameter | Clean inversion | True | Bias |
|---|---|---|---|
| τ_n (via ω₀, C_m at nominal 1.0) | 1.700 | 1.370 | **+24.1%** |
| C_m (via \|H\|, τ_n at nominal 1.37) | 1.232 | 1.230 | +0.1% |

τ_n is off by +24.1% **at zero noise**: ω₀ depends on both τ_n and C_m, and the calibration curve is built at C_m=1.0 while the data is generated at C_m=1.23 — single-parameter inversion folds C_m's deviation into τ_n. C_m is almost unbiased because \|H\|(1 kHz) decouples from τ_n in the high-frequency limit. This is the direct manifestation of exp02's FIM off-diagonal term (τ_n↔C_m coupling).

**Step 3: two-layer decomposition**

Rebuilding the calibration curve at the *true* other parameter (isolating coupling), and reusing the same noise draws, gives the pure-noise efficiency:

| Inversion | τ_n median err | η(τ_n) | C_m median err | η(C_m) |
|---|---|---|---|---|
| single-param, nominal calibration (with coupling) | 22.9% | **66.1** | 0.71% | 6.6 |
| single-param, true calibration (no coupling) | 4.6% | **13.4** | 0.74% | 6.9 |
| 2-D joint (τ_n, C_m together) | 0.20% | **0.6** | — | — |

![Fig. 7: single-parameter vs joint inversion efficiency](../../figures/exp03/exp03_joint.png)

**The 10× η gap = parameter coupling ~4.9× × scalar-feature information loss ~1.9×**:

- **Coupling ~4.9× (dominant)**: τ_n's η drops from 66.1 to 13.4 when coupling is removed; C_m barely changes (6.6→6.9) because \|H\| is decoupled.
- **Scalar feature ~1.9× (secondary)**: after removing coupling, τ_n's η=13.4 is still ~2× C_m's 6.9 — ω₀ is a single peak-location scalar that discards more H(f) information (peak shape, width, phase) than \|H\|(1 kHz) does. This term ≈ feature-noise ratio R_f (2.57) × true-point slope ratio R_s (2.1) × CRLB ratio (0.31) ≈ 1.7, close to the measured 1.9.

The product 4.9 × 1.9 ≈ 9.3 ≈ 10 matches the measured η ratio — the attribution closes.

**What η=13.4 still being ≫ 1 means**: after isolating coupling, a single scalar ω₀ still cannot reach the CRLB — the remaining loss comes from ω₀ discarding peak-shape / width / phase information. This is exactly why Step 4's joint inversion (using the full H(f)) can push η down to 0.6.

**Step 4: joint inversion nails the conclusion**

Two-dimensional joint inversion (scanning τ_n, C_m together, minimizing ‖H_model − H_meas‖² over the full complex H(f)) pushes the τ_n error down to 0.20% (η=0.6), a **~100× improvement**. This proves the efficiency loss lies entirely in "scalar feature + single-parameter assumption", not in H(f)'s information itself — inverting along the FIM eigendirections (jointly) approaches the CRLB. exp02's "single-parameter inversion is dragged down by parameter coupling" is thus upgraded from an assertion to a measurement.

> Note: η_joint=0.6 < 1 because exp02's CRLB (0.35%) is the 9-parameter joint bound, whereas the 2-D joint inversion inverts only 2 parameters (the other 7 are known), so its effective bound is tighter.

### 3.7 Failure boundary: feature dependence of weakly identifiable parameters

Deliberately adding weakly identifiable parameters to the inversion to see whether the calibration curve "confidently makes mistakes":

- **τ_h**: ω₀(τ_h) normalized slope 0.036 (low sensitivity, ~1/12 of τ_n) → ill-conditioned inversion → **23.4% error** (clean failure)
- **g_Na**: via ω₀ normalized slope 0.073 (ω₀ range 56.8–68.7 Hz, relatively sensitive, invertible); via \|H\| normalized slope 0.037 (low sensitivity, only 6.7% change, fails) — **g_Na's identifiability is feature-dependent**: invertible via ω₀, fails via \|H\|; switch the feature and it collapses.

**Conclusion**: weakly identifiable parameters have low-sensitivity calibration curves (τ_h) or feature-dependent identifiability (g_Na), so their "identifiability" is not robust and cannot serve as a reliable inversion target — confirming exp02's "invert only strongly identifiable directions".

---

## 4. Conclusion

1. **τ_n, C_m inversion works** (zero noise <1%), and calibration-curve inversion closes the "identification → identifiability → inversion" loop.
2. **CRLB comparison and attribution**: τ_n's η=66 vs C_m's η=6.6, a 10× gap. Quantitatively decomposed into **parameter coupling ~4.9×** (τ_n via ω₀ is contaminated by C_m, +24.1% at zero noise; C_m via \|H\| is decoupled, unbiased) × **scalar-feature information loss ~1.9×** (ω₀ discards peak-shape information). 2-D joint inversion drops η to 0.6 (~100× improvement), proving the bottleneck is "single-parameter + scalar feature", not H(f) information itself.
3. **Feature-extraction comparison**: the full magnitude curve (log\|H\| LSQ, 15.8%) beats the peak-finders (~24%); adding phase is worse (26.7%) because log amplifies the low-SNR valley residuals.
4. **Failure boundary**: weakly identifiable parameters have low-sensitivity calibration curves (τ_h, ω₀ slope 0.036, 23.4%) or feature-dependent identifiability (g_Na, ω₀ slope 0.073 invertible but \|H\| slope 0.037 fails), so their identifiability is not robust — confirming the invert-only-strongly-identifiable-directions rule.
5. **MRG is not inverted**: exp02 already showed its small-signal frequency response is ill-conditioned (rest near threshold), so FIM inversion is infeasible.

---

## 5. Code and figure inventory

### Code (`python/`)

| File | Purpose |
|---|---|
| `exp03_calibration.py` | calibration-curve inversion + hold-out validation + noise robustness |
| `exp03_analysis.py` | CRLB comparison + feature-extraction methods + g_Na feature dependence |
| `exp03_attribution.py` | error-attribution decomposition (feature noise / clean-inversion bias / noise-limited vs coupled / joint inversion) |

### Figures (`figures/exp03/`)

| Figure | Description |
|---|---|
| `exp03_calibration.png` | calibration curves (ω₀ → τ_n; \|H\| → C_m) |
| `exp03_noise.png` | inversion error vs noise level |
| `exp03_crlb.png` | calibration curve vs CRLB (efficiency η) |
| `exp03_methods.png` | feature-extraction methods + g_Na feature dependence |
| `exp03_fnoise.png` | feature measurement-noise distributions (ω₀ vs \|H\|) |
| `exp03_peakwidth.png` | peak width vs peak-location error (falsifies "peak width is the driver") |
| `exp03_joint.png` | single-parameter vs joint inversion efficiency (η) |
