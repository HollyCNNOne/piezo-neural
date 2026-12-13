# System Identification and Theoretical Proof of the Neuronal-Membrane Frequency Response

> Digital Signal Processing Course Design · §3.1 + §3.2 (merged)
> Question: what kind of filter is the neuronal membrane (HH unmyelinated / MRG myelinated)?
> Conclusion: **HH = resonant low-pass (66 Hz resonance peak), MRG = monotonic low-pass**.

---

## 1. Problem Statement

Treat the neuronal membrane as a **signal-processing system (black box)** and use **system identification** from digital signal processing to answer: what type of filter is it?

| | Definition |
|---|---|
| **Input** | injected current $I(t)$ (µA/cm²) |
| **Output** | membrane potential $V(t)$ (mV) |
| **Black box f** | the "current → voltage" dynamics of the membrane (HH / MRG differential equations) |

> Note: this work measures the **small-signal linear frequency response** of the "current → voltage" map. The "high-pass" of myelin is a *different* black box (electric field → firing threshold), outside the scope of this document; see §5.

## 2. Model Assumptions

### 2.1 Input model

Small-signal sinusoidal injected current (current-clamp experiment):

$$I(t) = I_0 \sin(2\pi f t), \qquad I_0 \text{ subthreshold, frequency sweep } f\in[1\,\text{Hz},\,10\,\text{kHz}]$$

The small signal keeps the membrane in its linear (non-firing) regime, so the frequency response $H(f)$ is well defined.

### 2.2 Black box (HH, unmyelinated)

Hodgkin–Huxley four-variable equations:

$$C_m\frac{dV}{dt} = -g_{Na}m^3h(V-E_{Na}) - g_K n^4(V-E_K) - g_L(V-E_L) + I(t)$$

$$\frac{dx}{dt} = \alpha_x(V)(1-x) - \beta_x(V)x, \qquad x\in\{m,h,n\}$$

**Parameters**: $C_m=1$ µF/cm²; $g_{Na}=120$, $g_K=36$, $g_L=0.3$ mS/cm²; $E_{Na}=+50$, $E_K=-77$, $E_L=-54.4$ mV; rest $V=-65$ mV. The gate time constants have a clear fast–slow separation: $\tau_m$ is much smaller than $\tau_h,\tau_n$ (the precise resting values appear in §4.1).

### 2.3 Black box (MRG, myelinated)

Double-cable model: nodes (active channels Na_f/Na_p/K_s/leak) + internodes (myelin RC stage). Six state variables per compartment $(V_i, V_p, m, h, p, s)$. Parameters: axon radius $a=1.7$ µm, g-ratio = 0.6, internode length = 100 × fiber diameter, node length 1 µm, myelin effective capacitance $C_{my}\approx6.25\times10^{-4}$ µF/cm², effective conductance $G_{my}\approx6.25\times10^{-3}$ mS/cm² (80 membrane layers in series).

### 2.4 Linearization (system identification)

A small-signal Taylor expansion about the rest point $(V_0, m_0, h_0, n_0)$ (first-order terms only) gives the state-space model $(A, B, C)$, where $A$ is the Jacobian:

$$H(s) = C(sI-A)^{-1}B, \qquad \text{set } s=j2\pi f \text{ to obtain } H(f)$$

($B$ encodes the effect of current injection on $dV/dt$; $C$ extracts the membrane potential as output.)

## 3. Results

### 3.1 Frequency response

![Frequency response](../../figures/exp01/exp01_curve.png)

- **HH**: low-frequency plateau → **66 Hz resonance peak (|H|=2.42)** → high-frequency roll-off → **resonant low-pass**
- **MRG**: monotonically decreasing from low frequency, no peak → **monotonic low-pass**

### 3.2 Filter specifications (normalized to DC = 0 dB)

| | DC gain | resonance peak | passband edge ωp (−3 dB) | stopband edge ωs (−40 dB) |
|---|---|---|---|---|
| **HH** | 0.858 | **66 Hz / +9.0 dB** | 252.6 Hz | 18.6 kHz |
| **MRG** | 498.6 | none | 0.165 Hz | 16.8 Hz |

(αp = 3 dB, αs = 40 dB)

![Filter specifications](../../figures/exp01/exp01_filter_spec.png)

**Key finding**: myelin (MRG) lowers the cutoff frequency from **252.6 Hz to 0.165 Hz (about 1500×)** while raising the DC gain from **0.86 to 498.6** — in the small-signal current→voltage response, myelin makes the membrane a **much stronger low-pass** in two senses: a narrower passband (the internode axolemma's slow RC sharply narrows the passband) and a higher resting resistance (raising the DC gain).

### 3.3 Multi-frequency engineering proof (ruling out an accidental single point)

![Multi-frequency proof](../../figures/exp01/exp01_demo_filter.png)

Injecting 11 frequencies (5–2000 Hz) of equal-amplitude sinusoidal current and measuring the output amplitude:

| Frequency (Hz) | 5 | 10 | 20 | 40 | 50 | **66** | 80 | 100 | 200 | 500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HH output | 0.87 | 0.92 | 1.10 | 1.74 | 2.11 | **2.42** | 2.26 | 1.80 | 0.78 | 0.30 | 0.08 |
| MRG output | 14.15 | 7.87 | 4.22 | 2.16 | 1.73 | 1.30 | 1.07 | 0.85 | 0.41 | 0.16 | 0.04 |

The HH peak is a **smooth continuous bump** (rising then falling), while MRG decreases **monotonically** — ruling out the possibility that "66 Hz" is an isolated, accidental single point.

### 3.4 Time-domain filtering demonstration

![Time-domain demonstration](../../figures/exp01/exp01_demo_timedomain.png)

A mixed input (10+66+500+2000 Hz) → the HH output preserves and amplifies the 66 Hz component, while the MRG output leaves only the lowest frequency — the filtering effect is visible directly in the waveform.

## 4. Theoretical Proof

### 4.1 Proof 1: HH is a resonant low-pass (pole-zero plot + DSP theory)

The transfer function $H(s)$ of HH has **4 poles and 3 zeros**:

- **Complex-conjugate pole pair** $-0.203 \pm j0.383$ rad/ms → frequency $f=0.383/(2\pi)\times1000 \approx 61$ Hz, damping ratio $\zeta = 0.203/\sqrt{0.203^2+0.383^2}\approx0.47$
- Real poles $-4.68$ (fast Na activation m), $-0.121$ (slow gates h/n)
- Zeros (all real): $-4.22$, $-0.183$, $-0.117$

**DSP theory**: a complex-conjugate pole pair of a transfer function produces a **resonance peak** at $\omega_0=|\mathrm{Im}(s)|$, whose height grows as the damping ratio $\zeta$ decreases. $\zeta=0.47$ is moderate damping, giving a visible resonance peak (|H|=2.42, +9 dB above DC), matching the measured 66 Hz peak.

**Geometric method (pole-zero plot)**: from the partial-fraction expansion of $H(s)$, $|H(j\omega)|=K\cdot\frac{\prod|j\omega-z_i|}{\prod|j\omega-p_i|}$ — i.e. **the product of distances to the zeros divided by the product of distances to the poles**. As a point moves along the imaginary axis $j\omega$, the distance to the complex pole (61 Hz) is shortest where $|H|$ is largest; in the animation a line connects the moving point to each pole, and the red dot **pauses at the resonance point** at 61 Hz, visualizing "shortest distance → peak".

![HH pole-zero plot](../../figures/exp01/exp01_poles_hh.png)

![HH pole-frequency animation](../../figures/exp01/exp01_anim.gif)

**Derivation of the RLC equivalent circuit (why HH is an RLC circuit):**

The HH membrane (space-clamped) obeys
$$C_m\frac{dV}{dt} = -I_{ion}(V, m, h, n) + I(t), \qquad \frac{dx}{dt} = \frac{x_\infty(V) - x}{\tau_x(V)},\; x\in\{m,h,n\}$$

Linearizing about the rest point $(V_0, m_0, h_0, n_0)$ ($\delta V = V - V_0$, $\delta x = x - x_0$):

$$C_m\frac{d(\delta V)}{dt} = -g_{\text{rest}}\,\delta V - \sum_x g_x\,\delta x + \delta I, \qquad \frac{d(\delta x)}{dt} = -\frac{\delta x}{\tau_x} + \left(\frac{dx_\infty}{dV}\right)_0 \delta V$$

where $g_{\text{rest}}=\partial I_{ion}/\partial V$ is the resting conductance and $g_x=\partial I_{ion}/\partial x$ is the sensitivity of the current to gate $x$. Laplace-transforming and eliminating $\delta x$:

$$\delta x(s) = \frac{(dx_\infty/dV)_0\,\tau_x}{1+s\tau_x}\,\delta V(s)$$

Each gating variable thus contributes a first-order-lag admittance

$$Y_x(s) = \frac{g_x\,(dx_\infty/dV)_0\,\tau_x}{1+s\tau_x} = \frac{1}{R_x + sL_x}, \qquad L_x = \frac{1}{g_x\,(dx_\infty/dV)_0},\quad R_x = \frac{L_x}{\tau_x}$$

**Key point**: the lag ($\tau_x$) of a gating variable is electrically equivalent to an **inductance $L_x$** ($L_x \propto \tau_x$); the positive inductance underlying the resonance is dominated by the **delayed negative feedback of h/n** ($g_x$ and $dx_\infty/dV$ have the same sign → positive $L$), while the fast positive feedback of m contributes a separate branch. The total admittance of the membrane is therefore

$$Y(s) = sC_m + g_{\text{rest}} + \sum_x \frac{1}{R_x + sL_x}$$

i.e. **$C_m$ in parallel with several series-RL branches** — a **parallel RLC resonant circuit** (the m gate is fast positive feedback, the h/n gates are slow negative feedback; together with the capacitance they determine the resonance).

**Origin of the 66 Hz resonance frequency:**

The RLC resonance frequency $\omega_0 = 1/\sqrt{L_{\text{eff}}\,C_m}$ is set by the gate time constants. At the rest point $\tau_m\approx0.24$ ms (fast), $\tau_h\approx8.5$ ms, $\tau_n\approx5.5$ ms (slow). The numerically linearized complex-conjugate poles are $-0.203\pm j0.383$ rad/ms, whose imaginary part $0.383$ rad/ms = **61 Hz** (damped natural frequency), and the peak of $|H|$ lies at **66 Hz** — the resonance falls between the fast (m) and slow (h/n) gate time scales (the peak lies slightly above 61 Hz because the near-origin real zeros $-0.183$ and $-0.117$ push it upward).

![HH RLC equivalent circuit and phase relation](../../figures/exp01/exp01_rlc.png)

(Figure: (a) the linearized parallel RLC circuit ($C_m \parallel g \parallel (R_x+L_x)$); (b) the membrane capacitance $C_m$ makes the voltage **lag** the current by 90°; (c) the ion-channel inductance $L$ makes the voltage **lead** the current by 90°; (d) at the parallel resonance, the capacitive current $I_C$ and inductive current $I_L$ are equal and opposite, so they **cancel** ($I_C+I_L=0$); the total current reduces to the resistive current $I_R$ (in phase with the voltage), giving maximum impedance $Z=R$. Note: $\omega_0=1/\sqrt{LC}$ is the ideal formula (neglecting $R_x$); the actual resonance (~61 Hz) follows from the numerical linearization and includes $R_x$.)

**Physical essence**: the complex pole pair arises from **gate lag** — Na activation m is fast positive feedback, Na inactivation h / K activation n are delayed negative feedback; positive feedback + delayed negative feedback = an oscillatory structure, which is electrically equivalent to an **inductor**, forming an **L-C resonance** with the membrane capacitance (Adonias et al. 2020).

> Conceptual distinction: the "inductance" in this work arises from the **complex poles produced by the multi-gate (m/h/n) lag**; this is a *different level* from the **single phenomenological inductance of the HCN channel** described in the Hashimoto (2020) review — HCN is not part of the HH equations, so the two should not be conflated.

### 4.2 Proof 2: MRG is a monotonic low-pass (pole-zero plot + DSP theory)

The dominant poles (<2 kHz) of the MRG transfer function $H(s)$ (double cable, order 60) **all lie on the negative real axis** (imaginary part ≈ 0, damping −0.03 ~ −0.05 rad/ms), with **no complex-conjugate pole pair**.

**DSP theory**: a system with all-real poles has **no resonance** — each real pole contributes only a monotonic −20 dB/dec roll-off, so the frequency response decreases **monotonically** with no peak.

**Pole-zero plot (geometric method)**: all dominant poles **hug the real axis** (imaginary part 0); the distance from the moving point to each pole grows **monotonically** with frequency (there is no complex pole to "approach"), hence $|H|$ decreases monotonically with no resonance.

![MRG pole plot](../../figures/exp01/exp01_poles_mrg.png)

![MRG pole-frequency animation](../../figures/exp01/exp01_anim_mrg.gif)

**Physical essence**: myelin is a **pure RC stage** ($C_{my}$ and $G_{my}$), contributing only real poles and no inductance, hence no resonance.

### 4.3 Proof 3: the high-frequency −20 dB/dec is intrinsic (independent of the linearization)

The following two arguments are **mutually independent double validations** (one within the linear model, one holding in the nonlinear model):

**(a) Self-consistent within the linear model (relative degree)**: the relative degree of $H(s)$ = number of poles − number of zeros = $4 - 3 = 1$. A system of relative degree 1 behaves as $H(s)\sim 1/s$ at high frequency, i.e. **−20 dB/dec** asymptotically. This relative degree is determined by the capacitance term $C_m\frac{dV}{dt}$ — **the capacitance is a linear element, identical before and after the small-signal expansion** — so the −20 dB/dec is not an artifact of the expansion.

**(b) Also holds in the nonlinear model (gate freezing)**: at high frequency ($\omega\gg1/\tau$), the gating variables are **frozen** because their time constants are finite; after freezing,

$$I_{ion}(V) = g_{Na}m^3h(V-E_{Na}) + g_K n^4(V-E_K) + g_L(V-E_L)$$

is a **linear function of $V$** ($m^3h$ and $n^4$ are constants). The membrane therefore reduces to a **strictly first-order RC**, for which $|H(f)| = 1/(\omega C_m)$ holds **exactly**. Hence the −20 dB/dec is the **intrinsic high-frequency behavior** of the system, not a by-product of the small-signal approximation.

> Remark: the high-frequency curve is "straight and non-convergent" precisely because this is the **analytic H(s)** (no noise floor); the $1/f$ of a first-order low-pass is a straight line in dB-log coordinates and $|H|\to0$ asymptotically — a real phenomenon, not a plotting artifact.

## 5. Method Evolution (key process record)

**Why not "white noise + Welch power spectrum" (the initial intuition)?**

1. Initially, white-noise current excited HH/MRG and the output membrane potential was Welch power-spectrum analyzed, hoping to read off high-pass/low-pass directly.
2. Result: both looked low-pass; the resonance was unclear and the high-pass difference was not obvious, confounded by insufficient space-clamp and too few averaging segments.
3. **Root cause (key insight)**: in the small-signal "current → voltage" frequency response, HH and MRG are **both low-pass**; the "myelin high-pass" is a phenomenon of the **firing threshold vs frequency** (electric field → firing, nonlinear), **not part of the small-signal frequency response**. So it is normal — not a bug — that the white-noise spectrum cannot see the high-pass.
4. **Pivot**: switch to **rest-point linearization** (system identification) to obtain $H(s)$ directly, giving a clean, noise-free, space-clamp-free frequency response.

**This evolution is itself part of the conclusion**: it reveals that "filter type" depends on which black box is measured (current→voltage is low-pass, field→threshold is high-pass) — a manifestation of the fact that a nonlinear system has "no unique frequency response" (French 1984).

## 6. Code and Figure Inventory

### Code (`python/`)

| File | Purpose |
|---|---|
| `exp01_linearize_hh.py` | HH linearization → H(s) → Bode (with passive-membrane comparison) |
| `exp01_linearize_mrg.py` | MRG double-cable linearization → H(s) → Bode |
| `exp01_curve.py` | Densely-sampled frequency-response curve (HH vs MRG) |
| `exp01_filter_spec.py` | Filter specifications (ωp/ωs/αp/αs) + spec figure |
| `exp01_demo_filter.py` | Multi-frequency engineering proof (11 frequencies) |
| `exp01_demo_timedomain.py` | Time-domain filtering demonstration |
| `exp01_poles.py` | Pole-zero computation and plot |
| `exp01_anim.py` | HH pole-frequency animation |
| `exp01_anim_mrg.py` | MRG pole-frequency animation |
| `exp01_rlc.py` | HH equivalent RLC circuit + capacitor-lag/inductor-lead figure |
| `exp01_concept.py` | HH/MRG conceptual circuit |

### Figures (`figures/`)

| Figure | Description |
|---|---|
| `exp01_curve.png` | Main frequency response (HH resonant low-pass vs MRG monotonic low-pass) |
| `exp01_filter_spec.png` | Filter specifications (αp/αs/ωp/ωs + passband/stopband shading) |
| `exp01_demo_filter.png` | Multi-frequency proof (peak is a continuous bump) |
| `exp01_demo_timedomain.png` | Time-domain filtering (mixed input → filtered waveform) |
| `exp01_poles_hh.png` | HH pole-zero plot (complex pair + real points labeled) |
| `exp01_poles_mrg.png` | MRG dominant-pole plot (all real, labeled) |
| `exp01_anim.gif` | HH pole-frequency animation |
| `exp01_anim_mrg.gif` | MRG pole-frequency animation |
| `exp01_rlc.png` | HH equivalent RLC circuit + capacitor-lag/inductor-lead |
| `exp01_concept_model.png` | HH/MRG conceptual circuit |

> Process figures (archived, not cited in the text): `exp01_linearize_hh.png` / `exp01_linearize_mrg.png` (linearization Bode), `exp01_bode.png` (idealized single-pole comparison, deprecated), `exp01_power_spectrum.png` (early white-noise, deprecated).

### Dependencies

- Python 3 + numpy / scipy / matplotlib
- Neuronal models reuse the `pzneuro` package (`membrane_hh.py`, `membrane_mrg.py`, `cable.py`)
- References: Hodgkin & Huxley (1952), French (1984), Adonias et al. (2020), McIntyre et al. (2002)
