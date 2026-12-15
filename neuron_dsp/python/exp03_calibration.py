"""exp03：HH 膜参数反演（标定曲线）。

从「测得」的频响特征反推膜参数 τ_n、C_m（exp02 证明可辨识的方向）。
方法：标定曲线（正向扫参数 → 提特征 → 建「特征 → 参数」映射 → 反查）。
验证：留出（真值不落在标定网格）+ 噪声鲁棒性（误差随噪声涨落）。

用法：python exp03_calibration.py  （输出 figures/exp03/exp03_calibration.png、exp03_noise.png）
"""
import os
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp03")
os.makedirs(FIG, exist_ok=True)

# ---------------- HH 模型（与 exp02_fim_hh.py 一致） ----------------
THETA0 = np.array([1.0, 120.0, 36.0, 0.3, 50.0, -77.0, -54.4, 1.0, 1.0])


def _am(V): return 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))
def _bm(V): return 4.0 * np.exp(-(V + 65.0) / 18.0)
def _ah(V, th): return (0.07 * np.exp(-(V + 65.0) / 20.0)) / th
def _bh(V, th): return (1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))) / th
def _an(V, tn): return (0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))) / tn
def _bn(V, tn): return (0.125 * np.exp(-(V + 65.0) / 80.0)) / tn


def unpack(th):
    return th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8]


def steady_state(V, th):
    _, _, _, _, _, _, _, th_s, tn_s = unpack(th)
    return (_am(V) / (_am(V) + _bm(V)),
            _ah(V, th_s) / (_ah(V, th_s) + _bh(V, th_s)),
            _an(V, tn_s) / (_an(V, tn_s) + _bn(V, tn_s)))


def ion_current(V, m, h, n, th):
    Cm, gNa, gK, gL, ENa, EK, EL, _, _ = unpack(th)
    return (gNa * m**3 * h * (V - ENa) + gK * n**4 * (V - EK) + gL * (V - EL))


def rest_potential(th):
    def f(V):
        m, h, n = steady_state(V, th)
        return ion_current(V, m, h, n, th)
    return brentq(f, -100.0, 20.0)


def rhs(y, th):
    Cm, gNa, gK, gL, ENa, EK, EL, th_s, tn_s = unpack(th)
    V, m, h, n = y
    i = ion_current(V, m, h, n, th)
    return np.array([-i / Cm,
                     _am(V) * (1 - m) - _bm(V) * m,
                     _ah(V, th_s) * (1 - h) - _bh(V, th_s) * h,
                     _an(V, tn_s) * (1 - n) - _bn(V, tn_s) * n])


def jacobian(y0, th, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = rhs(y0, th)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (rhs(y, th) - f0) / eps
    return J


def linearize(th):
    rest = rest_potential(th)
    m0, h0, n0 = steady_state(rest, th)
    A = jacobian(np.array([rest, m0, h0, n0]), th)
    Cm = th[0]
    return A, np.array([1.0 / Cm, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])


def H_freq(A, B, C, freq):
    H = np.empty(len(freq), dtype=complex)
    I4 = np.eye(4)
    for i, f in enumerate(freq):
        s = 1j * 2.0 * np.pi * f * 1e-3
        H[i] = C @ np.linalg.solve(s * I4 - A, B)
    return H


def set_tau(th, tau):
    th = th.copy(); th[8] = tau; return th


def set_cm(th, cm):
    th = th.copy(); th[0] = cm; return th


def resonance_hz(th, freq):
    A, B, C = linearize(th)
    mag = np.abs(H_freq(A, B, C, freq))
    return freq[int(np.argmax(mag))]


def highfreq_mag(th, f_high):
    A, B, C = linearize(th)
    return abs(H_freq(A, B, C, np.array([f_high]))[0])


# ---------------- 标定曲线 ----------------
freq_res = np.linspace(5.0, 150.0, 600)
F_HIGH = 1000.0

tau_grid = np.linspace(0.5, 2.0, 31)
omega_tau = np.array([resonance_hz(set_tau(THETA0, tau), freq_res) for tau in tau_grid])

cm_grid = np.linspace(0.5, 2.0, 31)
H_cm = np.array([highfreq_mag(set_cm(THETA0, cm), F_HIGH) for cm in cm_grid])

# ---------------- 留出验证（真值不在网格） ----------------
rng = np.random.default_rng(0)
tau_true = 1.37
cm_true = 1.23
omega_meas = resonance_hz(set_tau(THETA0, tau_true), freq_res)
H_meas = highfreq_mag(set_cm(THETA0, cm_true), F_HIGH)

# ω0(τ) 递减、|H|(C_m) 递减，反查需反转数组使 x 递增
tau_hat = np.interp(omega_meas, omega_tau[::-1], tau_grid[::-1])
cm_hat = np.interp(H_meas, H_cm[::-1], cm_grid[::-1])

err_tau = abs(tau_hat - tau_true) / tau_true
err_cm = abs(cm_hat - cm_true) / cm_true
print("留出验证：")
print("  tau_n: true=%.3f  hat=%.3f  rel_err=%.2f%%" % (tau_true, tau_hat, 100 * err_tau))
print("  C_m  : true=%.3f  hat=%.3f  rel_err=%.2f%%" % (cm_true, cm_hat, 100 * err_cm))

# ---------------- 噪声鲁棒性 ----------------
noise_levels = np.logspace(-3.0, -1.0, 10)   # 0.1% ~ 10%
N_trial = 50
errs_tau = np.zeros(len(noise_levels))
errs_cm = np.zeros(len(noise_levels))
for j, nl in enumerate(noise_levels):
    for _ in range(N_trial):
        omega_n = omega_meas * (1.0 + nl * rng.standard_normal())
        tau_n = np.interp(omega_n, omega_tau[::-1], tau_grid[::-1])
        errs_tau[j] += abs(tau_n - tau_true) / tau_true
        H_n = H_meas * (1.0 + nl * rng.standard_normal())
        cm_n = np.interp(H_n, H_cm[::-1], cm_grid[::-1])
        errs_cm[j] += abs(cm_n - cm_true) / cm_true
errs_tau /= N_trial
errs_cm /= N_trial

# ---------------- 图1：标定曲线 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

ax = axes[0]
ax.plot(tau_grid, omega_tau, "-o", color="C0", lw=1.8, ms=4)
ax.plot(tau_true, omega_meas, "r*", ms=14, zorder=5, label="measured")
ax.plot(tau_hat, omega_meas, "ks", ms=8, zorder=5, label="inverted")
ax.set_xlabel("tau_n_scale")
ax.set_ylabel("resonance frequency omega_0 (Hz)")
ax.set_title("(a) calibration curve: omega_0 -> tau_n")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(cm_grid, H_cm, "-o", color="C1", lw=1.8, ms=4)
ax.plot(cm_true, H_meas, "r*", ms=14, zorder=5, label="measured")
ax.plot(cm_hat, H_meas, "ks", ms=8, zorder=5, label="inverted")
ax.set_xlabel("C_m  (uF/cm^2)")
ax.set_ylabel("|H| at 1 kHz")
ax.set_title("(b) calibration curve: high-freq |H| -> C_m")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("exp03: calibration-curve inversion (tau_n rel err %.2f%%, C_m rel err %.2f%%)"
             % (100 * err_tau, 100 * err_cm), fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(FIG, "exp03_calibration.png"), dpi=150)
plt.close(fig)

# ---------------- 图2：噪声鲁棒性 ----------------
fig, ax = plt.subplots(figsize=(6.0, 4.0))
ax.loglog(noise_levels, errs_tau, "-o", color="C0", lw=1.8, label="tau_n")
ax.loglog(noise_levels, errs_cm, "-s", color="C1", lw=1.8, label="C_m")
ax.set_xlabel("relative noise level on feature")
ax.set_ylabel("inversion relative error")
ax.set_title("exp03: noise robustness of the inversion")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp03_noise.png"), dpi=150)
plt.close(fig)

print("figures ->")
print("  %s" % os.path.join(FIG, "exp03_calibration.png"))
print("  %s" % os.path.join(FIG, "exp03_noise.png"))
