"""exp03 误差归因补强：把 η 的 10 倍差距分解为可测量的因子，验证乘积闭合。

实验 A：特征测量噪声 σ_f —— 测 σ_ω0/ω0 与 σ_|H|/|H|
实验 B：乘积闭合 —— η比值 = R_f × R_s × R_crlb（三因子）
实验 C：峰宽(FWHM) → 峰位误差 σ_ω0/ω0 的因果链（幂律拟合）
实验 D：联合反演 vs 单参数反演（η_joint）

噪声口径与 exp03_analysis.py 的 P0 完全一致：
  τ_n 经复高斯噪声 on H(f)（Re/Im 各 σ|H|/√2）；
  C_m 经 |H|(1kHz) 单点实高斯噪声（std σ|H|，即幅值测量）。
统计：闭合验证用标准差（误差传播是二阶矩恒等式），η 报中位数以对齐 §3.4。

用法：python exp03_attribution.py
依赖：../figures/exp02/exp02_hh_fim.npz（CRLB 用）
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
from scipy.optimize import brentq, minimize

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp03")
os.makedirs(FIG, exist_ok=True)
FIM_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "figures", "exp02", "exp02_hh_fim.npz")

# ---------------- HH 模型（与 exp03_analysis.py 一致） ----------------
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
    return (_am(V) / (_am(V) + _bm(V)),
            _ah(V, th[7]) / (_ah(V, th[7]) + _bh(V, th[7])),
            _an(V, th[8]) / (_an(V, th[8]) + _bn(V, th[8])))


def ion_current(V, m, h, n, th):
    Cm, gNa, gK, gL, ENa, EK, EL, _, _ = unpack(th)
    return (gNa * m**3 * h * (V - ENa) + gK * n**4 * (V - EK) + gL * (V - EL))


def rest_potential(th):
    return brentq(lambda V: ion_current(V, *steady_state(V, th), th), -100.0, 20.0)


def rhs(y, th):
    Cm, gNa, gK, gL, ENa, EK, EL, ths, tns = unpack(th)
    V, m, h, n = y
    return np.array([-ion_current(V, m, h, n, th) / Cm,
                     _am(V) * (1 - m) - _bm(V) * m,
                     _ah(V, ths) * (1 - h) - _bh(V, ths) * h,
                     _an(V, tns) * (1 - n) - _bn(V, tns) * n])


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
    return A, np.array([1.0 / th[0], 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])


def H_freq(A, B, C, freq):
    H = np.empty(len(freq), dtype=complex)
    I4 = np.eye(4)
    for i, f in enumerate(freq):
        s = 1j * 2.0 * np.pi * f * 1e-3
        H[i] = C @ np.linalg.solve(s * I4 - A, B)
    return H


def set_idx(th, idx, val):
    th = th.copy(); th[idx] = val; return th


FREQ_RES = np.linspace(5.0, 150.0, 600)
F_HIGH = 1000.0
SIGMA = 0.01


def omega0_of(th):
    return FREQ_RES[int(np.argmax(np.abs(H_freq(*linearize(th), FREQ_RES))))]


def hhigh_of(th):
    return abs(H_freq(*linearize(th), np.array([F_HIGH]))[0])


def norm_slope(feat, p0, dp):
    return abs((feat(p0 + dp) - feat(p0 - dp)) / (2 * dp) * p0 / feat(p0))


slope_tau = norm_slope(lambda p: omega0_of(set_idx(THETA0, 8, p)), 1.0, 0.05)
slope_cm = norm_slope(lambda p: hhigh_of(set_idx(THETA0, 0, p)), 1.0, 0.05)
R_s = slope_cm / slope_tau
print("归一化斜率：tau_n=%.3f  C_m=%.3f  比值 R_s=%.2f" % (slope_tau, slope_cm, R_s))

# ---------------- CRLB（exp02 FIM） ----------------
FIM = np.load(FIM_NPZ)["FIM"]
evals = np.sort(np.linalg.eigvalsh(FIM))[::-1]
crlb_tau = SIGMA / np.sqrt(evals[3])
crlb_cm = SIGMA / np.sqrt(evals[2])
R_crlb = crlb_cm / crlb_tau
print("CRLB：tau_n=%.4f  C_m=%.4f  比值 R_crlb=%.3f" % (crlb_tau, crlb_cm, R_crlb))

# ---------------- 标定曲线（与 exp03_calibration.py 一致） ----------------
tau_grid = np.linspace(0.5, 2.0, 31)
omega_tau = np.array([omega0_of(set_idx(THETA0, 8, t)) for t in tau_grid])
cm_grid = np.linspace(0.5, 2.0, 31)
H_cm = np.array([hhigh_of(set_idx(THETA0, 0, c)) for c in cm_grid])


def inv_tau(om): return np.interp(om, omega_tau[::-1], tau_grid[::-1])
def inv_cm(h): return np.interp(h, H_cm[::-1], cm_grid[::-1])


tau_true, cm_true = 1.37, 1.23
th_true = set_idx(set_idx(THETA0, 8, tau_true), 0, cm_true)
H_clean = H_freq(*linearize(th_true), FREQ_RES)
omega0_true = omega0_of(th_true)
H_clean_1k = hhigh_of(th_true)

# ================= 实验 A + B：σ_f 测量 + 闭合验证 =================
N_TRIAL = 300
rng = np.random.default_rng(7)
om, Hh, etau, ecm = [], [], [], []
for _ in range(N_TRIAL):
    noise = (SIGMA / np.sqrt(2)) * np.abs(H_clean) * \
        (rng.standard_normal(len(FREQ_RES)) + 1j * rng.standard_normal(len(FREQ_RES)))
    Hn = H_clean + noise
    o = FREQ_RES[int(np.argmax(np.abs(Hn)))]
    om.append(o); etau.append(abs(inv_tau(o) - tau_true) / tau_true)
    h = H_clean_1k * (1.0 + SIGMA * rng.standard_normal())
    Hh.append(h); ecm.append(abs(inv_cm(h) - cm_true) / cm_true)
om = np.array(om); Hh = np.array(Hh); etau = np.array(etau); ecm = np.array(ecm)

rel_f_omega = om.std() / omega0_true
rel_f_H = Hh.std() / H_clean_1k
R_f = rel_f_omega / rel_f_H
sigma_tau = etau.std()
sigma_cm = ecm.std()
pred_raw = R_f * R_s
pred_eta = R_f * R_s * R_crlb
meas_raw = sigma_tau / sigma_cm
meas_eta = (sigma_tau / crlb_tau) / (sigma_cm / crlb_cm)

print("\n[实验A] 特征测量噪声（σ_data=1%%，MC=%d，标准差）:" % N_TRIAL)
print("  omega0_true = %.3f Hz, sigma_omega = %.3f Hz, 相对精度 = %.4f (%.2f%%)"
      % (omega0_true, om.std(), rel_f_omega, 100 * rel_f_omega))
print("  |H|_1k = %.5f, sigma_H = %.5f, 相对精度 = %.4f (%.2f%%)"
      % (H_clean_1k, Hh.std(), rel_f_H, 100 * rel_f_H))
print("  R_f = 相对特征噪声比 = %.2f" % R_f)

print("\n[实验B] 乘积闭合（比值形式，std）:")
print("  R_f=%.2f  R_s=%.2f  R_crlb=%.3f" % (R_f, R_s, R_crlb))
print("  预测 原始误差比 R_f*R_s = %.2f；实测 sigma_tau/sigma_cm = %.2f（%.4f / %.4f）"
      % (pred_raw, meas_raw, sigma_tau, sigma_cm))
print("  预测 η比值 R_f*R_s*R_crlb = %.2f；实测 η比值 = %.2f"
      % (pred_eta, meas_eta))
print("  中位数 η：tau_n=%.1f  C_m=%.1f（对齐 §3.4）"
      % (np.median(etau) / crlb_tau, np.median(ecm) / crlb_cm))

# ---- 诊断：argmax 是否系统有偏 + 真值点斜率 ----
print("\n[诊断] argmax 偏置与真值点斜率：")
print("  omega0_true=%.3f Hz, om.mean()=%.3f Hz, 偏置=%.3f Hz（%.1f%% of omega0）"
      % (omega0_true, om.mean(), om.mean() - omega0_true,
         100 * (om.mean() - omega0_true) / omega0_true))
print("  tau_n 有符号均值误差 = %+.4f（%+.1f%%）"
      % (np.mean(inv_tau(om) - tau_true) / tau_true,
         100 * np.mean(inv_tau(om) - tau_true) / tau_true))
print("  C_m  有符号均值误差 = %+.4f（%+.1f%%）"
      % (np.mean(inv_cm(Hh) - cm_true) / cm_true,
         100 * np.mean(inv_cm(Hh) - cm_true) / cm_true))
slope_tau_true = norm_slope(lambda p: omega0_of(set_idx(THETA0, 8, p)), tau_true, 0.05 * tau_true)
slope_cm_true = norm_slope(lambda p: hhigh_of(set_idx(THETA0, 0, p)), cm_true, 0.05 * cm_true)
R_s_true = slope_cm_true / slope_tau_true
print("  真值点归一化斜率：tau_n(%.2f)=%.3f  C_m(%.2f)=%.3f（标称点 0.435/0.968）"
      % (tau_true, slope_tau_true, cm_true, slope_cm_true))
print("  真值点闭合：R_f*R_s_true=%.2f；实测原始误差比=%.2f" % (R_f * R_s_true, meas_raw))
print("  线性传播预测 sigma_tau=rel_f_omega/slope_tau_true=%.4f（实测 %.4f）"
      % (rel_f_omega / slope_tau_true, sigma_tau))
print("  干净反演（无噪声）：inv_tau(omega0_true)=%.3f（真值 1.370，偏差 %+.1f%%）"
      % (inv_tau(omega0_true), 100 * (inv_tau(omega0_true) - tau_true) / tau_true))
print("  干净反演（无噪声）：inv_cm(H_clean_1k)=%.3f（真值 1.230，偏差 %+.1f%%）"
      % (inv_cm(H_clean_1k), 100 * (inv_cm(H_clean_1k) - cm_true) / cm_true))

# ---- 噪声受限反演：标定曲线建在真值另一参数上（隔离参数耦合），复用同一批噪声 ----
omega_tau_true = np.array([omega0_of(set_idx(set_idx(THETA0, 8, t), 0, cm_true)) for t in tau_grid])
H_cm_true = np.array([hhigh_of(set_idx(set_idx(THETA0, 0, c), 8, tau_true)) for c in cm_grid])
etau_nl = np.abs(np.interp(om, omega_tau_true[::-1], tau_grid[::-1]) - tau_true) / tau_true
ecm_nl = np.abs(np.interp(Hh, H_cm_true[::-1], cm_grid[::-1]) - cm_true) / cm_true
print("[噪声受限反演] 标定曲线建在真值另一参数上（隔离耦合），复用同一批噪声:")
print("  tau_n: median err=%.4f (eta=%.1f)；std=%.4f"
      % (np.median(etau_nl), np.median(etau_nl) / crlb_tau, etau_nl.std()))
print("  C_m  : median err=%.4f (eta=%.1f)；std=%.4f"
      % (np.median(ecm_nl), np.median(ecm_nl) / crlb_cm, ecm_nl.std()))

# ---------------- 实验 A 图：特征分布直方图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
ax = axes[0]
ax.hist(om, bins=40, color="#1f77b4", alpha=0.8)
ax.axvline(omega0_true, color="k", ls="--", lw=1.2)
ax.axvspan(omega0_true - om.std(), omega0_true + om.std(), color="k", alpha=0.08)
ax.set_xlabel("omega_0 estimate (Hz)")
ax.set_ylabel("count")
ax.set_title("(a) omega_0: rel. std %.1f%%" % (100 * rel_f_omega))
ax.grid(alpha=0.3)

ax = axes[1]
ax.hist(Hh, bins=40, color="#2ca02c", alpha=0.8)
ax.axvline(H_clean_1k, color="k", ls="--", lw=1.2)
ax.axvspan(H_clean_1k - Hh.std(), H_clean_1k + Hh.std(), color="k", alpha=0.08)
ax.set_xlabel("|H| at 1 kHz")
ax.set_ylabel("count")
ax.set_title("(b) |H|(1kHz): rel. std %.1f%%" % (100 * rel_f_H))
ax.grid(alpha=0.3)
fig.suptitle("Experiment A: feature measurement noise (sigma_data=1%)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(FIG, "exp03_fnoise.png"), dpi=150)
plt.close(fig)

# ================= 实验 C：FWHM → σ_ω0/ω0 =================
def fwhm_hz(th):
    mag = np.abs(H_freq(*linearize(th), FREQ_RES))
    i0 = int(np.argmax(mag)); peak = mag[i0]; half = peak / 2.0
    left = None
    for i in range(1, i0 + 1):
        if mag[i] >= half and mag[i - 1] < half:
            left = FREQ_RES[i - 1] + (half - mag[i - 1]) / (mag[i] - mag[i - 1]) * (FREQ_RES[i] - FREQ_RES[i - 1])
            break
    right = None
    for i in range(i0, len(FREQ_RES) - 1):
        if mag[i] >= half and mag[i + 1] < half:
            right = FREQ_RES[i] + (half - mag[i]) / (mag[i + 1] - mag[i]) * (FREQ_RES[i + 1] - FREQ_RES[i])
            break
    if left is None or right is None:
        return None
    return right - left


tau_scan = np.linspace(0.5, 3.0, 13)
rows = []
for tau in tau_scan:
    th = set_idx(THETA0, 8, tau)
    fw = fwhm_hz(th)
    if fw is None:
        rows.append((tau, np.nan, np.nan)); continue
    o0 = omega0_of(th)
    Hc = H_freq(*linearize(th), FREQ_RES)
    oo = []
    for _ in range(200):
        noise = (SIGMA / np.sqrt(2)) * np.abs(Hc) * \
            (rng.standard_normal(len(FREQ_RES)) + 1j * rng.standard_normal(len(FREQ_RES)))
        Hn = Hc + noise
        oo.append(FREQ_RES[int(np.argmax(np.abs(Hn)))])
    oo = np.array(oo)
    rows.append((tau, fw, oo.std() / o0))

valid = [r for r in rows if not np.isnan(r[1])]
fws = np.array([r[1] for r in valid])
rels = np.array([r[2] for r in valid])
coef = np.polyfit(np.log(fws), np.log(rels), 1)
alpha = coef[0]
k = np.exp(coef[1])
print("\n[实验C] 峰宽(FWHM) → 相对峰位误差：")
print("  有效点 %d/%d；幂律拟合 sigma_omega/omega0 = %.3f * FWHM^%.2f" % (len(valid), len(rows), k, alpha))
for tau, fw, rel in rows:
    print("  tau_n=%.2f  FWHM=%.2f Hz  sigma_omega/omega0=%.4f" % (tau, fw, rel))

alpha_req = np.log(10.0) / np.log(fws.max() / fws.min())
fig, ax = plt.subplots(figsize=(6.2, 4.4))
ax.plot(fws, rels, "o", color="#1f77b4", ms=6, label="measured")
ff = np.linspace(fws.min(), fws.max(), 100)
ax.plot(ff, k * ff ** alpha, "r-", lw=1.5, label="fit alpha=%.2f" % alpha)
r0 = rels.mean()
ax.plot(ff, r0 * (ff / fws.min()) ** alpha_req, "k--", lw=1.5,
        label="needed for 10x gap alpha=%.1f" % alpha_req)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim([0.01, 0.5])
ax.set_xlabel("resonance FWHM (Hz)")
ax.set_ylabel("sigma_omega / omega_0")
ax.set_title("Experiment C: peak width does NOT explain the 10x gap")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp03_peakwidth.png"), dpi=150)
plt.close(fig)

# ================= 实验 D：联合反演 vs 单参数 =================
FREQ_J = np.logspace(np.log10(5.0), np.log10(1000.0), 60)
H_clean_J = H_freq(*linearize(th_true), FREQ_J)
N_D = 80
err_joint = []
for _ in range(N_D):
    noise = (SIGMA / np.sqrt(2)) * np.abs(H_clean_J) * \
        (rng.standard_normal(len(FREQ_J)) + 1j * rng.standard_normal(len(FREQ_J)))
    Hn = H_clean_J + noise

    def c(x):
        tau, cm = x
        th = set_idx(set_idx(THETA0, 8, tau), 0, cm)
        return np.sum(np.abs(Hn - H_freq(*linearize(th), FREQ_J)) ** 2)

    res = minimize(c, [1.0, 1.0], method="L-BFGS-B",
                   bounds=[(0.3, 3.0), (0.3, 2.5)],
                   options={"maxiter": 150, "ftol": 1e-11, "gtol": 1e-8})
    err_joint.append(abs(res.x[0] - tau_true) / tau_true)
err_joint = np.array(err_joint)
med_joint = np.median(err_joint)
eta_joint = med_joint / crlb_tau
med_single = np.median(etau)
eta_single = med_single / crlb_tau
print("\n[实验D] 联合反演 vs 单参数（τ_n，中位数）:")
print("  单参数（omega_0 标量特征）: err=%.4f  eta=%.1f" % (med_single, eta_single))
print("  联合（二维 H(f) 全曲线）  : err=%.4f  eta=%.1f" % (med_joint, eta_joint))

eta_nl = np.median(etau_nl) / crlb_tau
fig, ax = plt.subplots(figsize=(5.6, 4.2))
labels = ["single\n(nominal calib)", "single\n(true calib)", "joint\n(full H(f))"]
vals = [eta_single, eta_nl, eta_joint]
colors = ["#d62728", "#ff7f0e", "#1f77b4"]
ax.bar(labels, vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v / 1.5, "%.1f" % v, ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")
ax.set_yscale("log")
ax.set_ylim(0.1, max(vals) * 3)
ax.set_ylabel("tau_n efficiency eta (log scale)")
ax.set_title("Experiment D: coupled -> decoupled -> joint")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp03_joint.png"), dpi=150)
plt.close(fig)

print("\nfigures ->")
for name in ["exp03_fnoise.png", "exp03_peakwidth.png", "exp03_joint.png"]:
    print("  %s" % os.path.join(FIG, name))
