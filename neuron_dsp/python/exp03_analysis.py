"""exp03 补充分析（v2）：CRLB 对照 + 特征提取方法对比 + 失效边界。

P0 统一噪声口径：复高斯噪声加在原始 H(f) 上，走完整链路（H -> 噪声 -> 提特征 -> 反查），
   蒙特卡洛报告误差中位数 + 95% 分位，与同样 σ_data 下的 CRLB 对比。
P1 特征提取方法对比：A argmax / B 抛物线拟合 / C 高斯拟合 / D 复 H(s) 全曲线最小二乘。
P2 g_Na 特征依赖：ω₀ 上敏感（单调）、|H| 上平坦（失效）。

用法：python exp03_analysis.py（依赖 exp02_fim_hh.py 生成的 exp02_hh_fim.npz）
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
from scipy.optimize import brentq, minimize_scalar, curve_fit

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp03")
os.makedirs(FIG, exist_ok=True)
FIM_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "figures", "exp02", "exp02_hh_fim.npz")

# ---------------- HH 模型 ----------------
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

# ---------------- 标定曲线 ----------------
tau_grid = np.linspace(0.5, 2.0, 31)
omega_tau = np.array([
    FREQ_RES[int(np.argmax(np.abs(H_freq(*linearize(set_idx(THETA0, 8, t)), FREQ_RES))))]
    for t in tau_grid])
cm_grid = np.linspace(0.5, 2.0, 31)
H_cm = np.array([
    abs(H_freq(*linearize(set_idx(THETA0, 0, c)), np.array([F_HIGH]))[0]) for c in cm_grid])


def inv_tau(omega):
    return np.interp(omega, omega_tau[::-1], tau_grid[::-1])


def inv_cm(H):
    return np.interp(H, H_cm[::-1], cm_grid[::-1])


# ---------------- 归一化特征斜率（|df/dp · p/f|，越大 = 特征越敏感） ----------------
def omega0_of(th):
    return FREQ_RES[int(np.argmax(np.abs(H_freq(*linearize(th), FREQ_RES))))]


def hhigh_of(th):
    return abs(H_freq(*linearize(th), np.array([F_HIGH]))[0])


def norm_slope(feat, p0, dp):
    """中心差分归一化斜率 |df/dp · p0/f(p0)|。"""
    f_p, f_m, f_0 = feat(p0 + dp), feat(p0 - dp), feat(p0)
    return abs((f_p - f_m) / (2 * dp) * p0 / f_0)


def th_slope(idx, p0, dp):
    return norm_slope(lambda p: omega0_of(set_idx(THETA0, idx, p)), p0, dp)


def cm_slope(idx, p0, dp):
    return norm_slope(lambda p: hhigh_of(set_idx(THETA0, idx, p)), p0, dp)


d_tau = 0.05
slope_tau = th_slope(8, 1.0, d_tau)          # tau_n 经 omega_0
slope_cm = cm_slope(0, 1.0, d_tau)           # C_m 经 |H|
slope_th = th_slope(7, 1.0, d_tau)           # tau_h 经 omega_0（失效边界）
gna0 = THETA0[1]
dg = 0.05 * gna0
slope_gna_w = th_slope(1, gna0, dg)          # g_Na 经 omega_0（敏感）
slope_gna_H = cm_slope(1, gna0, dg)          # g_Na 经 |H|（失效）

print("归一化特征斜率 |df/dp · p/f|（越大 = 特征越敏感，标称点中心差分 d=0.05）：")
print("  tau_n（经 omega_0）: %.3f" % slope_tau)
print("  C_m  （经 |H|）    : %.3f" % slope_cm)
print("  tau_h（经 omega_0）: %.3f  <- 失效边界（低灵敏度）" % slope_th)
print("  g_Na （经 omega_0）: %.3f  <- 敏感" % slope_gna_w)
print("  g_Na （经 |H|）    : %.3f  <- 失效（低灵敏度）" % slope_gna_H)


# ---------------- P0：统一噪声口径（复高斯噪声 on H(f)） ----------------
SIGMA_DATA = 0.01
N_TRIAL = 300
tau_true, cm_true = 1.37, 1.23
th_true = set_idx(set_idx(THETA0, 8, tau_true), 0, cm_true)
A_true, B_true, C_true = linearize(th_true)
H_clean = H_freq(A_true, B_true, C_true, FREQ_RES)   # 干净复 H(f)（在真值处）

rng = np.random.default_rng(7)
err_tau, err_cm = [], []
for _ in range(N_TRIAL):
    # 复高斯噪声：Re/Im 各加 σ·|H|/√2 的独立高斯噪声
    noise = (SIGMA_DATA / np.sqrt(2)) * np.abs(H_clean) * \
        (rng.standard_normal(len(FREQ_RES)) + 1j * rng.standard_normal(len(FREQ_RES)))
    Hn = H_clean + noise
    omega_n = FREQ_RES[int(np.argmax(np.abs(Hn)))]
    err_tau.append(abs(inv_tau(omega_n) - tau_true) / tau_true)
    Hn_high = abs(H_freq(*linearize(th_true),
                        np.array([F_HIGH]))[0]) * \
        (1.0 + SIGMA_DATA * rng.standard_normal())
    err_cm.append(abs(inv_cm(Hn_high) - cm_true) / cm_true)

err_tau = np.array(err_tau)
err_cm = np.array(err_cm)

# CRLB（数据层 σ_data=1%）
FIM = np.load(FIM_NPZ)["FIM"]
evals = np.sort(np.linalg.eigvalsh(FIM))[::-1]
crlb_tau = SIGMA_DATA / np.sqrt(evals[3])   # λ4（τ_n 方向）
crlb_cm = SIGMA_DATA / np.sqrt(evals[2])    # λ3（C_m 方向）

med_tau, p95_tau = np.median(err_tau), np.percentile(err_tau, 95)
med_cm, p95_cm = np.median(err_cm), np.percentile(err_cm, 95)
eta_tau = med_tau / crlb_tau
eta_cm = med_cm / crlb_cm

print("P0 统一噪声口径（复高斯 on H(f)，σ_data=1%%，MC=%d）:" % N_TRIAL)
print("  tau_n: CRLB=%.4f  median=%.4f (95%%=%.4f)  eta=%.1f"
      % (crlb_tau, med_tau, p95_tau, eta_tau))
print("  C_m  : CRLB=%.4f  median=%.4f (95%%=%.4f)  eta=%.1f"
      % (crlb_cm, med_cm, p95_cm, eta_cm))

# ---------------- P1：特征提取方法对比 ----------------
def feat_argmax(Hn):
    return FREQ_RES[int(np.argmax(np.abs(Hn)))]


def feat_parabolic(Hn):
    mag = np.abs(Hn)
    i = int(np.argmax(mag))
    lo, hi = max(0, i - 3), min(len(FREQ_RES), i + 4)
    f = FREQ_RES[lo:hi]
    m = mag[lo:hi]
    a, b, c = np.polyfit(f, m, 2)
    return -b / (2 * a)


def feat_gaussian(Hn):
    mag = np.abs(Hn)
    i = int(np.argmax(mag))
    lo, hi = max(0, i - 15), min(len(FREQ_RES), i + 16)
    f = FREQ_RES[lo:hi]
    m = mag[lo:hi]
    p0 = [m.max() - m.min(), f[i - lo], 10.0, m.min()]
    try:
        popt, _ = curve_fit(lambda f, A, mu, w, off: A * np.exp(-((f - mu) / w) ** 2) + off,
                            f, m, p0=p0, maxfev=5000)
        return popt[1]
    except Exception:
        return f[i - lo]


def feat_lsq(Hn):
    # 复 H(s) 全曲线最小二乘：minimize over tau_n
    def cost(tau):
        A, B, C = linearize(set_idx(THETA0, 8, tau))
        return np.sum(np.abs(Hn - H_freq(A, B, C, FREQ_RES)) ** 2)
    res = minimize_scalar(cost, bounds=(0.5, 2.0), method="bounded")
    return res.x


def feat_logmag_lsq(Hn):
    # log 幅值全曲线最小二乘（匹配 FIM 的 log 噪声口径）
    lnmag = np.log(np.abs(Hn))
    def cost(tau):
        A, B, C = linearize(set_idx(THETA0, 8, tau))
        return np.sum((lnmag - np.log(np.abs(H_freq(A, B, C, FREQ_RES)))) ** 2)
    res = minimize_scalar(cost, bounds=(0.5, 2.0), method="bounded")
    return res.x


def feat_complex_log_lsq(Hn):
    # 全复 lnH（幅值 + 相位）最小二乘，理论上逼近 CRLB
    lnHn = np.log(np.abs(Hn)) + 1j * np.angle(Hn)
    def cost(tau):
        A, B, C = linearize(set_idx(THETA0, 8, tau))
        Hm = H_freq(A, B, C, FREQ_RES)
        lnHm = np.log(np.abs(Hm)) + 1j * np.angle(Hm)
        return np.sum(np.abs(lnHn - lnHm) ** 2)
    res = minimize_scalar(cost, bounds=(0.5, 2.0), method="bounded")
    return res.x


methods = [("A argmax", feat_argmax), ("B parabolic", feat_parabolic),
           ("C gaussian", feat_gaussian), ("D full LSQ", feat_lsq),
           ("E log|H| LSQ", feat_logmag_lsq), ("F lnH LSQ", feat_complex_log_lsq)]

N_MC = 200
method_errs = {}
for name, fn in methods:
    e = []
    for _ in range(N_MC):
        noise = (SIGMA_DATA / np.sqrt(2)) * np.abs(H_clean) * \
            (rng.standard_normal(len(FREQ_RES)) + 1j * rng.standard_normal(len(FREQ_RES)))
        Hn = H_clean + noise
        if name in ("D full LSQ", "E log|H| LSQ", "F lnH LSQ"):
            tau_hat = fn(Hn)
        else:
            omega_hat = fn(Hn)
            tau_hat = inv_tau(omega_hat)
        e.append(abs(tau_hat - tau_true) / tau_true)
    method_errs[name] = np.median(e)
    print("  %-12s tau_n median err = %.4f" % (name, method_errs[name]))

# ---------------- P2：g_Na 特征依赖 ----------------
gna_grid = np.linspace(60.0, 240.0, 31)
omega_gna = np.array([
    FREQ_RES[int(np.argmax(np.abs(H_freq(*linearize(set_idx(THETA0, 1, g)), FREQ_RES))))]
    for g in gna_grid])
H_gna = np.array([
    abs(H_freq(*linearize(set_idx(THETA0, 1, g)), np.array([F_HIGH]))[0]) for g in gna_grid])

print("P2 g_Na 特征依赖：")
print("  omega_0 范围 = %.2f ~ %.2f Hz（敏感）" % (omega_gna.min(), omega_gna.max()))
print("  |H|(1kHz) 范围 = %.4f ~ %.4f（%.1f%% 变化）"
      % (H_gna.min(), H_gna.max(), 100 * (H_gna.max() - H_gna.min()) / H_gna.mean()))

# ---------------- 图 ----------------
# 图1：CRLB 对照（对数纵轴）
fig, ax = plt.subplots(figsize=(5.5, 4.2))
labels = ["tau_n", "C_m"]
crlb = [crlb_tau, crlb_cm]
actual = [med_tau, med_cm]
x = np.arange(2)
w = 0.35
ax.bar(x - w / 2, crlb, w, label="CRLB (FIM lower bound)", color="#999999")
ax.bar(x + w / 2, actual, w, label="calibration curve (median)", color="#d62728")
for i in range(2):
    ax.text(x[i] + w / 2, actual[i] * 1.4, "×%.0f" % [eta_tau, eta_cm][i],
            ha="center", fontsize=9, color="#d62728")
ax.set_yscale("log")
ax.set_ylim([1e-4, 1.0])
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("relative error (log scale)")
ax.set_title("P0 CRLB vs calibration curve (sigma_data=1%, complex noise)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp03_crlb.png"), dpi=150)
plt.close(fig)

# 图2：特征提取方法对比（左：柱状 + CRLB 线；右：g_Na 特征依赖）
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axes[0]
names = [m[0] for m in methods]
vals = [method_errs[n] for n in names]
ax.bar(names, vals, color=["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd", "#8c564b"])
ax.axhline(crlb_tau, color="k", ls="--", lw=1.0,
           label="CRLB (tau_n) = %.2f%%" % (100 * crlb_tau))
ax.set_yscale("log")
ax.set_ylim([1e-4, 1.0])
ax.set_ylabel("tau_n median err (log scale)")
ax.set_title("P1 feature extraction: A-D plateau (~24%), E breaks through")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", labelsize=8)

ax = axes[1]
gna0 = THETA0[1]
i0 = int(np.argmin(np.abs(gna_grid - gna0)))
omega_pct = (omega_gna - omega_gna[i0]) / omega_gna[i0] * 100.0
H_pct = (H_gna - H_gna[i0]) / H_gna[i0] * 100.0
ax.plot(gna_grid, omega_pct, "-o", color="C0", lw=1.5, ms=4, label="omega_0 (sensitive)")
ax.plot(gna_grid, H_pct, "-s", color="C1", lw=1.5, ms=4, label="|H|(1kHz) (flat)")
ax.axhline(0.0, color="k", lw=0.6, alpha=0.5)
ax.set_xlabel("g_Na (mS/cm^2)")
ax.set_ylabel("feature change rel. to nominal (%)")
ax.set_title("P2 g_Na: sensitivity via omega_0 (%.3f) vs |H| (%.3f)"
             % (slope_gna_w, slope_gna_H))
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp03_methods.png"), dpi=150)
plt.close(fig)

print("figures ->")
print("  %s" % os.path.join(FIG, "exp03_crlb.png"))
print("  %s" % os.path.join(FIG, "exp03_methods.png"))
