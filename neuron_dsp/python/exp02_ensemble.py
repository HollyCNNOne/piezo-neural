"""exp02 图4：ensemble —— 参数不确定，但预测（谐振频率 omega_0）准。

从协方差 FIM^-1 的 (tau_h, tau_n) 边缘高斯采样 1000 组参数，对每组算谐振频率 omega_0。
左：参数散点（沿 sloppy 方向 tau_h 拉长）；右：omega_0 分布（很窄）。
这就是「参数 sloppy，但预测准」的直接可视化，是 exp03 标定曲线合法性的证据。

用法：python exp02_ensemble.py（依赖 exp02_fim_hh.py 生成的 exp02_hh_fim.npz）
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

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp02")


# ---------------- HH 模型函数（与 exp02_fim_hh.py 一致，自包含） ----------------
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
    m = _am(V) / (_am(V) + _bm(V))
    h = _ah(V, th_s) / (_ah(V, th_s) + _bh(V, th_s))
    n = _an(V, tn_s) / (_an(V, tn_s) + _bn(V, tn_s))
    return m, h, n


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


def resonance_hz(th, freq):
    """返回该参数下的 |H(f)| 峰值频率（Hz）。"""
    A, B, C = linearize(th)
    mag = np.empty(len(freq))
    I4 = np.eye(4)
    for i, f in enumerate(freq):
        s = 1j * 2.0 * np.pi * f * 1e-3
        mag[i] = abs(C @ np.linalg.solve(s * I4 - A, B))
    return freq[int(np.argmax(mag))]


# ---------------- 加载 FIM，采样 ----------------
d = np.load(os.path.join(FIG, "exp02_hh_fim.npz"))
FIM = d["FIM"]
names = list(d["PARAM_NAMES"])
THETA0 = d["THETA0"]

SIGMA = 0.01
ev, V = np.linalg.eigh(FIM)
lam_reg = np.maximum(ev, ev[0] * 1e-10)
Sigma = SIGMA ** 2 * (V @ np.diag(1.0 / lam_reg) @ V.T)

iTh, iTn = names.index("tau_h_scale"), names.index("tau_n_scale")
S2 = Sigma[np.ix_([iTh, iTn], [iTh, iTn])]   # 边缘协方差（log 空间）

rng = np.random.default_rng(0)
N = 1000
log_s = rng.multivariate_normal(np.zeros(2), S2, size=N)   # (dln tau_h, dln tau_n)
tau_h_s = THETA0[iTh] * np.exp(log_s[:, 0])
tau_n_s = THETA0[iTn] * np.exp(log_s[:, 1])

freq = np.linspace(5.0, 150.0, 500)   # 线性网格，0.29 Hz 分辨率，覆盖谐振区
omega0 = np.empty(N)
for k in range(N):
    th = THETA0.copy()
    th[iTh] = tau_h_s[k]
    th[iTn] = tau_n_s[k]
    omega0[k] = resonance_hz(th, freq)

# 标称 omega_0
th0 = THETA0.copy()
omega0_nom = resonance_hz(th0, freq)
print("nominal omega_0 = %.2f Hz" % omega0_nom)
print("ensemble omega_0: mean=%.2f  std=%.3f Hz  (N=%d)" % (omega0.mean(), omega0.std(), N))
print("tau_h spread: %.2f..%.2f (std %.3f log)" % (tau_h_s.min(), tau_h_s.max(), log_s[:, 0].std()))
print("tau_n spread: %.2f..%.2f (std %.3f log)" % (tau_n_s.min(), tau_n_s.max(), log_s[:, 1].std()))

# ---------------- 图4 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

ax = axes[0]
ax.plot(tau_h_s, tau_n_s, ".", color="C0", ms=4, alpha=0.5)
ax.plot(1.0, 1.0, "ko", ms=9, zorder=5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("tau_h_scale"); ax.set_ylabel("tau_n_scale")
ax.set_title("(a) 1000 samples: elongated along tau_h (weakly identifiable),\n"
             "tight in tau_n (stiff)")
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.hist(omega0, bins=30, color="C1", edgecolor="white")
ax.axvline(omega0_nom, color="k", ls="--", lw=1.5, label="nominal")
ax.set_xlabel("resonance frequency omega_0 (Hz)")
ax.set_ylabel("count")
ax.set_title("(b) omega_0 distribution: narrow\n(std = %.2f Hz, despite tau_h spread)"
             % omega0.std())
ax.legend()

fig.suptitle("HH ensemble: weakly identifiable parameters, accurate prediction (omega_0)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(FIG, "exp02_ensemble.png")
fig.savefig(out, dpi=150)
plt.close(fig)
print("figure ->", out)
