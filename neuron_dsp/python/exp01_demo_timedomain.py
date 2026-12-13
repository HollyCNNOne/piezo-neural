"""exp01 时域滤波演示：混合多频电流 → 分别经 HH/MRG 滤波 → 看输出波形。

输入 = 10/66/500/2000 Hz 四频正弦叠加（等幅 I0）。
输出 = 各频率分量乘以线性化频响 H(f)（振幅 |H|、相位 ∠H），线性叠加。
三行同一时间轴：输入 / HH 输出 / MRG 输出，直接看滤波如何改波形。

用法：python exp01_demo_timedomain.py
"""
import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root
from pzneuro.neural.membrane_hh import ion_current, gate_rhs, steady_state, V_REST
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                         mrg_steady_state, V_REST_MRG,
                                         C_NODE, C_AXOLEMMA, C_MY_EFF, G_MY_EFF,
                                         RHO_PA, GAP_PA)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp01")
os.makedirs(FIG, exist_ok=True)
FREQS = [10.0, 66.0, 500.0, 2000.0]
I0 = 1.0


def jacobian(f, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = f(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (f(y) - f0) / eps
    return J


def H_at(f_hz, A, B, Cvec):
    s = 1j * 2 * np.pi * f_hz * 1e-3
    return Cvec @ np.linalg.solve(s * np.eye(len(A)) - A, B)   # 复数值


# ---- HH ----
def rhs_hh(y):
    V, m, h, n = y
    i = ion_current(V, m, h, n)
    dm, dh, dn = gate_rhs(V, m, h, n)
    return np.array([-i / 1.0, dm, dh, dn])

m0, h0, n0 = steady_state(V_REST)
A_hh = jacobian(rhs_hh, np.array([V_REST, m0, h0, n0]))
B_hh = np.array([1.0, 0, 0, 0]); C_hh = np.array([1.0, 0, 0, 0])

# ---- MRG ----
def build_mrg(a_um=1.7, n_nodes=5, node_len_um=1.0):
    inter_um = 100.0 * (2.0 * a_um) / 0.6
    L_cm = n_nodes * inter_um * 1e-4
    node_len = node_len_um * 1e-4
    inter = inter_um * 1e-4
    lengths, types = [], []
    x = 0.0
    while x < L_cm - 1e-12:
        Ln = min(node_len, L_cm - x)
        lengths.append(Ln); types.append(True); x += Ln
        if x >= L_cm - 1e-12:
            break
        Li = min(inter - node_len, L_cm - x)
        lengths.append(Li); types.append(False); x += Li
    lengths = np.array(lengths); is_node = np.array(types, dtype=bool)
    N = len(lengths)
    a = a_um * 1e-4
    R_I = 35.4 / 1000.0
    rho_pa = RHO_PA / 1000.0
    gap = GAP_PA * 1e-4
    A_a = 2 * np.pi * a * lengths
    C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
    a_my = a + gap
    A_my = 2 * np.pi * a_my * lengths
    C_my = np.full(N, C_MY_EFF)
    dx_between = 0.5 * (lengths[:-1] + lengths[1:])
    g_a_between = np.pi * a ** 2 / (R_I * dx_between)
    g_pa_between = 2 * np.pi * a * gap / (rho_pa * dx_between)
    g_aL = np.concatenate([[0.0], g_a_between]); g_aR = np.concatenate([g_a_between, [0.0]])
    g_paL = np.concatenate([[0.0], g_pa_between]); g_paR = np.concatenate([g_pa_between, [0.0]])

    def rhs(y):
        Vi = y[0:N]; Vp = y[N:2 * N]
        m = y[2 * N:3 * N]; h = y[3 * N:4 * N]
        p = y[4 * N:5 * N]; s = y[5 * N:6 * N]
        Vax = Vi - Vp
        i_ax = mrg_ion_current(Vax, m, h, p, s, is_node)
        Vi_l = np.concatenate([[Vi[0]], Vi[:-1]]); Vi_r = np.concatenate([Vi[1:], [Vi[-1]]])
        axial_i = g_aL * (Vi_l - Vi) + g_aR * (Vi_r - Vi)
        Vp_l = np.concatenate([[Vp[0]], Vp[:-1]]); Vp_r = np.concatenate([Vp[1:], [Vp[-1]]])
        axial_pa = g_paL * (Vp_l - Vp) + g_paR * (Vp_r - Vp)
        i_my = G_MY_EFF * Vp
        dVp = (axial_pa + A_a * i_ax - A_my * i_my) / (C_my * A_my)
        dVp = np.where(is_node, 0.0, dVp)
        dVi = (axial_i - A_a * i_ax) / (C_a * A_a) + dVp
        dm, dh, dp, ds = mrg_gate_rhs(Vax, m, h, p, s, is_node)
        return np.concatenate([dVi, dVp, dm, dh, dp, ds])

    return N, is_node, rhs


N, is_node, rhs_mrg = build_mrg()
m0, h0, p0, s0 = mrg_steady_state(V_REST_MRG)
y0 = np.concatenate([np.full(N, V_REST_MRG), np.zeros(N),
                     np.full(N, m0), np.full(N, h0), np.full(N, p0), np.full(N, s0)])
yw = solve_ivp(lambda t, y: rhs_mrg(y), (0, 2000), y0, method="BDF",
               rtol=1e-8, atol=1e-8).y[:, -1]
yst = root(rhs_mrg, yw, method="hybr", tol=1e-12).x
A_mrg = jacobian(rhs_mrg, yst)
C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
B_mrg = np.concatenate([1.0 / C_a, np.zeros(5 * N)])
ic = N // 2
C_mrg = np.zeros(6 * N); C_mrg[ic] = 1.0; C_mrg[N + ic] = -1.0

# ---- 各频率的复频响 ----
H_hh = {f: H_at(f, A_hh, B_hh, C_hh) for f in FREQS}
H_mrg = {f: H_at(f, A_mrg, B_mrg, C_mrg) for f in FREQS}

# ---- 时域信号（同一时间轴）----
t = np.linspace(0.0, 0.15, 6000)   # 0 ~ 150 ms
x_in = np.zeros_like(t)
x_hh = np.zeros_like(t)
x_mrg = np.zeros_like(t)
for f in FREQS:
    x_in += I0 * np.sin(2 * np.pi * f * t)
    x_hh += np.abs(H_hh[f]) * I0 * np.sin(2 * np.pi * f * t + np.angle(H_hh[f]))
    x_mrg += np.abs(H_mrg[f]) * I0 * np.sin(2 * np.pi * f * t + np.angle(H_mrg[f]))

# ---- 三行图 ----
fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
axes[0].plot(t * 1000, x_in, lw=1.0, color="gray")
axes[0].set_ylabel("I(t)\n(uA/cm^2)")
axes[0].set_title("Input: 10+66+500+2000 Hz mixed current (equal amplitude)")
axes[1].plot(t * 1000, x_hh, lw=1.0, color="C0")
axes[1].set_ylabel("V(t)\n(mV)")
axes[1].set_title("After HH (resonant low-pass)")
axes[2].plot(t * 1000, x_mrg, lw=1.0, color="C1")
axes[2].set_ylabel("V(t)\n(mV)")
axes[2].set_title("After MRG (monotonic low-pass)")
axes[2].set_xlabel("Time (ms)")

# 所有面板都显示横坐标刻度（时域图只展示滤波前后波形，频率特征见频域图）
for ax in axes:
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", labelbottom=True)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_demo_timedomain.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_demo_timedomain.png"))
print("各频率 |H|/相位：")
for f in FREQS:
    print("  %5.0f Hz  HH |H|=%.3f ∠=%.1f°   MRG |H|=%.3f ∠=%.1f°"
          % (f, abs(H_hh[f]), np.degrees(np.angle(H_hh[f])),
             abs(H_mrg[f]), np.degrees(np.angle(H_mrg[f]))))
