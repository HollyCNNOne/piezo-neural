"""exp01 工程证明（曲线版）：密集频率采样，画 HH/MRG 的 |H(f)| 曲线。

输入 = 平谱（各频率等幅的注入电流），输出 = |H(f)| × 输入（线性化 H(s)=C(sI-A)^-1 B）。
密集对数采样画曲线，直接看「HH 低通+66Hz 谐振峰、MRG 单调低通」。

用法：python exp01_curve.py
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
from pzneuro.neural.membrane_hh import ion_current, gate_rhs, steady_state, V_REST
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                         mrg_steady_state, V_REST_MRG,
                                         C_NODE, C_AXOLEMMA, C_MY_EFF, G_MY_EFF,
                                         RHO_PA, GAP_PA)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)


def jacobian(f, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = f(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (f(y) - f0) / eps
    return J


def H_curve(freq, A, B, Cvec):
    H = np.empty_like(freq, dtype=complex)
    for i, f in enumerate(freq):
        s = 1j * 2 * np.pi * f * 1e-3
        H[i] = Cvec @ np.linalg.solve(s * np.eye(len(A)) - A, B)
    return np.abs(H)


# ---- HH ----
def rhs_hh(y):
    V, m, h, n = y
    i = ion_current(V, m, h, n)
    dm, dh, dn = gate_rhs(V, m, h, n)
    return np.array([-i / 1.0, dm, dh, dn])

m0, h0, n0 = steady_state(V_REST)
A_hh = jacobian(rhs_hh, np.array([V_REST, m0, h0, n0]))
B_hh = np.array([1.0, 0, 0, 0])
C_hh = np.array([1.0, 0, 0, 0])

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
yst = solve_ivp(lambda t, y: rhs_mrg(y), (0, 200), y0, method="BDF",
                rtol=1e-8, atol=1e-8).y[:, -1]
A_mrg = jacobian(rhs_mrg, yst)
C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
B_mrg = np.concatenate([1.0 / C_a, np.zeros(5 * N)])
ic = N // 2
C_mrg = np.zeros(6 * N); C_mrg[ic] = 1.0; C_mrg[N + ic] = -1.0

# ---- 密集采样（10/66 Hz 附近加密，证明峰/平台是连续特征非孤立点）----
freq = np.sort(np.concatenate([
    np.linspace(1.0, 200.0, 120),                        # 1~200 Hz 线性加密
    np.logspace(np.log10(200.0), 4.0, 200)               # 200 Hz~10 kHz 对数
]))
H_hh = H_curve(freq, A_hh, B_hh, C_hh)
H_mrg = H_curve(freq, A_mrg, B_mrg, C_mrg)

# ---- 图 ----
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.loglog(freq, H_hh, label="HH (resonant low-pass)", lw=2.2, color="C0")
ax.loglog(freq, H_mrg, label="MRG (monotonic low-pass)", lw=2.2, color="C1")
i_peak = int(np.argmax(H_hh))
ax.axvline(freq[i_peak], color="C0", ls=":", alpha=0.6)
# 谐振峰标注（HH，文字放左上，箭头指峰）
ax.annotate("resonance peak\n%.0f Hz  (|H|=%.2f)" % (freq[i_peak], H_hh[i_peak]),
            (freq[i_peak], H_hh[i_peak]),
            xytext=(freq[i_peak] * 0.35, H_hh[i_peak] * 3.0),
            arrowprops=dict(arrowstyle="->", color="C0", lw=1.2))
# 单调低通标注（MRG，文字放右中，箭头指 MRG 曲线）
f_mid = 1500.0
H_mid = float(np.interp(f_mid, freq, H_mrg))
ax.annotate("monotonic decay\n(no peak)", (f_mid, H_mid),
            xytext=(4000.0, 0.4),
            arrowprops=dict(arrowstyle="->", color="C1", lw=1.2))
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("|H(f)|  (mV per uA/cm^2)")
ax.set_title("Frequency response: HH resonant low-pass vs MRG monotonic low-pass")
ax.legend(loc="lower left")
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_curve.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_curve.png"))
print("HH 峰值 @ %.1f Hz (|H|=%.3f)" % (freq[i_peak], H_hh[i_peak]))
