"""exp01 工程证明：多频电流输入 → HH/MRG 输出（用线性化 |H(f)|）。

输入 = 10/66/500/2000 Hz 四个等幅正弦叠加（注入电流，亚阈值，量纲 µA/cm²）。
输出振幅 = |H(f)| × 输入振幅（|H(f)| 由静息点线性化 H(s)=C(sI-A)^-1 B 求得）。
证明：①两者都低通（500/2000 Hz 被削）；②HH 谐振（66Hz 被放大）、MRG 单调。

用法：python exp01_demo_filter.py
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
from pzneuro.neural.membrane_hh import ion_current, gate_rhs, steady_state, V_REST
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                         mrg_steady_state, V_REST_MRG,
                                         C_NODE, C_AXOLEMMA, C_MY_EFF, G_MY_EFF,
                                         RHO_PA, GAP_PA)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp01")
os.makedirs(FIG, exist_ok=True)
FREQS = [5.0, 10.0, 20.0, 40.0, 50.0, 66.0, 80.0, 100.0, 200.0, 500.0, 2000.0]


def jacobian(f, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = f(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (f(y) - f0) / eps
    return J


def H_at(f_hz, A, B, Cvec):
    s = 1j * 2 * np.pi * f_hz * 1e-3          # Hz -> rad/ms
    return Cvec @ np.linalg.solve(s * np.eye(len(A)) - A, B)


# ---- HH 线性化 ----
def rhs_hh(y):
    V, m, h, n = y
    i = ion_current(V, m, h, n)
    dm, dh, dn = gate_rhs(V, m, h, n)
    return np.array([-i / 1.0, dm, dh, dn])

m0, h0, n0 = steady_state(V_REST)
y0 = np.array([V_REST, m0, h0, n0])
A_hh = jacobian(rhs_hh, y0)
B_hh = np.array([1.0, 0, 0, 0])
C_hh = np.array([1.0, 0, 0, 0])

# ---- MRG 线性化 ----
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
# 无输入求稳态（warm-up 作初值 + root-finding 精修）
from scipy.integrate import solve_ivp
from scipy.optimize import root
yw = solve_ivp(lambda t, y: rhs_mrg(y), (0, 2000), y0, method="BDF",
               rtol=1e-8, atol=1e-8).y[:, -1]
yst = root(rhs_mrg, yw, method="hybr", tol=1e-12).x
A_mrg = jacobian(rhs_mrg, yst)
C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
B_mrg = np.concatenate([1.0 / C_a, np.zeros(5 * N)])
ic = N // 2
C_mrg = np.zeros(6 * N); C_mrg[ic] = 1.0; C_mrg[N + ic] = -1.0

# ---- 多频输入 → 输出振幅 ----
A_in = 1.0   # 输入各频率振幅（归一化，量纲 µA/cm²）
amp_hh = [abs(H_at(f, A_hh, B_hh, C_hh)) * A_in for f in FREQS]
amp_mrg = [abs(H_at(f, A_mrg, B_mrg, C_mrg)) * A_in for f in FREQS]

print("多频输入（各频率振幅 %.1f µA/cm²）→ 输出振幅（mV）：" % A_in)
print("%8s %10s %10s" % ("freq(Hz)", "|out|_HH", "|out|_MRG"))
for f, ah, am in zip(FREQS, amp_hh, amp_mrg):
    print("%8.0f %10.4f %10.4f" % (f, ah, am))

# ---- 图：输入（平）vs 输出（多频点，证明 66Hz 峰是连续特征）----
fig, ax = plt.subplots(figsize=(9, 5))
ax.axhline(A_in, ls="--", color="gray", label="input (flat)", alpha=0.6)
ax.plot(FREQS, amp_hh, "o-", color="C0", label="HH output", lw=1.8)
ax.plot(FREQS, amp_mrg, "s-", color="C1", label="MRG output", lw=1.8)
ax.set_xscale("log")
ax.set_xticks(FREQS)
ax.set_xticklabels(["%g" % f for f in FREQS])
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Output amplitude (mV)")
ax.set_title("Multi-tone input -> output: HH peak at 66 Hz (smooth), MRG monotonic")
ax.legend()
ax.grid(alpha=0.3, which="both")
# 标注 66Hz 峰
ax.annotate("66 Hz peak", (66, amp_hh[5]), xytext=(20, amp_hh[5] * 1.5),
            arrowprops=dict(arrowstyle="->", color="C0", lw=1.2))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_demo_filter.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_demo_filter.png"))
