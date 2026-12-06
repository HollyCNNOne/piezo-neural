"""exp01：MRG 双缆小信号线性化 → 真实传递函数 H(s) → Bode。

重建 cable.py 的 _solve_mrg 双缆 ODE（6N 状态：Vi,Vp,m,h,p,s），
在静息点数值求雅可比，得到「注入电流 → 中心节点轴膜电位 Vax」的频响。
与 HH 线性化对照。

用法：python exp01_linearize_mrg.py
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
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                         mrg_steady_state, V_REST_MRG,
                                         C_NODE, C_AXOLEMMA, C_MY_EFF, G_MY_EFF,
                                         RHO_PA, GAP_PA)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)

A_UM = 1.7
R_I = 35.4 / 1000.0          # kΩ·cm


def build_mrg(a_um, n_nodes, node_len_um=1.0):
    inter_um = 100.0 * (2.0 * a_um) / 0.6
    L_cm = n_nodes * inter_um * 1e-4
    node_len = node_len_um * 1e-4
    inter = inter_um * 1e-4
    centers, lengths, types = [], [], []
    x = 0.0
    while x < L_cm - 1e-12:
        Ln = min(node_len, L_cm - x)
        centers.append(x + Ln / 2); lengths.append(Ln); types.append(True); x += Ln
        if x >= L_cm - 1e-12:
            break
        Li = min(inter - node_len, L_cm - x)
        centers.append(x + Li / 2); lengths.append(Li); types.append(False); x += Li
    lengths = np.array(lengths); is_node = np.array(types, dtype=bool)
    N = len(lengths)

    a = a_um * 1e-4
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


def jacobian(f, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = f(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (f(y) - f0) / eps
    return J


# ---- 建纤维 + 静息态 ----
N, is_node, rhs = build_mrg(A_UM, 5)
m0, h0, p0, s0 = mrg_steady_state(V_REST_MRG)
y0 = np.concatenate([np.full(N, V_REST_MRG), np.zeros(N),
                     np.full(N, m0), np.full(N, h0), np.full(N, p0), np.full(N, s0)])
# 跑到稳态
sol = solve_ivp(lambda t, y: rhs(y), (0, 200.0), y0, method="BDF",
                rtol=1e-8, atol=1e-8)
yst = sol.y[:, -1]
print("MRG compartments = %d (nodes=%d)" % (N, int(is_node.sum())))
print("center node Vax at rest = %.3f mV" % (yst[0 + N // 2] - yst[N + N // 2]))

# ---- 线性化 ----
A = jacobian(rhs, yst)
# 输入：均匀注入电流 inj（影响 dVi，系数 1/C_a）
C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
B = np.concatenate([1.0 / C_a, np.zeros(5 * N)])
# 输出：中心节点 Vax = Vi - Vp
ic = N // 2
Cvec = np.zeros(6 * N)
Cvec[ic] = 1.0; Cvec[N + ic] = -1.0

freq = np.logspace(0, 5, 2000)
H = np.empty_like(freq, dtype=complex)
for i, f in enumerate(freq):
    s = 1j * 2 * np.pi * f * 1e-3
    H[i] = Cvec @ np.linalg.solve(s * np.eye(6 * N) - A, B)

# ---- 图（叠 HH 对照，便于对比）----
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog(freq, np.abs(H), label="MRG node (current input)", lw=2.2, color="C1")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("|H(f)|  (mV per uA/cm^2)")
ax.set_title("MRG double-cable: linearized node Vax / I_app")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_linearize_mrg.png"), dpi=150)
plt.close(fig)

print("\nMRG |H(f)| 关键点：")
for fq in (1.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0):
    i = int(np.argmin(np.abs(freq - fq)))
    print("  %6.0f Hz  |H| = %.4f" % (fq, np.abs(H[i])))
i_peak = int(np.argmax(np.abs(H)))
print("峰值 @ %.1f Hz (|H|=%.4f)" % (freq[i_peak], np.abs(H[i_peak])))
print("figure ->", os.path.join(FIG, "exp01_linearize_mrg.png"))
