"""exp01 MRG 动画：点在极点图上沿虚轴(jω)移动，右侧 |H(f)| 单调下降（无谐振）。

与 HH 版对照：MRG 极点全为实根（无共轭复对），故 |H| 无峰、单调下降。

用法：python exp01_anim_mrg.py   （输出 exp01_anim_mrg.gif）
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
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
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


N, is_node, rhs = build_mrg()
m0, h0, p0, s0 = mrg_steady_state(V_REST_MRG)
y0 = np.concatenate([np.full(N, V_REST_MRG), np.zeros(N),
                     np.full(N, m0), np.full(N, h0), np.full(N, p0), np.full(N, s0)])
yst = solve_ivp(lambda t, y: rhs(y), (0, 200), y0, method="BDF",
                rtol=1e-8, atol=1e-8).y[:, -1]
A = jacobian(rhs, yst)
C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
B = np.concatenate([1.0 / C_a, np.zeros(5 * N)]).reshape(-1, 1)
ic = N // 2
C = np.zeros(6 * N); C[ic] = 1.0; C[N + ic] = -1.0
C2 = C.reshape(1, -1)

poles = np.linalg.eigvals(A)


def hz(s):
    return np.imag(s) / (2 * np.pi) * 1000.0


# 主导极点（<2kHz，阻尼从小到大）
p_dom = sorted([p for p in poles if abs(hz(p)) < 2000 and np.real(p) < 0],
               key=lambda p: -np.real(p))

# ---- 频响 ----
freq_full = np.logspace(0, 3.5, 400)
H = np.empty_like(freq_full, dtype=complex)
for i, f in enumerate(freq_full):
    s = 1j * 2 * np.pi * f * 1e-3
    H[i] = (C2 @ np.linalg.solve(s * np.eye(6 * N) - A, B))[0, 0]
mag = np.abs(H)

f_anim = np.logspace(0, 3, 160)

# ---- 图（放大，几何法连线）----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.set_xlim([-0.06, 0.005]); ax1.set_ylim([-6, 6])
ax1.axhline(0, color="gray", lw=0.6); ax1.axvline(0, color="gray", lw=0.6)
top = p_dom[:10]
for p in top:
    ax1.plot(np.real(p), hz(p), "x", color="C1", ms=13, mew=2.8)
ax1.set_xlabel("Re(s)  [1/ms]", fontsize=11); ax1.set_ylabel("Im(s) = f  [Hz]", fontsize=11)
ax1.set_title("s-plane: all poles on real axis, lines grow with f", fontsize=11)
ax1.grid(alpha=0.3)
# 距离线（点到每个主导极点）
line_list = []
for p in top:
    ln, = ax1.plot([], [], "-", color="C1", lw=1.0, alpha=0.6)
    line_list.append(ln)
point, = ax1.plot([], [], "ro", ms=10, zorder=6)

ax2.loglog(freq_full, mag, color="C1", lw=2.2)
ax2.set_xlabel("Frequency [Hz]", fontsize=11); ax2.set_ylabel("|H(f)|", fontsize=11)
ax2.set_title("|H(f)| monotonic (no peak)", fontsize=11)
ax2.grid(alpha=0.3, which="both")
marker, = ax2.plot([], [], "ro", ms=10, zorder=6)

txt = ("MRG poles: 60 total, all on real axis (Im ≈ 0)\n"
       "dominant damping -0.030 ~ -0.051 (1/ms)\n"
       "no complex pair  ->  no resonance  ->  |H| monotonic")
fig.text(0.5, 0.005, txt, ha="center", va="bottom", fontsize=9,
         family="monospace", color="0.25")
fig.subplots_adjust(bottom=0.18)


def update(i):
    f = f_anim[i]
    point.set_data([0.0], [min(f, 38.0)])
    for ln, p in zip(line_list, top):
        ln.set_data([0.0, np.real(p)], [min(f, 38.0), hz(p)])
    marker.set_data([f], [np.interp(f, freq_full, mag)])
    return [point, marker] + line_list


ani = animation.FuncAnimation(fig, update, frames=len(f_anim), interval=50, blit=True)
out = os.path.join(FIG, "exp01_anim_mrg.gif")
ani.save(out, writer="pillow", fps=20)
plt.close(fig)
print("animation ->", os.path.abspath(out))
