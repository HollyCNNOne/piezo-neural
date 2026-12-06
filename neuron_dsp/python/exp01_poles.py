"""exp01 极点-零点分析：证明 HH 谐振低通、MRG 单调低通、高频 -20dB/dec 是系统本质。

H(s) = C(sI-A)^-1 B（状态空间 A,B,C）。极点= A 的特征值；零点= 分子多项式根。
- 谐振 vs 单调：看极点是共轭复对（谐振）还是全实根（单调）。
- 高频 -20dB/dec：看相对阶（极点数 - 零点数）= 1。

用法：python exp01_poles.py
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
from scipy.signal import ss2tf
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
yst = solve_ivp(lambda t, y: rhs_mrg(y), (0, 200), y0, method="BDF",
                rtol=1e-8, atol=1e-8).y[:, -1]
A_mrg = jacobian(rhs_mrg, yst)
C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
B_mrg = np.concatenate([1.0 / C_a, np.zeros(5 * N)])
ic = N // 2
C_mrg = np.zeros(6 * N); C_mrg[ic] = 1.0; C_mrg[N + ic] = -1.0


def poles_zeros(A, B, C):
    """返回 (极点, 零点)。极点=A特征值；零点=ss2tf 分子根。"""
    B2 = np.asarray(B, dtype=float).reshape(-1, 1)
    C2 = np.asarray(C, dtype=float).reshape(1, -1)
    poles = np.linalg.eigvals(A)
    num, den = ss2tf(A, B2, C2, 0)
    num = np.array(num, dtype=float).flatten()
    while len(num) > 1 and abs(num[0]) < 1e-12:   # 去掉数值前导零
        num = num[1:]
    zeros = np.roots(num) if len(num) > 1 else np.array([])
    return poles, zeros, num, den


def hz(s):
    """s (rad/ms) -> 频率 Hz（用于坐标轴）。"""
    return np.imag(s) / (2 * np.pi) * 1000.0


# ---- HH 极点零点 ----
p_hh, z_hh, num_hh, den_hh = poles_zeros(A_hh, B_hh, C_hh)
print("=== HH ===")
print("极点（rad/ms）: ", np.round(p_hh, 4))
print("  -> 频率/阻尼: ", [(round(hz(p), 1), round(np.real(p), 3)) for p in p_hh])
print("零点（rad/ms）: ", np.round(z_hh, 4) if len(z_hh) else "无")
print("相对阶 = %d - %d = %d" % (len(p_hh), len(z_hh), len(p_hh) - len(z_hh)))

# ---- MRG 极点（取主导：靠近虚轴、频率 < 2kHz）----
p_mrg = np.linalg.eigvals(A_mrg)
p_dom = sorted([p for p in p_mrg if abs(hz(p)) < 2000 and np.real(p) < 0],
               key=lambda p: -np.real(p))  # 主导极点（阻尼最小）在前，含共轭
print("\n=== MRG ===")
print("总极点数 = %d" % len(p_mrg))
print("主导极点（<2kHz，按阻尼从小到大前 8 个）：")
for p in p_dom[:8]:
    print("  f=%.1f Hz  阻尼=%.4f rad/ms" % (hz(p), np.real(p)))
print("（若主导极点全为实根/大阻尼 → 无谐振 → 单调低通）")

# ---- 图 1：HH 极点-零点（单独，全宽，真实位置 + 系统函数文字）----
fig, ax = plt.subplots(figsize=(9.5, 6))
ax.axhline(0, color="gray", lw=0.6)
ax.axvline(0, color="gray", lw=0.6)
# 极点/零点（真实位置）
for p in p_hh:
    ax.plot(np.real(p), hz(p), "x", color="C0", ms=15, mew=3)
for z in z_hh:
    ax.plot(np.real(z), hz(z), "o", color="C0", ms=11, mfc="none", mew=2.5)
# 复极点对标注
comp = [p for p in p_hh if abs(hz(p)) > 1.0]
ax.annotate("complex pair\nf=%.0f Hz, ζ=%.2f" % (hz(comp[0]), -np.real(comp[0]) / abs(comp[0])),
            (np.real(comp[0]), hz(comp[0])), textcoords="offset points",
            xytext=(12, 14), fontsize=11, color="C0", weight="bold")
ax.set_xscale("symlog", linthresh=0.1)   # 原点附近与远处的极点都能看清
ax.set_xlim([-6, 1]); ax.set_ylim([-80, 80])
ax.set_xlabel("Re(s)  [1/ms]  (symlog)", fontsize=11)
ax.set_ylabel("Im(s) = f  [Hz]", fontsize=11)
ax.set_title("HH pole-zero plot  (× pole, ○ zero; true positions)", fontsize=12)
ax.grid(alpha=0.3)
# 系统函数 + 极点文字
txt = ("H(s) = C(sI-A)^-1 B\n"
       "poles:  -0.203 ± j0.383  (complex pair)\n"
       "        -4.675,  -0.121  (real)\n"
       "zeros:  -4.224, -0.183, -0.117  (real)\n"
       "f0 = 0.383/2π × 1000 ≈ 61 Hz    ζ = 0.203/0.433 ≈ 0.47\n"
       "note: zero -0.117 and pole -0.121 nearly cancel")
fig.text(0.5, 0.005, txt, ha="center", va="bottom", fontsize=9.5, family="monospace")
fig.tight_layout(rect=[0, 0.22, 1, 1])
fig.savefig(os.path.join(FIG, "exp01_poles_hh.png"), dpi=150)
plt.close(fig)
print("HH 极点图 ->", os.path.join(FIG, "exp01_poles_hh.png"))

# ---- 图 2：MRG 主导极点（单独，全宽，真实位置 + 文字）----
fig, ax = plt.subplots(figsize=(9.5, 5))
ax.axhline(0, color="gray", lw=0.6)
ax.axvline(0, color="gray", lw=0.6)
top = p_dom[:12]
for p in top:
    ax.plot(np.real(p), hz(p), "x", color="C1", ms=13, mew=2.8)
ax.set_xlim([-0.06, 0.005]); ax.set_ylim([-6, 6])
ax.set_xlabel("Re(s)  [1/ms]", fontsize=11)
ax.set_ylabel("Im(s) = f  [Hz]", fontsize=11)
ax.set_title("MRG dominant poles: all on real axis (no complex pair)", fontsize=12)
ax.grid(alpha=0.3)
txt = ("total 60 poles, all on real axis (Im ≈ 0)\n"
       "dominant damping: -0.030 ~ -0.051  (1/ms)\n"
       "no complex-conjugate pair  ->  no resonance  ->  monotonic low-pass")
fig.text(0.5, 0.01, txt, ha="center", va="bottom", fontsize=10, family="monospace")
fig.tight_layout(rect=[0, 0.2, 1, 1])
fig.savefig(os.path.join(FIG, "exp01_poles_mrg.png"), dpi=150)
plt.close(fig)
print("MRG 极点图 ->", os.path.join(FIG, "exp01_poles_mrg.png"))
