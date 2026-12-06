"""exp01 滤波器指标：算 HH / MRG 的通带边界 ωp、阻带截止 ωs、αp、αs。

约定（低通，归一化到直流增益 = 0 dB）：
  ωp = -3 dB 点（|H|=0.707×直流），αp = 3 dB
  ωs = -40 dB 点（|H|=0.01×直流），αs = 40 dB
HH 的谐振峰作为「通带纹波」额外报告。

用法：python exp01_filter_spec.py
"""
import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
from scipy.integrate import solve_ivp
from pzneuro.neural.membrane_hh import ion_current, gate_rhs, steady_state, V_REST
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                         mrg_steady_state, V_REST_MRG,
                                         C_NODE, C_AXOLEMMA, C_MY_EFF, G_MY_EFF,
                                         RHO_PA, GAP_PA)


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


def H_curve(freq, A, B, Cvec):
    H = np.empty_like(freq, dtype=complex)
    for i, f in enumerate(freq):
        s = 1j * 2 * np.pi * f * 1e-3
        H[i] = Cvec @ np.linalg.solve(s * np.eye(len(A)) - A, B)
    return np.abs(H)


freq = np.sort(np.concatenate([
    np.linspace(0.5, 200.0, 400), np.logspace(np.log10(200), 5.0, 400)]))
H_hh = H_curve(freq, A_hh, B_hh, C_hh)
H_mrg = H_curve(freq, A_mrg, B_mrg, C_mrg)


def spec(freq, H):
    """返回 (DC增益, 谐振峰[Hz,dB], ωp, ωs)。归一化到直流=0dB。"""
    Hdc = H[0]
    db = 20 * np.log10(H / Hdc)
    # 谐振峰（若存在）
    i_peak = int(np.argmax(H))
    peak_db = db[i_peak]
    # ωp = -3dB 点（峰值之后）
    i_after = np.where(freq > freq[i_peak])[0]
    i_p = i_after[np.argmin(np.abs(db[i_after] + 3.0))]
    # ωs = -40dB 点
    i_s = int(np.argmin(np.abs(db + 40.0)))
    return Hdc, (freq[i_peak], peak_db), freq[i_p], freq[i_s]


print("=== 滤波器指标（归一化到直流 = 0 dB）===")
print("%-6s %10s %14s %12s %12s" % ("", "直流增益", "谐振峰", "ωp(-3dB)", "ωs(-40dB)"))
for name, H in [("HH", H_hh), ("MRG", H_mrg)]:
    Hdc, peak, wp, ws = spec(freq, H)
    if peak[1] > 0.5:   # 有明显谐振峰
        print("%-6s %8.3f  %6.0fHz/%+5.1fdB %10.1fHz %10.1fHz"
              % (name, Hdc, peak[0], peak[1], wp, ws))
    else:
        print("%-6s %8.3f  %14s %10.1fHz %10.1fHz" % (name, Hdc, "(无峰)", wp, ws))
print("\nαp = 3 dB（通带最大衰减），αs = 40 dB（阻带最小衰减）")

# ---------------- 图 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)

fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
for ax, (name, H) in zip(axes, [("HH", H_hh), ("MRG", H_mrg)]):
    Hdc = H[0]
    db = 20 * np.log10(H / Hdc)
    color = "C0" if name == "HH" else "C1"
    ax.semilogx(freq, db, lw=2, color=color)
    # 指标线
    ax.axhline(-3, color="green", ls="--", lw=1, alpha=0.7, label="αp = 3 dB")
    ax.axhline(-40, color="red", ls="--", lw=1, alpha=0.7, label="αs = 40 dB")
    # ωp / ωs
    i_peak = int(np.argmax(H))
    i_after = np.where(freq > freq[i_peak])[0]
    wp = freq[i_after[np.argmin(np.abs(db[i_after] + 3.0))]]
    ws = freq[int(np.argmin(np.abs(db + 40.0)))]
    ax.axvline(wp, color="green", ls=":", lw=1, alpha=0.7)
    ax.axvline(ws, color="red", ls=":", lw=1, alpha=0.7)
    # 阴影：通带(绿) / 阻带(红)
    ax.axvspan(0.5, wp, color="green", alpha=0.08)
    ax.axvspan(ws, 1e5, color="red", alpha=0.08)
    # 标注
    ax.text(wp * 1.1, -46, "ωp=%.0f Hz" % wp, color="green", fontsize=9)
    ax.text(ws, -52, "ωs=%.0f Hz" % ws, color="red", fontsize=9, ha="right")
    if name == "HH":
        ax.annotate("resonance +%.0f dB @ %.0f Hz" % (9.0, 66), (66, 9),
                    xytext=(300, 6), arrowprops=dict(arrowstyle="->", color=color),
                    fontsize=9, color=color)
    ax.set_ylabel("|H(f)| (dB)")
    ax.set_title(name)
    ax.set_ylim([-60, 12])
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left", fontsize=8)
axes[1].set_xlabel("Frequency (Hz)")
fig.suptitle("Filter specification (normalized to DC = 0 dB): αp=3 dB, αs=40 dB")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_filter_spec.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_filter_spec.png"))
