"""exp02 验证：MRG 各参数对频响（-3dB 截止、直流增益）的实际影响。

对每个宏观参数做 ×2 / ×0.5 扰动，看截止频率与直流增益移动多少。
目的：验证 FIM 谱的结论——是否真的只有通道电导（g_Naf/g_Ks/g_Nap）影响频响，
而髓鞘（C_my_eff/G_my_eff）与几何（g_ratio/a_um）几乎不影响。
"""
import os
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
from scipy.integrate import solve_ivp
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                          mrg_steady_state, V_REST_MRG, MRG_PARAMS,
                                          C_NODE, C_AXOLEMMA, RHO_PA, GAP_PA)

NAMES = ["g_Naf", "g_Ks", "g_Nap", "C_my_eff", "G_my_eff", "g_ratio", "a_um"]
THETA0 = np.array([3000.0, 80.0, 10.0, 6.25e-4, 6.25e-3, 0.6, 1.7])


def build_mrg(theta, n_nodes=5, node_len_um=1.0):
    gNaf, gKs, gNap, Cmy, Gmy, gratio, a_um = theta
    prm = dict(MRG_PARAMS); prm["g_Naf"] = gNaf; prm["g_Ks"] = gKs; prm["g_Nap"] = gNap
    inter_um = 100.0 * (2.0 * a_um) / gratio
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
    R_I = 35.4 / 1000.0; rho_pa = RHO_PA / 1000.0; gap = GAP_PA * 1e-4
    A_a = 2 * np.pi * a * lengths
    C_a = np.where(is_node, C_NODE, C_AXOLEMMA)
    a_my = a + gap
    A_my = 2 * np.pi * a_my * lengths
    C_my = np.full(N, Cmy)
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
        i_ax = mrg_ion_current(Vax, m, h, p, s, is_node, params=prm)
        Vi_l = np.concatenate([[Vi[0]], Vi[:-1]]); Vi_r = np.concatenate([Vi[1:], [Vi[-1]]])
        axial_i = g_aL * (Vi_l - Vi) + g_aR * (Vi_r - Vi)
        Vp_l = np.concatenate([[Vp[0]], Vp[:-1]]); Vp_r = np.concatenate([Vp[1:], [Vp[-1]]])
        axial_pa = g_paL * (Vp_l - Vp) + g_paR * (Vp_r - Vp)
        i_my = Gmy * Vp
        dVp = (axial_pa + A_a * i_ax - A_my * i_my) / (C_my * A_my)
        dVp = np.where(is_node, 0.0, dVp)
        dVi = (axial_i - A_a * i_ax) / (C_a * A_a) + dVp
        dm, dh, dp, ds = mrg_gate_rhs(Vax, m, h, p, s, is_node)
        return np.concatenate([dVi, dVp, dm, dh, dp, ds])
    return N, is_node, rhs, C_a


def cutoff_dc(theta):
    N, is_node, rhs, C_a = build_mrg(theta)
    m0, h0, p0, s0 = mrg_steady_state(V_REST_MRG)
    y0 = np.concatenate([np.full(N, V_REST_MRG), np.zeros(N),
                         np.full(N, m0), np.full(N, h0), np.full(N, p0), np.full(N, s0)])
    yst = solve_ivp(lambda t, y: rhs(y), (0, 200), y0, method="BDF",
                    rtol=1e-8, atol=1e-8).y[:, -1]
    n = len(yst)
    J = np.zeros((n, n)); f0 = rhs(yst)
    for i in range(n):
        y = yst.copy(); y[i] += 1e-6
        J[:, i] = (rhs(y) - f0) / 1e-6
    B = np.concatenate([1.0 / C_a, np.zeros(5 * N)]).reshape(-1, 1)
    ic = N // 2
    C = np.zeros(6 * N); C[ic] = 1.0; C[N + ic] = -1.0
    C = C.reshape(1, -1)
    freq = np.logspace(-1, 4, 200)   # 0.1 Hz - 10 kHz，覆盖直流与高频
    mag = np.empty(len(freq))
    I = np.eye(n)
    for k, f in enumerate(freq):
        s = 1j * 2 * np.pi * f * 1e-3
        mag[k] = abs((C @ np.linalg.solve(s * I - J, B))[0, 0])
    dc = mag[0]
    mag_db = 20 * np.log10(mag / dc)
    # -3dB 截止：从低频找第一个跌到 -3dB 的频率
    below = np.where(mag_db <= -3.0)[0]
    fc = freq[below[0]] if len(below) else freq[-1]
    return dc, fc


print("param | DC(x2/x1) | fc(x2) | fc(x0.5) | fc 移动倍率")
dc0, fc0 = cutoff_dc(THETA0)
print("nominal: DC=%.4f  fc=%.3f Hz" % (dc0, fc0))
for j, name in enumerate(NAMES):
    th2 = THETA0.copy(); th2[j] *= 2.0
    thh = THETA0.copy(); thh[j] *= 0.5
    dc2, fc2 = cutoff_dc(th2)
    dch, fch = cutoff_dc(thh)
    print("%-9s | DC %.3f/%.3f | fc %.3f / %.3f Hz | fc 倍率 x%.2f / x%.2f"
          % (name, dc2 / dc0, dch / dc0, fc2, fch, fc2 / fc0, fch / fc0))
