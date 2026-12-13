"""exp02 ε 收敛验证：判断弱特征值（HH rank 6-7 / MRG rank 4-5）是真是假。

中心差分敏感度的截断误差 ~ eps^2、舍入误差 ~ 1e-16/eps。
判据：某个特征值随 eps 减小而收敛 -> 真；随 eps 减小而持续下降 -> 数值假象。

用法：python exp02_eps_convergence.py
"""
import os
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
                                          mrg_steady_state, V_REST_MRG, MRG_PARAMS,
                                          C_NODE, C_AXOLEMMA, RHO_PA, GAP_PA)


# ================= HH =================
PARAM_NAMES = ["C_m", "g_Na", "g_K", "g_L", "E_Na", "E_K", "E_L",
               "tau_h_scale", "tau_n_scale"]
THETA0 = np.array([1.0, 120.0, 36.0, 0.3, 50.0, -77.0, -54.4, 1.0, 1.0])


def _am(V): return 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))
def _bm(V): return 4.0 * np.exp(-(V + 65.0) / 18.0)
def _ah(V, th): return (0.07 * np.exp(-(V + 65.0) / 20.0)) / th
def _bh(V, th): return (1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))) / th
def _an(V, tn): return (0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))) / tn
def _bn(V, tn): return (0.125 * np.exp(-(V + 65.0) / 80.0)) / tn


def unpack(th):
    return th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8]


def hh_steady(V, th):
    _, _, _, _, _, _, _, th_s, tn_s = unpack(th)
    return (_am(V) / (_am(V) + _bm(V)),
            _ah(V, th_s) / (_ah(V, th_s) + _bh(V, th_s)),
            _an(V, tn_s) / (_an(V, tn_s) + _bn(V, tn_s)))


def hh_ion(V, m, h, n, th):
    Cm, gNa, gK, gL, ENa, EK, EL, _, _ = unpack(th)
    return (gNa * m**3 * h * (V - ENa) + gK * n**4 * (V - EK) + gL * (V - EL))


def hh_rest(th):
    def f(V):
        m, h, n = hh_steady(V, th)
        return hh_ion(V, m, h, n, th)
    return brentq(f, -100.0, 20.0)


def hh_rhs(y, th):
    Cm, gNa, gK, gL, ENa, EK, EL, th_s, tn_s = unpack(th)
    V, m, h, n = y
    i = hh_ion(V, m, h, n, th)
    return np.array([-i / Cm,
                     _am(V) * (1 - m) - _bm(V) * m,
                     _ah(V, th_s) * (1 - h) - _bh(V, th_s) * h,
                     _an(V, tn_s) * (1 - n) - _bn(V, tn_s) * n])


def hh_jac(y0, th, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = hh_rhs(y0, th)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (hh_rhs(y, th) - f0) / eps
    return J


def hh_linearize(th):
    rest = hh_rest(th)
    m0, h0, n0 = hh_steady(rest, th)
    A = hh_jac(np.array([rest, m0, h0, n0]), th)
    return A, np.array([1.0 / th[0], 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])


def hh_H(A, B, C, freq):
    H = np.empty(len(freq), dtype=complex)
    I4 = np.eye(4)
    for i, f in enumerate(freq):
        s = 1j * 2 * np.pi * f * 1e-3
        H[i] = C @ np.linalg.solve(s * I4 - A, B)
    return H


def hh_spectrum(eps):
    freq = np.logspace(0.0, 3.0, 200)
    A0, B0, Cv0 = hh_linearize(THETA0)
    H0 = hh_H(A0, B0, Cv0, freq)
    P = len(THETA0)
    S = np.zeros((len(freq), P), dtype=complex)
    for j in range(P):
        th_p = THETA0.copy(); th_p[j] *= np.exp(eps)
        th_m = THETA0.copy(); th_m[j] *= np.exp(-eps)
        A_p, B_p, C_p = hh_linearize(th_p)
        A_m, B_m, C_m_ = hh_linearize(th_m)
        Hp = hh_H(A_p, B_p, C_p, freq)
        Hm = hh_H(A_m, B_m, C_m_, freq)
        S[:, j] = (Hp - Hm) / (2.0 * eps) / H0
    Sreal = np.vstack([S.real, S.imag])
    FIM = Sreal.T @ Sreal
    evals = np.maximum(np.linalg.eigvalsh(FIM), 0.0)[::-1]
    return evals / evals[0]


# ================= MRG =================
MRG_NAMES = ["g_Naf", "g_Ks", "g_Nap", "C_my_eff", "G_my_eff", "g_ratio", "a_um"]
MRG_THETA0 = np.array([3000.0, 80.0, 10.0, 6.25e-4, 6.25e-3, 0.6, 1.7])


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


def mrg_warmup(rhs, N):
    m0, h0, p0, s0 = mrg_steady_state(V_REST_MRG)
    y0 = np.concatenate([np.full(N, V_REST_MRG), np.zeros(N),
                         np.full(N, m0), np.full(N, h0), np.full(N, p0), np.full(N, s0)])
    sol = solve_ivp(lambda t, y: rhs(y), (0, 200), y0, method="BDF",
                    rtol=1e-8, atol=1e-8)
    return sol.y[:, -1]


def mrg_jac(rhs, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = rhs(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (rhs(y) - f0) / eps
    return J


def mrg_H(A, B, C, freq):
    n = A.shape[0]
    I = np.eye(n)
    H = np.empty(len(freq), dtype=complex)
    for i, f in enumerate(freq):
        s = 1j * 2 * np.pi * f * 1e-3
        H[i] = (C @ np.linalg.solve(s * I - A, B))[0, 0]
    return H


def mrg_spectrum(eps):
    freq = np.logspace(0.0, 3.0, 100)
    N, is_node, rhs, C_a = build_mrg(MRG_THETA0)
    yst = mrg_warmup(rhs, N)
    A = mrg_jac(rhs, yst)
    B = np.concatenate([1.0 / C_a, np.zeros(5 * N)]).reshape(-1, 1)
    ic = N // 2
    C = np.zeros(6 * N); C[ic] = 1.0; C[N + ic] = -1.0
    C = C.reshape(1, -1)
    H0 = mrg_H(A, B, C, freq)
    P = len(MRG_THETA0)
    S = np.zeros((len(freq), P), dtype=complex)
    for j in range(P):
        th_p = MRG_THETA0.copy(); th_p[j] *= np.exp(eps)
        th_m = MRG_THETA0.copy(); th_m[j] *= np.exp(-eps)
        for sign, th in (("+", th_p), ("-", th_m)):
            Nt, is_nodet, rhst, C_at = build_mrg(th)
            ystt = mrg_warmup(rhst, Nt)
            At = mrg_jac(rhst, ystt)
            Bt = np.concatenate([1.0 / C_at, np.zeros(5 * Nt)]).reshape(-1, 1)
            Ct = np.zeros(6 * Nt); Ct[Nt // 2] = 1.0; Ct[Nt + Nt // 2] = -1.0
            Ct = Ct.reshape(1, -1)
            Ht = mrg_H(At, Bt, Ct, freq)
            if sign == "+":
                Hp = Ht
            else:
                Hm = Ht
        S[:, j] = (Hp - Hm) / (2.0 * eps) / H0
    Sreal = np.vstack([S.real, S.imag])
    FIM = Sreal.T @ Sreal
    evals = np.maximum(np.linalg.eigvalsh(FIM), 0.0)[::-1]
    return evals / evals[0]


# ================= 运行 =================
print("================ HH epsilon convergence ================")
hh_eps = [1e-3, 1e-4, 1e-5, 1e-6]
hh = {e: hh_spectrum(e) for e in hh_eps}
hdr = "rank | " + " | ".join("eps=%.0e" % e for e in hh_eps)
print(hdr)
for k in range(9):
    row = " %3d  | " % (k + 1) + " | ".join("%.2e" % hh[e][k] for e in hh_eps)
    print(row)

print("\n================ MRG epsilon convergence ================")
mrg_eps = [1e-3, 1e-4, 1e-5]
mrg = {e: mrg_spectrum(e) for e in mrg_eps}
print("rank | " + " | ".join("eps=%.0e" % e for e in mrg_eps))
for k in range(7):
    row = " %3d  | " % (k + 1) + " | ".join("%.2e" % mrg[e][k] for e in mrg_eps)
    print(row)
