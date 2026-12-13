"""exp02：MRG 频响可辨识性分析（Gutenkunst 式 FIM 谱）。

双缆（double-cable）模型，60 维（10 隔室 × 6 状态）。宏观参数 7 个：
    {g_Naf, g_Ks, g_Nap, C_my_eff, G_my_eff, g_ratio, a_um}
即电导 + 髓鞘电学 + 几何，不引入 tau 缩放（按 membrane_mrg.py 实际暴露参数）。

关键：灵敏度只算总项（扰动参数 -> 重新 warm-up 到稳态 -> 重新线性化）。
MRG 的「静息点」是 60 维稳态，不像 HH 是标量 V_rest，故不拆直接/间接项。

用法：python exp02_fim_mrg.py  （输出 figures/exp02/exp02_mrg_fim.npz + 打印谱）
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

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp02")
os.makedirs(FIG, exist_ok=True)

MRG_PARAM_NAMES = ["g_Naf", "g_Ks", "g_Nap", "C_my_eff", "G_my_eff", "g_ratio", "a_um"]
MRG_THETA0 = np.array([3000.0, 80.0, 10.0, 6.25e-4, 6.25e-3, 0.6, 1.7])
EPS = 1e-3


def build_mrg(theta, n_nodes=5, node_len_um=1.0):
    """参数化 MRG 双缆 RHS。返回 (N, is_node, rhs, C_a)。"""
    gNaf, gKs, gNap, Cmy, Gmy, gratio, a_um = theta
    prm = dict(MRG_PARAMS)
    prm["g_Naf"] = gNaf
    prm["g_Ks"] = gKs
    prm["g_Nap"] = gNap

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
    lengths = np.array(lengths)
    is_node = np.array(types, dtype=bool)
    N = len(lengths)

    a = a_um * 1e-4
    R_I = 35.4 / 1000.0
    rho_pa = RHO_PA / 1000.0
    gap = GAP_PA * 1e-4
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


def warmup(rhs, N):
    m0, h0, p0, s0 = mrg_steady_state(V_REST_MRG)
    y0 = np.concatenate([np.full(N, V_REST_MRG), np.zeros(N),
                         np.full(N, m0), np.full(N, h0), np.full(N, p0), np.full(N, s0)])
    sol = solve_ivp(lambda t, y: rhs(y), (0, 200), y0, method="BDF",
                    rtol=1e-8, atol=1e-8)
    return sol.y[:, -1]


def jacobian(rhs, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = rhs(y0)
    for i in range(n):
        y = y0.copy(); y[i] += eps
        J[:, i] = (rhs(y) - f0) / eps
    return J


def H_freq(A, B, C, freq):
    n = A.shape[0]
    I = np.eye(n)
    H = np.empty(len(freq), dtype=complex)
    for i, f in enumerate(freq):
        s = 1j * 2 * np.pi * f * 1e-3
        H[i] = (C @ np.linalg.solve(s * I - A, B))[0, 0]
    return H


def fim_from_sensitivity(S):
    Sreal = np.vstack([S.real, S.imag])
    return Sreal.T @ Sreal


# ---------------- 主流程 ----------------
freq = np.logspace(0.0, 3.0, 100)   # 1 Hz - 1 kHz

# 标称
N, is_node, rhs, C_a = build_mrg(MRG_THETA0)
yst = warmup(rhs, N)
A = jacobian(rhs, yst)
B = np.concatenate([1.0 / C_a, np.zeros(5 * N)]).reshape(-1, 1)
ic = N // 2
C = np.zeros(6 * N); C[ic] = 1.0; C[N + ic] = -1.0
C = C.reshape(1, -1)
H0 = H_freq(A, B, C, freq)
print("MRG N=%d compartments, state dim=%d" % (N, 6 * N))

P = len(MRG_THETA0)
S = np.zeros((len(freq), P), dtype=complex)
for j in range(P):
    th_p = MRG_THETA0.copy(); th_p[j] *= np.exp(EPS)
    th_m = MRG_THETA0.copy(); th_m[j] *= np.exp(-EPS)
    for sign, th in (("+", th_p), ("-", th_m)):
        Nt, is_nodet, rhst, C_at = build_mrg(th)
        ystt = warmup(rhst, Nt)
        At = jacobian(rhst, ystt)
        Bt = np.concatenate([1.0 / C_at, np.zeros(5 * Nt)]).reshape(-1, 1)
        Ct = np.zeros(6 * Nt); Ct[Nt // 2] = 1.0; Ct[Nt + Nt // 2] = -1.0
        Ct = Ct.reshape(1, -1)
        Ht = H_freq(At, Bt, Ct, freq)
        if sign == "+":
            Hp = Ht
        else:
            Hm = Ht
    S[:, j] = (Hp - Hm) / (2.0 * EPS) / H0
    print("  param %d/7 %s done" % (j + 1, MRG_PARAM_NAMES[j]))

FIM = fim_from_sensitivity(S)
evals, evecs = np.linalg.eigh(FIM)
order = np.argsort(evals)[::-1]
evals = evals[order]
evecs = evecs[:, order]

print("\nMRG FIM eigenvalue spectrum (lambda / lambda_1):")
for k in range(P):
    idx = np.argsort(-np.abs(evecs[:, k]))[:3]
    desc = ", ".join("%s=%+.3f" % (MRG_PARAM_NAMES[i], evecs[i, k]) for i in idx)
    print("  eig #%d  lambda=%.3e  | %s" % (k, evals[k] / evals[0], desc))

print("\nspan = 10^%.1f" % np.log10(evals[0] / evals[-1]))

# 桥接检查：g_ratio / C_my_eff 是否出现在刚向（前 3）
for name in ("g_ratio", "C_my_eff", "G_my_eff", "g_Naf"):
    i = MRG_PARAM_NAMES.index(name)
    top3 = max(abs(evecs[i, k]) for k in range(3))
    print("  %s: max |comp| in top-3 stiff dirs = %.3f  -> %s"
          % (name, top3, "IDENTIFIABLE" if top3 > 0.4 else "sloppy"))

np.savez(os.path.join(FIG, "exp02_mrg_fim.npz"),
         THETA0=MRG_THETA0, PARAM_NAMES=np.array(MRG_PARAM_NAMES),
         freq=freq, H0=H0, S=S, FIM=FIM, evals=evals, evecs=evecs)
print("\nsaved ->", os.path.join(FIG, "exp02_mrg_fim.npz"))
