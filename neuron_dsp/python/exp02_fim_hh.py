"""exp02：HH 频响可辨识性分析（Gutenkunst 式 FIM 谱）。

问题：HH 膜的「电流 -> 电压」频响 H(s) 能反演哪些参数方向（刚），哪些方向 sloppy？
方法：在 log 参数空间做中心差分敏感度 S_ij = d ln H(f_i) / d ln theta_j，
      FIM = [Re S; Im S]^T [Re S; Im S]，特征分解得刚/散方向。

关键实现：
    - 静息点随参数重解（brentq），并拆「直接项（固定标称静息点）vs 间接项（静息点移动）」。
    - 观测加权 = ln H（=1/|H|^2 权重），实虚部同权重。
    - tau 拆成 tau_h_scale / tau_n_scale 两个独立缩放，保留谐振形状的二维结构。
      （m 门不缩放，只缩放慢门控 h/n。）

用法：python exp02_fim_hh.py
     输出 figures/exp02/exp02_eigval_spectrum.png、exp02_eigvec.png、exp02_hh_fim.npz
"""
import os
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp02")
os.makedirs(FIG, exist_ok=True)

# ---------------- 参数集（9 参数，log 空间敏感度） ----------------
PARAM_NAMES = ["C_m", "g_Na", "g_K", "g_L", "E_Na", "E_K", "E_L",
               "tau_h_scale", "tau_n_scale"]
THETA0 = np.array([1.0, 120.0, 36.0, 0.3, 50.0, -77.0, -54.4, 1.0, 1.0])
EPS = 1e-3   # 中心差分步长（log 参数空间）
IDX = {name: i for i, name in enumerate(PARAM_NAMES)}


# ---------------- HH 门控速率（h/n 带独立时间常数缩放，m 不缩放） ----------------
def _am(V):
    return 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))


def _bm(V):
    return 4.0 * np.exp(-(V + 65.0) / 18.0)


def _ah(V, th):
    return (0.07 * np.exp(-(V + 65.0) / 20.0)) / th


def _bh(V, th):
    return (1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))) / th


def _an(V, tn):
    return (0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))) / tn


def _bn(V, tn):
    return (0.125 * np.exp(-(V + 65.0) / 80.0)) / tn


def unpack(th):
    Cm, gNa, gK, gL, ENa, EK, EL, th_s, tn_s = th
    return Cm, gNa, gK, gL, ENa, EK, EL, th_s, tn_s


def steady_state(V, th):
    """V 处平衡门变量 (m_inf, h_inf, n_inf)。x_inf 不受 tau 缩放影响。"""
    _, _, _, _, _, _, _, th_s, tn_s = unpack(th)
    m = _am(V) / (_am(V) + _bm(V))
    h = _ah(V, th_s) / (_ah(V, th_s) + _bh(V, th_s))
    n = _an(V, tn_s) / (_an(V, tn_s) + _bn(V, tn_s))
    return m, h, n


def ion_current(V, m, h, n, th):
    Cm, gNa, gK, gL, ENa, EK, EL, _, _ = unpack(th)
    return (gNa * m**3 * h * (V - ENa)
            + gK * n**4 * (V - EK)
            + gL * (V - EL))


def rest_potential(th):
    """重解静息点：I_ion(V, x_inf(V)) = 0，区间 [-100, 20] mV。"""
    def f(V):
        m, h, n = steady_state(V, th)
        return ion_current(V, m, h, n, th)
    return brentq(f, -100.0, 20.0)


def rhs(y, th):
    Cm, gNa, gK, gL, ENa, EK, EL, th_s, tn_s = unpack(th)
    V, m, h, n = y
    i = ion_current(V, m, h, n, th)
    dV = -i / Cm
    dm = _am(V) * (1.0 - m) - _bm(V) * m
    dh = _ah(V, th_s) * (1.0 - h) - _bh(V, th_s) * h
    dn = _an(V, tn_s) * (1.0 - n) - _bn(V, tn_s) * n
    return np.array([dV, dm, dh, dn])


def jacobian(y0, th, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = rhs(y0, th)
    for i in range(n):
        y = y0.copy()
        y[i] += eps
        J[:, i] = (rhs(y, th) - f0) / eps
    return J


def linearize(th, rest=None):
    """在静息点线性化 -> (A, B, C)。rest=None 时重解静息点。"""
    if rest is None:
        rest = rest_potential(th)
    m0, h0, n0 = steady_state(rest, th)
    y0 = np.array([rest, m0, h0, n0])
    A = jacobian(y0, th)
    Cm = th[0]
    B = np.array([1.0 / Cm, 0.0, 0.0, 0.0])
    Cvec = np.array([1.0, 0.0, 0.0, 0.0])
    return A, B, Cvec


def H_freq(A, B, Cvec, freq):
    H = np.empty(len(freq), dtype=complex)
    I4 = np.eye(4)
    for i, f in enumerate(freq):
        s = 1j * 2.0 * np.pi * f * 1e-3   # Hz -> rad/ms（时间单位 ms）
        H[i] = Cvec @ np.linalg.solve(s * I4 - A, B)
    return H


def fim_from_sensitivity(S):
    """S: N x P 复敏感度 dlnH/dln theta。返回 P x P FIM。"""
    Sreal = np.vstack([S.real, S.imag])   # 2N x P
    return Sreal.T @ Sreal


def eig_descend(F):
    evals, evecs = np.linalg.eigh(F)
    order = np.argsort(evals)[::-1]
    return evals[order], evecs[:, order]


def describe(vec, top=3):
    idx = np.argsort(-np.abs(vec))[:top]
    return ", ".join("%s=%+.3f" % (PARAM_NAMES[i], vec[i]) for i in idx)


# ---------------- 频响 & 灵敏度（主分析 1 Hz - 1 kHz） ----------------
freq_main = np.logspace(0.0, 3.0, 200)

rest0 = rest_potential(THETA0)
A0, B0, Cv0 = linearize(THETA0, rest=rest0)
H0 = H_freq(A0, B0, Cv0, freq_main)
print("nominal rest V0 = %.3f mV" % rest0)

P = len(THETA0)
S_total = np.zeros((len(freq_main), P), dtype=complex)
S_direct = np.zeros((len(freq_main), P), dtype=complex)

for j in range(P):
    th_p = THETA0.copy()
    th_p[j] *= np.exp(EPS)
    th_m = THETA0.copy()
    th_m[j] *= np.exp(-EPS)

    # 总项：重解静息点再线性化
    A_p, B_p, C_p = linearize(th_p)
    A_m, B_m, C_m_ = linearize(th_m)
    Hp = H_freq(A_p, B_p, C_p, freq_main)
    Hm = H_freq(A_m, B_m, C_m_, freq_main)
    S_total[:, j] = (Hp - Hm) / (2.0 * EPS) / H0

    # 直接项：固定标称静息点（隔离静息点移动的间接效应）
    A_pd, B_pd, C_pd = linearize(th_p, rest=rest0)
    A_md, B_md, C_md = linearize(th_m, rest=rest0)
    Hpd = H_freq(A_pd, B_pd, C_pd, freq_main)
    Hmd = H_freq(A_md, B_md, C_md, freq_main)
    S_direct[:, j] = (Hpd - Hmd) / (2.0 * EPS) / H0

S_indirect = S_total - S_direct

FIM = fim_from_sensitivity(S_total)
evals, evecs = eig_descend(FIM)
FIM_direct = fim_from_sensitivity(S_direct)
evals_d, evecs_d = eig_descend(FIM_direct)

# ---------------- 6 条 sanity check ----------------
print("\n================ exp02 sanity checks ================")
iNa, iENa = IDX["g_Na"], IDX["E_Na"]
iC = IDX["C_m"]
iTh, iTn = IDX["tau_h_scale"], IDX["tau_n_scale"]

# check 1: C_m 落前 3 刚向
top3 = set(np.argsort(-np.abs(evecs[iC, :3])))
c_in_top3 = any(abs(evecs[iC, k]) > 0.4 for k in range(3))
print("[1] C_m in top-3 stiff dirs: %s  (C_m comps top3 = %s)"
      % ("PASS" if c_in_top3 else "WARN",
         ", ".join("%.2f" % evecs[iC, k] for k in range(3))))

# check 2: 谱跨度 >= 3 数量级 + 无断崖
span = evals[0] / evals[-1]
gaps = [evals[k] / evals[k + 1] for k in range(P - 1)]
max_gap = max(gaps)
print("[2] eigenvalue span = 10^%.1f (>=3 orders: %s); max adjacent gap = 10^%.1f"
      % (np.log10(span), "PASS" if span >= 1e3 else "WARN", np.log10(max_gap)))

# check 3: tau_h/tau_n 出现在刚向（前 4 特征向量之一）
tau_stiff = any(abs(evecs[iTh, k]) + abs(evecs[iTn, k]) > 0.3 for k in range(4))
print("[3] tau_h/tau_n in stiff subspace (top-4): %s" % ("PASS" if tau_stiff else "WARN"))

# check 4: g_Na <-> E_Na 同向反号（互偿）
comp = None
best = 0.0
for k in range(P):
    a, b = evecs[iNa, k], evecs[iENa, k]
    if a * b < 0 and abs(a) + abs(b) > best:
        best = abs(a) + abs(b)
        comp = k
if comp is not None:
    print("[4] g_Na<->E_Na compensate (opposite sign): PASS (eigvec #%d: g_Na=%+.3f E_Na=%+.3f)"
          % (comp, evecs[iNa, comp], evecs[iENa, comp]))
else:
    print("[4] g_Na<->E_Na compensate: WARN (no opposite-sign pair found)")

# check 5: 直接项 vs 总项 谱显著不同
# 比较两者特征值谱的相对变化（对每个特征值算 |log10(lam_d/lam)|）
rel_change = np.abs(np.log10(evals_d / evals))
print("[5] direct-only vs +indirect spectrum differs: %s (median |dlog10 lam| = %.2f)"
      % ("PASS" if np.median(rel_change) > 0.2 else "WARN", np.median(rel_change)))

# check 6: 换频段谱定性一致（10 Hz - 200 Hz）
freq_narrow = np.logspace(1.0, np.log10(200.0), 100)
H0n = H_freq(A0, B0, Cv0, freq_narrow)
S_narrow = np.zeros((len(freq_narrow), P), dtype=complex)
for j in range(P):
    th_p = THETA0.copy(); th_p[j] *= np.exp(EPS)
    th_m = THETA0.copy(); th_m[j] *= np.exp(-EPS)
    A_p, B_p, C_p = linearize(th_p)
    A_m, B_m, C_m_ = linearize(th_m)
    Hp = H_freq(A_p, B_p, C_p, freq_narrow)
    Hm = H_freq(A_m, B_m, C_m_, freq_narrow)
    S_narrow[:, j] = (Hp - Hm) / (2.0 * EPS) / H0n
FIM_narrow = fim_from_sensitivity(S_narrow)
evals_n, _ = eig_descend(FIM_narrow)
# 比较两频段归一化谱的 Spearman 秩相关（形状）
from scipy.stats import spearmanr
rho, _ = spearmanr(np.log10(evals), np.log10(evals_n))
print("[6] band 1-1k vs 10-200 spectrum shape consistent: %s (log-lambda rank corr = %.3f)"
      % ("PASS" if rho > 0.8 else "WARN", rho))
print("=====================================================\n")

# ---------------- 打印特征向量结构 ----------------
print("FIM eigenvalue spectrum (lambda / lambda_1):")
for k in range(P):
    print("  eig #%d  lambda=%.3e  | %s" % (k, evals[k] / evals[0], describe(evecs[:, k])))

# ---------------- 图 1：特征值谱 ----------------
fig, ax = plt.subplots(figsize=(7.0, 4.5))
rank = np.arange(1, P + 1)
ax.semilogy(rank, evals / evals[0], "o-", color="C0", lw=2.0, ms=7)
ax.set_xlabel("rank")
ax.set_ylabel(r"$\lambda / \lambda_1$")
ax.set_title("HH frequency-response FIM eigenvalue spectrum (sloppiness)")
ax.set_xticks(rank)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp02_eigval_spectrum.png"), dpi=150)
plt.close(fig)

# ---------------- 图 2：特征向量（最刚 vs g_Na<->E_Na 互偿） ----------------
if comp is None:
    comp = P - 1
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2))
x = np.arange(P)
axes[0].bar(x, evecs[:, 0], color="C0")
axes[0].axhline(0, color="k", lw=0.6)
axes[0].set_xticks(x); axes[0].set_xticklabels(PARAM_NAMES, rotation=45, ha="right")
axes[0].set_ylabel("component")
axes[0].set_title("strongly identifiable eigenvector $v_1$ (rest potential)")
axes[0].grid(alpha=0.3, axis="y")

axes[1].bar(x, evecs[:, 6], color="C3")
axes[1].axhline(0, color="k", lw=0.6)
axes[1].set_xticks(x); axes[1].set_xticklabels(PARAM_NAMES, rotation=45, ha="right")
axes[1].set_title("weakly identifiable eigenvector $v_7$ (g_Na, coupled)")
axes[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp02_eigvec.png"), dpi=150)
plt.close(fig)

# ---------------- 存数据供 exp02_ellipse/ensemble 复用 ----------------
np.savez(os.path.join(FIG, "exp02_hh_fim.npz"),
         THETA0=THETA0, PARAM_NAMES=np.array(PARAM_NAMES),
         freq=freq_main, H0=H0, rest0=rest0,
         S_total=S_total, S_direct=S_direct, S_indirect=S_indirect,
         FIM=FIM, evals=evals, evecs=evecs)

print("figures ->")
print("  %s" % os.path.join(FIG, "exp02_eigval_spectrum.png"))
print("  %s" % os.path.join(FIG, "exp02_eigvec.png"))
print("  %s" % os.path.join(FIG, "exp02_hh_fim.npz"))
