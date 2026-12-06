"""exp01：HH 膜小信号线性化 → 真实传递函数 H(s) → Bode。

在静息点对 HH 四维方程 (V,m,h,n) 做泰勒展开，数值求雅可比 A，
再由 H(s) = C (sI-A)^-1 B 得到「电流 → 膜电位」的真实线性化频响。
对比：完整 HH（含门控）vs 被动膜（门控冻结），看门控是否引入谐振。

用法：python exp01_linearize_hh.py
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
from pzneuro.neural.membrane_hh import (ion_current, gate_rhs, steady_state,
                                        V_REST, HH_PARAMS)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)

C_m = 1.0  # µF/cm²


def rhs(y):
    """HH 四维 RHS（无输入），y = [V, m, h, n]。"""
    V, m, h, n = y
    i_ion = ion_current(V, m, h, n)
    dm, dh, dn = gate_rhs(V, m, h, n)
    return np.array([-i_ion / C_m, dm, dh, dn])


def jacobian(f, y0, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0 = f(y0)
    for i in range(n):
        y = y0.copy()
        y[i] += eps
        J[:, i] = (f(y) - f0) / eps
    return J


# ---- 静息点 ----
m0, h0, n0 = steady_state(V_REST)
y0 = np.array([V_REST, m0, h0, n0])
print("rest state V=%.1f m=%.4f h=%.4f n=%.4f" % (V_REST, m0, h0, n0))

# ---- 完整 HH 线性化 ----
A = jacobian(rhs, y0)
B = np.array([1.0 / C_m, 0.0, 0.0, 0.0])   # 输入电流 → dV/dt
Cvec = np.array([1.0, 0.0, 0.0, 0.0])       # 输出 V

# ---- 被动膜（门控冻结在静息值，即只留电容+静息电导）----
g_pass = (HH_PARAMS["g_Na"] * m0**3 * h0
          + HH_PARAMS["g_K"] * n0**4
          + HH_PARAMS["g_L"])               # 静息电导
print("rest conductance g_pass = %.4f mS/cm^2 (passive cutoff ~%.1f Hz)"
      % (g_pass, g_pass / (2 * np.pi * C_m) * 1000))

# ---- 频响 ----
freq = np.logspace(0, 5, 2000)              # 1 Hz ~ 100 kHz
H_full = np.empty_like(freq, dtype=complex)
for i, f in enumerate(freq):
    s = 1j * 2 * np.pi * f * 1e-3           # Hz -> rad/ms（时间单位 ms）
    H_full[i] = Cvec @ np.linalg.solve(s * np.eye(4) - A, B)

# 被动膜 H = 1/(g_pass + s C_m)
H_pass = 1.0 / (g_pass + 1j * 2 * np.pi * freq * 1e-3 * C_m)

# ---- Bode ----
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog(freq, np.abs(H_full), label="HH full (with gating)", lw=2.2, color="C0")
ax.loglog(freq, np.abs(H_pass), label="HH passive (gating frozen)", lw=1.5,
          color="gray", ls="--")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("|H(f)|  (mV per µA/cm²)")
ax.set_title("HH membrane: linearized transfer function V/I")
ax.legend()
ax.grid(alpha=0.3, which="both")
ax.set_ylim([1e-3, 10])
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_linearize_hh.png"), dpi=150)
plt.close(fig)

# ---- 打印关键点 ----
print("\n|H(f)| 关键点：")
for fq in (1.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0):
    i = int(np.argmin(np.abs(freq - fq)))
    print("  %6.0f Hz  |H| = %.4f" % (fq, np.abs(H_full[i])))

# 找谐振峰（低频段内是否有局部极大）
i_peak = int(np.argmax(np.abs(H_full)))
print("全局峰值 @ %.1f Hz (|H|=%.4f)" % (freq[i_peak], np.abs(H_full[i_peak])))
print("figure ->", os.path.join(FIG, "exp01_linearize_hh.png"))
