"""exp01 RLC 图（2×2）：HH 等效 RLC 电路 + 电容滞后 + 电感超前 + 并联谐振电流相消。

(a) 线性化后的并联 RLC：C_m ‖ g ‖ (R_x + L_x) 串联支路。
(b) 电容 C —— 电压滞后电流 90°（单元件）。
(c) 电感 L —— 电压超前电流 90°（单元件）。
(d) 并联谐振 ω0：容性电流 I_C 与感性电流 I_L 大小相等方向相反，I_C+I_L=0
    → 总电流 I_total = I_R（与 V 同相）→ Z = R（最大）。

注：ω0 = 1/sqrt(LC) 是理想公式（忽略 R_x）；真实谐振频率 ~61 Hz 由数值线性化给出（含 R_x）。

用法：python exp01_rlc.py  （输出 figures/exp01/exp01_rlc.png，覆盖原图）
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp01")
os.makedirs(FIG, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

# ---- (a) 并联 RLC 电路（C_m ‖ g ‖ R_x+L_x）----
ax = axes[0, 0]
ax.set_xlim(0, 12); ax.set_ylim(0, 6.5); ax.axis("off")
ax.plot([2, 11], [5, 5], "k-", lw=2)          # 上母线
ax.plot([2, 11], [1, 1], "k-", lw=2)          # 下母线
# 电容 C_m
ax.plot([3.0, 3.0], [5, 3.8], "k-", lw=2)
ax.plot([2.3, 3.7], [3.8, 3.8], "k-", lw=2.5)
ax.plot([2.3, 3.7], [2.2, 2.2], "k-", lw=2.5)
ax.plot([3.0, 3.0], [2.2, 1], "k-", lw=2)
ax.text(3.0, 4.55, "$C_m$", fontsize=13, ha="center")
# 电阻 g（锯齿）
ax.plot([6.0, 6.0], [5, 4.4], "k-", lw=2)
ax.plot([5.7, 6.3], [4.4, 4.0], "k-", lw=2)
ax.plot([6.3, 5.7], [4.0, 3.6], "k-", lw=2)
ax.plot([5.7, 6.3], [3.6, 3.2], "k-", lw=2)
ax.plot([6.3, 5.7], [3.2, 2.8], "k-", lw=2)
ax.plot([5.7, 6.3], [2.8, 2.4], "k-", lw=2)
ax.plot([6.0, 6.0], [2.4, 1], "k-", lw=2)
ax.text(6.0, 4.85, "$g$", fontsize=13, ha="center")
# RL 支路：R_x + L_x 串联（小电阻 + 线圈）
ax.plot([9.0, 9.0], [5, 4.35], "k-", lw=2)
ax.plot([8.7, 9.3], [4.35, 4.0], "k-", lw=2)
ax.plot([9.3, 8.7], [4.0, 3.65], "k-", lw=2)
for i in range(2):
    ax.add_patch(Arc((9.0, 3.0 - i * 0.55), 1.0, 0.55, theta1=180, theta2=360, lw=2))
ax.plot([9.0, 9.0], [1.85, 1], "k-", lw=2)
ax.text(10.15, 4.3, "$R_x$", fontsize=11)
ax.text(10.15, 2.6, "$L_x$", fontsize=11)
# 图例（下方，避免重叠）
ax.text(3.0, 0.45, "$C_m$", fontsize=12, ha="center")
ax.text(6.0, 0.45, "$g$", fontsize=12, ha="center")
ax.text(9.0, 0.45, "$R_x{+}L_x$", fontsize=12, ha="center")
ax.set_title("(a) Linearized HH = parallel RLC\n($C_m \\parallel g \\parallel (R_x{+}L_x)$)", fontsize=11, pad=12)

# ---- (b) 电容：电压滞后 ----
ax = axes[0, 1]
t = np.linspace(0, 2 * np.pi, 400)
I = np.sin(t)
Vc = np.sin(t - np.pi / 2)
ax.plot(t, I, "b-", lw=2, label="current $I$")
ax.plot(t, Vc, "r--", lw=2, label="voltage $V$")
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("(b) Capacitor $C_m$:  $V$ lags $I$ by 90°", fontsize=11, pad=10)
ax.legend(fontsize=9, loc="upper right")
ax.axhline(0, color="gray", lw=0.5)

# ---- (c) 电感：电压超前 ----
ax = axes[1, 0]
Vl = np.sin(t + np.pi / 2)
ax.plot(t, I, "b-", lw=2, label="current $I$")
ax.plot(t, Vl, "r--", lw=2, label="voltage $V$")
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("(c) Inductor $L$:  $V$ leads $I$ by 90°", fontsize=11, pad=10)
ax.legend(fontsize=9, loc="upper right")
ax.axhline(0, color="gray", lw=0.5)

# ---- (d) 并联谐振：电流相消 ----
ax = axes[1, 1]
Ic = np.cos(t)      # 容性电流（超前 V 90°）
Il = -np.cos(t)     # 感性电流（滞后 V 90°）
ax.plot(t, Ic, "C0-", lw=2, label="capacitive current $I_C$ (lead)")
ax.plot(t, Il, "C1-", lw=2, label="inductive current $I_L$ (lag)")
ax.axhline(0, color="C3", lw=2, ls=":", label="sum $I_C+I_L=0$")
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("(d) Parallel resonance: $I_C + I_L = 0$", fontsize=11, pad=10)
ax.legend(fontsize=8.5, loc="upper right")
ax.text(0.5, -0.34,
        "at $\\omega_0$:  $I_C=-I_L$  (cancel)\n$\\Rightarrow I_{total}=I_R$, in phase with $V$\n$\\Rightarrow Z=R$ (maximum) — resonance",
        transform=ax.transAxes, fontsize=9, ha="center", va="top", color="0.2",
        bbox=dict(boxstyle="round,pad=0.4", fc="0.96", ec="C3"))

fig.suptitle("HH as a parallel RLC: the capacitive current (lead) and inductive current (lag) cancel at $\\omega_0$",
             fontsize=12)
fig.text(0.5, 0.005,
         "$\\omega_0 = 1/\\sqrt{LC}$  (ideal, neglecting $R_x$); the actual resonance (~61 Hz) comes from the numerical linearization and includes $R_x$",
         ha="center", fontsize=8.5, color="0.4")
fig.tight_layout(rect=[0, 0.03, 1, 0.96])
fig.savefig(os.path.join(FIG, "exp01_rlc.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_rlc.png"))
