"""exp01 RLC 图：HH 等效 RLC 电路 + 电容滞后 / 电感超前。

面板1：HH 线性化后的等效电路 C_m ‖ g_rest ‖ L（电感来自门控滞后）。
面板2：电容 C —— 电压滞后电流（I 超前 V 90°）。
面板3：电感 L —— 电压超前电流（V 超前 I 90°）。

用法：python exp01_rlc.py  （输出 exp01_rlc.png）
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)

fig = plt.figure(figsize=(13, 4.2))

# ---- 面板 1：RLC 等效电路 ----
ax1 = fig.add_subplot(1, 3, 1)
ax1.set_xlim(0, 10); ax1.set_ylim(0, 6); ax1.axis("off")
ax1.plot([1, 9], [5, 5], "k-", lw=2)
ax1.plot([1, 9], [1, 1], "k-", lw=2)
# 电容 C_m（两条竖线）
ax1.plot([2.5, 2.5], [5, 3.6], "k-", lw=2)
ax1.plot([2.0, 3.0], [3.6, 3.6], "k-", lw=2)
ax1.plot([2.0, 3.0], [2.4, 2.4], "k-", lw=2)
ax1.plot([2.5, 2.5], [2.4, 1], "k-", lw=2)
ax1.text(2.5, 4.4, "$C_m$", fontsize=13, ha="center")
ax1.text(2.5, 0.6, "membrane\ncapacitance", fontsize=9, ha="center")
# 电阻 g_rest（方框）
ax1.plot([5, 5], [5, 3.6], "k-", lw=2)
ax1.add_patch(plt.Rectangle((4.6, 2.6), 0.8, 1.0, fill=False, lw=2))
ax1.plot([5, 5], [2.6, 1], "k-", lw=2)
ax1.text(5, 3.1, "$g$", fontsize=13, ha="center")
ax1.text(5, 0.6, "passive\nconductance", fontsize=9, ha="center")
# 电感 L（线圈，用半圆）
ax1.plot([7.5, 7.5], [5, 4.2], "k-", lw=2)
for i in range(3):
    ax1.add_patch(Arc((7.5, 3.5 - i * 0.55), 1.0, 0.55, theta1=180, theta2=360, lw=2))
ax1.plot([7.5, 7.5], [1.35, 1], "k-", lw=2)
ax1.text(8.3, 3.0, "$L$", fontsize=13)
ax1.text(7.5, 0.6, "ion-channel\ninductance", fontsize=9, ha="center")
ax1.set_title("(a) HH linearized = parallel RLC", fontsize=11)

# ---- 面板 2：电容 → 电压滞后 ----
ax2 = fig.add_subplot(1, 3, 2)
t = np.linspace(0, 2 * np.pi, 200)
I = np.sin(t)                 # 电流
Vc = np.sin(t - np.pi / 2)    # 电容电压 = 电流滞后 90°
ax2.plot(t, I, "b-", lw=2, label="current I")
ax2.plot(t, Vc, "r--", lw=2, label="voltage V")
ax2.set_xticks([]); ax2.set_yticks([])
ax2.set_title("(b) Capacitor C:\nV lags I (current leads)", fontsize=11)
ax2.legend(fontsize=9, loc="upper right")
ax2.axhline(0, color="gray", lw=0.5)

# ---- 面板 3：电感 → 电压超前 ----
ax3 = fig.add_subplot(1, 3, 3)
Vl = np.sin(t + np.pi / 2)    # 电感电压 = 电流超前 90°
ax3.plot(t, I, "b-", lw=2, label="current I")
ax3.plot(t, Vl, "r--", lw=2, label="voltage V")
ax3.set_xticks([]); ax3.set_yticks([])
ax3.set_title("(c) Inductor L:\nV leads I (current lags)", fontsize=11)
ax3.legend(fontsize=9, loc="upper right")
ax3.axhline(0, color="gray", lw=0.5)

fig.suptitle("HH resonance as RLC: membrane C (lag) + ion-channel L (lead) cancel at resonance",
             fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_rlc.png"), dpi=150)
plt.close(fig)
print("figure ->", os.path.join(FIG, "exp01_rlc.png"))
