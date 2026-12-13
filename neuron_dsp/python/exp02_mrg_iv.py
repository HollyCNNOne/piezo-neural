"""exp02 §4 图（增强版）：MRG 单节点 I-V 曲线（双稳态 + 危险区）+ FIM 谱 ε 跳变（异常区 + 噪声底线）。

用法：python exp02_mrg_iv.py  （输出 figures/exp02/exp02_mrg_iv.png、exp02_mrg_eps.png）
"""
import os
import sys
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pzneuro.neural.membrane_mrg import mrg_ion_current, mrg_steady_state

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp02")
os.makedirs(FIG, exist_ok=True)

# ============ 图：单节点 I-V 曲线（双稳态 + 危险区 + 误差棒 + 悬崖） ============
V = np.linspace(-95.0, -45.0, 800)
ivals = np.empty_like(V)
for i, v in enumerate(V):
    m, h, p, s = mrg_steady_state(np.array([v]))
    ivals[i] = mrg_ion_current(np.array([v]), m, h, p, s, np.array([True]))[0]

m, h, p, s = mrg_steady_state(np.array([-76.2]))
i_rest = mrg_ion_current(np.array([-76.2]), m, h, p, s, np.array([True]))[0]

fig, ax = plt.subplots(figsize=(6.4, 4.6))
yrange = ivals.max() - ivals.min()

# Danger Zone（浅红半透明带 + 红色虚线边框，更醒目）
ax.axvspan(-85.0, -75.0, color="red", alpha=0.15, zorder=0)
ax.axvline(-85.0, color="red", ls=":", lw=1.0, alpha=0.6, zorder=1)
ax.axvline(-75.0, color="red", ls=":", lw=1.0, alpha=0.6, zorder=1)
ax.text(-80.0, ivals.max() * 0.82, "危险区 (Danger Zone)", fontsize=9,
        color="#c0392b", ha="center", alpha=0.85)

ax.plot(V, ivals, "k-", lw=2.0)
ax.axhline(0.0, color="gray", lw=0.6, zorder=1)

# 三个零点
ax.plot(-87.95, 0, "o", color="#1f77b4", ms=9, zorder=5)
ax.plot(-80.25, 0, "o", color="#d62728", ms=9, zorder=5)
ax.plot(-61.25, 0, "o", color="#1f77b4", ms=9, zorder=5)

ax.annotate("稳定静息\n-87.95 mV", xy=(-87.95, 0), xytext=(-93.5, -0.32 * yrange),
            fontsize=8, color="#1f77b4", ha="center",
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8))
ax.annotate("不稳定阈值\n-80.25 mV", xy=(-80.25, 0), xytext=(-80.25, 0.30 * yrange),
            fontsize=8, color="#d62728", ha="center",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))
ax.annotate("去极化稳定\n-61.25 mV", xy=(-61.25, 0), xytext=(-56.0, -0.32 * yrange),
            fontsize=8, color="#1f77b4", ha="center",
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8))

# 电缆静息
ax.axvline(-76.2, color="#ff7f0e", ls="--", lw=1.4, zorder=3)
ax.annotate("电缆静息 -76.2 mV\n(悬停在阈值附近)",
            xy=(-76.2, 0.55 * yrange), xytext=(-70.5, 0.90 * yrange),
            fontsize=8, color="#ff7f0e", ha="center",
            arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=0.8))

# 扰动范围误差棒（红色，跨越阈值 -80.25）
ax.errorbar(-76.2, i_rest, xerr=4.5, color="#d62728", lw=2.0,
            capsize=5, capthick=2.0, zorder=6)
ax.annotate("扰动范围", xy=(-74.0, i_rest * 0.5), fontsize=8,
            color="#d62728", ha="left", va="center")

# 悬崖图标（阈值上方，更大）
ax.annotate("▼ 悬崖", xy=(-80.25, 0.44 * yrange), fontsize=14,
            color="#d62728", ha="center", va="bottom")

ax.set_xlabel("V  (mV)", fontsize=10)
ax.set_ylabel(r"$i_{ion}$  (µA/cm²)", fontsize=10)
ax.set_title("MRG single-node I-V: bistability at the cliff edge", fontsize=11)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp02_mrg_iv.png"), dpi=150)
plt.close(fig)

# ============ 图：FIM 谱 rank-2 随 eps 跳变（简洁版） ============
eps = np.array([1e-3, 1e-4, 1e-5])
rank2 = np.array([7.5e-2, 1.4e-2, 1.35e-1])

fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.semilogx(eps, rank2, "-o", color="#d62728", lw=2.4, ms=9)

# 跳变双向箭头（最低点 0.014 到最高点 0.135）
ax.annotate("", xy=(2.0e-4, 0.14), xytext=(2.0e-4, 0.012),
            arrowprops=dict(arrowstyle="<->", color="#d62728", lw=1.6))
ax.text(3.3e-4, 0.065, "跳变 ~0.1", fontsize=9, color="#d62728", va="center")

# 噪声底线（文字标注，省去虚线）
ax.text(0.02, 0.05, r"噪声底线 $10^{-7}$（低 6 个数量级，远在轴外）",
        transform=ax.transAxes, fontsize=7.5, color="gray", va="bottom")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim([8e-3, 2.5e-1])
ax.set_xlabel(r"perturbation step  $\varepsilon$", fontsize=10)
ax.set_ylabel(r"rank-2 eigenvalue  $\lambda_2/\lambda_1$", fontsize=10)
ax.set_title("MRG FIM rank-2 vs eps: non-monotonic jump", fontsize=11)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp02_mrg_eps.png"), dpi=150)
plt.close(fig)

print("figure ->", os.path.join(FIG, "exp02_mrg_iv.png"))
print("figure ->", os.path.join(FIG, "exp02_mrg_eps.png"))
