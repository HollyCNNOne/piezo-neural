"""exp02 图1：HH 良态 FIM 谱 vs MRG 病态 I-V（良态 vs 病态对比）。

(a) HH：块 + 断崖的 FIM 特征值谱（良态）。
(b) MRG：单节点 I-V 曲线（静息贴阈值 → 线性化失效，病态）。

用法：python exp02_eigval_spectrum.py  （覆盖 figures/exp02/exp02_eigval_spectrum.png；
      依赖 exp02_fim_hh.py 生成的 exp02_hh_fim.npz）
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

# ---------------- HH FIM 谱 ----------------
hh = np.load(os.path.join(FIG, "exp02_hh_fim.npz"))
hh_evals = hh["evals"] / hh["evals"][0]

FLOOR = 1e-9
C_STRONG = "#08306b"
C_WEAK = "#6baed6"
C_NULL = "#d9d9d9"


def draw_hh(ax, evals):
    P = len(evals)
    rank = np.arange(1, P + 1)
    colors, hatches = [], []
    for k in range(P):
        if k < 3:
            colors.append(C_STRONG); hatches.append(None)
        elif k < 7:
            colors.append(C_WEAK); hatches.append(None)
        else:
            colors.append(C_NULL); hatches.append("///")
    ev_plot = np.maximum(evals, FLOOR * 2.0)
    ax.bar(rank, ev_plot - FLOOR, bottom=FLOOR, color=colors, hatch=hatches,
           edgecolor="k", lw=0.4, width=0.72)
    for k in range(6):
        gap = np.log10(evals[k] / evals[k + 1])
        mid_y = np.sqrt(evals[k] * evals[k + 1])
        ax.text(k + 1.5, mid_y, "Δ≈%.1f" % gap, ha="center", va="center",
                fontsize=6, color="#333333")
    ax.axvline(7.5, color="#d62728", ls="--", lw=1.2)
    ax.annotate("断崖 ≈6.6 个数量级", xy=(7.5, 3e-7), xytext=(6.1, 1e-3),
                fontsize=7, color="#d62728", ha="center",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))
    ax.text(8.5, FLOOR * 3.0, "数值零空间", ha="center", va="bottom",
            fontsize=6, color="#888888")
    ax.set_yscale("log")
    ax.set_ylim(FLOOR, 2.5)
    ax.set_xticks(rank)
    ax.tick_params(labelsize=7)


# ---------------- MRG I-V 曲线 ----------------
V = np.linspace(-95.0, -45.0, 800)
ivals = np.empty_like(V)
for i, v in enumerate(V):
    m, h, p, s = mrg_steady_state(np.array([v]))
    ivals[i] = mrg_ion_current(np.array([v]), m, h, p, s, np.array([True]))[0]

fig, axes = plt.subplots(2, 1, figsize=(4.8, 6.4))
fig.subplots_adjust(hspace=0.45, left=0.15, right=0.96, top=0.96, bottom=0.07)

# (a) HH 良态 FIM 谱
ax = axes[0]
draw_hh(ax, hh_evals)
ax.set_title("(a) HH（无髓）：良态 FIM 谱（块 + 断崖）", fontsize=9, loc="left")
ax.set_ylabel(r"$\lambda / \lambda_1$", fontsize=8)
ax.tick_params(labelbottom=False)

# (b) MRG 病态 I-V
ax = axes[1]
yrange = ivals.max() - ivals.min()
ax.axvspan(-85.0, -75.0, color="red", alpha=0.12, zorder=0)
ax.plot(V, ivals, "k-", lw=2.0)
ax.axhline(0.0, color="gray", lw=0.6, zorder=1)
ax.plot(-87.95, 0, "o", color="#1f77b4", ms=8, zorder=5)
ax.plot(-80.25, 0, "o", color="#d62728", ms=8, zorder=5)
ax.plot(-61.25, 0, "o", color="#1f77b4", ms=8, zorder=5)
ax.axvline(-76.2, color="#ff7f0e", ls="--", lw=1.3, zorder=3)
ax.annotate("静息 -76.2 mV\n（贴阈值）", xy=(-76.2, 0.5 * yrange),
            xytext=(-62.5, 0.80 * yrange), fontsize=7.5, color="#ff7f0e",
            ha="center", arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=0.8))
ax.annotate("阈值 -80.25 mV", xy=(-80.25, 0), xytext=(-80.25, 0.32 * yrange),
            fontsize=7.5, color="#d62728", ha="center",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))
ax.text(0.97, 0.95, "静息贴阈值\n→ 线性化失效", transform=ax.transAxes,
        ha="right", va="top", fontsize=8, color="#d62728",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d62728", alpha=0.9))
ax.set_xlabel("V  (mV)", fontsize=8)
ax.set_ylabel(r"$i_{ion}$  (µA/cm²)", fontsize=8)
ax.set_title("(b) MRG（有髓）：病态 I-V（静息贴阈值）", fontsize=9, loc="left")
ax.grid(alpha=0.25)
ax.tick_params(labelsize=7)

out = os.path.join(FIG, "exp02_eigval_spectrum.png")
fig.savefig(out, dpi=150)
plt.close(fig)
print("figure ->", out)
