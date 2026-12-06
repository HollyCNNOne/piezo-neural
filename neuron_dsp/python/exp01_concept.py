"""exp01 概念图：HH/MRG 概念模型 + 低通/高通解析 Bode。

出两张图，直接看「HH 低通、MRG 高通」。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)

# ---------------- 图 1：HH / MRG 概念模型 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# --- HH（无髓）：膜电容 || 离子通道（并联），对输入电流是低通 ---
ax = axes[0]
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.plot([2, 11], [5, 5], "k-", lw=2)          # 顶部
ax.plot([2, 11], [1, 1], "k-", lw=2)          # 底部
# 电容支路（两条竖线 = 电容）
ax.plot([3.5, 3.5], [5, 3.5], "k-", lw=2)
ax.plot([2.9, 4.1], [3.5, 3.5], "k-", lw=2)
ax.plot([2.9, 4.1], [2.5, 2.5], "k-", lw=2)
ax.plot([3.5, 3.5], [2.5, 1], "k-", lw=2)
ax.text(3.5, 4.4, "$C_m$", fontsize=13, ha="center")
# 三个电导支路（方框 = 通道）
for x, lab, c in [(6.0, "$g_{Na}$", "C0"), (8.0, "$g_K$", "C2"), (10.0, "$g_L$", "C3")]:
    ax.plot([x, x], [5, 3.7], "k-", lw=2)
    ax.add_patch(plt.Rectangle((x - 0.4, 2.6), 0.8, 1.1, fill=False, lw=2, color=c))
    ax.plot([x, x], [2.6, 1], "k-", lw=2)
    ax.text(x, 3.15, lab, fontsize=11, ha="center")
ax.text(6.5, 5.7, "HH (unmyelinated): membrane = C || ion channels  ->  low-pass",
        ha="center", fontsize=11)

# --- MRG（有髓）：节点（有源）+ 结间髓鞘（串联 RC），对电场是高通 ---
ax = axes[1]
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.plot([1, 11], [4, 4], "k-", lw=2)          # 轴突
# 节点（有源通道）
for x in [2.5, 6.0, 9.5]:
    ax.add_patch(plt.Rectangle((x - 0.5, 3.6), 1.0, 0.8, fill=False, lw=2, color="C0"))
    ax.text(x, 4.0, "node", fontsize=9, ha="center", va="center")
# 结间（髓鞘 = 串联 RC，画成灰色粗段 + RC 标签）
for x0, x1 in [(3.0, 5.5), (6.5, 9.0)]:
    ax.plot([x0, x1], [4, 4], "k-", lw=5, color="gray", solid_capstyle="butt")
    ax.text((x0 + x1) / 2, 4.5, "myelin\n(series RC)", fontsize=9, ha="center")
ax.text(6.0, 5.7, "MRG (myelinated): myelin = series RC in field path  ->  high-pass",
        ha="center", fontsize=11)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_concept_model.png"), dpi=150)
plt.close(fig)
print("concept model ->", os.path.join(FIG, "exp01_concept_model.png"))

# ---------------- 图 2：解析 Bode（低通 vs 高通） ----------------
f = np.logspace(0, 5, 500)          # 1 Hz ~ 100 kHz
fc_lp, fc_hp = 48.0, 1600.0         # 低通截止（膜 RC）/ 高通截止（髓鞘 RC）
H_lp = 1.0 / np.sqrt(1.0 + (f / fc_lp) ** 2)               # 低通：低频平、高频掉
H_hp = (f / fc_hp) / np.sqrt(1.0 + (f / fc_hp) ** 2)       # 高通：低频掉、高频平

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog(f, H_lp, label="HH membrane (low-pass)", lw=2.2, color="C0")
ax.loglog(f, H_hp, label="MRG myelin (high-pass)", lw=2.2, color="C1")
ax.axvline(fc_lp, color="C0", ls=":", alpha=0.6)
ax.axvline(fc_hp, color="C1", ls=":", alpha=0.6)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("|H(f)|")
ax.set_title("Low-pass (HH) vs high-pass (MRG)")
ax.legend()
ax.grid(alpha=0.3, which="both")
ax.set_ylim([1e-4, 2])
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp01_bode.png"), dpi=150)
plt.close(fig)
print("bode ->", os.path.join(FIG, "exp01_bode.png"))
