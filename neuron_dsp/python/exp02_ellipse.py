"""exp02 图3：HH 可辨识性 95% 置信椭圆（填充 + 放大局部 + 参考线）。

(a) tau_h/tau_n：放大到 0.5~2.0，加标称值十字参考线，填充浅蓝。
(b) g_Na/E_Na：填充 95% CI 峡谷（浅红），缩小坐标轴。

用法：python exp02_ellipse.py（依赖 exp02_fim_hh.py 生成的 exp02_hh_fim.npz）
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "exp02")
os.makedirs(FIG, exist_ok=True)

d = np.load(os.path.join(FIG, "exp02_hh_fim.npz"))
FIM = d["FIM"]
names = list(d["PARAM_NAMES"])
THETA0 = d["THETA0"]

SIGMA = 0.01
CHI2 = 5.991
SCALE = np.sqrt(CHI2)

# 协方差（log 参数空间）；极小特征值正则化防止溢出
ev, V = np.linalg.eigh(FIM)
lam_reg = np.maximum(ev, ev[0] * 1e-10)
Sigma = SIGMA ** 2 * (V @ np.diag(1.0 / lam_reg) @ V.T)


def ellipse_log(Sigma, i, j):
    """返回 log 空间椭圆点（相对中心）、半轴（log 单位）。"""
    S2 = Sigma[np.ix_([i, j], [i, j])]
    w, v = np.linalg.eigh(S2)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    axes = SCALE * np.sqrt(np.maximum(w, 0.0))
    t = np.linspace(0.0, 2.0 * np.pi, 2000)
    pts = v @ np.diag(axes) @ np.vstack([np.cos(t), np.sin(t)])
    return pts, axes


fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))

# ===== (a) tau_h vs tau_n =====
iTh, iTn = names.index("tau_h_scale"), names.index("tau_n_scale")
pts, ax_a = ellipse_log(Sigma, iTh, iTn)
ax = axes[0]
xh = np.exp(np.clip(pts[0], -30, 30))
yn = np.exp(np.clip(pts[1], -30, 30))
ax.fill(xh, yn, color="#6baed6", alpha=0.30, zorder=2)
ax.plot(xh, yn, color="#1f77b4", lw=1.6, zorder=3)
ax.plot(1.0, 1.0, "ko", ms=7, zorder=5)
# 标称值十字参考线
ax.axvline(1.0, color="gray", ls=":", lw=0.9, alpha=0.8, zorder=1)
ax.axhline(1.0, color="gray", ls=":", lw=0.9, alpha=0.8, zorder=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim([0.5, 2.0]); ax.set_ylim([0.5, 2.0])
ax.set_xlabel("tau_h_scale", fontsize=10)
ax.set_ylabel("tau_n_scale", fontsize=10)
ax.set_title("(a) resonance: tau_n strongly identifiable (narrow),\n"
             "tau_h weakly identifiable (long)", fontsize=11)
ax.text(0.97, 0.97, "axis ratio ~ 10:1", transform=ax.transAxes,
        ha="right", va="top", fontsize=9, color="#444444")
ax.grid(alpha=0.25, which="both")
ax.tick_params(labelsize=9)

# ===== (b) g_Na vs E_Na =====
iNa, iENa = names.index("g_Na"), names.index("E_Na")
pts, ax_b = ellipse_log(Sigma, iNa, iENa)
ax = axes[1]
xg = THETA0[iNa] * np.exp(np.clip(pts[0], -30, 30))
xe = THETA0[iENa] * np.exp(np.clip(pts[1], -30, 30))
ax.fill(xg, xe, color="#fb6a4a", alpha=0.30, zorder=2)
ax.plot(xg, xe, color="#d62728", lw=1.6, zorder=3)
ax.plot(THETA0[iNa], THETA0[iENa], "ko", ms=7, zorder=5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim([10, 1000]); ax.set_ylim([10, 1000])
ax.set_xlabel("g_Na  (mS/cm^2)", fontsize=10)
ax.set_ylabel("E_Na  (mV)", fontsize=10)
ax.set_title("(b) g_Na <-> E_Na compensation (highly correlated)", fontsize=11)
ax.text(0.03, 0.97, "axis ratio ~ 1e4:1\n(95% CI canyon)", transform=ax.transAxes,
        ha="left", va="top", fontsize=9, color="#444444")
ax.grid(alpha=0.25, which="both")
ax.tick_params(labelsize=9)

fig.suptitle("HH identifiability ellipses (95% CI, sigma = 1% relative noise)",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(FIG, "exp02_ellipse.png")
fig.savefig(out, dpi=150)
plt.close(fig)

print("figure ->", out)
print("(a) tau axes: %.3g / %.3g (log)  ratio %.0e" % (ax_a[0], ax_a[1], ax_a[0] / ax_a[1]))
print("(b) g_Na/E_Na axes: %.3g / %.3g (log)  ratio %.0e" % (ax_b[0], ax_b[1], ax_b[0] / ax_b[1]))
