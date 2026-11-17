"""消融 exp002：有髓/无髓放电阈值 vs 纤维直径（a_um 扫描，v2 修正版）。

问题：baseline a=1.7µm 下 HH 35mV vs MRG 350mV 的「有髓 gap ~10×」是否随纤维直径变化？
在 MRG 有效标定范围（轴突 3.4–11.4µm，即 a=1.7–5.7µm）内 gap 是否成立？

v2 修正（v1 的 bug）：
  v1 固定 12mm 纤维。结间长度 = 100×纤维直径/0.6 随直径变长，粗纤维节点数骤减
  （a=2.5µm 仅 14 节点、a=5.0µm 仅 7 节点），两端 8+8 被动吸收节点把所有活跃节点
  吃光 → MRG 从未放电（阈值饱和在上界 1e-2）或退化成单节点放电，是数值假象。
  v2 改为「纤维长度随结间自动加长，保证 >= n_nodes_target 个节点」，粗纤维不再被
  被动端吃光。HH 侧不受影响（均匀隔室、无结间）。

复用 exp001 定案配置：
  * 结间长度 = 100 × 纤维直径（g-ratio 0.6，非 100×轴突直径）
  * 两端 8 个被动吸收节点（抑制阳极断开边缘假放电）
纯 numpy/scipy，本机可跑（无需 torch）。

用法：
    cd pzneuro
    python -u run_ablation_diameter.py --csv outputs/rung3b_full/phi_e_line.csv
输出：
    outputs/ablation_diameter/threshold_vs_diameter.csv
    outputs/ablation_diameter/threshold_vs_diameter.png
"""
import os, sys, argparse
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pzneuro.neural.cable import solve_cable

p = argparse.ArgumentParser()
p.add_argument("--csv", default="outputs/rung3b_full/phi_e_line.csv")
p.add_argument("--nx", type=int, default=301)
p.add_argument("--nx-cable", type=int, default=101)
p.add_argument("--pad-mm", type=float, default=2.0)
p.add_argument("--fiber-mm", type=float, default=12.0,
               help="MRG 纤维最小长度 mm（粗纤维会自动加长到够 n_nodes_target 节点）")
p.add_argument("--n-nodes-target", type=int, default=40,
               help="MRG 纤维至少包含的节点数（决定粗纤维加长多少）")
p.add_argument("--passive-end-nodes", type=int, default=8)
p.add_argument("--t-end", type=float, default=20.0)
p.add_argument("--a-um", default="1.0,1.7,2.5,3.5,5.7",
               help="逗号分隔的轴半径列表 µm（覆盖 MRG 标定范围 1.7–5.7）")
p.add_argument("--n-bisect", type=int, default=14)
p.add_argument("--out", default="outputs/ablation_diameter")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

A_LIST = [float(s) for s in args.a_um.split(",") if s.strip()]

# ---------------- 读 φe + 远场延拓（同 run_gain_sweep） ----------------
d = np.loadtxt(args.csv, delimiter=",", skiprows=1)
x_m, phi_V = d[:, 0], d[:, 1]


def _extend(x, phi, pad):
    x0, p0 = x[0], phi[0]
    sl0 = (phi[1] - phi[0]) / (x[1] - x[0])
    xl = np.linspace(x0 - pad, x0, 50, endpoint=False)
    t = (xl - (x0 - pad)) / pad
    pl = p0 * (-2 * t ** 3 + 3 * t ** 2) + (sl0 * pad) * (t ** 3 - t ** 2)
    x1, p1 = x[-1], phi[-1]
    sl1 = (phi[-1] - phi[-2]) / (x[-1] - x[-2])
    xr = np.linspace(x1, x1 + pad, 50, endpoint=True)[1:]
    t = (xr - x1) / pad
    pr = p1 * (2 * t ** 3 - 3 * t ** 2 + 1) + (sl1 * pad) * (t ** 3 - 2 * t ** 2 + t)
    return np.concatenate([xl, x, xr]), np.concatenate([pl, phi, pr])


pad = args.pad_mm * 1e-3
xe, pe = _extend(x_m, phi_V, pad)
xe = xe - xe[0]
x_fine = np.linspace(xe[0], xe[-1], args.nx) * 100.0
phi_fine = np.interp(x_fine, xe * 100.0, pe * 1000.0)
dx_mm = (x_fine[-1] - x_fine[0]) / (args.nx - 1) * 10.0
window = max(5, int(round(0.22 / dx_mm)) | 1)
phi_s = savgol_filter(phi_fine, window, 3)
x_cable = np.linspace(x_fine[0], x_fine[-1], args.nx_cable)
phi_cable = np.interp(x_cable, x_fine, phi_s)
V_oc = phi_s.max()
print("V_oc = %.1f mV" % V_oc)

field_len_mm = (xe[-1] - xe[0]) * 1e3


def build_mrg_field(fiber_mm):
    """场居中 + 两端零场尾巴，按纤维长度建 MRG 细胞外场（exp001 定案）。"""
    tail_mm = (fiber_mm - field_len_mm) / 2.0
    nx_m = max(args.nx, int(round(fiber_mm / 0.02)))
    xf = np.linspace(0.0, fiber_mm / 10.0, nx_m)
    phif = np.interp(xf, (xe * 1e3 + tail_mm) / 10.0, pe * 1e3)
    dxm = fiber_mm / nx_m
    win = max(5, int(round(0.22 / dxm)) | 1)
    return xf, savgol_filter(phif, win, 3)


def _solve(ft, a_um, gain, xf_mrg, phi_mrg, dt_eval=0.02):
    if ft == "hh":
        return solve_cable(x_cable, phi_cable * gain, a_um=a_um, fiber_type="hh",
                           t_span=(0.0, args.t_end), dt_eval=dt_eval,
                           rtol=1e-4, atol=1e-4)
    return solve_cable(xf_mrg, phi_mrg * gain, a_um=a_um, fiber_type="mrg",
                       passive_end_nodes=args.passive_end_nodes,
                       t_span=(0.0, args.t_end), dt_eval=dt_eval,
                       rtol=1e-4, atol=1e-4)


def _fires(ft, a_um, g, xf_mrg=None, phi_mrg=None):
    return _solve(ft, a_um, g, xf_mrg, phi_mrg, dt_eval=0.05)["V"].max() > 0.0


def _threshold(ft, a_um, xf_mrg=None, phi_mrg=None):
    lo, hi = 1e-4, 1e-2
    for _ in range(args.n_bisect):
        mid = np.sqrt(lo * hi)
        if _fires(ft, a_um, mid, xf_mrg, phi_mrg):
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


# ---------------- 直径扫描 ----------------
print("\n=== 阈值 vs 纤维直径（a_um 扫描, v2 纤维长度自适应） ===")
print("%-6s %-6s %-6s %12s %12s %12s %8s" % ("a_um", "轴突µm", "节点", "thr_hh", "thr_mrg", "gap(×)", "备注"))
rows = []
for a in A_LIST:
    ax_diam = 2.0 * a
    inter_um = 100.0 * (2.0 * a) / 0.6          # 结间长度 = 100×纤维直径（g-ratio 0.6）
    fiber_mm = max(args.fiber_mm, args.n_nodes_target * inter_um / 1000.0)
    xf_mrg, phi_mrg = build_mrg_field(fiber_mm)
    n_nodes = int(round(fiber_mm * 1000.0 / inter_um))
    t_hh = _threshold("hh", a)
    t_mrg = _threshold("mrg", a, xf_mrg, phi_mrg)
    gap = t_mrg / t_hh
    note = "外推区" if a < 1.7 else "标定内"
    rows.append((a, ax_diam, t_hh, t_mrg, gap))
    print("%-6.2f %-6.1f %-6d %12.4e %12.4e %12.2f %8s"
          % (a, ax_diam, n_nodes, t_hh, t_mrg, gap, note))
    print("        -> HH 阈值 φe=%.2f mV | MRG 阈值 φe=%.2f mV (fiber=%.1f mm)"
          % (t_hh * V_oc, t_mrg * V_oc, fiber_mm))

# ---------------- 落盘 CSV ----------------
with open(os.path.join(args.out, "threshold_vs_diameter.csv"), "w") as f:
    f.write("a_um,axon_diam_um,thr_gain_hh,thr_gain_mrg,gap_ratio,phi_hh_mV,phi_mrg_mV,note\n")
    for a, axd, th, tm, gap in rows:
        f.write("%.3f,%.2f,%.6e,%.6e,%.3f,%.2f,%.2f,%s\n"
                % (a, axd, th, tm, gap, th * V_oc, tm * V_oc,
                   "extrapolated" if a < 1.7 else "in_range"))

# ---------------- 图（英文标签，避免中文字体 tofu） ----------------
A = np.array([r[0] for r in rows])
TH = np.array([r[2] for r in rows]) * V_oc
TM = np.array([r[3] for r in rows]) * V_oc
GAP = np.array([r[4] for r in rows])
AX = np.array([r[1] for r in rows])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
a1.plot(AX, TH, "o-", label="HH unmyelinated", color="#08519c")
a1.plot(AX, TM, "s-", label="MRG myelinated", color="#a50f15")
a1.axvspan(3.4, 11.4, color="gray", alpha=0.12, label="MRG calibrated range")
a1.set_xlabel("Axon diameter (um)")
a1.set_ylabel("Firing threshold  $\\varphi_e$ (mV)")
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_title("Threshold vs axon diameter"); a1.legend(); a1.grid(alpha=0.3, which="both")
a2.plot(AX, GAP, "o-", color="#6a51a3")
a2.axhline(1.0, color="gray", ls="--", lw=1)
a2.axvspan(3.4, 11.4, color="gray", alpha=0.12, label="MRG calibrated range")
a2.set_xlabel("Axon diameter (um)")
a2.set_ylabel("Myelin gap (x)")
a2.set_xscale("log")
a2.set_title("Myelin/unmyelinated gap vs axon diameter"); a2.grid(alpha=0.3, which="both")
fig.tight_layout()
fp = os.path.join(args.out, "threshold_vs_diameter.png")
fig.savefig(fp, dpi=150)
plt.close(fig)
print("\n图 ->", fp)
print("完成。")
