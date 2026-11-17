"""exp001：闭环 MRG 密封端反射边界假象（Rung 3d 遗留主坑）。

问题（已定案）：
    有限纤维两端密封（轴向电流 = 0，`g_aL[0]=g_aR[-1]=0`），电流被反射回来，
    让第一个节点比真实「正瓣节点」更早兴奋 → MRG 阈值 85.2mV 是下界。
    6mm 纤维下边缘节点 Vmax=-35.6mV（假象），20mm 起回到 -69mV（真实亚阈值）。

修法（本实验验证）：
    真实神经纤维厘米级，压电 patch（2mm）只在纤维中间一小段。把纤维延长，
    让密封端反射在空间常数 λ 内衰减到可忽略；再扫不同纤维长度，看
    (1) 阈值是否随长度收敛；(2) 放电位置是否从边缘 x≈0 移到真实正瓣节点。

结论判据：
    若 20mm 之后阈值稳定 + 放电在正瓣（x≈中心+√3σ），则反射假象已闭环，
    MRG 阈值取收敛值（≥ 旧下界 85.2mV，只会更高）。

用法（本机纯 numpy/scipy）：
    python run_exp001_sealed_end.py --csv outputs/rung3b_full/phi_e_line.csv --a-um 1.7
"""
import os, sys, argparse
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import time
import numpy as np
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pzneuro.coupling.gain import physical_gain
from pzneuro.neural.cable import solve_cable

p = argparse.ArgumentParser()
p.add_argument("--csv", default="outputs/rung3b_full/phi_e_line.csv")
p.add_argument("--a-um", type=float, default=1.7, help="轴半径 µm")
p.add_argument("--lengths-mm", default="6,12,20,28", help="纤维总长逗号分隔")
p.add_argument("--field-pad-mm", type=float, default=2.0, help="φe Hermite 延拓到 0 的长度(mm)")
p.add_argument("--t-end", type=float, default=20.0)
p.add_argument("--passive-end-nodes", type=int, default=0,
               help="两端被动(吸收)节点数，0=密封端；>0 抑制阳极断开边缘假放电")
p.add_argument("--out", default="outputs/exp001_sealed_end")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

LENGTHS = [float(s) for s in args.lengths_mm.split(",")]

# ---------------- 读 patch 内 φe (x∈[0,2mm]) ----------------
d = np.loadtxt(args.csv, delimiter=",", skiprows=1)
x_m, phi_V = d[:, 0], d[:, 1]


def _extend(x, phi, pad):
    """三次 Hermite 把场平滑延拓到 0（两侧各 pad 长度，匹配边界值+斜率）。"""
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


# field 区（patch + 两侧 Hermite 延拓），居中放入长纤维，两侧零场尾巴
field_pad_m = args.field_pad_mm * 1e-3
xe, pe = _extend(x_m, phi_V, field_pad_m)
xe = xe - xe[0]
field_len_mm = (xe[-1] - xe[0]) * 1e3


def build_fiber(total_mm, nx):
    tail_mm = (total_mm - field_len_mm) / 2.0
    xf = np.linspace(0.0, total_mm / 10.0, nx)          # cm
    # field 居中：field 的 x(单位 cm) = (xe*1e3 + tail_mm)/10
    phif = np.interp(xf, (xe * 1e3 + tail_mm) / 10.0, pe * 1e3)  # mV
    return xf, phif


def prep(total_mm):
    nx = max(300, int(round(total_mm / 0.02)))          # dx ~0.02mm
    xf, phif = build_fiber(total_mm, nx)
    dx_mm = total_mm / nx
    win = max(5, int(round(0.22 / dx_mm)) | 1)          # 物理平滑窗 0.22mm
    phis = savgol_filter(phif, win, 3)
    return xf, phis


V_oc = phi_V.max() * 1e3                                   # mV（patch 开路峰值）
gain_phys = physical_gain()["gain"]
print("V_oc=%.2f mV  gain_phys=%.3e  field 区 %.1fmm(patch+延拓)"
      % (V_oc, gain_phys, field_len_mm))

# ---------------- HH 参考（6mm 场，λ 小不受边界影响，放电在负瓣中心） ----------------
xf6, ph6 = prep(6.0)
x_cable = np.linspace(xf6[0], xf6[-1], 101)
phi_cable = np.interp(x_cable, xf6, ph6)


def _solve_hh(gain, dt_eval=0.05):
    return solve_cable(x_cable, phi_cable * gain, a_um=args.a_um, fiber_type="hh",
                       t_span=(0.0, args.t_end), dt_eval=dt_eval, rtol=1e-4, atol=1e-4)


def _fires_hh(g):
    return _solve_hh(g)["V"].max() > 0.0


lo, hi = 1e-4, 1e-2
for _ in range(14):
    mid = np.sqrt(lo * hi)
    if _fires_hh(mid):
        hi = mid
    else:
        lo = mid
thr_hh = np.sqrt(lo * hi)
print("\nHH 参考阈值(6mm) gain=%.3e -> phi_e_axon=%.2f mV" % (thr_hh, thr_hh * V_oc))

# ---------------- MRG 阈值 vs 纤维长度 ----------------
rows = []
print("\n=== MRG 阈值 vs 纤维长度 (a=%.1f µm) ===" % args.a_um)
print("%-6s %-12s %-12s %-10s %-12s" % ("L(mm)", "thr_gain", "phi_e_axon(mV)", "fired@x(cm)", "t_solve(s)"))

for total in LENGTHS:
    xf, phis = prep(total)
    t0 = time.time()

    def _solve(g, dt_eval=0.05):
        return solve_cable(xf, phis * g, a_um=args.a_um, fiber_type="mrg",
                           passive_end_nodes=args.passive_end_nodes,
                           t_span=(0.0, args.t_end), dt_eval=dt_eval,
                           rtol=1e-4, atol=1e-4)

    def _fires(g):
        return _solve(g)["V"].max() > 0.0

    lo, hi = 1e-4, 1e-2
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        if _fires(mid):
            hi = mid
        else:
            lo = mid
    thr = np.sqrt(lo * hi)
    r = _solve(thr)
    i_fire = int(np.argmax(np.max(r["V"], axis=1)))
    x_fire = r["x"][i_fire]
    is_node = bool(r["is_node"][i_fire])
    center_cm = total / 20.0
    rows.append(dict(L=total, thr=thr, phi_mV=thr * V_oc, x_fire=x_fire,
                     center_cm=center_cm, is_node=is_node, t=time.time() - t0,
                     x=xf, phi=phis, V=r["V"], tvec=r["t"]))
    edge = (x_fire < 0.05 * total / 10.0) or (x_fire > 0.95 * total / 10.0)
    print("%-6.0f %-12.3e %-12.2f %-10.4f %-12s %s"
          % (total, thr, thr * V_oc, x_fire, "%.1f" % (time.time() - t0),
             "(边缘假象!)" if edge else ("节点" if is_node else "结间")))

# ---------------- 收敛判断 + 落盘 ----------------
thrs = np.array([r["thr"] for r in rows])
Ls = np.array([r["L"] for r in rows])
print("\n=== 收敛判断 ===")
for i in range(1, len(rows)):
    rel = abs(thrs[i] - thrs[i - 1]) / thrs[i]
    print("  L %.0f->%.0fmm 阈值相对变化 %.1f%%" % (Ls[i - 1], Ls[i], rel * 100))
if len(rows) >= 2:
    converged = abs(thrs[-1] - thrs[-2]) / thrs[-1] < 0.02
    print("  -> %s" % ("已收敛（最后两步 <2%）" if converged else "未收敛，需更长纤维"))

with open(os.path.join(args.out, "thresholds_vs_length.csv"), "w") as f:
    f.write("L_mm,thr_gain,phi_e_axon_mV,x_fire_cm,fired_at_node,t_solve_s\n")
    for r in rows:
        f.write("%.0f,%.6e,%.3f,%.4f,%d,%.1f\n"
                % (r["L"], r["thr"], r["phi_mV"], r["x_fire"],
                   int(r["is_node"]), r["t"]))

# ---------------- 图：阈值随长度收敛 + 各长度放电 trace ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
ax1.plot(Ls, [r["phi_mV"] for r in rows], "o-", color="tab:blue")
ax1.axhline(thr_hh * V_oc, color="tab:green", ls="--", lw=1.5, label="HH ref=%.1f mV" % (thr_hh * V_oc))
ax1.axhline(gain_phys * V_oc, color="tab:red", ls=":", lw=1.5, label="physical gain=%.1f mV" % (gain_phys * V_oc))
ax1.set_xlabel("fiber length L (mm)")
ax1.set_ylabel("MRG threshold  phi_e_axon (mV)")
ax1.set_title("exp001: MRG threshold vs fiber length (a=%.1f µm)" % args.a_um)
ax1.grid(True, ls=":", alpha=0.5)
ax1.legend(loc="upper right")

for r in rows:
    i_fire = int(np.argmax(np.max(r["V"], axis=1)))
    ax2.plot(r["tvec"], r["V"][i_fire], lw=1.2, label="L=%.0fmm @x=%.3fcm" % (r["L"], r["x"][i_fire]))
ax2.axhline(0, color="k", lw=0.6)
ax2.set_xlabel("t (ms)")
ax2.set_ylabel("V_m (mV)")
ax2.set_title("firing compartment V_m(t) at threshold")
ax2.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "threshold_convergence.png"), dpi=150)
plt.close(fig)

print("\n完成：图/CSV 见 %s/" % args.out)
