"""gain 参数扫描 → 兴奋性相图（f_stim × d × σ_ext）。

扫 physical_gain 里的三个自由参数，判 HH / MRG 是否放电，画相图热力图。

【关键物理事实 / 实现依据】
HH 与 MRG 的「放电阈值」是一个无量纲倍数 thr_gain：把 φe 场整体缩放 thr_gain 倍
才放电。thr_gain 只由 φe 场的「形状」（来自 PINN CSV）+ 纤维决定，与 f_stim/d/σ_ext
无关——这三个参数只决定「实际拿到的物理增益」gain_phys = f_stim·C_film/(σ_ext·d)。
故阈值各只跑一次（log-bisection），其余网格点用闭式 gain_phys 判
「gain_phys >= thr_gain 是否成立」，与逐点重跑严格等价（同一 φe 场只被整体缩放）。

用法：
    cd pzneuro
    python run_gain_sweep.py --csv outputs/rung3b_full/phi_e_line.csv --a-um 1.7
输出：
    outputs/gain_sweep/phase_{pair}.png  3 张相图热力图
    outputs/gain_sweep/thresholds.csv    阈值
    outputs/gain_sweep/grid_{pair}.csv   各网格点 gain / 是否放电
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
from matplotlib.colors import ListedColormap

from pzneuro.coupling.gain import physical_gain
from pzneuro.neural.cable import solve_cable

p = argparse.ArgumentParser()
p.add_argument("--csv", default="outputs/rung3b_full/phi_e_line.csv")
p.add_argument("--nx", type=int, default=301, help="精细场网格（MRG 插值 + f 报告）")
p.add_argument("--nx-cable", type=int, default=101, help="HH 粗求解网格")
p.add_argument("--pad-mm", type=float, default=2.0)
p.add_argument("--fiber-mm", type=float, default=12.0,
               help="MRG 纤维总长 mm（exp001：≥12mm 长度收敛）")
p.add_argument("--passive-end-nodes", type=int, default=8,
               help="MRG 两端被动吸收节点数（exp001：抑制阳极断开边缘假放电）")
p.add_argument("--t-end", type=float, default=20.0)
p.add_argument("--a-um", type=float, default=1.7, help="轴半径 µm（HH/MRG 同）")
p.add_argument("--n-grid", type=int, default=41)
p.add_argument("--out", default="outputs/gain_sweep")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---------------- 读 φe + 远场延拓（同 run_rung3d_compare） ----------------
d = np.loadtxt(args.csv, delimiter=",", skiprows=1)
x_m, phi_V = d[:, 0], d[:, 1]          # m, V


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
x_fine = np.linspace(xe[0], xe[-1], args.nx) * 100.0      # cm
phi_fine = np.interp(x_fine, xe * 100.0, pe * 1000.0)     # mV
dx_mm = (x_fine[-1] - x_fine[0]) / (args.nx - 1) * 10.0
window = max(5, int(round(0.22 / dx_mm)) | 1)
phi_s = savgol_filter(phi_fine, window, 3)
x_cable = np.linspace(x_fine[0], x_fine[-1], args.nx_cable)
phi_cable = np.interp(x_cable, x_fine, phi_s)
V_oc = phi_s.max()                                        # mV（开路峰值）
print("V_oc = %.1f mV" % V_oc)

# MRG 阈值用长纤维（field 居中 + 两端零场尾巴 + 被动吸收端，exp001 定案）。
# 6mm 短纤维的密封端会把阳极断开反弹反射回边缘 → 边缘假放电 → 阈值虚低。
def _build_mrg_field():
    field_len_mm = (xe[-1] - xe[0]) * 1e3
    tail_mm = (args.fiber_mm - field_len_mm) / 2.0
    nx_m = max(args.nx, int(round(args.fiber_mm / 0.02)))   # dx ~0.02mm
    xf = np.linspace(0.0, args.fiber_mm / 10.0, nx_m)       # cm
    # field 居中：field 的 x(单位 cm) = (xe*1e3 + tail_mm)/10
    phif = np.interp(xf, (xe * 1e3 + tail_mm) / 10.0, pe * 1e3)   # mV
    dxm = args.fiber_mm / nx_m
    win = max(5, int(round(0.22 / dxm)) | 1)
    return xf, savgol_filter(phif, win, 3)


x_mrg, phi_mrg = _build_mrg_field()

# ---------------- 阈值：HH / MRG 各跑一次 ----------------
def _solve(ft, gain, dt_eval=0.02):
    if ft == "hh":
        return solve_cable(x_cable, phi_cable * gain, a_um=args.a_um,
                           fiber_type="hh", t_span=(0.0, args.t_end),
                           dt_eval=dt_eval, rtol=1e-4, atol=1e-4)
    return solve_cable(x_mrg, phi_mrg * gain, a_um=args.a_um, fiber_type="mrg",
                       passive_end_nodes=args.passive_end_nodes,
                       t_span=(0.0, args.t_end), dt_eval=dt_eval,
                       rtol=1e-4, atol=1e-4)


def _fires(g, ft):
    return _solve(ft, g, dt_eval=0.05)["V"].max() > 0.0


def _threshold(ft):
    lo, hi = 1e-4, 1e-2
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        if _fires(mid, ft):
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


thr = {}
print("\n=== 放电阈值（各跑一次） ===")
for ft in ["hh", "mrg"]:
    t = _threshold(ft)
    thr[ft] = t
    print("  %-4s thr_gain=%.4e  ->  phi_e_axon=%.2f mV" % (ft.upper(), t, t * V_oc))

# ---------------- gain 网格（闭式） ----------------
base = physical_gain()
C_film = base["C_film"]
print("\nC_film = %.3e F，baseline gain = %.3e" % (C_film, base["gain"]))

f_stim = np.logspace(np.log10(20e3), np.log10(2e6), args.n_grid)   # Hz
d_um = np.logspace(np.log10(5.0), np.log10(200.0), args.n_grid)    # µm
sigma = np.logspace(np.log10(0.05), np.log10(1.0), args.n_grid)    # S/m
BASE = dict(f_stim=200e3, d_um=50.0, sigma=0.3)

# gain = f_stim · C_film / (σ_ext · d)   （d 转 m）
FF, DD = np.meshgrid(f_stim, d_um, indexing="ij")
G_fd = FF * C_film / (BASE["sigma"] * DD * 1e-6)
FF, SS = np.meshgrid(f_stim, sigma, indexing="ij")
G_fs = FF * C_film / (SS * BASE["d_um"] * 1e-6)
DD, SS = np.meshgrid(d_um, sigma, indexing="ij")
G_ds = BASE["f_stim"] * C_film / (SS * DD * 1e-6)

# 基线处「要放电所需的最小 f_stim」（d=50µm、σ=0.3）
f_hh_at_base = thr["hh"] * BASE["sigma"] * BASE["d_um"] * 1e-6 / C_film
f_mrg_at_base = thr["mrg"] * BASE["sigma"] * BASE["d_um"] * 1e-6 / C_film
print("\n基线(d=50µm, σ=0.3S/m)下要放电所需 f_stim：HH > %.1f kHz，MRG > %.1f kHz"
      % (f_hh_at_base / 1e3, f_mrg_at_base / 1e3))
print("基线 f_stim=200kHz：HH %s，MRG %s"
      % ("放电" if 200e3 >= f_hh_at_base else "不放电",
         "放电" if 200e3 >= f_mrg_at_base else "不放电"))

# ---------------- 相图热力图 ----------------
CMAP = ListedColormap(["#ececec", "#6baed6", "#fb6a4a"])  # 0 无 / 1 仅HH / 2 都放


def phase_heatmap(xvals, yvals, G, xlabel, ylabel, xbase, ybase, fname):
    phase = (G >= thr["hh"]).astype(int) + (G >= thr["mrg"]).astype(int)
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    pc = ax.pcolormesh(xvals, yvals, phase.T, cmap=CMAP, vmin=-0.5, vmax=2.5,
                       shading="auto")
    ax.contour(xvals, yvals, G.T, levels=[thr["hh"], thr["mrg"]],
               colors=["#08519c", "#a50f15"], linewidths=1.6)
    ax.plot(xbase, ybase, "kx", markersize=11, markeredgewidth=2.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title("phase (baseline=%s, %s; a=%.1f µm)"
                 % (ax.get_xlabel(), ax.get_ylabel(), args.a_um))
    cb = fig.colorbar(pc, ax=ax, ticks=[0, 1, 2])
    cb.ax.set_yticklabels(["neither", "HH only", "both"])
    cb.set_label("firing")
    # 阈值注释
    ax.text(0.03, 0.03,
            "HH thr=%.2f mV\nMRG thr=%.2f mV" % (thr["hh"] * V_oc, thr["mrg"] * V_oc),
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    fig.tight_layout()
    fp = os.path.join(args.out, fname)
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print("  图 ->", fp)
    return phase, G


print("\n=== 相图 ===")
phase_heatmap(f_stim, d_um, G_fd, "f_stim (Hz)", "d (µm)",
              200e3, 50.0, "phase_fstim_d.png")
phase_heatmap(f_stim, sigma, G_fs, "f_stim (Hz)", "sigma_ext (S/m)",
              200e3, 0.3, "phase_fstim_sigma.png")
phase_heatmap(d_um, sigma, G_ds, "d (µm)", "sigma_ext (S/m)",
              50.0, 0.3, "phase_d_sigma.png")

# ---------------- 落盘 ----------------
with open(os.path.join(args.out, "thresholds.csv"), "w") as f:
    f.write("fiber_type,thr_gain,phi_e_axon_mV,V_oc_mV,a_um\n")
    for ft in ["hh", "mrg"]:
        f.write("%s,%.6e,%.3f,%.3f,%.1f\n"
                % (ft, thr[ft], thr[ft] * V_oc, V_oc, args.a_um))


def save_grid(fname, xvals, yvals, G, xname, yname):
    path = os.path.join(args.out, fname)
    with open(path, "w") as f:
        f.write("%s,%s,gain,delivered_mV,fires_hh,fires_mrg\n" % (xname, yname))
        for i, xv in enumerate(xvals):
            for j, yv in enumerate(yvals):
                g = G[i, j]
                f.write("%.6e,%.6e,%.6e,%.3f,%d,%d\n"
                        % (xv, yv, g, g * V_oc,
                           int(g >= thr["hh"]), int(g >= thr["mrg"])))
    print("  数据 ->", path)


save_grid("grid_fstim_d.csv", f_stim, d_um, G_fd, "f_stim", "d_um")
save_grid("grid_fstim_sigma.csv", f_stim, sigma, G_fs, "f_stim", "sigma_ext")
save_grid("grid_d_sigma.csv", d_um, sigma, G_ds, "d_um", "sigma_ext")

print("\n完成。")
