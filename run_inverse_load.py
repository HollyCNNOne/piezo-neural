"""反演：从顶面 φ 反演局部压痕载荷参数 (x_center, sigma, F0)。

流程：
  1. 正演造真值：用真载荷跑一次 8 场混合 + LBFGS 正演，取顶面 φ(x, z=H)
     （--truth-csv 可跳过正演，直接读已保存的 φ 线）
  2. 造传感器数据：从真值 φ 线上取 N_sensor 个点 + 加噪声
  3. 反演：新网络 + 错误初猜的载荷参数联合训练，恢复 (x_center, sigma, F0)
  4. 输出：参数误差 + 真/反演 φ 与牵引力对比图

用法（服务器 pzneuro env）：
    cd /root/autodl-tmp/pzneuro
    python run_inverse_load.py                          # 默认：真(xc=L/2,σ=L/10,F0=σ0)，猜(xc=L/3,σ=L/5,F0=0.5σ0)
    python run_inverse_load.py --noise 0.05 --n-sensor 21
    python run_inverse_load.py --truth-csv outputs/rung3b_full/phi_e_line.csv
"""
import os, sys, argparse
from functools import partial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pzneuro.physics.materials import PVDF
from pzneuro.models.mlp_mixed import MLPMixed
from pzneuro.pde.losses import characteristic_scales
from pzneuro.pde.losses_mixed import loss_mixed
from pzneuro.pde.train import train
from pzneuro.pde.inverse import (load_from_params, params_from_load,
                                 train_inverse)

# ------------------ 问题配置 ------------------
p = argparse.ArgumentParser(description="反演：φ -> 局部压痕载荷 (xc, sigma, F0)")
p.add_argument("--L", type=float, default=2.0e-3, help="横向尺寸 m")
p.add_argument("--H", type=float, default=2.0e-4, help="厚度 m")
p.add_argument("--sigma0", type=float, default=1.0e6, help="参考应力 Pa")

# 真载荷（正演生成数据用）
p.add_argument("--true-xc", type=float, default=None, help="真压痕中心 m（默认 L/2）")
p.add_argument("--true-sigma", type=float, default=None, help="真压痕宽度 m（默认 L/10）")
p.add_argument("--true-F0", type=float, default=None, help="真压痕峰值 Pa（默认 sigma0）")
# 初猜载荷（反演起点，故意设错）
p.add_argument("--guess-xc", type=float, default=None, help="初猜压痕中心 m（默认 L/3）")
p.add_argument("--guess-sigma", type=float, default=None, help="初猜压痕宽度 m（默认 L/5）")
p.add_argument("--guess-F0", type=float, default=None, help="初猜压痕峰值 Pa（默认 0.5*sigma0）")

p.add_argument("--truth-csv", default=None, help="跳过正演，直接读 φ 线 CSV(x_m,phi_e_V)")
p.add_argument("--truth-epochs", type=int, default=4000, help="正演 Adam epochs")
p.add_argument("--truth-no-lbfgs", action="store_true", help="正演不用 LBFGS")
p.add_argument("--nx", type=int, default=401, help="顶面 φ 采样点数")

p.add_argument("--n-sensor", type=int, default=41, help="传感器点数（<nx，稀疏观测）")
p.add_argument("--noise", type=float, default=0.0, help="传感器噪声（相对 φ 峰值）")
p.add_argument("--data-seed", type=int, default=1, help="噪声/传感器采样种子")

p.add_argument("--epochs", type=int, default=4000, help="反演 Adam epochs")
p.add_argument("--no-lbfgs", action="store_true", help="反演不用 LBFGS")
p.add_argument("--lbfgs-steps", type=int, default=200)
p.add_argument("--w-data", type=float, default=10.0, help="数据失配权重")
p.add_argument("--tag", default="")
args = p.parse_args()

MAT = PVDF
L, H = args.L, args.H
SIGMA0 = args.sigma0

true_load = {"x_center": args.true_xc if args.true_xc is not None else L / 2.0,
             "sigma": args.true_sigma if args.true_sigma is not None else L / 10.0,
             "F0": args.true_F0 if args.true_F0 is not None else SIGMA0}
guess_load = {"x_center": args.guess_xc if args.guess_xc is not None else L / 3.0,
              "sigma": args.guess_sigma if args.guess_sigma is not None else L / 5.0,
              "F0": args.guess_F0 if args.guess_F0 is not None else 0.5 * SIGMA0}

OUTDIR = os.path.join("outputs", "inverse_" + args.tag) if args.tag else os.path.join("outputs", "inverse")
os.makedirs(OUTDIR, exist_ok=True)

print("=== 反演配置 L=%.3e H=%.3e sigma0=%.3e ===" % (L, H, SIGMA0))
print("真载荷  : xc=%.4e  sigma=%.4e  F0=%.4e" % (true_load["x_center"], true_load["sigma"], true_load["F0"]))
print("初猜    : xc=%.4e  sigma=%.4e  F0=%.4e" % (guess_load["x_center"], guess_load["sigma"], guess_load["F0"]))

# ------------------ Step 1：真值 φ（正演 或 读 CSV） ------------------
if args.truth_csv is not None:
    d = np.loadtxt(args.truth_csv, delimiter=",", skiprows=1)
    x_m, phi_truth = d[:, 0], d[:, 1]
    print("已读真值 φ：%s（%d 点，peak=%.3e V）" % (args.truth_csv, len(x_m), np.abs(phi_truth).max()))
else:
    sc = characteristic_scales(MAT, SIGMA0, L, H)
    torch.manual_seed(0); np.random.seed(0)
    model_fwd = MLPMixed(u_scale=sc["Ux"], v_scale=sc["Uz"], phi_scale=sc["PHI"],
                         sigma_scale=sc["SIGMA"], d_scale=sc["D"], L=L, H=H,
                         hidden=64, layers=4)
    loss_fn = partial(loss_mixed, load=true_load)
    print("\n--- 正演（造真值） ---")
    train(model_fwd, MAT, SIGMA0, L, H, epochs=args.truth_epochs, n_int=2000, n_bc=200,
          lr=1e-3, seed=0, loss_fn=loss_fn, lbfgs=not args.truth_no_lbfgs,
          lbfgs_steps=100)
    dev = next(model_fwd.parameters()).device
    x_m = np.linspace(0.0, L, args.nx)
    xy = np.stack([x_m, np.full_like(x_m, H)], axis=1)
    with torch.no_grad():
        phi_truth = model_fwd(torch.tensor(xy, dtype=torch.float32, device=dev))[:, 2].cpu().numpy()
    np.savetxt(os.path.join(OUTDIR, "truth_phi_line.csv"),
               np.stack([x_m, phi_truth], axis=1), delimiter=",",
               header="x_m,phi_e_V", comments="")
    print("真值 φ peak=%.3e V，已存 truth_phi_line.csv" % np.abs(phi_truth).max())

# ------------------ Step 2：传感器数据（稀疏采样 + 噪声） ------------------
idx = np.unique(np.linspace(0, len(x_m) - 1, args.n_sensor).astype(int))
data_xy = np.stack([x_m[idx], np.full_like(x_m[idx], H)], axis=1)
data_phi = phi_truth[idx].copy()
if args.noise > 0:
    rng = np.random.default_rng(args.data_seed)
    data_phi = data_phi + args.noise * np.abs(phi_truth).max() * rng.standard_normal(data_phi.shape)
print("传感器：%d 点，噪声 %.1f%%" % (len(idx), args.noise * 100))

# ------------------ Step 3：反演 ------------------
sc = characteristic_scales(MAT, SIGMA0, L, H)
torch.manual_seed(123); np.random.seed(123)
model_inv = MLPMixed(u_scale=sc["Ux"], v_scale=sc["Uz"], phi_scale=sc["PHI"],
                     sigma_scale=sc["SIGMA"], d_scale=sc["D"], L=L, H=H,
                     hidden=64, layers=4)
load_init_raw = params_from_load(guess_load, L, SIGMA0)
print("\n--- 反演（联合训练网络 + 载荷参数） ---")
hist, rec, param_hist = train_inverse(
    model_inv, MAT, SIGMA0, L, H, load_init_raw=load_init_raw,
    data_xy=data_xy, data_phi=data_phi, epochs=args.epochs,
    w_data=args.w_data, lbfgs=not args.no_lbfgs, lbfgs_steps=args.lbfgs_steps,
    seed=123)

# ------------------ Step 4：报告 + 图 ------------------
err_xc = abs(rec["x_center"] - true_load["x_center"]) / L
err_sigma = abs(rec["sigma"] - true_load["sigma"]) / true_load["sigma"]
err_F0 = abs(rec["F0"] - true_load["F0"]) / true_load["F0"]
print("\n=== 反演结果 ===")
print("  x_center: 真=%.4e  反演=%.4e  相对误差=%.3f%%"
      % (true_load["x_center"], rec["x_center"], err_xc * 100))
print("  sigma   : 真=%.4e  反演=%.4e  相对误差=%.3f%%"
      % (true_load["sigma"], rec["sigma"], err_sigma * 100))
print("  F0      : 真=%.4e  反演=%.4e  相对误差=%.3f%%"
      % (true_load["F0"], rec["F0"], err_F0 * 100))

# 反演模型的顶面 φ 重建（对比真值）
dev = next(model_inv.parameters()).device
xy_full = np.stack([x_m, np.full_like(x_m, H)], axis=1)
with torch.no_grad():
    phi_rec = model_inv(torch.tensor(xy_full, dtype=torch.float32, device=dev))[:, 2].cpu().numpy()
rel_l2 = float(np.linalg.norm(phi_rec - phi_truth) / (np.linalg.norm(phi_truth) + 1e-30))
print("  φ 重建相对 L2 误差 = %.3e" % rel_l2)

# 牵引力剖面：真 vs 反演
x_fine = np.linspace(0.0, L, 401)
def traction(x, load):
    return load["F0"] * np.exp(-((x - load["x_center"]) ** 2) / (2.0 * load["sigma"] ** 2))
t_true = traction(x_fine, true_load)
t_rec = traction(x_fine, rec)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
a1.plot(x_fine * 1e3, t_true / 1e6, label="true", lw=2)
a1.plot(x_fine * 1e3, t_rec / 1e6, "--", label="recovered", lw=2)
a1.set_xlabel("x (mm)"); a1.set_ylabel("traction (MPa)")
a1.set_title("顶面牵引力：真 vs 反演"); a1.legend()
a2.plot(x_m * 1e3, phi_truth, label="truth φ", lw=2)
a2.plot(x_m * 1e3, phi_rec, "--", label="recovered φ", lw=2)
a2.plot(data_xy[:, 0] * 1e3, data_phi, "o", ms=3, label="sensors (noisy)")
a2.set_xlabel("x (mm)"); a2.set_ylabel("φ (V)")
a2.set_title("顶面 φ：真 vs 反演（传感器 %d 点）" % len(idx)); a2.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR, "inverse_compare.png"), dpi=150); plt.close()

# 参数收敛曲线
if param_hist:
    ph = np.array(param_hist, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, i, name, tval in [(axes[0], 1, "x_center", true_load["x_center"]),
                              (axes[1], 2, "sigma", true_load["sigma"]),
                              (axes[2], 3, "F0", true_load["F0"])]:
        ax.plot(ph[:, 0], ph[:, i], ".-", ms=3)
        ax.axhline(tval, color="r", ls="--", label="true")
        ax.set_xlabel("epoch"); ax.set_ylabel(name); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUTDIR, "param_convergence.png"), dpi=150); plt.close()

np.savetxt(os.path.join(OUTDIR, "result.csv"),
           np.array([[true_load["x_center"], rec["x_center"], err_xc],
                     [true_load["sigma"], rec["sigma"], err_sigma],
                     [true_load["F0"], rec["F0"], err_F0]]),
           delimiter=",", header="true,recovered,rel_err", comments="")

print("\n=== 完成，输出见 ./%s/ ===" % OUTDIR)
